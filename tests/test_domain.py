from __future__ import annotations

import pytest
from app.domain import (
    AGENT_ROLES,
    ESCALATION_KINDS,
    ESCALATION_PAYLOAD_MODELS,
    EVENT_KINDS,
    FAULT_KINDS,
    MEASUREMENT_NAMES,
    MUTATION_PARAMS,
    PHASE1_ROLES,
    RUN_STATUSES,
    TOPOLOGY_LABELS,
    AcceptFixEscalation,
    BeliefState,
    BuildSheet,
    ConstraintPatch,
    Design,
    Dissent,
    EvaluateContext,
    Evaluation,
    Event,
    ExpectedReading,
    FaultMutation,
    FaultSpec,
    FixSpec,
    Histogram,
    HumanDecision,
    Hypothesis,
    HypothesisSpec,
    HypothesizeContext,
    HypothesizeOut,
    McSummary,
    PickDesignEscalation,
    ProbeOption,
    ProbeRequest,
    ProbeUnreachable,
    Proposal,
    ReplayPolicy,
    RequirementCard,
    RoundResult,
    RunState,
    Stimulus,
    UnmodeledEscalation,
    apply_patch,
    make_probe_key,
    new_id,
    normalize_probe_key,
    parse_escalation,
    parse_probe_key,
    stimulus_menu,
    utc_now,
)
from app.domain.debug import PROBE_FREQS_HZ
from conftest import make_design, make_evaluation, make_hypothesis, make_measurement, make_proposal
from pydantic import ValidationError

AMP_MIN, AMP_MAX = 50e-9, 5e-6


def test_ids_are_ulids_and_times_are_utc_iso():
    a, b = new_id(), new_id()
    assert len(a) == 26 and a != b and a < b
    assert utc_now().endswith("+00:00")


def test_naming_contracts_live_in_domain():
    assert AGENT_ROLES == ("selectivity", "robustness", "headroom", "kit", "assembly")
    assert PHASE1_ROLES == AGENT_ROLES[:4]
    assert TOPOLOGY_LABELS == ("3xMFB-Q5", "2xMFB-Q3", "2xMFB-stagger", "1xMFB-Q8+gain")


def test_design_round_trip_and_probe_nodes_default():
    d = make_design()
    assert d.probe_nodes == ["tia_out", "bpf1_out", "bpf2_out", "gain_out", "det_out"]
    assert d.is_compiled and d.opamp_count == 4
    assert not Design(stages=d.stages, topology_label="x").is_compiled
    again = Design.model_validate(d.model_dump(mode="json"))
    assert again == d
    r1 = d.component("bpf1", "R1")
    assert r1.ref == "R_bpf1_R1" and r1.rounding_error == pytest.approx(abs(8200 - 7958) / 7958)
    assert d.component("bpf1", "R2").rounding_error is None
    assert d.stage("bpf3") is None


@pytest.mark.parametrize("factory", [make_proposal, make_hypothesis, make_measurement])
def test_model_json_round_trip(factory):
    obj = factory()
    assert type(obj).model_validate_json(obj.model_dump_json()) == obj


def test_evaluation_round_trip_and_rejects_empty_evidence():
    p = make_proposal()
    ev = make_evaluation(p.id)
    assert ev.created_at.endswith("+00:00") and ev.risk_kind is None
    assert Evaluation.model_validate(ev.model_dump(mode="json")) == ev
    with pytest.raises(ValidationError, match="non-empty"):
        Evaluation(
            proposal_id=p.id, agent="kit", round=1, score=0.5, hard_fail=False, evidence=[], argument="no data"
        )
    d = Dissent(agent="robustness", chosen_id="a", preferred_id="b", margin=0.2, statement="s", risk_kind="supply_sag")
    assert d.risk_kind == "supply_sag"


def test_measurement_rejects_llm_source_and_unknown_names():
    with pytest.raises(ValidationError):
        make_measurement(source="llm")
    with pytest.raises(ValidationError):
        make_measurement(name="vibes")
    for name in MEASUREMENT_NAMES:
        assert make_measurement(name=name).name == name


def test_round_result_rule_literal():
    rr = RoundResult(round=1, proposals=[], evaluations=[], rule_applied="none")
    assert rr.chosen_id is None
    with pytest.raises(ValidationError):
        RoundResult(round=1, proposals=[], evaluations=[], rule_applied="coin_flip")


def test_mc_summary_uses_spec_key_yield():
    mc = McSummary(yield_=0.9, n=50)
    assert mc.model_dump(mode="json")["yield"] == 0.9
    assert McSummary.model_validate({"yield": 0.8, "n": 10}).yield_ == 0.8
    with pytest.raises(ValidationError):
        McSummary(yield_=1.5, n=10)


def test_requirement_card_defaults_and_derived_mirrors():
    card = RequirementCard(
        title="t",
        target_f0_hz=2000,
        reject_f_hz=[1500, 2500],
        min_rejection_db=20,
        supply_v=3.3,
        opamp="MCP6004",
        opamp_gbw_hz=1e6,
        input_signal={"amp_min_a": 50e-9, "amp_max_a": 5e-6},
        max_output_v=3.0,
        detect_threshold_v=1.0,
        available_values={"resistors": [1000], "capacitors": [1e-8]},
    )
    assert card.tolerance_r == 0.05 and card.min_yield == 0.9
    assert len(card.hard_constraints) == 4 and "20 dB" in card.hard_constraints[0]
    assert len(card.soft_preferences) == 2 and "90%" in card.soft_preferences[0]
    explicit = RequirementCard.model_validate({**card.model_dump(), "hard_constraints": ["custom"]})
    assert explicit.hard_constraints == ["custom"]
    with pytest.raises(ValidationError):
        RequirementCard.model_validate({**card.model_dump(), "input_signal": {"amp_min_a": 1, "amp_max_a": 0.1}})


def test_fault_mutation_is_self_contained_and_exact():
    m = FaultMutation(op="scale", factor=0.1, target="bpf3.R2")
    assert m.factor == 0.1 and m.target == "bpf3.R2" and not m.is_no_op
    assert FaultMutation(op="set_param", param="vcc", param_value=2.5, target="supply").param == "vcc"
    assert FaultMutation(op="scale", factor=1.0, target="none").is_no_op
    for bad in (
        {"op": "scale", "factor": 2},  # no target
        {"op": "scale", "target": "bpf1.R1"},
        {"op": "set", "target": "bpf1.R1"},
        {"op": "swap_with", "target": "bpf1.R1"},
        {"op": "swap_with", "target": "bpf1.R1", "swap_with": "bpf1.R1"},
        {"op": "set_param", "param": "gbw", "target": "bpf1.opamp"},
        {"op": "scale", "factor": 2, "value": 5, "target": "bpf1.R1"},  # field of another op
        {"op": "scale", "factor": 2, "target": "  "},
    ):
        with pytest.raises(ValidationError):
            FaultMutation.model_validate(bad)
    with pytest.raises(ValidationError):  # frozen
        m.factor = 2.0


def test_mutation_target_is_filled_from_location_and_must_agree():
    spec = HypothesisSpec(fault_kind="open", location="bpf2.R3", mutation={"op": "set", "value": 1e12}, statement="s")
    assert spec.mutation.target == "bpf2.R3"
    h = Hypothesis(agent="kit", fault_kind="open", location="bpf2.R3", mutation={"op": "set", "value": 1e12}, statement="s")
    assert h.mutation.target == "bpf2.R3" and h.status == "active"
    with pytest.raises(ValidationError, match="must equal location"):
        Hypothesis(
            agent="kit",
            fault_kind="open",
            location="bpf2.R3",
            mutation=FaultMutation(op="set", value=1e12, target="bpf1.R3"),
            statement="s",
        )
    f = FaultSpec(
        id="X", kind="no_fault", location="none", mutation={"op": "scale", "factor": 1.0}, prevalence=0.1,
        description="d", symptom_hint="s",
    )
    assert f.mutation.target == "none" and f.mutation.is_no_op
    with pytest.raises(ValidationError):
        f.prevalence = 0.5  # frozen


def test_probe_key_round_trip_for_every_menu_entry():
    menu = stimulus_menu(AMP_MIN, AMP_MAX)
    assert len(menu) == 2 * len(PROBE_FREQS_HZ) + 1 and menu[-1] is None
    for node in ("tia_out", "bpf1_out", "det_out"):
        for stim in menu:
            key = make_probe_key(node, stim, AMP_MIN, AMP_MAX)
            node_back, stim_back = parse_probe_key(key, AMP_MIN, AMP_MAX)
            assert node_back == node
            if stim is None:
                assert key == f"{node}@dc" and stim_back is None
            else:
                assert stim_back == stim
    assert make_probe_key("bpf1_out", Stimulus(f_hz=2000, amp_a=AMP_MAX), AMP_MIN, AMP_MAX) == "bpf1_out@2000Hz/max"
    assert make_probe_key("x", Stimulus(f_hz=0, amp_a=0, kind="dc"), AMP_MIN, AMP_MAX) == "x@dc"


def test_probe_key_is_precise_and_case_insensitive():
    for f in (1999.9999999, 1234567.0, 123456.7):
        key = make_probe_key("bpf1_out", Stimulus(f_hz=f, amp_a=AMP_MAX), AMP_MIN, AMP_MAX)
        assert parse_probe_key(key, AMP_MIN, AMP_MAX)[1].f_hz == f
    assert normalize_probe_key(" BPF1_OUT@2000HZ/MAX ", AMP_MIN, AMP_MAX) == "bpf1_out@2000Hz/max"
    assert parse_probe_key("bpf1_out@DC", AMP_MIN, AMP_MAX) == ("bpf1_out", None)


def test_probe_key_rejects_garbage():
    with pytest.raises(ValueError):
        parse_probe_key("bpf1_out@2000Hz", AMP_MIN, AMP_MAX)
    with pytest.raises(ValueError):
        make_probe_key("bpf1_out", Stimulus(f_hz=2000, amp_a=1e-6), AMP_MIN, AMP_MAX)


def test_step_outputs_bounds():
    spec = HypothesisSpec(
        fault_kind="open", location="bpf2.R3", mutation=FaultMutation(op="set", value=1e12, target="bpf2.R3"), statement="R3 open"
    )
    assert len(HypothesizeOut(hypotheses=[spec]).hypotheses) == 1
    with pytest.raises(ValidationError):
        HypothesizeOut(hypotheses=[])
    with pytest.raises(ValidationError):
        HypothesizeOut(hypotheses=[spec] * 4)
    with pytest.raises(ValidationError):
        HypothesisSpec(fault_kind="gremlin", location="x", mutation=spec.mutation, statement="s")
    assert FixSpec(kind="rewire", instruction="Move the wire from row 12 to row 14.").component_ref is None


def test_evaluate_context_carries_all_proposals_and_prompt_dict_strips_netlists():
    req = RequirementCard.model_validate(_card())
    p1, p2 = make_proposal("selectivity"), make_proposal("robustness")
    ctx = EvaluateContext(requirement=req, round=1, proposals=[p1, p2], own_proposal_id=p1.id)
    assert [p.id for p in ctx.proposals] == [p1.id, p2.id]
    with pytest.raises(ValidationError):
        EvaluateContext(requirement=req, round=1, proposals=[])
    prompt = ctx.prompt_dict()
    assert "netlist" not in prompt["proposals"][0]["design"]
    assert prompt["proposals"][1]["design"]["stages"][0]["stage_id"] == "tia"
    assert "netlist" in ctx.model_dump()["proposals"][0]["design"]  # the log still gets it


def test_probe_option_dc_has_one_representation():
    opt = ProbeOption(node="bpf1_out", stimulus=None, predictions={"h0": {"vpp_mean": 1, "vpp_sigma": 0.1, "dc_mean": 1.65, "dc_sigma": 0.01}})
    assert ProbeOption.model_validate(opt.model_dump(mode="json")) == opt
    dc = ProbeOption(node="bpf1_out", stimulus=Stimulus(f_hz=0, amp_a=0, kind="dc"))
    assert dc.stimulus is None and dc == ProbeOption(node="bpf1_out")
    b = BeliefState(posteriors={"h0": 0.5, "h1": 0.5}, entropy_bits=1.0, step=0)
    assert b.posteriors["h1"] == 0.5


def test_event_kinds_and_human_decision():
    assert len(EVENT_KINDS) >= 31 and len(set(EVENT_KINDS)) == len(EVENT_KINDS)
    assert {"RunCreated", "Error", "LLMCall", "ReportBuilt"} <= set(EVENT_KINDS)
    ev = Event(seq=1, ts=utc_now(), run_id="r", kind="RunCreated", payload={"mode": "replay"})
    assert Event.model_validate_json(ev.model_dump_json()) == ev
    with pytest.raises(ValidationError):
        Event(seq=1, ts=utc_now(), run_id="r", kind="Sneeze")
    hd = HumanDecision(kind="stop")
    assert hd.payload == {} and hd.note == ""
    assert HumanDecision(kind="continue").kind == "continue"
    assert len(FAULT_KINDS) == 10
    assert Proposal.model_validate(make_proposal().model_dump(mode="json")).round == 1
    assert ReplayPolicy().pick_design == "first_pareto"
    with pytest.raises(ValidationError):
        ReplayPolicy(pick_design="random")


def _card() -> dict:
    return {
        "title": "t",
        "target_f0_hz": 2000,
        "reject_f_hz": [1500, 2500],
        "min_rejection_db": 20,
        "supply_v": 3.3,
        "opamp": "MCP6004",
        "opamp_gbw_hz": 1e6,
        "input_signal": {"amp_min_a": 50e-9, "amp_max_a": 5e-6},
        "max_output_v": 3.0,
        "detect_threshold_v": 1.0,
        "available_values": {"resistors": [1000], "capacitors": [1e-8]},
    }


def test_constraint_patch_applies_without_touching_the_input():
    card = RequirementCard.model_validate({**_card(), "available_values": {"resistors": [1000, 2200], "capacitors": [1e-8, 2.2e-8]}})
    before = card.model_dump()
    patched = apply_patch(card, ConstraintPatch(available_capacitors_f=[1e-8], notes="Lab kit only has 10 nF capacitors."))
    assert card.model_dump() == before  # pure
    assert patched.available_values.capacitors == [1e-8] and patched.available_values.resistors == [1000, 2200]
    assert patched.id == card.id and patched.created_at == card.created_at
    assert patched.notes == "Lab kit only has 10 nF capacitors."
    assert patched.hard_constraints == patched.derived_hard_constraints()
    twice = apply_patch(patched, ConstraintPatch(notes="second"))
    assert twice.notes == "Lab kit only has 10 nF capacitors.\nsecond" and twice.available_values.capacitors == [1e-8]
    # a hard-field change regenerates the plain-English mirrors; a notes-only patch keeps custom ones
    custom = RequirementCard.model_validate({**_card(), "hard_constraints": ["custom text"]})
    assert apply_patch(custom, ConstraintPatch(notes="n")).hard_constraints == ["custom text"]
    stricter = apply_patch(custom, ConstraintPatch(min_rejection_db=30, max_output_v=2.8, detect_threshold_v=1.2, opamp_gbw_hz=2e6))
    assert stricter.min_rejection_db == 30 and stricter.max_output_v == 2.8 and stricter.detect_threshold_v == 1.2
    assert stricter.opamp_gbw_hz == 2e6 and "30 dB" in stricter.hard_constraints[0] and "2.8 V" in stricter.hard_constraints[1]
    # the SPEC 13 scenario payload is a valid patch; typos and empty kits are not
    scenario_patch = ConstraintPatch.model_validate({"available_capacitors_f": [1e-8]})
    assert scenario_patch.changes() == {"available_capacitors_f": [1e-8]} and not scenario_patch.is_empty
    assert ConstraintPatch().is_empty and apply_patch(card, ConstraintPatch()) == card
    with pytest.raises(ValidationError):
        ConstraintPatch.model_validate({"available_caps": [1e-8]})
    with pytest.raises(ValidationError):
        ConstraintPatch(available_resistors_ohm=[])


def test_build_sheet_from_design_and_expected_readings():
    d = make_design()
    sheet = BuildSheet.from_design(d, probe_map={"bpf1_out": "U1 pin 7"}, schematic_path="s.svg", model_used="OPAMP_BEHAV")
    assert sheet.design_id == d.id and sheet.opamp_count == 4 and sheet.topology_label == "2xMFB-Q3"
    assert [s.stage_id for s in sheet.stages] == ["tia", "bpf1", "bpf2", "gain", "det"]
    assert sheet.stages[1].out_node == "bpf1_out" and sheet.stages[1].actual == {"f0": 1985.0, "Q": 2.9, "gain": 3.1}
    row = sheet.stages[1].components[0]
    assert (row.ref, row.ideal, row.kit, row.actual, row.unit) == ("R_bpf1_R1", 7958.0, 8200.0, None, "ohm")
    assert sheet.rows[-1].kind == "D" and sheet.rows[-1].model == "D1N4148" and sheet.rows[-1].unit == ""
    assert [r.unit for r in sheet.stages[1].components] == ["ohm", "ohm", "ohm", "F", "F"]
    assert sheet.pin_hint("bpf1_out") == "U1 pin 7" and sheet.pin_hint("det_out") == "det_out"
    assert BuildSheet.model_validate(sheet.model_dump(mode="json")) == sheet
    assert BuildSheet.model_validate({"probe_map": {"x": "y"}}).rows == []  # partial sheets still fold
    reading = ExpectedReading(name="vpp", node="bpf1_out", stimulus=Stimulus(f_hz=2000, amp_a=5e-6), mean=1.2, sigma=0.1, lo=1.0, hi=1.4)
    assert reading.unit == "V"
    with pytest.raises(ValidationError, match="lo <= hi"):
        ExpectedReading(name="dc", mean=1, sigma=0, lo=2, hi=1)


def test_escalation_payload_models_cover_every_kind():
    assert set(ESCALATION_PAYLOAD_MODELS) == set(ESCALATION_KINDS)
    pick = parse_escalation("pick_design", {"pareto_ids": ["a", "b"], "round": 2, "scores": {"kit": {"a": 0.9, "b": 0.4}}})
    assert isinstance(pick, PickDesignEscalation) and pick.pareto_ids == ["a", "b"] and pick.scores["kit"]["a"] == 0.9
    with pytest.raises(ValidationError):
        parse_escalation("pick_design", {"pareto_ids": []})
    un = parse_escalation("unmodeled", {"step": 3, "posteriors": {"h0": 0.9}, "probe_key": "bpf1_out@2000Hz/max",
                                        "predictions": {"h0": {"vpp_mean": 1, "vpp_sigma": .1, "dc_mean": 1.6, "dc_sigma": .01}}})
    assert isinstance(un, UnmodeledEscalation) and un.predictions["h0"].vpp_mean == 1 and un.result is None
    assert parse_escalation("unidentifiable", {}).hypothesis_ids == []
    assert parse_escalation("probe_unreachable", {"probe_key": "det_out@dc", "alternatives": ["tia_out@dc"]}).node == ""
    fix = {"fix": {"kind": "component_change", "component_ref": "R_bpf2_R1", "new_value": 8200}, "rationale": "r"}
    acc = parse_escalation("accept_fix", {"agent": "kit", "fix": fix, "predicted_resolution": [make_measurement()]})
    assert isinstance(acc, AcceptFixEscalation) and acc.fix.fix.component_ref == "R_bpf2_R1"
    with pytest.raises(KeyError):
        parse_escalation("tea_break", {})
    err = ProbeUnreachable("det_out@dc", "no pin hint for det_out")
    assert err.probe_key == "det_out@dc" and "no pin hint" in str(err) and str(ProbeUnreachable("x@dc")) == "probe x@dc is unreachable"


def test_mutation_target_is_optional_in_agent_schemas_but_filled_at_runtime():
    schema = HypothesisSpec.model_json_schema()
    assert schema["$defs"]["FaultMutation"]["required"] == ["op"]
    assert schema["$defs"]["FaultMutation"]["properties"]["param"]["anyOf"][0]["enum"] == list(MUTATION_PARAMS)
    assert MUTATION_PARAMS == ("vref", "vcc", "gbw", "polarity")
    with pytest.raises(ValidationError, match="location string"):
        FaultMutation(op="scale", factor=2)  # on its own a mutation still needs a location
    with pytest.raises(ValidationError):
        FaultMutation(op="set_param", param="beta", param_value=1, target="bpf1.opamp")
    spec = HypothesisSpec.model_validate({"fault_kind": "supply_sag", "location": "supply", "statement": "s",
                                          "mutation": {"op": "set_param", "param": "vcc", "param_value": 2.5}})
    assert spec.mutation.target == "supply"


def test_mc_summary_histograms_default_and_shape():
    mc = McSummary(yield_=0.9, n=5)
    assert mc.histograms == {} and McSummary.model_validate({"yield": 0.9, "n": 5}).histograms == {}
    h = Histogram(edges=[1900, 2000, 2100], counts=[3, 7])
    assert McSummary(yield_=0.9, n=10, histograms={"bpf1": h}).model_dump(mode="json")["histograms"]["bpf1"]["counts"] == [3, 7]
    with pytest.raises(ValidationError):
        Histogram(edges=[1, 2], counts=[1, 2])


def test_step_fields_and_hypothesize_context_defaults():
    assert make_hypothesis().step == 0 and ProbeRequest(option=ProbeOption(node="tia_out"), instructions="i").step == 0
    h = Hypothesis(agent="kit", fault_kind="open", location="bpf2.R3", mutation={"op": "set", "value": 1e12}, statement="s", step=2)
    req = RequirementCard.model_validate(_card())
    ctx = HypothesizeContext(requirement=req, design=make_design())
    assert ctx.existing_hypotheses == [] and ctx.beliefs is None
    ctx2 = HypothesizeContext(requirement=req, design=make_design(), existing_hypotheses=[h],
                              beliefs=BeliefState(posteriors={"h0": 0.5, h.id: 0.5}, entropy_bits=1.0, step=2))
    assert ctx2.prompt_dict()["existing_hypotheses"][0]["step"] == 2 and ctx2.beliefs.step == 2
    assert RUN_STATUSES == ("running", "paused", "waiting_human", "waiting_measurement", "done", "failed")
    st = RunState(run_id="r")
    assert st.status == "running" and st.current_round == 0 and st.current_step == 0 and st.artifacts == {}
    assert st.build_sheet is None and st.rate_limit is None
