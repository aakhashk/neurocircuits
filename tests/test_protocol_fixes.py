"""fixes.py: the fix negotiation and the fix -> verify -> re-debug loop (SPEC 12.6)."""

from __future__ import annotations

import pytest
from app.domain import BeliefState, FaultMutation, FixSpec, HumanDecision, Hypothesis, SimError
from app.domain.roles import PHASE2_ROLES
from app.protocol.fixes import fix_mutation, negotiate_fix, run_fix_loop
from app.protocol.interfaces import QueueInbox
from app.protocol.phase2 import DebugOutcome, run_phase2
from app.scenarios.loader import load_requirement
from fakes import (
    AMP_MIN,
    BASE_RATES,
    FakeBench,
    FakeGate,
    FakeSink,
    ToyPredictor,
    build_topology,
    fake_inject,
    hyp,
    make_members,
    make_stores,
)

F01 = FaultMutation(op="scale", factor=0.1, target="bpf3.R2")
HYPS = {
    "selectivity": [hyp("value_wrong", "bpf3.R2", {"op": "scale", "factor": 0.1}, "BPF3 R2 decade low")],
    "robustness": [hyp("wrong_cap_decade", "bpf2.C1", {"op": "scale", "factor": 10})],
    "headroom": [hyp("supply_sag", "supply", {"op": "set_param", "param": "vcc", "param_value": 2.5})],
    "kit": [hyp("value_wrong", "bpf1.R1", {"op": "scale", "factor": 10})],
    "assembly": [hyp("open", "bpf2.R3", {"op": "set", "value": 1e12})],
}


def restore(ref: str, value: float):
    def fn(ctx):
        return FixSpec(kind="component_change", component_ref=ref, new_value=value, instruction=f"Replace {ref} with {value:g}.")

    return fn


def council(**fixes):
    overrides = {role: {"hypotheses": HYPS[role]} for role in PHASE2_ROLES}
    for role, fix_fn in fixes.items():
        overrides[role]["fix_fn"] = fix_fn
    return make_members(PHASE2_ROLES, **overrides)


async def diagnose(members, board):
    design = await build_topology("3xMFB-Q5")
    sink = FakeSink()
    bench = FakeBench(board)
    outcome = await run_phase2(
        load_requirement("beacon_2khz"), design, members, sink, FakeGate(),
        predictor=ToyPredictor(), bench=bench, base_rates=BASE_RATES,
    )
    assert outcome.status == "diagnosed"
    return design, outcome, bench, sink


async def test_negotiate_fix_vetoes_fixes_that_do_not_resolve_and_asks_the_user():
    members = council(kit=restore("R_bpf3_R2", 1500.0), headroom=restore("R_bpf1_R1", 8200.0), robustness=lambda ctx: FixSpec(kind="accept_recalibrate", instruction="Lower the threshold."))
    design = await build_topology("3xMFB-Q5")
    design_f01 = fake_inject(design, F01, "F01")
    _, outcome, bench, _ = await diagnose(members, design_f01)
    sink = FakeSink()
    gate = FakeGate()
    decision = await negotiate_fix(
        load_requirement("beacon_2khz"), design, outcome.leading_hypothesis, members, sink, gate,
        predictor=ToyPredictor(), inject=fake_inject, stores=make_stores(members), probes_taken=outcome.probes,
        beliefs=outcome.beliefs[-1], credibility=outcome.credibility,
    )
    assert decision.accepted and decision.agent == "kit" and decision.rule == "dominant"
    assert decision.fix.fix.component_ref == "R_bpf3_R2" and decision.fixed_design.component("bpf3", "R2").value == 1500.0
    assert decision.predicted_resolution == {"selectivity": False, "robustness": False, "headroom": False, "kit": True, "assembly": False}
    protocol_evals = [e for e in decision.evaluations if e.agent == "protocol"]
    assert len(protocol_evals) == 5 and sum(1 for e in protocol_evals if e.hard_fail) == 4
    failed = next(e for e in protocol_evals if e.hard_fail)
    assert "bpf3_out@2000Hz/max" in failed.hard_fail_reason and failed.evidence and failed.evidence[0].source == "sim"
    assert sink.kinds[0] == "PhaseStarted" and sink.count("FixProposed") == 5 and sink.kinds[-1] == "FixDecided"
    esc = sink.of("Escalated")
    assert len(esc) == 1 and esc[0]["kind"] == "accept_fix" and esc[0]["payload"]["agent"] == "kit"
    assert esc[0]["payload"]["predicted_resolution"] and gate.asks[0][0] == "accept_fix"
    decided = sink.of("FixDecided")[0]
    assert decided["accepted"] and decided["agent"] == "kit" and decided["rule"] == "dominant"
    assert len(decision.proposal_ids) == 5 and sink.count("EvaluationSubmitted") == 25 + 5
    # every evaluation of the fix round points at a proposal id that an event names (review fix)
    proposed = {e["proposal_id"]: e for e in sink.of("FixProposed")}
    assert set(proposed) == set(decision.proposal_ids.values()) and all(e["design_id"] for e in proposed.values())
    assert {e["evaluation"]["proposal_id"] for e in sink.of("EvaluationSubmitted")} <= set(proposed)
    assert decided["chosen_proposal_id"] == decision.chosen_proposal_id == decision.proposal_ids["kit"]
    assert decided["proposal_ids"] == decision.proposal_ids and decided["predicted_resolution"]["kit"] is True


async def test_run_fix_loop_resolves_a_correct_fix():
    members = council(kit=restore("R_bpf3_R2", 1500.0))
    design = await build_topology("3xMFB-Q5")
    _, outcome, bench, _ = await diagnose(members, fake_inject(design, F01, "F01"))
    sink = FakeSink()
    result = await run_fix_loop(
        load_requirement("beacon_2khz"), design, outcome, members, sink, FakeGate(),
        predictor=ToyPredictor(), bench=bench, inject=fake_inject, stores=make_stores(members), base_rates=BASE_RATES,
    )
    assert result.resolved and result.loops == 1 and len(result.decisions) == 1 and len(result.outcomes) == 1
    assert bench.fixes and bench.fixes[0].component_ref == "R_bpf3_R2"
    assert bench.board.component("bpf3", "R2").value == 1500.0
    resolved = sink.of("Resolved")
    assert len(resolved) == 1 and resolved[0]["verified"] and "kit's fix" in resolved[0]["note"]
    assert result.design.component("bpf3", "R2").value == 1500.0 and result.design.parent_id == design.id


async def test_run_fix_loop_reenters_phase2_after_a_wrong_diagnosis():
    """The council believes bpf1.R1 is a decade high; the board really has F01. The 'fix' passes the
    predicted-resolution check (it is consistent with the belief), the bench still mismatches, phase 2
    runs again with the fix as new information, finds F01 and the second fix resolves it."""
    members = council(kit=lambda ctx: restore({"bpf1.R1": "R_bpf1_R1", "bpf3.R2": "R_bpf3_R2"}[ctx.leading_hypothesis.location], {"bpf1.R1": 8200.0, "bpf3.R2": 1500.0}[ctx.leading_hypothesis.location])(ctx))
    design = await build_topology("3xMFB-Q5")
    bench = FakeBench(fake_inject(design, F01, "F01"))
    wrong = Hypothesis(agent="kit", fault_kind="value_wrong", location="bpf1.R1", mutation={"op": "scale", "factor": 10}, statement="wrong idea", prior=0.9, status="diagnosed")
    outcome = DebugOutcome(
        status="diagnosed", leading_hypothesis=wrong, hypotheses=[wrong],
        beliefs=[BeliefState(posteriors={wrong.id: 1.0}, entropy_bits=0.0, step=0)], probes=[], credibility={"kit": 1.0},
    )
    sink = FakeSink()
    result = await run_fix_loop(
        load_requirement("beacon_2khz"), design, outcome, members, sink, FakeGate(),
        predictor=ToyPredictor(), bench=bench, inject=fake_inject, stores=make_stores(members), base_rates=BASE_RATES,
    )
    assert result.resolved and result.loops == 2 and len(result.decisions) == 2 and len(result.outcomes) == 2
    assert result.decisions[0].fix.fix.component_ref == "R_bpf1_R1" and result.decisions[1].fix.fix.component_ref == "R_bpf3_R2"
    assert result.outcomes[1].status == "diagnosed" and result.outcomes[1].leading_hypothesis.location == "bpf3.R2"
    # the re-entered phase 2 hands the agents the fix that did not work (SPEC 12.6 "the fix as new information")
    later = [ctx for ctx in members[0].contexts["hypothesize"] if ctx.prior_attempts]
    assert later and later[0].prior_attempts[0].fix.fix.component_ref == "R_bpf1_R1"
    assert later[0].prior_attempts[0].diagnosis.location == "bpf1.R1" and later[0].prior_attempts[0].mismatches_after
    kinds = sink.kinds
    assert kinds.count("Mismatch") == 1 and kinds.count("Resolved") == 1
    fix_news = [n for n in sink.of("NewInformation") if n["kind"] == "fix"]
    assert len(fix_news) == 1 and fix_news[0]["data"]["fix"]["fix"]["component_ref"] == "R_bpf1_R1"
    assert kinds.index("Mismatch") < kinds.index("NewInformation") < kinds.index("Diagnosed") < kinds.index("Resolved")


async def test_run_fix_loop_gives_up_after_max_loops_and_on_rejection():
    members = council(kit=restore("R_bpf2_R1", 8200.0))  # a no-op "fix" the council still likes
    design = await build_topology("3xMFB-Q5")
    bench = FakeBench(fake_inject(design, F01, "F01"))
    wrong = Hypothesis(agent="kit", fault_kind="value_wrong", location="bpf2.R1", mutation={"op": "scale", "factor": 10}, statement="x", prior=1.0)
    outcome = DebugOutcome(status="diagnosed", leading_hypothesis=wrong, hypotheses=[wrong], beliefs=[BeliefState(posteriors={wrong.id: 1.0}, entropy_bits=0.0, step=0)], probes=[], credibility={})
    sink = FakeSink()
    result = await run_fix_loop(
        load_requirement("beacon_2khz"), design, outcome, members, sink, FakeGate(),
        predictor=ToyPredictor(), bench=bench, inject=fake_inject, stores=make_stores(members), base_rates=BASE_RATES, max_loops=1,
    )
    assert not result.resolved and result.loops == 1
    assert not sink.of("Resolved"), "Resolved is only for a verified fix"
    gave_up = [e for e in sink.of("Error") if e["where"] == "fix.loop"]
    assert len(gave_up) == 1 and "Not resolved after 1 fix attempt" in gave_up[0]["message"] and gave_up[0]["measurements"]

    sink = FakeSink()
    gate = FakeGate(HumanDecision(kind="accept_fix", payload={"accepted": False}))
    result = await run_fix_loop(
        load_requirement("beacon_2khz"), design, outcome, members, sink, gate,
        predictor=ToyPredictor(), bench=FakeBench(fake_inject(design, F01, "F01")), inject=fake_inject,
        stores=make_stores(members), base_rates=BASE_RATES,
    )
    assert not result.resolved and not result.decisions[0].accepted and sink.of("FixDecided")[0]["accepted"] is False
    assert not sink.of("Resolved")
    # giving up is never silent (review fix)
    gave_up = [e["message"] for e in sink.of("Error") if e["where"] == "fix.loop"]
    assert len(gave_up) == 1 and "did not apply kit's fix" in gave_up[0]

    not_diagnosed = DebugOutcome(status="budget", credibility={})
    sink = FakeSink()
    result = await run_fix_loop(
        load_requirement("beacon_2khz"), design, not_diagnosed, members, sink, FakeGate(),
        predictor=ToyPredictor(), bench=bench, inject=fake_inject, stores=make_stores(members), base_rates=BASE_RATES,
    )
    assert not result.resolved and result.loops == 0
    assert any("status 'budget'" in e["message"] for e in sink.of("Error") if e["where"] == "fix.loop")


async def test_negotiate_fix_edge_cases():
    req = load_requirement("beacon_2khz")
    design = await build_topology("3xMFB-Q5")
    lead = Hypothesis(agent="selectivity", fault_kind="value_wrong", location="bpf3.R2", mutation=F01, statement="x", prior=1.0)
    beliefs = BeliefState(posteriors={lead.id: 1.0}, entropy_bits=0.0, step=1)

    # every fix vetoed by the predicted-resolution check -> the human is asked (SPEC 11 step 3 machinery)
    members = council(**{r: lambda ctx: FixSpec(kind="rewire", instruction="wiggle") for r in PHASE2_ROLES})
    sink = FakeSink()
    decision = await negotiate_fix(req, design, lead, members, sink, FakeGate(), predictor=ToyPredictor(), inject=fake_inject, stores=make_stores(members), probes_taken=[], beliefs=beliefs)
    esc = sink.of("Escalated")
    assert [e["kind"] for e in esc] == ["pick_design", "accept_fix"] and "Every proposed fix was vetoed" in esc[0]["payload"]["text"]
    assert decision.rule == "human" and decision.accepted and len(esc[0]["payload"]["pareto_ids"]) == 5
    # ... who may decline (nothing to apply) or stop the run (no accept_fix, no FixDecided)
    sink = FakeSink()
    decision = await negotiate_fix(req, design, lead, members, sink, FakeGate(HumanDecision(kind="pick_design", payload={"proposal_id": "zz"})), predictor=ToyPredictor(), inject=fake_inject, stores=make_stores(members), probes_taken=[], beliefs=beliefs)
    assert decision.rule == "none" and not decision.accepted and "vetoed" in decision.note
    sink = FakeSink()
    gate = FakeGate(HumanDecision(kind="stop", payload={}))
    decision = await negotiate_fix(req, design, lead, members, sink, gate, predictor=ToyPredictor(), inject=fake_inject, stores=make_stores(members), probes_taken=[], beliefs=beliefs)
    assert decision.stopped and not decision.accepted and [k for k, _ in gate.asks] == ["pick_design"] and not sink.of("FixDecided")

    # a fix naming an unknown component is dropped; nobody else proposes -> no usable fix
    members = make_members(("kit",), kit={"hypotheses": HYPS["kit"], "fix_fn": restore("R_nowhere", 1.0)})
    sink = FakeSink()
    decision = await negotiate_fix(req, design, lead, members, sink, FakeGate(), predictor=ToyPredictor(), inject=fake_inject, stores=make_stores(members), probes_taken=[], beliefs=beliefs)
    assert decision.rule == "none" and "no usable fix" in decision.note and any("names no component" in e["message"] for e in sink.of("Error"))

    # a rewire fix for a wiring fault is believed to restore nominal; the leading hypothesis h0-like is a no-op
    wiring = Hypothesis(agent="assembly", fault_kind="open", location="bpf2.R3", mutation={"op": "set", "value": 1e12}, statement="open", prior=1.0)
    members = make_members(("assembly", "kit"), assembly={"hypotheses": HYPS["assembly"]}, kit={"hypotheses": HYPS["kit"], "fix_fn": restore("R_bpf2_R3", 47000.0)})
    sink = FakeSink()
    decision = await negotiate_fix(req, design, wiring, members, sink, FakeGate(), predictor=ToyPredictor(), inject=fake_inject, stores=make_stores(members), probes_taken=[], beliefs=beliefs)
    assert decision.predicted_resolution == {"assembly": True, "kit": True}
    assert decision.rule in ("dominant", "nash", "human") and decision.accepted

    # stop from the inbox ends the negotiation
    inbox = QueueInbox()
    inbox.push(HumanDecision(kind="stop", payload={}))
    sink = FakeSink()
    decision = await negotiate_fix(req, design, lead, members, sink, FakeGate(), predictor=ToyPredictor(), inject=fake_inject, stores=make_stores(members), probes_taken=[], beliefs=beliefs, inbox=inbox)
    assert decision.rule == "none" and decision.stopped and "stopped" in decision.note
    assert sink.of("HumanDecided")[0]["decision"]["kind"] == "stop" and not sink.of("FixDecided")

    # a leading hypothesis whose location is not in the design falls back to the nominal board
    ghost = Hypothesis(agent="kit", fault_kind="value_wrong", location="bpf9.R1", mutation={"op": "scale", "factor": 10}, statement="x", prior=1.0)
    sink = FakeSink()
    decision = await negotiate_fix(req, design, ghost, members, sink, FakeGate(), predictor=ToyPredictor(), inject=fake_inject, stores=make_stores(members), probes_taken=[], beliefs=beliefs)
    assert any(e["where"] == "fix.board" for e in sink.of("Error")) and decision.rule != "none"


async def test_fix_negotiation_tie_goes_to_pick_design():
    """Two fixes that both resolve and that the council scores identically -> Nash tie -> pick_design."""
    req = load_requirement("beacon_2khz")
    design = await build_topology("3xMFB-Q5")
    lead = Hypothesis(agent="assembly", fault_kind="open", location="bpf2.R3", mutation={"op": "set", "value": 1e12}, statement="x", prior=1.0)
    beliefs = BeliefState(posteriors={lead.id: 1.0}, entropy_bits=0.0, step=1)
    # a rewire (the design as is) and a component change (a new design) both restore nominal readings;
    # each agent scores its own fix 0.8 and the other 0.6 -> two Pareto fixes with equal Nash products
    members = make_members(
        ("selectivity", "kit"),
        selectivity={"hypotheses": HYPS["selectivity"], "score_fn": lambda d: 0.8 if d.parent_id is None else 0.6},
        kit={"hypotheses": HYPS["kit"], "fix_fn": restore("R_bpf2_R3", 47000.0), "score_fn": lambda d: 0.6 if d.parent_id is None else 0.8},
    )
    sink = FakeSink()

    def second_or_accept(kind, payload):
        if kind == "pick_design":
            return HumanDecision(kind="pick_design", payload={"proposal_id": payload["pareto_ids"][1]})
        return HumanDecision(kind="accept_fix", payload={"accepted": True})

    gate = FakeGate(second_or_accept, second_or_accept)
    decision = await negotiate_fix(req, design, lead, members, sink, gate, predictor=ToyPredictor(), inject=fake_inject, stores=make_stores(members), probes_taken=[], beliefs=beliefs)
    kinds = [e["kind"] for e in sink.of("Escalated")]
    assert kinds == ["pick_design", "accept_fix"] and decision.rule == "human" and decision.accepted
    assert decision.proposal_ids[decision.agent] == sink.of("Escalated")[0]["payload"]["pareto_ids"][1]


def test_fix_mutation_helper():
    from fakes import NOMINAL  # noqa: F401 - keep the import local to this test

    assert fix_mutation(FixSpec(kind="rewire"), None) is None  # type: ignore[arg-type]
    assert fix_mutation(FixSpec(kind="component_change", component_ref="R_x", new_value=None), None) is None  # type: ignore[arg-type]


@pytest.mark.parametrize("ref,expected", [("R_bpf3_R2", "bpf3.R2"), ("C_bpf1_C1", "bpf1.C1"), ("R_nope", None)])
async def test_fix_mutation_targets(ref, expected):
    design = await build_topology("3xMFB-Q5")
    m = fix_mutation(FixSpec(kind="component_change", component_ref=ref, new_value=1.0), design)
    assert (m.target if m else None) == expected


# --- review fixes ---------------------------------------------------------------------------------------------


async def test_fix_loop_with_the_real_injector():
    """Review case: the real ``app.spice.faults.inject`` as the Injector (no label argument), on a real seed."""
    from app.circuits.seeds import seeded_designs
    from app.spice.faults import inject

    req = load_requirement("beacon_2khz")
    design = next(d for d in seeded_designs(req) if d.topology_label == "3xMFB-Q5")
    original = design.component("bpf3", "R2").value
    board = inject(design, F01)
    lead = Hypothesis(agent="selectivity", fault_kind="value_wrong", location="bpf3.R2", mutation=F01, statement="x", prior=1.0, status="diagnosed")
    outcome = DebugOutcome(status="diagnosed", leading_hypothesis=lead, hypotheses=[lead], beliefs=[BeliefState(posteriors={lead.id: 1.0}, entropy_bits=0.0, step=1)], credibility={})
    members = council(kit=restore("R_bpf3_R2", original))
    sink = FakeSink()
    result = await run_fix_loop(
        req, design, outcome, members, sink, FakeGate(),
        predictor=ToyPredictor(), bench=FakeBench(board), inject=inject, stores=make_stores(members), base_rates=BASE_RATES,
    )
    assert result.resolved and result.decisions[0].agent == "kit" and result.decisions[0].rule == "dominant"
    assert result.design.component("bpf3", "R2").value == original and result.design.parent_id == design.id
    assert not any(e["where"].startswith("fix.") for e in sink.of("Error"))


@pytest.mark.parametrize(
    "kind,location,mutation",
    [
        ("supply_sag", "supply", {"op": "set_param", "param": "vcc", "param_value": 2.5}),
        ("opamp_slow", "bpf2.opamp", {"op": "set_param", "param": "gbw", "param_value": 1e4}),
    ],
)
async def test_rewire_restores_supply_and_opamp_faults(kind, location, mutation):
    """Review case: for supply_sag / opamp_slow a rewire (replace the part / fix the supply) must be able to
    pass predicted_resolution; accept_recalibrate leaves the fault in place and fails."""
    req = load_requirement("beacon_2khz")
    design = await build_topology("3xMFB-Q5")
    lead = Hypothesis(agent="headroom", fault_kind=kind, location=location, mutation=mutation, statement="x", prior=1.0)
    beliefs = BeliefState(posteriors={lead.id: 1.0}, entropy_bits=0.0, step=1)
    part = {"supply": "supply", "bpf2.opamp": "X_bpf2"}[location]
    members = make_members(
        ("headroom", "kit"),
        headroom={"hypotheses": HYPS["headroom"], "fix_fn": lambda ctx: FixSpec(kind="rewire", component_ref=part, instruction="Replace the part.")},
        kit={"hypotheses": HYPS["kit"], "fix_fn": lambda ctx: FixSpec(kind="accept_recalibrate", instruction="Live with it.")},
    )
    sink = FakeSink()
    decision = await negotiate_fix(req, design, lead, members, sink, FakeGate(), predictor=ToyPredictor(), inject=fake_inject, stores=make_stores(members), probes_taken=[], beliefs=beliefs)
    assert decision.predicted_resolution == {"headroom": True, "kit": False}
    assert decision.agent == "headroom" and decision.accepted and decision.rule == "dominant"


async def test_a_rewire_must_name_the_diagnosed_location():
    """Review case: any rewire used to pass predicted_resolution for a wiring fault, whatever it rewired."""
    req = load_requirement("beacon_2khz")
    design = await build_topology("3xMFB-Q5")
    lead = Hypothesis(agent="assembly", fault_kind="open", location="bpf2.R3", mutation={"op": "set", "value": 1e12}, statement="x", prior=1.0)
    beliefs = BeliefState(posteriors={lead.id: 1.0}, entropy_bits=0.0, step=1)
    fixes = {
        "selectivity": FixSpec(kind="rewire", instruction="Re-solder R_bpf2_R3; one leg is lifted."),
        "robustness": FixSpec(kind="rewire", component_ref="bpf2.R3", instruction="Reseat it."),
        "headroom": FixSpec(kind="rewire", instruction="Re-solder R_bpf1_R3."),  # the wrong part
        "kit": FixSpec(kind="rewire", instruction="Check the wiring of bpf2.R33 and bpf2.R1."),  # no whole-word match
    }
    def always(fix):
        return lambda ctx: fix

    members = make_members(tuple(fixes), **{r: {"hypotheses": HYPS["kit"], "fix_fn": always(f)} for r, f in fixes.items()})
    sink = FakeSink()
    decision = await negotiate_fix(req, design, lead, members, sink, FakeGate(), predictor=ToyPredictor(), inject=fake_inject, stores=make_stores(members), probes_taken=[], beliefs=beliefs)
    assert decision.predicted_resolution == {"selectivity": True, "robustness": True, "headroom": False, "kit": False}
    reasons = [e.hard_fail_reason for e in decision.evaluations if e.agent == "protocol" and e.hard_fail]
    assert len(reasons) == 2 and all("does not name the diagnosed location bpf2.R3" in r for r in reasons)


async def test_fix_dissent_and_judged_readings():
    """Review cases: the fix round records dissent (SPEC 12.6 'phase-1 protocol', step 6), and the predicted-
    resolution check judges only the readings the re-measure verifies."""
    req = load_requirement("beacon_2khz")
    design = await build_topology("3xMFB-Q5")
    lead = Hypothesis(agent="assembly", fault_kind="open", location="bpf2.R3", mutation={"op": "set", "value": 1e12}, statement="x", prior=1.0)
    beliefs = BeliefState(posteriors={lead.id: 1.0}, entropy_bits=0.0, step=1)
    # kit loves its own part swap; everyone else prefers the rewire by a wide margin -> kit is overruled
    members = make_members(
        ("selectivity", "robustness", "kit"),
        selectivity={"hypotheses": HYPS["selectivity"], "score_fn": lambda d: 0.9 if d.parent_id is None else 0.3},
        robustness={"hypotheses": HYPS["robustness"], "score_fn": lambda d: 0.9 if d.parent_id is None else 0.3},
        kit={"hypotheses": HYPS["kit"], "fix_fn": restore("R_bpf2_R3", 47000.0), "score_fn": lambda d: 0.2 if d.parent_id is None else 0.9},
    )
    sink = FakeSink()
    decision = await negotiate_fix(req, design, lead, members, sink, FakeGate(), predictor=ToyPredictor(), inject=fake_inject, stores=make_stores(members), probes_taken=[], beliefs=beliefs)
    assert decision.agent in ("selectivity", "robustness") and decision.accepted
    assert [d.agent for d in decision.dissents] == ["kit"] and decision.dissents[0].margin == pytest.approx(0.7)
    assert sink.of("DissentRecorded")[0]["dissent"]["agent"] == "kit"
    assert all(d.agent != "protocol" for d in decision.dissents)
    # the detector probe is judged on det_v (its DC) only, the stage outputs on vpp only
    evidence = next(e for e in decision.evaluations if e.agent == "protocol").evidence
    det = [m for m in evidence if m.node == "det_out" and m.stimulus.amp_a == pytest.approx(AMP_MIN)]
    assert [m.name for m in det] == ["dc"]
    assert {m.name for m in evidence if m.node != "det_out"} == {"vpp"}


async def test_simulation_failures_do_not_crash_the_fix_negotiation():
    req = load_requirement("beacon_2khz")
    design = await build_topology("3xMFB-Q5")
    lead = Hypothesis(agent="selectivity", fault_kind="value_wrong", location="bpf3.R2", mutation=F01, statement="x", prior=1.0)
    beliefs = BeliefState(posteriors={lead.id: 1.0}, entropy_bits=0.0, step=1)
    members = council(kit=restore("R_bpf3_R2", 1500.0))
    toy = ToyPredictor()

    async def fixed_boards_fail(d, mutation, stimulus):
        if d.id != design.id:
            raise SimError("ngspice: timestep too small")
        return await toy(d, mutation, stimulus)

    sink = FakeSink()
    decision = await negotiate_fix(req, design, lead, members, sink, FakeGate(), predictor=fixed_boards_fail, inject=fake_inject, stores=make_stores(members), probes_taken=[], beliefs=beliefs)
    # kit's fixed board is structurally the nominal circuit (predictions are cached by structure), every
    # other fixed board fails to simulate and so cannot be shown to resolve anything
    assert decision.predicted_resolution == {"selectivity": False, "robustness": False, "headroom": False, "kit": True, "assembly": False}
    reasons = [e.hard_fail_reason for e in decision.evaluations if e.agent == "protocol" and e.hard_fail]
    assert len(reasons) == 4 and all("no usable simulation" in r for r in reasons)
    assert decision.agent == "kit" and decision.accepted
    assert any(e["where"] == "fix.predict" for e in sink.of("Error"))

    async def everything_fails(d, mutation, stimulus):
        raise SimError("ngspice died")

    sink = FakeSink()
    decision = await negotiate_fix(req, design, lead, members, sink, FakeGate(), predictor=everything_fails, inject=fake_inject, stores=make_stores(members), probes_taken=[], beliefs=beliefs)
    assert decision.predicted_resolution == {} and not [e for e in decision.evaluations if e.agent == "protocol"]
    assert any(e["where"] == "fix.resolution" for e in sink.of("Error"))


async def test_stop_on_the_tie_card_stops_without_asking_accept_fix():
    req = load_requirement("beacon_2khz")
    design = await build_topology("3xMFB-Q5")
    lead = Hypothesis(agent="assembly", fault_kind="open", location="bpf2.R3", mutation={"op": "set", "value": 1e12}, statement="x", prior=1.0)
    beliefs = BeliefState(posteriors={lead.id: 1.0}, entropy_bits=0.0, step=1)
    members = make_members(
        ("selectivity", "kit"),
        selectivity={"hypotheses": HYPS["selectivity"], "score_fn": lambda d: 0.8 if d.parent_id is None else 0.6},
        kit={"hypotheses": HYPS["kit"], "fix_fn": restore("R_bpf2_R3", 47000.0), "score_fn": lambda d: 0.6 if d.parent_id is None else 0.8},
    )
    gate = FakeGate(HumanDecision(kind="stop", payload={}))
    sink = FakeSink()
    decision = await negotiate_fix(req, design, lead, members, sink, gate, predictor=ToyPredictor(), inject=fake_inject, stores=make_stores(members), probes_taken=[], beliefs=beliefs)
    assert decision.stopped and [k for k, _ in gate.asks] == ["pick_design"] and not sink.of("FixDecided")

    # accept_fix answered with stop: the run stops too
    gate = FakeGate(lambda k, p: HumanDecision(kind="pick_design", payload={"proposal_id": p["pareto_ids"][0]}), HumanDecision(kind="stop", payload={}))
    decision = await negotiate_fix(req, design, lead, members, FakeSink(), gate, predictor=ToyPredictor(), inject=fake_inject, stores=make_stores(members), probes_taken=[], beliefs=beliefs)
    assert decision.stopped and not decision.accepted

    # the loop returns at once
    outcome = DebugOutcome(status="diagnosed", leading_hypothesis=lead, hypotheses=[lead], beliefs=[beliefs], credibility={})
    result = await run_fix_loop(
        req, design, outcome, members, FakeSink(), FakeGate(HumanDecision(kind="stop", payload={})),
        predictor=ToyPredictor(), bench=FakeBench(design), inject=fake_inject, stores=make_stores(members), base_rates=BASE_RATES,
    )
    assert result.stopped and not result.resolved and result.loops == 1
