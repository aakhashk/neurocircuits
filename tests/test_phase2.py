"""phase2.py against fake agents and the toy bench (SPEC 12, 24.4)."""

from __future__ import annotations

import math

import pytest
from app.domain import (
    H0_ID,
    FaultMutation,
    HumanDecision,
    Prediction,
    ProbeResult,
    Stimulus,
    UpdateOut,
    make_probe_key,
)
from app.domain.roles import PHASE2_ROLES
from app.protocol.interfaces import QueueInbox, ReplayPolicyGate
from app.protocol.phase2 import run_phase2
from app.scenarios.loader import load_requirement
from fakes import (
    AMP_MAX,
    AMP_MIN,
    BASE_RATES,
    FakeBench,
    FakeGate,
    FakeSink,
    TableBench,
    ToyPredictor,
    build_topology,
    fake_inject,
    hyp,
    make_members,
    toy_predictions,
)

F01 = FaultMutation(op="scale", factor=0.1, target="bpf3.R2")
HYPS = {
    "selectivity": [hyp("value_wrong", "bpf3.R2", {"op": "scale", "factor": 0.1}, "BPF3 R2 is a decade low")],
    "robustness": [hyp("wrong_cap_decade", "bpf2.C1", {"op": "scale", "factor": 10})],
    "headroom": [hyp("supply_sag", "supply", {"op": "set_param", "param": "vcc", "param_value": 2.5})],
    "kit": [hyp("value_wrong", "bpf1.R1", {"op": "scale", "factor": 10})],
    "assembly": [hyp("open", "bpf2.R3", {"op": "set", "value": 1e12})],
}


def council(**overrides):
    kwargs = {role: {"hypotheses": HYPS[role]} for role in PHASE2_ROLES}
    for role, extra in overrides.items():
        kwargs[role].update(extra)
    return make_members(PHASE2_ROLES, **kwargs)


async def debug(fault, members=None, *, topology="3xMFB-Q5", gate=None, bench=None, predictor=None, inbox=None, max_probes=8, credibility=None, pin_hints=None):
    design = await build_topology(topology)
    board = fake_inject(design, fault, "fault") if fault is not None else design
    members = members if members is not None else council()
    bench = bench if bench is not None else FakeBench(board)
    sink = FakeSink()
    outcome = await run_phase2(
        load_requirement("beacon_2khz"),
        design,
        members,
        sink,
        gate or FakeGate(),
        predictor=predictor or ToyPredictor(),
        bench=bench,
        base_rates=BASE_RATES,
        credibility=credibility,
        pin_hints=pin_hints,
        max_probes=max_probes,
        inbox=inbox,
    )
    return outcome, sink, members, bench


def step_kinds(kinds: list[str]) -> list[str]:
    """Collapse runs of the same kind so a step reads as one line."""
    out: list[str] = []
    for k in kinds:
        if not out or out[-1] != k:
            out.append(k)
    return out


async def test_f01_is_diagnosed_within_five_probes_with_the_right_event_sequence():
    cred = {"selectivity": 1.0, "robustness": 1.0, "headroom": 1.0, "kit": 1.0}
    outcome, sink, members, bench = await debug(F01, credibility=cred, pin_hints={"bpf3_out": "U1 pin 8 (output C)"})
    assert outcome.status == "diagnosed" and outcome.probes_used <= 5
    lead = outcome.leading_hypothesis
    assert lead is not None and (lead.fault_kind, lead.location, lead.agent) == ("value_wrong", "bpf3.R2", "selectivity")
    assert lead.status == "diagnosed" and outcome.beliefs[-1].posteriors[lead.id] >= 0.85
    diagnosed = sink.of("Diagnosed")
    assert diagnosed == [{"hypothesis_id": lead.id, "posterior": pytest.approx(outcome.beliefs[-1].posteriors[lead.id])}]
    # hypotheses: five agents + h0, priors ∝ credibility * base rate
    submitted = sink.of("HypothesisSubmitted")[0]["hypotheses"]
    assert len(submitted) == 6 and sum(h["prior"] for h in submitted) == pytest.approx(1.0)
    h0 = next(h for h in submitted if h["id"] == H0_ID)
    weight = sum(BASE_RATES[h["fault_kind"]] for h in submitted)
    assert h0["prior"] == pytest.approx(BASE_RATES["no_fault"] / weight) and h0["agent"] == "protocol"
    # event sequence
    kinds = step_kinds(sink.kinds)
    assert kinds[:3] == ["PhaseStarted", "HypothesisSubmitted", "BeliefUpdated"]
    step = ["ProbeOptionsComputed", "BidSubmitted", "ProbeRequested", "MeasurementRecorded", "BeliefUpdated", "AgentUpdated"]
    assert kinds[3:9] == step and kinds[-1] == "Diagnosed"
    assert sink.count("BidSubmitted") == 5 * outcome.probes_used and sink.count("ProbeRequested") == outcome.probes_used
    assert sink.of("BeliefUpdated")[0]["belief"]["step"] == 0 and sink.of("BeliefUpdated")[1]["belief"]["step"] == 1
    # the EIG table is complete and sorted, the request carries predictions, bidders and plain instructions
    table = sink.of("ProbeOptionsComputed")[0]
    assert table["step"] == 1 and len(table["options"]) == 6 * 7
    eigs = [row["eig_bits"] for row in table["options"]]
    assert eigs == sorted(eigs, reverse=True) and eigs[0] > 0.5
    request = sink.of("ProbeRequested")[0]["probe_request"]
    assert request["step"] == 1 and set(request["bidders"]) == set(PHASE2_ROLES) and len(request["option"]["predictions"]) == 6
    assert request["option"]["node"] in request["instructions"] and "Vpp" in request["instructions"]
    hinted = [r["probe_request"] for r in sink.of("ProbeRequested") if r["probe_request"]["option"]["node"] == "bpf3_out"]
    assert all("U1 pin 8 (output C)" in r["instructions"] for r in hinted)
    # credibility: selectivity's hypothesis gained mass, the others lost
    assert cred["selectivity"] > 1.0 and all(cred[r] < 1.0 for r in ("robustness", "kit", "assembly", "headroom"))
    assert sink.of("AgentUpdated")[-1]["credibility"] == pytest.approx(cred)
    assert all(m.calls.count("update") == outcome.probes_used for m in members)
    assert bench.requests and all(r.step >= 1 for r in bench.requests)
    assert outcome.credibility == pytest.approx(cred)


async def test_budget_stops_at_eight_probes():
    async def predictor(design, mutation, stimulus):
        if mutation is None:
            vpp = 1.1
        elif mutation.target == "bpf1.R1":
            vpp = 1.0
        else:
            vpp = 1.2
        return {node: Prediction(vpp_mean=vpp, vpp_sigma=0.1, dc_mean=1.65, dc_sigma=0.01) for node in design.probe_nodes}

    members = make_members(
        ("selectivity", "kit"),
        selectivity={"hypotheses": [hyp("value_wrong", "bpf1.R1", {"op": "scale", "factor": 10})]},
        kit={"hypotheses": [hyp("value_wrong", "bpf2.R1", {"op": "scale", "factor": 10})]},
    )
    # every reading lands halfway between h0 (1.1) and bpf1.R1 (1.0): neither can win
    bench = TableBench(default=(1.05, 1.65))
    outcome, sink, _, _ = await debug(None, members, bench=bench, predictor=predictor, max_probes=8)
    assert outcome.status == "budget" and outcome.probes_used == 8
    esc = sink.of("Escalated")
    assert len(esc) == 1 and esc[0]["kind"] == "budget"
    assert esc[0]["payload"]["probes_used"] == 8 and esc[0]["payload"]["max_probes"] == 8
    assert sink.of("HumanDecided")[-1]["decision"]["kind"] == "stop"
    posts = outcome.beliefs[-1].posteriors
    assert all(p < 0.85 for p in posts.values()) and len(sink.of("ProbeOptionsComputed")) == 8
    assert all(row["eig_bits"] >= 0.05 for t in sink.of("ProbeOptionsComputed") for row in t["options"][:1])

    # "continue" buys one more probe each time
    gate = FakeGate(HumanDecision(kind="continue", payload={}), HumanDecision(kind="stop", payload={}))
    outcome, sink, _, _ = await debug(None, members, bench=TableBench(default=(1.05, 1.65)), predictor=predictor, gate=gate, max_probes=8)
    assert outcome.status == "budget" and outcome.probes_used == 9 and len(sink.of("Escalated")) == 2


async def test_continue_on_unidentifiable_does_not_lift_the_budget():
    """Review case: a replay policy that keeps going on low-EIG cards must not remove the 8-probe cap."""
    from test_escalations import TWIN_FAULT, TWINS

    members = make_members(PHASE2_ROLES, **{role: {"hypotheses": specs} for role, specs in TWINS.items()})
    gate = ReplayPolicyGate({"unidentifiable": "continue"})
    outcome, sink, _, _ = await debug(TWIN_FAULT, members, gate=gate, max_probes=8)
    assert outcome.status == "budget" and outcome.probes_used == 8
    assert [e["kind"] for e in sink.of("Escalated")][-1] == "budget"
    assert sink.count("BidSubmitted") == 5 * 8  # one bid round per probe, five members
    outcome, sink, _, _ = await debug(TWIN_FAULT, members, gate=ReplayPolicyGate({"unidentifiable": "continue", "budget": "continue"}), max_probes=3)
    assert outcome.status == "unidentifiable" and outcome.probes_used > 3, "an explicit budget policy may extend"


def _key_of(option: dict) -> str:
    stim = Stimulus.model_validate(option["stimulus"]) if option["stimulus"] else None
    return make_probe_key(option["node"], stim, AMP_MIN, AMP_MAX)


async def test_unreachable_probe_is_removed_and_the_search_continues():
    # the probe EIG picks first on this board (it follows the reference card's amplitudes)
    _, clear, _, _ = await debug(F01)
    first_key = _key_of(clear.of("ProbeRequested")[0]["probe_request"]["option"])
    first_node = first_key.split("@", 1)[0]
    design = await build_topology("3xMFB-Q5")
    bench = FakeBench(fake_inject(design, F01, "fault"), unreachable={first_key})
    outcome, sink, _, _ = await debug(F01, bench=bench)
    assert outcome.status == "diagnosed" and outcome.leading_hypothesis.location == "bpf3.R2"
    decided = [h["decision"] for h in sink.of("HumanDecided") if h["decision"]["kind"] == "probe_unreachable"]
    assert len(decided) == 1 and decided[0]["payload"]["node"] == first_node and decided[0]["payload"]["alternatives"]
    assert decided[0]["payload"]["probe_key"] == first_key and decided[0]["payload"]["request_id"]
    assert _key_of(sink.of("ProbeRequested")[0]["probe_request"]["option"]) == first_key
    taken = {
        make_probe_key(m["measurement"]["node"], Stimulus.model_validate(m["measurement"]["stimulus"]), AMP_MIN, AMP_MAX)
        for m in sink.of("MeasurementRecorded")
    }
    assert first_key not in taken and taken
    assert sink.count("ProbeRequested") == outcome.probes_used + 1
    # the unreachable probe fell through to the next one of the same ranking: one bid round per reading
    assert sink.count("BidSubmitted") == 5 * outcome.probes_used and sink.count("ProbeOptionsComputed") == outcome.probes_used

    # the whole node unreachable, one key at a time: bpf2_out probes fall through without new bids
    whole_node = {f"bpf2_out@{f:g}Hz/{a}" for f in (1500, 2000, 2500) for a in ("min", "max")} | {"bpf2_out@dc"}
    bench = FakeBench(fake_inject(design, F01, "fault"), unreachable=whole_node)
    outcome, sink, _, _ = await debug(F01, bench=bench)
    unreachable_bpf2 = [h for h in sink.of("HumanDecided") if h["decision"]["kind"] == "probe_unreachable"]
    assert unreachable_bpf2 and sink.count("ProbeOptionsComputed") <= outcome.probes_used + 1

    # a bench that says the node itself is out of reach (bare node name): every bpf2_out probe goes at once
    bench = FakeBench(fake_inject(design, F01, "fault"), unreachable_nodes={"bpf2_out"})
    outcome, sink, _, _ = await debug(F01, bench=bench)
    decided = [h["decision"] for h in sink.of("HumanDecided") if h["decision"]["kind"] == "probe_unreachable"]
    assert len(decided) == 1 and "bpf2_out cannot be reached" in decided[0]["payload"]["text"]
    later = [row["probe_key"] for t in sink.of("ProbeOptionsComputed")[1:] for row in t["options"]]
    assert not any(k.startswith("bpf2_out@") for k in later)
    assert all(r.option.node != "bpf2_out" for r in bench.requests)


async def test_agent_updates_can_withdraw_and_add_hypotheses():
    new_spec = hyp("value_wrong", "tia.Rf", {"op": "scale", "factor": 0.1}, "TIA resistor is a decade low")

    def kit_update(ctx):
        mine = [h.id for h in ctx.hypotheses if h.agent == "kit" and h.status == "active" and h.step == 0]
        return UpdateOut(statement="kit changes its mind", withdraw_hypothesis_ids=mine, new_hypotheses=[new_spec])

    def assembly_update(ctx):
        others = [h.id for h in ctx.hypotheses if h.agent == "selectivity"]
        return UpdateOut(statement="assembly tries to withdraw another agent's idea", withdraw_hypothesis_ids=others + ["ghost", H0_ID])

    members = council(kit={"update_fn": kit_update}, assembly={"update_fn": assembly_update})
    outcome, sink, _, _ = await debug(F01, members)
    assert outcome.status == "diagnosed"
    by_loc = {h.location: h for h in outcome.hypotheses}
    assert by_loc["bpf1.R1"].status == "withdrawn" and outcome.beliefs[-1].posteriors[by_loc["bpf1.R1"].id] == 0.0
    added = by_loc["tia.Rf"]
    assert added.agent == "kit" and added.step == 1 and 0 < added.prior < 0.5
    # scored on the reading already taken: tia.Rf x0.1 predicts nothing like the F01 board, so it starts dead
    after_add = [b["belief"]["posteriors"] for b in sink.of("BeliefUpdated") if added.id in b["belief"]["posteriors"]]
    assert after_add[0][added.id] < 1e-6
    submitted = sink.of("HypothesisSubmitted")
    assert len(submitted) >= 2 and submitted[1]["hypotheses"][0]["location"] == "tia.Rf"
    errors = [e["message"] for e in sink.of("Error") if e["where"] == "phase2.update"]
    assert any("not its hypothesis" in m for m in errors) and any("cannot withdraw 'ghost'" in m for m in errors)
    assert any("cannot withdraw 'h0'" in m for m in errors)
    beliefs = sink.of("BeliefUpdated")
    assert sum(1 for b in beliefs if b["belief"]["step"] == 1) == 2, "one Bayesian update, one after withdrawals"
    # the same spec proposed again later is a duplicate: no second copy
    assert sum(1 for h in outcome.hypotheses if h.location == "tia.Rf") == 1


async def test_hypothesis_not_in_design_is_withdrawn_and_sim_failures_are_uninformative():
    members = council(robustness={"hypotheses": [hyp("wrong_cap_decade", "bpf2.C1", {"op": "scale", "factor": 10})]})
    outcome, sink, _, _ = await debug(
        FaultMutation(op="scale", factor=10, target="bpf1.R1"), members, topology="2xMFB-Q3",
        predictor=ToyPredictor(fail_targets={"bpf2.C1"}),
    )
    by_loc = {h.location: h for h in outcome.hypotheses}
    assert by_loc["bpf3.R2"].status == "withdrawn", "no bpf3 in a 2-stage design"
    errors = [e["message"] for e in sink.of("Error") if e["where"] == "phase2.predict"]
    assert any("cannot be modelled" in m for m in errors) and any("uninformative" in m for m in errors)
    assert by_loc["bpf2.C1"].status in ("active", "withdrawn")
    assert outcome.status == "diagnosed" and outcome.leading_hypothesis.location == "bpf1.R1"


async def test_inbox_stop_unreachable_and_user_hypothesis():
    inbox = QueueInbox()
    inbox.push(HumanDecision(kind="probe_unreachable", payload={"probe_key": "det_out@dc"}))
    inbox.push(HumanDecision(kind="continue", payload={"hypothesis": hyp("short", "bpf1.C2", {"op": "set", "value": 1e-3}).model_dump()}))
    inbox.push(HumanDecision(kind="continue", payload={"hypothesis": {"fault_kind": "short"}}))
    inbox.push(HumanDecision(kind="accept_fix", payload={}))

    def stop_after_first(ctx):
        inbox.push(HumanDecision(kind="stop", payload={}))
        return UpdateOut(statement="kit: stop please")

    members = council(kit={"update_fn": stop_after_first})
    outcome, sink, _, _ = await debug(F01, members, inbox=inbox)
    assert outcome.status == "stopped" and outcome.probes_used == 1
    assert outcome.leading_hypothesis is not None
    kinds = [h["decision"]["kind"] for h in sink.of("HumanDecided")]
    assert kinds == ["probe_unreachable", "continue", "continue", "stop"]
    assert any(h.agent == "user" and h.location == "bpf1.C2" for h in outcome.hypotheses)
    assert any("not valid" in e["message"] for e in sink.of("Error"))
    assert any("no escalation is pending" in e["message"] for e in sink.of("Error"))
    assert "det_out@dc" not in {row["probe_key"] for row in sink.of("ProbeOptionsComputed")[0]["options"]}


async def test_inbox_unreachable_normalizes_keys_and_takes_nodes():
    inbox = QueueInbox()
    inbox.push(HumanDecision(kind="probe_unreachable", payload={"probe_key": "BPF3_OUT@2000hz/MAX"}))
    inbox.push(HumanDecision(kind="probe_unreachable", payload={"node": "TIA_OUT"}))
    inbox.push(HumanDecision(kind="probe_unreachable", payload={"probe_key": "banana"}))
    inbox.push(HumanDecision(kind="probe_unreachable", payload={}))
    outcome, sink, _, _ = await debug(F01, inbox=inbox)
    first = {row["probe_key"] for row in sink.of("ProbeOptionsComputed")[0]["options"]}
    assert "bpf3_out@2000Hz/max" not in first and not any(k.startswith("tia_out@") for k in first)
    errors = [e["message"] for e in sink.of("Error") if e["where"] == "phase2.inbox"]
    assert any("malformed probe key" in m for m in errors) and any("names no probe_key" in m for m in errors)


async def test_agreeing_agents_cannot_diagnose_a_wrong_hypothesis_without_a_probe():
    """Review case: four agents propose the same wrong fault. Agreement adds no prior mass (max, not sum,
    of the proposers' credibility) and Diagnosed needs at least one reading, so the board gets probed."""
    wrong = [hyp("value_wrong", "bpf3.R2", {"op": "scale", "factor": 0.1})]
    truth = [hyp("open", "bpf2.R3", {"op": "set", "value": 1e12})]
    members = council(**{r: {"hypotheses": wrong} for r in ("selectivity", "robustness", "headroom", "kit")}, assembly={"hypotheses": truth})
    outcome, sink, _, _ = await debug(FaultMutation(op="set", value=1e12, target="bpf2.R3"), members)
    assert outcome.probes_used >= 1
    assert sink.kinds.index("ProbeRequested") < sink.kinds.index("Diagnosed")
    assert outcome.status == "diagnosed" and outcome.leading_hypothesis.location == "bpf2.R3"
    prior = sink.of("HypothesisSubmitted")[0]["hypotheses"]
    wrong_prior = next(h["prior"] for h in prior if h["location"] == "bpf3.R2")
    assert wrong_prior < 0.85


async def test_a_confident_prior_still_needs_evidence():
    """One hypothesis with a crushing prior: still probed before Diagnosed, and no low-EIG escalation while
    it sits above the threshold."""
    members = make_members(("selectivity",), selectivity={"hypotheses": HYPS["selectivity"]})
    rates = {"value_wrong": 1.0, "no_fault": 0.01}
    design = await build_topology("3xMFB-Q5")
    sink = FakeSink()
    outcome = await run_phase2(
        load_requirement("beacon_2khz"), design, members, sink, FakeGate(),
        predictor=ToyPredictor(), bench=FakeBench(fake_inject(design, F01, "fault")), base_rates=rates,
    )
    assert outcome.status == "diagnosed" and outcome.probes_used >= 1 and not sink.of("Escalated")


async def test_no_fault_board_is_not_diagnosed_as_a_fault():
    """Review case (SPEC 20.1 false alarms): on a fault-free board readings match nominal; h0 must not lose
    to a hypothesis that merely predicts nominal at the probed node."""
    outcome, sink, _, _ = await debug(None)
    assert outcome.status != "diagnosed"
    assert outcome.leading_hypothesis.id == H0_ID
    assert outcome.beliefs[-1].posteriors[H0_ID] >= 0.85


async def test_user_hypothesis_is_scored_on_the_readings_already_taken():
    """Review case: a hypothesis suggested after a reading it explains starts high; one the reading refutes
    starts near zero instead of costing a probe to rule out."""
    from test_escalations import FAR, FAR_FAULT

    right = hyp("value_wrong", "tia.Rf", {"op": "scale", "factor": 1e-6}, "TIA resistor six decades low")
    wrong = hyp("value_wrong", "gain.Rf", {"op": "scale", "factor": 10}, "gain resistor a decade high")
    for spec, expect_high in ((right, True), (wrong, False)):
        gate = FakeGate(HumanDecision(kind="continue", payload={"hypothesis": spec.model_dump()}))
        members = make_members(PHASE2_ROLES, **{role: {"hypotheses": specs} for role, specs in FAR.items()})
        outcome, sink, _, _ = await debug(FAR_FAULT, members, gate=gate, max_probes=8)
        added = next(h for h in outcome.hypotheses if h.agent == "user")
        first_belief = next(b["belief"]["posteriors"] for b in sink.of("BeliefUpdated") if added.id in b["belief"]["posteriors"])
        if expect_high:
            assert first_belief[added.id] > 0.85 and outcome.status == "diagnosed" and outcome.probes_used == 1
        else:
            assert first_belief[added.id] < 1e-6


async def test_non_finite_reading_is_ignored():
    class NanBench(TableBench):
        async def measure(self, request):
            await super().measure(request)
            return ProbeResult(request_id=request.id, vpp=math.nan, dc=1.65, source="replay", confirmed_by_user=True)

    members = make_members(("selectivity", "kit"), selectivity={"hypotheses": HYPS["selectivity"]}, kit={"hypotheses": HYPS["kit"]})
    outcome, sink, _, _ = await debug(F01, members, bench=NanBench(default=(None, None)), max_probes=1)
    assert outcome.probes[0].result.vpp is None and outcome.probes[0].result.dc == 1.65
    assert any("non-finite vpp" in e["message"] for e in sink.of("Error"))
    assert all(math.isfinite(v) for v in outcome.beliefs[-1].posteriors.values())


async def test_malformed_bid_is_logged_and_bids_are_recorded():
    members = council(kit={"bid_fn": lambda ctx: "banana"}, assembly={"bid_fn": lambda ctx: "TIA_OUT@2000HZ/MAX"})
    outcome, sink, _, _ = await debug(F01, members)
    assert outcome.status == "diagnosed"
    first_step = [b for b in sink.of("BidSubmitted") if b["step"] == 1]
    assert {b["agent"] for b in first_step} == {"selectivity", "robustness", "headroom", "assembly"}
    assert next(b for b in first_step if b["agent"] == "assembly")["preferred_probe"] == "tia_out@2000Hz/max"
    assert any(e["where"] == "phase2.bid" and e["agent"] == "kit" for e in sink.of("Error"))


async def test_an_empty_or_unconfirmed_result_never_counts_as_a_probe():
    """Review case: a blank submission used to burn one of the eight probes. Now it is asked once more, then
    the probe goes off the menu; the budget is untouched. SPEC 18: an unconfirmed reading does not count."""
    members = make_members(("selectivity", "kit"), selectivity={"hypotheses": HYPS["selectivity"]}, kit={"hypotheses": HYPS["kit"]})
    outcome, sink, _, bench = await debug(F01, members, bench=TableBench(default=(None, None)), max_probes=2)
    assert outcome.status == "unidentifiable" and outcome.probes_used == 0, "every probe went off the menu, none counted"
    assert sink.count("MeasurementRecorded") == 0 and not any(e["kind"] == "budget" for e in sink.of("Escalated"))
    menu = len(sink.of("ProbeOptionsComputed")[0]["options"])
    assert sink.count("ProbeRequested") == 2 * menu, "each probe asked twice"
    blanks = [e["message"] for e in sink.of("Error") if e["where"] == "phase2.measure"]
    assert any("no reading was entered" in m and "asked again" in m for m in blanks)
    assert any("taken off the menu" in m for m in blanks)
    assert outcome.beliefs[-1].posteriors == pytest.approx(outcome.beliefs[0].posteriors)

    # a blank first answer, then a real one: the probe counts once, with the real reading
    class BlankOnce(FakeBench):
        async def measure(self, request):
            result = await super().measure(request)
            if len(self.requests) == 1:
                return result.model_copy(update={"vpp": None, "dc": None})
            return result

    design = await build_topology("3xMFB-Q5")
    bench = BlankOnce(fake_inject(design, F01, "fault"))
    outcome, sink, _, _ = await debug(F01, bench=bench)
    assert outcome.status == "diagnosed" and outcome.probes_used <= 5
    first, second = (r["probe_request"] for r in sink.of("ProbeRequested")[:2])
    assert first["option"]["node"] == second["option"]["node"] and first["option"]["stimulus"] == second["option"]["stimulus"]
    assert first["step"] == second["step"] == 1 and sink.count("BidSubmitted") == 5 * outcome.probes_used

    class Unconfirmed(FakeBench):
        async def measure(self, request):
            return (await super().measure(request)).model_copy(update={"confirmed_by_user": False})

    outcome, sink, _, _ = await debug(F01, bench=Unconfirmed(fake_inject(design, F01, "fault")), max_probes=3)
    assert outcome.probes_used == 0 and sink.count("MeasurementRecorded") == 0
    assert any("not confirmed" in e["message"] for e in sink.of("Error"))


async def test_members_without_hypotheses_abstain_and_h0_leads():
    members = make_members(("selectivity", "kit"))  # no hypotheses at all
    outcome, sink, _, _ = await debug(None, members)
    assert outcome.status == "unmodeled" and outcome.leading_hypothesis.id == H0_ID
    assert sum(1 for e in sink.of("Error") if e["where"] == "phase2.hypothesize") == 2
    assert sink.of("HypothesisSubmitted")[0]["hypotheses"][0]["id"] == H0_ID


async def test_every_ranked_probe_unreachable_in_one_step():
    """One bid round, the whole ranking falls through; the next step sees an empty menu."""
    design = await build_topology("3xMFB-Q5")
    bench = FakeBench(fake_inject(design, F01, "fault"), unreachable_nodes=set(design.probe_nodes))
    outcome, sink, _, _ = await debug(F01, bench=bench)
    assert outcome.status == "unidentifiable" and outcome.probes_used == 0
    assert sink.count("ProbeOptionsComputed") == 1 and sink.count("BidSubmitted") == 5
    assert sink.count("ProbeRequested") == len(design.probe_nodes), "one request per node, then the node is gone"


async def test_mid_debug_hypothesis_outside_the_design_is_recorded_withdrawn():
    ghost = hyp("value_wrong", "bpf9.R1", {"op": "scale", "factor": 10}, "a stage this board does not have")
    members = council(kit={"update_fn": lambda ctx: UpdateOut(statement="what about bpf9?", new_hypotheses=[ghost])})
    outcome, sink, _, _ = await debug(F01, members)
    recorded = [h for e in sink.of("HypothesisSubmitted") for h in e["hypotheses"] if h["location"] == "bpf9.R1"]
    assert recorded and recorded[0]["status"] == "withdrawn"
    assert any("cannot be modelled" in e["message"] for e in sink.of("Error"))
    assert outcome.status == "diagnosed" and outcome.leading_hypothesis.location == "bpf3.R2"


async def test_non_finite_predictions_are_uninformative():
    toy = ToyPredictor()

    async def predictor(design, mutation, stimulus):
        table = await toy(design, mutation, stimulus)
        if mutation is not None and mutation.target == "bpf2.C1":
            table["bpf2_out"] = Prediction.model_construct(vpp_mean=math.nan, vpp_sigma=0.1, dc_mean=1.65, dc_sigma=0.01)
        return table

    outcome, sink, _, _ = await debug(F01, predictor=predictor)
    assert any("non-finite prediction" in e["message"] for e in sink.of("Error"))
    assert outcome.status == "diagnosed" and all(math.isfinite(v) for b in outcome.beliefs for v in b.posteriors.values())


# --- review round 2 --------------------------------------------------------------------------------------------


async def test_a_hypothesis_whose_mutation_does_not_fit_is_withdrawn_not_a_crash():
    """Review case: the real injector raises ValueError for a location written as a component ref or a
    mutation that does not fit its location; phase 2 used to crash. Now the hypothesis is withdrawn."""
    toy = ToyPredictor()

    async def strict(design, mutation, stimulus):
        if mutation is not None and mutation.target == "bpf2.C1":
            raise ValueError("bpf2.C1 takes set_param vref")  # what app.spice.faults.inject says for a misfit
        return await toy(design, mutation, stimulus)

    outcome, sink, _, _ = await debug(F01, predictor=strict)
    by_loc = {h.location: h for h in outcome.hypotheses}
    assert by_loc["bpf2.C1"].status == "withdrawn"
    assert any("cannot be modelled" in e["message"] and "takes set_param" in e["message"] for e in sink.of("Error"))
    assert outcome.status == "diagnosed" and outcome.leading_hypothesis.location == "bpf3.R2"


async def test_a_hypothesis_written_as_a_component_ref_with_the_real_injector():
    """The same with app.spice.faults.inject itself on a real seed (the toy model reads the injected board, so
    nothing is simulated)."""
    from app.circuits.seeds import seeded_designs
    from app.spice.faults import inject

    req = load_requirement("beacon_2khz")
    design = next(d for d in seeded_designs(req) if d.topology_label == "3xMFB-Q5")

    async def injecting(d, mutation, stimulus):
        board = inject(d, mutation) if mutation is not None and not mutation.is_no_op else d
        return toy_predictions(board, stimulus)

    ref = hyp("value_wrong", "R_bpf1_R1", {"op": "scale", "factor": 10}, "R_bpf1_R1 a decade high")
    vref = hyp("missing_vref", "bpf1.vref", {"op": "scale", "factor": 0.0}, "bpf1 reference pin floating")
    members = make_members(
        ("selectivity", "kit", "assembly"),
        selectivity={"hypotheses": HYPS["selectivity"]},
        kit={"hypotheses": [ref]},
        assembly={"hypotheses": [vref]},
    )
    sink = FakeSink()
    outcome = await run_phase2(
        req, design, members, sink, FakeGate(), predictor=injecting, bench=FakeBench(inject(design, F01)), base_rates=BASE_RATES
    )
    by_loc = {h.location: h for h in outcome.hypotheses}
    assert by_loc["R_bpf1_R1"].status == "withdrawn" and by_loc["bpf1.vref"].status == "withdrawn"
    messages = [e["message"] for e in sink.of("Error") if e["where"] == "phase2.predict"]
    assert any("must be 'stage.role'" in m for m in messages) and any("takes set_param vref" in m for m in messages)
    assert outcome.status == "diagnosed" and outcome.leading_hypothesis.location == "bpf3.R2"


async def test_acceptance_readings_are_evidence_and_leave_the_menu():
    """Review case: the acceptance readings that started phase 2 are on this board; they must not be
    re-measured with the scarce probe budget, and they inform the first beliefs."""
    from app.protocol.acceptance import probe_key_for, run_acceptance

    req = load_requirement("beacon_2khz")
    design = await build_topology("3xMFB-Q5")
    board = fake_inject(design, F01, "fault")
    accept_sink = FakeSink()
    acceptance = await run_acceptance(design, req, predictor=ToyPredictor(), bench=FakeBench(board, seed=5), sink=accept_sink)
    assert acceptance.mismatches
    accepted = {probe_key_for(p.option, req) for p in acceptance.probes}
    sink = FakeSink()
    members = council()
    outcome = await run_phase2(
        req, design, members, sink, FakeGate(), predictor=ToyPredictor(), bench=FakeBench(board, seed=6),
        base_rates=BASE_RATES, acceptance=acceptance,
    )
    assert outcome.status == "diagnosed" and outcome.leading_hypothesis.location == "bpf3.R2"
    taken = {_key_of(e.request.option.model_dump(mode="json")) for e in outcome.probes}
    assert not taken & accepted, "no acceptance probe is measured again"
    offered = {row["probe_key"] for t in sink.of("ProbeOptionsComputed") for row in t["options"]}
    assert not offered & accepted
    assert len(outcome.acceptance) == len(acceptance.probes) and outcome.probes_used <= 2
    step0 = [b["belief"] for b in sink.of("BeliefUpdated") if b["belief"]["step"] == 0]
    assert len(step0) == 2 and step0[1]["posteriors"] != pytest.approx(step0[0]["posteriors"]), "priors, then the evidence"
    lead = outcome.leading_hypothesis.id
    assert step0[1]["posteriors"][lead] > step0[0]["posteriors"][lead]
    # the agents were told about the mismatches without passing them separately
    assert members[0].contexts["hypothesize"][0].mismatches == acceptance.mismatches


async def test_a_refuted_hypothesis_cannot_come_back():
    """Review case: the human refuted a hypothesis with a physical check; an agent re-proposing it used to
    create a fresh active one. Agents also see withdrawn hypotheses in their context now."""
    from app.protocol.interfaces import NoopInbox, NoopRunControl
    from app.protocol.phase2 import Phase2

    design = await build_topology("3xMFB-Q5")
    members = council()
    sink = FakeSink()
    phase = Phase2(
        load_requirement("beacon_2khz"), design, members, sink, FakeGate(), predictor=ToyPredictor(),
        bench=FakeBench(fake_inject(design, F01, "fault")), base_rates=BASE_RATES, credibility={}, mismatches=[],
        pin_hints=None, max_probes=8, control=NoopRunControl(), inbox=NoopInbox(), seed=0, n_eig_samples=100,
        prior_attempts=[], acceptance=None,
    )
    await phase._hypothesize(initial=True)
    phase._emit_belief(0)
    by_loc = {h.location: h for h in phase.hyps.values()}
    target = by_loc["bpf1.R1"]
    assert phase._apply_confirmation(HumanDecision(kind="continue", payload={"refuted_hypothesis_ids": [target.id]}))
    added = await phase._add_hypotheses([("robustness", HYPS["kit"][0])], step=1)
    assert added == [] and target.status == "withdrawn" and phase.post[target.id] == 0.0
    assert sum(1 for h in phase.hyps.values() if h.location == "bpf1.R1") == 1
    assert any("again; dropped" in e["message"] and "refuted" in e["message"] for e in sink.of("Error"))
    # the agents' next hypothesize context lists it, withdrawn
    await phase._hypothesize(initial=False)
    ctx = members[0].contexts["hypothesize"][-1]
    assert any(h.id == target.id and h.status == "withdrawn" for h in ctx.existing_hypotheses)


async def test_a_co_proposer_withdrawal_drops_only_its_own_support():
    shared = [hyp("value_wrong", "bpf3.R2", {"op": "scale", "factor": 0.1}, "BPF3 R2 is a decade low")]

    def kit_lets_go(ctx):
        mine = [h.id for h in ctx.hypotheses if h.location == "bpf3.R2"]
        return UpdateOut(statement="kit is no longer sure", withdraw_hypothesis_ids=mine)

    members = council(kit={"hypotheses": shared, "update_fn": kit_lets_go})
    outcome, sink, _, _ = await debug(F01, members)
    lead = outcome.leading_hypothesis
    assert outcome.status == "diagnosed" and lead.location == "bpf3.R2" and lead.status == "diagnosed"
    kit_updates = [u["update"] for u in sink.of("AgentUpdated") if u["agent"] == "kit"]
    assert kit_updates and all(u["withdraw_hypothesis_ids"] == [] for u in kit_updates), "the fold must not withdraw it"

    # the last proposer letting go withdraws it; when the agents hypothesize again it can come back
    def sel_lets_go(ctx):
        mine = [h.id for h in ctx.hypotheses if h.location == "bpf3.R2" and h.status == "active"]
        return UpdateOut(statement="selectivity changes its mind", withdraw_hypothesis_ids=mine if ctx.probe_request.step == 1 else [])

    members = council(selectivity={"update_fn": sel_lets_go})
    outcome, sink, _, _ = await debug(F01, members, gate=FakeGate(HumanDecision(kind="continue", payload={})))
    sel_updates = [u["update"] for u in sink.of("AgentUpdated") if u["agent"] == "selectivity"]
    assert len(sel_updates[0]["withdraw_hypothesis_ids"]) == 1
    revived = [h for e in sink.of("HypothesisSubmitted")[1:] for h in e["hypotheses"] if h["location"] == "bpf3.R2"]
    assert revived and revived[0]["status"] == "active"
    assert sum(1 for h in outcome.hypotheses if h.location == "bpf3.R2") == 1
    assert outcome.status == "diagnosed" and outcome.leading_hypothesis.location == "bpf3.R2"


async def test_unmodeled_before_any_reading_says_why():
    members = make_members(("selectivity", "kit"))  # nobody has a hypothesis
    outcome, sink, _, _ = await debug(None, members)
    text = sink.of("Escalated")[0]["payload"]["text"]
    assert outcome.status == "unmodeled" and outcome.probes_used == 0
    assert "No hypothesis that fits this design" in text and "do not match" not in text
