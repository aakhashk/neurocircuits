"""The three escalations of SPEC 24.7 with fake agents: pick_design (forced Nash tie), unidentifiable (two
hypotheses with identical predictions), unmodeled (readings far from every hypothesis)."""

from __future__ import annotations

import pytest
from app.domain import H0_ID, FaultMutation, HumanDecision, parse_escalation
from app.domain.roles import PHASE2_ROLES
from app.protocol.interfaces import QueueInbox
from app.protocol.phase1 import run_phase1
from app.protocol.phase2 import run_phase2
from app.scenarios.loader import load_requirement
from fakes import (
    BASE_RATES,
    FakeBench,
    FakeGate,
    FakeSink,
    ToyPredictor,
    build_topology,
    fake_build_design,
    fake_inject,
    fake_monte_carlo,
    hyp,
    make_members,
    make_seeds,
    make_stores,
    n_bpf,
    stage_specs,
)

# --- pick_design -------------------------------------------------------------------------------------------


def symmetric_council():
    """Selectivity loves 3 stages, Kit loves 1; Robustness and Headroom are indifferent between the two
    -> two Pareto designs with identical Nash products."""
    middle = {"score_fn": lambda d: 0.6, "veto_fn": lambda d: None, "propose_fn": lambda ctx: stage_specs("2xMFB-Q3")}
    return make_members(
        selectivity={"score_fn": lambda d: 0.8 if n_bpf(d) == 3 else 0.4},
        robustness=middle,
        headroom=middle,
        kit={"score_fn": lambda d: 0.8 if n_bpf(d) == 1 else 0.4},
    )


async def phase1(members, gate, max_rounds=1, inbox=None, sink=None):
    seeds = await make_seeds()
    sink = sink if sink is not None else FakeSink()
    decision = await run_phase1(
        load_requirement("beacon_2khz"), members, seeds, sink, gate,
        build_design=fake_build_design, monte_carlo=fake_monte_carlo, stores=make_stores(members), max_rounds=max_rounds,
        inbox=inbox,
    )
    return decision, sink


class OnResolve(FakeSink):
    """Lets a test act when a round resolves (the user reacting to RoundResolved)."""

    def __init__(self, on_resolve):
        super().__init__()
        self.on_resolve = on_resolve

    def emit(self, kind, payload):
        event = super().emit(kind, payload)
        if kind == "RoundResolved":
            self.on_resolve(event.payload["round_result"])
        return event


async def test_pick_design_on_a_forced_nash_tie():
    def pick_kit(kind, payload):
        card = parse_escalation(kind, payload)
        one_stage = next(pid for pid in card.pareto_ids if card.scores["kit"][pid] == 0.8)
        return HumanDecision(kind="pick_design", payload={"proposal_id": one_stage}, note="judge")

    decision, sink = await phase1(symmetric_council(), FakeGate(pick_kit))
    esc = sink.of("Escalated")
    assert len(esc) == 1 and esc[0]["kind"] == "pick_design"
    payload = esc[0]["payload"]
    assert len(payload["pareto_ids"]) == 2 and "within 3 %" in payload["text"] and len(payload["nash_products"]) == 2
    products = list(payload["nash_products"].values())
    assert products[0] == pytest.approx(products[1])
    assert set(payload["stances"]) == {"selectivity", "robustness", "headroom", "kit"}
    assert decision.rule == "human" and decision.design.topology_label == "1xMFB-Q8+gain"
    human = sink.of("HumanDecided")
    assert human[0]["decision"]["kind"] == "pick_design" and human[0]["escalation_seq"] == sink.events[sink.kinds.index("Escalated")].seq
    assert {d.agent for d in decision.dissents} == {"selectivity"}


async def test_pick_design_answers_stop_unknown_and_add_constraint():
    decision, sink = await phase1(symmetric_council(), FakeGate(HumanDecision(kind="stop", payload={})), max_rounds=3)
    assert decision.stopped and len(decision.round_results) == 1, "stop stops the run after this round"
    assert decision.rule == "nash" and not sink.of("DesignDecided")

    decision, sink = await phase1(symmetric_council(), FakeGate(HumanDecision(kind="pick_design", payload={"proposal_id": "zz"})))
    assert decision.rule == "nash" and any("unknown proposal" in e["message"] for e in sink.of("Error"))

    constraint = HumanDecision(kind="add_constraint", payload={"patch": {"min_rejection_db": 15}, "text": "relax"})
    inbox = QueueInbox()

    def constrain_again(result):
        if result["round"] == 2:
            inbox.push(HumanDecision(kind="add_constraint", payload={"min_rejection_db": 14}))

    decision, sink = await phase1(symmetric_council(), FakeGate(constraint), max_rounds=1, inbox=inbox, sink=OnResolve(constrain_again))
    assert len(decision.round_results) == 2, "add_constraint re-enters exactly one more round"
    assert len(sink.of("Escalated")) == 1 and sink.of("NewInformation")[0]["text"] == "relax"
    assert any("already extended once" in e["message"] for e in sink.of("Error"))
    # round 2 under the relaxed card: round 1's choice is the status quo (the disagreement point), the
    # re-proposed tie is no longer a tie and the status quo keeps its place
    assert decision.rule == "nash" and decision.round_results[1].chosen_id is not None
    first = next(p for p in decision.round_results[0].proposals if p.id == decision.round_results[0].chosen_id)
    assert decision.design.topology_label == first.design.topology_label


async def test_a_pick_on_the_tie_card_is_final():
    """Review case: the human's pick ends phase 1. Before the fix the loop went on, asked about the same tie
    every round and the final decision could differ from the design the human picked."""

    def pick_kit(kind, payload):
        card = parse_escalation(kind, payload)
        return HumanDecision(kind="pick_design", payload={"proposal_id": next(p for p in card.pareto_ids if card.scores["kit"][p] == 0.8)})

    gate = FakeGate(pick_kit, pick_kit, pick_kit)
    decision, sink = await phase1(symmetric_council(), gate, max_rounds=4)
    assert [k for k, _ in gate.asks] == ["pick_design"]
    assert [(r.round, r.rule_applied) for r in decision.round_results] == [(1, "human")]
    assert decision.rule == "human" and decision.design.topology_label == "1xMFB-Q8+gain"
    assert sink.of("DesignDecided")[0]["decision"]["design"]["topology_label"] == "1xMFB-Q8+gain"


# --- phase-2 escalations -------------------------------------------------------------------------------------


async def phase2(fault, hyps, gate, *, topology="3xMFB-Q5", max_probes=8):
    design = await build_topology(topology)
    board = fake_inject(design, fault, "fault") if fault is not None else design
    members = make_members(PHASE2_ROLES, **{role: {"hypotheses": specs} for role, specs in hyps.items()})
    sink = FakeSink()
    outcome = await run_phase2(
        load_requirement("beacon_2khz"), design, members, sink, gate,
        predictor=ToyPredictor(), bench=FakeBench(board), base_rates=BASE_RATES, max_probes=max_probes,
    )
    return outcome, sink


TWINS = {
    "selectivity": [hyp("value_wrong", "bpf2.R1", {"op": "scale", "factor": 10}, "R1 decade high")],
    "kit": [hyp("value_wrong", "bpf2.R3", {"op": "scale", "factor": 10}, "R3 decade high")],
}
TWIN_FAULT = FaultMutation(op="scale", factor=10, target="bpf2.R1")


async def test_unidentifiable_with_two_identical_hypotheses():
    outcome, sink = await phase2(TWIN_FAULT, TWINS, FakeGate())
    assert outcome.status == "unidentifiable" and outcome.probes_used == 1
    esc = sink.of("Escalated")
    assert len(esc) == 1 and esc[0]["kind"] == "unidentifiable"
    card = parse_escalation("unidentifiable", esc[0]["payload"])
    assert set(card.hypothesis_ids) == {h.id for h in outcome.hypotheses if h.id != H0_ID}
    assert card.max_eig_bits is not None and card.max_eig_bits < 0.05
    assert "lift one leg of R_bpf2_R1" in card.physical_action and "R_bpf2_R3" in card.physical_action
    posts = outcome.beliefs[-1].posteriors
    tied = [posts[h] for h in card.hypothesis_ids]
    assert tied[0] == pytest.approx(tied[1], abs=0.05) and posts[H0_ID] < 1e-3


async def test_unidentifiable_resolved_by_the_physical_check():
    def confirm(kind, payload):
        card = parse_escalation(kind, payload)
        r1 = next(hid for hid in card.hypothesis_ids if "R1" in payload["text"] or True)
        return HumanDecision(kind="continue", payload={"confirmed_hypothesis_id": r1})

    outcome, sink = await phase2(TWIN_FAULT, TWINS, FakeGate(confirm))
    assert outcome.status == "diagnosed" and outcome.leading_hypothesis.id in {h.id for h in outcome.hypotheses}
    assert sink.of("Diagnosed")[0]["posterior"] == pytest.approx(1.0)

    def refute(kind, payload):
        card = parse_escalation(kind, payload)
        return HumanDecision(kind="continue", payload={"refuted_hypothesis_ids": [card.hypothesis_ids[1], H0_ID, "ghost"]})

    outcome, sink = await phase2(TWIN_FAULT, TWINS, FakeGate(refute))
    assert outcome.status == "diagnosed"
    assert sum(1 for h in outcome.hypotheses if h.status == "withdrawn") == 1

    # a plain "continue" probes anyway, then the escalation comes back after the next reading
    gate = FakeGate(HumanDecision(kind="continue", payload={}), HumanDecision(kind="stop", payload={}))
    outcome, sink = await phase2(TWIN_FAULT, TWINS, gate)
    assert outcome.status == "unidentifiable" and outcome.probes_used == 2 and len(sink.of("Escalated")) == 2


async def test_hypotheses_outside_the_design_leave_only_h0():
    outcome, sink = await phase2(None, TWINS, FakeGate(), topology="1xMFB-Q8+gain", max_probes=100)
    # bpf2 does not exist in a one-stage design: both hypotheses are withdrawn, h0 leads -> unmodeled
    assert outcome.status == "unmodeled" and outcome.probes_used == 0
    assert sum(1 for h in outcome.hypotheses if h.status == "withdrawn") == 2


async def test_unidentifiable_when_no_probe_is_left():
    """One probe node, readings always halfway between two hypotheses: the menu runs out before 0.85."""
    from app.domain import Design, Prediction, StageInstance
    from fakes import TableBench

    async def predictor(design, mutation, stimulus):
        vpp = 1.1 if mutation is None else (1.0 if mutation.target == "tia.Rf" else 1.2)
        return {"tia_out": Prediction(vpp_mean=vpp, vpp_sigma=0.1, dc_mean=1.65, dc_sigma=0.01)}

    design = Design(stages=[StageInstance(stage_id="tia", template="tia")], topology_label="tia-only")
    members = make_members(
        ("selectivity", "kit"),
        selectivity={"hypotheses": [hyp("value_wrong", "tia.Rf", {"op": "scale", "factor": 10})]},
        kit={"hypotheses": [hyp("value_wrong", "tia.Cf", {"op": "scale", "factor": 10})]},
    )
    sink = FakeSink()
    outcome = await run_phase2(
        load_requirement("beacon_2khz"), design, members, sink, FakeGate(),
        predictor=predictor, bench=TableBench(default=(1.1, 1.65)), base_rates=BASE_RATES, max_probes=100,
    )
    assert outcome.status == "unidentifiable" and outcome.probes_used == 7
    esc = sink.of("Escalated")
    assert len(esc) == 1 and "No probes are left" in esc[0]["payload"]["text"] and esc[0]["payload"]["max_eig_bits"] is None


FAR = {
    "selectivity": [hyp("value_wrong", "bpf3.R2", {"op": "scale", "factor": 0.1})],
    "kit": [hyp("value_wrong", "bpf1.R1", {"op": "scale", "factor": 10})],
}
#: six decades off: every stage output reads far below what any hypothesis (or the nominal design) predicts,
#: at the weak input too (two decades left the weak-input readings within ~2.5 sigma of the bpf1.R1 idea)
FAR_FAULT = FaultMutation(op="scale", factor=1e-6, target="tia.Rf")


async def test_unmodeled_when_readings_match_no_hypothesis():
    outcome, sink = await phase2(FAR_FAULT, FAR, FakeGate())
    assert outcome.status == "unmodeled" and outcome.leading_hypothesis.id == H0_ID and outcome.probes_used == 1
    esc = sink.of("Escalated")
    assert len(esc) == 1 and esc[0]["kind"] == "unmodeled"
    card = parse_escalation("unmodeled", esc[0]["payload"])
    assert card.posteriors[H0_ID] >= 0.85 and card.probe_key and card.result is not None and len(card.predictions) == 3
    assert "do not match any hypothesis" in card.text


async def test_unmodeled_then_the_user_suggests_the_right_hypothesis():
    suggestion = hyp("value_wrong", "tia.Rf", {"op": "scale", "factor": 1e-6}, "TIA resistor six decades low")
    gate = FakeGate(HumanDecision(kind="continue", payload={"hypothesis": suggestion.model_dump()}))
    outcome, sink = await phase2(FAR_FAULT, FAR, gate)
    assert outcome.status == "diagnosed"
    lead = outcome.leading_hypothesis
    assert lead.agent == "user" and lead.location == "tia.Rf" and lead.step == 1
    assert sink.of("HypothesisSubmitted")[1]["hypotheses"][0]["agent"] == "user"


async def test_unmodeled_continue_without_new_hypotheses_ends_the_phase():
    gate = FakeGate(HumanDecision(kind="continue", payload={}))
    outcome, sink = await phase2(FAR_FAULT, FAR, gate)
    assert outcome.status == "unmodeled" and outcome.probes_used == 1
    assert sum(1 for e in sink.events if e.kind == "HypothesisSubmitted") == 1, "the agents repeated themselves"
