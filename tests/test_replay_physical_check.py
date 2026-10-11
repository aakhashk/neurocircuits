"""The replay policy's ``unidentifiable: physical_check`` rule (docs/decisions.md "Demo fault selection and
replay physical check"): the gate knows the fault injected into the replay bench and answers the separating
check on an unidentifiable card as a truthful bench technician would, through the ``confirmed_hypothesis_id`` /
``refuted_hypothesis_ids`` payload phase 2 already applies for a human's physical check."""

from __future__ import annotations

import pytest
from app.domain import H0_ID, FaultMutation, ReplayPolicy, parse_escalation
from app.domain.human import DEFAULT_REPLAY_POLICY, PhysicalCheck, UnidentifiableEscalation
from app.domain.roles import PHASE2_ROLES
from app.protocol.interfaces import ReplayPolicyGate
from app.protocol.phase2 import run_phase2
from app.scenarios.loader import load_requirement, load_scenario
from fakes import (
    BASE_RATES,
    FakeBench,
    FakeSink,
    ToyPredictor,
    build_topology,
    fake_inject,
    hyp,
    make_members,
)

#: two hypotheses the toy model cannot tell apart: R1 and R3 of one MFB stage a decade high
TWINS = {
    "selectivity": [hyp("value_wrong", "bpf2.R1", {"op": "scale", "factor": 10}, "R1 decade high")],
    "kit": [hyp("value_wrong", "bpf2.R3", {"op": "scale", "factor": 10}, "R3 decade high")],
}


def card(*checks: tuple[str, str, str]) -> dict:
    return UnidentifiableEscalation(
        step=1,
        hypothesis_ids=[hid for hid, _, _ in checks],
        physical_action="; or ".join(f"lift {loc}" for _, _, loc in checks),
        checks=[PhysicalCheck(hypothesis_id=hid, fault_kind=kind, location=loc, action=f"lift {loc}") for hid, kind, loc in checks],
    ).model_dump()


TIED = card(("h-r1", "value_wrong", "bpf2.R1"), ("h-c1", "wrong_cap_decade", "bpf2.C1"))


def test_physical_check_is_the_replay_default():
    assert ReplayPolicy().unidentifiable == "physical_check" == DEFAULT_REPLAY_POLICY["unidentifiable"]
    assert load_scenario("beacon-demo-01").replay_policy.unidentifiable == "physical_check"
    assert ReplayPolicy(unidentifiable="stop").unidentifiable == "stop"
    assert ReplayPolicy(unidentifiable="continue").unidentifiable == "continue"


async def test_gate_confirms_the_hypothesis_that_is_the_truth():
    gate = ReplayPolicyGate(truth=("value_wrong", "bpf2.R1"))
    d = await gate.ask("unidentifiable", TIED)
    assert d.kind == "continue" and d.payload["confirmed_hypothesis_id"] == "h-r1"
    assert "refuted_hypothesis_ids" not in d.payload
    assert "lift bpf2.R1" in d.payload["physical_check"] and "lift bpf2.C1" in d.payload["physical_check"]
    assert "value_wrong at bpf2.R1" in d.note and gate.decisions == [d]


async def test_gate_refutes_every_tied_hypothesis_when_none_is_the_truth():
    # same location, other kind: the part measures, but not as that hypothesis says
    for truth in (("open", "bpf2.R1"), ("supply_sag", "supply"), ("no_fault", "none")):
        d = await ReplayPolicyGate(truth=truth).ask("unidentifiable", TIED)
        assert d.kind == "continue" and d.payload["refuted_hypothesis_ids"] == ["h-r1", "h-c1"], truth
        assert "confirmed_hypothesis_id" not in d.payload and "as drawn" in d.note


async def test_gate_stops_without_a_truth_or_a_check():
    no_truth = await ReplayPolicyGate().ask("unidentifiable", TIED)
    assert no_truth.kind == "stop" and no_truth.payload == {"reason": "unidentifiable"} and "not known" in no_truth.note
    no_check = await ReplayPolicyGate(truth=("value_wrong", "bpf2.R1")).ask("unidentifiable", {"hypothesis_ids": ["a", "b"]})
    assert no_check.kind == "stop" and "no check" in no_check.note
    # the other rules and kinds are untouched
    stop = await ReplayPolicyGate({"unidentifiable": "stop"}, truth=("value_wrong", "bpf2.R1")).ask("unidentifiable", TIED)
    assert stop.kind == "stop" and stop.payload == {"reason": "unidentifiable"}
    cont = await ReplayPolicyGate({"unidentifiable": "continue"}, truth=("value_wrong", "bpf2.R1")).ask("unidentifiable", TIED)
    assert cont.kind == "continue" and cont.payload == {"escalation": "unidentifiable"}
    assert (await ReplayPolicyGate(truth=("value_wrong", "bpf2.R1")).ask("unmodeled", {})).kind == "stop"
    assert (await ReplayPolicyGate(truth=("value_wrong", "bpf2.R1")).ask("budget", TIED)).kind == "stop"


async def twin_debug(fault: FaultMutation, gate: ReplayPolicyGate):
    design = await build_topology("3xMFB-Q5")
    members = make_members(PHASE2_ROLES, **{role: {"hypotheses": specs} for role, specs in TWINS.items()})
    sink = FakeSink()
    outcome = await run_phase2(
        load_requirement("beacon_2khz"), design, members, sink, gate,
        predictor=ToyPredictor(), bench=FakeBench(fake_inject(design, fault, "fault")), base_rates=BASE_RATES,
    )
    return outcome, sink


@pytest.mark.parametrize("location", ["bpf2.R1", "bpf2.R3"])
async def test_phase2_reaches_the_diagnosis_through_the_physical_check(location):
    gate = ReplayPolicyGate(truth=("value_wrong", location))
    outcome, sink = await twin_debug(FaultMutation(op="scale", factor=10, target=location), gate)
    assert outcome.status == "diagnosed" and outcome.leading_hypothesis.location == location
    esc = sink.of("Escalated")
    assert [e["kind"] for e in esc] == ["unidentifiable"]
    shown = parse_escalation("unidentifiable", esc[0]["payload"])
    assert {(c.fault_kind, c.location) for c in shown.checks} == {("value_wrong", "bpf2.R1"), ("value_wrong", "bpf2.R3")}
    assert all(c.action.startswith("lift one leg of R_bpf2_R") for c in shown.checks)
    assert {c.hypothesis_id for c in shown.checks} == set(shown.hypothesis_ids) - {H0_ID}
    decided = sink.of("HumanDecided")[-1]["decision"]
    assert decided["kind"] == "continue" and decided["payload"]["confirmed_hypothesis_id"] == outcome.leading_hypothesis.id
    assert sink.of("Diagnosed")[0]["posterior"] == pytest.approx(1.0)
    assert outcome.probes_used <= 5


async def test_phase2_after_a_refuting_check_goes_on_from_the_evidence():
    """The gate's truth (BPF1 R1) is neither of the tied BPF2 hypotheses: the check refutes both, they cannot come
    back, and phase 2 continues by its own rules (here h0 is left leading: unmodeled, and the policy stops)."""
    gate = ReplayPolicyGate(truth=("value_wrong", "bpf1.R1"))
    outcome, sink = await twin_debug(FaultMutation(op="scale", factor=10, target="bpf2.R1"), gate)
    refuted = sink.of("HumanDecided")[0]["decision"]["payload"]["refuted_hypothesis_ids"]
    assert len(refuted) == 2
    assert all(h.status == "withdrawn" for h in outcome.hypotheses if h.id in refuted)
    assert outcome.status == "unmodeled" and outcome.leading_hypothesis.id == H0_ID


async def test_stop_policy_still_stops_on_the_twins():
    gate = ReplayPolicyGate({"unidentifiable": "stop"}, truth=("value_wrong", "bpf2.R1"))
    outcome, sink = await twin_debug(FaultMutation(op="scale", factor=10, target="bpf2.R1"), gate)
    assert outcome.status == "unidentifiable" and "Diagnosed" not in [e.kind for e in sink.events]
    assert sink.of("HumanDecided")[-1]["decision"]["kind"] == "stop"
