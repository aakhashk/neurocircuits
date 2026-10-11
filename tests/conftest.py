"""Shared factories for M0 tests. Fakes, not mocks."""

from __future__ import annotations

import pytest
from app.domain import (
    ComponentValue,
    Design,
    Evaluation,
    Event,
    FaultMutation,
    Hypothesis,
    McSummary,
    Measurement,
    Proposal,
    StageInstance,
    Stimulus,
    make_ref,
    utc_now,
)


def make_design(topology: str = "2xMFB-Q3") -> Design:
    def rc(stage: str, role: str, kind: str, value: float, ideal: float | None = None) -> ComponentValue:
        return ComponentValue(
            ref=make_ref(kind, stage, role), kind=kind, value=value, ideal_value=ideal, stage=stage, role=role
        )

    stages = [
        StageInstance(stage_id="tia", template="tia", params={"rf": 100e3}, components=[rc("tia", "Rf", "R", 100e3)]),
        StageInstance(
            stage_id="bpf1",
            template="mfb_bpf",
            params={"f0": 2000.0, "Q": 3.0, "gain": 3.0},
            actual={"f0": 1985.0, "Q": 2.9, "gain": 3.1},
            components=[
                rc("bpf1", "R1", "R", 8200, 7958.0),
                rc("bpf1", "R2", "R", 1500),
                rc("bpf1", "R3", "R", 47000),
                rc("bpf1", "C1", "C", 10e-9),
                rc("bpf1", "C2", "C", 10e-9),
            ],
        ),
        StageInstance(
            stage_id="bpf2",
            template="mfb_bpf",
            params={"f0": 2000.0, "Q": 3.0, "gain": 3.0},
            components=[rc("bpf2", "R1", "R", 8200), rc("bpf2", "C1", "C", 10e-9)],
        ),
        StageInstance(stage_id="gain", template="gain", params={"gain": 5.0}, components=[rc("gain", "Rg", "R", 10e3)]),
        StageInstance(
            stage_id="det",
            template="peak_det",
            params={"tau_s": 0.01},
            components=[ComponentValue(ref="D_det_D1", kind="D", value=0.0, stage="det", role="D1", model="D1N4148")],
        ),
    ]
    return Design(stages=stages, topology_label=topology, netlist="* fake deck\n.end\n")


def make_measurement(name: str = "vpp", value: float = 1.2, source: str = "sim") -> Measurement:
    return Measurement(
        name=name,
        node="bpf1_out",
        stimulus=Stimulus(f_hz=2000, amp_a=5e-6),
        value=value,
        unit="V",
        sigma=0.05,
        source=source,
        sim_id="abc123",
    )


def make_proposal(agent: str = "selectivity", round_: int = 1) -> Proposal:
    return Proposal(round=round_, agent=agent, design=make_design(), rationale="Three stages give sharper rejection.")


def make_evaluation(proposal_id: str, agent: str = "robustness", score: float = 0.7) -> Evaluation:
    return Evaluation(
        proposal_id=proposal_id,
        agent=agent,
        round=1,
        score=score,
        hard_fail=False,
        evidence=[make_measurement()],
        argument="Yield is 0.92 in the Monte Carlo run.",
    )


def make_hypothesis(agent: str = "kit") -> Hypothesis:
    return Hypothesis(
        agent=agent,
        fault_kind="value_wrong",
        location="bpf2.R1",
        mutation=FaultMutation(op="scale", factor=10, target="bpf2.R1"),
        statement="R1 in BPF2 is one decade too high.",
        prior=0.2,
    )


def make_mc_summary(yield_: float = 0.88) -> McSummary:
    return McSummary(yield_=yield_, n=50, seed=1, fails_by_stage={"bpf2": 6}, f0_actual_samples={"bpf1": [1990.0, 2010.0]})


class ListSink:
    """The list-backed EventSink that protocol tests use instead of the JSONL log."""

    def __init__(self, run_id: str = "r") -> None:
        self.run_id = run_id
        self.events: list[Event] = []

    def emit(self, kind: str, payload: dict) -> Event:
        ev = Event(seq=len(self.events) + 1, ts=utc_now(), run_id=self.run_id, kind=kind, payload=payload)
        self.events.append(ev)
        return ev


@pytest.fixture
def design() -> Design:
    return make_design()


@pytest.fixture
def proposal() -> Proposal:
    return make_proposal()
