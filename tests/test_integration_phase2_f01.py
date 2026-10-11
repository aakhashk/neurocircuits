"""SPEC 24.4 on the real simulator, no LLM: fault F01 (BPF3 R2 a decade low) on the seeded ``3xMFB-Q5`` board
is diagnosed in at most 5 probes.

The bench is :class:`app.replay.ReplayMeasurer` on the design with F01 injected (nominal values, 3 % relative
vpp noise as the reference scenario). Five fake council members (``tests/fakes.py``) hypothesize from the
fault library: exactly one of them (Selectivity) proposes F01's (kind, location), the others propose plausible
wrong faults. Predictions are the real :func:`app.spice.predict.make_predictor` with SPEC 12.3's 10-sample
Monte Carlo. The sim cache is cold at the start of a pytest session (``tmp_path_factory``), so the wall times
asserted here are cold-cache times.

Left out on purpose: F26 (``bpf3.C2`` a decade low). On this chain it moves BPF3's centre frequency up by
the same factor as F01 and predicts the same reading at every menu probe within the 10 mV noise floor
(``gain_out`` at 2 kHz / 3 uA: 0.047 V vs 0.050 V), so a council that also proposes it ends ``unidentifiable``
with a physical check (lift one leg of ``R_bpf3_R2``); ``tests/test_integration_escalations.py`` covers that
outcome.
"""

from __future__ import annotations

import time
from functools import cache

import pytest
from app.circuits.compiler import pin_hints
from app.circuits.seeds import seeded_designs
from app.domain import HypothesisSpec
from app.domain.design import Design, FaultSpec
from app.faults.library import base_rates, get_fault
from app.protocol.acceptance import run_acceptance
from app.protocol.interfaces import ReplayPolicyGate
from app.protocol.phase2 import run_phase2
from app.replay import ReplayMeasurer
from app.scenarios.loader import load_requirement, load_scenario
from app.spice import runner
from app.spice.predict import make_predictor
from fakes import FakeMember, FakeSink

pytestmark = pytest.mark.spice

#: SPEC 24.4 and the task's wall-time ceiling (10-core laptop, cold sim cache)
MAX_PROBES_TO_DIAGNOSE = 5
MAX_WALL_S = 90.0

#: role -> fault-library ids it hypothesizes; only Selectivity names F01's (kind, location)
COUNCIL_HYPOTHESES: dict[str, tuple[str, ...]] = {
    "selectivity": ("F01", "F25"),  # BPF3 R2 a decade low; BPF1 C1 a decade high
    "robustness": ("F06", "F33"),  # BPF2 R2 +30 %; BPF1 R3 -30 % (tolerance-like drift)
    "headroom": ("F23", "F29"),  # supply at 2.5 V; slow op-amp in the gain stage
    "kit": ("F07", "F04"),  # BPF2 R1 a decade high; gain Rf a decade low
    "assembly": ("F13", "F02", "F20"),  # BPF3 C1 shorted; BPF2 R3 open; BPF2 reference at ground
}


@pytest.fixture(autouse=True, scope="module")
def _shared_cache(tmp_path_factory):
    runner.set_cache_dir(tmp_path_factory.getbasetemp() / "simcache")


@cache
def _card():
    return load_requirement("beacon_2khz")


def q5_design() -> Design:
    return next(d for d in seeded_designs(_card()) if d.topology_label == "3xMFB-Q5")


def spec_of(fault: FaultSpec) -> HypothesisSpec:
    return HypothesisSpec(fault_kind=fault.kind, location=fault.location, mutation=fault.mutation, statement=fault.description)


def council(hypotheses: dict[str, tuple[str, ...]] = COUNCIL_HYPOTHESES) -> list[FakeMember]:
    return [FakeMember(role, hypotheses=[spec_of(get_fault(fid)) for fid in ids]) for role, ids in hypotheses.items()]


async def debug_f01(*, with_acceptance: bool, seed: int = 0):
    """Acceptance on the F01 board, then phase 2 (with the acceptance readings as step-0 evidence, as the
    engine runs it, or with only the mismatch list). Returns (outcome, acceptance, sink, bench, seconds)."""
    card = _card()
    scenario = load_scenario("beacon-demo-01")
    design = q5_design()
    fault = get_fault("F01")
    bench = ReplayMeasurer.for_fault(design, fault, card, noise=scenario.phase2.measurement_noise, seed=seed)
    predictor = make_predictor(card, n_mc=10, seed=seed)
    sink = FakeSink()
    hints = pin_hints(design)
    started = time.perf_counter()
    acceptance = await run_acceptance(design, card, predictor=predictor, bench=bench, sink=sink, pin_hints=hints)
    assert acceptance.mismatches, "F01 must show at the acceptance probes"
    outcome = await run_phase2(
        card,
        design,
        council(),
        sink,
        ReplayPolicyGate(scenario.replay_policy),
        predictor=predictor,
        bench=bench,
        base_rates=base_rates(),
        mismatches=acceptance.mismatches,
        pin_hints=hints,
        max_probes=scenario.phase2.max_probes,
        seed=seed,
        acceptance=acceptance if with_acceptance else None,
    )
    return outcome, acceptance, sink, bench, time.perf_counter() - started


def assert_f01_diagnosed(outcome, sink) -> None:
    fault = get_fault("F01")
    lead = outcome.leading_hypothesis
    assert outcome.status == "diagnosed", f"ended {outcome.status}: {outcome.beliefs[-1].posteriors}"
    assert lead is not None and (lead.fault_kind, lead.location) == (fault.kind, fault.location)
    assert lead.agent == "selectivity" and lead.mutation.factor == pytest.approx(0.1)
    assert outcome.probes_used <= MAX_PROBES_TO_DIAGNOSE
    diagnosed = sink.of("Diagnosed")
    assert len(diagnosed) == 1 and diagnosed[0]["hypothesis_id"] == lead.id and diagnosed[0]["posterior"] >= 0.85
    assert not sink.of("Escalated"), "no human was needed"
    # every reading the protocol used came from the replay bench, confirmed (SPEC 18), never from a model
    recorded = sink.of("MeasurementRecorded")
    assert recorded and all(r["measurement"]["source"] == "bench" for r in recorded)
    results = [r["result"] for r in recorded if r["result"] is not None]  # the ProbeResult rides on the first reading
    assert results and all(r["source"] == "replay" and r["confirmed_by_user"] for r in results)


async def test_f01_is_diagnosed_on_the_real_chain_as_the_engine_runs_it():
    """SPEC 24.4 with SPEC 12.3's "minus probes already taken": the acceptance readings are evidence."""
    outcome, acceptance, sink, bench, seconds = await debug_f01(with_acceptance=True)
    print(f"\nF01 (acceptance as evidence): {outcome.status} after {outcome.probes_used} probe(s), {seconds:.1f} s")
    assert_f01_diagnosed(outcome, sink)
    assert seconds < MAX_WALL_S
    # the mismatches are where F01 shows: BPF3 and everything after it
    assert {m.node for m in acceptance.mismatches} >= {"bpf3_out", "gain_out"}
    assert "tia_out" not in {m.node for m in acceptance.mismatches}
    # Assembly's shorted BPF3 C1 was the strongest wrong rival at BPF3 and is ruled out by the readings
    by_location = {h.location: h for h in outcome.hypotheses}
    final = outcome.beliefs[-1].posteriors
    assert final[by_location["bpf3.C1"].id] < 0.01 and final["h0"] < 0.01


async def test_f01_is_diagnosed_by_probing_alone():
    """The same board with phase 2 given only the mismatch list (no acceptance readings as evidence), so the
    EIG / bidding loop has to find it: still diagnosed within SPEC 24.4's 5 probes and the time budget."""
    outcome, acceptance, sink, bench, seconds = await debug_f01(with_acceptance=False)
    steps = [
        (e.request.option.node, e.request.option.stimulus.f_hz if e.request.option.stimulus else None, e.request.option.expected_info_gain_bits)
        for e in outcome.probes
    ]
    print(f"\nF01 (probing alone): {outcome.status} after {outcome.probes_used} probe(s) {steps}, {seconds:.1f} s")
    assert_f01_diagnosed(outcome, sink)
    assert 1 <= outcome.probes_used <= MAX_PROBES_TO_DIAGNOSE
    assert seconds < MAX_WALL_S
    # each probe was the EIG table's best (bids follow it) and was measured on the replay bench
    tables = sink.of("ProbeOptionsComputed")
    for entry, table in zip(outcome.probes, tables, strict=False):
        assert entry.request.option.expected_info_gain_bits == pytest.approx(table["options"][0]["eig_bits"])
    assert len(bench.requests) == len(acceptance.probes) + outcome.probes_used == len(acceptance.probes) + len(sink.of("ProbeRequested"))
    assert {b["agent"] for b in sink.of("BidSubmitted")} == set(COUNCIL_HYPOTHESES)
