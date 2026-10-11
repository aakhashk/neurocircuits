"""The demo fault and SPEC 24.4 in replay, through ``scripts/fault_sweep.py``'s in-process runners
(docs/fault-sweep.md, docs/decisions.md "Demo fault selection and replay physical check"): the ``cli`` path is what
``python -m app.cli replay`` runs (``RunEngine`` with the agent council on the rule-based test backend), the
``replay`` path the scripted council of ``app.replay``. Plus the scenario option that keeps the acceptance
readings out of the evidence."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest
from app.domain import FaultMutation
from app.domain.roles import PHASE2_ROLES
from app.faults.library import get_fault
from app.protocol.acceptance import probe_key_for, run_acceptance
from app.protocol.interfaces import ReplayPolicyGate
from app.protocol.phase2 import run_phase2
from app.scenarios.loader import Phase2Config, load_requirement, load_scenario
from app.spice import runner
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

ROOT = Path(__file__).resolve().parents[1]
#: the demo fault (docs/decisions.md): a stray wire shorts BPF2's R1; mismatch at bpf2_out, 2 probes
DEMO_FAULT = "F14"


def _load_sweep():
    spec = importlib.util.spec_from_file_location("fault_sweep", ROOT / "scripts" / "fault_sweep.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["fault_sweep"] = module  # dataclasses resolve the module by name
    spec.loader.exec_module(module)
    return module


sweep = _load_sweep()


@pytest.fixture(scope="module")
def shared_cache(tmp_path_factory):
    runner.set_cache_dir(tmp_path_factory.getbasetemp() / "simcache")
    yield
    runner.set_cache_dir(None)


async def replay(fault_id: str, path: str = "cli", **phase2):
    """One fault on beacon-demo-01 as ``python -m app.cli replay --fault <id>`` runs it (``path="cli"``: CLI sample
    counts, seed 0, the scenario's replay policy and phase-2 options), or with the scripted council."""
    scenario = load_scenario("beacon-demo-01")
    for key, value in phase2.items():
        setattr(scenario.phase2, key, value)
    runner_fn = {"cli": sweep.sweep_cli, "replay": sweep.sweep_replay}[path]
    return await runner_fn(get_fault(fault_id), scenario, scenario.replay_policy, sweep.parse_args([]))


@pytest.mark.spice
async def test_the_demo_fault_is_diagnosed_by_probing(shared_cache):
    """SPEC 27 steps 4-5 on the CLI's path: a mismatch at bpf2_out, then a debug the audience can watch (EIG
    table, bids, belief updates) that ends on the right hypothesis in 2-4 probes, and the fix verifies."""
    scenario = load_scenario("beacon-demo-01")
    assert scenario.phase2.fault == DEMO_FAULT == load_scenario("beacon-live-01").phase2.fault
    row = await replay(DEMO_FAULT)
    assert row.applicable == "yes" and "bpf2_out" in row.mismatches
    assert [n for n in row.mismatches if n != "det_out"][0] == "bpf2_out", "the first stage output out of band"
    assert row.outcome == "diagnosed" and 2 <= row.probes <= 4, row.probe_sequence
    assert row.match and row.leader == "short @ bpf2.R1" and row.leader_p >= 0.85
    assert row.event_counts["ProbeOptionsComputed"] == row.probes and row.event_counts["BidSubmitted"] >= 2 * row.probes
    assert row.physical_check == "", "the probes find it, not the physical check"
    assert row.engine_status == "resolved"


@pytest.mark.spice
@pytest.mark.parametrize(
    ("path", "as_evidence"),
    [("cli", False), ("replay", False), ("replay", True)],
    ids=["cli", "scripted", "scripted-acceptance-as-evidence"],
)
async def test_f01_is_diagnosed_within_five_probes(shared_cache, path, as_evidence):
    """SPEC 24.4: F01 (BPF3 R2 a decade low) has a twin no menu probe separates (BPF3 C1 a decade high for the
    scripted council, BPF3 C2 a decade low for the agent council: both detune BPF3 by about 3x and every off-f0
    reading is below the noise floor); the replay technician's physical check (lift R_bpf3_R2) settles it."""
    row = await replay("F01", path, acceptance_as_evidence=as_evidence)
    assert row.outcome == "diagnosed" and row.probes <= 5 and row.match, row
    assert row.leader == "value_wrong @ bpf3.R2" and row.physical_check == "confirmed value_wrong @ bpf3.R2"


# --- the scenario option without ngspice -------------------------------------------------------------------

TOY_HYPS = {
    "selectivity": [hyp("value_wrong", "bpf3.R2", {"op": "scale", "factor": 0.1}, "BPF3 R2 is a decade low")],
    "robustness": [hyp("wrong_cap_decade", "bpf2.C1", {"op": "scale", "factor": 10})],
    "headroom": [hyp("supply_sag", "supply", {"op": "set_param", "param": "vcc", "param_value": 2.5})],
    "kit": [hyp("value_wrong", "bpf1.R1", {"op": "scale", "factor": 10})],
    "assembly": [hyp("open", "bpf2.R3", {"op": "set", "value": 1e12})],
}


def test_acceptance_as_evidence_is_on_by_default():
    assert Phase2Config().acceptance_as_evidence is True
    assert load_scenario("beacon-demo-01").phase2.acceptance_as_evidence is False


@pytest.mark.parametrize("as_evidence", [True, False])
async def test_acceptance_readings_can_start_phase2_without_being_evidence(as_evidence):
    req = load_requirement("beacon_2khz")
    design = await build_topology("3xMFB-Q5")
    board = fake_inject(design, FaultMutation(op="scale", factor=0.1, target="bpf3.R2"), "fault")
    acceptance = await run_acceptance(design, req, predictor=ToyPredictor(), bench=FakeBench(board, seed=5), sink=FakeSink())
    assert acceptance.mismatches
    accepted = {probe_key_for(p.option, req) for p in acceptance.probes}
    sink = FakeSink()
    members = make_members(PHASE2_ROLES, **{role: {"hypotheses": specs} for role, specs in TOY_HYPS.items()})
    outcome = await run_phase2(
        req, design, members, sink, ReplayPolicyGate(truth=("value_wrong", "bpf3.R2")),
        predictor=ToyPredictor(), bench=FakeBench(board, seed=6), base_rates=BASE_RATES,
        acceptance=acceptance, acceptance_as_evidence=as_evidence,
    )
    assert outcome.status == "diagnosed" and outcome.leading_hypothesis.location == "bpf3.R2"
    offered = {row["probe_key"] for t in sink.of("ProbeOptionsComputed") for row in t["options"]}
    assert not offered & accepted, "the acceptance probes are off the menu either way"
    step0 = [b["belief"] for b in sink.of("BeliefUpdated") if b["belief"]["step"] == 0]
    if as_evidence:
        assert len(outcome.acceptance) == len(acceptance.probes) and len(step0) == 2
    else:
        assert outcome.acceptance == [] and len(step0) == 1, "priors only: no step-0 evidence"
        assert outcome.probes_used >= 1, "a diagnosis needs a probe the council bid for"
        assert members[0].contexts["hypothesize"][0].mismatches == acceptance.mismatches, "they still start phase 2"


def test_sweep_table_and_counts():
    rows = [
        sweep.Row("F20", "missing_vref", "bpf2.vref", False, mismatches=["bpf2_out"], hypotheses=9, probes=2,
                  outcome="diagnosed", leader="missing_vref @ bpf2.vref", leader_p=1.0, match=True, true_hypothesis=True),
        sweep.Row("F31", "no_fault", "none", False, outcome="verified-no-mismatch"),
        sweep.Row("F32", "no_fault", "none", False, outcome="verified-no-mismatch"),
    ]
    table = sweep.markdown(rows).splitlines()
    assert len(table) == 2 + len(rows) and table[2].startswith("| F20 | missing_vref @ bpf2.vref | yes | bpf2_out | 9 | yes | 2 | diagnosed")
    assert sweep.counts(rows) == {"verified-no-mismatch": 2, "diagnosed": 1}
