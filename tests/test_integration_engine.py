"""The run engine end to end on the real simulator, no LLM (SPEC 15 replay): brief -> requirement -> phase 1 ->
build sheet -> acceptance on the fault-injected board -> phase 2 -> fix loop -> report placeholder, through the
strict JSONL event log and its fold.

The council is :mod:`app.replay`'s scripted stand-ins for the M3 agents (SPEC 10 objectives and vetoes from
real simulations; they never see the injected fault). The scenario is the reference ``beacon-demo-01``
(Monte Carlo after round 2, "only 10 nF capacitors" after round 3, acceptance readings not used as evidence) with
small Monte Carlo counts so the test stays fast on a cold sim cache. The end-to-end test puts F07 on the bench:
the scenario's demo fault (F14, a short across BPF2 R1) was picked for the agent council the CLI runs
(docs/decisions.md "Demo fault selection"), and the scripted council here has no hypothesis for it.
"""

from __future__ import annotations

import asyncio
import time
from pathlib import Path

import pytest
from app.config import Settings
from app.domain.roles import PHASE2_ROLES
from app.engine import RunEngine
from app.protocol.interfaces import ReplayPolicyGate
from app.replay import SimBook, scripted_council
from app.runs import RunManager
from app.scenarios.loader import load_requirement, load_scenario
from app.spice import runner

pytestmark = pytest.mark.spice

MC_SAMPLES = 10


@pytest.fixture(autouse=True, scope="module")
def _shared_cache(tmp_path_factory):
    runner.set_cache_dir(tmp_path_factory.getbasetemp() / "simcache")


def make_engine(tmp_path: Path, scenario_id: str = "beacon-demo-01", **kwargs):
    settings = Settings(_env_file=None, llm_backend="test", model="test:canned", runs_dir=tmp_path / "runs", mc_samples=MC_SAMPLES)
    scenario = load_scenario(scenario_id)
    card = load_requirement(scenario.requirement)
    runs = RunManager(settings.runs_dir, strict_payloads=True)
    run_id = runs.create_run(scenario_id=scenario.id, requirement=card, mode=scenario.mode)
    members = scripted_council(PHASE2_ROLES, SimBook(mc_samples=MC_SAMPLES))
    engine = RunEngine(
        run_id, card, scenario, members, runs.get(run_id), ReplayPolicyGate(scenario.replay_policy), settings, **kwargs
    )
    return engine, runs, run_id


async def test_engine_runs_the_reference_scenario_end_to_end(tmp_path: Path):
    from app.faults.library import get_fault

    engine, runs, run_id = make_engine(tmp_path, fault=get_fault("F07"))
    started = time.perf_counter()
    result = await engine.run_all()
    seconds = time.perf_counter() - started
    events = runs.get(run_id).read()
    kinds = [e.kind for e in events]
    state = runs.state(run_id)
    print(
        f"\nengine: {result.status} in {seconds:.1f} s, design {result.decision.design.topology_label}, "
        f"{result.sim_events} SimRun events, {len(events)} events"
    )

    # the stepper walks every phase in order (SPEC 17.1)
    phases = [e.payload["phase"] for e in events if e.kind == "PhaseStarted"]
    assert phases[:3] == ["brief", "design", "build"] and phases[-1] == "report"
    assert "fix" in phases and phases.index("build") < phases.index("test") < phases.index("debug") < phases.index("fix")
    assert kinds[:3] == ["RunCreated", "PhaseStarted", "RequirementConfirmed"]
    for kind in ("DesignDecided", "BuildSheetIssued", "Mismatch", "HypothesisSubmitted", "Diagnosed", "ReportBuilt"):
        assert kind in kinds, kind
    assert kinds.index("DesignDecided") < kinds.index("BuildSheetIssued") < kinds.index("Mismatch") < kinds.index("Diagnosed")
    # F07 (BPF2 R1 a decade high) diagnosed by probing (the acceptance readings are not evidence in this
    # scenario, so the EIG table and the bids run), fixed and verified
    lead = result.outcome.leading_hypothesis
    assert result.outcome.status == "diagnosed" and (lead.fault_kind, lead.location) == ("value_wrong", "bpf2.R1")
    assert 1 <= result.outcome.probes_used <= 4 and "ProbeOptionsComputed" in kinds and "BidSubmitted" in kinds
    assert result.status == "resolved" and result.fix is not None and result.fix.resolved
    resolved = [e.payload for e in events if e.kind == "Resolved"]
    assert resolved and resolved[-1]["verified"] and "fix" in resolved[-1]["note"]

    # the build sheet: schematic on disk, ideal vs kit vs actual, probe map from the pin hints, banded readings
    sheet = state.build_sheet
    assert sheet is not None and sheet.schematic_path is not None
    svg = Path(sheet.schematic_path)
    assert svg == tmp_path / "runs" / run_id / "artifacts" / "schematic.svg" and svg.read_text().lstrip().startswith("<")
    assert state.artifacts["schematic"] == str(svg)
    rows = sheet.rows
    assert rows and all(r.kit > 0 or r.kind == "D" for r in rows) and any(r.ideal and r.ideal != r.kit for r in rows)
    assert all(st.actual for st in sheet.stages if st.template == "mfb_bpf")
    assert set(sheet.probe_map) == set(result.design.probe_nodes) and all("MCP6004" in v for k, v in sheet.probe_map.items() if k != "det_out")
    assert {r.name for r in sheet.expected} == {"det_v", "vpp"} and all(r.lo <= r.mean <= r.hi for r in sheet.expected)
    assert sheet.model_used and sheet.opamp_count == result.design.opamp_count

    # every simulation of the run is a SimRun event and the fold counts them
    sim_events = [e for e in events if e.kind == "SimRun"]
    assert len(sim_events) == result.sim_events > 0 and state.sim_count == result.sim_events
    assert {e.payload["analysis"] for e in sim_events} >= {"ac", "tran"}
    # the fold agrees: finished, report placeholder on disk, nothing it could not apply
    assert state.status == "done" and state.phase == "report" and state.fold_warnings == []
    assert result.report_path is not None and result.report_path.exists()
    assert state.artifacts["report.html"] == str(result.report_path)
    assert not [e for e in events if e.kind == "Error" and e.payload.get("fatal")]


async def test_engine_pauses_and_resumes_between_steps(tmp_path: Path):
    """SPEC 17.3: a paused run stops at the next step boundary and continues where it was after resume. The
    replay scenario without a fault ends at "Build verified"."""
    engine, runs, run_id = make_engine(tmp_path)
    engine.scenario.phase2.fault = None
    engine.fault = None
    engine.scenario.phase1.max_rounds = 1
    engine.scenario.phase1.events = []
    engine.pause()
    assert engine.paused
    task = asyncio.create_task(engine.run_all())
    await asyncio.sleep(0.5)
    kinds = [e.kind for e in runs.get(run_id).read()]
    assert kinds == ["RunCreated", "RunPaused", "PhaseStarted"], "paused at the first boundary, after the brief"
    assert runs.state(run_id).status == "paused"
    engine.resume()
    result = await asyncio.wait_for(task, timeout=300)
    kinds = [e.kind for e in runs.get(run_id).read()]
    assert kinds.index("RunResumed") < kinds.index("RequirementConfirmed")
    assert result.status == "verified" and "Mismatch" not in kinds
    resolved = [e.payload for e in runs.get(run_id).read() if e.kind == "Resolved"]
    assert resolved and resolved[0]["verified"] and resolved[0]["note"].startswith("Build verified")
    assert runs.state(run_id).status == "done"


async def test_engine_stops_when_the_human_says_stop(tmp_path: Path):
    from app.domain import HumanDecision
    from app.protocol.interfaces import QueueInbox

    inbox = QueueInbox()
    inbox.push(HumanDecision(kind="stop", payload={}, note="not today"))
    engine, runs, run_id = make_engine(tmp_path, inbox=inbox)
    result = await engine.run_all()
    kinds = [e.kind for e in runs.get(run_id).read()]
    assert result.status == "stopped" and result.decision.stopped and result.build_sheet is None
    assert "DesignDecided" not in kinds and "BuildSheetIssued" not in kinds and kinds[-1] == "ReportBuilt"
    assert runs.state(run_id).status == "done"


async def test_engine_in_live_mode_uses_the_given_bench_and_confirmation(tmp_path: Path):
    """Live mode: the caller confirms the card and supplies the bench (here a replay bench on a good board as a
    stand-in for the user's readings); the scenario's fault is never used."""
    from app.circuits.seeds import seeded_designs
    from app.replay import ReplayMeasurer

    confirmed = []

    async def confirm(card):
        confirmed.append(card)
        return card.model_copy(update={"notes": card.notes + " Confirmed by the user."})

    scenario = load_scenario("beacon-live-01")
    scenario.phase1.events, scenario.phase1.max_rounds = [], 1
    card = load_requirement(scenario.requirement)
    good_board = next(d for d in seeded_designs(card) if d.topology_label == "3xMFB-Q5")
    engine, runs, run_id = make_engine(tmp_path, "beacon-live-01", confirm=confirm, bench=ReplayMeasurer(good_board, card, noise=0.0))
    engine.scenario = scenario
    result = await engine.run_all()
    state = runs.state(run_id)
    assert confirmed and state.requirement.notes.endswith("Confirmed by the user.")
    assert engine.fault is None and result.board is None
    assert result.status == "verified", "a good board read without noise sits at the centre of every band"
    assert result.build_sheet is not None and state.status == "done"


async def test_engine_resolves_a_wiring_fault_with_a_rewire(tmp_path: Path):
    """F30 (detector diode backwards): Assembly's hypothesis wins, the fix is a rewire naming ``D_det_D1``, the
    replay bench undoes the fault and the re-measured acceptance probes verify it."""
    from app.faults.library import get_fault

    engine, runs, run_id = make_engine(tmp_path, fault=get_fault("F30"))
    engine.scenario.phase1.events, engine.scenario.phase1.max_rounds = [], 1
    result = await engine.run_all()
    lead = result.outcome.leading_hypothesis
    assert (lead.fault_kind, lead.location, lead.agent) == ("reversed_diode", "det.D1", "assembly")
    assert result.status == "resolved" and result.fix.decisions[-1].fix.fix.kind == "rewire"
    assert runs.state(run_id).status == "done"


async def test_replay_measurer_reads_the_nominal_faulty_board():
    from app.circuits.seeds import seeded_designs
    from app.domain import FixSpec, ProbeUnreachable
    from app.faults.library import get_fault
    from app.protocol.acceptance import acceptance_probes
    from app.protocol.common import design_key
    from app.replay import ReplayMeasurer, nominal_reader

    card = load_requirement("beacon_2khz")
    q5 = next(d for d in seeded_designs(card) if d.topology_label == "3xMFB-Q5")
    probes = {p.option.node + ("/min" if p.option.stimulus.amp_a < 2e-6 else ""): p for p in acceptance_probes(q5, card)}
    read = nominal_reader(card)
    bench = ReplayMeasurer.for_fault(q5, get_fault("F07"), card, noise=0.0, dc_noise_v=0.0)
    stim = probes["bpf2_out"].option.stimulus
    exact = (await read(bench.board, None, stim))["bpf2_out"]
    good = (await read(q5, None, stim))["bpf2_out"]
    r = await bench.measure(probes["bpf2_out"])
    assert r.vpp == pytest.approx(exact.vpp_mean) and r.dc == pytest.approx(exact.dc_mean) and r.vpp < 0.2 * good.vpp_mean
    assert r.source == "replay" and r.confirmed_by_user and r.freq_hz == 2000
    # noise: relative on vpp, absolute on dc, deterministic per seed
    noisy = [await ReplayMeasurer(bench.board, card, noise=0.03, seed=5).measure(probes["bpf2_out"]) for _ in range(2)]
    assert noisy[0].vpp == noisy[1].vpp != r.vpp and abs(noisy[0].vpp / r.vpp - 1) < 0.15 and abs(noisy[0].dc - r.dc) < 0.03
    # acceptance(): det_v above mid-rail, then vpp at every stage output, all from the bench
    ms = await bench.acceptance(q5)
    assert [m.name for m in ms] == ["det_v"] + ["vpp"] * len(q5.probe_nodes) and {m.source for m in ms} == {"bench"}
    assert ms[0].value == pytest.approx((await bench.measure(probes["det_out/min"])).dc - card.supply_v / 2)
    # unreachable probes and nodes the board does not have
    with pytest.raises(ProbeUnreachable):
        await ReplayMeasurer(q5, card, unreachable=["gain_out"]).measure(probes["gain_out"])
    # a part swapped back restores the reading; the fault is gone
    await bench.apply_fix(FixSpec(kind="component_change", component_ref="R_bpf2_R1", new_value=q5.component("bpf2", "R1").value), q5)
    assert bench.fault is None and (await bench.measure(probes["bpf2_out"])).vpp == pytest.approx(good.vpp_mean)
    # a rewire undoes a wiring fault only when it names the faulty location
    open_r3 = ReplayMeasurer.for_fault(q5, get_fault("F02"), card, noise=0.0)
    await open_r3.apply_fix(FixSpec(kind="rewire", instruction="Re-seat R_bpf1_R3."), q5)
    assert open_r3.fault is not None and design_key(open_r3.board) != design_key(q5)
    await open_r3.apply_fix(FixSpec(kind="rewire", component_ref="R_bpf2_R3", instruction="Re-seat it."), q5)
    assert open_r3.fault is None and design_key(open_r3.board) == design_key(q5)
    assert len(open_r3.fixes) == 2


async def test_engine_replays_a_fault_the_decided_design_cannot_have(tmp_path: Path):
    """F01 needs ``bpf3``; when phase 1 decides a two-stage design the engine builds the first seed that has the
    stage, says so in a system message, and debugs that board. With the scripted council the two BPF3
    hypotheses left (R2 a decade low, C1 a decade high) predict the same readings; their split follows the
    fault library's base rates (docs/decisions.md), so the run ends diagnosed-and-fixed or unidentifiable."""
    from app.circuits.seeds import seeded_designs
    from app.faults.library import get_fault

    def stagger_only(card):
        return [d for d in seeded_designs(card) if d.topology_label == "2xMFB-stagger"]

    engine, runs, run_id = make_engine(tmp_path, fault=get_fault("F01"), seeds=stagger_only)
    engine.scenario.phase1.events, engine.scenario.phase1.max_rounds = [], 1
    result = await engine.run_all()
    events = runs.get(run_id).read()
    assert result.decision.design.topology_label == "2xMFB-stagger" and result.design.topology_label == "3xMFB-Q5"
    assert "does not fit the decided 2xMFB-stagger" in result.board_note
    notes = [e.payload for e in events if e.kind == "ChatMessage"]
    assert notes and notes[0]["sender"] == "system" and notes[0]["text"] == result.board_note
    assert runs.state(run_id).build_sheet.design_id == result.design.id
    first = result.fix.outcomes[0] if result.fix else result.outcome
    by_id = {h.id: h for h in first.hypotheses}
    after = first.beliefs[-1].posteriors
    twins = [hid for hid, h in by_id.items() if h.location in ("bpf3.R2", "bpf3.C1")]
    assert sum(after[h] for h in twins) > 0.99, "only BPF3's indistinguishable pair survives the readings"
    assert (first.status, result.status) in (("diagnosed", "resolved"), ("unidentifiable", "escalated"))
    assert runs.state(run_id).status == "done"
