"""Fault sweep: replay every fault of the library on a scenario and tabulate what phase 2 makes of it.

Three in-process paths (``--path``):

- ``cli`` (default): what ``python -m app.cli replay --scenario <id> --fault <F>`` runs: :class:`app.engine.RunEngine`
  with the agent council (:func:`app.agents.roles.build_council`) on the ``test`` backend (the rule-based
  ``TestBackend``, no network), the CLI's tool surface, step budget and sample counts (12 Monte Carlo boards,
  4-sample predictions), seed 0, the replay bench and the scenario's replay policy, fix loop included.
- ``replay``: :func:`app.replay.run_replay`, the scripted council of the M2 demo (deterministic stand-ins for the
  agents), one-tolerance-draw bench, no fix loop (the CLI's path before M3).
- ``engine``: :class:`app.engine.RunEngine` with the scripted council (nominal replay bench, fix loop).

Up to ``--concurrency`` faults run at once in one event loop (the sim cache and the ngspice slot cap are
shared, so a warm cache makes the whole library take a few minutes).

Run: ``$PY scripts/fault_sweep.py`` (whole library on beacon-demo-01), ``--faults F01,F07``, ``--path replay``,
``--policy unidentifiable=stop``, ``--set phase2.acceptance_as_evidence=true``, ``--json out.json``. Prints a
Markdown table (docs/fault-sweep.md), a count per outcome and every probe sequence.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import sys
import tempfile
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

from app.domain.debug import H0_ID, make_probe_key  # noqa: E402
from app.domain.design import FaultSpec  # noqa: E402
from app.domain.events import Event, validate_payload  # noqa: E402
from app.domain.human import ReplayPolicy  # noqa: E402
from app.domain.ids import utc_now  # noqa: E402
from app.faults.library import base_rates, load_faults  # noqa: E402
from app.scenarios.loader import Scenario, load_requirement, load_scenario  # noqa: E402

log = logging.getLogger("fault_sweep")


class MemorySink:
    """List-backed EventSink with the strict payload check the CLI's run log uses."""

    def __init__(self, run_id: str) -> None:
        self.run_id = run_id
        self.events: list[Event] = []

    def emit(self, kind: str, payload: dict[str, Any]) -> Event:
        event = Event(seq=len(self.events) + 1, ts=utc_now(), run_id=self.run_id, kind=kind, payload=payload)
        validate_payload(kind, event.payload)
        self.events.append(event)
        return event

    def of(self, kind: str) -> list[dict[str, Any]]:
        return [e.payload for e in self.events if e.kind == kind]


@dataclass
class Row:
    fault_id: str
    kind: str
    location: str
    subtle: bool
    applicable: str = "yes"
    design: str = ""
    mismatches: list[str] = field(default_factory=list)
    hypotheses: int = 0
    probes: int = 0
    outcome: str = ""
    leader: str = ""
    leader_p: float | None = None
    match: bool | None = None
    true_hypothesis: bool = False
    after_acceptance: str = ""
    physical_check: str = ""
    probe_sequence: list[str] = field(default_factory=list)
    engine_status: str = ""
    event_counts: dict[str, int] = field(default_factory=dict)
    seconds: float = 0.0
    error: str = ""


def _hyp_label(h: Any) -> str:
    return "h0 (no modelled fault)" if h is None or h.id == H0_ID else f"{h.fault_kind} @ {h.location}"


def _physical_check(sink: MemorySink, hyps: dict[str, Any]) -> str:
    """What the human (the replay policy) answered on an unidentifiable card, in words."""
    out: list[str] = []
    for p in sink.of("HumanDecided"):
        decision = p.get("decision") or {}
        payload = decision.get("payload") or {}
        confirmed = payload.get("confirmed_hypothesis_id")
        refuted = payload.get("refuted_hypothesis_ids") or []
        if confirmed:
            out.append(f"confirmed {_hyp_label(hyps.get(confirmed))}")
        if refuted:
            out.append("refuted " + ", ".join(_hyp_label(hyps.get(h)) for h in refuted))
        if p.get("escalation_seq") is not None and decision.get("kind") == "stop" and payload.get("reason") == "unidentifiable":
            out.append("stop")
    return "; ".join(out)


def _fill_from(row: Row, sink: MemorySink, requirement: Any, design: Any, board_note: str, acceptance: Any, outcome: Any) -> None:
    for event in sink.events:
        row.event_counts[event.kind] = row.event_counts.get(event.kind, 0) + 1
    row.design = design.topology_label if design is not None else ""
    if board_note:
        row.applicable = f"seed {design.topology_label}"
    if acceptance is None:
        row.outcome = "not built"
        return
    row.mismatches = [m.node for m in acceptance.mismatches]
    if acceptance.verified:
        row.outcome = "verified-no-mismatch"
        return
    if not acceptance.mismatches:
        row.outcome = "unverified"
        return
    if outcome is None:
        row.outcome = "no debug"
        return
    hyps = {h.id: h for h in outcome.hypotheses}
    row.hypotheses = len(hyps)
    row.probes = outcome.probes_used
    row.outcome = outcome.status
    row.true_hypothesis = any((h.fault_kind, h.location) == (row.kind, row.location) for h in hyps.values())
    lead = outcome.leading_hypothesis
    post = outcome.beliefs[-1].posteriors if outcome.beliefs else {}
    row.leader = _hyp_label(lead)
    row.leader_p = post.get(lead.id) if lead is not None else None
    row.match = lead is not None and (lead.fault_kind, lead.location) == (row.kind, row.location)
    if outcome.acceptance:
        first = outcome.acceptance[-1].belief_after.posteriors
        best = max(first, key=lambda h: first[h])
        row.after_acceptance = f"{_hyp_label(hyps.get(best))} {first[best]:.2f}"
    sig = requirement.input_signal
    for entry in outcome.probes:
        option = entry.request.option
        key = make_probe_key(option.node, option.stimulus, sig.amp_min_a, sig.amp_max_a)
        reading = "/".join("-" if v is None else f"{v:.3f}" for v in (entry.result.vpp, entry.result.dc))
        after = entry.belief_after.posteriors if entry.belief_after else {}
        top = max(after, key=lambda h: after[h]) if after else H0_ID
        row.probe_sequence.append(
            f"{key} ({option.expected_info_gain_bits:.2f} bits, {reading} V -> {_hyp_label(hyps.get(top))} {after.get(top, 0.0):.2f})"
        )
    row.physical_check = _physical_check(sink, hyps)


async def sweep_replay(fault: FaultSpec, scenario: Scenario, policy: ReplayPolicy, args: argparse.Namespace) -> Row:
    from app.replay import run_replay

    row = Row(fault.id, fault.kind, fault.location, bool(getattr(fault, "subtle", False)))
    requirement = load_requirement(scenario.requirement)
    sink = MemorySink(f"sweep-{fault.id}")
    sink.emit("RequirementConfirmed", {"requirement": requirement})
    result = await run_replay(
        requirement,
        sink,
        fault=fault,
        base_rates=base_rates(),
        scheduled_events=scenario.phase1.events,
        max_rounds=scenario.phase1.max_rounds,
        max_probes=scenario.phase2.max_probes,
        noise=scenario.phase2.measurement_noise,
        policy=policy,
        mc_samples=args.mc_samples,
        predict_samples=args.predict_samples,
        seed=args.seed,
        **_extra_replay_kwargs(scenario),
    )
    if result.decision.stopped:
        row.outcome = "stopped in phase 1"
        return row
    card = result.decision.requirement or requirement
    _fill_from(row, sink, card, result.debugged, result.board_note, result.acceptance, result.outcome)
    return row


def _extra_replay_kwargs(scenario: Scenario) -> dict[str, Any]:
    """Scenario options newer than this script's first version, passed only when ``run_replay`` takes them."""
    import inspect

    from app.replay import run_replay

    params = inspect.signature(run_replay).parameters
    extra: dict[str, Any] = {}
    if "acceptance_as_evidence" in params and hasattr(scenario.phase2, "acceptance_as_evidence"):
        extra["acceptance_as_evidence"] = scenario.phase2.acceptance_as_evidence
    return extra


async def sweep_engine(fault: FaultSpec, scenario: Scenario, policy: ReplayPolicy, args: argparse.Namespace) -> Row:
    from app.config import Settings
    from app.domain.roles import PHASE2_ROLES
    from app.engine import RunEngine
    from app.protocol.interfaces import ReplayPolicyGate
    from app.replay import SimBook, scripted_council

    row = Row(fault.id, fault.kind, fault.location, bool(getattr(fault, "subtle", False)))
    requirement = load_requirement(scenario.requirement)
    sink = MemorySink(f"sweep-{fault.id}")
    with tempfile.TemporaryDirectory() as tmp:
        settings = Settings(
            _env_file=None, llm_backend="test", model="test:canned", runs_dir=Path(tmp), mc_samples=args.mc_samples
        )
        members = scripted_council(PHASE2_ROLES, SimBook(mc_samples=args.mc_samples))
        engine = RunEngine(
            sink.run_id, requirement, scenario, members, sink, ReplayPolicyGate(policy), settings,
            fault=fault, sim_events="none", seed=args.seed,
        )
        result = await engine.run_all()
    row.engine_status = result.status
    if result.decision is None or result.decision.stopped:
        row.outcome = "stopped in phase 1"
        return row
    first = _first_outcome(result)
    _fill_from(row, sink, result.requirement, result.design, result.board_note, result.acceptance, first)
    return row


async def sweep_cli(fault: FaultSpec, scenario: Scenario, policy: ReplayPolicy, args: argparse.Namespace) -> Row:
    """``app.cli`` replay's wiring (``_run(live=False)``), with an in-memory log and a throwaway runs dir."""
    from app.agents.roles import build_council
    from app.cli import REPLAY_MC_SAMPLES, REPLAY_PREDICT_SAMPLES, _budget, surface_factory
    from app.config import Settings
    from app.engine import RunEngine
    from app.llm.backends import get_backend
    from app.protocol.interfaces import ReplayPolicyGate
    from app.spice.predict import make_predictor
    from app.spice.toolsurface import DesignRegistry

    row = Row(fault.id, fault.kind, fault.location, bool(getattr(fault, "subtle", False)))
    card = load_requirement(scenario.requirement)
    sink = MemorySink(f"sweep-{fault.id}")
    scenario.phase2.fault = fault.id
    mc_samples = args.mc_samples or REPLAY_MC_SAMPLES
    predict_samples = args.predict_samples or REPLAY_PREDICT_SAMPLES
    with tempfile.TemporaryDirectory() as tmp:
        settings = Settings(_env_file=None, llm_backend="test", model="test:canned", runs_dir=Path(tmp))
        backend = get_backend(settings=settings)
        registry = DesignRegistry()
        predictor = make_predictor(card, n_mc=predict_samples, seed=args.seed)
        members = build_council(
            backend, surface_factory(card, registry, mc_samples, predictor), _budget(settings), sink, phase=2, settings=settings
        )
        engine = RunEngine(
            sink.run_id, card, scenario, members, sink, ReplayPolicyGate(policy), settings,
            fault=fault, designs=registry, mc_samples=mc_samples, predict_samples=predict_samples, seed=args.seed,
        )
        result = await engine.run_all()
    row.engine_status = result.status
    if result.decision is None or result.decision.stopped:
        row.outcome = "stopped in phase 1"
        return row
    _fill_from(row, sink, result.requirement, result.design, result.board_note, result.acceptance, _first_outcome(result))
    return row


def _first_outcome(result: Any) -> Any:
    """The phase-2 outcome before any fix (the engine reports the last re-debug when the fix loop ran one)."""
    fix = result.fix
    if fix is not None and getattr(fix, "outcomes", None):
        return fix.outcomes[0]
    return result.outcome


async def run_sweep(faults: list[FaultSpec], scenario: Scenario, policy: ReplayPolicy, args: argparse.Namespace) -> list[Row]:
    sem = asyncio.Semaphore(max(1, args.concurrency))
    runner = {"cli": sweep_cli, "engine": sweep_engine, "replay": sweep_replay}[args.path]

    async def one(fault: FaultSpec) -> Row:
        async with sem:
            started = time.perf_counter()
            try:
                row = await runner(fault, scenario.model_copy(deep=True), policy, args)
            except Exception as exc:  # noqa: BLE001 - one broken fault must not hide the others
                log.exception("fault %s failed", fault.id)
                row = Row(fault.id, fault.kind, fault.location, bool(getattr(fault, "subtle", False)))
                row.outcome, row.error = "error", f"{type(exc).__name__}: {exc}"
            row.seconds = time.perf_counter() - started
            print(f"  {row.fault_id}: {row.outcome} after {row.probes} probe(s), {row.leader or '-'} ({row.seconds:.1f} s)", file=sys.stderr)
            return row

    return list(await asyncio.gather(*(one(f) for f in faults)))


def markdown(rows: list[Row]) -> str:
    head = (
        "| Fault | Kind @ location | Applicable | Acceptance mismatches | Hyps | True hyp on table | Probes | Outcome "
        "| Leading hypothesis (p) | Matches | Physical check | s |\n"
        "|---|---|---|---|---|---|---|---|---|---|---|---|"
    )
    lines = [head]
    for r in rows:
        lead = f"{r.leader} ({r.leader_p:.2f})" if r.leader and r.leader_p is not None else (r.leader or "-")
        match = "-" if r.match is None else ("yes" if r.match else "no")
        lines.append(
            f"| {r.fault_id}{' (subtle)' if r.subtle else ''} | {r.kind} @ {r.location} | {r.applicable} "
            f"| {', '.join(r.mismatches) or '-'} | {r.hypotheses or '-'} | {'yes' if r.true_hypothesis else 'no'} "
            f"| {r.probes} | {r.outcome}{' (' + r.error + ')' if r.error else ''} | {lead} | {match} "
            f"| {r.physical_check or '-'} | {r.seconds:.1f} |"
        )
    return "\n".join(lines)


def counts(rows: list[Row]) -> dict[str, int]:
    out: dict[str, int] = {}
    for r in rows:
        out[r.outcome] = out.get(r.outcome, 0) + 1
    return dict(sorted(out.items(), key=lambda kv: -kv[1]))


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--scenario", default="beacon-demo-01")
    p.add_argument("--faults", default="", help="comma-separated fault ids (default: the whole library)")
    p.add_argument("--path", choices=("cli", "replay", "engine"), default="cli", help="see the module docstring")
    p.add_argument("--concurrency", type=int, default=4)
    p.add_argument("--mc-samples", type=int, default=12, help="Monte Carlo boards per design (the CLI's replay default)")
    p.add_argument("--predict-samples", type=int, default=4, help="samples per phase-2 prediction (cli / replay paths)")
    p.add_argument("--policy", action="append", metavar="KIND=RULE", help="override the scenario's replay policy")
    p.add_argument("--set", action="append", metavar="phase2.KEY=VALUE", help="override a scenario phase2 field")
    p.add_argument("--seed", type=int, default=0, help="bench noise / prediction seed (the CLI always uses 0)")
    p.add_argument("--json", type=Path, default=None, help="also write the rows as JSON here")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    args = parse_args(argv)
    scenario = load_scenario(args.scenario)
    for item in args.set or []:
        key, _, value = item.partition("=")
        section, _, name = key.strip().partition(".")
        target = getattr(scenario, section)
        current = getattr(target, name)
        parsed: Any = value.strip().lower() in ("1", "true", "yes") if isinstance(current, bool) else type(current)(value)
        setattr(target, name, parsed)
    policy_dict = scenario.replay_policy.model_dump()
    for item in args.policy or []:
        key, _, value = item.partition("=")
        policy_dict[key.strip()] = value.strip()
    policy = ReplayPolicy.model_validate(policy_dict)
    library = load_faults()
    wanted = [f.strip() for f in args.faults.split(",") if f.strip()]
    faults = [f for f in library if not wanted or f.id in wanted]
    print(f"sweep: {len(faults)} fault(s) on {scenario.id} via {args.path}, policy {policy.model_dump()}", file=sys.stderr)
    started = time.perf_counter()
    rows = asyncio.run(run_sweep(faults, scenario, policy, args))
    print(markdown(rows))
    print(f"\noutcomes: {counts(rows)}; {time.perf_counter() - started:.0f} s wall")
    for r in rows:
        if r.probe_sequence:
            print(f"\n{r.fault_id} probes:")
            for i, s in enumerate(r.probe_sequence, 1):
                print(f"  {i}. {s}")
    if args.json is not None:
        args.json.write_text(json.dumps([asdict(r) for r in rows], indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
