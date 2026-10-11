"""The run orchestrator (SPEC 3, 11-15, 21): brief -> requirement -> phase 1 -> build sheet -> acceptance ->
phase 2 -> fix loop -> report, through the deterministic protocol, with every state change on the event sink.

No LLM in here. Council members are passed in (the M3 agents, the scripted stand-ins of :mod:`app.replay`, or
test fakes); everything else is the real thing: seeds from :mod:`app.circuits.seeds`, designs compiled by
:func:`app.circuits.compiler.design_from_specs`, Monte Carlo from :mod:`app.spice.montecarlo`, predictions from
:mod:`app.spice.predict`, fault injection from :mod:`app.spice.faults`. In replay mode the bench is a
:class:`app.replay.ReplayMeasurer` on the decided design with the scenario's fault injected; in live mode the
caller passes the bench that awaits the user's readings (M4).

Every simulation started inside :meth:`RunEngine.run_all` (this task and the threads it spawns) is reported as
a ``SimRun`` event through :func:`app.spice.runner.sim_listener`; the listener runs in ngspice worker threads,
so it hands the payload to the event loop with ``call_soon_threadsafe`` and the sink is only ever written from
the loop thread. The run is pausable: :meth:`RunEngine.pause` / :meth:`RunEngine.resume` drive the
:class:`~app.protocol.interfaces.AsyncioRunControl` the protocol waits on at every step boundary (and the engine
between phases), and emit ``RunPaused`` / ``RunResumed``.

The engine writes two artifacts under ``runs/<id>/`` next to the event log: ``artifacts/schematic.svg`` (the
build sheet's drawing) and a placeholder ``report.html`` for ``ReportBuilt`` (the report builder is M5).
"""

from __future__ import annotations

import asyncio
import html
import logging
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from app.circuits.compiler import design_from_specs, model_used, pin_hints
from app.circuits.drawing import draw_design
from app.circuits.seeds import seeded_designs
from app.config import Settings
from app.domain.build_sheet import BuildSheet
from app.domain.design import Design, FaultSpec, McSummary
from app.domain.negotiation import DesignDecision
from app.domain.requirement import RequirementCard
from app.domain.roles import PHASE1_ROLES, PHASE2_ROLES
from app.domain.steps import StageSpec
from app.protocol.acceptance import AcceptanceResult, issue_build_sheet, run_acceptance
from app.protocol.fixes import FixLoopResult, run_fix_loop
from app.protocol.interfaces import (
    AsyncioRunControl,
    BatchPredictor,
    Bench,
    CouncilMember,
    DesignCatalog,
    EventSink,
    EvidenceStores,
    HumanGate,
    Inbox,
    MeasurementRegistry,
    MeasurementStore,
    NoopInbox,
    ReplayPolicyGate,
    RunControl,
)
from app.protocol.phase1 import run_phase1
from app.protocol.phase2 import DebugOutcome, run_phase2
from app.replay import ReplayMeasurer, board_for
from app.scenarios.loader import Scenario
from app.spice import faults
from app.spice.montecarlo import mc
from app.spice.predict import make_predictor
from app.spice.runner import sim_listener
from app.spice.toolsurface import DesignRegistry

log = logging.getLogger(__name__)

#: SPEC 12.1 / 12.3: acceptance bands and phase-2 predictions come from a 10-sample Monte Carlo
DEFAULT_PREDICT_SAMPLES = 10
SCHEMATIC_FILE = "schematic.svg"
REPORT_FILE = "report.html"

EngineStatus = Literal[
    "stopped",  # the human stopped the run
    "verified",  # every acceptance probe within its band: nothing to debug
    "unverified",  # some acceptance probe could not be checked and none was out of band
    "resolved",  # a fix was applied and verified
    "unresolved",  # diagnosed, but the fix loop gave up
    "escalated",  # phase 2 ended without a diagnosis (unmodeled / unidentifiable / budget)
]
SimEvents = Literal["all", "ngspice", "none"]


@dataclass
class EngineResult:
    """What one :meth:`RunEngine.run_all` produced (the event log holds the full story)."""

    status: EngineStatus
    requirement: RequirementCard
    decision: DesignDecision | None = None
    design: Design | None = None
    board: Design | None = None
    board_note: str = ""
    build_sheet: BuildSheet | None = None
    acceptance: AcceptanceResult | None = None
    outcome: DebugOutcome | None = None
    fix: FixLoopResult | None = None
    report_path: Path | None = None
    sim_events: int = 0
    credibility: dict[str, float] = field(default_factory=dict)


class RunEngine:
    """One run, end to end. ``members`` is the whole council: phase 1 uses the SPEC 10 phase-1 roles among
    them, phase 2 and the fix negotiation every role of SPEC 10 that is present.

    ``bench``: live mode's bench (the user's readings). Replay mode builds a :class:`ReplayMeasurer` on the
    design under test with ``fault`` (default: the scenario's ``phase2.fault`` from the fault library) and the
    scenario's ``measurement_noise``; a fault whose stage the decided design lacks (F01 needs ``bpf3``) is
    replayed on the first seed that has it and a system ``ChatMessage`` says so (:func:`app.replay.board_for`).

    ``gate``: in replay mode a :class:`ReplayPolicyGate` with no ``truth`` is told the injected fault (``(kind,
    location)``), so its ``unidentifiable: physical_check`` rule can answer the separating check truthfully.
    The first phase 2 honours the scenario's ``phase2.acceptance_as_evidence`` (the fix loop's re-debug always
    uses the post-fix acceptance readings).

    ``stores``: where each agent's evidence lives (``EvidenceStores``); default: each member's ``store``
    attribute when it has one, else one shared :class:`MeasurementStore`. ``designs``: the tool surface's design
    registry (default: a fresh :class:`DesignRegistry`). ``confirm``: live mode's requirement confirmation (an
    awaitable returning the confirmed card); replay confirms the card as given. ``sim_events``: ``"all"``
    (every simulation, cache hits included: the ``SimRun.cached`` flag), ``"ngspice"`` (real runs only) or
    ``"none"``.
    """

    def __init__(
        self,
        run_id: str,
        requirement: RequirementCard,
        scenario: Scenario,
        members: Sequence[CouncilMember],
        sink: EventSink,
        gate: HumanGate,
        settings: Settings,
        *,
        bench: Bench | None = None,
        fault: FaultSpec | None = None,
        base_rates: Mapping[str, float] | None = None,
        stores: EvidenceStores | None = None,
        designs: DesignCatalog | None = None,
        control: RunControl | None = None,
        inbox: Inbox | None = None,
        confirm: Callable[[RequirementCard], Awaitable[RequirementCard]] | None = None,
        mc_samples: int | None = None,
        predict_samples: int = DEFAULT_PREDICT_SAMPLES,
        seed: int = 0,
        sim_events: SimEvents = "all",
        seeds: Callable[[RequirementCard], list[Design]] = seeded_designs,
    ) -> None:
        self.run_id = run_id
        self.requirement = requirement
        self.scenario = scenario
        self.members = list(members)
        self.sink = sink
        self.gate = gate
        self.settings = settings
        self.bench = bench
        self.fault = fault if fault is not None else self._scenario_fault()
        self.base_rates = dict(base_rates) if base_rates is not None else self._library_base_rates()
        self.stores = stores if stores is not None else self._member_stores()
        self.designs = designs if designs is not None else DesignRegistry()
        self.control = control if control is not None else AsyncioRunControl(concurrency=settings.llm_max_concurrency)
        self.inbox = inbox if inbox is not None else NoopInbox()
        self.confirm = confirm
        self.mc_samples = mc_samples if mc_samples is not None else settings.mc_samples
        self.predict_samples = predict_samples
        self.seed = seed
        self.sim_events = sim_events
        self.seeds = seeds
        self.run_dir = Path(settings.runs_dir) / run_id
        self.credibility: dict[str, float] = {}
        self._sims = 0
        self._loop: asyncio.AbstractEventLoop | None = None

    # -- wiring ---------------------------------------------------------------------------------------------

    @property
    def replay(self) -> bool:
        return self.scenario.mode == "replay"

    def _arm_replay_gate(self) -> None:
        """Replay mode on the engine's own bench: the policy gate learns the injected fault (its bench truth)."""
        gate = self.gate
        if not self.replay or self.bench is not None or self.fault is None:
            return
        if isinstance(gate, ReplayPolicyGate) and gate.truth is None:
            gate.truth = (self.fault.kind, self.fault.location)

    def _scenario_fault(self) -> FaultSpec | None:
        fault_id = self.scenario.phase2.fault
        if self.scenario.mode != "replay" or not fault_id:
            return None
        from app.faults.library import get_fault

        return get_fault(fault_id)

    @staticmethod
    def _library_base_rates() -> dict[str, float]:
        from app.faults.library import base_rates

        return base_rates()

    def _member_stores(self) -> EvidenceStores:
        shared = MeasurementStore()
        by_role: dict[str, MeasurementRegistry] = {}
        for member in self.members:
            store = getattr(member, "store", None)
            by_role[member.role] = store if isinstance(store, MeasurementRegistry) else shared
        return lambda role, round_: by_role.get(role, shared)

    def _council(self, roles: Sequence[str]) -> list[CouncilMember]:
        return [m for m in self.members if m.role in roles]

    async def _build(self, stages: list[StageSpec], card: RequirementCard) -> Design:
        return await asyncio.to_thread(design_from_specs, stages, card)

    async def _monte_carlo(self, design: Design, card: RequirementCard, n: int) -> McSummary:
        return await mc(design, card, n, seed=self.seed)

    def _on_sim(self, payload: dict[str, Any]) -> None:
        """``SimRun`` listener; runs in an ngspice worker thread (or the loop thread for a cache hit)."""
        if self.sim_events == "none" or (self.sim_events == "ngspice" and payload.get("cached")):
            return
        loop = self._loop
        if loop is None or loop.is_closed():
            return
        loop.call_soon_threadsafe(self._emit_sim, payload)

    def _emit_sim(self, payload: dict[str, Any]) -> None:
        self._sims += 1
        self.sink.emit("SimRun", payload)

    async def _flush_sims(self) -> None:
        # SimRun callbacks queued by worker threads run on the next loop iterations
        for _ in range(3):
            await asyncio.sleep(0)

    # -- pause / resume (SPEC 17.3) -------------------------------------------------------------------------

    def pause(self) -> None:
        """Stop at the next step boundary (the protocol's, or the engine's between phases)."""
        pause = getattr(self.control, "pause", None)
        if pause is None:
            raise RuntimeError(f"{type(self.control).__name__} cannot be paused")
        if not getattr(self.control, "paused", False):
            pause()
            self.sink.emit("RunPaused", {"reason": "user"})

    def resume(self) -> None:
        resume = getattr(self.control, "resume", None)
        if resume is None:
            raise RuntimeError(f"{type(self.control).__name__} cannot be resumed")
        if getattr(self.control, "paused", False):
            resume()
            self.sink.emit("RunResumed", {})

    @property
    def paused(self) -> bool:
        return bool(getattr(self.control, "paused", False))

    async def _boundary(self) -> None:
        await self.control.wait_if_paused()

    # -- the run --------------------------------------------------------------------------------------------

    async def run_all(self) -> EngineResult:
        """Run every phase; the event sink gets the whole story, the return value a summary."""
        self._loop = asyncio.get_running_loop()
        try:
            with sim_listener(self._on_sim):
                result = await self._run()
        except Exception as exc:
            await self._flush_sims()
            self.sink.emit("Error", {"where": "engine", "message": f"{type(exc).__name__}: {exc}", "fatal": True})
            raise
        await self._flush_sims()
        result.sim_events = self._sims
        result.credibility = dict(self.credibility)
        return result

    async def _run(self) -> EngineResult:
        # brief -> requirement card
        self.sink.emit("PhaseStarted", {"phase": "brief"})
        await self._boundary()
        card = self.requirement
        if self.confirm is not None and not self.replay:
            card = await self.confirm(card)
        self.sink.emit("RequirementConfirmed", {"requirement": card})

        # phase 1 (SPEC 11)
        await self._boundary()
        decision = await run_phase1(
            card,
            self._council(PHASE1_ROLES),
            self.seeds(card),
            self.sink,
            self.gate,
            build_design=self._build,
            monte_carlo=self._monte_carlo,
            stores=self.stores,
            scheduled_events=self.scenario.phase1.events,
            credibility=self.credibility,
            max_rounds=self.scenario.phase1.max_rounds,
            mc_samples=self.mc_samples,
            control=self.control,
            inbox=self.inbox,
            designs=self.designs,
        )
        result = EngineResult(status="stopped", requirement=card, decision=decision)
        if decision.stopped:
            return await self._finish(result, "The run was stopped during the design negotiation; nothing was built.")
        card = decision.requirement or card
        result.requirement = card

        # build sheet (SPEC 11.2, 17.4)
        await self._boundary()
        design, board, note = self._design_under_test(decision.design, card)
        result.design, result.board, result.board_note = design, board, note
        if note:
            self.sink.emit("ChatMessage", {"sender": "system", "to": "room", "text": note, "advisory": True})
        predictor: BatchPredictor = make_predictor(card, n_mc=self.predict_samples, seed=self.seed)
        hints = pin_hints(design)
        result.build_sheet = await issue_build_sheet(
            design,
            card,
            predictor=predictor,
            sink=self.sink,
            pin_hints=hints,
            schematic_path=self._write_schematic(design),
            model_used=model_used(design),
        )

        # acceptance (SPEC 12.1)
        await self._boundary()
        bench = self._bench(design, board, card)
        acceptance = await run_acceptance(design, card, predictor=predictor, bench=bench, sink=self.sink, pin_hints=hints)
        result.acceptance = acceptance
        if acceptance.verified:
            result.status = "verified"
            return await self._finish(result, "Build verified: every acceptance probe is within its band.")
        if not acceptance.mismatches:
            result.status = "unverified"
            return await self._finish(result, f"The build could not be verified: {len(acceptance.unchecked)} probe(s) unchecked.")

        # phase 2 (SPEC 12.2-12.5)
        await self._boundary()
        self._arm_replay_gate()
        council = self._council(PHASE2_ROLES)
        outcome = await run_phase2(
            card,
            design,
            council,
            self.sink,
            self.gate,
            predictor=predictor,
            bench=bench,
            base_rates=self.base_rates,
            credibility=self.credibility,
            pin_hints=hints,
            max_probes=self.scenario.phase2.max_probes,
            control=self.control,
            inbox=self.inbox,
            seed=self.seed,
            acceptance=acceptance,
            acceptance_as_evidence=self.scenario.phase2.acceptance_as_evidence,
        )
        result.outcome = outcome
        if outcome.status == "stopped":
            result.status = "stopped"
            return await self._finish(result, "The run was stopped during debugging.")
        if outcome.status != "diagnosed":
            result.status = "escalated"
            return await self._finish(result, f"Debugging ended without a diagnosis ({outcome.status}).")

        # fix -> verify -> re-debug (SPEC 12.6)
        await self._boundary()
        fix = await run_fix_loop(
            card,
            design,
            outcome,
            council,
            self.sink,
            self.gate,
            predictor=predictor,
            bench=bench,
            inject=faults.inject,
            stores=self.stores,
            base_rates=self.base_rates,
            control=self.control,
            inbox=self.inbox,
            pin_hints=hints,
            max_probes=self.scenario.phase2.max_probes,
            seed=self.seed,
            designs=self.designs,
        )
        result.fix = fix
        if fix.outcomes:
            result.outcome = fix.outcomes[-1]
        if fix.stopped:
            result.status = "stopped"
            return await self._finish(result, "The run was stopped during the fix.")
        result.status = "resolved" if fix.resolved else "unresolved"
        return await self._finish(result, "Resolved: the fix was verified." if fix.resolved else "Not resolved.")

    # -- pieces -----------------------------------------------------------------------------------------------

    def _design_under_test(self, decided: Design, card: RequirementCard) -> tuple[Design, Design | None, str]:
        """``(design to build, replay board or None, note)``."""
        if not self.replay or self.bench is not None:
            return decided, None, ""
        if self.fault is None or self.fault.mutation.is_no_op:
            return decided, decided, ""
        design, board, note = board_for(self.fault, decided, card)
        return design, board, note

    def _bench(self, design: Design, board: Design | None, card: RequirementCard) -> Bench:
        if self.bench is not None:
            return self.bench
        if board is None:
            raise RuntimeError("live mode needs a bench that awaits the user's readings (RunEngine(bench=...))")
        fault = None if self.fault is None or self.fault.mutation.is_no_op else self.fault.mutation
        return ReplayMeasurer(
            board, card, noise=self.scenario.phase2.measurement_noise, seed=self.seed, fault=fault
        )

    def _write_schematic(self, design: Design) -> str | None:
        """``runs/<id>/artifacts/schematic.svg`` (schemdraw); None (and an ``Error``) when drawing fails."""
        try:
            svg = draw_design(design)
        except Exception as exc:  # noqa: BLE001 - a drawing problem must not stop the build sheet
            self.sink.emit("Error", {"where": "engine.schematic", "message": f"schematic not drawn: {exc}"})
            return None
        path = self.run_dir / "artifacts" / SCHEMATIC_FILE
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(svg, encoding="utf-8")
        return str(path)

    async def _finish(self, result: EngineResult, summary: str) -> EngineResult:
        """``PhaseStarted(report)`` and ``ReportBuilt`` with a placeholder page (the builder is M5)."""
        await self._flush_sims()
        self.sink.emit("PhaseStarted", {"phase": "report"})
        path = self.run_dir / REPORT_FILE
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(_placeholder_report(self.run_id, result, summary), encoding="utf-8")
        result.report_path = path
        self.sink.emit("ReportBuilt", {"html_path": str(path), "pdf_path": None})
        return result


def _placeholder_report(run_id: str, result: EngineResult, summary: str) -> str:
    lines = [f"<p>{html.escape(summary)}</p>"]
    if result.decision is not None and not result.decision.stopped:
        lines.append(f"<p>Design: {html.escape(result.decision.design.topology_label)} (rule {result.decision.rule}).</p>")
    outcome = result.outcome
    if outcome is not None and outcome.leading_hypothesis is not None:
        lead = outcome.leading_hypothesis
        lines.append(
            f"<p>Debugging: {html.escape(outcome.status)} after {outcome.probes_used} probe(s); leading hypothesis "
            f"{html.escape(lead.fault_kind)} at {html.escape(lead.location)}.</p>"
        )
    body = "\n".join(lines)
    return (
        "<!doctype html>\n<html><head><meta charset=\"utf-8\"><title>Circuit Council run</title></head>\n"
        f"<body><h1>Run {html.escape(run_id)}</h1>\n{body}\n"
        "<p>The full report (SPEC 19) is built in M5; the event log has every step.</p></body></html>\n"
    )
