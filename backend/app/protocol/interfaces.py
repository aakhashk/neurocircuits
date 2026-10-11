"""Seams between the deterministic protocol and everything else (CLAUDE.md layering contracts).

This package imports only ``app.domain`` (plus ``app.spice`` / ``app.circuits`` later), never
``app.agents`` or ``app.llm``. Everything the protocol needs from the outside world arrives through one of
the protocols below, so phase 1 and phase 2 run in tests with fakes and no ngspice or LLM.
"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable, Iterable
from typing import Any, Protocol, runtime_checkable

from app.domain.debug import ProbeRequest, ProbeResult
from app.domain.design import Design, FaultMutation, McSummary, Measurement, Prediction, Stimulus
from app.domain.errors import ProtocolError
from app.domain.events import Event, EventKind
from app.domain.human import ESCALATION_KINDS, EscalationKind, HumanDecision, ReplayPolicy
from app.domain.requirement import RequirementCard
from app.domain.steps import (
    BidContext,
    BidOut,
    EvaluateAllOut,
    EvaluateContext,
    FixContext,
    FixOut,
    HypothesizeContext,
    HypothesizeOut,
    ProposeContext,
    ProposeOut,
    ReactContext,
    ReactOut,
    StageSpec,
    UpdateContext,
    UpdateOut,
)

# --- simulation seams (SPEC 9, 12.3; CLAUDE.md) --------------------------------------------------------

#: ``predict(design, mutation | None, node, stimulus | None) -> Prediction`` for one node. ``mutation`` is
#: self-contained (``FaultMutation.target`` names the location); ``None`` is the nominal design (h0).
#: A prediction is the **raw** Monte Carlo spread: the protocol adds the SPEC 12.3 bench noise
#: ``max(0.02 |mu|, 10 mV)`` in quadrature exactly once (``app.spice.predict`` documents the same split). A
#: predictor whose every sample failed raises ``SimError``: the protocol treats that as uninformative.
Predictor = Callable[[Design, FaultMutation | None, str, Stimulus | None], Awaitable[Prediction]]
#: One transient returns every node, so phase 2 asks for all of them at once (CLAUDE.md):
#: ``predict_all(design, mutation | None, stimulus | None) -> {node: Prediction}`` (same contract).
BatchPredictor = Callable[[Design, FaultMutation | None, Stimulus | None], Awaitable[dict[str, Prediction]]]
#: ``monte_carlo(design, requirement, n) -> McSummary`` (SPEC 11 step 8, 11.3). ``requirement`` is the card
#: as amended so far (a ``constraint`` event changes the yield thresholds), as ``app.spice.montecarlo.mc``.
MonteCarlo = Callable[[Design, RequirementCard, int], Awaitable[McSummary]]


# --- agents -------------------------------------------------------------------------------------------


@runtime_checkable
class CouncilMember(Protocol):
    """One agent. Each step may raise ``app.domain.errors.StepFailed`` (logged as an abstention)."""

    role: str

    async def propose(self, ctx: ProposeContext) -> ProposeOut: ...

    async def evaluate(self, ctx: EvaluateContext) -> EvaluateAllOut: ...

    async def react(self, ctx: ReactContext) -> ReactOut: ...

    async def hypothesize(self, ctx: HypothesizeContext) -> HypothesizeOut: ...

    async def bid(self, ctx: BidContext) -> BidOut: ...

    async def update(self, ctx: UpdateContext) -> UpdateOut: ...

    async def propose_fix(self, ctx: FixContext) -> FixOut: ...


@runtime_checkable
class MeasurementRegistry(Protocol):
    """Where the tool surface puts every ``Measurement`` an agent produced, so the protocol can turn
    ``EvaluateOut.evidence_measurement_ids`` into ``Evaluation.evidence`` and reject ids it never issued
    (SPEC 24.6, 26). Fake agents in tests write to it directly."""

    def record(self, measurement: Measurement) -> None: ...

    def get(self, measurement_id: str) -> Measurement | None: ...


class MeasurementStore:
    """In-memory :class:`MeasurementRegistry` (the only implementation the protocol needs)."""

    def __init__(self) -> None:
        self._by_id: dict[str, Measurement] = {}

    def record(self, measurement: Measurement) -> None:
        self._by_id[measurement.id] = measurement

    def get(self, measurement_id: str) -> Measurement | None:
        return self._by_id.get(measurement_id)

    def resolve(self, ids: Iterable[str]) -> list[Measurement]:
        """Measurements for ``ids``; raises ``ProtocolError`` naming the first unknown id."""
        out: list[Measurement] = []
        for mid in ids:
            m = self._by_id.get(mid)
            if m is None:
                raise ProtocolError(f"unknown measurement id {mid!r}: evidence must come from a tool result")
            out.append(m)
        return out

    def __len__(self) -> int:
        return len(self._by_id)


# --- events -------------------------------------------------------------------------------------------


@runtime_checkable
class EventSink(Protocol):
    """Where all state change goes. ``app.runs.EventLog`` is the real one; tests use a list-backed fake.
    ``Event`` normalizes payloads to plain JSON on construction, so both see the same shape."""

    def emit(self, kind: EventKind, payload: dict[str, Any]) -> Event: ...


# --- the bench (SPEC 12.1, 12.4, 12.6, 15) --------------------------------------------------------------


@runtime_checkable
class Bench(Protocol):
    """Where measurements come from. Replay: computed from the fault-injected design plus noise (M2).
    Live: awaits the reading the user enters through ``POST /runs/{id}/measurements`` (M4)."""

    async def measure(self, request: ProbeRequest) -> ProbeResult: ...

    async def acceptance(self, design: Design) -> list[Measurement]:
        """The acceptance probes (SPEC 12.1): ``det_v`` at f0/amp_min and ``vpp`` at every stage output
        at f0/amp_max, with ``source="bench"``."""
        ...


# --- humans (SPEC 11.1, 12.5, 12.6) ----------------------------------------------------------------------


@runtime_checkable
class HumanGate(Protocol):
    """How the protocol asks the human for a *decision*; measurements go through :class:`Bench`."""

    async def ask(self, kind: EscalationKind, payload: dict[str, Any]) -> HumanDecision: ...


class ReplayPolicyGate:
    """A HumanGate that answers instantly from a :class:`ReplayPolicy` (SPEC 15, replay mode).
    Every answer is kept in ``decisions`` so the run log can show what the policy chose.

    ``truth`` is the fault injected into the replay bench as ``(fault_kind, location)`` (``None``: unknown). With
    the ``unidentifiable: physical_check`` rule the gate plays a truthful bench technician: it does the checks the
    card names (``UnidentifiableEscalation.checks``) and reports the one whose ``(fault_kind, location)`` is the
    truth as confirmed, or every tied hypothesis as refuted when none is (the board's parts measure as drawn
    there). It answers ``continue`` with ``confirmed_hypothesis_id`` / ``refuted_hypothesis_ids``, the payload
    phase 2 applies for a physical check done by a human. Without a truth, or with no check on the card, it stops.
    """

    def __init__(
        self, policy: ReplayPolicy | dict[str, str] | None = None, truth: tuple[str, str] | None = None
    ) -> None:
        self.policy = policy if isinstance(policy, ReplayPolicy) else ReplayPolicy.model_validate(policy or {})
        self.truth = truth
        self.decisions: list[HumanDecision] = []

    async def ask(self, kind: EscalationKind, payload: dict[str, Any]) -> HumanDecision:
        decision = self._decide(kind, payload)
        self.decisions.append(decision)
        return decision

    def _decide(self, kind: str, payload: dict[str, Any]) -> HumanDecision:
        if kind not in ESCALATION_KINDS:
            raise ProtocolError(f"unknown escalation kind {kind!r}; expected one of {ESCALATION_KINDS}")
        rule = getattr(self.policy, kind)
        note = f"replay policy: {kind} -> {rule}"
        if kind == "pick_design":
            candidates = payload.get("pareto_ids") or payload.get("candidate_ids") or []
            if not isinstance(candidates, list) or not all(isinstance(c, str) for c in candidates):
                raise ProtocolError("pick_design escalation needs a list of proposal ids in 'pareto_ids'")
            if not candidates:
                return HumanDecision(kind="stop", payload={"reason": "no candidates to pick from"}, note=note)
            chosen = candidates[-1] if rule == "last_pareto" else candidates[0]
            return HumanDecision(kind="pick_design", payload={"proposal_id": chosen}, note=note)
        if kind == "accept_fix":
            return HumanDecision(kind="accept_fix", payload={"accepted": rule == "accept"}, note=note)
        if rule == "physical_check":
            return self._physical_check(kind, payload, note)
        # unidentifiable / unmodeled / probe_unreachable
        if rule == "continue":
            return HumanDecision(kind="continue", payload={"escalation": kind}, note=note)
        return HumanDecision(kind="stop", payload={"reason": kind}, note=note)

    def _physical_check(self, kind: str, payload: dict[str, Any], note: str) -> HumanDecision:
        """The ``physical_check`` answer to an unidentifiable card (see the class docstring)."""
        raw = payload.get("checks")
        checks = [c for c in raw if isinstance(c, dict) and isinstance(c.get("hypothesis_id"), str)] if isinstance(raw, list) else []
        if self.truth is None or not checks:
            why = "the replay bench's fault is not known" if self.truth is None else "the card names no check to do"
            return HumanDecision(kind="stop", payload={"reason": kind}, note=f"{note}: {why}, so stop")
        truth_kind, truth_location = self.truth
        done = "; ".join(str(c.get("action") or f"check {c.get('location')}") for c in checks)
        for check in checks:
            if (check.get("fault_kind"), check.get("location")) == (truth_kind, truth_location):
                return HumanDecision(
                    kind="continue",
                    payload={"escalation": kind, "confirmed_hypothesis_id": check["hypothesis_id"], "physical_check": done},
                    note=f"{note}: {truth_kind} at {truth_location} confirmed ({check.get('action') or 'the check'})",
                )
        return HumanDecision(
            kind="continue",
            payload={"escalation": kind, "refuted_hypothesis_ids": [c["hypothesis_id"] for c in checks], "physical_check": done},
            note=f"{note}: every checked part measures as drawn ({', '.join(str(c.get('location')) for c in checks)})",
        )


# --- run control (SPEC 10.4, 17.3) -----------------------------------------------------------------------


@runtime_checkable
class RunControl(Protocol):
    """Pause/resume and pacing. Live: an ``asyncio.Event`` driven by the API; replay: :class:`NoopRunControl`.
    The protocol awaits ``wait_if_paused`` between steps and reads ``concurrency`` before each parallel
    agent round (lowered to 1 after a ``RateLimited(status="allowed_warning")``)."""

    concurrency: int

    async def wait_if_paused(self) -> None: ...


class NoopRunControl:
    """Never paused; the given concurrency."""

    def __init__(self, concurrency: int = 4) -> None:
        self.concurrency = concurrency

    async def wait_if_paused(self) -> None:
        return None


class AsyncioRunControl:
    """A :class:`RunControl` the API (or a test) pauses and resumes. ``pause()`` blocks the protocol at its
    next step boundary; the protocol itself calls ``pause()`` after a ``RateLimited(status="rejected")``
    (SPEC 10.4) and emits ``RunPaused`` so the UI shows the resume button."""

    def __init__(self, concurrency: int = 4) -> None:
        self.concurrency = concurrency
        self._running = asyncio.Event()
        self._running.set()

    @property
    def paused(self) -> bool:
        return not self._running.is_set()

    def pause(self) -> None:
        self._running.clear()

    def resume(self) -> None:
        self._running.set()

    async def wait_if_paused(self) -> None:
        await self._running.wait()


# --- human inbox (SPEC 16 POST /constraint, /override, /decision; 17.3) ---------------------------------


@runtime_checkable
class Inbox(Protocol):
    """Decisions the human sent while no escalation was pending (``add_constraint``, ``override``, ``stop``,
    ``probe_unreachable`` ...). The protocol drains it at every step boundary, right after
    ``RunControl.wait_if_paused``, and applies what it finds at the next step (SPEC 17.3)."""

    async def drain(self) -> list[HumanDecision]: ...


class NoopInbox:
    """Replay mode: nobody is typing."""

    async def drain(self) -> list[HumanDecision]:
        return []


class QueueInbox:
    """Live mode and tests: the API ``push``es decisions; the protocol drains them in arrival order."""

    def __init__(self) -> None:
        self._items: list[HumanDecision] = []

    def push(self, decision: HumanDecision) -> None:
        self._items.append(decision)

    def __len__(self) -> int:
        return len(self._items)

    async def drain(self) -> list[HumanDecision]:
        items, self._items = self._items, []
        return items


# --- M2 protocol seams (docs/decisions.md "M2 protocol core") ---------------------------------------------

#: ``inject(design, mutation) -> Design`` (SPEC 14): a NEW design (``parent_id`` = the input) with the
#: self-contained mutation (``mutation.target`` is the location) applied to component values /
#: ``Design.overrides`` / netlist. ``app.spice.faults.inject`` is the real one as it stands (its ``location``
#: / ``tag`` parameters are keyword-only and never passed); raises ``FaultNotApplicable`` when the location is
#: not in the design and ``ValueError`` for a mutation that does not fit its location. The fix negotiation
#: takes it as a parameter so tests run without the compiler.
Injector = Callable[[Design, FaultMutation], Design]
#: ``build_design(stages, requirement) -> Design``: compile a ``ProposeOut.stages`` list into a solved, compiled
#: design for the card as amended so far (kit values, op-amp GBW, supply), e.g.
#: ``app.circuits.compiler.design_from_specs(stages, requirement)``; a fake in tests. May raise
#: ``CircuitCouncilError`` / ``ValueError`` for a spec the templates reject, or ``LookupError`` (``KeyError``)
#: for a template name that does not exist (``design_from_specs`` does); the protocol logs any of these as the
#: proposer's abstention.
DesignBuilder = Callable[[list[StageSpec], RequirementCard], Awaitable[Design]]


@runtime_checkable
class DesignCatalog(Protocol):
    """The per-run ``design_id -> Design`` registry the tool surface simulates from (SPEC 9.5).
    ``app.spice.toolsurface.DesignRegistry`` satisfies it structurally. Phase 1 resolves
    ``ProposeOut.design_id`` through it (the design the agent compiled and simulated) and registers every
    design it builds itself (seeds, rebuilt proposals, fixed designs), so evaluators can simulate any design a
    proposal names by its id."""

    def register(self, design: Design) -> str: ...

    def get(self, design_id: str) -> Design:
        """The design with that id; raises ``KeyError`` for an id it never registered."""
        ...
#: ``stores(agent, round) -> MeasurementRegistry``: where that agent's tool surface recorded the measurements
#: of that step, so ``EvaluateOut.evidence_measurement_ids`` resolve only to numbers the agent really
#: simulated in that round (SPEC 26). A caller with one registry per run passes ``lambda a, r: registry``.
EvidenceStores = Callable[[str, int], MeasurementRegistry]


@runtime_checkable
class ScenarioEvent(Protocol):
    """What phase 1 needs from a scheduled scenario event (SPEC 13). ``app.scenarios.loader.ScheduledEvent``
    satisfies it structurally; the protocol does not import ``app.scenarios``."""

    after_round: int
    kind: str
    payload: dict[str, Any]
    text: str
