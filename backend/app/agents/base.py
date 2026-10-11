"""``CouncilAgent``: one council role driven through an ``AgentBackend`` (SPEC 6.2, 10, 26).

Every protocol step (``propose``, ``evaluate``, ``react``, ``hypothesize``, ``bid``, ``update``,
``propose_fix``) runs the same way, whatever the backend:

1. a fresh :class:`~app.spice.toolsurface.ToolSurface` from ``surface_factory()``, so the SPEC 10.3 budget and
   the measurement ids are this step's alone; it is bound to the step's requirement card (the card as amended by
   constraint events) and taught every design the context names, so tools accept their ids. The budget is per
   step (SPEC 10.3 "counter per step"; docs/decisions.md "M3 review fixes"), and Robustness's evaluate step gets
   one Monte Carlo per proposal design, because its SPEC 10 score *is* ``mc_yield``;
2. the step prompt from :func:`app.agents.context_render.render`;
3. ``backend.run_step(role, prompt, OutputModel, surface, budget, purpose="agent")`` inside a
   :class:`~app.spice.toolsurface.StepScope` (agent, phase, round, step);
4. one ``ToolCall`` event per tool call (tagged with agent / phase / round / step, each id once) and one
   ``LLMCall`` event for every step that reached the backend, failed steps included (SPEC 6.2 "every step"):
   with the tokens a backend attached to its ``StepFailed``, else zero tokens and a null cost. The tool calls
   are the records this step's surface made (``surface.records[start:]``); a backend-reported record joins
   them only when the surface never saw it and it carries no measurement ids (pydantic_ai's rejected-argument
   calls), so a reused surface can never pass an earlier step's results off as this step's;
5. the output, checked: an evaluation verdict whose evidence cites any id that this step's tools did not return
   is dropped whole, with an ``Error`` event (SPEC 26: "the protocol rejects evaluations whose evidence ids are
   unknown"); no verdict left raises ``StepFailed("evidence ids not from this step's tools")``. Kept evidence is
   recorded in :attr:`CouncilAgent.store`, the ``MeasurementRegistry`` the protocol resolves the ids through
   (``RunEngine`` reads ``member.store``).

``StepFailed`` from the backend (``RateLimited`` included) propagates unchanged: the protocol logs it as an
abstention (or paces the run). Any other exception becomes ``StepFailed`` with the details in its reason; the
protocol's ``run_members`` writes the one ``Error`` event for the abstention.

:func:`relay_rate_limits` hands a backend's rate-limit warnings to the protocol (SPEC 10.4).
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable, Iterable
from datetime import UTC, datetime
from typing import Any, TypeVar

from pydantic import BaseModel

from app.agents import context_render
from app.domain.design import Design
from app.domain.errors import StepFailed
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
    StepContext,
    UpdateContext,
    UpdateOut,
)
from app.domain.tools import LLMCallRecord, StepBudget, ToolCallRecord, Usage
from app.llm.backends import AgentBackend, StepResult
from app.llm.costs import normalized_cost
from app.protocol.common import report_rate_limit
from app.protocol.interfaces import EventSink, MeasurementStore, RunControl
from app.spice.toolsurface import StepScope, ToolSurface

__all__ = ["MC_PER_PROPOSAL_ROLES", "CouncilAgent", "RateLimitRelay", "StepRecord", "SurfaceFactory", "relay_rate_limits"]

log = logging.getLogger(__name__)
SurfaceFactory = Callable[[], ToolSurface]
OutT = TypeVar("OutT", bound=BaseModel)
EVIDENCE_ERROR = "evidence ids not from this step's tools"
#: roles whose SPEC 10 objective is ``mc_yield``: their evaluate step may run one Monte Carlo per proposal design
#: (SPEC 0: a score shown to the user must come from a simulation, never an estimate the model made up)
MC_PER_PROPOSAL_ROLES = frozenset({"robustness"})


class StepRecord(BaseModel):
    """What one step cost (``live-check`` and tests read these)."""

    step: str
    phase: str
    round: int = 0
    debug_step: int | None = None
    ok: bool = True
    error: str | None = None
    result: StepResult[Any] | None = None
    tool_calls: list[ToolCallRecord] = []
    #: the ``LLMCall`` payload this step logged (None when the step never reached the model)
    llm: LLMCallRecord | None = None


class CouncilAgent:
    """A :class:`~app.protocol.interfaces.CouncilMember` backed by an LLM (or the offline test backend)."""

    def __init__(
        self,
        role: str,
        backend: AgentBackend,
        surface_factory: SurfaceFactory,
        budget: StepBudget | None = None,
        sink: EventSink | None = None,
        model_name: str = "",
    ) -> None:
        self.role = role
        self.backend = backend
        self.surface_factory = surface_factory
        self.budget = budget if budget is not None else StepBudget()
        self.sink = sink
        self.model_name = model_name
        #: every measurement this agent cited as evidence (the protocol's ``EvidenceStores`` reads it)
        self.store = MeasurementStore()
        self.history: list[StepRecord] = []

    def __repr__(self) -> str:
        return f"CouncilAgent({self.role!r}, backend={type(self.backend).__name__}, model={self.model_name!r})"

    # -- the protocol's CouncilMember methods -----------------------------------------------------------------

    async def propose(self, ctx: ProposeContext) -> ProposeOut:
        return await self._step("propose", ctx, ProposeOut, phase="design", round_=ctx.round)

    async def evaluate(self, ctx: EvaluateContext) -> EvaluateAllOut:
        phase = "fix" if ctx.round == 0 else "design"  # the fix negotiation evaluates as round 0
        return await self._step("evaluate", ctx, EvaluateAllOut, phase=phase, round_=ctx.round)

    async def react(self, ctx: ReactContext) -> ReactOut:
        return await self._step("react", ctx, ReactOut, phase="design", round_=ctx.round)

    async def hypothesize(self, ctx: HypothesizeContext) -> HypothesizeOut:
        return await self._step("hypothesize", ctx, HypothesizeOut, phase="debug", debug_step=len(ctx.probe_history))

    async def bid(self, ctx: BidContext) -> BidOut:
        return await self._step("bid", ctx, BidOut, phase="debug", debug_step=ctx.beliefs.step + 1)

    async def update(self, ctx: UpdateContext) -> UpdateOut:
        return await self._step("update", ctx, UpdateOut, phase="debug", debug_step=ctx.probe_request.step)

    async def propose_fix(self, ctx: FixContext) -> FixOut:
        return await self._step("fix", ctx, FixOut, phase="fix")

    # -- one step -----------------------------------------------------------------------------------------------

    def _emit(self, kind: str, payload: dict[str, Any]) -> None:
        if self.sink is not None:
            self.sink.emit(kind, payload)  # type: ignore[arg-type]

    def _surface(self, ctx: StepContext) -> ToolSurface:
        surface = self.surface_factory()
        card = getattr(ctx, "requirement", None)
        if card is not None:
            surface.requirement = card  # the card as amended so far (a constraint event changes the kit)
        for design in _context_designs(ctx):
            if design.is_compiled and design.id not in surface.registry:
                surface.registry.register(design)
        return surface

    def step_budget(self, step: str, ctx: StepContext) -> StepBudget:
        """SPEC 10.3's budget for this step; Robustness's evaluate step may run one Monte Carlo per proposal
        design (and the tool calls that takes), since its score is the Monte Carlo yield of each one."""
        if step == "evaluate" and self.role in MC_PER_PROPOSAL_ROLES and isinstance(ctx, EvaluateContext):
            designs = len({p.design.id for p in ctx.proposals})
            if designs > self.budget.max_mc_runs:
                return self.budget.model_copy(
                    update={"max_mc_runs": designs, "max_tool_calls": max(self.budget.max_tool_calls, designs)}
                )
        return self.budget

    async def _step(
        self,
        step: str,
        ctx: StepContext,
        output_model: type[OutT],
        *,
        phase: str,
        round_: int = 0,
        debug_step: int | None = None,
    ) -> OutT:
        record = StepRecord(step=step, phase=phase, round=round_, debug_step=debug_step)
        self.history.append(record)
        try:
            surface = self._surface(ctx)
            prompt = context_render.render(step, self.role, ctx, output_model.__name__)
            budget = self.step_budget(step, ctx)
        except Exception as exc:  # noqa: BLE001 - a broken context or factory is this agent's abstention
            return self._fail(record, f"{step} could not start: {type(exc).__name__}: {exc}", [])
        start = len(surface.records)
        surface.begin_step(StepScope(agent=self.role, phase=phase, round=round_, step=debug_step, budget=budget))
        started = time.perf_counter()
        try:
            result = await self.backend.run_step(self.role, prompt, output_model, surface, budget, purpose="agent")
        except StepFailed as exc:
            surface.end_step()
            calls = self._tag(self._step_calls(surface, start, getattr(exc, "tool_calls", None)), phase, round_, debug_step)
            self._emit_tool_calls(calls)
            record.llm = self._emit_failed_call(exc, calls, phase, round_, debug_step, started)
            record.ok, record.error, record.tool_calls = False, exc.reason, calls
            raise
        except Exception as exc:  # noqa: BLE001 - SPEC 6.3: never a crash, always an abstention
            surface.end_step()
            calls = self._tag(self._step_calls(surface, start, None), phase, round_, debug_step)
            self._emit_tool_calls(calls)
            record.llm = self._emit_failed_call(exc, calls, phase, round_, debug_step, started)
            return self._fail(record, f"{type(exc).__name__}: {exc}", calls)
        surface.end_step()
        step_records = surface.records[start:]
        calls = self._tag(self._step_calls(surface, start, result.tool_calls), phase, round_, debug_step)
        result = result.model_copy(update={"tool_calls": calls, "model_name": result.model_name or self.model_name})
        self._emit_tool_calls(calls)
        llm = result.llm_call_record(agent=self.role, phase=phase, round=round_, step=debug_step)
        llm.cost_usd = self._cost(llm.model_name, result.usage, getattr(result, "billing", None))
        self._emit("LLMCall", llm.model_dump(mode="json"))
        record.result, record.tool_calls, record.llm = result, calls, llm
        output = result.output
        if not isinstance(output, output_model):
            try:
                output = output_model.model_validate(output.model_dump())
            except Exception as exc:  # noqa: BLE001
                return self._fail(record, f"backend returned an invalid {output_model.__name__}: {exc}", calls)
        if isinstance(output, EvaluateAllOut):
            try:
                output = self._checked_evaluation(output, surface, step_records, round_)  # type: ignore[assignment]
            except StepFailed as exc:
                record.ok, record.error = False, exc.reason
                raise
        return output

    @staticmethod
    def _cost(model: str, usage: Usage, billing: str | None) -> float | None:
        """The ``LLMCall`` cost: the backend's figure, else the ``costs.yaml`` estimate, except on a subscription
        (the agent_sdk backend says ``billing="subscription"``): no money changed hands, so it stays null."""
        if billing == "subscription":
            return None
        return normalized_cost(model, usage.input_tokens, usage.output_tokens, usage.cost_usd)

    def _fail(self, record: StepRecord, message: str, calls: list[ToolCallRecord]) -> Any:
        """This step abstains. The protocol (``run_members``) logs the one ``Error`` event for it."""
        record.ok, record.error, record.tool_calls = False, message, calls
        log.warning("%s %s failed: %s", self.role, record.step, message)
        raise StepFailed(message)

    def _emit_failed_call(
        self,
        exc: BaseException,
        calls: list[ToolCallRecord],
        phase: str,
        round_: int,
        debug_step: int | None,
        started: float,
    ) -> LLMCallRecord:
        """Every step that reached the backend gets its ``LLMCall`` event, failed or not (SPEC 6.2). Backends that
        know what a failed step used attach ``usage`` (and ``model_name``, ``latency_ms``, ``billing``) to the
        ``StepFailed`` they raise; otherwise the record has zero tokens, a null cost (unknown, not free) and the
        latency measured here."""
        usage = getattr(exc, "usage", None)
        model = getattr(exc, "model_name", None) or self.model_name
        latency = getattr(exc, "latency_ms", None)
        if not isinstance(latency, int | float) or latency <= 0:
            latency = (time.perf_counter() - started) * 1000
        known = isinstance(usage, Usage)
        llm = LLMCallRecord(
            agent=self.role,
            phase=phase,
            round=round_,
            step=debug_step,
            backend=str(getattr(self.backend, "name", "") or type(self.backend).__name__),
            model_name=model,
            input_tokens=usage.input_tokens if known else 0,
            output_tokens=usage.output_tokens if known else 0,
            cost_usd=self._cost(model, usage, getattr(exc, "billing", None)) if known else None,
            latency_ms=int(latency),
            tool_call_count=len(calls),
        )
        self._emit("LLMCall", llm.model_dump(mode="json"))
        return llm

    @staticmethod
    def _step_calls(surface: ToolSurface, start: int, reported: Any) -> list[ToolCallRecord]:
        """This step's tool calls: the records the step's surface made since ``start``, plus any record the
        backend reports that the surface never saw and that carries no measurement ids (a call the backend
        rejected before it reached the surface, e.g. pydantic_ai's argument validation). A backend-reported
        record of an earlier step on a reused surface is not this step's and is left out."""
        step_records = list(surface.records[start:])
        if not isinstance(reported, list) or not reported:
            return step_records
        seen = {r.id for r in surface.records}
        extras = [r for r in reported if isinstance(r, ToolCallRecord) and r.id not in seen and not r.measurement_ids]
        return step_records + extras

    def _tag(self, records: list[ToolCallRecord], phase: str, round_: int, debug_step: int | None) -> list[ToolCallRecord]:
        """Every record carries this step's agent / phase / round / step, whatever the backend filled in; a
        record a backend reported twice (same id) is kept once."""
        seen: set[str] = set()
        out = []
        for r in records:
            if r.id in seen:
                continue
            seen.add(r.id)
            out.append(r.model_copy(update={"agent": self.role, "phase": phase, "round": round_, "step": debug_step}))
        return out

    def _emit_tool_calls(self, calls: list[ToolCallRecord]) -> None:
        for call in calls:
            self._emit("ToolCall", call.model_dump(mode="json"))

    def _checked_evaluation(
        self,
        out: EvaluateAllOut,
        surface: ToolSurface,
        step_records: list[ToolCallRecord],
        round_: int,
    ) -> EvaluateAllOut:
        """SPEC 26: evidence must be measurements this step's tools returned. A verdict citing any other id is
        dropped whole (an ``Error`` event names the ids), as the prompt says; no verdict left is a failed step.
        Only the records this step's surface made count (never what a backend reports), even if a surface
        factory hands out a surface used before."""
        issued = {mid for rec in step_records for mid in rec.measurement_ids}
        kept = []
        for verdict in out.verdicts:
            unknown = [mid for mid in verdict.evidence_measurement_ids if mid not in issued or surface.measurements.get(mid) is None]
            if unknown or not verdict.evidence_measurement_ids:
                cited = ", ".join(unknown) or "no ids"
                self._emit(
                    "Error",
                    {
                        "where": f"agent.{self.role}.evaluate",
                        "message": f"{self.role}'s verdict on {verdict.proposal_id} cites measurement ids its tools did "
                        f"not return in this step ({cited}); verdict dropped",
                        "agent": self.role,
                        "round": round_,
                        "proposal_id": verdict.proposal_id,
                    },
                )
                continue
            for mid in verdict.evidence_measurement_ids:
                m = surface.measurements.get(mid)
                if m is not None:
                    self.store.record(m)
            kept.append(verdict)
        if not kept:
            raise StepFailed(EVIDENCE_ERROR)
        return EvaluateAllOut(verdicts=kept)


def _context_designs(ctx: StepContext) -> list[Design]:
    """Every design a context names (seeds, proposals, the current choice, the board under debug)."""
    out: list[Design] = []
    if isinstance(ctx, ProposeContext):
        out.extend(ctx.seeded_designs)
        out.extend(p.design for p in ctx.prior_proposals)
    elif isinstance(ctx, EvaluateContext):
        out.extend(p.design for p in ctx.proposals)
    elif isinstance(ctx, ReactContext):
        if ctx.current_choice is not None:
            out.append(ctx.current_choice)
        out.extend(p.design for p in ctx.proposals)
    elif isinstance(ctx, HypothesizeContext | BidContext | UpdateContext | FixContext):
        out.append(ctx.design)
    return out


# --- rate limits (SPEC 10.4) ---------------------------------------------------------------------------------


class RateLimitRelay:
    """A backend rate-limit listener ``(status, resets_at_unix_s)`` that tells the protocol about a warning.

    ``allowed_warning`` becomes :func:`app.protocol.common.report_rate_limit` (a ``RateLimited`` event and
    ``control.concurrency = 1``, the banner), once per warning spell: not again until an ``allowed`` has been
    seen. ``rejected`` is left to the ``RateLimited`` exception the failing step raises (``run_members`` reports
    it with the agent's name and pauses the run), so it is not logged twice; ``allowed`` is not logged at all
    (every CLI step reports one)."""

    def __init__(self, sink: EventSink, control: RunControl) -> None:
        self.sink = sink
        self.control = control
        self.warned = False

    def __call__(self, status: str, resets_at: int | None = None) -> None:
        if status == "allowed":
            self.warned = False
            return
        if status != "allowed_warning" or self.warned:
            return
        self.warned = True
        reset_iso = datetime.fromtimestamp(resets_at, UTC).isoformat() if resets_at else None
        report_rate_limit(self.sink, self.control, None, status, reset_iso)


def relay_rate_limits(backends: Iterable[Any], sink: EventSink, control: RunControl) -> Callable[[], None]:
    """Subscribe one :class:`RateLimitRelay` to every distinct backend that reports rate limits (the agent_sdk
    backend's ``subscribe_rate_limit``); returns a function that unsubscribes them all. Pass the council's
    backends (``[m.backend for m in council]``) and the run's sink and control."""
    relay = RateLimitRelay(sink, control)
    undo: list[Callable[[], None]] = []
    seen: set[int] = set()
    for backend in backends:
        subscribe = getattr(backend, "subscribe_rate_limit", None)
        if id(backend) in seen or not callable(subscribe):
            continue
        seen.add(id(backend))
        undo.append(subscribe(relay))

    def unsubscribe() -> None:
        for fn in undo:
            fn()

    return unsubscribe
