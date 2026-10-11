"""``CouncilAgent``: one persona driven by an ``AgentBackend`` through the tool surface."""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from typing import Any, Protocol, TypeVar

from pydantic import BaseModel

from circuit_council.agents.render import render
from circuit_council.agents.tools import StepScope, ToolSurface
from circuit_council.domain.brief import Brief
from circuit_council.domain.errors import StepFailed
from circuit_council.domain.steps import (
    EvaluateContext,
    EvaluateOut,
    FixContext,
    FixOut,
    IntakeContext,
    ProposeContext,
    ProposeOut,
    StepContext,
)
from circuit_council.domain.tools import LLMCallRecord, StepBudget, ToolCallRecord, Usage
from circuit_council.fabric import telemetry
from circuit_council.llm.backends import AgentBackend
from circuit_council.llm.costs import normalized_cost

log = logging.getLogger(__name__)


def shown_measurement_ids(ctx: StepContext) -> set[str]:
    """Measurement ids the prompt of this step shows: the check results of every proposal under evaluation."""
    ids: set[str] = set()
    for view in getattr(ctx, "proposals", None) or []:
        for r in getattr(view, "checks", None) or []:
            mid = getattr(r, "measurement_id", None)
            if mid:
                ids.add(str(mid))
    return ids


OutT = TypeVar("OutT", bound=BaseModel)
SurfaceFactory = Callable[[], ToolSurface]


class EventSink(Protocol):
    def emit(self, kind: str, payload: dict[str, Any] | None = None) -> Any: ...


class CouncilAgent:
    def __init__(
        self,
        persona: str,
        backend: AgentBackend,
        surface_factory: SurfaceFactory,
        budget: StepBudget | None = None,
        sink: EventSink | None = None,
        model_name: str = "",
    ) -> None:
        self.persona = persona
        self.backend = backend
        self.surface_factory = surface_factory
        self.budget = budget or StepBudget()
        self.sink = sink
        self.model_name = model_name
        self.last_calls: list[ToolCallRecord] = []

    def __repr__(self) -> str:
        return f"CouncilAgent({self.persona!r}, {type(self.backend).__name__})"

    async def intake(self, ctx: IntakeContext) -> Brief:
        return await self._step("intake", ctx, Brief, phase="brief", purpose="intake")

    async def propose(self, ctx: ProposeContext) -> ProposeOut:
        return await self._step("propose", ctx, ProposeOut, phase="design", round_=ctx.round)

    async def evaluate(self, ctx: EvaluateContext) -> EvaluateOut:
        return await self._step("evaluate", ctx, EvaluateOut, phase=ctx.phase, round_=ctx.round)

    async def fix(self, ctx: FixContext) -> FixOut:
        return await self._step("fix", ctx, FixOut, phase="fix", round_=ctx.round)

    # -- one step --------------------------------------------------------------------------------------------

    def _emit(self, kind: str, payload: dict[str, Any]) -> None:
        if self.sink is not None:
            self.sink.emit(kind, payload)

    def _llm_event(self, phase: str, round_: int, usage: Usage, model: str, latency_ms: int, calls: int, backend: str, billing: str | None, failed: bool = False, error: str | None = None) -> None:
        cost = None if billing == "subscription" else normalized_cost(model, usage.input_tokens, usage.output_tokens, usage.cost_usd)
        rec = LLMCallRecord(
            agent=self.persona, phase=phase, round=round_, backend=backend, model_name=model or self.model_name,
            input_tokens=usage.input_tokens, output_tokens=usage.output_tokens, cost_usd=cost, latency_ms=latency_ms,
            tool_call_count=calls,
        )  # fmt: skip
        payload = rec.model_dump(mode="json")
        payload["failed"] = failed
        if error:
            payload["error"] = error[:300]
        self._emit("LLMCall", payload)

    async def _step(self, step: str, ctx: StepContext, output_model: type[OutT], *, phase: str, round_: int = 0, purpose: str = "agent") -> OutT:
        """One step inside a ``council.step`` span (a no-op unless CC_OBSERVABILITY is on)."""
        with telemetry.span("council.step", agent=self.persona, step=step, phase=phase, round=round_, model=self.model_name or None):
            return await self._run_step(step, ctx, output_model, phase=phase, round_=round_, purpose=purpose)

    async def _run_step(self, step: str, ctx: StepContext, output_model: type[OutT], *, phase: str, round_: int = 0, purpose: str = "agent") -> OutT:
        surface = self.surface_factory()
        prompt = render(step, self.persona, ctx)
        surface.begin_step(StepScope(agent=self.persona, phase=phase, round=round_, budget=self.budget))
        self._emit("StepStarted", {"agent": self.persona, "step": step, "phase": phase, "round": round_})
        started = time.perf_counter()
        try:
            result = await self.backend.run_step(self.persona, prompt, output_model, surface, self.budget, purpose=purpose)  # type: ignore[arg-type]
        except StepFailed as exc:
            calls = surface.end_step()
            self._after_calls(calls)
            self._llm_event(
                phase, round_, getattr(exc, "usage", None) or Usage(), getattr(exc, "model_name", "") or "",
                getattr(exc, "latency_ms", None) or int((time.perf_counter() - started) * 1000), len(calls),
                getattr(self.backend, "name", ""), getattr(exc, "billing", None), failed=True, error=exc.reason,
            )  # fmt: skip
            raise
        except Exception as exc:  # noqa: BLE001 - never a crash: an abstention
            calls = surface.end_step()
            self._after_calls(calls)
            self._llm_event(phase, round_, Usage(), "", int((time.perf_counter() - started) * 1000), len(calls), getattr(self.backend, "name", ""), None, failed=True, error=str(exc))
            log.warning("%s %s failed: %s", self.persona, step, exc)
            raise StepFailed(f"{type(exc).__name__}: {exc}") from exc
        calls = surface.end_step()
        self._after_calls(calls)
        self._llm_event(phase, round_, result.usage, result.model_name, result.latency_ms, len(calls), result.backend or getattr(self.backend, "name", ""), getattr(result, "billing", None))
        output: Any = result.output
        if not isinstance(output, output_model):
            try:
                output = output_model.model_validate(output.model_dump() if isinstance(output, BaseModel) else output)
            except Exception as exc:  # noqa: BLE001
                raise StepFailed(f"backend returned an invalid {output_model.__name__}: {exc}") from exc
        if isinstance(output, EvaluateOut):
            output = self._checked_evaluation(output, calls, ctx)  # type: ignore[assignment]
        return output

    def _after_calls(self, calls: list[ToolCallRecord]) -> None:
        self.last_calls = calls
        for c in calls:
            self._emit("ToolCall", c.model_dump(mode="json"))
            with telemetry.span("council.tool", agent=self.persona, tool=c.tool, ok=c.ok, measurement_ids=",".join(c.measurement_ids) or None):
                pass  # recorded after the call: the attributes, not the timing, are what the trace needs

    def _checked_evaluation(self, out: EvaluateOut, calls: list[ToolCallRecord], ctx: StepContext) -> EvaluateOut:
        """Keep only verdicts whose evidence ids are simulator measurements this agent could see: produced by this
        step's tool calls, or listed with the proposals' checks in the prompt (the engine's own run_checks on
        every proposal, measured the same way for all). Anything else (a guessed or stale id) drops the verdict."""
        allowed = {mid for c in calls for mid in c.measurement_ids} | shown_measurement_ids(ctx)
        kept = []
        for v in out.verdicts:
            unknown = [m for m in v.evidence_measurement_ids if m not in allowed]
            if unknown:
                log.warning("%s: verdict on %s cites unknown evidence %s; dropped", self.persona, v.proposal_id, unknown[:3])
                continue
            kept.append(v)
        if not kept:
            raise StepFailed("no verdict cited measurements from this step's tool calls or from the checks it was shown")
        return EvaluateOut(verdicts=kept)
