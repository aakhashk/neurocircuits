"""Provider-agnostic records of what an agent step did (SPEC 6.2, 9.5, 10.3, 21).

These live in ``app.domain`` because the tool surface (``app.spice``), the event fold and the report all
read them; only ``app.llm`` may know about providers.
"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field

from app.domain.ids import new_id


class StepBudget(BaseModel):
    """Per agent per step (SPEC 10.3). The tool surface enforces the first two; agent_sdk also gets max_turns."""

    max_tool_calls: int = Field(default=6, ge=0)
    max_mc_runs: int = Field(default=1, ge=0)
    max_turns: int = Field(default=8, ge=1)


class ToolCallRecord(BaseModel):
    """One tool invocation, in the same shape on every backend (SPEC 9.5). Payload of the ``ToolCall`` event."""

    id: str = Field(default_factory=new_id)
    agent: str
    phase: str
    round: int = 0
    step: int | None = Field(default=None, description="phase-2 debug step, None in phase 1")
    tool: str
    args: dict[str, Any] = Field(default_factory=dict)
    result_summary: str = ""
    measurement_ids: list[str] = Field(
        default_factory=list, description="ids of the Measurements this call produced (for evidence lookup)"
    )
    ok: bool = True
    error: str | None = None
    latency_ms: int = 0


class Usage(BaseModel):
    """Tokens and cost of one LLM step. Model name and latency live on ``StepResult`` (SPEC 6.2)."""

    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float | None = Field(default=None, description="None when the price of the model is unknown")


class LLMCallRecord(BaseModel):
    """Payload of the ``LLMCall`` event, exactly the SPEC 6.2 / 21 fields."""

    agent: str
    phase: str
    round: int = 0
    step: int | None = Field(default=None, description="phase-2 debug step, None in phase 1")
    backend: str
    model_name: str
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float | None = None
    latency_ms: int = 0
    tool_call_count: int = 0
