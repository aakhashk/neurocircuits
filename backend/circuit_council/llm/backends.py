"""One agent-step interface, three implementations: ``test`` (offline), ``agent_sdk`` (Claude Code), ``pydantic_ai``."""

from __future__ import annotations

import importlib
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

from pydantic import BaseModel, Field, field_validator

from circuit_council.config import TEST_MODEL_PREFIX, BackendName, Purpose, Settings, get_settings
from circuit_council.domain.tools import LLMCallRecord, StepBudget, ToolCallRecord, Usage

__all__ = [
    "BACKEND_MODULES",
    "AgentBackend",
    "BackendName",
    "LLMCallRecord",
    "Purpose",
    "StepBudget",
    "StepResult",
    "ToolCallRecord",
    "ToolSurfaceLike",
    "Usage",
    "get_backend",
]


class StepResult[OutT: BaseModel](BaseModel):
    output: OutT
    tool_calls: list[ToolCallRecord] = Field(default_factory=list)
    usage: Usage = Field(default_factory=Usage)
    model_name: str = ""
    latency_ms: int = 0
    backend: str = ""

    @field_validator("output", mode="before")
    @classmethod
    def _instance(cls, value: Any) -> Any:
        if not isinstance(value, BaseModel):
            raise ValueError("StepResult.output must be a validated model instance")
        return value


@runtime_checkable
class ToolSurfaceLike(Protocol):
    async def simulate(self, **kwargs: Any) -> dict[str, Any]: ...

    async def run_checks(self, **kwargs: Any) -> dict[str, Any]: ...

    async def render_schematic(self, **kwargs: Any) -> dict[str, Any]: ...

    async def part_info(self, **kwargs: Any) -> dict[str, Any]: ...


class AgentBackend(Protocol):
    name: str

    async def run_step(
        self,
        role: str,
        user_prompt: str,
        output_model: type[BaseModel],
        tools: ToolSurfaceLike,
        budget: StepBudget,
        purpose: Purpose = "agent",
        images: list[Path] | None = None,
    ) -> StepResult[Any]: ...


BACKEND_MODULES: dict[str, tuple[str, str]] = {
    "test": ("circuit_council.llm.backend_test", "TestBackend"),
    "agent_sdk": ("circuit_council.llm.backend_agent_sdk", "AgentSdkBackend"),
    "pydantic_ai": ("circuit_council.llm.backend_pydantic_ai", "PydanticAIBackend"),
}


def get_backend(name: str | None = None, *, purpose: Purpose = "agent", settings: Settings | None = None, **kwargs: Any) -> AgentBackend:
    settings = settings or get_settings()
    if name is None:
        name = settings.resolve_backend(purpose)
    if name == "test" and "model_name" not in kwargs:
        model = settings.resolve_model(None, purpose)
        if model.startswith(TEST_MODEL_PREFIX):
            kwargs["model_name"] = model
    if name == "agent_sdk":
        kwargs.setdefault("step_timeout_s", settings.step_timeout_s)
    if name in ("agent_sdk", "pydantic_ai"):
        kwargs.setdefault("settings", settings)
    if name == "test":
        kwargs.pop("models", None)
    try:
        module_path, class_name = BACKEND_MODULES[name]
    except KeyError:
        raise ValueError(f"unknown LLM backend {name!r}; choose one of {sorted(BACKEND_MODULES)}") from None
    module = importlib.import_module(module_path)
    return getattr(module, class_name)(**kwargs)
