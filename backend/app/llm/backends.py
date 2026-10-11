"""One agent-step interface, several implementations (SPEC 6.2).

Backends live in sibling modules and are loaded lazily by :func:`get_backend` so that importing this
module never pulls in a provider SDK. The data records (``StepBudget``, ``ToolCallRecord``, ``Usage``,
``LLMCallRecord``) are defined in :mod:`app.domain.tools` and re-exported here.
"""

from __future__ import annotations

import importlib
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

from pydantic import BaseModel, Field, field_validator

from app.config import TEST_MODEL_PREFIX, BackendName, Purpose, Settings, get_settings
from app.domain.tools import LLMCallRecord, StepBudget, ToolCallRecord, Usage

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
    "build_model",
    "get_backend",
]


class StepResult[OutT: BaseModel](BaseModel):
    """What one ``run_step`` returns: the validated output plus the accounting the ``LLMCall`` event needs."""

    output: OutT
    tool_calls: list[ToolCallRecord] = Field(default_factory=list)
    usage: Usage = Field(default_factory=Usage)
    model_name: str = ""
    latency_ms: int = 0
    backend: str = Field(default="", description="backend name, for the LLMCall event")

    @field_validator("output", mode="before")
    @classmethod
    def _validated_instance(cls, value: Any) -> Any:
        """A backend returns the step's validated ``output_model`` instance (SPEC 6.3), never a raw dict: an
        unparameterized ``StepResult`` would otherwise wrap the dict in a bare, unusable ``BaseModel``."""
        if not isinstance(value, BaseModel):
            raise ValueError(f"StepResult.output must be a validated Pydantic model instance, not {type(value).__name__}")
        return value

    def llm_call_record(self, agent: str, phase: str, round: int = 0, step: int | None = None) -> LLMCallRecord:
        """The ``LLMCall`` event payload (SPEC 6.2 / 21) for this step."""
        return LLMCallRecord(
            agent=agent,
            phase=phase,
            round=round,
            step=step,
            backend=self.backend,
            model_name=self.model_name,
            input_tokens=self.usage.input_tokens,
            output_tokens=self.usage.output_tokens,
            cost_usd=self.usage.cost_usd,
            latency_ms=self.latency_ms,
            tool_call_count=len(self.tool_calls),
        )


@runtime_checkable
class ToolSurfaceLike(Protocol):
    """Shape of ``app.spice.toolsurface.ToolSurface`` (SPEC 9.5); defined there in M1/M3."""

    async def solve_template(self, **kwargs: Any) -> dict[str, Any]: ...

    async def compile_design(self, **kwargs: Any) -> dict[str, Any]: ...

    async def simulate(self, **kwargs: Any) -> dict[str, Any]: ...

    async def monte_carlo(self, **kwargs: Any) -> dict[str, Any]: ...

    async def compare(self, **kwargs: Any) -> dict[str, Any]: ...

    async def predict_probe(self, **kwargs: Any) -> dict[str, Any]: ...


class AgentBackend(Protocol):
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
    "test": ("app.llm.backend_test", "TestBackend"),
    "agent_sdk": ("app.llm.backend_agent_sdk", "AgentSDKBackend"),
    "pydantic_ai": ("app.llm.backend_pydantic_ai", "PydanticAIBackend"),
}


def _load(module_path: str, name: str):
    try:
        module = importlib.import_module(module_path)
    except ModuleNotFoundError as exc:
        if exc.name == module_path:
            raise RuntimeError(
                f"LLM backend module {module_path} is not implemented yet (planned for M3)"
            ) from exc
        raise
    try:
        return getattr(module, name)
    except AttributeError:
        raise RuntimeError(f"module {module_path} does not define {name}") from None


def get_backend(
    name: str | None = None,
    *,
    purpose: Purpose = "agent",
    role: str | None = None,
    settings: Settings | None = None,
    **kwargs: Any,
) -> AgentBackend:
    """Instantiate a backend (SPEC 5 / 6.2).

    ``get_backend("test")`` builds the named one (``test`` / ``agent_sdk`` / ``pydantic_ai``);
    ``get_backend()`` builds the one the settings resolve for ``purpose`` (``CC_EVALS_BACKEND`` for
    ``evals``, else ``CC_LLM_BACKEND``; a ``test:`` model forces ``test``), optionally for one ``role``.
    Extra keyword arguments go to the backend's constructor. The test backend is named after a configured
    ``test:<name>`` model (``CC_MODEL=test:foo`` logs ``test:foo``), else ``test:canned``.
    """
    if name is None:
        name = (settings or get_settings()).resolve_backend(purpose, role)
    if name == "test" and "model_name" not in kwargs:
        model = (settings or get_settings()).resolve_model(role, purpose)
        if model.startswith(TEST_MODEL_PREFIX):
            kwargs["model_name"] = model
    try:
        module_path, class_name = BACKEND_MODULES[name]
    except KeyError:
        raise ValueError(f"unknown LLM backend {name!r}; choose one of {sorted(BACKEND_MODULES)}") from None
    try:
        cls = _load(module_path, class_name)
    except RuntimeError as exc:
        raise RuntimeError(f"LLM backend {name!r} is not implemented yet: {exc}") from exc
    return cls(**kwargs)


def build_model(role: str | None, purpose: Purpose = "agent", settings: Settings | None = None) -> str | Any:
    """Resolve the model for ``role`` / ``purpose`` (SPEC 6.2), delegating to ``Settings.resolve_model``.

    Resolution order: ``CC_MODEL_AGENT_<ROLE>`` -> ``CC_MODEL_EVALS`` (evals) -> ``CC_MODEL_VISION`` (vision)
    -> ``CC_MODEL``. Returns the model *string* for the ``agent_sdk`` and ``test`` backends; for
    ``pydantic_ai`` it returns the ``pydantic_ai`` ``Model`` built by ``app.llm.backend_pydantic_ai`` (with
    ``FallbackModel`` / ``ConcurrencyLimitedModel`` applied), or the string until that module exists (M3).
    """
    settings = settings or get_settings()
    name = settings.resolve_model(role, purpose)
    if settings.resolve_backend(purpose, role) != "pydantic_ai":
        return name
    try:
        builder = _load("app.llm.backend_pydantic_ai", "build_pydantic_model")
    except RuntimeError:
        return name
    return builder(name, settings)
