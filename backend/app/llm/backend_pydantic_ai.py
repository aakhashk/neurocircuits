"""The ``pydantic_ai`` backend (SPEC 6.2 pydantic_ai row, 6.3, 6.4, 10.3, 21): direct API calls, any provider.

One agent step is one ``pydantic_ai.Agent`` run::

    Agent(model, output_type=output_model, retries=2, instructions=<role prompt>,
          tools=<the six ToolSurface methods bound to this step's surface>,
          model_settings=ModelSettings(temperature=CC_LLM_TEMPERATURE, timeout=...))

- **Models** come from ``Settings.resolve_model(role, purpose)`` as ``provider:model`` strings handed to
  ``pydantic_ai.models.infer_model`` (``anthropic:``, ``openai:`` -> Responses API, ``openrouter:``,
  ``ollama:`` -> needs ``OLLAMA_BASE_URL``). ``test`` / ``test:...`` builds ``TestModel`` (offline). Keys from the
  repo ``.env`` (read by ``Settings``, not exported to the process) are passed to the provider explicitly.
  ``CC_MODEL_FALLBACK`` wraps the model in ``FallbackModel(primary, *fallbacks)`` (API errors, 4xx/5xx,
  timeouts and connection errors move to the next model; validation failures retry on the same model), and
  every model is wrapped in ``ConcurrencyLimitedModel`` with one shared ``ConcurrencyLimiter``
  (``CC_LLM_MAX_CONCURRENCY``). Subscription prefixes (``openai-codex:``, ``github-copilot:``) are refused
  (SPEC 6.2 "API keys only").
- **Tools** are plain async functions, one per surface method, each taking one Pydantic argument model from
  ``ToolSurface.tool_specs()``; pydantic-ai derives the JSON schema from it (a single model-like parameter is
  flattened, so the model sees the argument model's own fields) and validates the call before the surface
  runs. The surface answers budget exhaustion and simulation errors as ``{"error", "error_kind"}`` payloads,
  which reach the model as ordinary tool results; a ``BudgetExhausted`` / ``SimError`` / ``FaultNotApplicable``
  *raised* by a surface becomes ``ToolFailed`` (a failed tool result the model sees, without spending the
  tool's retries) instead of escaping ``run()``.
- **Budgets** (SPEC 10.3): the surface enforces tool calls and Monte Carlo runs per step; the run is also
  capped at ``budget.max_turns + retries`` model requests (``UsageLimits``) so a model that keeps calling an
  exhausted surface cannot loop.
- **Failures** (SPEC 6.3): output validation exhausted (``UnexpectedModelBehavior``), the request limit
  (``UsageLimitExceeded``), API / HTTP / connection errors (``ModelAPIError``, ``FallbackExceptionGroup``,
  ``httpx`` / ``OSError`` / timeouts) and model configuration errors (missing key, unknown provider) are raised
  as ``StepFailed(reason)``, which the protocol logs as an abstention. A step that failed after model requests
  carries what they used (``usage``, ``model_name``, ``latency_ms``, ``tool_calls`` on the ``StepFailed``, from
  ``capture_run_messages``), so it still gets its ``LLMCall`` event (SPEC 6.2 "every step").
- **Accounting** (SPEC 21): ``result.usage`` (a property) gives tokens; cost is summed per response with
  ``app.llm.costs.estimate_cost`` (``None`` when any responding model is not in ``costs.yaml``); ``model_name``
  is the model that produced the final response, so a fallback shows up as the fallback's name.
"""

from __future__ import annotations

import logging
import mimetypes
import os
import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import httpx
from pydantic import BaseModel
from pydantic_ai import (
    AbstractConcurrencyLimiter,
    Agent,
    BinaryContent,
    ConcurrencyLimitedModel,
    ConcurrencyLimiter,
    FallbackExceptionGroup,
    ModelAPIError,
    ModelHTTPError,
    ModelSettings,
    Tool,
    ToolFailed,
    UnexpectedModelBehavior,
    UsageLimitExceeded,
    UsageLimits,
    UserError,
    capture_run_messages,
)
from pydantic_ai.messages import ModelMessage, ModelResponse, RetryPromptPart, ToolCallPart
from pydantic_ai.models import Model, infer_model
from pydantic_ai.models.fallback import FallbackModel
from pydantic_ai.models.test import TestModel
from pydantic_ai.providers import Provider, infer_provider, infer_provider_class

from app.config import TEST_MODEL_PREFIX, Purpose, Settings, get_settings
from app.domain.errors import BudgetExhausted, FaultNotApplicable, SimError, StepFailed
from app.domain.tools import StepBudget, ToolCallRecord, Usage
from app.llm.backends import StepResult, ToolSurfaceLike
from app.llm.costs import estimate_cost
from app.spice.toolsurface import StepScope, ToolSurface

__all__ = [
    "COUNCIL_RULES",
    "DEFAULT_REQUEST_TIMEOUT_S",
    "OUTPUT_RETRIES",
    "PROMPTS_DIR",
    "PydanticAIBackend",
    "PydanticAiBackend",
    "build_pydantic_model",
    "resolve_pydantic_model",
    "role_prompt",
    "shared_limiter",
    "surface_tools",
]

log = logging.getLogger(__name__)

BACKEND_NAME = "pydantic_ai"
#: SPEC 6.2 / 6.3: validation failures retry on the same model twice, then the step abstains
OUTPUT_RETRIES = 2
#: per-request timeout handed to the provider client (``ModelSettings.timeout``); tests pass a short one
DEFAULT_REQUEST_TIMEOUT_S = 120.0
#: SPEC 6.2: pydantic_ai uses API keys only; these prefixes are subscription access and are refused
REFUSED_PREFIXES: tuple[str, ...] = ("openai-codex:", "github-copilot:")
#: provider name (as pydantic-ai parses ``provider:model``) -> ``Settings`` attribute holding its key
_PROVIDER_KEYS: dict[str, str] = {
    "anthropic": "anthropic_api_key",
    "openai": "openai_api_key",
    "openai-chat": "openai_api_key",
    "openai-responses": "openai_api_key",
    "openrouter": "openrouter_api_key",
}
#: role prompts live beside the agents (SPEC 10 ``agents/prompts/<role>.md``); read as files, never imported
PROMPTS_DIR = Path(__file__).resolve().parents[1] / "agents" / "prompts"
#: SPEC 10.2 prompt rules, used in the generic prompt of a role that has no prompt file
COUNCIL_RULES = """\
Rules:
1. You are one voice on a council. You own exactly one objective. Argue for it; do not pretend to be neutral.
2. Every number you state must come from a tool result in this turn. If you have not simulated it, do not claim it.
3. Rationales ≤ 120 words, arguments ≤ 80 words, plain English for a non-engineer. Name the measurement and \
the value.
4. When new information arrives, say explicitly whether your position is unchanged, softened, or reversed, and why.
5. You may be overruled. If so, state your dissent in one sentence; it will be recorded."""

PromptSource = Mapping[str, str] | Callable[[str], str]

_LIMITERS: dict[int, ConcurrencyLimiter] = {}


# --- models ----------------------------------------------------------------------------------------------------


def shared_limiter(max_running: int) -> ConcurrencyLimiter:
    """The process-wide limiter for ``max_running`` concurrent LLM requests (one per value, created once)."""
    limiter = _LIMITERS.get(max_running)
    if limiter is None:
        limiter = _LIMITERS[max_running] = ConcurrencyLimiter(max_running=max_running, name="circuit-council-llm")
    return limiter


def _is_test_model(name: str) -> bool:
    return name == "test" or name.startswith(TEST_MODEL_PREFIX)


def _provider_factory(settings: Settings) -> Callable[[str], Provider[Any]]:
    """``infer_provider`` with the key from ``Settings`` (env var or repo ``.env``) when one is configured."""

    def factory(provider_name: str) -> Provider[Any]:
        attr = _PROVIDER_KEYS.get(provider_name)
        secret = getattr(settings, attr, None) if attr else None
        if secret is not None and secret.get_secret_value():
            return infer_provider_class(provider_name)(api_key=secret.get_secret_value())  # type: ignore[call-arg]
        return infer_provider(provider_name)

    return factory


def resolve_pydantic_model(name: str, settings: Settings | None = None) -> Model:
    """One ``provider:model`` string -> a pydantic-ai ``Model`` (no wrappers). ``test`` / ``test:`` -> TestModel.

    Raises ``UserError`` for a missing key, an unknown provider or a refused subscription prefix.
    """
    settings = settings or get_settings()
    name = name.strip()
    if _is_test_model(name):
        return TestModel()
    if ":" not in name:
        raise UserError(
            f"model {name!r} is not a pydantic-ai 'provider:model' string (Claude model aliases such as 'sonnet' only "
            "work on the agent_sdk backend); use e.g. anthropic:claude-sonnet-4-5"
        )
    if name.startswith(REFUSED_PREFIXES):
        raise UserError(f"model {name!r}: subscription-access providers are not supported; use an API-key provider")
    if name.startswith("ollama:") and not os.environ.get("OLLAMA_BASE_URL"):
        raise UserError(f"model {name!r} needs OLLAMA_BASE_URL (e.g. http://localhost:11434/v1)")
    return infer_model(name, provider_factory=_provider_factory(settings))


def build_pydantic_model(
    name: str,
    settings: Settings | None = None,
    *,
    fallbacks: Sequence[str] | None = None,
    limiter: AbstractConcurrencyLimiter | None = None,
) -> Model:
    """``name`` (+ ``CC_MODEL_FALLBACK`` unless ``fallbacks`` is given) as one wrapped model (SPEC 6.2).

    ``FallbackModel(primary, *fallbacks)`` when there are fallbacks, always inside ``ConcurrencyLimitedModel``
    sharing ``limiter`` (default: the process-wide limiter for ``CC_LLM_MAX_CONCURRENCY``). A fallback entry
    that is not ``provider:model`` (an agent_sdk alias such as ``sonnet``) is skipped with a warning.
    """
    settings = settings or get_settings()
    primary = resolve_pydantic_model(name, settings)
    names = list(settings.fallback_models if fallbacks is None else fallbacks)
    fallback_models: list[Model] = []
    for fb in names:
        fb = fb.strip()
        if not fb or fb == name.strip():
            continue
        if ":" not in fb and fb != "test":
            log.warning("CC_MODEL_FALLBACK entry %r is not provider:model; skipped for the pydantic_ai backend", fb)
            continue
        fallback_models.append(resolve_pydantic_model(fb, settings))
    model: Model = FallbackModel(primary, *fallback_models) if fallback_models else primary
    return ConcurrencyLimitedModel(model, limiter=limiter or shared_limiter(settings.llm_max_concurrency))


# --- prompts ---------------------------------------------------------------------------------------------------


def role_prompt(role: str, prompts: PromptSource | None = None, prompts_dir: Path = PROMPTS_DIR) -> str:
    """The role's system prompt: ``prompts`` (mapping or callable) first, then ``<prompts_dir>/<role>.md``,
    else a generic council prompt with the SPEC 10.2 rules."""
    if prompts is not None:
        if callable(prompts):
            return prompts(role)
        if role in prompts:
            return prompts[role]
    path = prompts_dir / f"{role}.md"
    if path.is_file():
        return path.read_text(encoding="utf-8")
    return f"You are the {role} agent on Circuit Council, a council of circuit-design agents.\n\n{COUNCIL_RULES}"


# --- tools -----------------------------------------------------------------------------------------------------


def _tool_specs(surface: Any) -> dict[str, tuple[type[BaseModel], str]]:
    specs = getattr(type(surface), "tool_specs", None)
    return specs() if callable(specs) else ToolSurface.tool_specs()


def _make_tool(surface: Any, name: str, args_model: type[BaseModel], description: str) -> Tool[Any]:
    method = getattr(surface, name)

    async def call(arguments: BaseModel) -> dict[str, Any]:
        # only the keys the model sent: the surface re-validates and records exactly what was asked
        kwargs = arguments.model_dump(exclude_unset=True)
        try:
            return await method(**kwargs)
        except BudgetExhausted as exc:
            raise ToolFailed(f"budget exhausted: {exc}") from exc
        except SimError as exc:
            raise ToolFailed(f"simulation failed: {exc.stderr_excerpt}") from exc
        except FaultNotApplicable as exc:
            raise ToolFailed(f"fault not applicable: {exc}") from exc

    # pydantic-ai reads the signature through get_type_hints: give the closure the real argument model
    call.__name__ = call.__qualname__ = name
    call.__doc__ = description
    call.__annotations__ = {"arguments": args_model, "return": dict[str, Any]}
    return Tool(call, takes_ctx=False, name=name, description=description)


def surface_tools(surface: ToolSurfaceLike | None) -> list[Tool[Any]]:
    """The six SPEC 9.5 tools bound to ``surface`` (those it implements), for ``Agent(tools=...)``."""
    if surface is None:
        return []
    return [
        _make_tool(surface, name, model, desc)
        for name, (model, desc) in _tool_specs(surface).items()
        if callable(getattr(surface, name, None))
    ]


class _StepRecords:
    """Scopes one step on the surface and collects its ``ToolCallRecord``s.

    When the caller already began a step (``surface.scope`` set: phase, round, budget chosen by the protocol),
    the backend runs inside it and picks this step's records out of ``surface.records`` by scope; otherwise it
    begins a ``StepScope(agent=role, budget=budget)`` itself and ends it afterwards.
    """

    def __init__(self, surface: Any, role: str, budget: StepBudget) -> None:
        self.surface = surface
        records = getattr(surface, "records", None)
        self.start = len(records) if isinstance(records, list) else 0
        self.owns_scope = False
        self.scope: StepScope | None = getattr(surface, "scope", None)
        if self.scope is None and callable(getattr(surface, "begin_step", None)):
            surface.begin_step(StepScope(agent=role, budget=budget))
            self.owns_scope = True
            self.scope = surface.scope

    def finish(self) -> list[ToolCallRecord]:
        if self.owns_scope:
            return list(self.surface.end_step())
        records = getattr(self.surface, "records", None)
        if not isinstance(records, list):
            return []
        sc = self.scope
        new = records[self.start :]
        if sc is None:
            return list(new)
        return [r for r in new if (r.agent, r.phase, r.round, r.step) == (sc.agent, sc.phase, sc.round, sc.step)]


def _rejected_calls(messages: Sequence[ModelMessage], tool_names: set[str], scope: StepScope | None, role: str) -> list[
    ToolCallRecord
]:
    """Tool calls pydantic-ai rejected before the surface ran (argument validation), as failed records, so the
    ToolCall log shows them as the agent_sdk backend's surface-side validation does."""
    calls: dict[str, ToolCallPart] = {}
    out: list[ToolCallRecord] = []
    for msg in messages:
        for part in msg.parts:
            if isinstance(part, ToolCallPart) and part.tool_name in tool_names:
                calls[part.tool_call_id] = part
            elif isinstance(part, RetryPromptPart) and part.tool_name in tool_names:
                call = calls.get(part.tool_call_id)
                content = part.content if isinstance(part.content, str) else _validation_text(part.content)
                out.append(
                    ToolCallRecord(
                        agent=scope.agent if scope else role,
                        phase=scope.phase if scope else "design",
                        round=scope.round if scope else 0,
                        step=scope.step if scope else None,
                        tool=part.tool_name,
                        args=call.args_as_dict() if call is not None else {},
                        result_summary="invalid_args",
                        ok=False,
                        error=f"invalid arguments for {part.tool_name}: {content}"[:2000],
                    )
                )
    return out


def _validation_text(errors: Any) -> str:
    try:
        return "; ".join(f"{'.'.join(str(x) for x in e.get('loc', ())) or 'args'}: {e.get('msg')}" for e in errors)
    except (TypeError, AttributeError):
        return str(errors)


# --- accounting and errors -------------------------------------------------------------------------------------


def _responses(messages: Sequence[ModelMessage]) -> list[ModelResponse]:
    return [m for m in messages if isinstance(m, ModelResponse)]


def _cost(responses: Sequence[ModelResponse], fallback_name: str) -> float | None:
    """USD summed per response (each priced by the model that produced it); None if any is unpriced."""
    total = 0.0
    for r in responses:
        c = estimate_cost(r.model_name or fallback_name, r.usage.input_tokens, r.usage.output_tokens)
        if c is None:
            return None
        total += c
    return total


def _short(text: Any, limit: int = 300) -> str:
    s = " ".join(str(text).split())
    return s if len(s) <= limit else s[: limit - 3] + "..."


def _api_error_text(exc: BaseException) -> str:
    if isinstance(exc, ModelHTTPError):
        return f"{exc.model_name}: HTTP {exc.status_code} {_short(exc.body or exc.message)}"
    if isinstance(exc, ModelAPIError):
        return f"{exc.model_name}: {_short(exc.message)}"
    return f"{type(exc).__name__}: {_short(exc)}"


def _failure_reason(exc: BaseException, label: str, retries: int, request_limit: int) -> str | None:
    """A plain-English ``StepFailed`` reason for a step-level failure, or None for a real bug (re-raised)."""
    if isinstance(exc, FallbackExceptionGroup):
        parts = "; ".join(_api_error_text(e) for e in exc.exceptions)
        return f"{label}: every model failed ({parts})"
    if isinstance(exc, UsageLimitExceeded):
        return f"{label}: step stopped after {request_limit} model requests ({_short(exc.message)})"
    if isinstance(exc, UnexpectedModelBehavior):
        msg = exc.message
        if "output" in msg.lower() and "retr" in msg.lower():
            return f"{label}: output failed validation {retries + 1} times ({_short(msg)})"
        return f"{label}: unexpected model behaviour ({_short(msg)})"
    if isinstance(exc, ModelAPIError):
        return f"{label}: model API error ({_api_error_text(exc)})"
    if isinstance(exc, httpx.HTTPError | ConnectionError | TimeoutError):
        return f"{label}: connection error ({type(exc).__name__}: {_short(exc)})"
    if isinstance(exc, UserError):
        return f"{label}: model configuration error ({_short(exc)})"
    return None


# --- the backend -----------------------------------------------------------------------------------------------


class PydanticAIBackend:
    """``AgentBackend`` over pydantic-ai (SPEC 6.2). Construct with no arguments to use the settings.

    ``model`` overrides settings resolution (a pydantic-ai ``Model`` or ``provider:model`` string, e.g. a
    ``FunctionModel`` in tests); it is still wrapped in the shared ``ConcurrencyLimitedModel``. ``prompts``
    supplies role prompts (mapping or callable) ahead of ``agents/prompts/<role>.md``.
    """

    name = BACKEND_NAME

    def __init__(
        self,
        settings: Settings | None = None,
        *,
        model: Model | str | None = None,
        prompts: PromptSource | None = None,
        request_timeout_s: float | None = DEFAULT_REQUEST_TIMEOUT_S,
        retries: int = OUTPUT_RETRIES,
        limiter: AbstractConcurrencyLimiter | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.request_timeout_s = request_timeout_s
        self.retries = retries
        self.limiter = limiter or shared_limiter(self.settings.llm_max_concurrency)
        self._model_override = model
        self._prompts = prompts
        self._models: dict[tuple[str, ...], Model] = {}

    # -- configuration ------------------------------------------------------------------------------------------

    def build_model(self, role: str | None, purpose: Purpose = "agent") -> Model:
        """The wrapped model for ``role`` / ``purpose`` (SPEC 6.2 resolution order), cached per configuration."""
        if self._model_override is not None:
            key: tuple[str, ...] = ("<override>",)
            if key not in self._models:
                base = self._model_override
                inner = resolve_pydantic_model(base, self.settings) if isinstance(base, str) else base
                self._models[key] = ConcurrencyLimitedModel(inner, limiter=self.limiter)
            return self._models[key]
        name = self.settings.resolve_model(role, purpose)
        key = (name, *self.settings.fallback_models)
        if key not in self._models:
            self._models[key] = build_pydantic_model(name, self.settings, limiter=self.limiter)
        return self._models[key]

    def model_settings(self) -> ModelSettings:
        ms = ModelSettings(temperature=self.settings.llm_temperature)
        if self.request_timeout_s is not None:
            ms["timeout"] = self.request_timeout_s
        return ms

    def system_prompt(self, role: str) -> str:
        return role_prompt(role, self._prompts)

    # -- one step -----------------------------------------------------------------------------------------------

    async def run_step(
        self,
        role: str,
        user_prompt: str,
        output_model: type[BaseModel],
        tools: ToolSurfaceLike | None,
        budget: StepBudget,
        purpose: Purpose = "agent",
        images: list[Path] | None = None,
    ) -> StepResult[Any]:
        started = time.perf_counter()
        label = f"{role} ({BACKEND_NAME})"
        try:
            model = self.build_model(role, purpose)
        except (UserError, ValueError) as exc:
            raise StepFailed(f"{label}: model configuration error ({_short(exc)})") from exc
        label = f"{role} ({BACKEND_NAME}, {model.model_name})"
        tool_list = surface_tools(tools)
        agent = Agent(
            model,
            output_type=output_model,
            retries=self.retries,
            instructions=self.system_prompt(role),
            tools=tool_list,
            model_settings=self.model_settings(),
            name=role,
        )
        request_limit = budget.max_turns + self.retries
        prompt: str | list[Any] = user_prompt if not images else [user_prompt, *(_image(p) for p in images)]
        step = _StepRecords(tools, role, budget) if tools is not None else None
        tool_names = {t.name for t in tool_list}
        with capture_run_messages() as captured:
            try:
                result = await agent.run(prompt, usage_limits=UsageLimits(request_limit=request_limit))
            except Exception as exc:
                records = step.finish() if step is not None else []
                reason = _failure_reason(exc, label, self.retries, request_limit)
                if reason is None:
                    raise
                log.warning("step failed: %s", reason)
                failure = StepFailed(reason)
                _attach_usage(failure, captured, model.model_name, started, records, tool_names, step, role)
                raise failure from exc
        records = step.finish() if step is not None else []

        messages = result.all_messages()
        responses = _responses(messages)
        last = result.response
        model_name = last.model_name or model.model_name
        if last.failed_attempts:
            log.warning(
                "%s: answered by fallback %s after %s",
                label,
                model_name,
                "; ".join(f"{a.model_name}: {a.error or a.outcome}" for a in last.failed_attempts),
            )
        usage = result.usage
        records += _rejected_calls(messages, tool_names, step.scope if step else None, role)
        latency_ms = int((time.perf_counter() - started) * 1000)
        log.info(
            "llm step role=%s backend=%s model=%s requests=%d in=%d out=%d tools=%d latency_ms=%d",
            role, BACKEND_NAME, model_name, usage.requests, usage.input_tokens, usage.output_tokens,
            len(records), latency_ms,
        )  # fmt: skip
        return StepResult(
            output=result.output,
            tool_calls=records,
            usage=Usage(
                input_tokens=usage.input_tokens,
                output_tokens=usage.output_tokens,
                cost_usd=_cost(responses, model_name),
            ),
            model_name=model_name,
            latency_ms=latency_ms,
            backend=BACKEND_NAME,
        )


def _attach_usage(
    failure: StepFailed,
    messages: Sequence[ModelMessage],
    default_model: str,
    started: float,
    records: list[ToolCallRecord],
    tool_names: set[str],
    step: _StepRecords | None,
    role: str,
) -> None:
    """What a failed step used, on its ``StepFailed`` (as the agent_sdk backend does), for the ``LLMCall`` event.
    Nothing is attached when no model request was answered (e.g. a missing key)."""
    responses = _responses(messages)
    if not responses:
        return
    model_name = responses[-1].model_name or default_model
    failure.usage = Usage(  # type: ignore[attr-defined]
        input_tokens=sum(r.usage.input_tokens for r in responses),
        output_tokens=sum(r.usage.output_tokens for r in responses),
        cost_usd=_cost(responses, model_name),
    )
    failure.model_name = model_name  # type: ignore[attr-defined]
    failure.latency_ms = int((time.perf_counter() - started) * 1000)  # type: ignore[attr-defined]
    failure.tool_calls = records + _rejected_calls(messages, tool_names, step.scope if step else None, role)  # type: ignore[attr-defined]


def _image(path: Path) -> BinaryContent:
    media_type = mimetypes.guess_type(str(path))[0] or "image/png"
    return BinaryContent(data=Path(path).read_bytes(), media_type=media_type)


#: the spelling used in the M3 task text; ``app.llm.backends.BACKEND_MODULES`` loads ``PydanticAIBackend``
PydanticAiBackend = PydanticAIBackend
