"""The ``agent_sdk`` backend (SPEC 6.2 / 6.3 / 10.3 / 10.4): one agent step = one ``claude_agent_sdk.query()``.

Each step spawns an unmodified Claude CLI: ``CC_AGENT_SDK_CLI_PATH`` when set, else the binary bundled with the SDK
(not ``claude`` on PATH, which may be a wrapper script that injects its own settings and hooks; docs/decisions.md
"M3 review fixes"). It authenticates however it is logged in on this machine (the developer's own subscription
or ``ANTHROPIC_API_KEY`` in the environment). This module never reads, stores or forwards sign-in secrets or
keys, never sets ``ANTHROPIC_API_KEY``, and blanks the parent Claude session's ids and messaging token in the
CLI's environment when the app itself runs inside a Claude session.

Council agents get only the six SPICE tools (an in-process MCP server built per step by
:func:`app.llm.sdk_tools.build_mcp_server`); built-in tools are switched off (``tools=[]``) and denied
(``disallowed_tools``), the developer's settings and claude.ai MCP servers are not loaded
(``setting_sources=[]``, ``strict_mcp_config=True``), the CLI runs in a fresh empty temp directory in restricted
mode (``--restricted``: file access confined to that directory) without saving a session transcript
(``--no-session-persistence``), and anything not pre-approved is refused (``permission_mode="dontAsk"``). Prompts
are delivered verbatim (``verbatim_prompts=True``: no ``@path`` file-mention expansion, no slash commands), and
every ``@`` that does not belong to a probe key is replaced by a full-width ``＠`` as a third layer (SPEC 24.8a:
other agents' arguments and user text are relayed into prompts). The output is enforced by the CLI's
JSON-schema mode and validated again with the step's Pydantic model; a schema failure is retried once with
the validation error (and the tool results already obtained) appended to the prompt, then the step fails
with ``StepFailed`` (the protocol logs an abstention).

Accounting: tokens are summed over every model in ``ResultMessage.model_usage`` (Claude Code adds a small
Haiku side call) including cache reads / writes; ``model_name`` is the model that answered. ``Usage.cost_usd``
is ``total_cost_usd`` when the CLI bills an API key and ``None`` on a subscription (``apiKeySource == "none"``
in the init message); the CLI's notional figure is kept in :attr:`SdkStepResult.reported_cost_usd`.

Pacing (SPEC 10.4): :data:`CLI_LIMITER` bounds concurrent CLI processes at ``CC_LLM_MAX_CONCURRENCY``, drops to 1
once a ``RateLimitEvent`` says ``allowed_warning`` or ``rejected``, and goes back to the configured limit at the
next ``allowed`` (the window reset, or the user resumed); listeners registered with ``on_rate_limit`` /
:meth:`AgentSdkBackend.subscribe_rate_limit` get ``(status, resets_at)`` for every event (the CLI wires
:func:`app.agents.base.relay_rate_limits`, which turns a warning into the protocol's ``RateLimited`` event and
concurrency 1). A step that fails after a ``rejected`` event raises :class:`~app.domain.errors.RateLimited` so
the protocol pauses the run.
"""

from __future__ import annotations

import asyncio
import base64
import contextlib
import json
import logging
import mimetypes
import os
import re
import tempfile
import time
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from claude_agent_sdk import (
    AssistantMessage,
    ClaudeAgentOptions,
    ClaudeSDKError,
    CLINotFoundError,
    McpSdkServerConfig,
    RateLimitEvent,
    ResultError,
    ResultMessage,
    SystemMessage,
    ToolUseBlock,
    query,
)
from pydantic import BaseModel, Field, ValidationError

from app.config import Purpose, Settings, get_settings
from app.domain.errors import RateLimited, StepFailed
from app.domain.steps import BidOut, FixOut, HypothesizeOut, UpdateOut
from app.domain.tools import StepBudget, ToolCallRecord, Usage
from app.llm.backends import StepResult, ToolSurfaceLike
from app.llm.sdk_tools import ALLOWED_TOOLS, SERVER_NAME, ToolTrace, build_mcp_server
from app.spice.toolsurface import StepScope

__all__ = [
    "CLI_LIMITER",
    "DISALLOWED_TOOLS",
    "STEP_TIMEOUT_S",
    "STRUCTURED_RETRY_SUBTYPE",
    "AgentSDKBackend",
    "AgentSdkBackend",
    "CliLimiter",
    "RateLimitSnapshot",
    "SdkStepResult",
    "load_role_prompt",
    "usage_from_result",
]

log = logging.getLogger(__name__)

#: SPEC 6.2's list plus the other built-ins that touch files, spawn agents or keep state (belt and braces:
#: ``tools=[]`` already removes every built-in)
DISALLOWED_TOOLS: list[str] = [
    "Bash",
    "Read",
    "Write",
    "Edit",
    "Glob",
    "Grep",
    "WebSearch",
    "WebFetch",
    "Agent",
    "Task",
    "NotebookEdit",
    "TodoWrite",
]
STEP_TIMEOUT_S = 180.0
STRUCTURED_RETRY_SUBTYPE = "error_max_structured_output_retries"
#: the CLI's tag for this app (SPEC 6.2); the Claude Code client itself is never impersonated
CLIENT_ENV = {"CLAUDE_AGENT_SDK_CLIENT_APP": "circuit-council"}
#: variables a parent Claude session exports (when the app is started from inside one). The SDK merges ``env``
#: over ``os.environ`` and cannot unset, so the ones present are passed as empty strings: council CLIs must not
#: inherit the parent's session ids or messaging token (SPEC 6.2 "never forwards ... session tokens").
PARENT_SESSION_ENV = (
    "CLAUDE_CODE_SESSION_ID",
    "CLAUDE_CODE_BRIDGE_SESSION_ID",
    "CLAUDE_CODE_CHILD_SESSION",
    "CLAUDE_CODE_SESSION_ATTENDED",
)
PARENT_SESSION_ENV_PREFIXES = ("CLAUDE_CODE_MESSAGING_",)
#: CLI flags on every step: file access confined to the empty temp cwd, and no session transcript left under
#: ``~/.claude/projects`` (verified live with the bundled CLI 2.1.294: both accepted in stream-json mode)
CLI_EXTRA_ARGS: dict[str, str | None] = {"restricted": None, "no-session-persistence": None}
#: an ``@`` that belongs to a probe key (``bpf1_out@2000Hz/max``, ``gain_out@dc``): kept as it is
_PROBE_AT = re.compile(r"(?<=[A-Za-z0-9_])@(?=(?:dc|\d[\d.e+-]*Hz/(?:min|max|[\d.e+-]+A))(?![\w/~\\-])(?!\.\S))")
FULLWIDTH_AT = "\uff20"
PROMPTS_DIR = Path(__file__).resolve().parents[1] / "agents" / "prompts"
#: characters of earlier tool results carried into the structured-output retry prompt
RETRY_CONTEXT_CHARS = 12_000
_PER_RESULT_CHARS = 3_000

RateLimitListener = Callable[[str, int | None], None]

# --- role prompts -------------------------------------------------------------------------------------------

_RULES = """Rules:
1. You are one voice on a council. You own exactly one objective. Argue for it; do not pretend to be neutral.
2. Every number you state must come from a tool result in this turn. If you have not simulated it, do not claim it.
3. Rationales ≤ 120 words, arguments ≤ 80 words, plain English for a non-engineer. Name the measurement and the value.
4. When new information arrives, say explicitly whether your position is unchanged, softened, or reversed, and why.
5. You may be overruled. If so, state your dissent in one sentence; it will be recorded."""

_OBJECTIVES: dict[str, str] = {
    "selectivity": "rejection of the neighbouring beacons (rejection_db at each reject frequency). You veto any "
    "design whose rejection is below the card's minimum at any reject frequency.",
    "robustness": "Monte Carlo yield (mc_yield) under component tolerances. You veto any design with yield below 0.5.",
    "headroom": "output headroom at the largest input without clipping, and a detector output above threshold at "
    "the smallest input. You veto clipping above 2 % at amp_max or det_v below threshold at amp_min.",
    "kit": "building from the parts in the kit with the least rounding error and the fewest extra values and "
    "chips. You veto any component value that is not in the kit.",
    "assembly": "finding wiring faults on the bench: open, short, swapped parts, missing reference, wrong row.",
}

_ENVIRONMENT = """Your only tools are the circuit tools (solve_template, compile_design, simulate, monte_carlo,
compare, predict_probe). You cannot read or write files, browse, or run commands. Refer to designs by id and cite
the measurement ids the tools return. Give your final answer in the required structured format."""


def neutralise_mentions(text: str) -> str:
    """``text`` with every ``@`` replaced by a full-width ``＠`` except inside probe keys, so no ``@path`` /
    ``@~/...`` / ``@server:resource`` in relayed text can be expanded by the CLI (SPEC 24.8a, third layer after
    ``verbatim_prompts`` and ``--restricted``)."""
    if "@" not in text:
        return text
    keep = {m.start() for m in _PROBE_AT.finditer(text)}
    return "".join(FULLWIDTH_AT if ch == "@" and i not in keep else ch for i, ch in enumerate(text))


def cli_env(environ: dict[str, str] | None = None) -> dict[str, str]:
    """The ``env`` handed to the CLI: the client tag, plus the parent session's variables blanked."""
    environ = dict(os.environ) if environ is None else environ
    blank = {
        k: ""
        for k in environ
        if k in PARENT_SESSION_ENV or any(k.startswith(prefix) for prefix in PARENT_SESSION_ENV_PREFIXES)
    }
    return {**blank, **CLIENT_ENV}


def load_role_prompt(role: str) -> str:
    """The role's system prompt: ``app/agents/prompts/<role>.md`` when present, else a built-in fallback with
    the SPEC 10 objective and the SPEC 10.2 rules. The tool/environment note is appended either way."""
    path = PROMPTS_DIR / f"{role}.md"
    if path.is_file():
        body = path.read_text(encoding="utf-8").strip()
    else:
        objective = _OBJECTIVES.get(role, "your assigned objective")
        body = f"You are the {role.capitalize()} agent on the Circuit Council. Your objective is {objective}\n\n{_RULES}"
    return f"{body}\n\n{_ENVIRONMENT}"


# --- concurrency ------------------------------------------------------------------------------------------


class CliLimiter:
    """Process-wide bound on concurrent Claude agent CLI processes that can be lowered while waiters queue.

    ``asyncio.Semaphore`` can neither shrink nor be shared across the event loops pytest creates, so this is
    a counter plus waiter futures: a release (or a limit change) wakes every waiter and each re-checks.
    The limit is ``CC_LLM_MAX_CONCURRENCY`` until :meth:`lower_to` / :meth:`set_limit` pins it.
    """

    def __init__(self, limit: int | None = None) -> None:
        self._limit = limit
        self._active = 0
        self._waiters: list[asyncio.Future[None]] = []

    @property
    def limit(self) -> int:
        return self._limit if self._limit is not None else get_settings().llm_max_concurrency

    @property
    def active(self) -> int:
        return self._active

    def set_limit(self, n: int) -> None:
        self._limit = max(1, int(n))
        self._wake()

    def lower_to(self, n: int) -> None:
        if n < self.limit:
            log.warning("lowering concurrent Claude agent processes from %d to %d", self.limit, n)
            self.set_limit(n)

    def reset(self) -> None:
        """Back to the configured limit (tests, or after the user resumes a paused run)."""
        self._limit = None
        self._wake()

    def _wake(self) -> None:
        for fut in self._waiters:
            if not fut.done():
                with contextlib.suppress(RuntimeError):  # a future of a closed loop
                    fut.set_result(None)

    async def acquire(self) -> None:
        loop = asyncio.get_running_loop()
        while self._active >= self.limit:
            fut: asyncio.Future[None] = loop.create_future()
            self._waiters.append(fut)
            try:
                await fut
            finally:
                with contextlib.suppress(ValueError):
                    self._waiters.remove(fut)
        self._active += 1

    def release(self) -> None:
        self._active = max(0, self._active - 1)
        self._wake()

    @contextlib.asynccontextmanager
    async def slot(self) -> AsyncIterator[None]:
        await self.acquire()
        try:
            yield
        finally:
            self.release()


#: the module-level limiter every AgentSdkBackend shares (one machine, one subscription window)
CLI_LIMITER = CliLimiter()


# --- results ------------------------------------------------------------------------------------------------


class RateLimitSnapshot(BaseModel):
    """The latest ``RateLimitEvent`` the CLI reported (SPEC 10.4)."""

    status: str
    resets_at: int | None = Field(default=None, description="unix seconds")
    rate_limit_type: str | None = None
    utilization: float | None = None

    @property
    def reset_at_iso(self) -> str | None:
        return datetime.fromtimestamp(self.resets_at, UTC).isoformat() if self.resets_at else None


class SdkStepResult[OutT: BaseModel](StepResult[OutT]):
    """``StepResult`` plus what only the Agent SDK reports (the protocol reads the base fields only)."""

    transcript: list[str] = Field(default_factory=list, description="tool_use names in order, StructuredOutput included")
    attempts: int = 1
    num_turns: int = 0
    session_ids: list[str] = Field(default_factory=list)
    available_tools: list[str] = Field(default_factory=list, description="the tools the CLI offered (init message)")
    billing: Literal["subscription", "api_key", "unknown"] = "unknown"
    reported_cost_usd: float | None = Field(
        default=None, description="the CLI's total_cost_usd (notional when subscription-billed)"
    )
    model_costs_usd: dict[str, float] = Field(default_factory=dict, description="costUSD per model from model_usage")
    rate_limit_status: str | None = None


@dataclass
class _Attempt:
    """What one ``query()`` produced."""

    output_model: type[BaseModel]
    output: BaseModel | None = None
    error: str = ""
    retryable: bool = False
    result: ResultMessage | None = None
    transcript: list[str] = field(default_factory=list)
    assistant_model: str | None = None
    api_key_source: str | None = None
    available_tools: list[str] = field(default_factory=list)
    session_id: str | None = None
    rate_limited: RateLimitSnapshot | None = None
    rate_limit_error: bool = False


def _phase_for(output_model: type[BaseModel]) -> str:
    if issubclass(output_model, FixOut):
        return "fix"
    if issubclass(output_model, HypothesizeOut | BidOut | UpdateOut):
        return "debug"
    return "design"


def _billing(api_key_source: str | None) -> Literal["subscription", "api_key", "unknown"]:
    if api_key_source == "none":
        return "subscription"
    if api_key_source:
        return "api_key"
    return "api_key" if os.environ.get("ANTHROPIC_API_KEY") else "unknown"


def usage_from_result(
    result: ResultMessage | None,
    billing: Literal["subscription", "api_key", "unknown"],
) -> tuple[Usage, float | None, dict[str, float], str | None]:
    """``(Usage, reported_cost_usd, costUSD per model, busiest model id)`` from a ``ResultMessage``.

    Tokens: summed over every model in ``model_usage`` (camelCase keys), cache reads and writes counted as
    input; ``usage`` (snake_case, main model only) is the fallback. ``Usage.cost_usd`` is the CLI's
    ``total_cost_usd`` (or the sum of ``costUSD``) when an API key is billed, ``None`` otherwise.
    """
    if result is None:
        return Usage(), None, {}, None
    model_usage: dict[str, Any] = result.model_usage or {}
    costs: dict[str, float] = {}
    if model_usage:
        tin = tout = 0
        for model, mu in model_usage.items():
            tin += int(mu.get("inputTokens") or 0) + int(mu.get("cacheReadInputTokens") or 0)
            tin += int(mu.get("cacheCreationInputTokens") or 0)
            tout += int(mu.get("outputTokens") or 0)
            if mu.get("costUSD") is not None:
                costs[model] = float(mu["costUSD"])
        busiest = max(model_usage, key=lambda m: int(model_usage[m].get("outputTokens") or 0))
    else:
        u = result.usage or {}
        tin = int(u.get("input_tokens") or 0) + int(u.get("cache_read_input_tokens") or 0)
        tin += int(u.get("cache_creation_input_tokens") or 0)
        tout = int(u.get("output_tokens") or 0)
        busiest = None
    reported = result.total_cost_usd if result.total_cost_usd is not None else (sum(costs.values()) if costs else None)
    cost = reported if billing == "api_key" else None
    return Usage(input_tokens=tin, output_tokens=tout, cost_usd=cost), reported, costs, busiest


def _add_usage(a: Usage, b: Usage) -> Usage:
    cost = None if a.cost_usd is None and b.cost_usd is None else (a.cost_usd or 0.0) + (b.cost_usd or 0.0)
    return Usage(input_tokens=a.input_tokens + b.input_tokens, output_tokens=a.output_tokens + b.output_tokens, cost_usd=cost)


def _parse_output(result: ResultMessage, output_model: type[BaseModel]) -> tuple[BaseModel | None, str]:
    data = result.structured_output
    if data is None or isinstance(data, str):
        text = data if isinstance(data, str) else result.result
        if not text:
            return None, "no structured output was returned"
        try:
            data = json.loads(text)
        except (json.JSONDecodeError, TypeError):
            return None, "the answer was not valid JSON for the required output schema"
    if data is None:
        return None, "no structured output was returned"
    try:
        return output_model.model_validate(data), ""
    except ValidationError as exc:
        return None, f"the answer did not validate against {output_model.__name__}: {exc.errors(include_url=False)}"


def _error_reason(subtype: str | None, errors: list[str] | None, result_text: str | None, fallback: str) -> str:
    parts = [p for p in (subtype, "; ".join(errors or []), (result_text or "")[:300]) if p]
    return ": ".join(parts) if parts else fallback


def _retry_prompt(user_prompt: str, error: str, traces: list[ToolTrace]) -> str:
    lines = [
        user_prompt,
        "",
        "---",
        f"Your previous attempt at this step did not produce a valid answer: {error}",
    ]
    if traces:
        lines.append("Tool results you already obtained in this step (you may cite their measurement ids):")
        budget = RETRY_CONTEXT_CHARS
        for t in traces:
            entry = f"- {t.tool}({json.dumps(t.args, default=str)}) -> {t.result_text[:_PER_RESULT_CHARS]}"
            if len(entry) > budget:
                lines.append("- (further results omitted)")
                break
            lines.append(entry)
            budget -= len(entry)
    lines.append("Answer again, exactly in the required output schema.")
    return "\n".join(lines)


def _image_prompt(text: str, images: list[Path]) -> AsyncIterator[dict[str, Any]]:
    content: list[dict[str, Any]] = [{"type": "text", "text": text}]
    for path in images:
        media = mimetypes.guess_type(path.name)[0] or "image/png"
        data = base64.b64encode(Path(path).read_bytes()).decode("ascii")
        content.append({"type": "image", "source": {"type": "base64", "media_type": media, "data": data}})

    async def stream() -> AsyncIterator[dict[str, Any]]:
        yield {"type": "user", "message": {"role": "user", "content": content}, "parent_tool_use_id": None}

    return stream()


# --- the backend --------------------------------------------------------------------------------------------


class AgentSDKBackend:
    """``AgentBackend`` over ``claude_agent_sdk.query()`` (SPEC 6.2 ``agent_sdk`` row)."""

    name = "agent_sdk"

    def __init__(
        self,
        settings: Settings | None = None,
        *,
        on_rate_limit: RateLimitListener | None = None,
        system_prompts: dict[str, str] | None = None,
        step_timeout_s: float = STEP_TIMEOUT_S,
        limiter: CliLimiter | None = None,
    ) -> None:
        self._settings = settings
        self.system_prompts = dict(system_prompts or {})
        self.step_timeout_s = step_timeout_s
        self.limiter = limiter if limiter is not None else CLI_LIMITER
        self._listeners: list[RateLimitListener] = [on_rate_limit] if on_rate_limit is not None else []
        self.last_rate_limit: RateLimitSnapshot | None = None
        #: True while the limiter is held at 1 because of a warning / rejection (cleared at the next "allowed")
        self._paced = False
        self._warned_fallbacks = False

    # -- configuration -----------------------------------------------------------------------------------

    @property
    def settings(self) -> Settings:
        return self._settings or get_settings()

    def subscribe_rate_limit(self, listener: RateLimitListener) -> Callable[[], None]:
        """Call ``listener(status, resets_at)`` on every ``RateLimitEvent``; returns an unsubscribe function."""
        self._listeners.append(listener)

        def unsubscribe() -> None:
            with contextlib.suppress(ValueError):
                self._listeners.remove(listener)

        return unsubscribe

    def resolve_model(self, role: str | None, purpose: Purpose = "agent") -> str:
        model = self.settings.resolve_model(role, purpose)
        return model.removeprefix("anthropic:")  # Claude Code takes bare ids / aliases

    def fallback_model(self, model: str) -> str | None:
        """The first ``CC_MODEL_FALLBACK`` entry (``ClaudeAgentOptions.fallback_model`` takes one model; the
        others are ignored with a warning, once)."""
        fallbacks = [m.removeprefix("anthropic:") for m in self.settings.fallback_models]
        if len(fallbacks) > 1 and not self._warned_fallbacks:
            self._warned_fallbacks = True
            log.warning(
                "CC_MODEL_FALLBACK lists %d models; the agent_sdk backend uses only the first (%s)", len(fallbacks), fallbacks[0]
            )
        first = fallbacks[0] if fallbacks else None
        return first if first and first != model else None  # falling back to the same model is pointless

    def cli_path(self) -> str | None:
        """``CC_AGENT_SDK_CLI_PATH`` when set, else None: the SDK's bundled, unmodified CLI. ``claude`` on PATH is
        not used on its own (it can be a wrapper that adds ``--settings`` hooks and a session id)."""
        return self.settings.agent_sdk_cli_path or None

    def max_turns(self, budget: StepBudget) -> int:
        """``min(CC_AGENT_SDK_MAX_TURNS, budget.max_turns)``. Every tool call is a turn and the StructuredOutput
        call one more, so a limit below ``max_tool_calls + 2`` can cut a step short; that is warned about, not
        overridden (the setting is the user's)."""
        turns = min(self.settings.agent_sdk_max_turns, budget.max_turns)
        if turns < budget.max_tool_calls + 2:
            log.warning(
                "max_turns %d is below %d tool calls + StructuredOutput + a closing turn; a step may stop early",
                turns, budget.max_tool_calls,
            )  # fmt: skip
        return turns

    def system_prompt(self, role: str) -> str:
        return self.system_prompts.get(role) or load_role_prompt(role)

    def build_options(
        self,
        role: str,
        output_model: type[BaseModel],
        server: McpSdkServerConfig,
        budget: StepBudget,
        purpose: Purpose,
        cwd: str | Path,
        max_budget_usd: float | None = None,
        key_billed: bool | None = None,
    ) -> ClaudeAgentOptions:
        """The SPEC 6.2 options for one ``query()``. ``max_budget_usd`` (default ``CC_AGENT_SDK_MAX_BUDGET_USD``)
        is passed only when the CLI bills a key: ``key_billed`` when known from an earlier attempt's init message,
        else whether ``ANTHROPIC_API_KEY`` is in the environment the CLI inherits."""
        model = self.resolve_model(role, purpose)
        if key_billed is None:
            key_billed = bool(os.environ.get("ANTHROPIC_API_KEY"))
        budget_usd = self.settings.agent_sdk_max_budget_usd if max_budget_usd is None else max_budget_usd
        return ClaudeAgentOptions(
            system_prompt=self.system_prompt(role),
            model=model,
            fallback_model=self.fallback_model(model),
            mcp_servers={SERVER_NAME: server},
            strict_mcp_config=True,  # without it the user's claude.ai MCP servers attach (docs/library-notes.md)
            allowed_tools=list(ALLOWED_TOOLS),
            tools=[],
            disallowed_tools=list(DISALLOWED_TOOLS),
            setting_sources=[],
            permission_mode="dontAsk",
            max_turns=self.max_turns(budget),
            max_budget_usd=budget_usd if key_billed else None,
            output_format={"type": "json_schema", "schema": output_model.model_json_schema()},
            cli_path=self.cli_path(),
            env=cli_env(),
            cwd=str(cwd),
            verbatim_prompts=True,  # no @path expansion, no slash commands (SPEC 24.8a)
            extra_args=dict(CLI_EXTRA_ARGS),
        )

    # -- rate limits -------------------------------------------------------------------------------------

    def _on_rate_limit(self, event: RateLimitEvent) -> RateLimitSnapshot:
        info = event.rate_limit_info
        get = info.get if isinstance(info, dict) else lambda k, d=None: getattr(info, k, d)
        snap = RateLimitSnapshot(
            status=str(get("status", "allowed")),
            resets_at=get("resets_at"),
            rate_limit_type=get("rate_limit_type"),
            utilization=get("utilization"),
        )
        self.last_rate_limit = snap
        if snap.status in ("allowed_warning", "rejected"):
            log.warning("Claude rate limit %s (resets %s)", snap.status, snap.reset_at_iso)
            self.limiter.lower_to(1)
            self._paced = True
        elif snap.status == "allowed" and self._paced:  # the window reset (or the user resumed): back to normal
            log.info("Claude rate limit back to allowed; concurrency restored")
            self._paced = False
            self.limiter.reset()
        for listener in list(self._listeners):
            try:
                listener(snap.status, snap.resets_at)
            except Exception:  # noqa: BLE001 - a broken listener must not fail the step
                log.exception("rate-limit listener failed")
        return snap

    # -- one query() -------------------------------------------------------------------------------------

    async def _attempt(
        self,
        role: str,
        prompt: str,
        output_model: type[BaseModel],
        tools: ToolSurfaceLike,
        budget: StepBudget,
        purpose: Purpose,
        images: list[Path] | None,
        traces: list[ToolTrace],
        max_budget_usd: float | None = None,
        key_billed: bool | None = None,
    ) -> _Attempt:
        att = _Attempt(output_model=output_model)
        server = build_mcp_server(tools, on_call=traces.append)
        prompt = neutralise_mentions(prompt)
        with tempfile.TemporaryDirectory(prefix="cc-agent-") as cwd:
            options = self.build_options(role, output_model, server, budget, purpose, cwd, max_budget_usd, key_billed)
            prompt_arg: Any = _image_prompt(prompt, images) if images else prompt
            try:
                async with contextlib.aclosing(query(prompt=prompt_arg, options=options)) as stream:
                    async for message in stream:
                        self._consume(message, att)
            except ResultError as exc:  # the error ResultMessage was already yielded (docs/library-notes.md)
                subtype = getattr(exc, "subtype", None) or (att.result.subtype if att.result else None)
                att.retryable = subtype == STRUCTURED_RETRY_SUBTYPE
                att.error = _error_reason(subtype, getattr(exc, "errors", None), getattr(exc, "result", None), str(exc))
                return att
            except CLINotFoundError as exc:
                att.error = f"the Claude agent CLI was not found ({exc}); set CC_AGENT_SDK_CLI_PATH or reinstall claude-agent-sdk"
                return att
            except ClaudeSDKError as exc:
                if att.output is not None:  # the answer arrived before the CLI exited badly
                    log.warning("the Claude agent process exited with an error after answering: %s", exc)
                    return att
                att.error = f"the Claude agent process failed: {exc}"
                return att
        rm = att.result
        if rm is None:
            att.error = att.error or "the Claude agent process ended without a result"
        elif rm.is_error or rm.subtype != "success":
            att.retryable = rm.subtype == STRUCTURED_RETRY_SUBTYPE
            att.error = _error_reason(rm.subtype, rm.errors, rm.result, "the Claude agent reported an error")
        elif att.output is None:
            att.retryable = True  # success without a valid object: same remedy as a schema failure
        return att

    def _consume(self, message: Any, att: _Attempt) -> None:
        if isinstance(message, SystemMessage) and message.subtype == "init":
            data = message.data or {}
            att.api_key_source = data.get("apiKeySource")
            att.available_tools = [str(t) for t in data.get("tools") or []]
            att.session_id = data.get("session_id")
        elif isinstance(message, RateLimitEvent):
            snap = self._on_rate_limit(message)
            if snap.status == "rejected":
                att.rate_limited = snap
        elif isinstance(message, AssistantMessage):
            att.assistant_model = message.model or att.assistant_model
            if message.error == "rate_limit":
                att.rate_limit_error = True
            for block in message.content:
                if isinstance(block, ToolUseBlock):
                    att.transcript.append(block.name)
        elif isinstance(message, ResultMessage):
            att.result = message
            att.session_id = message.session_id or att.session_id
            if message.subtype == "success" and not message.is_error:
                att.output, att.error = _parse_output(message, att.output_model)

    # -- the step ----------------------------------------------------------------------------------------

    async def run_step(
        self,
        role: str,
        user_prompt: str,
        output_model: type[BaseModel],
        tools: ToolSurfaceLike,
        budget: StepBudget,
        purpose: Purpose = "agent",
        images: list[Path] | None = None,
    ) -> SdkStepResult[Any]:
        started = time.perf_counter()
        own_step = hasattr(tools, "begin_step") and getattr(tools, "scope", None) is None
        if own_step:  # callers normally begin the step (agent, phase, round); this keeps the budget enforced
            tools.begin_step(StepScope(agent=role, phase=_phase_for(output_model), budget=budget))  # type: ignore[attr-defined]
        traces: list[ToolTrace] = []
        attempts: list[_Attempt] = []
        failure: StepFailed | None = None
        try:
            async with self.limiter.slot():
                await asyncio.wait_for(
                    self._attempts(role, user_prompt, output_model, tools, budget, purpose, images, traces, attempts),
                    timeout=self.step_timeout_s,
                )
        except TimeoutError:
            failure = StepFailed(f"agent step timed out after {self.step_timeout_s:g} s")
        except StepFailed as exc:
            failure = exc
        finally:
            records: list[ToolCallRecord] = _unique(
                tools.end_step() if own_step else [r for t in traces for r in t.records]  # type: ignore[attr-defined]
            )
        parts = self._accounting(attempts, records, started)
        if failure is not None:
            # what the failed step used travels on the exception, for the LLMCall event
            for key in ("usage", "model_name", "latency_ms", "transcript", "tool_calls", "billing"):
                setattr(failure, key, parts[key])
            raise failure
        return SdkStepResult[Any](output=attempts[-1].output, **parts)

    async def _attempts(
        self,
        role: str,
        user_prompt: str,
        output_model: type[BaseModel],
        tools: ToolSurfaceLike,
        budget: StepBudget,
        purpose: Purpose,
        images: list[Path] | None,
        traces: list[ToolTrace],
        attempts: list[_Attempt],
    ) -> None:
        prompt = user_prompt
        budget_usd: float | None = None  # attempt 1: the configured CC_AGENT_SDK_MAX_BUDGET_USD
        key_billed: bool | None = None  # attempt 1: inferred from ANTHROPIC_API_KEY in the environment
        for n in (1, 2):
            att = await self._attempt(
                role, prompt, output_model, tools, budget, purpose, images, traces, budget_usd, key_billed
            )
            attempts.append(att)
            if att.output is not None:
                return
            limited = att.rate_limited or (
                RateLimitSnapshot(status="rejected") if att.rate_limit_error else None
            )
            if limited is not None:
                raise RateLimited(
                    "rejected",
                    reset_at=limited.reset_at_iso,
                    reason=f"Claude usage limit reached: {att.error or 'rate limited'}",
                    rate_limit_type=limited.rate_limit_type,
                    utilization=limited.utilization,
                )
            if att.retryable and n == 1:
                # CC_AGENT_SDK_MAX_BUDGET_USD is per step: the retry gets what the first attempt left, and the
                # init message says whether the CLI bills a key (a CLI logged in with a key, not just the env var)
                key_billed = _billing(att.api_key_source) == "api_key"
                spent = float(att.result.total_cost_usd or 0.0) if att.result is not None else 0.0
                budget_usd = self.settings.agent_sdk_max_budget_usd - spent
                if key_billed and budget_usd <= 0.0:
                    raise StepFailed(f"{att.error}; no step budget left for a retry (CC_AGENT_SDK_MAX_BUDGET_USD)")
                log.info("%s: structured output failed (%s); retrying once", role, att.error)
                prompt = _retry_prompt(user_prompt, att.error, traces)
                continue
            raise StepFailed(att.error or "the agent produced no valid answer")

    def _accounting(self, attempts: list[_Attempt], records: list[ToolCallRecord], started: float) -> dict[str, Any]:
        """Every ``SdkStepResult`` field but ``output``, summed over the attempts."""
        usage = Usage()
        reported: float | None = None
        costs: dict[str, float] = {}
        model_name = ""
        billing: Literal["subscription", "api_key", "unknown"] = "unknown"
        transcript: list[str] = []
        sessions: list[str] = []
        turns = 0
        for att in attempts:
            if att.api_key_source or billing == "unknown":
                billing = _billing(att.api_key_source)
            u, rep, c, busiest = usage_from_result(att.result, billing)
            usage = _add_usage(usage, u)
            if rep is not None:
                reported = (reported or 0.0) + rep
            for k, v in c.items():
                costs[k] = costs.get(k, 0.0) + v
            model_name = att.assistant_model or busiest or model_name
            transcript += att.transcript
            if att.session_id:
                sessions.append(att.session_id)
            turns += att.result.num_turns if att.result else 0
        return {
            "tool_calls": records,
            "usage": usage,
            "model_name": model_name,
            "latency_ms": int((time.perf_counter() - started) * 1000),
            "backend": self.name,
            "transcript": transcript,
            "attempts": len(attempts),
            "num_turns": turns,
            "session_ids": sessions,
            "available_tools": sorted({t for att in attempts for t in att.available_tools}),
            "billing": billing,
            "reported_cost_usd": reported,
            "model_costs_usd": costs,
            "rate_limit_status": self.last_rate_limit.status if self.last_rate_limit else None,
        }


def _unique(records: list[ToolCallRecord]) -> list[ToolCallRecord]:
    """``records`` without repeated ids (a backstop: each MCP handler reports only its own record)."""
    seen: set[str] = set()
    out = []
    for r in records:
        if r.id not in seen:
            seen.add(r.id)
            out.append(r)
    return out


#: ``AgentSDKBackend`` is the name ``app.llm.backends.BACKEND_MODULES`` loads (and tests check); same class
AgentSdkBackend = AgentSDKBackend
