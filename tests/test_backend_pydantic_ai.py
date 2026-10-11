"""pydantic-ai backend (SPEC 6.2, 6.3, 6.4, 10.3, 21, 24.8), proven offline with TestModel / FunctionModel.

Only the fallback test talks to the network: it sends one request with a deliberately invalid Anthropic key
(SPEC 24.8 "fallback activates on a bad key") and skips when api.anthropic.com cannot be reached.
"""

from __future__ import annotations

import asyncio
import logging
import socket
from functools import cache
from typing import Any

import pytest
from app.circuits.seeds import seeded_designs
from app.config import AGENT_ROLES, Settings, get_settings, reload_settings
from app.domain.errors import BudgetExhausted, SimError, StepFailed
from app.domain.steps import EvaluateOut
from app.domain.tools import StepBudget
from app.llm import backend_pydantic_ai as bpa
from app.llm.backend_pydantic_ai import (
    PydanticAIBackend,
    build_pydantic_model,
    resolve_pydantic_model,
    role_prompt,
)
from app.llm.backends import build_model, get_backend
from app.scenarios.loader import load_requirement
from app.spice import runner
from app.spice.toolsurface import TOOL_NAMES, StepScope, ToolSurface
from pydantic import BaseModel, Field
from pydantic_ai import BinaryContent, ConcurrencyLimitedModel, models
from pydantic_ai.messages import (
    ModelMessage,
    ModelRequest,
    ModelResponse,
    RetryPromptPart,
    ToolCallPart,
    ToolReturnPart,
)
from pydantic_ai.models.anthropic import AnthropicModel
from pydantic_ai.models.fallback import FallbackModel
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.models.openai import OpenAIResponsesModel
from pydantic_ai.models.openrouter import OpenRouterModel
from pydantic_ai.models.test import TestModel

ENV_VARS = [
    "CC_LLM_BACKEND", "CC_MODEL", "CC_MODEL_FALLBACK", "CC_MODEL_EVALS", "CC_EVALS_BACKEND", "CC_MODEL_VISION",
    "CC_LLM_MAX_CONCURRENCY", "CC_LLM_TEMPERATURE", "ANTHROPIC_API_KEY", "OPENROUTER_API_KEY", "OPENAI_API_KEY",
    "OLLAMA_BASE_URL",
] + [f"CC_MODEL_AGENT_{r.upper()}" for r in AGENT_ROLES]  # fmt: skip

#: SPEC 6.4 / 24.8 model strings: docs/library-notes.md's verified ids plus the M3 task's spellings
SWITCH_MODELS: list[tuple[str, type]] = [
    ("anthropic:claude-sonnet-4-5", AnthropicModel),
    ("openrouter:anthropic/claude-sonnet-4", OpenRouterModel),
    ("openrouter:anthropic/claude-sonnet-4.5", OpenRouterModel),
    ("openai:gpt-4o-mini", OpenAIResponsesModel),
    ("openai:gpt-4o", OpenAIResponsesModel),
]


@pytest.fixture(autouse=True)
def _offline(monkeypatch):
    """No developer env leaks in, and no real provider request unless a test re-enables it."""
    for var in ENV_VARS:
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("PYDANTIC_AI_NO_BANNER", "1")
    monkeypatch.setattr(models, "ALLOW_MODEL_REQUESTS", False)
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


@pytest.fixture(autouse=True, scope="module")
def _shared_cache(tmp_path_factory):
    runner.set_cache_dir(tmp_path_factory.getbasetemp() / "simcache")


def settings(**kw: Any) -> Settings:
    return Settings(_env_file=None, llm_backend="pydantic_ai", **kw)


@cache
def _req():
    return load_requirement("beacon_2khz")


@cache
def _seeds():
    return tuple(seeded_designs(_req()))


def _surface() -> ToolSurface:
    ts = ToolSurface(_req(), mc_samples=4)
    for d in _seeds():
        ts.registry.register(d)
    return ts


class KitNote(BaseModel):
    verdict: str
    score: float = Field(ge=0.0, le=1.0)


def _parts(messages: list[ModelMessage], kind: type) -> list[Any]:
    return [p for m in messages for p in m.parts if isinstance(p, kind)]


def _final(info: AgentInfo, args: dict[str, Any]) -> ModelResponse:
    return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, args)])


def _verdict(ids: list[str], score: float = 0.8) -> dict[str, Any]:
    return {"proposal_id": "p1", "score": score, "hard_fail": False, "evidence_measurement_ids": ids, "argument": "ok"}


# --- (a) TestModel end to end on the real surface -----------------------------------------------------------------


async def test_test_model_runs_every_tool_on_the_real_surface():
    ts = _surface()
    backend = PydanticAIBackend(settings(model="test"))
    result = await backend.run_step("kit", "Score the seeded designs for the kit.", KitNote, ts, StepBudget())
    assert isinstance(result.output, KitNote)
    # TestModel calls every tool once with schema-generated args; the surface answers each (unknown ids,
    # unknown template, predict_probe outside phase 2) with an error payload and records it
    assert sorted(r.tool for r in result.tool_calls) == sorted(TOOL_NAMES)
    assert all(r.agent == "kit" and r.phase == "design" and not r.ok and r.error for r in result.tool_calls)
    assert {r.id for r in result.tool_calls} <= {r.id for r in ts.records}
    assert result.backend == "pydantic_ai" and result.model_name == "test"
    assert result.usage.input_tokens > 0 and result.usage.output_tokens > 0 and result.usage.cost_usd is None
    assert result.latency_ms >= 0
    assert ts.scope is None  # the backend began the step, so it ended it
    llm = result.llm_call_record(agent="kit", phase="design", round=1)
    assert llm.tool_call_count == 6 and llm.backend == "pydantic_ai" and llm.model_name == "test"


@pytest.mark.parametrize("name", ["test", "test:", "test:canned"])
def test_test_model_spellings(name):
    assert isinstance(resolve_pydantic_model(name, settings()), TestModel)
    model = build_pydantic_model(name, settings())
    assert isinstance(model, ConcurrencyLimitedModel) and isinstance(model.wrapped, TestModel)


async def test_concurrent_steps_keep_their_own_records():
    ts = _surface()
    backend = PydanticAIBackend(settings(model="test"))
    roles = ["selectivity", "robustness", "headroom", "kit"]
    results = await asyncio.gather(*(backend.run_step(r, "go", KitNote, ts, StepBudget()) for r in roles))
    for role, res in zip(roles, results, strict=True):
        assert len(res.tool_calls) == 6 and {r.agent for r in res.tool_calls} == {role}
    assert len(ts.records) == 24


# --- (b) FunctionModel: simulate, then cite the measurements ------------------------------------------------------


@pytest.mark.spice
async def test_function_model_evidence_ids_resolve_in_the_surface_registry():
    ts = _surface()
    did = _seeds()[0].id

    def script(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        returns = [p for p in _parts(messages, ToolReturnPart) if p.tool_name == "simulate"]
        if not returns:
            return ModelResponse(parts=[ToolCallPart("simulate", {"design_id": did, "analysis": "ac"})])
        payload = returns[-1].content
        assert "error" not in payload, payload
        rejection = [m["id"] for m in payload["measurements"] if m["name"] == "rejection_db"]
        return _final(info, _verdict(rejection[:3]))

    backend = PydanticAIBackend(settings(), model=FunctionModel(script))
    scope = StepScope(agent="selectivity", phase="design", round=2, budget=StepBudget())
    ts.begin_step(scope)  # the caller scoped the step: the backend runs inside it and leaves it open
    result = await backend.run_step("selectivity", "Evaluate p1.", EvaluateOut, ts, StepBudget())
    assert ts.scope == scope
    assert len(ts.end_step()) == 1

    out = result.output
    assert isinstance(out, EvaluateOut) and len(out.evidence_measurement_ids) == 3
    [rec] = result.tool_calls
    assert rec.tool == "simulate" and rec.ok and rec.agent == "selectivity" and rec.round == 2
    assert set(out.evidence_measurement_ids) <= set(rec.measurement_ids)
    for mid in out.evidence_measurement_ids:
        m = ts.measurements.get(mid)
        assert m is not None and m.id == mid and m.name == "rejection_db" and m.source == "sim"


@pytest.mark.spice
async def test_budget_exhaustion_payload_reaches_the_model():
    ts = _surface()
    did = _seeds()[0].id
    seen: list[str] = []

    def script(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        returns = _parts(messages, ToolReturnPart)
        if len(returns) < 2:
            return ModelResponse(parts=[ToolCallPart("simulate", {"design_id": did, "analysis": "op"})])
        seen.append(str(returns[-1].content))
        return _final(info, {"verdict": "out of budget", "score": 0.5})

    backend = PydanticAIBackend(settings(), model=FunctionModel(script))
    result = await backend.run_step("headroom", "go", KitNote, ts, StepBudget(max_tool_calls=1))
    assert [(r.tool, r.ok) for r in result.tool_calls] == [("simulate", True), ("simulate", False)]
    assert result.tool_calls[1].result_summary == "budget exhausted"
    assert "budget_exhausted" in seen[0] and "1 of 1 tool calls" in seen[0]


class _RaisingSurface:
    """A surface (fake) whose tools raise the domain errors instead of answering error payloads."""

    def __init__(self) -> None:
        self.records: list = []

    async def simulate(self, **kwargs: Any) -> dict[str, Any]:
        raise SimError("timestep too small at t=1.2e-4")

    async def monte_carlo(self, **kwargs: Any) -> dict[str, Any]:
        raise BudgetExhausted("1 of 1 Monte Carlo runs used this step")


async def test_raised_tool_errors_become_failed_results_the_model_sees():
    texts: list[str] = []

    def script(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if len(messages) == 1:
            assert {t.name for t in info.function_tools} == {"simulate", "monte_carlo"}
            return ModelResponse(
                parts=[
                    ToolCallPart("simulate", {"design_id": "d1", "analysis": "ac"}),
                    ToolCallPart("monte_carlo", {"design_id": "d1"}),
                ]
            )
        texts.extend(str(p.content) for p in messages[-1].parts if isinstance(p, ToolReturnPart | RetryPromptPart))
        return _final(info, {"verdict": "could not simulate", "score": 0.1})

    backend = PydanticAIBackend(settings(), model=FunctionModel(script))
    result = await backend.run_step("robustness", "go", KitNote, _RaisingSurface(), StepBudget())
    assert result.output.verdict == "could not simulate"
    joined = " | ".join(texts)
    assert "simulation failed: timestep too small" in joined and "budget exhausted: 1 of 1 Monte Carlo" in joined


async def test_arguments_rejected_by_pydantic_ai_are_logged_as_failed_calls():
    ts = _surface()

    def script(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if len(messages) == 1:
            return ModelResponse(parts=[ToolCallPart("simulate", {"design_id": "x", "analysis": "dc", "bogus": 1})])
        assert _parts(messages, RetryPromptPart), "the model sees the validation error"
        return _final(info, {"verdict": "fine", "score": 0.4})

    backend = PydanticAIBackend(settings(), model=FunctionModel(script))
    result = await backend.run_step("kit", "go", KitNote, ts, StepBudget())
    [rec] = result.tool_calls
    assert rec.tool == "simulate" and not rec.ok and rec.result_summary == "invalid_args"
    assert rec.args == {"design_id": "x", "analysis": "dc", "bogus": 1} and "analysis" in rec.error
    assert ts.records == []  # never reached the surface


# --- (c) fallback on a bad key (SPEC 24.8) -------------------------------------------------------------------------


def _anthropic_reachable() -> bool:
    try:
        socket.create_connection(("api.anthropic.com", 443), timeout=3).close()
        return True
    except OSError:
        return False


async def test_fallback_activates_on_an_invalid_anthropic_key(monkeypatch, caplog):
    if not _anthropic_reachable():
        pytest.skip("api.anthropic.com is not reachable; the bad-key fallback needs one real request")
    monkeypatch.setattr(models, "ALLOW_MODEL_REQUESTS", True)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-invalid")

    # the bad key alone: the step abstains with the provider's 401 in the reason
    alone = PydanticAIBackend(settings(model="anthropic:claude-sonnet-4-5"), request_timeout_s=15)
    with pytest.raises(StepFailed) as failed:
        await asyncio.wait_for(alone.run_step("kit", "Say hello.", KitNote, None, StepBudget()), timeout=60)
    if "connection error" in failed.value.reason or "Connection" in failed.value.reason:
        pytest.skip(f"no usable route to Anthropic: {failed.value.reason}")
    assert "401" in failed.value.reason and "claude-sonnet-4-5" in failed.value.reason

    # the same key with CC_MODEL_FALLBACK=test: FallbackModel(anthropic, TestModel) answers from the fallback
    s = settings(model="anthropic:claude-sonnet-4-5", model_fallback="test")
    backend = PydanticAIBackend(s, request_timeout_s=15)
    model = backend.build_model("kit")
    assert isinstance(model.wrapped, FallbackModel) and model.model_name == "fallback:claude-sonnet-4-5,test"
    with caplog.at_level(logging.WARNING, logger=bpa.__name__):
        result = await asyncio.wait_for(backend.run_step("kit", "Say hello.", KitNote, None, StepBudget()), timeout=60)
    assert isinstance(result.output, KitNote)
    assert result.model_name == "test"
    assert "answered by fallback test after claude-sonnet-4-5" in caplog.text and "401" in caplog.text


# --- (d) validation failure exhausts retries -> StepFailed ---------------------------------------------------------


async def test_output_validation_failure_exhausts_retries():
    calls = 0

    def script(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal calls
        calls += 1
        return _final(info, _verdict(["m1"], score=5.0))  # score must be in [0, 1]

    backend = PydanticAIBackend(settings(), model=FunctionModel(script))
    with pytest.raises(StepFailed) as failed:
        await backend.run_step("selectivity", "go", EvaluateOut, None, StepBudget())
    assert calls == 3  # first answer + retries=2 on the same model (SPEC 6.3)
    assert "output failed validation 3 times" in failed.value.reason and "selectivity" in failed.value.reason
    # SPEC 6.2 "every step records an LLMCall": the three requests' usage rides on the StepFailed
    usage = failed.value.usage  # type: ignore[attr-defined]
    assert usage.input_tokens > 0 and usage.output_tokens > 0
    assert failed.value.model_name.startswith("function") and failed.value.latency_ms >= 0  # type: ignore[attr-defined]


async def test_a_failed_step_through_the_council_agent_logs_its_llm_call():
    """CouncilAgent turns the usage on the StepFailed into the LLMCall event (it used to log nothing)."""
    from app.agents.base import CouncilAgent
    from app.domain.negotiation import Proposal
    from app.domain.steps import EvaluateContext

    def script(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        return _final(info, {"verdicts": [_verdict(["m1"], score=5.0)]})

    class Sink:
        def __init__(self) -> None:
            self.events: list[tuple[str, dict[str, Any]]] = []

        def emit(self, kind: str, payload: dict[str, Any]) -> None:
            self.events.append((kind, payload))

    sink = Sink()
    agent = CouncilAgent("kit", PydanticAIBackend(settings(), model=FunctionModel(script)), _surface, sink=sink)
    design = _seeds()[0]
    ctx = EvaluateContext(requirement=_req(), round=1, proposals=[Proposal(round=1, agent="kit", design=design, rationale="r")])
    with pytest.raises(StepFailed, match="output failed validation 3 times"):
        await agent.evaluate(ctx)
    (llm,) = [p for k, p in sink.events if k == "LLMCall"]
    assert llm["agent"] == "kit" and llm["backend"] == "pydantic_ai" and llm["input_tokens"] > 0


async def test_request_limit_stops_a_looping_model():
    ts = _surface()

    def script(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        return ModelResponse(parts=[ToolCallPart("compare", {"design_id_a": "nope", "design_id_b": "nope"})])

    backend = PydanticAIBackend(settings(), model=FunctionModel(script))
    with pytest.raises(StepFailed) as failed:
        await backend.run_step("kit", "go", KitNote, ts, StepBudget(max_turns=2))
    assert "after 4 model requests" in failed.value.reason
    assert ts.scope is None  # the scope is ended even when the step fails


# --- (e) switching models needs no code change (SPEC 6.4 / 24.8) ---------------------------------------------------


@pytest.fixture
def dummy_keys(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-dummy")
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-dummy")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-dummy")


@pytest.mark.parametrize(("name", "cls"), SWITCH_MODELS)
def test_switching_cc_model_needs_no_code_change(monkeypatch, dummy_keys, name, cls):
    monkeypatch.setenv("CC_LLM_BACKEND", "pydantic_ai")
    monkeypatch.setenv("CC_MODEL", name)
    reload_settings()
    backend = get_backend()  # what the app does: backend and model come from the environment only
    assert isinstance(backend, PydanticAIBackend)
    for role in ("kit", "assembly", None):
        model = backend.build_model(role)
        assert isinstance(model, ConcurrencyLimitedModel) and isinstance(model.wrapped, cls)
        assert model.model_name == name.split(":", 1)[1]
    assert isinstance(build_model("kit").wrapped, cls)  # app.llm.backends.build_model delegates here


def test_keys_from_settings_reach_the_provider(monkeypatch):
    # a key that only the repo .env holds is in Settings but not in os.environ
    s = settings(model="anthropic:claude-sonnet-4-5", anthropic_api_key="sk-ant-from-dotenv")
    model = PydanticAIBackend(s).build_model("kit")
    assert isinstance(model.wrapped, AnthropicModel)
    assert model.wrapped.client.api_key == "sk-ant-from-dotenv"


def test_fallback_chain_and_shared_limiter(dummy_keys):
    s = settings(model="anthropic:claude-sonnet-4-5", model_fallback="openrouter:anthropic/claude-sonnet-4, sonnet, test")
    backend = PydanticAIBackend(s)
    model = backend.build_model("kit")
    fb = model.wrapped
    assert isinstance(fb, FallbackModel)
    assert [type(m) for m in fb.models] == [AnthropicModel, OpenRouterModel, TestModel]  # "sonnet" skipped
    other = backend.build_model("headroom", "evals")
    assert other is model  # same configuration -> the cached model
    s2 = settings(model="openai:gpt-4o-mini", model_agent_kit="anthropic:claude-sonnet-4-5")
    b2 = PydanticAIBackend(s2)
    assert isinstance(b2.build_model("kit").wrapped, AnthropicModel)
    assert isinstance(b2.build_model("robustness").wrapped, OpenAIResponsesModel)
    assert b2.build_model("kit")._limiter is b2.build_model("robustness")._limiter is b2.limiter


@pytest.mark.parametrize(
    ("name", "needle"),
    [
        ("anthropic:claude-sonnet-4-5", "ANTHROPIC_API_KEY"),
        ("openrouter:anthropic/claude-sonnet-4", "OPENROUTER_API_KEY"),
        ("ollama:llama3.2", "OLLAMA_BASE_URL"),
        ("openai-codex:gpt-5", "subscription"),
        ("sonnet", "not a pydantic-ai 'provider:model' string"),
        ("nosuchprovider:model-x", "Unknown provider"),
    ],
)
async def test_model_configuration_errors_are_step_failures(name, needle):
    backend = PydanticAIBackend(settings(model=name))  # constructing never needs a key
    with pytest.raises(StepFailed) as failed:
        await backend.run_step("kit", "go", KitNote, None, StepBudget())
    assert "model configuration error" in failed.value.reason and needle in failed.value.reason


# --- prompts, settings, vision -------------------------------------------------------------------------------------


async def test_instructions_temperature_timeout_and_images_reach_the_model(tmp_path):
    seen: dict[str, Any] = {}
    png = tmp_path / "bench.png"
    png.write_bytes(b"\x89PNG\r\n\x1a\n" + b"\x00" * 16)

    def script(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        first = messages[0]
        assert isinstance(first, ModelRequest)
        seen["instructions"] = info.instructions
        seen["settings"] = dict(info.model_settings or {})
        seen["content"] = first.parts[-1].content
        return _final(info, {"verdict": "read", "score": 1.0})

    s = settings(llm_temperature=0.7)
    backend = PydanticAIBackend(s, model=FunctionModel(script), prompts={"kit": "You are Kit."}, request_timeout_s=9)
    await backend.run_step("kit", "Read the scope.", KitNote, None, StepBudget(), purpose="vision", images=[png])
    assert seen["instructions"] == "You are Kit."
    assert seen["settings"]["temperature"] == 0.7 and seen["settings"]["timeout"] == 9
    text, image = seen["content"]
    assert text == "Read the scope." and isinstance(image, BinaryContent) and image.media_type == "image/png"


def test_role_prompt_falls_back_to_the_council_rules(tmp_path):
    (tmp_path / "kit.md").write_text("Kit prompt from file.", encoding="utf-8")
    assert role_prompt("kit", prompts_dir=tmp_path) == "Kit prompt from file."
    generic = role_prompt("headroom", prompts_dir=tmp_path)
    assert "headroom" in generic and "Every number you state must come from a tool result" in generic
    assert role_prompt("kit", prompts=lambda r: f"callable {r}") == "callable kit"


async def test_cost_is_estimated_from_the_answering_model():
    def script(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        return _final(info, {"verdict": "priced", "score": 0.5})

    backend = PydanticAIBackend(settings(), model=FunctionModel(script, model_name="claude-sonnet-4-5"))
    result = await backend.run_step("kit", "go", KitNote, None, StepBudget())
    u = result.usage
    assert result.model_name == "claude-sonnet-4-5" and u.input_tokens > 0
    assert u.cost_usd == pytest.approx((u.input_tokens * 3.0 + u.output_tokens * 15.0) / 1e6)
