from __future__ import annotations

import re
from pathlib import Path

import pytest
from app.config import Settings
from app.domain import (
    DEFAULT_REPLAY_POLICY,
    HumanDecision,
    ProtocolError,
    RateLimited,
    ReplayPolicy,
    StepFailed,
)
from app.domain.steps import BidOut, EvaluateAllOut, HypothesizeOut, ProposeOut
from app.llm.backend_test import TestBackend
from app.llm.backends import (
    BACKEND_MODULES,
    LLMCallRecord,
    StepBudget,
    StepResult,
    ToolCallRecord,
    ToolSurfaceLike,
    Usage,
    build_model,
    get_backend,
)
from app.llm.costs import estimate_cost, load_cost_table, normalize_model_id, price_for
from app.protocol.interfaces import (
    Bench,
    CouncilMember,
    HumanGate,
    MeasurementRegistry,
    MeasurementStore,
    NoopRunControl,
    ReplayPolicyGate,
    RunControl,
)
from conftest import make_measurement, make_proposal
from pydantic import ValidationError

REPO_DIR = Path(__file__).resolve().parents[1]
BACKEND_DIR = REPO_DIR / "backend"
APP_DIR = BACKEND_DIR / "app"
PROTOCOL_DIR = APP_DIR / "protocol"


def test_cost_table_and_estimates():
    table = load_cost_table()
    assert {"claude-sonnet-5-5", "claude-opus-5-5", "claude-haiku-4-5"} <= set(table.models)
    assert estimate_cost("claude-sonnet-5-5", 1_000_000, 1_000_000) == pytest.approx(12.0)
    assert estimate_cost("anthropic:claude-sonnet-5-5", 500_000, 0) == pytest.approx(1.0)
    assert estimate_cost("openrouter:anthropic/claude-opus-5-5", 0, 100_000) == pytest.approx(2.0)
    assert estimate_cost("sonnet", 1_000_000, 0) == estimate_cost("claude-sonnet-5-5", 1_000_000, 0)
    assert price_for("claude-sonnet-4-5-20250929") == table.models["claude-sonnet-4-5"]
    assert estimate_cost("gpt-5", 1, 1) is None and estimate_cost("test:canned", 1, 1) is None
    assert normalize_model_id("Anthropic:Claude-Opus-5-5") == "claude-opus-5-5"


def test_haiku_5_5_long_prompt_tier():
    """Pricing page (2026-10-09): up to 100k input tokens $0.10/$0.50 per MTok, over 100k $0.50/$2.50."""
    assert estimate_cost("haiku", 100_000, 1_000) == pytest.approx((100_000 * 0.10 + 1_000 * 0.50) / 1e6)
    assert estimate_cost("claude-haiku-5-5", 100_001, 1_000) == pytest.approx((100_001 * 0.50 + 1_000 * 2.50) / 1e6)
    assert estimate_cost("claude-haiku-4-5", 200_000, 0) == pytest.approx(0.2)  # untiered


def test_budget_defaults_and_step_result_generic():
    b = StepBudget()
    assert (b.max_tool_calls, b.max_mc_runs, b.max_turns) == (6, 1, 8)
    rec = ToolCallRecord(agent="kit", phase="design", tool="simulate", args={"analysis": "ac"})
    assert rec.ok and rec.id and rec.measurement_ids == []
    out = make_proposal()
    res = StepResult[type(out)](
        output=out, tool_calls=[rec], usage=Usage(input_tokens=10), model_name="m", latency_ms=5, backend="test"
    )
    assert res.output.agent == "selectivity" and res.usage.cost_usd is None
    call = res.llm_call_record(agent="kit", phase="design", round=2)
    assert isinstance(call, LLMCallRecord)
    assert call.model_dump() == {
        "agent": "kit", "phase": "design", "round": 2, "step": None, "backend": "test", "model_name": "m",
        "input_tokens": 10, "output_tokens": 0, "cost_usd": None, "latency_ms": 5, "tool_call_count": 1,
    }
    assert res.llm_call_record(agent="kit", phase="debug", step=3).step == 3
    assert ToolCallRecord(agent="kit", phase="debug", step=2, tool="predict_probe").step == 2


def test_get_backend_errors_are_clear():
    with pytest.raises(ValueError, match="unknown LLM backend"):
        get_backend("langchain")
    assert isinstance(get_backend("test"), TestBackend)
    for name in BACKEND_MODULES:
        try:
            get_backend(name)
        except RuntimeError as exc:
            assert "not implemented yet" in str(exc) and BACKEND_MODULES[name][0] in str(exc)


def test_get_backend_without_a_name_resolves_the_purpose(monkeypatch):
    """SPEC 5 / 6.2: ``get_backend()`` builds the backend the settings resolve (CC_EVALS_BACKEND for evals,
    else CC_LLM_BACKEND; a ``test:`` model forces ``test``)."""
    s = Settings(_env_file=None, llm_backend="agent_sdk", model="test:canned", evals_backend="pydantic_ai")
    assert isinstance(get_backend(settings=s), TestBackend)
    assert isinstance(get_backend(purpose="evals", settings=s), TestBackend)
    assert isinstance(get_backend(purpose="vision", role="kit", settings=s), TestBackend)
    s2 = Settings(_env_file=None, llm_backend="agent_sdk", model="sonnet", model_agent_kit="test:x")
    assert isinstance(get_backend(role="kit", settings=s2), TestBackend)
    try:
        backend = get_backend(settings=s2)  # agent_sdk: real once M3 lands, a clear error until then
    except RuntimeError as exc:
        assert "agent_sdk" in str(exc)
    else:
        assert type(backend).__name__ == BACKEND_MODULES["agent_sdk"][1]
    # the cached settings are used when none are passed
    monkeypatch.setenv("CC_MODEL", "test:canned")
    from app.config import reload_settings

    reload_settings()
    try:
        assert isinstance(get_backend(), TestBackend)
    finally:
        reload_settings()


class FakeTools:
    async def solve_template(self, **kw): return {}
    async def compile_design(self, **kw): return {}
    async def simulate(self, **kw): return {}
    async def monte_carlo(self, **kw): return {}
    async def compare(self, **kw): return {}
    async def predict_probe(self, **kw): return {}


def test_tool_surface_stub_is_structural():
    assert isinstance(FakeTools(), ToolSurfaceLike)
    assert not isinstance(object(), ToolSurfaceLike)


async def test_test_backend_returns_validated_canned_outputs():
    backend = TestBackend()
    for model in (ProposeOut, EvaluateAllOut, HypothesizeOut, BidOut):
        res = await backend.run_step("kit", "prompt", model, FakeTools(), StepBudget())
        assert isinstance(res.output, model) and res.backend == "test" and res.model_name == "test:canned"
        assert res.usage.cost_usd == 0.0 and res.llm_call_record("kit", "design").backend == "test"
    hyp = (await backend.run_step("assembly", "p", HypothesizeOut, FakeTools(), StepBudget())).output
    assert hyp.hypotheses[0].fault_kind == "open" and hyp.hypotheses[0].mutation.target == "bpf2.R3"
    custom = TestBackend(outputs={BidOut: lambda role, prompt: {"preferred_probe": "tia_out@dc", "why": role}})
    assert (await custom.run_step("kit", "p", BidOut, FakeTools(), StepBudget())).output.why == "kit"
    with pytest.raises(StepFailed):
        await backend.run_step("kit", "p", Usage, FakeTools(), StepBudget())
    assert backend.calls[0] == ("kit", "ProposeOut")


def test_build_model_follows_resolution_order():
    # agent_sdk (agents and evals) takes Claude Code aliases and returns the resolved string unchanged
    s = Settings(
        _env_file=None, llm_backend="agent_sdk", evals_backend="agent_sdk", model="sonnet",
        model_agent_kit="opus", model_evals="haiku",
    )
    assert build_model("kit", settings=s) == "opus"
    assert build_model("headroom", "evals", settings=s) == "haiku"
    assert build_model(None, settings=s) == "sonnet"
    # pydantic_ai builds the real Model (M3 part C): wrapped in ConcurrencyLimitedModel, named after the primary
    s2 = Settings(
        _env_file=None, llm_backend="pydantic_ai", model="anthropic:claude-sonnet-5-5", anthropic_api_key="sk-ant-dummy"
    )
    assert build_model("kit", settings=s2).model_name == "claude-sonnet-5-5"
    # a test: model still resolves to the test backend, which takes the string
    s3 = Settings(_env_file=None, llm_backend="pydantic_ai", model="test:canned")
    assert build_model("kit", settings=s3) == "test:canned"


def test_rate_limited_is_a_step_failure():
    err = RateLimited("rejected", reset_at="2026-10-09T12:00:00+00:00")
    assert isinstance(err, StepFailed) and err.status == "rejected" and "rejected" in err.reason


async def test_replay_policy_gate():
    gate = ReplayPolicyGate()
    assert isinstance(gate, HumanGate) and gate.policy == ReplayPolicy()
    assert gate.policy.model_dump() == DEFAULT_REPLAY_POLICY
    d = await gate.ask("pick_design", {"pareto_ids": ["p1", "p2"]})
    assert d == HumanDecision(kind="pick_design", payload={"proposal_id": "p1"}, note="replay policy: pick_design -> first_pareto")
    assert (await ReplayPolicyGate({"pick_design": "last_pareto"}).ask("pick_design", {"pareto_ids": ["p1", "p2"]})).payload == {"proposal_id": "p2"}
    assert (await gate.ask("pick_design", {})).kind == "stop"
    assert (await gate.ask("unidentifiable", {})).kind == "stop"
    assert (await gate.ask("unmodeled", {})).payload == {"reason": "unmodeled"}
    assert (await gate.ask("accept_fix", {})).payload == {"accepted": True}
    assert (await ReplayPolicyGate({"accept_fix": "reject"}).ask("accept_fix", {})).payload == {"accepted": False}
    cont = await ReplayPolicyGate({"unidentifiable": "continue"}).ask("unidentifiable", {})
    assert cont.kind == "continue" and cont.payload == {"escalation": "unidentifiable"}
    assert len(gate.decisions) == 5


async def test_replay_policy_gate_rejects_typos_and_bad_payloads():
    with pytest.raises(ValidationError):
        ReplayPolicyGate({"pick_design": "random"})
    with pytest.raises(ValidationError):
        ReplayPolicyGate({"accept_fix": "maybe"})
    gate = ReplayPolicyGate()
    with pytest.raises(ProtocolError, match="unknown escalation"):
        await gate.ask("tea_break", {})
    with pytest.raises(ProtocolError, match="list of proposal ids"):
        await gate.ask("pick_design", {"pareto_ids": "ab"})
    with pytest.raises(ProtocolError):
        await gate.ask("pick_design", {"pareto_ids": {"a": 1}})


async def test_measurement_store_and_run_control():
    store = MeasurementStore()
    assert isinstance(store, MeasurementRegistry)
    m = make_measurement()
    store.record(m)
    assert store.get(m.id) is m and store.get("nope") is None and len(store) == 1
    assert store.resolve([m.id]) == [m]
    with pytest.raises(ProtocolError, match="unknown measurement id"):
        store.resolve([m.id, "nope"])
    control = NoopRunControl(concurrency=2)
    assert isinstance(control, RunControl) and control.concurrency == 2
    assert await control.wait_if_paused() is None


def test_seams_are_structural_protocols():
    class FakeBench:
        async def measure(self, request): ...
        async def acceptance(self, design): return []

    class FakeMember:
        role = "kit"
        async def propose(self, ctx): ...
        async def evaluate(self, ctx): ...
        async def react(self, ctx): ...
        async def hypothesize(self, ctx): ...
        async def bid(self, ctx): ...
        async def update(self, ctx): ...
        async def propose_fix(self, ctx): ...

    assert isinstance(FakeBench(), Bench) and isinstance(FakeMember(), CouncilMember)
    assert not isinstance(object(), Bench)


def _imports(path: Path, pattern: str) -> bool:
    return re.search(pattern, path.read_text(), re.M) is not None


def test_layering_contracts():
    """protocol/ never imports agents or llm; spice/ and circuits/ never import llm, agents or protocol."""
    offenders = [p.name for p in PROTOCOL_DIR.rglob("*.py") if _imports(p, r"^\s*(from|import)\s+app\.(agents|llm)\b")]
    assert offenders == []
    for pkg in ("spice", "circuits"):
        bad = [
            p.name
            for p in (APP_DIR / pkg).rglob("*.py")
            if _imports(p, r"^\s*(from|import)\s+app\.(agents|llm|protocol)\b")
        ]
        assert bad == [], pkg
    assert not _imports(APP_DIR / "domain" / "tools.py", r"^\s*(from|import)\s+app\.(llm|config)\b")


#: SPEC 24.8a's token-store words plus the macOS keychain and the CLI's own config file (assembled from parts so
#: this file does not match the CI grep it mirrors)
TOKEN_STORE_WORDS = ["cred" + "entials", "o" + "auth", "key" + "chain", "find-generic-" + "password", "claude" + "\\.json"]
GUARDED_SUFFIXES = (".py", ".md", ".yaml", ".yml", ".txt", ".json", ".toml", ".cfg", ".ini", ".sh")


def test_sources_never_mention_token_stores():
    """Mirror of the CI grep guard (SPEC 24.8a): no text file under backend, evals, scripts or tests mentions a
    token store (Claude login material, the keychain, the CLI's config). This file is the only exception."""
    words = re.compile("|".join(TOKEN_STORE_WORDS), re.I)
    me = Path(__file__).resolve()
    hits = [
        str(p.relative_to(REPO_DIR))
        for d in ("backend", "evals", "scripts", "tests")
        for p in (REPO_DIR / d).rglob("*")
        if p.is_file()
        and p.suffix in GUARDED_SUFFIXES
        and "__pycache__" not in p.parts
        and p.resolve() != me
        and words.search(p.read_text(errors="ignore"))
    ]
    assert hits == []


def test_llm_never_imports_agents():
    """app.agents depends on app.llm (backends), never the other way round (the test backend reads the prompt's
    data block through app.llm.prompt_block)."""
    offenders = [p.name for p in (APP_DIR / "llm").rglob("*.py") if _imports(p, r"^\s*(from|import)\s+app\.agents\b")]
    assert offenders == []
