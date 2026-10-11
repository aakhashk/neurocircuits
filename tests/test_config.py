from __future__ import annotations

from pathlib import Path

import pytest
from app.config import (
    AGENT_ROLES,
    REPO_ROOT,
    Settings,
    get_settings,
    reload_settings,
    resolve_backend,
    resolve_model,
)

CC_VARS = [
    "CC_LLM_BACKEND", "CC_MODEL", "CC_MODEL_FALLBACK", "CC_MODEL_EVALS", "CC_EVALS_BACKEND", "CC_MODEL_VISION",
    "CC_RUNS_DIR", "CC_NGSPICE_PATH", "ANTHROPIC_API_KEY", "OPENROUTER_API_KEY", "OPENAI_API_KEY",
] + [f"CC_MODEL_AGENT_{r.upper()}" for r in AGENT_ROLES]


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    for var in CC_VARS:
        monkeypatch.delenv(var, raising=False)
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


def settings() -> Settings:
    return Settings(_env_file=None)


def test_defaults_match_spec_6_1():
    s = settings()
    assert s.llm_backend == "agent_sdk" and s.model == "sonnet" and s.evals_backend == "pydantic_ai"
    assert s.llm_max_concurrency == 4 and s.llm_temperature == 0.3
    assert s.agent_sdk_max_turns == 8 and s.agent_sdk_max_budget_usd == 0.5
    assert s.sim_timeout_s == 20 and s.mc_samples == 50 and s.port == 8000
    assert s.runs_dir == (REPO_ROOT / "runs").resolve()
    assert s.anthropic_api_key is None and s.fallback_models == []


def test_resolution_order(monkeypatch):
    monkeypatch.setenv("CC_MODEL", "base")
    s = settings()
    assert s.resolve_model("kit") == "base" and s.resolve_model(None, "evals") == "base"

    monkeypatch.setenv("CC_MODEL_VISION", "vis")
    monkeypatch.setenv("CC_MODEL_EVALS", "cheap")
    s = settings()
    assert s.resolve_model("kit", "agent") == "base"
    assert s.resolve_model("kit", "evals") == "cheap"
    assert s.resolve_model(None, "vision") == "vis"
    assert s.resolve_model("kit", "vision") == "vis"

    monkeypatch.setenv("CC_MODEL_AGENT_KIT", "kit-special")
    s = settings()
    assert s.resolve_model("kit", "agent") == "kit-special"
    assert s.resolve_model("kit", "evals") == "kit-special"  # per-role override wins over evals
    assert s.resolve_model("Kit") == "kit-special"
    assert s.resolve_model("headroom", "evals") == "cheap"


def test_backend_resolution_and_fallbacks(monkeypatch):
    monkeypatch.setenv("CC_LLM_BACKEND", "test")
    monkeypatch.setenv("CC_EVALS_BACKEND", "agent_sdk")
    monkeypatch.setenv("CC_MODEL_FALLBACK", "a:x, b:y ,")
    s = settings()
    assert s.resolve_backend("agent") == "test" and s.resolve_backend("vision") == "test"
    assert s.resolve_backend("evals") == "agent_sdk"
    assert s.fallback_models == ["a:x", "b:y"]
    monkeypatch.setenv("CC_LLM_BACKEND", "langchain")
    with pytest.raises(ValueError):
        settings()


def test_test_model_prefix_forces_test_backend(monkeypatch):
    """SPEC 15 / 25 spell the smoke backend as ``CC_MODEL=test:``; SPEC 6.1 as ``CC_LLM_BACKEND=test``. Both work."""
    monkeypatch.setenv("CC_MODEL", "test:canned")
    s = settings()
    assert s.llm_backend == "agent_sdk" and s.resolve_backend() == "test" and s.resolve_backend("evals") == "test"
    monkeypatch.setenv("CC_MODEL", "sonnet")
    monkeypatch.setenv("CC_MODEL_AGENT_KIT", "test:canned")
    s = settings()
    assert s.resolve_backend("agent") == "agent_sdk" and s.resolve_backend("agent", role="kit") == "test"


def test_empty_or_blank_env_values_fall_back_to_defaults(monkeypatch):
    monkeypatch.setenv("CC_MODEL_EVALS", "")
    monkeypatch.setenv("CC_LLM_MAX_CONCURRENCY", "")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "")
    monkeypatch.setenv("CC_MODEL_AGENT_KIT", "   ")
    s = settings()
    assert s.model_evals == "" and s.llm_max_concurrency == 4 and s.anthropic_api_key is None
    assert s.model_agent_kit == "" and s.resolve_model("kit") == "sonnet"


def test_runs_dir_expands_home_and_anchors_at_repo_root(monkeypatch):
    monkeypatch.setenv("CC_RUNS_DIR", "~/cc-runs")
    assert settings().runs_dir == Path.home() / "cc-runs"
    monkeypatch.setenv("CC_RUNS_DIR", "scratch/runs")
    assert settings().runs_dir == (REPO_ROOT / "scratch" / "runs").resolve()


def test_only_the_repo_root_dotenv_is_read(tmp_path: Path, monkeypatch):
    (tmp_path / ".env").write_text("CC_MODEL=from-stray-cwd-dotenv\nCC_LLM_BACKEND=test\n")
    monkeypatch.chdir(tmp_path)
    assert Settings.model_config["env_file"] == str(REPO_ROOT / ".env")
    assert Settings().model != "from-stray-cwd-dotenv"


def test_secrets_are_masked(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test-123")
    s = settings()
    assert s.anthropic_api_key.get_secret_value() == "sk-test-123"
    assert "sk-test-123" not in repr(s) and "sk-test-123" not in s.model_dump_json()


def test_module_level_helpers_use_cached_settings(monkeypatch):
    monkeypatch.setenv("CC_MODEL", "m1")
    monkeypatch.setenv("CC_LLM_BACKEND", "test")
    assert reload_settings().model == "m1"
    assert resolve_model("kit") == "m1" and resolve_backend() == "test"
    monkeypatch.setenv("CC_MODEL", "m2")
    assert resolve_model("kit") == "m1"  # cached until reload
    assert reload_settings().model == "m2"
