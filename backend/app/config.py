"""Settings (SPEC 6.1) read from the environment and the repo-root ``.env``.

Model resolution (SPEC 6.2 ``build_model`` docstring):
``CC_MODEL_AGENT_<ROLE>`` -> ``CC_MODEL_EVALS`` (purpose=evals) -> ``CC_MODEL_VISION`` (purpose=vision) -> ``CC_MODEL``.
Backend: ``CC_EVALS_BACKEND`` when purpose=evals, else ``CC_LLM_BACKEND``; a model spelled ``test:...``
(SPEC 15 / 25) forces the ``test`` backend whatever the backend variables say.
"""

from __future__ import annotations

import shutil
from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import AliasChoices, Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from app.domain.roles import AGENT_ROLES

__all__ = [
    "AGENT_ROLES",
    "REPO_ROOT",
    "TEST_MODEL_PREFIX",
    "BackendName",
    "Purpose",
    "Settings",
    "get_settings",
    "reload_settings",
    "resolve_backend",
    "resolve_model",
]

REPO_ROOT = Path(__file__).resolve().parents[2]
TEST_MODEL_PREFIX = "test:"

BackendName = Literal["agent_sdk", "pydantic_ai", "test"]
Purpose = Literal["agent", "evals", "vision"]


class Settings(BaseSettings):
    # Only the repo-root .env is read: a cwd-relative entry would let a stray .env in whatever directory the
    # server or tests were launched from override project settings (pydantic-settings loads later files last).
    model_config = SettingsConfigDict(
        env_prefix="CC_",
        env_file=str(REPO_ROOT / ".env"),
        env_file_encoding="utf-8",
        env_ignore_empty=True,
        extra="ignore",
        case_sensitive=False,
    )

    # ---- LLM backend ----
    llm_backend: BackendName = "agent_sdk"
    model: str = "sonnet"
    model_fallback: str = Field(default="", description="comma-separated fallback models")
    model_evals: str = ""
    evals_backend: BackendName = "pydantic_ai"
    model_agent_robustness: str = ""
    model_agent_selectivity: str = ""
    model_agent_headroom: str = ""
    model_agent_kit: str = ""
    model_agent_assembly: str = ""
    model_vision: str = ""
    llm_max_concurrency: int = Field(default=4, ge=1)
    llm_temperature: float = Field(default=0.3, ge=0.0, le=2.0)
    agent_sdk_max_turns: int = Field(default=8, ge=1)
    agent_sdk_max_budget_usd: float = Field(default=0.50, ge=0.0)
    agent_sdk_cli_path: str = ""

    # ---- provider keys (no CC_ prefix) ----
    anthropic_api_key: SecretStr | None = Field(default=None, validation_alias=AliasChoices("ANTHROPIC_API_KEY"))
    openrouter_api_key: SecretStr | None = Field(default=None, validation_alias=AliasChoices("OPENROUTER_API_KEY"))
    openai_api_key: SecretStr | None = Field(default=None, validation_alias=AliasChoices("OPENAI_API_KEY"))

    # ---- SPICE ----
    ngspice_path: str = ""
    sim_timeout_s: float = Field(default=20.0, gt=0)
    mc_samples: int = Field(default=50, ge=2)

    # ---- app ----
    runs_dir: Path = Path("./runs")
    port: int = Field(default=8000, ge=1, le=65535)
    agntcy: bool = Field(default=False, description="SPEC 22 optional integration flag")

    @field_validator(
        "model",
        "model_fallback",
        "model_evals",
        "model_agent_robustness",
        "model_agent_selectivity",
        "model_agent_headroom",
        "model_agent_kit",
        "model_agent_assembly",
        "model_vision",
        "ngspice_path",
        "agent_sdk_cli_path",
        mode="before",
    )
    @classmethod
    def _strip(cls, v: object) -> object:
        """A whitespace-only override is no override."""
        return v.strip() if isinstance(v, str) else v

    @field_validator("runs_dir", mode="after")
    @classmethod
    def _anchor_runs_dir(cls, v: Path) -> Path:
        """``~`` is expanded; relative paths are anchored at the repo root (not the cwd), so ``cd backend &&
        uvicorn`` and pytest share the same runs/ (docs/decisions.md)."""
        v = v.expanduser()
        return v if v.is_absolute() else (REPO_ROOT / v).resolve()

    # ---- derived ----
    @property
    def fallback_models(self) -> list[str]:
        return [m.strip() for m in self.model_fallback.split(",") if m.strip()]

    def resolve_model(self, role: str | None = None, purpose: Purpose = "agent") -> str:
        if role:
            override = getattr(self, f"model_agent_{role.lower()}", "")
            if override:
                return override
        if purpose == "evals" and self.model_evals:
            return self.model_evals
        if purpose == "vision" and self.model_vision:
            return self.model_vision
        return self.model

    def resolve_backend(self, purpose: Purpose = "agent", role: str | None = None) -> BackendName:
        if self.resolve_model(role, purpose).startswith(TEST_MODEL_PREFIX):
            return "test"
        return self.evals_backend if purpose == "evals" else self.llm_backend

    def ngspice(self) -> str | None:
        """Configured or discovered ngspice executable, or None when not found."""
        if self.ngspice_path:
            return self.ngspice_path if Path(self.ngspice_path).exists() else None
        return shutil.which("ngspice")


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()


def reload_settings() -> Settings:
    """Drop the cached settings (tests change the environment between cases)."""
    get_settings.cache_clear()
    return get_settings()


def resolve_model(role: str | None = None, purpose: Purpose = "agent") -> str:
    return get_settings().resolve_model(role, purpose)


def resolve_backend(purpose: Purpose = "agent", role: str | None = None) -> BackendName:
    return get_settings().resolve_backend(purpose, role)
