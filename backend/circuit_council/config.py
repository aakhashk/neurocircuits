"""Settings: every ``CC_*`` variable, read from the environment and the repo-root ``.env``."""

from __future__ import annotations

import os
import shutil
from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import AliasChoices, Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

REPO_ROOT = Path(__file__).resolve().parents[2]
BackendName = Literal["test", "agent_sdk", "pydantic_ai"]
Purpose = Literal["agent", "intake", "vision"]
TEST_MODEL_PREFIX = "test"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="CC_",
        env_file=str(REPO_ROOT / ".env"),
        env_file_encoding="utf-8",
        env_ignore_empty=True,
        extra="ignore",
        case_sensitive=False,
    )

    # ---- LLM ----
    llm_backend: BackendName = "agent_sdk"
    model: str = "sonnet"
    model_fallback: str = Field(default="", description="comma-separated fallback models")
    model_intake: str = Field(default="", description="model for the intake step; empty = CC_MODEL")
    llm_max_concurrency: int = Field(default=4, ge=1)
    llm_temperature: float = Field(default=0.3, ge=0.0, le=2.0)
    agent_sdk_max_turns: int = Field(default=20, ge=1)
    agent_sdk_max_budget_usd: float = Field(default=1.0, ge=0.0)
    agent_sdk_cli_path: str = ""
    step_timeout_s: float = Field(default=300.0, gt=0)

    # ---- provider keys (no CC_ prefix) ----
    anthropic_api_key: SecretStr | None = Field(default=None, validation_alias=AliasChoices("ANTHROPIC_API_KEY"))
    openrouter_api_key: SecretStr | None = Field(default=None, validation_alias=AliasChoices("OPENROUTER_API_KEY"))
    openai_api_key: SecretStr | None = Field(default=None, validation_alias=AliasChoices("OPENAI_API_KEY"))

    # ---- council ----
    agents: int = Field(default=3, ge=2, le=6, description="how many designer agents sit on the council")
    max_rounds: int = Field(default=2, ge=1, le=4)
    max_fix_rounds: int = Field(default=2, ge=0, le=4)
    tool_calls_per_step: int = Field(default=10, ge=1, le=40)

    # ---- SPICE ----
    ngspice_path: str = ""
    sim_timeout_s: float = Field(default=30.0, gt=0)

    # ---- ASIC tools (official LibreLane release image; no host EDA installation needed) ----
    asic_image: str = "ghcr.io/librelane/librelane:3.0.16"
    asic_wsl_distro: str = ""
    asic_pdk: str = "sky130A"
    asic_pdk_root: Path = Path("./data/pdk")
    asic_clock_period_ns: float = Field(default=10.0, gt=0, le=100000)
    asic_jobs: int = Field(default=2, ge=1, le=4)
    asic_cpus: int = Field(default=2, ge=1, le=32)
    asic_memory_gb: int = Field(default=6, ge=2, le=128)
    asic_tool_timeout_s: float = Field(default=120.0, gt=0)
    asic_flow_timeout_s: float = Field(default=1800.0, gt=0)

    # ---- app ----
    runs_dir: Path = Path("./runs")
    port: int = Field(default=8080, ge=1, le=65535)

    # ---- local messaging ----
    fabric_inbox_timeout_s: float = Field(default=5.0, gt=0, le=120, description="how long an agent waits for the proposals it expects")

    @field_validator(
        "model", "model_fallback", "model_intake", "ngspice_path", "agent_sdk_cli_path", mode="before",
    )  # fmt: skip
    @classmethod
    def _strip(cls, v: object) -> object:
        return v.strip() if isinstance(v, str) else v

    @field_validator("runs_dir", "asic_pdk_root", mode="after")
    @classmethod
    def _anchor(cls, v: Path) -> Path:
        v = v.expanduser()
        return v if v.is_absolute() else (REPO_ROOT / v).resolve()

    @property
    def fallback_models(self) -> list[str]:
        return [m.strip() for m in self.model_fallback.split(",") if m.strip()]

    def resolve_model(self, role: str | None = None, purpose: Purpose = "agent") -> str:
        if purpose == "intake" and self.model_intake:
            return self.model_intake
        return self.model

    def resolve_backend(self, purpose: Purpose = "agent", role: str | None = None) -> BackendName:
        if self.resolve_model(role, purpose).startswith(TEST_MODEL_PREFIX):
            return "test"
        return self.llm_backend

    def ngspice(self) -> str | None:
        if self.ngspice_path:
            return self.ngspice_path if Path(self.ngspice_path).exists() else None
        return shutil.which("ngspice")


def _env_file_disabled() -> bool:
    """``CC_ENV_FILE=none`` ignores the repo-root ``.env`` (tests and ``make check`` stay offline whatever it says)."""
    return os.environ.get("CC_ENV_FILE", "").strip().lower() in ("none", "off", "0")


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings(_env_file=None) if _env_file_disabled() else Settings()  # type: ignore[call-arg]


def reload_settings() -> Settings:
    get_settings.cache_clear()
    return get_settings()
