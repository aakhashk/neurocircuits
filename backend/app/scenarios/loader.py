"""Scenario scripts and requirement cards from YAML (SPEC 13).

Parsed files are cached, but every public loader returns a fresh object: a ``constraint`` event edits the
requirement card in place, and that must never leak into the next run (or the next eval case).
"""

from __future__ import annotations

import logging
from functools import cache
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

from app.domain.human import ReplayPolicy
from app.domain.ids import new_id, utc_now
from app.domain.requirement import RequirementCard
from app.yamlutil import yaml_load_path

log = logging.getLogger(__name__)
SCENARIOS_DIR = Path(__file__).parent

ScheduledEventKind = Literal["monte_carlo", "constraint", "scope_capture", "part_limit", "human_override"]


class ScheduledEvent(BaseModel):
    after_round: int = Field(ge=0)
    kind: ScheduledEventKind
    payload: dict = Field(default_factory=dict)
    text: str = ""


class Phase1Config(BaseModel):
    max_rounds: int = Field(default=4, ge=1)
    events: list[ScheduledEvent] = Field(default_factory=list)


class Phase2Config(BaseModel):
    fault: str | None = Field(default=None, description="fault id injected into the replay bench")
    measurement_noise: float = Field(default=0.03, ge=0)
    max_probes: int = Field(default=8, ge=1)
    acceptance_as_evidence: bool = Field(
        default=True,
        description="use the acceptance readings as phase-2 step-0 evidence (SPEC 12.3); false: they start phase 2 "
        "and leave the probe menu, but every bit of evidence comes from a probe (docs/decisions.md)",
    )


class Scenario(BaseModel):
    id: str
    requirement: str = Field(description='requirement card file name, e.g. "beacon_2khz.yaml"')
    mode: Literal["live", "replay"] = "replay"
    phase1: Phase1Config = Field(default_factory=Phase1Config)
    phase2: Phase2Config = Field(default_factory=Phase2Config)
    replay_policy: ReplayPolicy = Field(
        default_factory=ReplayPolicy, description="how replay mode answers human escalations (SPEC 15)"
    )


class ScenarioSummary(BaseModel):
    id: str
    mode: str
    requirement: str
    fault: str | None
    max_rounds: int


def _with_yaml(name: str) -> str:
    return name if name.endswith((".yaml", ".yml")) else f"{name}.yaml"


def _is_requirement(doc: object) -> bool:
    return isinstance(doc, dict) and "target_f0_hz" in doc


def _is_scenario(doc: object) -> bool:
    return isinstance(doc, dict) and "id" in doc and "requirement" in doc and "phase1" in doc


def load_requirement(name: str) -> RequirementCard:
    """A fresh requirement card (new id / created_at per call) from ``beacon_2khz`` or ``beacon_2khz.yaml``."""
    card = _load_requirement(_with_yaml(name))
    return card.model_copy(deep=True, update={"id": new_id(), "created_at": utc_now()})


@cache
def _load_requirement(name: str) -> RequirementCard:
    path = SCENARIOS_DIR / name
    if not path.exists():
        raise FileNotFoundError(f"no requirement card {name!r} in {SCENARIOS_DIR}")
    doc = yaml_load_path(path)
    if not _is_requirement(doc):
        raise ValueError(f"{path.name} is not a requirement card")
    return RequirementCard.model_validate(doc)


def load_scenario(scenario_id: str) -> Scenario:
    """A fresh copy of the scenario script ``beacon-demo-01`` or ``beacon-demo-01.yaml``."""
    return _load_scenario(_with_yaml(scenario_id)).model_copy(deep=True)


@cache
def _load_scenario(scenario_id: str) -> Scenario:
    path = SCENARIOS_DIR / scenario_id
    if not path.exists():
        raise FileNotFoundError(f"no scenario {scenario_id!r} in {SCENARIOS_DIR}")
    doc = yaml_load_path(path)
    if not _is_scenario(doc):
        raise ValueError(f"{path.name} is not a scenario script")
    scenario = Scenario.model_validate(doc)
    _load_requirement(_with_yaml(scenario.requirement))  # fail early if the card is missing or malformed
    return scenario


def list_scenarios() -> list[ScenarioSummary]:
    """Every valid scenario in the package directory; a malformed file is logged and skipped."""
    out: list[ScenarioSummary] = []
    for path in sorted(SCENARIOS_DIR.glob("*.y*ml")):
        try:
            doc = yaml_load_path(path)
            if not _is_scenario(doc):
                continue
            sc = Scenario.model_validate(doc)
        except Exception as exc:  # noqa: BLE001 - one bad file must not hide the others
            log.warning("scenario file %s skipped: %s", path.name, exc)
            continue
        out.append(
            ScenarioSummary(
                id=sc.id, mode=sc.mode, requirement=sc.requirement, fault=sc.phase2.fault, max_rounds=sc.phase1.max_rounds
            )
        )
    return out
