"""The role prompts (SPEC 10, 10.2) and the role table / council factory (app.agents.roles)."""

from __future__ import annotations

import re

import pytest
from app.agents.roles import PROMPTS_DIR, ROLE_SPECS, build_council, common_prompt, system_prompt
from app.config import Settings
from app.domain.roles import AGENT_ROLES, PHASE1_ROLES
from app.domain.tools import StepBudget
from app.llm.backend_test import TestBackend
from app.spice.toolsurface import TOOL_NAMES

SPEC_RULES = [
    "1. You are one voice on a council. You own exactly one objective. Argue for it; do not pretend to be neutral.",
    "2. Every number you state must come from a tool result in this turn. If you have not simulated it, do not claim it.",
    "3. Rationales ≤ 120 words, arguments ≤ 80 words, plain English for a non-engineer. Name the measurement and the value.",
    "4. When new information arrives, say explicitly whether your position is unchanged, softened, or reversed, and why.",
    "5. You may be overruled. If so, state your dissent in one sentence; it will be recorded.",
]
MEASUREMENTS = ("gain_db", "rejection_db", "f0_actual", "q_actual", "vpp", "dc", "clip_fraction", "headroom_v", "det_v", "mc_yield", "settling_s")


def test_spec_rules_are_quoted_verbatim_from_the_spec():
    spec = (PROMPTS_DIR.parents[3] / "SPEC.md").read_text(encoding="utf-8")
    section = spec.split("### 10.2 Prompt rules", 1)[1].split("###", 1)[0]
    for rule in SPEC_RULES:
        assert rule in section, rule


@pytest.mark.parametrize("role", AGENT_ROLES)
def test_every_role_prompt_is_complete(role):
    text = system_prompt(role)
    assert text == (PROMPTS_DIR / f"{role}.md").read_text(encoding="utf-8")
    # the shared block, verbatim, at the end: a backend reading the role file alone gets everything
    assert text.endswith(common_prompt()), f"{role}.md must end with prompts/_common.md verbatim"
    for rule in SPEC_RULES:
        assert rule in text
    for tool in TOOL_NAMES:
        assert f"`{tool}(" in text, tool
    for name in MEASUREMENTS:
        assert name in text, name
    assert "evidence_measurement_ids" in text and "THIS turn" in text and "fill every field" in text
    words = len(re.findall(r"\S+", text))
    assert words < 600, f"{role}.md has {words} words"
    spec = ROLE_SPECS[role]
    assert "## Hard constraint" in text and "## Phase 2 bias" in text and "## Objective" in text
    for kind in spec.bias_kinds:
        assert kind in text, (role, kind)


def test_objective_formulas_are_in_the_prompts():
    assert "clamp((rejection_db(f) − min_rejection_db) / 20, 0, 1)" in system_prompt("selectivity")
    assert "Score = mc_yield" in system_prompt("robustness") and "mc_yield < 0.5" in system_prompt("robustness")
    assert "(1 − clip_fraction)" in system_prompt("headroom") and "clip_fraction > 0.02" in system_prompt("headroom")
    kit = system_prompt("kit")
    assert "0.1 × (number of distinct values not in the kit)" in kit and "0.2 × (MCP6004 packages" in kit
    assert "never veto" in system_prompt("assembly")


def test_unknown_role_has_no_prompt():
    with pytest.raises(KeyError):
        system_prompt("marketing")


def test_build_council_phases_and_model_overrides():
    settings = Settings(_env_file=None, llm_backend="test", model="test:canned", model_agent_kit="test:kit-special")
    backend = TestBackend()
    phase1 = build_council(backend, lambda: None, StepBudget(), None, phase=1, settings=settings)  # type: ignore[arg-type]
    assert [a.role for a in phase1] == list(PHASE1_ROLES)
    phase2 = build_council(backend, lambda: None, None, None, phase=2, settings=settings)  # type: ignore[arg-type]
    assert [a.role for a in phase2] == list(AGENT_ROLES)
    assert {a.role: a.model_name for a in phase2}["kit"] == "test:kit-special"
    assert {a.model_name for a in phase2 if a.role != "kit"} == {"test:canned"}
    assert all(a.backend is backend and a.budget == StepBudget() for a in phase2)
    # a factory per role (e.g. lambda role: get_backend(role=role))
    made = []
    per_role = build_council(lambda role: made.append(role) or TestBackend(model_name=role), lambda: None, phase=1, settings=settings)  # type: ignore[arg-type]
    assert made == list(PHASE1_ROLES) and [a.backend.model_name for a in per_role] == list(PHASE1_ROLES)
    with pytest.raises(ValueError):
        build_council(backend, lambda: None, phase=3, settings=settings)  # type: ignore[arg-type]
    # CC_LLM_BACKEND=test with a real CC_MODEL: the test backend answers, so its name is logged, not "sonnet"
    plain = Settings(_env_file=None, llm_backend="test", model="sonnet")
    assert {a.model_name for a in build_council(backend, lambda: None, phase=2, settings=plain)} == {"test:canned"}  # type: ignore[arg-type]
