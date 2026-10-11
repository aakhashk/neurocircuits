"""The council's agents: N independent circuit designers, told apart only by number (and, if the person wants,
by model). No fixed personas: each agent weighs simplicity, margins, robustness, buildability and power itself."""

from __future__ import annotations

from functools import cache
from pathlib import Path

from circuit_council.sim.library import catalog_text

PROMPTS_DIR = Path(__file__).resolve().parent / "prompts"
INTAKE_ROLE = "intake"
AGENT_PREFIX = "agent"
MIN_AGENTS, MAX_AGENTS = 2, 6
COLORS = ["#1f77b4", "#d62728", "#2ca02c", "#9467bd", "#ff7f0e", "#17becf"]


def agent_ids(n: int) -> list[str]:
    n = max(MIN_AGENTS, min(MAX_AGENTS, int(n)))
    return [f"{AGENT_PREFIX}{i}" for i in range(1, n + 1)]


def is_agent(role: str) -> bool:
    return role.startswith(AGENT_PREFIX) and role[len(AGENT_PREFIX) :].isdigit()


def agent_number(role: str) -> int:
    return int(role[len(AGENT_PREFIX) :]) if is_agent(role) else 0


def display_name(role: str) -> str:
    if role == INTAKE_ROLE:
        return "Intake"
    if is_agent(role):
        return f"Agent {agent_number(role)}"
    return role.capitalize()


def color(role: str) -> str:
    return COLORS[(agent_number(role) - 1) % len(COLORS)] if is_agent(role) else "#666666"


@cache
def _read(name: str) -> str:
    path = PROMPTS_DIR / f"{name}.md"
    return path.read_text(encoding="utf-8").strip() if path.is_file() else ""


def common_prompt(budget: int = 10) -> str:
    return _read("_common").replace("{catalog}", catalog_text()).replace("{budget}", str(budget))


def system_prompt(role: str, budget: int = 10, n_agents: int | None = None) -> str:
    """The system prompt for an agent (designer.md plus the common rules) or for the intake step."""
    if role == INTAKE_ROLE:
        return _read("intake").replace("{catalog}", catalog_text())
    body = _read("designer") or "You are one of several independent circuit designers on the Circuit Council."
    body = body.replace("{name}", display_name(role)).replace("{n}", str(n_agents or "several"))
    return f"{body}\n\n{common_prompt(budget)}"
