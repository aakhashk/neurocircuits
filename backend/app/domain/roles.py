"""Naming contracts from CLAUDE.md that every layer shares: agent role ids and topology labels."""

from __future__ import annotations

from typing import Literal

AgentRole = Literal["selectivity", "robustness", "headroom", "kit", "assembly"]

#: every council role, in the order the UI lists them
AGENT_ROLES: tuple[str, ...] = ("selectivity", "robustness", "headroom", "kit", "assembly")
#: phase 1 (design negotiation) uses four roles; Assembly joins for phase 2 (SPEC 10)
PHASE1_ROLES: tuple[str, ...] = ("selectivity", "robustness", "headroom", "kit")
PHASE2_ROLES: tuple[str, ...] = AGENT_ROLES

#: the seeded topology menu (SPEC 8.2); agents may counter-propose variants under the same labels
TOPOLOGY_LABELS: tuple[str, ...] = ("3xMFB-Q5", "2xMFB-Q3", "2xMFB-stagger", "1xMFB-Q8+gain")
