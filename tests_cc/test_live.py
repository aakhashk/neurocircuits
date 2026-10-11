"""Real model calls (your Claude login). Skipped unless CC_LIVE=1."""

from __future__ import annotations

import asyncio
import os

import pytest
from circuit_council.agents.base import CouncilAgent
from circuit_council.agents.tools import MeasurementStore, ToolSurface
from circuit_council.domain.steps import IntakeContext, ProposeContext
from circuit_council.domain.tools import StepBudget
from circuit_council.llm.backends import get_backend

pytestmark = [pytest.mark.live, pytest.mark.skipif(os.environ.get("CC_LIVE") != "1", reason="set CC_LIVE=1")]


def test_intake_and_one_proposal_on_agent_sdk(tmp_path):
    backend = get_backend("agent_sdk")
    store = MeasurementStore()
    holder = {}
    factory = lambda: ToolSurface(holder.get("brief"), store, tmp_path)  # noqa: E731
    sink = type("Sink", (), {"emit": lambda self, k, p=None: None})()
    intake = CouncilAgent("intake", backend, factory, StepBudget(max_tool_calls=2, max_turns=6), sink)
    brief = asyncio.run(intake.intake(IntakeContext(request="RC low-pass filter with 1 kHz cutoff for a 1 Vpp signal")))
    assert len(brief.checks) >= 3 and brief.nodes and brief.analyses
    holder["brief"] = brief.model_copy(update={"questions": []})
    agent = CouncilAgent("minimalist", backend, factory, StepBudget(max_tool_calls=8, max_turns=16), sink)
    out = asyncio.run(agent.propose(ProposeContext(brief=holder["brief"], round=1)))
    assert "R" in out.netlist and len(agent.last_calls) >= 1
