"""Turn a step context into the prompt an agent sees: a short framing plus the data as one fenced JSON block.

The JSON block is also what the offline ``test`` backend reads, so it sees exactly what a model sees.
"""

from __future__ import annotations

import json
from typing import Any

from circuit_council.domain.steps import (
    EvaluateContext,
    FixContext,
    IntakeContext,
    ProposeContext,
    StepContext,
)

MAX_CHARS = 120_000
CLIP = 400


def _framing(step: str, persona: str, ctx: StepContext) -> str:
    if step == "intake":
        assert isinstance(ctx, IntakeContext)
        if ctx.answers:
            return (
                "The person answered the questions of your earlier draft (see answers and draft in the JSON block). "
                "Produce the final brief (schema: Brief): apply the answers, remove the questions, keep everything else "
                "consistent."
            )
        return (
            "Read the request in the JSON block and produce the brief (schema: Brief): node names, test conditions, "
            "analyses, measurable checks, and at most 3 questions whose answers would change the design (always with "
            "a default)."
        )
    if step == "propose":
        assert isinstance(ctx, ProposeContext)
        if ctx.round <= 1 or not ctx.previous:
            return (
                f"Round {max(ctx.round, 1)} of the design negotiation for the brief in the JSON block. You are {persona}. "
                "Propose one complete design for your objective: write the netlist with the brief's node names and "
                "test sources, simulate it (simulate, run_checks) until the numbers convince you, render its schematic "
                "(render_schematic) and answer (schema: ProposeOut). In expected, say what the checks should read."
            )
        own = f" Your own was {ctx.own_previous_id}." if ctx.own_previous_id else ""
        chosen = f" The round's provisional choice was {ctx.last_chosen_id}." if ctx.last_chosen_id else ""
        return (
            f"Round {ctx.round}. Last round's proposals with every agent's verdict and the vetoes are in the JSON "
            f"block.{own}{chosen} Either improve your design in response to the criticism, or back another agent's "
            "design (reuse its netlist, put its proposal id in responding_to) and say why in changes. Simulate before "
            "you answer (schema: ProposeOut)."
        )
    if step == "evaluate":
        assert isinstance(ctx, EvaluateContext)
        own = f" Be fair to your own proposal ({ctx.own_proposal_id})." if ctx.own_proposal_id else ""
        if ctx.phase == "fix":
            return (
                "The chosen design failed the checks listed in failing_before. The JSON block holds candidate fixes "
                "with the checks already run on each. Evaluate every candidate on your objective (schema: "
                "EvaluateOut): does it make the failing checks pass without breaking others? Call run_checks on any "
                "candidate you want to verify yourself, cite measurement ids, and argue in at most 80 words."
                + own
            )
        return (
            f"Evaluate every proposal in the JSON block on YOUR objective ({persona}). For each proposal call "
            "run_checks on its netlist (one call per proposal; use simulate for extra numbers your objective needs), "
            "then give a verdict (schema: EvaluateOut): a score from 0 to 1, hard_fail only when your hard-fail rule "
            "is met (say why), the measurement ids you relied on, an argument of at most 80 words that names the "
            "numbers, and a suggestion the author could act on." + own
        )
    if step == "fix":
        assert isinstance(ctx, FixContext)
        return (
            "The chosen design (version in the JSON block) failed the checks in failing. Propose a fix (schema: "
            "FixOut): the smallest change to the netlist that makes those checks pass without breaking the others. "
            "Run run_checks on your fixed netlist before you answer; list the check ids you fixed in targets. If the "
            "failure needs a different topology, say so in approach and propose it."
            + (
                " Fixes already tried are in previous_fixes with what became of each; do not propose any of them "
                "again, and do not return the version's netlist unchanged."
                if ctx.previous_fixes
                else ""
            )
        )
    return f"Step {step}. Answer with JSON matching the schema."


def _clip(data: Any, limit: int) -> Any:
    if isinstance(data, dict):
        return {k: (_clip(v, limit) if k != "netlist" else v) for k, v in data.items()}
    if isinstance(data, list):
        return [_clip(v, limit) for v in data]
    if isinstance(data, str) and len(data) > limit:
        return data[:limit] + " ..."
    return data


def render(step: str, persona: str, ctx: StepContext) -> str:
    data = ctx.model_dump(mode="json", exclude_none=True)
    data["step"] = step
    text = f"{_framing(step, persona, ctx)}\n\n```json\n{json.dumps(data, separators=(',', ':'))}\n```"
    if len(text) > MAX_CHARS:
        data = _clip(data, CLIP)
        data["truncated"] = True
        text = f"{_framing(step, persona, ctx)}\n\n```json\n{json.dumps(data, separators=(',', ':'))}\n```"
    return text
