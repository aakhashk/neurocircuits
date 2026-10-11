"""Credibility updates (SPEC 11.3, 12.4): computed from ground truth, never from rhetoric.

Every function is pure and returns a new ``{agent: credibility}`` dict; values are clamped to
``[CRED_MIN, CRED_MAX]`` and an agent that is not in the input dict starts at 1.0.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence

CRED_MIN = 0.5
CRED_MAX = 2.0
#: SPEC 11.3: ``credibility *= 1 + PHASE1_GAIN * rho``
PHASE1_GAIN = 0.5
#: SPEC 12.4: ``credibility *= 1 + PHASE2_GAIN * (delta posterior mass of the agent's hypotheses)``
PHASE2_GAIN = 0.3


def clamp(value: float, lo: float = CRED_MIN, hi: float = CRED_MAX) -> float:
    return min(hi, max(lo, value))


def ranks(values: Sequence[float]) -> list[float]:
    """1-based ranks, ascending, ties get the average rank (fractional ranking)."""
    n = len(values)
    order = sorted(range(n), key=lambda i: values[i])
    out = [0.0] * n
    i = 0
    while i < n:
        j = i
        while j + 1 < n and values[order[j + 1]] == values[order[i]]:
            j += 1
        average = (i + j) / 2.0 + 1.0
        for k in range(i, j + 1):
            out[order[k]] = average
        i = j + 1
    return out


def spearman(a: Sequence[float], b: Sequence[float]) -> float:
    """Spearman rank correlation of two equally long sequences; 0 for n < 2 or when either has no variance."""
    if len(a) != len(b):
        raise ValueError("spearman needs two sequences of the same length")
    n = len(a)
    if n < 2:
        return 0.0
    ra, rb = ranks(a), ranks(b)
    mean_a = sum(ra) / n
    mean_b = sum(rb) / n
    cov = sum((x - mean_a) * (y - mean_b) for x, y in zip(ra, rb, strict=True))
    var_a = sum((x - mean_a) ** 2 for x in ra)
    var_b = sum((y - mean_b) ** 2 for y in rb)
    if var_a <= 0.0 or var_b <= 0.0:
        return 0.0
    return cov / math.sqrt(var_a * var_b)


def update_phase1(
    credibility: Mapping[str, float],
    agent_scores_by_proposal: Mapping[str, Mapping[str, float]],
    mc_yield_by_proposal: Mapping[str, float],
) -> dict[str, float]:
    """SPEC 11.3: ``credibility[a] = clamp(credibility[a] * (1 + 0.5 * rho))`` where ``rho`` is the Spearman
    correlation between agent ``a``'s score ordering and the Monte Carlo yield ordering of the proposals
    both sides have numbers for. With fewer than two common proposals ``rho`` is 0 (no update)."""
    out = dict(credibility)
    for agent, scores in agent_scores_by_proposal.items():
        common = [pid for pid in scores if pid in mc_yield_by_proposal]
        rho = spearman([scores[pid] for pid in common], [mc_yield_by_proposal[pid] for pid in common])
        out[agent] = clamp(out.get(agent, 1.0) * (1.0 + PHASE1_GAIN * rho))
    return out


def update_phase2(credibility: Mapping[str, float], mass_delta: Mapping[str, float]) -> dict[str, float]:
    """SPEC 12.4: ``credibility[a] = clamp(credibility[a] * (1 + 0.3 * delta_a))`` where ``delta_a`` is the
    change in total posterior mass of the hypotheses agent ``a`` proposed."""
    out = dict(credibility)
    for agent, delta in mass_delta.items():
        out[agent] = clamp(out.get(agent, 1.0) * (1.0 + PHASE2_GAIN * delta))
    return out
