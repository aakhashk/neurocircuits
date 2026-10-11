"""Pure negotiation arithmetic for phase 1 (SPEC 11 steps 3-6) and the fix negotiation (SPEC 12.6).

Everything here is a plain function of :class:`Evaluation` lists and the score matrix ``S[agent][proposal]``.
A missing entry in ``S`` means **not scored**: that agent abstained on that proposal (its step failed, its
evidence was rejected, or it returned no verdict). The rules for "not scored" are:

- veto: only an explicit ``hard_fail`` removes a proposal; an unscored proposal survives the veto.
- Pareto dominance counts "not scored" against the unscored proposal: ``q`` can dominate ``p`` only if every
  agent that scored ``p`` also scored ``q`` (and the comparison is made on those agents); weak dominance
  likewise. An abstention therefore never helps a proposal win by dominance.
- Nash: an unscored proposal gets that agent's gain *at its reference score* (the status quo, or 0 without
  one): no evidence, no gain over the reference. That is never less than an explicit score of 0.0 gets, so an
  abstention (a rejected evidence citation, a failed step) can never act as a veto.
- Dissent: an agent that did not score the chosen proposal cannot dissent against it.

The disagreement point depends only on the status quo, never on the other candidates of the round, so the
Nash choice keeps independence of irrelevant alternatives: adding a proposal that does not win cannot flip
the choice between two others (docs/decisions.md "M2 review round 2").

Non-finite scores (NaN / inf) are treated as "not scored" everywhere; a non-finite or negative credibility
weighs 0 in the Nash product (the drivers also clamp credibility when a phase starts).
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence

from pydantic import BaseModel, Field

from app.domain.negotiation import Dissent, Evaluation

#: ``S[agent][proposal_id] = score``; a missing proposal id means "not scored by this agent".
ScoreMatrix = dict[str, dict[str, float]]
#: SPEC 11.5c: top two Nash products within this fraction -> escalate to the human.
NASH_TIE = 0.03
#: SPEC 11.6: an agent dissents when its best alternative beats the chosen proposal by more than this.
DISSENT_MARGIN = 0.10
#: headroom below each agent's reference score in the disagreement point (docs/decisions.md): a re-proposed
#: status quo keeps this gain for everyone (no ``eps^n`` oscillation), and it is the gain an agent that did
#: not score a proposal gives it ("no gain over the reference").
DISAGREEMENT_HEADROOM = 0.10
_FLOAT_SLACK = 1e-9


class VetoResult(BaseModel):
    survivors: list[str] = Field(description="proposal ids with no hard_fail, in the given order")
    reasons: dict[str, list[str]] = Field(
        default_factory=dict, description='vetoed proposal id -> ["agent: reason", ...] (SPEC 11 step 3 broadcast)'
    )

    @property
    def broadcast(self) -> list[str]:
        """Every veto reason, flattened in proposal order, for the next round's context."""
        return [reason for reasons in self.reasons.values() for reason in reasons]


def _ordered_ids(evaluations: Sequence[Evaluation]) -> list[str]:
    seen: list[str] = []
    for e in evaluations:
        if e.proposal_id not in seen:
            seen.append(e.proposal_id)
    return seen


def veto(evaluations: Sequence[Evaluation], proposal_ids: Sequence[str] | None = None) -> VetoResult:
    """SPEC 11 step 3: remove every proposal with at least one ``hard_fail``.

    ``proposal_ids`` fixes the candidate set and order (a proposal nobody evaluated still survives);
    without it the proposals are those mentioned by the evaluations, in first-seen order.
    """
    order = list(proposal_ids) if proposal_ids is not None else _ordered_ids(evaluations)
    reasons: dict[str, list[str]] = {}
    for e in evaluations:
        if e.hard_fail:
            reasons.setdefault(e.proposal_id, []).append(f"{e.agent}: {e.hard_fail_reason or 'hard constraint violated'}")
    kept = {pid: reasons[pid] for pid in order if pid in reasons}
    survivors = [pid for pid in order if pid not in kept]
    return VetoResult(survivors=survivors, reasons=kept)


def score_matrix(evaluations: Sequence[Evaluation], proposal_ids: Sequence[str] | None = None) -> ScoreMatrix:
    """``S[agent][proposal] = score`` restricted to ``proposal_ids`` (all mentioned proposals when None).

    Inner dicts follow the proposal order, so every downstream tie-break ("first in order") is deterministic.
    """
    order = list(proposal_ids) if proposal_ids is not None else _ordered_ids(evaluations)
    wanted = set(order)
    raw: dict[str, dict[str, float]] = {}
    for e in evaluations:
        if e.proposal_id in wanted and math.isfinite(e.score):
            raw.setdefault(e.agent, {})[e.proposal_id] = e.score
    return {agent: {pid: row[pid] for pid in order if pid in row} for agent, row in raw.items()}


def _common_agents(S: ScoreMatrix, p: str, q: str) -> list[str]:
    return [agent for agent, row in S.items() if p in row and q in row]


def _scored_by_all_who_scored(S: ScoreMatrix, q: str, p: str) -> bool:
    """True when every agent that scored ``p`` also scored ``q``."""
    return all(q in row for row in S.values() if p in row)


def dominates(S: ScoreMatrix, q: str, p: str) -> bool:
    """True when ``q`` Pareto-dominates ``p``: every agent that scored ``p`` also scored ``q``, ``q`` is at
    least as good for each of them and strictly better for at least one."""
    if not _scored_by_all_who_scored(S, q, p):
        return False
    strictly = False
    for agent in _common_agents(S, p, q):
        if S[agent][q] < S[agent][p]:
            return False
        if S[agent][q] > S[agent][p]:
            strictly = True
    return strictly


def pareto_front(S: ScoreMatrix, proposal_ids: Sequence[str]) -> list[str]:
    """SPEC 11 step 4: the proposals no other proposal dominates, in the given order."""
    front: list[str] = []
    for p in proposal_ids:
        dominated = False
        for q in proposal_ids:
            if q != p and dominates(S, q, p):
                dominated = True
                break
        if not dominated:
            front.append(p)
    return front


def weakly_dominates_all(p: str, S: ScoreMatrix, proposal_ids: Sequence[str] | None = None) -> bool:
    """SPEC 11.5a: ``p`` is at least as good as every other proposal for every agent that scored both.

    ``p`` must also have been scored by every agent that scored the other proposal, and share at least one
    scoring agent with it (no evidence, no dominance). With no other proposals the claim is vacuously true.
    """
    if proposal_ids is None:
        ids: list[str] = []
        for row in S.values():
            for pid in row:
                if pid not in ids:
                    ids.append(pid)
        proposal_ids = ids
    for q in proposal_ids:
        if q == p:
            continue
        common = _common_agents(S, p, q)
        if not common or not _scored_by_all_who_scored(S, p, q):
            return False
        for agent in common:
            if S[agent][p] < S[agent][q]:
                return False
    return True


def unique_weak_dominant(
    S: ScoreMatrix,
    pareto_ids: Sequence[str],
    proposal_ids: Sequence[str],
    same_design: Mapping[str, str] | None = None,
) -> str | None:
    """SPEC 11.5a "one proposal weakly dominates all others": the Pareto proposal that weakly dominates every
    proposal in ``proposal_ids``, when there is exactly one. Several proposals with identical score vectors
    all weakly dominate each other; that is a tie, not a dominant design (None: Nash decides, and its tie rule
    escalates), unless they are the same design (``same_design`` maps proposal id -> design key), in which
    case the first in order stands for all of them."""
    winners = [p for p in pareto_ids if weakly_dominates_all(p, S, proposal_ids)]
    if len(winners) == 1:
        return winners[0]
    if winners and same_design is not None and len({same_design.get(p, p) for p in winners}) == 1:
        return winners[0]
    return None


def disagreement_point(
    S: ScoreMatrix,
    status_quo_id: str | None,
    headroom: float = DISAGREEMENT_HEADROOM,
    reference: float = 0.0,
) -> dict[str, float]:
    """SPEC 11.5b ``d_a``: agent ``a``'s score for the status quo, minus ``headroom`` (docs/decisions.md).

    With the literal point (no headroom) a re-proposed status quo has zero gain for everyone, its product is
    ``eps^n``, it can never win and the choice oscillates between rounds; the headroom gives it a small
    positive gain. An agent that did not score the status quo (and every agent when there is none, as in
    round 1) uses ``reference`` (the worst possible score, 0) instead. ``d`` never depends on the other
    candidates, so the Nash choice between two proposals does not change when a third is added.
    """
    out: dict[str, float] = {}
    for agent, row in S.items():
        score = row.get(status_quo_id) if status_quo_id is not None else None
        ref = score if score is not None and math.isfinite(score) else reference
        out[agent] = ref - headroom
    return out


def nash_products(
    S: ScoreMatrix,
    candidate_ids: Sequence[str],
    disagreement: Mapping[str, float],
    credibility: Mapping[str, float],
    eps: float = 1e-3,
    unscored_gain: float = DISAGREEMENT_HEADROOM,
) -> dict[str, float]:
    """``prod_a max(S[a][p] - d_a, eps) ** credibility[a]`` per candidate (SPEC 11.5b).

    Agents absent from ``credibility`` weigh 1.0; a non-finite or negative credibility weighs 0; an agent that
    did not score ``p`` (or gave a non-finite score) contributes ``unscored_gain``, the gain of a score equal to
    its reference (module notes: an abstention is never worse than an explicit 0.0).
    """
    products: dict[str, float] = {}
    for p in candidate_ids:
        product = 1.0
        for agent, row in S.items():
            score = row.get(p)
            ok = score is not None and math.isfinite(score)
            gain = max(score - disagreement.get(agent, 0.0), eps) if ok else max(unscored_gain, eps)  # type: ignore[operator]
            weight = credibility.get(agent, 1.0)
            product *= gain ** (weight if math.isfinite(weight) and weight > 0.0 else 0.0)
        products[p] = product
    return products


def nash_choice(
    S: ScoreMatrix,
    pareto_ids: Sequence[str],
    disagreement: Mapping[str, float],
    credibility: Mapping[str, float],
    eps: float = 1e-3,
    unscored_gain: float = DISAGREEMENT_HEADROOM,
) -> tuple[str, dict[str, float]]:
    """The Pareto proposal with the largest Nash product (first in order on an exact tie) and all products."""
    if not pareto_ids:
        raise ValueError("nash_choice needs at least one Pareto proposal")
    products = nash_products(S, pareto_ids, disagreement, credibility, eps, unscored_gain)
    chosen = max(pareto_ids, key=lambda p: products[p])
    return chosen, products


def first_per_design(proposal_ids: Sequence[str], same_design: Mapping[str, str] | None) -> list[str]:
    """``proposal_ids`` with later proposals of an already listed design dropped (``same_design`` maps
    proposal id -> design key; None keeps everything). Two agents proposing the same circuit have identical
    scores and Nash products: that is one design, not a tie to escalate."""
    if same_design is None:
        return list(proposal_ids)
    seen: set[str] = set()
    out: list[str] = []
    for pid in proposal_ids:
        key = same_design.get(pid, pid)
        if key not in seen:
            seen.add(key)
            out.append(pid)
    return out


def tie_within(products: Mapping[str, float], tol: float = NASH_TIE) -> bool:
    """SPEC 11.5c: True when the two largest products are within ``tol`` of the largest (relative)."""
    values = sorted(products.values(), reverse=True)
    if len(values) < 2:
        return False
    top, second = values[0], values[1]
    if top <= 0.0:
        return True
    return (top - second) / top <= tol + _FLOAT_SLACK


def dissents(
    S: ScoreMatrix, chosen_id: str, evaluations: Sequence[Evaluation], margin: float = DISSENT_MARGIN
) -> list[Dissent]:
    """SPEC 11 step 6: every agent whose best-scored proposal in ``S`` beats the chosen one by more than
    ``margin``. Pass the matrix of the alternatives that count (phase 1 passes the surviving proposals plus
    the chosen one: a vetoed design is not an alternative, docs/decisions.md).

    The statement is the agent's own ``argument`` for its preferred proposal (and its ``risk_kind``), so the
    report can link a later diagnosis back to the warning (SPEC 19.7).
    """
    by_key = {(e.agent, e.proposal_id): e for e in evaluations}
    out: list[Dissent] = []
    for agent, row in S.items():
        if chosen_id not in row or not math.isfinite(row[chosen_id]):
            continue
        best_id, best = chosen_id, row[chosen_id]
        for pid, score in row.items():
            if math.isfinite(score) and score > best:
                best_id, best = pid, score
        gap = best - row[chosen_id]
        if gap <= margin + _FLOAT_SLACK:
            continue
        evaluation = by_key.get((agent, best_id))
        statement = evaluation.argument if evaluation is not None else f"{agent} preferred proposal {best_id}"
        risk = evaluation.risk_kind if evaluation is not None else None
        out.append(
            Dissent(
                agent=agent, chosen_id=chosen_id, preferred_id=best_id, margin=gap, statement=statement, risk_kind=risk
            )
        )
    return out
