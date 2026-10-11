"""bargaining.py: every branch (SPEC 24.11)."""

from __future__ import annotations

import pytest
from app.domain import Evaluation
from app.protocol import bargaining as b
from conftest import make_measurement


def ev(agent: str, pid: str, score: float, hard_fail: bool = False, reason: str | None = None, risk=None) -> Evaluation:
    return Evaluation(
        proposal_id=pid,
        agent=agent,
        round=1,
        score=score,
        hard_fail=hard_fail,
        hard_fail_reason=reason,
        evidence=[make_measurement()],
        argument=f"{agent} says {score} for {pid}",
        risk_kind=risk,
    )


def test_ordered_ids_dedupes_in_first_seen_order():
    assert b._ordered_ids([ev("a", "p1", 0.1), ev("b", "p1", 0.2), ev("a", "p2", 0.3)]) == ["p1", "p2"]
    assert b._ordered_ids([]) == []


def test_veto_removes_hard_fails_and_broadcasts_reasons():
    evs = [ev("a", "p1", 0.5), ev("b", "p1", 0.4, True, "too low"), ev("a", "p2", 0.9), ev("b", "p2", 0.3, True)]
    r = b.veto(evs)
    assert r.survivors == [] and r.reasons == {"p1": ["b: too low"], "p2": ["b: hard constraint violated"]}
    assert r.broadcast == ["b: too low", "b: hard constraint violated"]
    r2 = b.veto(evs, ["p3", "p2", "p1"])
    assert r2.survivors == ["p3"] and list(r2.reasons) == ["p2", "p1"]
    r3 = b.veto([ev("a", "p9", 0.1, True, "x")], ["p1"])
    assert r3.survivors == ["p1"] and r3.reasons == {}
    assert b.veto([]).survivors == []


def test_score_matrix_orders_and_filters():
    evs = [ev("b", "p2", 0.2), ev("a", "p1", 0.5), ev("a", "p2", 0.9), ev("c", "zz", 0.1)]
    S = b.score_matrix(evs)
    assert S == {"b": {"p2": 0.2}, "a": {"p1": 0.5, "p2": 0.9}, "c": {"zz": 0.1}}
    assert list(S["a"]) == ["p2", "p1"] or list(S["a"]) == ["p1", "p2"]
    S2 = b.score_matrix(evs, ["p1", "p2"])
    assert S2 == {"b": {"p2": 0.2}, "a": {"p1": 0.5, "p2": 0.9}} and list(S2["a"]) == ["p1", "p2"]
    assert b.score_matrix([], ["p1"]) == {}


def test_dominates_rules():
    S = {"a": {"p": 0.5, "q": 0.6, "r": 0.5}, "b": {"p": 0.5, "q": 0.5, "r": 0.4}, "c": {"x": 1.0}}
    assert b.dominates(S, "q", "p")  # >= everywhere, > for a
    assert not b.dominates(S, "p", "q")  # worse for a
    assert not b.dominates(S, "r", "p")  # worse for b
    assert not b.dominates(S, "p", "p")  # equal: not strictly better anywhere
    assert not b.dominates(S, "x", "p") and not b.dominates(S, "p", "x")  # no common agent


def test_not_scored_counts_against_dominance():
    """Review case: q scored only by selectivity (0.85 vs p 0.8); four agents scored only p. q must not
    dominate p, nor win as 'dominant', on one agent's word."""
    S = {
        "selectivity": {"p": 0.8, "q": 0.85},
        "robustness": {"p": 0.9},
        "headroom": {"p": 0.9},
        "kit": {"p": 0.9},
        "assembly": {"p": 0.9},
    }
    assert not b.dominates(S, "q", "p")
    assert b.pareto_front(S, ["p", "q"]) == ["p", "q"]
    assert not b.weakly_dominates_all("q", S, ["p", "q"]) and not b.weakly_dominates_all("p", S, ["p", "q"])
    d = b.disagreement_point(S, None)
    assert b.nash_choice(S, ["p", "q"], d, {})[0] == "p"
    # the other way round an extra scorer does not hurt: p scored by more agents can still dominate q
    S2 = {"a": {"p": 0.9, "q": 0.5}, "b": {"p": 0.6}}
    assert b.dominates(S2, "p", "q") and not b.dominates(S2, "q", "p")


def test_non_finite_scores_and_credibility_are_harmless():
    nan = float("nan")
    S = {"a": {"p": nan, "q": 0.5}}
    assert b.dissents(S, "p", []) == []  # a NaN chosen score cannot dissent
    assert b.dissents({"a": {"p": 0.2, "q": nan, "r": 0.9}}, "p", [])[0].preferred_id == "r"
    products = b.nash_products({"a": {"p": nan, "q": 0.5}}, ["p", "q"], {"a": 0.0}, {"a": 1.0}, eps=1e-3)
    assert products["p"] == pytest.approx(b.DISAGREEMENT_HEADROOM) and products["q"] == pytest.approx(0.5)
    # a negative or NaN credibility weighs nothing instead of reversing the preference
    S3 = {"a": {"p": 0.9, "q": 0.1}, "b": {"p": 0.5, "q": 0.5}}
    for bad in (-1.0, nan):
        chosen, prods = b.nash_choice(S3, ["p", "q"], {"a": 0.0, "b": 0.0}, {"a": bad})
        assert prods["p"] == pytest.approx(prods["q"])
    assert b.nash_choice(S3, ["p", "q"], {"a": 0.0, "b": 0.0}, {"a": 1.0})[0] == "p"
    evs = [ev("a", "p", 0.5)]
    evs.append(Evaluation.model_construct(**{**evs[0].model_dump(), "proposal_id": "q", "score": nan}))
    assert b.score_matrix(evs, ["p", "q"]) == {"a": {"p": 0.5}}


def test_pareto_front_keeps_non_dominated_in_order():
    S = {"a": {"p": 0.9, "q": 0.5, "r": 0.5, "s": 0.9}, "b": {"p": 0.4, "q": 0.8, "r": 0.7, "s": 0.4}}
    assert b.pareto_front(S, ["p", "q", "r", "s"]) == ["p", "q", "s"]
    assert b.pareto_front(S, ["r"]) == ["r"]
    assert b.pareto_front({}, ["p", "q"]) == ["p", "q"]


def test_weakly_dominates_all():
    S = {"a": {"p": 0.9, "q": 0.5, "r": 0.9}, "b": {"p": 0.6, "q": 0.6, "r": 0.5}}
    assert b.weakly_dominates_all("p", S)  # ids derived from S (with duplicates across agents)
    assert b.weakly_dominates_all("p", S, ["p", "q", "r"])
    assert not b.weakly_dominates_all("q", S, ["p", "q", "r"])  # strictly worse for a
    assert not b.weakly_dominates_all("r", S, ["p", "r"])  # worse for b
    assert b.weakly_dominates_all("p", S, ["p"])  # vacuous
    assert not b.weakly_dominates_all("p", {"a": {"p": 1.0}, "b": {"q": 1.0}}, ["p", "q"])  # no common agent
    assert b.weakly_dominates_all("p", {"a": {"p": 0.5, "q": 0.5}}, ["p", "q"])  # equal is enough


def test_disagreement_point_is_the_status_quo_minus_headroom():
    S = {"a": {"sq": 0.8, "p": 0.6, "q": 0.9}, "b": {"p": 0.3}, "c": {"sq": 0.4}, "d": {"zz": 0.1}}
    assert b.disagreement_point(S, None, headroom=0.0) == {"a": 0.0, "b": 0.0, "c": 0.0, "d": 0.0}
    assert b.disagreement_point(S, "sq", headroom=0.0) == {"a": 0.8, "b": 0.0, "c": 0.4, "d": 0.0}
    assert b.disagreement_point(S, "nope", headroom=0.0) == {"a": 0.0, "b": 0.0, "c": 0.0, "d": 0.0}
    assert b.disagreement_point(S, "sq") == pytest.approx({"a": 0.7, "b": -0.1, "c": 0.3, "d": -0.1})
    assert b.disagreement_point(S, "sq", reference=0.5) == pytest.approx({"a": 0.7, "b": 0.4, "c": 0.3, "d": 0.4})
    nan = float("nan")
    assert b.disagreement_point({"a": {"sq": nan}}, "sq", headroom=0.0) == {"a": 0.0}  # NaN = not scored


def test_nash_follows_score_margins_not_worst_counts():
    """Review case: A and B prefer q by 0.01, C prefers p by 0.6 at credibility 0.5. With the disagreement
    point at each agent's worst candidate the eps floor hands q the win (two agents rate p worst); with a
    reference below every score the margins decide, as the weighted sum does."""
    S = {"A": {"p": 0.50, "q": 0.51}, "B": {"p": 0.50, "q": 0.51}, "C": {"p": 0.90, "q": 0.30}}
    cred = {"A": 1.0, "B": 1.0, "C": 0.5}
    worst = {"A": 0.50, "B": 0.50, "C": 0.30}  # the old "lowest candidate, no headroom" point
    assert b.nash_choice(S, ["p", "q"], worst, cred)[0] == "q"
    chosen, products = b.nash_choice(S, ["p", "q"], b.disagreement_point(S, None), cred)
    assert chosen == "p" and products["p"] == pytest.approx(0.6 * 0.6 * 1.0**0.5)
    # a re-proposed status quo still has a positive gain for everyone (no eps^n oscillation)
    sq = b.nash_products(S, ["p"], b.disagreement_point(S, "p"), cred)["p"]
    assert sq == pytest.approx(0.1 * 0.1 * 0.1**0.5)


def test_nash_choice_keeps_independence_of_irrelevant_alternatives():
    """Review case: with d lowered to the worst Pareto candidate, adding C (efficient, not the winner) flipped
    the choice between A and B. d now depends on the status quo only."""
    S = {"a": {"A": 0.45, "B": 0.8, "C": 0.75}, "b": {"A": 0.9, "B": 0.7, "C": 0.15}, "c": {"A": 0.55, "B": 0.45, "C": 0.8}}
    assert b.pareto_front(S, ["A", "B", "C"]) == ["A", "B", "C"]
    for sq in (None, "A", "C"):
        d = b.disagreement_point(S, sq)
        two = b.nash_products(S, ["A", "B"], d, {})
        three = b.nash_products(S, ["A", "B", "C"], d, {})
        assert two["A"] == pytest.approx(three["A"]) and two["B"] == pytest.approx(three["B"])
        assert max(["A", "B"], key=two.__getitem__) == max(["A", "B"], key=three.__getitem__)


def test_an_abstention_never_ranks_below_an_explicit_zero():
    """Review case: one rejected evidence citation used to give the proposal eps for that agent, below what
    its worst possible score (0.0) gets, and reversed the outcome."""
    abstains = {"a": {"x": 0.9, "y": 0.5}, "b": {"y": 0.4}, "c": {"x": 0.9, "y": 0.5}}
    zero = {"a": {"x": 0.9, "y": 0.5}, "b": {"x": 0.0, "y": 0.4}, "c": {"x": 0.9, "y": 0.5}}
    for sq in (None, "y"):
        p_abs = b.nash_products(abstains, ["x", "y"], b.disagreement_point(abstains, sq), {})
        p_zero = b.nash_products(zero, ["x", "y"], b.disagreement_point(zero, sq), {})
        assert p_abs["x"] >= p_zero["x"] - 1e-12 and p_abs["y"] == pytest.approx(p_zero["y"])
    # an agent that abstains on everything does not move the choice
    silent = {"a": {"x": 0.9, "y": 0.5}, "b": {}, "c": {"x": 0.9, "y": 0.5}}
    assert b.nash_choice(silent, ["x", "y"], b.disagreement_point(silent, None), {})[0] == "x"


def test_unique_weak_dominant_and_first_per_design():
    tie = {"a": {"p": 0.5, "q": 0.5}, "b": {"p": 0.5, "q": 0.5}}
    assert b.weakly_dominates_all("p", tie, ["p", "q"]) and b.weakly_dominates_all("q", tie, ["p", "q"])
    assert b.unique_weak_dominant(tie, ["p", "q"], ["p", "q"]) is None  # two different designs: a tie
    assert b.unique_weak_dominant(tie, ["p", "q"], ["p", "q"], {"p": "k", "q": "k"}) == "p"  # the same design
    assert b.unique_weak_dominant(tie, ["p", "q"], ["p", "q"], {"p": "k1", "q": "k2"}) is None
    S = {"a": {"p": 0.9, "q": 0.5}, "b": {"p": 0.6, "q": 0.6}}
    assert b.unique_weak_dominant(S, ["p", "q"], ["p", "q"]) == "p"
    assert b.unique_weak_dominant({"a": {"p": 0.9, "q": 0.5}, "b": {"p": 0.1, "q": 0.6}}, ["p", "q"], ["p", "q"], {}) is None
    assert b.first_per_design(["p", "q", "r"], None) == ["p", "q", "r"]
    assert b.first_per_design(["p", "q", "r"], {"p": "k1", "q": "k1", "r": "k2"}) == ["p", "r"]
    assert b.first_per_design(["p", "q"], {}) == ["p", "q"]


def test_nash_products_and_choice():
    S = {"a": {"p": 0.8, "q": 0.4}, "b": {"p": 0.4, "q": 0.8}, "c": {"p": 0.6}}
    d = {"a": 0.4, "b": 0.4}
    products = b.nash_products(S, ["p", "q"], d, {"a": 1.0, "b": 1.0}, eps=1e-3)
    assert products["p"] == pytest.approx(0.4 * 1e-3 * 0.6)
    assert products["q"] == pytest.approx(1e-3 * 0.4 * 0.1)  # unscored by c -> the gain at its reference
    assert b.nash_products(S, ["q"], d, {}, unscored_gain=0.0)["q"] == pytest.approx(1e-3 * 0.4 * 1e-3)  # floored
    weighted = b.nash_products(S, ["p"], d, {"a": 2.0}, eps=1e-3)
    assert weighted["p"] == pytest.approx(0.4**2 * 1e-3 * 0.6)
    chosen, prods = b.nash_choice(S, ["q", "p"], d, {})
    assert chosen == "p" and set(prods) == {"p", "q"}
    tie_first, _ = b.nash_choice({"a": {"p": 0.5, "q": 0.5}}, ["q", "p"], {}, {})
    assert tie_first == "q"
    with pytest.raises(ValueError):
        b.nash_choice(S, [], d, {})


def test_tie_within():
    assert not b.tie_within({"p": 1.0})
    assert not b.tie_within({})
    assert b.tie_within({"p": 0.0, "q": 0.0})
    assert b.tie_within({"p": 1.0, "q": 0.98, "r": 0.1})
    assert not b.tie_within({"p": 1.0, "q": 0.9})
    assert b.tie_within({"p": 1.0, "q": 0.5}, tol=0.5)


def test_dissents_use_the_agents_own_argument():
    evs = [
        ev("a", "p", 0.5, risk="open"),
        ev("a", "q", 0.9, risk="value_wrong"),
        ev("b", "p", 0.8),
        ev("b", "q", 0.85),
        ev("c", "q", 0.9),
        ev("d", "p", 0.1),
        ev("d", "q", 0.1),
    ]
    S = b.score_matrix(evs, ["p", "q"])
    out = b.dissents(S, "p", evs)
    assert len(out) == 1
    d = out[0]
    assert (d.agent, d.chosen_id, d.preferred_id) == ("a", "p", "q")
    assert d.margin == pytest.approx(0.4) and d.statement == "a says 0.9 for q" and d.risk_kind == "value_wrong"
    assert b.dissents(S, "q", evs) == []
    # margin exactly 0.10 is not a dissent; a wider margin is
    S2 = {"a": {"p": 0.7, "q": 0.8}}
    assert b.dissents(S2, "p", [ev("a", "q", 0.8)]) == []
    assert b.dissents(S2, "p", [ev("a", "q", 0.8)], margin=0.05)[0].margin == pytest.approx(0.1)
    # an S built elsewhere: no matching evaluation -> fallback statement, no risk
    far = b.dissents({"z": {"p": 0.1, "q": 0.9}}, "p", [])
    assert far[0].statement == "z preferred proposal q" and far[0].risk_kind is None
