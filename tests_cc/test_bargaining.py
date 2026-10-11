from circuit_council.council import bargaining as b
from circuit_council.domain.circuit import Measurement
from circuit_council.domain.council import Evaluation


def m() -> Measurement:
    return Measurement(version_id="v", analysis="op", node="out", metric="v", value=1.0)


def ev(agent, pid, score, hard_fail=False, reason=None):
    return Evaluation(round=1, agent=agent, proposal_id=pid, score=score, hard_fail=hard_fail, hard_fail_reason=reason, evidence=[m()], argument=f"{agent} on {pid}")


def test_veto_and_scores():
    evs = [ev("a", "p1", 0.5), ev("b", "p1", 0.4, True, "too low"), ev("a", "p2", 0.9), ev("b", "p2", 0.3)]
    v = b.veto(evs, ["p1", "p2", "p3"])
    assert v.survivors == ["p2", "p3"] and v.reasons == {"p1": ["b: too low"]}
    S = b.score_matrix(evs, ["p1", "p2"])
    assert S == {"a": {"p1": 0.5, "p2": 0.9}, "b": {"p1": 0.4, "p2": 0.3}}


def test_pareto_dominant_and_nash():
    S = {"a": {"p": 0.5, "q": 0.6, "r": 0.5}, "b": {"p": 0.5, "q": 0.5, "r": 0.4}}
    assert b.pareto_front(S, ["p", "q", "r"]) == ["q"]
    assert b.unique_weak_dominant(S, ["q"], ["p", "q", "r"]) == "q"
    S2 = {"a": {"p": 0.9, "q": 0.2}, "b": {"p": 0.2, "q": 0.9}}
    front = b.pareto_front(S2, ["p", "q"])
    assert front == ["p", "q"] and b.unique_weak_dominant(S2, front, ["p", "q"]) is None
    d = b.disagreement_point(S2, None)
    chosen, products = b.nash_choice(S2, front, d, {})
    assert chosen == "p" and b.tie_within(products)
    S3 = {"a": {"p": 0.9, "q": 0.4}, "b": {"p": 0.5, "q": 0.9}}
    chosen3, products3 = b.nash_choice(S3, ["p", "q"], b.disagreement_point(S3, None), {})
    assert chosen3 == "p" and not b.tie_within(products3)


def test_dissents_and_status_quo():
    evs = [ev("a", "p", 0.9), ev("a", "q", 0.3), ev("b", "p", 0.5), ev("b", "q", 0.8)]
    S = b.score_matrix(evs, ["p", "q"])
    ds = b.dissents(S, "p", evs)
    assert len(ds) == 1 and ds[0].agent == "b" and ds[0].preferred_id == "q" and ds[0].statement == "b on q"
    d = b.disagreement_point(S, "p")
    assert d == {"a": 0.9 - b.DISAGREEMENT_HEADROOM, "b": 0.5 - b.DISAGREEMENT_HEADROOM}
    assert b.first_per_design(["p", "q", "r"], {"p": "h1", "q": "h1", "r": "h2"}) == ["p", "r"]
