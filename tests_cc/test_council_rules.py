"""Rules the council applies without the person: tie-breaking and which measurement ids a verdict may cite."""

from types import SimpleNamespace

import pytest
from circuit_council.agents.base import CouncilAgent, shown_measurement_ids
from circuit_council.council.engine import break_tie
from circuit_council.domain.errors import StepFailed
from circuit_council.domain.steps import EvaluateOut, Verdict
from circuit_council.domain.tools import StepBudget


def test_tie_goes_to_the_highest_nash_product():
    pid, how = break_tie(["a", "b", "c"], {"a": 0.70, "b": 0.72, "c": 0.71}, {"a": 5, "b": 9, "c": 4})
    assert pid == "b"
    assert "Nash" in how


def test_equal_products_go_to_the_fewer_parts():
    pid, how = break_tie(["a", "b"], {"a": 0.72, "b": 0.72}, {"a": 9, "b": 4})
    assert pid == "b"
    assert "fewer parts" in how


def test_equal_products_and_parts_go_to_the_earlier_submission():
    pid, how = break_tie(["a", "b"], {"a": 0.72, "b": 0.72}, {"a": 6, "b": 6})
    assert pid == "a"
    assert "earlier" in how


def _ctx(*ids: str):
    checks = [SimpleNamespace(measurement_id=m) for m in ids]
    return SimpleNamespace(proposals=[SimpleNamespace(checks=checks)])


def _agent() -> CouncilAgent:
    return CouncilAgent("agent1", None, lambda: None, StepBudget(max_tool_calls=1, max_turns=2), None)  # type: ignore[arg-type]


def _verdict(pid: str, *ids: str) -> Verdict:
    return Verdict(proposal_id=pid, score=0.6, evidence_measurement_ids=list(ids), argument="measured")


def test_shown_ids_are_the_check_measurements_of_the_proposals():
    assert shown_measurement_ids(_ctx("m12", "m13")) == {"m12", "m13"}
    assert shown_measurement_ids(SimpleNamespace()) == set()


def test_verdicts_may_cite_the_checks_shown_in_the_prompt():
    out = EvaluateOut(verdicts=[_verdict("p1", "m12"), _verdict("p2", "m99")])
    kept = _agent()._checked_evaluation(out, calls=[], ctx=_ctx("m12", "m13"))
    assert [v.proposal_id for v in kept.verdicts] == ["p1"]


def test_verdicts_may_cite_their_own_tool_calls_too():
    calls = [SimpleNamespace(measurement_ids=["m40", "m41"])]
    out = EvaluateOut(verdicts=[_verdict("p1", "m40", "m12")])
    kept = _agent()._checked_evaluation(out, calls=calls, ctx=_ctx("m12"))  # type: ignore[arg-type]
    assert len(kept.verdicts) == 1


def test_an_evaluation_with_no_valid_evidence_fails_the_step():
    out = EvaluateOut(verdicts=[_verdict("p1", "m1"), _verdict("p2", "m2")])
    with pytest.raises(StepFailed):
        _agent()._checked_evaluation(out, calls=[], ctx=_ctx("m12"))
