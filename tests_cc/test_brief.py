import pytest
from circuit_council.domain.brief import AnalysisSpec, Brief, Check, NodeSpec, Question, fmt_si
from conftest import rc_brief


def test_check_between_swaps_and_passes():
    c = Check(name="x", analysis="ac", node="OUT", metric="f_3db_hz", comparator="between", value=1100, value2=900)
    assert (c.value, c.value2) == (900, 1100) and c.node == "out" and c.unit == "Hz"
    assert c.passes(1000) is True and c.passes(1200) is False and c.passes(None) is None and c.passes(float("nan")) is None
    assert "between 900 Hz and 1.1 kHz" == c.target_text()


def test_check_within_defaults_tolerance_and_requires_at_hz():
    c = Check(name="g", analysis="ac", node="out", metric="gain_db", comparator="within", value=20, at_hz=1000)
    assert c.tolerance == 0.1 and c.passes(21) and not c.passes(23)
    with pytest.raises(ValueError):
        Check(name="g", analysis="ac", node="out", metric="gain_db", comparator="<", value=0)
    with pytest.raises(ValueError):
        Check(name="g", analysis="tran", node="out", metric="gain_db", comparator="<", value=0, at_hz=1)
    with pytest.raises(ValueError):
        Check(name="b", analysis="op", node="out", metric="v", comparator="between", value=1)


def test_analysis_spec_defaults():
    t = AnalysisSpec(kind="tran", t_stop=1e-2)
    assert t.t_step == pytest.approx(5e-6) and t.window_start() == pytest.approx(5e-3) and t.window_start("rise_time_s") == 0.0 and t.line() == ".tran 5e-06 0.01"
    a = AnalysisSpec(kind="ac")
    assert a.f_start == 1.0 and a.f_stop == 1e6 and a.line().startswith(".ac dec 30")
    with pytest.raises(ValueError):
        AnalysisSpec(kind="tran")
    with pytest.raises(ValueError):
        AnalysisSpec(kind="ac", f_start=100, f_stop=10)


def test_brief_assigns_ids_and_validates_analyses():
    b = rc_brief()
    assert [c.id for c in b.checks] == ["c1", "c2", "c3", "c4"] and b.analysis("ac").input_node == "in"
    assert b.nodes_with_role("output") == ["out"] and len(b.hard_checks) == 3
    with pytest.raises(ValueError):
        Brief(title="t", purpose="p", nodes=[NodeSpec(name="a")], supply="", analyses=[AnalysisSpec(kind="op")], checks=[Check(name="x", analysis="tran", node="a", metric="vpp", comparator="<", value=1)])
    with pytest.raises(ValueError):
        Brief(title="t", purpose="p", nodes=[NodeSpec(name="a")], supply="", analyses=[AnalysisSpec(kind="op"), AnalysisSpec(kind="op")], checks=[Check(name="x", analysis="op", node="a", metric="v", comparator="<", value=1)])
    q = Brief(title="t", purpose="p", nodes=[NodeSpec(name="a")], supply="", analyses=[AnalysisSpec(kind="op")], checks=[Check(name="x", analysis="op", node="a", metric="v", comparator="<", value=1)], questions=[Question(text="?", default="d")])
    assert q.questions[0].id == "q1"


def test_fmt_si():
    assert fmt_si(1200, "Hz") == "1.2 kHz" and fmt_si(0.00047, "F") == "470 uF" and fmt_si(-3.2, "dB") == "-3.2 dB"
    assert fmt_si(0, "V") == "0 V" and fmt_si(float("nan"), "V") == "n/a" and fmt_si(0.5, "") == "0.5"
