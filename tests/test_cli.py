from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest
from app.cli import NOT_YET, main
from app.config import get_settings
from app.runs import RunManager


@pytest.fixture(autouse=True)
def isolated_settings(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("CC_RUNS_DIR", str(tmp_path / "runs"))
    monkeypatch.setenv("CC_LLM_BACKEND", "test")
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


@pytest.mark.spice
def test_replay_runs_the_pipeline_through_the_engine(tmp_path: Path, tmp_path_factory, capsys):
    """make smoke (M3): RunEngine with the real council (CouncilAgent on the test backend): phase 1, build sheet,
    acceptance on the fault-injected board, phase 2 and the fix, through the strict event log (small sample
    counts for speed; tests/test_cli_smoke.py runs the full-size smoke)."""
    from app.spice import runner

    runner.set_cache_dir(tmp_path_factory.getbasetemp() / "simcache")
    try:
        argv = ["replay", "--scenario", "beacon-demo-01", "--report", "--rounds", "1", "--mc-samples", "4", "--predict-samples", "2"]
        assert main(argv) == 0
    finally:
        runner.set_cache_dir(None)
    out = capsys.readouterr()
    assert "backend=test (TestBackend)" in out.out and "the report builder arrives in M5" in out.out
    assert "Phase 1 - design negotiation" in out.out and "Decision:" in out.out and "built with fault" in out.out
    manager = RunManager(tmp_path / "runs")
    runs = manager.list_runs()
    assert len(runs) == 1 and runs[0].scenario_id == "beacon-demo-01"
    kinds = [e.kind for e in manager.get(runs[0].run_id).read()]
    assert kinds[:3] == ["RunCreated", "PhaseStarted", "RequirementConfirmed"]
    for kind in ("ProposalSubmitted", "EvaluationSubmitted", "RoundResolved", "DesignDecided", "BuildSheetIssued", "MeasurementRecorded", "LLMCall", "ToolCall", "ReportBuilt"):
        assert kind in kinds, kind
    state = manager.state(runs[0].run_id)
    assert state.requirement is not None and state.build_sheet is not None and state.fold_warnings == []
    assert state.phase == "report" and state.status == "done"
    if "Mismatch" in kinds:
        assert "Phase 2 - debug" in out.out


def test_replay_rejects_an_unknown_fault_or_policy(tmp_path: Path, capsys):
    assert main(["replay", "--fault", "F999"]) == NOT_YET
    assert "unknown fault 'F999'" in capsys.readouterr().err
    assert main(["replay", "--policy", "unidentifiable=maybe"]) == NOT_YET
    assert "bad --policy" in capsys.readouterr().err
    assert RunManager(tmp_path / "runs").list_runs() == [], "nothing is created before the arguments are good"


def test_replay_list(capsys):
    assert main(["replay", "--list"]) == 0
    assert "beacon-demo-01" in capsys.readouterr().out


def test_replay_reports_a_missing_backend(monkeypatch, capsys):
    if importlib.util.find_spec("app.llm.backend_agent_sdk") is not None:
        pytest.skip("agent_sdk backend exists; the not-implemented path is gone")
    monkeypatch.setenv("CC_LLM_BACKEND", "agent_sdk")
    get_settings.cache_clear()
    assert main(["replay"]) == NOT_YET
    assert "not implemented yet" in capsys.readouterr().err


def test_report_needs_an_existing_run(capsys):
    assert main(["report", "--run", "x"]) == NOT_YET
    assert "no run 'x'" in capsys.readouterr().err


# --- M3 review fixes -------------------------------------------------------------------------------------------


@pytest.mark.parametrize("argv", [["replay"], ["live"], ["live-check"]])
def test_an_invalid_backend_setting_is_a_one_line_error(monkeypatch, capsys, argv):
    from app.cli import FAILED

    monkeypatch.setenv("CC_LLM_BACKEND", "bogus")
    get_settings.cache_clear()
    code = main(argv)
    err = capsys.readouterr().err
    assert code == (FAILED if argv == ["live-check"] else NOT_YET)
    assert "invalid configuration: llm_backend" in err and "Traceback" not in err
    if argv == ["live-check"]:
        assert "live-check: FAILED" in err


def test_branding_on_the_anthropic_backends():
    from app.cli import on_claude
    from app.config import Settings

    assert on_claude(Settings(_env_file=None, llm_backend="agent_sdk"))
    assert on_claude(Settings(_env_file=None, llm_backend="pydantic_ai", model="anthropic:claude-sonnet-4-5"))
    assert not on_claude(Settings(_env_file=None, llm_backend="pydantic_ai", model="openai:gpt-4o"))
    assert not on_claude(Settings(_env_file=None, llm_backend="test", model="test:canned"))
    # a role override changes the backend only when it is a test: model, so a plain alias stays on the test backend
    assert not on_claude(Settings(_env_file=None, llm_backend="test", model="test:canned", model_agent_kit="sonnet"))
    assert on_claude(Settings(_env_file=None, llm_backend="agent_sdk", model="test:canned", model_agent_kit="sonnet"))


def test_resolved_note_is_not_repeated(capsys):
    from app.cli import print_fix
    from app.domain.events import Event

    event = Event(seq=1, ts="2026-10-10T00:00:00+00:00", run_id="r", kind="Resolved",
                  payload={"verified": True, "note": "Resolved: kit's fix brought every probe back"})  # fmt: skip
    print_fix([event])
    out = capsys.readouterr().out
    assert "Resolved: verified - kit's fix brought every probe back" in out and out.count("Resolved:") == 1


def test_test_backend_takes_the_configured_test_model_name(monkeypatch):
    from app.config import Settings
    from app.llm.backends import get_backend

    assert get_backend(settings=Settings(_env_file=None, llm_backend="test", model="test:foo")).model_name == "test:foo"
    assert get_backend(settings=Settings(_env_file=None, llm_backend="test", model="sonnet")).model_name == "test:canned"


def test_each_role_on_the_test_backend_logs_its_own_test_model():
    """Review fix: CC_MODEL_AGENT_KIT=test:kitmodel used to share the default TestBackend, so Kit's LLMCall said
    test:canned while the header said test:kitmodel."""
    from app.agents.roles import build_council
    from app.cli import backends_by_role
    from app.config import Settings
    from app.llm.backends import get_backend

    settings = Settings(_env_file=None, llm_backend="agent_sdk", model="test:canned", model_agent_kit="test:kitmodel")
    default = get_backend(settings=settings)
    per_role = backends_by_role(settings, settings.resolve_backend("agent"), default)
    assert per_role("selectivity") is default and per_role("kit") is not default
    assert per_role("kit").model_name == "test:kitmodel" and per_role("kit") is per_role("kit")
    council = build_council(per_role, lambda: None, settings=settings, phase=1)
    names = {m.role: (m.model_name, m.backend.model_name) for m in council}
    assert names["kit"] == ("test:kitmodel", "test:kitmodel") and names["headroom"] == ("test:canned", "test:canned")


def test_log_level_flag_and_environment(monkeypatch, capsys):
    import logging

    from app.cli import build_parser, log_level

    monkeypatch.delenv("CC_LOG_LEVEL", raising=False)
    assert log_level(None) == logging.WARNING
    assert build_parser().parse_args(["--log-level", "debug", "replay", "--list"]).log_level == "DEBUG"
    assert log_level("DEBUG") == logging.DEBUG
    monkeypatch.setenv("CC_LOG_LEVEL", "info")
    assert log_level(None) == logging.INFO and log_level("ERROR") == logging.ERROR, "the flag wins"
    monkeypatch.setenv("CC_LOG_LEVEL", "chatty")
    assert log_level(None) == logging.WARNING and "unknown CC_LOG_LEVEL" in capsys.readouterr().err


def test_cost_wording_and_the_reduced_replay_note():
    from types import SimpleNamespace

    from app.cli import cost_text, notional_cost, reduced_note

    sub = SimpleNamespace(result=SimpleNamespace(billing="subscription", reported_cost_usd=0.0412))
    keyed = SimpleNamespace(result=SimpleNamespace(billing="api_key", reported_cost_usd=0.03))
    failed = SimpleNamespace(result=None)
    assert notional_cost([sub, keyed, failed]) == pytest.approx(0.0412) and notional_cost([keyed, failed]) is None
    assert cost_text([], 0.0412) == "subscription (notional $0.0412)"
    assert cost_text([0.01, 0.02], None) == "$0.0300" and cost_text([], None) == "cost unknown"
    assert cost_text([0.01], 0.5) == "$0.0100 + subscription (notional $0.5000)"
    note = reduced_note(False, 12, 4, 50)
    assert note.startswith("replay: reduced Monte Carlo") and "CC_MC_SAMPLES=50" in note
    assert reduced_note(True, 12, 4, 50) == "" and reduced_note(False, 50, 10, 50) == ""


class _LimitedOnce:
    """A council member whose first step hits the usage limit (SPEC 10.4 ``rejected``), then answers."""

    role = "kit"

    def __init__(self, reset_at: str | None) -> None:
        self.reset_at = reset_at
        self.calls = 0

    async def evaluate(self, ctx):
        from app.domain.errors import RateLimited

        self.calls += 1
        if self.calls == 1:
            raise RateLimited("rejected", reset_at=self.reset_at, reason="usage limit reached")
        return "verdicts"


async def test_a_terminal_run_waits_out_a_rejection_and_resumes(capsys):
    """It used to hang: the protocol paused the run and nothing on a terminal ever resumed it."""
    from app.cli import CliRunControl, ListSink
    from app.protocol.common import run_members

    sink, slept = ListSink(), []

    async def fake_sleep(seconds: float) -> None:
        slept.append(seconds)

    control = CliRunControl(4, sink, sleep=fake_sleep, now=lambda: 1_791_617_000.0)  # 400 s before the reset
    member = _LimitedOnce("2026-10-10T07:30:00+00:00")
    out = await control.run(run_members([member], lambda m: m.evaluate(None), sink=sink, control=control, where="t"))
    assert out == {"kit": "verdicts"} and member.calls == 2
    assert [e.kind for e in sink.events] == ["RateLimited", "RunPaused", "RunResumed"]
    assert slept == [pytest.approx(405.0)] and not control.paused
    assert "the run resumes at" in capsys.readouterr().out


async def test_a_terminal_run_stops_when_the_reset_is_too_far_away(capsys):
    import asyncio

    from app.cli import CliRunControl, ListSink
    from app.protocol.common import run_members

    sink = ListSink()
    control = CliRunControl(4, sink, max_wait_s=60.0, now=lambda: 1_791_000_000.0)  # days before the reset
    member = _LimitedOnce("2026-10-10T07:30:00+00:00")
    with pytest.raises(asyncio.CancelledError):
        await control.run(run_members([member], lambda m: m.evaluate(None), sink=sink, control=control, where="t"))
    assert member.calls == 1 and "too far away to wait" in (control.stopped_reason or "")
