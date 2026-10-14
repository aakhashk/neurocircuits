import argparse
import asyncio
import os
import signal

import pytest
from circuit_council import cli
from circuit_council.config import get_settings
from circuit_council.domain.errors import StepFailed
from circuit_council.llm.backend_test import TestBackend
from circuit_council.llm.prompt_block import parse_context
from circuit_council.runs import RunManager

pytestmark = pytest.mark.spice


class SlowPropose(TestBackend):
    """agent1 thinks for a long time when it proposes; agent2 fails (so the run has a problem to report)."""

    async def run_step(self, role, user_prompt, output_model, tools, budget, purpose="agent", images=None):
        if (parse_context(user_prompt) or {}).get("step") == "propose":
            if role == "agent2":
                raise StepFailed("no answer")
            await asyncio.sleep(60)
        return await super().run_step(role, user_prompt, output_model, tools, budget, purpose, images)


def _args(request: str) -> argparse.Namespace:
    return argparse.Namespace(request=request, auto=True, agents=2, model=None, models={}, rounds=2, fix_rounds=1, backend="test", report=True, no_pdf=True, open=False, verbose=False)


@pytest.mark.parametrize("options, expected", [([], False), (["--report"], True)])
def test_run_report_flag_is_opt_in(monkeypatch, options, expected):
    seen = []
    monkeypatch.setattr(cli, "cmd_run", lambda args: seen.append(args) or 0)
    assert cli.main(["run", "RC low-pass filter", *options]) == 0
    assert seen[0].report is expected


def test_interactive_report_flag_is_opt_in(monkeypatch):
    seen = []
    monkeypatch.setattr(cli, "wizard", lambda **kwargs: seen.append(kwargs) or 0)
    assert cli.main([]) == 0
    assert not seen[0].get("report", False)
    assert cli.main(["--report", "--no-pdf"]) == 0
    assert seen[1] == {"report": True, "no_pdf": True, "open_report": None}


@pytest.mark.parametrize("option", ["--no-pdf", "--open"])
def test_report_only_run_options_require_report(option):
    with pytest.raises(SystemExit) as exc:
        cli.main(["run", "RC low-pass filter", option])
    assert exc.value.code == 2


@pytest.mark.parametrize("report", [False, True])
def test_cli_run_only_writes_reports_when_requested(report, capsys):
    args = _args(f"RC low-pass filter with 1 kHz cutoff (report opt-in {report})")
    args.report, args.rounds, args.fix_rounds = report, 1, 0
    assert asyncio.run(cli._run(args)) == 0
    manager = RunManager(get_settings().runs_dir)
    run = next(r for r in manager.list_runs() if r.request == args.request)
    st = manager.state(run.run_id)
    run_dir = manager.runs_dir / run.run_id
    assert bool(st.report_path) is report and bool(st.tex_path) is report
    assert (run_dir / "report.html").exists() is report
    assert (run_dir / "transcript.md").exists() is report
    assert (run_dir / "events.jsonl").exists() and (run_dir / "fabric.jsonl").exists()
    out = capsys.readouterr().out
    if not report:
        assert "Report:" not in out and "report could not be written" not in out
        assert not any(e.kind == "ReportBuilt" or (e.kind == "PhaseStarted" and e.payload["phase"] == "report") for e in manager.get(run.run_id).read())
        assert cli.cmd_report(argparse.Namespace(run_id=run.run_id, no_pdf=True, open=False)) == 0
        rebuilt = manager.state(run.run_id)
        assert rebuilt.report_path and rebuilt.tex_path and rebuilt.transcript_path
        assert (run_dir / "report.html").exists() and (run_dir / "transcript.md").exists()


def test_ctrl_c_stops_the_run_cleanly(monkeypatch, capsys):
    import circuit_council.llm.backends as backends

    monkeypatch.setattr(backends, "get_backend", lambda *a, **k: SlowPropose())
    request = "RC low-pass filter with 1 kHz cutoff (ctrl-c test)"

    async def go() -> int:
        asyncio.get_running_loop().call_later(0.5, os.kill, os.getpid(), signal.SIGINT)
        return await asyncio.wait_for(cli._run(_args(request)), timeout=30)

    assert asyncio.run(go()) == 2
    out = capsys.readouterr().out
    assert "Stopped." in out and "Traceback" not in out and "transcript.md" not in out
    run = next(r for r in RunManager(get_settings().runs_dir).list_runs() if r.request == request)
    assert run.status == "stopped"


def test_second_interrupt_is_one_line(monkeypatch, capsys):
    def boom(coro):
        coro.close()
        raise KeyboardInterrupt

    monkeypatch.setattr(cli.asyncio, "run", boom)
    assert cli._run_sync(_args("x")) == 130
    out = capsys.readouterr().out
    assert "Interrupted" in out and "Traceback" not in out


class OneAgentFails(TestBackend):
    async def run_step(self, role, user_prompt, output_model, tools, budget, purpose="agent", images=None):
        if role == "agent2" and (parse_context(user_prompt) or {}).get("step") == "propose":
            raise StepFailed("no answer")
        return await super().run_step(role, user_prompt, output_model, tools, budget, purpose, images)


def test_problems_point_at_the_real_transcript(monkeypatch, capsys):
    import circuit_council.llm.backends as backends

    monkeypatch.setattr(backends, "get_backend", lambda *a, **k: OneAgentFails())
    args = _args("RC low-pass filter with 1 kHz cutoff (transcript test)")
    args.rounds, args.fix_rounds = 1, 0
    asyncio.run(cli._run(args))
    out = "".join(capsys.readouterr().out.split())  # rich wraps long lines: compare without whitespace
    run = next(r for r in RunManager(get_settings().runs_dir).list_runs() if r.request == args.request)
    transcript = get_settings().runs_dir / run.run_id / "transcript.md"
    assert transcript.exists() and "problems" in out and f"(see{transcript})".replace(" ", "") in out


def test_run_warnings_go_to_the_run_log_not_the_terminal(tmp_path):
    import logging

    from circuit_council.cli import _log_to_file

    root = logging.getLogger()
    stream = logging.StreamHandler()
    root.addHandler(stream)
    try:
        quiet = _log_to_file(tmp_path / "run.log")
        try:
            assert stream not in root.handlers
            logging.getLogger("circuit_council.test").warning("agent9: verdict cites unknown evidence")
        finally:
            quiet.close()
        assert stream in root.handlers
        assert "unknown evidence" in (tmp_path / "run.log").read_text()
        verbose = _log_to_file(tmp_path / "run2.log", console_too=True)
        try:
            assert stream in root.handlers
        finally:
            verbose.close()
    finally:
        root.removeHandler(stream)
