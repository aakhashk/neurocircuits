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
    return argparse.Namespace(request=request, auto=True, agents=2, model=None, models={}, rounds=2, fix_rounds=1, backend="test", no_report=False, no_pdf=True, open=False, verbose=False)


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
