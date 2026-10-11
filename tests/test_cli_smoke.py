"""``make smoke`` in-process (SPEC 6.4, 15, 24.1): the replay subcommand on ``beacon-demo-01`` with
``CC_LLM_BACKEND=test`` runs the whole pipeline - phase 1, build sheet, acceptance, phase 2, fix - through the same
code path as a live run (CouncilAgent -> TestBackend -> ToolSurface), on a cold simulation cache, in under a minute.
Also ``live-check`` on the test backend, ``report`` and the terminal gate of ``live``."""

from __future__ import annotations

import builtins
import time
from pathlib import Path

import pytest
from app.cli import FAILED, NOT_YET, StdinGate, main
from app.config import get_settings
from app.runs import RunManager
from app.spice import runner

SMOKE_BUDGET_S = 60.0


@pytest.fixture(autouse=True)
def isolated(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("CC_RUNS_DIR", str(tmp_path / "runs"))
    monkeypatch.setenv("CC_LLM_BACKEND", "test")
    monkeypatch.setenv("CC_MODEL", "test:canned")
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()
    runner.set_cache_dir(None)


@pytest.mark.spice
def test_smoke_replay_runs_the_whole_pipeline_in_under_a_minute(tmp_path: Path, capsys):
    runner.set_cache_dir(tmp_path / "cold-simcache")  # SPEC 24.1 on a cold cache
    started = time.perf_counter()
    assert main(["replay", "--scenario", "beacon-demo-01", "--report"]) == 0
    seconds = time.perf_counter() - started
    out = capsys.readouterr().out
    print(out)
    assert seconds < SMOKE_BUDGET_S, f"make smoke took {seconds:.1f} s (SPEC 24.1: < 60 s)"

    manager = RunManager(tmp_path / "runs")
    (run,) = manager.list_runs()
    events = manager.get(run.run_id).read()
    kinds = [e.kind for e in events]
    assert (tmp_path / "runs" / run.run_id / "events.jsonl").exists()
    for kind in ("DesignDecided", "BuildSheetIssued", "Mismatch", "HypothesisSubmitted", "ReportBuilt"):
        assert kind in kinds, kind
    escalations = [e.payload for e in events if e.kind == "Escalated" and e.payload["kind"] not in ("pick_design", "accept_fix")]
    if "Diagnosed" not in kinds:  # the documented alternative: an escalation that says why
        assert escalations and escalations[-1]["payload"].get("text"), "no diagnosis and no escalation reason"
    # the council is the real agent path: every step is an LLMCall on the test backend, with tool calls
    llm = [e.payload for e in events if e.kind == "LLMCall"]
    assert llm and {c["backend"] for c in llm} == {"test"} and {c["model_name"] for c in llm} == {"test:canned"}
    assert {c["agent"] for c in llm} == {"selectivity", "robustness", "headroom", "kit", "assembly"}
    assert sum(1 for k in kinds if k == "ToolCall") > 0
    assert all(c["cost_usd"] == 0.0 and c["input_tokens"] == 0 for c in llm)
    # every evaluation carries evidence the agent's own tools produced (SPEC 24.6, 26)
    evaluations = [e.payload["evaluation"] for e in events if e.kind == "EvaluationSubmitted"]
    assert evaluations and all(ev["evidence"] for ev in evaluations)
    assert {m["source"] for ev in evaluations for m in ev["evidence"]} <= {"sim", "mc"}
    state = manager.state(run.run_id)
    assert state.status == "done" and state.phase == "report" and state.fold_warnings == []
    assert not [e for e in events if e.kind == "Error" and e.payload.get("fatal")]
    # the printed story
    for text in ("Phase 1 - design negotiation", "Decision:", "Build sheet -", "Phase 2 - debug", "step 1:", "Status:", "report: "):
        assert text in out, text
    assert (tmp_path / "runs" / run.run_id / "report.html").exists()


@pytest.mark.spice
def test_live_check_on_the_test_backend(tmp_path_factory, capsys):
    runner.set_cache_dir(tmp_path_factory.getbasetemp() / "simcache")
    assert main(["live-check", "--mc-samples", "4"]) == 0
    out = capsys.readouterr().out
    assert "backend=test (TestBackend)" in out and "live-check: OK" in out
    assert "evaluations with valid evidence: 16 of 16" in out and "proposals: 4 of 4" in out
    for role in ("selectivity", "robustness", "headroom", "kit"):
        assert f"  {role:<12}propose" in out and f"  {role:<12}evaluate" in out


def test_live_check_fails_cleanly_on_a_missing_backend(monkeypatch, capsys):
    import app.llm.backends as backends

    def broken(*args, **kwargs):
        raise RuntimeError("LLM backend 'agent_sdk' is not implemented yet")

    monkeypatch.setattr(backends, "get_backend", broken)
    assert main(["live-check"]) == FAILED
    assert "FAILED" in capsys.readouterr().err


def test_report_command(tmp_path: Path, capsys):
    assert main(["report"]) == NOT_YET
    assert main(["report", "--run", "nope"]) == NOT_YET
    manager = RunManager(tmp_path / "runs")
    run_id = manager.create_run(scenario_id="beacon-demo-01")
    assert main(["report", "--run", run_id]) == 0
    out = capsys.readouterr().out
    assert "placeholder" in out and "M5" in out
    assert "report builder arrives in M5" in (tmp_path / "runs" / run_id / "report.html").read_text()


async def test_terminal_gate_reads_decisions_from_stdin(monkeypatch):
    answers = iter(["2", "n", "c", "stop"])
    monkeypatch.setattr(builtins, "input", lambda prompt="": next(answers))
    gate = StdinGate()
    pick = await gate.ask("pick_design", {"pareto_ids": ["p1", "p2"], "scores": {"kit": {"p1": 0.5, "p2": 0.9}}, "text": "tie"})
    assert pick.kind == "pick_design" and pick.payload == {"proposal_id": "p2"}
    assert (await gate.ask("accept_fix", {"text": "apply?"})).payload == {"accepted": False}
    assert (await gate.ask("unidentifiable", {"text": "?"})).kind == "continue"
    assert (await gate.ask("budget", {"text": "?"})).kind == "stop"

    def eof(prompt=""):
        raise EOFError

    monkeypatch.setattr(builtins, "input", eof)
    assert (await gate.ask("pick_design", {"pareto_ids": ["p1"]})).kind == "stop", "end of input means stop"
