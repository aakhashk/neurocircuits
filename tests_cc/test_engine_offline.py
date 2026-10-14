"""The whole run on the offline backend, against the real simulator."""

from __future__ import annotations

import asyncio

import pytest
from circuit_council.agents.roster import agent_ids
from circuit_council.council.engine import RunControl, RunEngine
from circuit_council.domain.brief import AnalysisSpec, Brief, Check, NodeSpec
from circuit_council.llm.backend_test import TestBackend
from circuit_council.report.builder import render_report
from circuit_council.runs import RunManager

pytestmark = pytest.mark.spice


def run_request(runs_dir, request, backend=None, **kw):
    m = RunManager(runs_dir)
    backend = backend or TestBackend()
    log = m.create_run(request, "test", backend.model_name, agent_ids(kw.get("agents") or 4), kw.get("max_rounds", 2), kw.get("max_fix_rounds", 1))
    eng = RunEngine(request, log, log.run_dir, backend=backend, **kw)
    st = asyncio.run(eng.run())
    return eng, st, log


def test_lowpass_resolves_with_dissent_and_report(runs_dir):
    eng, st, log = run_request(runs_dir, "RC low-pass filter with 1 kHz cutoff for a 1 Vpp signal", max_rounds=2, max_fix_rounds=1, build_report=True)
    assert st.status == "resolved", st.outcome
    assert st.brief and st.brief.title.startswith("Low-pass") and st.brief_confirmed and not st.brief.questions
    assert len(st.rounds) >= 1 and st.decision is not None and st.decision.rule in ("nash", "dominant")
    assert len(st.proposals) >= 4 and len(st.evaluations) >= 8 and st.proposal_checks
    assert st.verifications and st.verifications[-1].hard_passed and st.verifications[-1].plots
    assert st.final_version is not None and st.final_version.schematic_svg
    assert st.report_path and "Final design" in render_report(st) and st.sims.runs > 20 and st.llm.calls >= 9
    kinds = {e.kind for e in log.read()}
    assert {"RunCreated", "BriefDrafted", "BriefConfirmed", "VersionCreated", "ProposalSubmitted", "ProposalChecked", "EvaluationSubmitted", "RoundResolved", "DesignDecided", "VerificationDone", "Resolved", "ReportBuilt", "ToolCall", "LLMCall", "SimRun"} <= kinds


def test_engine_defaults_to_no_report(runs_dir):
    eng, st, log = run_request(runs_dir, "RC low-pass filter with 1 kHz cutoff", agents=2, max_rounds=1, max_fix_rounds=0)
    assert st.status == "resolved" and not eng.build_report
    assert st.report_path is None and st.tex_path is None and st.transcript_path is None
    assert st.final_version and st.verifications and st.verifications[-1].plots
    assert not any(e.kind == "ReportBuilt" for e in log.read())
    assert not (log.run_dir / "report.html").exists() and not (log.run_dir / "transcript.md").exists()


def test_flawed_round_triggers_fix_loop(runs_dir):
    eng, st, log = run_request(runs_dir, "RC low-pass filter with 1 kHz cutoff for a 1 Vpp signal", backend=TestBackend(model_name="test:flawed"), max_rounds=1, max_fix_rounds=2, build_report=True)
    assert st.status == "resolved", st.outcome
    assert st.verifications[0].failing, "the flawed first design should fail verification"
    assert st.fix_decisions and st.final_version is not None and st.final_version.kind == "fix"
    assert st.verifications[-1].hard_passed and any(r.phase == "fix" for r in st.rounds)
    assert st.report_path and "Fix rounds" in render_report(st) and not st.errors, st.errors


def test_blinker_and_amplifier(runs_dir):
    _, st, _ = run_request(runs_dir, "Blink an LED at 2 Hz from a 9 V supply", max_rounds=1, max_fix_rounds=1, build_report=False)
    assert st.status == "resolved", st.outcome
    assert st.final_version and ("NE555" in st.final_version.netlist or "COMPARATOR" in st.final_version.netlist)
    _, st2, _ = run_request(runs_dir, "Audio amplifier with gain 10 for a 100 mVpp 1 kHz signal", max_rounds=1, max_fix_rounds=1, build_report=False)
    assert st2.status == "resolved", st2.outcome


def test_infeasible_brief_and_stop(runs_dir):
    bad = Brief(title="radio", purpose="x", nodes=[NodeSpec(name="out")], supply="none", analyses=[AnalysisSpec(kind="op")], checks=[Check(name="c", analysis="op", node="out", metric="v", comparator="<", value=1)], feasible=False, infeasible_reason="needs an RF chip")
    _, st, _ = run_request(runs_dir, "an FM radio", backend=TestBackend(outputs={"intake": bad}), build_report=False)
    assert st.status == "unresolved" and "needs an RF chip" in st.outcome
    control = RunControl()
    control.stop()
    _, st2, _ = run_request(runs_dir, "RC low-pass filter 1 kHz", control=control, build_report=False)
    assert st2.status == "stopped"


def test_bad_agent_list_rejected(runs_dir):
    m = RunManager(runs_dir)
    log = m.create_run("x", "test", "t", ["nope"], 1, 1)
    with pytest.raises(ValueError):
        RunEngine("x", log, log.run_dir, backend=TestBackend(), agents=["nope"])
    with pytest.raises(ValueError):
        RunEngine("x", log, log.run_dir, backend=TestBackend(), agents=["agent1"])


# --- review fixes (v2): fakes that wrap the canned backend ---------------------------------------------------------

from pathlib import Path  # noqa: E402

from circuit_council.domain.errors import RateLimited, StepFailed  # noqa: E402
from circuit_council.domain.steps import EvaluateOut, FixOut  # noqa: E402
from circuit_council.llm.prompt_block import parse_context  # noqa: E402

LOWPASS = "RC low-pass filter with 1 kHz cutoff for a 1 Vpp signal"


class RoundTwoLimit(TestBackend):
    """Every agent but agent1 hits the usage limit when it proposes in round 2."""

    async def run_step(self, role, user_prompt, output_model, tools, budget, purpose="agent", images=None):
        data = parse_context(user_prompt) or {}
        if data.get("step") == "propose" and int(data.get("round", 1)) == 2 and role != "agent1":
            raise RateLimited("rejected", reset_at="2026-10-10T18:00:00Z", reason="usage limit")
        return await super().run_step(role, user_prompt, output_model, tools, budget, purpose, images)


class VetoRoundTwo(TestBackend):
    """Round 2: every evaluator vetoes every proposal for a reason the brief's checks do not cover."""

    async def run_step(self, role, user_prompt, output_model, tools, budget, purpose="agent", images=None):
        res = await super().run_step(role, user_prompt, output_model, tools, budget, purpose, images)
        data = parse_context(user_prompt) or {}
        if data.get("step") == "evaluate" and data.get("phase", "design") == "design" and int(data.get("round", 1)) == 2:
            out = EvaluateOut(verdicts=[v.model_copy(update={"hard_fail": True, "hard_fail_reason": "R1 dissipates more than its 0.25 W rating"}) for v in res.output.verdicts])
            res = res.model_copy(update={"output": out})
        return res


class FixProbe(TestBackend):
    """Fix steps return the current netlist unchanged ("same") or a broken copy ("worse"); contexts are kept."""

    def __init__(self, mode: str, **kw):
        super().__init__(model_name="test:flawed", **kw)
        self.mode = mode
        self.fix_contexts: list[dict] = []

    async def run_step(self, role, user_prompt, output_model, tools, budget, purpose="agent", images=None):
        data = parse_context(user_prompt) or {}
        if data.get("step") != "fix":
            return await super().run_step(role, user_prompt, output_model, tools, budget, purpose, images)
        self.fix_contexts.append(data)
        net = data["version"]["netlist"]
        if self.mode == "worse":
            net = "\n".join("R1 in n1 10" if ln.startswith("R1 ") else ln for ln in net.splitlines()) + "\n"
        out = FixOut(label="tweak", approach="change R1", rationale="x", netlist=net, schematic_code="d += elm.Resistor().label('R1')\n", targets=[])
        from circuit_council.llm.backends import StepResult

        return StepResult(output=out, model_name=self.model_name, backend=self.name)


def test_usage_limit_in_round_two_keeps_round_one_choice(runs_dir):
    eng, st, log = run_request(runs_dir, LOWPASS, backend=RoundTwoLimit(), agents=3, max_rounds=3, max_fix_rounds=1, pdf=False, build_report=True)
    assert st.decision is not None and st.decision.round == 1, st.outcome
    assert st.verifications and st.status in ("resolved", "unresolved") and "usage limit" in st.outcome
    assert any(p.round == 2 and p.agent == "agent1" for p in st.proposals), "the round-2 proposal that finished is recorded"
    assert st.report_path and st.transcript_path and Path(st.transcript_path).exists()


def test_later_veto_drops_an_earlier_choice(runs_dir):
    eng, st, log = run_request(runs_dir, LOWPASS, backend=VetoRoundTwo(), agents=2, max_rounds=2, max_fix_rounds=0, pdf=False, build_report=True)
    assert st.status == "unresolved" and st.decision is None and "vetoed in a later round" in st.outcome, st.outcome
    assert any(s.kind == "system" and "is not adopted" in s.text for s in st.statements)
    # finding: runs that end without a decision still get their report and transcript
    assert st.report_path and st.transcript_path and Path(st.transcript_path).exists()


def test_fix_that_changes_nothing_is_not_adopted(runs_dir):
    backend = FixProbe("same")
    eng, st, log = run_request(runs_dir, LOWPASS, backend=backend, agents=2, max_rounds=1, max_fix_rounds=3, build_report=False)
    fix_phases = [e for e in log.read() if e.kind == "PhaseStarted" and e.payload.get("phase") == "fix"]
    assert len(fix_phases) == 1 and eng._fixes_adopted == 0 and "fixed in" not in st.outcome
    assert not st.fix_decisions and not any(p.phase == "fix" for p in st.proposals)


def test_rejected_fix_is_passed_on_and_not_repeated(runs_dir):
    backend = FixProbe("worse")
    eng, st, log = run_request(runs_dir, LOWPASS, backend=backend, agents=2, max_rounds=1, max_fix_rounds=4, build_report=False)
    fix_phases = [e for e in log.read() if e.kind == "PhaseStarted" and e.payload.get("phase") == "fix"]
    assert len(fix_phases) == 2, "the second round offers only the tried fix again, so the loop ends"
    assert backend.fix_contexts[0].get("previous_fixes") in (None, [])
    prev = backend.fix_contexts[-1]["previous_fixes"]
    assert len(prev) == 1 and prev[0]["outcome"].startswith(("vetoed", "verified worse"))
    assert eng._fixes_adopted == 0


def test_stop_during_intake_cancels_the_call(runs_dir):
    class SlowIntake(TestBackend):
        async def run_step(self, role, user_prompt, output_model, tools, budget, purpose="agent", images=None):
            if (parse_context(user_prompt) or {}).get("step") == "intake":
                await asyncio.sleep(60)
            return await super().run_step(role, user_prompt, output_model, tools, budget, purpose, images)

    m = RunManager(runs_dir)
    log = m.create_run("x", "test", "t", agent_ids(2), 1, 0)
    control = RunControl()
    eng = RunEngine(LOWPASS, log, log.run_dir, backend=SlowIntake(), agents=2, control=control, build_report=False)

    async def go():
        asyncio.get_running_loop().call_later(0.3, control.stop)
        return await asyncio.wait_for(eng.run(), timeout=10)

    st = asyncio.run(go())
    assert st.status == "stopped" and st.brief is None


def test_failed_intake_still_writes_report_and_transcript(runs_dir):
    class NoBrief(TestBackend):
        async def run_step(self, role, user_prompt, output_model, tools, budget, purpose="agent", images=None):
            raise StepFailed("the model returned no brief")

    _, st, _ = run_request(runs_dir, "an FM radio", backend=NoBrief(), agents=2, pdf=False, build_report=True)
    assert st.status == "failed" and st.transcript_path and Path(st.transcript_path).exists() and st.report_path
