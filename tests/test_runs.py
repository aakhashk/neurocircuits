from __future__ import annotations

import asyncio
import json
import math
import threading
import time
from pathlib import Path

import numpy as np
import pytest
from app import runs as runs_module
from app.domain import (
    EVENT_KINDS,
    PAYLOAD_MODELS,
    BeliefState,
    BuildSheet,
    ConstraintPatch,
    DesignDecision,
    Event,
    HumanDecision,
    ProbeOption,
    ProbeRequest,
    ProbeResult,
    apply_patch,
    jsonable,
    utc_now,
)
from app.domain.state_fold import HANDLERS, apply_event, fold, missing_identity
from app.protocol.interfaces import EventSink
from app.runs import EventLog, RunManager
from app.scenarios.loader import load_requirement
from conftest import (
    ListSink,
    make_design,
    make_evaluation,
    make_hypothesis,
    make_mc_summary,
    make_measurement,
    make_proposal,
)


def synthetic_payloads() -> list[tuple[str, dict]]:
    """One realistic payload per event kind, in protocol order."""
    req = load_requirement("beacon_2khz")
    p1, p2 = make_proposal("selectivity"), make_proposal("robustness")
    e1 = make_evaluation(p1.id, "robustness", 0.6)
    h = make_hypothesis()
    design = make_design()
    option = ProbeOption(node="bpf1_out", stimulus={"f_hz": 2000, "amp_a": 5e-6}, expected_info_gain_bits=0.8)
    pr = ProbeRequest(option=option, bidders=["kit", "assembly"], instructions="Probe U1 pin 7 at 2 kHz.", step=1)
    result = ProbeResult(request_id=pr.id, vpp=0.4, dc=1.65, freq_hz=2000, source="replay", confirmed_by_user=True)
    patch = ConstraintPatch(available_capacitors_f=[1e-8])
    sheet = BuildSheet.from_design(
        design, probe_map={"bpf1_out": "U1 pin 7"}, schematic_path="runs/r/schematic.svg", model_used="OPAMP_BEHAV"
    )
    return [
        ("RunCreated", {"run_id": "r", "mode": "replay", "scenario_id": "beacon-demo-01", "requirement": None}),
        ("RequirementConfirmed", {"requirement": req}),
        ("PhaseStarted", {"phase": "design"}),
        ("ProposalSubmitted", {"proposal": p1}),
        ("ProposalSubmitted", {"proposal": p2}),
        ("EvaluationSubmitted", {"evaluation": e1}),
        ("RoundResolved", {
            "round_result": {
                "round": 1, "proposals": [p1, p2], "evaluations": [e1], "pareto_ids": [p1.id, p2.id],
                "chosen_id": p1.id, "rule_applied": "nash", "dissents": [],
            },
            "credibility": {"selectivity": 1.0, "robustness": 1.2},
        }),
        ("DissentRecorded", {"dissent": {
            "agent": "robustness", "chosen_id": p1.id, "preferred_id": p2.id, "margin": 0.2,
            "statement": "Yield is only 0.6 for the chosen design.", "risk_kind": "value_wrong",
        }}),
        ("NewInformation", {"kind": "monte_carlo", "round": 2, "text": "Yield 0.88", "data": {"yield": 0.88}}),
        ("AgentReacted", {"agent": "selectivity", "round": 2, "reaction": {"position_change": "softened", "statement": "ok"}}),
        ("NewInformation", {"kind": "constraint", "round": 3, "text": "Lab kit only has 10 nF capacitors.",
                            "patch": patch, "requirement": apply_patch(req, patch)}),
        ("DesignDecided", {"decision": DesignDecision(design=design, rule="nash", mc_summary=make_mc_summary())}),
        ("PhaseStarted", {"phase": "build"}),
        ("BuildSheetIssued", {"build_sheet": sheet}),
        ("PhaseStarted", {"phase": "test"}),
        ("MeasurementRecorded", {"measurement": make_measurement(source="bench", value=0.4)}),  # acceptance probe
        ("Mismatch", {"mismatches": [{"name": "vpp", "node": "bpf2_out", "predicted_mean": 1.2,
                                      "predicted_sigma": 0.1, "measured": 0.4, "unit": "V"}]}),
        ("PhaseStarted", {"phase": "debug"}),
        ("HypothesisSubmitted", {"hypotheses": [h]}),
        ("ProbeOptionsComputed", {"step": 1, "options": [{"probe_key": "bpf1_out@2000Hz/max", "eig_bits": 0.8}]}),
        ("BidSubmitted", {"step": 1, "agent": "kit", "preferred_probe": "bpf1_out@2000Hz/max", "why": "splits them"}),
        ("ProbeRequested", {"probe_request": pr}),
        ("MeasurementRecorded", {"measurement": make_measurement(source="bench", value=0.4), "result": result}),
        ("BeliefUpdated", {"belief": BeliefState(posteriors={"h0": 0.1, h.id: 0.9}, entropy_bits=0.47, step=1)}),
        ("AgentUpdated", {"agent": "kit", "step": 1, "update": {"statement": "confirmed"}, "credibility": {"kit": 1.3}}),
        ("Diagnosed", {"hypothesis_id": h.id, "posterior": 0.9}),
        ("Escalated", {"kind": "accept_fix", "payload": {"fix_ids": ["f1"]}}),
        ("HumanDecided", {"decision": HumanDecision(kind="accept_fix", payload={"accepted": True})}),
        ("PhaseStarted", {"phase": "fix"}),
        ("FixProposed", {"agent": "kit", "fix": {"fix": {"kind": "component_change", "component_ref": "R_bpf2_R1",
                                                           "new_value": 8200}, "rationale": "swap it"}}),
        ("FixDecided", {"agent": "kit", "rule": "dominant", "accepted": True}),
        ("Resolved", {"verified": True}),
        ("ChatMessage", {"sender": "user", "to": "selectivity", "text": "why Q=3?"}),
        ("ChatMessage", {"sender": "selectivity", "to": "user", "text": "Because ...", "advisory": True}),
        ("ToolCall", {"id": "tc1", "agent": "kit", "phase": "design", "round": 1, "tool": "simulate", "ok": True}),
        ("LLMCall", {"agent": "kit", "phase": "design", "round": 1, "backend": "test", "model_name": "test",
                     "input_tokens": 1000, "output_tokens": 200, "cost_usd": 0.004, "latency_ms": 10}),
        ("LLMCall", {"agent": "headroom", "phase": "design", "backend": "test", "model_name": "mystery",
                     "input_tokens": 10, "output_tokens": 1, "cost_usd": None}),
        ("SimRun", {"sim_id": "abc", "analysis": "ac", "cached": False, "artifact": "runs/_simcache/abc.npz"}),
        ("RateLimited", {"agent": "kit", "status": "rejected", "reset_at": "2026-10-09T13:00:00+00:00",
                         "rate_limit_type": "five_hour", "utilization": 1.0}),
        ("RunPaused", {"reason": "rate_limit", "reset_at": "2026-10-09T13:00:00+00:00"}),
        ("RunResumed", {}),
        ("ReportBuilt", {"html_path": "runs/r/report.html", "pdf_path": None}),
        ("Error", {"where": "phase2", "message": "ngspice timed out", "timeout_s": 20}),
    ]


def _event(seq: int, kind: str, payload: dict) -> Event:
    return Event(seq=seq, ts=utc_now(), run_id="r", kind=kind, payload=payload)


def test_every_event_kind_has_a_handler_a_payload_model_and_is_exercised():
    kinds_used = {k for k, _ in synthetic_payloads()}
    assert set(EVENT_KINDS) == set(HANDLERS) == set(PAYLOAD_MODELS)
    assert kinds_used == set(EVENT_KINDS)


def test_append_read_since_seq(tmp_path: Path):
    log = EventLog(tmp_path / "run1", strict_payloads=True)
    for kind, payload in synthetic_payloads()[:5]:
        log.append(kind, payload)
    assert log.last_seq == 5
    events = log.read()
    assert [e.seq for e in events] == [1, 2, 3, 4, 5]
    assert all(e.run_id == "run1" for e in events)
    assert [e.seq for e in log.read(since_seq=3)] == [4, 5]
    # payloads are plain JSON on disk (pydantic models were serialized)
    lines = (tmp_path / "run1" / "events.jsonl").read_text().splitlines()
    assert json.loads(lines[1])["payload"]["requirement"]["target_f0_hz"] == 2000
    # reopening picks up the seq counter
    assert EventLog(tmp_path / "run1").last_seq == 5
    assert isinstance(log, EventSink)


def test_fold_full_sequence(tmp_path: Path):
    log = EventLog(tmp_path / "run2", strict_payloads=True)
    events = [log.append(kind, payload) for kind, payload in synthetic_payloads()]
    st = fold("run2", events)
    assert st.fold_warnings == []
    assert st.mode == "replay" and st.scenario_id == "beacon-demo-01"
    assert st.requirement is not None and st.requirement.target_f0_hz == 2000
    assert st.phase == "report"
    assert len(st.proposals) == 2 and len(st.evaluations) == 1
    assert st.round_results[0].rule_applied == "nash"
    assert st.credibility == {"selectivity": 1.0, "robustness": 1.2, "kit": 1.3}
    assert [(c.round, c.step) for c in st.credibility_history] == [(1, None), (None, 1)]
    assert len(st.dissents) == 1 and st.dissents[0].risk_kind == "value_wrong"
    assert st.new_information[0].kind == "monte_carlo" and st.new_information[0].data == {"yield": 0.88}
    assert st.new_information[1].patch == ConstraintPatch(available_capacitors_f=[1e-8])
    assert st.requirement.available_values.capacitors == [1e-8]  # the constraint event refreshed the card
    assert st.requirement.title == "2 kHz beacon detector"
    assert st.reactions[0].reaction.position_change == "softened"
    assert st.decision is not None and st.decision.mc_summary.yield_ == 0.88
    assert isinstance(st.build_sheet, BuildSheet) and st.build_sheet.probe_map == {"bpf1_out": "U1 pin 7"}
    assert st.build_sheet.opamp_count == 4 and st.build_sheet.rows[1].ref == "R_bpf1_R1"
    assert st.artifacts == {
        "schematic": "runs/r/schematic.svg", "sim:abc": "runs/_simcache/abc.npz", "report.html": "runs/r/report.html",
    }
    assert st.status == "done" and st.current_round == 3 and st.current_step == 1
    assert st.rate_limit.status == "rejected" and st.rate_limits[0].rate_limit_type == "five_hour"
    assert st.pause_reason is None and st.pause_reset_at is None and st.pending_probe_request_id is None
    assert len(st.measurements) == 2 and st.measurements[0].source == "bench"
    assert len(st.probe_results) == 1 and st.mismatches[0].node == "bpf2_out"
    h = next(iter(st.hypotheses.values()))
    assert len(st.hypotheses) == 1 and h.status == "diagnosed"
    assert st.probe_options[0].eig_bits == 0.8 and list(st.probe_options_by_step) == [1]
    assert st.bids[0].agent == "kit" and len(st.probe_requests) == 1
    assert st.beliefs[0].step == 1 and st.agent_updates[0].agent == "kit"
    assert st.diagnosis.posterior == 0.9 and st.diagnosis.hypothesis_id == h.id
    assert st.escalation is None and len(st.escalations) == 1 and st.escalations[0].resolved_seq is not None
    assert st.human_decisions[0].decision.kind == "accept_fix"
    assert st.human_decisions[0].escalation_seq == st.escalations[0].seq
    assert st.fixes[0].agent == "kit" and st.fix_decision.rule == "dominant" and st.resolved.verified
    assert len(st.chat) == 2 and st.chat[1].advisory is True
    assert st.tool_call_count == 1 and st.tool_calls_by_agent == {"kit": 1} and st.sim_count == 1
    assert st.llm_calls.count == 2 and st.llm_calls.input_tokens == 1010
    assert st.llm_calls.cost_usd == pytest.approx(0.004) and st.llm_calls.calls_with_unknown_cost == 1
    assert st.llm_calls.models == {"test": 1, "mystery": 1}
    assert st.llm_calls_by_agent["kit"].count == 1 and st.llm_calls_by_agent["headroom"].models == {"mystery": 1}
    assert st.paused is False and st.report["html_path"].endswith("report.html")
    assert st.errors[0].message == "ngspice timed out" and st.errors[0].details == {"timeout_s": 20}
    assert st.last_seq == len(events)
    # the folded state is JSON-serializable for GET /runs/{id}
    assert json.loads(st.model_dump_json())["run_id"] == "run2"


def test_hypothesis_withdrawal_is_folded():
    h1, h2 = make_hypothesis("kit"), make_hypothesis("assembly")
    st = fold("r", [
        _event(1, "HypothesisSubmitted", {"hypotheses": [h1, h2]}),
        _event(2, "AgentUpdated", {"agent": "kit", "step": 1, "update": {"statement": "wrong", "withdraw_hypothesis_ids": [h1.id, "ghost"]}}),
    ])
    assert st.hypotheses[h1.id].status == "withdrawn" and st.hypotheses[h2.id].status == "active"
    assert any("ghost" in w for w in st.fold_warnings)


def test_escalation_pending_until_decided():
    st = fold("r", [_event(1, "Escalated", {"kind": "pick_design", "payload": {"pareto_ids": ["a", "b"]}})])
    assert st.escalation is not None and st.escalation.kind == "pick_design" and st.escalation.ts
    assert st.status == "waiting_human"
    apply_event(st, _event(2, "RunPaused", {}))
    assert st.paused is True and st.status == "paused" and st.pause_reason == "user"
    apply_event(st, _event(3, "HumanDecided", {"decision": {"kind": "pick_design", "payload": {"proposal_id": "a"}}}))
    assert st.escalation is None and st.escalations[0].resolved_seq == 3
    assert st.human_decisions[0].escalation_seq == 1 and st.human_decisions[0].ts
    assert st.status == "paused"  # still paused; the decision does not resume
    apply_event(st, _event(4, "RunResumed", {}))
    assert st.status == "running" and st.pause_reason is None


def test_status_follows_probes_pauses_stops_and_fatal_errors():
    pr = ProbeRequest(option=ProbeOption(node="bpf1_out"), instructions="Probe it.", step=2)
    st = fold("r", [
        _event(1, "RunCreated", {"mode": "live"}),
        _event(2, "ProbeRequested", {"probe_request": pr}),
    ])
    assert st.status == "waiting_measurement" and st.pending_probe_request_id == pr.id and st.current_step == 2
    apply_event(st, _event(3, "RateLimited", {"status": "rejected", "reset_at": "2026-10-09T13:00:00+00:00"}))
    apply_event(st, _event(4, "RunPaused", {"reason": "rate_limit", "reset_at": "2026-10-09T13:00:00+00:00"}))
    assert st.status == "paused" and st.pause_reason == "rate_limit" and st.pause_reset_at.startswith("2026")
    assert st.rate_limit.status == "rejected" and st.rate_limit.agent is None
    apply_event(st, _event(5, "RunResumed", {}))
    assert st.status == "waiting_measurement"  # the probe is still outstanding
    result = ProbeResult(request_id=pr.id, vpp=0.4, source="manual", confirmed_by_user=True)
    apply_event(st, _event(6, "MeasurementRecorded", {"measurement": make_measurement(source="bench"), "result": result}))
    assert st.status == "running" and st.pending_probe_request_id is None
    apply_event(st, _event(7, "Error", {"where": "phase2", "message": "ngspice missing", "fatal": True}))
    assert st.status == "failed" and st.errors[0].details == {}
    apply_event(st, _event(8, "RunPaused", {}))
    assert st.status == "failed"  # terminal states are sticky
    st2 = fold("r", [
        _event(1, "Escalated", {"kind": "unmodeled", "payload": {}}),
        _event(2, "HumanDecided", {"decision": {"kind": "stop"}}),
    ])
    assert st2.status == "done"
    st3 = fold("r", [_event(1, "ReportBuilt", {"html_path": "r/report.html", "pdf_path": "r/report.pdf"})])
    assert st3.status == "done" and st3.artifacts["report.pdf"] == "r/report.pdf"


def test_fold_tolerates_garbage_payloads():
    garbage = [
        ("RequirementConfirmed", {"requirement": {"title": "incomplete"}}),
        ("ProposalSubmitted", {"nonsense": 1}),
        ("PhaseStarted", {"phase": "lunch"}),
        ("LLMCall", {"input_tokens": "lots", "cost_usd": "free"}),
        ("BidSubmitted", {}),
        ("ChatMessage", {}),
        ("Mismatch", {"mismatches": "not a list"}),
        ("Escalated", {}),
        ("HypothesisSubmitted", {"hypotheses": [{"bad": True}, 3]}),
    ]
    st = fold("r", [_event(i + 1, k, p) for i, (k, p) in enumerate(garbage)])
    assert st.last_seq == len(garbage) == len(st.fold_warnings)
    assert st.requirement is None and st.proposals == {} and st.phase == "brief"
    assert st.llm_calls.count == 0 and st.bids == [] and st.chat == [] and st.escalation is None
    assert any("requirement.id" in w for w in st.fold_warnings)
    assert any("PhaseStarted" in w for w in st.fold_warnings)


def test_fold_never_mints_identity():
    """Refolding the same log in another process must produce the same ids (SPEC 21 memoized fold)."""
    p = make_proposal()
    anonymous = p.model_dump(mode="json", exclude={"id"})
    a = fold("r", [_event(1, "ProposalSubmitted", {"proposal": anonymous})])
    b = fold("r", [_event(1, "ProposalSubmitted", {"proposal": anonymous})])
    assert a.proposals == b.proposals == {} and "proposal.id" in a.fold_warnings[0]
    nested = p.model_dump(mode="json")
    del nested["design"]["created_at"]
    st = fold("r", [_event(1, "ProposalSubmitted", {"proposal": nested})])
    assert st.proposals == {} and "proposal.design.created_at" in st.fold_warnings[0]
    assert missing_identity(PAYLOAD_MODELS["ProposalSubmitted"], {"proposal": p.model_dump(mode="json")}) == []


def test_apply_event_is_idempotent_per_seq():
    p = make_proposal()
    ev = _event(1, "EvaluationSubmitted", {"evaluation": make_evaluation(p.id)})
    st = fold("r", [ev, ev])
    apply_event(st, ev)
    assert len(st.evaluations) == 1 and st.last_seq == 1 and st.fold_warnings == []


def test_model_instances_in_payloads_fold_the_same_through_any_sink():
    sink = ListSink()
    p = make_proposal()
    sink.emit("ProposalSubmitted", {"proposal": p})
    sink.emit("HypothesisSubmitted", {"hypotheses": [make_hypothesis()]})
    assert isinstance(sink, EventSink)
    assert isinstance(sink.events[0].payload["proposal"], dict)  # normalized on construction
    st = fold("r", sink.events)
    assert st.fold_warnings == [] and list(st.proposals) == [p.id] and len(st.hypotheses) == 1


def test_run_manager_create_list_state_memo(tmp_path: Path):
    rm = RunManager(tmp_path / "runs", strict_payloads=True)
    req = load_requirement("beacon_2khz")
    run_id = rm.create_run(scenario_id="beacon-demo-01", requirement=req, mode="replay")
    assert (tmp_path / "runs" / run_id / "events.jsonl").exists()
    st = rm.state(run_id)
    assert st.requirement == req and st.last_seq == 1 and st.created_at is not None
    rm.get(run_id).append("PhaseStarted", {"phase": "design"})
    assert rm.state(run_id) is st and st.phase == "design" and st.last_seq == 2
    runs = rm.list_runs()
    assert [r.run_id for r in runs] == [run_id] and runs[0].phase == "design"
    # a fresh manager re-reads from disk
    assert RunManager(tmp_path / "runs").state(run_id).phase == "design"
    with pytest.raises(KeyError):
        rm.get("nope")
    with pytest.raises(ValueError):
        rm.create_run(mode="dream")


def test_second_writer_is_noticed(tmp_path: Path):
    a, b = RunManager(tmp_path / "runs"), RunManager(tmp_path / "runs")
    run_id = a.create_run()
    assert a.state(run_id).phase == "brief"
    b.get(run_id).append("PhaseStarted", {"phase": "design"})
    assert a.get(run_id).last_seq == 2 and a.state(run_id).phase == "design"


def test_state_fold_is_safe_under_concurrent_callers(tmp_path: Path):
    rm = RunManager(tmp_path / "runs")
    run_id = rm.create_run()
    p = make_proposal()
    for _ in range(5):
        rm.get(run_id).append("EvaluationSubmitted", {"evaluation": make_evaluation(p.id)})
    threads = [threading.Thread(target=rm.state, args=(run_id,)) for _ in range(16)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(rm.state(run_id).evaluations) == 5


def test_strict_payloads_raise_and_lenient_ones_warn(tmp_path: Path, caplog):
    strict = EventLog(tmp_path / "strict", strict_payloads=True)
    with pytest.raises(ValueError, match="PhaseStarted payload"):
        strict.append("PhaseStarted", {"phase": "lunch"})
    assert strict.last_seq == 0
    lenient = EventLog(tmp_path / "lenient")
    lenient.append("PhaseStarted", {"phase": "lunch"})
    assert lenient.last_seq == 1 and "does not match its schema" in caplog.text


def test_numpy_and_complex_values_serialize(tmp_path: Path):
    log = EventLog(tmp_path / "np")
    payload = {
        "where": "mc",
        "message": "arrays",
        "samples": np.array([1.0, 2.0, 3.0]),
        "grid": np.arange(4).reshape(2, 2),
        "scalar": np.float64(1.5),
        "flag": np.bool_(True),
        "c": np.complex128(1 + 2j),
        "spectrum": np.array([1 + 1j, 2 - 1j]),
        "py_complex": 3 - 4j,
        "zero_d": np.array(7.0),
    }
    ev = log.append("Error", payload)
    on_disk = json.loads(log.path.read_text().splitlines()[0])["payload"]
    assert on_disk == ev.payload
    assert on_disk["samples"] == [1.0, 2.0, 3.0] and on_disk["grid"] == [[0, 1], [2, 3]]
    assert on_disk["scalar"] == 1.5 and on_disk["flag"] is True and on_disk["zero_d"] == 7.0
    assert on_disk["c"] == {"re": 1.0, "im": 2.0} and on_disk["py_complex"] == {"re": 3.0, "im": -4.0}
    assert on_disk["spectrum"] == {"re": [1.0, 2.0], "im": [1.0, -1.0]}
    assert jsonable({"v": np.array([1.0, 2.0])}) == {"v": [1.0, 2.0]}


def test_non_finite_measurements_round_trip(tmp_path: Path):
    log = EventLog(tmp_path / "nan", strict_payloads=True)
    for value in (float("nan"), float("inf"), float("-inf")):
        log.append("MeasurementRecorded", {"measurement": make_measurement(name="q_actual", value=value)})
    raw = [json.loads(line)["payload"]["measurement"]["value"] for line in log.path.read_text().splitlines()]
    assert raw == ["NaN", "Infinity", "-Infinity"]
    st = fold("nan", EventLog(tmp_path / "nan").read())
    assert st.fold_warnings == [] and len(st.measurements) == 3
    values = [m.value for m in st.measurements]
    assert math.isnan(values[0]) and values[1] == math.inf and values[2] == -math.inf


def test_crash_recovery_never_reuses_a_seq(tmp_path: Path):
    log = EventLog(tmp_path / "crash")
    for _ in range(3):
        log.append("RunPaused", {})
    with log.path.open("r+b") as fh:  # the process died while writing line 3
        fh.truncate(log.path.stat().st_size - 10)
    assert not log.path.read_bytes().endswith(b"\n")
    reopened = EventLog(tmp_path / "crash")
    assert reopened.last_seq == 3
    ev = reopened.append("RunResumed", {})
    assert ev.seq == 4
    lines = log.path.read_text().splitlines()
    assert len(lines) == 4 and json.loads(lines[-1])["seq"] == 4
    assert [e.seq for e in reopened.read()] == [1, 2, 4]  # line 3 is corrupt and skipped, not glued
    assert RunManager(tmp_path).state("crash").paused is False


def test_unreadable_last_line_still_counts_for_seq(tmp_path: Path):
    log = EventLog(tmp_path / "future")
    log.append("RunPaused", {})
    with log.path.open("a") as fh:
        fh.write('{"seq": 2, "ts": "t", "run_id": "future", "kind": "FromTheFuture", "payload": {}}\n')
    reopened = EventLog(tmp_path / "future")
    assert reopened.last_seq == 2 and reopened.append("RunResumed", {}).seq == 3
    assert [json.loads(line)["seq"] for line in log.path.read_text().splitlines()] == [1, 2, 3]


def test_read_since_seq_seeks_from_the_remembered_offset(tmp_path: Path, monkeypatch):
    """An incremental fold or a ``?since_seq=`` resync must not rescan the whole file."""
    log = EventLog(tmp_path / "big")
    for _ in range(1000):
        log.append("RunPaused", {})
    starts: list[int] = []
    original = EventLog._start_offset_locked

    def spy(self, since_seq):
        off = original(self, since_seq)
        starts.append(off)
        return off

    monkeypatch.setattr(EventLog, "_start_offset_locked", spy)
    size = log.path.stat().st_size
    tail = log.read(since_seq=990)
    assert [e.seq for e in tail] == list(range(991, 1001))
    assert 0 < starts[-1] < size and size - starts[-1] < 10 * 150  # started within the last ten lines
    assert log.read(since_seq=1000) == [] and starts[-1] == size
    assert len(log.read(since_seq=0)) == 1000 and starts[-1] == 0
    t0 = time.perf_counter()
    for _ in range(200):
        log.read(since_seq=990)
    assert time.perf_counter() - t0 < 2.0  # 200 x 10 lines, not 200 x 1000
    # a fresh instance rebuilds the index from disk and seeks just the same
    reopened = EventLog(tmp_path / "big")
    assert [e.seq for e in reopened.read(since_seq=998)] == [999, 1000]
    assert starts[-1] > 0 and reopened.last_seq == 1000


def test_index_follows_growth_and_shrink_of_the_file(tmp_path: Path):
    a = EventLog(tmp_path / "shared")
    b = EventLog(tmp_path / "shared")
    for _ in range(3):
        a.append("RunPaused", {})
    assert [e.seq for e in b.read(since_seq=1)] == [2, 3]  # b indexed only the new tail
    b.append("RunResumed", {})
    assert a.last_seq == 4 and [e.seq for e in a.read(since_seq=3)] == [4]
    # the file shrank (someone truncated it): full rescan, no stale offsets
    lines = a.path.read_bytes().splitlines(keepends=True)
    a.path.write_bytes(b"".join(lines[:2]))
    assert [e.seq for e in a.read(since_seq=0)] == [1, 2] and a.read(since_seq=1)[0].seq == 2
    assert a.append("RunPaused", {}).seq == 5  # last_seq never goes backwards
    assert [e.seq for e in EventLog(tmp_path / "shared").read(since_seq=2)] == [5]


def test_corrupt_line_is_skipped(tmp_path: Path):
    log = EventLog(tmp_path / "run3")
    log.append("RunCreated", {"mode": "live"})
    with log.path.open("a") as fh:
        fh.write("{not json\n")
    log.append("PhaseStarted", {"phase": "design"})
    assert [e.seq for e in EventLog(tmp_path / "run3").read()] == [1, 2]


async def test_subscribe_receives_events_in_order(tmp_path: Path):
    log = EventLog(tmp_path / "run4")
    q = log.subscribe()
    log.append("RunCreated", {"mode": "live"})
    await asyncio.to_thread(log.append, "PhaseStarted", {"phase": "design"})
    first = await asyncio.wait_for(q.get(), 1)
    second = await asyncio.wait_for(q.get(), 1)
    assert (first.kind, second.kind) == ("RunCreated", "PhaseStarted")
    log.unsubscribe(q)
    log.append("RunPaused", {})
    assert q.empty()


async def test_slow_subscriber_is_dropped(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(runs_module, "SUBSCRIBER_QUEUE_SIZE", 2)
    log = EventLog(tmp_path / "run5")
    q = log.subscribe()
    for _ in range(3):
        log.append("RunPaused", {})
    assert q.qsize() == 2 and id(q) not in log._subscribers
    log.append("RunResumed", {})
    assert q.qsize() == 2
