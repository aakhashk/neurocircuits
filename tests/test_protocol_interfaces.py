"""The M2 seams added to interfaces.py and the shared plumbing in common.py."""

from __future__ import annotations

import asyncio

import pytest
from app.domain import Design, HumanDecision, ProbeResult, RateLimited, StepFailed, Stimulus
from app.domain.debug import ProbeOption, ProbeRequest
from app.protocol import common
from app.protocol.interfaces import (
    AsyncioRunControl,
    Inbox,
    NoopInbox,
    NoopRunControl,
    QueueInbox,
    RunControl,
    ScenarioEvent,
)
from app.scenarios.loader import ScheduledEvent, load_requirement
from fakes import FakeMember, FakeSink, build_topology


async def test_inboxes():
    assert isinstance(NoopInbox(), Inbox) and await NoopInbox().drain() == []
    q = QueueInbox()
    assert isinstance(q, Inbox) and len(q) == 0
    q.push(HumanDecision(kind="stop", payload={}))
    q.push(HumanDecision(kind="override", payload={"agent": "kit"}))
    assert len(q) == 2
    drained = await q.drain()
    assert [d.kind for d in drained] == ["stop", "override"] and await q.drain() == [] and len(q) == 0


async def test_asyncio_run_control_pauses_and_resumes():
    control = AsyncioRunControl(concurrency=2)
    assert isinstance(control, RunControl) and not control.paused and control.concurrency == 2
    await asyncio.wait_for(control.wait_if_paused(), 1)
    control.pause()
    assert control.paused
    waiter = asyncio.create_task(control.wait_if_paused())
    await asyncio.sleep(0.01)
    assert not waiter.done()
    control.resume()
    await asyncio.wait_for(waiter, 1)
    assert not control.paused


def test_scenario_event_is_structural():
    assert isinstance(ScheduledEvent(after_round=1, kind="monte_carlo"), ScenarioEvent)


async def test_run_members_collects_outputs_and_logs_abstentions():
    sink = FakeSink()
    members = [FakeMember("a"), FakeMember("b", fail={"react"}), FakeMember("c", fail={"react"}, raise_=RateLimited("allowed_warning"))]
    control = NoopRunControl(concurrency=4)

    async def call(member):
        if "react" in member.fail:
            member._enter("react", None)
        return member.role.upper()

    outs = await common.run_members(members, call, sink=sink, control=control, where="test.step", round=3)
    assert outs == {"a": "A"}
    errors = sink.of("Error")
    assert [(e["agent"], e["round"]) for e in errors] == [("b", 3), ("c", 3)] and all(e["where"] == "test.step" for e in errors)
    assert control.concurrency == 1 and sink.of("RateLimited")[0]["agent"] == "c" and not sink.of("RunPaused")


async def test_run_members_rejected_rate_limit_pauses_then_retries_after_resume():
    """Review case: the rejected member's step is not thrown away; it runs again once the run resumes."""
    sink = FakeSink()
    control = AsyncioRunControl()
    attempts: list[str] = []

    async def call(member):
        attempts.append(member.role)
        if len(attempts) == 1:
            raise RateLimited("rejected", reset_at="2026-10-09T13:00:00+00:00", rate_limit_type="five_hour", utilization=1.0)
        return "verdict"

    task = asyncio.create_task(common.run_members([FakeMember("robustness")], call, sink=sink, control=control, where="w"))
    await asyncio.sleep(0.02)
    assert control.paused and not task.done()
    assert sink.of("RunPaused") == [{"reason": "rate_limit", "reset_at": "2026-10-09T13:00:00+00:00"}]
    limited = sink.of("RateLimited")[0]
    assert limited["rate_limit_type"] == "five_hour" and limited["utilization"] == 1.0
    control.resume()
    assert await asyncio.wait_for(task, 1) == {"robustness": "verdict"} and attempts == ["robustness", "robustness"]
    assert not sink.of("Error")

    # rejected again on the retry: an abstention after all
    async def always(member):
        raise RateLimited("rejected")

    sink = FakeSink()
    control = AsyncioRunControl()
    task = asyncio.create_task(common.run_members([FakeMember("a")], always, sink=sink, control=control, where="w"))
    await asyncio.sleep(0.02)
    control.resume()
    await asyncio.sleep(0.02)
    control.resume()
    assert await asyncio.wait_for(task, 1) == {} and len(sink.of("Error")) == 1 and len(sink.of("RateLimited")) == 2


async def test_run_members_queued_members_wait_out_a_rejection():
    """Review case: after one member's rejection paused the run, the members queued behind it used to call
    the backend inside the rejected window, emit their own RunPaused and spend their only retry."""
    sink = FakeSink()
    control = AsyncioRunControl(concurrency=1)
    paused_at_call: dict[str, list[bool]] = {}
    rejected = {"done": False}

    async def call(member):
        paused_at_call.setdefault(member.role, []).append(control.paused)
        if not rejected["done"]:
            rejected["done"] = True
            raise RateLimited("rejected", reset_at="2026-10-09T13:00:00+00:00")
        return member.role

    members = [FakeMember(r) for r in ("selectivity", "robustness", "headroom", "kit")]
    task = asyncio.create_task(common.run_members(members, call, sink=sink, control=control, where="w"))
    await asyncio.sleep(0.05)
    assert control.paused and not task.done()
    assert paused_at_call == {"selectivity": [False]}, "nobody else called the backend while paused"
    control.resume()
    outs = await asyncio.wait_for(task, 1)
    assert outs == {r: r for r in ("selectivity", "robustness", "headroom", "kit")}
    assert all(not any(flags) for flags in paused_at_call.values())
    assert len(sink.of("RunPaused")) == 1 and len(sink.of("RateLimited")) == 1 and not sink.of("Error")

    # a second rejection while already paused records the RateLimited but not a second RunPaused
    sink = FakeSink()
    control = AsyncioRunControl()
    common.report_rate_limit(sink, control, "a", "rejected")
    common.report_rate_limit(sink, control, "b", "rejected")
    assert len(sink.of("RateLimited")) == 2 and len(sink.of("RunPaused")) == 1


async def test_run_members_warning_keeps_the_step_and_throttles_the_rest():
    """Review cases: allowed_warning retries the step instead of dropping it, and members that have not
    started yet run one at a time (the limiter re-reads ``control.concurrency``)."""
    sink = FakeSink()
    control = NoopRunControl(concurrency=4)
    active = {"now": 0, "max": 0}
    warned: set[str] = set()

    async def call(member):
        if member.role == "a" and "a" not in warned:
            warned.add("a")
            raise RateLimited("allowed_warning")
        active["now"] += 1
        active["max"] = max(active["max"], active["now"])
        await asyncio.sleep(0.01)
        active["now"] -= 1
        return member.role

    members = [FakeMember(r) for r in ("a", "b", "c", "d")]
    outs = await common.run_members(members, call, sink=sink, control=control, where="w")
    assert outs == {"a": "a", "b": "b", "c": "c", "d": "d"} and control.concurrency == 1
    assert active["max"] == 1 and not sink.of("Error")


async def test_run_members_cancels_siblings_on_a_real_error():
    sink = FakeSink()
    finished: list[str] = []

    async def call(member):
        if member.role == "selectivity":
            raise RuntimeError("a real bug")
        await asyncio.sleep(0.05)
        finished.append(member.role)
        return member.role

    with pytest.raises(RuntimeError):
        await common.run_members([FakeMember("selectivity"), FakeMember("robustness")], call, sink=sink, control=NoopRunControl(), where="w")
    await asyncio.sleep(0.1)
    assert finished == [], "the other member's call was cancelled, not left running"


def test_report_rate_limit_out_of_band():
    sink = FakeSink()
    control = AsyncioRunControl(concurrency=3)
    common.report_rate_limit(sink, control, "kit", "allowed", rate_limit_type="seven_day", utilization=0.4)
    assert control.concurrency == 3 and not control.paused and sink.of("RateLimited")[0]["utilization"] == 0.4
    common.report_rate_limit(sink, control, "kit", "allowed_warning")
    assert control.concurrency == 1 and not control.paused
    common.report_rate_limit(sink, NoopRunControl(), None, "rejected")
    assert not sink.of("RunPaused"), "a control that cannot pause is only told"
    common.report_rate_limit(sink, control, "kit", "rejected", reset_at="2026-10-09T13:00:00+00:00")
    assert control.paused and sink.of("RunPaused")[0]["reason"] == "rate_limit"


def test_clamp_credibility_and_finite_result():
    cred = {"a": -1.0, "b": float("nan"), "c": 5.0, "d": 1.2}
    common.clamp_credibility(cred)
    assert cred == {"a": 0.5, "b": 1.0, "c": 2.0, "d": 1.2}
    sink = FakeSink()
    ok = ProbeResult(request_id="r", vpp=0.5, dc=1.6, source="manual")
    assert common.finite_result(sink, ok, "w") is ok
    bad = common.finite_result(sink, ProbeResult(request_id="r", vpp=float("inf"), dc=float("nan"), source="manual"), "w")
    assert bad.vpp is None and bad.dc is None and "non-finite vpp and dc" in sink.of("Error")[0]["message"]


async def test_step_boundary_waits_then_drains():
    control = AsyncioRunControl()
    inbox = QueueInbox()
    inbox.push(HumanDecision(kind="stop", payload={}))
    assert [d.kind for d in await common.step_boundary(control, inbox)] == ["stop"]
    assert await common.step_boundary(NoopRunControl(), NoopInbox()) == []


async def test_design_key_ignores_ids_and_sees_values():
    a = await build_topology("2xMFB-Q3")
    b = await build_topology("2xMFB-Q3")
    assert a.id != b.id and common.design_key(a) == common.design_key(b)
    c = b.model_copy(deep=True)
    c.stages[1].components[0].value *= 10
    assert common.design_key(c) != common.design_key(b)
    d = b.model_copy(deep=True)
    d.overrides["supply_v"] = 2.5
    assert common.design_key(d) != common.design_key(b)


def test_probe_instructions_and_record_result():
    req = load_requirement("beacon_2khz")
    sine = Stimulus(f_hz=2000, amp_a=req.input_signal.amp_max_a)
    text = common.probe_instructions("bpf1_out", sine, req, "U1 pin 1")
    assert "2000 Hz" in text and "largest" in text and "bpf1_out (U1 pin 1)" in text and "Vpp" in text
    weak = common.probe_instructions("det_out", Stimulus(f_hz=2000, amp_a=req.input_signal.amp_min_a), req, "det_out")
    assert "smallest" in weak and "(det_out)" not in weak
    dc = common.probe_instructions("tia_out", None, req, "")
    assert "Switch the input signal off" in dc and "DC" in dc
    sink = FakeSink()
    request = ProbeRequest(option=ProbeOption(node="bpf1_out", stimulus=sine), instructions="x")
    both = common.record_result(sink, request, ProbeResult(request_id=request.id, vpp=0.5, dc=1.6, source="manual"))
    assert [m.name for m in both] == ["vpp", "dc"] and all(m.source == "bench" for m in both)
    recorded = sink.of("MeasurementRecorded")
    assert recorded[0]["result"] is not None and recorded[1]["result"] is None
    assert common.record_result(sink, request, ProbeResult(request_id=request.id, source="manual")) == []


def test_fake_member_is_a_council_member():
    from app.protocol.interfaces import CouncilMember

    assert isinstance(FakeMember("kit"), CouncilMember)
    with pytest.raises(StepFailed):
        FakeMember("kit", fail={"bid"})._enter("bid", None)


async def test_design_fixture_shape():
    d = await build_topology("3xMFB-Q5")
    assert isinstance(d, Design) and d.probe_nodes[-1] == "det_out" and d.opamp_count == 5
