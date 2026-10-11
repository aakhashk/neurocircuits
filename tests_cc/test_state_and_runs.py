import asyncio

from circuit_council.domain.events import Event
from circuit_council.domain.state import fold
from circuit_council.runs import EventLog, RunManager


def test_event_log_roundtrip_and_subscribe(runs_dir):
    log = EventLog(runs_dir / "r1")
    e1 = log.append("RunCreated", {"request": "x", "backend": "test", "model": "test:canned", "personas": ["a"]})
    log.append("PhaseStarted", {"phase": "design", "round": 2})
    assert e1.seq == 1 and log.last_seq == 2 and [e.kind for e in log.read()] == ["RunCreated", "PhaseStarted"]
    again = EventLog(runs_dir / "r1")
    assert again.last_seq == 2 and again.read(since_seq=1)[0].kind == "PhaseStarted"

    async def sub():
        q = log.subscribe()
        log.append("Error", {"where": "x", "message": "y"})
        ev = await asyncio.wait_for(q.get(), 1)
        log.unsubscribe(q)
        return ev.kind

    assert asyncio.run(sub()) == "Error"


def test_fold_is_tolerant():
    evs = [
        Event(seq=1, ts="t", run_id="r", kind="RunCreated", payload={"request": "q", "backend": "test", "model": "m", "personas": ["minimalist"]}),
        Event(seq=2, ts="t", run_id="r", kind="ProposalSubmitted", payload={"proposal": {"bad": True}}),
        Event(seq=3, ts="t", run_id="r", kind="LLMCall", payload={"agent": "a", "input_tokens": 5, "output_tokens": 2, "cost_usd": 0.1, "model_name": "m"}),
        Event(seq=4, ts="t", run_id="r", kind="SimRun", payload={"cached": True}),
        Event(seq=5, ts="t", run_id="r", kind="Resolved", payload={"version_id": None, "summary": "done"}),
        Event(seq=2, ts="t", run_id="r", kind="RunStopped", payload={}),
    ]
    st = fold("r", evs)
    assert st.status == "resolved" and st.request == "q" and st.llm.calls == 1 and st.llm.cost_usd == 0.1 and st.sims.cached == 1
    assert len(st.errors) == 1 and "event #2" in st.errors[0] and st.last_seq == 5


def test_run_manager(runs_dir):
    m = RunManager(runs_dir)
    log = m.create_run("make a thing", "test", "test:canned", ["minimalist"], 2, 1)
    assert m.exists(log.run_id) and not m.exists("nope")
    st = m.state(log.run_id)
    assert st.request == "make a thing" and st.personas == ["minimalist"] and st.status == "intake"
    log.append("Unresolved", {"version_id": None, "summary": "no"})
    assert m.state(log.run_id).status == "unresolved"
    assert any(r.run_id == log.run_id for r in m.list_runs())


def test_tie_answered_in_a_fix_round_keeps_fixing():
    evs = [
        Event(seq=1, ts="t", run_id="r", kind="RunCreated", payload={"request": "q", "personas": ["agent1", "agent2"]}),
        Event(seq=2, ts="t", run_id="r", kind="PhaseStarted", payload={"phase": "fix", "round": 1}),
        Event(seq=3, ts="t", run_id="r", kind="HumanAsked", payload={"ask": {"id": "a1", "kind": "pick_design", "payload": {}}}),
        Event(seq=4, ts="t", run_id="r", kind="HumanAnswered", payload={"ask_id": "a1", "kind": "pick_design", "decision": {"chosen_id": "p"}}),
    ]
    st = fold("r", evs[:3])
    assert st.status == "awaiting_human"
    assert fold("r", evs).status == "fixing"


def test_dead_run_reads_as_interrupted(runs_dir):
    m = RunManager(runs_dir)
    live = m.create_run("live run", "test", "test:canned", ["agent1", "agent2"], 1, 0)
    live.append("PhaseStarted", {"phase": "design", "round": 1})
    assert m.is_live(live.run_id) and m.state(live.run_id).status == "designing"
    live.release()  # the process that ran it is gone (Ctrl-C, crash): no terminal event, nobody holds the run
    assert not m.is_live(live.run_id) and m.state(live.run_id).status == "interrupted"
    assert next(r for r in m.list_runs() if r.run_id == live.run_id).status == "interrupted"
    live.append("RunStopped", {"reason": "x"})
    assert m.state(live.run_id).status == "stopped"


def test_stop_answers_a_pending_pick_design_question(runs_dir):
    from circuit_council.config import get_settings
    from circuit_council.council.engine import RunControl
    from circuit_council.council.gates import STOPPED_DECISION, WaitingGate, check_decision
    from circuit_council.service import ActiveRun, RunService

    assert check_decision("pick_design", {"options": [{"proposal_id": "p1"}]}, dict(STOPPED_DECISION)) == (STOPPED_DECISION, None)

    async def go():
        svc = RunService(get_settings())
        log = EventLog(runs_dir / "stop-pick")
        gate = WaitingGate(log, timeout_s=900)
        task = asyncio.get_running_loop().create_task(gate.ask("pick_design", {"options": [{"proposal_id": "p1"}, {"proposal_id": "p2"}]}))
        await asyncio.sleep(0.05)
        svc.active["stop-pick"] = ActiveRun(engine=None, gate=gate, control=RunControl(), task=task)  # type: ignore[arg-type]
        assert svc.stop("stop-pick")
        return await asyncio.wait_for(task, timeout=5)

    assert asyncio.run(go()).get("stopped") is True
