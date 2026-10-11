"""The fabric: signed envelopes, the in-process bus, the engine's use of it, and (live only) AGNTCY SLIM,
the AGNTCY Directory and the Observe SDK. Fakes, not mocks; everything but the live tests is offline."""

from __future__ import annotations

import asyncio
import collections
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
from circuit_council.agents.roster import agent_ids
from circuit_council.config import get_settings
from circuit_council.council.engine import RunEngine
from circuit_council.domain.state import fold
from circuit_council.fabric import (
    MODERATOR,
    CouncilFabric,
    DevIdentityProvider,
    Envelope,
    LocalBus,
    LocalTransport,
    MessageLog,
    sender_name_for,
)
from circuit_council.fabric.envelope import plain
from circuit_council.llm.backend_test import TestBackend
from circuit_council.llm.prompt_block import parse_context
from circuit_council.runs import RunManager

LOWPASS = "RC low-pass filter with 1 kHz cutoff for a 1 Vpp signal"
live = pytest.mark.skipif(os.environ.get("CC_AGNTCY_LIVE") != "1", reason="needs the AGNTCY containers; set CC_AGNTCY_LIVE=1")


def _env(sender: str = "agent1", **kw) -> Envelope:
    base = {"run_id": "r1", "sender": sender, "sender_name": sender_name_for(sender), "seq": 1, "type": "proposal", "payload": plain({"x": 1.5, "inf": float("inf"), "n": [1, 2]})}
    return Envelope(**{**base, **kw})


# --- envelopes and identities ---------------------------------------------------------------------------------


def test_envelope_signature_verifies_survives_the_wire_and_detects_tampering():
    ids = DevIdentityProvider(["agent1", "agent2", MODERATOR])
    env = ids.sign_envelope(_env())
    assert env.signature and env.signature.mode == "development" and ids.verify_envelope(env)
    assert env.payload["inf"] == "inf", "non-finite floats are made plain before signing"
    wire = Envelope.from_bytes(env.to_bytes())
    assert wire.canonical_bytes() == env.canonical_bytes() and ids.verify_envelope(wire)
    assert not ids.verify_envelope(wire.model_copy(update={"payload": {**wire.payload, "x": 2.0}}))
    assert not ids.verify_envelope(wire.model_copy(update={"round": 3}))
    assert not ids.verify_envelope(wire.model_copy(update={"sender": "agent2"})), "key id must be the sender"
    assert not ids.verify_envelope(_env()), "an unsigned envelope does not verify"
    # deterministic development keys: a fresh provider with the same seed verifies the same envelope
    assert DevIdentityProvider(["agent1"]).verify_envelope(wire)
    assert not DevIdentityProvider(["agent1"], seed="other").verify_envelope(wire)
    assert sender_name_for(MODERATOR) == "circuit_council/system/moderator" and sender_name_for("agent3") == "circuit_council/agents/agent3"


async def test_local_bus_fans_out_to_everyone_but_the_sender(tmp_path):
    bus = LocalBus()
    ts = {a: LocalTransport(bus, a) for a in ("moderator", "agent1", "agent2")}
    for t in ts.values():
        await t.start()
    env = DevIdentityProvider(["agent1"]).sign_envelope(_env())
    await ts["agent1"].publish(env)
    assert (await ts["agent2"].receive(0.1)).message_id == env.message_id
    assert (await ts["moderator"].receive(0.1)).message_id == env.message_id
    assert await ts["agent1"].receive(0.05) is None, "no echo to the sender"
    log = MessageLog(tmp_path / "f.jsonl")
    log.append(env, direction="out", observer="agent1")
    assert MessageLog.load(tmp_path / "f.jsonl").envelopes()[0].message_id == env.message_id


async def test_inbox_keeps_other_messages_for_later_and_never_hangs(tmp_path):
    fab = CouncilFabric("local", log_path=tmp_path / "fabric.jsonl", inbox_timeout_s=0.2)
    await fab.open("r1", ["agent1", "agent2", "agent3"])
    await fab.publish(MODERATOR, "control", {"event": "round_open"}, phase="design", round=1)
    await fab.publish("agent1", "proposal", {"proposal_id": "p1"}, phase="design", round=1)
    await fab.publish("agent2", "proposal", {"proposal_id": "p2"}, phase="design", round=1)
    got = await fab.inbox("agent3", "proposal", phase="design", round=1, expected_senders=["agent1", "agent2", "agent3"])
    assert [e.payload["proposal_id"] for e in got] == ["p1", "p2"]
    own = await fab.inbox("agent1", "proposal", phase="design", round=1, expected_senders=["agent1", "agent2"])
    assert [e.sender for e in own] == ["agent2"], "an agent is never sent its own envelope"
    ctl = await fab.inbox("agent3", "control", phase="design", round=1, expected_senders=[MODERATOR])
    assert ctl and ctl[0].payload["event"] == "round_open", "read while waiting for proposals, kept in the backlog"
    loop = asyncio.get_running_loop()
    t0 = loop.time()
    assert await fab.inbox("agent3", "proposal", phase="design", round=2, expected_senders=["agent1"]) == []
    assert loop.time() - t0 < 1.0
    st = fab.stats()
    assert st["messages"] == 3 and st["signature_failures"] == 0 and st["by_type"] == {"control": 1, "proposal": 2}
    await fab.close()
    assert fab.label == "in-process bus"


# --- the engine on the fabric ----------------------------------------------------------------------------------


def run_request(runs_dir, request, backend=None, **kw):
    m = RunManager(runs_dir)
    backend = backend or TestBackend()
    log = m.create_run(request, "test", backend.model_name, agent_ids(kw.get("agents") or 3), kw.get("max_rounds", 1), kw.get("max_fix_rounds", 1))
    eng = RunEngine(request, log, log.run_dir, backend=backend, **kw)
    st = asyncio.run(eng.run())
    return eng, st, log


class ContextProbe(TestBackend):
    """The canned council that also keeps every evaluate context it was given, per agent."""

    def __init__(self, **kw):
        super().__init__(**kw)
        self.evaluate_contexts: list[tuple[str, dict]] = []

    async def run_step(self, role, user_prompt, output_model, tools, budget, purpose="agent", images=None):
        data = parse_context(user_prompt) or {}
        if data.get("step") == "evaluate":
            self.evaluate_contexts.append((role, data))
        return await super().run_step(role, user_prompt, output_model, tools, budget, purpose, images)


@pytest.mark.spice
def test_engine_run_writes_a_verified_wire_record(runs_dir):
    eng, st, log = run_request(runs_dir, LOWPASS, backend=TestBackend(model_name="test:flawed"), agents=3, max_rounds=1, max_fix_rounds=2, pdf=False)
    assert st.status == "resolved", st.outcome
    assert not st.errors, st.errors
    events = log.read()
    kinds = [e.kind for e in events]
    assert kinds.index("FabricOpened") < kinds.index("BriefDrafted") and "FabricClosed" in kinds
    assert st.fabric is not None and st.fabric.mode == "local" and st.fabric.transport_label == "in-process bus" and st.fabric.closed
    assert st.fabric.roster == ["agent1", "agent2", "agent3"] and st.fabric.identity_mode == "development" and st.fabric.directory is None

    path = log.run_dir / "fabric.jsonl"
    wire = MessageLog.load(path)
    out = wire.envelopes("out")
    counts = collections.Counter(e.type for e in out)
    design_props = [p for p in st.proposals if p.phase == "design"]
    fix_props = [p for p in st.proposals if p.phase == "fix"]
    evaluators = {(e.agent, e.phase, e.round) for e in st.evaluations}
    fix_rounds = sum(1 for e in events if e.kind == "FixRoundStarted")
    design_rounds = sum(1 for r in st.rounds if r.phase == "design")
    assert counts["proposal"] == len(design_props) == 3
    assert counts["fix"] == len(fix_props) >= 1
    assert counts["evaluation"] == len(evaluators)
    assert counts["checks"] == design_rounds + sum(1 for r in st.rounds if r.phase == "fix")
    assert counts["decision"] == design_rounds + 1, "one per round plus the final design decision"
    assert counts["fix_decision"] >= 2 * len(st.fix_decisions)
    assert counts["verification"] == len(st.verifications)
    assert counts["dissent"] == len(st.dissents)
    assert counts["control"] == 2 + 2 * (design_rounds + fix_rounds), "session open/close plus each round's open/close"
    # every envelope verifies against fresh deterministic keys; senders sign as themselves
    ids = DevIdentityProvider(["agent1", "agent2", "agent3", MODERATOR])
    assert all(ids.verify_envelope(e) for e in wire.envelopes(None))
    assert {e.sender for e in out if e.type in ("proposal", "evaluation")} <= {"agent1", "agent2", "agent3"}
    assert {e.sender for e in out if e.type in ("control", "checks", "decision", "verification", "fix_decision")} == {MODERATOR}
    for e in out:
        if e.type == "proposal":
            p = next(p for p in design_props if p.id == e.payload["proposal_id"])
            assert e.sender == p.agent and e.payload["netlist_hash"] == st.versions[p.version_id].netlist_hash
    stats = st.fabric.stats
    assert stats["messages"] == len(out) and stats["signature_failures"] == 0 and stats["dropped"] == 0
    assert stats["missed"] == 0 and stats["missing_or_late"] == 0
    assert stats["delivered"] == stats["expected_deliveries"] == len(out) * 3
    assert fold(st.run_id, events).fabric == st.fabric
    html = Path(st.report_path).read_text(encoding="utf-8")
    assert "in-process bus (not AGNTCY)" in html and f"{stats['messages']} messages" in html


class DropOne(LocalTransport):
    """agent2's transport loses agent1's design proposal (and only that)."""

    lost: list[str] = []

    async def receive(self, timeout_s):
        env = await super().receive(timeout_s)
        if env is not None and self.agent_id == "agent2" and env.type == "proposal" and env.sender == "agent1":
            DropOne.lost.append(env.payload["proposal_id"])
            return await super().receive(timeout_s)
        return env


@pytest.mark.spice
def test_evaluate_context_comes_from_the_inbox(runs_dir):
    DropOne.lost = []
    backend = ContextProbe()
    fabric = CouncilFabric("local", transport_factory=DropOne, inbox_timeout_s=0.2)
    _, st, log = run_request(runs_dir, LOWPASS, backend=backend, agents=3, max_rounds=1, max_fix_rounds=0, build_report=False, fabric=fabric)
    assert st.status in ("resolved", "unresolved") and st.status != "failed", st.outcome
    assert len(DropOne.lost) == 1
    lost = DropOne.lost[0]
    seen = {role: [p["id"] for p in data["proposals"]] for role, data in backend.evaluate_contexts if data.get("phase", "design") == "design"}
    assert lost not in seen["agent2"] and lost in seen["agent1"] and lost in seen["agent3"]
    assert len(seen["agent2"]) == 2, "its own proposal plus agent3's"
    errs = [e.payload for e in log.read() if e.kind == "Error"]
    assert errs == [{"where": "fabric", "message": f"agent2 did not receive {lost}; evaluating without it", "fatal": False}]
    assert not any(e.agent == "agent2" and e.proposal_id == lost for e in st.evaluations)
    # the lost delivery is counted, not hidden behind "0 dropped"
    assert st.fabric.stats["missed"] == 1 and st.fabric.stats["missing_or_late"] >= 1


@pytest.mark.spice
def test_slim_unavailable_fails_fast_before_any_model_call(runs_dir, monkeypatch):
    monkeypatch.setitem(sys.modules, "slim_bindings", None)  # as if the optional package were not installed
    settings = get_settings().model_copy(update={"fabric": "slim"})
    _, st, log = run_request(runs_dir, LOWPASS, settings=settings, agents=2, build_report=False)
    assert st.status == "failed" and "slim" in st.outcome.lower() and st.llm.calls == 0
    assert not any(e.kind in ("StepStarted", "BriefDrafted", "FabricOpened") for e in log.read())


@pytest.mark.spice
def test_a_failure_after_the_fabric_opens_closes_it_and_ends_the_run(runs_dir, monkeypatch):
    from circuit_council.fabric import telemetry

    def broken(*a, **k):
        raise ValueError("Port could not be cast to integer value as '43l8'")

    monkeypatch.setattr(telemetry, "init_observability", broken)
    fabric = CouncilFabric("local")
    _, st, log = run_request(runs_dir, LOWPASS, agents=2, build_report=False, fabric=fabric)
    assert st.status == "failed" and "43l8" in st.outcome and st.llm.calls == 0
    assert fabric.closed, "the transports are closed again"
    assert not any(e.kind in ("StepStarted", "FabricOpened", "FabricClosed") for e in log.read())


class _SlowFailingNode:
    async def connect(self):
        await asyncio.sleep(0.05)
        raise ConnectionError("connection refused")


async def test_two_slim_opens_at_once_cannot_both_pass_the_one_council_guard(monkeypatch):
    import types

    from circuit_council.fabric import session, slim

    monkeypatch.setitem(sys.modules, "slim_bindings", types.ModuleType("slim_bindings"))
    monkeypatch.setattr(slim, "node_for", lambda settings: _SlowFailingNode())
    settings = get_settings().model_copy(update={"fabric": "slim"})
    a, b = CouncilFabric("slim", settings=settings), CouncilFabric("slim", settings=settings)
    res = await asyncio.gather(a.open("runA", ["agent1", "agent2"]), b.open("runB", ["agent1", "agent2"]), return_exceptions=True)
    msgs = sorted(str(r) for r in res)
    assert all(isinstance(r, session.FabricError) for r in res)
    assert "not reachable" in msgs[0] and "another council run (runA)" in msgs[1], msgs
    assert not session._SLIM_OPEN, "a failed connect releases the slot"


def test_otlp_endpoint_is_normalised_and_a_bad_port_is_unreachable_not_a_crash():
    from circuit_council.fabric import telemetry

    assert telemetry.normalise_endpoint("localhost:4318") == "http://localhost:4318"
    assert telemetry.normalise_endpoint("https://c:4318/") == "https://c:4318"
    assert telemetry.normalise_endpoint(None) == "http://localhost:4318"
    assert telemetry._collector_reachable("http://localhost:43l8") is False
    from circuit_council import cli

    assert cli._tcp_ok("http://localhost:43l8", 4318) is False


def test_file_traces_go_to_each_spans_own_run(tmp_path):
    pytest.importorskip("opentelemetry.sdk")
    from circuit_council.fabric import telemetry
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import SimpleSpanProcessor

    provider = TracerProvider()  # local, not the global provider: other tests keep observability off
    provider.add_span_processor(SimpleSpanProcessor(telemetry._jsonl_exporter()))
    tracer = provider.get_tracer("t")
    telemetry._PATHS.update({"runA": str(tmp_path / "A.jsonl"), "runB": str(tmp_path / "B.jsonl")})
    try:
        with tracer.start_as_current_span("council.run", attributes={"run_id": "runA"}):
            with tracer.start_as_current_span("sdk.untagged"):
                pass
        with tracer.start_as_current_span("council.step", attributes={"run_id": "runB"}):
            pass
    finally:
        telemetry.release_run("runA")
        telemetry.release_run("runB")
    a = [json.loads(x)["name"] for x in (tmp_path / "A.jsonl").read_text().splitlines()]
    b = [json.loads(x)["name"] for x in (tmp_path / "B.jsonl").read_text().splitlines()]
    assert b == ["council.step"] and "council.run" in a and "council.step" not in a


def test_the_suite_ignores_dotenv_and_stays_offline():
    s = get_settings()
    assert os.environ["CC_ENV_FILE"] == "none" and s.fabric == "local" and s.observability == "off" and s.directory_endpoint == ""


# --- cli check offline ---------------------------------------------------------------------------------------


def test_cli_check_works_offline_without_the_optional_packages(monkeypatch, capsys):
    import importlib.util

    from circuit_council import cli

    real = importlib.util.find_spec
    optional = ("slim_bindings", "agntcy", "ioa_observe", "opentelemetry")
    monkeypatch.setattr(importlib.util, "find_spec", lambda name, *a: None if name.split(".")[0] in optional else real(name, *a))
    monkeypatch.setattr(cli, "_tcp_ok", lambda *a, **k: False)
    lines = cli.fabric_check_lines(get_settings())
    text = "\n".join(lines)
    assert "fabric: local (in-process bus)" in text and "slim-bindings not installed" in text
    assert "agntcy-dir not installed" in text and "unreachable" in text and "cryptography installed" in text
    assert cli.cmd_check(__import__("argparse").Namespace()) == 0
    assert "agntcy packages" in capsys.readouterr().out
    assert cli.fabric_line({"mode": "local"}, 3) == "fabric: in-process bus (CC_FABRIC=slim for AGNTCY SLIM)"
    line = cli.fabric_line({"mode": "slim", "channel": "circuit_council/council/R", "invited": {"agent1": "invited", "agent2": "invited"}, "directory": [{"cid": "x"}], "observability": "otlp"}, 2)
    assert line.startswith("fabric: AGNTCY SLIM group session circuit_council/council/R · 2 agents invited · Directory: 1 records")


# --- live: the real AGNTCY services (CC_AGNTCY_LIVE=1) ---------------------------------------------------------


@pytest.mark.live
@live
async def test_live_slim_round_trip(tmp_path):
    settings = get_settings().model_copy(update={"fabric": "slim"})
    fab = CouncilFabric("slim", settings=settings, log_path=tmp_path / "fabric.jsonl")
    info = await fab.open(f"live-{os.getpid()}", ["agent1", "agent2"])
    try:
        assert info["mode"] == "slim" and info["invited"] == {"agent1": "invited", "agent2": "invited"}
        await fab.publish("agent1", "proposal", {"proposal_id": "p1", "inf": float("inf")}, phase="design", round=1)
        await fab.publish(MODERATOR, "control", {"event": "round_open"}, phase="design", round=1)
        got = await fab.inbox("agent2", "proposal", phase="design", round=1, expected_senders=["agent1"], timeout_s=10)
        assert [e.payload["proposal_id"] for e in got] == ["p1"] and got[0].transport == "slim"
        ctl = await fab.inbox("agent2", "control", phase="design", round=1, expected_senders=[MODERATOR], timeout_s=10)
        assert ctl and fab.stats()["signature_failures"] == 0
    finally:
        await fab.close()


@pytest.mark.live
@live
def test_live_directory_register_and_discover(tmp_path):
    from circuit_council.fabric.directory import discover_agents, register_agents

    settings = get_settings().model_copy(update={"directory_endpoint": "localhost:8888", "runs_dir": tmp_path})
    ids = DevIdentityProvider(["agent1", "agent2"])
    recs = register_agents(settings, ["agent1", "agent2"], {"agent1": "test:canned", "agent2": "test:canned"}, ids)
    assert [r["agent"] for r in recs] == ["agent1", "agent2"] and all(r["cid"].startswith("baea") for r in recs)
    again = register_agents(settings, ["agent1", "agent2"], {"agent1": "test:canned", "agent2": "test:canned"}, ids)
    assert [r["cid"] for r in again] == [r["cid"] for r in recs] and {r["status"] for r in again} == {"cached"}
    found = discover_agents(settings, model="test:canned")
    assert {"circuit_council/agents/agent1", "circuit_council/agents/agent2"} <= {r["name"] for r in found}


@pytest.mark.live
@live
def test_live_otlp_mode(tmp_path):
    # Observe.init is process-global: run it in a fresh interpreter so other tests keep observability off
    code = (
        "from circuit_council.fabric import telemetry as t\n"
        f"mode = t.init_observability('otlp', otlp_endpoint='http://localhost:4318', trace_path=__import__('pathlib').Path({str(tmp_path / 'traces.jsonl')!r}))\n"
        "with t.span('council.run', run_id='live-otlp'):\n"
        "    tp = t.inject_trace()\n"
        "t.flush()\n"
        "print(mode, 'traceparent' in tp)\n"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120, env={**os.environ, "PYTHONPATH": "backend"})
    assert out.stdout.strip().splitlines()[-1] == "otlp True", out.stderr[-2000:]


def test_fabric_jsonl_lines_are_plain_json(tmp_path):
    log = MessageLog(tmp_path / "f.jsonl")
    log.append(DevIdentityProvider(["agent1"]).sign_envelope(_env()), direction="out", observer="agent1")
    rec = json.loads((tmp_path / "f.jsonl").read_text().splitlines()[0])
    assert set(rec) == {"log_index", "observed_at", "observer", "direction", "envelope"} and rec["envelope"]["payload"]["inf"] == "inf"
