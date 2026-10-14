"""Signed local messages, delivery isolation, engine integration and historical log compatibility."""

from __future__ import annotations

import asyncio
import collections
import json
from pathlib import Path

import pytest
from circuit_council.agents.roster import agent_ids
from circuit_council.config import Settings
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
    eng, st, log = run_request(runs_dir, LOWPASS, backend=TestBackend(model_name="test:flawed"), agents=3, max_rounds=1, max_fix_rounds=2, pdf=False, build_report=True)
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
    assert "in-process bus" in html and f"{stats['messages']} messages" in html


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


class FailStart(LocalTransport):
    async def start(self):
        await super().start()
        if self.agent_id == "agent1":
            raise RuntimeError("cannot start inbox")


def test_bus_setup_failure_closes_transports_before_any_model_call(runs_dir):
    fabric = CouncilFabric(transport_factory=FailStart)
    _, st, log = run_request(runs_dir, LOWPASS, agents=2, build_report=False, fabric=fabric)
    assert st.status == "failed" and "cannot start inbox" in st.outcome and st.llm.calls == 0
    assert not any(e.kind in ("StepStarted", "BriefDrafted", "FabricOpened") for e in log.read())
    assert all(not t.bus.queues for t in fabric.transports.values())


def test_a_failure_after_the_bus_opens_closes_it_and_ends_the_run(runs_dir, monkeypatch):
    from circuit_council.runs import EventLog

    original = EventLog.emit

    def broken(self, kind, payload=None):
        if kind == "FabricOpened":
            raise ValueError("could not announce bus")
        return original(self, kind, payload)

    monkeypatch.setattr(EventLog, "emit", broken)
    fabric = CouncilFabric()
    _, st, log = run_request(runs_dir, LOWPASS, agents=2, build_report=False, fabric=fabric)
    assert st.status == "failed" and "could not announce bus" in st.outcome and st.llm.calls == 0
    assert fabric.closed
    assert not any(e.kind in ("StepStarted", "FabricOpened", "FabricClosed") for e in log.read())


async def test_concurrent_local_runs_have_separate_inboxes():
    a, b = CouncilFabric(), CouncilFabric()
    await asyncio.gather(a.open("runA", ["agent1", "agent2"]), b.open("runB", ["agent1", "agent2"]))
    try:
        await asyncio.gather(a.publish("agent1", "proposal", {"id": "A"}), b.publish("agent1", "proposal", {"id": "B"}))
        got_a, got_b = await asyncio.gather(*[
            f.inbox("agent2", "proposal", phase="", round=0, expected_senders=["agent1"])
            for f in (a, b)
        ])
        assert [e.payload["id"] for e in got_a] == ["A"]
        assert [e.payload["id"] for e in got_b] == ["B"]
    finally:
        await asyncio.gather(a.close(), b.close())


def test_removed_settings_cannot_enable_external_services(tmp_path, monkeypatch):
    env = tmp_path / ".env"
    env.write_text("CC_FABRIC=slim\nCC_DIRECTORY_ENDPOINT=localhost:8888\nCC_OBSERVABILITY=otlp\nCC_SLIM_SHARED_SECRET=short\n")
    monkeypatch.setenv("CC_FABRIC", "slim")
    settings = Settings(_env_file=env)
    assert CouncilFabric(settings=settings).mode == "local"
    assert not {"fabric", "directory_endpoint", "observability", "slim_shared_secret", "slim_endpoint", "otlp_endpoint"} & Settings.model_fields.keys()
    with pytest.raises(ValueError, match="only local is supported"):
        CouncilFabric("slim")


def test_historical_wire_record_and_run_metadata_still_load(tmp_path):
    from circuit_council.domain.events import Event
    from circuit_council.report.builder import render_report
    from circuit_council.report.paper import build_paper

    ids = DevIdentityProvider(["agent1"])
    old = ids.sign_envelope(_env(transport="slim", trace={"traceparent": "old-trace"}))
    loaded = Envelope.from_bytes(old.to_bytes())
    assert ids.verify_envelope(loaded) and loaded.trace == old.trace
    st = fold("r1", [Event(run_id="r1", seq=1, ts="2026-10-11T00:00:00Z", kind="FabricOpened", payload={
        "mode": "slim", "transport_label": "historical group session", "channel": "old-channel",
        "directory": [{"agent": "agent1", "cid": "old-cid"}], "observability": "otlp",
    })])
    assert st.fabric.mode == "slim" and st.fabric.directory[0]["cid"] == "old-cid"
    assert st.fabric.transport_label == "historical group session"
    assert "historical group session" in render_report(st)
    paper = build_paper(st, tmp_path / "paper", pdf=False)
    for kind in ("html", "tex"):
        assert "historical group session" in Path(paper[kind]).read_text(encoding="utf-8")


def test_cli_check_does_not_import_or_probe_removed_services(monkeypatch, capsys):
    import builtins
    import socket

    from circuit_council import cli

    original = builtins.__import__

    def guarded(name, *args, **kwargs):
        assert name.split(".")[0] not in {"slim_bindings", "agntcy", "ioa_observe", "opentelemetry"}
        return original(name, *args, **kwargs)

    def no_network(*args, **kwargs):
        pytest.fail("CLI diagnostics must not probe network services")

    monkeypatch.setattr(builtins, "__import__", guarded)
    monkeypatch.setattr(socket, "create_connection", no_network)
    assert cli.cmd_check(__import__("argparse").Namespace()) == 0
    out = capsys.readouterr().out
    assert "in-process bus" in out and "cryptography installed" in out
    assert all(name not in out for name in ("AGNTCY", "SLIM", "Directory", "OTLP"))
    assert cli.fabric_line({"mode": "local"}, 3) == "fabric: in-process bus"


def test_fabric_jsonl_lines_are_plain_json(tmp_path):
    log = MessageLog(tmp_path / "f.jsonl")
    log.append(DevIdentityProvider(["agent1"]).sign_envelope(_env()), direction="out", observer="agent1")
    rec = json.loads((tmp_path / "f.jsonl").read_text().splitlines()[0])
    assert set(rec) == {"log_index", "observed_at", "observer", "direction", "envelope"} and rec["envelope"]["payload"]["inf"] == "inf"
