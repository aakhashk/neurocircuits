"""``CouncilFabric``: one run's message fabric.

Opened once per run with the agent ids. It builds the development identities, one transport per agent plus the
moderator (in-process bus, or AGNTCY SLIM where the moderator opens the group session and invites every agent),
and the wire record ``runs/<id>/fabric.jsonl``.

The engine drives it on the agents' behalf (the models never touch the network): ``publish`` signs an envelope
with the sender's key, injects the trace context, sends it on *that sender's* transport and records it;
``inbox`` returns what one agent actually received of a given type, phase and round, keeping only envelopes whose
signature verifies and whose sender name is consistent. Everything else an agent receives stays in its backlog
for later calls, so reading one type never loses another.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import threading
import time
from collections import Counter
from collections.abc import Callable
from pathlib import Path
from typing import Any, Literal

from circuit_council.config import Settings, get_settings
from circuit_council.fabric import telemetry
from circuit_council.fabric.envelope import (
    MODERATOR,
    Envelope,
    MessageType,
    channel_for,
    plain,
    sender_name_for,
)
from circuit_council.fabric.identity import DEV_SEED, DevIdentityProvider
from circuit_council.fabric.transport import LocalBus, LocalTransport, MessageLog, Transport

log = logging.getLogger(__name__)

FabricMode = Literal["local", "slim"]
TransportFactory = Callable[[LocalBus, str], Transport]
#: in-process delivery is synchronous: anything not in the queue when an inbox is read will not come
LOCAL_INBOX_TIMEOUT_S = 0.25
CLOSE_TIMEOUT_S = 20.0
LOCAL_LABEL = "in-process bus"
SLIM_LABEL = "AGNTCY SLIM group session"

#: SLIM App names are global per node (circuit_council/agents/agent1 is the same in every run), so one process
#: holds at most one open SLIM council at a time
_SLIM_OPEN: set[str] = set()


class FabricError(RuntimeError):
    """The fabric could not be opened (for SLIM: the node is unreachable or refused the session)."""


def transport_label(mode: str, channel: str | None = None) -> str:
    if mode == "slim":
        return f"{SLIM_LABEL} {channel}" if channel else SLIM_LABEL
    return LOCAL_LABEL


class CouncilFabric:
    def __init__(
        self,
        mode: FabricMode = "local",
        *,
        settings: Settings | None = None,
        log_path: Path | None = None,
        transport_factory: TransportFactory | None = None,
        seed: str = DEV_SEED,
        inbox_timeout_s: float | None = None,
    ) -> None:
        if mode not in ("local", "slim"):
            raise ValueError(f"unknown fabric mode {mode!r} (local or slim)")
        self.mode: FabricMode = mode
        self.settings = settings or get_settings()
        self.log_path = log_path
        self.transport_factory: TransportFactory = transport_factory or LocalTransport
        self.seed = seed
        if inbox_timeout_s is None:
            inbox_timeout_s = self.settings.fabric_inbox_timeout_s if mode == "slim" else min(LOCAL_INBOX_TIMEOUT_S, self.settings.fabric_inbox_timeout_s)
        self.inbox_timeout_s = inbox_timeout_s
        self.identity = DevIdentityProvider(seed=seed)
        self.transports: dict[str, Transport] = {}
        self.agent_ids: list[str] = []
        self.run_id = ""
        self.channel: str | None = None
        self.roster: dict[str, str] = {}
        self.participants: list[tuple[str, str]] = []
        self.log = MessageLog(None)
        self.opened = False
        self.closed = False
        self._seq: Counter[str] = Counter()
        self._backlog: dict[str, list[Envelope]] = {}
        self._seen: dict[str, set[str]] = {}
        self._latency_ms: list[float] = []
        self._by_type: Counter[str] = Counter()
        self._recipients = 0
        self.delivered = 0
        self.duplicates = 0
        self.signature_failures = 0
        self.rejected = 0
        #: expected (sender, receiver) deliveries an inbox call did not get in time: lost or late
        self.missed = 0

    # -- labels ------------------------------------------------------------------------------------------------

    @property
    def label(self) -> str:
        return transport_label(self.mode, self.channel)

    # -- open --------------------------------------------------------------------------------------------------

    async def open(self, run_id: str, agent_ids: list[str], log_path: Path | None = None) -> dict[str, Any]:
        """Start every transport (and, for SLIM, open and fill the group). Raises :class:`FabricError`."""
        if self.opened:
            raise FabricError("the fabric is already open")
        self.run_id = run_id
        self.agent_ids = list(agent_ids)
        self.log_path = log_path or self.log_path
        self.log = MessageLog(self.log_path)
        for pid in (MODERATOR, *self.agent_ids):
            self.identity.add(pid)
            self._backlog[pid] = []
            self._seen[pid] = set()
        if self.mode == "slim":
            await self._open_slim()
        else:
            bus = LocalBus()
            for pid in (MODERATOR, *self.agent_ids):
                t = self.transport_factory(bus, pid)
                await t.start()
                self.transports[pid] = t
            self.roster = {a: "joined" for a in self.agent_ids}
        self.opened = True
        return {
            "mode": self.mode, "transport_label": self.label, "channel": self.channel, "roster": list(self.agent_ids),
            "invited": dict(self.roster), "participants": [list(p) for p in self.participants],
            "identity_mode": self.identity.mode, "public_keys": self.identity.public_keys(),
        }  # fmt: skip

    async def _open_slim(self) -> None:
        try:
            from circuit_council.fabric import slim
        except ImportError as exc:  # pragma: no cover - slim.py itself imports nothing optional
            raise FabricError(str(exc)) from exc
        try:
            import slim_bindings  # noqa: F401
        except ImportError as exc:
            raise FabricError("CC_FABRIC=slim needs slim-bindings (make install-agntcy)") from exc
        if _SLIM_OPEN:
            raise FabricError(f"another council run ({next(iter(_SLIM_OPEN))}) holds the SLIM fabric in this process; wait for it to finish")
        # reserve the slot before the first await, so two runs starting together cannot both pass the check
        _SLIM_OPEN.add(self.run_id)
        self.channel = channel_for(self.run_id)
        node = slim.node_for(self.settings)
        try:
            await node.connect()
        except BaseException as exc:
            _SLIM_OPEN.discard(self.run_id)
            if not isinstance(exc, Exception):
                raise
            raise FabricError(f"AGNTCY SLIM at {self.settings.slim_endpoint} is not reachable ({exc}); start the containers (docker compose up -d) or unset CC_FABRIC") from exc
        agents = {aid: slim.SlimTransport(node, aid) for aid in self.agent_ids}
        moderator = slim.SlimModerator(node, self.run_id)
        self.transports = {MODERATOR: moderator, **agents}
        waits: list[asyncio.Task[None]] = []
        try:
            for t in (*agents.values(), moderator):
                await t.start()
            waits = [asyncio.create_task(t.await_invitation()) for t in agents.values()]
            self.roster = await moderator.open_group(list(agents))
            await asyncio.wait_for(asyncio.gather(*waits), slim.INVITE_TIMEOUT_S + 10)
            with contextlib.suppress(Exception):
                self.participants = await moderator.participants()
        except BaseException as exc:
            for w in waits:
                w.cancel()
            await self._close_transports()
            _SLIM_OPEN.discard(self.run_id)
            if not isinstance(exc, Exception):
                raise
            raise FabricError(f"could not open the SLIM group session {self.channel}: {type(exc).__name__}: {exc}") from exc

    async def register_directory(self, models: dict[str, str]) -> list[dict[str, str]]:
        """Publish the agents' OASF records to the AGNTCY Directory (``CC_DIRECTORY_ENDPOINT``)."""
        from circuit_council.fabric.directory import register_agents

        # a cancelled or timed-out wait cannot stop the worker thread, so tell it to give up (it also has per-call
        # gRPC deadlines) and not to write the cache after the run moved on
        cancel = threading.Event()
        try:
            return await asyncio.wait_for(asyncio.to_thread(register_agents, self.settings, self.agent_ids, models, self.identity, cancel=cancel), 120.0)
        finally:
            cancel.set()

    # -- publish / receive ---------------------------------------------------------------------------------------

    async def publish(self, sender: str, type: MessageType, payload: dict[str, Any], *, phase: str = "", round: int = 0, causation_id: str | None = None) -> Envelope:  # noqa: A002
        if not self.opened or self.closed:
            raise RuntimeError("the fabric is not open")
        t = self.transports[sender]
        self._seq[sender] += 1
        env = Envelope(
            run_id=self.run_id, causation_id=causation_id, sender=sender, sender_name=sender_name_for(sender),
            phase=phase, round=round, seq=self._seq[sender], type=type, payload=plain(payload),
            trace=telemetry.inject_trace(), transport=t.mode,
        )  # fmt: skip
        env = self.identity.sign_envelope(env)
        started = time.perf_counter()
        await t.publish(env)
        self._latency_ms.append((time.perf_counter() - started) * 1000)
        self._by_type[type] += 1
        self._recipients += len(self.transports) - 1
        self.log.append(env, direction="out", observer=sender)
        return env

    def _accept(self, agent_id: str, env: Envelope) -> None:
        if env.message_id in self._seen[agent_id]:
            self.duplicates += 1  # SLIM retransmits can repeat a message
            return
        if env.run_id != self.run_id or env.sender not in self.transports or env.sender_name != sender_name_for(env.sender):
            self.rejected += 1
            log.warning("fabric: %s rejected %s from %s (run or sender name inconsistent)", agent_id, env.message_id, env.sender)
            return
        if not self.identity.verify_envelope(env):
            self.signature_failures += 1
            log.warning("fabric: %s rejected %s from %s (signature does not verify)", agent_id, env.message_id, env.sender)
            return
        self._seen[agent_id].add(env.message_id)
        self._backlog[agent_id].append(env)
        self.delivered += 1
        self.log.append(env, direction="in", observer=agent_id)

    async def _drain(self, agent_id: str) -> None:
        t = self.transports[agent_id]
        while (env := await t.receive(0)) is not None:
            self._accept(agent_id, env)

    def _matching(self, agent_id: str, type: str, phase: str, round: int) -> dict[str, Envelope]:  # noqa: A002
        got: dict[str, Envelope] = {}
        for env in self._backlog[agent_id]:
            if env.type == type and env.phase == phase and env.round == round and env.sender not in got:
                got[env.sender] = env
        return got

    async def inbox(self, agent_id: str, type: MessageType, *, phase: str, round: int, expected_senders: list[str], timeout_s: float | None = None) -> list[Envelope]:  # noqa: A002
        """The verified envelopes of ``type`` (one per sender, in ``expected_senders`` order) that ``agent_id``
        received for this phase and round. Returns when every expected sender is in, or after ``timeout_s``
        (never hangs); the caller reports what is missing."""
        want = [s for s in expected_senders if s != agent_id]
        loop = asyncio.get_running_loop()
        deadline = loop.time() + (self.inbox_timeout_s if timeout_s is None else timeout_s)
        t = self.transports[agent_id]
        while True:
            await self._drain(agent_id)
            got = self._matching(agent_id, type, phase, round)
            remaining = deadline - loop.time()
            if all(s in got for s in want) or remaining <= 0:
                break
            env = await t.receive(remaining)
            if env is None:
                break
            self._accept(agent_id, env)
        got = self._matching(agent_id, type, phase, round)
        self.missed += sum(1 for s in want if s not in got)
        return [got[s] for s in want if s in got]

    # -- stats / close -----------------------------------------------------------------------------------------

    def stats(self) -> dict[str, Any]:
        lat = sorted(self._latency_ms)
        p95 = lat[min(len(lat) - 1, int(round(0.95 * (len(lat) - 1))))] if lat else None
        transport_drops = sum(int(getattr(t, "stats", {}).get("dropped", 0)) for t in self.transports.values())
        dropped = self.rejected + self.signature_failures + transport_drops
        return {
            "mode": self.mode, "messages": sum(self._by_type.values()), "by_type": dict(sorted(self._by_type.items())),
            "delivered": self.delivered, "expected_deliveries": self._recipients, "duplicates": self.duplicates,
            "signature_failures": self.signature_failures, "rejected": self.rejected, "dropped": dropped,
            "missed": self.missed, "missing_or_late": self.missed + dropped,
            "signatures_verified": self.delivered, "p95_publish_ms": round(p95, 3) if p95 is not None else None,
        }  # fmt: skip

    async def drain_all(self, settle_s: float = 0.0) -> None:
        """Take in everything already sent (stats then count every delivery); for SLIM wait ``settle_s`` first."""
        if settle_s > 0:
            await asyncio.sleep(settle_s)
        for pid in list(self.transports):
            with contextlib.suppress(Exception):
                await self._drain(pid)

    async def _close_transports(self) -> None:
        order = [self.transports[MODERATOR]] if MODERATOR in self.transports else []
        order += [t for pid, t in self.transports.items() if pid != MODERATOR]
        # the moderator deletes the group first (fast while members are in it), then the agents leave
        for t in order[:1]:
            with contextlib.suppress(Exception):
                await asyncio.wait_for(t.close(), CLOSE_TIMEOUT_S)

        async def one(t: Transport) -> None:
            with contextlib.suppress(Exception):
                await asyncio.wait_for(t.close(), CLOSE_TIMEOUT_S)

        await asyncio.gather(*(one(t) for t in order[1:]))

    async def close(self) -> None:
        if self.closed:
            return
        self.closed = True
        try:
            await self._close_transports()
        finally:
            _SLIM_OPEN.discard(self.run_id)
