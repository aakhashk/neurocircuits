"""``CouncilFabric``: one run's message fabric.

Opened once per run with the agent ids. It builds the development identities, one transport per agent plus the
moderator on the in-process bus, and the wire record ``runs/<id>/fabric.jsonl``.

The engine drives it on the agents' behalf (the models never touch the network): ``publish`` signs an envelope
with the sender's key, sends it on *that sender's* transport and records it;
``inbox`` returns what one agent actually received of a given type, phase and round, keeping only envelopes whose
signature verifies and whose sender name is consistent. Everything else an agent receives stays in its backlog
for later calls, so reading one type never loses another.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import time
from collections import Counter
from collections.abc import Callable
from pathlib import Path
from typing import Any, Literal

from circuit_council.config import Settings, get_settings
from circuit_council.fabric.envelope import (
    MODERATOR,
    Envelope,
    MessageType,
    plain,
    sender_name_for,
)
from circuit_council.fabric.identity import DEV_SEED, DevIdentityProvider
from circuit_council.fabric.transport import LocalBus, LocalTransport, MessageLog, Transport

log = logging.getLogger(__name__)

FabricMode = Literal["local"]
TransportFactory = Callable[[LocalBus, str], Transport]
#: in-process delivery is synchronous: anything not in the queue when an inbox is read will not come
LOCAL_INBOX_TIMEOUT_S = 0.25
CLOSE_TIMEOUT_S = 20.0
LOCAL_LABEL = "in-process bus"


class FabricError(RuntimeError):
    """The local message bus could not be opened."""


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
        if mode != "local":
            raise ValueError(f"unknown fabric mode {mode!r} (only local is supported)")
        self.mode: FabricMode = mode
        self.settings = settings or get_settings()
        self.log_path = log_path
        self.transport_factory: TransportFactory = transport_factory or LocalTransport
        self.seed = seed
        if inbox_timeout_s is None:
            inbox_timeout_s = min(LOCAL_INBOX_TIMEOUT_S, self.settings.fabric_inbox_timeout_s)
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
        return LOCAL_LABEL

    # -- open --------------------------------------------------------------------------------------------------

    async def open(self, run_id: str, agent_ids: list[str], log_path: Path | None = None) -> dict[str, Any]:
        """Start every local transport. Raises :class:`FabricError`."""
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
        bus = LocalBus()
        try:
            for pid in (MODERATOR, *self.agent_ids):
                t = self.transport_factory(bus, pid)
                self.transports[pid] = t
                await t.start()
        except BaseException as exc:
            await self._close_transports()
            if not isinstance(exc, Exception):
                raise
            raise FabricError(f"could not open the in-process bus: {exc}") from exc
        self.roster = {a: "joined" for a in self.agent_ids}
        self.opened = True
        return {
            "mode": self.mode, "transport_label": self.label, "channel": self.channel, "roster": list(self.agent_ids),
            "invited": dict(self.roster), "participants": [list(p) for p in self.participants],
            "identity_mode": self.identity.mode, "public_keys": self.identity.public_keys(),
        }  # fmt: skip

    # -- publish / receive ---------------------------------------------------------------------------------------

    async def publish(self, sender: str, type: MessageType, payload: dict[str, Any], *, phase: str = "", round: int = 0, causation_id: str | None = None) -> Envelope:  # noqa: A002
        if not self.opened or self.closed:
            raise RuntimeError("the fabric is not open")
        t = self.transports[sender]
        self._seq[sender] += 1
        env = Envelope(
            run_id=self.run_id, causation_id=causation_id, sender=sender, sender_name=sender_name_for(sender),
            phase=phase, round=round, seq=self._seq[sender], type=type, payload=plain(payload),
            transport=t.mode,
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
            self.duplicates += 1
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
        """Take in everything already sent (stats then count every delivery)."""
        if settle_s > 0:
            await asyncio.sleep(settle_s)
        for pid in list(self.transports):
            with contextlib.suppress(Exception):
                await self._drain(pid)

    async def _close_transports(self) -> None:
        order = [self.transports[MODERATOR]] if MODERATOR in self.transports else []
        order += [t for pid, t in self.transports.items() if pid != MODERATOR]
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
        await self._close_transports()
