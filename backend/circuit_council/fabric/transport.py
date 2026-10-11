"""Transport abstraction: the same council runs over AGNTCY SLIM or an in-process bus.

``LocalTransport`` (``mode="local"``) is the offline default used by tests and ``make check``. It is reported as
"in-process bus" everywhere and never presented as AGNTCY messaging; only ``fabric.slim`` is.
"""

from __future__ import annotations

import asyncio
import json
import threading
from collections.abc import Iterable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal, Protocol

from circuit_council.fabric.envelope import Envelope

TransportMode = Literal["slim", "local"]


class TransportError(RuntimeError):
    pass


class Transport(Protocol):
    agent_id: str
    mode: TransportMode

    async def start(self) -> None: ...

    async def publish(self, env: Envelope) -> None: ...

    async def receive(self, timeout_s: float) -> Envelope | None: ...

    async def close(self) -> None: ...


class MessageLog:
    """Append-only JSONL record of the wire (``runs/<id>/fabric.jsonl``): every envelope published (``out``,
    observed by its sender) and every envelope an agent accepted (``in``, observed by the receiver)."""

    def __init__(self, path: Path | None = None) -> None:
        self.path = path
        self.entries: list[dict[str, Any]] = []
        self._lock = threading.Lock()
        if path:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("")

    def append(self, env: Envelope, *, direction: str, observer: str) -> int:
        with self._lock:
            idx = len(self.entries)
            rec = {
                "log_index": idx,
                "observed_at": datetime.now(UTC).isoformat(),
                "observer": observer,
                "direction": direction,
                "envelope": env.model_dump(mode="json"),
            }
            self.entries.append(rec)
            if self.path:
                with self.path.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(rec, allow_nan=False) + "\n")
        return idx

    @classmethod
    def load(cls, path: Path) -> MessageLog:
        log = cls(None)
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                log.entries.append(json.loads(line))
        log.path = path
        return log

    def envelopes(self, direction: str | None = "out") -> list[Envelope]:
        return [Envelope.model_validate(e["envelope"]) for e in self.entries if direction is None or e["direction"] == direction]


class LocalBus:
    """In-process broadcast bus with one queue per participant. Like a SLIM group session, a publish reaches
    every other participant and not the sender."""

    def __init__(self) -> None:
        self.queues: dict[str, asyncio.Queue[Envelope]] = {}

    def join(self, participant: str) -> asyncio.Queue[Envelope]:
        q: asyncio.Queue[Envelope] = asyncio.Queue()
        self.queues[participant] = q
        return q

    def leave(self, participant: str) -> None:
        self.queues.pop(participant, None)

    def participants(self) -> Iterable[str]:
        return list(self.queues)

    async def broadcast(self, env: Envelope, sender: str) -> None:
        for name, q in list(self.queues.items()):
            if name != sender:
                q.put_nowait(env)


class LocalTransport:
    mode: TransportMode = "local"

    def __init__(self, bus: LocalBus, agent_id: str) -> None:
        self.bus = bus
        self.agent_id = agent_id
        self._queue: asyncio.Queue[Envelope] | None = None
        self.stats = {"sent": 0, "received": 0, "dropped": 0, "retries": 0}

    async def start(self) -> None:
        self._queue = self.bus.join(self.agent_id)

    async def publish(self, env: Envelope) -> None:
        if env.transport != "local":
            raise TransportError("an envelope for the in-process bus must say transport='local' before it is signed")
        await self.bus.broadcast(env, self.agent_id)
        self.stats["sent"] += 1

    async def receive(self, timeout_s: float) -> Envelope | None:
        if self._queue is None:
            raise TransportError("transport not started")
        try:
            if timeout_s <= 0:
                env = self._queue.get_nowait()
            else:
                env = await asyncio.wait_for(self._queue.get(), timeout_s)
        except (TimeoutError, asyncio.QueueEmpty):
            return None
        self.stats["received"] += 1
        return env

    async def close(self) -> None:
        self.bus.leave(self.agent_id)
