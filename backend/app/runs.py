"""Run storage: the append-only event log and the folded state (SPEC 21). Nothing else writes to runs/.

Single-writer by design: one process appends to a run's ``events.jsonl``. Readers in other processes
(a second ``RunManager``) still see new lines because :class:`EventLog` re-scans when the file grew.
"""

from __future__ import annotations

import asyncio
import bisect
import logging
import os
import re
import threading
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ValidationError

from app.domain.events import Event, EventKind, validate_payload
from app.domain.ids import new_id, utc_now
from app.domain.requirement import RequirementCard
from app.domain.serialize import jsonable
from app.domain.state import RunState
from app.domain.state_fold import apply_event, new_state

__all__ = ["EVENTS_FILE", "EventLog", "RunManager", "RunSummary", "jsonable"]

log = logging.getLogger(__name__)
EVENTS_FILE = "events.jsonl"
#: a subscriber that falls this far behind is dropped; the client resyncs with ``?since_seq=``
SUBSCRIBER_QUEUE_SIZE = 1000
_SEQ_RE = re.compile(rb'^\s*\{\s*"seq"\s*:\s*(\d+)')


class EventLog:
    """One run's ``events.jsonl``. Also satisfies ``app.protocol.interfaces.EventSink`` via :meth:`emit`.

    ``strict_payloads=True`` makes :meth:`append` raise on a payload that does not match the kind's model
    (protocol code and tests); the default logs a warning and writes it anyway, so a bug never loses a log line.
    """

    def __init__(self, run_dir: Path, strict_payloads: bool = False) -> None:
        self.run_dir = Path(run_dir)
        self.run_id = self.run_dir.name
        self.path = self.run_dir / EVENTS_FILE
        self.strict_payloads = strict_payloads
        # reentrant: ``append`` fans out under the lock and a full subscriber is dropped from inside that
        self._lock = threading.RLock()
        self._subscribers: dict[int, tuple[asyncio.Queue[Event], asyncio.AbstractEventLoop]] = {}
        self._size_seen = -1
        self._last_seq = 0
        # byte offset of every line that carries a seq, in file order: ``_index_seqs[i]`` starts at
        # ``_index_offsets[i]``. ``read(since_seq)`` bisects here instead of scanning from byte 0.
        self._index_seqs: list[int] = []
        self._index_offsets: list[int] = []
        self._rescan_locked()

    # -- reading --------------------------------------------------------------------------------------

    def _scan_locked(self, start: int) -> None:
        """Index every line from byte ``start`` to the end of the file (tolerantly: a truncated or
        unreadable last line still counts, so a crash mid-write never makes the next append reuse its seq)."""
        with self.path.open("rb") as fh:
            fh.seek(start)
            pos = start
            for raw in fh:
                m = _SEQ_RE.match(raw)
                if m:
                    seq = int(m.group(1))
                    self._index_seqs.append(seq)
                    self._index_offsets.append(pos)
                    self._last_seq = max(self._last_seq, seq)
                pos += len(raw)
            self._size_seen = pos

    def _rescan_locked(self) -> None:
        """Rebuild the whole index from byte 0 (first open, or the file shrank / was replaced)."""
        self._index_seqs.clear()
        self._index_offsets.clear()
        if not self.path.exists():
            self._size_seen = -1
            return
        self._scan_locked(0)

    def _refresh_locked(self) -> None:
        """Notice lines another writer appended: index only the new tail; a full rescan only if the file
        shrank (truncated or replaced)."""
        try:
            size = self.path.stat().st_size
        except FileNotFoundError:
            return
        if size == self._size_seen:
            return
        if size < self._size_seen or self._size_seen < 0:
            self._rescan_locked()
        else:
            self._scan_locked(self._size_seen)

    @property
    def last_seq(self) -> int:
        with self._lock:
            self._refresh_locked()
            return self._last_seq

    def _start_offset_locked(self, since_seq: int) -> int:
        """Byte offset of the first indexed line whose seq is greater than ``since_seq``. Seqs are appended
        in increasing order by the single writer; a stray out-of-order line is caught by the seq filter
        in :meth:`read` because the scan starts no later than the first candidate."""
        if since_seq <= 0 or not self._index_seqs:
            return 0
        i = bisect.bisect_right(self._index_seqs, since_seq)
        return self._index_offsets[i] if i < len(self._index_offsets) else self._size_seen

    def read(self, since_seq: int = 0) -> list[Event]:
        """Events with ``seq > since_seq``, read from the remembered byte offset of that position so an
        incremental fold or a ``?since_seq=`` resync costs only the new lines. Corrupt lines are skipped
        with a warning."""
        with self._lock:
            self._refresh_locked()
            if not self.path.exists():
                return []
            start = self._start_offset_locked(since_seq)
            if start >= self._size_seen:
                return []
            with self.path.open("rb") as fh:
                fh.seek(start)
                chunk = fh.read()
        events: list[Event] = []
        for raw in chunk.splitlines():
            line = raw.strip()
            if not line:
                continue
            try:
                ev = Event.model_validate_json(line)
            except Exception as exc:  # noqa: BLE001 - a bad line must not hide the rest of the log
                log.warning("%s: line at byte offset >= %d skipped: %s", self.path, start, exc)
                continue
            if ev.seq > since_seq:
                events.append(ev)
        return events

    # -- writing --------------------------------------------------------------------------------------

    def _check_payload(self, kind: EventKind, payload: dict[str, Any]) -> None:
        try:
            validate_payload(kind, payload)
        except (ValidationError, KeyError) as exc:
            message = f"{kind} payload does not match its schema: {exc}"
            if self.strict_payloads:
                raise ValueError(message) from exc
            log.warning("run %s: %s", self.run_id, message)

    def append(self, kind: EventKind, payload: dict[str, Any] | None = None) -> Event:
        plain = jsonable(payload or {})
        self._check_payload(kind, plain)
        with self._lock:
            self._refresh_locked()
            event = Event(seq=self._last_seq + 1, ts=utc_now(), run_id=self.run_id, kind=kind, payload=plain)
            self.run_dir.mkdir(parents=True, exist_ok=True)
            with self.path.open("a+b") as fh:
                fh.seek(0, os.SEEK_END)
                size = fh.tell()
                if size:
                    fh.seek(size - 1)
                    if fh.read(1) != b"\n":  # a previous write died mid-line: start a fresh line
                        fh.seek(0, os.SEEK_END)
                        fh.write(b"\n")
                        size += 1
                fh.write((event.model_dump_json() + "\n").encode("utf-8"))
                fh.flush()
                end = fh.tell()
            self._last_seq = event.seq
            self._index_seqs.append(event.seq)
            self._index_offsets.append(size)
            self._size_seen = end
            self._fan_out(event)  # inside the lock so subscribers see seqs in order
        log.info("run %s #%d %s", self.run_id, event.seq, event.kind)
        log.debug("payload %s", event.payload)
        return event

    emit = append  # EventSink protocol name

    # -- subscriptions (WebSocket fan-out) -----------------------------------------------------------

    def subscribe(self) -> asyncio.Queue[Event]:
        """Return a bounded queue that receives every event appended from now on. Call inside a running loop.
        Registration happens under the log lock, so a concurrent ``append`` either precedes the subscription
        entirely or is delivered to it: no event is half-seen."""
        queue: asyncio.Queue[Event] = asyncio.Queue(maxsize=SUBSCRIBER_QUEUE_SIZE)
        loop = asyncio.get_running_loop()
        with self._lock:
            self._subscribers[id(queue)] = (queue, loop)
        return queue

    def unsubscribe(self, queue: asyncio.Queue[Event]) -> None:
        with self._lock:
            self._subscribers.pop(id(queue), None)

    def _deliver(self, queue: asyncio.Queue[Event], event: Event) -> None:
        """Runs on the subscriber's loop: under the log lock when that loop is the appending thread
        (``_fan_out`` is called under the lock), via ``call_soon_threadsafe`` otherwise."""
        try:
            queue.put_nowait(event)
        except asyncio.QueueFull:
            log.warning("run %s: subscriber fell %d events behind; dropped", self.run_id, queue.maxsize)
            self.unsubscribe(queue)

    def _fan_out(self, event: Event) -> None:
        try:
            running = asyncio.get_running_loop()
        except RuntimeError:
            running = None
        for queue, loop in list(self._subscribers.values()):
            if running is loop:
                self._deliver(queue, event)
            elif not loop.is_closed():
                loop.call_soon_threadsafe(self._deliver, queue, event)


class RunSummary(BaseModel):
    run_id: str
    mode: str
    scenario_id: str | None
    created_at: str | None
    phase: str
    status: str = "running"
    last_seq: int


class RunManager:
    """Creates runs under ``runs_dir`` and serves their logs and folded state (thread-safe)."""

    def __init__(self, runs_dir: Path, strict_payloads: bool = False) -> None:
        self.runs_dir = Path(runs_dir)
        self.strict_payloads = strict_payloads
        self._logs: dict[str, EventLog] = {}
        self._states: dict[str, RunState] = {}
        self._lock = threading.Lock()

    def create_run(
        self,
        scenario_id: str | None = None,
        requirement: RequirementCard | None = None,
        mode: str = "replay",
    ) -> str:
        if mode not in ("live", "replay"):
            raise ValueError(f"mode must be 'live' or 'replay', not {mode!r}")
        run_id = new_id()
        log_ = EventLog(self.runs_dir / run_id, strict_payloads=self.strict_payloads)
        with self._lock:
            self._logs[run_id] = log_
        log_.append(
            "RunCreated",
            {
                "run_id": run_id,
                "mode": mode,
                "scenario_id": scenario_id,
                "requirement": requirement.model_dump(mode="json") if requirement else None,
            },
        )
        return run_id

    def get(self, run_id: str) -> EventLog:
        with self._lock:
            if run_id in self._logs:
                return self._logs[run_id]
            run_dir = self.runs_dir / run_id
            if not (run_dir / EVENTS_FILE).exists():
                raise KeyError(run_id)
            self._logs[run_id] = EventLog(run_dir, strict_payloads=self.strict_payloads)
            return self._logs[run_id]

    def list_runs(self) -> list[RunSummary]:
        if not self.runs_dir.exists():
            return []
        out: list[RunSummary] = []
        for run_dir in sorted(self.runs_dir.iterdir()):
            if run_dir.name.startswith(("_", ".")) or not (run_dir / EVENTS_FILE).exists():
                continue
            st = self.state(run_dir.name)
            out.append(
                RunSummary(
                    run_id=st.run_id,
                    mode=st.mode,
                    scenario_id=st.scenario_id,
                    created_at=st.created_at,
                    phase=st.phase,
                    status=st.status,
                    last_seq=st.last_seq,
                )
            )
        return out

    def state(self, run_id: str) -> RunState:
        """Folded state, memoized by the last applied seq; only new events are folded (read from the log's
        remembered byte offset), under a lock, so concurrent callers (threadpool routes, the WebSocket
        handler) never double-apply an event."""
        log_ = self.get(run_id)
        with self._lock:
            st = self._states.get(run_id)
            if st is None:
                st = new_state(run_id)
                self._states[run_id] = st
            if st.last_seq < log_.last_seq:
                for event in log_.read(since_seq=st.last_seq):
                    apply_event(st, event)
            return st
