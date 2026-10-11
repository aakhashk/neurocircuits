"""Run storage: one directory per run with an append-only ``events.jsonl`` and the artifacts."""

from __future__ import annotations

import asyncio
import logging
import os
import threading
from pathlib import Path
from typing import Any

from pydantic import BaseModel

try:  # advisory locks mark a run as live; without fcntl (Windows) every unfinished run counts as live
    import fcntl
except ImportError:  # pragma: no cover
    fcntl = None  # type: ignore[assignment]

from circuit_council.domain.events import Event
from circuit_council.domain.ids import new_id, utc_now
from circuit_council.domain.serialize import jsonable
from circuit_council.domain.state import RunState, apply_event, new_state

__all__ = ["EVENTS_FILE", "EventLog", "RunManager", "RunSummary"]

log = logging.getLogger(__name__)
EVENTS_FILE = "events.jsonl"
#: held (flock) by the process whose engine is working on the run; released when it ends or the process dies
LIVE_FILE = ".live"
SUBSCRIBER_QUEUE_SIZE = 2000


class EventLog:
    """One run's ``events.jsonl``; also the ``EventSink`` the engine writes to."""

    def __init__(self, run_dir: Path) -> None:
        self.run_dir = Path(run_dir)
        self.run_id = self.run_dir.name
        self.path = self.run_dir / EVENTS_FILE
        self._lock = threading.RLock()
        self._subscribers: dict[int, tuple[asyncio.Queue[Event], asyncio.AbstractEventLoop]] = {}
        self._events: list[Event] = []
        self._loaded_bytes = 0
        self._live: Any = None
        self._load()

    # -- liveness ----------------------------------------------------------------------------------------------

    def acquire(self) -> None:
        """Mark the run live (an advisory lock on ``.live``) until :meth:`release` or the process ends."""
        with self._lock:
            if self._live is not None or fcntl is None:
                return
            self.run_dir.mkdir(parents=True, exist_ok=True)
            fh = (self.run_dir / LIVE_FILE).open("a+")
            try:
                fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError:
                fh.close()
                return
            self._live = fh

    def release(self) -> None:
        with self._lock:
            fh, self._live = self._live, None
        if fh is not None:
            try:
                fcntl.flock(fh, fcntl.LOCK_UN)
            finally:
                fh.close()

    def _load(self) -> None:
        if not self.path.exists():
            return
        size = self.path.stat().st_size
        if size <= self._loaded_bytes:
            return
        with self.path.open("rb") as fh:
            fh.seek(self._loaded_bytes)
            chunk = fh.read()
        for line in chunk.splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                self._events.append(Event.model_validate_json(line))
            except Exception:  # noqa: BLE001 - a damaged line is skipped, the rest of the log still loads
                log.warning("run %s: skipping damaged log line", self.run_id)
        self._loaded_bytes = size

    @property
    def last_seq(self) -> int:
        with self._lock:
            self._load()
            return self._events[-1].seq if self._events else 0

    def read(self, since_seq: int = 0) -> list[Event]:
        with self._lock:
            self._load()
            return [e for e in self._events if e.seq > since_seq]

    def append(self, kind: str, payload: dict[str, Any] | None = None) -> Event:
        plain = jsonable(payload or {})
        with self._lock:
            self._load()
            event = Event(seq=(self._events[-1].seq + 1 if self._events else 1), ts=utc_now(), run_id=self.run_id, kind=kind, payload=plain)
            self.run_dir.mkdir(parents=True, exist_ok=True)
            with self.path.open("a+b") as fh:
                fh.seek(0, os.SEEK_END)
                fh.write((event.model_dump_json() + "\n").encode("utf-8"))
                fh.flush()
                self._loaded_bytes = fh.tell()
            self._events.append(event)
            self._fan_out(event)
        log.info("run %s #%d %s", self.run_id, event.seq, event.kind)
        return event

    emit = append

    def subscribe(self) -> asyncio.Queue[Event]:
        queue: asyncio.Queue[Event] = asyncio.Queue(maxsize=SUBSCRIBER_QUEUE_SIZE)
        loop = asyncio.get_running_loop()
        with self._lock:
            self._subscribers[id(queue)] = (queue, loop)
        return queue

    def unsubscribe(self, queue: asyncio.Queue[Event]) -> None:
        with self._lock:
            self._subscribers.pop(id(queue), None)

    def _deliver(self, queue: asyncio.Queue[Event], event: Event) -> None:
        try:
            queue.put_nowait(event)
        except asyncio.QueueFull:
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
    created_at: str | None
    title: str
    request: str
    status: str
    phase: str
    backend: str
    model: str
    last_seq: int
    finished_at: str | None = None


class RunManager:
    def __init__(self, runs_dir: Path) -> None:
        self.runs_dir = Path(runs_dir)
        self._logs: dict[str, EventLog] = {}
        self._states: dict[str, RunState] = {}
        self._lock = threading.Lock()

    def create_run(self, request: str, backend: str, model: str, personas: list[str], max_rounds: int, max_fix_rounds: int) -> EventLog:
        run_id = new_id()
        log_ = EventLog(self.runs_dir / run_id)
        log_.acquire()  # live from the start; the engine releases it when the run ends
        with self._lock:
            self._logs[run_id] = log_
        log_.append("RunCreated", {"run_id": run_id, "request": request, "backend": backend, "model": model, "personas": personas, "max_rounds": max_rounds, "max_fix_rounds": max_fix_rounds})
        return log_

    def get(self, run_id: str) -> EventLog:
        with self._lock:
            if run_id in self._logs:
                return self._logs[run_id]
            run_dir = self.runs_dir / run_id
            if not (run_dir / EVENTS_FILE).exists():
                raise KeyError(run_id)
            self._logs[run_id] = EventLog(run_dir)
            return self._logs[run_id]

    def exists(self, run_id: str) -> bool:
        return run_id in self._logs or (self.runs_dir / run_id / EVENTS_FILE).exists()

    def is_live(self, run_id: str) -> bool:
        """True while some process (this one or another) has an engine working on the run."""
        if fcntl is None:
            return True
        path = self.runs_dir / run_id / LIVE_FILE
        if not path.exists():
            return False
        try:
            with path.open("a+") as fh:
                try:
                    fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except OSError:
                    return True
                fcntl.flock(fh, fcntl.LOCK_UN)
        except OSError:
            return False
        return False

    def list_runs(self) -> list[RunSummary]:
        if not self.runs_dir.exists():
            return []
        out: list[RunSummary] = []
        for run_dir in sorted(self.runs_dir.iterdir(), reverse=True):
            if run_dir.name.startswith(("_", ".")) or not (run_dir / EVENTS_FILE).exists():
                continue
            st = self.state(run_dir.name)
            if not st.request:  # a run written by an older version of the app
                continue
            out.append(RunSummary(
                run_id=st.run_id, created_at=st.created_at, title=st.brief.title if st.brief else (st.request[:60] or "untitled"),
                request=st.request, status=self._shown_status(st), phase=st.phase, backend=st.backend, model=st.model, last_seq=st.last_seq,
                finished_at=st.finished_at,
            ))  # fmt: skip
        return out

    def _shown_status(self, st: RunState) -> str:
        # a run that never reached an ending and that no process is working on died (Ctrl-C, a crash, a reboot)
        return "interrupted" if not st.done and not self.is_live(st.run_id) else st.status

    def state(self, run_id: str) -> RunState:
        """The folded state; an unfinished run that no process is working on reads as ``interrupted``."""
        log_ = self.get(run_id)
        with self._lock:
            st = self._states.get(run_id)
            if st is None:
                st = new_state(run_id)
                self._states[run_id] = st
            if st.last_seq < log_.last_seq:
                for event in log_.read(since_seq=st.last_seq):
                    apply_event(st, event)
        shown = self._shown_status(st)
        return st if shown == st.status else st.model_copy(update={"status": shown})
