"""Run one deck through ngspice (``ngspice -b -r out.raw -o out.log deck.cir``), with a disk cache keyed by the
SHA-256 of the deck, the analysis line and the ngspice version. Results are NumPy arrays keyed by trace name
(``v(out)`` -> ``out``, ``i(vin)`` stays ``i(vin)``). Failures raise :class:`SimError` with a log excerpt.
"""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import json
import logging
import os
import subprocess
import tempfile
import threading
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from functools import cache
from pathlib import Path
from typing import Any

import numpy as np

from circuit_council.config import get_settings
from circuit_council.domain.errors import SimError
from circuit_council.sim.deck import check_deck

log = logging.getLogger(__name__)

SimListener = Callable[[dict[str, Any]], None]
LOG_EXCERPT_CHARS = 700
SPICEINIT = "* circuit-council: native ngspice syntax\n"
MAX_CONCURRENT_SIMS = max(1, min(4, (os.cpu_count() or 2) // 2))


@dataclass
class SimOutput:
    kind: str
    axis_name: str
    axis: np.ndarray = field(repr=False)
    traces: dict[str, np.ndarray] = field(repr=False)
    sim_id: str = ""
    cached: bool = False
    latency_ms: int = 0

    def trace(self, name: str) -> np.ndarray | None:
        key = name.lower()
        if key.startswith("v(") and key.endswith(")"):
            key = key[2:-1]
        return self.traces.get(key)

    @property
    def top_level_nodes(self) -> list[str]:
        return [k for k in self.traces if not k.startswith("i(") and "." not in k]

    @property
    def source_currents(self) -> list[str]:
        return [k for k in self.traces if k.startswith("i(") and "." not in k]


# --- listener, counters, cache -------------------------------------------------------------------------------

_listener: SimListener | None = None
_counter_lock = threading.Lock()
COUNTER = {"ngspice": 0, "cached": 0, "failed": 0}


def set_sim_listener(fn: SimListener | None) -> None:
    global _listener
    _listener = fn


@contextlib.contextmanager
def sim_listener(fn: SimListener) -> Iterator[None]:
    prev = _listener
    set_sim_listener(fn)
    try:
        yield
    finally:
        set_sim_listener(prev)


def _notify(payload: dict[str, Any]) -> None:
    if _listener is not None:
        try:
            _listener(payload)
        except Exception:  # noqa: BLE001
            log.exception("sim listener failed")


_cache_dir: Path | None = None


def cache_dir() -> Path:
    return _cache_dir or (get_settings().runs_dir / "_simcache")


def set_cache_dir(path: Path | None) -> None:
    global _cache_dir
    _cache_dir = Path(path) if path else None


def clear_cache() -> int:
    d = cache_dir()
    n = 0
    if d.exists():
        for f in d.glob("*.npz"):
            f.unlink(missing_ok=True)
            n += 1
        for f in d.glob("*.json"):
            f.unlink(missing_ok=True)
    return n


@cache
def ngspice_version() -> str:
    exe = get_settings().ngspice()
    if not exe:
        return "missing"
    try:
        out = subprocess.run([exe, "-v"], capture_output=True, text=True, timeout=10)
        first = next((ln for ln in out.stdout.splitlines() if "ngspice" in ln.lower()), "")
        return first.strip() or "unknown"
    except (OSError, subprocess.TimeoutExpired):
        return "unknown"


def sim_id_for(deck: str, analysis: str) -> str:
    h = hashlib.sha256()
    h.update(deck.encode("utf-8"))
    h.update(b"\n")
    h.update(analysis.encode("utf-8"))
    h.update(ngspice_version().encode("utf-8"))
    return h.hexdigest()[:32]


def _cache_get(sim_id: str) -> tuple[dict[str, np.ndarray], dict[str, Any]] | None:
    npz, meta = cache_dir() / f"{sim_id}.npz", cache_dir() / f"{sim_id}.json"
    if not npz.exists() or not meta.exists():
        return None
    try:
        with np.load(npz) as z:
            arrays = {k: z[k] for k in z.files}
        info = json.loads(meta.read_text(encoding="utf-8"))
        os.utime(npz, None)
        return arrays, info
    except Exception:  # noqa: BLE001 - a damaged entry is a miss
        return None


def _cache_put(sim_id: str, arrays: dict[str, np.ndarray], meta: dict[str, Any]) -> None:
    d = cache_dir()
    d.mkdir(parents=True, exist_ok=True)
    tmp = d / f"{sim_id}.{os.getpid()}.{threading.get_ident()}.tmp.npz"  # two threads may write the same entry at once
    try:
        np.savez(tmp, **arrays)
        os.replace(tmp, d / f"{sim_id}.npz")
        (d / f"{sim_id}.json").write_text(json.dumps(meta), encoding="utf-8")
    except OSError:
        log.warning("could not write sim cache entry %s", sim_id)
        tmp.unlink(missing_ok=True)


# --- ngspice ------------------------------------------------------------------------------------------------


def _excerpt(text: str) -> str:
    lines = [ln for ln in text.splitlines() if ln.strip()]
    keep = [ln for ln in lines if any(w in ln.lower() for w in ("error", "warning", "fatal", "singular", "timestep", "unknown", "could not"))]
    chosen = keep or lines[-8:]
    out = "\n".join(chosen[-10:])
    return out[-LOG_EXCERPT_CHARS:] if len(out) > LOG_EXCERPT_CHARS else out


def _ngspice(deck_text: str, kind: str) -> tuple[dict[str, np.ndarray], str]:
    settings = get_settings()
    exe = settings.ngspice()
    if exe is None:
        raise SimError("ngspice executable not found (install ngspice or set CC_NGSPICE_PATH)")
    check_deck(deck_text)  # last line of defence: whatever built this deck, it may only simulate
    with tempfile.TemporaryDirectory(prefix="cc-sim-") as tmp:
        d = Path(tmp)
        deck_path, raw_path, log_path = d / "deck.cir", d / "out.raw", d / "out.log"
        deck_path.write_text(deck_text, encoding="utf-8")
        (d / ".spiceinit").write_text(SPICEINIT, encoding="utf-8")
        try:
            proc = subprocess.run(
                [exe, "-b", "-r", str(raw_path), "-o", str(log_path), str(deck_path)],
                capture_output=True, text=True, timeout=settings.sim_timeout_s, cwd=tmp,
            )  # fmt: skip
        except subprocess.TimeoutExpired:
            raise SimError(f"ngspice timed out after {settings.sim_timeout_s:g} s ({kind}); the circuit may not converge") from None
        except OSError as exc:
            raise SimError(f"could not start ngspice: {exc}") from None
        log_text = log_path.read_text(encoding="utf-8", errors="replace") if log_path.exists() else ""
        if proc.returncode != 0 or not raw_path.exists() or raw_path.stat().st_size == 0:
            detail = _excerpt(log_text) or _excerpt(proc.stderr) or f"ngspice exit code {proc.returncode}"
            raise SimError(f"ngspice {kind} failed: {detail}")
        try:
            from spicelib import RawRead

            # Older ngspice releases omit the header marker spicelib uses for
            # auto-detection. We launched ngspice, so its dialect is known.
            raw = RawRead(str(raw_path), traces_to_read="*", dialect="ngspice", verbose=False)
            names = list(raw.get_trace_names())
            arrays = {name: np.asarray(raw.get_trace(name).get_wave()) for name in names}
        except Exception as exc:  # noqa: BLE001
            raise SimError(f"could not read ngspice output ({kind}): {exc}") from None
    if not arrays:
        raise SimError(f"ngspice {kind} produced no traces")
    axis = names[0] if names[0] in ("frequency", "time") else ""
    return arrays, axis


def _key(trace: str) -> str:
    t = trace.lower()
    return t[2:-1] if t.startswith("v(") and t.endswith(")") else t


_slots = threading.BoundedSemaphore(MAX_CONCURRENT_SIMS)


def run(deck: str, analysis_line: str, kind: str) -> SimOutput:
    """Cache-aware run. ``deck`` is the full text minus the analysis line (which is inserted before ``.end``)."""
    sim_id = sim_id_for(deck, analysis_line)
    t0 = time.perf_counter()
    hit = _cache_get(sim_id)
    if hit is not None:
        arrays, meta = hit
        latency = int((time.perf_counter() - t0) * 1000)
        with _counter_lock:
            COUNTER["cached"] += 1
        _notify({"sim_id": sim_id, "analysis": kind, "cached": True, "latency_ms": latency, "ok": True})
        return _output(kind, meta.get("axis", ""), arrays, sim_id, True, latency)
    body = deck.rstrip()
    if body.lower().endswith(".end"):
        body = body[:-4].rstrip()
    full = f"{body}\n{analysis_line}\n.end\n"
    try:
        with _slots:
            raw_arrays, axis_name = _ngspice(full, kind)
    except SimError as exc:
        with _counter_lock:
            COUNTER["failed"] += 1
        _notify({"sim_id": sim_id, "analysis": kind, "cached": False, "latency_ms": int((time.perf_counter() - t0) * 1000), "ok": False, "error": str(exc)})
        raise
    arrays = {_key(k): v for k, v in raw_arrays.items()}
    axis = _key(axis_name) if axis_name else ""
    latency = int((time.perf_counter() - t0) * 1000)
    _cache_put(sim_id, arrays, {"axis": axis, "kind": kind, "analysis": analysis_line, "ngspice_ms": latency})
    with _counter_lock:
        COUNTER["ngspice"] += 1
    _notify({"sim_id": sim_id, "analysis": kind, "cached": False, "latency_ms": latency, "ok": True})
    return _output(kind, axis, arrays, sim_id, False, latency)


def _output(kind: str, axis: str, arrays: dict[str, np.ndarray], sim_id: str, cached: bool, latency: int) -> SimOutput:
    traces = dict(arrays)
    if axis and axis in traces:
        ax = np.real(traces.pop(axis))
    else:
        ax = np.zeros(1)
    if kind == "tran":
        traces = {k: np.real(v) for k, v in traces.items()}
    return SimOutput(kind=kind, axis_name=axis, axis=ax, traces=traces, sim_id=sim_id, cached=cached, latency_ms=latency)


_async_sem: dict[int, asyncio.Semaphore] = {}


def _sem() -> asyncio.Semaphore:
    loop = asyncio.get_running_loop()
    key = id(loop)
    if key not in _async_sem:
        _async_sem[key] = asyncio.Semaphore(MAX_CONCURRENT_SIMS)
    return _async_sem[key]


async def arun(deck: str, analysis_line: str, kind: str) -> SimOutput:
    async with _sem():
        return await asyncio.to_thread(run, deck, analysis_line, kind)
