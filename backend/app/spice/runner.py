"""ngspice runner (SPEC 9.1): ``run_ac`` / ``run_tran`` / ``run_op`` plus async wrappers, a disk cache keyed
by SHA-256 of (deck + analysis line + model files + ngspice version), a global :data:`SIM_COUNTER` and a
listener hook for ``SimRun`` events.

Each run writes ``deck.cir`` to a temp dir, inserts the analysis line before ``.end``, invokes
``ngspice -b -r out.raw -o out.log deck.cir`` with the ``CC_SIM_TIMEOUT_S`` timeout and parses the raw file
with ``spicelib.RawRead``. Results hold NumPy arrays keyed by lower-case node name (``v(tia_out)`` ->
``tia_out``). Failures raise :class:`app.domain.errors.SimError` with an excerpt of the log.

Every deck passes :func:`app.circuits.compiler.check_deck_safe` first (no ``.control`` blocks, no includes
from outside ``circuits/models``) and runs next to a comment-only ``.spiceinit`` (native ngspice syntax, no
compatibility mode, whatever the user's ``~/.spiceinit`` says). The cache is pruned least recently used
first beyond :data:`CACHE_MAX_BYTES`. At most :data:`MAX_CONCURRENT_SIMS` ngspice processes run at once in the
whole process (a thread semaphore), and identical in-flight requests are coalesced (one runs, the others
read its cache entry).

Transient length: 20 periods (SPEC 9.1) or, for a :class:`Design` with a peak detector, long enough for
the detector to reach steady state (:func:`default_t_end`), so ``det_v`` / ``settling_s`` are really
"steady-state" (SPEC 9.4).
"""

from __future__ import annotations

import asyncio
import contextlib
import contextvars
import functools
import hashlib
import json
import logging
import math
import os
import re
import subprocess
import tempfile
import threading
import time
import weakref
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from app.circuits.compiler import STIM_BEGIN, check_deck_safe, deck_of, design_id_of, set_stimulus
from app.config import get_settings
from app.domain.design import Design, Stimulus
from app.domain.errors import SimError
from app.domain.ids import utc_now

__all__ = [
    "AC_F_START_HZ",
    "AC_F_STOP_HZ",
    "DEFAULT_PERIODS",
    "DEFAULT_POINTS_PER_PERIOD",
    "SIM_COUNTER",
    "ACResult",
    "OPResult",
    "SimCounter",
    "SimListener",
    "TranResult",
    "analysis_ac",
    "analysis_tran",
    "arun_ac",
    "arun_op",
    "arun_tran",
    "cache_dir",
    "clear_cache",
    "default_t_end",
    "prune_cache",
    "run_ac",
    "run_op",
    "run_tran",
    "set_cache_dir",
    "set_cache_limit",
    "set_sim_listener",
    "sim_id_for",
    "sim_listener",
]

log = logging.getLogger(__name__)

DEFAULT_PERIODS = 20
DEFAULT_POINTS_PER_PERIOD = 200
#: SPEC 9.1 default AC sweep (``app.spice.suite.ac_sweep`` widens it for a card whose frequencies need it)
AC_F_START_HZ = 100.0
AC_F_STOP_HZ = 20_000.0
LOG_EXCERPT_CHARS = 600
#: analysis for a ``None`` (dark) stimulus in transient: 2 kHz-equivalent window, so measurements still work
DC_TRAN_F_HZ = 2000.0
#: a design with a peak detector is simulated for at least this many detector time constants (R1 * C1),
#: plus the filters' ring-up (default_t_end)
DET_SETTLE_TAUS = 2.0
#: upper bound on the transient length in periods (a 1 s detector would otherwise ask for 2000 periods)
MAX_PERIODS = 400
#: a filter stage's ring-up counts towards the transient length only when the stimulus is within this many
#: of its bandwidths (f0 / Q) of its centre: a far-off mode is barely excited (an open R3 leaves a Q 5000
#: resonance at 2 Hz, which used to push every transient to the 400-period cap)
RING_BANDWIDTHS = 5.0
#: and one stage's ring-up never counts for more than this many stimulus periods
RING_MAX_PERIODS = 40
#: the sim cache is pruned (least recently used first) when it grows beyond this many bytes
CACHE_MAX_BYTES = 2 * 1024**3
#: check the cache size every this many writes
CACHE_PRUNE_EVERY = 200
#: written next to every deck so a user's ``~/.spiceinit`` (e.g. ``set ngbehavior=lt``) cannot change how the
#: native-syntax deck is parsed: no compatibility mode is the intended one (docs/decisions.md)
SPICEINIT = "* circuit-council: native ngspice syntax, no compatibility mode\n"


# --- results ------------------------------------------------------------------------------------------------


@dataclass
class ACResult:
    frequency: np.ndarray
    nodes: dict[str, np.ndarray] = field(repr=False)
    sim_id: str = ""
    cached: bool = False
    latency_ms: int = 0

    def v(self, node: str) -> np.ndarray:
        return _lookup(self.nodes, node)


@dataclass
class TranResult:
    time: np.ndarray
    nodes: dict[str, np.ndarray] = field(repr=False)
    stimulus: Stimulus | None = None
    sim_id: str = ""
    cached: bool = False
    latency_ms: int = 0
    #: the default length hit :data:`MAX_PERIODS`: the detector may not be in steady state (det_v reads low)
    t_end_capped: bool = False

    def v(self, node: str) -> np.ndarray:
        return _lookup(self.nodes, node)

    @property
    def t_end(self) -> float:
        return float(self.time[-1])


@dataclass
class OPResult:
    nodes: dict[str, float]
    sim_id: str = ""
    cached: bool = False
    latency_ms: int = 0

    def v(self, node: str) -> float:
        return _lookup(self.nodes, node)


def _lookup(nodes: dict[str, Any], node: str) -> Any:
    key = node.lower()
    if key.startswith("v(") and key.endswith(")"):
        key = key[2:-1]
    try:
        return nodes[key]
    except KeyError:
        raise SimError(f"node {node!r} is not in the simulation output; known: {sorted(nodes)[:12]}...") from None


# --- counter and listener ------------------------------------------------------------------------------------


@dataclass
class SimCounter:
    """Process-wide tally; ``ngspice`` counts real runs, ``cached`` counts cache hits, ``failed`` errors."""

    ngspice: int = 0
    cached: int = 0
    failed: int = 0

    @property
    def total(self) -> int:
        return self.ngspice + self.cached

    def reset(self) -> None:
        self.ngspice = self.cached = self.failed = 0


SIM_COUNTER = SimCounter()
_COUNTER_LOCK = threading.Lock()

#: called after every run with the ``SimRun`` payload fields (SPEC 21): sim_id, analysis, cached, latency_ms, design_id
SimListener = Callable[[dict[str, Any]], None]
_LISTENER: SimListener | None = None
#: per-context listener (one run's protocol task); ``asyncio.to_thread`` copies the context into the worker,
#: so sims started from that task report to that run's listener even with several runs in one process
_LISTENER_VAR: contextvars.ContextVar[SimListener | None] = contextvars.ContextVar("cc_sim_listener", default=None)


def set_sim_listener(fn: SimListener | None) -> None:
    """Install (or clear with ``None``) the process-wide fallback callback for ``SimRun`` events."""
    global _LISTENER
    _LISTENER = fn


@contextlib.contextmanager
def sim_listener(fn: SimListener) -> Iterator[None]:
    """Report the sims started inside this block (this task and the tasks / threads it spawns) to ``fn``
    instead of the process-wide listener: one run's events never land in another run's log."""
    token = _LISTENER_VAR.set(fn)
    try:
        yield
    finally:
        _LISTENER_VAR.reset(token)


def _notify(payload: dict[str, Any]) -> None:
    listener = _LISTENER_VAR.get() or _LISTENER
    if listener is None:
        return
    try:
        listener(payload)
    except Exception:  # noqa: BLE001 - a listener bug must not fail a simulation
        log.exception("sim listener raised")


# --- cache --------------------------------------------------------------------------------------------------

_CACHE_DIR_OVERRIDE: Path | None = None


def cache_dir() -> Path:
    return _CACHE_DIR_OVERRIDE or (get_settings().runs_dir / "_simcache")


def set_cache_dir(path: Path | None) -> None:
    """Point the cache somewhere else (tests); ``None`` restores ``CC_RUNS_DIR/_simcache``."""
    global _CACHE_DIR_OVERRIDE
    _CACHE_DIR_OVERRIDE = Path(path) if path is not None else None


_CACHE_LIMIT = CACHE_MAX_BYTES
_PUTS_SINCE_PRUNE = 0
_PRUNE_LOCK = threading.Lock()


def set_cache_limit(max_bytes: int | None) -> None:
    """Cap the sim cache at ``max_bytes`` (``None`` restores :data:`CACHE_MAX_BYTES`); prunes right away."""
    global _CACHE_LIMIT
    _CACHE_LIMIT = int(max_bytes) if max_bytes is not None else CACHE_MAX_BYTES
    prune_cache()


def prune_cache(max_bytes: int | None = None) -> int:
    """Delete least recently used entries (by modification time, which a cache hit refreshes) until the
    cache holds at most 80 % of ``max_bytes`` (default: the configured limit). Returns entries removed."""
    limit = _CACHE_LIMIT if max_bytes is None else int(max_bytes)
    d = cache_dir()
    if not d.exists():
        return 0
    with _PRUNE_LOCK:
        entries = []
        total = 0
        for npz in d.glob("*.npz"):
            meta = npz.with_suffix(".json")
            try:
                st = npz.stat()
                size = st.st_size + (meta.stat().st_size if meta.exists() else 0)
            except OSError:
                continue
            entries.append((st.st_mtime, size, npz, meta))
            total += size
        if total <= limit:
            return 0
        removed = 0
        target = int(limit * 0.8)
        for _, size, npz, meta in sorted(entries, key=lambda e: e[0]):
            if total <= target:
                break
            npz.unlink(missing_ok=True)
            meta.unlink(missing_ok=True)
            total -= size
            removed += 1
        log.info("sim cache pruned: %d entries removed, %.0f MB kept", removed, total / 1e6)
        return removed


def clear_cache() -> int:
    """Delete every cached result; returns how many entries were removed."""
    d = cache_dir()
    if not d.exists():
        return 0
    n = 0
    for p in d.glob("*.npz"):
        p.unlink(missing_ok=True)
        p.with_suffix(".json").unlink(missing_ok=True)
        n += 1
    return n


_INCLUDE_RE = re.compile(r"^\s*\.inc(?:lude)?\s+(.+?)\s*$", re.IGNORECASE)


def _cache_text(deck: str) -> str:
    """What the simulation depends on: the deck without its first line (ngspice ignores the title line, which
    carries the design's ULID) and without comment lines (the ``cc-context`` / ``cc-model`` headers repeat
    what the element lines already say). Two designs with the same circuit share a cache entry."""
    lines = deck.splitlines()[1:]
    return "\n".join(ln for ln in lines if ln.strip() and not ln.lstrip().startswith("*"))


@functools.lru_cache(maxsize=64)
def _file_digest(path: str, mtime_ns: int, size: int) -> str:
    try:
        return hashlib.sha256(Path(path).read_bytes()).hexdigest()
    except OSError:
        return "missing"


def _includes_digest(deck: str) -> str:
    """SHA-256 of every ``.include``d file's bytes: editing the op-amp model invalidates the cache."""
    parts = []
    for line in deck.splitlines():
        m = _INCLUDE_RE.match(line)
        if not m:
            continue
        path = m.group(1).strip().strip('"').strip("'")
        try:
            st = os.stat(path)
            parts.append(f"{path}:{_file_digest(path, st.st_mtime_ns, st.st_size)}")
        except OSError:
            parts.append(f"{path}:missing")
    return ";".join(parts)


@functools.cache
def ngspice_version() -> str:
    """The ngspice banner line (``ngspice-47 : ...``), part of every cache key; ``"unknown"`` when not found."""
    exe = get_settings().ngspice()
    if exe is None:
        return "unknown"
    try:
        proc = subprocess.run([exe, "-v"], capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.SubprocessError):
        return "unknown"
    for line in (proc.stdout + proc.stderr).splitlines():
        if "ngspice-" in line:
            return line.strip("* ").strip()
    return "unknown"


def sim_id_for(deck: str, analysis: str) -> str:
    """SHA-256 of (deck minus title and comments + analysis line + included model files + ngspice version):
    the cache key and ``Measurement.sim_id``."""
    key = "\n".join([_cache_text(deck), analysis, _includes_digest(deck), ngspice_version()]) + "\n"
    return hashlib.sha256(key.encode("utf-8")).hexdigest()


def _cache_get(sim_id: str) -> tuple[dict[str, np.ndarray], dict[str, Any]] | None:
    npz = cache_dir() / f"{sim_id}.npz"
    meta = npz.with_suffix(".json")
    if not (npz.exists() and meta.exists()):
        return None
    try:
        with np.load(npz) as data:
            arrays = {k: data[k] for k in data.files}
        result = arrays, json.loads(meta.read_text(encoding="utf-8"))
        with contextlib.suppress(OSError):
            os.utime(npz)  # least-recently-used pruning reads the modification time
        return result
    except Exception as exc:  # noqa: BLE001 - a corrupt entry is just a miss
        log.warning("sim cache entry %s unreadable (%s); re-running", sim_id[:12], exc)
        return None


def _cache_put(sim_id: str, arrays: dict[str, np.ndarray], meta: dict[str, Any]) -> None:
    d = cache_dir()
    try:
        d.mkdir(parents=True, exist_ok=True)
        npz = d / f"{sim_id}.npz"
        tmp = d / f".{sim_id}.{os.getpid()}.{threading.get_ident()}.tmp.npz"
        with tmp.open("wb") as fh:
            np.savez_compressed(fh, **arrays)
        os.replace(tmp, npz)
        tmp_meta = d / f".{sim_id}.{os.getpid()}.{threading.get_ident()}.tmp.json"
        tmp_meta.write_text(json.dumps(meta), encoding="utf-8")
        os.replace(tmp_meta, npz.with_suffix(".json"))
    except OSError as exc:
        log.warning("sim cache write failed for %s: %s", sim_id[:12], exc)
        return
    global _PUTS_SINCE_PRUNE
    with _PRUNE_LOCK:
        _PUTS_SINCE_PRUNE += 1
        due = _PUTS_SINCE_PRUNE >= CACHE_PRUNE_EVERY
        if due:
            _PUTS_SINCE_PRUNE = 0
    if due:
        prune_cache()


# --- ngspice ------------------------------------------------------------------------------------------------


def _insert_analysis(deck: str, analysis: str) -> str:
    body = deck.rstrip()
    if body.lower().endswith(".end"):
        body = body[: -len(".end")].rstrip()
    return f"{body}\n{analysis}\n.end\n"


def _excerpt(text: str) -> str:
    lines = [ln for ln in text.splitlines() if ln.strip()]
    keep = [ln for ln in lines if any(w in ln.lower() for w in ("error", "warning", "fatal", "singular", "timestep"))]
    chosen = keep or lines[-8:]
    out = "\n".join(chosen[-8:])
    return out[-LOG_EXCERPT_CHARS:] if len(out) > LOG_EXCERPT_CHARS else out


def _ngspice(deck_text: str, analysis_kind: str) -> tuple[dict[str, np.ndarray], str]:
    """Run one deck; return ``(arrays keyed by trace name, axis name)``. Raises :class:`SimError`."""
    settings = get_settings()
    exe = settings.ngspice()
    if exe is None:
        raise SimError("ngspice executable not found (set CC_NGSPICE_PATH or install ngspice)")
    with tempfile.TemporaryDirectory(prefix="cc-sim-") as tmp:
        d = Path(tmp)
        deck_path, raw_path, log_path = d / "deck.cir", d / "out.raw", d / "out.log"
        deck_path.write_text(deck_text, encoding="utf-8")
        (d / ".spiceinit").write_text(SPICEINIT, encoding="utf-8")
        try:
            proc = subprocess.run(
                [exe, "-b", "-r", str(raw_path), "-o", str(log_path), str(deck_path)],
                capture_output=True,
                text=True,
                timeout=settings.sim_timeout_s,
                cwd=tmp,
            )
        except subprocess.TimeoutExpired:
            raise SimError(f"ngspice timed out after {settings.sim_timeout_s:g} s ({analysis_kind})") from None
        except OSError as exc:
            raise SimError(f"could not start ngspice: {exc}") from None
        log_text = log_path.read_text(encoding="utf-8", errors="replace") if log_path.exists() else ""
        if proc.returncode != 0 or not raw_path.exists() or raw_path.stat().st_size == 0:
            detail = _excerpt(log_text) or _excerpt(proc.stderr) or f"ngspice exit code {proc.returncode}"
            raise SimError(f"ngspice {analysis_kind} failed: {detail}")
        try:
            from spicelib import RawRead

            raw = RawRead(str(raw_path), verbose=False)
            names = list(raw.get_trace_names())
            arrays = {name: np.asarray(raw.get_trace(name).get_wave()) for name in names}
        except Exception as exc:  # noqa: BLE001 - any parse failure is a sim error for the caller
            raise SimError(f"could not read ngspice output ({analysis_kind}): {exc}") from None
    if not arrays:
        raise SimError(f"ngspice {analysis_kind} produced no traces")
    axis = names[0] if names[0] in ("frequency", "time") else ""
    return arrays, axis


def _payload(sim_id: str, kind: str, cached: bool, latency_ms: int, deck: str) -> dict[str, Any]:
    """The ``SimRun`` event payload (SPEC 21): ``artifact`` is the cache entry holding the arrays."""
    return {
        "sim_id": sim_id,
        "analysis": kind,
        "cached": cached,
        "latency_ms": latency_ms,
        "design_id": design_id_of(deck),
        "artifact": str(cache_dir() / f"{sim_id}.npz"),
    }


def _node_key(trace: str) -> str:
    t = trace.lower()
    return t[2:-1] if t.startswith("v(") and t.endswith(")") else t


MAX_CONCURRENT_SIMS = max(1, os.cpu_count() or 1)
#: process-wide cap on ngspice processes (the asyncio semaphores below are per event loop)
_NGSPICE_SLOTS = threading.BoundedSemaphore(MAX_CONCURRENT_SIMS)
_INFLIGHT_LOCK = threading.Lock()
_INFLIGHT: dict[str, list[Any]] = {}  # sim_id -> [lock, waiters]


@contextlib.contextmanager
def _single_flight(sim_id: str) -> Iterator[None]:
    """Serialise runs of the same ``sim_id``: the first runs ngspice, the rest then find its cache entry."""
    with _INFLIGHT_LOCK:
        entry = _INFLIGHT.setdefault(sim_id, [threading.Lock(), 0])
        entry[1] += 1
    entry[0].acquire()
    try:
        yield
    finally:
        entry[0].release()
        with _INFLIGHT_LOCK:
            entry[1] -= 1
            if entry[1] == 0:
                _INFLIGHT.pop(sim_id, None)


def _hit(sim_id: str, kind: str, deck: str, t0: float) -> tuple[dict[str, np.ndarray], str, str, bool, int] | None:
    hit = _cache_get(sim_id)
    if hit is None:
        return None
    arrays, meta = hit
    latency = int((time.perf_counter() - t0) * 1000)
    with _COUNTER_LOCK:
        SIM_COUNTER.cached += 1
    _notify(_payload(sim_id, kind, True, latency, deck))
    return arrays, meta.get("axis", ""), sim_id, True, latency


def _run(deck: str, analysis: str, kind: str) -> tuple[dict[str, np.ndarray], str, str, bool, int]:
    """Cache-aware run. Returns ``(arrays by node key, axis key, sim_id, cached, latency_ms)``."""
    check_deck_safe(deck)
    full = _insert_analysis(deck, analysis)
    sim_id = sim_id_for(deck, analysis)
    t0 = time.perf_counter()
    cached = _hit(sim_id, kind, deck, t0)
    if cached is not None:
        return cached
    with _single_flight(sim_id):
        cached = _hit(sim_id, kind, deck, t0)  # another thread ran the same deck while we waited
        if cached is not None:
            return cached
        try:
            with _NGSPICE_SLOTS:
                raw_arrays, axis_name = _ngspice(full, kind)
        except SimError:
            with _COUNTER_LOCK:
                SIM_COUNTER.failed += 1
            raise
        return _store(sim_id, kind, deck, analysis, raw_arrays, axis_name, t0)


def _store(
    sim_id: str, kind: str, deck: str, analysis: str, raw_arrays: dict[str, np.ndarray], axis_name: str, t0: float
) -> tuple[dict[str, np.ndarray], str, str, bool, int]:
    arrays = {_node_key(k): v for k, v in raw_arrays.items()}
    axis = _node_key(axis_name) if axis_name else ""
    latency = int((time.perf_counter() - t0) * 1000)
    meta = {
        "analysis": analysis,
        "kind": kind,
        "axis": axis,
        "created_at": utc_now(),
        "ngspice_ms": latency,
        "title": deck.split("\n", 1)[0],
        "n_points": int(next(iter(arrays.values())).shape[0]),
    }
    _cache_put(sim_id, arrays, meta)
    with _COUNTER_LOCK:
        SIM_COUNTER.ngspice += 1
    _notify(_payload(sim_id, kind, False, latency, deck))
    return arrays, axis, sim_id, False, latency


# --- public API -----------------------------------------------------------------------------------------------


def analysis_ac(f_start: float = 100.0, f_stop: float = 20_000.0, points_per_decade: int = 100) -> str:
    return f".ac dec {int(points_per_decade)} {f_start:g} {f_stop:g}"


def _period(stimulus: Stimulus | None) -> float:
    f = stimulus.f_hz if stimulus is not None and stimulus.kind == "sine" and stimulus.f_hz > 0 else DC_TRAN_F_HZ
    return 1.0 / f


def _t_end_need(design: Design, stimulus: Stimulus | None) -> tuple[float, float]:
    """``(seconds needed, period)`` before the :data:`MAX_PERIODS` cap (:func:`default_t_end`)."""
    period = _period(stimulus)
    f_stim = 1.0 / period
    need = DEFAULT_PERIODS * period
    tau = 0.0
    ring = 0.0
    for s in design.stages:
        if s.template == "peak_det":
            tau = max(tau, float(s.actual.get("tau_s") or s.params.get("tau_s") or 0.0))
        elif s.template in ("mfb_bpf", "sk_bpf"):
            f0 = float(s.actual.get("f0") or s.params.get("f0") or 0.0)
            q = float(s.actual.get("Q") or s.params.get("Q") or 0.0)
            if f0 > 0 and q > 0 and abs(f_stim - f0) <= RING_BANDWIDTHS * f0 / q:
                ring += min(q / (math.pi * f0), RING_MAX_PERIODS * period)
    if tau > 0:
        need = max(need, DET_SETTLE_TAUS * tau + ring)
    return need, period


_CAP_WARNED: set[tuple[float, float]] = set()


def default_t_end(design: Design, stimulus: Stimulus | None) -> float:
    """Transient length for ``design``: at least 20 periods (SPEC 9.1); with a peak detector at least
    :data:`DET_SETTLE_TAUS` x its ``R1 * C1`` plus the ring-up (``Q / (pi f0)``, at most
    :data:`RING_MAX_PERIODS` periods) of each filter the stimulus actually excites (within
    :data:`RING_BANDWIDTHS` bandwidths of its centre), rounded up to whole periods and capped at
    :data:`MAX_PERIODS` (logged once per detector / period: ``det_v`` may then read low). The detector's
    10 ms constant is as long as the 20-period run, so ``det_v`` read at 20 periods was still rising."""
    need, period = _t_end_need(design, stimulus)
    periods = math.ceil(need / period - 1e-9)
    if periods > MAX_PERIODS:
        key = (round(need, 6), round(period, 9))
        if key not in _CAP_WARNED:
            _CAP_WARNED.add(key)
            log.warning(
                "transient capped at %d periods (%.3g s) although the detector needs %.3g s to settle: det_v and "
                "settling_s may not be steady-state values",
                MAX_PERIODS, MAX_PERIODS * period, need,
            )  # fmt: skip
    return min(MAX_PERIODS, periods) * period


def tran_window(
    stimulus: Stimulus | None, t_end: float | None = None, t_step: float | None = None
) -> tuple[float, float]:
    """``(t_end, t_step)``: 20 periods and period/200 by default (SPEC 9.1)."""
    period = _period(stimulus)
    return (t_end if t_end is not None else DEFAULT_PERIODS * period), (
        t_step if t_step is not None else period / DEFAULT_POINTS_PER_PERIOD
    )


def analysis_tran(stimulus: Stimulus | None, t_end: float | None = None, t_step: float | None = None) -> str:
    t_end, t_step = tran_window(stimulus, t_end, t_step)
    return f".tran {t_step:.6g} {t_end:.6g}"


def run_ac(
    netlist: str | Design, f_start: float = 100.0, f_stop: float = 20_000.0, points_per_decade: int = 100
) -> ACResult:
    """AC sweep; node arrays are complex (``ac 1`` on ``Iin``, so values are V per A). The transient shape of
    the stimulus is irrelevant to ``.ac``, so it is dropped (decks with different embedded stimuli share a
    cache entry)."""
    deck = deck_of(netlist)
    if STIM_BEGIN in deck:
        deck = set_stimulus(deck, None)
    arrays, axis, sim_id, cached, latency = _run(deck, analysis_ac(f_start, f_stop, points_per_decade), "ac")
    if axis != "frequency":
        raise SimError("AC analysis returned no frequency axis")
    freq = np.real(arrays.pop("frequency"))
    return ACResult(frequency=freq, nodes=arrays, sim_id=sim_id, cached=cached, latency_ms=latency)


def run_tran(
    netlist: str | Design, stimulus: Stimulus | None, t_end: float | None = None, t_step: float | None = None
) -> TranResult:
    """Transient with the deck's stimulus block swapped for ``stimulus`` (``None`` = dark, no signal).

    ``t_end`` defaults to 20 periods, or to :func:`default_t_end` when ``netlist`` is a :class:`Design`."""
    capped = False
    if t_end is None and isinstance(netlist, Design):
        t_end = default_t_end(netlist, stimulus)
        need, period = _t_end_need(netlist, stimulus)
        capped = math.ceil(need / period - 1e-9) > MAX_PERIODS
    deck = set_stimulus(deck_of(netlist), stimulus)
    arrays, axis, sim_id, cached, latency = _run(deck, analysis_tran(stimulus, t_end, t_step), "tran")
    if axis != "time":
        raise SimError("transient analysis returned no time axis")
    t = np.real(arrays.pop("time"))
    nodes = {k: np.real(v) for k, v in arrays.items()}
    return TranResult(
        time=t, nodes=nodes, stimulus=stimulus, sim_id=sim_id, cached=cached, latency_ms=latency, t_end_capped=capped
    )


def run_op(netlist: str | Design, stimulus: Stimulus | None = None) -> OPResult:
    """Operating point with the photodiode dark (``Iin`` dc 0), or carrying a ``kind="dc"`` stimulus's
    constant current (a sine stimulus is ignored: ``.op`` sees only its zero DC level)."""
    dc = stimulus if stimulus is not None and stimulus.kind == "dc" and stimulus.amp_a > 0 else None
    deck = set_stimulus(deck_of(netlist), dc)
    arrays, _axis, sim_id, cached, latency = _run(deck, ".op", "op")
    nodes = {k: float(np.real(v).ravel()[0]) for k, v in arrays.items() if v.size}
    return OPResult(nodes=nodes, sim_id=sim_id, cached=cached, latency_ms=latency)


# --- async wrappers (SPEC 28: never block the event loop; cap concurrency at cpu_count) ------------------------

_SEMAPHORES: weakref.WeakKeyDictionary[asyncio.AbstractEventLoop, asyncio.Semaphore] = weakref.WeakKeyDictionary()


def _semaphore() -> asyncio.Semaphore:
    loop = asyncio.get_running_loop()
    sem = _SEMAPHORES.get(loop)
    if sem is None:
        sem = asyncio.Semaphore(MAX_CONCURRENT_SIMS)
        _SEMAPHORES[loop] = sem
    return sem


async def arun_ac(
    netlist: str | Design, f_start: float = 100.0, f_stop: float = 20_000.0, points_per_decade: int = 100
) -> ACResult:
    async with _semaphore():
        return await asyncio.to_thread(run_ac, netlist, f_start, f_stop, points_per_decade)


async def arun_tran(
    netlist: str | Design, stimulus: Stimulus | None, t_end: float | None = None, t_step: float | None = None
) -> TranResult:
    async with _semaphore():
        return await asyncio.to_thread(run_tran, netlist, stimulus, t_end, t_step)


async def arun_op(netlist: str | Design, stimulus: Stimulus | None = None) -> OPResult:
    async with _semaphore():
        return await asyncio.to_thread(run_op, netlist, stimulus)
