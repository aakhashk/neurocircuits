"""Measurement catalogue (SPEC 9.4). Every function returns a ``Measurement`` with the fixed SPEC name.

Conventions (CLAUDE.md):
- ``gain_db`` is relative to ``V(tia_out)`` from the AC sweep (``ac 1`` on the photodiode source).
- transient measurements use the last :data:`WINDOW_PERIODS` periods, resampled on a uniform grid.
- ``det_v = mean(V(det_out)) - V(vref)`` over that window.
- ``headroom_v`` is the distance of the signal extremes to the rails 0 and ``supply``.
- ``clip_fraction`` counts samples within :data:`CLIP_MARGIN_V` = 50 mV of a rail (SPEC 9.4 literally): the
  behavioral op-amp saturates 30-40 mV from each rail (SPEC 8.3 clamp), so a clipped output is counted.
- ``stage_f0`` (not a catalogue name) is one filter stage's own centre frequency, the peak of
  ``|V(out)/V(in)|``; ``f0_actual`` stays the peak of the node's absolute response (the cascade up to it).
"""

from __future__ import annotations

import math

import numpy as np

from app.domain.design import McSummary, Measurement, Stimulus
from app.domain.errors import SimError
from app.spice.runner import DC_TRAN_F_HZ, DEFAULT_POINTS_PER_PERIOD, ACResult, OPResult, TranResult

__all__ = [
    "CLIP_MARGIN_V",
    "RAIL_MARGIN_V",
    "WINDOW_PERIODS",
    "clip_fraction",
    "dc",
    "det_v",
    "f0_actual",
    "gain_db",
    "headroom_v",
    "mc_yield",
    "measure_all_nodes_tran",
    "q_actual",
    "rejection_db",
    "response_db",
    "settling_s",
    "stage_f0",
    "supply_of",
    "vpp",
    "vref_of",
    "window",
]

WINDOW_PERIODS = 5
RAIL_MARGIN_V = 0.05
#: SPEC 9.4 "within 50 mV of a rail"
CLIP_MARGIN_V = RAIL_MARGIN_V
REF_NODE = "tia_out"
DET_NODE = "det_out"


# --- helpers ----------------------------------------------------------------------------------------------


def _ac_stim(f_hz: float) -> Stimulus:
    """AC (small-signal) measurements carry their frequency in ``stimulus`` with amplitude 0."""
    return Stimulus(f_hz=f_hz, amp_a=0.0, kind="sine")


def _period(stimulus: Stimulus | None) -> float:
    f = stimulus.f_hz if stimulus is not None and stimulus.kind == "sine" and stimulus.f_hz > 0 else DC_TRAN_F_HZ
    return 1.0 / f


def window(
    result: TranResult, node: str, stimulus: Stimulus | None, periods: int = WINDOW_PERIODS
) -> tuple[np.ndarray, np.ndarray]:
    """``(t, v)`` of ``node`` over the last ``periods`` periods, resampled uniformly (200 points per period)."""
    t_end = result.t_end
    span = min(periods * _period(stimulus), t_end)
    n = max(16, int(periods * DEFAULT_POINTS_PER_PERIOD))
    tu = np.linspace(t_end - span, t_end, n)
    return tu, np.interp(tu, result.time, result.v(node))


def supply_of(result: TranResult | OPResult, supply_v: float | None = None) -> float:
    if supply_v is not None:
        return supply_v
    try:
        v = result.v("vcc")
    except SimError:
        raise SimError("supply voltage unknown: pass supply_v or keep the vcc node in the deck") from None
    return float(np.mean(v))


def vref_of(result: TranResult | OPResult, vref_v: float | None = None) -> float:
    if vref_v is not None:
        return vref_v
    try:
        v = result.v("vref")
    except SimError:
        raise SimError("reference voltage unknown: pass vref_v or keep the vref node in the deck") from None
    return float(np.mean(v))


def response_db(ac: ACResult, node: str, ref_node: str = REF_NODE) -> np.ndarray:
    """``20*log10(|V(node)/V(ref)|)`` over the sweep (ref_node == node gives all zeros)."""
    h = np.abs(ac.v(node)) / np.maximum(np.abs(ac.v(ref_node)), 1e-300)
    return 20 * np.log10(np.maximum(h, 1e-300))


def _at_freq(ac: ACResult, db: np.ndarray, f_hz: float) -> float:
    if f_hz <= 0:
        raise ValueError("frequency must be > 0")
    f = ac.frequency
    if f_hz < f[0] or f_hz > f[-1]:
        raise ValueError(f"{f_hz:g} Hz is outside the swept range {f[0]:g}-{f[-1]:g} Hz")
    return float(np.interp(math.log(f_hz), np.log(f), db))


def _peak(ac: ACResult, db: np.ndarray) -> tuple[float, float]:
    """``(f_peak, db_peak)`` with a parabolic refinement in log-frequency (sub-grid accuracy)."""
    i = int(np.argmax(db))
    f = ac.frequency
    if 0 < i < len(f) - 1:
        x0, x1, x2 = np.log(f[i - 1 : i + 2])
        y0, y1, y2 = db[i - 1 : i + 2]
        denom = (y0 - 2 * y1 + y2)
        if denom < 0:
            dx = 0.5 * (y0 - y2) / denom
            dx = float(np.clip(dx, -1, 1)) * (x2 - x0) / 2
            return math.exp(x1 + dx), float(y1 - 0.25 * (y0 - y2) * dx / ((x2 - x0) / 2))
    return float(f[i]), float(db[i])


def _crossing(x: np.ndarray, y: np.ndarray, level: float, start: int, step: int) -> float | None:
    """First x (interpolated) where ``y`` drops below ``level`` walking from ``start`` in direction ``step``."""
    i = start
    while 0 <= i + step < len(y):
        j = i + step
        if y[j] < level <= y[i]:
            frac = (y[i] - level) / (y[i] - y[j])
            return float(x[i] + frac * (x[j] - x[i]))
        i = j
    return None


# --- AC measurements ---------------------------------------------------------------------------------------


def gain_db(ac: ACResult, node: str, f_hz: float, ref_node: str = REF_NODE) -> Measurement:
    """``20*log10(|V(node)/V(tia_out)|)`` at ``f_hz`` (log-frequency interpolation of the sweep)."""
    value = _at_freq(ac, response_db(ac, node, ref_node), f_hz)
    return Measurement(name="gain_db", node=node, stimulus=_ac_stim(f_hz), value=value, unit="dB", source="sim", sim_id=ac.sim_id)


def rejection_db(ac: ACResult, node: str, f_rej_hz: float, f0_hz: float, ref_node: str = REF_NODE) -> Measurement:
    """``gain_db(node, f0) - gain_db(node, f_rej)``; the stimulus records ``f_rej``."""
    db = response_db(ac, node, ref_node)
    value = _at_freq(ac, db, f0_hz) - _at_freq(ac, db, f_rej_hz)
    return Measurement(
        name="rejection_db", node=node, stimulus=_ac_stim(f_rej_hz), value=value, unit="dB", source="sim", sim_id=ac.sim_id
    )


def f0_actual(ac: ACResult, node: str) -> Measurement:
    """Frequency of the largest ``|V(node)|`` in the sweep (parabolic refinement between grid points)."""
    db = 20 * np.log10(np.maximum(np.abs(ac.v(node)), 1e-300))
    f_peak, _ = _peak(ac, db)
    return Measurement(name="f0_actual", node=node, stimulus=None, value=f_peak, unit="Hz", source="sim", sim_id=ac.sim_id)


def stage_f0(ac: ACResult, node: str, in_node: str) -> float:
    """Centre frequency of the stage between ``in_node`` and ``node``: the peak of ``|V(node)/V(in_node)|``
    (Monte Carlo per-stage histograms; independent of the stages before it)."""
    f_peak, _ = _peak(ac, response_db(ac, node, in_node))
    return f_peak


def q_actual(ac: ACResult, node: str) -> Measurement:
    """``f0 / (-3 dB bandwidth)``; NaN when a -3 dB point is outside the sweep."""
    db = 20 * np.log10(np.maximum(np.abs(ac.v(node)), 1e-300))
    f_peak, db_peak = _peak(ac, db)
    x = np.log(ac.frequency)
    i = int(np.argmax(db))
    lo = _crossing(x, db, db_peak - 3.0, i, -1)
    hi = _crossing(x, db, db_peak - 3.0, i, +1)
    value = math.nan if lo is None or hi is None else f_peak / (math.exp(hi) - math.exp(lo))
    return Measurement(name="q_actual", node=node, stimulus=None, value=value, unit="", source="sim", sim_id=ac.sim_id)


# --- transient / operating point ------------------------------------------------------------------------------


def vpp(result: TranResult, node: str, stimulus: Stimulus | None) -> Measurement:
    _, v = window(result, node, stimulus)
    return Measurement(name="vpp", node=node, stimulus=stimulus, value=float(np.ptp(v)), unit="V", source="sim", sim_id=result.sim_id)


def dc(result: OPResult | TranResult, node: str, stimulus: Stimulus | None = None) -> Measurement:
    """Operating point from ``.op`` (stimulus None), or the window mean of a transient."""
    if isinstance(result, OPResult):
        return Measurement(name="dc", node=node, stimulus=None, value=float(result.v(node)), unit="V", source="sim", sim_id=result.sim_id)
    _, v = window(result, node, stimulus)
    return Measurement(name="dc", node=node, stimulus=stimulus, value=float(np.mean(v)), unit="V", source="sim", sim_id=result.sim_id)


def clip_fraction(
    result: TranResult, node: str, stimulus: Stimulus | None, supply_v: float | None = None, margin_v: float = CLIP_MARGIN_V
) -> Measurement:
    """Fraction of window samples within ``margin_v`` of a rail (0 or the supply)."""
    supply = supply_of(result, supply_v)
    _, v = window(result, node, stimulus)
    frac = float(np.mean((v <= margin_v) | (v >= supply - margin_v)))
    return Measurement(name="clip_fraction", node=node, stimulus=stimulus, value=frac, unit="", source="sim", sim_id=result.sim_id)


def headroom_v(result: TranResult, node: str, stimulus: Stimulus | None, supply_v: float | None = None) -> Measurement:
    """Smallest distance of the signal extremes to the rails 0 and the supply (negative never happens: clamp)."""
    supply = supply_of(result, supply_v)
    _, v = window(result, node, stimulus)
    value = float(min(np.min(v) - 0.0, supply - np.max(v)))
    return Measurement(name="headroom_v", node=node, stimulus=stimulus, value=value, unit="V", source="sim", sim_id=result.sim_id)


def det_v(result: TranResult, stimulus: Stimulus | None, vref_v: float | None = None, node: str = DET_NODE) -> Measurement:
    """``mean(V(det_out)) - V(vref)`` over the window: the envelope height above mid-rail (CLAUDE.md)."""
    _, v = window(result, node, stimulus)
    value = float(np.mean(v)) - vref_of(result, vref_v)
    return Measurement(name="det_v", node=node, stimulus=stimulus, value=value, unit="V", source="sim", sim_id=result.sim_id)


def settling_s(result: TranResult, node: str = DET_NODE, stimulus: Stimulus | None = None) -> Measurement:
    """Time for ``det_out`` to first reach 90 % of its final (window-mean) level from its starting value.

    ``inf`` when it never gets there inside the simulated window; 0 when there is nothing to settle (< 1 mV).
    """
    t, v = result.time, result.v(node)
    _, vw = window(result, node, stimulus)
    final = float(np.mean(vw))
    v0 = float(v[0])
    delta = final - v0
    if abs(delta) < 1e-3:
        value = 0.0
    else:
        target = v0 + 0.9 * delta
        hit = np.nonzero(v >= target)[0] if delta > 0 else np.nonzero(v <= target)[0]
        value = float(t[hit[0]]) if hit.size else math.inf
    return Measurement(name="settling_s", node=node, stimulus=stimulus, value=value, unit="s", source="sim", sim_id=result.sim_id)


def mc_yield(summary: McSummary, sim_id: str | None = None) -> Measurement:
    return Measurement(
        name="mc_yield", node=None, stimulus=None, value=summary.yield_, unit="", sigma=None, source="mc", sim_id=sim_id
    )


def measure_all_nodes_tran(result: TranResult, nodes: list[str], stimulus: Stimulus | None) -> dict[str, tuple[float, float]]:
    """``{node: (vpp, dc)}`` from one transient (predictions, SPEC 12.3; CLAUDE.md)."""
    out: dict[str, tuple[float, float]] = {}
    for node in nodes:
        _, v = window(result, node, stimulus)
        out[node] = (float(np.ptp(v)), float(np.mean(v)))
    return out
