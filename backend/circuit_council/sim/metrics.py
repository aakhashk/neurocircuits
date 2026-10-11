"""Pure numeric measurements on simulation traces. Everything here is a function of arrays."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import numpy as np

NAN = float("nan")
#: time-weighted histogram bins per half of the swing, and how far above an even spread a bin must be to count
#: as a plateau (a settled level) rather than a ramp
_LEVEL_BINS = 50
_PLATEAU_RATIO = 3.0
#: a flat end of the sweep is a shelf, not the passband, when the other end is this much higher
_SHELF_DB = 3.0
#: a notch dips at least this far below the level of both (flat, in-band) ends
_NOTCH_DB = 6.0


@dataclass(frozen=True)
class Bound:
    """A value known only to lie beyond an end of the sweep: at least ``value`` (``op`` ">=") or at most
    ``value`` (``op`` "<="). ``reason`` says why in plain words."""

    op: Literal[">=", "<="]
    value: float
    reason: str


def _window(t: np.ndarray, v: np.ndarray, measure_from: float) -> tuple[np.ndarray, np.ndarray]:
    m = t >= measure_from
    if m.sum() < 4:
        return t, v
    return t[m], v[m]


def _interp_t(t: np.ndarray, v: np.ndarray, i: int, level: float) -> float:
    """Time at which the trace crosses ``level`` between samples i-1 and i."""
    v0, v1 = float(v[i - 1]), float(v[i])
    frac = (level - v0) / (v1 - v0) if v1 != v0 else 0.0
    return float(t[i - 1] + frac * (t[i] - t[i - 1]))


def _crossings(t: np.ndarray, v: np.ndarray, level: float, hyst: float) -> list[float]:
    """Times of upward crossings of ``level`` with hysteresis (linear interpolation)."""
    out: list[float] = []
    below = v[0] < level - hyst
    for i in range(1, len(v)):
        if below and v[i] > level + hyst:
            out.append(_interp_t(t, v, i, level))
            below = False
        elif not below and v[i] < level - hyst:
            below = True
    return out


def _edge_time(t: np.ndarray, v: np.ndarray, lo: float, hi: float, rising: bool) -> float:
    """Duration of the first full transition between the 10 % and 90 % levels (interpolated crossings). The edge
    starts at the LAST crossing of the first level before the second level is reached: a trace that goes back
    over the first level (an undershoot recovering, ringing) restarts the edge."""
    first, second = (lo, hi) if rising else (hi, lo)
    t_first: float | None = None
    for i in range(1, len(v)):
        a, b = float(v[i - 1]), float(v[i])
        if rising:
            if a < first <= b:
                t_first = _interp_t(t, v, i, first)
            elif b < first:
                t_first = None
            if t_first is not None and a < second <= b:
                return _interp_t(t, v, i, second) - t_first
        else:
            if a > first >= b:
                t_first = _interp_t(t, v, i, first)
            elif b > first:
                t_first = None
            if t_first is not None and a > second >= b:
                return _interp_t(t, v, i, second) - t_first
    return NAN


def swing_floor(vmax: float, vmin: float) -> float:
    """Below this peak-to-peak swing a trace is flat: simulator round-off, not a signal."""
    return max(1e-6, 1e-4 * max(abs(vmax), abs(vmin)))


def _settled_levels(t: np.ndarray, v: np.ndarray, vmin: float, vmax: float) -> tuple[float, float]:
    """The low and high level a periodic wave settles at: the most populated (time-weighted) level in each half
    of the swing, so overshoot and ringing do not move the 0 % / 100 % references. A half with no plateau (a
    triangle) or a sine (its time piles up at the peaks) gives its extreme."""
    mid = 0.5 * (vmin + vmax)
    dt = np.diff(t)
    vs = np.asarray(v[:-1], dtype=float)
    levels: list[float] = []
    for low_half in (True, False):
        sel = vs < mid if low_half else vs >= mid
        extreme = vmin if low_half else vmax
        total = float(dt[sel].sum())
        if sel.sum() < 2 or total <= 0:
            levels.append(extreme)
            continue
        rng = (vmin, mid) if low_half else (mid, vmax)
        hist, edges = np.histogram(vs[sel], bins=_LEVEL_BINS, range=rng, weights=dt[sel])
        k = int(np.argmax(hist))
        if hist[k] < _PLATEAU_RATIO * total / _LEVEL_BINS:
            levels.append(extreme)
            continue
        inbin = sel & (vs >= edges[k]) & (vs <= edges[k + 1])
        w = dt[inbin]
        levels.append(float(np.average(vs[inbin], weights=w)) if w.sum() > 0 else float(0.5 * (edges[k] + edges[k + 1])))
    return levels[0], levels[1]


def _periodic_overshoot(t: np.ndarray, v: np.ndarray, lo: float, hi: float, mid: float, hyst: float) -> float:
    """Overshoot of the last rising edge with a complete high phase, against the settled levels."""
    ups = _crossings(t, v, mid, hyst)
    if not ups or hi - lo <= 0:
        return NAN
    for k in range(len(ups) - 1, -1, -1):
        i0 = int(np.searchsorted(t, ups[k], side="right"))
        below = np.nonzero(v[i0:] < mid - hyst)[0]
        end = i0 + int(below[0]) if below.size else len(v)
        if end > i0 and (end < len(v) or k == 0):
            return max(0.0, (float(v[i0:end].max()) - hi) / (hi - lo) * 100.0)
    return NAN


def _tran(t: np.ndarray, v: np.ndarray, measure_from: float) -> tuple[dict[str, float], dict[str, str]]:
    t = np.asarray(t, dtype=float)
    v = np.asarray(np.real(v), dtype=float)
    if t.size == 0 or v.size != t.size:
        return {}, {}
    notes: dict[str, str] = {}
    tt, vv = _window(t, v, measure_from)
    vmax, vmin = float(vv.max()), float(vv.min())
    vpp = vmax - vmin
    span = float(tt[-1] - tt[0])
    if span > 0:
        vmean = float(np.trapezoid(vv, tt) / span)
        vrms = float(math.sqrt(max(np.trapezoid(vv * vv, tt) / span, 0.0)))
    else:
        vmean, vrms = float(vv.mean()), float(math.sqrt((vv * vv).mean()))
    level = 0.5 * (vmax + vmin)
    hyst = 0.05 * vpp
    swings = vpp > swing_floor(vmax, vmin) and len(tt) > 1
    freq = 0.0
    period = duty = rise = fall = overshoot = NAN
    if not swings:
        flat = f"the trace is flat (vpp {vpp:.3g} V): there is no signal to time"
        notes.update({k: flat for k in ("period_s", "duty", "rise_time_s", "fall_time_s", "overshoot_pct")})
        return {
            "vmax": vmax, "vmin": vmin, "vpp": vpp, "vmean": vmean, "vrms": vrms, "freq_hz": freq, "period_s": period,
            "duty": duty, "rise_time_s": rise, "fall_time_s": fall, "overshoot_pct": overshoot,
        }, notes  # fmt: skip
    ups = _crossings(tt, vv, level, hyst)
    if len(ups) >= 2:
        period = float(np.mean(np.diff(ups)))
        freq = 1.0 / period if period > 0 else 0.0
    periodic = freq > 0
    if periodic and span >= 2 * period:
        # average over whole periods only, so the mean and rms of a periodic wave are not biased by a part-period
        whole = math.floor(span / period) * period
        tt2, vv2 = _window(tt, vv, float(tt[-1]) - whole)
        span2 = float(tt2[-1] - tt2[0])
        if span2 > 0:
            vmean = float(np.trapezoid(vv2, tt2) / span2)
            vrms = float(math.sqrt(max(np.trapezoid(vv2 * vv2, tt2) / span2, 0.0)))
            dt2 = np.diff(tt2)
            duty = float(dt2[vv2[:-1] > level].sum() / dt2.sum()) if dt2.sum() > 0 else NAN
    if math.isnan(duty):
        dt = np.diff(tt)  # ngspice steps are not uniform: weight by time, not by sample count
        duty = float(dt[vv[:-1] > level].sum() / dt.sum()) if dt.sum() > 0 else NAN
    # 0 % / 100 % references: the settled levels of a periodic wave, or the first and final level of a step
    tail = vv[-max(3, len(vv) // 20) :]
    final, initial = float(tail.mean()), float(vv[0])
    if periodic:
        lo_lvl, hi_lvl = _settled_levels(tt, vv, vmin, vmax)
    else:
        lo_lvl, hi_lvl = min(initial, final), max(initial, final)
    stepped = hi_lvl - lo_lvl > swing_floor(vmax, vmin)
    if stepped:
        l10, l90 = lo_lvl + 0.1 * (hi_lvl - lo_lvl), lo_lvl + 0.9 * (hi_lvl - lo_lvl)
        rise = _edge_time(tt, vv, l10, l90, rising=True)
        fall = _edge_time(tt, vv, l10, l90, rising=False)
    # overshoot past the settled high level after the last edge (a periodic wave), or past the final level of a step
    if periodic:
        overshoot = _periodic_overshoot(tt, vv, lo_lvl, hi_lvl, level, hyst)
    elif stepped:
        step = final - initial
        over = (vmax - final) if step > 0 else (final - vmin)
        overshoot = max(0.0, over / abs(step) * 100.0)
    if not stepped:
        why = "the trace does not step in the measurement window (its final level equals its first sample)"
        notes.update({"rise_time_s": why, "fall_time_s": why, "overshoot_pct": why})
    return {
        "vmax": vmax, "vmin": vmin, "vpp": vpp, "vmean": vmean, "vrms": vrms, "freq_hz": freq, "period_s": period,
        "duty": duty, "rise_time_s": rise, "fall_time_s": fall, "overshoot_pct": overshoot,
    }, notes  # fmt: skip


def tran_metrics(t: np.ndarray, v: np.ndarray, measure_from: float = 0.0) -> dict[str, float]:
    """Transient metrics in the window from ``measure_from``. ``freq_hz`` is 0 when there is no periodic signal;
    timing metrics are NaN on a flat trace (numerical chatter is not a signal)."""
    return _tran(t, v, measure_from)[0]


def _interp_log(f: np.ndarray, y: np.ndarray, f0: float) -> float:
    if f0 < f[0] * 0.999 or f0 > f[-1] * 1.001:
        return NAN  # outside the sweep: not measured, never the end value
    return float(np.interp(math.log10(f0), np.log10(f), y))


def _crossing(f: np.ndarray, db: np.ndarray, level: float, start: int, step: int) -> float:
    """Frequency where ``db`` first crosses ``level`` walking from index ``start`` by ``step`` (+1 right, -1
    left), interpolated in log frequency; NaN when it never does inside the sweep."""
    inside = db[start] >= level
    i = start
    while 0 <= i + step < len(db):
        j = i + step
        if (db[j] >= level) != inside:
            a, b = float(db[i]), float(db[j])
            frac = (level - a) / (b - a) if b != a else 0.0
            return float(10 ** (math.log10(f[i]) + frac * (math.log10(f[j]) - math.log10(f[i]))))
        i = j
    return NAN


def wrap180(x: float) -> float:
    """``x`` degrees mapped into (-180, 180]."""
    y = (x + 180.0) % 360.0 - 180.0
    return 180.0 if y == -180.0 else y


def phase_curve(h: np.ndarray, ref: int | None = None) -> np.ndarray:
    """Unwrapped phase in degrees, shifted by a whole number of turns so the phase at index ``ref`` (default: the
    peak of the magnitude) lies in (-180, 180]: the same stage reads the same whatever the sweep starts at."""
    h = np.asarray(h)
    ph = np.degrees(np.unwrap(np.angle(h)))
    if ph.size == 0:
        return ph
    k = int(np.argmax(np.abs(h))) if ref is None else ref
    return ph + (wrap180(float(ph[k])) - float(ph[k]))


def _ac(f: np.ndarray, h: np.ndarray) -> tuple[dict[str, float], dict[str, str], dict[str, Bound]]:
    f = np.asarray(f, dtype=float)
    h = np.asarray(h)
    if f.size == 0 or h.size != f.size:
        return {}, {}, {}
    mag = np.abs(h)
    db = 20.0 * np.log10(np.maximum(mag, 1e-30))
    peak = int(np.argmax(db))
    gmax = float(db[peak])
    n = len(db)
    edge = max(2, n // 10)
    d0, d1 = float(db[0]), float(db[-1])
    low_flat = float(db[:edge].max() - db[:edge].min()) < 1.0
    high_flat = float(db[-edge:].max() - db[-edge:].min()) < 1.0
    notes: dict[str, str] = {}
    bounds: dict[str, Bound] = {}
    fs, fe = float(f[0]), float(f[-1])
    imin = int(np.argmin(db))
    notch = low_flat and high_flat and abs(d0 - d1) < 3.0 and float(db[imin]) < min(d0, d1) - _NOTCH_DB and 0 < imin < n - 1
    f_notch = depth = NAN
    if notch:
        # a band-stop: both ends are the passband; the -3 dB edges are searched outward from the dip
        ref = max(d0, d1)
        level = ref - 3.0
        f_low = _crossing(f, db, level, imin, -1)
        f_high = _crossing(f, db, level, imin, +1)
        f3 = NAN
        notes["f_3db_hz"] = "notch response: use f_3db_low_hz / f_3db_high_hz (its -3 dB edges) and f_notch_hz"
        f_notch, depth = float(f[imin]), ref - float(db[imin])
    else:
        # a flat end is the passband unless the other end sits well above it (then it is a shelf, and the
        # passband is the other side); a peaked low-pass still measures its corner from its dc level
        low_pass = low_flat and d1 <= d0 + _SHELF_DB
        high_pass = high_flat and d0 <= d1 + _SHELF_DB
        if low_pass and (not high_pass or d0 >= d1 - 0.5):  # both ends flat: the low end, unless clearly lower
            ref, side = d0, "low"
        elif high_pass:
            ref, side = d1, "high"
        else:
            ref, side = gmax, "peak"
        level = ref - 3.0
        f_low = _crossing(f, db, level, peak, -1)
        f_high = _crossing(f, db, level, peak, +1)
        low_in, high_in = d0 >= level, d1 >= level
        if math.isnan(f_high) and high_in:
            bounds["f_3db_high_hz"] = Bound(">=", fe, f"the response is still within 3 dB of its passband at the top of the sweep, so this corner is above {fe:g} Hz")
        if math.isnan(f_low) and low_in:
            bounds["f_3db_low_hz"] = Bound("<=", fs, f"the response is still within 3 dB of its passband at the bottom of the sweep, so this corner is below {fs:g} Hz")
        if low_in and not high_in:
            f3 = f_high
        elif high_in and not low_in:
            f3 = f_low
        elif not low_in and not high_in:
            f3 = NAN
            notes["f_3db_hz"] = "band-pass response (both ends of the sweep are more than 3 dB down): use f_3db_low_hz / f_3db_high_hz / bandwidth_hz"
        else:
            f3 = NAN  # flat across the sweep: the corner lies beyond the end the passband reaches
            if side == "low":
                bounds["f_3db_hz"] = Bound(">=", fe, f"the response is flat across the sweep, so its corner is above {fe:g} Hz")
            elif side == "high":
                bounds["f_3db_hz"] = Bound("<=", fs, f"the response is flat across the sweep, so its corner is below {fs:g} Hz")
            else:
                notes["f_3db_hz"] = "no -3 dB corner inside the sweep"
    bw = f_high - f_low if not (math.isnan(f_high) or math.isnan(f_low)) else NAN
    if math.isnan(bw) and not notch:
        lo = f_low if not math.isnan(f_low) else (fs if "f_3db_low_hz" in bounds else None)
        hi = f_high if not math.isnan(f_high) else (fe if "f_3db_high_hz" in bounds else None)
        if lo is not None and hi is not None and hi > lo:
            bounds["bandwidth_hz"] = Bound(">=", hi - lo, f"a corner lies beyond the sweep, so the bandwidth is at least {hi - lo:g} Hz")
    if not notch:
        why = "not a notch response (no dip well below two flat ends of the sweep)"
        notes.update({"f_notch_hz": why, "notch_depth_db": why})
    m = {
        "gain_max_db": gmax, "peak_db": gmax, "passband_db": ref, "f_peak_hz": float(f[peak]), "f_3db_hz": f3,
        "f_3db_low_hz": f_low, "f_3db_high_hz": f_high, "bandwidth_hz": bw, "f_notch_hz": f_notch,
        "notch_depth_db": depth,
    }  # fmt: skip
    for k, b in bounds.items():
        notes[k] = b.reason
    return m, notes, bounds


def ac_metrics(f: np.ndarray, h: np.ndarray) -> dict[str, float]:
    """Gain shape metrics. The -3 dB reference is the passband level: a flat end of the sweep (the dc level of a
    low-pass, even a peaked one; the top of a high-pass), else the peak (band-pass). A notch is measured around
    its dip. ``f_3db_hz`` is the single corner of a low-pass or high-pass, NaN for band-pass and notch shapes."""
    return _ac(f, h)[0]


def ac_at(f: np.ndarray, h: np.ndarray, f0: float, metric: str) -> float:
    f = np.asarray(f, dtype=float)
    h = np.asarray(h)
    if metric == "gain_db":
        db = 20.0 * np.log10(np.maximum(np.abs(h), 1e-30))
        return _interp_log(f, db, f0)
    if metric == "phase_deg":
        val = _interp_log(f, np.degrees(np.unwrap(np.angle(h))), f0)
        return val if math.isnan(val) else wrap180(val)
    raise KeyError(metric)


def op_value(traces: dict[str, np.ndarray], key: str) -> float | None:
    arr = traces.get(key)
    if arr is None or np.asarray(arr).size == 0:
        return None
    return float(np.real(np.asarray(arr).ravel()[0]))


# --- measurements with reasons ----------------------------------------------------------------------------------

_TRAN_WHY = {
    "freq_hz": "no periodic signal found (the trace does not cross its midpoint at least twice)",
    "period_s": "no periodic signal found (the trace does not cross its midpoint at least twice)",
    "duty": "the trace is flat, so there is no high or low state",
    "rise_time_s": "no complete rising edge between the 10 % and 90 % levels in the window",
    "fall_time_s": "no complete falling edge between the 90 % and 10 % levels in the window",
    "overshoot_pct": "no single settled step in the window",
}
_AC_WHY = {
    "f_3db_hz": "no -3 dB corner inside the sweep",
    "f_3db_low_hz": "the response does not cross -3 dB below its peak inside the sweep",
    "f_3db_high_hz": "the response does not cross -3 dB above its peak inside the sweep",
    "bandwidth_hz": "the response needs both a lower and an upper -3 dB corner inside the sweep",
}


def tran_measure(t: np.ndarray, v: np.ndarray, measure_from: float = 0.0) -> tuple[dict[str, float], dict[str, str]]:
    """``tran_metrics`` plus, for every metric that is not a finite number, why it could not be measured."""
    m, why = _tran(t, v, measure_from)
    notes = {k: why.get(k) or _TRAN_WHY.get(k, f"{k} could not be measured") for k, x in m.items() if x is None or not math.isfinite(x)}
    return m, notes


def ac_measure(f: np.ndarray, h: np.ndarray) -> tuple[dict[str, float], dict[str, str]]:
    m, notes, _ = ac_measure_bounds(f, h)
    return m, notes


def ac_measure_bounds(f: np.ndarray, h: np.ndarray) -> tuple[dict[str, float], dict[str, str], dict[str, Bound]]:
    """``ac_metrics`` plus why each missing value is missing, and the bound it is known to respect when it lies
    beyond an end of the sweep (e.g. a corner above ``f_stop``)."""
    m, why, bounds = _ac(f, h)
    notes = {k: why.get(k) or _AC_WHY.get(k, f"{k} could not be measured") for k, x in m.items() if x is None or not math.isfinite(x)}
    return m, notes, bounds
