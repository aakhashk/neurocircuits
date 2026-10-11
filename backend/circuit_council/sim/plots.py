"""Oscilloscope-style and Bode plots as PNG files (matplotlib, Agg backend)."""

from __future__ import annotations

import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from circuit_council.domain.brief import fmt_si  # noqa: E402
from circuit_council.sim import metrics  # noqa: E402
from circuit_council.sim.engine import SimOutput  # noqa: E402

CHANNEL_COLORS = ["#ffd21f", "#30d5ff", "#ff5fd2", "#6cff6c", "#ff9f40", "#c8a2ff"]
BG, GRID, FG = "#0b0f14", "#2a3440", "#d7dde5"


def _nice(x: float) -> float:
    """Round up to a 1-2-5 step."""
    if x <= 0 or not math.isfinite(x):
        return 1.0
    e = math.floor(math.log10(x))
    base = x / 10**e
    for step in (1, 2, 5, 10):
        if base <= step:
            return step * 10**e
    return 10 ** (e + 1)


def scope_scale(t: np.ndarray, traces: list[np.ndarray], measure_from: float = 0.0) -> tuple[float, float]:
    """``(volts per division, centre)`` of an 8-division screen that holds every trace in the measurement window,
    centred on the signals (a single-supply signal riding on a dc level fills the screen, as on a real scope)."""
    t = np.asarray(t, dtype=float)
    keep = t >= measure_from
    if keep.sum() < 4:
        keep = np.ones_like(t, dtype=bool)
    vals = [np.real(np.asarray(v))[keep] for v in traces if v is not None and np.asarray(v).size == t.size]
    if not vals:
        return 1.0, 0.0
    lo = min(float(v.min()) for v in vals)
    hi = max(float(v.max()) for v in vals)
    mid = 0.5 * (hi + lo)
    span = hi - lo
    if span <= max(1e-6, 1e-4 * max(abs(hi), abs(lo))):  # a flat trace: a sensible scale around its level
        span = max(abs(mid) / 2, 1e-3)
    vdiv = _nice(span / 7)  # 7 so that snapping the centre to a whole division still keeps both extremes on screen
    return vdiv, round(mid / vdiv) * vdiv


def scope_png(out: SimOutput, nodes: list[str], path: Path, title: str, measure_from: float = 0.0) -> Path:
    t = out.axis
    traces = [(n, out.trace(n)) for n in nodes]
    traces = [(n, v) for n, v in traces if v is not None]
    fig, ax = plt.subplots(figsize=(9.2, 5.2), dpi=110)
    fig.patch.set_facecolor(BG)
    ax.set_facecolor(BG)
    span = float(t[-1] - t[0]) if len(t) > 1 else 1.0
    tdiv = _nice(span / 10)
    vdiv, centre = scope_scale(t, [v for _, v in traces], measure_from)
    for i, (n, v) in enumerate(traces):
        c = CHANNEL_COLORS[i % len(CHANNEL_COLORS)]
        m = metrics.tran_metrics(t, v, measure_from)
        f = m.get("freq_hz", 0.0)
        readout = f"CH{i + 1} {n}: Vpp {fmt_si(m['vpp'], 'V')}, mean {fmt_si(m['vmean'], 'V')}"
        if f and f > 0:
            readout += f", {fmt_si(f, 'Hz')}"
        ax.plot(t, v, color=c, linewidth=1.3, label=readout)
    ax.set_xlim(t[0], t[0] + 10 * tdiv)
    ax.set_ylim(centre - 4 * vdiv, centre + 4 * vdiv)
    ax.set_xticks([t[0] + k * tdiv for k in range(11)])
    ax.set_yticks([centre + k * vdiv for k in range(-4, 5)])
    ax.grid(True, color=GRID, linewidth=0.7)
    ax.tick_params(colors=FG, labelsize=8)
    for s in ax.spines.values():
        s.set_color(GRID)
    ax.set_xlabel(f"time ({fmt_si(tdiv, 's')}/div)", color=FG)
    ax.set_ylabel(f"volts ({fmt_si(vdiv, 'V')}/div, centre {fmt_si(centre, 'V')})", color=FG)
    ax.set_title(title, color=FG, fontsize=11)
    if traces:
        leg = ax.legend(loc="upper right", fontsize=8, facecolor=BG, edgecolor=GRID)
        for text in leg.get_texts():
            text.set_color(FG)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, facecolor=BG)
    plt.close(fig)
    return path


def bode_png(out: SimOutput, nodes: list[str], path: Path, title: str, input_node: str | None = None) -> Path:
    f = out.axis
    ref = out.trace(input_node) if input_node else None
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(9.2, 5.6), dpi=110, sharex=True)
    for i, n in enumerate(nodes):
        h = out.trace(n)
        if h is None:
            continue
        h = np.asarray(h)
        if ref is not None:
            h = h / np.where(np.abs(ref) < 1e-30, 1e-30, ref)
        db = 20 * np.log10(np.maximum(np.abs(h), 1e-30))
        ph = metrics.phase_curve(h)  # the same stage reads the same phase whatever the sweep starts at
        m = metrics.ac_metrics(f, h)
        label = f"{n}: peak {fmt_si(m['gain_max_db'], 'dB')} at {fmt_si(m['f_peak_hz'], 'Hz')}"
        if not math.isnan(m["f_3db_hz"]):
            label += f", -3 dB at {fmt_si(m['f_3db_hz'], 'Hz')}"
        a1.semilogx(f, db, linewidth=1.4, label=label, color=CHANNEL_COLORS[i % len(CHANNEL_COLORS)])
        a2.semilogx(f, ph, linewidth=1.2, color=CHANNEL_COLORS[i % len(CHANNEL_COLORS)])
    for a in (a1, a2):
        a.set_facecolor(BG)
        a.grid(True, which="both", color=GRID, linewidth=0.6)
        a.tick_params(colors=FG, labelsize=8)
        for s in a.spines.values():
            s.set_color(GRID)
    fig.patch.set_facecolor(BG)
    a1.set_ylabel("gain (dB)", color=FG)
    a2.set_ylabel("phase (deg)", color=FG)
    a2.set_xlabel("frequency (Hz)", color=FG)
    a1.set_title(title, color=FG, fontsize=11)
    leg = a1.legend(loc="lower left", fontsize=8, facecolor=BG, edgecolor=GRID)
    for text in leg.get_texts():
        text.set_color(FG)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, facecolor=BG)
    plt.close(fig)
    return path
