"""M1 demo (SPEC 25): Bode table for the four seeded designs, the 3xMFB-Q5 schematic and a Bode plot.

Run: ``$PY scripts/demo_m1.py`` (about 640 simulations: ~15 s on a cold cache with 10 cores, ~2 s warm; measured
2026-10-09 after the M1 review round 2). Each seed gets the standard suite, a 50-sample Monte Carlo (AC + two
transients per sample = 150 sims) and the two interferer transients (an advisory check). Writes
``docs/screenshots/schematic_3xMFB-Q5.svg`` and ``docs/screenshots/bode_seeds.png``.
"""

from __future__ import annotations

import asyncio
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

from app.circuits.compiler import model_used  # noqa: E402
from app.circuits.drawing import draw_design  # noqa: E402
from app.circuits.seeds import seeded_designs  # noqa: E402
from app.domain.design import Stimulus  # noqa: E402
from app.scenarios.loader import load_requirement  # noqa: E402
from app.spice import measure, runner  # noqa: E402
from app.spice.montecarlo import mc  # noqa: E402
from app.spice.suite import find, measurements_from_suite, run_suite  # noqa: E402

SCREENSHOTS = ROOT / "docs" / "screenshots"
FREQS = (1500.0, 2000.0, 2500.0)
# categorical palette (dataviz skill reference instance, light surface)
SERIES_COLORS = ("#2563EB", "#D97706", "#059669", "#7C3AED")
#: Monte Carlo samples per design in the demo (docs/tuning.md quotes n = 200 on two seeds for the verdicts)
DEMO_MC_SAMPLES = 50


def _fmt(v: float, nd: int = 1) -> str:
    return "n/a" if not np.isfinite(v) else f"{v:.{nd}f}"


async def main() -> None:
    t_start = time.perf_counter()
    req = load_requirement("beacon_2khz")
    designs = seeded_designs(req)
    sig = req.input_signal
    print(f"Requirement: {req.title}: f0 {req.target_f0_hz:g} Hz, reject {req.reject_f_hz} at >= {req.min_rejection_db:g} dB, "
          f"supply {req.supply_v:g} V, photodiode {sig.amp_min_a*1e6:g}-{sig.amp_max_a*1e6:g} uA, detect >= {req.detect_threshold_v:g} V, "
          f"output <= {req.max_output_v:g} V\n")

    suites = await asyncio.gather(*(run_suite(d, req) for d in designs))
    bode: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for d, suite in zip(designs, suites, strict=True):
        ms = measurements_from_suite(d, req, suite)
        ac = suite.ac
        last_bpf = [n for n in d.probe_nodes if n.startswith("bpf")][-1]
        print(f"=== {d.topology_label}  ({d.opamp_count} op-amps, design {d.id}; op-amp model: {model_used(d)})")
        print(f"  {'node':10s}" + "".join(f"{f:>10.0f} Hz" for f in FREQS) + "   rejection 1500 / 2500")
        for node in d.probe_nodes:
            if node == "det_out":
                continue
            gains = [find(ms, "gain_db", node, f_hz=f).value for f in FREQS]
            rej = [find(ms, "rejection_db", node, f_hz=f).value for f in req.reject_f_hz]
            print(f"  {node:10s}" + "".join(f"{g:>11.1f} dB" for g in gains) + f"   {rej[0]:6.1f} / {rej[1]:6.1f} dB")
        for s in d.stages:
            if s.template == "mfb_bpf":
                node = s.out_node
                f0 = find(ms, "f0_actual", node).value
                q = find(ms, "q_actual", node).value
                print(f"  {s.stage_id}: ideal f0 {s.params['f0']:.0f} Hz Q {s.params['Q']:g} gain {s.params['gain']:g} | "
                      f"from kit values f0 {s.actual['f0']:.0f} Hz Q {s.actual['Q']:.2f} gain {s.actual['gain']:.2f} | "
                      f"simulated at {node}: f0 {f0:.0f} Hz, Q {_fmt(q, 2)} (cascade)")
        for label, amp in (("amp_min", sig.amp_min_a), ("amp_max", sig.amp_max_a)):
            det = find(ms, "det_v", f_hz=req.target_f0_hz, amp_a=amp).value
            hr = min(m.value for m in ms if m.name == "headroom_v" and m.stimulus is not None and abs(m.stimulus.amp_a - amp) < 1e-15)
            clip = max(m.value for m in ms if m.name == "clip_fraction" and m.stimulus is not None and abs(m.stimulus.amp_a - amp) < 1e-15)
            vpp = find(ms, "vpp", "gain_out", amp_a=amp).value
            print(f"  {label} ({amp*1e6:g} uA): det_v {det:.3f} V, gain_out vpp {vpp:.2f} V, worst headroom {hr:.2f} V, clip fraction {clip:.2f}")
        summary = await mc(d, req, n=DEMO_MC_SAMPLES, seed=0)
        se = (summary.yield_ * (1 - summary.yield_) / DEMO_MC_SAMPLES) ** 0.5
        print(f"  Monte Carlo ({DEMO_MC_SAMPLES} samples, 5 % R / 10 % C): yield {summary.yield_:.0%} (+-{se:.0%}), "
              f"failures {summary.fail_reasons}")
        for f_rej in req.reject_f_hz:
            stim = Stimulus(f_hz=f_rej, amp_a=sig.amp_max_a)
            det = measure.det_v(await runner.arun_tran(d, stim), stim).value
            print(f"  interferer {f_rej:g} Hz at amp_max: det_v {det:.3f} V (advisory: should stay below {req.detect_threshold_v:g} V)")
        print(f"  rejection at {last_bpf}: {find(ms, 'rejection_db', last_bpf, f_hz=1500).value:.1f} dB @1500, "
              f"{find(ms, 'rejection_db', last_bpf, f_hz=2500).value:.1f} dB @2500\n")
        bode[d.topology_label] = (ac.frequency, measure.response_db(ac, last_bpf))

    SCREENSHOTS.mkdir(parents=True, exist_ok=True)
    svg_path = SCREENSHOTS / "schematic_3xMFB-Q5.svg"
    svg_path.write_text(draw_design(designs[0]), encoding="utf-8")

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(9, 5), dpi=120)
    for (label, (f, db)), color in zip(bode.items(), SERIES_COLORS, strict=False):
        ax.semilogx(f, db, color=color, lw=2, label=label)
        i = int(np.argmax(db))
        ax.annotate(label, (f[i], db[i]), textcoords="offset points", xytext=(6, 4), fontsize=8, color="#374151")
    for fr in req.reject_f_hz:
        ax.axvline(fr, color="#9CA3AF", lw=1, ls=":")
    ax.axvline(req.target_f0_hz, color="#9CA3AF", lw=1, ls="--")
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("Gain of the filter chain relative to tia_out (dB)")
    ax.set_title("Seeded designs: last filter output, AC sweep")
    ax.set_xlim(500, 8000)
    ax.set_ylim(-40, 30)
    ax.grid(True, which="both", color="#E5E7EB", lw=0.6)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.legend(frameon=False, fontsize=9)
    fig.tight_layout()
    png_path = SCREENSHOTS / "bode_seeds.png"
    fig.savefig(png_path)
    print(f"wrote {svg_path.relative_to(ROOT)} and {png_path.relative_to(ROOT)}")
    print(f"sims: {runner.SIM_COUNTER.ngspice} run, {runner.SIM_COUNTER.cached} from cache; {time.perf_counter() - t_start:.1f} s total")


if __name__ == "__main__":
    asyncio.run(main())
