"""The protocol's seeded designs (SPEC 8.2 topology menu, labels from CLAUDE.md).

Sizing heuristic (docs/tuning.md):

- The detector needs an amplitude of about ``L = (detect_threshold_v + V_diode) * (1 + ripple)`` at the gain
  stage output with ``amp_min``, and nothing may swing above ``max_output_v`` with ``amp_max``, i.e. an
  amplitude of at most ``U = max_output_v - supply/2`` on any op-amp output.
- Where to put the chain in that window depends on how its gain at f0 spreads with part tolerances, and
  the spread differs by topology: three detuned Q 5 stages only ever lose gain at f0 (skewed down), a
  staggered pair can gain when one stage drifts towards f0 (skewed up). :func:`chain_spread` draws
  :data:`SIZING_DRAWS` tolerance samples of the filters (design equations only, no SPICE, fixed seed) plus
  the TIA and gain resistors, and :func:`place_chain` picks the nominal amplitude ``A_min`` at amp_min that
  keeps the most draws inside ``L <= A_min * k`` and ``A_min * k * amp_max / amp_min <= U`` (the middle of
  the best plateau). ``G_total = A_min / amp_min``. Without a spread (``size_chain(..., spread=None)``) the
  older rule applies: ``A_max = U / (1 + TOP_MARGIN)``, or the geometric centre when that misses ``L``.
- The filters are solved first; their realised gains are evaluated *at the target f0* (``K_bpf``, a
  staggered stage is detuned from it). The gain stage always carries at least :data:`GAIN_MIN` (3): a
  follower gain stage would make every gain-stage fault (``gain.Rf`` / ``gain.Rg`` open, short, swapped,
  ``gain.vref``, ``gain.opamp``) indistinguishable from a good board, and with ``gain = 2`` the ``Rf`` /
  ``Rg`` swap would be a no-op (both 10 kΩ). The TIA takes the rest, without any filter output exceeding
  ``U`` at ``amp_max``:
  ``Rf = min(G_total / (K_bpf * GAIN_MIN), U / (amp_max * K_peak), TIA_MAX_V / amp_max)`` with ``K_peak`` the
  largest cumulative gain along the filter chain (at least 1), clamped to 10 kΩ-1 MΩ and rounded to the kit;
  the ``TIA_MAX_V`` (0.15 V) cap keeps the first stage small. The gain stage carries the remainder:
  ``G = G_total / (Rf_kit * K_bpf)``. Both are kit values (E12 steps of ~20 %), so the TIA ``Rf`` is chosen
  among the kit values next to the ideal one together with the gain stage's realised ``1 + Rf/Rg``, to land
  the product closest to ``G_total``. ``1xMFB-Q8+gain`` (one unity-gain filter) therefore gets the high
  gain SPEC 8.2 describes.
- The filters can never clip by construction, so an infeasible window shows up as a detect failure (or,
  with tolerances, as a yield failure): the council then has something to argue about.

``V_diode`` is 0.30 V (1N4148 at the few-µA peak current of a 1 MΩ || 10 nF detector at 0.45 V amplitude,
measured in docs/tuning.md); the ripple allowance is 5 % (tau 10 ms at 2 kHz).
"""

from __future__ import annotations

import bisect
import math
from collections.abc import Sequence

import numpy as np

from app.circuits.compiler import design_from_specs
from app.circuits.equations import mfb_gain_at, mfb_inverse_unequal, nearest_available
from app.circuits.templates import get_template
from app.domain.design import Design, StageInstance
from app.domain.requirement import RequirementCard
from app.domain.steps import StageSpec

__all__ = [
    "DET_TAU_S",
    "DIODE_DROP_V",
    "SEED_TOPOLOGIES",
    "TIA_CF_F",
    "chain_spread",
    "chain_window",
    "place_chain",
    "seed_specs",
    "seeded_designs",
    "size_chain",
]

#: 1N4148 forward drop at the few-µA peak current of the detector (docs/tuning.md)
DIODE_DROP_V = 0.30
RIPPLE_FRACTION = 0.05
#: keep the amp_max amplitude this far below the headroom limit (upward gain spread of 5 % / 10 % parts)
TOP_MARGIN = 0.12
DET_TAU_S = 0.01
#: TIA compensation capacitor (docs/prototype_chain.cir, verified): well above the optimum
#: sqrt(Cpd / (2 pi Rf GBW)) of a few pF, so the TIA is flat and ringing-free at 2 kHz
TIA_CF_F = 22e-12
RF_MIN, RF_MAX = 10e3, 1e6
GAIN_MAX = 100.0
#: the gain stage is a real stage (module notes): its faults must be visible on every seed
GAIN_MIN = 3.0
#: largest tia_out amplitude at amp_max: the first stage stays well inside the rails and the gain stage
#: keeps a job (SPEC 8.2 ``1xMFB-Q8+gain`` is the one with the high gain stage)
TIA_MAX_V = 0.15
#: tolerance draws for the placement of each chain in its window (equations only; deterministic seed)
SIZING_DRAWS = 400
SIZING_SEED = 2412
#: the nominal design itself stays this far inside the window (it must pass every hard constraint)
NOMINAL_MARGIN = 0.08

SEED_TOPOLOGIES: tuple[str, ...] = ("3xMFB-Q5", "2xMFB-Q3", "2xMFB-stagger", "1xMFB-Q8+gain")

#: (f0 multiplier, Q, gain) per filter stage, SPEC 8.2
_MENU: dict[str, list[tuple[float, float, float]]] = {
    "3xMFB-Q5": [(1.0, 5.0, 2.0)] * 3,
    "2xMFB-Q3": [(1.0, 3.0, 3.0)] * 2,
    "2xMFB-stagger": [(0.97, 4.0, 2.0), (1.03, 4.0, 2.0)],
    "1xMFB-Q8+gain": [(1.0, 8.0, 1.0)],
}


def chain_window(requirement: RequirementCard) -> tuple[float, float]:
    """``(L, U)``: the amplitude the detector needs at amp_min and the largest amplitude allowed at amp_max."""
    low = (requirement.detect_threshold_v + DIODE_DROP_V) * (1 + RIPPLE_FRACTION)
    high = requirement.max_output_v - requirement.supply_v / 2
    if high <= 0:
        high = requirement.supply_v / 2
    return low, high


def chain_spread(
    requirement: RequirementCard,
    bpf_stages: Sequence[StageInstance],
    gain: float = GAIN_MIN,
    draws: int = SIZING_DRAWS,
    seed: int = SIZING_SEED,
) -> list[float]:
    """Relative chain gain at f0 (draw / nominal) for ``draws`` tolerance samples of the filter parts, the TIA
    ``Rf`` and the gain stage's ``Rf`` / ``Rg`` (uniform within the card's tolerances; equations only)."""
    rng = np.random.default_rng(seed)
    tol_r, tol_c, f = requirement.tolerance_r, requirement.tolerance_c, requirement.target_f0_hz

    def chain(parts: list[dict[str, float]]) -> float:
        k = 1.0
        for p in parts:
            f0, q, g = mfb_inverse_unequal(p["R1"], p["R2"], p["R3"], p["C1"], p["C2"])
            k *= mfb_gain_at(f, f0, q, g)
        return k

    nominal_parts = [{c.role: c.value for c in s.components} for s in bpf_stages]
    nominal = chain(nominal_parts) if nominal_parts else 1.0
    out: list[float] = []
    for _ in range(draws):
        parts = [
            {role: v * (1 + rng.uniform(-(tol_c if role.startswith("C") else tol_r), tol_c if role.startswith("C") else tol_r))
             for role, v in p.items()}
            for p in nominal_parts
        ]  # fmt: skip
        k = chain(parts) / nominal if parts else 1.0
        rf = 1 + rng.uniform(-tol_r, tol_r)
        mf, mg = 1 + rng.uniform(-tol_r, tol_r), 1 + rng.uniform(-tol_r, tol_r)
        out.append(k * rf * (1 + (gain - 1) * mf / mg) / gain)
    return out


def place_chain(low: float, high: float, ratio: float, spread: Sequence[float]) -> float:
    """Nominal amplitude at amp_min (``A_min``) that keeps the most spread draws ``k`` inside the window
    ``low <= A_min * k`` and ``A_min * k / ratio <= high`` (``ratio = amp_min / amp_max``); the geometric
    middle of the best plateau. The nominal design (``k = 1``) itself stays :data:`NOMINAL_MARGIN` inside the
    window. Falls back to the geometric centre when the window is too narrow for that or no draw fits."""
    ks = np.asarray([k for k in spread if k > 0], dtype=float)
    centre = math.sqrt(low * high * ratio)
    a_lo, a_hi = low * (1 + NOMINAL_MARGIN), high * ratio / (1 + NOMINAL_MARGIN)
    if ks.size == 0 or a_lo >= a_hi:
        return centre
    grid = np.geomspace(a_lo, a_hi, 801)
    counts = np.array([np.count_nonzero((a * ks >= low) & (a * ks / ratio <= high)) for a in grid])
    if counts.max() == 0:
        return centre
    best = np.flatnonzero(counts == counts.max())
    return float(math.sqrt(grid[best[0]] * grid[best[-1]]))


def _gain_realised(requirement: RequirementCard, gain: float) -> float:
    template = get_template("gain")
    return template.actual_params(template.solve({"gain": gain}, requirement.available_values))["gain"]


def size_chain(
    requirement: RequirementCard, bpf_gains: list[float], spread: Sequence[float] | None = None
) -> tuple[float, float, dict[str, float]]:
    """``(Rf_kit, gain_stage_gain, details)`` for a chain whose filters realise ``bpf_gains`` at f0
    (module docstring); ``spread`` from :func:`chain_spread` places the chain in its window."""
    sig = requirement.input_signal
    low, high = chain_window(requirement)
    ratio = sig.amp_min_a / sig.amp_max_a
    if spread is not None:
        a_min = place_chain(low, high, ratio, spread)
    else:
        a_min = high / (1 + TOP_MARGIN) * ratio
        if a_min < low:  # window too narrow for the current range: centre the miss
            a_min = math.sqrt(low * high * ratio)
    g_total = a_min / sig.amp_min_a
    k_bpf = math.prod(bpf_gains) if bpf_gains else 1.0
    k_peak = 1.0
    running = 1.0
    for g in bpf_gains:
        running *= g
        k_peak = max(k_peak, running)
    rf_ideal = min(g_total / (k_bpf * GAIN_MIN), high / (sig.amp_max_a * k_peak), TIA_MAX_V / sig.amp_max_a)
    rf_ideal = min(max(rf_ideal, RF_MIN), RF_MAX)
    kit = sorted(float(r) for r in requirement.available_values.resistors)
    rf0 = nearest_available(rf_ideal, kit)
    i = bisect.bisect_left(kit, rf0)
    # the kit Rf next to the ideal one whose product with the realised gain stage lands closest to G_total
    best: tuple[float, float, float] | None = None
    for rf in kit[max(0, i - 1) : i + 2]:
        if not (RF_MIN <= rf <= RF_MAX) or rf > rf_ideal * 1.25:
            continue
        gain = round(min(max(g_total / (rf * k_bpf), 1.0), GAIN_MAX), 3)
        if gain < GAIN_MIN * 0.9 and rf != rf0:
            continue
        err = abs(rf * k_bpf * _gain_realised(requirement, gain) - g_total) / g_total
        if best is None or err < best[0]:
            best = (err, rf, gain)
    if best is None:
        best = (0.0, rf0, round(min(max(g_total / (rf0 * k_bpf), 1.0), GAIN_MAX), 3))
    _, rf, gain = best
    details = {"L": low, "U": high, "A_min_target": a_min, "G_total": g_total, "K_bpf": k_bpf, "K_peak": k_peak, "rf_ideal": rf_ideal}
    return rf, gain, details


def _bpf_specs(requirement: RequirementCard, label: str) -> list[StageSpec]:
    f0 = requirement.target_f0_hz
    return [
        StageSpec(stage_id=f"bpf{i}", template="mfb_bpf", params={"f0": f0 * mult, "Q": q, "gain": g})
        for i, (mult, q, g) in enumerate(_MENU[label], start=1)
    ]


def seed_specs(requirement: RequirementCard, label: str) -> list[StageSpec]:
    """Stage specs for one menu entry; the TIA and gain stage are sized after the filters are solved."""
    if label not in _MENU:
        raise KeyError(f"unknown seed topology {label!r}; choose one of {SEED_TOPOLOGIES}")
    bpfs = _bpf_specs(requirement, label)
    probe = design_from_specs(
        [StageSpec(stage_id="tia", template="tia", params={"rf": RF_MIN, "cf": TIA_CF_F}), *bpfs],
        requirement,
        topology_label=label,
    )
    # each filter's realised gain *at the target f0* (a staggered stage is detuned from it)
    bpf_stages = [s for s in probe.stages if s.template == "mfb_bpf"]
    bpf_gains = [mfb_gain_at(requirement.target_f0_hz, s.actual["f0"], s.actual["Q"], s.actual["gain"]) for s in bpf_stages]
    rf, gain, _ = size_chain(requirement, bpf_gains, chain_spread(requirement, bpf_stages))
    return [
        StageSpec(stage_id="tia", template="tia", params={"rf": rf, "cf": TIA_CF_F}),
        *bpfs,
        StageSpec(stage_id="gain", template="gain", params={"gain": gain}),
        StageSpec(stage_id="det", template="peak_det", params={"tau_s": DET_TAU_S}),
    ]


def seeded_designs(requirement: RequirementCard) -> list[Design]:
    """The four SPEC 8.2 designs, compiled, in menu order."""
    return [design_from_specs(seed_specs(requirement, label), requirement, topology_label=label) for label in SEED_TOPOLOGIES]
