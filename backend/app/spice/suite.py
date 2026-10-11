"""The standard simulation set for one design: AC sweep, transient at f0 with amp_min / amp_max, transients
at each reject frequency with amp_max (``tran_rej``: does an interferer trip the detector?), operating point,
and the SPEC 9.4 measurements derived from them. Monte Carlo, the tool surface and the demo share it.
"""

from __future__ import annotations

import asyncio
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from typing import Literal

from app.circuits.compiler import with_context
from app.domain.design import Design, Measurement, Stimulus
from app.domain.errors import SimError
from app.domain.requirement import RequirementCard
from app.spice import measure
from app.spice.runner import (
    AC_F_START_HZ,
    AC_F_STOP_HZ,
    ACResult,
    OPResult,
    TranResult,
    arun_ac,
    arun_op,
    arun_tran,
)

__all__ = [
    "ALL_ANALYSES",
    "Analysis",
    "Suite",
    "ac_measurements",
    "ac_sweep",
    "find",
    "measurements_from_suite",
    "op_measurements",
    "run_suite",
    "standard_measurements",
    "stimulus_for",
    "tran_measurements",
]

Analysis = Literal["ac", "tran_min", "tran_max", "tran_rej", "op"]
ALL_ANALYSES: tuple[Analysis, ...] = ("ac", "tran_min", "tran_max", "tran_rej", "op")
AMP_LABELS: dict[str, str] = {"tran_min": "min", "tran_max": "max"}


@dataclass
class Suite:
    ac: ACResult | None = None
    #: "min" / "max" -> transient at f0; "rej<f>" (e.g. "rej2500") -> transient at a reject frequency, amp_max
    tran: dict[str, TranResult] = field(default_factory=dict)
    op: OPResult | None = None

    @property
    def sim_ids(self) -> list[str]:
        ids = [r.sim_id for r in (self.ac, self.op) if r is not None]
        ids.extend(r.sim_id for r in self.tran.values())
        return ids


#: the AC sweep covers every frequency a measurement asks for by at least this factor on each side
SWEEP_MARGIN = 2.0


def ac_sweep(requirement: RequirementCard, extra_f_hz: Iterable[float] = ()) -> tuple[float, float]:
    """``(f_start, f_stop)`` of the AC sweep for ``requirement``: the SPEC 9.1 default 100 Hz-20 kHz, widened
    so the target, every reject frequency and ``extra_f_hz`` sit inside it with a factor-2 margin (a card
    with a 50 Hz or 15 kHz interferer is measured, not refused)."""
    freqs = [requirement.target_f0_hz, *requirement.reject_f_hz, *extra_f_hz]
    lo = min(AC_F_START_HZ, min(freqs) / SWEEP_MARGIN)
    hi = max(AC_F_STOP_HZ, max(freqs) * SWEEP_MARGIN)
    return lo, hi


def stimulus_for(requirement: RequirementCard, amp: str, f_hz: float | None = None) -> Stimulus:
    amp_a = requirement.input_signal.amp_min_a if amp == "min" else requirement.input_signal.amp_max_a
    return Stimulus(f_hz=f_hz if f_hz is not None else requirement.target_f0_hz, amp_a=amp_a, kind="sine")


async def run_suite(design: Design, requirement: RequirementCard, analyses: Iterable[Analysis] = ALL_ANALYSES) -> Suite:
    """Run the requested analyses concurrently (each goes through the cache and the sim semaphore).

    A failing analysis raises its own :class:`SimError` (not an ``ExceptionGroup``), after the others have
    finished, so callers (Monte Carlo, the tool surface) can catch ``SimError`` as SPEC 9.1 says. A design
    compiled against another supply / op-amp speed is recompiled against ``requirement`` first
    (:func:`app.circuits.compiler.with_context`), and the AC sweep covers the card's frequencies (:func:`ac_sweep`).
    """
    design = with_context(design, requirement)
    wanted = list(dict.fromkeys(analyses))
    for a in wanted:
        if a not in ALL_ANALYSES:
            raise ValueError(f"unknown analysis {a!r}; choose from {ALL_ANALYSES}")
    keys: list[str] = []
    coros = []
    for a in wanted:
        if a == "ac":
            keys.append("ac")
            coros.append(arun_ac(design, *ac_sweep(requirement)))
        elif a == "op":
            keys.append("op")
            coros.append(arun_op(design))
        elif a == "tran_rej":
            for f_rej in requirement.reject_f_hz:
                keys.append(f"rej{f_rej:g}")
                coros.append(arun_tran(design, stimulus_for(requirement, "max", f_rej)))
        else:
            keys.append(AMP_LABELS[a])
            coros.append(arun_tran(design, stimulus_for(requirement, AMP_LABELS[a])))
    results = await asyncio.gather(*coros, return_exceptions=True)
    errors = [r for r in results if isinstance(r, BaseException)]
    if errors:
        raise next((e for e in errors if isinstance(e, SimError)), errors[0])
    suite = Suite()
    for key, result in zip(keys, results, strict=True):
        if key == "ac":
            suite.ac = result  # type: ignore[assignment]
        elif key == "op":
            suite.op = result  # type: ignore[assignment]
        else:
            suite.tran[key] = result  # type: ignore[assignment]
    return suite


def _opamp_nodes(design: Design) -> list[str]:
    return [s.out_node for s in design.stages if s.template != "peak_det"]


def _bpf_nodes(design: Design) -> list[str]:
    return [s.out_node for s in design.stages if s.template == "mfb_bpf"]


def ac_measurements(
    design: Design, requirement: RequirementCard, ac: ACResult, extra_f_hz: Iterable[float] = ()
) -> list[Measurement]:
    """gain_db at f0, the reject frequencies and ``extra_f_hz``; rejection_db; f0_actual / q_actual per filter."""
    out: list[Measurement] = []
    f0 = requirement.target_f0_hz
    freqs = list(dict.fromkeys([f0, *requirement.reject_f_hz, *extra_f_hz]))
    for node in _opamp_nodes(design):
        for f in freqs:
            out.append(measure.gain_db(ac, node, f))
        for f_rej in requirement.reject_f_hz:
            out.append(measure.rejection_db(ac, node, f_rej, f0))
    for node in _bpf_nodes(design):
        out.append(measure.f0_actual(ac, node))
        out.append(measure.q_actual(ac, node))
    return out


def tran_measurements(design: Design, tr: TranResult, stimulus: Stimulus | None) -> list[Measurement]:
    """vpp / dc at every probe node, clip_fraction / headroom_v at every op-amp output, det_v, settling_s."""
    out: list[Measurement] = []
    for node in design.probe_nodes:
        out.append(measure.vpp(tr, node, stimulus))
        out.append(measure.dc(tr, node, stimulus))
    for node in _opamp_nodes(design):
        out.append(measure.clip_fraction(tr, node, stimulus))
        out.append(measure.headroom_v(tr, node, stimulus))
    if "det_out" in design.probe_nodes:
        out.append(measure.det_v(tr, stimulus))
        out.append(measure.settling_s(tr, "det_out", stimulus))
    return out


def op_measurements(design: Design, op: OPResult) -> list[Measurement]:
    return [measure.dc(op, node) for node in design.probe_nodes]


def measurements_from_suite(design: Design, requirement: RequirementCard, suite: Suite) -> list[Measurement]:
    """Every SPEC 9.4 measurement the suite supports, in a stable order."""
    out: list[Measurement] = []
    if suite.ac is not None:
        out.extend(ac_measurements(design, requirement, suite.ac))
    for label, tr in suite.tran.items():
        stimulus = tr.stimulus if tr.stimulus is not None else stimulus_for(requirement, label)
        out.extend(tran_measurements(design, tr, stimulus))
    if suite.op is not None:
        out.extend(op_measurements(design, suite.op))
    return out


async def standard_measurements(
    design: Design, requirement: RequirementCard, analyses: Iterable[Analysis] = ALL_ANALYSES
) -> list[Measurement]:
    return measurements_from_suite(design, requirement, await run_suite(design, requirement, analyses))


def find(
    measurements: Sequence[Measurement],
    name: str,
    node: str | None = None,
    f_hz: float | None = None,
    amp_a: float | None = None,
    dc_only: bool = False,
) -> Measurement | None:
    """First measurement matching name and (optionally) node, stimulus frequency and amplitude."""
    for m in measurements:
        if m.name != name or (node is not None and m.node != node):
            continue
        if dc_only and m.stimulus is not None:
            continue
        if f_hz is not None and (m.stimulus is None or abs(m.stimulus.f_hz - f_hz) > 1e-6 * max(1.0, f_hz)):
            continue
        if amp_a is not None and (m.stimulus is None or abs(m.stimulus.amp_a - amp_a) > 1e-9 * max(1.0, amp_a)):
            continue
        return m
    return None
