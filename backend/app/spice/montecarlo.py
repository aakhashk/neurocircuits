"""Monte Carlo (SPEC 9.3): sample every R and C uniformly within tolerance, compile each sample against the
requirement card it is judged by, run the needed analyses concurrently through the async runner, apply
``spec_fn`` and summarise.

Deterministic for a seed: sample ``i`` draws its component values from ``numpy.random.default_rng([seed, i])``
in a fixed order, and results are collected by sample index. Sampling and summarising run in a worker thread
(``asyncio.to_thread``) so a 500-sample run never stalls the event loop (CLAUDE.md).

Samples are compiled against the card passed to :func:`mc` (its supply and op-amp speed), not the context the
design was first compiled with, so a ``part_limit`` or supply amendment reaches every design (SPEC 13).

``f0_actual_samples`` / ``histograms`` hold each filter stage's *own* centre frequency per sample (the peak of
``|V(bpfN_out) / V(previous stage out)|``), not the cascade peak at that node. ``fails_by_stage`` names the
**culprit** of a failed sample: for a failure the filters cause (rejection, or the detector missing the weakest
beacon) the filter stage that is most detuned by that same measure; for a swing failure the stage whose output
clips. ``notes["fails_by_check_node"]`` counts where the first failing check was *measured* (the last filter
output, ``det``, ``gain`` ...).
"""

from __future__ import annotations

import asyncio
import logging
import math
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field

import numpy as np

from app.circuits.compiler import CompileContext, recompile, with_context
from app.circuits.templates import get_template
from app.config import get_settings
from app.domain.debug import make_probe_key
from app.domain.design import Design, Histogram, McSummary, Measurement
from app.domain.errors import SimError
from app.domain.ids import new_id, utc_now
from app.domain.requirement import RequirementCard
from app.spice import measure
from app.spice.runner import arun_ac
from app.spice.suite import Analysis, Suite, ac_sweep, find, measurements_from_suite, run_suite, stimulus_for

__all__ = [
    "FILTER_TEMPLATES",
    "MC_ANALYSES",
    "SpecFn",
    "SpecVerdict",
    "default_spec_fn",
    "mc",
    "mc_sync",
    "sample_designs",
]

log = logging.getLogger(__name__)
#: the analyses the hard constraints need (AC for rejection, transients at f0 for swing and detection); add
#: ``"tran_rej"`` to also report the interferer advisory
MC_ANALYSES: tuple[Analysis, ...] = ("ac", "tran_min", "tran_max")
CLIP_FRACTION_MAX = 0.02
HIST_BINS = 10
FILTER_TEMPLATES: frozenset[str] = frozenset({"mfb_bpf", "sk_bpf"})
#: how many example failure details (with measured values) the summary keeps in ``notes``
FAIL_EXAMPLES = 10


@dataclass
class SpecVerdict:
    """``reasons`` are fixed plain-English templates (no measured values) so that ``McSummary.fail_reasons``
    counts samples per reason; ``details`` carry the values for the same failures.

    ``failed_stage`` is the culprit when the check itself knows it (a clipping output); ``None`` lets Monte
    Carlo name the most detuned filter (rejection, detection). ``measured_at`` is the stage whose output the
    first failing check read. ``advisories`` are checks reported but never failing the sample (the
    interferer check, which is not one of SPEC 10's hard constraints)."""

    passed: bool
    failed_stage: str | None = None
    reasons: list[str] = field(default_factory=list)
    details: list[str] = field(default_factory=list)
    measured_at: str | None = None
    advisories: list[str] = field(default_factory=list)
    advisory_details: list[str] = field(default_factory=list)


SpecFn = Callable[[Sequence[Measurement]], "bool | SpecVerdict"]


# --- sampling ------------------------------------------------------------------------------------------------


def sample_designs(
    design: Design,
    n: int,
    tol_r: float,
    tol_c: float,
    seed: int = 0,
    context: RequirementCard | CompileContext | None = None,
) -> list[Design]:
    """``n`` recompiled copies of ``design`` with every R / C drawn uniformly within ±tolerance.

    Sample ``i`` is reproducible on its own: the generator is seeded with ``(seed, i)``. Every copy gets a
    fresh ULID (CLAUDE.md) with ``parent_id`` = ``design.id``; the cache key ignores ids, so the same draw
    of the same circuit is still a cache hit. ``context`` (a card or a :class:`CompileContext`) is what the
    samples are compiled against; ``None`` keeps the context recorded in the design's deck.
    """
    if n < 1:
        raise ValueError("n must be >= 1")
    if not design.is_compiled:
        raise SimError("design has an empty netlist; compile it before Monte Carlo")
    ctx = CompileContext.from_requirement(context) if isinstance(context, RequirementCard) else context
    out: list[Design] = []
    for i in range(n):
        rng = np.random.default_rng([seed, i])
        sample = design.model_copy(deep=True, update={"parent_id": design.id, "id": new_id(), "created_at": utc_now()})
        for stage in sample.stages:
            for c in stage.components:
                tol = tol_r if c.kind == "R" else tol_c if c.kind == "C" else 0.0
                if tol > 0 and c.value > 0:
                    c.value = float(c.value * (1 + rng.uniform(-tol, tol)))
            stage.actual = get_template(stage.template).actual_params(stage.components)
        recompile(sample, context=ctx)
        out.append(sample)
    return out


# --- default spec (the hard constraints) ---------------------------------------------------------------------


def _layout(design: Design | None, measurements: Sequence[Measurement]) -> tuple[str | None, list[str], str | None]:
    """``(rejection node, op-amp output nodes, detector node)``. From the design's templates when given;
    otherwise from the CLAUDE.md node names present in ``measurements``."""
    if design is not None:
        filters = [s.out_node for s in design.stages if s.template in FILTER_TEMPLATES]
        opamps = [s.out_node for s in design.stages if s.template != "peak_det"]
        dets = [s.out_node for s in design.stages if s.template == "peak_det"]
        rej = filters[-1] if filters else (opamps[-1] if opamps else None)
        return rej, opamps, (dets[-1] if dets else None)
    rej_nodes = sorted({m.node for m in measurements if m.name == "rejection_db" and m.node})
    filters = sorted((n for n in rej_nodes if n.startswith("bpf")), key=lambda n: (len(n), n))
    rej = filters[-1] if filters else ("gain_out" if "gain_out" in rej_nodes else (rej_nodes[-1] if rej_nodes else None))
    opamps = sorted({m.node for m in measurements if m.name in ("headroom_v", "clip_fraction") and m.node})
    return rej, opamps, "det_out"


def _stage_of(node: str | None) -> str:
    return (node or "design").removesuffix("_out")


def default_spec_fn(requirement: RequirementCard, design: Design | None = None) -> SpecFn:
    """The hard constraints (SPEC 7.1 / 10) as a ``spec_fn``. A required measurement that is missing fails
    the sample (a design is never credited with what it did not measure):

    - ``rejection_db >= min_rejection_db`` at every reject frequency on the last filter output (by template
      when ``design`` is given; a design without a filter is judged on its last op-amp output);
    - ``clip_fraction <= 0.02`` and ``headroom_v >= supply - max_output_v`` (the signals are centred on
      ``vref = supply / 2``, so "no clipping below ``max_output_v``" reads as that distance from either rail)
      on every op-amp output, from the transient at f0 with amp_max;
    - ``det_v >= detect_threshold_v`` at f0 / amp_min (the weakest beacon trips the threshold detector).

    Advisory only (reported in ``SpecVerdict.advisories``, never failing a sample): when the interferer
    transients were run (``tran_rej``), ``det_v`` at each reject frequency with amp_max should stay below
    the threshold in steady state (SPEC 0's chain ends in "peak detector -> threshold", but SPEC 10's hard
    constraints do not include it).

    Rejection and detection failures leave ``failed_stage`` empty so Monte Carlo blames the most detuned
    filter; a swing failure names the stage whose output clips.
    """
    f0 = requirement.target_f0_hz
    amp_min = requirement.input_signal.amp_min_a
    amp_max = requirement.input_signal.amp_max_a
    min_headroom = requirement.supply_v - requirement.max_output_v
    min_rej = requirement.min_rejection_db
    thr = requirement.detect_threshold_v

    def spec(measurements: Sequence[Measurement]) -> SpecVerdict:
        v = SpecVerdict(passed=True)
        first = True

        def fail(reason: str, detail: str, measured_at: str | None, culprit: str | None) -> None:
            nonlocal first
            v.reasons.append(reason)
            v.details.append(detail)
            if first:
                v.measured_at = _stage_of(measured_at)
                v.failed_stage = culprit
                first = False

        rej_node, opamp_nodes, det_node = _layout(design, measurements)
        if rej_node is None:
            fail("no filter output to measure rejection on", "the design has no op-amp output", None, "design")
        else:
            for f_rej in requirement.reject_f_hz:
                m = find(measurements, "rejection_db", rej_node, f_hz=f_rej)
                if m is None:
                    fail(
                        f"rejection at {f_rej:g} Hz not measured",
                        f"no rejection_db at {rej_node} for {f_rej:g} Hz",
                        rej_node,
                        _stage_of(rej_node),
                    )
                elif not (m.value >= min_rej):
                    fail(
                        f"rejection below {min_rej:g} dB at {f_rej:g} Hz",
                        f"{rej_node}: rejection {m.value:.2f} dB at {f_rej:g} Hz",
                        rej_node,
                        None,
                    )
        for node in opamp_nodes:
            clip = find(measurements, "clip_fraction", node, f_hz=f0, amp_a=amp_max)
            head = find(measurements, "headroom_v", node, f_hz=f0, amp_a=amp_max)
            if clip is None or head is None:
                fail(f"{node} swing not measured at amp_max", f"{node}: no clip_fraction / headroom_v at amp_max", node, _stage_of(node))
                continue
            if clip.value > CLIP_FRACTION_MAX:
                fail(f"{node} clips at amp_max", f"{node}: clipped {clip.value:.1%} of the time at amp_max", node, _stage_of(node))
            if head.value < min_headroom:
                fail(
                    f"{node} closer than {min_headroom:.2f} V to a rail at amp_max",
                    f"{node}: {head.value:.3f} V from a rail at amp_max",
                    node,
                    _stage_of(node),
                )
        if not opamp_nodes:
            fail("output swing not measured at amp_max", "no op-amp output carries headroom_v at amp_max", None, "design")
        m = find(measurements, "det_v", det_node, f_hz=f0, amp_a=amp_min) if det_node else None
        if m is None:
            fail("no detector reading at amp_min", "det_v at f0 / amp_min was not measured (no detector stage?)", "det", "det")
        elif not (m.value >= thr):
            fail(f"det_v below {thr:g} V at amp_min", f"det_v {m.value:.3f} V at f0 / amp_min", "det", None)
        for f_rej in requirement.reject_f_hz:
            m = find(measurements, "det_v", det_node, f_hz=f_rej, amp_a=amp_max) if det_node else None
            if m is not None and not (m.value < thr):
                v.advisories.append(f"{f_rej:g} Hz interferer trips the {thr:g} V threshold at amp_max (steady state)")
                v.advisory_details.append(f"det_v {m.value:.3f} V at {f_rej:g} Hz / amp_max")
        v.passed = not v.reasons
        return v

    return spec


# --- the run ---------------------------------------------------------------------------------------------------


def _stage_f0s(design: Design, suite: Suite) -> dict[str, float]:
    """Each filter stage's own centre frequency from the AC sweep (empty without one)."""
    if suite.ac is None:
        return {}
    out: dict[str, float] = {}
    prev = None
    for s in design.stages:
        if s.template in FILTER_TEMPLATES and prev is not None:
            try:
                out[s.stage_id] = measure.stage_f0(suite.ac, s.out_node, prev)
            except SimError:
                pass
        prev = s.out_node
    return out


def _most_detuned(sample: Design, nominal: Design, sample_f0: dict[str, float], nominal_f0: dict[str, float]) -> str | None:
    """The filter stage whose own f0 moved furthest (simulated when both sweeps exist, else from the
    equations: one definition per comparison)."""
    worst: tuple[float, str] | None = None
    for s in sample.stages:
        if s.template not in FILTER_TEMPLATES:
            continue
        if s.stage_id in sample_f0 and s.stage_id in nominal_f0:
            f_nom, f_s = nominal_f0[s.stage_id], sample_f0[s.stage_id]
        else:
            ref = nominal.stage(s.stage_id)
            f_nom = (ref.actual.get("f0") if ref else None) or s.params.get("f0") or 0.0
            f_s = s.actual.get("f0", f_nom)
        if f_nom <= 0:
            continue
        dev = abs(f_s - f_nom) / f_nom
        if worst is None or dev > worst[0]:
            worst = (dev, s.stage_id)
    return worst[1] if worst else None


def _histogram(values: Sequence[float]) -> Histogram:
    finite = [v for v in values if math.isfinite(v)]
    if not finite:
        return Histogram()
    counts, edges = np.histogram(finite, bins=HIST_BINS)
    return Histogram(edges=[float(e) for e in edges], counts=[int(c) for c in counts])


@dataclass
class _SampleResult:
    """What the summary needs from one simulated sample (the waveforms are dropped right away, so a large
    Monte Carlo holds measurements in memory, not every transient)."""

    measurements: list[Measurement]
    stage_f0: dict[str, float]


def _reduce(sample: Design, requirement: RequirementCard, suite: Suite) -> _SampleResult:
    return _SampleResult(measurements_from_suite(sample, requirement, suite), _stage_f0s(sample, suite))


def _bump(counter: dict[str, int], key: str) -> None:
    counter[key] = counter.get(key, 0) + 1


def _summarise(
    design: Design,
    requirement: RequirementCard,
    spec: SpecFn,
    samples: list[Design],
    results: list[_SampleResult | SimError],
    nominal_f0: dict[str, float],
    n: int,
    seed: int,
    tol_r: float,
    tol_c: float,
    wanted: tuple[Analysis, ...],
) -> McSummary:
    passed = 0
    simulated = 0
    fails_by_stage: dict[str, int] = {}
    fails_by_check: dict[str, int] = {}
    fail_reasons: dict[str, int] = {}
    advisories: dict[str, int] = {}
    fail_examples: list[str] = []
    advisory_examples: list[str] = []
    f0_samples: dict[str, list[float]] = {s.stage_id: [] for s in design.stages if s.template in FILTER_TEMPLATES}
    vpp_samples: dict[str, list[float]] = {}
    dc_samples: dict[str, list[float]] = {}
    det_samples: dict[str, list[float]] = {}
    sim_failures = 0
    amp_min, amp_max = requirement.input_signal.amp_min_a, requirement.input_signal.amp_max_a

    for sample, result in zip(samples, results, strict=True):
        if isinstance(result, SimError):
            sim_failures += 1
            continue
        simulated += 1
        ms, stage_f0 = result.measurements, result.stage_f0
        for stage_id, f in stage_f0.items():
            f0_samples.setdefault(stage_id, []).append(f)
        verdict = spec(ms)
        if isinstance(verdict, bool):
            verdict = SpecVerdict(passed=verdict)
        if verdict.passed:
            passed += 1
        else:
            culprit = verdict.failed_stage or _most_detuned(sample, design, stage_f0, nominal_f0) or verdict.measured_at or "design"
            _bump(fails_by_stage, culprit)
            _bump(fails_by_check, verdict.measured_at or culprit)
            for reason in dict.fromkeys(verdict.reasons or ["spec failed"]):
                _bump(fail_reasons, reason)
            for detail in verdict.details:
                if len(fail_examples) < FAIL_EXAMPLES:
                    fail_examples.append(detail)
        for adv in dict.fromkeys(verdict.advisories):
            _bump(advisories, adv)
        for detail in verdict.advisory_details:
            if len(advisory_examples) < FAIL_EXAMPLES:
                advisory_examples.append(detail)
        for m in ms:
            if m.name in ("vpp", "dc", "det_v") and m.node and m.stimulus is not None:
                key = make_probe_key(m.node, m.stimulus, amp_min, amp_max)
                bucket = vpp_samples if m.name == "vpp" else dc_samples if m.name == "dc" else det_samples
                bucket.setdefault(key, []).append(m.value)

    hist = {stage: _histogram(vals) for stage, vals in f0_samples.items() if vals}
    return McSummary(
        yield_=(passed / simulated) if simulated else 0.0,
        n=n,
        seed=seed,
        fails_by_stage=fails_by_stage,
        f0_actual_samples={k: v for k, v in f0_samples.items() if v},
        histograms=hist,
        vpp_samples=vpp_samples,
        dc_samples=dc_samples,
        fail_reasons=fail_reasons,
        sim_failures=sim_failures,
        notes={
            "tol_r": tol_r,
            "tol_c": tol_c,
            "analyses": list(wanted),
            "simulated": simulated,
            "passed": passed,
            "det_v_samples": det_samples,
            "fail_examples": fail_examples,
            "fails_by_check_node": fails_by_check,
            "fails_by_stage_definition": "the culprit: the most detuned filter for rejection / detection failures, "
            "the clipping stage for swing failures",
            "advisories": advisories,
            "advisory_examples": advisory_examples,
            "f0_definition": "each filter stage's own centre frequency: peak of |V(out)/V(previous stage out)|",
            "nominal_stage_f0": nominal_f0,
            "stimulus_max": stimulus_for(requirement, "max").model_dump(),
        },
    )


async def mc(
    design: Design,
    requirement: RequirementCard,
    n: int | None = None,
    spec_fn: SpecFn | None = None,
    tol_r: float | None = None,
    tol_c: float | None = None,
    seed: int = 0,
    analyses: Iterable[Analysis] = MC_ANALYSES,
) -> McSummary:
    """SPEC 9.3. Samples whose simulation (or measurement) fails are dropped (counted in ``sim_failures``);
    the yield is passing / simulated samples, 0 when nothing simulated. ``spec_fn`` defaults to
    ``default_spec_fn(requirement, design)``. Samples are compiled against ``requirement`` (supply, op-amp
    speed), whatever card ``design`` was compiled with.

    The positional order ``(design, requirement, n)`` is ``app.protocol.interfaces.MonteCarlo`` (the card
    as amended mid-run is passed in); everything else is keyword-friendly (docs/decisions.md)."""
    settings = get_settings()
    n = n if n is not None else settings.mc_samples
    tol_r = requirement.tolerance_r if tol_r is None else tol_r
    tol_c = requirement.tolerance_c if tol_c is None else tol_c
    spec = spec_fn or default_spec_fn(requirement, design)
    wanted = tuple(dict.fromkeys(analyses))
    samples = await asyncio.to_thread(sample_designs, design, n, tol_r, tol_c, seed, requirement)

    async def one(sample: Design) -> _SampleResult | SimError:
        try:
            suite = await run_suite(sample, requirement, wanted)
            return await asyncio.to_thread(_reduce, sample, requirement, suite)
        except SimError as exc:
            log.warning("Monte Carlo sample %s failed: %s", sample.id, exc)
            return exc
        except ValueError as exc:  # a measurement outside what was simulated: count it, never crash the run
            log.warning("Monte Carlo sample %s could not be measured: %s", sample.id, exc)
            return SimError(str(exc))

    nominal_f0: dict[str, float] = {}
    if "ac" in wanted:
        try:
            nominal = with_context(design, requirement)
            f_start, f_stop = ac_sweep(requirement)
            nominal_f0 = _stage_f0s(nominal, Suite(ac=await arun_ac(nominal, f_start, f_stop)))
        except SimError as exc:
            log.warning("nominal AC sweep for Monte Carlo attribution failed: %s", exc)
    results = list(await asyncio.gather(*(one(s) for s in samples)))
    return await asyncio.to_thread(
        _summarise, design, requirement, spec, samples, results, nominal_f0, n, seed, tol_r, tol_c, wanted
    )


def mc_sync(*args, **kwargs) -> McSummary:
    """:func:`mc` for scripts and tests without an event loop."""
    return asyncio.run(mc(*args, **kwargs))
