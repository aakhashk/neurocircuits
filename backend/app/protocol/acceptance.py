"""Acceptance probes and tolerance bands (SPEC 12.1): what the user measures after building the chosen
design, the bands those readings must fall in, and the comparison that either verifies the build or
starts phase 2 with a ``Mismatch`` event.

Bands are ``mean +- BAND_SIGMAS * sigma`` of the nominal prediction with the SPEC 12.3 bench noise added
(predictors return the raw Monte Carlo spread). Only the SPEC 12.1 readings are compared: ``det_v`` on the
detector probe (``det_out`` at f0 / amp_min, read as DC and reported relative to ``vref = supply_v / 2``) and
``vpp`` on every stage-output probe; the other reading of a probe is recorded but not judged.

"Build verified" needs every acceptance probe measured, banded and within its band; a probe that could not
be checked (unreachable, no reading entered, a reading the user did not confirm, no prediction) leaves the
build unverified (an ``Error``), it never verifies it. SPEC 18: a result whose ``confirmed_by_user`` is False
does not count.

The two drivers move the SPEC 17.1 stepper: :func:`issue_build_sheet` emits ``PhaseStarted("build")`` and
:func:`run_acceptance` ``PhaseStarted("test")``.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Mapping, Sequence
from typing import Literal

from pydantic import BaseModel, Field

from app.domain.build_sheet import BuildSheet, ExpectedReading
from app.domain.debug import ProbeOption, ProbeRequest, ProbeResult, make_probe_key
from app.domain.design import Design, Measurement, Prediction, Stimulus
from app.domain.errors import ProbeUnreachable, SimError
from app.domain.requirement import RequirementCard
from app.domain.steps import Mismatch
from app.protocol.common import error, finite_result, probe_instructions, record_result
from app.protocol.information import is_informative, with_measurement_noise
from app.protocol.interfaces import BatchPredictor, Bench, EventSink

log = logging.getLogger(__name__)

BAND_SIGMAS = 3.0
DET_NODE = "det_out"


class Band(BaseModel):
    """``mean +- k sigma`` on both readings of one probe."""

    prediction: Prediction = Field(description="nominal prediction with bench noise included")
    k: float = BAND_SIGMAS

    @property
    def vpp(self) -> tuple[float, float]:
        p = self.prediction
        return (p.vpp_mean - self.k * p.vpp_sigma, p.vpp_mean + self.k * p.vpp_sigma)

    @property
    def dc(self) -> tuple[float, float]:
        p = self.prediction
        return (p.dc_mean - self.k * p.dc_sigma, p.dc_mean + self.k * p.dc_sigma)

    def contains_vpp(self, value: float) -> bool:
        lo, hi = self.vpp
        return lo <= value <= hi

    def contains_dc(self, value: float) -> bool:
        lo, hi = self.dc
        return lo <= value <= hi


class AcceptanceResult(BaseModel):
    probes: list[ProbeRequest]
    results: dict[str, ProbeResult] = Field(default_factory=dict, description="probe request id -> result")
    bands: dict[str, Band] = Field(default_factory=dict, description="probe key -> band")
    mismatches: list[Mismatch] = Field(default_factory=list)
    unchecked: list[str] = Field(
        default_factory=list, description="probe keys that could not be compared (no reading, band or access)"
    )
    measurements: list[Measurement] = Field(default_factory=list)
    expected: list[ExpectedReading] = Field(default_factory=list, description="rows for the build sheet")

    @property
    def verified(self) -> bool:
        """SPEC 12.1: every acceptance probe measured, banded and within its band."""
        return bool(self.probes) and not self.unchecked and not self.mismatches


def probe_key_for(option: ProbeOption, requirement: RequirementCard) -> str:
    sig = requirement.input_signal
    return make_probe_key(option.node, option.stimulus, sig.amp_min_a, sig.amp_max_a)


def acceptance_probes(
    design: Design, requirement: RequirementCard, pin_hints: Mapping[str, str] | None = None
) -> list[ProbeRequest]:
    """SPEC 12.1: ``det_v`` at f0 / amp_min (read on ``det_out`` as DC), then ``vpp`` at every stage output
    at f0 / amp_max."""
    hints = dict(pin_hints or {})
    f0 = requirement.target_f0_hz
    sig = requirement.input_signal
    weak = Stimulus(f_hz=f0, amp_a=sig.amp_min_a)
    strong = Stimulus(f_hz=f0, amp_a=sig.amp_max_a)
    probes = [
        ProbeRequest(
            option=ProbeOption(node=DET_NODE, stimulus=weak),
            instructions="Detector check with the weakest input.\n"
            + probe_instructions(DET_NODE, weak, requirement, hints.get(DET_NODE, DET_NODE)),
        )
    ]
    for node in design.probe_nodes:
        probes.append(
            ProbeRequest(
                option=ProbeOption(node=node, stimulus=strong),
                instructions=probe_instructions(node, strong, requirement, hints.get(node, node)),
            )
        )
    return probes


def checked_reading(option: ProbeOption, requirement: RequirementCard) -> Literal["vpp", "dc"]:
    """The reading SPEC 12.1 judges on this probe: ``dc`` (as ``det_v``) on the detector probe, else ``vpp``."""
    stimulus = option.stimulus
    detector = (
        option.node == DET_NODE
        and stimulus is not None
        and math.isclose(stimulus.amp_a, requirement.input_signal.amp_min_a, rel_tol=1e-6)
    )
    return "dc" if detector else "vpp"


def _stimulus_key(stimulus: Stimulus | None, requirement: RequirementCard) -> str:
    return probe_key_for(ProbeOption(node="x", stimulus=stimulus), requirement)


async def predict_acceptance(
    design: Design,
    requirement: RequirementCard,
    predictor: BatchPredictor,
    probes: Sequence[ProbeRequest],
    sink: EventSink | None = None,
) -> dict[str, Prediction]:
    """Nominal predictions (bench noise added) per probe key: one predictor call per distinct stimulus. A
    stimulus whose simulation fails (``SimError``) gives those probes no band (an ``Error`` when a sink is
    given), as does a non-finite prediction; it never crashes the check."""
    by_stimulus: dict[str, dict[str, Prediction]] = {}
    out: dict[str, Prediction] = {}
    for probe in probes:
        option = probe.option
        skey = _stimulus_key(option.stimulus, requirement)
        if skey not in by_stimulus:
            try:
                by_stimulus[skey] = await predictor(design, None, option.stimulus)
            except SimError as exc:
                by_stimulus[skey] = {}
                message = f"nominal prediction failed at {skey.split('@', 1)[1]}: {exc}; those probes get no band"
                if sink is not None:
                    error(sink, "acceptance.predict", message)
                else:
                    log.warning(message)
        pred = by_stimulus[skey].get(option.node)
        if is_informative(pred):
            out[probe_key_for(option, requirement)] = with_measurement_noise(pred)  # type: ignore[arg-type]
    return out


def bands(predictions: Mapping[str, Prediction], k: float = BAND_SIGMAS) -> dict[str, Band]:
    """``probe_key -> Band`` from nominal predictions."""
    return {key: Band(prediction=pred, k=k) for key, pred in predictions.items()}


def check(
    probes: Sequence[ProbeRequest],
    results: Mapping[str, ProbeResult],
    bands_by_key: Mapping[str, Band],
    requirement: RequirementCard,
) -> list[Mismatch]:
    """Every SPEC 12.1 reading that fell outside its band (:func:`checked_reading`); the detector's DC is
    reported as ``det_v`` above mid-rail. Probes without a result, band or that reading are skipped here
    (:func:`unchecked_probes` lists them)."""
    vref = requirement.supply_v / 2.0
    out: list[Mismatch] = []
    for probe in probes:
        result = results.get(probe.id)
        if result is None:
            continue
        option = probe.option
        band = bands_by_key.get(probe_key_for(option, requirement))
        if band is None:
            continue
        pred = band.prediction
        which = checked_reading(option, requirement)
        if which == "vpp" and result.vpp is not None and not band.contains_vpp(result.vpp):
            out.append(
                Mismatch(
                    name="vpp",
                    node=option.node,
                    stimulus=option.stimulus,
                    predicted_mean=pred.vpp_mean,
                    predicted_sigma=pred.vpp_sigma,
                    measured=result.vpp,
                    unit="V",
                )
            )
        if which == "dc" and result.dc is not None and not band.contains_dc(result.dc):
            out.append(
                Mismatch(
                    name="det_v",
                    node=option.node,
                    stimulus=option.stimulus,
                    predicted_mean=pred.dc_mean - vref,
                    predicted_sigma=pred.dc_sigma,
                    measured=result.dc - vref,
                    unit="V",
                )
            )
    return out


def unchecked_probes(
    probes: Sequence[ProbeRequest],
    results: Mapping[str, ProbeResult],
    bands_by_key: Mapping[str, Band],
    requirement: RequirementCard,
) -> list[str]:
    """Probe keys that could not be judged: not measured, no band, or the SPEC 12.1 reading missing."""
    out: list[str] = []
    for probe in probes:
        key = probe_key_for(probe.option, requirement)
        result = results.get(probe.id)
        reading = None if result is None else getattr(result, checked_reading(probe.option, requirement))
        if reading is None or key not in bands_by_key:
            out.append(key)
    return out


def expected_readings(
    probes: Sequence[ProbeRequest], bands_by_key: Mapping[str, Band], requirement: RequirementCard
) -> list[ExpectedReading]:
    """Build-sheet rows (SPEC 17.2): the detector probe as ``det_v`` above mid-rail, the rest as ``vpp``."""
    vref = requirement.supply_v / 2.0
    rows: list[ExpectedReading] = []
    for probe in probes:
        option = probe.option
        key = probe_key_for(option, requirement)
        band = bands_by_key.get(key)
        if band is None:
            continue
        pred = band.prediction
        if checked_reading(option, requirement) == "dc":
            lo, hi = band.dc
            rows.append(
                ExpectedReading(
                    name="det_v",
                    node=option.node,
                    stimulus=option.stimulus,
                    mean=pred.dc_mean - vref,
                    sigma=pred.dc_sigma,
                    lo=lo - vref,
                    hi=hi - vref,
                    probe_key=key,
                )
            )
        else:
            lo, hi = band.vpp
            rows.append(
                ExpectedReading(
                    name="vpp",
                    node=option.node,
                    stimulus=option.stimulus,
                    mean=pred.vpp_mean,
                    sigma=pred.vpp_sigma,
                    lo=lo,
                    hi=hi,
                    probe_key=key,
                )
            )
    return rows


async def run_acceptance(
    design: Design,
    requirement: RequirementCard,
    *,
    predictor: BatchPredictor,
    bench: Bench,
    sink: EventSink,
    pin_hints: Mapping[str, str] | None = None,
    note: str = "Build verified: every acceptance probe is within its band",
) -> AcceptanceResult:
    """Measure every acceptance probe through the bench and compare (SPEC 12.1).

    Emits ``PhaseStarted("test")``, ``MeasurementRecorded`` per confirmed reading, then ``Mismatch`` (phase 2
    should start) when a reading is out of band, ``Resolved(verified=True)`` ("Build verified") when every
    probe was checked and is in band, and an ``Error`` naming the probes that could not be checked otherwise
    (also next to a ``Mismatch``). Pass the result to ``run_phase2(acceptance=...)``: its readings are
    evidence there.
    """
    sink.emit("PhaseStarted", {"phase": "test"})
    probes = acceptance_probes(design, requirement, pin_hints)
    predictions = await predict_acceptance(design, requirement, predictor, probes, sink)
    bands_by_key = bands(predictions)
    results: dict[str, ProbeResult] = {}
    measurements: list[Measurement] = []
    for probe in probes:
        key = probe_key_for(probe.option, requirement)
        try:
            result = await bench.measure(probe)
        except ProbeUnreachable as exc:
            error(sink, "acceptance", f"acceptance probe {key} skipped: {exc}", probe_key=key)
            continue
        if not result.confirmed_by_user:
            error(sink, "acceptance", f"the reading for {key} was not confirmed; it does not count (SPEC 18)", probe_key=key)
            continue
        result = finite_result(sink, result, "acceptance", probe_key=key)
        results[probe.id] = result
        measurements.extend(record_result(sink, probe, result))
    mismatches = check(probes, results, bands_by_key, requirement)
    unchecked = unchecked_probes(probes, results, bands_by_key, requirement)
    outcome = AcceptanceResult(
        probes=probes,
        results=results,
        bands=bands_by_key,
        mismatches=mismatches,
        unchecked=unchecked,
        measurements=measurements,
        expected=expected_readings(probes, bands_by_key, requirement),
    )
    if mismatches:
        sink.emit("Mismatch", {"mismatches": mismatches})
    if outcome.verified:
        sink.emit("Resolved", {"verified": True, "measurements": measurements, "note": note})
    elif unchecked:
        error(
            sink,
            "acceptance",
            f"the build cannot be verified: {len(unchecked)} acceptance probe(s) could not be checked "
            f"({', '.join(unchecked)})",
            unchecked=unchecked,
        )
    return outcome


async def issue_build_sheet(
    design: Design,
    requirement: RequirementCard,
    *,
    predictor: BatchPredictor,
    sink: EventSink,
    pin_hints: Mapping[str, str] | None = None,
    schematic_path: str | None = None,
    model_used: str = "",
) -> BuildSheet:
    """SPEC 11.2 / 17.4 / 21: the build sheet for the decided design (component rows, probe map, expected
    acceptance readings with their bands), emitted as ``BuildSheetIssued`` after ``PhaseStarted("build")``.
    The orchestrator calls it right after ``DesignDecided`` with the decision's (amended) requirement card."""
    sink.emit("PhaseStarted", {"phase": "build"})
    probes = acceptance_probes(design, requirement, pin_hints)
    bands_by_key = bands(await predict_acceptance(design, requirement, predictor, probes, sink))
    hints = dict(pin_hints or {})
    sheet = BuildSheet.from_design(
        design,
        probe_map={node: hints.get(node, node) for node in design.probe_nodes},
        expected=expected_readings(probes, bands_by_key, requirement),
        schematic_path=schematic_path,
        model_used=model_used,
    )
    sink.emit("BuildSheetIssued", {"build_sheet": sheet})
    return sheet
