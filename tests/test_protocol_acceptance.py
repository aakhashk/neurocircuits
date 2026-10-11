"""acceptance.py: probes, bands, check and the build-verification driver (SPEC 12.1)."""

from __future__ import annotations

import pytest
from app.domain import FaultMutation, Prediction, ProbeResult, SimError
from app.protocol import acceptance as acc
from app.scenarios.loader import load_requirement
from fakes import FakeBench, FakeSink, TableBench, ToyPredictor, build_topology, fake_inject

F01 = FaultMutation(op="scale", factor=0.1, target="bpf3.R2")


async def test_acceptance_probes_follow_spec_12_1():
    design = await build_topology("3xMFB-Q5")
    req = load_requirement("beacon_2khz")
    probes = acc.acceptance_probes(design, req, pin_hints={"det_out": "U2 pin 1"})
    keys = [acc.probe_key_for(p.option, req) for p in probes]
    assert keys[0] == "det_out@2000Hz/min" and keys[1:] == [f"{n}@2000Hz/max" for n in design.probe_nodes]
    assert "weakest" in probes[0].instructions and "U2 pin 1" in probes[0].instructions and "DC" in probes[0].instructions
    assert "Vpp" in probes[1].instructions


async def test_bands_and_check_report_vpp_dc_and_det_v():
    design = await build_topology("2xMFB-Q3")
    req = load_requirement("beacon_2khz")
    probes = acc.acceptance_probes(design, req)
    predictions = await acc.predict_acceptance(design, req, ToyPredictor(), probes)
    assert set(predictions) == {acc.probe_key_for(p.option, req) for p in probes}
    bands = acc.bands(predictions)
    band = bands["gain_out@2000Hz/max"]
    lo, hi = band.vpp
    assert lo < band.prediction.vpp_mean < hi and band.contains_vpp(band.prediction.vpp_mean) and not band.contains_vpp(hi + 1)
    dlo, dhi = band.dc
    assert band.contains_dc(1.65) and not band.contains_dc(dhi + 0.5)
    gain = next(p for p in probes if p.option.node == "gain_out")
    det = probes[0]
    results = {
        gain.id: ProbeResult(request_id=gain.id, vpp=0.1, dc=1.65, source="manual"),
        det.id: ProbeResult(request_id=det.id, dc=0.2, source="manual"),
        "unknown": ProbeResult(request_id="unknown", vpp=9.0, source="manual"),
    }
    mismatches = acc.check(probes, results, bands, req)
    assert [(m.name, m.node) for m in mismatches] == [("det_v", "det_out"), ("vpp", "gain_out")]
    det_v = mismatches[0]
    assert det_v.measured == pytest.approx(0.2 - 1.65) and det_v.predicted_mean == pytest.approx(bands["det_out@2000Hz/min"].prediction.dc_mean - 1.65)
    # only the SPEC 12.1 reading is judged: a dc on a stage output, or a vpp on the detector probe, is not
    results2 = {
        gain.id: ProbeResult(request_id=gain.id, vpp=band.prediction.vpp_mean, dc=3.0, source="manual"),
        det.id: ProbeResult(request_id=det.id, vpp=9.0, dc=bands["det_out@2000Hz/min"].prediction.dc_mean, source="manual"),
    }
    assert acc.check(probes, results2, bands, req) == []
    assert acc.check(probes, results2, {}, req) == []
    unchecked = acc.unchecked_probes(probes, results2, bands, req)
    assert "gain_out@2000Hz/max" not in unchecked and "det_out@2000Hz/min" not in unchecked and len(unchecked) == len(probes) - 2
    assert acc.unchecked_probes(probes, {gain.id: ProbeResult(request_id=gain.id, dc=1.6, source="manual")}, bands, req)[-1] == "det_out@2000Hz/max"
    assert len(acc.unchecked_probes(probes, results2, {}, req)) == len(probes)
    rows = acc.expected_readings(probes, bands, req)
    assert rows[0].name == "det_v" and rows[0].probe_key == "det_out@2000Hz/min" and rows[0].lo <= rows[0].mean <= rows[0].hi
    assert {r.name for r in rows[1:]} == {"vpp"} and len(rows) == len(probes)
    assert acc.expected_readings(probes, {}, req) == []


async def test_run_acceptance_verifies_a_good_build_and_flags_a_bad_one():
    design = await build_topology("3xMFB-Q5")
    req = load_requirement("beacon_2khz")
    sink = FakeSink()
    good = await acc.run_acceptance(design, req, predictor=ToyPredictor(), bench=FakeBench(design), sink=sink)
    assert good.verified and not good.mismatches and len(good.expected) == len(good.probes)
    assert sink.events[0].kind == "PhaseStarted" and sink.events[0].payload == {"phase": "test"}
    assert sink.kinds[-1] == "Resolved" and sink.of("Resolved")[0]["verified"] and "Build verified" in sink.of("Resolved")[0]["note"]
    assert sink.count("MeasurementRecorded") == 2 * len(good.probes)

    sink = FakeSink()
    bad = await acc.run_acceptance(design, req, predictor=ToyPredictor(), bench=FakeBench(fake_inject(design, F01, "F01")), sink=sink)
    assert not bad.verified and {m.node for m in bad.mismatches} >= {"bpf3_out", "gain_out"}
    assert sink.kinds[-1] == "Mismatch" and len(sink.of("Mismatch")[0]["mismatches"]) == len(bad.mismatches)

    sink = FakeSink()
    all_keys = {acc.probe_key_for(p.option, req) for p in good.probes}
    none = await acc.run_acceptance(design, req, predictor=ToyPredictor(), bench=FakeBench(design, unreachable=all_keys), sink=sink)
    assert not none.verified and not none.results and sink.kinds[-1] == "Error"
    assert any("cannot be verified" in e["message"] for e in sink.of("Error"))

    # one probe out of reach: the rest in band is not enough to verify the build
    sink = FakeSink()
    one = await acc.run_acceptance(design, req, predictor=ToyPredictor(), bench=FakeBench(design, unreachable={"gain_out@2000Hz/max"}), sink=sink)
    assert not one.verified and one.unchecked == ["gain_out@2000Hz/max"] and not sink.of("Resolved")


async def test_no_readings_or_no_bands_never_verify():
    """Review case: a blank intake row or a predictor missing nodes must not skip debugging."""
    design = await build_topology("3xMFB-Q5")
    req = load_requirement("beacon_2khz")
    sink = FakeSink()
    blank = await acc.run_acceptance(design, req, predictor=ToyPredictor(), bench=TableBench((None, None)), sink=sink)
    assert not blank.verified and not sink.of("Resolved") and len(blank.unchecked) == len(blank.probes)

    async def empty(design, mutation, stimulus):
        return {}

    sink = FakeSink()
    faulty = FakeBench(fake_inject(design, FaultMutation(op="scale", factor=0.1, target="bpf3.R2")))
    nobands = await acc.run_acceptance(design, req, predictor=empty, bench=faulty, sink=sink)
    assert not nobands.verified and not nobands.bands and not sink.of("Resolved")
    assert any("cannot be verified" in e["message"] for e in sink.of("Error"))


async def test_simulation_failure_does_not_crash_acceptance():
    design = await build_topology("2xMFB-Q3")
    req = load_requirement("beacon_2khz")

    async def dying(design, mutation, stimulus):
        raise SimError("ngspice died")

    sink = FakeSink()
    result = await acc.run_acceptance(design, req, predictor=dying, bench=FakeBench(design), sink=sink)
    assert not result.verified and not result.bands
    assert any(e["where"] == "acceptance.predict" and "ngspice died" in e["message"] for e in sink.of("Error"))
    assert await acc.predict_acceptance(design, req, dying, acc.acceptance_probes(design, req)) == {}


async def test_issue_build_sheet():
    design = await build_topology("2xMFB-Q3")
    req = load_requirement("beacon_2khz")
    sink = FakeSink()
    sheet = await acc.issue_build_sheet(design, req, predictor=ToyPredictor(), sink=sink, pin_hints={"bpf1_out": "U1 pin 7"})
    issued = sink.of("BuildSheetIssued")
    assert len(issued) == 1 and issued[0]["build_sheet"]["design_id"] == design.id
    assert sink.kinds[:2] == ["PhaseStarted", "BuildSheetIssued"] and sink.first("PhaseStarted") == {"phase": "build"}
    assert sheet.probe_map["bpf1_out"] == "U1 pin 7" and sheet.probe_map["tia_out"] == "tia_out"
    assert len(sheet.expected) == len(acc.acceptance_probes(design, req)) and sheet.expected[0].name == "det_v"
    assert sheet.opamp_count == design.opamp_count and sheet.rows


async def test_predict_acceptance_skips_nodes_the_predictor_does_not_return():
    design = await build_topology("2xMFB-Q3")
    req = load_requirement("beacon_2khz")

    async def partial(design, mutation, stimulus):
        return {"tia_out": Prediction(vpp_mean=0.2, vpp_sigma=0.01, dc_mean=1.65, dc_sigma=0.01)}

    predictions = await acc.predict_acceptance(design, req, partial, acc.acceptance_probes(design, req))
    assert list(predictions) == ["tia_out@2000Hz/max"]
    assert predictions["tia_out@2000Hz/max"].vpp_sigma > 0.01  # bench noise added once by the protocol


async def test_unconfirmed_readings_never_count():
    """SPEC 18: numbers count only after the Confirm click; the protocol enforces it too."""
    design = await build_topology("3xMFB-Q5")
    req = load_requirement("beacon_2khz")

    class Unconfirmed(FakeBench):
        async def measure(self, request):
            return (await super().measure(request)).model_copy(update={"confirmed_by_user": False})

    sink = FakeSink()
    result = await acc.run_acceptance(design, req, predictor=ToyPredictor(), bench=Unconfirmed(design), sink=sink)
    assert not result.verified and not result.results and not sink.of("MeasurementRecorded") and not sink.of("Resolved")
    assert any("not confirmed" in e["message"] for e in sink.of("Error"))
