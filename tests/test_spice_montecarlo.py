"""Monte Carlo (SPEC 9.3): determinism, summary shape, the default spec, stage attribution, sim failures, the
card it is judged by."""

from __future__ import annotations

from functools import cache

import pytest
from app.circuits.compiler import design_from_specs
from app.circuits.seeds import seeded_designs
from app.domain.design import McSummary, Measurement, Stimulus
from app.domain.errors import SimError
from app.domain.requirement import ConstraintPatch, apply_patch
from app.domain.steps import StageSpec
from app.scenarios.loader import load_requirement
from app.spice import montecarlo, runner, suite
from app.spice.montecarlo import SpecVerdict, default_spec_fn, mc, mc_sync, sample_designs
from app.spice.predict import make_predictor
from app.spice.suite import find
from ulid import ULID

pytestmark = pytest.mark.spice


@pytest.fixture(autouse=True, scope="module")
def _shared_cache(tmp_path_factory):
    runner.set_cache_dir(tmp_path_factory.getbasetemp() / "simcache")


@cache
def _req():
    return load_requirement("beacon_2khz")


@cache
def _seed(i: int):
    return seeded_designs(_req())[i]


def _body(netlist: str) -> str:
    return netlist.split("\n", 1)[1]  # without the title line (it carries the id)


def test_sampling_is_deterministic_within_tolerance_and_uses_ulids():
    d = _seed(1)
    a = sample_designs(d, 4, 0.05, 0.10, seed=3)
    b = sample_designs(d, 4, 0.05, 0.10, seed=3)
    c = sample_designs(d, 4, 0.05, 0.10, seed=4)
    assert [_body(s.netlist) for s in a] == [_body(s.netlist) for s in b]
    assert [_body(s.netlist) for s in a] != [_body(s.netlist) for s in c]
    ids = [s.id for s in a + b]
    assert len(set(ids)) == 8 and all(str(ULID.from_str(i)) == i for i in ids)  # CLAUDE.md: ids are ULIDs
    for s in a:
        assert s.parent_id == d.id and s.id != d.id and s.is_compiled and s.overrides == {}
        for st in s.stages:
            nominal = d.stage(st.stage_id)
            for comp in st.components:
                ref = next(x for x in nominal.components if x.role == comp.role)
                tol = 0.05 if comp.kind == "R" else 0.10 if comp.kind == "C" else 0.0
                assert abs(comp.value - ref.value) <= tol * ref.value * (1 + 1e-9)
            if st.template == "mfb_bpf":
                assert st.actual["f0"] != nominal.actual["f0"]
    # the nominal design is untouched
    assert d.stages[1].components[0].value == seeded_designs(_req())[1].stages[1].components[0].value
    assert a[0].netlist != a[1].netlist


async def test_mc_summary_shape_and_determinism():
    d = _seed(0)
    s1 = await mc(d, _req(), n=6, seed=11)
    s2 = await mc(d, _req(), n=6, seed=11)
    assert isinstance(s1, McSummary) and s1.model_dump() == s2.model_dump()
    assert s1.n == 6 and s1.seed == 11 and 0.0 <= s1.yield_ <= 1.0 and s1.sim_failures == 0
    assert set(s1.f0_actual_samples) == {"bpf1", "bpf2", "bpf3"} and all(len(v) == 6 for v in s1.f0_actual_samples.values())
    assert set(s1.histograms) == {"bpf1", "bpf2", "bpf3"} and sum(s1.histograms["bpf1"].counts) == 6
    assert len(s1.histograms["bpf1"].edges) == len(s1.histograms["bpf1"].counts) + 1
    assert "bpf1_out@2000Hz/max" in s1.vpp_samples and "det_out@2000Hz/min" in s1.dc_samples
    assert not any("2500Hz" in k for k in s1.vpp_samples)  # the hard constraints need no interferer transients
    assert len(s1.vpp_samples["gain_out@2000Hz/max"]) == 6
    # det_v keyed by probe key like vpp / dc: one value per sample and stimulus, never mixed
    assert set(s1.notes["det_v_samples"]) == {"det_out@2000Hz/min", "det_out@2000Hz/max"}
    assert all(len(v) == 6 for v in s1.notes["det_v_samples"].values())
    assert s1.notes["simulated"] == 6 and s1.notes["passed"] + sum(s1.fails_by_stage.values()) == 6
    assert sum(s1.notes["fails_by_check_node"].values()) == sum(s1.fails_by_stage.values())
    assert s1.model_dump(mode="json")["yield"] == s1.yield_
    assert (await mc(d, _req(), n=6, seed=12)).model_dump() != s1.model_dump()


def _m(name, node, value, f=None, amp=None):
    stim = Stimulus(f_hz=f, amp_a=amp if amp is not None else 0.0) if f is not None else None
    return Measurement(name=name, node=node, stimulus=stim, value=value, unit="", source="sim")


def _good(req):
    f0 = req.target_f0_hz
    amin, amax = req.input_signal.amp_min_a, req.input_signal.amp_max_a
    return [
        _m("rejection_db", "bpf2_out", req.min_rejection_db + 5, f=req.reject_f_hz[0]),
        _m("rejection_db", "bpf2_out", req.min_rejection_db + 5, f=req.reject_f_hz[1]),
        _m("clip_fraction", "gain_out", 0.0, f=f0, amp=amax),
        _m("headroom_v", "gain_out", 0.5, f=f0, amp=amax),
        _m("det_v", "det_out", req.detect_threshold_v + 0.2, f=f0, amp=amin),
        _m("det_v", "det_out", 0.0, f=req.reject_f_hz[0], amp=amax),
        _m("det_v", "det_out", 0.0, f=req.reject_f_hz[1], amp=amax),
    ]


def test_default_spec_fn_reads_the_hard_constraints():
    req = _req()
    spec = default_spec_fn(req)
    f0 = req.target_f0_hz
    amin, amax = req.input_signal.amp_min_a, req.input_signal.amp_max_a
    good = _good(req)
    v = spec(good)
    assert isinstance(v, SpecVerdict) and v.passed and v.failed_stage is None and v.reasons == [] and v.advisories == []
    bad = list(good)
    bad[1] = _m("rejection_db", "bpf2_out", req.min_rejection_db - 1, f=req.reject_f_hz[1])
    v = spec(bad)
    assert not v.passed and v.reasons == [f"rejection below {req.min_rejection_db:g} dB at 2500 Hz"]
    # measured on the last filter, but the culprit is left to Monte Carlo (the most detuned filter)
    assert v.measured_at == "bpf2" and v.failed_stage is None
    assert "2500 Hz" in v.details[0] and f"{req.min_rejection_db - 1:.2f}" in v.details[0]  # values live in details
    bad = list(good)
    bad[2] = _m("clip_fraction", "gain_out", 0.5, f=f0, amp=amax)
    bad[3] = _m("headroom_v", "gain_out", 0.05, f=f0, amp=amax)
    v = spec(bad)
    assert not v.passed and v.failed_stage == "gain" and v.measured_at == "gain" and len(v.reasons) == 2
    bad = list(good)
    bad[4] = _m("det_v", "det_out", req.detect_threshold_v - 0.01, f=f0, amp=amin)
    v = spec(bad)
    assert not v.passed and v.measured_at == "det" and v.failed_stage is None
    # the interferer check is advisory (not one of SPEC 10's hard constraints): reported, never failing
    bad = list(good)
    bad[6] = _m("det_v", "det_out", req.detect_threshold_v + 0.01, f=req.reject_f_hz[1], amp=amax)
    v = spec(bad)
    assert v.passed and v.reasons == []
    assert v.advisories == [f"2500 Hz interferer trips the {req.detect_threshold_v:g} V threshold at amp_max (steady state)"]
    assert find(good, "det_v", f_hz=f0, amp_a=amin) is good[4] and find(good, "vpp") is None


def test_swing_is_read_from_the_f0_transient_whatever_the_order():
    """A clipping f0 transient must fail even when the interferer transients (also at amp_max) come first."""
    req = _req()
    f0, amax = req.target_f0_hz, req.input_signal.amp_max_a
    good = _good(req)
    rej_first = [
        _m("clip_fraction", "gain_out", 0.0, f=req.reject_f_hz[1], amp=amax),
        _m("headroom_v", "gain_out", 1.2, f=req.reject_f_hz[1], amp=amax),
        *[m for m in good if m.name not in ("clip_fraction", "headroom_v")],
        _m("clip_fraction", "gain_out", 0.4, f=f0, amp=amax),
        _m("headroom_v", "gain_out", 0.03, f=f0, amp=amax),
    ]
    v = default_spec_fn(req)(rej_first)
    assert not v.passed and "gain_out clips at amp_max" in v.reasons


def test_missing_measurements_fail_instead_of_passing():
    """A design is never credited with what it did not measure (no filter, no detector, no swing reading)."""
    req = _req()
    spec = default_spec_fn(req)
    good = _good(req)
    no_det = [m for m in good if m.name != "det_v"]
    v = spec(no_det)
    assert not v.passed and v.reasons == ["no detector reading at amp_min"]  # the interferer is only advisory
    no_rej = [m for m in good if m.name != "rejection_db"]
    assert "no filter output to measure rejection on" in spec(no_rej).reasons
    no_swing = [m for m in good if m.name not in ("headroom_v", "clip_fraction")]
    assert "output swing not measured at amp_max" in spec(no_swing).reasons
    # with the design, every op-amp output must carry its reading and filters are found by template
    v = default_spec_fn(req, _seed(1))(good)  # 2xMFB-Q3: bpf2 is its last filter, so rejection is found
    assert not v.passed and "tia_out swing not measured at amp_max" in v.reasons
    assert not any(r.startswith("rejection") for r in v.reasons)
    v = default_spec_fn(req, _seed(0))(good)  # 3xMFB-Q5: the last filter is bpf3, which good[] never measured
    assert "rejection at 1500 Hz not measured" in v.reasons and v.failed_stage == "bpf3"


async def test_a_design_without_a_filter_gets_no_free_yield():
    req = _req()
    flat = design_from_specs(
        [
            StageSpec(stage_id="tia", template="tia", params={"rf": 47e3}),
            StageSpec(stage_id="gain", template="gain", params={"gain": 3.0}),
            StageSpec(stage_id="det", template="peak_det", params={"tau_s": 0.01}),
        ],
        req,
    )
    s = await mc(flat, req, n=3, seed=0)
    assert s.yield_ == 0.0
    assert s.fail_reasons.get(f"rejection below {req.min_rejection_db:g} dB at 2500 Hz") == 3


async def test_mc_satisfies_the_protocols_monte_carlo_seam_positionally():
    """``app.protocol.interfaces.MonteCarlo`` calls ``monte_carlo(design, requirement, n)``."""
    s = await mc(_seed(3), _req(), 3)
    assert isinstance(s, McSummary) and s.n == 3 and s.notes["simulated"] == 3


def test_bool_spec_fn_and_sync_wrapper_attribute_failures():
    s = mc_sync(_seed(1), _req(), spec_fn=lambda ms: False, n=3, seed=0)
    assert s.yield_ == 0.0 and sum(s.fails_by_stage.values()) == 3
    assert set(s.fails_by_stage) <= {"bpf1", "bpf2"}  # the most detuned filter of each sample
    assert s.fail_reasons == {"spec failed": 3}
    s = mc_sync(_seed(1), _req(), spec_fn=lambda ms: True, n=2, seed=0, analyses=("ac",))
    assert s.yield_ == 1.0 and s.vpp_samples == {} and s.f0_actual_samples["bpf1"]


async def test_failures_are_blamed_on_the_detuned_filter_not_the_measuring_node():
    """2xMFB-Q3's rejection is measured on bpf2_out, but bpf1 drifts as often: both are named culprits, and
    where the failing check was measured is kept separately."""
    s = await mc(_seed(1), _req(), n=12, seed=0)
    assert set(s.fails_by_stage) <= {"bpf1", "bpf2"} and len(s.fails_by_stage) == 2, s.fails_by_stage
    assert s.notes["fails_by_check_node"].get("bpf2", 0) >= sum(s.fails_by_stage.values()) - 2
    assert "det" not in s.fails_by_stage  # a detector reading never blames the detector for a filter's drift


async def test_interferer_advisory_is_reported_when_its_transients_run():
    s = await mc(_seed(1), _req(), n=3, seed=0, analyses=("ac", "tran_min", "tran_max", "tran_rej"))
    assert len(s.notes["det_v_samples"]["det_out@2500Hz/max"]) == 3
    assert "det_out@1500Hz/max" in s.notes["det_v_samples"] and "gain_out@2500Hz/max" in s.vpp_samples
    plain = await mc(_seed(1), _req(), n=3, seed=0)
    assert plain.yield_ == s.yield_  # advisory: the interferer never changes the yield
    thr = _req().detect_threshold_v
    assert s.notes["advisories"].get(f"2500 Hz interferer trips the {thr:g} V threshold at amp_max (steady state)") == 3


async def test_samples_are_compiled_against_the_card_they_are_judged_by():
    """A part_limit amendment (slower op-amp) or a supply change reaches designs compiled before it (SPEC 13)."""
    req = _req()
    d = _seed(3)
    slow = apply_patch(req, ConstraintPatch(opamp_gbw_hz=2e4))
    samples = sample_designs(d, 2, 0.05, 0.10, seed=0, context=slow)
    assert all("GBW=20000" in x.netlist and "GBW=1e+06" not in x.netlist for x in samples)
    assert "GBW=1e+06" in sample_designs(d, 1, 0.05, 0.10, seed=0)[0].netlist  # no context: the deck's own
    fast_mc = await mc(d, req, n=3, seed=1, analyses=("ac",), spec_fn=lambda ms: True)
    slow_mc = await mc(d, slow, n=3, seed=1, analyses=("ac",), spec_fn=lambda ms: True)
    assert slow_mc.f0_actual_samples["bpf1"] != fast_mc.f0_actual_samples["bpf1"]
    assert slow_mc.notes["nominal_stage_f0"]["bpf1"] < 0.97 * fast_mc.notes["nominal_stage_f0"]["bpf1"]
    low = req.model_copy(update={"supply_v": 2.5})
    s_fast = await suite.run_suite(d, req, ("tran_max",))
    s_low = await suite.run_suite(d, low, ("tran_max",))
    assert abs(s_low.tran["max"].v("vref").mean() - 1.25) < 1e-6 and abs(s_fast.tran["max"].v("vref").mean() - 1.65) < 1e-6
    stim = suite.stimulus_for(req, "max")
    p_fast = await make_predictor(req, n_mc=1)(d, None, stim)
    p_slow = await make_predictor(slow, n_mc=1)(d, None, stim)
    assert p_slow["gain_out"].vpp_mean < 0.9 * p_fast["gain_out"].vpp_mean


async def test_a_card_frequency_outside_the_default_sweep_is_measured(monkeypatch):
    """The AC sweep covers the card's frequencies; a measurement error in one sample is counted, not raised."""
    req = _req().model_copy(update={"reject_f_hz": [1500.0, 30000.0]})
    s = await mc(_seed(3), req, n=2, seed=0, analyses=("ac",))
    assert s.sim_failures == 0 and s.notes["simulated"] == 2
    real = montecarlo.measurements_from_suite
    calls = {"n": 0}

    def flaky(design, requirement, suite_):
        calls["n"] += 1
        if calls["n"] == 1:
            raise ValueError("40000 Hz is outside the swept range 100-20000 Hz")
        return real(design, requirement, suite_)

    monkeypatch.setattr(montecarlo, "measurements_from_suite", flaky)
    s = await mc(_seed(3), _req(), n=3, seed=5, analyses=("ac",))
    assert s.sim_failures == 1 and s.notes["simulated"] == 2


async def test_fail_reasons_are_counted_per_reason_not_per_value():
    s = await mc(_seed(1), _req(), n=8, seed=0)  # 2xMFB-Q3: fails rejection at 2500 Hz in most samples
    key = f"rejection below {_req().min_rejection_db:g} dB at 2500 Hz"
    assert s.fail_reasons.get(key, 0) >= 4
    assert len(s.fail_reasons) <= 6  # fixed templates, not one bucket per measured value
    assert s.notes["fail_examples"] and any("dB at 2500 Hz" in e for e in s.notes["fail_examples"])


async def test_stage_f0_samples_are_each_stages_own_centre_frequency():
    """2xMFB-stagger: bpf2's own centre (~2.1 kHz) is not the cascade peak at bpf2_out (~2.0 kHz)."""
    d = _seed(2)
    s = await mc(d, _req(), n=4, seed=0, analyses=("ac",), spec_fn=lambda ms: True)
    nominal = s.notes["nominal_stage_f0"]
    assert nominal["bpf2"] > 1.05 * nominal["bpf1"]  # the stagger is visible per stage
    assert nominal["bpf2"] == pytest.approx(d.stage("bpf2").actual["f0"], rel=0.03)
    mean2 = sum(s.f0_actual_samples["bpf2"]) / 4
    assert mean2 == pytest.approx(nominal["bpf2"], rel=0.08)


async def test_one_failing_sample_is_counted_not_raised(monkeypatch):
    """run_suite raises a plain SimError (not an ExceptionGroup), so mc drops the sample and counts it."""
    real = suite.arun_ac
    calls = {"n": 0}

    async def fail_second(design, *args, **kwargs):
        calls["n"] += 1
        if calls["n"] == 3:  # one AC sweep per sample: fail exactly one of them
            raise SimError("ngspice timed out")
        return await real(design, *args, **kwargs)

    monkeypatch.setattr(suite, "arun_ac", fail_second)
    s = await mc(_seed(0), _req(), n=4, seed=21)
    assert s.sim_failures == 1 and s.notes["simulated"] == 3 and s.n == 4


async def test_run_suite_raises_the_sim_error_itself(monkeypatch):
    async def boom(*args, **kwargs):
        raise SimError("no convergence")

    monkeypatch.setattr(suite, "arun_tran", boom)
    with pytest.raises(SimError, match="no convergence"):
        await suite.run_suite(_seed(0), _req())
