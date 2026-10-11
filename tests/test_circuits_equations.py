"""Design equations (SPEC 8.1) and the SPEC 24.12 acceptance test."""

from __future__ import annotations

import math

import numpy as np
import pytest
from app.circuits.compiler import CompileContext, compile
from app.circuits.equations import (
    E12,
    E24,
    ceil_series_value,
    mfb_inverse,
    mfb_inverse_unequal,
    mfb_resistors,
    nearest_available,
    noninverting_gain,
    noninverting_rf,
    peak_detector_tau,
    relative_error,
    series_values,
    tia_bandwidth_hz,
    tia_gain_v_per_a,
    total_rounding_error,
)
from app.circuits.templates.base import comp, rebind
from app.circuits.templates.tia import min_cf
from app.domain.design import Design, StageInstance
from app.spice import measure, runner

# --- series and rounding -----------------------------------------------------------------------------


def test_ceil_series_value_rounds_up_to_e12():
    assert ceil_series_value(8.23e-12) == pytest.approx(1e-11)
    assert ceil_series_value(2.2e-11) == pytest.approx(2.2e-11)
    assert ceil_series_value(5.64e-12) == pytest.approx(6.8e-12)
    assert ceil_series_value(8.3e-12) == pytest.approx(1e-11)
    with pytest.raises(ValueError):
        ceil_series_value(0.0)


def test_e12_resistors_100_to_1meg():
    vals = series_values("E12", 100, 1e6)
    assert len(vals) == 49 and vals[0] == 100 and vals[-1] == 1_000_000
    assert vals == sorted(vals)
    assert 8200 in vals and 820_000 in vals and 1500 in vals


def test_e24_and_capacitor_decades():
    assert len(E12) == 12 and len(E24) == 24
    e24 = series_values("E24", 1000, 10_000)
    assert len(e24) == 25 and 9100 in e24 and 1100 in e24
    caps = series_values("E12", 1e-9, 1e-7)
    assert caps[0] == 1e-9 and caps[-1] == 1e-7 and 4.7e-9 in caps and 2.2e-8 in caps
    with pytest.raises(ValueError):
        series_values("E96", 1, 10)


def test_nearest_available_and_errors():
    kit = [100, 120, 150, 180, 220]
    assert nearest_available(130, kit) == 120
    assert nearest_available(135, kit) == 120  # relative error: (135-120)/135 < (150-135)/135
    assert nearest_available(1e9, kit) == 220
    assert relative_error(120, 130) == pytest.approx(10 / 130)
    assert relative_error(0, 0) == 0 and math.isinf(relative_error(1, 0))
    assert total_rounding_error([100, 200], [110, 180]) == pytest.approx(0.1 + 0.1)
    with pytest.raises(ValueError):
        nearest_available(1, [])


# --- MFB ------------------------------------------------------------------------------------------------


def test_mfb_equations_match_spec_8_1():
    f0, q, g, c = 2000.0, 5.0, 2.0, 10e-9
    w0 = 2 * math.pi * f0
    r = mfb_resistors(f0, q, g, c)
    assert r.r1 == pytest.approx(q / (w0 * c * g))
    assert r.r2 == pytest.approx(q / (w0 * c * (2 * q * q - g)))
    assert r.r3 == pytest.approx(2 * q / (w0 * c))
    # the prototype deck values (CLAUDE.md): 19.9k / 829 / 79.6k
    assert (round(r.r1), round(r.r2), round(r.r3)) == (19894, 829, 79577)


def test_mfb_inverse_round_trips_and_rejects_bad_params():
    rng = np.random.default_rng(7)
    for _ in range(200):
        f0 = float(rng.uniform(200, 15000))
        q = float(rng.uniform(0.6, 15))
        g = float(rng.uniform(0.1, min(2 * q * q - 0.1, 40)))
        c = float(rng.choice([1e-9, 2.2e-9, 4.7e-9, 1e-8, 2.2e-8]))
        r1, r2, r3 = mfb_resistors(f0, q, g, c)
        f0b, qb, gb = mfb_inverse(r1, r2, r3, c)
        assert f0b == pytest.approx(f0, rel=1e-9)
        assert qb == pytest.approx(q, rel=1e-9)
        assert gb == pytest.approx(g, rel=1e-9)
    with pytest.raises(ValueError):
        mfb_resistors(2000, 1.0, 2.0, 1e-8)  # 2Q^2 = 2 <= gain
    with pytest.raises(ValueError):
        mfb_resistors(0, 5, 2, 1e-8)
    with pytest.raises(ValueError):
        mfb_inverse(1, 1, 0, 1e-8)


def test_unequal_capacitor_inverse():
    """General MFB formulas (C1 junction->out, C2 junction->inverting input); equal C reduces to SPEC 8.1."""
    r1, r2, r3, c = 180e3, 8.2e3, 820e3, 1e-9
    assert mfb_inverse_unequal(r1, r2, r3, c, c) == pytest.approx(mfb_inverse(r1, r2, r3, c))
    f0, q, g = mfb_inverse_unequal(r1, r2, r3, 10e-9, 1e-9)
    w0 = math.sqrt((r1 + r2) / (r1 * r2 * r3 * 10e-9 * 1e-9))
    assert f0 == pytest.approx(w0 / (2 * math.pi))
    assert q == pytest.approx(w0 * r3 * 10e-9 * 1e-9 / 11e-9) and q == pytest.approx(2.94, abs=0.01)
    assert g == pytest.approx(r3 * 1e-9 / (r1 * 11e-9)) and g == pytest.approx(0.414, abs=0.001)
    with pytest.raises(ValueError):
        mfb_inverse_unequal(1, 1, 1, 0, 1e-9)


def test_other_stage_equations():
    assert tia_gain_v_per_a(100e3) == 100e3
    assert tia_bandwidth_hz(100e3, 22e-12) == pytest.approx(1 / (2 * math.pi * 100e3 * 22e-12))
    assert math.isinf(tia_bandwidth_hz(100e3, None))
    assert noninverting_gain(39e3, 10e3) == pytest.approx(4.9)
    assert noninverting_rf(5.0, 10e3) == pytest.approx(40e3)
    assert noninverting_gain(0, 10e3) == 1.0
    with pytest.raises(ValueError):
        noninverting_rf(0.5, 10e3)
    assert peak_detector_tau(1e6, 1e-8) == pytest.approx(0.01)
    with pytest.raises(ValueError):
        peak_detector_tau(0, 1e-8)


# --- SPEC 24.12 ---------------------------------------------------------------------------------------------


def _exact_mfb_design(f0: float, q: float, g: float, c: float, gbw_hz: float = 1e6) -> Design:
    """A TIA + one MFB stage with the *unrounded* resistor values (isolates the equations from the kit). The TIA
    carries the stability capacitor its template would fit (``min_cf``, E12), so it is flat over the sweep and
    the measurement isolates the MFB stage."""
    r1, r2, r3 = mfb_resistors(f0, q, g, c)
    cf = ceil_series_value(min_cf(100e3, gbw_hz))
    tia = StageInstance(
        stage_id="tia",
        template="tia",
        params={"rf": 100e3},
        components=rebind([comp("R", "", "Rf", 100e3, 100e3), comp("C", "", "Cf", cf, cf)], "tia"),
    )
    bpf = StageInstance(
        stage_id="bpf1",
        template="mfb_bpf",
        params={"f0": f0, "Q": q, "gain": g},
        components=rebind(
            [comp("R", "", "R1", r1, r1), comp("R", "", "R2", r2, r2), comp("R", "", "R3", r3, r3), comp("C", "", "C1", c, c), comp("C", "", "C2", c, c)],
            "bpf1",
        ),
    )
    return Design(stages=[tia, bpf], topology_label="1xMFB-exact")


@pytest.mark.spice
def test_spec_24_12_simulated_f0_within_2_percent_of_ideal(tmp_path_factory):
    """SPEC 24.12 tests the *design equations*: 20 random (f0, Q, gain, C) with exact resistors and a
    near-ideal op-amp (GBW 1e8, so the op-amp's speed is not what is measured) land within 2 % in f0 and,
    much tighter, 1 % in Q and gain. The finite-GBW error at the card's 1 MHz is covered by the next test
    and documented in docs/decisions.md."""
    runner.set_cache_dir(tmp_path_factory.getbasetemp() / "simcache")
    rng = np.random.default_rng(2412)
    ctx = CompileContext(supply_v=3.3, opamp_gbw_hz=1e8, f_hz=2000.0, amp_a=1e-6)
    worst = 0.0
    for _ in range(20):
        f0 = float(rng.uniform(500, 8000))
        q = float(rng.uniform(1.0, 10.0))
        g = float(rng.uniform(0.5, min(2 * q * q - 0.5, 10.0)))
        c = float(rng.choice([1e-9, 2.2e-9, 4.7e-9, 1e-8, 2.2e-8]))
        design = _exact_mfb_design(f0, q, g, c, gbw_hz=1e8)
        compile(design, ctx)
        ac = runner.run_ac(design, f_start=100, f_stop=50_000, points_per_decade=400)
        f_meas = measure.stage_f0(ac, "bpf1_out", "tia_out")  # the stage's own response, relative to tia_out
        assert measure.f0_actual(ac, "bpf1_out").value == pytest.approx(f_meas, rel=0.002)  # the TIA is flat
        err = abs(f_meas - f0) / f0
        worst = max(worst, err)
        assert err < 0.02, f"f0={f0:.0f} Q={q:.2f} g={g:.2f} C={c:g}: simulated {f_meas:.0f} Hz ({err:.1%})"
        q_meas = measure.q_actual(ac, "bpf1_out").value
        assert q_meas == pytest.approx(q, rel=0.02), f"Q {q:.2f} -> {q_meas:.2f}"
        g_meas = 10 ** (measure.gain_db(ac, "bpf1_out", f_meas).value / 20)
        assert g_meas == pytest.approx(g, rel=0.01)
    assert worst < 0.02


@pytest.mark.spice
def test_mfb_f0_within_2_percent_at_the_cards_gbw_where_the_template_says_so(tmp_path_factory):
    """At the card's 1 MHz GBW the equations hold to 2 % in f0 wherever GBW / (f0 (1 + 2 Q^2)) >= 10
    (``mfb_bpf.GBW_MARGIN_MIN``; the template warns agents outside that region). Draws span the whole
    params_schema (f0 100 Hz-20 kHz, Q 0.5-20, gain 0.1-50) and keep the ones inside the region."""
    from app.circuits.templates.mfb_bpf import GBW_MARGIN_MIN, gbw_warning

    runner.set_cache_dir(tmp_path_factory.getbasetemp() / "simcache")
    rng = np.random.default_rng(1224)
    ctx = CompileContext(supply_v=3.3, opamp_gbw_hz=1e6, f_hz=2000.0, amp_a=1e-6)
    cases = 0
    while cases < 20:
        f0 = float(np.exp(rng.uniform(np.log(100), np.log(20_000))))
        q = float(rng.uniform(0.5, 20.0))
        g = float(rng.uniform(0.1, min(2 * q * q - 0.05, 50.0)))
        if 1e6 / (f0 * (1 + 2 * q * q)) < GBW_MARGIN_MIN:
            assert gbw_warning(f0, q, 1e6) is not None
            continue
        assert gbw_warning(f0, q, 1e6) is None
        cases += 1
        c = float(rng.choice([1e-9, 2.2e-9, 4.7e-9, 1e-8, 2.2e-8]))
        design = _exact_mfb_design(f0, q, g, c)
        compile(design, ctx)
        ac = runner.run_ac(design, f_start=20, f_stop=100_000, points_per_decade=200)
        f_meas = measure.stage_f0(ac, "bpf1_out", "tia_out")
        assert abs(f_meas - f0) / f0 < 0.02, f"f0={f0:.0f} Q={q:.2f} g={g:.2f}: simulated {f_meas:.0f} Hz"


@pytest.mark.spice
def test_template_path_at_the_cards_gbw_matches_the_realised_params(tmp_path_factory):
    """The full template path (solve -> kit rounding -> compile against the card's 1 MHz op-amp -> simulate)
    lands every seeded filter stage within 2 % of the ``StageInstance.actual`` f0 the template reports
    (measured: -0.6 % for Q 3 ... -1.6 % for Q 8, whose GBW margin is 3.7)."""
    from app.circuits.seeds import seeded_designs
    from app.scenarios.loader import load_requirement

    runner.set_cache_dir(tmp_path_factory.getbasetemp() / "simcache")
    for d in seeded_designs(load_requirement("beacon_2khz")):
        ac = runner.run_ac(d, f_start=100, f_stop=20_000, points_per_decade=400)
        prev = "tia_out"
        for s in d.stages:
            if s.template == "mfb_bpf":
                f_meas = measure.stage_f0(ac, s.out_node, prev)
                assert f_meas == pytest.approx(s.actual["f0"], rel=0.02), (d.topology_label, s.stage_id, f_meas)
            prev = s.out_node


@pytest.mark.spice
def test_unequal_capacitors_match_the_simulation(tmp_path_factory):
    runner.set_cache_dir(tmp_path_factory.getbasetemp() / "simcache")
    from app.circuits.templates import get_template

    ctx = CompileContext(supply_v=3.3, opamp_gbw_hz=1e8, f_hz=2000.0, amp_a=1e-6)
    for c1, c2 in ((10e-9, 1e-9), (1.1e-9, 0.9e-9)):
        design = _exact_mfb_design(2000, 5, 2, 1e-9, gbw_hz=1e8)
        bpf = design.stage("bpf1")
        comps = {c.role: c for c in bpf.components}
        comps["R1"].value, comps["R2"].value, comps["R3"].value = 180e3, 8.2e3, 820e3
        comps["C1"].value, comps["C2"].value = c1, c2
        actual = get_template("mfb_bpf").actual_params(bpf.components)
        compile(design, ctx)
        ac = runner.run_ac(design, f_start=20, f_stop=100_000, points_per_decade=400)
        f_meas = measure.f0_actual(ac, "bpf1_out").value
        assert f_meas == pytest.approx(actual["f0"], rel=0.01)
        assert measure.q_actual(ac, "bpf1_out").value == pytest.approx(actual["Q"], rel=0.02)
        assert 10 ** (measure.gain_db(ac, "bpf1_out", f_meas).value / 20) == pytest.approx(actual["gain"], rel=0.01)
