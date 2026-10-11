import math

import numpy as np
import pytest
from circuit_council.sim import metrics


def test_tran_metrics_sine():
    t = np.linspace(0, 10e-3, 20001)
    v = 1.0 + 0.5 * np.sin(2 * math.pi * 1000 * t)
    m = metrics.tran_metrics(t, v, measure_from=5e-3)
    assert m["vpp"] == pytest.approx(1.0, abs=1e-3) and m["vmax"] == pytest.approx(1.5, abs=1e-3)
    assert m["freq_hz"] == pytest.approx(1000, rel=1e-3) and m["vmean"] == pytest.approx(1.0, abs=2e-3)
    assert m["vrms"] == pytest.approx(math.sqrt(1 + 0.125), abs=5e-3) and 0.45 < m["duty"] < 0.55


def test_tran_metrics_square_and_flat():
    t = np.linspace(0, 4e-3, 40001)
    v = np.where((t % 1e-3) < 0.25e-3, 5.0, 0.0)
    m = metrics.tran_metrics(t, v, 0.0)
    assert m["freq_hz"] == pytest.approx(1000, rel=2e-2) and m["duty"] == pytest.approx(0.25, abs=0.02)
    assert m["rise_time_s"] < 2e-7
    # a ramp edge: 10-90 % of a 1 ms linear rise is 0.8 ms, whatever the time step
    t2 = np.linspace(0, 3e-3, 301)
    v2 = np.clip((t2 - 1e-3) / 1e-3, 0, 1) * 5
    assert metrics.tran_metrics(t2, v2, 0.0)["rise_time_s"] == pytest.approx(0.8e-3, rel=0.05)
    assert metrics.tran_metrics(t2, v2, 0.0)["overshoot_pct"] == pytest.approx(0.0, abs=1e-6)
    flat = metrics.tran_metrics(t, np.full_like(t, 2.0), 0.0)
    assert flat["freq_hz"] == 0.0 and math.isnan(flat["period_s"]) and flat["vpp"] == 0.0


def test_ac_metrics_lowpass_and_highpass():
    f = np.logspace(1, 5, 400)
    fc = 1000.0
    h = 1 / (1 + 1j * f / fc)
    m = metrics.ac_metrics(f, h)
    assert m["f_3db_hz"] == pytest.approx(fc, rel=0.02) and m["f_3db_high_hz"] == pytest.approx(fc, rel=0.02) and math.isnan(m["f_3db_low_hz"])
    assert metrics.ac_at(f, h, 10 * fc, "gain_db") == pytest.approx(-20.04, abs=0.1)
    assert metrics.ac_at(f, h, fc, "phase_deg") == pytest.approx(-45, abs=1)
    hp = (1j * f / fc) / (1 + 1j * f / fc)
    m2 = metrics.ac_metrics(f, hp)
    assert m2["f_3db_hz"] == pytest.approx(fc, rel=0.02) and m2["f_3db_low_hz"] == pytest.approx(fc, rel=0.02)
    # both ends of the sweep more than 3 dB down (a high-pass that also rolls off at the top, an AC-coupled
    # amplifier): no single corner, so f_3db_hz is not measured and says which metrics to use instead
    hp2 = hp / (1 + 1j * f / 50e3)
    m5, notes5 = metrics.ac_measure(f, hp2)
    assert math.isnan(m5["f_3db_hz"]) and "band-pass" in notes5["f_3db_hz"] and m5["f_3db_low_hz"] == pytest.approx(fc, rel=0.05)
    assert math.isnan(metrics.ac_at(f, h, 1e7, "gain_db"))
    # a peaked low-pass measures its corner against the dc level, not the peak
    q = 3.0
    lp2 = 1 / (1 - (f / fc) ** 2 + 1j * f / (q * fc))
    m4 = metrics.ac_metrics(f, lp2)
    assert m4["passband_db"] == pytest.approx(0.0, abs=0.1) and 1.0 * fc < m4["f_3db_hz"] < 2.0 * fc
    bp = h * hp
    m3 = metrics.ac_metrics(f, bp)
    assert not math.isnan(m3["bandwidth_hz"]) and m3["f_peak_hz"] == pytest.approx(fc, rel=0.05)


def test_corner_beyond_the_sweep_is_a_bound():
    f = np.logspace(1, 5, 300)  # 10 Hz .. 100 kHz
    wide = 10 / (1 + 1j * f / 1e6)  # gain 10, corner at 1 MHz: within 3 dB across the whole sweep
    m, notes, bounds = metrics.ac_measure_bounds(f, wide)
    assert math.isnan(m["f_3db_high_hz"]) and bounds["f_3db_high_hz"].op == ">=" and bounds["f_3db_high_hz"].value == pytest.approx(1e5)
    assert bounds["f_3db_hz"].op == ">=" and "above" in notes["f_3db_hz"]
    from circuit_council.domain.brief import Check

    gt = Check(name="bw", analysis="ac", node="out", metric="f_3db_high_hz", comparator=">", value=20e3)
    assert gt.passes(None) is None and gt.passes_bound(">=", 1e5) is True
    assert Check(name="bw", analysis="ac", node="out", metric="f_3db_high_hz", comparator="<", value=50e3).passes_bound(">=", 1e5) is False
    assert Check(name="bw", analysis="ac", node="out", metric="f_3db_high_hz", comparator=">", value=200e3).passes_bound(">=", 1e5) is None
    hp = (1j * f / 1.0) / (1 + 1j * f / 1.0)  # corner at 1 Hz, below the sweep
    assert metrics.ac_measure_bounds(f, hp)[2]["f_3db_low_hz"].op == "<="


def test_notch_and_shelf_references():
    f = np.logspace(1, 5, 400)
    f0, q = 1000.0, 2.0
    s = 1j * f / f0
    notch = (1 + s**2) / (1 + s / q + s**2)
    m = metrics.ac_metrics(f, notch)
    assert m["f_notch_hz"] == pytest.approx(f0, rel=0.03) and m["notch_depth_db"] > 20
    assert m["f_3db_low_hz"] < f0 < m["f_3db_high_hz"] and m["bandwidth_hz"] == pytest.approx(f0 / q, rel=0.1)
    assert math.isnan(m["f_3db_hz"])
    # a low shelf: flat -30 dB at the bottom, flat 0 dB at the top; the passband is the top, not the bottom end
    shelf = (0.0316 + 1j * f / 1000) / (1 + 1j * f / 1000)
    m2 = metrics.ac_metrics(f, shelf)
    assert m2["passband_db"] == pytest.approx(0.0, abs=0.5) and m2["f_3db_low_hz"] == pytest.approx(1000, rel=0.1)
    assert math.isnan(metrics.ac_metrics(np.logspace(1, 5, 400), 1 / (1 + 1j * f / 1000))["f_notch_hz"])


def test_phase_is_anchored_whatever_the_sweep_start():
    for f in (np.logspace(0, 5, 300), np.logspace(2.5, 5, 300)):
        inv = -10 / (1 + 1j * f / 1e4)  # an inverting stage: +180 deg at low frequency, rolling off
        p = metrics.ac_at(f, inv, 1e4, "phase_deg")
        assert p == pytest.approx(135, abs=2) or p == pytest.approx(-225 + 360, abs=2)
        assert -180 < metrics.phase_curve(inv)[0] <= 180
    from circuit_council.domain.brief import Check

    c = Check(name="ph", analysis="ac", node="out", metric="phase_deg", comparator="between", value=170, value2=190, at_hz=100)
    assert c.passes(179) and c.passes(-175) and not c.passes(90)


def test_rise_time_uses_settled_levels():
    # a pulse train with 20 percent overshoot and undershoot ringing: 10-90 % of the settled 0..1 V swing
    t = np.linspace(0, 4e-3, 80001)
    period, tr = 1e-3, 20e-6
    phase = t % period
    ideal = np.where(phase < 0.5 * period, np.clip(phase / tr, 0, 1), np.clip(1 - (phase - 0.5 * period) / tr, 0, 1))
    ring = 0.2 * np.exp(-((phase % (0.5 * period)) - tr).clip(0) / 30e-6) * np.sin(2 * math.pi * ((phase % (0.5 * period)) - tr).clip(0) / 60e-6)
    sign = np.where(phase < 0.5 * period, 1.0, -1.0)
    v = ideal + sign * ring * (phase % (0.5 * period) > tr)
    m = metrics.tran_metrics(t, v, 1e-3)
    assert m["rise_time_s"] == pytest.approx(0.8 * tr, rel=0.1) and m["fall_time_s"] == pytest.approx(0.8 * tr, rel=0.1)
    assert 5 < m["overshoot_pct"] < 25


def test_overshoot_on_periodic_and_step_signals():
    t = np.linspace(0, 10e-3, 20001)
    sine = metrics.tran_metrics(t, np.sin(2 * math.pi * 1000 * t), 5e-3)
    assert sine["overshoot_pct"] == pytest.approx(0.0, abs=3)  # a sine has no step to overshoot
    pulses = np.where((t % 1e-3) < 0.5e-3, 5.0, 0.0)
    assert metrics.tran_metrics(t[:-500], pulses[:-500], 0.0)["overshoot_pct"] == pytest.approx(0.0, abs=1e-6)  # stops in a low half
    # an underdamped step, measured only from measure_from on (a start-up glitch before it is ignored)
    ts = np.linspace(0, 1e-3, 10001)
    step = np.where(ts < 0.2e-3, 0.0, 1 - np.exp(-(ts - 0.2e-3) / 60e-6) * np.cos(2 * math.pi * (ts - 0.2e-3) / 100e-6))
    expected = (step.max() - 1.0) * 100
    glitchy = np.where(ts < 0.05e-3, 4.0, step)
    assert 30 < expected < 60 and metrics.tran_metrics(ts, glitchy, 0.1e-3)["overshoot_pct"] == pytest.approx(expected, rel=0.02)


def test_flat_trace_is_not_an_oscillation():
    t = np.linspace(0, 1e-3, 5001)
    chatter = 2.5 + 3e-9 * np.sin(2 * math.pi * 200e3 * t)  # ngspice round-off on a stuck output
    m, notes = metrics.tran_measure(t, chatter, 0.0)
    assert m["freq_hz"] == 0.0 and math.isnan(m["duty"]) and math.isnan(m["rise_time_s"]) and "flat" in notes["duty"]
