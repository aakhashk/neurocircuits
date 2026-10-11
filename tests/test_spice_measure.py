"""Measurement catalogue (SPEC 9.4) on synthetic results: no ngspice needed."""

from __future__ import annotations

import math

import numpy as np
import pytest
from app.domain.design import MEASUREMENT_NAMES, McSummary, Stimulus
from app.domain.errors import SimError
from app.spice import measure
from app.spice.runner import ACResult, OPResult, TranResult


def _ac_bandpass(f0=2000.0, q=5.0, gain=2.0) -> ACResult:
    f = np.logspace(2, np.log10(20_000), 231)
    s = 1j * 2 * np.pi * f
    w0 = 2 * np.pi * f0
    h = -gain * (w0 / q) * s / (s**2 + (w0 / q) * s + w0**2)
    tia = -1e5 * np.ones_like(f, dtype=complex)
    return ACResult(frequency=f, nodes={"tia_out": tia, "bpf1_out": tia * h, "vcc": np.full(f.shape, 0j)}, sim_id="ac1")


def _tran(f=2000.0, amp=1.0, dc=1.65, supply=3.3, periods=20, clip_to=None) -> TranResult:
    t = np.linspace(0, periods / f, periods * 200 + 1)
    v = dc + amp * np.sin(2 * np.pi * f * t)
    if clip_to is not None:
        v = np.clip(v, supply - clip_to, clip_to)
    env = dc + 0.9 * amp * (1 - np.exp(-t / (3 / f)))
    nodes = {"gain_out": v, "det_out": env, "vcc": np.full(t.shape, supply), "vref": np.full(t.shape, supply / 2)}
    return TranResult(time=t, nodes=nodes, stimulus=Stimulus(f_hz=f, amp_a=1e-6), sim_id="tr1")


def test_names_are_the_spec_catalogue():
    assert set(MEASUREMENT_NAMES) == {
        "gain_db", "rejection_db", "f0_actual", "q_actual", "vpp", "dc", "clip_fraction", "headroom_v", "det_v", "mc_yield", "settling_s",
    }  # fmt: skip


def test_ac_measurements_on_an_ideal_bandpass():
    ac = _ac_bandpass()
    g = measure.gain_db(ac, "bpf1_out", 2000)
    assert g.name == "gain_db" and g.unit == "dB" and g.source == "sim" and g.sim_id == "ac1"
    assert g.stimulus == Stimulus(f_hz=2000, amp_a=0.0) and g.value == pytest.approx(20 * math.log10(2), abs=0.02)
    assert measure.gain_db(ac, "tia_out", 1234).value == 0.0
    r = measure.rejection_db(ac, "bpf1_out", 1500, 2000)
    expected = 20 * math.log10(1 / math.sqrt(1 + (5 * (1500 / 2000 - 2000 / 1500)) ** 2))
    assert r.name == "rejection_db" and r.stimulus.f_hz == 1500 and r.value == pytest.approx(-expected, abs=0.1)
    f0 = measure.f0_actual(ac, "bpf1_out")
    assert f0.name == "f0_actual" and f0.unit == "Hz" and f0.stimulus is None and f0.value == pytest.approx(2000, rel=0.003)
    q = measure.q_actual(ac, "bpf1_out")
    assert q.name == "q_actual" and q.value == pytest.approx(5, rel=0.05)
    assert math.isnan(measure.q_actual(ac, "tia_out").value)  # flat: no -3 dB point
    with pytest.raises(ValueError):
        measure.gain_db(ac, "bpf1_out", 50_000)


def test_stage_f0_is_the_stage_alone():
    """Two cascaded band-passes at 1.9 and 2.1 kHz: the node peak is the cascade, stage_f0 the stage."""
    f = np.logspace(2, np.log10(20_000), 801)
    s = 1j * 2 * np.pi * f

    def bp(f0, q=4.0):
        w0 = 2 * np.pi * f0
        return (w0 / q) * s / (s**2 + (w0 / q) * s + w0**2)

    tia = -1e5 * np.ones_like(f, dtype=complex)
    b1 = tia * bp(1900)
    b2 = b1 * bp(2100)
    ac = ACResult(frequency=f, nodes={"tia_out": tia, "bpf1_out": b1, "bpf2_out": b2}, sim_id="ac2")
    assert measure.stage_f0(ac, "bpf2_out", "bpf1_out") == pytest.approx(2100, rel=0.005)
    assert measure.stage_f0(ac, "bpf1_out", "tia_out") == pytest.approx(1900, rel=0.005)
    assert measure.f0_actual(ac, "bpf2_out").value == pytest.approx(1997, rel=0.01)  # the cascade peak


def test_transient_measurements_use_the_last_five_periods():
    tr = _tran(amp=1.0)
    stim = tr.stimulus
    v = measure.vpp(tr, "gain_out", stim)
    assert v.name == "vpp" and v.unit == "V" and v.stimulus == stim and v.value == pytest.approx(2.0, rel=1e-3)
    d = measure.dc(tr, "gain_out", stim)
    assert d.name == "dc" and d.value == pytest.approx(1.65, abs=1e-3)
    h = measure.headroom_v(tr, "gain_out", stim)
    assert h.name == "headroom_v" and h.value == pytest.approx(0.65, abs=1e-3)
    c = measure.clip_fraction(tr, "gain_out", stim)
    assert c.name == "clip_fraction" and c.unit == "" and c.value == 0.0
    dv = measure.det_v(tr, stim)
    assert dv.name == "det_v" and dv.node == "det_out" and dv.value == pytest.approx(0.9, abs=0.01)
    s = measure.settling_s(tr, "det_out", stim)
    assert s.name == "settling_s" and s.unit == "s" and 0 < s.value < 0.005
    # a det_out that never moves settles instantly; one still charging at the end settles near t_end
    flat = _tran(amp=0.0)
    assert measure.settling_s(flat, "det_out", flat.stimulus).value == 0.0
    slow = _tran()
    slow.nodes["det_out"] = 1.65 + 0.5 * (1 - np.exp(-slow.time / 1.0))
    assert measure.settling_s(slow, "det_out", slow.stimulus).value > 0.7 * slow.t_end


def test_clipping_against_the_rails():
    tr = _tran(amp=1.8, clip_to=3.265)  # pinned at the behavioral clamp (VCC - 0.035 V, SPEC 8.3)
    stim = tr.stimulus
    c = measure.clip_fraction(tr, "gain_out", stim)
    assert 0.05 < c.value < 0.5
    assert measure.headroom_v(tr, "gain_out", stim).value == pytest.approx(0.035, abs=1e-6)
    assert measure.CLIP_MARGIN_V == pytest.approx(0.05)  # SPEC 9.4: within 50 mV of a rail
    near = _tran(amp=1.5)  # peaks 0.15 V from each rail: not clipped
    assert measure.clip_fraction(near, "gain_out", near.stimulus).value == 0.0
    with pytest.raises(SimError):
        measure.supply_of(TranResult(time=tr.time, nodes={"x": tr.v("gain_out")}))
    assert measure.supply_of(TranResult(time=tr.time, nodes={}), 5.0) == 5.0


def test_op_dc_and_mc_yield_and_all_nodes():
    op = OPResult(nodes={"tia_out": 1.65, "det_out": 1.66}, sim_id="op1")
    m = measure.dc(op, "tia_out")
    assert m.name == "dc" and m.stimulus is None and m.value == 1.65 and m.sim_id == "op1"
    y = measure.mc_yield(McSummary(yield_=0.8, n=10), sim_id="mc1")
    assert y.name == "mc_yield" and y.source == "mc" and y.value == 0.8 and y.node is None
    tr = _tran(amp=0.5)
    out = measure.measure_all_nodes_tran(tr, ["gain_out", "det_out"], tr.stimulus)
    assert out["gain_out"][0] == pytest.approx(1.0, rel=1e-3) and out["gain_out"][1] == pytest.approx(1.65, abs=1e-3)
    assert out["det_out"][1] == pytest.approx(1.65 + 0.45, abs=0.01)
