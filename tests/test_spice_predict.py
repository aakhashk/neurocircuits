"""Batch predictor (SPEC 12.3, CLAUDE.md): shape, raw Monte Carlo spread (the protocol adds measurement noise),
DC probe, and failure as an explicit SimError (SPEC 26: the protocol then treats the pair as uninformative)."""

from __future__ import annotations

import math
from functools import cache

import numpy as np
import pytest
from app.circuits.seeds import seeded_designs
from app.domain.design import FaultMutation, Prediction, Stimulus
from app.domain.errors import FaultNotApplicable, SimError
from app.faults.library import get_fault
from app.scenarios.loader import load_requirement
from app.spice import measure, predict, runner
from app.spice.montecarlo import sample_designs
from app.spice.predict import make_predictor, single_node_predictor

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


async def test_predictions_for_every_probe_node():
    d = _seed(1)
    p = make_predictor(_req(), n_mc=4, seed=0)
    stim = Stimulus(f_hz=2000, amp_a=_req().input_signal.amp_max_a)
    preds = await p(d, None, stim)
    assert set(preds) == set(d.probe_nodes)
    for pr in preds.values():
        assert isinstance(pr, Prediction)
        assert 0.0 <= pr.vpp_sigma < 1 and 0.0 <= pr.dc_sigma < 1
    assert preds["bpf2_out"].vpp_mean > preds["tia_out"].vpp_mean > 0
    assert preds["det_out"].dc_mean > 1.65 + 0.1
    again = await p(d, None, stim)
    assert again == preds  # deterministic (seeded samples + cache)


async def test_sigma_is_the_raw_monte_carlo_spread_without_measurement_noise():
    """The protocol adds max(0.02 mu, 10 mV) in quadrature exactly once, so the predictor must not."""
    d = _seed(0)
    req = _req()
    stim = Stimulus(f_hz=2000, amp_a=req.input_signal.amp_max_a)
    preds = await make_predictor(req, n_mc=3, seed=5)(d, None, stim)
    vpps = []
    for s in sample_designs(d, 3, req.tolerance_r, req.tolerance_c, 5):
        vpps.append(measure.vpp(runner.run_tran(s, stim), "gain_out", stim).value)
    assert preds["gain_out"].vpp_mean == pytest.approx(float(np.mean(vpps)))
    assert preds["gain_out"].vpp_sigma == pytest.approx(float(np.std(vpps, ddof=1)))
    # a single sample has no spread at all (no hidden noise floor)
    single = await make_predictor(req, n_mc=1, seed=0)(d, None, stim)
    assert all(v.vpp_sigma == 0.0 and v.dc_sigma == 0.0 for v in single.values())


async def test_fault_and_dc_probe_predictions():
    d = _seed(1)
    p = make_predictor(_req(), n_mc=3, seed=0)
    stim = Stimulus(f_hz=2000, amp_a=_req().input_signal.amp_max_a)
    nominal = await p(d, None, stim)
    faulty = await p(d, get_fault("F09").mutation, stim)  # bpf1.R1 open
    assert faulty["bpf1_out"].vpp_mean < 0.1 * nominal["bpf1_out"].vpp_mean
    assert faulty["tia_out"].vpp_mean == pytest.approx(nominal["tia_out"].vpp_mean, rel=0.05)
    no_fault = await p(d, FaultMutation(op="scale", factor=1.0, target="none"), stim)
    assert no_fault == nominal
    dc = await p(d, None, None)
    assert all(v.vpp_mean == 0.0 and v.vpp_sigma == 0.0 for v in dc.values())
    assert dc["gain_out"].dc_mean == pytest.approx(1.65, abs=0.02)
    # a dc stimulus carries its photocurrent into the operating point (it used to be predicted dark)
    lit = await p(d, None, Stimulus(f_hz=0, amp_a=2e-6, kind="dc"))
    rf = d.component("tia", "Rf").value
    assert lit["tia_out"].dc_mean == pytest.approx(dc["tia_out"].dc_mean - rf * 2e-6, abs=0.01)
    with pytest.raises(FaultNotApplicable):
        await p(d, get_fault("F01").mutation, stim)  # bpf3 absent on a 2-stage design
    one = single_node_predictor(p)
    assert await one(d, None, "bpf2_out", stim) == nominal["bpf2_out"]
    with pytest.raises(SimError):
        await one(d, None, "nowhere", stim)


async def test_all_samples_failing_raises_sim_error(monkeypatch):
    """No fake 10 V Gaussian: the protocol must see the failure and drop the hypothesis-probe pair."""
    d = _seed(2)

    async def boom(*args, **kwargs):
        raise SimError("ngspice exploded")

    monkeypatch.setattr(predict, "arun_tran", boom)
    p = make_predictor(_req(), n_mc=3, seed=0)
    with pytest.raises(SimError, match="every one of 3 prediction samples failed"):
        await p(d, None, Stimulus(f_hz=2000, amp_a=1e-6))


async def test_partial_failures_are_dropped(monkeypatch):
    d = _seed(2)
    real = predict.arun_tran
    calls = {"n": 0}

    async def flaky(design, stimulus, *args, **kwargs):
        calls["n"] += 1
        if calls["n"] % 2 == 0:
            raise SimError("flaky")
        return await real(design, stimulus, *args, **kwargs)

    monkeypatch.setattr(predict, "arun_tran", flaky)
    p = make_predictor(_req(), n_mc=4, seed=0)
    preds = await p(d, None, Stimulus(f_hz=2000, amp_a=1e-6))
    assert all(math.isfinite(v.vpp_mean) and v.vpp_sigma < 1 for v in preds.values())
