"""The reference card against the four seeds (SPEC 24.3, CLAUDE.md "at least two of the four seeded topologies
pass every hard constraint", docs/tuning.md).

The nominal verdicts and the Monte Carlo yields **at the configuration the app runs** (``CC_MC_SAMPLES``'s
default of 50 samples, the tool surface's and the protocol's seed 0) run by default; the n = 200 regression on
two other Monte Carlo seeds (a few minutes on a cold cache) runs with ``CC_SLOW_TESTS=1``."""

from __future__ import annotations

import os
from functools import cache

import pytest
from app.circuits.seeds import seeded_designs
from app.config import Settings
from app.scenarios.loader import load_requirement
from app.spice import runner
from app.spice.montecarlo import default_spec_fn, mc
from app.spice.suite import find, measurements_from_suite, run_suite
from app.spice.toolsurface import ToolSurface

pytestmark = pytest.mark.spice


@pytest.fixture(autouse=True, scope="module")
def _shared_cache(tmp_path_factory):
    runner.set_cache_dir(tmp_path_factory.getbasetemp() / "simcache")


@cache
def _req():
    return load_requirement("beacon_2khz")


@cache
def _seeds():
    return {d.topology_label: d for d in seeded_designs(_req())}


async def _nominal(label: str):
    d = _seeds()[label]
    ms = measurements_from_suite(d, _req(), await run_suite(d, _req(), ("ac", "tran_min", "tran_max", "tran_rej")))
    return ms, default_spec_fn(_req(), d)(ms)


async def test_nominal_verdicts_of_the_seeds():
    req = _req()
    assert req.input_signal.amp_max_a / req.input_signal.amp_min_a >= 3 - 1e-9  # a 3:1 photodiode range
    thr, amax = req.detect_threshold_v, req.input_signal.amp_max_a
    for label in ("3xMFB-Q5", "2xMFB-stagger", "1xMFB-Q8+gain"):
        ms, verdict = await _nominal(label)
        assert verdict.passed, (label, verdict.details)
        assert find(ms, "det_v", "det_out", f_hz=req.target_f0_hz, amp_a=req.input_signal.amp_min_a).value > thr
    # the interferer advisory (soft): only three Q 5 stages keep the strongest 2500 Hz interferer below the
    # threshold, which gives Selectivity an argument the hard constraints do not settle
    ms, q5 = await _nominal("3xMFB-Q5")
    assert q5.advisories == [] and all(find(ms, "det_v", "det_out", f_hz=f, amp_a=amax).value < thr for f in req.reject_f_hz)
    for label in ("2xMFB-stagger", "1xMFB-Q8+gain"):
        _, v = await _nominal(label)
        assert f"2500 Hz interferer trips the {thr:g} V threshold at amp_max (steady state)" in v.advisories, label
    _, q3 = await _nominal("2xMFB-Q3")
    assert not q3.passed and f"rejection below {req.min_rejection_db:g} dB at 2500 Hz" in q3.reasons


async def test_yields_at_the_runtime_monte_carlo_configuration():
    """What agents and the protocol actually see (n = CC_MC_SAMPLES default, seed 0): 3xMFB-Q5 and
    2xMFB-stagger clear the Robustness veto (yield >= 0.5); 1xMFB-Q8+gain passes every nominal check but its
    yield is below 0.5, so it fails exactly one hard constraint. Measured when tuned: 0.72, 0.60, 0.44."""
    req = _req()
    n = Settings.model_fields["mc_samples"].default
    seed = ToolSurface(req).mc_seed
    assert (n, seed) == (50, 0)
    yields = {label: (await mc(_seeds()[label], req, n, seed=seed)).yield_ for label in ("3xMFB-Q5", "2xMFB-stagger", "1xMFB-Q8+gain")}
    assert yields["3xMFB-Q5"] >= 0.65, yields
    assert yields["2xMFB-stagger"] >= 0.56, yields
    assert yields["1xMFB-Q8+gain"] <= 0.46, yields
    _, q8 = await _nominal("1xMFB-Q8+gain")
    assert q8.passed  # so its only failed hard constraint is the yield


@pytest.mark.skipif(not os.environ.get("CC_SLOW_TESTS"), reason="n=200 Monte Carlo of four seeds; set CC_SLOW_TESTS=1")
async def test_two_seeds_pass_with_margin_and_one_fails_exactly_one():
    """n = 200 on two other Monte Carlo seeds (SE ~0.035): the runtime verdicts are not a lucky draw.
    Measured when tuned: 0.73 / 0.75, 0.62 / 0.60, 0.34 / 0.39, 0.23 / 0.23."""
    req = _req()
    yields: dict[str, list[float]] = {}
    for label, d in _seeds().items():
        yields[label] = [(await mc(d, req, n=200, seed=s)).yield_ for s in (100, 101)]
    assert min(yields["3xMFB-Q5"]) >= 0.65, yields
    assert min(yields["2xMFB-stagger"]) >= 0.55, yields
    assert max(yields["1xMFB-Q8+gain"]) <= 0.45, yields
    assert max(yields["2xMFB-Q3"]) <= 0.35, yields
    _, q8 = await _nominal("1xMFB-Q8+gain")
    assert q8.passed
