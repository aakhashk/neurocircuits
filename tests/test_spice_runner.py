"""ngspice runner (SPEC 9.1): the reference AC sweep (SPEC 24.13), cache hits, counter, listener, errors, async."""

from __future__ import annotations

import asyncio
import os
import threading
from functools import cache

import numpy as np
import pytest
from app.circuits.compiler import set_stimulus
from app.circuits.seeds import seeded_designs
from app.domain.design import Design, Stimulus
from app.domain.errors import SimError
from app.scenarios.loader import load_requirement
from app.spice import measure, runner
from app.spice.runner import (
    ACResult,
    OPResult,
    TranResult,
    analysis_tran,
    default_t_end,
    sim_id_for,
    tran_window,
)

pytestmark = pytest.mark.spice


@pytest.fixture(autouse=True, scope="module")
def _shared_cache(tmp_path_factory):
    runner.set_cache_dir(tmp_path_factory.getbasetemp() / "simcache")
    yield
    runner.set_sim_listener(None)


@cache
def _ref() -> tuple[Design, ...]:
    return tuple(seeded_designs(load_requirement("beacon_2khz")))


def test_spec_24_13_reference_ac_sweep_and_rejection():
    d = _ref()[0]
    ac = runner.run_ac(d)
    assert isinstance(ac, ACResult) and ac.frequency[0] == pytest.approx(100) and ac.frequency[-1] == pytest.approx(20_000)
    assert np.iscomplexobj(ac.v("bpf3_out")) and ac.v("v(bpf3_out)") is ac.v("BPF3_OUT")
    for node in d.probe_nodes:
        assert node in ac.nodes
    rej = measure.rejection_db(ac, "bpf3_out", 1500, 2000)
    assert rej.name == "rejection_db" and rej.value > 0
    assert rej.value > 15  # three Q5 stages: realistically well above 20 dB
    assert measure.rejection_db(ac, "bpf3_out", 2500, 2000).value > 15
    assert measure.f0_actual(ac, "bpf3_out").value == pytest.approx(2000, rel=0.05)
    assert measure.gain_db(ac, "tia_out", 2000).value == 0.0
    with pytest.raises(SimError):
        ac.v("nope")


def test_cache_hit_counter_and_listener():
    d = _ref()[1]
    seen: list[dict] = []
    runner.set_sim_listener(seen.append)
    stim = Stimulus(f_hz=2500, amp_a=1e-6)
    runner.SIM_COUNTER.reset()
    first = runner.run_tran(d, stim)
    second = runner.run_tran(d, stim)
    assert first.cached is False and second.cached is True and first.sim_id == second.sim_id
    assert np.array_equal(first.v("gain_out"), second.v("gain_out")) and np.array_equal(first.time, second.time)
    assert runner.SIM_COUNTER.ngspice == 1 and runner.SIM_COUNTER.cached == 1 and runner.SIM_COUNTER.total == 2
    assert [p["cached"] for p in seen] == [False, True]
    assert seen[0]["sim_id"] == first.sim_id and seen[0]["analysis"] == "tran" and seen[0]["design_id"] == d.id
    assert seen[0]["artifact"].endswith(f"{first.sim_id}.npz") and seen[0]["latency_ms"] >= 0
    assert (runner.cache_dir() / f"{first.sim_id}.npz").exists() and (runner.cache_dir() / f"{first.sim_id}.json").exists()
    runner.set_sim_listener(None)
    # a different stimulus is a different deck, hence a different key
    assert runner.run_tran(d, Stimulus(f_hz=1500, amp_a=1e-6)).sim_id != first.sim_id
    assert sim_id_for("a", "b") != sim_id_for("a", "c") and len(sim_id_for("a", "b")) == 64
    # the same circuit under a new design id (re-created seed, fault copy) shares the cache entry
    twin = seeded_designs(load_requirement("beacon_2khz"))[1]
    assert twin.id != d.id and twin.netlist != d.netlist
    assert runner.run_tran(twin, stim).cached is True and runner.run_tran(twin, stim).sim_id == first.sim_id


def test_tran_window_defaults_and_result_shape():
    stim = Stimulus(f_hz=2000, amp_a=1e-6)
    t_end, t_step = tran_window(stim)
    assert t_end == pytest.approx(20 / 2000) and t_step == pytest.approx(1 / 2000 / 200)
    assert analysis_tran(stim) == ".tran 2.5e-06 0.01"
    assert tran_window(None)[0] == pytest.approx(20 / 2000)
    tr = runner.run_tran(_ref()[3].netlist, stim)  # a bare deck: 20 periods (SPEC 9.1)
    assert isinstance(tr, TranResult) and tr.stimulus == stim and tr.t_end == pytest.approx(0.01, rel=0.01)
    # a Design with a 10 ms detector runs long enough for det_v to be steady state (>= 2 tau + ring-up)
    t_design = default_t_end(_ref()[3], stim)
    assert 0.02 < t_design < 0.03 and round(t_design * 2000, 6) == round(t_design * 2000)
    tr = runner.run_tran(_ref()[3], stim)
    assert tr.t_end == pytest.approx(t_design, rel=0.01)
    assert tr.time.ndim == 1 and len(tr.time) > 1000 and not np.iscomplexobj(tr.v("det_out"))
    assert set(_ref()[3].probe_nodes) <= set(tr.nodes) and "vcc" in tr.nodes and "vref" in tr.nodes
    # det_out rises above vref with light on it
    assert measure.det_v(tr, stim).value > 0.05


def test_op_and_dark_stimulus():
    op = runner.run_op(_ref()[2])
    assert isinstance(op, OPResult) and op.v("tia_out") == pytest.approx(1.65, abs=0.01)
    assert op.v("det_out") == pytest.approx(1.65, abs=0.01)
    dark = runner.run_tran(_ref()[2], None)
    assert measure.vpp(dark, "gain_out", None).value < 0.01


def test_det_v_is_steady_state_at_the_default_length():
    d = _ref()[0]
    stim = Stimulus(f_hz=2000, amp_a=load_requirement("beacon_2khz").input_signal.amp_min_a)
    default = measure.det_v(runner.run_tran(d, stim), stim).value
    long = measure.det_v(runner.run_tran(d.netlist, stim, t_end=0.08), stim).value  # 160 periods
    assert default == pytest.approx(long, abs=0.002)


def test_cache_key_ignores_comments_and_the_ac_stimulus_but_not_model_files(tmp_path):
    d = _ref()[1]
    a = runner.run_ac(set_stimulus(d.netlist, Stimulus(f_hz=1500, amp_a=1e-6)))
    b = runner.run_ac(set_stimulus(d.netlist, Stimulus(f_hz=2500, amp_a=3e-6)))
    assert a.sim_id == b.sim_id and b.cached  # the transient shape is irrelevant to .ac
    assert sim_id_for(d.netlist, ".op") == sim_id_for(d.netlist.replace("* cc-context:", "* cc-context: x=1"), ".op")
    lib = tmp_path / "model.lib"
    lib.write_text(".model DX D(is=1e-14)\n")
    deck = f'* title\n.include "{lib}"\nR1 a 0 1k\n.end\n'
    before = sim_id_for(deck, ".op")
    lib.write_text(".model DX D(is=2e-14)\n")
    assert sim_id_for(deck, ".op") != before  # editing an included model invalidates the cache
    assert runner.ngspice_version().startswith("ngspice-")


def test_decks_that_could_run_commands_are_refused():
    d = _ref()[0]
    evil = d.netlist.replace(".end", ".control\nshell touch /tmp/cc-should-not-exist\n.endc\n.end")
    with pytest.raises(SimError, match="deck refused"):
        runner.run_op(evil)
    with pytest.raises(SimError, match="outside"):
        runner.run_op(d.netlist.replace(".end", '.include "/etc/hosts"\n.end'))


def test_identical_concurrent_runs_are_coalesced_and_listeners_are_scoped():
    d = _ref()[2]
    stim = Stimulus(f_hz=2000, amp_a=2.345e-6)  # a deck no other test runs
    runner.SIM_COUNTER.reset()
    errors: list[BaseException] = []

    def go():
        try:
            runner.run_tran(d.netlist, stim)
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    threads = [threading.Thread(target=go) for _ in range(6)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors and runner.SIM_COUNTER.ngspice == 1 and runner.SIM_COUNTER.cached == 5
    seen_global: list[dict] = []
    seen_scoped: list[dict] = []
    runner.set_sim_listener(seen_global.append)
    try:
        with runner.sim_listener(seen_scoped.append):
            runner.run_tran(d.netlist, stim)
        runner.run_tran(d.netlist, stim)
    finally:
        runner.set_sim_listener(None)
    assert len(seen_scoped) == 1 and len(seen_global) == 1


async def test_scoped_listener_follows_the_task_into_worker_threads():
    d = _ref()[2]
    seen: list[dict] = []
    with runner.sim_listener(seen.append):
        await runner.arun_op(d)
    await runner.arun_op(d)
    assert len(seen) == 1 and seen[0]["analysis"] == "op"


def test_errors_are_sim_errors():
    d = _ref()[0]
    with pytest.raises(SimError, match="empty netlist"):
        runner.run_ac(Design(stages=d.stages, topology_label="x"))
    with pytest.raises(SimError, match="ngspice ac failed"):
        runner.run_ac(d.netlist.replace("OPAMP_BEHAV", "MISSING_MODEL"))
    assert runner.SIM_COUNTER.failed >= 1
    with pytest.raises(SimError, match="stimulus block"):
        runner.run_tran("* no stimulus\nR1 a 0 1k\n.end\n", Stimulus(f_hz=2000, amp_a=1e-6))


async def test_async_wrappers_run_concurrently():
    d = _ref()[0]
    stims = [Stimulus(f_hz=f, amp_a=2e-6) for f in (1500, 2000, 2500)]
    results = await asyncio.gather(runner.arun_ac(d), *(runner.arun_tran(d, s) for s in stims), runner.arun_op(d))
    assert isinstance(results[0], ACResult) and all(isinstance(r, TranResult) for r in results[1:4])
    assert isinstance(results[4], OPResult)
    assert len({r.sim_id for r in results}) == 5


def test_ring_up_counts_only_for_stages_the_stimulus_excites():
    """An open R3 leaves bpf2 a Q ~5000 resonance at ~2 Hz: it used to push every transient to the 400-period
    cap (~10x the samples); a stage far from the stimulus adds no ring-up now."""
    from app.domain.design import FaultMutation
    from app.spice.faults import inject

    d = _ref()[0]
    stim = Stimulus(f_hz=2000, amp_a=3e-6)
    nominal = default_t_end(d, stim)
    opened = inject(d, FaultMutation(op="set", value=1e12, target="bpf2.R3"))
    assert opened.stage("bpf2").actual["Q"] > 1000 and opened.stage("bpf2").actual["f0"] < 10
    assert default_t_end(opened, stim) <= nominal
    assert nominal == pytest.approx(45 / 2000)  # 2 x 10 ms + three Q 5 ring-ups, whole periods


def test_capped_transient_is_flagged_and_logged(caplog):
    from app.circuits.compiler import design_from_specs

    req = load_requirement("beacon_2khz")
    specs = [s.model_copy(deep=True) for s in _ref_specs()]
    specs[-1] = specs[-1].model_copy(update={"params": {"tau_s": 0.5}})  # a 0.5 s detector: needs 1 s
    slow_det = design_from_specs(specs, req)
    stim = Stimulus(f_hz=2000, amp_a=3e-6)
    with caplog.at_level("WARNING", logger="app.spice.runner"):
        t_end = default_t_end(slow_det, stim)
    assert t_end == pytest.approx(runner.MAX_PERIODS / 2000) and "capped" in caplog.text
    assert runner.run_tran(slow_det, stim).t_end_capped
    assert not runner.run_tran(_ref()[1], stim).t_end_capped


def _ref_specs():
    from app.circuits.seeds import seed_specs

    return seed_specs(load_requirement("beacon_2khz"), "1xMFB-Q8+gain")


def test_op_with_a_dc_photocurrent():
    d = _ref()[3]
    dark = runner.run_op(d)
    lit = runner.run_op(d, Stimulus(f_hz=0, amp_a=2e-6, kind="dc"))
    # 2 uA into the TIA's Rf moves tia_out by -Rf * 2 uA from vref
    rf = d.component("tia", "Rf").value
    assert lit.v("tia_out") == pytest.approx(dark.v("tia_out") - rf * 2e-6, abs=2e-3)
    assert runner.run_op(d, Stimulus(f_hz=2000, amp_a=2e-6)).v("tia_out") == pytest.approx(dark.v("tia_out"))


def test_cache_is_pruned_least_recently_used_first(tmp_path):
    previous = runner.cache_dir()
    runner.set_cache_dir(tmp_path / "small")
    try:
        d = _ref()[2]
        runner.run_ac(d)
        runner.run_op(d)
        files = sorted((tmp_path / "small").glob("*.npz"))
        assert len(files) == 2
        total = sum(p.stat().st_size + p.with_suffix(".json").stat().st_size for p in files)
        older = runner.sim_id_for(set_stimulus(d.netlist, None), runner.analysis_ac())
        os.utime(tmp_path / "small" / f"{older}.npz", (1, 1))  # the AC entry is the least recently used
        assert runner.prune_cache(total - 1) == 1
        left = list((tmp_path / "small").glob("*.npz"))
        assert len(left) == 1 and left[0].stem != older
        assert runner.prune_cache(10**12) == 0
    finally:
        runner.set_cache_dir(previous)
