"""Fault injection (SPEC 14, 24.14): every library fault compiles and simulates; inject is pure."""

from __future__ import annotations

from functools import cache

import pytest
from app.circuits.seeds import seeded_designs
from app.domain.design import FaultMutation, Stimulus
from app.domain.errors import FaultNotApplicable
from app.faults.library import get_fault, load_faults
from app.scenarios.loader import load_requirement
from app.spice import measure, runner
from app.spice.faults import applicable, inject, inject_labeled, parse_location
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


def test_parse_location():
    assert parse_location("bpf2.R3") == ("bpf2", "R3")
    assert parse_location("tia.vref") == ("tia", "vref")
    assert parse_location("supply") == ("supply", None) and parse_location("none") == ("none", None)
    with pytest.raises(ValueError):
        parse_location("bpf2")
    with pytest.raises(ValueError):
        parse_location(".R1")


@pytest.mark.parametrize("fault", load_faults(), ids=lambda f: f.id)
def test_spec_24_14_every_fault_compiles_and_simulates(fault):
    """On the 3xMFB-Q5 seed every library fault is applicable, compiles, and runs AC and transient."""
    d = _seed(0)
    before = d.model_dump()
    faulty = inject(d, fault.mutation)
    assert d.model_dump() == before  # pure
    assert faulty.id != d.id and faulty.parent_id == d.id and faulty.is_compiled
    assert str(ULID.from_str(faulty.id)) == faulty.id  # CLAUDE.md: ids are ULIDs
    if fault.kind == "no_fault":
        assert faulty.netlist.split("\n", 1)[1] == d.netlist.split("\n", 1)[1]  # same deck (title carries the id)
    else:
        assert faulty.netlist != d.netlist
    ac = runner.run_ac(faulty)
    tr = runner.run_tran(faulty, Stimulus(f_hz=_req().target_f0_hz, amp_a=_req().input_signal.amp_max_a))
    assert set(d.probe_nodes) <= set(ac.nodes) and set(d.probe_nodes) <= set(tr.nodes)
    m = measure.vpp(tr, "gain_out", tr.stimulus)
    assert m.value >= 0.0


def test_applicable_subset_on_two_stage_designs():
    two = _seed(1)
    skipped = [f.id for f in load_faults() if not applicable(two, f.mutation)]
    assert skipped == ["F01", "F13", "F26"]  # the bpf3 faults
    with pytest.raises(FaultNotApplicable):
        inject(two, get_fault("F01").mutation)
    single = _seed(3)
    assert not applicable(single, get_fault("F02").mutation)  # bpf2.R3 open: no bpf2
    assert applicable(single, get_fault("F30").mutation)  # reversed diode: det exists


def test_mutation_semantics():
    d = _seed(0)
    f01 = inject(d, get_fault("F01").mutation)
    assert f01.component("bpf3", "R2").value == pytest.approx(d.component("bpf3", "R2").value * 0.1)
    assert f01.stage("bpf3").actual["f0"] > d.stage("bpf3").actual["f0"]  # symptom: f0 shifts high
    f02 = inject(d, get_fault("F02").mutation)
    assert f02.component("bpf2", "R3").value == 1e12 and "R_bpf2_R3 bpf2_n2 bpf2_out 1e+12" in f02.netlist
    f16 = inject(d, get_fault("F16").mutation)  # swap bpf1.R1 <-> bpf1.R2
    assert f16.component("bpf1", "R1").value == d.component("bpf1", "R2").value
    assert f16.component("bpf1", "R2").value == d.component("bpf1", "R1").value
    f19 = inject(d, get_fault("F19").mutation)  # swap across stages tia.Rf <-> bpf1.R3
    assert f19.component("tia", "Rf").value == d.component("bpf1", "R3").value
    f20 = inject(d, get_fault("F20").mutation)
    assert f20.overrides == {"bpf2.vref": 0.0} and "V_bpf2_vref bpf2_vref 0 dc 0" in f20.netlist
    f23 = inject(d, get_fault("F23").mutation)
    assert f23.overrides == {"supply_v": 2.5} and "VCC vcc 0 dc 2.5" in f23.netlist and "VREF vref 0 dc 1.25" in f23.netlist
    f28 = inject(d, get_fault("F28").mutation)
    assert f28.overrides == {"bpf1.gbw": 1e5} and "X_bpf1 vref bpf1_n2 bpf1_out vcc 0 OPAMP_BEHAV GBW=100000" in f28.netlist
    assert "X_bpf2 vref bpf2_n2 bpf2_out vcc 0 OPAMP_BEHAV GBW=1e+06" in f28.netlist
    f30 = inject(d, get_fault("F30").mutation)
    assert f30.overrides == {"det.polarity": -1.0} and "D_det_D1 det_out gain_out D1N4148" in f30.netlist
    # explicit location wins over mutation.target; overrides accumulate on a chain of injections
    moved = inject(d, FaultMutation(op="scale", factor=2.0, target="bpf1.R1"), location="bpf2.R1")
    assert moved.component("bpf2", "R1").value == pytest.approx(2 * d.component("bpf2", "R1").value)
    assert moved.component("bpf1", "R1").value == d.component("bpf1", "R1").value
    twice = inject(f23, get_fault("F20").mutation)
    assert twice.overrides == {"supply_v": 2.5, "bpf2.vref": 0.0}


def test_injected_copies_get_fresh_ids_and_the_injector_seam_works():
    """Two faults (or two fixes) on one design never share an id; ``inject_labeled`` is the protocol's
    ``Injector(design, mutation, label)``."""
    d = _seed(0)
    f03, f07 = inject(d, get_fault("F03").mutation), inject(d, get_fault("F07").mutation)
    assert f03.id != f07.id and f03.netlist != f07.netlist and f03.parent_id == f07.parent_id == d.id
    fix = inject_labeled(d, FaultMutation(op="set", value=180e3, target="bpf1.R1"), "fix")
    assert fix.parent_id == d.id and fix.netlist.splitlines()[0].endswith("tag=fix")
    assert fix.component("bpf1", "R1").value == 180e3
    assert inject_labeled(d, get_fault("F03").mutation, "as diagnosed").id != f03.id
    with pytest.raises(TypeError):
        inject(d, get_fault("F03").mutation, "fix")  # location is keyword-only: a label can never be read as one


def test_missing_vref_holds_the_reference_pin_at_ground():
    """'0.0 = reference pin left at ground' (domain contract): the DC symptoms the library describes."""
    d = _seed(0)
    nominal = runner.run_op(d)
    f20 = runner.run_op(inject(d, get_fault("F20").mutation))  # bpf2.vref
    assert nominal.v("bpf2_out") == pytest.approx(1.65, abs=0.02) and f20.v("bpf2_out") < 0.1  # "DC near 0 V"
    f21 = runner.run_op(inject(d, get_fault("F21").mutation))  # tia.vref
    assert f21.v("tia_out") < 0.1
    f22 = runner.run_op(inject(d, get_fault("F22").mutation))  # gain.vref: + input still at 1.65 V, gain > 1
    assert f22.v("gain_out") > 3.2


def test_gain_stage_faults_are_distinguishable_from_a_good_board_and_from_each_other():
    """The seeds' gain stage is a real stage (gain >= ~3), so F04 / F10 / F18 / F22 / F29 all show."""
    stim = Stimulus(f_hz=2000, amp_a=_req().input_signal.amp_max_a)
    for d in seeded_designs(_req()):
        nominal = measure.vpp(runner.run_tran(d, stim), "gain_out", stim).value
        seen = {}
        for fid in ("F04", "F10", "F18", "F22", "F29"):
            tr = runner.run_tran(inject(d, get_fault(fid).mutation), stim)
            seen[fid] = (measure.vpp(tr, "gain_out", stim).value, measure.dc(tr, "gain_out", stim).value)
            sigma = max(0.02 * nominal, 0.01)
            assert abs(seen[fid][0] - nominal) > 3 * sigma or abs(seen[fid][1] - 1.65) > 0.5, (d.topology_label, fid)
        assert abs(seen["F22"][1] - seen["F10"][1]) > 1.0  # vref at ground pins gain_out high; Rg open does not


def test_every_non_subtle_fault_is_visible_on_some_probe():
    """Each fault's readings differ from the good board by more than the SPEC 12.3 measurement noise on at
    least one probe of the 3xMFB-Q5 seed (2 kHz at both amplitudes, or the DC probe); only the 'subtle'
    entries and the two no_fault cases may hide in the noise."""
    d = _seed(0)
    req = _req()
    stims = [Stimulus(f_hz=2000, amp_a=req.input_signal.amp_min_a), Stimulus(f_hz=2000, amp_a=req.input_signal.amp_max_a)]

    def readings(design):
        out = {}
        for st in stims:
            tr = runner.run_tran(design, st)
            for n in design.probe_nodes:
                out[(n, "vpp", st.amp_a)] = measure.vpp(tr, n, st).value
                out[(n, "dc", st.amp_a)] = measure.dc(tr, n, st).value
        op = runner.run_op(design)
        out.update({(n, "dc", "op"): op.v(n) for n in design.probe_nodes})
        return out

    nominal = readings(d)
    hidden = []
    for fault in load_faults():
        got = readings(inject(d, fault.mutation))
        worst = max(abs(got[k] - v) / max(0.02 * abs(v), 0.01) for k, v in nominal.items())
        if worst <= 1.0:
            hidden.append(fault.id)
    allowed = {f.id for f in load_faults() if f.subtle or f.kind == "no_fault"}
    assert set(hidden) <= allowed, hidden


def test_invalid_combinations_raise_value_error():
    d = _seed(0)
    with pytest.raises(ValueError):
        inject(d, FaultMutation(op="scale", factor=2.0, target="supply"))
    with pytest.raises(ValueError):
        inject(d, FaultMutation(op="set_param", param="gbw", param_value=1e5, target="bpf1.vref"))
    with pytest.raises(ValueError):
        inject(d, FaultMutation(op="set", value=1.0, target="det.D1"))
    with pytest.raises(ValueError):
        inject(d, FaultMutation(op="set_param", param="polarity", param_value=-1, target="bpf1.R1"))
    with pytest.raises(FaultNotApplicable):
        inject(d, FaultMutation(op="set_param", param="gbw", param_value=1e5, target="det.opamp"))
    with pytest.raises(FaultNotApplicable):
        inject(d, FaultMutation(op="swap_with", swap_with="bpf1.C1", target="bpf1.R1"))


@pytest.mark.parametrize(
    "mutation",
    [
        {"op": "set", "value": 0.0, "target": "gain.Rf"},
        {"op": "set", "value": float("inf"), "target": "gain.Rf"},
        {"op": "scale", "factor": 0.0, "target": "bpf1.C1"},
        {"op": "scale", "factor": float("nan"), "target": "bpf1.C1"},
        {"op": "set_param", "param": "vcc", "param_value": -5.0, "target": "supply"},
        {"op": "set_param", "param": "gbw", "param_value": 0.0, "target": "bpf1.opamp"},
        {"op": "set_param", "param": "vref", "param_value": float("nan"), "target": "bpf1.vref"},
        {"op": "set_param", "param": "vref", "param_value": 4.0, "target": "bpf1.vref"},
        {"op": "set_param", "param": "polarity", "param_value": 0.5, "target": "det.D1"},
    ],
)
def test_meaningless_values_are_value_errors_before_any_deck(mutation):
    """A value no board can have is the caller's mistake (``invalid_args``), not a simulation error, and a
    negative supply no longer gives a plausible-looking prediction."""
    with pytest.raises(ValueError):
        inject(_seed(0), FaultMutation(**mutation))


def test_faults_change_what_the_bench_would_see():
    d = _seed(0)
    stim = Stimulus(f_hz=2000, amp_a=_req().input_signal.amp_max_a)
    nominal = runner.run_tran(d, stim)
    opened = runner.run_tran(inject(d, get_fault("F09").mutation), stim)  # bpf1.R1 open
    assert measure.vpp(opened, "bpf1_out", stim).value < 0.05 * measure.vpp(nominal, "bpf1_out", stim).value
    reversed_ = runner.run_tran(inject(d, get_fault("F30").mutation), stim)
    assert measure.det_v(reversed_, stim).value < 0 < measure.det_v(nominal, stim).value
