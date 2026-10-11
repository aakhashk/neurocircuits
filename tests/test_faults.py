from __future__ import annotations

import re

import pytest
from app.domain import FAULT_KINDS
from app.faults.library import base_rates, get_fault, load_faults
from pydantic import ValidationError

LOCATION_RE = re.compile(r"^(?:(tia|bpf[123]|gain|det)\.(R[fg123]|C[f12]|D1|vref|opamp)|supply|none)$")


def test_library_size_and_coverage():
    faults = load_faults()
    assert len(faults) >= 25
    assert {f.kind for f in faults} == set(FAULT_KINDS)
    assert len({f.id for f in faults}) == len(faults)
    stages = {f.location.split(".")[0] for f in faults}
    assert {"tia", "bpf1", "bpf2", "bpf3", "gain", "det", "supply"} <= stages


def test_counts_of_special_cases():
    faults = load_faults()
    no_fault = [f for f in faults if f.kind == "no_fault"]
    subtle = [f for f in faults if f.subtle]
    assert len(no_fault) == 2 and all(f.location == "none" and f.mutation.is_no_op for f in no_fault)
    assert len(subtle) == 3
    for f in subtle:
        assert f.mutation.op == "scale" and f.mutation.factor in (0.7, 1.3)
        assert f.kind == "value_wrong"


def test_spec_examples_exact():
    f01, f02 = get_fault("F01"), get_fault("F02")
    assert (f01.kind, f01.location) == ("value_wrong", "bpf3.R2")
    assert f01.mutation.model_dump(exclude_none=True) == {"op": "scale", "factor": 0.1, "target": "bpf3.R2"}
    assert (f02.kind, f02.location) == ("open", "bpf2.R3")
    assert f02.mutation.model_dump(exclude_none=True) == {"op": "set", "value": 1e12, "target": "bpf2.R3"}


def test_mutations_are_self_contained():
    for f in load_faults():
        assert f.mutation.target == f.location, f.id


def test_prevalence_and_locations():
    faults = load_faults()
    assert all(f.prevalence > 0 for f in faults)
    assert sum(f.prevalence for f in faults) == pytest.approx(1.0, abs=0.02)
    for f in faults:
        assert LOCATION_RE.match(f.location), f.location
        assert f.description and f.symptom_hint
        if f.kind == "supply_sag":
            assert f.location == "supply" and f.mutation.param == "vcc"
        if f.kind == "missing_vref":
            assert f.location.endswith(".vref")
        if f.kind == "opamp_slow":
            assert f.location.endswith(".opamp") and f.mutation.param == "gbw"
        if f.kind == "reversed_diode":
            assert f.location == "det.D1"
        if f.kind == "swapped":
            assert f.mutation.op == "swap_with" and f.mutation.swap_with != f.location
        if f.kind == "wrong_cap_decade":
            assert ".C" in f.location and f.mutation.op == "scale"


def test_base_rates_and_lookup():
    rates = base_rates()
    assert set(rates) == set(FAULT_KINDS)
    assert sum(rates.values()) == pytest.approx(sum(f.prevalence for f in load_faults()))
    assert rates["value_wrong"] > rates["opamp_slow"]
    with pytest.raises(KeyError):
        get_fault("F999")


def test_library_cannot_be_mutated_by_callers():
    faults = load_faults()
    faults.clear()
    assert len(load_faults()) >= 25
    with pytest.raises(ValidationError):
        get_fault("F01").prevalence = 0.999
    assert get_fault("F01").prevalence == 0.15
