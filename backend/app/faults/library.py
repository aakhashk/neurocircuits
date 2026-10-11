"""The fault library (SPEC 14): load, look up, and base rates per kind.

``FaultSpec`` / ``FaultMutation`` are frozen, so the cached instances can be shared; the list itself is
copied on every call so a caller sorting or clearing it cannot affect the next run.
"""

from __future__ import annotations

from functools import cache
from pathlib import Path

from pydantic import TypeAdapter

from app.domain.design import FaultSpec
from app.yamlutil import yaml_load_path

FAULTS_PATH = Path(__file__).with_name("beacon_faults.yaml")
_ADAPTER = TypeAdapter(list[FaultSpec])


@cache
def _load_faults(path: Path) -> tuple[FaultSpec, ...]:
    faults = _ADAPTER.validate_python(yaml_load_path(path))
    ids = [f.id for f in faults]
    dupes = sorted({i for i in ids if ids.count(i) > 1})
    if dupes:
        raise ValueError(f"duplicate fault ids in {path.name}: {dupes}")
    return tuple(faults)


def load_faults(path: Path = FAULTS_PATH) -> list[FaultSpec]:
    """The library in file order (a new list each call)."""
    return list(_load_faults(path))


def get_fault(fault_id: str) -> FaultSpec:
    for fault in _load_faults(FAULTS_PATH):
        if fault.id == fault_id:
            return fault
    raise KeyError(fault_id)


def base_rates() -> dict[str, float]:
    """Prevalence summed per fault kind; the phase-2 prior uses these (SPEC 12.2)."""
    rates: dict[str, float] = {}
    for fault in _load_faults(FAULTS_PATH):
        rates[fault.kind] = rates.get(fault.kind, 0.0) + fault.prevalence
    return rates
