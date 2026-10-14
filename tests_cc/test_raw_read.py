"""Legacy ngspice RAW headers lack the Program/Command dialect marker."""
import struct
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from circuit_council.config import get_settings
from circuit_council.domain.errors import SimError
from circuit_council.sim import engine


def legacy_raw(kind):
    complex_data = kind == "ac"
    axis = "frequency" if complex_data else "time"
    plot = {"ac": "AC Analysis", "tran": "Transient Analysis", "op": "Operating Point"}[kind]
    variables = [(axis, axis), ("v(out)", "voltage")] if kind != "op" else [("v(out)", "voltage")]
    header = f"Title: legacy ngspice\nDate: Tue Oct 13 12:00:00 2026\nPlotname: {plot}\nFlags: {'complex' if complex_data else 'real'}\nNo. Variables: {len(variables)}\nNo. Points: 2\nVariables:\n"
    header += "".join(f"\t{i}\t{name}\t{unit}\n" for i, (name, unit) in enumerate(variables))
    header += "Binary:\n"
    values = {"ac": [100, 0, 0.5, -0.25, 1000, 0, 0.2, -0.1], "tran": [0, 0.5, 0.001, 0.75], "op": [0.5, 0.75]}[kind]
    return header.encode() + struct.pack("<" + "d" * len(values), *values)


@pytest.mark.parametrize("kind", ["op", "ac", "tran"])
def test_legacy_raw_reads_real_and_complex_traces_without_dialect_marker(monkeypatch, kind):
    monkeypatch.setattr(type(get_settings()), "ngspice", lambda self: "ngspice")

    def simulate(argv, **kwargs):
        Path(argv[argv.index("-r") + 1]).write_bytes(legacy_raw(kind))
        return SimpleNamespace(returncode=0, stderr="")

    monkeypatch.setattr(engine.subprocess, "run", simulate)
    arrays, axis = engine._ngspice("* raw reader regression\nV1 out 0 DC 1\nR1 out 0 1k\n.end\n", kind)
    assert arrays["v(out)"] == pytest.approx([0.5 - 0.25j, 0.2 - 0.1j] if kind == "ac" else [0.5, 0.75])
    assert axis == {"op": "", "ac": "frequency", "tran": "time"}[kind]
    if axis:
        np.testing.assert_allclose(np.real(arrays[axis]), [100, 1000] if kind == "ac" else [0, 0.001])


def test_corrupt_raw_remains_a_simulation_error(monkeypatch):
    monkeypatch.setattr(type(get_settings()), "ngspice", lambda self: "ngspice")

    def simulate(argv, **kwargs):
        Path(argv[argv.index("-r") + 1]).write_bytes(legacy_raw("ac")[:-8])
        return SimpleNamespace(returncode=0, stderr="")

    monkeypatch.setattr(engine.subprocess, "run", simulate)
    with pytest.raises(SimError, match="could not read ngspice output"):
        engine._ngspice("* corrupt raw\nV1 out 0 DC 1\nR1 out 0 1k\n.end\n", "ac")
