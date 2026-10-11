import asyncio

import pytest
from circuit_council.agents.tools import MeasurementStore, StepScope, ToolSurface
from circuit_council.domain.tools import StepBudget
from conftest import RC_NETLIST

pytestmark = pytest.mark.spice


def surface(brief, tmp_path, calls=10):
    s = ToolSurface(brief, MeasurementStore(), tmp_path)
    s.begin_step(StepScope(agent="minimalist", phase="design", round=1, budget=StepBudget(max_tool_calls=calls)))
    return s


def test_simulate_and_checks(brief, tmp_path):
    s = surface(brief, tmp_path)
    out = asyncio.run(s.simulate(netlist=RC_NETLIST, analysis="ac", at_hz=[1000]))
    assert out["analysis"] == "ac" and "measurements" in out
    metrics = {(m["node"], m["metric"], m.get("at_hz")): m for m in out["measurements"]}
    assert metrics[("out", "f_3db_hz", None)]["value"] == pytest.approx(1000, rel=0.02)
    assert metrics[("out", "gain_db", 1000)]["value"] == pytest.approx(-3, abs=0.2)
    assert all(m["id"] in s.store for m in out["measurements"])
    res = asyncio.run(s.run_checks(netlist=RC_NETLIST))
    assert res["all_passed"] and res["hard_passed"] and len(res["results"]) == 4 and res["results"][0]["measurement_id"] in s.store
    info = asyncio.run(s.part_info(name="OPAMP"))
    assert info["pins"] == ["inp", "inn", "out", "vcc", "vee"]
    bad = asyncio.run(s.part_info(name="LM324"))
    assert bad["error_kind"] == "unknown_part" and "NE555" in bad["known"]
    records = s.end_step()
    assert [r.tool for r in records] == ["simulate", "run_checks", "part_info", "part_info"] and records[3].ok is False
    assert records[1].measurement_ids and s.scope is None


def test_bad_arguments_and_budget(brief, tmp_path):
    s = surface(brief, tmp_path, calls=2)
    assert asyncio.run(s.simulate(netlist="x", analysis="ac"))["error_kind"] == "bad_arguments"
    assert asyncio.run(s.simulate(netlist=RC_NETLIST, analysis="noise"))["error_kind"] == "bad_arguments"
    assert asyncio.run(s.part_info(name="OPAMP"))["error_kind"] == "budget_exhausted"
    s2 = surface(brief, tmp_path)
    r = asyncio.run(s2.simulate(netlist="* x\nR1 a b 1k\n", analysis="op"))
    assert r["error_kind"] == "bad_netlist" and "no ground" in r["error"]
    r2 = asyncio.run(s2.simulate(netlist=RC_NETLIST, analysis="tran", t_stop=2e-3, nodes=["out", "zzz"]))
    assert r2["analysis_line"] == ".tran 1e-06 0.002" and any("zzz" in w for w in r2["warnings"])


def test_render_schematic_tool(brief, tmp_path):
    s = surface(brief, tmp_path)
    r = asyncio.run(s.render_schematic(code="d += elm.Resistor().label('R1 1.59k')\nd += elm.Capacitor().down().label('C1')\n", netlist=RC_NETLIST))
    assert r["ok"] and r["missing_labels"] == ["VIN"] and (tmp_path / "schematics").exists()
    bad = asyncio.run(s.render_schematic(code="import os\n"))
    assert bad["error_kind"] == "bad_schematic"
