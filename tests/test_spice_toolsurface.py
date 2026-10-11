"""Tool surface (SPEC 9.5, 10.3): typed args, budget exhaustion as a payload, records, measurement store,
no raw netlists from agents, phase gating, per-step scope under concurrency."""

from __future__ import annotations

import asyncio
import json
from functools import cache

import pytest
from app.circuits.seeds import seed_specs, seeded_designs
from app.domain.errors import ProtocolError, SimError
from app.domain.tools import StepBudget, ToolCallRecord
from app.protocol.interfaces import MeasurementStore
from app.scenarios.loader import load_requirement
from app.spice import runner, suite
from app.spice.toolsurface import INVALID_CALLS_MAX, TOOL_NAMES, DesignRegistry, StepScope, ToolSurface

pytestmark = pytest.mark.spice


@pytest.fixture(autouse=True, scope="module")
def _shared_cache(tmp_path_factory):
    runner.set_cache_dir(tmp_path_factory.getbasetemp() / "simcache")


@cache
def _req():
    return load_requirement("beacon_2khz")


@cache
def _seeds():
    return tuple(seeded_designs(_req()))


def _surface(**kw) -> ToolSurface:
    ts = ToolSurface(_req(), mc_samples=4, **kw)
    for d in _seeds():
        ts.registry.register(d)
    return ts


def _specs(label: str = "2xMFB-Q3") -> list[dict]:
    return [s.model_dump() for s in seed_specs(_req(), label)]


def test_tool_specs_cover_the_six_tools():
    specs = ToolSurface.tool_specs()
    assert tuple(specs) == TOOL_NAMES
    for name, (model, desc) in specs.items():
        schema = model.model_json_schema()
        assert schema["type"] == "object" and desc and schema.get("additionalProperties") is False
        assert hasattr(ToolSurface, name)
    assert "n" not in specs["monte_carlo"][0].model_json_schema()["properties"]  # SPEC 10.3: fixed sample count


async def test_budget_exhaustion_is_a_payload_not_an_exception():
    ts = _surface()
    scope = StepScope(agent="headroom", phase="design", round=2, budget=StepBudget(max_tool_calls=2, max_mc_runs=1))
    ts.begin_step(scope)
    did = _seeds()[1].id
    r1 = await ts.monte_carlo(design_id=did)
    assert "error" not in r1 and r1["yield"] >= 0 and r1["n"] == 4 and r1["budget_remaining"] == {"tool_calls": 1, "mc_runs": 0}
    r2 = await ts.monte_carlo(design_id=did)
    assert r2["error_kind"] == "budget_exhausted" and "Monte Carlo" in r2["error"]
    assert r2["budget_remaining"] == {"tool_calls": 1, "mc_runs": 0}
    r3 = await ts.simulate(design_id=did, analysis="op")
    assert "error" not in r3 and ts.remaining == {"tool_calls": 0, "mc_runs": 0}
    r4 = await ts.simulate(design_id=did, analysis="op")
    assert r4["error_kind"] == "budget_exhausted" and "2 of 2 tool calls" in r4["error"]
    assert r4["budget_remaining"] == {"tool_calls": 0, "mc_runs": 0}
    recs = ts.end_step()
    assert [(r.tool, r.ok) for r in recs] == [("monte_carlo", True), ("monte_carlo", False), ("simulate", True), ("simulate", False)]
    assert all(isinstance(r, ToolCallRecord) and r.agent == "headroom" and r.round == 2 and r.phase == "design" for r in recs)
    assert recs[0].measurement_ids and ts.measurements.get(recs[0].measurement_ids[0]).name == "mc_yield"
    assert ts.scope is None and ts.remaining == {"tool_calls": None, "mc_runs": None}
    # after end_step there is no budget: direct use always works
    assert "error" not in await ts.simulate(design_id=did, analysis="op")


async def test_monte_carlo_sample_count_and_seed_are_fixed():
    ts = _surface()
    did = _seeds()[0].id
    bad = await ts.monte_carlo(design_id=did, n=500, seed=1)
    assert bad["error_kind"] == "invalid_args"  # extra keys are refused, never silently ignored
    a = await ts.monte_carlo(design_id=did)
    b = await ts.monte_carlo(design_id=did)
    assert a["n"] == b["n"] == 4 and a["seed"] == b["seed"] == 0 and a["yield"] == b["yield"]


async def test_calls_that_did_no_work_do_not_consume_budget_but_are_capped():
    ts = _surface()
    ts.begin_step(StepScope(agent="kit", budget=StepBudget(max_tool_calls=1)))
    bad = await ts.simulate(design_id=_seeds()[0].id, analysis="bogus")
    assert bad["error_kind"] == "invalid_args" and ts.remaining["tool_calls"] == 1 and bad["budget_remaining"]["tool_calls"] == 1
    unknown = await ts.simulate(design_id="nope", analysis="op")
    assert unknown["error_kind"] == "unknown_id" and ts.remaining["tool_calls"] == 1
    assert [r.ok for r in ts.records] == [False, False]
    for _ in range(INVALID_CALLS_MAX - 2):
        await ts.simulate(design_id="nope", analysis="op")
    refused = await ts.simulate(design_id=_seeds()[0].id, analysis="op")
    assert refused["error_kind"] == "budget_exhausted" and "invalid arguments" in refused["error"]


async def test_solve_compile_simulate_round_trip_records_measurements():
    store = MeasurementStore()
    ts = ToolSurface(_req(), registry=DesignRegistry(), measurements=store, mc_samples=4)
    ts.begin_step(StepScope(agent="selectivity", round=1))
    solved = await ts.solve_template(template="mfb_bpf", params={"f0": 2000, "Q": 3, "gain": 3})
    assert {c["role"] for c in solved["components"]} == {"R1", "R2", "R3", "C1", "C2"}
    assert all(c["in_kit"] for c in solved["components"]) and solved["actual"]["f0"] == pytest.approx(2000, rel=0.05)
    assert solved["warnings"] == []
    compiled = await ts.compile_design(stages=_specs(), topology_label="2xMFB-Q3")
    did = compiled["design_id"]
    assert did in ts.registry and compiled["opamp_count"] == 4 and compiled["not_in_kit"] == []
    assert compiled["probe_nodes"] == ["tia_out", "bpf1_out", "bpf2_out", "gain_out", "det_out"]
    assert compiled["pin_hints"]["bpf1_out"] == "U1 pin 7 (MCP6004 output B)"
    ac = await ts.simulate(design_id=did, analysis="ac", args={"f_hz": [1800]})
    names = {m["name"] for m in ac["measurements"]}
    assert names == {"gain_db", "rejection_db", "f0_actual", "q_actual"}
    assert any(m["name"] == "gain_db" and m["stimulus"]["f_hz"] == 1800 for m in ac["measurements"])
    assert ac["measurement_ids"] == [m["id"] for m in ac["measurements"]] and len(store) == len(ac["measurement_ids"])
    assert store.resolve(ac["measurement_ids"][:2])[0].name == "gain_db"
    scalar = await ts.simulate(design_id=did, analysis="ac", args={"f_hz": 1700})
    assert any(m["name"] == "gain_db" and m["stimulus"]["f_hz"] == 1700 for m in scalar["measurements"])
    typo = await ts.simulate(design_id=did, analysis="ac", args={"freq": 1700})
    assert typo["error_kind"] == "invalid_args" and "freq" in typo["error"]
    tr = await ts.simulate(design_id=did, analysis="tran", args={"amp": "min", "f_hz": 2000})
    assert {m["name"] for m in tr["measurements"]} == {"vpp", "dc", "clip_fraction", "headroom_v", "det_v", "settling_s"}
    assert tr["stimulus"]["amp_a"] == _req().input_signal.amp_min_a
    op = await ts.simulate(design_id=did, analysis="op")
    assert {m["name"] for m in op["measurements"]} == {"dc"} and all(m["stimulus"] is None for m in op["measurements"])
    assert all(m["source"] == "sim" for m in ac["measurements"] + tr["measurements"] + op["measurements"])
    recs = ts.end_step()
    assert [r.tool for r in recs] == ["solve_template", "compile_design", "simulate", "simulate", "simulate", "simulate", "simulate"]
    assert [r.ok for r in recs] == [True, True, True, True, False, True, True]
    with pytest.raises(ProtocolError):
        store.resolve(["not-an-id"])


async def test_agents_cannot_put_netlist_lines_into_a_deck():
    """SPEC 9.5 / 24.8a: the free-text label is a one-line name; stage ids follow the contract."""
    ts = _surface()
    injected = "3xMFB-Q5\nRX_INJECTED bpf1_out 0 10\n.control\necho INJECTED\n.endc"
    r = await ts.compile_design(stages=_specs("3xMFB-Q5"), topology_label=injected)
    assert r["error_kind"] == "invalid_args"
    r = await ts.compile_design(stages=_specs("3xMFB-Q5"), topology_label="3xMFB-Q5 tuned")
    assert "error" not in r
    deck = ts.registry.get(r["design_id"]).netlist
    assert ".control" not in deck and deck.splitlines()[0].startswith("* circuit-council 3xMFB-Q5 tuned design_id=")
    renamed = _specs("2xMFB-Q3")
    renamed[1]["stage_id"], renamed[2]["stage_id"] = "f1", "f2"
    r = await ts.compile_design(stages=renamed)
    assert r["error_kind"] == "invalid_args" and "bpf1" in r["error"]
    sneaky = _specs("2xMFB-Q3")
    sneaky[0]["stage_id"] = "tia\n.control"
    assert (await ts.compile_design(stages=sneaky))["error_kind"] == "invalid_args"


async def test_compare_and_predict_probe():
    ts = _surface()
    a, b = _seeds()[0].id, _seeds()[1].id
    table = await ts.compare(design_id_a=a, design_id_b=b, measurement_names=["rejection_db", "det_v"])
    assert table["rows"] and {r["name"] for r in table["rows"]} == {"rejection_db", "det_v"}
    rej = [r for r in table["rows"] if r["name"] == "rejection_db" and r["node"] == "bpf1_out" and r["at"] == "1500Hz"][0]
    assert rej["a"] is not None and rej["b"] is not None and rej["delta"] == pytest.approx(rej["b"] - rej["a"])
    assert all(ts.measurements.get(r["id_a"]) is not None for r in table["rows"] if r["id_a"])
    assert any(r["at"] == "2000Hz/min" for r in table["rows"] if r["name"] == "det_v")
    assert len(table["measurement_ids"]) == len(set(table["measurement_ids"]))
    # only the measurements behind the rows are returned and recorded, as ids (the rows carry the values)
    behind = {r["id_a"] for r in table["rows"]} | {r["id_b"] for r in table["rows"]}
    assert set(table["measurement_ids"]) == behind - {None} and "measurements" not in table
    assert any(r["node"] == "bpf3_out" and r["b"] is None for r in table["rows"])  # only design a has bpf3
    pred = await ts.predict_probe(
        design_id=b, fault_mutation={"op": "scale", "factor": 10, "target": "bpf2.R1"}, node="bpf2_out", stimulus="bpf2_out@2000Hz/max"
    )
    assert set(pred["prediction"]) == {"vpp_mean", "vpp_sigma", "dc_mean", "dc_sigma"}
    assert pred["stimulus"]["f_hz"] == 2000 and set(pred["all_nodes"]) == set(_seeds()[1].probe_nodes)
    nominal = await ts.predict_probe(design_id=b, fault_mutation=None, node="bpf2_out", stimulus={"f_hz": 2000, "amp_a": _req().input_signal.amp_max_a})
    assert nominal["prediction"]["vpp_mean"] > pred["prediction"]["vpp_mean"]
    dc = await ts.predict_probe(design_id=b, node="gain_out", stimulus=None)
    assert dc["prediction"]["vpp_mean"] == 0.0
    na = await ts.predict_probe(design_id=b, fault_mutation={"op": "scale", "factor": 10, "target": "bpf3.R1"}, node="bpf2_out")
    assert na["error_kind"] == "fault_not_applicable"
    bad_node = await ts.predict_probe(design_id=b, node="bpf9_out")
    assert bad_node["error_kind"] == "invalid_args"
    mismatch = await ts.predict_probe(design_id=b, node="tia_out", stimulus="bpf2_out@2000Hz/max")
    assert mismatch["error_kind"] == "invalid_args" and "differ" in mismatch["error"]


async def test_compare_validates_names_and_stays_small():
    ts = _surface()
    a, b = _seeds()[0].id, _seeds()[2].id
    typo = await ts.compare(design_id_a=a, design_id_b=b, measurement_names=["rejection"])
    assert typo["error_kind"] == "invalid_args" and "rejection" in typo["error"]
    default = await ts.compare(design_id_a=a, design_id_b=b)
    assert {r["name"] for r in default["rows"]} == {"rejection_db", "clip_fraction", "headroom_v", "det_v", "f0_actual", "q_actual"}
    assert len(json.dumps(default)) < 25_000  # was ~76 kB with every measurement dict of both designs


async def test_bad_simulate_args_are_invalid_args_never_exceptions():
    """list / dict / bool / zero / string frequencies and amplitudes come back as payloads (SPEC 9.5), recorded,
    without using the budget; a JSON null for an optional key means "not given" (it used to raise TypeError)."""
    ts = _surface()
    did = _seeds()[0].id
    ts.begin_step(StepScope(agent="headroom", budget=StepBudget(max_tool_calls=3)))
    for args in ({"f_hz": [2000]}, {"amp_a": {"x": 1}}, {"f_hz": 0}, {"f_hz": True}, {"amp_a": -1e-6},
                 {"amp": "huge"}, {"amp": "min", "amp_a": 1e-6}, {"f_hz": "2000"}):  # fmt: skip
        r = await ts.simulate(design_id=did, analysis="tran", args=args)
        assert r["error_kind"] == "invalid_args", (args, r)
        ts._step.get().invalid = 0  # keep the per-step invalid-call cap out of this loop
    assert ts.remaining["tool_calls"] == 3 and len(ts.records) == 8 and not any(r.ok for r in ts.records)
    for args in ({"amp_a": None}, {"f_hz": None, "amp": "max"}):
        r = await ts.simulate(design_id=did, analysis="tran", args=args)
        assert "error" not in r and r["stimulus"] == {"f_hz": 2000.0, "amp_a": _req().input_signal.amp_max_a, "kind": "sine"}
    for args in ({"f_hz": 5}, {"f_hz": [2000, None]}, {"f_hz": "2000"}):
        r = await ts.simulate(design_id=did, analysis="ac", args=args)
        assert r["error_kind"] == "invalid_args", (args, r)
        ts._step.get().invalid = 0
    ok = await ts.simulate(design_id=did, analysis="ac", args={"f_hz": 50_000})  # beyond 20 kHz: the sweep widens
    assert "error" not in ok and any(m["stimulus"]["f_hz"] == 50_000 for m in ok["measurements"] if m["name"] == "gain_db")


async def test_nested_tool_arguments_refuse_unknown_keys():
    ts = _surface()
    specs = _specs("2xMFB-Q3")
    specs[1]["component_values"] = {"R1": 47000}  # misspelled "components"
    r = await ts.compile_design(stages=specs)
    assert r["error_kind"] == "invalid_args" and "component_values" in r["error"]
    b = _seeds()[1].id
    ts.begin_step(StepScope(agent="kit", phase="debug", step=1))
    r = await ts.predict_probe(design_id=b, node="bpf2_out", fault_mutation={"op": "scale", "facter": 10, "target": "bpf2.R1"})
    assert r["error_kind"] == "invalid_args"
    r = await ts.predict_probe(design_id=b, node="bpf2_out", stimulus={"f_hz": 2000, "amp_a": 1e-6, "amplitude": 9})
    assert r["error_kind"] == "invalid_args" and "amplitude" in r["error"]
    upper = await ts.predict_probe(design_id=b, node="BPF2_OUT", stimulus="BPF2_OUT@2000HZ/MAX")
    assert "error" not in upper and upper["node"] == "bpf2_out"  # node names are case-insensitive, like probe keys


async def test_fault_errors_and_budget_accounting():
    """A hypothesis about an absent stage did no work (refunded); a meaningless value is invalid_args."""
    ts = _surface()
    b = _seeds()[1].id  # 2xMFB-Q3: no bpf3
    ts.begin_step(StepScope(agent="assembly", phase="debug", step=1, budget=StepBudget(max_tool_calls=1)))
    na = await ts.predict_probe(design_id=b, node="bpf2_out", fault_mutation={"op": "scale", "factor": 0.1, "target": "bpf3.R2"})
    assert na["error_kind"] == "fault_not_applicable" and ts.remaining["tool_calls"] == 1
    for mutation in (
        {"op": "set", "value": 0.0, "target": "gain.Rf"},
        {"op": "scale", "factor": -1.0, "target": "gain.Rf"},
        {"op": "set_param", "param": "vcc", "param_value": -5.0, "target": "supply"},
        {"op": "set_param", "param": "gbw", "param_value": 0.0, "target": "bpf1.opamp"},
        {"op": "set_param", "param": "vref", "param_value": 7.0, "target": "bpf1.vref"},
    ):
        r = await ts.predict_probe(design_id=b, node="gain_out", fault_mutation=mutation)
        assert r["error_kind"] == "invalid_args", (mutation, r)
        ts._step.get().invalid = 0
    assert ts.remaining["tool_calls"] == 1


async def test_predict_probe_bounds_stimulus_and_mutation_like_simulate():
    """Review fix: predict_probe's stimulus skipped simulate's limits (a 1 uHz sine held every ngspice slot until
    the timeout; 1e6 A returned megavolts on a 3.3 V board). Each bound is invalid_args and uses no budget."""
    from app.spice.toolsurface import FaultMutationArgs, PredictProbeArgs, StimulusArgs

    inf = float("inf")
    for stim in (
        {"f_hz": 1e-6, "amp_a": 1e-6},  # below F_HZ_MIN: the timeout case
        {"f_hz": 2000, "amp_a": 1e6},  # megavolt "prediction"
        {"f_hz": inf, "amp_a": 1e-6},  # used to be a ZeroDivisionError
        {"f_hz": 2000, "amp_a": float("nan")},
        {"f_hz": 2e5, "amp_a": 1e-6},
        {"f_hz": 0, "amp_a": 1e-6},  # a 0 Hz sine; the DC probe is stimulus null
        {"f_hz": 2000, "amp_a": 1e-6, "kind": "dc"},
    ):
        with pytest.raises(ValueError):
            StimulusArgs.model_validate(stim)
    assert StimulusArgs.model_validate({"f_hz": 10, "amp_a": 1e-3}).f_hz == 10
    assert StimulusArgs.model_validate({"f_hz": 0, "amp_a": 2e-6, "kind": "dc"}).kind == "dc"
    for mutation in (
        {"op": "set", "value": 1e300, "target": "gain.Rf"},
        {"op": "set", "value": inf, "target": "gain.Rf"},
        {"op": "scale", "factor": 1e9, "target": "gain.Rf"},
        {"op": "scale", "factor": 1e-9, "target": "gain.Rf"},
        {"op": "set_param", "param": "vcc", "param_value": 300.0, "target": "supply"},
        {"op": "set_param", "param": "gbw", "param_value": 1e12, "target": "bpf1.opamp"},
        {"op": "set_param", "param": "polarity", "param_value": 0.5, "target": "det.D1"},
    ):
        with pytest.raises(ValueError):
            FaultMutationArgs.model_validate(mutation)
    for ok in ({"op": "set", "value": 1e12, "target": "bpf2.R3"}, {"op": "set", "value": 1e-15, "target": "bpf1.C1"},
               {"op": "set_param", "param": "gbw", "param_value": 1e4, "target": "bpf1.opamp"},
               {"op": "set_param", "param": "polarity", "param_value": -1, "target": "det.D1"}):
        FaultMutationArgs.model_validate(ok)  # every library fault stays valid
    schema = PredictProbeArgs.model_json_schema()
    assert "maximum" in json.dumps(schema), "the bounds reach the tool schema the model sees"

    ts = _surface()
    b = _seeds()[1].id
    ts.begin_step(StepScope(agent="kit", phase="debug", step=1, budget=StepBudget(max_tool_calls=1)))
    r = await ts.predict_probe(design_id=b, node="det_out", stimulus={"f_hz": 2000, "amp_a": 1e6})
    assert r["error_kind"] == "invalid_args" and ts.remaining["tool_calls"] == 1
    r = await ts.predict_probe(design_id=b, node="det_out", fault_mutation={"op": "set", "value": 1e300, "target": "gain.Rf"})
    assert r["error_kind"] == "invalid_args" and ts.remaining["tool_calls"] == 1


async def test_predictor_for_follows_the_surfaces_current_card():
    """Review fix: agents' predict_probe used the run's original card; a step bound to an amended card (a
    constraint that changes opamp_gbw_hz) must predict with that card, as the protocol's predictions do."""
    seen: list[float] = []

    def predictor_for(card):
        seen.append(card.opamp_gbw_hz)

        async def predict(design, mutation, stimulus):
            raise AssertionError("not called")

        return predict

    ts = ToolSurface(_req(), predictor_for=predictor_for)
    ts.requirement = _req().model_copy(update={"opamp_gbw_hz": 5e5})
    ts.predictor  # noqa: B018 - the property builds the predictor for the current card
    assert seen == [5e5]
    fixed = ToolSurface(_req(), predictor=predictor_for(_req()), predictor_for=predictor_for)
    assert fixed.predictor is fixed._predictor and seen == [5e5, _req().opamp_gbw_hz]


async def test_monte_carlo_yield_names_the_spec_it_was_computed_against():
    ts = _surface()
    did = _seeds()[2].id
    card = await ts.monte_carlo(design_id=did)
    relaxed = await ts.monte_carlo(design_id=did, spec={"min_rejection_db": 0.0, "detect_threshold_v": 0.0})
    m_card = ts.measurements.get(card["measurement_ids"][0])
    m_relaxed = ts.measurements.get(relaxed["measurement_ids"][0])
    assert m_card.sim_id != m_relaxed.sim_id and m_card.sim_id.startswith(f"mc:{did}:0:4:")
    assert relaxed["spec"]["min_rejection_db"] == 0.0 and relaxed["spec_overrides"] == {"min_rejection_db": 0.0, "detect_threshold_v": 0.0}
    assert card["spec"]["min_rejection_db"] == _req().min_rejection_db and card["spec_overrides"] == {}
    assert "overridden" in relaxed["summary"] and "overridden" not in card["summary"]
    bad = await ts.monte_carlo(design_id=did, spec={"min_yield": 0.1})
    assert bad["error_kind"] == "invalid_args"


async def test_predict_probe_is_phase_2_only():
    ts = _surface()
    b = _seeds()[1].id
    ts.begin_step(StepScope(agent="kit", phase="design", round=1, budget=StepBudget(max_tool_calls=2)))
    r = await ts.predict_probe(design_id=b, node="gain_out", stimulus=None)
    assert r["error_kind"] == "not_available" and ts.remaining["tool_calls"] == 2
    ts.begin_step(StepScope(agent="kit", phase="debug", step=1))
    assert "error" not in await ts.predict_probe(design_id=b, node="gain_out", stimulus=None)


async def test_compare_returns_a_sim_error_payload(monkeypatch):
    ts = _surface()

    async def boom(*args, **kwargs):
        raise SimError("ngspice timed out after 0.001 s")

    monkeypatch.setattr(suite, "arun_tran", boom)
    r = await ts.compare(design_id_a=_seeds()[0].id, design_id_b=_seeds()[1].id)
    assert r["error_kind"] == "sim_error" and "timed out" in r["error"]
    assert ts.records[-1].tool == "compare" and not ts.records[-1].ok


async def test_concurrent_steps_keep_their_own_scope_and_budget():
    """The protocol gathers member steps; each begins its step in its own task on one shared surface."""
    ts = _surface()
    did = _seeds()[2].id

    async def step(agent: str, calls: int) -> list[ToolCallRecord]:
        ts.begin_step(StepScope(agent=agent, round=3, budget=StepBudget(max_tool_calls=calls)))
        for _ in range(calls + 1):
            await ts.simulate(design_id=did, analysis="op")
            await asyncio.sleep(0)
        return ts.end_step()

    kit, headroom = await asyncio.gather(step("kit", 1), step("headroom", 2))
    assert [r.agent for r in kit] == ["kit", "kit"] and [r.ok for r in kit] == [True, False]
    assert [r.agent for r in headroom] == ["headroom"] * 3 and [r.ok for r in headroom] == [True, True, False]
    assert sorted(r.agent for r in ts.records) == ["headroom"] * 3 + ["kit"] * 2
