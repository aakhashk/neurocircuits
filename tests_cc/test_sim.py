import asyncio

import pytest
from circuit_council.domain.errors import SimError
from circuit_council.sim import checks, engine
from circuit_council.sim.deck import build_deck, parse_netlist
from conftest import RC_NETLIST

pytestmark = pytest.mark.spice


def test_simulate_and_checks(brief):
    bundle = asyncio.run(checks.simulate(RC_NETLIST, brief, "v1"))
    assert bundle.ok and set(bundle.outputs) == {"tran", "ac", "op"} and len(bundle.records) == 3
    results, ms = checks.run_checks(bundle, brief, "v1")
    assert [r.passed for r in results] == [True, True, True, True] and len(ms) == 4 and all(m.source == "sim" for m in ms)
    assert results[0].measured == pytest.approx(1000, rel=0.02)
    val, why = checks.value_of(bundle, brief, "tran", "nope", "vpp")
    assert val is None and "not in the circuit" in why
    table = checks.node_metrics(bundle, brief, "tran", ["out"])
    assert table["out"]["vpp"] == pytest.approx(0.707, rel=0.02)
    again = asyncio.run(checks.simulate(RC_NETLIST, brief, "v1"))
    assert all(o.cached for o in again.outputs.values())


def test_bad_netlist_and_sim_error(brief):
    bundle = asyncio.run(checks.simulate("* x\nR1 in out 1k\n", brief, "v"))
    assert not bundle.ok and any("no ground" in e for e in bundle.parsed.errors)
    p = parse_netlist("* shorted sources\nV1 a 0 DC 1\nV2 a 0 DC 2\nR1 a 0 1k\n")
    with pytest.raises(SimError):
        engine.run(build_deck(p, ".op"), ".op", "op")
    assert engine.COUNTER["failed"] >= 1


def test_power_metric(brief):
    net = "* led\nVCC vcc 0 DC 5\nR1 vcc a 330\nD1 a 0 LED_RED\n"
    bundle = asyncio.run(checks.simulate(net, brief, "v", kinds=["op"]))
    i, _ = checks.value_of(bundle, brief, "op", "vcc", "i")
    p, _ = checks.value_of(bundle, brief, "op", "vcc", "power_w")
    assert i == pytest.approx(0.0093, abs=0.001) and p == pytest.approx(0.046, abs=0.006)


def test_source_current_and_power_are_signed_by_power(brief):
    net = "* rails\nVCC vcc 0 DC 9\nVEE vee 0 DC -9\nR1 vcc 0 9k\nR2 0 vee 9k\nVBAT bat 0 DC 3\nVCHG chg 0 DC 5\nR3 chg bat 100\n"
    bundle = asyncio.run(checks.simulate(net, brief, "v", kinds=["op"]))
    i_vee, _ = checks.value_of(bundle, brief, "op", "vee", "i")
    p_vee, _ = checks.value_of(bundle, brief, "op", "vee", "power_w")
    assert i_vee == pytest.approx(1e-3, rel=0.01) and p_vee == pytest.approx(9e-3, rel=0.01)  # a -9 V rail feeding the circuit
    i_bat, _ = checks.value_of(bundle, brief, "op", "vbat", "i")
    p_bat, _ = checks.value_of(bundle, brief, "op", "vbat", "power_w")
    assert i_bat == pytest.approx(-0.02, rel=0.01) and p_bat == pytest.approx(-0.06, rel=0.01)  # being charged: absorbs power


def test_corner_above_the_sweep_settles_a_lower_limit_check():
    from circuit_council.domain.brief import AnalysisSpec, Brief, Check, NodeSpec

    b = Brief(
        title="wide amp", purpose="x", nodes=[NodeSpec(name="in", role="input"), NodeSpec(name="out", role="output")], supply="none",
        analyses=[AnalysisSpec(kind="ac", f_start=10, f_stop=1e5, input_node="in")],
        checks=[Check(name="bandwidth", analysis="ac", node="out", metric="f_3db_high_hz", comparator=">", value=20e3),
                Check(name="corner", analysis="ac", node="out", metric="f_3db_hz", comparator=">", value=20e3)],
    )  # fmt: skip
    net = "* wideband\nVIN in 0 DC 0 AC 1\nE1 out 0 in 0 10\nRL out 0 10k\n"
    bundle = asyncio.run(checks.simulate(net, b, "v"))
    results, _ = checks.run_checks(bundle, b, "v")
    assert all(r.passed is True and r.bound == ">=" for r in results), [r.text() for r in results]
    assert ">= 100 kHz" in results[0].text()


def _run(net: str, line: str, kind: str):
    p = parse_netlist(net)
    assert p.ok, p.errors
    return engine.run(build_deck(p, line), line, kind)


def test_opamp_slew_rate_is_per_part():
    import numpy as np

    rates = {}
    for part in ("LM741", "TL072"):
        out = _run(f"* slew\nVCC vcc 0 DC 15\nVEE vee 0 DC -15\nVIN in 0 DC 0 PULSE(-5 5 10u 1n 1n 200u 400u)\nX1 in out out vcc vee {part}\nRL out 0 10k\n", ".tran 10n 100u", "tran")
        t, v = out.axis, np.real(out.trace("out"))
        rates[part] = 8.0 / (t[np.argmax(v > 4)] - t[np.argmax(v > -4)])
    assert rates["LM741"] == pytest.approx(0.5e6, rel=0.15) and rates["TL072"] == pytest.approx(13e6, rel=0.2)


def test_opamp_swing_depends_on_part_and_supply():
    from circuit_council.sim import metrics

    def swing(part: str, sup: float) -> float:
        net = f"* swing\nVCC vcc 0 DC {sup}\nVEE vee 0 DC {-sup}\nVIN in 0 DC 0 SIN(0 {sup} 1k)\nX1 in fb out vcc vee {part}\nRf out fb 9k\nRg fb 0 1k\nRL out 0 10k\n"
        out = _run(net, ".tran 2u 3m", "tran")
        return metrics.tran_metrics(out.axis, out.trace("out"), 1e-3)["vmax"]

    assert swing("OPAMP", 15) > 14.7 and 12.8 < swing("LM741", 15) < 13.8  # 1.5 V headroom, not 2.1 V or 30 mV
    assert 3.2 < swing("LM741", 5) < 3.8 and swing("MCP6002", 2.5) > 2.4
    assert abs(swing("LM741", 2.5)) < 0.1  # +-2.5 V is below the LM741's minimum supply: it does not amplify
