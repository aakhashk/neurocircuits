import pytest
from circuit_council.agents.roster import agent_ids
from circuit_council.llm.backend_test import design_for, e12, family_of, make_brief, numbers_of
from circuit_council.sim.deck import parse_netlist


def test_parsing_helpers():
    assert family_of("blink an LED") == "blink" and family_of("a high-pass filter") == "highpass" and family_of("gain 10 amplifier") == "amplifier"
    assert numbers_of("cutoff 2.2 kHz, 500 mVpp, 5 V supply") == {"f": 2200.0, "vpp": 0.5, "supply": 5.0}
    assert e12(1590) == 1500 and e12(4.9e-9) == pytest.approx(4.7e-9) and e12(0.097) == pytest.approx(0.1)


@pytest.mark.parametrize("request_", ["RC low-pass filter with 1 kHz cutoff", "blink an LED at 2 Hz", "amplifier with gain 10", "high-pass filter 200 Hz"])
def test_every_agent_produces_a_parseable_netlist(request_):
    brief = make_brief(request_)
    assert brief.checks and brief.analyses
    labels = set()
    for agent in agent_ids(6):
        for fix in (False, True):
            d = design_for(agent, brief.model_dump(mode="json"), flawed=False, fix=fix)
            p = parse_netlist(d["netlist"])
            assert p.ok, (agent, request_, p.errors)
            assert set(brief.node_names) & set(p.nodes + ["0"]), (agent, request_)
            if not fix:
                labels.add(d["label"])
    assert len(labels) >= 2, "agents should not all propose the same design"


@pytest.mark.parametrize("f", [0.5, 2.0, 150.0, 1000.0, 20000.0])
def test_blinker_resistors_stay_sensible_at_any_rate(f):
    import re

    from circuit_council.llm.backend_test import blink_designs

    for agent in agent_ids(4):
        for fix in (False, True):
            d = blink_designs(agent, f, 9.0, flawed=False, fix=fix)
            for ln in d["netlist"].splitlines():
                if re.match(r"^R(A|B|4) ", ln):
                    val = ln.split()[3].lower()
                    num = float(re.match(r"[\d.]+", val).group()) * {"k": 1e3, "meg": 1e6}.get(re.sub(r"[\d.]+", "", val), 1.0)
                    assert 900 <= num <= 2e6, (agent, f, ln)


def test_canned_amplifier_checks_are_well_posed():
    brief = make_brief("amplifier with gain 10 for a 100 mVpp 1 kHz signal")
    gain = next(c for c in brief.checks if c.metric == "gain_db")
    assert gain.comparator == "between" and gain.passes(20.0) and not gain.passes(19.28)  # 9.2x is 8 percent low
    unity = make_brief("amplifier with gain 1 for a 100 mVpp 1 kHz signal")
    g1 = next(c for c in unity.checks if c.metric == "gain_db")
    assert g1.passes(0.3) and not g1.passes(0.6)  # 5 percent of the gain, not 5 percent of 0 dB
    assert any(c.metric == "f_3db_high_hz" for c in brief.checks) and not any(c.metric == "f_3db_hz" for c in brief.checks)
