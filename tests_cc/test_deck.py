import pytest
from circuit_council.domain.errors import DeckRefused
from circuit_council.sim.deck import build_deck, parse_netlist
from circuit_council.sim.library import catalog_text, known_models, part_info
from conftest import RC_NETLIST


def test_parse_rc_netlist():
    p = parse_netlist(RC_NETLIST + ".tran 1u 5m\n.print tran v(out)\n+ v(in)\n")
    assert p.ok and p.title == "RC low-pass 1 kHz"
    assert [x.ref for x in p.parts] == ["VIN", "R1", "C1"] and p.nodes == ["in", "out"]
    assert p.analyses_found == [".tran 1u 5m"] and any("dropped .print" in w for w in p.warnings)
    deck = build_deck(p, ".ac dec 10 1 1k")
    assert deck.startswith("* RC low-pass 1 kHz") and ".subckt OPAMP_BEHAV" in deck and deck.rstrip().endswith(".end") and ".ac dec 10 1 1k" in deck


def test_title_detection():
    assert parse_netlist("Sallen-Key low pass filter\nR1 a 0 1k\n").title == "Sallen-Key low pass filter"
    assert parse_netlist("RC low-pass filter 1 kHz\nR1 a 0 1k\n").title == "RC low-pass filter 1 kHz"
    p = parse_netlist("R1 in out 1k\nC1 out 0 1n\n")
    assert p.title == "Circuit Council" and [x.ref for x in p.parts] == ["R1", "C1"]


def test_models_and_subckts():
    p = parse_netlist("""* opamp
VCC vcc 0 DC 5
X1 in out out vcc 0 OPAMP GBW=2e6
Q1 c b 0 Q2N3904
M1 d g 0 0 M2N7000
D1 a k LED_RED
.model MYD D(is=1e-12)
D2 a k MYD
""")
    assert p.ok, p.errors
    x = p.parts[1]
    assert x.kind == "X" and x.nodes == ["in", "out", "out", "vcc", "0"] and x.model == "OPAMP"
    assert p.parts[2].model == "Q2N3904" and p.parts[3].nodes == ["d", "g", "0", "0"] and p.parts[3].model == "M2N7000"
    assert "myd" in p.defined_models and "opamp" in known_models() and "ne555" in known_models()


def test_unknown_model_duplicate_ref_and_no_ground():
    p = parse_netlist("* x\nX1 a b c d e LM324\nR1 a b 1k\nR1 b c 1k\n")
    assert not p.ok
    assert any("unknown part model 'lm324'" in e for e in p.errors) and any("duplicate" in e for e in p.errors) and any("no ground" in e for e in p.errors)


def test_refused_lines():
    with pytest.raises(DeckRefused):
        parse_netlist("* x\nR1 a 0 1k\n.control\nshell ls\n.endc\n")
    with pytest.raises(DeckRefused):
        parse_netlist("* x\nR1 a 0 1k\n.include /etc/passwd\n")
    with pytest.raises(DeckRefused):
        parse_netlist("* x\nR1 a 0 1k\n.weird 1\n")


def test_xspice_and_file_devices_refused():
    with pytest.raises(DeckRefused):
        parse_netlist("* x\nR1 a 0 1k\nA1 a b fsrc\n.model fsrc filesource(file=\"/etc/passwd\")\n")
    with pytest.raises(DeckRefused):
        parse_netlist("* x\nV1 a 0 wavefile=\"x.wav\"\nR1 a 0 1k\n")
    p = parse_netlist("* a title\nwith a second line\nR1 a 0 1k\n")
    assert "\n" not in p.title


def test_catalog():
    text = catalog_text()
    assert "NE555" in text and "OPAMP" in text and "LED_RED" in text
    info = part_info("ne555")
    assert info and info["pins"][0] == "gnd" and part_info("nope") is None
