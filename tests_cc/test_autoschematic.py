"""The automatic schematic: every part of a netlist is drawn, labelled and placed without the model's help."""

import pytest
from circuit_council.domain.circuit import Part
from circuit_council.sim.autoschematic import (
    Layout,
    devices_of,
    draw_schematic,
    find_rails,
    pretty,
    value_text,
)
from circuit_council.sim.deck import parse_netlist

TONE = """* tone detector
VCC vcc 0 DC 5
VIN in 0 SIN(0 0.2 2000) AC 1
RL out 0 10k
RB1 vcc vref 10k
RB2 vref 0 10k
CIN in a0 1u
R11 a0 a1 22k
R13 a1 0 430
C11 a1 o1 10n
C12 a1 n1 10n
R12 n1 o1 150k
X1 vref n1 o1 vcc 0 MCP6002
D1 o1 env D1N4148
CE env 0 1u
RT1 vcc th 10k
RT2 th 0 12k
X3 env th out vcc 0 COMPARATOR
"""
FAN = """* fan switch
VCC vcc 0 DC 12
VS s1 0 PULSE(1.5 3.5 0 0.5 0.5 1m 1)
VN sense s1 SIN(0 0.04 50)
RL vcc fan 60
D1 fan vcc D1N4148
R1 vcc ref 39k
R2 ref 0 10k
Rin sense inp 10k
Rf out inp 390k
X1 inp ref out vcc 0 COMPARATOR
Rg out g 1k
Cg g 0 1n
M1 fan g 0 0 MIRF540
"""
BLINK = """* 555 blinker
VCC vcc 0 DC 9
RA vcc disch 1k
RB disch thr 33k
CT thr 0 10u
CC ctrl 0 10n
X1 0 thr out vcc ctrl thr disch vcc NE555
RLED out led 560
D1 led 0 LED_RED
"""
SALLEN = """* Sallen-Key
VIN in 0 SIN(0 0.5 1000) AC 1
VCC vcc 0 DC 9
VEE vee 0 DC -9
R1 in m 16k
R2 m p 16k
C1 m out 22n
C2 p 0 4.7n
X1 p out out vcc vee TL072
RL out 0 10k
"""
CE = """* common emitter
VCC vcc 0 DC 9
VIN in 0 SIN(0 0.01 1000) AC 1
CIN in b 10u
RB1 vcc b 47k
RB2 b 0 10k
RC vcc c 2.2k
RE e 0 470
CE e 0 100u
Q1 c b e Q2N3904
COUT c out 10u
RL out 0 10k
"""


@pytest.mark.parametrize("netlist,inputs,outputs", [(TONE, ["in"], ["out"]), (FAN, ["sense"], ["fan"]), (BLINK, [], ["out"]), (SALLEN, ["in"], ["out"]), (CE, ["in"], ["out"])])
def test_every_part_is_drawn_and_labelled(tmp_path, netlist, inputs, outputs):
    parsed = parse_netlist(netlist)
    assert not parsed.errors
    res = draw_schematic(parsed.parts, tmp_path / "s.svg", inputs, outputs)
    assert res.ok, res.error
    assert not res.warnings, res.warnings  # nothing drawn apart, nothing missing
    svg = (tmp_path / "s.svg").read_text()
    assert svg.startswith("<?xml") or "<svg" in svg
    for part in parsed.parts:
        assert part.ref in res.labels
        assert part.ref in svg


def test_signal_chain_passes_through_the_active_devices():
    parsed = parse_netlist(TONE)
    lay = Layout(parsed.parts, ["in"], ["out"])
    devs = [d for d in lay.devs if d.ref != "VCC"]
    steps = lay.chain_from("in", devs)
    refs = [s.dev.ref for s in steps if s.dev]
    assert refs.index("X1") < refs.index("D1") < refs.index("X3")
    assert "C11" not in refs  # the feedback capacitor is not the signal path
    assert steps[-1].net == "out"


def test_rails_are_found_from_dc_sources_and_names():
    parsed = parse_netlist(SALLEN)
    rails = find_rails(devices_of(parsed.parts))
    assert rails.positive == {"vcc": "VCC"}
    assert rails.negative == {"vee": "VEE"}
    assert {d.ref for d in rails.supplies} == {"VCC", "VEE"}
    assert rails.ground == {"0"}


def test_values_read_like_a_datasheet():
    assert value_text(Part(ref="R1", kind="R", nodes=["a", "b"], value="150k")) == "150 kΩ"
    assert value_text(Part(ref="C1", kind="C", nodes=["a", "b"], value="4.7n")) == "4.7 nF"
    assert value_text(Part(ref="C2", kind="C", nodes=["a", "b"], value="10u")) == "10 µF"
    assert value_text(Part(ref="V1", kind="V", nodes=["a", "0"], value="SIN(0 0.2 2000) AC 1")) == "200 mV 2 kHz sine"
    assert value_text(Part(ref="V2", kind="V", nodes=["a", "0"], value="DC 5")) == "5 V"
    assert value_text(Part(ref="D1", kind="D", nodes=["a", "k"], value="", model="D1N4148")) == "1N4148"
    assert value_text(Part(ref="Q1", kind="Q", nodes=["c", "b", "e"], value="", model="Q2N3904")) == "2N3904"
    assert pretty(2.2e3, "Ω") == "2.2 kΩ"
    assert pretty(1e-9, "F") == "1 nF"


def test_an_unroutable_part_is_still_drawn_with_labels(tmp_path):
    # two resistors between nets that touch nothing else: no chain can join them, so each is drawn on its own
    parsed = parse_netlist("* odd\nV1 a 0 DC 5\nR1 x y 1k\nR2 y z 1k\nR3 z 0 1k\n")
    res = draw_schematic(parsed.parts, tmp_path / "s.svg")
    assert res.ok
    for ref in ("R1", "R2", "R3"):
        assert ref in res.labels
