"""The ``test`` backend: a deterministic, rule-based council that behaves the way a model does.

It reads the step's data from the prompt's JSON block (exactly what a model sees), calls the same tools, and
derives its answer from the tool results. It knows four circuit families (low-pass, high-pass, amplifier,
LED blinker); agent k proposes the k-th canned design of the family, and every agent scores every design on
the same generic merit (checks passed, margin, part count, standard values, a 10 percent part shift for one of
them), so ``make smoke`` and the UI demo run with no network. ``test:flawed`` makes every round-1 proposal run
its buffer from a 1.5 V supply and the evaluators lazy (they only look at the ac sweep), so verification
catches the clipping and the fix round runs. Usage is zero tokens.
"""

from __future__ import annotations

import logging
import math
import re
import time
from typing import Any

from pydantic import BaseModel

from circuit_council.agents.roster import agent_number
from circuit_council.config import Purpose
from circuit_council.domain.brief import AnalysisSpec, Brief, Check, KeyNumber, NodeSpec, Question
from circuit_council.domain.errors import StepFailed
from circuit_council.domain.steps import EvaluateOut, FixOut, ProposeOut, Verdict
from circuit_council.domain.tools import StepBudget, Usage
from circuit_council.llm.backends import StepResult, ToolSurfaceLike
from circuit_council.llm.prompt_block import parse_context

log = logging.getLogger(__name__)
TEST_MODEL_NAME = "test:canned"
E12 = [1.0, 1.2, 1.5, 1.8, 2.2, 2.7, 3.3, 3.9, 4.7, 5.6, 6.8, 8.2]
_FREQ_RE = re.compile(r"(\d+(?:\.\d+)?)\s*(k|m)?\s*hz", re.IGNORECASE)
_GAIN_RE = re.compile(r"gain\s*(?:of\s*)?(?:x\s*)?(\d+(?:\.\d+)?)|(\d+(?:\.\d+)?)\s*x\b|(\d+(?:\.\d+)?)\s*times", re.IGNORECASE)
_SUPPLY_RE = re.compile(r"(\d+(?:\.\d+)?)\s*v\b", re.IGNORECASE)
_VPP_RE = re.compile(r"(\d+(?:\.\d+)?)\s*(m)?v\s*pp", re.IGNORECASE)


def e12(value: float) -> float:
    if value <= 0:
        return value
    e = math.floor(math.log10(value))
    base = value / 10**e
    best = min(E12 + [10.0], key=lambda b: abs(math.log(b / base)))
    return best * 10**e if best < 10 else 10**(e + 1)


def _si(x: float) -> str:
    for scale, suffix in ((1e6, "meg"), (1e3, "k"), (1.0, ""), (1e-3, "m"), (1e-6, "u"), (1e-9, "n"), (1e-12, "p")):
        if abs(x) >= scale * 0.999:
            v = x / scale
            return f"{v:.3g}{suffix}"
    return f"{x:.3g}"


# --- request parsing -----------------------------------------------------------------------------------------


def family_of(text: str) -> str:
    t = text.lower()
    if any(w in t for w in ("blink", "flash", "555", "astable", "oscillat")):
        return "blink"
    if "high-pass" in t or "highpass" in t or "high pass" in t:
        return "highpass"
    if any(w in t for w in ("amplif", "gain", "preamp")):
        return "amplifier"
    return "lowpass"


def numbers_of(text: str) -> dict[str, float]:
    out: dict[str, float] = {}
    m = _FREQ_RE.search(text)
    if m:
        out["f"] = float(m.group(1)) * {"k": 1e3, "m": 1e6}.get((m.group(2) or "").lower(), 1.0)
    g = _GAIN_RE.search(text)
    if g:
        out["gain"] = float(next(x for x in g.groups() if x))
    v = _VPP_RE.search(text)
    if v:
        out["vpp"] = float(v.group(1)) * (1e-3 if v.group(2) else 1.0)
    s = _SUPPLY_RE.search(text)
    if s and "supply" in text.lower():
        out["supply"] = float(s.group(1))
    return out


# --- briefs --------------------------------------------------------------------------------------------------


def make_brief(request: str) -> Brief:
    fam = family_of(request)
    n = numbers_of(request)
    if fam in ("lowpass", "highpass"):
        f = n.get("f", 1000.0)
        vpp = n.get("vpp", 1.0)
        amp = vpp / 2
        lo = fam == "lowpass"
        far = f * 10 if lo else f / 10
        near = f / 10 if lo else f * 10
        return Brief(
            title=f"{'Low' if lo else 'High'}-pass filter, {_si(f)}Hz",
            request=request,
            purpose=f"Pass signals {'below' if lo else 'above'} {_si(f)}Hz and attenuate the rest; {_si(vpp)}Vpp input.",
            nodes=[NodeSpec(name="in", role="input", description="signal input"), NodeSpec(name="out", role="output", description="filtered output")],
            supply=f"single {n.get('supply', 9):g} V available if needed",
            key_numbers=[KeyNumber(name="cutoff", value=f, unit="Hz"), KeyNumber(name="input amplitude", value=vpp, unit="Vpp")],
            test_conditions=[f"VIN: {_si(vpp)}Vpp sine at {_si(f)}Hz at node in (SIN(0 {amp:g} {f:g}) AC 1)", f"VCC: {n.get('supply', 9):g} V dc at node vcc when the design needs it"],
            analyses=[
                AnalysisSpec(kind="tran", t_stop=10 / f, measure_from=5 / f, description=f"10 periods at {_si(f)}Hz"),
                AnalysisSpec(kind="ac", f_start=f / 100, f_stop=f * 100, input_node="in", description="gain relative to in"),
                AnalysisSpec(kind="op", description="dc levels"),
            ],
            checks=[
                Check(name="cutoff frequency", analysis="ac", node="out", metric="f_3db_hz", comparator="within", value=f, tolerance=0.15, why="the filter corner must sit where asked"),
                Check(name="passband gain", analysis="ac", node="out", metric="gain_db", comparator=">", value=-1.0, at_hz=near, why="signals in the passband pass through nearly unchanged"),
                Check(name="stopband attenuation", analysis="ac", node="out", metric="gain_db", comparator="<", value=-18.0, at_hz=far, why="a decade away the signal must be well attenuated"),
                Check(name="output at the corner", analysis="tran", node="out", metric="vpp", comparator="between", value=0.6 * vpp, value2=0.8 * vpp, why="at the corner the output is 0.707 of the input"),
                Check(name="steep roll-off", analysis="ac", node="out", metric="gain_db", comparator="<", value=-30.0, at_hz=far, hard=False, why="a second-order response rejects far-off signals better"),
                Check(name="no dc offset", analysis="op", node="out", metric="v", comparator="between", value=-0.05, value2=0.05, hard=False, why="the output should sit at 0 V with no signal"),
            ],
            questions=[] if "f" in n else [Question(text="What corner frequency do you need? (the request did not say)", why="the corner defines the filter", default=f"{_si(f)}Hz")],
            assumptions=["dual +-9 V supply available for an op-amp when a design uses one", "the output drives a high-impedance input (100 kohm or more)", "source impedance negligible"],
        )
    if fam == "amplifier":
        g = n.get("gain", 10.0)
        vpp = n.get("vpp", 0.1)
        f = n.get("f", 1000.0)
        amp = vpp / 2
        return Brief(
            title=f"Amplifier, gain {g:g}",
            request=request,
            purpose=f"Amplify a {_si(vpp)}Vpp, {_si(f)}Hz signal by {g:g} with low distortion.",
            nodes=[NodeSpec(name="in", role="input"), NodeSpec(name="out", role="output"), NodeSpec(name="vcc", role="supply"), NodeSpec(name="vee", role="supply")],
            supply="dual +-9 V",
            key_numbers=[KeyNumber(name="gain", value=g), KeyNumber(name="input amplitude", value=vpp, unit="Vpp")],
            test_conditions=[f"VIN: {_si(vpp)}Vpp sine at {_si(f)}Hz at node in (SIN(0 {amp:g} {f:g}) AC 1)", "VCC: +9 V at vcc, VEE: -9 V at vee"],
            analyses=[
                AnalysisSpec(kind="tran", t_stop=10 / f, measure_from=5 / f),
                AnalysisSpec(kind="ac", f_start=10, f_stop=1e6, input_node="in"),
                AnalysisSpec(kind="op"),
            ],
            checks=[
                # 5 percent on the gain itself: a relative tolerance on a dB value would mean +-1 dB at 20 dB and
                # +-0.05 dB at 0 dB, so the target is the dB range of 0.95 g to 1.05 g
                Check(name="gain", analysis="ac", node="out", metric="gain_db", comparator="between", value=20 * math.log10(0.95 * g), value2=20 * math.log10(1.05 * g), at_hz=f, why="the signal must be amplified by the requested factor (within 5 percent)"),
                Check(name="output swing", analysis="tran", node="out", metric="vpp", comparator="within", value=g * vpp, tolerance=0.1, why="the output must really reach the amplified amplitude"),
                Check(name="bandwidth", analysis="ac", node="out", metric="f_3db_high_hz", comparator=">", value=20 * f, why="flat well beyond the signal frequency"),
                Check(name="output centred", analysis="op", node="out", metric="v", comparator="between", value=-0.2, value2=0.2, why="no dc at the output"),
                Check(name="supply current", analysis="op", node="vcc", metric="i", comparator="between", value=-0.05, value2=0.05, hard=False, why="modest supply current"),
            ],
            questions=[] if "gain" in n else [Question(text="How much gain do you need? (the request did not say)", why="the gain defines the amplifier", default=f"{g:g}")],
            assumptions=["dual +-9 V supply", "load 10 kohm", "input centred on 0 V"],
        )
    f = n.get("f", 2.0)
    vcc = n.get("supply", 9.0)
    return Brief(
        title=f"LED blinker, {f:g} Hz",
        request=request,
        purpose=f"Blink an LED at about {f:g} Hz from a {vcc:g} V supply.",
        nodes=[NodeSpec(name="vcc", role="supply"), NodeSpec(name="out", role="output", description="timer output"), NodeSpec(name="led", role="output", description="LED anode")],
        supply=f"single {vcc:g} V",
        key_numbers=[KeyNumber(name="blink rate", value=f, unit="Hz"), KeyNumber(name="supply", value=vcc, unit="V")],
        test_conditions=[f"VCC: {vcc:g} V dc at node vcc"],
        analyses=[AnalysisSpec(kind="tran", t_stop=6 / f, t_step=1 / (f * 400), measure_from=2 / f, description="six blink periods"), AnalysisSpec(kind="op")],
        checks=[
            Check(name="blink rate", analysis="tran", node="out", metric="freq_hz", comparator="within", value=f, tolerance=0.3, why="the LED must blink at about the asked rate"),
            Check(name="output swings", analysis="tran", node="out", metric="vpp", comparator=">", value=0.5 * vcc, why="the timer output must switch between low and high"),
            Check(name="LED lights", analysis="tran", node="led", metric="vmax", comparator=">", value=1.5, why="the LED anode must reach its forward voltage"),
            Check(name="LED off between blinks", analysis="tran", node="led", metric="vmin", comparator="<", value=0.5, why="the LED must go dark"),
            Check(name="duty cycle", analysis="tran", node="out", metric="duty", comparator="between", value=0.3, value2=0.7, hard=False, why="near 50 percent looks best"),
        ],
        questions=[] if "f" in n else [Question(text="How fast should it blink? (the request did not say)", why="the rate defines the blinker", default=f"{f:g} Hz")],
        assumptions=["LED current about 10 mA", "a red LED (about 1.8 V)"],
    )


# --- circuit generators (persona x family) --------------------------------------------------------------------


def _parts(netlist: str) -> int:
    return len([ln for ln in netlist.splitlines() if ln and ln[0].upper() in "RCLDQMXJ"])


def _rc(f: float, c: float) -> float:
    return 1 / (2 * math.pi * f * c)


LOWPASS_ORDER = ("rc", "buffered", "sallen_key", "rc_lowcurrent", "buffered_e12", "sallen_key_e12")


def lowpass_designs(agent: str, f: float, amp: float, flawed: bool, fix: bool, supply: float = 9.0) -> dict[str, Any]:
    """The canned low-pass designs: agent k gets the k-th; a fix is always the Sallen-Key."""
    kind = "sallen_key" if fix else LOWPASS_ORDER[(agent_number(agent) - 1) % len(LOWPASS_ORDER)]
    vin = f"VIN in 0 DC 0 SIN(0 {amp:g} {f:g}) AC 1"
    vsup = f"VCC vcc 0 DC {1.5 if flawed else supply:g}\nVEE vee 0 DC {-1.5 if flawed else -supply:g}"
    c = 100e-9
    r = _rc(f, c)
    if kind.startswith("sallen_key"):
        c2 = 10e-9
        c1 = 22e-9
        rr = 1 / (2 * math.pi * f * math.sqrt(c1 * c2))
        if kind.endswith("e12"):
            rr = e12(rr)
        net = f"""* Sallen-Key second-order low-pass, {_si(f)}Hz
{vin}
{vsup}
R1 in n1 {_si(rr)}
R2 n1 n2 {_si(rr)}
C1 n1 out {_si(c1)}
C2 n2 0 {_si(c2)}
X1 n2 out out vcc vee OPAMP
RL out 0 100k
"""
        sch = """d += elm.SourceSin().up().label('VIN')
d += elm.Resistor().right().label('R1')
d += elm.Dot()
d.push()
d += elm.Capacitor().up().label('C1')
d.pop()
d += elm.Resistor().right().label('R2')
d += elm.Dot()
d.push()
d += elm.Capacitor().down().label('C2')
d += elm.Ground()
d.pop()
op = d.add(elm.Opamp(leads=True).anchor('in1').right().label('X1 OPAMP'))
d += elm.Line().at(op.out).right().length(1).label('out', 'right')
"""
        return {"label": "Sallen-Key 2nd order", "approach": "A two-pole Sallen-Key low-pass around one op-amp: 40 dB per decade roll-off instead of 20.", "netlist": net, "schematic": sch, "parts": 5, "buffered": True}
    if kind.startswith("buffered"):
        rv = e12(r) if kind.endswith("e12") else r
        net = f"""* RC low-pass with a unity-gain buffer, {_si(f)}Hz
{vin}
{vsup}
R1 in n1 {_si(rv)}
C1 n1 0 {_si(c)}
X1 n1 out out vcc vee OPAMP
RL out 0 100k
"""
        sch = """d += elm.SourceSin().up().label('VIN')
d += elm.Resistor().right().label('R1')
d += elm.Dot()
d.push()
d += elm.Capacitor().down().label('C1')
d += elm.Ground()
d.pop()
op = d.add(elm.Opamp(leads=True).anchor('in1').right().label('X1 OPAMP'))
d += elm.Line().at(op.out).right().length(1).label('out', 'right')
"""
        return {"label": "RC + buffer", "approach": "A single RC pole followed by a unity-gain op-amp buffer, so the load cannot move the corner.", "netlist": net, "schematic": sch, "parts": 3, "buffered": True}
    cc = 10e-9 if kind == "rc_lowcurrent" else c
    rv = _rc(f, cc)
    net = f"""* RC low-pass, {_si(f)}Hz
{vin}
R1 in out {_si(rv)}
C1 out 0 {_si(cc)}
"""
    sch = """d += elm.SourceSin().up().label('VIN')
d += elm.Resistor().right().label('R1')
d += elm.Dot()
d += elm.Capacitor().down().label('C1')
d += elm.Ground()
"""
    return {"label": "Passive RC", "approach": "One resistor and one capacitor: the simplest low-pass there is.", "netlist": net, "schematic": sch, "parts": 2, "buffered": False}


def highpass_designs(agent: str, f: float, amp: float, flawed: bool, fix: bool, supply: float = 9.0) -> dict[str, Any]:
    d = lowpass_designs(agent, f, amp, flawed, fix, supply)
    e12_values = "e12" in d["label"].lower() or agent_number(agent) % 2 == 0
    net = d["netlist"]
    if "Sallen-Key" in d["label"]:
        c = 100e-9
        rr = 1 / (2 * math.pi * f * c)
        r1, r2 = rr / math.sqrt(2), rr * math.sqrt(2)
        net = f"""* Sallen-Key second-order high-pass, {_si(f)}Hz
VIN in 0 DC 0 SIN(0 {amp:g} {f:g}) AC 1
VCC vcc 0 DC {1.5 if flawed else supply:g}
VEE vee 0 DC {-1.5 if flawed else -supply:g}
C1 in n1 {_si(c)}
C2 n1 n2 {_si(c)}
R1 n1 out {_si(r1)}
R2 n2 0 {_si(r2)}
X1 n2 out out vcc vee OPAMP
RL out 0 100k
"""
    else:
        net = net.replace("low-pass", "high-pass")
        lines = []
        for ln in net.splitlines():
            if ln.startswith("R1 "):
                toks = ln.split()
                lines.append(f"C1 {toks[1]} {toks[2]} {_si(100e-9)}")
            elif ln.startswith("C1 "):
                toks = ln.split()
                lines.append(f"R1 {toks[1]} {toks[2]} {_si(e12(_rc(f, 100e-9)) if e12_values else _rc(f, 100e-9))}")
            else:
                lines.append(ln)
        net = "\n".join(lines) + "\n"
    d["netlist"] = net
    d["schematic"] = d["schematic"].replace("Resistor().right().label('R1')", "Capacitor().right().label('C1')").replace("Capacitor().down().label('C1')", "Resistor().down().label('R1')")
    return d


AMP_OPAMPS = ("OPAMP", "OPA2134", "TL072", "LM358", "MCP6002", "LM741")


def amplifier_designs(agent: str, g: float, amp: float, f: float, flawed: bool, fix: bool) -> dict[str, Any]:
    k = agent_number(agent) - 1
    opamp = AMP_OPAMPS[k % len(AMP_OPAMPS)]
    rg = 1e3
    rf = (g - 1) * rg
    if k % 2 == 1:
        rf = e12(rf)
    sup = 1.5 if (flawed and not fix) else 9.0
    net = f"""* Non-inverting amplifier, gain {g:g} ({opamp})
VIN in 0 DC 0 SIN(0 {amp:g} {f:g}) AC 1
VCC vcc 0 DC {sup:g}
VEE vee 0 DC {-sup:g}
X1 in fb out vcc vee {opamp}
Rf out fb {_si(rf)}
Rg fb 0 {_si(rg)}
RL out 0 10k
"""
    sch = """d += elm.SourceSin().up().label('VIN')
op = d.add(elm.Opamp(leads=True).anchor('in1').right().label('X1'))
d += elm.Line().at(op.out).right().length(1).label('out', 'right')
d += elm.Resistor().at(op.out).down().label('Rf')
d += elm.Line().left().tox(op.in2)
d += elm.Dot()
d += elm.Line().up().toy(op.in2)
d += elm.Resistor().at(op.in2).down().length(2.5).label('Rg')
d += elm.Ground()
"""
    return {"label": f"Non-inverting ({opamp})", "approach": f"A non-inverting op-amp stage with gain 1 + Rf/Rg = {g:g}.", "netlist": net, "schematic": sch, "parts": 4, "buffered": True}


BLINK_ORDER = ("astable", "symmetric", "astable_e12", "comparator")


def timing_cap(f: float, k: float, target: float = 1e5) -> float:
    """A decade capacitor (1 nF to 100 uF) that puts the timing resistance ``k / (f C)`` nearest ``target``, so
    the resistors stay between about 10 kohm and 1 Mohm at any rate (far above the 555's and the comparator's
    output resistance) instead of going negative or to tens of ohms at high rates."""
    caps = [10.0**e for e in range(-9, -3)]
    return min(caps, key=lambda c: abs(math.log(k / (f * c) / target)))


def blink_designs(agent: str, f: float, vcc: float, flawed: bool, fix: bool) -> dict[str, Any]:
    """The canned blinker designs: 555 astable (RA 1k, RB sets the rate), a 50 percent 555 with a steering diode
    (RA = RB = 0.72 / (f C)), the same with E12 values, and a comparator relaxation oscillator (f = 0.72 / (R C)).
    The timing capacitor scales with the rate (:func:`timing_cap`)."""
    kind = "astable" if fix else BLINK_ORDER[(agent_number(agent) - 1) % len(BLINK_ORDER)]
    c = timing_cap(f, 0.72 if kind in ("symmetric", "comparator") else 1.44)
    rled = e12((vcc - 1.8 - 1.2) / 0.01)
    led = f"RLED out led {_si(rled)}\nD1 led 0 LED_RED\n"
    if kind == "symmetric":
        r = 0.72 / (f * c)
        net = f"""* 555 astable with a steering diode for 50 percent duty, {f:g} Hz
VCC vcc 0 DC {vcc:g}
RA vcc disch {_si(r)}
RB disch thr {_si(r)}
D2 disch thr D1N4148
CT thr 0 {_si(c)}
CC ctrl 0 10n
X1 0 thr out vcc ctrl thr disch vcc NE555
{led}"""
        label, approach, parts = "555 astable, symmetric", "A 555 astable with a diode across RB so the charge and discharge times are equal: 50 percent duty.", 8
    elif kind == "comparator":
        r = e12(0.72 / (f * c))
        net = f"""* Comparator relaxation oscillator, {f:g} Hz
VCC vcc 0 DC {vcc:g}
R1 vcc ref 10k
R2 ref 0 10k
R3 out ref 10k
R4 out cap {_si(r)}
C1 cap 0 {_si(c)}
X1 ref cap out vcc 0 COMPARATOR
{led}"""
        label, approach, parts = "Comparator oscillator", "A comparator with hysteresis charging an RC: no timer IC, the rate depends only on R4 and C1.", 8
    else:
        ra = 1e3
        rb = max((1.44 / (f * c) - ra) / 2, 100.0)  # never negative, whatever the rate
        if kind == "astable_e12":
            rb = e12(rb)
        net = f"""* 555 astable blinker, {f:g} Hz
VCC vcc 0 DC {vcc:g}
RA vcc disch {_si(ra)}
RB disch thr {_si(rb)}
CT thr 0 {_si(c)}
CC ctrl 0 10n
X1 0 thr out vcc ctrl thr disch vcc NE555
{led}"""
        label, approach, parts = "555 astable", "The classic 555 astable: two resistors and a capacitor set the rate, the output drives the LED.", 7
    sch = """d += elm.SourceV().up().label('VCC')
d += elm.Resistor().right().label('RA')
d += elm.Dot()
d.push()
d += elm.Resistor().down().label('RB')
d += elm.Capacitor().down().label('CT')
d += elm.Ground()
d.pop()
d += elm.Line().right().length(1)
ic = d.add(elm.Ic(pins=[elm.IcPin(name='DIS', side='left'), elm.IcPin(name='THR', side='left'), elm.IcPin(name='OUT', side='right'), elm.IcPin(name='VCC', side='top'), elm.IcPin(name='GND', side='bottom')], edgepadW=0.5).label('X1'))
d += elm.Resistor().at(ic.OUT).right().label('RLED')
d += elm.LED().down().label('D1')
d += elm.Ground()
"""
    return {"label": label, "approach": approach, "netlist": net, "schematic": sch, "parts": parts, "buffered": True}


def design_for(agent: str, brief: dict[str, Any], flawed: bool, fix: bool) -> dict[str, Any]:
    title = str(brief.get("title", "")).lower()
    nums = {k["name"]: float(k["value"]) for k in brief.get("key_numbers", [])}
    if "high-pass" in title:
        return highpass_designs(agent, nums.get("cutoff", 1000.0), nums.get("input amplitude", 1.0) / 2, flawed, fix)
    if "low-pass" in title:
        return lowpass_designs(agent, nums.get("cutoff", 1000.0), nums.get("input amplitude", 1.0) / 2, flawed, fix)
    if "amplifier" in title:
        f = 1000.0
        for s in brief.get("test_conditions", []):
            m = _FREQ_RE.search(s)
            if m:
                f = float(m.group(1)) * {"k": 1e3, "m": 1e6}.get((m.group(2) or "").lower(), 1.0)
        return amplifier_designs(agent, nums.get("gain", 10.0), nums.get("input amplitude", 0.1) / 2, f, flawed, fix)
    return blink_designs(agent, nums.get("blink rate", 2.0), nums.get("supply", 9.0), flawed, fix)


# --- scoring --------------------------------------------------------------------------------------------------


def _margin(row: dict[str, Any], check: dict[str, Any]) -> float:
    """0..1: how far inside its target a measured value lands."""
    v = row.get("measured")
    if v is None or row.get("passed") is not True:
        return 0.0
    c = check["comparator"]
    t = float(check["value"])
    if c == "between":
        t2 = float(check.get("value2", t))
        half = (t2 - t) / 2 or 1e-9
        return max(0.0, min(1.0, 1 - abs(v - (t + t2) / 2) / half))
    if c == "within":
        tol = float(check.get("tolerance") or 0.1)
        return max(0.0, min(1.0, 1 - abs(v - t) / (tol * abs(t) if t else tol)))
    ref = abs(t) if t else 1.0
    return max(0.0, min(1.0, abs(v - t) / ref))


def _e12_fraction(netlist: str) -> float:
    vals: list[float] = []
    for ln in netlist.splitlines():
        if ln and ln[0].upper() in "RC":
            toks = ln.split()
            if len(toks) >= 4:
                try:
                    vals.append(_parse_si(toks[3]))
                except ValueError:
                    pass
    if not vals:
        return 1.0
    ok = sum(1 for v in vals if abs(math.log(e12(v) / v)) < 0.01)
    return ok / len(vals)


def _parse_si(tok: str) -> float:
    m = re.match(r"^([\d.]+(?:e[+-]?\d+)?)(meg|[kmunpf])?", tok.lower())
    if not m:
        raise ValueError(tok)
    scale = {"meg": 1e6, "k": 1e3, "m": 1e-3, "u": 1e-6, "n": 1e-9, "p": 1e-12, "f": 1e-15}.get(m.group(2) or "", 1.0)
    return float(m.group(1)) * scale


def _scale_resistors(netlist: str, factor: float) -> str:
    out = []
    for ln in netlist.splitlines():
        if ln and ln[0].upper() == "R" and not ln.upper().startswith("RL "):
            toks = ln.split()
            if len(toks) >= 4:
                try:
                    toks[3] = _si(_parse_si(toks[3]) * factor)
                except ValueError:
                    pass
            out.append(" ".join(toks))
        else:
            out.append(ln)
    return "\n".join(out) + "\n"


# --- the backend ---------------------------------------------------------------------------------------------


class TestBackend:
    __test__ = False  # not a pytest test class
    name = "test"

    def __init__(self, model_name: str = TEST_MODEL_NAME, outputs: dict[str, BaseModel] | None = None, flawed: bool | None = None) -> None:
        self.model_name = model_name or TEST_MODEL_NAME
        self.outputs = dict(outputs or {})
        self.flawed = ("flawed" in self.model_name) if flawed is None else flawed

    async def run_step(self, role: str, user_prompt: str, output_model: type[BaseModel], tools: ToolSurfaceLike, budget: StepBudget, purpose: Purpose = "agent", images: list[Any] | None = None) -> StepResult[Any]:
        t0 = time.perf_counter()
        data = parse_context(user_prompt)
        step = data.get("step") if data else None
        if step in self.outputs:
            out = self.outputs[step]
        elif data is None:
            raise StepFailed("the test backend found no step data in the prompt")
        elif step == "intake":
            out = self._intake(data)
        elif step == "propose":
            out = await self._propose(role, data, tools)
        elif step == "evaluate":
            out = await self._evaluate(role, data, tools)
        elif step == "fix":
            out = await self._fix(role, data, tools)
        else:
            raise StepFailed(f"the test backend has no policy for step {step!r}")
        if not isinstance(out, output_model):
            out = output_model.model_validate(out.model_dump())
        return StepResult(output=out, tool_calls=[], usage=Usage(input_tokens=0, output_tokens=0, cost_usd=0.0), model_name=self.model_name, latency_ms=int((time.perf_counter() - t0) * 1000), backend=self.name)

    # -- intake --

    def _intake(self, data: dict[str, Any]) -> Brief:
        if data.get("answers") and data.get("draft"):
            draft = Brief.model_validate(data["draft"])
            answers = ", ".join(f"{a['question_id']}: {a['text']}" for a in data["answers"])
            return draft.model_copy(update={"questions": [], "assumptions": [*draft.assumptions, f"answers used: {answers}"]})
        return make_brief(str(data.get("request", "")))

    # -- propose --

    async def _propose(self, role: str, data: dict[str, Any], tools: ToolSurfaceLike) -> ProposeOut:
        brief = data["brief"]
        rnd = int(data.get("round", 1) or 1)
        vetoed = any(data.get("vetoes") or [])
        d = design_for(role, brief, flawed=self.flawed and rnd == 1, fix=rnd > 1 and vetoed)
        res = await tools.run_checks(netlist=d["netlist"])
        expected = []
        if "results" in res:
            expected = [f"{r['name']}: {r['measured']} {r['unit']} ({'pass' if r['passed'] else 'fail'})" for r in res["results"][:6]]
        await tools.render_schematic(code=d["schematic"], netlist=d["netlist"])
        changes = None
        responding: list[str] = []
        if rnd > 1:
            own = data.get("own_previous_id")
            changes = "Kept the same approach with the same values; the numbers already met the checks." if not vetoed else "Changed the design after the vetoes of the last round."
            if own:
                responding = [own]
        rationale = f"{d['approach']} Checks: {res.get('results') and len([r for r in res['results'] if r['passed']])} of {len(res.get('results', []))} pass."
        return ProposeOut(label=d["label"], approach=d["approach"], rationale=rationale, netlist=d["netlist"], schematic_code=d["schematic"], expected=expected, responding_to=responding, changes=changes)

    # -- evaluate --

    async def _evaluate(self, role: str, data: dict[str, Any], tools: ToolSurfaceLike) -> EvaluateOut:
        brief = data["brief"]
        checks_by_id = {c["id"]: c for c in brief["checks"]}
        proposals = data["proposals"]
        lazy = self.flawed and int(data.get("round", 1) or 1) == 1 and data.get("phase", "design") == "design"
        verdicts: list[Verdict] = []
        for p in proposals:
            net = p["netlist"]
            if lazy and any(a["kind"] == "ac" for a in brief["analyses"]):
                res = await tools.simulate(netlist=net, analysis="ac")
                ids = [m["id"] for m in res.get("measurements", [])]
                if not ids:
                    continue
                f3 = next((m for m in res["measurements"] if m["metric"] == "f_3db_hz"), None)
                score = 0.8 if f3 else 0.3
                verdicts.append(Verdict(proposal_id=p["id"], score=score, hard_fail=False, evidence_measurement_ids=ids[:4], argument=f"The sweep shows a corner at {f3['value'] if f3 else 'n/a'} Hz; looks right for my objective.", suggestion=None))
                continue
            res = await tools.run_checks(netlist=net)
            rows = res.get("results") or []
            ids = [r["measurement_id"] for r in rows if r.get("measurement_id")]
            if "error" in res or not ids:
                continue
            passed = [r for r in rows if r["passed"]]
            hard_fail_rows = [r for r in rows if r["hard"] and r["passed"] is not True]
            frac = len(passed) / max(1, len(rows))
            parts = _parts(net)
            hard_fail = bool(hard_fail_rows) or bool(res.get("sim_errors"))
            reason = ("; ".join(f"{r['name']} failed ({r['where']} = {r['measured']} {r['unit']}, wanted {r['target']})" for r in hard_fail_rows) or ("; ".join(res.get("sim_errors", [])) or None)) if hard_fail else None
            margins = [_margin(r, checks_by_id[r["check_id"]]) for r in rows if r["check_id"] in checks_by_id]
            margin = sum(margins) / max(1, len(margins))
            economy = max(0.6, 1 - 0.05 * max(0, parts - 4))
            e = _e12_fraction(net)
            robust_note = ""
            robust = 1.0
            if agent_number(role) == 2 and not hard_fail:  # one agent always tries a 10 percent part shift
                res2 = await tools.run_checks(netlist=_scale_resistors(net, 1.1))
                rows2 = res2.get("results") or []
                ids += [r["measurement_id"] for r in rows2 if r.get("measurement_id")]
                still = all(r["passed"] for r in rows2 if r["hard"]) if rows2 else False
                robust = 1.0 if still else 0.6
                robust_note = " With every resistor 10 percent high the hard checks " + ("still pass." if still else "fail.")
                if not still:
                    bad = next((r for r in rows2 if r["hard"] and r["passed"] is not True), None)
                    hard_fail, reason = True, f"with resistors 10 percent high, {bad['name'] if bad else 'a hard check'} fails ({bad['measured'] if bad else ''} {bad['unit'] if bad else ''})"
            score = frac * (0.5 + 0.5 * margin) * economy * (0.85 + 0.15 * e) * robust
            arg = (
                f"Passes {len(passed)} of {len(rows)} checks with {parts} parts; average margin inside the targets {margin:.2f}; "
                f"{int(round(e * 100))} percent of the values are standard E12.{robust_note}"
            )
            soft_fail = [r for r in rows if not r["hard"] and r["passed"] is not True]
            suggestion = None
            if soft_fail:
                suggestion = f"Add a second pole or stage to meet '{soft_fail[0]['name']}'."
            elif parts > 6:
                suggestion = "Drop a part if the checks still pass without it."
            elif e < 1:
                suggestion = "Round the values to E12 and re-check."
            verdicts.append(Verdict(proposal_id=p["id"], score=max(0.0, min(1.0, score)), hard_fail=hard_fail, hard_fail_reason=reason, evidence_measurement_ids=ids[:12], argument=arg, suggestion=suggestion))
        if not verdicts:
            raise StepFailed("the test backend could not evaluate any proposal")
        return EvaluateOut(verdicts=verdicts)

    # -- fix --

    async def _fix(self, role: str, data: dict[str, Any], tools: ToolSurfaceLike) -> FixOut:
        brief = data["brief"]
        failing = data.get("failing") or []
        d = design_for(role, brief, flawed=False, fix=True)
        res = await tools.run_checks(netlist=d["netlist"])
        targets = [f["check_id"] for f in failing]
        expected = [f"{r['name']}: {r['measured']} {r['unit']} ({'pass' if r['passed'] else 'fail'})" for r in (res.get("results") or [])[:6]]
        names = ", ".join(f["name"] for f in failing) or "the failing checks"
        return FixOut(label=d["label"], approach=f"Replace the design with {d['label']} and run it from a proper supply so {names} pass.", rationale=d["approach"], netlist=d["netlist"], schematic_code=d["schematic"], targets=targets, expected=expected)
