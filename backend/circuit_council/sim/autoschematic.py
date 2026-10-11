"""Draw a schematic from a netlist automatically, with schemdraw.

The model never places anything: the drawing is laid out from the parsed parts, so every schematic in the
report is consistent and legible.

Layout, in short:

- Ground and supply rails (nets driven by a DC source against ground, or named vcc/vdd/vee/vss/v+/v-) are not
  routed: every pin on them gets a ground or rail symbol. The DC supplies themselves are drawn in a small
  cluster below the circuit.
- The main signal chain runs left to right on one row: from the input source it goes through every active
  device it can reach (op-amps, transistors, ICs) and on to the output net. Two-terminal parts between a chain
  net and ground hang down; parts to a rail go up; parts between two placed nets (feedback, bypass) sit on
  tracks above the row. Each net reserves room for its attachments before the next part along the chain.
- Parts the chain never reaches (bias dividers, timing networks, the other input of an op-amp) form their own
  rows below, laid out the same way, and connect to the rows above through net labels. Each row is drawn on
  its own, measured, and stacked under the previous one.
"""

from __future__ import annotations

import logging
import re
from collections import defaultdict, deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from circuit_council.domain.circuit import Part
from circuit_council.sim.library import part_info

log = logging.getLogger(__name__)

GROUND = frozenset({"0", "gnd", "ground"})
RAIL_NAMES = frozenset({"vcc", "vdd", "vee", "vss", "v+", "v-", "vp", "vn", "vpos", "vneg", "vbat"})
NEGATIVE_RAIL_NAMES = frozenset({"vee", "vss", "v-", "vn", "vneg"})
SIGNAL_SOURCE_RE = re.compile(r"\b(sin|pulse|pwl|exp|sffm|am)\s*\(", re.IGNORECASE)
UNIT = 2.6  # schemdraw's unit: the full length of a two-terminal element
PITCH = 2.1  # horizontal room per attachment on a net
TRACK = 1.4  # vertical room per feedback track
ROW_GAP = 1.6  # room between stacked rows
MAX_ROW_WIDTH = 30.0  # a longer chain wraps onto the next row, joined by a net label
FONTSIZE = 16
STEP = 0.62  # half the op-amp input spacing: the chain meets an input pin with this step
SPICE_SUFFIX = {"t": 1e12, "g": 1e9, "k": 1e3, "m": 1e-3, "u": 1e-6, "µ": 1e-6, "n": 1e-9, "p": 1e-12, "f": 1e-15}
PREFIX = [(1e9, "G"), (1e6, "M"), (1e3, "k"), (1, ""), (1e-3, "m"), (1e-6, "µ"), (1e-9, "n"), (1e-12, "p")]
UNIT_OF = {"R": "Ω", "C": "F", "L": "H"}
ACTIVE = frozenset({"opamp", "Q", "M", "J", "NE555", "reg", "ic"})
#: how the chain may pass through a multi-pin device: (entry pin, exit pin), in order of preference
THROUGH: dict[str, list[tuple[str, str]]] = {
    "opamp": [("inn", "out"), ("inp", "out")],
    "Q": [("base", "collector"), ("base", "emitter"), ("emitter", "collector")],
    "M": [("gate", "drain"), ("gate", "source"), ("source", "drain")],
    "J": [("gate", "drain"), ("gate", "source"), ("source", "drain")],
    "NE555": [("thres", "out"), ("trig", "out")],
    "reg": [("in", "out")],
}
#: pin sides for known ICs, listed top to bottom on each side
IC_SIDES: dict[str, dict[str, str]] = {
    "NE555": {"disch": "L", "thres": "L", "trig": "L", "ctrl": "L", "reset": "L", "out": "R", "vcc": "T", "gnd": "B"},
    "reg": {"in": "L", "out": "R", "gnd": "B"},
}
SIDE_NAME = {"L": "left", "R": "right", "T": "top", "B": "bottom"}
Point = tuple[float, float]


# --- values ----------------------------------------------------------------------------------------------------


def spice_float(text: str) -> float | None:
    m = re.match(r"^\s*([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)\s*([a-zA-Zµ]*)", text or "")
    if not m:
        return None
    num, suf = float(m.group(1)), m.group(2).lower()
    if suf.startswith("meg"):
        return num * 1e6
    return num * SPICE_SUFFIX.get(suf[:1], 1.0) if suf else num


def pretty(value: float, unit: str) -> str:
    if value == 0:
        return f"0 {unit}".strip()
    for scale, p in PREFIX:
        if abs(value) >= scale * 0.9999:
            v = value / scale
            s = f"{v:.3g}"
            if "e" in s:
                s = f"{v:.0f}"
            return f"{s} {p}{unit}".strip()
    return f"{value:.3g} {unit}".strip()


def value_text(part: Part) -> str:
    """The second label line of a part: its value or model, made readable."""
    kind, raw = part.kind, (part.value or "").strip()
    if kind in UNIT_OF:
        v = spice_float(raw)
        return pretty(v, UNIT_OF[kind]) if v is not None else raw
    if kind in ("V", "I"):
        unit = "V" if kind == "V" else "A"
        m = SIGNAL_SOURCE_RE.search(raw)
        if m:
            name = m.group(1).lower()
            nums = [spice_float(t) for t in re.findall(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?[a-zA-Zµ]*", raw[m.end():])]
            nums = [n for n in nums if n is not None]
            if name == "sin" and len(nums) >= 3:
                return f"{pretty(nums[1], unit)} {pretty(nums[2], 'Hz')} sine" + (f" + {pretty(nums[0], unit)}" if nums[0] else "")
            if name == "pulse" and len(nums) >= 2:
                return f"pulse {pretty(nums[0], unit)} to {pretty(nums[1], unit)}"
            return name
        dc = re.search(r"(?:^|\bdc\s+)([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?[a-zA-Zµ]*)", raw, re.IGNORECASE)
        if dc:
            v = spice_float(dc.group(1))
            if v is not None:
                return pretty(v, unit)
        return raw[:18]
    if part.model:
        m = part.model
        if kind in ("D", "Q", "M", "J") and len(m) > 1 and m[0].upper() == kind and m[1].isdigit():
            m = m[1:]
        return m.replace("_", " ")
    return raw[:18]


def label_of(part: Part) -> str:
    v = value_text(part)
    return f"{part.ref}\n{v}" if v else part.ref


# --- the netlist as devices, pins and rails ---------------------------------------------------------------------


@dataclass
class Pin:
    name: str
    net: str


@dataclass
class Device:
    part: Part
    pins: list[Pin]
    family: str  # "two", "source", "opamp", "Q", "M", "J", "NE555", "reg", "ic"

    @property
    def ref(self) -> str:
        return self.part.ref

    @property
    def active(self) -> bool:
        return self.family in ACTIVE

    def net_of(self, pin: str) -> str | None:
        return next((p.net for p in self.pins if p.name == pin), None)

    def nets(self) -> list[str]:
        return [p.net for p in self.pins]

    def pairs(self) -> list[tuple[str, str]]:
        if not self.active:
            a, b = self.pins[0].name, self.pins[1].name
            return [(a, b), (b, a)]
        return THROUGH.get(self.family, [])


def _pin_names(part: Part) -> tuple[list[str], str]:
    k = part.kind
    if k in ("R", "C", "L", "S", "other", "B", "E", "G", "F", "H"):
        return ["p", "n"], "two"
    if k in ("V", "I"):
        return ["p", "n"], "source"
    if k == "D":
        return ["anode", "cathode"], "two"
    if k == "Q":
        return ["collector", "base", "emitter"], "Q"
    if k == "M":
        return ["drain", "gate", "source", "bulk"], "M"
    if k == "J":
        return ["drain", "gate", "source"], "J"
    if k == "X":
        info = part_info(part.model or "") or {}
        pins = [str(p) for p in info.get("pins", [])]
        model = (part.model or "").upper()
        if pins == ["inp", "inn", "out", "vcc", "vee"]:
            fam = "opamp"
        elif model == "NE555":
            fam = "NE555"
        elif pins == ["in", "out", "gnd"]:
            fam = "reg"
        else:
            fam = "ic"
        if not pins or len(pins) != len(part.nodes):
            pins, fam = [f"p{i + 1}" for i in range(len(part.nodes))], "ic"
        return pins, fam
    return [f"p{i + 1}" for i in range(len(part.nodes))], "ic"


def devices_of(parts: list[Part]) -> list[Device]:
    out = []
    for part in parts:
        names, fam = _pin_names(part)
        nodes = [n.lower() for n in part.nodes]
        pins = [Pin(n, net) for n, net in zip(names, nodes, strict=False)]
        if fam == "M":
            pins = [p for p in pins if p.name != "bulk"]
        if len(pins) >= 2:
            out.append(Device(part, pins, fam))
    return out


@dataclass
class Rails:
    ground: set[str]
    positive: dict[str, str]
    negative: dict[str, str]
    supplies: list[Device]

    def is_rail(self, net: str) -> bool:
        return net in self.ground or net in self.positive or net in self.negative

    def label(self, net: str) -> str:
        return self.positive.get(net) or self.negative.get(net) or net.upper()


def find_rails(devs: list[Device]) -> Rails:
    ground = {n for d in devs for n in d.nets() if n in GROUND} or {"0"}
    positive: dict[str, str] = {}
    negative: dict[str, str] = {}
    supplies: list[Device] = []
    for d in devs:
        if d.family == "source" and d.part.kind == "V" and not SIGNAL_SOURCE_RE.search(d.part.value or ""):
            p, n = d.pins[0].net, d.pins[1].net
            v = spice_float(re.sub(r"(?i)dc", "", d.part.value or ""))
            if n in ground and p not in ground:
                (negative if (v is not None and v < 0) else positive)[p] = p.upper()
                supplies.append(d)
            elif p in ground and n not in ground:
                (positive if (v is not None and v < 0) else negative)[n] = n.upper()
                supplies.append(d)
    for d in devs:
        for n in d.nets():
            if n in RAIL_NAMES and not (n in positive or n in negative or n in ground):
                (negative if n in NEGATIVE_RAIL_NAMES else positive)[n] = n.upper()
    return Rails(ground, positive, negative, supplies)


# --- geometry ---------------------------------------------------------------------------------------------------


@dataclass
class Net:
    """A net on its row: a horizontal bar with reserved attachment slots, then whatever continues the chain."""

    name: str
    x: float
    y: float
    row: int
    slots: int = 0
    taken: int = 0
    below: bool = False  # a pin net under a device: stubs go down, not up
    lead_in: bool = True  # something arrives from the left (else the bar starts at the first slot)
    labelled: bool = False

    def slot(self, i: int) -> Point:
        return (self.x + (i + 1) * PITCH, self.y)

    def take(self) -> Point:
        p = self.slot(self.taken)
        self.taken += 1
        return p

    @property
    def end(self) -> float:
        return self.x + self.slots * PITCH + (0.8 if self.slots else 0.0)

    @property
    def start(self) -> float:
        return self.x if self.lead_in or self.slots == 0 else self.slot(0)[0]


@dataclass
class Step:
    net: str
    dev: Device | None = None
    entry: str = ""
    exit: str = ""


@dataclass
class AutoResult:
    ok: bool
    svg_path: str | None = None
    labels: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    error: str | None = None


class Layout:
    def __init__(self, parts: list[Part], inputs: list[str], outputs: list[str]) -> None:
        import schemdraw

        self.devs = devices_of(parts)
        self.rails = find_rails(self.devs)
        self.inputs = [n.lower() for n in inputs]
        self.outputs = [n.lower() for n in outputs]
        self.d = schemdraw.Drawing(unit=UNIT, fontsize=FONTSIZE, show=False)
        self.cur = schemdraw.Drawing(unit=UNIT, fontsize=FONTSIZE, show=False)  # the row being drawn
        self.stack_bottom: float | None = None
        self.nets: dict[str, Net] = {}  # the current geometry of each net (the latest row it was drawn on)
        self.frozen: set[str] = set()  # nets drawn on earlier rows
        self.placed: set[str] = set()
        self.labels: list[str] = []
        self.warnings: list[str] = []
        self.row_top = self.row_bottom = 0.0
        self.tracks: list[tuple[float, float, float]] = []
        self.links: list[tuple[Device, str, str]] = []
        self.row_nets: list[str] = []
        self.chain_nets: list[str] = []

    # -- drawing helpers ------------------------------------------------------------------------------------

    def add(self, e: Any) -> Any:
        self.cur += e
        try:
            bb = e.get_bbox(transform=True)
            self.row_top = max(self.row_top, float(bb.ymax))
            self.row_bottom = min(self.row_bottom, float(bb.ymin))
        except Exception:  # noqa: BLE001 - an element without a box does not move the row
            pass
        return e

    def line(self, a: Point, b: Point) -> None:
        import schemdraw.elements as elm

        if abs(a[0] - b[0]) < 1e-9 and abs(a[1] - b[1]) < 1e-9:
            return
        self.add(elm.Line().at(a).to(b))

    def dot(self, p: Point) -> None:
        import schemdraw.elements as elm

        self.add(elm.Dot().at(p))

    def element(self, dev: Device, a: Point, b: Point, pin_at_a: str) -> Any:
        """A two-terminal element from ``a`` to ``b`` (axis-aligned); polarised parts point the right way."""
        import schemdraw.elements as elm

        k, model, val = dev.part.kind, (dev.part.model or "").upper(), (dev.part.value or "").lower()
        if k == "R":
            e = elm.Resistor()
        elif k == "C":
            e = elm.Capacitor()
        elif k == "L":
            e = elm.Inductor()
        elif k == "D":
            e = elm.LED() if "LED" in model else (elm.Zener() if "ZENER" in model else elm.Diode())
        elif k == "V":
            e = elm.SourceSin() if "sin(" in val else (elm.SourcePulse() if "pulse(" in val else elm.SourceV())
        elif k == "I":
            e = elm.SourceI()
        elif k == "S":
            e = elm.Switch()
        elif k in ("E", "H", "B"):
            e = elm.SourceControlledV()
        elif k in ("G", "F"):
            e = elm.SourceControlledI()
        else:
            e = elm.Resistor()
        dx, dy = b[0] - a[0], b[1] - a[1]
        length = abs(dx) + abs(dy)
        e.at(a)
        if abs(dx) >= abs(dy):
            e.right().length(length) if dx >= 0 else e.left().length(length)
            horizontal = True
        else:
            e.down().length(length) if dy < 0 else e.up().length(length)
            horizontal = False
        # polarity: sources have their + end, and diodes their cathode, at the END of the element by default
        if k in ("V", "I", "B", "E", "H", "G", "F"):
            reverse = pin_at_a == "p"
        elif k == "D":
            reverse = pin_at_a != "anode"
        else:
            reverse = False
        if reverse:
            e.reverse()
        e.label(label_of(dev.part), loc="top" if horizontal else "bottom", ofst=0.15 if horizontal else 0.3)
        self.labels.append(dev.ref)
        self.placed.add(dev.ref)
        return self.add(e)

    def anchors(self, e: Any) -> dict[str, Point]:
        return {k: (float(v[0]), float(v[1])) for k, v in e.absanchors.items() if hasattr(v, "__getitem__")}

    def rail_symbol(self, net: str, p: Point, toward: str) -> None:
        """A ground or supply symbol at ``p``; ``toward`` is where its stub may go ("up", "down", "left")."""
        import schemdraw.elements as elm

        if toward == "left":
            self.line(p, (p[0] - 0.6, p[1]))
            p = (p[0] - 0.6, p[1])
        if net in self.rails.ground:
            if toward == "up":
                self.line(p, (p[0], p[1] + 0.5))
                self.add(elm.Ground().at((p[0], p[1] + 0.5)).flip())
            else:
                self.add(elm.Ground().at(p))
            return
        if net in self.rails.negative:
            self.add(elm.Vss().at(p).label(self.rails.label(net), loc="bottom"))
        else:
            self.add(elm.Vdd().at(p).label(self.rails.label(net), loc="top"))

    def terminal(self, p: Point, name: str, side: str) -> None:
        """A named open terminal: the net continues on another row."""
        import schemdraw.elements as elm

        q = {"left": (p[0] - 1.0, p[1]), "right": (p[0] + 1.0, p[1]), "up": (p[0], p[1] + 1.0), "down": (p[0], p[1] - 1.0)}[side]
        self.line(p, q)
        loc = {"left": "left", "right": "right", "up": "top", "down": "bottom"}[side]
        self.add(elm.Dot(open=True).at(q).label(name, loc=loc, ofst=0.2))
        self.frozen.add(name)

    # -- graph ----------------------------------------------------------------------------------------------

    def passive_adjacency(self, devs: list[Device]) -> dict[str, list[tuple[str, Device]]]:
        adj: dict[str, list[tuple[str, Device]]] = defaultdict(list)
        for d in devs:
            if d.active or d.ref in self.placed:
                continue
            a, b = d.pins[0].net, d.pins[1].net
            if a != b and not self.rails.is_rail(a) and not self.rails.is_rail(b):
                adj[a].append((b, d))
                adj[b].append((a, d))
        return adj

    def entry_of(self, d: Device, net: str, exclude: set[str]) -> tuple[str, str] | None:
        """The (entry, exit) pins to pass through ``d`` from ``net``, or None."""
        for a, b in d.pairs():
            if d.net_of(a) == net:
                out = d.net_of(b)
                if out and out != net and not self.rails.is_rail(out) and out not in exclude:
                    return a, b
        return None

    @staticmethod
    def _path(prev: dict[str, tuple[str, Device] | None], end: str) -> list[tuple[str, Device]]:
        path: list[tuple[str, Device]] = []
        m: str | None = end
        while m is not None and prev.get(m) is not None:
            p = prev[m]
            assert p is not None
            path.append((m, p[1]))
            m = p[0]
        return list(reversed(path))

    @staticmethod
    def _entry_pin(pdev: Device, net_reached: str) -> str:
        return pdev.pins[1].name if pdev.pins[1].net != net_reached else pdev.pins[0].name

    def chain_from(self, start: str, devs: list[Device]) -> list[Step]:
        """From ``start``, through every active device reachable by passives, then on toward the output."""
        steps = [Step(start)]
        on_chain = {start}
        used: set[str] = set()
        cur = start
        while True:
            adj = self.passive_adjacency([d for d in devs if d.ref not in used])
            found = self.nearest_active(cur, adj, devs, on_chain, used)
            if found is None:
                break
            path, dev, entry, exit_ = found
            for net, pdev in path:
                steps.append(Step(net, pdev, self._entry_pin(pdev, net)))
                used.add(pdev.ref)
                on_chain.add(net)
            out = dev.net_of(exit_) or ""
            steps.append(Step(out, dev, entry, exit_))
            used.add(dev.ref)
            on_chain.add(out)
            cur = out
        goals = {n for n in self.outputs if n not in on_chain}
        if not self.outputs:
            goals |= {n for n in ("out", "vout") if n not in on_chain}
        goals |= {n for n in self.frozen if n not in on_chain}
        adj = self.passive_adjacency([d for d in devs if d.ref not in used])
        for net, pdev in self.bfs(cur, adj, goals, on_chain):
            steps.append(Step(net, pdev, self._entry_pin(pdev, net)))
            on_chain.add(net)
        return steps

    def bfs(self, start: str, adj: dict[str, list[tuple[str, Device]]], goals: set[str], avoid: set[str]) -> list[tuple[str, Device]]:
        """The path to the nearest goal, or, when no goal is reachable, to the farthest net (the chain still
        continues through series parts that lead nowhere special)."""
        prev: dict[str, tuple[str, Device] | None] = {start: None}
        q = deque([start])
        last = start
        while q:
            n = q.popleft()
            if n in goals:
                return self._path(prev, n)
            last = n
            for m, dv in adj.get(n, []):
                if m not in prev and (m not in avoid or m in goals) and (m not in self.frozen or m in goals):
                    prev[m] = (n, dv)
                    q.append(m)
        return self._path(prev, last)

    def nearest_active(self, cur: str, adj: dict[str, list[tuple[str, Device]]], devs: list[Device], on_chain: set[str], used: set[str]) -> tuple[list[tuple[str, Device]], Device, str, str] | None:
        """BFS over passives from ``cur`` to the closest unused active device the chain can pass through."""
        prev: dict[str, tuple[str, Device] | None] = {cur: None}
        q = deque([cur])
        while q:
            n = q.popleft()
            for d in devs:
                if not d.active or d.ref in used or d.ref in self.placed:
                    continue
                pair = self.entry_of(d, n, on_chain | self.frozen)
                if pair is not None:
                    return self._path(prev, n), d, pair[0], pair[1]
            for m, dv in adj.get(n, []):
                if m not in prev and m not in on_chain and m not in self.frozen:
                    prev[m] = (n, dv)
                    q.append(m)
        return None

    # -- rows -----------------------------------------------------------------------------------------------

    def input_source(self) -> Device | None:
        srcs = [d for d in self.devs if d.family == "source" and SIGNAL_SOURCE_RE.search(d.part.value or "")]
        for d in srcs:
            if d.pins[1].net in self.rails.ground:
                return d
        return srcs[0] if srcs else None

    def start_net(self, devs: list[Device], row: int) -> str | None:
        nets: list[str] = []
        for d in devs:
            for n in d.nets():
                if not self.rails.is_rail(n) and n not in nets:
                    nets.append(n)
        if not nets:
            return None
        if row == 0:
            src = self.input_source()
            if src is not None:
                top = src.pins[0].net if src.pins[1].net in self.rails.ground else src.pins[1].net
                if top in nets:
                    return top
            for n in self.inputs:
                if n in nets:
                    return n
        degree: dict[str, int] = defaultdict(int)
        for d in devs:
            for n in d.nets():
                degree[n] += 1
        return max(nets, key=lambda n: (n in self.frozen, degree[n], -nets.index(n)))

    def run(self) -> None:
        supply_refs = {s.ref for s in self.rails.supplies}
        remaining = [d for d in self.devs if d.ref not in supply_refs]
        row = 0
        while remaining and row < 12:
            start = self.start_net(remaining, row)
            if start is None:
                break
            steps = self.chain_from(start, remaining)
            segments = self.segments(steps, remaining)
            for k, seg in enumerate(segments):
                self.begin_row()
                self.place_row(row, seg, remaining, continues=k < len(segments) - 1)
                self.end_row()
                row += 1
            left = [d for d in remaining if d.ref not in self.placed]
            if len(left) == len(remaining):
                self.place_loose(left[0])
                left = [d for d in remaining if d.ref not in self.placed]
            remaining = left
        for d in remaining:
            self.place_loose(d)
        self.draw_supplies()

    def step_width(self, s: Step, degree: dict[str, int]) -> float:
        slots = max(0, degree.get(s.net, 0) - 2) * PITCH + 0.8
        if s.dev is None:
            return slots
        if not s.dev.active:
            return UNIT + slots
        return {"opamp": 6.0, "Q": 3.0, "M": 3.5, "J": 3.5}.get(s.dev.family, 7.0) + slots

    def segments(self, steps: list[Step], devs: list[Device]) -> list[list[Step]]:
        """Split a long chain into rows of at most ``MAX_ROW_WIDTH``, breaking where no feedback part would
        have to cross from one row to the next (else at the widest point that fits)."""
        if len(steps) <= 2:
            return [steps]
        degree: dict[str, int] = defaultdict(int)
        for d in devs:
            for n in d.nets():
                degree[n] += 1
        nets = [s.net for s in steps]
        chain = set(nets)
        links = [(d.pins[0].net, d.pins[1].net) for d in devs if not d.active and d.ref not in self.placed and d.pins[0].net in chain and d.pins[1].net in chain]
        widths = [self.step_width(s, degree) for s in steps]
        out: list[list[Step]] = []
        lo = 0
        while lo < len(steps) - 1:
            acc = 0.0
            best = fallback = None
            for i in range(lo + 1, len(steps)):
                acc += widths[i]
                if acc > MAX_ROW_WIDTH and fallback is not None:
                    break
                fallback = i
                if i == len(steps) - 1:
                    best = i
                    break
                before, after = set(nets[lo:i]), set(nets[i + 1:])
                if not any((a in before and b in after) or (b in before and a in after) for a, b in links):
                    best = i
            hi = best if best is not None else fallback
            assert hi is not None
            seg = ([steps[lo]] if lo == 0 else [Step(steps[lo].net)]) + steps[lo + 1 : hi + 1]
            out.append(seg)
            lo = hi
        return out

    def begin_row(self) -> None:
        import schemdraw

        self.cur = schemdraw.Drawing(unit=UNIT, fontsize=FONTSIZE, show=False)
        self.row_top = self.row_bottom = 0.0
        self.tracks = []
        self.links = []
        self.row_nets = []
        self.chain_nets = []

    def end_row(self) -> None:
        """Measure the row and stack it under the previous one."""
        import schemdraw.elements as elm

        if not self.cur.elements:
            return
        bb = self.cur.get_bbox()
        y = 0.0 if self.stack_bottom is None else self.stack_bottom - ROW_GAP - float(bb.ymax)
        self.d += elm.ElementDrawing(self.cur).at((0, y))
        self.stack_bottom = y + float(bb.ymin)
        self.frozen |= set(self.row_nets)

    def new_net(self, name: str, x: float, y: float, row: int, below: bool = False, lead_in: bool = True) -> Net:
        g = Net(name, x, y, row, below=below, lead_in=lead_in)
        self.nets[name] = g
        self.row_nets.append(name)
        return g

    def plan(self, g: Net, devs: list[Device], chain_devs: set[str]) -> tuple[list[Device], list[Device], bool]:
        """What hangs on ``g``: shunts (to ground or a rail), links (to another net of this row), and whether
        the net also needs a label because something it touches is drawn elsewhere."""
        shunts: list[Device] = []
        links: list[Device] = []
        export = False
        for d in devs:
            if d.ref in self.placed or g.name not in d.nets():
                continue
            if d.ref in chain_devs:
                # the chain device itself; a side pin on this net (feedback to an input) is labelled at the pin
                continue
            if not d.active:
                a, b = d.pins[0].net, d.pins[1].net
                other = b if a == g.name else a
                if other == g.name:
                    continue
                if self.rails.is_rail(other):
                    shunts.append(d)
                elif other in self.chain_nets or other in self.row_nets:
                    links.append(d)
                else:
                    export = True
            else:
                export = True
        return shunts, links, export

    def set_plan(self, g: Net, devs: list[Device], chain_devs: set[str], plans: dict, labelled: bool = False) -> None:
        shunts, links, export = self.plan(g, devs, chain_devs)
        if labelled:
            export = False
        g.slots = len(shunts) + len(links) + (1 if export else 0)
        plans[g.name] = (shunts, links, export)

    def place_row(self, row: int, steps: list[Step], devs: list[Device], continues: bool = False) -> None:
        chain_devs = {s.dev.ref for s in steps if s.dev}
        self.chain_nets = [s.net for s in steps]
        last_net = self.chain_nets[-1]
        ends_with_terminal = continues or last_net in self.outputs or last_net in self.frozen or (row == 0 and len(steps) > 1)
        g: Net | None = None
        plans: dict[str, tuple[list[Device], list[Device], bool]] = {}
        for i, s in enumerate(steps):
            last = i == len(steps) - 1
            if s.dev is None or g is None:
                starts_labelled = s.net in self.frozen or row > 0
                g = self.new_net(s.net, 0.0, 0.0, row, lead_in=starts_labelled)
                self.set_plan(g, devs, chain_devs, plans, labelled=starts_labelled or (last and ends_with_terminal))
                if starts_labelled:
                    self.terminal((g.x, g.y), s.net, "left")
                    g.labelled = True
                continue
            g = self.place_step(s, g, devs, chain_devs, plans, row, labelled=last and ends_with_terminal)
        for name in list(self.row_nets):
            g2 = self.nets[name]
            shunts, links, export = plans.get(name, ([], [], False))
            if export and not g2.labelled:
                self.terminal(g2.take(), name, "down" if g2.below else "up")
                g2.labelled = True
            for d in shunts:
                self.shunt(d, g2)
            for d in links:
                if d.ref not in self.placed and all(n in self.nets and self.nets[n].row == row for n in d.nets()):
                    self.links.append((d, d.pins[0].net, d.pins[1].net))
                    self.placed.add(d.ref)
        self.resolve_links()
        for name in self.row_nets:
            self.bar(self.nets[name])
        g_last = self.nets[last_net]
        if ends_with_terminal and not g_last.labelled:
            self.terminal((g_last.end, g_last.y), last_net, "right")
            g_last.labelled = True

    def place_step(self, s: Step, g: Net, devs: list[Device], chain_devs: set[str], plans: dict, row: int, labelled: bool) -> Net:
        dev = s.dev
        assert dev is not None
        start: Point = (g.end, g.y)
        if not dev.active:
            end = (start[0] + UNIT, start[1])
            self.element(dev, start, end, s.entry)
            g_out = self.new_net(s.net, end[0], end[1], row)
            self.set_plan(g_out, devs, chain_devs, plans, labelled)
            return g_out
        self.placed.add(dev.ref)
        self.labels.append(dev.ref)
        start = (g.end + (1.0 if g.slots else 0.0), g.y)
        if dev.family in ("NE555", "reg", "ic"):
            start = (start[0] + 1.5, g.y)
        if dev.family == "opamp":
            start = (max(start[0], g.x + 1.2), g.y)
        self.line((g.end, g.y), start)  # the lead from the net's bar to the device
        if dev.family == "opamp":
            return self.place_opamp(dev, s, start, devs, chain_devs, plans, row, labelled)
        if dev.family in ("Q", "M", "J"):
            return self.place_transistor(dev, s, start, devs, chain_devs, plans, row, labelled)
        return self.place_ic(dev, s, start, devs, chain_devs, plans, row, labelled)

    def side_pin(self, dev: Device, pin: str, p: Point, side: str, devs: list[Device]) -> None:
        """A device pin the chain does not use: a rail symbol, or a label when the net goes elsewhere."""
        net = dev.net_of(pin)
        if net is None:
            return
        if self.rails.is_rail(net):
            self.rail_symbol(net, p, {"left": "left", "top": "up", "bottom": "down", "right": "up"}[side])
            return
        others = [d for d in devs if d.ref != dev.ref and net in d.nets()]
        if not others and net not in self.nets:
            return  # a pin left open
        self.terminal(p, net, {"left": "left", "right": "right", "top": "up", "bottom": "down"}[side])

    def place_opamp(self, dev: Device, s: Step, start: Point, devs: list[Device], chain_devs: set[str], plans: dict, row: int, labelled: bool) -> Net:
        import schemdraw.elements as elm

        anchor = "in1" if s.entry == "inn" else "in2"
        pin_y = start[1] + (STEP if anchor == "in1" else -STEP)
        self.line(start, (start[0] + 0.5, start[1]))
        self.line((start[0] + 0.5, start[1]), (start[0] + 0.5, pin_y))
        e = elm.Opamp(leads=True).right().anchor(anchor).at((start[0] + 0.5, pin_y))
        e.label(dev.ref + (f"\n{dev.part.model}" if dev.part.model else ""), loc="top", ofst=(-1.15, 0.45))
        self.add(e)
        a = self.anchors(e)
        other_anchor, other_pin = ("in2", "inp") if anchor == "in1" else ("in1", "inn")
        self.side_pin(dev, other_pin, a[other_anchor], "left", devs)
        self.side_pin(dev, "vcc", a["vd"], "top", devs)
        self.side_pin(dev, "vee", a["vs"], "bottom", devs)
        g_out = self.new_net(s.net, a["out"][0], a["out"][1], row)
        self.set_plan(g_out, devs, chain_devs, plans, labelled)
        return g_out

    def place_transistor(self, dev: Device, s: Step, start: Point, devs: list[Device], chain_devs: set[str], plans: dict, row: int, labelled: bool) -> Net:
        import schemdraw.elements as elm

        model = (dev.part.model or "").upper()
        if dev.family == "Q":
            pnp = "3906" in model or "TIP32" in model or "PNP" in model
            e = (elm.BjtPnp if pnp else elm.BjtNpn)(circle=True)
        elif dev.family == "M":
            pch = "9540" in model or model.startswith("MP") or "PMOS" in model
            e = (elm.PFet if pch else elm.NFet)(bulk=False)
        else:
            e = elm.JFetN()
        self.line(start, (start[0] + 0.5, start[1]))
        e.right()
        if dev.family in ("M", "J"):
            e.reverse()  # schemdraw draws FETs with the gate on the right; the chain enters from the left
        e.anchor(s.entry).at((start[0] + 0.5, start[1]))
        if dev.family == "Q":
            e.label(label_of(dev.part), loc="right", ofst=(0.3, 0))
        self.add(e)
        a = self.anchors(e)
        if dev.family != "Q":
            # a mirrored FET puts its "right" on the gate side: place the label beyond the drain and source leads
            xr = max(a.get("drain", start)[0], a.get("source", start)[0]) + 0.35
            self.add(elm.Label().at((xr, start[1])).label(label_of(dev.part), loc="center", halign="left", valign="center"))
        g_out: Net | None = None
        for p in dev.pins:
            if p.name == s.entry or p.name not in a:
                continue
            pt = a[p.name]
            if p.name == s.exit:
                g_out = self.new_net(s.net, pt[0], pt[1], row)
                self.set_plan(g_out, devs, chain_devs, plans, labelled)
            elif self.rails.is_rail(p.net):
                self.rail_symbol(p.net, pt, "up" if pt[1] > start[1] else "down")
            else:
                g = self.new_net(p.net, pt[0], pt[1], row, below=pt[1] < start[1])
                self.set_plan(g, devs, chain_devs, plans)
        assert g_out is not None
        return g_out

    def place_ic(self, dev: Device, s: Step, start: Point, devs: list[Device], chain_devs: set[str], plans: dict, row: int, labelled: bool) -> Net:
        import schemdraw.elements as elm

        sides = IC_SIDES.get(dev.family, {})
        n_left = (len(dev.pins) + 1) // 2
        side_of: dict[str, str] = {}
        for i, p in enumerate(dev.pins):
            side = sides.get(p.name) or ("L" if i < n_left else "R")
            if p.name == s.exit:
                side = "R"
            if p.name == s.entry:
                side = "L"
            side_of[p.name] = side
        order = [n for n in sides if n in side_of] + [p.name for p in dev.pins if p.name not in sides]
        pins = [elm.IcPin(name=n.upper() if side_of[n] in ("L", "R") else "", side=side_of[n], anchorname=n) for n in reversed(order)]
        e = elm.Ic(pins=pins, pinspacing=1.0, edgepadW=0.6, edgepadH=0.5, leadlen=0.6)
        self.line(start, (start[0] + 0.5, start[1]))
        e.right().anchor(s.entry).at((start[0] + 0.5, start[1]))
        e.label(dev.ref + (f"\n{dev.part.model}" if dev.part.model else ""), loc="top", ofst=(-1.6, 0.3))
        self.add(e)
        a = self.anchors(e)
        g_out: Net | None = None
        seen: dict[str, Point] = {}
        entry_net = dev.net_of(s.entry)
        for p in dev.pins:
            if p.name == s.entry or p.name not in a:
                continue
            pt = a[p.name]
            side = SIDE_NAME[side_of[p.name]]
            if p.name == s.exit:
                g_out = self.new_net(s.net, pt[0], pt[1], row)
                self.set_plan(g_out, devs, chain_devs, plans, labelled)
            elif self.rails.is_rail(p.net):
                self.side_pin(dev, p.name, pt, side, devs)
            elif p.net == entry_net or p.net in seen:
                q = a[s.entry] if p.net == entry_net else seen[p.net]
                xo = min(pt[0], q[0]) - 0.5 if side == "left" else max(pt[0], q[0]) + 0.5
                self.line(pt, (xo, pt[1]))
                self.line((xo, pt[1]), (xo, q[1]))
                self.line((xo, q[1]), q)
                self.dot((xo, q[1]))
            else:
                seen[p.net] = pt
                self.side_pin(dev, p.name, pt, side, devs)
        assert g_out is not None
        return g_out

    # -- attachments ----------------------------------------------------------------------------------------

    def shunt(self, dev: Device, g: Net) -> None:
        a, b = dev.pins[0].net, dev.pins[1].net
        rail = b if a == g.name else a
        pin_at_net = dev.pins[0].name if a == g.name else dev.pins[1].name
        other = dev.pins[1].name if pin_at_net == dev.pins[0].name else dev.pins[0].name
        p = g.take()
        down = rail in self.rails.ground or rail in self.rails.negative
        if down:
            end = (p[0], p[1] - UNIT)
            self.element(dev, p, end, pin_at_net)
            self.rail_symbol(rail, end, "down")
        else:
            end = (p[0], p[1] + UNIT)
            self.element(dev, end, p, other)  # drawn top to bottom so the label sits on the right
            self.rail_symbol(rail, end, "up")

    def bar(self, g: Net) -> None:
        if g.taken == 0:
            return
        self.line((g.start, g.y), (g.end, g.y))
        for i in range(g.taken):
            self.dot(g.slot(i))

    def resolve_links(self) -> None:
        links = sorted(self.links, key=lambda t: abs(self.nets[t[1]].x - self.nets[t[2]].x))
        for dev, a, b in links:
            ga, gb = self.nets[a], self.nets[b]
            pa, pb = ga.take(), gb.take()
            if abs(pa[0] - pb[0]) < 0.5:
                xo = min(pa[0], pb[0]) - 1.6
                top, bot = (pa, pb) if pa[1] > pb[1] else (pb, pa)
                self.line(top, (xo, top[1]))
                self.line(bot, (xo, bot[1]))
                pin_top = dev.pins[0].name if (top is pa) == (dev.pins[0].net == a) else dev.pins[1].name
                self.element(dev, (xo, top[1]), (xo, bot[1]), pin_top)
                continue
            left, right = (pa, pb) if pa[0] < pb[0] else (pb, pa)
            y = self.free_track(left[0], right[0])
            self.line(pa, (pa[0], y))
            self.line(pb, (pb[0], y))
            span = right[0] - left[0]
            length = span if span < UNIT + 1.0 else UNIT
            x1 = left[0] + (span - length) / 2
            x2 = x1 + length
            self.line((left[0], y), (x1, y))
            self.line((x2, y), (right[0], y))
            pin_left = dev.pins[0].name if (left is pa) == (dev.pins[0].net == a) else dev.pins[1].name
            self.element(dev, (x1, y), (x2, y), pin_left)

    def free_track(self, x1: float, x2: float) -> float:
        y = self.row_top + 0.9
        while any(not (x2 < tx1 - 0.6 or x1 > tx2 + 0.6) and abs(ty - y) < TRACK - 0.05 for tx1, tx2, ty in self.tracks):
            y += TRACK
        self.tracks.append((x1, x2, y))
        return y

    # -- leftovers and supplies -----------------------------------------------------------------------------

    def place_loose(self, dev: Device) -> None:
        self.begin_row()
        if not dev.active:
            a, b = dev.pins[0].net, dev.pins[1].net
            if self.rails.is_rail(a) and not self.rails.is_rail(b):
                a, b = b, a
            pin_a = dev.pins[0].name if a == dev.pins[0].net else dev.pins[1].name
            self.terminal((0.0, 0.0), a, "left")
            self.element(dev, (0.0, 0.0), (UNIT, 0.0), pin_a)
            if self.rails.is_rail(b):
                self.rail_symbol(b, (UNIT, 0.0), "down" if (b in self.rails.ground or b in self.rails.negative) else "up")
            else:
                self.terminal((UNIT, 0.0), b, "right")
        else:
            pairs = dev.pairs()
            entry, exit_ = pairs[0] if pairs else (dev.pins[0].name, dev.pins[-1].name)
            g = self.new_net(dev.net_of(entry) or "?", 0.0, 0.0, 99)
            self.terminal((0.0, 0.0), g.name, "left")
            g_out = self.place_step(Step(dev.net_of(exit_) or "?", dev, entry, exit_), g, [], set(), {}, 99, labelled=True)
            self.terminal((g_out.x, g_out.y), g_out.name, "right")
        self.placed.add(dev.ref)
        self.end_row()
        self.warnings.append(f"{dev.ref} is drawn apart from the rest (its nets could not be routed)")

    def draw_supplies(self) -> None:
        if not self.rails.supplies:
            return
        self.begin_row()
        x = 0.0
        for d in self.rails.supplies:
            pin_top = d.pins[0].name if d.pins[1].net in self.rails.ground else d.pins[1].name
            rail = d.net_of(pin_top) or ""
            top, bottom = (x, 0.0), (x, -UNIT)
            if rail in self.rails.negative:
                # a negative supply: ground on top, the rail symbol below
                other = dev_other = d.pins[1].name if pin_top == d.pins[0].name else d.pins[0].name
                self.element(d, top, bottom, dev_other)
                self.rail_symbol("0", top, "up")
                self.rail_symbol(rail, bottom, "down")
                del other
            else:
                self.element(d, top, bottom, pin_top)
                self.rail_symbol("0", bottom, "down")
                self.rail_symbol(rail, top, "up")
            x += 4.5
        self.end_row()


def draw_schematic(parts: list[Part], path: Path, inputs: list[str] | None = None, outputs: list[str] | None = None) -> AutoResult:
    """Lay out ``parts`` and save the SVG at ``path``."""
    try:
        import schemdraw

        schemdraw.use("svg")
        lay = Layout(parts, inputs or [], outputs or [])
        lay.run()
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        lay.d.save(str(path))
        missing = [d.ref for d in lay.devs if d.ref not in lay.placed]
        if missing:
            lay.warnings.append("not drawn: " + ", ".join(missing))
        return AutoResult(ok=True, svg_path=str(path), labels=lay.labels, warnings=lay.warnings)
    except Exception as exc:  # noqa: BLE001 - a drawing problem never stops a run
        log.warning("auto schematic failed: %s", exc, exc_info=True)
        return AutoResult(ok=False, error=f"{type(exc).__name__}: {exc}")
