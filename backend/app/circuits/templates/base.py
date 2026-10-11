"""Template protocol (SPEC 8), registry, and helpers shared by the templates.

A template turns ideal params into kit components (``solve``), emits its netlist lines between two
nodes (``netlist``), draws itself with schemdraw (``draw``), names its probe node and tells the user
where to put the scope probe on the MCP6004 (``pin_hint``, SPEC 17.4).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

from app.domain.design import ComponentKind, ComponentValue, make_ref
from app.domain.requirement import AvailableParts

if TYPE_CHECKING:
    import schemdraw

__all__ = [
    "MCP6004_PINS",
    "OPAMP_MODEL",
    "PD_CAP_F",
    "Rails",
    "Template",
    "all_templates",
    "by_role",
    "comp",
    "fmt_si",
    "fmt_value",
    "get_template",
    "mcp6004_pin_hint",
    "opamp_label",
    "opamp_output_hint",
    "rebind",
    "register",
]

OPAMP_MODEL = "OPAMP_BEHAV"
#: photodiode capacitance in the stimulus block (the compiler emits it; the TIA sizes its minimum Cf from it)
PD_CAP_F = 20e-12

#: MCP6004 quad op-amp pinout (datasheet): letter -> (out, inverting, non-inverting). VDD 4, VSS 11.
MCP6004_PINS: dict[str, tuple[int, int, int]] = {
    "A": (1, 2, 3),
    "B": (7, 6, 5),
    "C": (8, 9, 10),
    "D": (14, 13, 12),
}
_LETTERS = "ABCD"


@dataclass(frozen=True)
class Rails:
    """Supply / reference nodes and op-amp settings a stage is compiled against.

    ``knobs`` carries stage-level overrides a fault injected (``polarity`` for the detector diode).
    ``opamp_pins`` is ``"behav"`` (``OPAMP_BEHAV``: inp inn out vcc vee, takes ``GBW=``) or ``"microchip"``
    (vendor macro-model pin order: inp inn vcc vee out, fixed speed). ``vref_label`` / ``notes`` only
    annotate the schematic (a stage whose reference a fault moved, a slow op-amp).
    """

    vcc: str = "vcc"
    vref: str = "vref"
    gnd: str = "0"
    opamp_model: str = OPAMP_MODEL
    opamp_gbw_hz: float = 1e6
    opamp_pins: str = "behav"
    knobs: Mapping[str, float] = field(default_factory=dict)
    vref_label: str = "vref"
    notes: tuple[str, ...] = ()

    def opamp_line(self, stage_id: str, inp: str, inn: str, out: str) -> str:
        """``X_{stage} inp inn out vcc gnd OPAMP_BEHAV GBW=...`` (pin order of ``opamp_behav.lib``), or the
        vendor macro-model's ``X_{stage} inp inn vcc gnd out MCP6001``."""
        if self.opamp_pins == "microchip":
            return f"X_{stage_id} {inp} {inn} {self.vcc} {self.gnd} {out} {self.opamp_model}"
        return f"X_{stage_id} {inp} {inn} {out} {self.vcc} {self.gnd} {self.opamp_model} GBW={fmt_value(self.opamp_gbw_hz)}"


@runtime_checkable
class Template(Protocol):
    name: str
    #: param name -> (type, min, max)
    params_schema: dict[str, tuple[type, float, float]]
    #: component roles in netlist order
    roles: tuple[str, ...]
    has_opamp: bool

    def solve(self, params: Mapping[str, float], available: AvailableParts) -> list[ComponentValue]:
        """Ideal values from the design equations, rounded to the kit; ``ideal_value`` kept on each part."""
        ...

    def actual_params(self, comps: list[ComponentValue]) -> dict[str, float]:
        """Params recomputed from the (rounded) component values (SPEC 8.1 'actual')."""
        ...

    def netlist(self, stage_id: str, comps: list[ComponentValue], in_node: str, out_node: str, rails: Rails) -> str:
        ...

    def draw(self, d: schemdraw.Drawing, stage_id: str, comps: list[ComponentValue], rails: Rails | None = None) -> None:
        """Draw from the drawing's current point (the stage input) and leave it at the stage output; ``rails``
        (optional) carries fault overrides to show (reversed diode, moved reference, slow op-amp)."""
        ...

    def probe_node(self, stage_id: str) -> str: ...

    def pin_hint(self, stage_id: str, opamp_index: int | None) -> str:
        """Where to put the probe for this stage's output (e.g. ``"U1 pin 7 (MCP6004 output B)"``, stored keyed
        by the node); ``opamp_index`` counts op-amps in the design from 0."""
        ...


_REGISTRY: dict[str, Template] = {}


def register(template: Template) -> Template:
    _REGISTRY[template.name] = template
    return template


def get_template(name: str) -> Template:
    try:
        return _REGISTRY[name]
    except KeyError:
        raise KeyError(f"unknown template {name!r}; available: {sorted(_REGISTRY)}") from None


def all_templates() -> dict[str, Template]:
    return dict(_REGISTRY)


# --- helpers ------------------------------------------------------------------------------------------


def comp(
    kind: ComponentKind, stage_id: str, role: str, value: float, ideal: float | None = None, model: str | None = None
) -> ComponentValue:
    return ComponentValue(
        ref=make_ref(kind, stage_id, role), kind=kind, value=value, ideal_value=ideal, stage=stage_id, role=role, model=model
    )


def by_role(comps: list[ComponentValue]) -> dict[str, ComponentValue]:
    return {c.role: c for c in comps}


def rebind(comps: list[ComponentValue], stage_id: str) -> list[ComponentValue]:
    """Copies of ``comps`` stamped with ``stage_id`` (``solve`` does not know the stage id, SPEC 8)."""
    return [c.model_copy(update={"stage": stage_id, "ref": make_ref(c.kind, stage_id, c.role)}) for c in comps]


def fmt_value(v: float) -> str:
    """SPICE-safe number (``1e-08``, ``100000``); no unit suffixes, so ``M`` can never be read as milli."""
    return f"{float(v):.6g}"


def fmt_si(v: float, unit: str) -> str:
    """Human-readable value with an SI prefix for labels: ``19.9 kΩ``, ``10 nF``."""
    if v == 0:
        return f"0 {unit}"
    prefixes = [(1e6, "M"), (1e3, "k"), (1.0, ""), (1e-3, "m"), (1e-6, "µ"), (1e-9, "n"), (1e-12, "p")]
    for scale, prefix in prefixes:
        if abs(v) >= scale * 0.9999:
            return f"{v / scale:.3g} {prefix}{unit}"
    return f"{v:.3g} {unit}"


def mcp6004_pin_hint(opamp_index: int) -> tuple[str, str, int, int, int]:
    """``(chip, letter, out_pin, inn_pin, inp_pin)`` for the n-th op-amp (0-based) across quad packages."""
    chip = f"U{opamp_index // 4 + 1}"
    letter = _LETTERS[opamp_index % 4]
    out, inn, inp = MCP6004_PINS[letter]
    return chip, letter, out, inn, inp


def opamp_output_hint(opamp_index: int | None) -> str:
    """``"U1 pin 7 (MCP6004 output B)"`` (SPEC 17.4 wording; pin numbers from the MCP6004 datasheet)."""
    if opamp_index is None:
        return "op-amp output"
    chip, letter, out, _, _ = mcp6004_pin_hint(opamp_index)
    return f"{chip} pin {out} (MCP6004 output {letter})"


def opamp_label(stage_id: str, rails: Rails | None) -> str:
    """Schematic label of a stage's op-amp, with any fault note (``"X_gain\nGBW 10 kHz"``)."""
    label = f"X_{stage_id}"
    if rails is not None and rails.notes:
        label += "\n" + "\n".join(rails.notes)
    return label


def schema_check(schema: dict[str, tuple[type, float, float]], params: Mapping[str, Any], required: tuple[str, ...]) -> None:
    """Range-check ``params`` against ``schema``; raise ``ValueError`` with a plain message."""
    for name in required:
        if name not in params:
            raise ValueError(f"missing param {name!r}; needs {', '.join(required)}")
    for name, value in params.items():
        if name not in schema:
            raise ValueError(f"unknown param {name!r}; allowed: {', '.join(schema)}")
        _, lo, hi = schema[name]
        if value is None:
            continue
        if not (lo <= float(value) <= hi):
            raise ValueError(f"param {name}={value:g} outside [{lo:g}, {hi:g}]")
