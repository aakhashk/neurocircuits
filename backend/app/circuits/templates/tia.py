"""Transimpedance amplifier (SPEC 8.1): photodiode current into the inverting input, ``Rf`` and ``Cf`` in
feedback, non-inverting input at ``vref``. The 20 pF photodiode capacitance belongs to the stimulus block
(compiler), not to this template.

``Cf`` is optional in the params but never below the stability minimum ``sqrt(Cpd / (2 pi Rf GBW))``: without
it the 20 pF photodiode turns the TIA into a resonance that peaks 7–14 dB at 200–430 kHz (far above the
20 kHz AC sweep, so no measurement would show it). A missing or smaller ``cf`` is raised to that minimum, so
every compiled TIA is stable (SPEC 9.5: designs stay valid). ``GBW`` is the card's ``opamp_gbw_hz``, which the
design builder passes as the context param ``gbw_hz`` (``app.circuits.compiler.context_params``).

``Cf`` is a stability part, not a design-choice value, so it is **exempt from the kit** (:data:`KIT_EXEMPT_ROLES`,
docs/decisions.md): a kit capacitor is used when one is close, otherwise the value is rounded *up* to the next
E12 ceramic (``10 pF``, ``12 pF`` ...). A kit of only 10 nF capacitors (SPEC 13's demo event) therefore never
makes a design unbuildable through its TIA.
"""

from __future__ import annotations

import math
from collections.abc import Mapping

import schemdraw
import schemdraw.elements as elm

from app.circuits.equations import (
    ceil_series_value,
    nearest_available,
    relative_error,
    tia_bandwidth_hz,
    tia_gain_v_per_a,
)
from app.circuits.templates.base import (
    PD_CAP_F,
    Rails,
    by_role,
    comp,
    fmt_si,
    fmt_value,
    opamp_label,
    opamp_output_hint,
    register,
    schema_check,
)
from app.domain.design import ComponentValue
from app.domain.requirement import AvailableParts

#: Cf is rounded to the kit only when a kit value is within this relative distance
CF_KIT_TOLERANCE = 0.5
#: rounding Cf up to the next kit value is accepted up to this factor above the ideal value
CF_ROUND_UP_MAX = 3.0
#: op-amp speed the minimum Cf is sized for when no ``gbw_hz`` context param is given (MCP6004 datasheet)
CF_SIZING_GBW_HZ = 1e6
#: roles that are not checked against the kit (``app.circuits.compiler.not_in_kit``): the compensation capacitor
KIT_EXEMPT_ROLES: tuple[str, ...] = ("Cf",)
#: series a compensation capacitor that is not in the kit is rounded up to (standard ceramics)
CF_SERIES = "E12"


def min_cf(rf: float, gbw_hz: float = CF_SIZING_GBW_HZ, cpd: float = PD_CAP_F) -> float:
    """Smallest feedback capacitor that keeps the TIA from peaking: ``sqrt(Cpd / (2 pi Rf GBW))``."""
    return math.sqrt(cpd / (2 * math.pi * rf * gbw_hz))


class TiaTemplate:
    name = "tia"
    params_schema: dict[str, tuple[type, float, float]] = {
        "rf": (float, 1e3, 1e7),
        "cf": (float, 0.0, 1e-6),
        "gbw_hz": (float, 1e3, 1e9),
    }
    roles = ("Rf", "Cf")
    has_opamp = True

    def solve(self, params: Mapping[str, float], available: AvailableParts) -> list[ComponentValue]:
        schema_check(self.params_schema, params, ("rf",))
        rf_ideal = float(params["rf"])
        rf = nearest_available(rf_ideal, available.resistors)
        comps = [comp("R", "", "Rf", rf, rf_ideal)]
        floor = min_cf(rf, float(params.get("gbw_hz") or CF_SIZING_GBW_HZ))
        cf_ideal = max(float(params.get("cf") or 0.0), floor)
        caps = [float(c) for c in available.capacitors]
        nearest = nearest_available(cf_ideal, caps)
        above = [c for c in caps if c >= floor]
        if nearest >= floor and relative_error(nearest, cf_ideal) <= CF_KIT_TOLERANCE:
            cf_val = nearest
        elif above and min(above) <= CF_ROUND_UP_MAX * cf_ideal:
            cf_val = min(above)  # the nearest kit part is below the stability floor: next one up
        else:
            # no kit capacitor is close (a kit without pF ceramics would turn 22 pF into 1 nF and kill the
            # bandwidth): the next standard ceramic at or above the asked value; Cf is kit-exempt
            cf_val = ceil_series_value(cf_ideal, CF_SERIES)
        comps.append(comp("C", "", "Cf", cf_val, cf_ideal))
        return comps

    def actual_params(self, comps: list[ComponentValue]) -> dict[str, float]:
        r = by_role(comps)
        rf = r["Rf"].value
        out = {"rf": rf, "gain_v_per_a": tia_gain_v_per_a(rf)}
        if "Cf" in r:
            out["cf"] = r["Cf"].value
            out["bandwidth_hz"] = tia_bandwidth_hz(rf, r["Cf"].value)
        return out

    def netlist(self, stage_id: str, comps: list[ComponentValue], in_node: str, out_node: str, rails: Rails) -> str:
        r = by_role(comps)
        lines = [
            rails.opamp_line(stage_id, rails.vref, in_node, out_node),
            f"{r['Rf'].ref} {in_node} {out_node} {fmt_value(r['Rf'].value)}",
        ]
        if "Cf" in r:
            lines.append(f"{r['Cf'].ref} {in_node} {out_node} {fmt_value(r['Cf'].value)}")
        return "\n".join(lines)

    def draw(self, d: schemdraw.Drawing, stage_id: str, comps: list[ComponentValue], rails: Rails | None = None) -> None:
        r = by_role(comps)
        rails = rails or Rails()
        n_in = d.add(elm.Dot())
        op = d.add(elm.Opamp(leads=True).anchor("in1").label(opamp_label(stage_id, rails), loc="center", ofst=(0, -0.9)))
        d.add(elm.Line().at(op.in2).left(0.5))
        d.add(elm.Line().down(0.6))
        d.add(elm.Dot(open=True).label(rails.vref_label, loc="bottom"))
        d.add(elm.Line().at(op.out).right(0.6))
        n_out = d.add(elm.Dot())
        d.add(elm.Line().at(n_in.center).up(1.6))
        d.add(elm.Resistor().right().tox(n_out.center).label(f"{r['Rf'].ref}\n{fmt_si(r['Rf'].value, 'Ω')}"))
        d.add(elm.Line().toy(n_out.center))
        if "Cf" in r:
            d.add(elm.Line().at(n_in.center).up(2.8))
            d.add(elm.Capacitor().right().tox(n_out.center).label(f"{r['Cf'].ref}\n{fmt_si(r['Cf'].value, 'F')}"))
            d.add(elm.Line().toy(n_out.center))
        d.here = n_out.center

    def probe_node(self, stage_id: str) -> str:
        return f"{stage_id}_out"

    def pin_hint(self, stage_id: str, opamp_index: int | None) -> str:
        return opamp_output_hint(opamp_index)


TEMPLATE = register(TiaTemplate())
