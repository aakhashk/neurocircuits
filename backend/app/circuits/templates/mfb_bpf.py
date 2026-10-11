"""Multiple-feedback band-pass with equal capacitors (SPEC 8.1).

``solve`` tries every kit capacitor, keeps the ones that put ``R1..R3`` in 1 kΩ–1 MΩ, picks the one with the
smallest total E-series rounding error, then recomputes the realised ``f0 / Q / gain`` from the rounded parts.
Capacitors whose rounding error is within :data:`TIE_BAND` of the best are treated as ties and the one whose
rounded parts realise ``f0`` and ``Q`` most closely wins (then the smallest C): the E12 grid repeats every
decade, so 1 nF and 10 nF often cost exactly the same and the old choice came down to floating-point noise.
When no capacitor puts every resistor in range the closest one is still returned and :func:`range_warnings`
says so (an out-of-range part is buildable, so this is advice for the agents, not an error).
"""

from __future__ import annotations

import math
from collections.abc import Mapping

import schemdraw
import schemdraw.elements as elm

from app.circuits.equations import (
    mfb_inverse,
    mfb_inverse_unequal,
    mfb_resistors,
    nearest_available,
    total_rounding_error,
)
from app.circuits.templates.base import (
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

R_MIN = 1e3
R_MAX = 1e6
#: capacitors whose total rounding error is within this fraction of the best one are ties (module notes)
TIE_BAND = 0.02


#: below this loop-gain margin GBW / (f0 (1 + 2 Q^2)) the op-amp's finite speed pulls f0 down by more than
#: ~2 % (measured on ngspice with OPAMP_BEHAV; tests/test_circuits_equations.py)
GBW_MARGIN_MIN = 10.0


def gbw_warning(f0: float, q: float, gbw_hz: float) -> str | None:
    """A plain-English note when the op-amp is too slow for these f0 / Q for the design equations to hold."""
    margin = gbw_hz / (f0 * (1 + 2 * q * q))
    if margin >= GBW_MARGIN_MIN:
        return None
    return (
        f"the op-amp's {fmt_si(gbw_hz, 'Hz')} gain-bandwidth is only {margin:.1f}x f0 (1 + 2 Q^2): expect the simulated "
        "centre frequency to sit a few percent below the design value (check f0_actual)"
    )


def range_warnings(comps: list[ComponentValue]) -> list[str]:
    """Plain-English notes for resistors whose design value falls outside 1 kΩ–1 MΩ (SPEC 8.1)."""
    out = []
    for c in comps:
        if c.kind != "R" or c.ideal_value is None:
            continue
        if not (R_MIN <= c.ideal_value <= R_MAX):
            out.append(
                f"{c.ref or c.role}: the equations ask for {fmt_si(c.ideal_value, 'Ω')}, outside the 1 kΩ–1 MΩ range "
                "no kit capacitor can avoid for these f0 / Q / gain"
            )
    return out


class MfbBpfTemplate:
    name = "mfb_bpf"
    params_schema: dict[str, tuple[type, float, float]] = {
        "f0": (float, 100.0, 20000.0),
        "Q": (float, 0.5, 20.0),
        "gain": (float, 0.1, 50.0),
    }
    roles = ("R1", "R2", "R3", "C1", "C2")
    has_opamp = True

    def choose(
        self, f0: float, q: float, gain: float, available: AvailableParts
    ) -> tuple[float, tuple[float, float, float], tuple[float, float, float]]:
        """``(C, ideal (R1,R2,R3), rounded (R1,R2,R3))``: every R in range first, then the least total rounding
        error; candidates within :data:`TIE_BAND` of that error are ranked by realised f0 + Q error, then C."""
        candidates: list[tuple[int, float, float, float, tuple[float, float, float], tuple[float, float, float]]] = []
        for c in sorted(set(float(x) for x in available.capacitors)):
            ideal = mfb_resistors(f0, q, gain, c)
            rounded = tuple(nearest_available(r, available.resistors) for r in ideal)
            in_range = all(R_MIN <= r <= R_MAX for r in ideal)
            f0_r, q_r, _ = mfb_inverse(*rounded, c)
            realised = abs(f0_r - f0) / f0 + abs(q_r - q) / q
            err = total_rounding_error(ideal, rounded)
            candidates.append((0 if in_range else 1, err, realised, c, (ideal.r1, ideal.r2, ideal.r3), rounded))  # type: ignore[arg-type]
        if not candidates:
            raise ValueError("mfb_bpf needs at least one capacitor in the kit")
        best_band = min(cand[0] for cand in candidates)
        pool = [cand for cand in candidates if cand[0] == best_band]
        best_err = min(cand[1] for cand in pool)
        ties = [cand for cand in pool if cand[1] <= best_err * (1 + TIE_BAND) + 1e-12]
        _, _, _, c, ideal_t, rounded_t = min(ties, key=lambda cand: (cand[2], cand[3]))
        return c, ideal_t, rounded_t

    def solve(self, params: Mapping[str, float], available: AvailableParts) -> list[ComponentValue]:
        schema_check(self.params_schema, params, ("f0", "Q", "gain"))
        f0, q, gain = float(params["f0"]), float(params["Q"]), float(params["gain"])
        c, ideal, rounded = self.choose(f0, q, gain, available)
        return self.components("", ideal, rounded, c)

    def components(
        self, stage_id: str, ideal: tuple[float, float, float], rounded: tuple[float, float, float], c: float
    ) -> list[ComponentValue]:
        return [
            comp("R", stage_id, "R1", rounded[0], ideal[0]),
            comp("R", stage_id, "R2", rounded[1], ideal[1]),
            comp("R", stage_id, "R3", rounded[2], ideal[2]),
            comp("C", stage_id, "C1", c, c),
            comp("C", stage_id, "C2", c, c),
        ]

    def actual_params(self, comps: list[ComponentValue]) -> dict[str, float]:
        """Realised ``f0 / Q / gain`` from the general (unequal-C) MFB formulas; ``C`` is the geometric mean
        (equal to C1 = C2 for a solved stage), kept for display."""
        r = by_role(comps)
        c1, c2 = r["C1"].value, r["C2"].value
        f0, q, gain = mfb_inverse_unequal(r["R1"].value, r["R2"].value, r["R3"].value, c1, c2)
        return {"f0": f0, "Q": q, "gain": gain, "C": math.sqrt(c1 * c2)}

    def netlist(self, stage_id: str, comps: list[ComponentValue], in_node: str, out_node: str, rails: Rails) -> str:
        r = by_role(comps)
        n1, n2 = f"{stage_id}_n1", f"{stage_id}_n2"
        return "\n".join(
            [
                f"{r['R1'].ref} {in_node} {n1} {fmt_value(r['R1'].value)}",
                f"{r['R2'].ref} {n1} {rails.vref} {fmt_value(r['R2'].value)}",
                f"{r['C1'].ref} {n1} {out_node} {fmt_value(r['C1'].value)}",
                f"{r['C2'].ref} {n1} {n2} {fmt_value(r['C2'].value)}",
                f"{r['R3'].ref} {n2} {out_node} {fmt_value(r['R3'].value)}",
                rails.opamp_line(stage_id, rails.vref, n2, out_node),
            ]
        )

    def draw(self, d: schemdraw.Drawing, stage_id: str, comps: list[ComponentValue], rails: Rails | None = None) -> None:
        r = by_role(comps)
        rails = rails or Rails()
        d.add(elm.Resistor().right().label(f"{r['R1'].ref}\n{fmt_si(r['R1'].value, 'Ω')}"))
        n1 = d.add(elm.Dot())
        d.add(elm.Resistor().down(1.8).label(f"{r['R2'].ref}\n{fmt_si(r['R2'].value, 'Ω')}", loc="bottom"))
        d.add(elm.Dot(open=True).label(rails.vref_label, loc="bottom"))
        d.add(elm.Capacitor().at(n1.center).right().label(f"{r['C2'].ref}\n{fmt_si(r['C2'].value, 'F')}"))
        n2 = d.add(elm.Dot())
        op = d.add(elm.Opamp(leads=True).anchor("in1").label(opamp_label(stage_id, rails), loc="center", ofst=(0, -0.9)))
        d.add(elm.Line().at(op.in2).left(0.5))
        d.add(elm.Line().down(0.6))
        d.add(elm.Dot(open=True).label(rails.vref_label, loc="bottom"))
        d.add(elm.Line().at(op.out).right(0.6))
        n_out = d.add(elm.Dot())
        d.add(elm.Line().at(n2.center).up(1.6))
        d.add(elm.Resistor().right().tox(n_out.center).label(f"{r['R3'].ref}\n{fmt_si(r['R3'].value, 'Ω')}"))
        d.add(elm.Line().toy(n_out.center))
        d.add(elm.Line().at(n1.center).up(2.8))
        d.add(elm.Capacitor().right().tox(n_out.center).label(f"{r['C1'].ref}\n{fmt_si(r['C1'].value, 'F')}"))
        d.add(elm.Line().toy(n_out.center))
        d.here = n_out.center

    def probe_node(self, stage_id: str) -> str:
        return f"{stage_id}_out"

    def pin_hint(self, stage_id: str, opamp_index: int | None) -> str:
        return opamp_output_hint(opamp_index)


TEMPLATE = register(MfbBpfTemplate())
