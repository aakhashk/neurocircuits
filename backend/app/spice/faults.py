"""Fault injection (SPEC 14): ``inject(design, mutation) -> Design`` is pure and returns a recompiled copy.

Location grammar (CLAUDE.md): ``"{stage}.{role}"`` for component value ops (``scale`` / ``set`` /
``swap_with``), ``"{stage}.vref"`` (``set_param vref``: the stage's reference node is held at the given
voltage by its own source; 0 = "reference pin left at ground", ``missing_vref``), ``"{stage}.opamp"``
(``set_param gbw``), ``"supply"`` (``set_param vcc``: VCC and the ideal VREF = VCC/2 follow), ``"det.D1"``
(``set_param polarity -1``: diode terminals swapped) and ``"none"`` (no fault).
A location whose stage or component is absent raises :class:`FaultNotApplicable`.

Every injected copy gets a fresh ULID (CLAUDE.md) with ``parent_id`` = the input design, so two faults on
the same design, or two fixes built from the same base, never share an id (the protocol caches predictions
by design id). :func:`inject` itself satisfies ``app.protocol.interfaces.Injector``; :func:`inject_labeled`
(``inject(design, mutation, label)``) only writes the label into the deck's title comment.

Purity (SPEC 14 "must be pure"), as implemented: the input design is never modified and the circuit of the
copy depends only on (design, mutation); the copy's ``id`` / ``created_at`` are fresh each call and the deck
uses the op-amp model present in ``circuits/models`` at call time (docs/decisions.md).

Values are checked before any deck is written: a component value that would not be positive and finite, a
supply or GBW that is not positive, a reference outside 0..supply, raise ``ValueError`` (the tool surface
answers ``invalid_args``), never a simulation error.
"""

from __future__ import annotations

import math

from app.circuits.compiler import CompileContext, recompile
from app.circuits.templates import get_template
from app.domain.design import NO_FAULT_LOCATION, ComponentValue, Design, FaultMutation, StageInstance
from app.domain.errors import FaultNotApplicable
from app.domain.ids import new_id, utc_now

__all__ = ["SUPPLY_LOCATION", "applicable", "inject", "inject_labeled", "parse_location"]

SUPPLY_LOCATION = "supply"
VREF_ROLE = "vref"
OPAMP_ROLE = "opamp"


def parse_location(location: str) -> tuple[str, str | None]:
    """``("bpf2", "R3")``, ``("bpf2", "vref")``, ``("supply", None)`` or ``("none", None)``."""
    loc = location.strip()
    if loc in (SUPPLY_LOCATION, NO_FAULT_LOCATION):
        return loc, None
    if "." not in loc:
        raise ValueError(f"fault location {location!r} must be 'stage.role', 'supply' or 'none'")
    stage, role = loc.split(".", 1)
    if not stage or not role:
        raise ValueError(f"fault location {location!r} must be 'stage.role'")
    return stage, role


def _stage(design: Design, stage_id: str, location: str) -> StageInstance:
    stage = design.stage(stage_id)
    if stage is None:
        raise FaultNotApplicable(f"{location}: this design has no stage {stage_id!r}")
    return stage


def _component(design: Design, stage_id: str, role: str, location: str) -> ComponentValue:
    stage = _stage(design, stage_id, location)
    comp = next((c for c in stage.components if c.role == role), None)
    if comp is None:
        raise FaultNotApplicable(f"{location}: stage {stage_id!r} has no component {role!r}")
    return comp


def _positive(value: float, what: str) -> float:
    v = float(value)
    if not (math.isfinite(v) and v > 0):
        raise ValueError(f"{what} must be a positive finite number, not {value!r}")
    return v


def _refresh_actual(design: Design, stage_id: str) -> None:
    stage = design.stage(stage_id)
    if stage is not None:
        stage.actual = get_template(stage.template).actual_params(stage.components)


def inject(design: Design, mutation: FaultMutation, *, location: str | None = None, tag: str | None = None) -> Design:
    """A new, recompiled ``Design`` with the fault applied; the input is left untouched.

    ``location`` (keyword-only) defaults to ``mutation.target`` (review addendum b). The copy gets a fresh
    ULID and ``parent_id`` pointing at ``design``; ``tag`` is written into the deck's title comment.
    """
    loc = (location or mutation.target or "").strip()
    if not loc:
        raise ValueError("a fault needs a location (mutation.target or the location argument)")
    stage_id, role = parse_location(loc)
    out = design.model_copy(deep=True, update={"parent_id": design.id, "id": new_id(), "created_at": utc_now()})
    out.overrides = dict(design.overrides)

    if stage_id == NO_FAULT_LOCATION:
        if not mutation.is_no_op:
            raise ValueError("location 'none' only takes the no-op mutation (scale by 1)")
    elif stage_id == SUPPLY_LOCATION:
        if mutation.op != "set_param" or mutation.param not in ("vcc", "supply_v"):
            raise ValueError("location 'supply' takes set_param vcc (volts)")
        out.overrides["supply_v"] = _positive(mutation.param_value, "supply (vcc, volts)")  # type: ignore[arg-type]
    elif role == VREF_ROLE:
        _stage(out, stage_id, loc)
        if mutation.op != "set_param" or mutation.param != "vref":
            raise ValueError(f"{loc} takes set_param vref (volts; 0 = pin left at ground)")
        vref = float(mutation.param_value)  # type: ignore[arg-type]
        supply = out.overrides.get("supply_v") or CompileContext.from_netlist(design.netlist).supply_v
        if not (math.isfinite(vref) and 0.0 <= vref <= supply):
            raise ValueError(f"{loc}: vref must be between 0 and the {supply:g} V supply, not {mutation.param_value!r}")
        out.overrides[f"{stage_id}.vref"] = vref
    elif role == OPAMP_ROLE:
        stage = _stage(out, stage_id, loc)
        if not get_template(stage.template).has_opamp:
            raise FaultNotApplicable(f"{loc}: stage {stage_id!r} has no op-amp")
        if mutation.op != "set_param" or mutation.param != "gbw":
            raise ValueError(f"{loc} takes set_param gbw (hertz)")
        out.overrides[f"{stage_id}.gbw"] = _positive(mutation.param_value, f"{loc}: gbw (hertz)")  # type: ignore[arg-type]
    elif mutation.op == "set_param":
        comp = _component(out, stage_id, role, loc)  # type: ignore[arg-type]
        if mutation.param != "polarity" or comp.kind != "D":
            raise ValueError(f"{loc}: set_param on a component only supports polarity on a diode")
        pol = float(mutation.param_value)  # type: ignore[arg-type]
        if pol not in (-1.0, 1.0):
            raise ValueError(f"{loc}: polarity is +1 (as designed) or -1 (fitted backwards), not {mutation.param_value!r}")
        out.overrides[f"{stage_id}.polarity"] = pol
    else:
        comp = _component(out, stage_id, role, loc)  # type: ignore[arg-type]
        if comp.kind == "D":
            raise ValueError(f"{loc}: a diode has no value to {mutation.op}; use set_param polarity")
        if mutation.op == "scale":
            comp.value = _positive(comp.value * mutation.factor, f"{loc} scaled value")  # type: ignore[operator]
        elif mutation.op == "set":
            comp.value = _positive(mutation.value, f"{loc} value")  # type: ignore[arg-type]
        elif mutation.op == "swap_with":
            other_stage, other_role = parse_location(mutation.swap_with or "")
            if other_role is None:
                raise ValueError(f"swap_with needs a 'stage.role' location, not {mutation.swap_with!r}")
            other = _component(out, other_stage, other_role, mutation.swap_with or "")
            if other.kind != comp.kind:
                raise FaultNotApplicable(f"{loc} and {mutation.swap_with}: cannot swap a {comp.kind} with a {other.kind}")
            comp.value, other.value = other.value, comp.value
            _refresh_actual(out, other_stage)
        _refresh_actual(out, stage_id)

    recompile(out, tag=tag)
    return out


def inject_labeled(design: Design, mutation: FaultMutation, label: str) -> Design:
    """:func:`inject` at ``mutation.target`` with ``label`` written into the deck's title comment (e.g.
    ``"as diagnosed"``, ``"fix"``). Not the protocol's ``Injector`` seam (two arguments): that is
    :func:`inject` itself."""
    return inject(design, mutation, tag=label)


def applicable(design: Design, mutation: FaultMutation, *, location: str | None = None) -> bool:
    """True when :func:`inject` would not raise :class:`FaultNotApplicable` (evals skip the rest)."""
    try:
        inject(design, mutation, location=location)
    except FaultNotApplicable:
        return False
    return True
