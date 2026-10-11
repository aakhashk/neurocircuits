"""Deck compiler (SPEC 8.4) and the design builder.

``compile(design, requirement)`` emits a complete ngspice deck (no analysis lines; the runner inserts one
before ``.end``) and stores it in ``Design.netlist``. The deck records the context it was compiled against
in a ``* cc-context:`` comment so that :func:`recompile` (fault injection) needs no requirement card, and the
op-amp model it used in a ``* cc-model:`` comment (:func:`model_used`, SPEC 8.3 "document which model").

Only the compiler writes decks, from template params and numbers; nothing an agent types reaches a deck
line except the topology label, which is reduced to a safe single-line comment (:func:`safe_comment`).
:func:`check_deck_safe` (also run by the runner on every deck) refuses ``.control`` blocks, ``.exec`` and
includes from outside ``circuits/models`` so that ngspice can never be made to run commands (SPEC 9.5).
"""

from __future__ import annotations

import math
import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from app.circuits.templates import get_template
from app.circuits.templates.base import OPAMP_MODEL, PD_CAP_F, Rails, fmt_si, fmt_value, rebind
from app.circuits.templates.tia import KIT_EXEMPT_ROLES as TIA_KIT_EXEMPT_ROLES
from app.domain.design import ComponentValue, Design, StageInstance, Stimulus
from app.domain.errors import SimError
from app.domain.requirement import AvailableParts, RequirementCard
from app.domain.steps import StageSpec

__all__ = [
    "KIT_EXEMPT",
    "MODELS_DIR",
    "OPAMP_LIB",
    "OPTION_LINE",
    "PD_CAP_F",
    "VENDOR_LIB",
    "CompileContext",
    "OpampChoice",
    "check_deck_safe",
    "check_stage_contract",
    "compile",
    "context_params",
    "deck_of",
    "derive_label",
    "design_from_specs",
    "kit_exempt",
    "model_used",
    "not_in_kit",
    "opamp_choice",
    "pin_hints",
    "recompile",
    "safe_comment",
    "set_stimulus",
    "solve_stage",
    "stimulus_lines",
    "stimulus_of",
    "with_context",
]

MODELS_DIR = Path(__file__).resolve().parent / "models"
OPAMP_LIB = MODELS_DIR / "opamp_behav.lib"
#: SPEC 8.3: the vendor macro-model is used when the user drops it here (Microchip pin order)
VENDOR_LIB = MODELS_DIR / "MCP6004.lib"
#: verified on this machine (CLAUDE.md "SPICE facts")
OPTION_LINE = ".option reltol=1e-3 gmin=1e-10 abstol=1e-12 vntol=1e-6"
INPUT_NODE = "pd"
STIM_BEGIN = "* --- stimulus ---"
STIM_END = "* --- end stimulus ---"
CONTEXT_PREFIX = "* cc-context:"
MODEL_PREFIX = "* cc-model:"
TITLE_PREFIX = "* circuit-council"

_STAGE_ID_RE = re.compile(r"[a-z][a-z0-9_]*")
_CONTEXT_RE = re.compile(r"(\w+)=([-+0-9.eE]+)")
_TITLE_RE = re.compile(r"design_id=(\S+)")
_UNSAFE_COMMENT_RE = re.compile(r"[^A-Za-z0-9 +._:=/()#,-]")
_SUBCKT_RE = re.compile(r"^\s*\.subckt\s+(\S+)((?:\s+[^\s=]+)+?)(?:\s+params:.*|\s+\S+=.*)?$", re.IGNORECASE)
#: dot-commands a deck may contain (the compiler's own plus analysis lines); everything else is refused
_ALLOWED_DOT = frozenset(
    {".title", ".include", ".inc", ".option", ".options", ".save", ".end", ".model", ".subckt", ".ends",
     ".param", ".ac", ".tran", ".op", ".temp", ".ic", ".nodeset", ".global"}
)  # fmt: skip
#: template order of the CLAUDE.md stage-id contract
_FILTER_TEMPLATES = frozenset({"mfb_bpf", "sk_bpf"})
_FIXED_STAGE_IDS = {"tia": "tia", "gain": "gain", "peak_det": "det"}
#: (template, role) pairs the kit check skips: the TIA compensation capacitor (docs/decisions.md)
KIT_EXEMPT: frozenset[tuple[str, str]] = frozenset(("tia", role) for role in TIA_KIT_EXEMPT_ROLES)


def safe_comment(text: str, max_len: int = 60) -> str:
    """``text`` reduced to one line of harmless characters for a ``*`` comment (no newline can ever reach a
    deck from an agent-chosen label)."""
    return _UNSAFE_COMMENT_RE.sub("_", " ".join(str(text).split()))[:max_len]


def check_deck_safe(deck: str) -> None:
    """Refuse a deck that could make ngspice do more than simulate: ``.control`` / ``.endc`` blocks (which run
    in batch mode, ``shell`` included), ``.exec``, ``.lib`` and any other dot-command not in the compiler's
    vocabulary, and ``.include`` of a file outside ``circuits/models``. Raises :class:`SimError`."""
    for raw in deck.splitlines():
        line = raw.strip()
        if not line.startswith("."):
            continue
        word = line.split(None, 1)[0].lower()
        if word not in _ALLOWED_DOT:
            raise SimError(f"deck refused: {word!r} is not allowed (only the compiler's own commands are)")
        if word in (".include", ".inc"):
            parts = line.split(None, 1)
            target = parts[1].strip().strip('"').strip("'") if len(parts) > 1 else ""
            try:
                path = Path(target).resolve()
            except (OSError, ValueError):
                raise SimError(f"deck refused: bad include {target!r}") from None
            allowed = {MODELS_DIR.resolve(), VENDOR_LIB.resolve().parent}
            if not allowed.intersection(path.parents):
                raise SimError(f"deck refused: include {target!r} is outside {MODELS_DIR}")


def check_stage_contract(stages: Sequence[StageInstance] | Sequence[StageSpec]) -> None:
    """CLAUDE.md stage ids in signal order: ``tia`` first, filters ``bpf1..bpfN`` consecutively, then at most
    one ``gain`` and at most one ``det`` (last). Fault locations, probe keys, ``gain_db`` (relative to
    ``tia_out``) and ``det_v`` (``det_out``) all rely on these names. Raises ``ValueError``."""
    if not stages:
        raise ValueError("a design needs at least one stage")
    ids = [s.stage_id for s in stages]
    for sid in ids:
        if not _STAGE_ID_RE.fullmatch(sid):
            raise ValueError(f"stage id {sid!r} must be lower-case letters, digits and underscores")
    if len(set(ids)) != len(ids):
        raise ValueError(f"duplicate stage ids: {ids}")
    order = {"tia": 0, "filter": 1, "gain": 2, "peak_det": 3}
    last_rank = -1
    n_filters = 0
    for i, s in enumerate(stages):
        if s.template in _FILTER_TEMPLATES:
            n_filters += 1
            expected, rank = f"bpf{n_filters}", order["filter"]
        elif s.template in _FIXED_STAGE_IDS:
            expected, rank = _FIXED_STAGE_IDS[s.template], order[s.template]
        else:
            raise ValueError(f"unknown template {s.template!r}")
        if s.stage_id != expected:
            raise ValueError(
                f"stage {i + 1} ({s.template}) must be named {expected!r}, not {s.stage_id!r} "
                "(stage ids in signal order: tia, bpf1, bpf2, ..., gain, det)"
            )
        if rank < last_rank or (rank == last_rank and rank != order["filter"]):
            raise ValueError(f"stage {s.stage_id!r} is out of order; use tia, bpf1..bpfN, gain, det")
        last_rank = rank
    if stages[0].template != "tia":
        raise ValueError("the first stage must be a 'tia': the photodiode current is injected at node pd")


@dataclass(frozen=True)
class OpampChoice:
    """Which op-amp model a deck uses (SPEC 8.3): the vendor macro-model when present, else ``OPAMP_BEHAV``."""

    name: str
    lib: Path
    pins: str  # "behav" | "microchip"
    vendor: bool

    def describe(self, gbw_hz: float) -> str:
        if self.vendor:
            return f"{self.name} vendor macro-model ({self.lib.name})"
        return f"{OPAMP_MODEL} behavioral, GBW {fmt_si(gbw_hz, 'Hz')}"


def opamp_choice() -> OpampChoice:
    """The vendor ``MCP6004.lib`` when the user dropped it in ``circuits/models`` (its first ``.subckt`` with
    five pins, Microchip order ``+in -in V+ V- out``), else the bundled behavioral model."""
    if VENDOR_LIB.exists():
        try:
            for line in VENDOR_LIB.read_text(encoding="utf-8", errors="replace").splitlines():
                m = _SUBCKT_RE.match(line)
                if m and len(m.group(2).split()) == 5:
                    return OpampChoice(name=m.group(1), lib=VENDOR_LIB, pins="microchip", vendor=True)
        except OSError:
            pass
    return OpampChoice(name=OPAMP_MODEL, lib=OPAMP_LIB, pins="behav", vendor=False)


@dataclass(frozen=True)
class CompileContext:
    """What a deck depends on besides the design: rails, op-amp speed and the default stimulus."""

    supply_v: float
    opamp_gbw_hz: float
    f_hz: float
    amp_a: float

    @classmethod
    def from_requirement(cls, requirement: RequirementCard) -> CompileContext:
        return cls(
            supply_v=requirement.supply_v,
            opamp_gbw_hz=requirement.opamp_gbw_hz,
            f_hz=requirement.target_f0_hz,
            amp_a=requirement.input_signal.amp_max_a,
        )

    @classmethod
    def from_netlist(cls, netlist: str) -> CompileContext:
        """Read the ``* cc-context:`` header a previous :func:`compile` wrote."""
        for line in netlist.splitlines():
            if line.startswith(CONTEXT_PREFIX):
                kv = {k: float(v) for k, v in _CONTEXT_RE.findall(line[len(CONTEXT_PREFIX) :])}
                try:
                    return cls(kv["supply_v"], kv["opamp_gbw_hz"], kv["f_hz"], kv["amp_a"])
                except KeyError as exc:
                    raise SimError(f"deck context header is missing {exc}") from None
        raise SimError("deck has no cc-context header; compile it with compile(design, requirement) first")

    def header(self) -> str:
        return (
            f"{CONTEXT_PREFIX} supply_v={fmt_value(self.supply_v)} opamp_gbw_hz={fmt_value(self.opamp_gbw_hz)} "
            f"f_hz={fmt_value(self.f_hz)} amp_a={fmt_value(self.amp_a)}"
        )

    def default_stimulus(self) -> Stimulus:
        return Stimulus(f_hz=self.f_hz, amp_a=self.amp_a, kind="sine")


# --- stimulus block --------------------------------------------------------------------------------------


def stimulus_lines(stimulus: Stimulus | None, include_pd_cap: bool = True) -> list[str]:
    """``Iin`` at node ``pd`` carrying both an AC magnitude of 1 (for ``.ac``) and the transient shape:
    a SIN for a sine stimulus, a DC level for a dc stimulus, nothing (dark) for ``None`` (``.op``)."""
    if stimulus is None:
        iin = f"Iin 0 {INPUT_NODE} dc 0 ac 1"
    elif stimulus.kind == "dc":
        iin = f"Iin 0 {INPUT_NODE} dc {fmt_value(stimulus.amp_a)} ac 1"
    else:
        iin = f"Iin 0 {INPUT_NODE} dc 0 ac 1 sin(0 {fmt_value(stimulus.amp_a)} {fmt_value(stimulus.f_hz)})"
    lines = [STIM_BEGIN, iin]
    if include_pd_cap:
        lines.append(f"Cpd {INPUT_NODE} 0 {fmt_value(PD_CAP_F)}")
    lines.append(STIM_END)
    return lines


def set_stimulus(netlist: str, stimulus: Stimulus | None) -> str:
    """The same deck with its stimulus block replaced (the photodiode capacitance is kept as it was)."""
    lines = netlist.splitlines()
    try:
        a = lines.index(STIM_BEGIN)
        b = lines.index(STIM_END)
    except ValueError:
        raise SimError("deck has no stimulus block; compile it with compile(design, requirement) first") from None
    include_pd_cap = any(ln.startswith("Cpd ") for ln in lines[a : b + 1])
    return "\n".join(lines[:a] + stimulus_lines(stimulus, include_pd_cap) + lines[b + 1 :]) + "\n"


_SIN_RE = re.compile(r"sin\(\s*[-+0-9.eE]+\s+([-+0-9.eE]+)\s+([-+0-9.eE]+)\s*\)", re.IGNORECASE)
_DC_RE = re.compile(r"\bdc\s+([-+0-9.eE]+)", re.IGNORECASE)


def stimulus_of(netlist: str) -> Stimulus | None:
    """The stimulus currently in the deck (inverse of :func:`stimulus_lines`)."""
    for line in netlist.splitlines():
        if line.startswith("Iin "):
            m = _SIN_RE.search(line)
            if m:
                return Stimulus(f_hz=float(m.group(2)), amp_a=float(m.group(1)), kind="sine")
            m = _DC_RE.search(line)
            if m and float(m.group(1)) != 0:
                return Stimulus(f_hz=0.0, amp_a=float(m.group(1)), kind="dc")
            return None
    raise SimError("deck has no Iin stimulus source")


def design_id_of(netlist: str) -> str | None:
    """The design id written in the title line, if any (the runner tags ``SimRun`` events with it)."""
    first = netlist.split("\n", 1)[0]
    m = _TITLE_RE.search(first) if first.startswith(TITLE_PREFIX) else None
    return m.group(1) if m else None


# --- compile -----------------------------------------------------------------------------------------------


def stage_rails(
    design: Design, stage: StageInstance, ctx: CompileContext, opamp: OpampChoice | None = None
) -> tuple[Rails, list[str]]:
    """Rails for one stage, applying the design's fault overrides; extra lines go in the faults block.

    ``{stage}.vref`` holds the stage's reference node at that voltage with its own source: 0.0 is "reference
    pin left at ground" (``missing_vref``, domain contract), so the node really sits at 0 V. ``{stage}.gbw``
    is a slow op-amp: always the behavioral model with that GBW (a vendor model has a fixed speed).
    """
    opamp = opamp or opamp_choice()
    ov = design.overrides
    extra: list[str] = []
    notes: list[str] = []
    vref = "vref"
    vref_label = "vref"
    key = f"{stage.stage_id}.vref"
    if key in ov:
        vref = f"{stage.stage_id}_vref"
        extra.append(f"V_{stage.stage_id}_vref {vref} 0 dc {fmt_value(ov[key])}")
        vref_label = "GND (vref missing)" if ov[key] == 0.0 else f"{ov[key]:g} V (not vref)"
    gbw_key = f"{stage.stage_id}.gbw"
    model, pins, gbw = (opamp.name, opamp.pins, ctx.opamp_gbw_hz)
    if gbw_key in ov:
        model, pins, gbw = OPAMP_MODEL, "behav", ov[gbw_key]
        notes.append(f"GBW {fmt_si(gbw, 'Hz')}")
    knobs = {"polarity": ov[f"{stage.stage_id}.polarity"]} if f"{stage.stage_id}.polarity" in ov else {}
    rails = Rails(
        vref=vref, opamp_model=model, opamp_gbw_hz=gbw, opamp_pins=pins, knobs=knobs, vref_label=vref_label,
        notes=tuple(notes),
    )
    return rails, extra


def model_used(design: Design | str) -> str:
    """The op-amp model a compiled deck used, from its ``* cc-model:`` line (for the build sheet / report)."""
    deck = design if isinstance(design, str) else design.netlist
    for line in deck.splitlines():
        if line.startswith(MODEL_PREFIX):
            return line[len(MODEL_PREFIX) :].strip()
    return ""


def _check_components(design: Design) -> None:
    for s in design.stages:
        for c in s.components:
            if c.kind in ("R", "C") and not (math.isfinite(c.value) and c.value > 0):
                raise SimError(f"{c.ref}: a {c.kind} value must be a positive finite number, not {c.value!r}")
            if c.model is not None and not re.fullmatch(r"[A-Za-z0-9_]+", c.model):
                raise SimError(f"{c.ref}: model name {c.model!r} is not a plain identifier")


def compile(  # noqa: A001 - the SPEC names it compile
    design: Design,
    requirement: RequirementCard | CompileContext,
    stimulus: Stimulus | None = None,
    *,
    tag: str | None = None,
) -> str:
    """Emit the deck for ``design`` and store it in ``design.netlist`` (SPEC 8.4; review addendum c).

    ``stimulus`` defaults to a sine at the target f0 with ``amp_max``; the runner swaps the block per analysis.
    ``tag`` (e.g. ``"fix"`` from the protocol's injector) is written into the title comment only.
    """
    ctx = requirement if isinstance(requirement, CompileContext) else CompileContext.from_requirement(requirement)
    if not design.stages:
        raise SimError("design has no stages")
    for s in design.stages:
        if not s.components:
            raise SimError(f"stage {s.stage_id} has no components; solve it first (design_from_specs)")
    try:
        check_stage_contract(design.stages)
    except ValueError as exc:
        raise SimError(str(exc)) from None
    _check_components(design)
    if not OPAMP_LIB.exists():
        raise SimError(f"op-amp model file missing: {OPAMP_LIB}")
    opamp = opamp_choice()
    supply = design.overrides.get("supply_v", ctx.supply_v)
    stim = stimulus if stimulus is not None else ctx.default_stimulus()

    title = f"{TITLE_PREFIX} {safe_comment(design.topology_label)} design_id={safe_comment(design.id, 40)}"
    if tag:
        title += f" tag={safe_comment(tag, 40).replace(' ', '_')}"
    includes = [f'.include "{OPAMP_LIB}"'] + ([f'.include "{opamp.lib}"'] if opamp.vendor else [])
    lines = [
        title,
        ctx.header(),
        f"{MODEL_PREFIX} {opamp.describe(ctx.opamp_gbw_hz)}",
        *includes,
        OPTION_LINE,
        f"VCC vcc 0 dc {fmt_value(supply)}",
        f"VREF vref 0 dc {fmt_value(supply / 2)}",
        *stimulus_lines(stim),
    ]
    faults: list[str] = []
    in_node = INPUT_NODE
    for stage in design.stages:
        template = get_template(stage.template)
        rails, extra = stage_rails(design, stage, ctx, opamp)
        faults.extend(extra)
        out_node = template.probe_node(stage.stage_id)
        lines.append(f"* --- stage {stage.stage_id} ({stage.template}) ---")
        lines.append(template.netlist(stage.stage_id, stage.components, in_node, out_node, rails))
        in_node = out_node
    if faults:
        lines.append("* --- faults ---")
        lines.extend(faults)
    # only the nodes anyone measures go to the raw file: 5x smaller output, parse time negligible
    saved = [INPUT_NODE, *design.probe_nodes, "vcc", "vref"]
    lines.append(".save " + " ".join(f"v({n})" for n in dict.fromkeys(saved)))
    lines.append(".end")
    deck = "\n".join(lines) + "\n"
    check_deck_safe(deck)
    design.netlist = deck
    return deck


def recompile(design: Design, *, tag: str | None = None, context: CompileContext | None = None) -> str:
    """Re-emit the deck of an already compiled design (after a fault mutation) using its recorded context, or
    ``context`` when given (Monte Carlo samples and predictions compile against the card as amended)."""
    ctx = context or CompileContext.from_netlist(design.netlist)
    return compile(design, ctx, stimulus_of(design.netlist), tag=tag)


def _same_rails(a: CompileContext, b: CompileContext) -> bool:
    return math.isclose(a.supply_v, b.supply_v, rel_tol=1e-9) and math.isclose(a.opamp_gbw_hz, b.opamp_gbw_hz, rel_tol=1e-9)


def with_context(design: Design, requirement: RequirementCard | CompileContext) -> Design:
    """``design`` itself when its deck was compiled against the same supply and op-amp speed as
    ``requirement``; otherwise a copy (same id: the same circuit judged against the amended card) recompiled
    against it. A ``part_limit`` / supply change on the card therefore reaches designs compiled before it
    (SPEC 13); fault overrides (``supply_v``, ``{stage}.gbw``) still win inside :func:`compile`."""
    ctx = requirement if isinstance(requirement, CompileContext) else CompileContext.from_requirement(requirement)
    if _same_rails(CompileContext.from_netlist(deck_of(design)), ctx):
        return design
    copy = design.model_copy(deep=True)
    recompile(copy, context=ctx)
    return copy


def deck_of(design: Design | str) -> str:
    """The deck text, refusing a design that was never compiled (review addendum c)."""
    deck = design if isinstance(design, str) else design.netlist
    if not deck or not deck.strip():
        raise SimError("design has an empty netlist; compile it before simulating")
    return deck


# --- design builder ----------------------------------------------------------------------------------------


def context_params(template: str, requirement: RequirementCard) -> dict[str, float]:
    """Params a template takes from the card rather than from the agent: the TIA sizes its stability
    capacitor for the card's op-amp speed (``gbw_hz``)."""
    if template == "tia":
        return {"gbw_hz": float(requirement.opamp_gbw_hz)}
    return {}


def solve_stage(template: str, params: dict[str, float], requirement: RequirementCard) -> list[ComponentValue]:
    """``get_template(template).solve`` with the card's context params filled in (an explicit param wins)."""
    full = {**context_params(template, requirement), **params}
    return get_template(template).solve(full, requirement.available_values)


def derive_label(stages: Sequence[StageInstance]) -> str:
    """A CLAUDE.md-style label (``2xMFB-Q3``, ``2xMFB-stagger``, ``1xMFB-Q8+gain``) from the stages."""
    bpfs = [s for s in stages if s.template == "mfb_bpf"]
    if not bpfs:
        return "+".join(s.template for s in stages)
    qs = [s.params.get("Q", 0.0) for s in bpfs]
    f0s = [s.params.get("f0", 0.0) for s in bpfs]
    stagger = len(bpfs) > 1 and max(f0s) - min(f0s) > 1e-6 * max(f0s)
    same_q = max(qs) - min(qs) <= 1e-9 * max(max(qs), 1.0)
    # a Q in the label only when every filter has it (a Q 5/3/3 chain is not "3xMFB-Q5")
    label = f"{len(bpfs)}xMFB-" + ("stagger" if stagger else f"Q{qs[0]:g}" if same_q else "mixedQ")
    if len(bpfs) == 1 and any(s.template == "gain" for s in stages):
        label += "+gain"
    return label


def design_from_specs(
    stage_specs: Sequence[StageSpec | dict],
    requirement: RequirementCard,
    topology_label: str | None = None,
    parent_id: str | None = None,
) -> Design:
    """Solve every template, assign refs, fill ``actual`` params, compile, and return the ``Design``.

    Stage ids must follow the CLAUDE.md contract (:func:`check_stage_contract`); component overrides must
    be positive finite numbers. Every problem is a plain ``ValueError`` (``KeyError`` for an unknown template).
    """
    specs = [s if isinstance(s, StageSpec) else StageSpec.model_validate(s) for s in stage_specs]
    for spec in specs:
        get_template(spec.template)  # unknown template -> KeyError before the order check names it
    check_stage_contract(specs)
    stages: list[StageInstance] = []
    for spec in specs:
        template = get_template(spec.template)
        comps = rebind(solve_stage(spec.template, spec.params, requirement), spec.stage_id)
        if spec.components:
            roles = {c.role for c in comps}
            unknown = sorted(set(spec.components) - roles)
            if unknown:
                raise ValueError(f"stage {spec.stage_id}: no component role {unknown} in template {spec.template}")
            for role, value in spec.components.items():
                if not (math.isfinite(float(value)) and float(value) > 0):
                    raise ValueError(f"stage {spec.stage_id}: {role} must be a positive number, not {value!r}")
            comps = [
                c.model_copy(update={"value": float(spec.components[c.role])}) if c.role in spec.components else c
                for c in comps
            ]
        stages.append(
            StageInstance(
                stage_id=spec.stage_id,
                template=spec.template,
                params={k: float(v) for k, v in spec.params.items()},
                actual=template.actual_params(comps),
                components=comps,
            )
        )
    design = Design(
        stages=stages,
        topology_label=topology_label or derive_label(stages),
        probe_nodes=[get_template(s.template).probe_node(s.stage_id) for s in stages],
        parent_id=parent_id,
    )
    compile(design, requirement)
    return design


def not_in_kit(design: Design, available: AvailableParts, rel_tol: float = 1e-6) -> list[str]:
    """Refs of resistors / capacitors whose value is not in the kit (the Kit agent's hard constraint). The
    TIA compensation capacitor is exempt (:data:`KIT_EXEMPT`, :func:`kit_exempt`)."""
    out: list[str] = []
    for stage in design.stages:
        for c in stage.components:
            if (stage.template, c.role) in KIT_EXEMPT:
                continue
            pool = available.resistors if c.kind == "R" else available.capacitors if c.kind == "C" else None
            if pool is None:
                continue
            if not any(math.isclose(c.value, v, rel_tol=rel_tol) for v in pool):
                out.append(c.ref)
    return out


def kit_exempt(design: Design) -> list[str]:
    """Refs of the parts :func:`not_in_kit` never checks (the TIA's compensation capacitor): a stability part
    sized by the photodiode capacitance, built from a standard ceramic when the kit has none close."""
    return [c.ref for s in design.stages for c in s.components if (s.template, c.role) in KIT_EXEMPT]


def pin_hints(design: Design) -> dict[str, str]:
    """``probe node -> where to put the probe`` (SPEC 17.4), op-amps numbered in signal order, 4 per MCP6004."""
    hints: dict[str, str] = {}
    opamp_index = 0
    for stage in design.stages:
        template = get_template(stage.template)
        idx = opamp_index if template.has_opamp else None
        hints[template.probe_node(stage.stage_id)] = template.pin_hint(stage.stage_id, idx)
        if template.has_opamp:
            opamp_index += 1
    return hints
