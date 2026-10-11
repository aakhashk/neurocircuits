"""Design, stimulus, measurement and fault models (SPEC 7.2, 7.3, 9.2, 9.3, 14)."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from app.domain.ids import new_id, utc_now

# --- stimulus (SPEC 9.2) -------------------------------------------------------------------------


class Stimulus(BaseModel):
    f_hz: float = Field(ge=0)
    amp_a: float = Field(ge=0, description="photodiode current amplitude, amperes")
    kind: Literal["sine", "dc"] = "sine"


# --- design (SPEC 7.2) ---------------------------------------------------------------------------

ComponentKind = Literal["R", "C", "D"]
#: templates that contain one op-amp each (CLAUDE.md: count op-amps per design; a quad MCP6004 holds 4)
OPAMP_TEMPLATES: frozenset[str] = frozenset({"tia", "mfb_bpf", "gain", "sk_bpf"})


def make_ref(kind: ComponentKind, stage_id: str, role: str) -> str:
    """Netlist element name, e.g. ``R_bpf2_R1`` (CLAUDE.md naming contract)."""
    return f"{kind}_{stage_id}_{role}"


class ComponentValue(BaseModel):
    ref: str = Field(description='netlist element name, e.g. "R_bpf2_R1"')
    kind: ComponentKind
    value: float = Field(ge=0, description="ohms / farads after rounding to the kit; 0 for parts without a value")
    ideal_value: float | None = Field(
        default=None, ge=0, description="value the design equations asked for, before rounding to the kit"
    )
    stage: str = Field(description='stage id, e.g. "bpf2"')
    role: str = Field(description='role within the template, e.g. "R1"')
    model: str | None = Field(default=None, description="SPICE model name for diodes")

    @property
    def rounding_error(self) -> float | None:
        """Relative rounding error ``|value - ideal| / ideal`` (Kit's objective), or None when unknown."""
        if self.ideal_value is None or self.ideal_value == 0:
            return None
        return abs(self.value - self.ideal_value) / self.ideal_value


class StageInstance(BaseModel):
    stage_id: str
    template: str
    params: dict[str, float] = Field(default_factory=dict, description="ideal params the stage was solved for")
    actual: dict[str, float] = Field(
        default_factory=dict, description="params recomputed from the rounded component values"
    )
    components: list[ComponentValue] = Field(default_factory=list, description="empty until solved (M1)")

    @property
    def out_node(self) -> str:
        return f"{self.stage_id}_out"


class Design(BaseModel):
    id: str = Field(default_factory=new_id)
    created_at: str = Field(default_factory=utc_now)
    stages: list[StageInstance] = Field(min_length=1, description="in signal order: tia, bpf1, ..., det")
    topology_label: str = Field(description="one of app.domain.roles.TOPOLOGY_LABELS or a variant of it")
    netlist: str = Field(default="", description='compiled .cir text; "" until compiled (see is_compiled)')
    probe_nodes: list[str] = Field(default_factory=list, description="stage output nodes in order")
    parent_id: str | None = None
    overrides: dict[str, float] = Field(
        default_factory=dict,
        description='netlist-level knobs set by fault injection (M1, docs/decisions.md): "supply_v", '
        '"{stage}.gbw", "{stage}.vref", "{stage}.polarity"; empty for a nominal design',
    )

    @model_validator(mode="after")
    def _fill_probe_nodes(self) -> Design:
        if not self.probe_nodes:
            self.probe_nodes = [s.out_node for s in self.stages]
        return self

    @property
    def is_compiled(self) -> bool:
        """True once the compiler (M1) has filled ``netlist``; the protocol asserts this before simulating."""
        return bool(self.netlist.strip())

    @property
    def opamp_count(self) -> int:
        return sum(1 for s in self.stages if s.template in OPAMP_TEMPLATES)

    def stage(self, stage_id: str) -> StageInstance | None:
        return next((s for s in self.stages if s.stage_id == stage_id), None)

    def component(self, stage_id: str, role: str) -> ComponentValue | None:
        stage = self.stage(stage_id)
        if stage is None:
            return None
        return next((c for c in stage.components if c.role == role), None)


# --- measurements (SPEC 7.3, 9.4) ----------------------------------------------------------------

MEASUREMENT_NAMES: tuple[str, ...] = (
    "gain_db",
    "rejection_db",
    "f0_actual",
    "q_actual",
    "vpp",
    "dc",
    "clip_fraction",
    "headroom_v",
    "det_v",
    "mc_yield",
    "settling_s",
)
MeasurementName = Literal[
    "gain_db",
    "rejection_db",
    "f0_actual",
    "q_actual",
    "vpp",
    "dc",
    "clip_fraction",
    "headroom_v",
    "det_v",
    "mc_yield",
    "settling_s",
]
MeasurementSource = Literal["sim", "bench", "mc"]


class Measurement(BaseModel):
    id: str = Field(default_factory=new_id)
    name: MeasurementName
    node: str | None = None
    stimulus: Stimulus | None = None
    value: float = Field(description="may be inf/NaN (e.g. q_actual with no -3 dB point); logged as strings")
    unit: str
    sigma: float | None = Field(default=None, ge=0, description="spread from Monte Carlo")
    source: MeasurementSource
    sim_id: str | None = Field(default=None, description="simulation cache key, for provenance")


class Prediction(BaseModel):
    """What a hypothesis predicts a probe will read (SPEC 7.5)."""

    vpp_mean: float
    vpp_sigma: float = Field(ge=0)
    dc_mean: float
    dc_sigma: float = Field(ge=0)


class Histogram(BaseModel):
    """Binned samples for the report's Monte Carlo plots: ``len(edges) == len(counts) + 1``."""

    edges: list[float] = Field(default_factory=list, description="bin edges, ascending")
    counts: list[int] = Field(default_factory=list, description="samples per bin")

    @model_validator(mode="after")
    def _shapes_agree(self) -> Histogram:
        if self.edges and len(self.edges) != len(self.counts) + 1:
            raise ValueError("a histogram needs len(edges) == len(counts) + 1")
        return self


class McSummary(BaseModel):
    """Monte Carlo result (SPEC 9.3). Serialized with the SPEC key ``yield``; the attribute is ``yield_``."""

    model_config = ConfigDict(validate_by_name=True, validate_by_alias=True, serialize_by_alias=True)

    yield_: float = Field(alias="yield", ge=0.0, le=1.0, description="fraction of samples passing the spec")
    n: int = Field(ge=1, description="number of samples")
    seed: int = 0
    fails_by_stage: dict[str, int] = Field(default_factory=dict, description="stage id -> failing samples")
    f0_actual_samples: dict[str, list[float]] = Field(
        default_factory=dict, description="stage id -> f0 of every sample (for histograms)"
    )
    histograms: dict[str, Histogram] = Field(
        default_factory=dict, description="SPEC 9.3 ``histograms``: stage id -> binned f0 samples; {} when not computed"
    )
    vpp_samples: dict[str, list[float]] = Field(
        default_factory=dict, description="M1: probe key (node@fHz/min|max) -> vpp of every sample"
    )
    dc_samples: dict[str, list[float]] = Field(
        default_factory=dict, description="M1: probe key (node@fHz/min|max) -> window-mean dc of every sample"
    )
    fail_reasons: dict[str, int] = Field(default_factory=dict, description="M1: plain-English reason -> failing samples")
    sim_failures: int = Field(default=0, ge=0, description="M1: samples dropped because ngspice failed")
    notes: dict[str, Any] = Field(default_factory=dict, description="free-form extras, e.g. the spec applied")


# --- faults (SPEC 14) ----------------------------------------------------------------------------

FAULT_KINDS: tuple[str, ...] = (
    "value_wrong",
    "open",
    "short",
    "swapped",
    "missing_vref",
    "supply_sag",
    "wrong_cap_decade",
    "opamp_slow",
    "reversed_diode",
    "no_fault",
)
FaultKind = Literal[
    "value_wrong",
    "open",
    "short",
    "swapped",
    "missing_vref",
    "supply_sag",
    "wrong_cap_decade",
    "opamp_slow",
    "reversed_diode",
    "no_fault",
]
MutationOp = Literal["scale", "set", "swap_with", "set_param"]
#: ``set_param`` parameters (``FaultMutation.param``) and what ``param_value`` means for each:
#: - ``vref``: the stage's mid-rail reference voltage in volts (``0.0`` = reference pin left at ground, ``missing_vref``;
#:   location ``"{stage}.vref"``)
#: - ``vcc``: the supply voltage in volts for the whole board (``supply_sag``; location ``"supply"``)
#: - ``gbw``: the op-amp gain-bandwidth product in hertz for one stage (``opamp_slow``; location ``"{stage}.opamp"``)
#: - ``polarity``: the detector diode orientation, ``+1`` as drawn or ``-1`` reversed (``reversed_diode``;
#:   location ``"det.D1"``)
MutationParam = Literal["vref", "vcc", "gbw", "polarity"]
MUTATION_PARAMS: tuple[str, ...] = MutationParam.__args__  # type: ignore[attr-defined]
NO_FAULT_LOCATION = "none"

_OP_FIELDS: dict[str, tuple[str, ...]] = {
    "scale": ("factor",),
    "set": ("value",),
    "swap_with": ("swap_with",),
    "set_param": ("param", "param_value"),
}
_ALL_OP_FIELDS: frozenset[str] = frozenset(f for fields in _OP_FIELDS.values() for f in fields)


class FaultMutation(BaseModel):
    """How to mutate a design's netlist to inject a fault; self-contained so that
    ``faults.inject(design, mutation)`` and ``Predictor(design, mutation, ...)`` need nothing else.

    ``target`` is the fault *location* string from CLAUDE.md (``"bpf2.R3"``, ``"supply"``, ``"none"`` ...).
    It defaults to ``""`` so that agent-facing JSON schemas (``HypothesisSpec``) do not list it as required:
    the enclosing model's ``location`` is copied in by :func:`fill_mutation_target`. A mutation validated on
    its own must still name a non-blank target. Exactly the fields its ``op`` needs must be set; fields of
    other ops must stay ``None``. ``set_param`` takes one of :data:`MUTATION_PARAMS` (see the notes there).
    Immutable (frozen) so that library entries can be shared safely.
    """

    model_config = ConfigDict(frozen=True)

    op: MutationOp
    target: str = Field(
        default="",
        description='"stage.role", "stage.vref", "stage.opamp", "supply" or "none"; filled from the enclosing '
        "model's location when omitted",
    )
    factor: float | None = Field(default=None, description="scale: multiply the component value")
    value: float | None = Field(default=None, description="set: replace the component value")
    swap_with: str | None = Field(default=None, description='swap_with: other location "stage.role"')
    param: MutationParam | None = Field(
        default=None, description="set_param: vref (volts), vcc (volts), gbw (hertz) or polarity (+1 / -1)"
    )
    param_value: float | None = Field(default=None, description="set_param: new parameter value")

    @model_validator(mode="after")
    def _fields_match_op(self) -> FaultMutation:
        required = _OP_FIELDS[self.op]
        missing = [name for name in required if getattr(self, name) is None]
        if missing:
            raise ValueError(f"mutation op {self.op!r} requires {', '.join(missing)}")
        extra = sorted(name for name in _ALL_OP_FIELDS - set(required) if getattr(self, name) is not None)
        if extra:
            raise ValueError(f"mutation op {self.op!r} does not take {', '.join(extra)}")
        if not self.target.strip():
            raise ValueError(
                "mutation target must be a location string (it is filled from `location` inside a hypothesis)"
            )
        if self.op == "swap_with" and self.swap_with == self.target:
            raise ValueError("swap_with must name a different location than target")
        return self

    @property
    def is_no_op(self) -> bool:
        """True for the ``no_fault`` library entries (scale by 1 at location ``none``)."""
        return self.target == NO_FAULT_LOCATION or (self.op == "scale" and self.factor == 1.0)


def fill_mutation_target(data: Any) -> Any:
    """``mode="before"`` helper for models that carry ``location`` next to ``mutation``.

    A mutation given as a dict without ``target`` (YAML library entries, LLM output) gets the model's
    ``location``; afterwards :func:`check_mutation_target` asserts the two agree.
    """
    if isinstance(data, dict):
        mutation = data.get("mutation")
        location = data.get("location")
        if isinstance(mutation, dict) and isinstance(location, str) and not mutation.get("target"):
            data = {**data, "mutation": {**mutation, "target": location}}
    return data


def check_mutation_target(location: str, mutation: FaultMutation) -> None:
    if mutation.target != location:
        raise ValueError(f"mutation.target {mutation.target!r} must equal location {location!r}")


class FaultSpec(BaseModel):
    """One library entry (SPEC 14). Immutable: the library is shared reference data."""

    model_config = ConfigDict(frozen=True)

    id: str
    kind: FaultKind
    location: str = Field(description='"stage.role", "stage.vref", "stage.opamp", "supply" or "none"')
    mutation: FaultMutation
    prevalence: float = Field(gt=0, le=1)
    description: str
    symptom_hint: str
    subtle: bool = False

    @model_validator(mode="before")
    @classmethod
    def _fill_target(cls, data: Any) -> Any:
        return fill_mutation_target(data)

    @model_validator(mode="after")
    def _target_matches_location(self) -> FaultSpec:
        check_mutation_target(self.location, self.mutation)
        return self
