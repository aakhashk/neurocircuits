"""Fakes for the protocol tests (CLAUDE.md: fakes, not mocks). No ngspice, no LLM.

The toy circuit model is the one piece of "physics" here: :func:`toy_predictions` derives every node's
``vpp`` / ``dc`` from the design's component values relative to :data:`NOMINAL`, so a :func:`fake_inject`
mutation changes the predictions, a fix that restores the value restores them, and a :class:`FakeBench`
built on the same model behaves like a board with that fault. Nothing in here is physically accurate; it
only needs to be consistent.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Sequence
from typing import Any

import numpy as np
from app.domain import (
    ComponentValue,
    Design,
    EvaluateAllOut,
    EvaluateOut,
    Event,
    FaultMutation,
    FaultNotApplicable,
    FixOut,
    FixSpec,
    HumanDecision,
    HypothesisSpec,
    HypothesizeOut,
    McSummary,
    Measurement,
    Prediction,
    ProbeRequest,
    ProbeResult,
    ProbeUnreachable,
    ProposeOut,
    ReactOut,
    SimError,
    StageInstance,
    StageSpec,
    StepFailed,
    Stimulus,
    UpdateOut,
    make_probe_key,
    make_ref,
    new_id,
    utc_now,
    validate_payload,
)
from app.domain.requirement import RequirementCard
from app.domain.steps import BidContext, FixContext, HypothesizeContext, ProposeContext, UpdateContext
from app.protocol.interfaces import MeasurementStore
from app.scenarios.loader import load_requirement

# --- toy circuit model ---------------------------------------------------------------------------------

#: template -> role -> (kind, nominal value)
NOMINAL: dict[str, dict[str, tuple[str, float]]] = {
    "tia": {"Rf": ("R", 100e3), "Cf": ("C", 1e-9)},
    "mfb_bpf": {"R1": ("R", 8200.0), "R2": ("R", 1500.0), "R3": ("R", 47000.0), "C1": ("C", 1e-8), "C2": ("C", 1e-8)},
    "gain": {"Rf": ("R", 39000.0), "Rg": ("R", 10000.0)},
    "peak_det": {"D1": ("D", 0.0), "R1": ("R", 100e3), "C1": ("C", 1e-7)},
}
BASE_VPP: dict[str, float] = {
    "tia_out": 0.2,
    "bpf1_out": 0.5,
    "bpf2_out": 1.0,
    "bpf3_out": 1.4,
    "gain_out": 2.0,
    "det_out": 0.1,
}
#: the reference card's numbers (docs/tuning.md may move them; the fakes follow the card)
_CARD = load_requirement("beacon_2khz")
F0 = _CARD.target_f0_hz
AMP_MIN = _CARD.input_signal.amp_min_a
AMP_MAX = _CARD.input_signal.amp_max_a
SUPPLY = _CARD.supply_v
VREF = SUPPLY / 2
#: the SPEC 8.2 menu as stage specs
TOPOLOGIES: dict[str, list[tuple[str, str, dict[str, float]]]] = {
    "3xMFB-Q5": [
        ("tia", "tia", {"rf": 100e3}),
        ("bpf1", "mfb_bpf", {"f0": F0, "Q": 5.0, "gain": 2.0}),
        ("bpf2", "mfb_bpf", {"f0": F0, "Q": 5.0, "gain": 2.0}),
        ("bpf3", "mfb_bpf", {"f0": F0, "Q": 5.0, "gain": 2.0}),
        ("gain", "gain", {"gain": 4.0}),
        ("det", "peak_det", {"tau_s": 0.01}),
    ],
    "2xMFB-Q3": [
        ("tia", "tia", {"rf": 100e3}),
        ("bpf1", "mfb_bpf", {"f0": F0, "Q": 3.0, "gain": 3.0}),
        ("bpf2", "mfb_bpf", {"f0": F0, "Q": 3.0, "gain": 3.0}),
        ("gain", "gain", {"gain": 4.0}),
        ("det", "peak_det", {"tau_s": 0.01}),
    ],
    "2xMFB-stagger": [
        ("tia", "tia", {"rf": 100e3}),
        ("bpf1", "mfb_bpf", {"f0": F0 * 0.97, "Q": 4.0, "gain": 2.0}),
        ("bpf2", "mfb_bpf", {"f0": F0 * 1.03, "Q": 4.0, "gain": 2.0}),
        ("gain", "gain", {"gain": 4.0}),
        ("det", "peak_det", {"tau_s": 0.01}),
    ],
    "1xMFB-Q8+gain": [
        ("tia", "tia", {"rf": 100e3}),
        ("bpf1", "mfb_bpf", {"f0": F0, "Q": 8.0, "gain": 1.0}),
        ("gain", "gain", {"gain": 20.0}),
        ("det", "peak_det", {"tau_s": 0.01}),
    ],
}
BASE_RATES: dict[str, float] = {
    "value_wrong": 0.30,
    "open": 0.15,
    "short": 0.08,
    "swapped": 0.07,
    "missing_vref": 0.08,
    "supply_sag": 0.05,
    "wrong_cap_decade": 0.10,
    "opamp_slow": 0.05,
    "reversed_diode": 0.05,
    "no_fault": 0.07,
}


def stage_specs(topology: str) -> list[StageSpec]:
    return [StageSpec(stage_id=sid, template=tpl, params=dict(params)) for sid, tpl, params in TOPOLOGIES[topology]]


def stage_specs_of(design: Design) -> list[StageSpec]:
    """Round-trip a built design into the specs that rebuild it (component values as overrides)."""
    return [
        StageSpec(
            stage_id=s.stage_id,
            template=s.template,
            params=dict(s.params),
            components={c.role: c.value for c in s.components},
        )
        for s in design.stages
    ]


def n_bpf(design: Design) -> int:
    return sum(1 for s in design.stages if s.template == "mfb_bpf")


def max_q(design: Design) -> float:
    return max((s.params.get("Q", 0.0) for s in design.stages if s.template == "mfb_bpf"), default=0.0)


def is_stagger(design: Design) -> bool:
    f0s = {round(s.params.get("f0", 0.0)) for s in design.stages if s.template == "mfb_bpf"}
    return len(f0s) > 1


def _label(stages: Sequence[StageSpec]) -> str:
    bpf = [s for s in stages if s.template == "mfb_bpf"]
    if len(bpf) >= 3:
        return "3xMFB-Q5"
    if len(bpf) == 2:
        return "2xMFB-stagger" if len({round(s.params.get("f0", 0.0)) for s in bpf}) > 1 else "2xMFB-Q3"
    return "1xMFB-Q8+gain"


#: every requirement card ``fake_build_design`` was called with (tests clear it before use)
BUILT_WITH: list[RequirementCard] = []


async def fake_build_design(stages: list[StageSpec], requirement: RequirementCard | None = None) -> Design:
    """The injected compiler: nominal kit values per template, spec ``components`` as overrides. Every card it
    is given is appended to :data:`BUILT_WITH` so tests can check builds see the amended requirement."""
    if requirement is not None:
        BUILT_WITH.append(requirement)
    built: list[StageInstance] = []
    for spec in stages:
        roles = NOMINAL.get(spec.template)
        if roles is None:
            raise ValueError(f"unknown template {spec.template!r}")
        overrides = spec.components or {}
        comps = [
            ComponentValue(
                ref=make_ref(kind, spec.stage_id, role),
                kind=kind,
                value=overrides.get(role, value),
                ideal_value=value,
                stage=spec.stage_id,
                role=role,
                model="D1N4148" if kind == "D" else None,
            )
            for role, (kind, value) in roles.items()
        ]
        built.append(StageInstance(stage_id=spec.stage_id, template=spec.template, params=dict(spec.params), components=comps))
    return Design(stages=built, topology_label=_label(stages), netlist="* fake deck\n.end\n")


async def build_topology(topology: str) -> Design:
    return await fake_build_design(stage_specs(topology))


async def make_seeds(topologies: Iterable[str] = TOPOLOGIES) -> list[Design]:
    return [await build_topology(t) for t in topologies]


def fake_inject(design: Design, mutation: FaultMutation, label: str = "fault") -> Design:
    """The injected ``Injector``: a new design with the mutation applied to component values / overrides."""
    out = design.model_copy(deep=True, update={"id": new_id(), "created_at": utc_now(), "parent_id": design.id})
    out.netlist = f"{design.netlist}* {label}: {mutation.op} {mutation.target}\n"
    target = mutation.target
    if target == "none" or mutation.is_no_op:
        return out
    if mutation.op == "set_param":
        stage_id = target.split(".", 1)[0]
        if target != "supply" and out.stage(stage_id) is None:
            raise FaultNotApplicable(f"no stage {stage_id!r} in the design")
        key = {"vcc": "supply_v", "vref": f"{stage_id}.vref", "gbw": f"{stage_id}.gbw", "polarity": f"{stage_id}.polarity"}[
            mutation.param or "vcc"
        ]
        out.overrides[key] = float(mutation.param_value or 0.0)
        return out
    stage_id, _, role = target.partition(".")
    comp = out.component(stage_id, role)
    if comp is None:
        raise FaultNotApplicable(f"no component {target!r} in the design")
    if mutation.op == "scale":
        comp.value = comp.value * float(mutation.factor or 1.0)
    elif mutation.op == "set":
        comp.value = float(mutation.value or 0.0)
    else:  # swap_with
        other_stage, _, other_role = (mutation.swap_with or "").partition(".")
        other = out.component(other_stage, other_role)
        if other is None:
            raise FaultNotApplicable(f"no component {mutation.swap_with!r} in the design")
        comp.value, other.value = other.value, comp.value
    return out


def _component_factor(comp: ComponentValue) -> float:
    nominal = comp.ideal_value
    if not nominal or comp.kind == "D":
        return 1.0
    if comp.value <= 0.0:
        return 0.05
    return 1.0 / (1.0 + abs(math.log10(comp.value / nominal)))


def _stage_factor(design: Design, stage: StageInstance) -> float:
    factor = 1.0
    for comp in stage.components:
        factor *= _component_factor(comp)
    if f"{stage.stage_id}.gbw" in design.overrides:
        factor *= 0.6
    if f"{stage.stage_id}.vref" in design.overrides:
        factor *= 0.3
    if f"{stage.stage_id}.polarity" in design.overrides:
        factor *= 0.5
    return factor


def toy_predictions(design: Design, stimulus: Stimulus | None) -> dict[str, Prediction]:
    """``vpp``/``dc`` per node from component values: a part N decades off its nominal scales every node
    downstream of its stage by ``1 / (1 + N)``; off-f0 stimuli are attenuated per band-pass stage."""
    amp_scale = 0.0 if stimulus is None else stimulus.amp_a / AMP_MAX
    off_f0 = stimulus is not None and abs(stimulus.f_hz - F0) > 1.0
    health = design.overrides.get("supply_v", SUPPLY) / SUPPLY
    out: dict[str, Prediction] = {}
    attenuation = 1.0
    previous_vpp = 0.0
    for stage in design.stages:
        health *= _stage_factor(design, stage)
        if off_f0 and stage.template == "mfb_bpf":
            attenuation *= 0.3
        node = stage.out_node
        vpp = BASE_VPP.get(node, 1.0) * amp_scale * health * attenuation
        dc = VREF
        if f"{stage.stage_id}.vref" in design.overrides:
            dc = 0.05
        if stage.template == "peak_det":
            vpp = 0.05 * previous_vpp
            dc = VREF + 0.4 * previous_vpp
        out[node] = Prediction(vpp_mean=vpp, vpp_sigma=0.03 * vpp + 0.002, dc_mean=dc, dc_sigma=0.01)
        previous_vpp = vpp
    return out


class ToyPredictor:
    """The injected ``BatchPredictor``: ``toy_predictions`` of the (fault-injected) design, raw spread (the
    protocol adds the bench noise, as with the real predictor). Mutations whose target is in ``fail_targets``
    raise ``SimError`` so tests can exercise the "uninformative" path; designs whose id is in
    ``fail_designs`` raise too."""

    def __init__(self, fail_targets: Iterable[str] = (), fail_designs: Iterable[str] = ()) -> None:
        self.calls: list[tuple[str, str | None, str]] = []
        self.fail_targets = set(fail_targets)
        self.fail_designs = set(fail_designs)

    async def __call__(
        self, design: Design, mutation: FaultMutation | None, stimulus: Stimulus | None
    ) -> dict[str, Prediction]:
        self.calls.append((design.id, mutation.target if mutation else None, make_probe_key("x", stimulus, AMP_MIN, AMP_MAX)))
        if design.id in self.fail_designs:
            raise SimError(f"ngspice: no convergence for design {design.id}")
        board = design
        if mutation is not None and not mutation.is_no_op:
            if mutation.target in self.fail_targets:
                raise SimError(f"ngspice: timestep too small near {mutation.target}")
            board = fake_inject(design, mutation, "hypothesis")
        return toy_predictions(board, stimulus)


#: every requirement card ``fake_monte_carlo`` was called with
MC_WITH: list[RequirementCard] = []


async def fake_monte_carlo(design: Design, requirement: RequirementCard, n: int) -> McSummary:
    """Yield by topology (Robustness's ground truth in the phase-1 tests)."""
    MC_WITH.append(requirement)
    yields = {"3xMFB-Q5": 0.55, "2xMFB-Q3": 0.90, "2xMFB-stagger": 0.95, "1xMFB-Q8+gain": 0.70}
    return McSummary(yield_=yields.get(design.topology_label, 0.8), n=n, seed=1, fails_by_stage={"bpf1": 1})


# --- bench ------------------------------------------------------------------------------------------------


class FakeBench:
    """A board = ``board`` design (fault already injected). ``measure`` reads the toy model plus noise;
    ``apply_fix`` updates the board the way a soldering iron would."""

    def __init__(
        self,
        board: Design,
        noise: float = 0.02,
        seed: int = 0,
        unreachable: Iterable[str] = (),
        unreachable_nodes: Iterable[str] = (),
    ) -> None:
        self.board = board
        self.noise = noise
        self.rng = np.random.default_rng(seed)
        self.unreachable = set(unreachable)
        self.unreachable_nodes = set(unreachable_nodes)
        self.requests: list[ProbeRequest] = []
        self.fixes: list[FixSpec] = []

    def _key(self, request: ProbeRequest) -> str:
        return make_probe_key(request.option.node, request.option.stimulus, AMP_MIN, AMP_MAX)

    async def measure(self, request: ProbeRequest) -> ProbeResult:
        key = self._key(request)
        if key in self.unreachable:
            raise ProbeUnreachable(key, f"{request.option.node} has no exposed pin on this board")
        if request.option.node in self.unreachable_nodes:
            raise ProbeUnreachable(request.option.node, f"{request.option.node} is under the heat sink")
        self.requests.append(request)
        pred = toy_predictions(self.board, request.option.stimulus)[request.option.node]
        vpp = pred.vpp_mean * (1.0 + self.noise * float(self.rng.normal()))
        dc = pred.dc_mean + 0.003 * float(self.rng.normal())
        freq = request.option.stimulus.f_hz if request.option.stimulus else None
        return ProbeResult(request_id=request.id, vpp=max(0.0, vpp), dc=dc, freq_hz=freq, source="replay", confirmed_by_user=True)

    async def acceptance(self, design: Design) -> list[Measurement]:
        strong = Stimulus(f_hz=F0, amp_a=AMP_MAX)
        preds = toy_predictions(self.board, strong)
        return [
            Measurement(name="vpp", node=node, stimulus=strong, value=preds[node].vpp_mean, unit="V", source="bench")
            for node in design.probe_nodes
            if node in preds
        ]

    async def apply_fix(self, fix: FixSpec, fixed_design: Design) -> None:
        self.fixes.append(fix)
        if fix.kind == "component_change" and fix.new_value is not None:
            for stage in self.board.stages:
                for comp in stage.components:
                    if comp.ref == fix.component_ref:
                        self.board = fake_inject(
                            self.board,
                            FaultMutation(op="set", value=fix.new_value, target=f"{comp.stage}.{comp.role}"),
                            "fix",
                        )
                        return
        elif fix.kind == "rewire":
            self.board = fixed_design


class TableBench:
    """Returns fixed readings per probe key (``default`` otherwise): for tests that need a reading that is
    exactly between two hypotheses."""

    def __init__(self, default: tuple[float | None, float | None], table: dict[str, tuple[float | None, float | None]] | None = None) -> None:
        self.default = default
        self.table = dict(table or {})
        self.requests: list[ProbeRequest] = []

    async def measure(self, request: ProbeRequest) -> ProbeResult:
        self.requests.append(request)
        key = make_probe_key(request.option.node, request.option.stimulus, AMP_MIN, AMP_MAX)
        vpp, dc = self.table.get(key, self.default)
        return ProbeResult(request_id=request.id, vpp=vpp, dc=dc, source="replay", confirmed_by_user=True)

    async def acceptance(self, design: Design) -> list[Measurement]:
        return []


# --- council members ----------------------------------------------------------------------------------------

ScoreFn = Callable[[Design], float]
VetoFn = Callable[[Design], str | None]


class FakeMember:
    """A deterministic council member. ``score_fn`` / ``veto_fn`` are its objective and hard constraint;
    ``hypotheses`` its phase-2 candidates; ``fail`` names steps that raise ``StepFailed``."""

    def __init__(
        self,
        role: str,
        *,
        score_fn: ScoreFn = lambda d: 0.5,
        veto_fn: VetoFn = lambda d: None,
        hypotheses: Sequence[HypothesisSpec] = (),
        propose_fn: Callable[[ProposeContext], list[StageSpec]] | None = None,
        bid_fn: Callable[[BidContext], str] | None = None,
        update_fn: Callable[[UpdateContext], UpdateOut] | None = None,
        fix_fn: Callable[[FixContext], FixSpec] | None = None,
        hypothesize_fn: Callable[[HypothesizeContext], list[HypothesisSpec]] | None = None,
        fail: Iterable[str] = (),
        evidence: str = "ok",
        risk_kind: str | None = None,
        raise_: Exception | None = None,
    ) -> None:
        self.role = role
        self.score_fn = score_fn
        self.veto_fn = veto_fn
        self.hypotheses = list(hypotheses)
        self.propose_fn = propose_fn
        self.bid_fn = bid_fn
        self.update_fn = update_fn
        self.fix_fn = fix_fn
        self.hypothesize_fn = hypothesize_fn
        self.fail = set(fail)
        self.evidence = evidence
        self.risk_kind = risk_kind
        self.raise_ = raise_
        self.store = MeasurementStore()
        self.calls: list[str] = []
        self.contexts: dict[str, list[Any]] = {}

    def _enter(self, step: str, ctx: Any) -> None:
        self.calls.append(step)
        self.contexts.setdefault(step, []).append(ctx)
        if step in self.fail:
            if self.raise_ is not None:
                raise self.raise_
            raise StepFailed(f"{self.role} could not produce a valid {step} output")

    def favourite(self, designs: Sequence[Design]) -> Design:
        return max(designs, key=self.score_fn)

    async def propose(self, ctx: ProposeContext) -> ProposeOut:
        self._enter("propose", ctx)
        if self.propose_fn is not None:
            stages = self.propose_fn(ctx)
        elif ctx.round == 1 and ctx.seeded_designs:
            stages = stage_specs_of(self.favourite(ctx.seeded_designs))
        elif ctx.prior_proposals:
            stages = stage_specs_of(self.favourite([p.design for p in ctx.prior_proposals]))
        else:
            stages = stage_specs("2xMFB-Q3")
        return ProposeOut(stages=stages, rationale=f"{self.role} prefers this chain.", responding_to=[])

    async def evaluate(self, ctx: Any) -> EvaluateAllOut:
        self._enter("evaluate", ctx)
        verdicts: list[EvaluateOut] = []
        for proposal in ctx.proposals:
            design = proposal.design
            score = min(1.0, max(0.0, self.score_fn(design)))
            reason = self.veto_fn(design)
            m = Measurement(
                name="vpp",
                node="gain_out",
                stimulus=Stimulus(f_hz=F0, amp_a=AMP_MAX),
                value=round(score * 2.0, 3),
                unit="V",
                source="sim",
                sim_id=f"sim-{self.role}-{proposal.id[-4:]}",
            )
            self.store.record(m)
            if self.evidence == "unknown":
                ids = ["not-a-measurement"]
            elif self.evidence == "mixed":
                ids = [m.id, "not-a-measurement"]
            else:
                ids = [m.id]
            verdicts.append(
                EvaluateOut(
                    proposal_id=proposal.id,
                    score=score,
                    hard_fail=reason is not None,
                    hard_fail_reason=reason,
                    evidence_measurement_ids=ids,
                    argument=f"{self.role}: {design.topology_label} scores {score:.2f} on my objective.",
                    risk_kind=self.risk_kind,
                )
            )
        return EvaluateAllOut(verdicts=verdicts)

    async def react(self, ctx: Any) -> ReactOut:
        self._enter("react", ctx)
        kind = ctx.new_information.get("kind", "news")
        return ReactOut(position_change="unchanged", statement=f"{self.role}: unchanged after {kind}.")

    async def hypothesize(self, ctx: HypothesizeContext) -> HypothesizeOut:
        self._enter("hypothesize", ctx)
        specs = self.hypothesize_fn(ctx) if self.hypothesize_fn is not None else self.hypotheses
        if not specs:
            raise StepFailed(f"{self.role} has no hypothesis to offer")
        return HypothesizeOut(hypotheses=list(specs)[:3])

    async def bid(self, ctx: BidContext) -> Any:
        self._enter("bid", ctx)
        from app.domain.steps import BidOut

        key = self.bid_fn(ctx) if self.bid_fn is not None else ctx.eig_table[0].probe_key
        return BidOut(preferred_probe=key, why=f"{self.role} wants {key}.")

    async def update(self, ctx: UpdateContext) -> UpdateOut:
        self._enter("update", ctx)
        if self.update_fn is not None:
            return self.update_fn(ctx)
        return UpdateOut(statement=f"{self.role}: noted the reading at {ctx.probe_request.option.node}.")

    async def propose_fix(self, ctx: FixContext) -> FixOut:
        self._enter("propose_fix", ctx)
        if self.fix_fn is not None:
            fix = self.fix_fn(ctx)
        else:
            fix = FixSpec(kind="rewire", instruction=f"Re-seat the wiring around {ctx.leading_hypothesis.location}.")
        return FixOut(fix=fix, rationale=f"{self.role}: this addresses {ctx.leading_hypothesis.location}.")


def hyp(kind: str, location: str, mutation: dict[str, Any], statement: str = "") -> HypothesisSpec:
    return HypothesisSpec(
        fault_kind=kind, location=location, mutation=mutation, statement=statement or f"{location} is wrong ({kind})"
    )


def selectivity_score(d: Design) -> float:
    return n_bpf(d) / 3.0 - (0.07 if is_stagger(d) else 0.0)


def robustness_score(d: Design) -> float:
    return {1: 0.7, 2: 0.9, 3: 0.6}.get(n_bpf(d), 0.5) + (0.05 if is_stagger(d) else 0.0)


def robustness_veto(d: Design) -> str | None:
    return "Monte Carlo yield 0.40 is below 0.5 with Q 8" if max_q(d) >= 8 else None


def headroom_score(d: Design) -> float:
    return {1: 0.75, 2: 0.8, 3: 0.5}.get(n_bpf(d), 0.5) - (0.02 if is_stagger(d) else 0.0)


def kit_score(d: Design) -> float:
    return 1.0 - 0.2 * n_bpf(d) - (0.1 if is_stagger(d) else 0.0)


def make_members(roles: Sequence[str] = ("selectivity", "robustness", "headroom", "kit"), **overrides: Any) -> list[FakeMember]:
    """The default council: four conflicting objectives (SPEC 10). ``overrides`` are per-role kwargs."""
    defaults: dict[str, dict[str, Any]] = {
        "selectivity": {"score_fn": selectivity_score, "risk_kind": "value_wrong"},
        "robustness": {"score_fn": robustness_score, "veto_fn": robustness_veto, "risk_kind": "wrong_cap_decade"},
        "headroom": {"score_fn": headroom_score},
        "kit": {"score_fn": kit_score},
        "assembly": {"score_fn": lambda d: 0.5},
    }
    members = []
    for role in roles:
        kwargs = dict(defaults.get(role, {}))
        kwargs.update(overrides.get(role, {}))
        members.append(FakeMember(role, **kwargs))
    return members


def make_stores(members: Sequence[FakeMember]) -> Callable[[str, int], MeasurementStore]:
    by_role = {m.role: m.store for m in members}
    return lambda role, round_: by_role[role]


# --- gate and sink --------------------------------------------------------------------------------------------

Decider = HumanDecision | Callable[[str, dict[str, Any]], HumanDecision]


class FakeGate:
    """Answers escalations from a queue of decisions (or callables); records every ask. When the queue is
    empty: ``pick_design`` -> first candidate, ``accept_fix`` -> accepted, anything else -> ``stop``."""

    def __init__(self, *decisions: Decider) -> None:
        self.queue = list(decisions)
        self.asks: list[tuple[str, dict[str, Any]]] = []

    async def ask(self, kind: str, payload: dict[str, Any]) -> HumanDecision:
        self.asks.append((kind, payload))
        if self.queue:
            item = self.queue.pop(0)
            return item(kind, payload) if callable(item) else item
        if kind == "pick_design":
            return HumanDecision(kind="pick_design", payload={"proposal_id": payload["pareto_ids"][0]}, note="fake")
        if kind == "accept_fix":
            return HumanDecision(kind="accept_fix", payload={"accepted": True}, note="fake")
        return HumanDecision(kind="stop", payload={"reason": kind}, note="fake")


class FakeSink:
    """List-backed EventSink that validates every payload against ``PAYLOAD_MODELS`` (strict, like the
    protocol's EventLog)."""

    def __init__(self, run_id: str = "test-run") -> None:
        self.run_id = run_id
        self.events: list[Event] = []

    def emit(self, kind: str, payload: dict[str, Any]) -> Event:
        event = Event(seq=len(self.events) + 1, ts=utc_now(), run_id=self.run_id, kind=kind, payload=payload)
        validate_payload(kind, event.payload)
        self.events.append(event)
        return event

    @property
    def kinds(self) -> list[str]:
        return [e.kind for e in self.events]

    def of(self, kind: str) -> list[dict[str, Any]]:
        return [e.payload for e in self.events if e.kind == kind]

    def first(self, kind: str) -> dict[str, Any]:
        return self.of(kind)[0]

    def count(self, kind: str) -> int:
        return len(self.of(kind))
