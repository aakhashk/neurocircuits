"""Replay mode end to end without an LLM (SPEC 15; the SPEC 25 M2 demo): phase 1 with a scripted council,
the build sheet, the acceptance probes on a fault-injected board, and phase 2, all through the real protocol
and the real simulator.

The scripted council is a deterministic stand-in for the M3 agents. It follows the SPEC 10 table literally:
every number it states comes from a simulation it ran (``app.spice``), its score is the role's objective
formula and its veto the role's hard constraint, and its phase-2 hypotheses are the role's bias applied to the
first stage whose acceptance reading was out of band. It never sees the injected fault.

The replay bench reads the board (the decided design with the scenario's fault injected, one tolerance draw
of its parts) through the predictor and adds measurement noise; its readings count as confirmed (SPEC 18:
replay results are ``confirmed_by_user`` by construction).
"""

from __future__ import annotations

import asyncio
import logging
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from app.circuits.compiler import design_from_specs, not_in_kit, pin_hints
from app.circuits.seeds import seeded_designs
from app.domain.debug import FixSpec, ProbeRequest, ProbeResult, make_probe_key
from app.domain.design import Design, FaultMutation, FaultSpec, McSummary, Measurement
from app.domain.errors import CircuitCouncilError, FaultNotApplicable, ProbeUnreachable, StepFailed
from app.domain.negotiation import DesignDecision
from app.domain.requirement import RequirementCard
from app.domain.roles import PHASE1_ROLES, PHASE2_ROLES
from app.domain.steps import (
    BidContext,
    BidOut,
    EvaluateAllOut,
    EvaluateContext,
    EvaluateOut,
    FixContext,
    FixOut,
    HypothesisSpec,
    HypothesizeContext,
    HypothesizeOut,
    ProposeContext,
    ProposeOut,
    ReactContext,
    ReactOut,
    StageSpec,
    UpdateContext,
    UpdateOut,
)
from app.protocol.acceptance import (
    AcceptanceResult,
    acceptance_probes,
    checked_reading,
    issue_build_sheet,
    run_acceptance,
)
from app.protocol.common import design_key
from app.protocol.interfaces import BatchPredictor, EventSink, MeasurementStore, ReplayPolicyGate
from app.protocol.phase1 import run_phase1
from app.protocol.phase2 import DebugOutcome, run_phase2
from app.spice import measure
from app.spice.faults import inject
from app.spice.montecarlo import mc
from app.spice.predict import make_predictor
from app.spice.suite import find, standard_measurements
from app.spice.toolsurface import DesignRegistry

log = logging.getLogger(__name__)

#: replay defaults, small enough that ``make smoke`` stays inside SPEC 24.1's minute on a cold sim cache (about
#: 22 s on a 10-core laptop; 4 s warm). Live runs use CC_MC_SAMPLES and SPEC 12.3's 10-sample predictions.
DEFAULT_MC_SAMPLES = 12
DEFAULT_PREDICT_SAMPLES = 4
#: the replay bench's DC reading noise (volts); the vpp noise is the scenario's relative ``measurement_noise``
DC_NOISE_V = 0.005


def _card_key(requirement: RequirementCard) -> str:
    return requirement.model_dump_json(exclude={"id", "created_at"})


def _clamp(x: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return lo if not math.isfinite(x) else max(lo, min(hi, x))


def specs_of(design: Design, with_values: bool = True) -> list[StageSpec]:
    """The stage specs that rebuild ``design`` (resistor / capacitor values as overrides; the diode has none)."""
    return [
        StageSpec(
            stage_id=s.stage_id,
            template=s.template,
            params=dict(s.params),
            components={c.role: c.value for c in s.components if c.kind in ("R", "C")} if with_values else None,
        )
        for s in design.stages
    ]


# --- shared simulation book --------------------------------------------------------------------------------


@dataclass
class SimBook:
    """The scripted council's simulations, shared and cached by (circuit, card): every member reads the same
    numbers, as agents on the same tool surface would."""

    mc_samples: int = DEFAULT_MC_SAMPLES
    _suites: dict[tuple[str, str], list[Measurement]] = field(default_factory=dict)
    _mc: dict[tuple[str, str], McSummary] = field(default_factory=dict)
    _locks: dict[tuple[str, str, str], asyncio.Lock] = field(default_factory=dict)

    def _lock(self, kind: str, key: tuple[str, str]) -> asyncio.Lock:
        return self._locks.setdefault((kind, *key), asyncio.Lock())

    async def measurements(self, design: Design, requirement: RequirementCard) -> list[Measurement]:
        key = (design_key(design), _card_key(requirement))
        async with self._lock("suite", key):
            if key not in self._suites:
                self._suites[key] = await standard_measurements(design, requirement)
        return self._suites[key]

    async def monte_carlo(self, design: Design, requirement: RequirementCard) -> McSummary:
        key = (design_key(design), _card_key(requirement))
        async with self._lock("mc", key):
            if key not in self._mc:
                self._mc[key] = await mc(design, requirement, self.mc_samples)
        return self._mc[key]


# --- the scripted council ------------------------------------------------------------------------------------

#: SPEC 10 "phase-2 hypothesis bias", per template of the first stage that read out of band:
#: role -> [(fault kind, role in the stage | "opamp" | "vref" | "supply", mutation fields)]
BIASES: dict[str, dict[str, list[tuple[str, str, dict[str, Any]]]]] = {
    "mfb_bpf": {
        "selectivity": [("value_wrong", "R2", {"op": "scale", "factor": 0.1}), ("wrong_cap_decade", "C1", {"op": "scale", "factor": 10.0})],
        "robustness": [("value_wrong", "R3", {"op": "scale", "factor": 0.7})],
        "headroom": [("opamp_slow", "opamp", {"op": "set_param", "param": "gbw", "param_value": 1e5})],
        "kit": [("value_wrong", "R1", {"op": "scale", "factor": 10.0})],
        "assembly": [("open", "R3", {"op": "set", "value": 1e12}), ("missing_vref", "vref", {"op": "set_param", "param": "vref", "param_value": 0.0})],
    },
    "gain": {
        "selectivity": [("value_wrong", "Rg", {"op": "scale", "factor": 0.1})],
        "robustness": [("value_wrong", "Rf", {"op": "scale", "factor": 0.7})],
        "headroom": [("opamp_slow", "opamp", {"op": "set_param", "param": "gbw", "param_value": 1e5})],
        "kit": [("value_wrong", "Rf", {"op": "scale", "factor": 10.0})],
        "assembly": [("open", "Rg", {"op": "set", "value": 1e12})],
    },
    "tia": {
        "selectivity": [("wrong_cap_decade", "Cf", {"op": "scale", "factor": 10.0})],
        "robustness": [("value_wrong", "Rf", {"op": "scale", "factor": 0.7})],
        "headroom": [("opamp_slow", "opamp", {"op": "set_param", "param": "gbw", "param_value": 1e5})],
        "kit": [("value_wrong", "Rf", {"op": "scale", "factor": 10.0})],
        "assembly": [("open", "Rf", {"op": "set", "value": 1e12})],
    },
    "peak_det": {
        "selectivity": [("wrong_cap_decade", "C1", {"op": "scale", "factor": 10.0})],
        "robustness": [("value_wrong", "R1", {"op": "scale", "factor": 0.7})],
        "headroom": [],
        "kit": [("value_wrong", "R1", {"op": "scale", "factor": 10.0})],
        "assembly": [("reversed_diode", "D1", {"op": "set_param", "param": "polarity", "param_value": -1.0})],
    },
}
SUPPLY_SAG = ("supply_sag", "supply", {"op": "set_param", "param": "vcc", "param_value": 2.5})


class ScriptedMember:
    """One deterministic council member (``app.protocol.interfaces.CouncilMember``)."""

    def __init__(self, role: str, book: SimBook) -> None:
        self.role = role
        self.book = book
        self.store = MeasurementStore()
        self._first_card: str | None = None

    # -- objectives and hard constraints (SPEC 10 table) -------------------------------------------------

    async def judge(self, design: Design, requirement: RequirementCard) -> tuple[float, str | None, list[Measurement], str]:
        """``(score, veto reason or None, evidence, one-line argument)`` from this role's simulations."""
        ms = await self.book.measurements(design, requirement)
        f0 = requirement.target_f0_hz
        sig = requirement.input_signal
        out_node = next((s.out_node for s in reversed(design.stages) if s.template != "peak_det"), design.probe_nodes[-1])
        label = design.topology_label
        if self.role == "selectivity":
            rej = [find(ms, "rejection_db", out_node, f_hz=f) for f in requirement.reject_f_hz]
            got = [m for m in rej if m is not None and math.isfinite(m.value)]
            if not got:
                raise StepFailed(f"selectivity: no rejection measurement for {label}")
            score = sum(_clamp((m.value - requirement.min_rejection_db) / 20.0) for m in got) / len(got)
            worst = min(got, key=lambda m: m.value)
            veto = None
            if worst.value < requirement.min_rejection_db:
                veto = f"rejection {worst.value:.1f} dB at {worst.stimulus.f_hz:g} Hz is below {requirement.min_rejection_db:g} dB"  # type: ignore[union-attr]
            text = f"{label}: {worst.value:.1f} dB rejection at {worst.stimulus.f_hz:g} Hz (needs {requirement.min_rejection_db:g} dB)."  # type: ignore[union-attr]
            return score, veto, got, text
        if self.role == "robustness":
            summary = await self.book.monte_carlo(design, requirement)
            m = measure.mc_yield(summary, sim_id=f"mc:{design_key(design)[:16]}:{summary.seed}:{summary.n}")
            veto = f"Monte Carlo yield {summary.yield_:.0%} is below 50 %" if summary.yield_ < 0.5 else None
            return summary.yield_, veto, [m], f"{label}: {summary.yield_:.0%} of {summary.n} boards pass with 5 % / 10 % parts."
        if self.role == "headroom":
            nodes = [s.out_node for s in design.stages if s.template != "peak_det"]
            heads = [find(ms, "headroom_v", n, f_hz=f0, amp_a=sig.amp_max_a) for n in nodes]
            clips = [find(ms, "clip_fraction", n, f_hz=f0, amp_a=sig.amp_max_a) for n in nodes]
            det = find(ms, "det_v", "det_out", f_hz=f0, amp_a=sig.amp_min_a)
            heads_ok = [m for m in heads if m is not None and math.isfinite(m.value)]
            clips_ok = [m for m in clips if m is not None and math.isfinite(m.value)]
            if not heads_ok or det is None:
                raise StepFailed(f"headroom: missing transient measurements for {label}")
            low = min(heads_ok, key=lambda m: m.value)
            clip = max((m.value for m in clips_ok), default=0.0)
            score = _clamp(low.value / (requirement.supply_v / 2.0)) * (1.0 - _clamp(clip))
            veto = None
            if clip > 0.02:
                veto = f"clips {clip:.0%} of the time at the strongest input"
            elif det.value < requirement.detect_threshold_v:
                veto = f"detector output {det.value:.2f} V is below {requirement.detect_threshold_v:g} V at the weakest input"
            text = f"{label}: {low.value:.2f} V from the rail at {low.node}, detector {det.value:.2f} V at the weakest input."
            return score, veto, [low, *clips_ok[:1], det], text
        # kit (and assembly, which has no phase-1 objective: it scores like kit)
        comps = [c for s in design.stages for c in s.components if c.kind in ("R", "C") and c.ideal_value]
        err = sum(abs(c.value - c.ideal_value) / c.ideal_value for c in comps) / len(comps) if comps else 0.0  # type: ignore[operator]
        missing = not_in_kit(design, requirement.available_values)
        values = {round(c.value, 15) for s in design.stages for c in s.components if c.ref in missing}
        score = _clamp(1.0 - err - 0.1 * len(values))
        veto = f"{len(missing)} part value(s) are not in the kit ({', '.join(missing[:3])})" if missing else None
        gain = find(ms, "gain_db", out_node, f_hz=f0)
        if gain is None:
            raise StepFailed(f"kit: no gain measurement for {label}")
        text = f"{label}: kit values are {err:.1%} off ideal on average, {gain.value:.1f} dB at {f0:g} Hz with them."
        return score, veto, [gain], text

    # -- phase 1 ---------------------------------------------------------------------------------------------

    async def propose(self, ctx: ProposeContext) -> ProposeOut:
        card = _card_key(ctx.requirement)
        self._first_card = self._first_card or card
        pool = list(ctx.seeded_designs) if ctx.round == 1 and ctx.seeded_designs else [p.design for p in ctx.prior_proposals]
        if not pool:
            raise StepFailed(f"{self.role} has nothing to propose")
        judged = await asyncio.gather(*(self.judge(d, ctx.requirement) for d in pool))
        ranked = sorted(zip(pool, judged, strict=True), key=lambda dj: (dj[1][1] is not None, -dj[1][0]))
        best, (_, veto, _, text) = ranked[0]
        same_card = card == self._first_card
        return ProposeOut(
            # the design it simulated is the proposal (ProposeOut.design_id) unless the card changed since it was
            # built: then the stages are re-solved under the amended card
            stages=specs_of(best, with_values=same_card),
            rationale=f"{self.role}: {text}" + (f" (still fails: {veto})" if veto else ""),
            design_id=best.id if same_card else None,
        )

    async def evaluate(self, ctx: EvaluateContext) -> EvaluateAllOut:
        verdicts: list[EvaluateOut] = []
        judged = await asyncio.gather(*(self.judge(p.design, ctx.requirement) for p in ctx.proposals), return_exceptions=True)
        for proposal, result in zip(ctx.proposals, judged, strict=True):
            if isinstance(result, CircuitCouncilError):  # StepFailed / SimError: no verdict on this one
                log.warning("%s could not judge %s: %s", self.role, proposal.id, result)
                continue
            if isinstance(result, BaseException):
                raise result
            score, veto, evidence, text = result
            for m in evidence:
                self.store.record(m)
            verdicts.append(
                EvaluateOut(
                    proposal_id=proposal.id,
                    score=round(score, 4),
                    hard_fail=veto is not None,
                    hard_fail_reason=veto,
                    evidence_measurement_ids=[m.id for m in evidence],
                    argument=text,
                    risk_kind="value_wrong" if self.role == "selectivity" else "wrong_cap_decade" if self.role == "robustness" else None,
                )
            )
        if not verdicts:
            raise StepFailed(f"{self.role} could not judge any proposal")
        return EvaluateAllOut(verdicts=verdicts)

    async def react(self, ctx: ReactContext) -> ReactOut:
        kind = ctx.new_information.get("kind", "news")
        return ReactOut(position_change="unchanged", statement=f"{self.role}: my objective has not changed after the {kind} news.")

    # -- phase 2 ---------------------------------------------------------------------------------------------

    def _first_bad_stage(self, design: Design, ctx: HypothesizeContext) -> str:
        bad = {m.node for m in ctx.mismatches}
        for stage in design.stages:
            if stage.out_node in bad:
                return stage.stage_id
        return design.stages[0].stage_id

    async def hypothesize(self, ctx: HypothesizeContext) -> HypothesizeOut:
        design = ctx.design
        stage_id = self._first_bad_stage(design, ctx)
        stage = design.stage(stage_id)
        template = stage.template if stage is not None else "mfb_bpf"
        biases = list(BIASES.get(template, {}).get(self.role, []))
        if self.role == "headroom":
            biases.append(SUPPLY_SAG)
        specs: list[HypothesisSpec] = []
        for kind, where, mutation in biases[:3]:
            location = "supply" if where == "supply" else f"{stage_id}.{where}"
            specs.append(
                HypothesisSpec(
                    fault_kind=kind,  # type: ignore[arg-type]
                    location=location,
                    mutation={**mutation, "target": location},
                    statement=f"{self.role}: {stage_id} is the first stage out of band; I suspect {kind.replace('_', ' ')} at {location}.",
                )
            )
        if not specs:
            raise StepFailed(f"{self.role} has no hypothesis for a {template} stage")
        return HypothesizeOut(hypotheses=specs)

    async def bid(self, ctx: BidContext) -> BidOut:
        top = ctx.eig_table[0]
        return BidOut(preferred_probe=top.probe_key, why=f"{self.role}: the largest expected information gain ({top.eig_bits:.2f} bits).")

    async def update(self, ctx: UpdateContext) -> UpdateOut:
        post = ctx.belief_after.posteriors
        dead = [h.id for h in ctx.hypotheses if h.agent == self.role and h.status == "active" and post.get(h.id, 0.0) < 1e-4]
        lead = max(post, key=lambda hid: post[hid]) if post else None
        return UpdateOut(
            statement=f"{self.role}: the reading at {ctx.probe_request.option.node} leaves {lead} ahead ({post.get(lead, 0.0):.0%})."
            if lead
            else f"{self.role}: noted.",
            withdraw_hypothesis_ids=dead,
        )

    async def propose_fix(self, ctx: FixContext) -> FixOut:
        lead = ctx.leading_hypothesis
        stage_id, _, role = lead.location.partition(".")
        comp = ctx.design.component(stage_id, role) if role else None
        if comp is not None and comp.kind in ("R", "C") and lead.fault_kind in ("value_wrong", "wrong_cap_decade"):
            fix = FixSpec(kind="component_change", component_ref=comp.ref, new_value=comp.value, instruction=f"Replace {comp.ref} with the {comp.value:g} part from the build sheet.")
        else:
            fix = FixSpec(kind="rewire", component_ref=comp.ref if comp is not None else lead.location, instruction=f"Re-make the connection at {lead.location}.")
        return FixOut(fix=fix, rationale=f"{self.role}: this restores {lead.location}.")


def scripted_council(roles: Sequence[str], book: SimBook) -> list[ScriptedMember]:
    return [ScriptedMember(role, book) for role in roles]


# --- the replay bench -----------------------------------------------------------------------------------------


def nominal_reader(requirement: RequirementCard) -> BatchPredictor:
    """``read(board, None, stimulus) -> {node: Prediction}`` from ONE simulation of the board at its nominal
    values (no Monte Carlo: zero tolerance, one sample), compiled against ``requirement``. The replay bench
    reads the fault-injected board through it (SPEC 15: "protocol computes from the fault-injected design")."""
    return make_predictor(requirement, n_mc=1, tol_r=0.0, tol_c=0.0)


class ReplayMeasurer:
    """The replay bench (SPEC 12.1, 12.4, 15, 18): the board is ``board`` (a design with the scenario's fault
    already injected; ``fault`` names that mutation so a fix can undo it). ``measure`` simulates the board at the
    probe's stimulus through ``read`` (default :func:`nominal_reader`: nominal values, no Monte Carlo), reads
    ``vpp`` / ``dc`` at the probe node and adds Gaussian noise: ``vpp * (1 + noise * N(0, 1))`` (relative, the
    scenario's ``measurement_noise``) and ``dc + dc_noise_v * N(0, 1)``. The DC noise is absolute (a scope's DC
    accuracy is not a percentage of mid-rail: 3 % of 1.65 V would be 50 mV, beyond the protocol's own
    ``max(2 %, 10 mV)`` noise model, docs/decisions.md). Results are ``source="replay"`` and
    ``confirmed_by_user=True`` by construction (SPEC 18 replay intake). Deterministic for a given ``seed``.

    ``acceptance(design)`` replays the SPEC 12.1 acceptance probes as ``source="bench"`` measurements;
    ``apply_fix(fix, fixed_design)`` changes the board the way a soldering iron would (``run_fix_loop`` calls
    it): a ``component_change`` sets that part on the board, a ``rewire`` that names the faulty location undoes
    the injected fault, ``accept_recalibrate`` changes nothing. Probes on nodes the board does not have, or in
    ``unreachable`` (probe keys, or bare node names for every probe of a node), raise ``ProbeUnreachable``."""

    def __init__(
        self,
        board: Design,
        requirement: RequirementCard,
        *,
        read: BatchPredictor | None = None,
        noise: float = 0.03,
        dc_noise_v: float = DC_NOISE_V,
        seed: int = 0,
        fault: FaultMutation | None = None,
        unreachable: Sequence[str] = (),
    ) -> None:
        self.board = board
        self.requirement = requirement
        self.noise = noise
        self.dc_noise_v = dc_noise_v
        self.rng = np.random.default_rng(seed)
        self._read = read if read is not None else nominal_reader(requirement)
        self.fault = fault
        self.unreachable = {u.strip().lower() for u in unreachable}
        self.requests: list[ProbeRequest] = []
        self.fixes: list[FixSpec] = []

    @classmethod
    def for_fault(
        cls,
        design: Design,
        fault: FaultSpec | FaultMutation | None,
        requirement: RequirementCard,
        **kwargs: Any,
    ) -> ReplayMeasurer:
        """The bench for ``design`` built with ``fault`` (``None`` / a no-op: a good board). Raises
        ``FaultNotApplicable`` when the fault's stage is not in the design (see :func:`board_for`)."""
        mutation = fault.mutation if isinstance(fault, FaultSpec) else fault
        tag = fault.id if isinstance(fault, FaultSpec) else None
        if mutation is None or mutation.is_no_op:
            return cls(design, requirement, **kwargs)
        return cls(inject(design, mutation, tag=tag), requirement, fault=mutation, **kwargs)

    def _key(self, request: ProbeRequest) -> str:
        sig = self.requirement.input_signal
        return make_probe_key(request.option.node, request.option.stimulus, sig.amp_min_a, sig.amp_max_a)

    async def measure(self, request: ProbeRequest) -> ProbeResult:
        option = request.option
        node = option.node.strip().lower()
        if node in self.unreachable or self._key(request).lower() in self.unreachable:
            raise ProbeUnreachable(node if node in self.unreachable else self._key(request), f"{node} cannot be reached on this board")
        if node not in self.board.probe_nodes:
            raise ProbeUnreachable(node, f"{node} is not on this board")
        self.requests.append(request)
        table = await self._read(self.board, None, option.stimulus)
        pred = table.get(node)
        if pred is None:
            raise ProbeUnreachable(node, f"{node} is not on this board")
        vpp = max(0.0, pred.vpp_mean * (1.0 + self.noise * float(self.rng.normal())))
        dc = pred.dc_mean + self.dc_noise_v * float(self.rng.normal())
        freq = option.stimulus.f_hz if option.stimulus is not None else None
        return ProbeResult(request_id=request.id, vpp=vpp, dc=dc, freq_hz=freq, source="replay", confirmed_by_user=True)

    async def acceptance(self, design: Design) -> list[Measurement]:
        """The SPEC 12.1 acceptance readings of this board as ``source="bench"`` measurements: ``det_v`` (the
        detector's DC above mid-rail) at f0 / amp_min, ``vpp`` at every stage output at f0 / amp_max."""
        out: list[Measurement] = []
        vref = self.requirement.supply_v / 2.0
        for probe in acceptance_probes(design, self.requirement):
            result = await self.measure(probe)
            option = probe.option
            if checked_reading(option, self.requirement) == "dc" and result.dc is not None:
                out.append(Measurement(name="det_v", node=option.node, stimulus=option.stimulus, value=result.dc - vref, unit="V", source="bench"))
            elif result.vpp is not None:
                out.append(Measurement(name="vpp", node=option.node, stimulus=option.stimulus, value=result.vpp, unit="V", source="bench"))
        return out

    def _names_fault(self, fix: FixSpec) -> bool:
        """True when a rewire names the injected fault's location (its part ref, ``X_<stage>``, the location)."""
        if self.fault is None:
            return False
        loc = self.fault.target
        stage, _, role = loc.partition(".")
        names = {loc.lower()}
        if loc == "supply":
            names.add("vcc")
        elif role == "opamp":
            names.add(f"x_{stage}")
        elif role and role != "vref":
            comp = self.board.component(stage, role)
            if comp is not None:
                names.add(comp.ref.lower())
        text = f"{fix.component_ref or ''} {fix.instruction}".lower()
        return any(re.search(rf"(?<![a-z0-9_.]){re.escape(n)}(?![a-z0-9_])", text) for n in names)

    async def apply_fix(self, fix: FixSpec, fixed_design: Design) -> None:
        """What the user does at the bench after ``accept_fix`` (``run_fix_loop`` calls this)."""
        self.fixes.append(fix)
        if fix.kind == "component_change" and fix.new_value is not None:
            for stage in self.board.stages:
                for comp in stage.components:
                    if comp.ref == fix.component_ref:
                        target = f"{comp.stage}.{comp.role}"
                        self.board = inject(self.board, FaultMutation(op="set", value=fix.new_value, target=target), tag="fix")
                        if self.fault is not None and self.fault.target == target and self.fault.op != "swap_with":
                            self.fault = None  # the faulty part was replaced
                        return
            log.warning("replay bench: the fix names %s, which is not on the board; nothing changed", fix.component_ref)
        elif fix.kind == "rewire" and self._names_fault(fix):
            # re-making the faulty connection (or replacing the faulty supply / op-amp) undoes the fault
            self.board = fixed_design.model_copy(deep=True, update={"parent_id": fixed_design.id})
            self.fault = None


class ReplayBench(ReplayMeasurer):
    """The M2 demo's bench (``run_replay``, ``make smoke``): like :class:`ReplayMeasurer` but the board is read
    as one tolerance draw of its parts (``n_mc=1`` with the card's tolerances) instead of its nominal values."""

    def __init__(self, board: Design, requirement: RequirementCard, noise: float = 0.03, seed: int = 0) -> None:
        super().__init__(board, requirement, read=make_predictor(requirement, n_mc=1, seed=seed + 1), noise=noise, seed=seed)


# --- the pipeline ---------------------------------------------------------------------------------------------


@dataclass
class ReplayResult:
    requirement: RequirementCard
    decision: DesignDecision
    debugged: Design | None = None
    board_note: str = ""
    fault: FaultSpec | None = None
    acceptance: AcceptanceResult | None = None
    outcome: DebugOutcome | None = None
    members: list[ScriptedMember] = field(default_factory=list)


def board_for(fault: FaultSpec, decided: Design, requirement: RequirementCard) -> tuple[Design, Design, str]:
    """``(design to debug, board)``: the decided design with the fault injected, or, when the fault's stage is
    not in it (``FaultNotApplicable``: F01 needs ``bpf3``), the first seeded design under the same card that
    has it, with a note saying so."""
    mutation = fault.mutation  # self-contained: FaultSpec fills mutation.target from its location
    try:
        return decided, inject(decided, mutation, tag=fault.id), ""
    except FaultNotApplicable as exc:
        for seed in seeded_designs(requirement):
            try:
                board = inject(seed, mutation, tag=fault.id)
            except FaultNotApplicable:
                continue
            note = f"{fault.id} does not fit the decided {decided.topology_label} ({exc}); debugging the {seed.topology_label} seed instead"
            return seed, board, note
        raise


async def run_replay(
    requirement: RequirementCard,
    sink: EventSink,
    *,
    fault: FaultSpec | None,
    base_rates: Mapping[str, float],
    scheduled_events: Sequence[Any] = (),
    max_rounds: int = 4,
    max_probes: int = 8,
    noise: float = 0.03,
    policy: Any = None,
    mc_samples: int = DEFAULT_MC_SAMPLES,
    predict_samples: int = DEFAULT_PREDICT_SAMPLES,
    seed: int = 0,
    acceptance_as_evidence: bool = True,
) -> ReplayResult:
    """Phase 1 -> build sheet -> acceptance on the faulty board -> phase 2 (SPEC 11, 12.1-12.5).

    The policy gate knows the injected fault (``truth``), so an ``unidentifiable: physical_check`` policy answers
    the separating check as a truthful bench technician would. ``acceptance_as_evidence`` is the scenario's
    ``phase2.acceptance_as_evidence`` (False: the acceptance readings start phase 2 but are not step-0 evidence)."""
    book = SimBook(mc_samples=mc_samples)
    council = scripted_council(PHASE1_ROLES, book)
    registry = DesignRegistry()
    stores = {m.role: m.store for m in council}
    gate = ReplayPolicyGate(policy, truth=(fault.kind, fault.location) if fault is not None else None)
    credibility: dict[str, float] = {}

    async def build(stages: list[StageSpec], card: RequirementCard) -> Design:
        return await asyncio.to_thread(design_from_specs, stages, card)

    async def monte_carlo(design: Design, card: RequirementCard, n: int) -> McSummary:
        return await mc(design, card, n)

    decision = await run_phase1(
        requirement,
        council,
        seeded_designs(requirement),
        sink,
        gate,
        build_design=build,
        monte_carlo=monte_carlo,
        stores=lambda role, round_: stores[role],
        scheduled_events=scheduled_events,
        credibility=credibility,
        max_rounds=max_rounds,
        mc_samples=mc_samples,
        designs=registry,
    )
    result = ReplayResult(requirement=requirement, decision=decision, fault=fault, members=list(council))
    if decision.stopped or fault is None:
        return result
    card = decision.requirement or requirement
    design, board, note = board_for(fault, decision.design, card)
    result.debugged, result.board_note = design, note
    predictor: BatchPredictor = make_predictor(card, n_mc=predict_samples, seed=seed)
    hints = pin_hints(design)
    await issue_build_sheet(design, card, predictor=predictor, sink=sink, pin_hints=hints)
    bench = ReplayBench(board, card, noise=noise, seed=seed)
    acceptance = await run_acceptance(design, card, predictor=predictor, bench=bench, sink=sink, pin_hints=hints)
    result.acceptance = acceptance
    if acceptance.verified or not acceptance.mismatches:
        return result
    debug_council = scripted_council(PHASE2_ROLES, book)
    result.members.extend(m for m in debug_council if m.role not in PHASE1_ROLES)
    result.outcome = await run_phase2(
        card,
        design,
        debug_council,
        sink,
        gate,
        predictor=predictor,
        bench=bench,
        base_rates=base_rates,
        credibility=credibility,
        pin_hints=hints,
        max_probes=max_probes,
        seed=seed,
        acceptance=acceptance,
        acceptance_as_evidence=acceptance_as_evidence,
    )
    return result
