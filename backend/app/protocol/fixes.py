"""Fix negotiation (SPEC 12.6) and the fix -> verify -> re-debug loop.

Agents propose a ``FixOut`` for the leading hypothesis; each fix becomes a fixed design that the council
evaluates with the phase-1 machinery (veto / Pareto / Nash, escalation when nothing survives or the top two
tie, dissent of the overruled agents), plus one extra evaluator owned by the protocol:
``predicted_resolution``. The user applies the chosen fix (``accept_fix`` gate), the acceptance probes are
re-measured, and the loop either records ``Resolved`` or re-enters phase 2 with the fix as new information (at
most ``max_loops`` times).

``predicted_resolution`` (docs/decisions.md): the board is modelled as ``inject(design, leading.mutation)``;
the fix is applied to that model; the result must predict readings within the nominal band at every probe
taken so far (the readings the bench returned there) and at the acceptance probes (the reading acceptance
judges there). A fix that does not touch the diagnosed problem fails this hard constraint even if the council
likes it. A ``rewire`` fix restores the diagnosed location for every fault that is not a wrong component value
(wiring faults, a sagging supply, a slow op-amp: the replaced part or connection) **when it names that
location** (its ``component_ref``, or the location / part reference in its instruction); a
``component_change`` sets the named part; ``accept_recalibrate`` leaves the board as it is.
"""

from __future__ import annotations

import logging
import math
import re
from collections.abc import Mapping, Sequence
from typing import Any

from pydantic import BaseModel, Field

from app.domain.debug import BeliefState, FixSpec, Hypothesis, make_probe_key
from app.domain.design import Design, FaultMutation, Measurement, Prediction, Stimulus
from app.domain.errors import FaultNotApplicable, SimError
from app.domain.human import AcceptFixEscalation, HumanDecision, PickDesignEscalation
from app.domain.negotiation import ChoiceRule, Dissent, Evaluation, Proposal
from app.domain.requirement import RequirementCard
from app.domain.steps import EvaluateContext, FixAttempt, FixContext, FixOut, ProbeHistoryEntry
from app.protocol import bargaining
from app.protocol.acceptance import BAND_SIGMAS, acceptance_probes, checked_reading, run_acceptance
from app.protocol.common import design_key, error, evaluation_from_verdict, run_members, step_boundary
from app.protocol.information import is_informative, with_measurement_noise
from app.protocol.interfaces import (
    BatchPredictor,
    Bench,
    CouncilMember,
    DesignCatalog,
    EventSink,
    EvidenceStores,
    HumanGate,
    Inbox,
    Injector,
    NoopInbox,
    NoopRunControl,
    RunControl,
)
from app.protocol.phase2 import DebugOutcome, run_phase2

log = logging.getLogger(__name__)
PHASE = "fix"
#: the fix negotiation is "round 0" in Proposal / Evaluation (phase-1 rounds start at 1)
FIX_ROUND = 0
PROTOCOL_AGENT = "protocol"
#: fault kinds a ``rewire`` fix (re-make the connection, replace the part or the supply) can undo: the board
#: model goes back to nominal. Wrong component values need a ``component_change``.
WIRING_KINDS: frozenset[str] = frozenset({"open", "short", "swapped", "missing_vref", "reversed_diode"})
RESTORABLE_KINDS: frozenset[str] = WIRING_KINDS | {"supply_sag", "opamp_slow"}
DEFAULT_MAX_LOOPS = 2


class FixDecision(BaseModel):
    rule: ChoiceRule
    agent: str | None = None
    fix: FixOut | None = None
    fixed_design: Design | None = Field(default=None, description="the design to build after the fix")
    accepted: bool = False
    stopped: bool = Field(default=False, description="the human stopped the run (no FixDecided was emitted)")
    chosen_proposal_id: str | None = None
    proposal_ids: dict[str, str] = Field(default_factory=dict, description="agent -> fix proposal id")
    evaluations: list[Evaluation] = Field(default_factory=list)
    predicted_resolution: dict[str, bool] = Field(default_factory=dict, description="agent -> passes the check")
    dissents: list[Dissent] = Field(default_factory=list, description="SPEC 11 step 6 over the surviving fixes")
    note: str = ""


class FixLoopResult(BaseModel):
    resolved: bool
    design: Design = Field(description="the design as last built (fixed when a fix was applied)")
    decisions: list[FixDecision] = Field(default_factory=list)
    outcomes: list[DebugOutcome] = Field(default_factory=list, description="phase-2 outcomes, first one included")
    loops: int = 0
    stopped: bool = False


def fix_mutation(fix: FixSpec, design: Design) -> FaultMutation | None:
    """The ``set`` mutation a ``component_change`` fix amounts to, or None when it names no part of the design."""
    if fix.kind != "component_change" or fix.new_value is None:
        return None
    for stage in design.stages:
        for comp in stage.components:
            if comp.ref == fix.component_ref:
                return FaultMutation(op="set", value=fix.new_value, target=f"{comp.stage}.{comp.role}")
    return None


class _Stopped(Exception):
    pass


def _fix_key(fix: FixSpec) -> str:
    """Identity of a fix for "the same option proposed twice"."""
    value = f"{fix.new_value:.6g}" if fix.new_value is not None else ""
    return "|".join((fix.kind, (fix.component_ref or "").strip().lower(), value, " ".join(fix.instruction.lower().split())))


class FixNegotiation:
    def __init__(
        self,
        requirement: RequirementCard,
        design: Design,
        leading: Hypothesis,
        members: Sequence[CouncilMember],
        sink: EventSink,
        gate: HumanGate,
        *,
        predictor: BatchPredictor,
        inject: Injector,
        stores: EvidenceStores,
        probes_taken: Sequence[ProbeHistoryEntry],
        beliefs: BeliefState,
        credibility: Mapping[str, float],
        control: RunControl,
        inbox: Inbox,
        designs: DesignCatalog | None = None,
    ) -> None:
        self.designs = designs
        self.requirement = requirement
        self.design = design
        self.leading = leading
        self.members = list(members)
        self.sink = sink
        self.gate = gate
        self.predictor = predictor
        self.inject = inject
        self.stores = stores
        self.probes_taken = list(probes_taken)
        self.beliefs = beliefs
        self.credibility = dict(credibility)
        self.control = control
        self.inbox = inbox
        sig = requirement.input_signal
        self.amp_min, self.amp_max = sig.amp_min_a, sig.amp_max_a
        self._predictions: dict[tuple[str, str], dict[str, Prediction] | None] = {}
        self.board = self._board()

    # -- helpers --------------------------------------------------------------------------------------------

    def _apply(self, design: Design, mutation: FaultMutation, what: str) -> Design | None:
        """``inject(design, mutation)``; None (and an ``Error``) when the mutation does not fit the design."""
        try:
            return self.inject(design, mutation)
        except (FaultNotApplicable, ValueError) as exc:
            error(self.sink, "fix.inject", f"{what} cannot be modelled on this design: {exc}")
            return None

    def _board(self) -> Design:
        """The board as the leading hypothesis describes it."""
        if self.leading.mutation.is_no_op:
            return self.design
        board = self._apply(self.design, self.leading.mutation, f"the leading hypothesis ({self.leading.location})")
        if board is None:
            error(self.sink, "fix.board", "the leading hypothesis cannot be modelled; using the nominal design")
            return self.design
        return board

    def _skey(self, stimulus: Stimulus | None) -> str:
        return make_probe_key("x", stimulus, self.amp_min, self.amp_max)

    async def _predict(self, design: Design, stimulus: Stimulus | None) -> dict[str, Prediction] | None:
        """Nominal-style predictions of ``design`` (cached by structure); None when the simulation failed."""
        key = (design_key(design), self._skey(stimulus))
        if key not in self._predictions:
            try:
                self._predictions[key] = await self.predictor(design, None, stimulus)
            except SimError as exc:
                error(self.sink, "fix.predict", f"simulation failed at {key[1].split('@', 1)[1]}: {exc}")
                self._predictions[key] = None
        return self._predictions[key]

    def _check_points(self) -> list[tuple[str, Stimulus | None, str, set[str]]]:
        """(node, stimulus, key, readings to judge) for every probe taken plus the acceptance probes,
        deduplicated. A probe taken is judged on the readings the bench returned there; an acceptance probe
        on the one reading acceptance judges (``det_v`` as DC on the detector probe, ``vpp`` elsewhere), so the
        hard constraint asks no more than the re-measure will verify."""
        points: dict[str, tuple[str, Stimulus | None, set[str]]] = {}
        for entry in self.probes_taken:
            option = entry.request.option
            key = make_probe_key(option.node, option.stimulus, self.amp_min, self.amp_max)
            read = {name for name, v in (("vpp", entry.result.vpp), ("dc", entry.result.dc)) if v is not None and math.isfinite(v)}
            node, stimulus, readings = points.setdefault(key, (option.node, option.stimulus, set()))
            readings |= read
        for probe in acceptance_probes(self.design, self.requirement):
            option = probe.option
            key = make_probe_key(option.node, option.stimulus, self.amp_min, self.amp_max)
            node, stimulus, readings = points.setdefault(key, (option.node, option.stimulus, set()))
            readings.add(checked_reading(option, self.requirement))
        return [(node, stimulus, key, readings) for key, (node, stimulus, readings) in points.items() if readings]

    def _fixed_design(self, fix: FixSpec) -> Design | None:
        """What the user builds after the fix: the design with the new component value, or the design as is."""
        if fix.kind != "component_change":
            return self.design
        mutation = fix_mutation(fix, self.design)
        if mutation is None:
            return None
        return self._apply(self.design, mutation, f"the fix to {fix.component_ref}")

    def names_leading_location(self, fix: FixSpec) -> bool:
        """True when a fix names the diagnosed location: its ``component_ref`` is the location or the part
        reference there (``R_bpf2_R3``, ``X_bpf2`` for an op-amp, ``supply`` / ``vcc``), or its instruction
        mentions one of those as a word."""
        loc = self.leading.location
        stage, _, role = loc.partition(".")
        names = {loc.lower()}
        if loc == "supply":
            names |= {"vcc"}
        elif role == "opamp":
            names.add(f"x_{stage}".lower())
        elif role and role != "vref":
            comp = self.design.component(stage, role)
            if comp is not None:
                names.add(comp.ref.lower())
        ref = (fix.component_ref or "").strip().lower()
        if ref in names:
            return True
        text = fix.instruction.lower()
        return any(re.search(rf"(?<![a-z0-9_.]){re.escape(n)}(?![a-z0-9_])", text) for n in names)

    def _fixed_board(self, fix: FixSpec) -> Design:
        """The diagnosed board with the fix applied: what the bench should read if the council is right."""
        if fix.kind == "component_change":
            mutation = fix_mutation(fix, self.board)
            fixed = self._apply(self.board, mutation, f"the fix to {fix.component_ref}") if mutation is not None else None
            return fixed if fixed is not None else self.board
        if fix.kind == "rewire":
            restores = self.leading.fault_kind in RESTORABLE_KINDS and self.names_leading_location(fix)
            return self.design if restores else self.board
        return self.board

    @staticmethod
    def _sim_measurement(node: str, stimulus: Stimulus | None, pred: Prediction, name: str = "vpp") -> Measurement:
        value, sigma = (pred.vpp_mean, pred.vpp_sigma) if name == "vpp" else (pred.dc_mean, pred.dc_sigma)
        return Measurement(name=name, node=node, stimulus=stimulus, value=value, unit="V", sigma=sigma, source="sim")  # type: ignore[arg-type]

    async def _predicted_resolution(self, fixed_board: Design) -> tuple[bool | None, list[Measurement], list[str]]:
        """``(passes, evidence, failing probe keys)``; ``passes`` is None when no check point could be
        computed (every nominal prediction failed). A point whose nominal prediction failed is skipped; one
        where the fixed board's simulation failed counts as not resolved (it cannot be shown to be)."""
        evidence: list[Measurement] = []
        failures: list[str] = []
        checked = 0
        for node, stimulus, key, readings in self._check_points():
            nominal = (await self._predict(self.design, stimulus) or {}).get(node)
            if not is_informative(nominal):
                continue
            assert nominal is not None
            checked += 1
            predicted = (await self._predict(fixed_board, stimulus) or {}).get(node)
            if not is_informative(predicted):
                failures.append(f"{key} (no usable simulation of the fixed board)")
                evidence.extend(self._sim_measurement(node, stimulus, nominal, name) for name in sorted(readings))
                continue
            assert predicted is not None
            evidence.extend(self._sim_measurement(node, stimulus, predicted, name) for name in sorted(readings))
            band = with_measurement_noise(nominal)  # the acceptance band (SPEC 12.1 / 12.3)
            off_vpp = "vpp" in readings and abs(predicted.vpp_mean - band.vpp_mean) > BAND_SIGMAS * band.vpp_sigma
            off_dc = "dc" in readings and abs(predicted.dc_mean - band.dc_mean) > BAND_SIGMAS * band.dc_sigma
            if off_vpp or off_dc:
                failures.append(key)
        if not checked:
            return None, evidence, failures
        return not failures, evidence, failures

    async def _boundary(self) -> None:
        for decision in await step_boundary(self.control, self.inbox):
            if decision.kind == "stop":
                self.sink.emit("HumanDecided", {"decision": decision})
                raise _Stopped
            error(self.sink, "fix.inbox", f"ignored human decision {decision.kind!r} during the fix negotiation")

    async def _ask(self, kind: str, payload: dict[str, Any]) -> HumanDecision:
        escalation = self.sink.emit("Escalated", {"kind": kind, "payload": payload})
        decision = await self.gate.ask(kind, payload)  # type: ignore[arg-type]
        self.sink.emit("HumanDecided", {"decision": decision, "escalation_seq": escalation.seq})
        return decision

    def _dissents(self, chosen_id: str, survivors: Sequence[str], evaluations: Sequence[Evaluation]) -> list[Dissent]:
        """SPEC 11 step 6 for the fix round (the phase-1 protocol, SPEC 12.6): every council agent whose best
        surviving fix beats the chosen one by more than the margin. The protocol's own check is not a voice."""
        council = [e for e in evaluations if e.agent != PROTOCOL_AGENT]
        candidates = list(survivors) + ([chosen_id] if chosen_id not in survivors else [])
        out = bargaining.dissents(bargaining.score_matrix(council, candidates), chosen_id, council)
        for dissent in out:
            self.sink.emit("DissentRecorded", {"dissent": dissent})
        return out

    def _decided(self, rule: ChoiceRule, note: str, **fields: Any) -> FixDecision:
        decision = FixDecision(rule=rule, note=note, **fields)
        self.sink.emit(
            "FixDecided",
            {
                "rule": rule,
                "agent": decision.agent,
                "fix": decision.fix,
                "accepted": decision.accepted,
                "note": note,
                "chosen_proposal_id": decision.chosen_proposal_id,
                "proposal_ids": decision.proposal_ids,
                "predicted_resolution": decision.predicted_resolution,
            },
        )
        return decision

    # -- the negotiation --------------------------------------------------------------------------------------

    async def run(self) -> FixDecision:
        self.sink.emit("PhaseStarted", {"phase": PHASE})
        try:
            return await self._negotiate()
        except _Stopped:
            # the run is over (the fold marked it done): no FixDecided, nothing to apply
            return FixDecision(rule="none", stopped=True, note="stopped by the user")

    async def _negotiate(self) -> FixDecision:
        await self._boundary()
        ctx = FixContext(
            requirement=self.requirement,
            leading_hypothesis=self.leading,
            design=self.design,
            beliefs=self.beliefs,
            probe_history=self.probes_taken,
        )
        outs = await run_members(
            self.members, lambda m: m.propose_fix(ctx), sink=self.sink, control=self.control, where="fix.propose", round=FIX_ROUND
        )
        proposals: list[Proposal] = []
        fixes: dict[str, tuple[str, FixOut, Design]] = {}
        for member in self.members:
            out = outs.get(member.role)
            if out is None:
                continue
            fixed = self._fixed_design(out.fix)
            if fixed is None:
                self.sink.emit("FixProposed", {"agent": member.role, "fix": out})
                error(
                    self.sink, "fix.propose", f"{member.role}'s fix names no component of the design "
                    f"({out.fix.component_ref!r}); dropped", agent=member.role,
                )
                continue
            if self.designs is not None:
                self.designs.register(fixed)
            proposal = Proposal(round=FIX_ROUND, agent=member.role, design=fixed, rationale=out.rationale)
            self.sink.emit(
                "FixProposed", {"agent": member.role, "fix": out, "proposal_id": proposal.id, "design_id": fixed.id}
            )
            proposals.append(proposal)
            fixes[proposal.id] = (member.role, out, fixed)
        if not proposals:
            return self._decided("none", "no usable fix was proposed")
        await self._boundary()
        evaluations = await self._evaluate(proposals)
        resolution: dict[str, bool] = {}
        evidence_by_id: dict[str, list[Measurement]] = {}
        for proposal in proposals:
            agent, out, _ = fixes[proposal.id]
            ok, evidence, failures = await self._predicted_resolution(self._fixed_board(out.fix))
            evidence_by_id[proposal.id] = evidence
            if ok is None:
                error(self.sink, "fix.resolution", f"predicted resolution of {agent}'s fix could not be computed", agent=agent)
                continue
            resolution[agent] = ok
            unnamed = (
                out.fix.kind == "rewire"
                and self.leading.fault_kind in RESTORABLE_KINDS
                and not self.names_leading_location(out.fix)
            )
            why = f" (the rewire does not name the diagnosed location {self.leading.location})" if unnamed else ""
            evaluation = Evaluation(
                proposal_id=proposal.id,
                agent=PROTOCOL_AGENT,
                round=FIX_ROUND,
                score=1.0 if ok else 0.0,
                hard_fail=not ok,
                hard_fail_reason=None if ok else f"predicted not to bring {', '.join(failures)} back within band{why}",
                evidence=evidence,
                argument=(
                    f"With {agent}'s fix applied to the board as diagnosed, every probe taken so far is predicted "
                    "back within its band."
                    if ok
                    else f"With {agent}'s fix applied to the board as diagnosed, {len(failures)} probe(s) are still "
                    f"predicted out of band: {', '.join(failures)}."
                ),
            )
            self.sink.emit("EvaluationSubmitted", {"evaluation": evaluation})
            evaluations.append(evaluation)
        ids = [p.id for p in proposals]
        scores_all = bargaining.score_matrix(evaluations, ids)
        vetoes = bargaining.veto(evaluations, ids)
        common = {
            "proposal_ids": {agent: pid for pid, (agent, _, _) in fixes.items()},
            "evaluations": evaluations,
            "predicted_resolution": resolution,
        }
        rule: ChoiceRule
        chosen_id: str | None
        # two agents proposing the very same fix are one option, not a tie (the action matters, not only the
        # circuit it leads to: a rewire and a part swap that both restore nominal are different fixes)
        keys = {pid: _fix_key(out.fix) for pid, (_, out, _) in fixes.items()}
        if not vetoes.survivors:
            # SPEC 11 step 3 machinery: nothing survives in the (only) round -> the human decides
            chosen_id, stopped = await self._pick(
                ids, scores_all, evaluations, None,
                "Every proposed fix was vetoed: " + "; ".join(vetoes.broadcast) + ". Pick one to apply anyway, or stop.",
            )
            if stopped:
                raise _Stopped
            if chosen_id is None:
                return self._decided("none", "every proposed fix was vetoed: " + "; ".join(vetoes.broadcast), **common)
            rule = "human"
        else:
            scores = bargaining.score_matrix(evaluations, vetoes.survivors)
            pareto = bargaining.pareto_front(scores, vetoes.survivors)
            if len(pareto) == 1:
                chosen_id, rule = pareto[0], "dominant"
            else:
                dominant = bargaining.unique_weak_dominant(scores, pareto, vetoes.survivors, keys)
                if dominant is not None:
                    chosen_id, rule = dominant, "dominant"
                else:
                    # no status quo for a fix: every agent's reference is the worst score (bargaining notes)
                    d = bargaining.disagreement_point(scores, None)
                    chosen_id, products = bargaining.nash_choice(scores, pareto, d, self.credibility)
                    rule = "nash"
                    distinct = bargaining.first_per_design(pareto, keys)
                    if bargaining.tie_within({p: products[p] for p in distinct}):
                        ordered = sorted(distinct, key=lambda p: -products[p])
                        picked, stopped = await self._pick(
                            ordered, scores_all, evaluations, products,
                            "No dominant fix: the top two Nash products are within 3 %. Pick one.",
                        )
                        if stopped:
                            raise _Stopped
                        if picked is not None:
                            chosen_id, rule = picked, "human"
        agent, fix_out, fixed = fixes[chosen_id]
        dissents = self._dissents(chosen_id, vetoes.survivors, evaluations)
        payload = AcceptFixEscalation(
            agent=agent,
            fix=fix_out,
            hypothesis_id=self.leading.id,
            predicted_resolution=evidence_by_id.get(chosen_id, []),
            text=f"The council chose {agent}'s fix ({rule}). Apply it to the board, then confirm.",
        ).model_dump()
        decision = await self._ask("accept_fix", payload)
        if decision.kind == "stop":
            raise _Stopped
        accepted = decision.kind == "accept_fix" and bool(decision.payload.get("accepted", True))
        note = f"{agent}'s fix chosen by rule {rule}; " + ("applied by the user" if accepted else "rejected by the user")
        return self._decided(
            rule,
            note,
            agent=agent,
            fix=fix_out,
            fixed_design=fixed,
            accepted=accepted,
            chosen_proposal_id=chosen_id,
            dissents=dissents,
            **common,
        )

    async def _evaluate(self, proposals: list[Proposal]) -> list[Evaluation]:
        by_id = {p.id: p for p in proposals}
        own = {p.agent: p.id for p in proposals}
        contexts = {
            m.role: EvaluateContext(
                requirement=self.requirement, round=FIX_ROUND, proposals=proposals, own_proposal_id=own.get(m.role)
            )
            for m in self.members
        }
        outs = await run_members(
            self.members, lambda m: m.evaluate(contexts[m.role]), sink=self.sink, control=self.control,
            where="fix.evaluate", round=FIX_ROUND,
        )
        evaluations: list[Evaluation] = []
        for member in self.members:
            out = outs.get(member.role)
            if out is None:
                continue
            registry = self.stores(member.role, FIX_ROUND)
            for verdict in out.verdicts:
                evaluation = evaluation_from_verdict(self.sink, verdict, member.role, FIX_ROUND, by_id, registry, where="fix.evaluate")
                if evaluation is None:
                    continue
                self.sink.emit("EvaluationSubmitted", {"evaluation": evaluation})
                evaluations.append(evaluation)
        return evaluations

    async def _pick(
        self,
        candidates: list[str],
        scores: bargaining.ScoreMatrix,
        evaluations: list[Evaluation],
        products: Mapping[str, float] | None,
        text: str,
    ) -> tuple[str | None, bool]:
        """``pick_design`` over fix proposals: ``(picked id or None, the human said stop)``."""
        stances: dict[str, dict[str, str]] = {}
        for e in evaluations:
            stances.setdefault(e.agent, {})[e.proposal_id] = e.argument
        payload = PickDesignEscalation(
            round=FIX_ROUND, pareto_ids=candidates, scores=scores, stances=stances, text=text
        ).model_dump()
        if products is not None:
            payload["nash_products"] = dict(products)
        decision = await self._ask("pick_design", payload)
        if decision.kind == "stop":
            return None, True
        pid = decision.payload.get("proposal_id")
        if decision.kind in ("pick_design", "override") and pid in candidates:
            return pid, False
        return None, False


async def negotiate_fix(
    requirement: RequirementCard,
    design: Design,
    leading_hypothesis: Hypothesis,
    members: Sequence[CouncilMember],
    sink: EventSink,
    gate: HumanGate,
    *,
    predictor: BatchPredictor,
    inject: Injector,
    stores: EvidenceStores,
    probes_taken: Sequence[ProbeHistoryEntry],
    beliefs: BeliefState,
    credibility: Mapping[str, float] | None = None,
    control: RunControl | None = None,
    inbox: Inbox | None = None,
    designs: DesignCatalog | None = None,
) -> FixDecision:
    """SPEC 12.6: collect fixes, evaluate them with the phase-1 machinery plus ``predicted_resolution``,
    choose (overruled agents' dissent is recorded), and ask the user to apply the chosen one
    (``accept_fix``). ``stopped`` in the result means the human stopped the run. ``designs`` learns every
    fixed design so evaluators can simulate it by id."""
    negotiation = FixNegotiation(
        requirement,
        design,
        leading_hypothesis,
        members,
        sink,
        gate,
        predictor=predictor,
        inject=inject,
        stores=stores,
        probes_taken=probes_taken,
        beliefs=beliefs,
        credibility=credibility or {},
        control=control if control is not None else NoopRunControl(),
        inbox=inbox if inbox is not None else NoopInbox(),
        designs=designs,
    )
    return await negotiation.run()


async def run_fix_loop(
    requirement: RequirementCard,
    design: Design,
    outcome: DebugOutcome,
    members: Sequence[CouncilMember],
    sink: EventSink,
    gate: HumanGate,
    *,
    predictor: BatchPredictor,
    bench: Bench,
    inject: Injector,
    stores: EvidenceStores,
    base_rates: Mapping[str, float],
    max_loops: int = DEFAULT_MAX_LOOPS,
    control: RunControl | None = None,
    inbox: Inbox | None = None,
    pin_hints: Mapping[str, str] | None = None,
    max_probes: int = 8,
    seed: int = 0,
    n_eig_samples: int = 300,
    designs: DesignCatalog | None = None,
) -> FixLoopResult:
    """Fix -> apply -> verify with the acceptance probes -> ``Resolved``, or re-enter phase 2 with the fix as
    new information (``NewInformation(kind="fix")`` plus ``FixAttempt`` context for the agents, and the
    post-fix acceptance readings as evidence about the board as it now is), at most ``max_loops`` times
    (SPEC 12.6). A bench with an ``apply_fix(fix, design)`` coroutine is told about every applied fix (replay
    benches update their board model that way). ``Resolved`` is emitted only for a verified fix; giving up for
    any reason other than the user's ``stop`` (no diagnosis to fix, no usable fix, the fix rejected, still out
    of band) is an ``Error`` (where ``fix.loop``)."""
    decisions: list[FixDecision] = []
    outcomes = [outcome]
    attempts: list[FixAttempt] = []
    current = design
    credibility = dict(outcome.credibility)
    for loop in range(1, max_loops + 1):
        if outcome.status != "diagnosed" or outcome.leading_hypothesis is None:
            after = f" after {loop - 1} fix attempt(s)" if loop > 1 else ""
            error(sink, "fix.loop", f"Not resolved{after}: debugging ended with status {outcome.status!r}, no diagnosis to fix")
            break
        decision = await negotiate_fix(
            requirement,
            current,
            outcome.leading_hypothesis,
            members,
            sink,
            gate,
            predictor=predictor,
            inject=inject,
            stores=stores,
            probes_taken=outcome.probes,
            beliefs=outcome.beliefs[-1],
            credibility=credibility,
            control=control,
            inbox=inbox,
            designs=designs,
        )
        decisions.append(decision)
        if decision.stopped:
            return FixLoopResult(
                resolved=False, design=current, decisions=decisions, outcomes=outcomes, loops=len(decisions), stopped=True
            )
        if not decision.accepted or decision.fix is None or decision.fixed_design is None:
            why = (
                f"no usable fix ({decision.note})"
                if decision.fix is None or decision.fixed_design is None
                else f"the user did not apply {decision.agent}'s fix"
            )
            error(sink, "fix.loop", f"Not resolved after {loop} fix negotiation(s): {why}")
            break
        apply_fix = getattr(bench, "apply_fix", None)
        if apply_fix is not None:
            await apply_fix(decision.fix.fix, decision.fixed_design)
        current = decision.fixed_design
        acceptance = await run_acceptance(
            current,
            requirement,
            predictor=predictor,
            bench=bench,
            sink=sink,
            pin_hints=pin_hints,
            note=f"Resolved: {decision.agent}'s fix brought every acceptance probe back within its band",
        )
        if acceptance.verified:
            return FixLoopResult(resolved=True, design=current, decisions=decisions, outcomes=outcomes, loops=loop)
        if loop >= max_loops or not acceptance.mismatches:
            why = (
                f"{len(acceptance.mismatches)} probe(s) still out of band"
                if acceptance.mismatches
                else f"{len(acceptance.unchecked)} acceptance probe(s) could not be checked"
            )
            error(
                sink,
                "fix.loop",
                f"Not resolved after {loop} fix attempt(s): {why}",
                measurements=[m.model_dump(mode="json") for m in acceptance.measurements],
            )
            break
        attempts.append(
            FixAttempt(
                agent=decision.agent,
                fix=decision.fix,
                diagnosis=outcome.leading_hypothesis,
                probe_history=list(outcome.probes),
                mismatches_after=list(acceptance.mismatches),
            )
        )
        sink.emit(
            "NewInformation",
            {
                "kind": "fix",
                "round": FIX_ROUND,
                "text": f"{decision.agent}'s fix was applied, but {len(acceptance.mismatches)} acceptance probe(s) are still out of band",
                "data": {"fix": decision.fix.model_dump(), "mismatches": [m.model_dump() for m in acceptance.mismatches]},
            },
        )
        outcome = await run_phase2(
            requirement,
            current,
            members,
            sink,
            gate,
            predictor=predictor,
            bench=bench,
            base_rates=base_rates,
            credibility=credibility,
            mismatches=acceptance.mismatches,
            pin_hints=pin_hints,
            max_probes=max_probes,
            control=control,
            inbox=inbox,
            seed=seed + loop,
            n_eig_samples=n_eig_samples,
            prior_attempts=attempts,
            acceptance=acceptance,
        )
        outcomes.append(outcome)
        if outcome.status == "stopped":
            return FixLoopResult(
                resolved=False, design=current, decisions=decisions, outcomes=outcomes, loops=len(decisions), stopped=True
            )
    return FixLoopResult(resolved=False, design=current, decisions=decisions, outcomes=outcomes, loops=len(decisions))
