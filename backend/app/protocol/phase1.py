"""Phase 1: design negotiation (SPEC 11). Deterministic; no LLM calls here.

Round loop: PROPOSE -> EVALUATE -> VETO -> PARETO -> CHOOSE -> DISSENT -> CONVERGE -> NEW INFO. Agents are
driven through :class:`CouncilMember`; compiling, Monte Carlo and evidence lookup are injected
(:data:`DesignBuilder`, :data:`MonteCarlo`, :data:`EvidenceStores`), and both builders receive the
requirement card *as amended so far* (``constraint`` / ``part_limit`` events change it; SPEC 13). Between
steps the loop honours the :class:`RunControl` (pause/resume) and drains the human :class:`Inbox`
(``add_constraint``, ``override``, ``stop``). Credibility is updated **in place** in the dict the caller
passes (phase 2 carries it over).

Decisions recorded in docs/decisions.md ("M2 protocol core", "M2 review fixes", "M2 review round 2"): the
disagreement point is the previous round's choice (none in round 1), "not scored" rules, dissent over
buildable alternatives, scheduled events never fire on the final round, a round with scheduled events never
converges early, ``add_constraint`` adds a round only when it arrives after the final round's proposals (at
most once), overrides may name any proposal seen so far, a human choice (a pick on the ``pick_design`` card
or an override) is final and ends the negotiation unless a constraint arrives with it, and ``stop`` stops
the run (no ``DesignDecided``; the returned decision has ``stopped=True``). ``ProposeOut.design_id`` is
honoured through an optional :class:`DesignCatalog` (the agent's compiled design is the proposal when it
matches the stages), and every design the protocol builds is registered there. A round in which every agent
abstained offers the seeds again in the next round, and when it is the final round and nothing was chosen
before, the human picks a seed (``pick_design``) instead of the run falling back to one silently
(docs/decisions.md "M3 review round 2").
"""

from __future__ import annotations

import logging
import math
from collections.abc import Mapping, Sequence
from typing import Any

from pydantic import ValidationError

from app.domain.design import Design, McSummary
from app.domain.errors import CircuitCouncilError, ProtocolError
from app.domain.human import HumanDecision, PickDesignEscalation
from app.domain.negotiation import ChoiceRule, DesignDecision, Dissent, Evaluation, Proposal, RoundResult
from app.domain.requirement import ConstraintPatch, RequirementCard, apply_patch
from app.domain.steps import (
    AgentReaction,
    EvaluateContext,
    ProposeContext,
    ProposeOut,
    ReactContext,
    StageSpec,
)
from app.protocol import bargaining
from app.protocol.common import (
    clamp_credibility,
    design_key,
    error,
    evaluation_from_verdict,
    run_members,
    step_boundary,
)
from app.protocol.credibility import update_phase1
from app.protocol.interfaces import (
    CouncilMember,
    DesignBuilder,
    DesignCatalog,
    EventSink,
    EvidenceStores,
    HumanGate,
    Inbox,
    MonteCarlo,
    NoopInbox,
    NoopRunControl,
    RunControl,
    ScenarioEvent,
)

log = logging.getLogger(__name__)
PHASE = "design"
#: ``Proposal.agent`` of a seeded design put on the table by the protocol (SPEC 11 "not attributed to any agent")
SEED_AGENT = "seed"
DEFAULT_MAX_ROUNDS = 4
DEFAULT_MC_SAMPLES = 50


class _Stop(Exception):
    """The human asked to stop the run (inbox ``stop``, or ``stop`` on the pick_design card)."""


def _patch_of(payload: Mapping[str, Any]) -> dict[str, Any]:
    """The constraint patch inside a human decision: ``{"patch": {...}, "text": ...}`` or the flat form."""
    patch = payload.get("patch")
    if isinstance(patch, dict):
        return dict(patch)
    return {k: v for k, v in payload.items() if k != "text"}


def _requirement_key(requirement: RequirementCard) -> str:
    return requirement.model_dump_json(exclude={"id", "created_at"})


def _close(a: float, b: float) -> bool:
    return math.isclose(float(a), float(b), rel_tol=1e-9, abs_tol=1e-15)


def design_matches_specs(design: Design, stages: Sequence[StageSpec]) -> bool:
    """True when ``design`` is what ``stages`` describe: same stage ids, templates and params in order, and
    every component override in the specs equals the design's value. Used to accept the compiled design an
    agent names in ``ProposeOut.design_id`` instead of rebuilding it under a new id."""
    if not design.is_compiled or len(design.stages) != len(stages):
        return False
    for inst, spec in zip(design.stages, stages, strict=True):
        if inst.stage_id != spec.stage_id or inst.template != spec.template:
            return False
        if set(inst.params) != set(spec.params) or not all(_close(inst.params[k], v) for k, v in spec.params.items()):
            return False
        values = {c.role: c.value for c in inst.components}
        for role, value in (spec.components or {}).items():
            if role not in values or not _close(values[role], value):
                return False
    return True


class Phase1:
    """One negotiation. Use :func:`run_phase1`; the class only keeps the round loop readable."""

    def __init__(
        self,
        requirement: RequirementCard,
        members: Sequence[CouncilMember],
        seeds: Sequence[Design],
        sink: EventSink,
        gate: HumanGate,
        *,
        build_design: DesignBuilder,
        monte_carlo: MonteCarlo,
        stores: EvidenceStores,
        scheduled_events: Sequence[ScenarioEvent],
        credibility: dict[str, float],
        max_rounds: int,
        mc_samples: int,
        control: RunControl,
        inbox: Inbox,
        designs: DesignCatalog | None = None,
    ) -> None:
        self.requirement = requirement
        self.members = list(members)
        self.seeds = list(seeds)
        self.designs = designs
        self.sink = sink
        self.gate = gate
        self.build_design = build_design
        self.monte_carlo = monte_carlo
        self.stores = stores
        self.scheduled = list(scheduled_events)
        self.credibility = credibility
        clamp_credibility(self.credibility)
        for member in self.members:
            self.credibility.setdefault(member.role, 1.0)
        self.rounds_allowed = max_rounds
        self.mc_samples = mc_samples
        self.control = control
        self.inbox = inbox
        # loop state
        self.round = 0
        self.round_results: list[RoundResult] = []
        self.chosen: Proposal | None = None
        self.chosen_rule: ChoiceRule = "none"
        self.chosen_dissents: list[Dissent] = []
        self.prev: RoundResult | None = None
        self.prev_scores: bargaining.ScoreMatrix = {}
        self.prev_pareto_keys: set[str] = set()
        self.scores: bargaining.ScoreMatrix = {}
        self.survivors: list[Proposal] = []
        self.seen: dict[str, Proposal] = {}
        self.round_scores: dict[int, bargaining.ScoreMatrix] = {}
        self.round_survivors: dict[int, list[str]] = {}
        self.round_evaluations: dict[int, list[Evaluation]] = {}
        self.reactions: list[AgentReaction] = []
        self.pending_reactions: list[dict[str, Any]] = []
        self.hard_fail_reasons: list[str] = []
        self.pending_override: HumanDecision | None = None
        self.proposed_this_round = False
        self.extended = False
        self.force_round = False
        self.human_final = False
        self.stopped = False
        self.mc_cache: dict[tuple[str, str], McSummary] = {}
        self.mc_summary: McSummary | None = None
        self.mc_key: str | None = None

    # -- driver -------------------------------------------------------------------------------------

    async def run(self) -> DesignDecision:
        self.sink.emit("PhaseStarted", {"phase": PHASE})
        if self.designs is not None:
            for seed in self.seeds:
                self.designs.register(seed)
        try:
            await self._loop()
        except _Stop:
            self.stopped = True
            log.info("phase 1 stopped by the user after round %d", self.round)
        return await self._decide()

    async def _loop(self) -> None:
        while self.round < self.rounds_allowed:
            self.round += 1
            r = self.round
            self.proposed_this_round = False
            await self._boundary()
            proposals = await self._propose(r)
            self.proposed_this_round = True
            evaluations: list[Evaluation] = []
            if proposals:
                await self._boundary()
                evaluations = await self._evaluate(r, proposals)
                await self._boundary()
            self.human_final = False
            result, chosen = await self._resolve(r, proposals, evaluations)
            self.round_results.append(result)
            converged = self._converged(result, chosen)
            self._remember(result)
            if chosen is not None:
                self.chosen, self.chosen_rule, self.chosen_dissents = chosen, result.rule_applied, list(result.dissents)
            if self.stopped:
                raise _Stop
            # human input that arrived during the round: a constraint adds a round, an override waits for
            # the next resolution (or the decision, after the final round); reactions run now
            await self._boundary()
            self.proposed_this_round = False  # from here on, input lands before the next round's proposals
            if self.human_final and not self.force_round:
                # SPEC 11.1: the human chose the design (pick_design card or override); only add_constraint
                # re-enters the loop. Scheduled events after this round do not fire.
                log.info("phase 1 decided by the human in round %d", r)
                break
            if r >= self.rounds_allowed:
                break
            events = [e for e in self.scheduled if e.after_round == r]
            if converged and not events and not self.force_round:
                log.info("phase 1 converged in round %d", r)
                break
            self.force_round = False
            await self._new_information(r, events)

    async def _decide(self) -> DesignDecision:
        if not self.stopped and self.pending_override is not None:
            self._apply_late_override()
        chosen, rule = self.chosen, self.chosen_rule
        dissents: list[Dissent] = []
        if chosen is None:
            if not self.seeds:
                raise ProtocolError("phase 1 ended without a design: nothing survived and there is no seed")
            design, rule = self.seeds[0], "none"
            if not self.stopped:
                vetoed = any(design_key(p.design) == design_key(design) for p in self.seen.values())
                error(
                    self.sink,
                    "phase1.decide",
                    "no proposal survived; falling back to the first seeded design"
                    + (" (the council vetoed it as a proposal: check the veto reasons before building)" if vetoed else ""),
                )
        else:
            design = chosen.design
            dissents = list(self.chosen_dissents)
        if self.stopped:
            # the run is over: no DesignDecided (the fold already marked the run done), nothing to build
            return DesignDecision(
                design=design,
                rule=rule,
                dissents=dissents,
                round_results=self.round_results,
                mc_summary=self.mc_summary if self.mc_key == design_key(design) else None,
                requirement=self.requirement,
                stopped=True,
            )
        if self.mc_summary is None or self.mc_key != design_key(design):
            self.mc_summary = await self._mc(design)
            self.mc_key = design_key(design)
        decision = DesignDecision(
            design=design,
            rule=rule,
            dissents=dissents,
            round_results=self.round_results,
            mc_summary=self.mc_summary,
            requirement=self.requirement,
        )
        self.sink.emit("DesignDecided", {"decision": decision})
        return decision

    async def _mc(self, design: Design) -> McSummary:
        """Monte Carlo under the current card, cached by structure + card."""
        key = (design_key(design), _requirement_key(self.requirement))
        if key not in self.mc_cache:
            self.mc_cache[key] = await self.monte_carlo(design, self.requirement, self.mc_samples)
        return self.mc_cache[key]

    # -- step boundary and the human inbox -----------------------------------------------------------------

    async def _boundary(self) -> None:
        for decision in await step_boundary(self.control, self.inbox):
            await self._apply_inbox(decision)
        await self._flush_reactions()

    async def _flush_reactions(self) -> None:
        pending, self.pending_reactions = self.pending_reactions, []
        for payload in pending:
            await self._react(self.round, payload)

    async def _apply_inbox(self, decision: HumanDecision) -> None:
        kind = decision.kind
        if kind == "add_constraint":
            self.sink.emit("HumanDecided", {"decision": decision})
            payload = self._apply_constraint(_patch_of(decision.payload), "constraint", str(decision.payload.get("text", "")))
            if payload is not None:
                if self.proposed_this_round:
                    # this round's proposals were made under the old card: the council gets one under the new
                    self._extend_round(self.round)
                self.pending_reactions.append(payload)
        elif kind in ("override", "pick_design"):
            self.pending_override = decision
        elif kind == "stop":
            self.sink.emit("HumanDecided", {"decision": decision})
            raise _Stop
        else:
            error(self.sink, "phase1.inbox", f"ignored human decision {kind!r}: no escalation is pending", kind=kind)

    def _apply_constraint(self, patch_dict: Mapping[str, Any], kind: str, text: str) -> dict[str, Any] | None:
        """Patch the requirement card and broadcast it (SPEC 13 ``constraint`` / ``part_limit``)."""
        try:
            patch = ConstraintPatch.model_validate(dict(patch_dict))
        except ValidationError as exc:
            first = exc.errors()[0]
            where = ".".join(str(p) for p in first.get("loc", ())) or "patch"
            error(self.sink, f"phase1.{kind}", f"invalid constraint patch ({where}: {first['msg']}); ignored", round=self.round)
            return None
        if patch.is_empty:
            error(self.sink, f"phase1.{kind}", "empty constraint patch; ignored", round=self.round)
            return None
        self.requirement = apply_patch(self.requirement, patch)
        summary = ", ".join(f"{k} = {v}" for k, v in patch.changes().items())
        payload = {
            "kind": kind,
            "round": self.round,
            "text": text or f"Requirement changed: {summary}",
            "data": {"changes": patch.changes()},
            "patch": patch.model_dump(),
            "requirement": self.requirement.model_dump(mode="json"),
        }
        self.sink.emit("NewInformation", payload)
        return payload

    def _extend_round(self, r: int) -> None:
        """Make sure one more round runs (SPEC 11.1: a constraint "re-enters the loop for one more round").
        Inside the round budget that round exists already; after the final round the budget grows by one,
        at most once per negotiation."""
        self.force_round = True
        if r < self.rounds_allowed:
            return
        if self.extended:
            error(self.sink, "phase1.add_constraint", "the loop was already extended once; no further round")
            return
        self.extended = True
        self.rounds_allowed += 1

    # -- PROPOSE / EVALUATE -------------------------------------------------------------------------------

    def _offer_seeds(self, r: int) -> bool:
        """Seeds are offered in round 1 and again in any round after one in which no agent proposed (an outage
        that made every agent abstain must not leave the later rounds with nothing to propose or counter)."""
        return r == 1 or self.prev is None or not any(p.agent != SEED_AGENT for p in self.prev.proposals)

    async def _propose(self, r: int) -> list[Proposal]:
        ctx = ProposeContext(
            requirement=self.requirement,
            round=r,
            seeded_designs=self.seeds if self._offer_seeds(r) else [],
            prior_proposals=self.prev.proposals if self.prev else [],
            evaluations=self.prev.evaluations if self.prev else [],
            previous_round=self.prev,
            reactions=self.reactions,
            hard_fail_reasons=self.hard_fail_reasons,
        )
        outs = await run_members(
            self.members, lambda m: m.propose(ctx), sink=self.sink, control=self.control, where="phase1.propose", round=r
        )
        proposals: list[Proposal] = []
        for member in self.members:
            out = outs.get(member.role)
            if out is None:
                continue
            design = self._agents_design(member.role, out, r)
            if design is None:
                try:
                    design = await self.build_design(out.stages, self.requirement)
                except (CircuitCouncilError, ValueError, LookupError) as exc:
                    # LookupError: design_from_specs raises KeyError for a template name that does not exist
                    error(
                        self.sink,
                        "phase1.build_design",
                        f"{member.role}'s proposal could not be built: {exc}",
                        agent=member.role,
                        round=r,
                    )
                    continue
                if self.designs is not None:
                    self.designs.register(design)
            proposal = Proposal(
                round=r, agent=member.role, design=design, rationale=out.rationale, responding_to=out.responding_to
            )
            self.sink.emit("ProposalSubmitted", {"proposal": proposal})
            proposals.append(proposal)
            self.seen[proposal.id] = proposal
        self.reactions = []
        return proposals

    def _agents_design(self, role: str, out: ProposeOut, r: int) -> Design | None:
        """The compiled design the agent names in ``ProposeOut.design_id`` (the one it simulated), when the
        catalog knows it and it matches the proposed stages; None means "build it from the stages"."""
        if not out.design_id or self.designs is None:
            return None
        try:
            design = self.designs.get(out.design_id)
        except KeyError:
            error(self.sink, "phase1.design_id", f"{role} named unknown design {out.design_id!r}; rebuilt from its stages", agent=role, round=r)
            return None
        if not design_matches_specs(design, out.stages):
            error(
                self.sink,
                "phase1.design_id",
                f"{role}'s design {out.design_id!r} does not match its proposed stages; rebuilt from the stages",
                agent=role,
                round=r,
            )
            return None
        return design

    async def _evaluate(self, r: int, proposals: list[Proposal]) -> list[Evaluation]:
        by_id = {p.id: p for p in proposals}
        own = {p.agent: p.id for p in proposals}
        contexts = {
            m.role: EvaluateContext(
                requirement=self.requirement,
                round=r,
                proposals=proposals,
                own_proposal_id=own.get(m.role),
                hard_fail_reasons=self.hard_fail_reasons,
            )
            for m in self.members
        }
        outs = await run_members(
            self.members,
            lambda m: m.evaluate(contexts[m.role]),
            sink=self.sink,
            control=self.control,
            where="phase1.evaluate",
            round=r,
        )
        evaluations: list[Evaluation] = []
        for member in self.members:
            out = outs.get(member.role)
            if out is None:
                continue
            registry = self.stores(member.role, r)
            for verdict in out.verdicts:
                evaluation = evaluation_from_verdict(
                    self.sink, verdict, member.role, r, by_id, registry, where="phase1.evaluate"
                )
                if evaluation is None:
                    continue
                self.sink.emit("EvaluationSubmitted", {"evaluation": evaluation})
                evaluations.append(evaluation)
        return evaluations

    # -- VETO / PARETO / CHOOSE / DISSENT -------------------------------------------------------------------

    async def _resolve(
        self, r: int, proposals: list[Proposal], evaluations: list[Evaluation]
    ) -> tuple[RoundResult, Proposal | None]:
        if not proposals:
            return await self._resolve_empty(r)
        ids = [p.id for p in proposals]
        by_id = {p.id: p for p in proposals}
        scores_all = bargaining.score_matrix(evaluations, ids)
        vetoes = bargaining.veto(evaluations, ids)
        self.scores = scores_all
        self.hard_fail_reasons = vetoes.broadcast
        self.survivors = [by_id[pid] for pid in vetoes.survivors]
        self.round_scores[r] = scores_all
        self.round_survivors[r] = list(vetoes.survivors)
        self.round_evaluations[r] = list(evaluations)
        rule: ChoiceRule = "none"
        chosen: Proposal | None = None
        pareto: list[str] = []
        override = self._take_override(proposals, r)
        if override is not None:
            chosen, rule = override, "human"
            self.human_final = True
            pareto = bargaining.pareto_front(scores_all, vetoes.survivors)
        elif not vetoes.survivors:
            if r >= self.rounds_allowed:
                picked = await self._escalate_pick(
                    r,
                    ids,
                    scores_all,
                    evaluations,
                    "Every proposal was vetoed in the final round. Pick one to build anyway, or add a constraint.",
                )
                if picked is not None:
                    chosen, rule = by_id[picked], "human"
                    self.human_final = True
        else:
            scores = bargaining.score_matrix(evaluations, vetoes.survivors)
            pareto = bargaining.pareto_front(scores, vetoes.survivors)
            if len(pareto) == 1:
                chosen, rule = by_id[pareto[0]], "dominant"
            else:
                keys = {p.id: design_key(p.design) for p in proposals}
                dominant = bargaining.unique_weak_dominant(scores, pareto, vetoes.survivors, keys)
                if dominant is not None:
                    chosen, rule = by_id[dominant], "dominant"
                else:
                    d = self._disagreement(scores, proposals)
                    top, products = bargaining.nash_choice(scores, pareto, d, self.credibility)
                    chosen, rule = by_id[top], "nash"
                    distinct = bargaining.first_per_design(pareto, keys)
                    if bargaining.tie_within({p: products[p] for p in distinct}):
                        # SPEC 11.1 shows the whole Pareto set (5c says "both"; docs/decisions.md): the two
                        # tied designs come first, by Nash product; a design proposed twice is listed once
                        ordered = sorted(distinct, key=lambda p: -products[p])
                        picked = await self._escalate_pick(
                            r,
                            ordered,
                            scores_all,
                            evaluations,
                            "No dominant design: the top two Nash products are within 3 %.",
                            products,
                        )
                        if picked is not None:
                            chosen, rule = by_id[picked], "human"
                            self.human_final = True
        dissent_list = self._dissents(chosen) if chosen is not None else []
        for dissent in dissent_list:
            self.sink.emit("DissentRecorded", {"dissent": dissent})
        result = RoundResult(
            round=r,
            proposals=proposals,
            evaluations=evaluations,
            pareto_ids=pareto,
            chosen_id=chosen.id if chosen is not None else None,
            rule_applied=rule,
            dissents=dissent_list,
        )
        self.sink.emit("RoundResolved", {"round_result": result, "credibility": dict(self.credibility)})
        return result, chosen

    async def _resolve_empty(self, r: int) -> tuple[RoundResult, Proposal | None]:
        """A round in which every agent abstained (SPEC 11 step 3: nothing survives). In the final round, with no
        design chosen in an earlier round, the human picks among the seeded designs (``pick_design``; SPEC 11
        "if r == R_MAX -> ESCALATE") instead of the run silently building a design nobody negotiated. The seeds
        are put on the card as proposals by ``"seed"`` (``ProposalSubmitted``, so the UI can show them) and are
        offered to the agents again in the next round, if there is one."""
        error(self.sink, "phase1.propose", f"round {r}: no proposals (every agent abstained)", round=r)
        self.scores, self.survivors, self.hard_fail_reasons = {}, [], []
        self.round_scores[r], self.round_survivors[r], self.round_evaluations[r] = {}, [], []
        candidates: list[Proposal] = []
        chosen: Proposal | None = None
        rule: ChoiceRule = "none"
        # a pending override waits for the next resolution or the decision (``_apply_late_override``), as before
        if r >= self.rounds_allowed and self.chosen is None and self.pending_override is None and self.seeds:
            for seed in self.seeds:
                proposal = Proposal(
                    round=r,
                    agent=SEED_AGENT,
                    design=seed,
                    rationale=f"Seeded design {seed.topology_label}: no agent proposed in this round, so it is "
                    "offered as built from the ideal template values (not attributed to any agent).",
                )
                self.sink.emit("ProposalSubmitted", {"proposal": proposal})
                self.seen[proposal.id] = proposal
                candidates.append(proposal)
            by_id = {p.id: p for p in candidates}
            picked = await self._escalate_pick(
                r,
                list(by_id),
                {},
                [],
                "No agent proposed a design in the final round (every agent abstained). Pick a seeded design to "
                "build, add a constraint, or stop.",
            )
            if picked is not None:
                chosen, rule = by_id[picked], "human"
                self.human_final = True
        result = RoundResult(
            round=r, proposals=candidates, evaluations=[], chosen_id=chosen.id if chosen else None, rule_applied=rule
        )
        self.sink.emit("RoundResolved", {"round_result": result, "credibility": dict(self.credibility)})
        return result, chosen

    def _dissents(self, chosen: Proposal) -> list[Dissent]:
        """SPEC 11 step 6 over the buildable alternatives of the chosen proposal's own round: the survivors of
        the veto plus the chosen proposal (a vetoed design is not an alternative; docs/decisions.md)."""
        r = chosen.round
        candidates = list(self.round_survivors.get(r, []))
        if chosen.id not in candidates:
            candidates.append(chosen.id)
        evaluations = self.round_evaluations.get(r, [])
        return bargaining.dissents(bargaining.score_matrix(evaluations, candidates), chosen.id, evaluations)

    def _match_override(self, decision: HumanDecision, proposals: Sequence[Proposal]) -> Proposal | None:
        """The proposal an override names among ``proposals`` (this round) or every proposal seen so far.

        ``{"proposal_id": ...}`` (SPEC 16 ``POST /override``) may name any proposal of the negotiation; when
        it is from an earlier round and this round re-proposed the same design, the re-proposal is chosen,
        else the earlier proposal itself. ``{"agent": ...}`` (scenario ``human_override``) names that agent's
        proposal of this round (its latest one when there is no round in progress)."""
        pid = decision.payload.get("proposal_id")
        agent = decision.payload.get("agent")
        if isinstance(pid, str) and pid:
            match = next((p for p in proposals if p.id == pid), None)
            if match is not None or pid not in self.seen:
                return match
            earlier = self.seen[pid]
            key = design_key(earlier.design)
            return next((p for p in proposals if design_key(p.design) == key), earlier)
        if isinstance(agent, str) and agent:
            pool = proposals or list(self.seen.values())
            return next((p for p in reversed(pool) if p.agent == agent), None)
        return None

    def _take_override(self, proposals: list[Proposal], r: int) -> Proposal | None:
        decision = self.pending_override
        if decision is None:
            return None
        self.pending_override = None
        match = self._match_override(decision, proposals)
        if match is None:
            error(self.sink, "phase1.override", "the override names no proposal of this negotiation; ignored", round=r)
            return None
        self.sink.emit("HumanDecided", {"decision": decision})
        return match

    def _apply_late_override(self) -> None:
        """An override that arrived after the final round's resolution decides the outcome directly."""
        decision = self.pending_override
        self.pending_override = None
        assert decision is not None
        match = self._match_override(decision, [])
        if match is None:
            error(self.sink, "phase1.override", "the override names no proposal of this negotiation; ignored")
            return
        self.sink.emit("HumanDecided", {"decision": decision})
        self.chosen, self.chosen_rule = match, "human"
        self.chosen_dissents = self._dissents(match)
        for dissent in self.chosen_dissents:
            self.sink.emit("DissentRecorded", {"dissent": dissent})

    def _disagreement(self, scores: bargaining.ScoreMatrix, proposals: list[Proposal]) -> dict[str, float]:
        """SPEC 11.5b ``d_a``: the status quo is the previous round's chosen design, scored this round when it
        was re-proposed (vetoed or not), else with the scores of the round it was chosen in. Round 1 has no
        status quo (the reference is the worst score, 0): the "best seeded design" would depend on which seeds
        the agents happened to propose, and ``d`` must not depend on the candidates (docs/decisions.md)."""
        if self.chosen is None:
            return bargaining.disagreement_point(scores, None)
        key = design_key(self.chosen.design)
        again = next((p for p in proposals if design_key(p.design) == key), None)
        if again is not None:
            source, sq_id = self.scores, again.id
        else:
            source, sq_id = self.round_scores.get(self.chosen.round, {}), self.chosen.id
        matrix = {
            agent: {**row, sq_id: source[agent][sq_id]} if sq_id in source.get(agent, {}) else dict(row)
            for agent, row in scores.items()
        }
        return bargaining.disagreement_point(matrix, sq_id)

    async def _escalate_pick(
        self,
        r: int,
        candidate_ids: Sequence[str],
        scores: bargaining.ScoreMatrix,
        evaluations: list[Evaluation],
        text: str,
        products: Mapping[str, float] | None = None,
    ) -> str | None:
        """SPEC 11.1 ``pick_design``: returns the proposal the human picked (final: the caller ends the
        negotiation), or None (keep the protocol's choice). ``add_constraint`` re-enters the loop for one more
        round; ``stop`` stops the run after this round."""
        stances: dict[str, dict[str, str]] = {}
        for e in evaluations:
            stances.setdefault(e.agent, {})[e.proposal_id] = e.argument
        payload = PickDesignEscalation(
            round=r, pareto_ids=list(candidate_ids), scores=scores, stances=stances, text=text
        ).model_dump()
        if products is not None:
            payload["nash_products"] = dict(products)
        escalation = self.sink.emit("Escalated", {"kind": "pick_design", "payload": payload})
        decision = await self.gate.ask("pick_design", payload)
        self.sink.emit("HumanDecided", {"decision": decision, "escalation_seq": escalation.seq})
        if decision.kind in ("pick_design", "override"):
            pid = decision.payload.get("proposal_id")
            if pid in candidate_ids:
                return pid
            error(self.sink, "phase1.pick_design", f"human picked unknown proposal {pid!r}; keeping the protocol's choice", round=r)
            return None
        if decision.kind == "add_constraint":
            payload = self._apply_constraint(_patch_of(decision.payload), "constraint", str(decision.payload.get("text", "")))
            if payload is not None:
                self._extend_round(r)
                self.pending_reactions.append(payload)
            return None
        if decision.kind == "stop":
            self.stopped = True
        return None

    # -- CONVERGE -----------------------------------------------------------------------------------------

    def _converged(self, result: RoundResult, chosen: Proposal | None) -> bool:
        if chosen is None or self.chosen is None:
            return False
        if design_key(chosen.design) != design_key(self.chosen.design):
            return False
        by_id = {p.id: p for p in result.proposals}
        keys = {design_key(by_id[pid].design) for pid in result.pareto_ids}
        return keys == self.prev_pareto_keys

    def _remember(self, result: RoundResult) -> None:
        self.prev = result
        self.prev_scores = self.scores
        by_id = {p.id: p for p in result.proposals}
        self.prev_pareto_keys = {design_key(by_id[pid].design) for pid in result.pareto_ids}

    # -- NEW INFO -----------------------------------------------------------------------------------------

    async def _new_information(self, r: int, events: Sequence[ScenarioEvent]) -> None:
        for event in events:
            await self._boundary()
            kind = event.kind
            if kind == "monte_carlo":
                await self._monte_carlo_event(r, event)
            elif kind in ("constraint", "part_limit"):
                payload = self._apply_constraint(dict(event.payload), kind, event.text)
                if payload is not None:
                    await self._react(r, payload)
            elif kind == "scope_capture":
                payload = {"kind": kind, "round": r, "text": event.text or "Scope capture", "data": dict(event.payload)}
                self.sink.emit("NewInformation", payload)
                await self._react(r, payload)
            elif kind == "human_override":
                self.pending_override = HumanDecision(
                    kind="override", payload=dict(event.payload), note=event.text or "scenario override"
                )
                payload = {"kind": kind, "round": r, "text": event.text or "Scripted override", "data": dict(event.payload)}
                self.sink.emit("NewInformation", payload)
                await self._react(r, payload)
            else:
                error(self.sink, "phase1.new_information", f"unknown scheduled event kind {kind!r}; ignored", round=r)

    async def _monte_carlo_event(self, r: int, event: ScenarioEvent) -> None:
        """SPEC 11 step 8 + 11.3: Monte Carlo on the chosen design and on every proposal of the round (vetoed
        ones included, cached by structure) so each agent's score ordering is compared with the yield
        ordering of every proposal it scored; broadcast, then reactions."""
        target = self.chosen
        if target is None:
            error(self.sink, "phase1.monte_carlo", "no chosen design to run Monte Carlo on; event skipped", round=r)
            return
        yields: dict[str, float] = {}
        for proposal in self.prev.proposals if self.prev else []:
            yields[proposal.id] = (await self._mc(proposal.design)).yield_
        summary = await self._mc(target.design)
        yields.setdefault(target.id, summary.yield_)
        self.mc_summary, self.mc_key = summary, design_key(target.design)
        before = dict(self.credibility)
        scored = {a: {pid: s for pid, s in row.items() if pid in yields} for a, row in self.scores.items()}
        self.credibility.update(update_phase1(self.credibility, scored, yields))
        payload = {
            "kind": "monte_carlo",
            "round": r,
            "text": event.text
            or f"Monte Carlo on {target.design.topology_label}: {summary.yield_:.0%} of {summary.n} boards pass",
            "data": {
                "mc_summary": summary.model_dump(mode="json"),
                "proposal_id": target.id,
                "design_id": target.design.id,
                "mc_yield_by_proposal": yields,
                "credibility_before": before,
                "credibility_after": dict(self.credibility),
            },
        }
        self.sink.emit("NewInformation", payload)
        await self._react(r, payload)

    async def _react(self, r: int, payload: dict[str, Any]) -> None:
        current = self.chosen.design if self.chosen is not None else None
        proposals = self.prev.proposals if self.prev else []
        evaluations = self.prev.evaluations if self.prev else []
        contexts = {
            m.role: ReactContext(
                requirement=self.requirement,
                round=r,
                new_information=payload,
                current_choice=current,
                proposals=proposals,
                own_evaluations=[e for e in evaluations if e.agent == m.role],
            )
            for m in self.members
        }
        outs = await run_members(
            self.members, lambda m: m.react(contexts[m.role]), sink=self.sink, control=self.control, where="phase1.react", round=r
        )
        for role, out in outs.items():
            self.sink.emit("AgentReacted", {"agent": role, "round": r, "reaction": out})
            self.reactions.append(AgentReaction(agent=role, round=r, reaction=out))


async def run_phase1(
    requirement: RequirementCard,
    members: Sequence[CouncilMember],
    seeds: Sequence[Design],
    sink: EventSink,
    gate: HumanGate,
    *,
    build_design: DesignBuilder,
    monte_carlo: MonteCarlo,
    stores: EvidenceStores,
    scheduled_events: Sequence[ScenarioEvent] = (),
    credibility: dict[str, float] | None = None,
    max_rounds: int = DEFAULT_MAX_ROUNDS,
    mc_samples: int = DEFAULT_MC_SAMPLES,
    control: RunControl | None = None,
    inbox: Inbox | None = None,
    designs: DesignCatalog | None = None,
) -> DesignDecision:
    """Run the SPEC 11 negotiation and return the :class:`DesignDecision` (also emitted as ``DesignDecided``).

    ``decision.requirement`` is the card as amended by constraint events: phase 2, acceptance and the build
    sheet must use it. ``decision.stopped`` means the human stopped the run: nothing was decided, no
    ``DesignDecided`` was emitted and the caller should not continue. ``credibility`` is clamped and updated
    in place (missing roles start at 1.0) so the caller can hand it to phase 2. ``designs`` (the tool
    surface's design registry) lets an agent's ``ProposeOut.design_id`` be the proposal and learns every
    design the protocol builds.
    """
    phase = Phase1(
        requirement,
        members,
        seeds,
        sink,
        gate,
        build_design=build_design,
        monte_carlo=monte_carlo,
        stores=stores,
        scheduled_events=scheduled_events,
        credibility=credibility if credibility is not None else {},
        max_rounds=max_rounds,
        mc_samples=mc_samples,
        control=control if control is not None else NoopRunControl(),
        inbox=inbox if inbox is not None else NoopInbox(),
        designs=designs,
    )
    return await phase.run()
