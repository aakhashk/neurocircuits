"""Phase 2: bench debug (SPEC 12.2-12.5). Deterministic; sims and the bench are injected.

Per step: probe menu (``probe_nodes x stimulus menu`` minus probes taken or unreachable) -> predictions per
(hypothesis, stimulus) through the :data:`BatchPredictor` (cached; one call returns every node; the SPEC 12.3
bench noise is added here, once) -> EIG per probe (``ProbeOptionsComputed``, common random numbers per step) ->
bids (``BidSubmitted``) -> selection by :func:`rank_probes` -> ``ProbeRequested`` -> ``Bench.measure`` (an
unreachable probe falls through to the next one of the same ranking, no new bids) ->
``MeasurementRecorded`` -> Bayesian update (``BeliefUpdated``) -> agent updates (``AgentUpdated``,
withdrawals and new hypotheses, which are scored on the readings already taken) -> credibility (SPEC 12.4).

Stopping rules (SPEC 12.5) are checked at the top of every step: ``Diagnosed`` (needs evidence: at least one
reading or a physical check by the human, never priors alone), unmodeled (``h0`` leads), unidentifiable
(best remaining EIG below :data:`MIN_EIG_BITS` while nothing has reached the threshold), budget (its own
``budget`` escalation). Every escalation goes through the :class:`HumanGate`; ``stop`` ends the phase with
that status, ``continue`` keeps going.

Decisions recorded in docs/decisions.md: ``h0`` is the nominal prediction floored at a broad "unexplained"
density (readings far from every modelled fault flow to it); a hypothesis whose sim fails is uninformative for
that probe; one that cannot be modelled on the design (location absent, or a mutation that does not fit its
location) is withdrawn; the acceptance readings that started the phase are step-0 evidence and are off the
probe menu; a probe whose result is empty or unconfirmed (SPEC 18) does not count and is asked once more, then
taken off the menu; a hypothesis the human refuted cannot come back; a co-proposer's withdrawal only drops
its own support.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Mapping, Sequence
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, Field, ValidationError

from app.domain.debug import (
    H0_ID,
    BeliefState,
    Hypothesis,
    ProbeOption,
    ProbeRequest,
    ProbeResult,
    make_probe_key,
    normalize_probe_key,
    stimulus_menu,
)
from app.domain.design import Design, Prediction, Stimulus
from app.domain.errors import FaultNotApplicable, ProbeUnreachable, SimError
from app.domain.human import (
    BudgetEscalation,
    HumanDecision,
    PhysicalCheck,
    ProbeUnreachableEscalation,
    UnidentifiableEscalation,
    UnmodeledEscalation,
)
from app.domain.requirement import RequirementCard
from app.domain.steps import (
    BidContext,
    EigRow,
    FixAttempt,
    HypothesisSpec,
    HypothesizeContext,
    Mismatch,
    ProbeHistoryEntry,
    UpdateContext,
)
from app.protocol import information as info
from app.protocol.acceptance import AcceptanceResult
from app.protocol.common import (
    clamp_credibility,
    error,
    finite_result,
    probe_instructions,
    record_result,
    run_members,
    step_boundary,
)
from app.protocol.credibility import update_phase2
from app.protocol.interfaces import (
    BatchPredictor,
    Bench,
    CouncilMember,
    EventSink,
    HumanGate,
    Inbox,
    NoopInbox,
    NoopRunControl,
    RunControl,
)

log = logging.getLogger(__name__)
PHASE = "debug"
#: SPEC 12.5: posterior that ends the search
DIAGNOSIS_THRESHOLD = 0.85
#: SPEC 12.5: best remaining EIG below this means the probes left cannot separate the leaders
MIN_EIG_BITS = 0.05
#: SPEC 12.5: default probe budget
DEFAULT_MAX_PROBES = 8
#: mass of the broad "unexplained" floor under h0's nominal Gaussian (docs/decisions.md): a nominal reading
#: costs h0 nothing against a fault that predicts the same, a reading far from every hypothesis flows to it
H0_OUTLIER_WEIGHT = 0.1
#: SPEC 12.4: a hypothesis added mid-debug starts at this fraction of the smallest ``prior`` among the
#: surviving hypotheses (docs/decisions.md), before it is scored on the readings already taken
NEW_HYPOTHESIS_FRACTION = 0.5
#: a probe whose result comes back with no reading (or unconfirmed) is asked this many more times, then taken
#: off the menu; it never counts against the probe budget
BLANK_RETRIES = 1
_UNITS = {"R": "ohm", "C": "F", "D": ""}

DebugStatus = Literal["diagnosed", "unmodeled", "unidentifiable", "budget", "stopped"]


class DebugOutcome(BaseModel):
    """What phase 2 ended with. ``probes`` is the full history; ``credibility`` the values to carry forward."""

    status: DebugStatus
    leading_hypothesis: Hypothesis | None = None
    hypotheses: list[Hypothesis] = Field(default_factory=list)
    beliefs: list[BeliefState] = Field(default_factory=list)
    probes: list[ProbeHistoryEntry] = Field(default_factory=list)
    acceptance: list[ProbeHistoryEntry] = Field(
        default_factory=list, description="acceptance readings used as step-0 evidence (not counted as probes)"
    )
    credibility: dict[str, float] = Field(default_factory=dict)

    @property
    def probes_used(self) -> int:
        return len(self.probes)


class _Stop(Exception):
    """The human asked to stop (inbox ``stop``)."""


def _fmt_value(value: float, kind: str) -> str:
    return f"{value:.3g} {_UNITS.get(kind, '')}".strip()


def _unusable(result: ProbeResult) -> str | None:
    """Why a bench result cannot count, or None: SPEC 18 needs the user's Confirm click, and a result with no
    finite reading carries nothing."""
    if not result.confirmed_by_user:
        return "the reading was not confirmed"
    readings = [v for v in (result.vpp, result.dc) if v is not None and math.isfinite(v)]
    if not readings:
        return "no reading was entered"
    return None


class Phase2:
    """One debug session. Use :func:`run_phase2`; the class only keeps the step loop readable."""

    def __init__(
        self,
        requirement: RequirementCard,
        design: Design,
        members: Sequence[CouncilMember],
        sink: EventSink,
        gate: HumanGate,
        *,
        predictor: BatchPredictor,
        bench: Bench,
        base_rates: Mapping[str, float],
        credibility: dict[str, float],
        mismatches: Sequence[Mismatch],
        pin_hints: Mapping[str, str] | None,
        max_probes: int,
        control: RunControl,
        inbox: Inbox,
        seed: int,
        n_eig_samples: int,
        prior_attempts: Sequence[FixAttempt],
        acceptance: AcceptanceResult | None,
        acceptance_as_evidence: bool = True,
    ) -> None:
        self.requirement = requirement
        self.design = design
        self.members = list(members)
        self.sink = sink
        self.gate = gate
        self.predictor = predictor
        self.bench = bench
        self.base_rates = dict(base_rates)
        self.credibility = credibility
        clamp_credibility(self.credibility)
        for member in self.members:
            self.credibility.setdefault(member.role, 1.0)
        self.mismatches = list(mismatches) or (list(acceptance.mismatches) if acceptance is not None else [])
        self.acceptance = acceptance
        self.acceptance_as_evidence = acceptance_as_evidence
        self.pin_hints = dict(pin_hints or {})
        self.max_probes = max_probes
        self.control = control
        self.inbox = inbox
        self.seed = seed
        self.n_eig_samples = n_eig_samples
        self.prior_attempts = list(prior_attempts)
        self.catch_all = info.CatchAll(hypothesis_id=H0_ID, weight=H0_OUTLIER_WEIGHT, range_v=max(requirement.supply_v, 1.0))
        sig = requirement.input_signal
        self.amp_min, self.amp_max = sig.amp_min_a, sig.amp_max_a
        self.stimuli: list[tuple[str, Stimulus | None]] = [
            (self._skey(stim), stim) for stim in stimulus_menu(self.amp_min, self.amp_max)
        ]
        # state
        self.hyps: dict[str, Hypothesis] = {}
        self.proposers: dict[str, list[str]] = {}
        self.post: dict[str, float] = {}
        self.beliefs: list[BeliefState] = []
        self.history: list[ProbeHistoryEntry] = []
        self.acceptance_entries: list[ProbeHistoryEntry] = []
        self.taken: set[str] = set()
        self.removed: set[str] = set()
        self.cache: dict[tuple[str, str], dict[str, Prediction]] = {}
        self.acknowledged: dict[str, int] = {}
        self.human_evidence = False
        #: hypotheses the human refuted with a physical check, and ones that cannot be modelled on the design:
        #: neither may come back when an agent proposes them again
        self.refuted: set[str] = set()
        self.not_modellable: set[str] = set()

    # -- driver -------------------------------------------------------------------------------------

    async def run(self) -> DebugOutcome:
        self.sink.emit("PhaseStarted", {"phase": PHASE})
        try:
            await self._boundary()
            await self._hypothesize(initial=True)
            self._emit_belief(0)
            if self.acceptance is not None:
                await self._seed_acceptance(self.acceptance)
            while True:
                await self._boundary()
                outcome = await self._step()
                if outcome is not None:
                    return outcome
        except _Stop:
            log.info("phase 2 stopped by the user after %d probes", len(self.history))
            return self._outcome("stopped")

    async def _step(self) -> DebugOutcome | None:
        step = len(self.history) + 1
        leader, p_lead = self._leader()
        has_evidence = bool(self.history) or bool(self.acceptance_entries) or self.human_evidence
        if p_lead >= DIAGNOSIS_THRESHOLD and leader != H0_ID and has_evidence:
            self.hyps[leader].status = "diagnosed"
            self.sink.emit("Diagnosed", {"hypothesis_id": leader, "posterior": p_lead})
            return self._outcome("diagnosed")
        if leader == H0_ID and p_lead >= DIAGNOSIS_THRESHOLD and self._fresh("unmodeled"):
            if not await self._escalate_unmodeled(step):
                return self._outcome("unmodeled")
            return None
        if len(self.history) >= self.max_probes:
            if not await self._escalate_budget(step):
                return self._outcome("budget")
            return None
        menu = self._menu()
        if not menu:
            proceed, changed = await self._escalate_unidentifiable(step, None, "No probes are left to take.")
            if proceed and changed:
                return None
            return self._outcome("unidentifiable")
        if await self._ensure_predictions():
            return None  # hypotheses were withdrawn: re-check the stopping rules first
        rows, per_probe = self._eig_table(menu, step)
        self.sink.emit("ProbeOptionsComputed", {"step": step, "options": rows})
        best = rows[0].eig_bits
        if best < MIN_EIG_BITS and p_lead < DIAGNOSIS_THRESHOLD and self._fresh("unidentifiable"):
            proceed, changed = await self._escalate_unidentifiable(
                step, best, "The remaining probes cannot separate the leading hypotheses."
            )
            if not proceed:
                return self._outcome("unidentifiable")
            if changed:
                return None
        bids = await self._bid(step, rows)
        ranking = info.rank_probes(rows, bids, self.credibility)
        measured = await self._measure_first_reachable(step, ranking, menu, rows, per_probe, bids)
        if measured is None:
            return None  # every ranked probe was unreachable: the next step sees the smaller menu
        request, result, predictions = measured
        before = self.beliefs[-1]
        self._update_posterior(predictions, result)
        after = self._emit_belief(step)
        self.history.append(ProbeHistoryEntry(request=request, result=result, belief_after=after))
        await self._agent_updates(step, request, result, before, after)
        return None

    async def _measure_first_reachable(
        self,
        step: int,
        ranking: Sequence[str],
        menu: Mapping[str, tuple[str, Stimulus | None]],
        rows: Sequence[EigRow],
        per_probe: Mapping[str, dict[str, Prediction]],
        bids: Mapping[str, str],
    ) -> tuple[ProbeRequest, ProbeResult, dict[str, Prediction]] | None:
        """Request the best-ranked probe; when the bench cannot reach it, fall through to the next one of the
        same ranking (no new EIG table, no new bids). A result with no reading, or one the user did not
        confirm (SPEC 18), does not count: the probe is asked again :data:`BLANK_RETRIES` times, then taken
        off the menu like an unreachable one. ``None`` when every ranked probe is out of reach."""
        eig = {row.probe_key: row.eig_bits for row in rows}
        for index, key in enumerate(ranking):
            if key in self.removed:
                continue
            node, stimulus = menu[key]
            predictions = per_probe[key]
            for attempt in range(BLANK_RETRIES + 1):
                request = ProbeRequest(
                    option=ProbeOption(node=node, stimulus=stimulus, predictions=predictions, expected_info_gain_bits=eig[key]),
                    bidders=[agent for agent, k in bids.items() if k == key],
                    instructions=probe_instructions(node, stimulus, self.requirement, self.pin_hints.get(node, node)),
                    step=step,
                )
                self.sink.emit("ProbeRequested", {"probe_request": request})
                try:
                    result = await self.bench.measure(request)
                except ProbeUnreachable as exc:
                    self._unreachable(step, ranking, index, key, node, request, exc)
                    break
                result = finite_result(self.sink, result, "phase2.measure", step=step)
                problem = _unusable(result)
                if problem is None:
                    record_result(self.sink, request, result)
                    self.taken.add(key)
                    return request, result, predictions
                last = attempt == BLANK_RETRIES
                error(
                    self.sink,
                    "phase2.measure",
                    f"{problem} for {key}; it does not count as a probe and "
                    + ("is taken off the menu" if last else "is asked again"),
                    step=step,
                    probe_key=key,
                )
                if last:
                    self.removed.add(key)
        return None

    def _unreachable(
        self, step: int, ranking: Sequence[str], index: int, key: str, node: str, request: ProbeRequest, exc: ProbeUnreachable
    ) -> None:
        whole_node = "@" not in (exc.probe_key or "")
        self._remove(node if whole_node else key, whole_node)
        alternatives = [k for k in ranking[index + 1 :] if k not in self.removed][:3]
        payload = ProbeUnreachableEscalation(
            step=step,
            request_id=request.id,
            probe_key=key,
            node=node,
            reason=exc.reason or str(exc),
            alternatives=alternatives,
            text=(f"{node} cannot be reached on this board" if whole_node else f"{key} cannot be measured on this board")
            + "; the next best probe is offered.",
        ).model_dump()
        self.sink.emit(
            "HumanDecided",
            {"decision": HumanDecision(kind="probe_unreachable", payload=payload, note=exc.reason or str(exc))},
        )

    async def _seed_acceptance(self, acceptance: AcceptanceResult) -> None:
        """SPEC 12.3 "minus probes already taken": the acceptance readings that started phase 2 were read on
        this very board, so each is step-0 evidence (Bayes update with the predictions at that probe; one
        ``BeliefUpdated`` at step 0 afterwards) and its probe is off the menu. They do not count against the
        probe budget and do not move credibility (no agent bid for them). Unconfirmed or empty results are
        skipped (SPEC 18). With ``acceptance_as_evidence=False`` (scenario ``phase2.acceptance_as_evidence``,
        docs/decisions.md) the confirmed probes only leave the menu: the debug starts from the priors and every
        bit of evidence comes from a probe the council bid for."""
        for request in acceptance.probes:
            result = acceptance.results.get(request.id)
            if result is None or _unusable(result) is not None:
                continue
            option = request.option
            if not self.acceptance_as_evidence:
                try:
                    self.taken.add(self._key(option.node, option.stimulus))
                except ValueError:  # an amplitude this card's menu does not have: nothing to take off the menu
                    pass
                continue
            skey = self._skey(option.stimulus)
            predictions: dict[str, Prediction] = {}
            for h in self._active():
                table = await self._predict(h.id, skey, option.stimulus)
                if table and option.node in table:
                    predictions[h.id] = table[option.node]
            self._renormalize()
            self._update_posterior(predictions, result)
            belief = BeliefState(
                posteriors=dict(self.post), entropy_bits=info.entropy_bits(self._posterior_active()), step=0
            )
            entry_request = request.model_copy(update={"option": option.model_copy(update={"predictions": predictions})})
            self.acceptance_entries.append(ProbeHistoryEntry(request=entry_request, result=result, belief_after=belief))
            try:
                self.taken.add(self._key(option.node, option.stimulus))
            except ValueError:  # an amplitude this card's menu does not have: nothing to take off the menu
                pass
        if self.acceptance_entries:
            self._emit_belief(0)

    # -- bookkeeping ----------------------------------------------------------------------------------------

    def _skey(self, stimulus: Stimulus | None) -> str:
        return make_probe_key("x", stimulus, self.amp_min, self.amp_max).split("@", 1)[1]

    def _key(self, node: str, stimulus: Stimulus | None) -> str:
        return make_probe_key(node, stimulus, self.amp_min, self.amp_max)

    def _remove(self, target: str, whole_node: bool) -> None:
        """Take a probe (or every probe of a node) off the menu."""
        if not whole_node:
            self.removed.add(target)
            return
        for _, stimulus in self.stimuli:
            self.removed.add(self._key(target, stimulus))

    def _active(self) -> list[Hypothesis]:
        """Hypotheses still in play: ``active`` and (at the very end) the ``diagnosed`` one."""
        return [h for h in self.hyps.values() if h.status != "withdrawn"]

    def _posterior_active(self) -> dict[str, float]:
        return {h.id: self.post.get(h.id, 0.0) for h in self._active()}

    def _leader(self) -> tuple[str, float]:
        active = self._posterior_active()
        if not active:
            return H0_ID, 0.0
        leader = max(active, key=lambda hid: active[hid])
        return leader, active[leader]

    def _fresh(self, what: str) -> bool:
        """True unless this escalation was already raised with the same number of probes taken."""
        return self.acknowledged.get(what) != len(self.history)

    def _acknowledge(self, what: str) -> None:
        self.acknowledged[what] = len(self.history)

    def _renormalize(self) -> None:
        active = self._active()
        for h in self.hyps.values():
            if h.status == "withdrawn":
                self.post[h.id] = 0.0
        broken = [h.id for h in active if not math.isfinite(self.post.get(h.id, 0.0))]
        if broken:
            error(self.sink, "phase2.beliefs", f"non-finite posterior for {', '.join(broken)}; reset to 0")
            for hid in broken:
                self.post[hid] = 0.0
        total = sum(self.post.get(h.id, 0.0) for h in active)
        if total > 0.0:
            for h in active:
                self.post[h.id] = self.post.get(h.id, 0.0) / total
        elif active:
            for h in active:
                self.post[h.id] = 1.0 / len(active)

    def _emit_belief(self, step: int) -> BeliefState:
        belief = BeliefState(
            posteriors=dict(self.post), entropy_bits=info.entropy_bits(self._posterior_active()), step=step
        )
        self.sink.emit("BeliefUpdated", {"belief": belief})
        self.beliefs.append(belief)
        return belief

    def _outcome(self, status: DebugStatus) -> DebugOutcome:
        leader, _ = self._leader()
        return DebugOutcome(
            status=status,
            leading_hypothesis=self.hyps.get(leader),
            hypotheses=list(self.hyps.values()),
            beliefs=self.beliefs,
            probes=self.history,
            acceptance=self.acceptance_entries,
            credibility=dict(self.credibility),
        )

    def _menu(self) -> dict[str, tuple[str, Stimulus | None]]:
        menu: dict[str, tuple[str, Stimulus | None]] = {}
        for node in self.design.probe_nodes:
            for _, stimulus in self.stimuli:
                key = self._key(node, stimulus)
                if key in self.taken or key in self.removed:
                    continue
                menu[key] = (node, stimulus)
        return menu

    # -- step boundary and the human inbox -----------------------------------------------------------------

    async def _boundary(self) -> None:
        for decision in await step_boundary(self.control, self.inbox):
            await self._apply_inbox(decision)

    async def _apply_inbox(self, decision: HumanDecision) -> None:
        kind = decision.kind
        if kind == "stop":
            self.sink.emit("HumanDecided", {"decision": decision})
            raise _Stop
        if kind == "probe_unreachable":
            self.sink.emit("HumanDecided", {"decision": decision})
            self._inbox_unreachable(decision.payload)
            return
        if isinstance(decision.payload.get("hypothesis"), dict):
            self.sink.emit("HumanDecided", {"decision": decision})
            if await self._human_hypothesis(decision):
                self._emit_belief(len(self.history))
            return
        error(self.sink, "phase2.inbox", f"ignored human decision {kind!r}: no escalation is pending", kind=kind)

    def _inbox_unreachable(self, payload: Mapping[str, Any]) -> None:
        """``{"probe_key": "bpf3_out@2000Hz/max"}`` (any spelling) removes that probe, ``{"node": "bpf3_out"}``
        every probe of the node."""
        node = payload.get("node")
        if isinstance(node, str) and node.strip():
            self._remove(node.strip().lower(), whole_node=True)
            return
        key = payload.get("probe_key")
        if not isinstance(key, str) or not key.strip():
            error(self.sink, "phase2.inbox", "probe_unreachable names no probe_key or node; ignored")
            return
        try:
            self.removed.add(normalize_probe_key(key, self.amp_min, self.amp_max))
        except ValueError as exc:
            error(self.sink, "phase2.inbox", f"probe_unreachable: {exc}; ignored")

    async def _ask(self, kind: str, payload: dict[str, Any]) -> HumanDecision:
        escalation = self.sink.emit("Escalated", {"kind": kind, "payload": payload})
        decision = await self.gate.ask(kind, payload)  # type: ignore[arg-type]
        self.sink.emit("HumanDecided", {"decision": decision, "escalation_seq": escalation.seq})
        return decision

    # -- hypotheses (SPEC 12.2) -----------------------------------------------------------------------------

    async def _hypothesize(self, initial: bool) -> list[Hypothesis]:
        step = len(self.history)
        ctx = HypothesizeContext(
            requirement=self.requirement,
            design=self.design,
            mismatches=self.mismatches,
            probe_history=self.history,
            # every hypothesis with its status: agents see what was withdrawn or refuted and do not repeat it
            existing_hypotheses=[] if initial else list(self.hyps.values()),
            beliefs=self.beliefs[-1] if self.beliefs else None,
            prior_attempts=self.prior_attempts,
        )
        outs = await run_members(
            self.members, lambda m: m.hypothesize(ctx), sink=self.sink, control=self.control, where="phase2.hypothesize", step=step
        )
        specs = [(m.role, spec) for m in self.members if m.role in outs for spec in outs[m.role].hypotheses]
        if initial:
            return self._seed_hypotheses(specs)
        return await self._add_hypotheses(specs, step)

    def _seed_hypotheses(self, specs: Sequence[tuple[str, HypothesisSpec]]) -> list[Hypothesis]:
        merged = info.merge_hypotheses(specs, step=0)
        h0 = info.h0_hypothesis()
        hyps = [*merged.new, h0]
        self.proposers = {hid: list(agents) for hid, agents in merged.proposers.items()}
        self.proposers[H0_ID] = ["protocol"]
        self.post = info.priors(hyps, self.credibility, self.base_rates, self.proposers)
        for h in hyps:
            h.prior = self.post[h.id]
            self.hyps[h.id] = h
        self.sink.emit("HypothesisSubmitted", {"hypotheses": hyps})
        return hyps

    async def _add_hypotheses(self, specs: Sequence[tuple[str, HypothesisSpec]], step: int) -> list[Hypothesis]:
        """SPEC 12.4: a new hypothesis starts at half the smallest *prior* among the surviving hypotheses (the
        ``prior`` field, not the current posterior; docs/decisions.md), is then scored on every reading
        already taken (its start mass times the evidence factor of each past reading, the same Bayes update
        the others went through) and the beliefs are renormalized.

        Specs are merged against every hypothesis, withdrawn ones included: re-proposing one the human refuted
        with a physical check, or one that cannot be modelled on this design, is dropped with an ``Error``
        (the human's evidence stands); one its proposers withdrew comes back like a newcomer."""
        merged = info.merge_hypotheses(specs, existing=list(self.hyps.values()), step=step)
        revived: list[Hypothesis] = []
        for hid, agents in merged.proposers.items():
            h = self.hyps.get(hid)
            if h is not None and h.status == "withdrawn":
                if hid in self.refuted or hid in self.not_modellable:
                    why = "refuted by the physical check" if hid in self.refuted else "cannot be modelled on this design"
                    error(
                        self.sink,
                        "phase2.hypothesis",
                        f"{', '.join(agents)} proposed {h.fault_kind} at {h.location} again; dropped: it was {why}",
                        step=step,
                    )
                    continue
                h.status = "active"
                h.step = step
                self.proposers[hid] = list(agents)
                revived.append(h)
                continue
            known = self.proposers.setdefault(hid, [])
            for agent in agents:
                if agent not in known:
                    known.append(agent)
        fresh = [*merged.new, *revived]
        if not fresh:
            return []
        fresh_ids = {n.id for n in fresh}
        surviving = [h.prior for h in self._active() if h.prior > 0.0 and h.id not in fresh_ids]
        start = NEW_HYPOTHESIS_FRACTION * min(surviving) if surviving else 1.0
        added: list[Hypothesis] = []
        for h in fresh:
            self.hyps[h.id] = h
            h.prior = min(1.0, start)
            factor = await self._history_factor(h)
            if h.status == "withdrawn":  # not modellable on this design (an Error says so)
                continue
            self.post[h.id] = start * factor
            added.append(h)
        self._renormalize()
        # every new hypothesis is recorded, the unmodellable ones with status "withdrawn"
        self.sink.emit("HypothesisSubmitted", {"hypotheses": fresh})
        return added

    async def _history_factor(self, h: Hypothesis) -> float:
        """Product over the probe history of :func:`information.evidence_factor` for ``h``: how much better
        (or worse) ``h`` explains the readings already taken than the beliefs held when each was taken."""
        factor = 1.0
        previous = self.beliefs[0].posteriors if self.beliefs else {}
        for entry in [*self.acceptance_entries, *self.history]:
            option = entry.request.option
            table = await self._predict(h.id, self._skey(option.stimulus), option.stimulus)
            if h.status == "withdrawn":
                return 0.0
            factor *= info.evidence_factor(
                previous, option.predictions, (table or {}).get(option.node), entry.result.vpp, entry.result.dc, self.catch_all
            )
            if entry.belief_after is not None:
                previous = entry.belief_after.posteriors
        return factor

    async def _human_hypothesis(self, decision: HumanDecision) -> bool:
        raw = decision.payload.get("hypothesis")
        if not isinstance(raw, dict):
            return False
        try:
            spec = HypothesisSpec.model_validate(raw)
        except ValidationError as exc:
            error(self.sink, "phase2.hypothesis", f"the suggested hypothesis is not valid: {exc.errors()[0]['msg']}")
            return False
        return bool(await self._add_hypotheses([("user", spec)], len(self.history)))

    def _withdraw(self, hid: str) -> None:
        self.hyps[hid].status = "withdrawn"
        self.post[hid] = 0.0

    def _withdraw_by(self, role: str, hid: str, step: int) -> bool:
        """SPEC 12.4 "optional withdrawal" of the agent's own position. A merged hypothesis several agents
        hold loses only this agent's support (and its credibility stops following it); it is withdrawn when
        its last proposer lets go. True when the hypothesis was withdrawn."""
        h = self.hyps.get(hid)
        if h is None or hid == H0_ID:
            error(self.sink, "phase2.update", f"{role} cannot withdraw {hid!r}", agent=role, step=step)
            return False
        proposers = self.proposers.get(hid, [])
        if role not in proposers:
            error(self.sink, "phase2.update", f"{role} cannot withdraw {hid}: not its hypothesis", agent=role, step=step)
            return False
        if h.status != "active":
            return False
        proposers.remove(role)
        if proposers:
            log.info("%s no longer backs %s; still held by %s", role, hid, ", ".join(proposers))
            return False
        self._withdraw(hid)
        return True

    # -- predictions and EIG (SPEC 12.3) ---------------------------------------------------------------------

    async def _predict(self, hid: str, skey: str, stimulus: Stimulus | None) -> dict[str, Prediction] | None:
        """Usable predictions of one hypothesis at one stimulus with the SPEC 12.3 bench noise added (cached).
        A ``SimError`` (every sample failed) or a non-finite prediction leaves the hypothesis uninformative
        there (``{}`` / node missing); ``FaultNotApplicable`` or ``ValueError`` from the injector withdraws it
        (``None``)."""
        if (hid, skey) in self.cache:
            return self.cache[(hid, skey)]
        mutation = None if hid == H0_ID else self.hyps[hid].mutation
        try:
            table = await self.predictor(self.design, mutation, stimulus)
        except (FaultNotApplicable, ValueError) as exc:
            # FaultNotApplicable: the location is not in this design; ValueError: the location or the mutation
            # does not fit (a component ref instead of "stage.role", scale on a vref ...), as the injector says
            error(self.sink, "phase2.predict", f"hypothesis {hid} cannot be modelled on this design ({exc}); withdrawn")
            self._withdraw(hid)
            self.not_modellable.add(hid)
            return None
        except SimError as exc:
            error(self.sink, "phase2.predict", f"simulation failed for {hid} at {skey}: {exc}; uninformative")
            table = {}
        usable = info.usable(table)
        if len(usable) < len(table):
            error(self.sink, "phase2.predict", f"non-finite prediction for {hid} at {skey} on some nodes; uninformative there")
        noisy = {node: info.with_measurement_noise(pred) for node, pred in usable.items()}
        self.cache[(hid, skey)] = noisy
        return noisy

    async def _ensure_predictions(self) -> bool:
        """Fill the prediction cache for every live hypothesis; True when a hypothesis had to be withdrawn."""
        wanted = [
            (h.id, skey, stimulus)
            for h in self._active()
            for skey, stimulus in self.stimuli
            if (h.id, skey) not in self.cache
        ]
        withdrawn = False
        for hid, skey, stimulus in wanted:
            if self.hyps[hid].status != "active":
                continue
            if await self._predict(hid, skey, stimulus) is None:
                withdrawn = True
        if withdrawn:
            self._renormalize()
            self._emit_belief(len(self.history))
        return withdrawn

    def _eig_table(
        self, menu: Mapping[str, tuple[str, Stimulus | None]], step: int
    ) -> tuple[list[EigRow], dict[str, dict[str, Prediction]]]:
        prior = self._posterior_active()
        rows: list[EigRow] = []
        per_probe: dict[str, dict[str, Prediction]] = {}
        for key, (node, stimulus) in menu.items():
            skey = self._skey(stimulus)
            predictions: dict[str, Prediction] = {}
            for hid in prior:
                table = self.cache.get((hid, skey))
                if table and node in table:
                    predictions[hid] = table[node]
            # common random numbers: every probe of this step sees the same draws (docs/decisions.md)
            rng = np.random.default_rng([self.seed, step])
            eig = info.expected_information_gain(prior, predictions, self.n_eig_samples, rng, self.catch_all)
            rows.append(EigRow(probe_key=key, eig_bits=eig))
            per_probe[key] = predictions
        rows.sort(key=lambda row: (-row.eig_bits, row.probe_key))
        return rows, per_probe

    async def _bid(self, step: int, rows: list[EigRow]) -> dict[str, str]:
        ctx = BidContext(
            requirement=self.requirement,
            design=self.design,
            eig_table=rows,
            hypotheses=self._active(),
            beliefs=self.beliefs[-1],
        )
        outs = await run_members(
            self.members, lambda m: m.bid(ctx), sink=self.sink, control=self.control, where="phase2.bid", step=step
        )
        bids: dict[str, str] = {}
        for member in self.members:
            out = outs.get(member.role)
            if out is None:
                continue
            try:
                key = normalize_probe_key(out.preferred_probe, self.amp_min, self.amp_max)
            except ValueError as exc:
                error(self.sink, "phase2.bid", f"{member.role}: {exc}", agent=member.role, step=step)
                continue
            bids[member.role] = key
            self.sink.emit("BidSubmitted", {"step": step, "agent": member.role, "preferred_probe": key, "why": out.why})
        return bids

    # -- update (SPEC 12.4) --------------------------------------------------------------------------------------

    def _update_posterior(self, predictions: Mapping[str, Prediction], result: ProbeResult) -> None:
        updated = info.posterior_update(self._posterior_active(), predictions, result.vpp, result.dc, self.catch_all)
        self.post.update(updated)
        self._renormalize()

    async def _agent_updates(
        self, step: int, request: ProbeRequest, result: ProbeResult, before: BeliefState, after: BeliefState
    ) -> None:
        deltas: dict[str, float] = {}
        for member in self.members:
            mine = [hid for hid, agents in self.proposers.items() if member.role in agents]
            deltas[member.role] = sum(after.posteriors.get(h, 0.0) for h in mine) - sum(
                before.posteriors.get(h, 0.0) for h in mine
            )
        self.credibility.update(update_phase2(self.credibility, deltas))
        ctx = UpdateContext(
            requirement=self.requirement,
            design=self.design,
            probe_request=request,
            result=result,
            belief_before=before,
            belief_after=after,
            hypotheses=list(self.hyps.values()),
            probe_history=self.history,
        )
        outs = await run_members(
            self.members, lambda m: m.update(ctx), sink=self.sink, control=self.control, where="phase2.update", step=step
        )
        changed = False
        for member in self.members:
            out = outs.get(member.role)
            if out is None:
                continue
            withdrawn = [hid for hid in out.withdraw_hypothesis_ids if self._withdraw_by(member.role, hid, step)]
            changed = changed or bool(withdrawn)
            specs = [(member.role, spec) for spec in out.new_hypotheses]
            if specs and await self._add_hypotheses(specs, step):
                changed = True
            # the event names only the hypotheses this update really withdrew, so the fold agrees with the
            # protocol (a co-proposer letting go, or a refused withdrawal, leaves the hypothesis active)
            update = out if withdrawn == list(out.withdraw_hypothesis_ids) else out.model_copy(update={"withdraw_hypothesis_ids": withdrawn})
            self.sink.emit(
                "AgentUpdated", {"agent": member.role, "step": step, "update": update, "credibility": dict(self.credibility)}
            )
        if changed:
            self._renormalize()
            self._emit_belief(step)

    # -- escalations (SPEC 12.5) ---------------------------------------------------------------------------------

    async def _escalate_unmodeled(self, step: int) -> bool:
        """``h0`` leads: agents may add hypotheses, the human may suggest one, or stop. True = keep going."""
        readings = [*self.acceptance_entries, *self.history]
        last = readings[-1] if readings else None
        if last is not None:
            text = (
                "The readings do not match any hypothesis on the table. The council can add hypotheses, "
                "you can suggest one, or stop here."
            )
        else:
            text = (
                "No hypothesis that fits this design is on the table (no agent proposed one, or none could be "
                "modelled), so only \"no modelled fault\" is left. The council can try again, you can suggest "
                "one, or stop here."
            )
        payload = UnmodeledEscalation(
            step=step,
            posteriors=self._posterior_active(),
            probe_key=self._key(last.request.option.node, last.request.option.stimulus) if last else None,
            result=last.result if last else None,
            predictions=last.request.option.predictions if last else {},
            text=text,
        ).model_dump()
        decision = await self._ask("unmodeled", payload)
        self._acknowledge("unmodeled")
        if decision.kind == "stop":
            return False
        added = await self._human_hypothesis(decision)
        new = await self._hypothesize(initial=False)
        if not added and not new:
            return False
        self._emit_belief(len(self.history))
        return True

    async def _escalate_budget(self, step: int) -> bool:
        """SPEC 12.5 budget: its own escalation kind (and replay policy key), so a policy that keeps going on
        an unidentifiable card does not lift the probe cap. ``continue`` buys exactly one more probe."""
        tied = self._tied()
        payload = BudgetEscalation(
            step=step,
            hypothesis_ids=[h.id for h in tied],
            posteriors=self._posterior_active(),
            max_eig_bits=None,
            physical_action=self._physical_action(tied),
            probes_used=len(self.history),
            max_probes=self.max_probes,
            text=f"The probe budget ({self.max_probes}) is used up without a diagnosis. "
            "Continue for one more probe, do the physical check, or stop.",
        ).model_dump()
        decision = await self._ask("budget", payload)
        if decision.kind != "continue":
            return False
        self._apply_confirmation(decision)
        self.max_probes += 1
        return True

    async def _escalate_unidentifiable(self, step: int, max_eig: float | None, text: str) -> tuple[bool, bool]:
        """Returns ``(keep going, beliefs changed by the human's answer)``. The card names one physical check per
        tied hypothesis (``checks``, with its kind and location, so whoever does the check can say which one it
        confirmed or refuted); the answer goes through :meth:`_apply_confirmation`."""
        tied = self._tied()
        payload = UnidentifiableEscalation(
            step=step,
            hypothesis_ids=[h.id for h in tied],
            posteriors=self._posterior_active(),
            max_eig_bits=max_eig,
            physical_action=self._physical_action(tied),
            checks=[
                PhysicalCheck(hypothesis_id=h.id, fault_kind=h.fault_kind, location=h.location, action=action)
                for h in tied
                if (action := self._check_action(h)) is not None
            ],
            text=f"{text} You can do the physical check and tell the council what it showed, or stop.",
        ).model_dump()
        decision = await self._ask("unidentifiable", payload)
        self._acknowledge("unidentifiable")
        if decision.kind == "stop":
            return False, False
        return True, self._apply_confirmation(decision)

    def _apply_confirmation(self, decision: HumanDecision) -> bool:
        """``confirmed_hypothesis_id`` / ``refuted_hypothesis_ids`` in a human answer (the physical check)."""
        payload = decision.payload
        changed = False
        confirmed = payload.get("confirmed_hypothesis_id")
        if isinstance(confirmed, str) and confirmed in self.hyps and self.hyps[confirmed].status == "active":
            for h in self._active():
                self.post[h.id] = 1.0 if h.id == confirmed else 0.0
            changed = True
        refuted = payload.get("refuted_hypothesis_ids")
        if isinstance(refuted, list):
            for hid in refuted:
                if isinstance(hid, str) and hid in self.hyps and hid != H0_ID and self.hyps[hid].status == "active":
                    self._withdraw(hid)
                    self.refuted.add(hid)
                    changed = True
        if changed:
            self.human_evidence = True
            self._renormalize()
            self._emit_belief(len(self.history))
        return changed

    def _tied(self) -> list[Hypothesis]:
        active = self._posterior_active()
        ordered = sorted(self._active(), key=lambda h: -active[h.id])
        if not ordered:
            return []
        top = active[ordered[0].id]
        tied = [h for h in ordered if active[h.id] >= 0.5 * top]
        return tied if len(tied) >= 2 else ordered[:2]

    def _physical_action(self, tied: Sequence[Hypothesis]) -> str:
        parts = [action for h in tied if (action := self._check_action(h)) is not None]
        return "; or ".join(parts) or "inspect the board against the schematic"

    def _check_action(self, h: Hypothesis) -> str | None:
        """The bench check that confirms or refutes ``h`` (None for h0: there is nothing to lift)."""
        supply = self.requirement.supply_v
        loc = h.location
        if loc == "none" or h.id == H0_ID:
            return None
        if loc == "supply":
            return f"measure the supply rail with a multimeter (expected {supply:g} V)"
        if loc.endswith(".vref"):
            return f"measure the DC level at the {loc.split('.')[0]} op-amp reference pin (expected {supply / 2:g} V)"
        if loc.endswith(".opamp"):
            return f"swap the {loc.split('.')[0]} op-amp section with a known-good one"
        stage, _, role = loc.partition(".")
        comp = self.design.component(stage, role)
        if comp is None:
            return f"inspect {loc} against the schematic"
        return f"lift one leg of {comp.ref} and measure it out of circuit (expected {_fmt_value(comp.value, comp.kind)})"


async def run_phase2(
    requirement: RequirementCard,
    design: Design,
    members: Sequence[CouncilMember],
    sink: EventSink,
    gate: HumanGate,
    *,
    predictor: BatchPredictor,
    bench: Bench,
    base_rates: Mapping[str, float],
    credibility: dict[str, float] | None = None,
    mismatches: Sequence[Mismatch] = (),
    pin_hints: Mapping[str, str] | None = None,
    max_probes: int = DEFAULT_MAX_PROBES,
    control: RunControl | None = None,
    inbox: Inbox | None = None,
    seed: int = 0,
    n_eig_samples: int = 300,
    prior_attempts: Sequence[FixAttempt] = (),
    acceptance: AcceptanceResult | None = None,
    acceptance_as_evidence: bool = True,
) -> DebugOutcome:
    """Run the SPEC 12 debug loop until a stopping rule fires. ``base_rates`` is ``{fault_kind: prevalence}``
    (data; the protocol never imports the fault library). ``credibility`` is clamped and updated in place.
    ``prior_attempts`` are fixes already applied without success (SPEC 12.6), handed to the agents.
    ``acceptance`` is the acceptance check that started this phase (on the board as it is now): its readings
    are step-0 evidence and its probes are off the menu (SPEC 12.3); its mismatches are the default
    ``mismatches``. ``acceptance_as_evidence=False`` keeps the probes off the menu but does not use the
    readings as evidence (the scenario option of the same name; docs/decisions.md)."""
    phase = Phase2(
        requirement,
        design,
        members,
        sink,
        gate,
        predictor=predictor,
        bench=bench,
        base_rates=base_rates,
        credibility=credibility if credibility is not None else {},
        mismatches=mismatches,
        pin_hints=pin_hints,
        max_probes=max_probes,
        control=control if control is not None else NoopRunControl(),
        inbox=inbox if inbox is not None else NoopInbox(),
        seed=seed,
        n_eig_samples=n_eig_samples,
        prior_attempts=prior_attempts,
        acceptance=acceptance,
        acceptance_as_evidence=acceptance_as_evidence,
    )
    return await phase.run()
