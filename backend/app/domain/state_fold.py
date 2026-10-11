"""Fold events into a :class:`RunState` (SPEC 21).

Every handler validates ``event.payload`` against the kind's model in :data:`PAYLOAD_MODELS`; a payload
that does not validate is recorded in ``state.fold_warnings`` and skipped, so a bad event never breaks the
UI or the report. The fold is a pure function of the log: it never mints identity (``id`` / ``created_at``)
for an object the payload left them out of, and re-applying an already applied ``seq`` is a no-op.
"""

from __future__ import annotations

import logging
import types
import typing
from collections.abc import Callable
from typing import Any

from pydantic import BaseModel, ValidationError

from app.domain.events import (
    PAYLOAD_MODELS,
    AgentReactedPayload,
    AgentUpdatedPayload,
    BeliefUpdatedPayload,
    BidSubmittedPayload,
    BuildSheetIssuedPayload,
    ChatMessagePayload,
    DesignDecidedPayload,
    DiagnosedPayload,
    DissentRecordedPayload,
    ErrorPayload,
    EscalatedPayload,
    EvaluationSubmittedPayload,
    Event,
    FixDecidedPayload,
    FixProposedPayload,
    HumanDecidedPayload,
    HypothesisSubmittedPayload,
    MeasurementRecordedPayload,
    MismatchPayload,
    NewInformationPayload,
    PhaseStartedPayload,
    ProbeOptionsComputedPayload,
    ProbeRequestedPayload,
    ProposalSubmittedPayload,
    RateLimitedPayload,
    ReportBuiltPayload,
    RequirementConfirmedPayload,
    ResolvedPayload,
    RoundResolvedPayload,
    RunCreatedPayload,
    RunPausedPayload,
    SimRunPayload,
)
from app.domain.state import (
    AgentUpdateRecord,
    Bid,
    ChatMessage,
    CredibilitySnapshot,
    DiagnosisRecord,
    ErrorRecord,
    Escalation,
    FixDecisionRecord,
    FixProposalRecord,
    HumanDecisionRecord,
    LLMCallsSummary,
    NewInformationRecord,
    RateLimitRecord,
    ReactionRecord,
    ResolvedRecord,
    RunState,
)
from app.domain.tools import LLMCallRecord, ToolCallRecord

log = logging.getLogger(__name__)
Handler = Callable[[RunState, Event], None]

#: fields the fold refuses to mint: they must come from the producer so every refold agrees.
IDENTITY_FIELDS: tuple[str, ...] = ("id", "created_at")


# --- identity check ---------------------------------------------------------------------------------


def _model_types(annotation: Any) -> list[tuple[type[BaseModel], str]]:
    """BaseModel classes reachable from a field annotation, tagged ``"one"``, ``"list"`` or ``"dict"``."""
    origin = typing.get_origin(annotation)
    if origin in (typing.Union, types.UnionType):
        return [t for arg in typing.get_args(annotation) for t in _model_types(arg)]
    if origin in (list, tuple, set):
        return [(m, "list") for arg in typing.get_args(annotation)[:1] for m, _ in _model_types(arg)]
    if origin is dict:
        args = typing.get_args(annotation)
        return [(m, "dict") for m, _ in _model_types(args[1])] if len(args) == 2 else []
    if isinstance(annotation, type) and issubclass(annotation, BaseModel):
        return [(annotation, "one")]
    return []


def missing_identity(model: type[BaseModel], data: Any, path: str = "") -> list[str]:
    """Paths (``proposal.design.created_at``) where ``model`` declares an identity field the data lacks."""
    if not isinstance(data, dict):
        return []
    out: list[str] = []
    for name in IDENTITY_FIELDS:
        if name in model.model_fields and name not in data:
            out.append(f"{path}.{name}" if path else name)
    for name, field in model.model_fields.items():
        value = data.get(name)
        if value is None:
            continue
        child = f"{path}.{name}" if path else name
        for sub, shape in _model_types(field.annotation):
            if shape == "one":
                out.extend(missing_identity(sub, value, child))
            elif shape == "list" and isinstance(value, list):
                for i, item in enumerate(value):
                    out.extend(missing_identity(sub, item, f"{child}[{i}]"))
            elif shape == "dict" and isinstance(value, dict):
                for key, item in value.items():
                    out.extend(missing_identity(sub, item, f"{child}[{key}]"))
    return out


def _payload[P: BaseModel](state: RunState, ev: Event, model: type[P]) -> P | None:
    missing = missing_identity(model, ev.payload)
    if missing:
        state.fold_warnings.append(
            f"seq {ev.seq} {ev.kind}: {model.__name__} payload lacks {', '.join(missing[:4])}"
            + (" ..." if len(missing) > 4 else "")
            + "; the fold does not mint identity"
        )
        return None
    try:
        return model.model_validate(ev.payload)
    except ValidationError as exc:
        state.fold_warnings.append(f"seq {ev.seq} {ev.kind}: cannot read {model.__name__}: {exc}")
        return None


def _credibility(state: RunState, ev: Event, values: dict[str, float], **where: int) -> None:
    if not values:
        return
    state.credibility.update(values)
    state.credibility_history.append(CredibilitySnapshot(seq=ev.seq, values=dict(values), **where))


TERMINAL_STATUSES: frozenset[str] = frozenset({"done", "failed"})


def _settle_status(state: RunState) -> None:
    """Recompute ``status`` from what the run is waiting on; terminal states are sticky."""
    if state.status in TERMINAL_STATUSES:
        return
    if state.paused:
        state.status = "paused"
    elif state.escalation is not None:
        state.status = "waiting_human"
    elif state.pending_probe_request_id is not None:
        state.status = "waiting_measurement"
    else:
        state.status = "running"


def _round(state: RunState, value: int) -> None:
    state.current_round = max(state.current_round, value)


def _step(state: RunState, value: int) -> None:
    state.current_step = max(state.current_step, value)


# --- handlers --------------------------------------------------------------------------------------


def _run_created(state: RunState, ev: Event) -> None:
    p = _payload(state, ev, RunCreatedPayload)
    state.created_at = ev.ts
    state.status = "running"
    if p is None:
        return
    state.mode = p.mode
    state.scenario_id = p.scenario_id
    if p.requirement is not None:
        state.requirement = p.requirement


def _requirement_confirmed(state: RunState, ev: Event) -> None:
    if (p := _payload(state, ev, RequirementConfirmedPayload)) is not None:
        state.requirement = p.requirement


def _phase_started(state: RunState, ev: Event) -> None:
    if (p := _payload(state, ev, PhaseStartedPayload)) is not None:
        state.phase = p.phase


def _proposal_submitted(state: RunState, ev: Event) -> None:
    if (p := _payload(state, ev, ProposalSubmittedPayload)) is not None:
        state.proposals[p.proposal.id] = p.proposal
        _round(state, p.proposal.round)


def _evaluation_submitted(state: RunState, ev: Event) -> None:
    if (p := _payload(state, ev, EvaluationSubmittedPayload)) is not None:
        state.evaluations.append(p.evaluation)
        _round(state, p.evaluation.round)


def _round_resolved(state: RunState, ev: Event) -> None:
    if (p := _payload(state, ev, RoundResolvedPayload)) is not None:
        state.round_results.append(p.round_result)
        _round(state, p.round_result.round)
        _credibility(state, ev, p.credibility, round=p.round_result.round)


def _dissent_recorded(state: RunState, ev: Event) -> None:
    if (p := _payload(state, ev, DissentRecordedPayload)) is not None:
        state.dissents.append(p.dissent)


def _new_information(state: RunState, ev: Event) -> None:
    """A ``constraint`` event carries the amended card; the fold swaps it in so agents and the UI agree."""
    if (p := _payload(state, ev, NewInformationPayload)) is None:
        return
    state.new_information.append(
        NewInformationRecord(seq=ev.seq, ts=ev.ts, kind=p.kind, round=p.round, text=p.text, data=p.data, patch=p.patch)
    )
    _round(state, p.round)
    if p.requirement is not None:
        state.requirement = p.requirement


def _agent_reacted(state: RunState, ev: Event) -> None:
    if (p := _payload(state, ev, AgentReactedPayload)) is not None:
        state.reactions.append(ReactionRecord(seq=ev.seq, agent=p.agent, round=p.round, reaction=p.reaction))
        _round(state, p.round)


def _design_decided(state: RunState, ev: Event) -> None:
    if (p := _payload(state, ev, DesignDecidedPayload)) is not None:
        state.decision = p.decision


def _build_sheet_issued(state: RunState, ev: Event) -> None:
    if (p := _payload(state, ev, BuildSheetIssuedPayload)) is not None:
        state.build_sheet = p.build_sheet
        if p.build_sheet.schematic_path:
            state.artifacts["schematic"] = p.build_sheet.schematic_path


def _measurement_recorded(state: RunState, ev: Event) -> None:
    if (p := _payload(state, ev, MeasurementRecordedPayload)) is None:
        return
    state.measurements.append(p.measurement)
    if p.result is not None:
        state.probe_results.append(p.result)
        if state.pending_probe_request_id in (None, p.result.request_id):
            state.pending_probe_request_id = None
            _settle_status(state)


def _mismatch(state: RunState, ev: Event) -> None:
    if (p := _payload(state, ev, MismatchPayload)) is not None:
        state.mismatches.extend(p.mismatches)


def _hypothesis_submitted(state: RunState, ev: Event) -> None:
    if (p := _payload(state, ev, HypothesisSubmittedPayload)) is not None:
        for h in p.hypotheses:
            state.hypotheses[h.id] = h
            _step(state, h.step)


def _probe_options_computed(state: RunState, ev: Event) -> None:
    if (p := _payload(state, ev, ProbeOptionsComputedPayload)) is not None:
        state.probe_options = list(p.options)
        state.probe_options_by_step[p.step] = list(p.options)
        _step(state, p.step)


def _bid_submitted(state: RunState, ev: Event) -> None:
    if (p := _payload(state, ev, BidSubmittedPayload)) is not None:
        state.bids.append(Bid(step=p.step, agent=p.agent, preferred_probe=p.preferred_probe, why=p.why))
        _step(state, p.step)


def _probe_requested(state: RunState, ev: Event) -> None:
    """The run now waits for a reading (the user's in live mode, the replay bench's otherwise)."""
    if (p := _payload(state, ev, ProbeRequestedPayload)) is not None:
        state.probe_requests.append(p.probe_request)
        state.pending_probe_request_id = p.probe_request.id
        _step(state, p.probe_request.step)
        _settle_status(state)


def _belief_updated(state: RunState, ev: Event) -> None:
    if (p := _payload(state, ev, BeliefUpdatedPayload)) is not None:
        state.beliefs.append(p.belief)
        _step(state, p.belief.step)


def _agent_updated(state: RunState, ev: Event) -> None:
    """Applies withdrawals to ``state.hypotheses``; new hypotheses arrive as their own HypothesisSubmitted."""
    if (p := _payload(state, ev, AgentUpdatedPayload)) is None:
        return
    state.agent_updates.append(AgentUpdateRecord(seq=ev.seq, agent=p.agent, step=p.step, update=p.update))
    _step(state, p.step)
    for hid in p.update.withdraw_hypothesis_ids:
        h = state.hypotheses.get(hid)
        if h is None:
            state.fold_warnings.append(f"seq {ev.seq} AgentUpdated: withdraws unknown hypothesis {hid!r}")
        elif h.status == "active":
            h.status = "withdrawn"
    _credibility(state, ev, p.credibility, step=p.step)


def _diagnosed(state: RunState, ev: Event) -> None:
    if (p := _payload(state, ev, DiagnosedPayload)) is None:
        return
    state.diagnosis = DiagnosisRecord(seq=ev.seq, ts=ev.ts, hypothesis_id=p.hypothesis_id, posterior=p.posterior)
    h = state.hypotheses.get(p.hypothesis_id)
    if h is not None:
        h.status = "diagnosed"


def _escalated(state: RunState, ev: Event) -> None:
    if (p := _payload(state, ev, EscalatedPayload)) is not None:
        esc = Escalation(kind=p.kind, payload=p.payload, seq=ev.seq, ts=ev.ts)
        state.escalation = esc
        state.escalations.append(esc)
        _settle_status(state)


def _human_decided(state: RunState, ev: Event) -> None:
    if (p := _payload(state, ev, HumanDecidedPayload)) is None:
        return
    pending = state.escalation
    esc_seq = p.escalation_seq if p.escalation_seq is not None else (pending.seq if pending else None)
    state.human_decisions.append(
        HumanDecisionRecord(seq=ev.seq, ts=ev.ts, escalation_seq=esc_seq, decision=p.decision)
    )
    for esc in state.escalations:
        if esc.seq == esc_seq and esc.resolved_seq is None:
            esc.resolved_seq = ev.seq
    if pending is not None and (esc_seq is None or pending.seq == esc_seq):
        state.escalation = None
    if p.decision.kind == "stop":
        state.status = "done"
    _settle_status(state)


def _fix_proposed(state: RunState, ev: Event) -> None:
    if (p := _payload(state, ev, FixProposedPayload)) is not None:
        state.fixes.append(
            FixProposalRecord(seq=ev.seq, agent=p.agent, fix=p.fix, proposal_id=p.proposal_id, design_id=p.design_id)
        )


def _fix_decided(state: RunState, ev: Event) -> None:
    if (p := _payload(state, ev, FixDecidedPayload)) is not None:
        state.fix_decision = FixDecisionRecord(seq=ev.seq, ts=ev.ts, **p.model_dump())


def _resolved(state: RunState, ev: Event) -> None:
    if (p := _payload(state, ev, ResolvedPayload)) is not None:
        state.resolved = ResolvedRecord(seq=ev.seq, ts=ev.ts, **p.model_dump())


def _chat_message(state: RunState, ev: Event) -> None:
    if (p := _payload(state, ev, ChatMessagePayload)) is not None:
        state.chat.append(ChatMessage(seq=ev.seq, ts=ev.ts, **p.model_dump()))


def _tool_call(state: RunState, ev: Event) -> None:
    if (p := _payload(state, ev, ToolCallRecord)) is not None:
        state.tool_call_count += 1
        state.tool_calls_by_agent[p.agent] = state.tool_calls_by_agent.get(p.agent, 0) + 1


def _add_llm_call(s: LLMCallsSummary, p: LLMCallRecord) -> None:
    s.count += 1
    s.input_tokens += p.input_tokens
    s.output_tokens += p.output_tokens
    if p.cost_usd is None:
        s.calls_with_unknown_cost += 1
    else:
        s.cost_usd += p.cost_usd
    s.models[p.model_name] = s.models.get(p.model_name, 0) + 1


def _llm_call(state: RunState, ev: Event) -> None:
    if (p := _payload(state, ev, LLMCallRecord)) is not None:
        _add_llm_call(state.llm_calls, p)
        _add_llm_call(state.llm_calls_by_agent.setdefault(p.agent, LLMCallsSummary()), p)


def _sim_run(state: RunState, ev: Event) -> None:
    if (p := _payload(state, ev, SimRunPayload)) is not None:
        state.sim_count += 1
        if p.artifact:
            state.artifacts[f"sim:{p.sim_id}"] = p.artifact


def _report_built(state: RunState, ev: Event) -> None:
    if (p := _payload(state, ev, ReportBuiltPayload)) is not None:
        state.report = p.model_dump()
        state.phase = "report"
        state.artifacts["report.html"] = p.html_path
        if p.pdf_path:
            state.artifacts["report.pdf"] = p.pdf_path
        state.status = "done"


def _error(state: RunState, ev: Event) -> None:
    if (p := _payload(state, ev, ErrorPayload)) is not None:
        details = {k: v for k, v in ev.payload.items() if k not in ("where", "message", "fatal")}
        state.errors.append(ErrorRecord(seq=ev.seq, ts=ev.ts, where=p.where, message=p.message, details=details))
        if p.fatal:
            state.status = "failed"


def _paused(state: RunState, ev: Event) -> None:
    p = _payload(state, ev, RunPausedPayload) or RunPausedPayload()
    state.paused = True
    state.pause_reason = p.reason
    state.pause_reset_at = p.reset_at
    _settle_status(state)


def _resumed(state: RunState, ev: Event) -> None:
    state.paused = False
    state.pause_reason = None
    state.pause_reset_at = None
    _settle_status(state)


def _rate_limited(state: RunState, ev: Event) -> None:
    if (p := _payload(state, ev, RateLimitedPayload)) is not None:
        rec = RateLimitRecord(seq=ev.seq, ts=ev.ts, **p.model_dump())
        state.rate_limit = rec
        state.rate_limits.append(rec)


HANDLERS: dict[str, Handler] = {
    "RunCreated": _run_created,
    "RequirementConfirmed": _requirement_confirmed,
    "PhaseStarted": _phase_started,
    "ProposalSubmitted": _proposal_submitted,
    "EvaluationSubmitted": _evaluation_submitted,
    "RoundResolved": _round_resolved,
    "DissentRecorded": _dissent_recorded,
    "NewInformation": _new_information,
    "AgentReacted": _agent_reacted,
    "DesignDecided": _design_decided,
    "BuildSheetIssued": _build_sheet_issued,
    "MeasurementRecorded": _measurement_recorded,
    "Mismatch": _mismatch,
    "HypothesisSubmitted": _hypothesis_submitted,
    "ProbeOptionsComputed": _probe_options_computed,
    "BidSubmitted": _bid_submitted,
    "ProbeRequested": _probe_requested,
    "BeliefUpdated": _belief_updated,
    "AgentUpdated": _agent_updated,
    "Diagnosed": _diagnosed,
    "Escalated": _escalated,
    "HumanDecided": _human_decided,
    "FixProposed": _fix_proposed,
    "FixDecided": _fix_decided,
    "Resolved": _resolved,
    "ChatMessage": _chat_message,
    "ToolCall": _tool_call,
    "LLMCall": _llm_call,
    "SimRun": _sim_run,
    "ReportBuilt": _report_built,
    "Error": _error,
    "RunPaused": _paused,
    "RunResumed": _resumed,
    "RateLimited": _rate_limited,
}
assert set(HANDLERS) == set(PAYLOAD_MODELS)


def new_state(run_id: str) -> RunState:
    return RunState(run_id=run_id)


def apply_event(state: RunState, event: Event) -> RunState:
    """Apply one event in place. Idempotent per ``seq``; never raises (unreadable payloads become warnings)."""
    if event.seq <= state.last_seq:
        log.debug("fold: event %s already applied (last_seq %s)", event.seq, state.last_seq)
        return state
    handler = HANDLERS.get(event.kind)
    if handler is None:
        state.fold_warnings.append(f"seq {event.seq}: no handler for {event.kind}")
    else:
        try:
            handler(state, event)
        except Exception as exc:  # noqa: BLE001 - the fold must never raise
            log.warning("fold: event %s (%s) not applied: %s", event.seq, event.kind, exc)
            state.fold_warnings.append(f"seq {event.seq} {event.kind}: {type(exc).__name__}: {exc}")
    state.last_seq = event.seq
    return state


def fold(run_id: str, events: list[Event]) -> RunState:
    state = new_state(run_id)
    for event in events:
        apply_event(state, event)
    return state
