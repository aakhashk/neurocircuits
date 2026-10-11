"""Plumbing shared by the protocol drivers (phase 1, phase 2, fixes).

- :func:`run_members` runs one agent step across the council in parallel under ``RunControl.concurrency``;
  ``StepFailed`` is an abstention (an ``Error`` event), ``RateLimited`` paces the run and retries the step
  once the run resumes (SPEC 10.4); :func:`report_rate_limit` is the same pacing for backends that report
  a rate-limit warning without failing the step.
- :func:`step_boundary` is what every driver awaits between steps: pause/resume, then the human inbox.
- :func:`design_key` is the structural identity of a design (ids ignored) used for the phase-1 convergence
  test and for "same design as last time" bookkeeping.
"""

from __future__ import annotations

import asyncio
import json
import logging
import math
from collections.abc import Awaitable, Callable, Mapping, Sequence
from typing import Any

from app.domain.debug import ProbeRequest, ProbeResult
from app.domain.design import Design, Measurement, Stimulus
from app.domain.errors import RateLimited, StepFailed
from app.domain.events import Event
from app.domain.human import HumanDecision
from app.domain.negotiation import Evaluation
from app.domain.requirement import RequirementCard
from app.domain.steps import EvaluateOut
from app.protocol.credibility import clamp
from app.protocol.interfaces import CouncilMember, EventSink, Inbox, MeasurementRegistry, RunControl

log = logging.getLogger(__name__)


def error(sink: EventSink, where: str, message: str, **extra: Any) -> Event:
    """Emit an ``Error`` event (never fatal: the protocol continues)."""
    log.warning("%s: %s", where, message)
    return sink.emit("Error", {"where": where, "message": message, **extra})


async def step_boundary(control: RunControl, inbox: Inbox) -> list[HumanDecision]:
    """Wait while paused, then hand back whatever the human sent meanwhile (SPEC 17.3)."""
    await control.wait_if_paused()
    return list(await inbox.drain())


#: how often one member's step is retried after a rate limit (SPEC 10.4: pace or pause, then carry on)
RATE_LIMIT_RETRIES = 1


def report_rate_limit(
    sink: EventSink,
    control: RunControl,
    agent: str | None,
    status: str,
    reset_at: str | None = None,
    rate_limit_type: str | None = None,
    utilization: float | None = None,
) -> None:
    """SPEC 10.4 pacing. Emits ``RateLimited``; ``allowed_warning`` lowers ``control.concurrency`` to 1 (the
    banner), ``rejected`` pauses a pausable control and emits ``RunPaused(reason="rate_limit")`` (once per
    window: not again while the run is already paused); ``allowed`` is only recorded. Backends that see a ``RateLimitEvent`` without failing the step call this out of band
    (the orchestrator hands them ``functools.partial(report_rate_limit, sink, control)``), so the step's
    result is kept; a raised :class:`RateLimited` goes through the same function inside :func:`run_members`.
    """
    sink.emit(
        "RateLimited",
        {
            "agent": agent,
            "status": status,
            "reset_at": reset_at,
            "rate_limit_type": rate_limit_type,
            "utilization": utilization,
        },
    )
    if status == "allowed_warning":
        control.concurrency = 1
        return
    if status != "rejected":
        return
    pause = getattr(control, "pause", None)
    if callable(pause):
        already = is_paused(control)
        pause()
        if not already:
            sink.emit("RunPaused", {"reason": "rate_limit", "reset_at": reset_at})


def is_paused(control: RunControl) -> bool:
    """True when a pausable control is paused right now (a control without ``paused`` never is)."""
    return bool(getattr(control, "paused", False))


def _rate_limited(sink: EventSink, control: RunControl, role: str, exc: RateLimited) -> None:
    report_rate_limit(
        sink,
        control,
        role,
        exc.status,
        exc.reset_at,
        getattr(exc, "rate_limit_type", None),
        getattr(exc, "utilization", None),
    )


class _Limiter:
    """A semaphore whose size is ``control.concurrency`` read at every acquire, so lowering it mid-step (a
    rate-limit warning) throttles the members that have not started yet."""

    def __init__(self, control: RunControl) -> None:
        self.control = control
        self.active = 0
        self.cond = asyncio.Condition()

    def _room(self) -> bool:
        return self.active < max(1, int(self.control.concurrency))

    async def __aenter__(self) -> None:
        async with self.cond:
            await self.cond.wait_for(self._room)
            self.active += 1

    async def __aexit__(self, *exc: object) -> None:
        async with self.cond:
            self.active -= 1
            self.cond.notify_all()


async def run_members[T](
    members: Sequence[CouncilMember],
    call: Callable[[CouncilMember], Awaitable[T]],
    *,
    sink: EventSink,
    control: RunControl,
    where: str,
    **extra: Any,
) -> dict[str, T]:
    """``{role: output}`` for the members whose step succeeded, in council order.

    Steps run concurrently, at most ``control.concurrency`` at a time (re-read before each start). A
    ``StepFailed`` becomes an ``Error`` event tagged with the agent and the step, and that member is simply
    absent from the result (SPEC 6.3: an abstention). A ``RateLimited`` paces the run first (SPEC 10.4:
    concurrency 1 on a warning, pause on a rejection), then the member waits for the run to resume and its
    step is retried (:data:`RATE_LIMIT_RETRIES` times) before it counts as an abstention, so a veto is not
    lost to a rate-limit window. A member waits for a paused run before it starts and again once it holds a
    slot, so after a rejection the members still queued do not call the backend inside the rejected window
    (and do not spend their retry there). Any other exception cancels the members still running and
    propagates.
    """
    limiter = _Limiter(control)

    async def one(member: CouncilMember) -> tuple[str, T | None]:
        retries = 0
        while True:
            await control.wait_if_paused()  # outside the limiter: a paused run holds no slot
            async with limiter:
                if is_paused(control):
                    continue  # paused while queued for a slot: give it back and wait
                try:
                    return member.role, await call(member)
                except RateLimited as exc:
                    _rate_limited(sink, control, member.role, exc)
                    if retries >= RATE_LIMIT_RETRIES:
                        error(sink, where, f"{member.role} abstained: {exc.reason}", agent=member.role, **extra)
                        return member.role, None
                    retries += 1
                except StepFailed as exc:
                    error(sink, where, f"{member.role} abstained: {exc.reason}", agent=member.role, **extra)
                    return member.role, None

    tasks = [asyncio.create_task(one(m)) for m in members]
    try:
        pairs = await asyncio.gather(*tasks)
    except BaseException:
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        raise
    return {role: out for role, out in pairs if out is not None}


def evaluation_from_verdict(
    sink: EventSink,
    verdict: EvaluateOut,
    role: str,
    round_: int,
    known_ids: Mapping[str, Any],
    registry: MeasurementRegistry,
    where: str,
) -> Evaluation | None:
    """Turn one ``EvaluateOut`` into an ``Evaluation`` with resolved evidence, or None (and an ``Error`` event)
    when the verdict names an unknown proposal, cites no measurement, or cites **any** measurement id the agent's
    evidence store does not hold (SPEC 26: "the protocol rejects evaluations whose evidence ids are unknown"; the
    whole verdict is an abstention, not a score with the unknown ids filtered out). This holds for every
    ``CouncilMember``, not only for ``CouncilAgent``, which applies the same rule to its own step first."""
    if verdict.proposal_id not in known_ids:
        error(sink, where, f"{role} scored unknown proposal {verdict.proposal_id!r}; dropped", agent=role, round=round_)
        return None
    evidence: list[Measurement] = []
    unknown: list[str] = []
    for mid in verdict.evidence_measurement_ids:
        m = registry.get(mid)
        if m is None:
            unknown.append(mid)
        else:
            evidence.append(m)
    if unknown or not evidence:
        what = (
            f"cites measurement ids that are not from its own tool calls ({', '.join(unknown)})"
            if unknown
            else "cites no measurement"
        )
        error(
            sink,
            where,
            f"{role}'s evaluation of {verdict.proposal_id} {what}; treated as an abstention",
            agent=role,
            round=round_,
            proposal_id=verdict.proposal_id,
        )
        return None
    return Evaluation(
        proposal_id=verdict.proposal_id,
        agent=role,
        round=round_,
        score=verdict.score,
        hard_fail=verdict.hard_fail,
        hard_fail_reason=verdict.hard_fail_reason,
        evidence=evidence,
        argument=verdict.argument,
        risk_kind=verdict.risk_kind,
    )


def clamp_credibility(credibility: dict[str, float]) -> None:
    """Clamp caller-supplied credibility in place to ``[CRED_MIN, CRED_MAX]`` (non-finite -> 1.0), so a bad
    value can never reverse the Nash preference or the prior weights."""
    for agent, value in list(credibility.items()):
        credibility[agent] = clamp(value) if math.isfinite(value) else 1.0


def finite_result(sink: EventSink, result: ProbeResult, where: str, **extra: Any) -> ProbeResult:
    """The bench result with non-finite readings dropped (an ``Error`` names them): NaN is not a reading."""
    bad = [name for name, value in (("vpp", result.vpp), ("dc", result.dc)) if value is not None and not math.isfinite(value)]
    if not bad:
        return result
    error(sink, where, f"non-finite {' and '.join(bad)} reading ignored", **extra)
    return result.model_copy(update=dict.fromkeys(bad))


def record_result(sink: EventSink, request: ProbeRequest, result: ProbeResult) -> list[Measurement]:
    """Emit one ``MeasurementRecorded`` per reading of a bench result (``vpp``, ``dc``); the ``ProbeResult``
    rides along with the first so the fold keeps exactly one result per probe."""
    option = request.option
    out: list[Measurement] = []
    attach: ProbeResult | None = result
    for name, value in (("vpp", result.vpp), ("dc", result.dc)):
        if value is None:
            continue
        m = Measurement(name=name, node=option.node, stimulus=option.stimulus, value=value, unit="V", source="bench")
        sink.emit("MeasurementRecorded", {"measurement": m, "result": attach})
        attach = None
        out.append(m)
    return out


def design_key(design: Design) -> str:
    """Structural identity: stages, params, component values and injected overrides; ids ignored."""
    body = [
        (
            s.stage_id,
            s.template,
            sorted(s.params.items()),
            [(c.role, c.value) for c in s.components],
        )
        for s in design.stages
    ]
    return json.dumps([body, sorted(design.overrides.items())], sort_keys=True, default=str)


def amp_label(stimulus: Stimulus, requirement: RequirementCard) -> str:
    """``"smallest"`` / ``"largest"`` input level for the probe instructions."""
    return "smallest" if stimulus.amp_a <= requirement.input_signal.amp_min_a else "largest"


def probe_instructions(node: str, stimulus: Stimulus | None, requirement: RequirementCard, pin_hint: str) -> str:
    """Plain-English bench steps for one probe (SPEC 12.4, 17.4). ``pin_hint`` is the build sheet's text for
    the node, or the node name itself when the sheet has none."""
    where = f"{node} ({pin_hint})" if pin_hint and pin_hint != node else node
    if stimulus is None:
        return (
            "1. Switch the input signal off (no light on the photodiode).\n"
            f"2. Put the probe on {where}.\n"
            "3. Read the DC level in volts and enter it as DC."
        )
    level = amp_label(stimulus, requirement)
    return (
        f"1. Drive the photodiode with a {stimulus.f_hz:g} Hz sine at the {level} input level "
        f"({stimulus.amp_a * 1e6:g} uA peak).\n"
        f"2. Put the scope probe on {where}.\n"
        "3. Read the peak-to-peak voltage (Vpp) and the DC level, both in volts."
    )
