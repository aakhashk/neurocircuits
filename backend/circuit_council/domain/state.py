"""``RunState``: the event log folded into what the UI, the CLI and the report need."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

from circuit_council.domain.brief import Answer, Brief
from circuit_council.domain.circuit import CheckResult, CircuitVersion, Verification
from circuit_council.domain.council import Decision, Dissent, Evaluation, Proposal, RoundResult, Statement
from circuit_council.domain.events import Event

Status = Literal[
    "created", "intake", "awaiting_human", "designing", "verifying", "fixing", "resolved", "unresolved", "failed",
    "stopped",
    "interrupted",
]  # fmt: skip
PHASES: tuple[str, ...] = ("brief", "design", "verify", "fix", "report")
#: the status a run has while it is in each phase
PHASE_STATUS: dict[str, Status] = {"brief": "intake", "design": "designing", "verify": "verifying", "fix": "fixing"}


class LlmStats(BaseModel):
    calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float | None = None
    failed: int = 0
    by_agent: dict[str, int] = Field(default_factory=dict)
    models: list[str] = Field(default_factory=list)


class SimStats(BaseModel):
    runs: int = 0
    cached: int = 0
    failed: int = 0


class HumanAsk(BaseModel):
    id: str
    kind: str
    payload: dict[str, Any] = Field(default_factory=dict)
    created_at: str = ""


class FabricInfo(BaseModel):
    """Message delivery metadata. Legacy fields remain readable for earlier run logs."""

    mode: str = "local"
    transport_label: str = "in-process bus"
    channel: str | None = None
    roster: list[str] = Field(default_factory=list)
    participants: list[list[str]] = Field(default_factory=list, description="Legacy transport members: [name, status]")
    identity_mode: str = "development"
    directory: list[dict[str, str]] | None = Field(default=None, description="Legacy discovery records: agent, name, cid, status")
    observability: str = "disabled"
    stats: dict[str, Any] = Field(default_factory=dict)
    closed: bool = False

    @property
    def messages(self) -> int:
        return int(self.stats.get("messages", 0) or 0)


class RunState(BaseModel):
    run_id: str
    created_at: str | None = None
    last_seq: int = 0
    status: Status = "created"
    phase: str = "brief"
    round: int = 0
    request: str = ""
    backend: str = ""
    model: str = ""
    personas: list[str] = Field(default_factory=list)
    brief: Brief | None = None
    answers: list[Answer] = Field(default_factory=list)
    brief_confirmed: bool = False
    versions: dict[str, CircuitVersion] = Field(default_factory=dict)
    proposals: list[Proposal] = Field(default_factory=list)
    proposal_checks: dict[str, list[CheckResult]] = Field(default_factory=dict)
    evaluations: list[Evaluation] = Field(default_factory=list)
    rounds: list[RoundResult] = Field(default_factory=list)
    decision: Decision | None = None
    verifications: list[Verification] = Field(default_factory=list)
    fix_decisions: list[Decision] = Field(default_factory=list)
    dissents: list[Dissent] = Field(default_factory=list)
    statements: list[Statement] = Field(default_factory=list)
    pending: HumanAsk | None = None
    active: dict[str, str] = Field(default_factory=dict, description="agent -> the step it is on right now")
    llm: LlmStats = Field(default_factory=LlmStats)
    sims: SimStats = Field(default_factory=SimStats)
    errors: list[str] = Field(default_factory=list)
    rate_limit: str | None = None
    final_version_id: str | None = None
    outcome: str = ""
    report_path: str | None = None
    pdf_path: str | None = None
    paper_dir: str | None = None
    tex_path: str | None = None
    debate_path: str | None = None
    transcript_path: str | None = None
    finished_at: str | None = None
    fabric: FabricInfo | None = None
    mode: str = "circuit"
    asic: dict[str, Any] | None = None

    # -- convenience ---------------------------------------------------------------------------------------

    def proposal(self, proposal_id: str) -> Proposal | None:
        return next((p for p in self.proposals if p.id == proposal_id), None)

    def version_of(self, proposal_id: str) -> CircuitVersion | None:
        p = self.proposal(proposal_id)
        return self.versions.get(p.version_id) if p else None

    @property
    def final_version(self) -> CircuitVersion | None:
        return self.versions.get(self.final_version_id) if self.final_version_id else None

    @property
    def last_verification(self) -> Verification | None:
        return self.verifications[-1] if self.verifications else None

    @property
    def done(self) -> bool:
        return self.status in ("resolved", "unresolved", "failed", "stopped", "interrupted")


def new_state(run_id: str) -> RunState:
    return RunState(run_id=run_id)


def apply_event(st: RunState, ev: Event) -> RunState:
    """Fold one event into ``st`` in place (and return it). Re-applying an old seq is ignored; an event whose
    payload does not fit the current models (a run from an older version) is recorded as an error, not raised."""
    if ev.seq <= st.last_seq:
        return st
    st.last_seq = ev.seq
    try:
        _apply(st, ev)
    except Exception as exc:  # noqa: BLE001
        st.errors.append(f"event #{ev.seq} {ev.kind} could not be read: {type(exc).__name__}")
    return st


def _apply(st: RunState, ev: Event) -> None:  # noqa: C901 - one branch per event kind
    k, p = ev.kind, ev.payload
    if k == "RunCreated":
        st.created_at = ev.ts
        st.request = p.get("request", "")
        st.backend = p.get("backend", "")
        st.model = p.get("model", "")
        st.personas = list(p.get("personas", []))
        st.status = "intake"
    elif k == "PhaseStarted":
        st.active = {}
        st.phase = p.get("phase", st.phase)
        st.round = int(p.get("round", 0) or 0)
        st.status = PHASE_STATUS.get(st.phase, st.status)
    elif k == "AsicUpdated":
        st.mode = "asic"
        st.asic = dict(p["asic"])
    elif k == "BriefDrafted":
        st.brief = Brief.model_validate(p["brief"])
    elif k == "HumanAsked":
        st.pending = HumanAsk(created_at=ev.ts, **p["ask"])
        st.status = "awaiting_human"
    elif k == "HumanAnswered":
        st.pending = None
        if p.get("kind") == "answer_questions":
            st.answers = [Answer.model_validate(a) for a in p.get("decision", {}).get("answers", [])]
        # back to the phase the question interrupted (a tie can be asked in a design or a fix round)
        st.status = PHASE_STATUS.get(st.phase, "designing" if st.brief_confirmed else "intake")
    elif k == "BriefConfirmed":
        st.brief = Brief.model_validate(p["brief"])
        st.answers = [Answer.model_validate(a) for a in p.get("answers", [])]
        st.brief_confirmed = True
    elif k == "VersionCreated":
        v = CircuitVersion.model_validate(p["version"])
        st.versions[v.id] = v
    elif k == "ProposalSubmitted":
        st.proposals.append(Proposal.model_validate(p["proposal"]))
    elif k == "ProposalChecked":
        st.proposal_checks[p["proposal_id"]] = [CheckResult.model_validate(r) for r in p.get("results", [])]
    elif k == "EvaluationSubmitted":
        st.evaluations.append(Evaluation.model_validate(p["evaluation"]))
    elif k == "RoundResolved":
        st.rounds.append(RoundResult.model_validate(p["result"]))
    elif k == "DissentRecorded":
        st.dissents.append(Dissent.model_validate(p["dissent"]))
    elif k == "DesignDecided":
        st.decision = Decision.model_validate(p["decision"])
        st.final_version_id = st.decision.version_id
    elif k == "VerificationDone":
        st.verifications.append(Verification.model_validate(p["verification"]))
    elif k == "FixDecided":
        d = Decision.model_validate(p["decision"])
        st.fix_decisions.append(d)
        st.final_version_id = d.version_id
    elif k == "Statement":
        st.statements.append(Statement.model_validate(p["statement"]))
    elif k == "StepStarted":
        st.active[p.get("agent", "")] = f"{p.get('step', '')}"
    elif k == "LLMCall":
        rec = p
        st.active.pop(rec.get("agent", ""), None)
        st.llm.calls += 1
        st.llm.input_tokens += int(rec.get("input_tokens", 0) or 0)
        st.llm.output_tokens += int(rec.get("output_tokens", 0) or 0)
        cost = rec.get("cost_usd")
        if cost is not None:
            st.llm.cost_usd = (st.llm.cost_usd or 0.0) + float(cost)
        agent = rec.get("agent", "")
        st.llm.by_agent[agent] = st.llm.by_agent.get(agent, 0) + 1
        m = rec.get("model_name")
        if m and m not in st.llm.models:
            st.llm.models.append(m)
        if rec.get("failed"):
            st.llm.failed += 1
    elif k == "SimRun":
        st.sims.runs += 1
        if p.get("cached"):
            st.sims.cached += 1
        if not p.get("ok", True):
            st.sims.failed += 1
    elif k == "RateLimited":
        st.rate_limit = p.get("status")
        if p.get("reset_at"):
            st.rate_limit = f"{st.rate_limit} (resets at {p['reset_at']})"
    elif k == "Resolved":
        st.pending = None
        st.status = "resolved"
        st.final_version_id = p.get("version_id", st.final_version_id)
        st.outcome = p.get("summary", "")
        st.finished_at = ev.ts
    elif k == "Unresolved":
        st.pending = None
        st.status = "unresolved"
        st.final_version_id = p.get("version_id", st.final_version_id)
        st.outcome = p.get("summary", "")
        st.finished_at = ev.ts
    elif k == "ReportBuilt":
        st.report_path = p.get("path")
        st.pdf_path = p.get("pdf_path")
        st.paper_dir = p.get("paper_dir")
        st.tex_path = p.get("tex_path")
        st.debate_path = p.get("debate_path")
        st.transcript_path = p.get("transcript_path")
        st.phase = "report"
    elif k == "Error":
        st.errors.append(f"{p.get('where', '')}: {p.get('message', '')}".strip(": "))
        if p.get("fatal"):
            st.pending = None
            st.status = "failed"
            st.outcome = p.get("message", "")
            st.finished_at = ev.ts
    elif k == "FabricOpened":
        known = set(FabricInfo.model_fields)
        st.fabric = FabricInfo.model_validate({key: v for key, v in p.items() if key in known})
    elif k == "FabricClosed":
        if st.fabric is None:
            st.fabric = FabricInfo(mode=p.get("stats", {}).get("mode", "local"))
        st.fabric.stats = dict(p.get("stats", {}))
        st.fabric.closed = True
    elif k == "RunStopped":
        st.pending = None
        st.status = "stopped"
        st.outcome = p.get("reason", "stopped")
        st.finished_at = ev.ts


def fold(run_id: str, events: list[Event]) -> RunState:
    st = new_state(run_id)
    for ev in events:
        apply_event(st, ev)
    return st
