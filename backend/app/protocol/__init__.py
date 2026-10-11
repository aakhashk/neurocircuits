"""The deterministic negotiation engine (SPEC 11, 12). Imports only ``app.domain``, stdlib and numpy;
agents, sims and the bench arrive through :mod:`app.protocol.interfaces`."""

from app.protocol.acceptance import (
    AcceptanceResult,
    acceptance_probes,
    bands,
    check,
    issue_build_sheet,
    run_acceptance,
)
from app.protocol.fixes import FixDecision, FixLoopResult, negotiate_fix, run_fix_loop
from app.protocol.phase1 import run_phase1
from app.protocol.phase2 import DebugOutcome, run_phase2

__all__ = [
    "AcceptanceResult",
    "DebugOutcome",
    "FixDecision",
    "FixLoopResult",
    "acceptance_probes",
    "bands",
    "check",
    "issue_build_sheet",
    "negotiate_fix",
    "run_acceptance",
    "run_fix_loop",
    "run_phase1",
    "run_phase2",
]
