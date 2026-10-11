"""Exception types shared by every layer.

The protocol treats ``StepFailed`` as "this agent abstained"; everything else is a real error.
"""

from __future__ import annotations

from typing import Literal


class CircuitCouncilError(Exception):
    """Base class for all application errors."""


class StepFailed(CircuitCouncilError):
    """An agent step did not produce a valid structured output (SPEC 6.3). Logged as an abstention."""

    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


class RateLimited(StepFailed):
    """The backend reported a rate limit (SPEC 10.4). ``allowed_warning``: the protocol lowers concurrency
    to 1; ``rejected``: it pauses the run until ``reset_at`` (UTC ISO-8601, when known)."""

    def __init__(
        self,
        status: Literal["allowed_warning", "rejected"],
        reset_at: str | None = None,
        reason: str = "",
        rate_limit_type: str | None = None,
        utilization: float | None = None,
    ) -> None:
        super().__init__(reason or f"rate limited ({status})")
        self.status = status
        self.reset_at = reset_at
        self.rate_limit_type = rate_limit_type
        self.utilization = utilization


class SimError(CircuitCouncilError):
    """ngspice failed. ``stderr_excerpt`` is shown to agents as a tool error (SPEC 9.1)."""

    def __init__(self, stderr_excerpt: str) -> None:
        super().__init__(stderr_excerpt)
        self.stderr_excerpt = stderr_excerpt


class FaultNotApplicable(CircuitCouncilError):
    """The fault's stage or component is not present in this design (SPEC 14)."""


class BudgetExhausted(CircuitCouncilError):
    """An agent exceeded its per-step tool-call or Monte Carlo budget (SPEC 10.3)."""


class ProbeUnreachable(CircuitCouncilError):
    """The chosen probe cannot be taken on the bench (no pin hint, or the user said so). The protocol turns
    it into a ``probe_unreachable`` escalation (SPEC 12.5) and offers the next best probe. A ``probe_key``
    that is a bare node name (no ``@``) means the whole node is out of reach (every stimulus)."""

    def __init__(self, probe_key: str, reason: str = "") -> None:
        super().__init__(reason or f"probe {probe_key} is unreachable")
        self.probe_key = probe_key
        self.reason = reason


class ProtocolError(CircuitCouncilError):
    """The deterministic protocol reached an inconsistent state."""
