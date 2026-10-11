"""Exception types shared by every layer. ``StepFailed`` means "this agent abstained"; the rest are real errors."""

from __future__ import annotations

from typing import Literal


class CircuitCouncilError(Exception):
    """Base class for all application errors."""


class StepFailed(CircuitCouncilError):
    """An agent step produced no valid structured output. The council logs it as an abstention."""

    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


class RateLimited(StepFailed):
    """The backend reported a usage limit. ``rejected`` pauses the run until ``reset_at`` (UTC ISO-8601)."""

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
    """ngspice failed, or the netlist could not be simulated. ``stderr_excerpt`` is shown to agents."""

    def __init__(self, stderr_excerpt: str) -> None:
        super().__init__(stderr_excerpt)
        self.stderr_excerpt = stderr_excerpt


class DeckRefused(SimError):
    """The netlist contains something that could make ngspice do more than simulate."""


class BudgetExhausted(CircuitCouncilError):
    """An agent exceeded its per-step tool-call budget."""


class ProtocolError(CircuitCouncilError):
    """The deterministic council reached an inconsistent state."""
