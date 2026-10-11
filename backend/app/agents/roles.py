"""The five council roles (SPEC 10): objective, hard constraint, phase-2 bias, phase membership, prompts, and
:func:`build_council`, which turns them into :class:`~app.agents.base.CouncilAgent` instances.

The system prompts are the files ``app/agents/prompts/<role>.md``; every one ends with
``prompts/_common.md`` verbatim (the SPEC 10.2 rules, the tool list and the output contract), so a backend can
read the role file on its own (the ``agent_sdk`` and ``pydantic_ai`` backends do).
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from typing import TYPE_CHECKING, Literal

from app.config import Settings, get_settings
from app.domain.roles import AGENT_ROLES, PHASE1_ROLES, PHASE2_ROLES
from app.domain.tools import StepBudget

if TYPE_CHECKING:  # pragma: no cover - typing only
    from app.agents.base import CouncilAgent, SurfaceFactory
    from app.llm.backends import AgentBackend
    from app.protocol.interfaces import EventSink

__all__ = [
    "PROMPTS_DIR",
    "ROLE_SPECS",
    "RoleSpec",
    "build_council",
    "common_prompt",
    "prompt_path",
    "system_prompt",
]

PROMPTS_DIR = Path(__file__).resolve().parent / "prompts"
COMMON_FILE = "_common.md"


@dataclass(frozen=True)
class RoleSpec:
    """SPEC 10 table row for one role."""

    role: str
    objective: str
    formula: str
    hard_constraint: str
    bias_kinds: tuple[str, ...]
    bias_text: str
    phases: tuple[int, ...]
    #: the measurement names the role cites (SPEC 9.4)
    measurements: tuple[str, ...]


ROLE_SPECS: dict[str, RoleSpec] = {
    "selectivity": RoleSpec(
        role="selectivity",
        objective="Reject the neighbouring beacons: rejection at each reject frequency, normalised and averaged.",
        formula="mean over reject f of clamp((rejection_db(f) - min_rejection_db) / 20, 0, 1)",
        hard_constraint="rejection_db < min_rejection_db at any reject frequency",
        bias_kinds=("value_wrong", "wrong_cap_decade"),
        bias_text="mistuned stage, wrong C",
        phases=(1, 2),
        measurements=("rejection_db", "gain_db", "f0_actual", "q_actual"),
    ),
    "robustness": RoleSpec(
        role="robustness",
        objective="Boards built from real parts must work: the Monte Carlo yield.",
        formula="mc_yield",
        hard_constraint="mc_yield < 0.5",
        bias_kinds=("value_wrong",),
        bias_text="tolerance drift, high-Q sensitivity",
        phases=(1, 2),
        measurements=("mc_yield", "q_actual", "rejection_db", "det_v", "headroom_v"),
    ),
    "headroom": RoleSpec(
        role="headroom",
        objective="Keep signals away from the rails and the detector above its threshold.",
        formula="clamp(min headroom_v at amp_max / (supply_v / 2), 0, 1) * (1 - clip_fraction at amp_max)",
        hard_constraint="clip_fraction > 0.02 at amp_max; det_v < detect_threshold_v at amp_min",
        bias_kinds=("opamp_slow", "supply_sag"),
        bias_text="clipping, GBW limit, supply sag",
        phases=(1, 2),
        measurements=("headroom_v", "clip_fraction", "det_v", "vpp", "dc"),
    ),
    "kit": RoleSpec(
        role="kit",
        objective="Build it from the kit with little rounding error, few extra values and one op-amp package.",
        formula="1 - mean rounding error - 0.1 * distinct values beyond kit - 0.2 * extra MCP6004 packages",
        hard_constraint="any component value not in available_values",
        bias_kinds=("value_wrong", "wrong_cap_decade"),
        bias_text="wrong part placed, value misread",
        phases=(1, 2),
        measurements=("gain_db", "rejection_db"),
    ),
    "assembly": RoleSpec(
        role="assembly",
        objective="Find wiring faults (phase 2 only); rates fixes by how few parts there are to wire wrong.",
        formula="n/a in phase 1; fixes: clamp(1 - 0.02 * parts beyond 10 - 0.1 * extra MCP6004 packages, 0, 1)",
        hard_constraint="none",
        bias_kinds=("open", "short", "swapped", "missing_vref", "reversed_diode"),
        bias_text="open/short/swapped/missing vref/wrong row",
        phases=(2,),
        measurements=("vpp", "dc", "det_v"),
    ),
}
assert tuple(ROLE_SPECS) == AGENT_ROLES


def prompt_path(role: str) -> Path:
    if role not in ROLE_SPECS:
        raise KeyError(f"unknown council role {role!r}; choose one of {AGENT_ROLES}")
    return PROMPTS_DIR / f"{role}.md"


@cache
def common_prompt() -> str:
    """``prompts/_common.md``: the SPEC 10.2 rules, the tools and the output contract."""
    return (PROMPTS_DIR / COMMON_FILE).read_text(encoding="utf-8")


@cache
def system_prompt(role: str) -> str:
    """The role's full system prompt (``prompts/<role>.md``, which already ends with ``_common.md``)."""
    return prompt_path(role).read_text(encoding="utf-8")


def _backend_for(backend: object, role: str) -> AgentBackend:
    """One backend for all roles, a ``role -> backend`` mapping, or a factory called with the role (so a
    ``CC_MODEL_AGENT_<ROLE>=test:...`` override can give one role the test backend)."""
    if hasattr(backend, "run_step"):
        return backend  # type: ignore[return-value]
    if isinstance(backend, Mapping):
        return backend[role]
    if callable(backend):
        return backend(role)
    raise TypeError(f"expected an AgentBackend, a role mapping or a factory, not {type(backend).__name__}")


def build_council(
    backend: AgentBackend | Callable[[str], AgentBackend] | Mapping[str, AgentBackend],
    surface_factory: SurfaceFactory,
    budget: StepBudget | None = None,
    sink: EventSink | None = None,
    phase: Literal[1, 2] = 2,
    *,
    settings: Settings | None = None,
) -> list[CouncilAgent]:
    """The council for ``phase``: the four phase-1 roles, or all five for phase 2 (SPEC 10). The engine takes
    the five-member council and uses the phase-1 roles among them for the design negotiation.

    Each agent logs the model ``CC_MODEL_AGENT_<ROLE>`` / ``CC_MODEL`` resolves to (``Settings.resolve_model``);
    the backend resolves the same name from the role it is given in ``run_step``.
    """
    from app.agents.base import CouncilAgent

    if phase not in (1, 2):
        raise ValueError(f"phase must be 1 or 2, not {phase!r}")
    settings = settings or get_settings()
    roles = PHASE1_ROLES if phase == 1 else PHASE2_ROLES
    council = []
    for role in roles:
        agent_backend = _backend_for(backend, role)
        council.append(
            CouncilAgent(
                role,
                agent_backend,
                surface_factory,
                budget=budget,
                sink=sink,
                model_name=_model_name(settings, role, agent_backend),
            )
        )
    return council


def _model_name(settings: Settings, role: str, backend: object) -> str:
    """The model the role's steps are logged under: ``CC_MODEL_AGENT_<ROLE>`` / ``CC_MODEL``, except on the test
    backend, which answers every role itself (``CC_LLM_BACKEND=test`` with ``CC_MODEL=sonnet`` runs no Sonnet)."""
    name = settings.resolve_model(role, "agent")
    if getattr(backend, "name", None) == "test" and not name.startswith("test"):
        return str(getattr(backend, "model_name", "") or "test")
    return name
