"""The six agent tools (SPEC 9.5) as async methods with Pydantic-typed arguments and JSON-serializable
dict returns, usable directly or wrapped by an LLM backend.

- A :class:`StepScope` (agent, phase, round, step, :class:`StepBudget`) is set per agent step with
  :meth:`ToolSurface.begin_step`. The step state lives in a ``ContextVar``, so concurrent agent steps
  (``asyncio.gather`` in the protocol, each step in its own task) sharing one surface each keep their own
  scope, counters and records. Call ``begin_step`` in the task that then makes the tool calls.
- The surface counts tool calls and Monte Carlo runs and answers ``{"error": ..., "error_kind":
  "budget_exhausted", "budget_remaining": ...}`` once a budget is used up (SPEC 10.3) - never an exception.
  Calls that did no work (invalid arguments, unknown ids, a tool not available in this phase) do not use
  the budget but count against :data:`INVALID_CALLS_MAX` per step, after which every call is refused.
- Every call appends a :class:`ToolCallRecord` to ``records``; every ``Measurement`` returned is written to
  ``measurements`` (the protocol's ``MeasurementStore``, or a :class:`LocalMeasurementStore`) under a stable
  id so ``EvaluateOut.evidence_measurement_ids`` can be resolved by the protocol.
- Agents refer to designs by id through the per-run :class:`DesignRegistry`; they never see or pass netlists,
  and the only free text that reaches a deck (``topology_label``) is restricted to a short single-line label.
- ``monte_carlo`` always uses ``CC_MC_SAMPLES`` samples and the surface's fixed seed (SPEC 10.3), so every
  agent's yields are comparable evidence. ``predict_probe`` is phase 2 only (phases ``debug`` / ``fix``).

Every argument model forbids unknown keys, nested ones included (stage specs, fault mutations, stimuli are
tool-local strict copies of the domain models), and ``simulate``'s ``args`` are validated per analysis, so a
misspelled key or a ``null`` frequency is ``invalid_args``, never silently ignored and never an exception.

``error_kind`` is one of ``budget_exhausted``, ``invalid_args``, ``unknown_id``, ``sim_error``,
``fault_not_applicable``, ``not_available``.
"""

from __future__ import annotations

import contextvars
import hashlib
import json
import logging
import math
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Annotated, Any, Literal, Protocol, runtime_checkable

from pydantic import BaseModel, ConfigDict, Field, StrictFloat, StrictInt, ValidationError, model_validator

from app.circuits.compiler import (
    KIT_EXEMPT,
    design_from_specs,
    kit_exempt,
    not_in_kit,
    pin_hints,
    solve_stage,
    with_context,
)
from app.circuits.templates import get_template
from app.circuits.templates.base import rebind
from app.circuits.templates.mfb_bpf import gbw_warning, range_warnings
from app.config import get_settings
from app.domain.debug import make_probe_key, parse_probe_key
from app.domain.design import MEASUREMENT_NAMES, Design, FaultMutation, McSummary, Measurement, Stimulus
from app.domain.errors import BudgetExhausted, FaultNotApplicable, SimError
from app.domain.requirement import RequirementCard
from app.domain.steps import StageSpec
from app.domain.tools import StepBudget, ToolCallRecord
from app.spice import measure
from app.spice.montecarlo import default_spec_fn, mc
from app.spice.predict import BatchPredictor, make_predictor
from app.spice.runner import arun_ac, arun_op, arun_tran
from app.spice.suite import (
    ALL_ANALYSES,
    ac_measurements,
    ac_sweep,
    op_measurements,
    standard_measurements,
    tran_measurements,
)

__all__ = [
    "ERROR_KINDS",
    "INVALID_CALLS_MAX",
    "PHASE2_PHASES",
    "TOOL_NAMES",
    "CompareArgs",
    "CompileDesignArgs",
    "DesignRegistry",
    "LocalMeasurementStore",
    "MeasurementRegistry",
    "MonteCarloArgs",
    "PredictProbeArgs",
    "SimulateArgs",
    "SolveTemplateArgs",
    "StepScope",
    "ToolSurface",
]

log = logging.getLogger(__name__)
TOOL_NAMES: tuple[str, ...] = ("solve_template", "compile_design", "simulate", "monte_carlo", "compare", "predict_probe")
ERROR_KINDS: tuple[str, ...] = (
    "budget_exhausted",
    "invalid_args",
    "unknown_id",
    "sim_error",
    "fault_not_applicable",
    "not_available",
)
PREDICT_MC_SAMPLES = 10
#: calls per step that did no work (bad arguments, unknown ids) before every further call is refused
INVALID_CALLS_MAX = 6
#: phases in which ``predict_probe`` is available (SPEC 9.5 "phase 2 only": bench debug and fix negotiation)
PHASE2_PHASES: frozenset[str] = frozenset({"debug", "fix"})
#: a topology label is a short single-line name (it is written into the deck's title comment)
LABEL_PATTERN = r"^[A-Za-z0-9+._ -]{1,40}$"
ID_PATTERN = r"^[A-Za-z0-9_-]{1,64}$"
#: frequencies an agent may ask ``simulate`` for (the AC sweep widens to cover them)
F_HZ_MIN, F_HZ_MAX = 10.0, 100_000.0
#: largest photodiode current an agent may ask a transient for (1 mA is far beyond any photodiode)
AMP_A_MAX = 1e-3
#: ``predict_probe`` fault mutations an agent may ask for: a scale factor within six decades either way, a set
#: value from 1 aF to 10 Tohm (an open is 1e12 ohm), and per ``set_param``: rails and reference in volts, the
#: op-amp's gain-bandwidth in hertz, the diode polarity as +1 / -1. Beyond these a prediction is no physics.
MUTATION_FACTOR_MIN, MUTATION_FACTOR_MAX = 1e-6, 1e6
MUTATION_VALUE_MIN, MUTATION_VALUE_MAX = 1e-18, 1e13
MUTATION_PARAM_LIMITS: dict[str, tuple[float, float]] = {"vref": (0.0, 12.0), "vcc": (0.0, 12.0), "gbw": (100.0, 1e9)}
#: ``compare`` without ``measurement_names``: the hard-constraint measurements (SPEC 10), not all ~230 rows
COMPARE_DEFAULT_NAMES: tuple[str, ...] = ("rejection_db", "clip_fraction", "headroom_v", "det_v", "f0_actual", "q_actual")
#: card limits ``monte_carlo``'s ``spec`` may override
MC_SPEC_KEYS: frozenset[str] = frozenset({"min_rejection_db", "max_output_v", "detect_threshold_v"})


# --- scope, registry, argument models ----------------------------------------------------------------------


@runtime_checkable
class MeasurementRegistry(Protocol):
    """Where returned measurements go. The protocol injects its ``app.protocol.interfaces.MeasurementStore``
    (same shape); ``app.spice`` cannot import it (layering), so the surface only relies on these two methods."""

    def record(self, measurement: Measurement) -> None: ...

    def get(self, measurement_id: str) -> Measurement | None: ...


class LocalMeasurementStore:
    """Default registry for direct use and tests; mirrors ``app.protocol.interfaces.MeasurementStore``."""

    def __init__(self) -> None:
        self._by_id: dict[str, Measurement] = {}

    def record(self, measurement: Measurement) -> None:
        self._by_id[measurement.id] = measurement

    def get(self, measurement_id: str) -> Measurement | None:
        return self._by_id.get(measurement_id)

    def resolve(self, ids: list[str]) -> list[Measurement]:
        out = []
        for mid in ids:
            m = self._by_id.get(mid)
            if m is None:
                raise KeyError(f"unknown measurement id {mid!r}")
            out.append(m)
        return out

    def __len__(self) -> int:
        return len(self._by_id)


class StepScope(BaseModel):
    """One agent step: who is calling, in which phase / round / step, with what budget."""

    agent: str
    phase: str = "design"
    round: int = 0
    step: int | None = None
    budget: StepBudget = Field(default_factory=StepBudget)


@dataclass
class _StepState:
    """Counters and records of one agent step (held in the surface's ContextVar)."""

    scope: StepScope
    calls: int = 0
    mc_runs: int = 0
    invalid: int = 0
    records: list[ToolCallRecord] = field(default_factory=list)


class DesignRegistry:
    """Per-run ``design_id -> Design`` so that agents refer to designs by id (SPEC 9.5)."""

    def __init__(self) -> None:
        self._by_id: dict[str, Design] = {}

    def register(self, design: Design) -> str:
        self._by_id[design.id] = design
        return design.id

    def get(self, design_id: str) -> Design:
        try:
            return self._by_id[design_id]
        except KeyError:
            raise KeyError(f"unknown design_id {design_id!r}; compile_design returns the ids you may use") from None

    def ids(self) -> list[str]:
        return list(self._by_id)

    def __contains__(self, design_id: object) -> bool:
        return design_id in self._by_id

    def __len__(self) -> int:
        return len(self._by_id)


class _Args(BaseModel):
    """Tool arguments: unknown keys are an error the agent sees, never silently ignored."""

    model_config = ConfigDict(extra="forbid")


# Strict copies of the domain models that appear inside tool arguments: the domain models ignore unknown
# keys (LLM step outputs), a tool call must not ("components" misspelled would compile without the overrides).
class StageSpecArgs(StageSpec):
    model_config = ConfigDict(extra="forbid")


class FaultMutationArgs(FaultMutation):
    """A fault mutation as an agent may pass it: finite, and within :data:`MUTATION_FACTOR_MIN` ...
    :data:`MUTATION_PARAM_LIMITS` (a ``1e300`` value or an infinite factor is ``invalid_args``, not a prediction)."""

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    @model_validator(mode="after")
    def _within_limits(self) -> FaultMutationArgs:
        if self.factor is not None and not MUTATION_FACTOR_MIN <= self.factor <= MUTATION_FACTOR_MAX:
            raise ValueError(f"factor must be between {MUTATION_FACTOR_MIN:g} and {MUTATION_FACTOR_MAX:g}")
        if self.value is not None and not MUTATION_VALUE_MIN <= self.value <= MUTATION_VALUE_MAX:
            raise ValueError(f"value must be between {MUTATION_VALUE_MIN:g} and {MUTATION_VALUE_MAX:g} (ohms or farads)")
        if self.param is not None and self.param_value is not None:
            if self.param == "polarity":
                if self.param_value not in (-1.0, 1.0):
                    raise ValueError("polarity takes param_value +1 or -1")
            else:
                lo, hi = MUTATION_PARAM_LIMITS[self.param]
                unit = "Hz" if self.param == "gbw" else "V"
                if not lo <= self.param_value <= hi:
                    raise ValueError(f"{self.param} must be between {lo:g} and {hi:g} {unit}")
        return self


class StimulusArgs(Stimulus):
    """A stimulus as an agent may pass it: the same limits as ``simulate``'s transient (a sine between
    :data:`F_HZ_MIN` and :data:`F_HZ_MAX`, at most :data:`AMP_A_MAX`), finite; ``kind="dc"`` with ``f_hz`` 0 is a
    constant photocurrent. Without them a 1 uHz sine held every simulation slot until the timeout."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    f_hz: float = Field(ge=0, le=F_HZ_MAX, description=f"sine frequency in Hz, {F_HZ_MIN:g} to {F_HZ_MAX:g}; 0 with kind 'dc'")
    amp_a: float = Field(ge=0, le=AMP_A_MAX, description=f"photodiode current amplitude in amperes, at most {AMP_A_MAX:g}")

    @model_validator(mode="after")
    def _sine_in_band(self) -> StimulusArgs:
        if self.kind == "sine" and self.f_hz < F_HZ_MIN:
            raise ValueError(
                f"a sine needs f_hz between {F_HZ_MIN:g} and {F_HZ_MAX:g} Hz; for the DC probe pass stimulus null"
            )
        if self.kind == "dc" and self.f_hz != 0:
            raise ValueError("a dc stimulus has f_hz 0")
        return self


Frequency = Annotated[StrictFloat | StrictInt, Field(ge=F_HZ_MIN, le=F_HZ_MAX)]


class AcSimArgs(_Args):
    """``simulate(analysis="ac")`` args: extra frequencies (Hz) to report gain at."""

    f_hz: Frequency | list[Frequency] | None = None


class TranSimArgs(_Args):
    """``simulate(analysis="tran")`` args: a sine at ``f_hz`` with ``amp`` (the card's min / max) or ``amp_a``."""

    f_hz: Frequency | None = None
    amp: Literal["min", "max"] | None = None
    amp_a: Annotated[StrictFloat | StrictInt, Field(ge=0.0, le=AMP_A_MAX)] | None = None

    @model_validator(mode="after")
    def _one_amplitude(self) -> TranSimArgs:
        if self.amp is not None and self.amp_a is not None:
            raise ValueError('give "amp" ("min" | "max") or "amp_a" (amperes), not both')
        return self


class OpSimArgs(_Args):
    """``simulate(analysis="op")`` takes no args."""


_SIM_ARG_MODELS: dict[str, type[_Args]] = {"ac": AcSimArgs, "tran": TranSimArgs, "op": OpSimArgs}


class SolveTemplateArgs(_Args):
    template: str = Field(description="tia | mfb_bpf | gain | peak_det")
    params: dict[str, float] = Field(description="template params, e.g. {f0: 2000, Q: 5, gain: 2}")


class CompileDesignArgs(_Args):
    stages: list[StageSpecArgs] = Field(
        min_length=1, description="in signal order, ids by template: tia, bpf1, bpf2, ..., gain, det"
    )
    topology_label: str | None = Field(
        default=None, pattern=LABEL_PATTERN, description="short one-line label (letters, digits, + . _ -); derived when omitted"
    )
    parent_id: str | None = Field(default=None, pattern=ID_PATTERN, description="design this one was derived from")


class SimulateArgs(_Args):
    design_id: str
    analysis: Literal["ac", "tran", "op"]
    args: dict[str, Any] = Field(
        default_factory=dict,
        description='ac: {"f_hz": <Hz or list of extra Hz, 10-100000>}; tran: {"f_hz": 2000, "amp": "min"|"max"} or '
        '{"f_hz": 2000, "amp_a": 2e-6}; op: {}',
    )


class MonteCarloArgs(_Args):
    design_id: str
    spec: dict[str, float] | None = Field(
        default=None,
        description="overrides of the hard limits: min_rejection_db, max_output_v, detect_threshold_v (default: the card)",
    )


class CompareArgs(_Args):
    design_id_a: str
    design_id_b: str
    measurement_names: list[str] = Field(
        default_factory=list,
        description="SPEC 9.4 names (gain_db, rejection_db, f0_actual, q_actual, vpp, dc, clip_fraction, headroom_v, "
        "det_v, settling_s); empty = the hard-constraint set (rejection_db, clip_fraction, headroom_v, det_v, "
        "f0_actual, q_actual)",
    )


class PredictProbeArgs(_Args):
    design_id: str
    fault_mutation: FaultMutationArgs | None = Field(default=None, description="None = the design as built (h0)")
    node: str
    stimulus: StimulusArgs | str | None = Field(
        default=None, description='a Stimulus, a probe key like "bpf1_out@2000Hz/max", or null for the DC probe'
    )


ToolImpl = Callable[[BaseModel], Awaitable[tuple[dict[str, Any], list[Measurement]]]]


# --- the surface ---------------------------------------------------------------------------------------------


class ToolSurface:
    def __init__(
        self,
        requirement: RequirementCard,
        registry: DesignRegistry | None = None,
        measurements: MeasurementRegistry | None = None,
        predictor: BatchPredictor | None = None,
        mc_samples: int | None = None,
        mc_seed: int = 0,
        predictor_for: Callable[[RequirementCard], BatchPredictor] | None = None,
    ) -> None:
        """``predictor`` is used as given; ``predictor_for(card)`` instead builds (or looks up) the predictor for
        the surface's *current* requirement card, so a step bound to a card amended by a constraint event
        predicts with that card (its op-amp speed, supply, tolerances), as the protocol's own predictions do."""
        self.requirement = requirement
        self._predictor_for = predictor_for
        self.registry = registry if registry is not None else DesignRegistry()
        self.measurements: MeasurementRegistry = measurements if measurements is not None else LocalMeasurementStore()
        self.records: list[ToolCallRecord] = []
        self.mc_seed = mc_seed
        self._mc_samples = mc_samples
        self._predictor = predictor
        self._step: contextvars.ContextVar[_StepState | None] = contextvars.ContextVar(
            f"cc_toolsurface_step_{id(self)}", default=None
        )

    # -- step bookkeeping ------------------------------------------------------------------------------------

    def begin_step(self, scope: StepScope) -> None:
        """Start counting against ``scope.budget`` in the current task (and the tasks it spawns)."""
        self._step.set(_StepState(scope=scope))

    def end_step(self) -> list[ToolCallRecord]:
        """Stop enforcing a budget in the current task; returns the records made during the step."""
        state = self._step.get()
        self._step.set(None)
        return list(state.records) if state is not None else []

    @property
    def scope(self) -> StepScope | None:
        state = self._step.get()
        return state.scope if state is not None else None

    @staticmethod
    def _remaining_of(state: _StepState | None) -> dict[str, int | None]:
        if state is None:
            return {"tool_calls": None, "mc_runs": None}
        b = state.scope.budget
        return {"tool_calls": max(0, b.max_tool_calls - state.calls), "mc_runs": max(0, b.max_mc_runs - state.mc_runs)}

    @property
    def remaining(self) -> dict[str, int | None]:
        return self._remaining_of(self._step.get())

    @property
    def mc_samples(self) -> int:
        return self._mc_samples if self._mc_samples is not None else get_settings().mc_samples

    @property
    def predictor(self) -> BatchPredictor:
        if self._predictor is not None:
            return self._predictor
        if self._predictor_for is not None:
            return self._predictor_for(self.requirement)
        self._predictor = make_predictor(self.requirement, n_mc=PREDICT_MC_SAMPLES)
        return self._predictor

    @classmethod
    def tool_specs(cls) -> dict[str, tuple[type[BaseModel], str]]:
        """``name -> (argument model, description)`` for the LLM backends to build tool schemas from."""
        return {
            "solve_template": (SolveTemplateArgs, "Solve one template's params into kit component values (ideal and rounded)."),
            "compile_design": (CompileDesignArgs, "Build and compile a design from stage specs; returns its design_id."),
            "simulate": (SimulateArgs, "Run an ac / tran / op analysis on a design and return measurements."),
            "monte_carlo": (MonteCarloArgs, "Monte Carlo yield of a design against the hard constraints (1 per step, fixed samples)."),
            "compare": (CompareArgs, "Side-by-side table of two designs' measurements."),
            "predict_probe": (PredictProbeArgs, "What a probe would read under a fault hypothesis (phase 2 only)."),
        }

    # -- the generic call path -------------------------------------------------------------------------------

    def _record(self, state: _StepState | None, tool: str, args: dict[str, Any], **fields: Any) -> ToolCallRecord:
        scope = state.scope if state is not None else None
        rec = ToolCallRecord(
            agent=scope.agent if scope else "direct",
            phase=scope.phase if scope else "direct",
            round=scope.round if scope else 0,
            step=scope.step if scope else None,
            tool=tool,
            args=args,
            **fields,
        )
        self.records.append(rec)
        if state is not None:
            state.records.append(rec)
        return rec

    def _error(self, state: _StepState | None, kind: str, message: str) -> dict[str, Any]:
        return {"error": message, "error_kind": kind, "budget_remaining": self._remaining_of(state)}

    async def _call(
        self,
        tool: str,
        kwargs: dict[str, Any],
        model: type[BaseModel],
        impl: ToolImpl,
        is_mc: bool = False,
        phases: frozenset[str] | None = None,
        full_measurements: bool = True,
    ) -> dict[str, Any]:
        t0 = time.perf_counter()
        plain_args = _jsonable_args(kwargs)
        state = self._step.get()  # captured once: records and counters belong to this step
        if state is not None:
            b = state.scope.budget
            msg = None
            if state.invalid >= INVALID_CALLS_MAX:
                msg = f"budget exhausted: {INVALID_CALLS_MAX} calls with invalid arguments this step"
            elif state.calls >= b.max_tool_calls:
                msg = f"budget exhausted: {b.max_tool_calls} of {b.max_tool_calls} tool calls used this step"
            elif is_mc and state.mc_runs >= b.max_mc_runs:
                msg = f"budget exhausted: {b.max_mc_runs} of {b.max_mc_runs} Monte Carlo runs used this step"
            if msg is not None:
                self._record(state, tool, plain_args, ok=False, error=msg, result_summary="budget exhausted")
                return self._error(state, "budget_exhausted", str(BudgetExhausted(msg)))
        try:
            args = model.model_validate(kwargs)
        except ValidationError as exc:
            return self._no_work(state, tool, plain_args, "invalid_args", f"invalid arguments for {tool}: {exc.errors(include_url=False)}", t0)
        if phases is not None and state is not None and state.scope.phase not in phases:
            return self._no_work(
                state, tool, plain_args, "not_available",
                f"{tool} is only available in phase 2 ({', '.join(sorted(phases))}), not in {state.scope.phase!r}", t0,
            )  # fmt: skip
        if state is not None:
            state.calls += 1
            state.mc_runs += int(is_mc)
        try:
            payload, ms = await impl(args)
        except SimError as exc:
            return self._fail(state, tool, plain_args, "sim_error", f"simulation failed: {exc}", t0)
        except FaultNotApplicable as exc:  # a hypothesis about a stage the design lacks: no simulation ran
            self._refund(state, is_mc)
            return self._no_work(state, tool, plain_args, "fault_not_applicable", str(exc), t0)
        except KeyError as exc:
            self._refund(state, is_mc)
            return self._no_work(state, tool, plain_args, "unknown_id", str(exc.args[0]) if exc.args else str(exc), t0)
        except (ValueError, TypeError, ZeroDivisionError, OverflowError) as exc:
            self._refund(state, is_mc)
            return self._no_work(state, tool, plain_args, "invalid_args", _plain_error(exc), t0)
        for m in ms:
            self.measurements.record(m)
        latency = int((time.perf_counter() - t0) * 1000)
        if full_measurements:
            payload["measurements"] = [_measurement_dict(m) for m in ms] if ms else payload.get("measurements", [])
        payload["measurement_ids"] = [m.id for m in ms]
        self._record(
            state,
            tool,
            plain_args,
            result_summary=str(payload.get("summary", ""))[:300],
            measurement_ids=[m.id for m in ms],
            latency_ms=latency,
        )
        payload["budget_remaining"] = self._remaining_of(state)
        return payload

    @staticmethod
    def _refund(state: _StepState | None, is_mc: bool) -> None:
        if state is not None:
            state.calls -= 1
            state.mc_runs -= int(is_mc)

    def _no_work(self, state: _StepState | None, tool: str, args: dict[str, Any], kind: str, message: str, t0: float) -> dict[str, Any]:
        """An error before any simulation: no budget used, counts against the invalid-call cap."""
        if state is not None:
            state.invalid += 1
        return self._fail(state, tool, args, kind, message, t0)

    def _fail(self, state: _StepState | None, tool: str, args: dict[str, Any], kind: str, message: str, t0: float) -> dict[str, Any]:
        latency = int((time.perf_counter() - t0) * 1000)
        self._record(state, tool, args, ok=False, error=message, result_summary=kind, latency_ms=latency)
        return self._error(state, kind, message)

    # -- tools -------------------------------------------------------------------------------------------------

    async def solve_template(self, **kwargs: Any) -> dict[str, Any]:
        async def impl(a: SolveTemplateArgs) -> tuple[dict[str, Any], list[Measurement]]:
            template = get_template(a.template)
            comps = rebind(solve_stage(a.template, dict(a.params), self.requirement), a.template)
            actual = template.actual_params(comps)
            avail = self.requirement.available_values
            exempt = {c.ref for c in comps if (a.template, c.role) in KIT_EXEMPT}
            rows = []
            for c in comps:
                pool = avail.resistors if c.kind == "R" else avail.capacitors if c.kind == "C" else None
                in_kit = True if pool is None else any(math.isclose(c.value, v, rel_tol=1e-6) for v in pool)
                rows.append(
                    {
                        "role": c.role,
                        "kind": c.kind,
                        "value": c.value,
                        "ideal_value": c.ideal_value,
                        "rounding_error": c.rounding_error,
                        "in_kit": in_kit,
                        "kit_exempt": c.ref in exempt,
                        "model": c.model,
                    }
                )
            return (
                {
                    "template": a.template,
                    "params": dict(a.params),
                    "actual": actual,
                    "components": rows,
                    "warnings": self._mfb_warnings(a.params, comps) if a.template == "mfb_bpf" else [],
                    "summary": f"{a.template}: " + ", ".join(f"{r['role']}={r['value']:.4g}" for r in rows),
                },
                [],
            )

        return await self._call("solve_template", kwargs, SolveTemplateArgs, impl)

    async def compile_design(self, **kwargs: Any) -> dict[str, Any]:
        async def impl(a: CompileDesignArgs) -> tuple[dict[str, Any], list[Measurement]]:
            design = design_from_specs(a.stages, self.requirement, a.topology_label, a.parent_id)
            self.registry.register(design)
            missing = not_in_kit(design, self.requirement.available_values)
            warnings = [
                f"{s.stage_id}: {w}" for s in design.stages if s.template == "mfb_bpf" for w in self._mfb_warnings(s.actual, s.components)
            ]
            return (
                {
                    "design_id": design.id,
                    "topology_label": design.topology_label,
                    "probe_nodes": list(design.probe_nodes),
                    "opamp_count": design.opamp_count,
                    "stages": [_stage_dict(s) for s in design.stages],
                    "not_in_kit": missing,
                    "kit_exempt": kit_exempt(design),
                    "warnings": warnings,
                    "pin_hints": pin_hints(design),
                    "summary": f"{design.topology_label} compiled as {design.id} ({design.opamp_count} op-amps"
                    + (f", {len(missing)} parts not in kit)" if missing else ")"),
                },
                [],
            )

        return await self._call("compile_design", kwargs, CompileDesignArgs, impl)

    async def simulate(self, **kwargs: Any) -> dict[str, Any]:
        async def impl(a: SimulateArgs) -> tuple[dict[str, Any], list[Measurement]]:
            design = with_context(self.registry.get(a.design_id), self.requirement)
            req = self.requirement
            sim_args = _SIM_ARG_MODELS[a.analysis].model_validate(a.args)
            if isinstance(sim_args, AcSimArgs):
                extra = _extra_freqs(sim_args.f_hz)
                ac = await arun_ac(design, *ac_sweep(req, extra))
                ms = ac_measurements(design, req, ac, extra)
                stim: Stimulus | None = None
                sim_ids = [ac.sim_id]
            elif isinstance(sim_args, TranSimArgs):
                stim = self._stimulus_from_args(sim_args)
                tr = await arun_tran(design, stim)
                ms = tran_measurements(design, tr, stim)
                sim_ids = [tr.sim_id]
            else:
                op = await arun_op(design)
                ms = op_measurements(design, op)
                stim = None
                sim_ids = [op.sim_id]
            return (
                {
                    "design_id": a.design_id,
                    "analysis": a.analysis,
                    "stimulus": stim.model_dump() if stim else None,
                    "sim_ids": sim_ids,
                    "summary": _summarise(ms),
                },
                ms,
            )

        return await self._call("simulate", kwargs, SimulateArgs, impl)

    async def monte_carlo(self, **kwargs: Any) -> dict[str, Any]:
        async def impl(a: MonteCarloArgs) -> tuple[dict[str, Any], list[Measurement]]:
            design = self.registry.get(a.design_id)
            req = self.requirement
            overrides = dict(a.spec or {})
            unknown = sorted(set(overrides) - MC_SPEC_KEYS)
            if unknown:
                raise ValueError(f"spec only takes {sorted(MC_SPEC_KEYS)}, not {unknown}")
            for k, v in overrides.items():
                if not math.isfinite(v):
                    raise ValueError(f"spec {k} must be a finite number")
            if overrides:
                req = req.model_copy(update={k: float(v) for k, v in overrides.items()})
            n, seed = self.mc_samples, self.mc_seed
            summary = await mc(design, req, n, spec_fn=default_spec_fn(req, design), seed=seed)
            spec = _effective_spec(req)
            # the sim id names the limits the yield was computed against (SPEC 9.5 "every number traceable")
            m = measure.mc_yield(summary, sim_id=f"mc:{a.design_id}:{seed}:{n}:{_spec_hash(spec)}")
            note = " against overridden limits " + ", ".join(f"{k}={v:g}" for k, v in sorted(overrides.items())) if overrides else ""
            return (
                {
                    "design_id": a.design_id,
                    **_mc_dict(summary),
                    "spec": spec,
                    "spec_overrides": overrides,
                    "summary": f"yield {summary.yield_:.0%} of {n} samples{note}",
                },
                [m],
            )

        return await self._call("monte_carlo", kwargs, MonteCarloArgs, impl, is_mc=True)

    async def compare(self, **kwargs: Any) -> dict[str, Any]:
        async def impl(a: CompareArgs) -> tuple[dict[str, Any], list[Measurement]]:
            unknown = sorted(set(a.measurement_names) - set(MEASUREMENT_NAMES))
            if unknown:
                raise ValueError(f"unknown measurement names {unknown}; choose from {list(MEASUREMENT_NAMES)}")
            names = set(a.measurement_names or COMPARE_DEFAULT_NAMES)
            da, db = self.registry.get(a.design_id_a), self.registry.get(a.design_id_b)
            analyses = tuple(x for x in ALL_ANALYSES if x != "op")
            ms_a = await standard_measurements(da, self.requirement, analyses)
            ms_b = await standard_measurements(db, self.requirement, analyses)
            sig = self.requirement.input_signal
            rows = []
            kept: list[Measurement] = []
            index_b = {_key(m): m for m in ms_b if m.name in names}
            for m in ms_a:
                if m.name not in names:
                    continue
                other = index_b.pop(_key(m), None)
                kept.append(m)
                if other is not None:
                    kept.append(other)
                rows.append(_row(m, other, sig.amp_min_a, sig.amp_max_a))
            for other in index_b.values():  # a node only design b has (a third filter)
                kept.append(other)
                rows.append(_row(None, other, sig.amp_min_a, sig.amp_max_a))
            return (
                {
                    "design_id_a": a.design_id_a,
                    "design_id_b": a.design_id_b,
                    "measurement_names": sorted(names),
                    "rows": rows,
                    "summary": f"{len(rows)} rows compared ({', '.join(sorted(names))})",
                },
                kept,
            )

        # rows carry the values and both measurement ids; the full measurement dicts would only repeat them
        return await self._call("compare", kwargs, CompareArgs, impl, full_measurements=False)

    async def predict_probe(self, **kwargs: Any) -> dict[str, Any]:
        async def impl(a: PredictProbeArgs) -> tuple[dict[str, Any], list[Measurement]]:
            design = with_context(self.registry.get(a.design_id), self.requirement)
            stim: Stimulus | str | None = a.stimulus
            node = a.node.strip().lower()  # probe keys and node lookups are case-insensitive
            if isinstance(stim, str):
                sig = self.requirement.input_signal
                key_node, stim = parse_probe_key(stim, sig.amp_min_a, sig.amp_max_a)
                if node and node != key_node:
                    raise ValueError(f"node {node!r} and the probe key's node {key_node!r} differ; give one node")
                node = key_node
            if node not in design.probe_nodes:
                raise ValueError(f"node {node!r} is not a probe node of {a.design_id}: {design.probe_nodes}")
            preds = await self.predictor(design, a.fault_mutation, stim)
            p = preds[node]
            return (
                {
                    "design_id": a.design_id,
                    "node": node,
                    "stimulus": stim.model_dump() if stim else None,
                    "fault_mutation": a.fault_mutation.model_dump(exclude_none=True) if a.fault_mutation else None,
                    "prediction": p.model_dump(),
                    "all_nodes": {k: v.model_dump() for k, v in preds.items()},
                    "note": "spread of a 10-sample Monte Carlo; bench readings also carry measurement noise",
                    "summary": f"{node}: vpp {p.vpp_mean:.3f}±{p.vpp_sigma:.3f} V, dc {p.dc_mean:.3f}±{p.dc_sigma:.3f} V",
                },
                [],
            )

        return await self._call("predict_probe", kwargs, PredictProbeArgs, impl, phases=PHASE2_PHASES)

    # -- helpers ----------------------------------------------------------------------------------------------

    def _mfb_warnings(self, params: dict[str, float], comps: list) -> list[str]:
        out = range_warnings(comps)
        f0, q = float(params.get("f0", 0.0)), float(params.get("Q", 0.0))
        note = gbw_warning(f0, q, self.requirement.opamp_gbw_hz) if f0 > 0 and q > 0 else None
        return out + ([note] if note else [])

    def _stimulus_from_args(self, args: TranSimArgs) -> Stimulus:
        sig = self.requirement.input_signal
        f_hz = float(args.f_hz) if args.f_hz is not None else self.requirement.target_f0_hz
        if args.amp_a is not None:
            amp = float(args.amp_a)
        else:
            amp = sig.amp_min_a if args.amp == "min" else sig.amp_max_a
        return Stimulus(f_hz=f_hz, amp_a=amp, kind="sine")


# --- serialization helpers -------------------------------------------------------------------------------------


def _extra_freqs(raw: float | list[float] | None) -> list[float]:
    """``f_hz`` of a validated AC call: absent, one frequency, or a list of frequencies."""
    if raw is None:
        return []
    if isinstance(raw, list):
        return [float(f) for f in raw]
    return [float(raw)]


def _plain_error(exc: Exception) -> str:
    """A short message for an argument error (pydantic's list of errors without the URLs)."""
    if isinstance(exc, ValidationError):
        parts = [f"{'.'.join(str(x) for x in e['loc']) or 'args'}: {e['msg']}" for e in exc.errors(include_url=False)]
        return "invalid arguments: " + "; ".join(parts)
    return str(exc)


def _effective_spec(req: RequirementCard) -> dict[str, Any]:
    """The limits and conditions a Monte Carlo yield was computed against."""
    return {
        "min_rejection_db": req.min_rejection_db,
        "max_output_v": req.max_output_v,
        "detect_threshold_v": req.detect_threshold_v,
        "supply_v": req.supply_v,
        "opamp_gbw_hz": req.opamp_gbw_hz,
        "target_f0_hz": req.target_f0_hz,
        "reject_f_hz": list(req.reject_f_hz),
        "amp_min_a": req.input_signal.amp_min_a,
        "amp_max_a": req.input_signal.amp_max_a,
        "tolerance_r": req.tolerance_r,
        "tolerance_c": req.tolerance_c,
    }


def _spec_hash(spec: dict[str, Any]) -> str:
    return hashlib.sha256(json.dumps(spec, sort_keys=True).encode("utf-8")).hexdigest()[:12]


def _at(m: Measurement, amp_min: float, amp_max: float) -> str | None:
    """Where a measurement was taken, compactly: ``"2500Hz"`` (AC), ``"2000Hz/max"`` (transient), ``None``."""
    if m.stimulus is None:
        return None
    if m.stimulus.amp_a == 0:
        return f"{m.stimulus.f_hz:g}Hz"
    try:
        return make_probe_key("", m.stimulus, amp_min, amp_max).removeprefix("@")
    except ValueError:  # an amplitude that is neither the card's min nor max
        return f"{m.stimulus.f_hz:g}Hz/{m.stimulus.amp_a:g}A"


def _row(a: Measurement | None, b: Measurement | None, amp_min: float, amp_max: float) -> dict[str, Any]:
    m = a if a is not None else b
    assert m is not None
    return {
        "name": m.name,
        "node": m.node,
        "at": _at(m, amp_min, amp_max),
        "unit": m.unit,
        "a": _finite(a.value) if a is not None else None,
        "b": _finite(b.value) if b is not None else None,
        "delta": _finite(b.value - a.value) if a is not None and b is not None else None,
        "id_a": a.id if a is not None else None,
        "id_b": b.id if b is not None else None,
    }


def _finite(v: float) -> float | None:
    return float(v) if math.isfinite(v) else None


def _measurement_dict(m: Measurement) -> dict[str, Any]:
    d = m.model_dump(mode="json")
    d["value"] = _finite(m.value)
    return d


def _stage_dict(s) -> dict[str, Any]:
    return {
        "stage_id": s.stage_id,
        "template": s.template,
        "params": dict(s.params),
        "actual": dict(s.actual),
        "components": [
            {"ref": c.ref, "role": c.role, "kind": c.kind, "value": c.value, "ideal_value": c.ideal_value, "rounding_error": c.rounding_error}
            for c in s.components
        ],
    }


def _mc_dict(s: McSummary) -> dict[str, Any]:
    f0_stats = {
        stage: {"mean": float(sum(v) / len(v)), "min": min(v), "max": max(v), "n": len(v)}
        for stage, v in s.f0_actual_samples.items()
        if v
    }
    return {
        "yield": s.yield_,
        "n": s.n,
        "seed": s.seed,
        "simulated": s.notes.get("simulated"),
        "fails_by_stage": dict(s.fails_by_stage),
        "fail_reasons": dict(s.fail_reasons),
        "fail_examples": list(s.notes.get("fail_examples", [])),
        "sim_failures": s.sim_failures,
        "stage_f0": f0_stats,
        "histograms": {k: v.model_dump() for k, v in s.histograms.items()},
    }


def _key(m: Measurement) -> tuple:
    stim = (m.stimulus.f_hz, m.stimulus.amp_a, m.stimulus.kind) if m.stimulus else None
    return (m.name, m.node, stim)


def _summarise(ms: list[Measurement]) -> str:
    parts = []
    for m in ms:
        if m.name in ("rejection_db", "det_v", "clip_fraction", "f0_actual") or (m.name == "vpp" and m.node == "gain_out"):
            where = m.node or ""
            if m.name == "rejection_db" and m.stimulus is not None:
                where += f"@{m.stimulus.f_hz:g}Hz"
            parts.append(f"{m.name}({where})={m.value:.3g}{m.unit}")
    return "; ".join(parts[:10])


def _jsonable_args(kwargs: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in kwargs.items():
        if isinstance(v, BaseModel):
            out[k] = v.model_dump(mode="json")
        elif isinstance(v, list):
            out[k] = [x.model_dump(mode="json") if isinstance(x, BaseModel) else x for x in v]
        else:
            out[k] = v
    return out
