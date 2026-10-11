"""Predictions for phase 2 (SPEC 12.3; CLAUDE.md ``BatchPredictor``): what every probe node reads under a
hypothesis, from a small Monte Carlo transient (or operating point for the DC probe).

Predictors return the **raw** Monte Carlo spread (sample standard deviation, ddof=1; 0 for a single sample).
The SPEC 12.3 measurement noise ``max(0.02 |mu|, 10 mV)`` is added in quadrature by the protocol
(``app.protocol.information.with_measurement_noise``), exactly once.

A sample whose simulation fails is dropped. If every sample fails the predictor raises :class:`SimError`:
the protocol treats that hypothesis-probe pair as uninformative (SPEC 26) instead of being handed a fake,
very wide Gaussian it cannot tell from a real prediction.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Awaitable, Callable

import numpy as np

from app.domain.design import Design, FaultMutation, Prediction, Stimulus
from app.domain.errors import SimError
from app.domain.requirement import RequirementCard
from app.spice.faults import inject
from app.spice.measure import measure_all_nodes_tran
from app.spice.montecarlo import sample_designs
from app.spice.runner import arun_op, arun_tran

__all__ = ["BatchPredictor", "Predictor", "make_predictor", "single_node_predictor"]

#: the same callables as ``app.protocol.interfaces.BatchPredictor`` / ``Predictor`` (spelled here because
#: ``app.spice`` must not import ``app.protocol``, CLAUDE.md layering)
BatchPredictor = Callable[[Design, FaultMutation | None, Stimulus | None], Awaitable[dict[str, Prediction]]]
Predictor = Callable[[Design, FaultMutation | None, str, Stimulus | None], Awaitable[Prediction]]

log = logging.getLogger(__name__)


def _spread(values: list[float]) -> tuple[float, float]:
    """``(mean, sample std)`` of the Monte Carlo values (std 0 for one sample)."""
    arr = np.asarray(values, dtype=float)
    return float(arr.mean()), float(arr.std(ddof=1)) if arr.size > 1 else 0.0


def _samples(
    design: Design, mutation: FaultMutation | None, n_mc: int, tr: float, tc: float, seed: int, requirement: RequirementCard
) -> list[Design]:
    base = design if mutation is None or mutation.is_no_op else inject(design, mutation)
    return sample_designs(base, n_mc, tr, tc, seed, requirement)


def make_predictor(
    requirement: RequirementCard, n_mc: int = 10, seed: int = 0, tol_r: float | None = None, tol_c: float | None = None
) -> BatchPredictor:
    """``predict(design, mutation | None, stimulus | None) -> {node: Prediction}`` over ``design.probe_nodes``.

    ``mutation`` is applied with :func:`app.spice.faults.inject` (``FaultNotApplicable`` propagates: that is a
    bad hypothesis, not a simulation failure). ``stimulus None`` is the DC probe: ``.op`` with the photodiode
    dark, vpp 0 with spread 0; a ``kind="dc"`` stimulus is ``.op`` carrying that constant photocurrent. Samples
    are compiled against ``requirement`` (its supply and op-amp speed; a fault's own override still wins), not
    whatever card the design was compiled with. Raises :class:`SimError` when no sample simulates.
    """
    tr = requirement.tolerance_r if tol_r is None else tol_r
    tc = requirement.tolerance_c if tol_c is None else tol_c

    async def predict(design: Design, mutation: FaultMutation | None, stimulus: Stimulus | None) -> dict[str, Prediction]:
        nodes = list(design.probe_nodes)
        samples = await asyncio.to_thread(_samples, design, mutation, n_mc, tr, tc, seed, requirement)
        dc_probe = stimulus is None or stimulus.kind == "dc"
        if dc_probe:
            results = await asyncio.gather(*(arun_op(s, stimulus) for s in samples), return_exceptions=True)
        else:
            results = await asyncio.gather(*(arun_tran(s, stimulus) for s in samples), return_exceptions=True)
        per_node: dict[str, tuple[list[float], list[float]]] = {n: ([], []) for n in nodes}
        failures: list[SimError] = []
        for r in results:
            if isinstance(r, SimError):
                log.warning("prediction sample dropped: %s", r)
                failures.append(r)
                continue
            if isinstance(r, BaseException):
                raise r
            if dc_probe:
                for n in nodes:
                    per_node[n][0].append(0.0)
                    per_node[n][1].append(float(r.v(n)))
            else:
                for n, (v, d) in measure_all_nodes_tran(r, nodes, stimulus).items():
                    per_node[n][0].append(v)
                    per_node[n][1].append(d)
        if len(failures) == len(results):
            raise SimError(f"every one of {len(results)} prediction samples failed to simulate: {failures[0]}")
        out: dict[str, Prediction] = {}
        for n in nodes:
            vpp_mu, vpp_sigma = _spread(per_node[n][0])
            dc_mu, dc_sigma = _spread(per_node[n][1])
            out[n] = Prediction(vpp_mean=vpp_mu, vpp_sigma=vpp_sigma, dc_mean=dc_mu, dc_sigma=dc_sigma)
        return out

    return predict


def single_node_predictor(batch: BatchPredictor) -> Predictor:
    """Adapt a :data:`BatchPredictor` to the one-node ``Predictor`` seam (cache makes the repeat free)."""

    async def predict(design: Design, mutation: FaultMutation | None, node: str, stimulus: Stimulus | None) -> Prediction:
        all_nodes = await batch(design, mutation, stimulus)
        try:
            return all_nodes[node]
        except KeyError:
            raise SimError(f"node {node!r} is not a probe node of this design ({design.probe_nodes})") from None

    return predict
