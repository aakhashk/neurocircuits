"""Expected information gain, Bayesian belief updates and hypothesis bookkeeping (SPEC 12.2-12.4).

Pure numeric code on top of numpy: predictions arrive as data (``Prediction`` per hypothesis), nothing here
simulates. Conventions:

- A hypothesis without a usable prediction for a probe is **uninformative** for it (SPEC 26: a failed sim is
  not evidence): its posterior share is left exactly as it was and the readings only move mass among the
  hypotheses that do predict. "Unusable" = missing or non-finite (a predictor whose every sample failed
  raises ``SimError``, which the drivers turn into "missing").
- Likelihoods are Gaussian in ``vpp`` and ``dc`` (SPEC 12.4); a missing or non-finite reading is skipped.
- Predictors return the raw Monte Carlo spread; the SPEC 12.3 bench noise
  ``sigma_meas = max(0.02 * |mu|, 0.01 V)`` is added in quadrature by the protocol drivers, exactly once, with
  :func:`with_measurement_noise` (``app.spice.predict`` documents the same split).
- The catch-all (``h0``, "no fault / unmodeled") follows the nominal prediction like any other hypothesis,
  **floored** per reading at a broad "unexplained" density ``w / range`` (:class:`CatchAll`):
  ``p(y | h0) = max(N(y | nominal), w / range)``. Where the nominal Gaussian explains a reading at all, h0 is
  scored exactly like a fault hypothesis that predicts the same reading (a probe that cannot tell them apart
  carries no information and moves nothing); a reading far from every modelled fault falls to the floor,
  where only h0 still has density, so it flows to h0 (SPEC 12.5 ``unmodeled``). docs/decisions.md ("M2 review
  round 2") explains why this replaced the ``(1 - w) N + w / range`` mixture.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence

import numpy as np
from pydantic import BaseModel, Field

from app.domain.debug import H0_ID, Hypothesis
from app.domain.design import Prediction
from app.domain.steps import EigRow, HypothesisSpec

#: likelihood floor (SPEC 12.4 guard against an all-zero likelihood), relative to the best hypothesis
LIKELIHOOD_FLOOR = 1e-300
#: SPEC 12.3 measurement noise: relative part and absolute floor in volts
NOISE_REL = 0.02
NOISE_ABS_V = 0.01
#: SPEC 12.3: ties in EIG within this fraction are broken by the bidders' credibility
EIG_TIE = 0.05
#: SPEC 12.2: base rate for a fault kind the library does not list
DEFAULT_BASE_RATE = 0.05
_SIGMA_FLOOR = 1e-12


class CatchAll(BaseModel):
    """The floor under the catch-all hypothesis' likelihood (see module notes): ``weight / range_v`` per volt."""

    hypothesis_id: str = H0_ID
    weight: float = Field(default=0.1, gt=0.0, lt=1.0, description="probability mass of the broad 'unexplained' floor")
    range_v: float = Field(default=3.3, gt=0.0, description="width of the range the floor spreads over, volts")


# --- entropy, noise, usable predictions --------------------------------------------------------------------


def entropy_bits(p: Mapping[str, float] | Sequence[float] | np.ndarray) -> float:
    """Shannon entropy in bits of a (possibly unnormalized) distribution; zero entries are skipped."""
    values = np.asarray(list(p.values()) if isinstance(p, Mapping) else p, dtype=float)
    total = float(values.sum())
    if total <= 0.0:
        return 0.0
    q = values[values > 0.0] / total
    return float(max(0.0, -(q * np.log2(q)).sum()))


def with_measurement_noise(prediction: Prediction) -> Prediction:
    """Add the SPEC 12.3 bench noise in quadrature to both spreads (the drivers call it once per prediction)."""

    def widen(mu: float, sigma: float) -> float:
        meas = max(NOISE_REL * abs(mu), NOISE_ABS_V)
        return math.sqrt(sigma * sigma + meas * meas)

    return Prediction(
        vpp_mean=prediction.vpp_mean,
        vpp_sigma=widen(prediction.vpp_mean, prediction.vpp_sigma),
        dc_mean=prediction.dc_mean,
        dc_sigma=widen(prediction.dc_mean, prediction.dc_sigma),
    )


def is_informative(prediction: Prediction | None) -> bool:
    """False for a missing prediction or a non-finite one."""
    if prediction is None:
        return False
    values = (prediction.vpp_mean, prediction.vpp_sigma, prediction.dc_mean, prediction.dc_sigma)
    return all(math.isfinite(v) for v in values)


def usable(predictions: Mapping[str, Prediction]) -> dict[str, Prediction]:
    """The informative subset of ``predictions`` (see :func:`is_informative`)."""
    return {h: p for h, p in predictions.items() if is_informative(p)}


def _reading(value: float | None) -> float | None:
    return value if value is not None and math.isfinite(value) else None


# --- likelihoods ------------------------------------------------------------------------------------------


def _log_normal(y: np.ndarray, mu: np.ndarray, sigma: np.ndarray) -> np.ndarray:
    sigma = np.maximum(sigma, _SIGMA_FLOOR)
    z = (y - mu) / sigma
    return -0.5 * z * z - np.log(sigma) - 0.5 * math.log(2.0 * math.pi)


def _loglik(
    y_v: np.ndarray | None,
    y_d: np.ndarray | None,
    mu_v: np.ndarray,
    sg_v: np.ndarray,
    mu_d: np.ndarray,
    sg_d: np.ndarray,
    broad: np.ndarray,
    catch_all: CatchAll | None,
) -> np.ndarray:
    """``log p(y | h)`` for readings ``y_*`` (shape ``n x 1``, or None = not read) and hypotheses (``1 x H``).
    Columns flagged in ``broad`` are the catch-all: the nominal Gaussian floored at ``w / range_v``, per
    reading, so a ``dc`` reading that matches nominal does not drag down the catch-all for a far ``vpp``."""
    n = (y_v if y_v is not None else y_d).shape[0]  # type: ignore[union-attr]
    ll = np.zeros((n, mu_v.shape[1]))
    floor = catch_all is not None and bool(broad.any())
    for y, mu, sg in ((y_v, mu_v, sg_v), (y_d, mu_d, sg_d)):
        if y is None:
            continue
        term = _log_normal(y, mu, sg)
        if floor:
            assert catch_all is not None
            wide = math.log(catch_all.weight) - math.log(catch_all.range_v)
            term = np.where(broad, np.maximum(term, wide), term)
        ll = ll + term
    return ll


def _posterior_rows(prior: np.ndarray, loglik: np.ndarray, informative: np.ndarray) -> np.ndarray:
    """Posterior per row of ``loglik`` (shape ``n x H``). Columns where ``informative`` is False keep their
    prior mass; the informative columns share the rest in proportion to ``prior * likelihood``. A row whose
    informative mass is zero carries no information and keeps the prior."""
    share = float(prior[informative].sum())
    post = np.tile(prior, (loglik.shape[0], 1))
    if share <= 0.0:
        return post
    ll = loglik[:, informative]
    ll = ll - ll.max(axis=1, keepdims=True)
    lik = np.maximum(np.exp(ll), LIKELIHOOD_FLOOR)
    weighted = lik * prior[informative]
    z = weighted.sum(axis=1, keepdims=True)
    scaled = np.divide(weighted, z, out=np.zeros_like(weighted), where=z > 0.0) * share
    post[:, informative] = np.where(z > 0.0, scaled, prior[informative])
    return post


def _columns(
    ids: Sequence[str], predictions: Mapping[str, Prediction]
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """``(informative, mu_v, sg_v, mu_d, sg_d)`` as ``1 x H`` rows; uninformative columns hold zeros."""
    preds = [predictions.get(h) for h in ids]
    informative = np.asarray([is_informative(p) for p in preds], dtype=bool)

    def row(attr: str) -> np.ndarray:
        return np.asarray([[getattr(p, attr) if ok else 0.0 for p, ok in zip(preds, informative, strict=True)]])

    return informative, row("vpp_mean"), row("vpp_sigma"), row("dc_mean"), row("dc_sigma")


def _broad(ids: Sequence[str], catch_all: CatchAll | None) -> np.ndarray:
    target = catch_all.hypothesis_id if catch_all is not None else None
    return np.asarray([[h == target for h in ids]], dtype=bool)


def posterior_update(
    prior: Mapping[str, float],
    predictions_for_probe: Mapping[str, Prediction],
    y_vpp: float | None,
    y_dc: float | None,
    catch_all: CatchAll | None = None,
) -> dict[str, float]:
    """SPEC 12.4: ``posterior_h ∝ prior_h · N(y_vpp | mu_h, sigma_h) · N(y_dc | mu_h^dc, sigma_h^dc)``.

    Missing / non-finite readings are skipped; hypotheses without a usable prediction are uninformative
    (module notes); likelihoods are floored at :data:`LIKELIHOOD_FLOOR`; a degenerate prior (no mass) is
    returned unchanged. ``catch_all`` floors that hypothesis' likelihood at the broad density.
    """
    ids = list(prior)
    p = np.asarray([prior[h] for h in ids], dtype=float)
    total = float(p.sum())
    if not total > 0.0:
        return dict(prior)
    p = p / total
    y_v, y_d = _reading(y_vpp), _reading(y_dc)
    informative, mu_v, sg_v, mu_d, sg_d = _columns(ids, predictions_for_probe)
    if not informative.any() or (y_v is None and y_d is None):
        return {h: float(v) for h, v in zip(ids, p, strict=True)}
    loglik = _loglik(
        None if y_v is None else np.asarray([[y_v]]),
        None if y_d is None else np.asarray([[y_d]]),
        mu_v,
        sg_v,
        mu_d,
        sg_d,
        _broad(ids, catch_all),
        catch_all,
    )
    post = _posterior_rows(p, loglik, informative)[0]
    return {h: float(v) for h, v in zip(ids, post, strict=True)}


def evidence_factor(
    prior: Mapping[str, float],
    predictions_for_probe: Mapping[str, Prediction],
    candidate: Prediction | None,
    y_vpp: float | None,
    y_dc: float | None,
    catch_all: CatchAll | None = None,
) -> float:
    """How much one past reading favours a hypothesis that was not on the table when it was taken:
    ``p(y | candidate) / sum_h prior_h p(y | h)`` over the informative hypotheses (renormalized to their
    share). Multiplying a newcomer's start mass by the product over the probe history scores it on the
    evidence already gathered (SPEC 12.4 new hypotheses). 1.0 when nothing can be compared."""
    y_v, y_d = _reading(y_vpp), _reading(y_dc)
    if not is_informative(candidate) or (y_v is None and y_d is None):
        return 1.0
    ids = [h for h, v in prior.items() if v > 0.0]
    p = np.asarray([prior[h] for h in ids], dtype=float)
    informative, mu_v, sg_v, mu_d, sg_d = _columns(ids, predictions_for_probe)
    if not informative.any():
        return 1.0
    assert candidate is not None
    yv = None if y_v is None else np.asarray([[y_v]])
    yd = None if y_d is None else np.asarray([[y_d]])
    ll_known = _loglik(yv, yd, mu_v, sg_v, mu_d, sg_d, _broad(ids, catch_all), catch_all)[0][informative]
    weights = p[informative] / p[informative].sum()
    one = np.asarray([[1.0]])
    ll_new = _loglik(
        yv,
        yd,
        one * candidate.vpp_mean,
        one * candidate.vpp_sigma,
        one * candidate.dc_mean,
        one * candidate.dc_sigma,
        np.asarray([[False]]),
        None,
    )[0, 0]
    log_mix = float(np.log(np.sum(weights * np.exp(ll_known - ll_known.max()))) + ll_known.max())
    return float(math.exp(max(min(ll_new - log_mix, 700.0), -700.0)))


def expected_information_gain(
    prior: Mapping[str, float],
    predictions_for_probe: Mapping[str, Prediction],
    n_samples: int = 300,
    rng: np.random.Generator | None = None,
    catch_all: CatchAll | None = None,
) -> float:
    """SPEC 12.3 Monte Carlo estimate: ``H(prior) - E_{h ~ prior, y ~ p(y | h)}[H(posterior | y)]``.

    Only hypotheses with a usable prediction can generate readings; the rest are uninformative for this
    probe. The catch-all generates readings from its nominal Gaussian (the floor is a guard against an
    incomplete hypothesis table, not a reading anyone expects), and the posteriors use the floored
    likelihood; since the floor only matters several sigma out, a probe where every hypothesis predicts the
    same reading as h0 has an EIG of about zero (no phantom gain).
    The random draws do not depend on the predictions (inverse-CDF hypothesis choice, standard normals), so
    probes evaluated with identically seeded generators are compared on common random numbers. Zero when
    fewer than two hypotheses carry mass or none predicts. Never negative.
    """
    ids = [h for h, v in prior.items() if v > 0.0]
    if len(ids) < 2:
        return 0.0
    p = np.asarray([prior[h] for h in ids], dtype=float)
    p = p / p.sum()
    informative, mu_v, sg_v, mu_d, sg_d = _columns(ids, predictions_for_probe)
    if not informative.any():
        return 0.0
    if rng is None:
        rng = np.random.default_rng(0)
    u_pick = rng.random(n_samples)
    z_v, z_d = rng.standard_normal(n_samples), rng.standard_normal(n_samples)
    cumulative = np.cumsum(p * informative)
    cdf = cumulative / cumulative[-1]  # exactly 1.0 from the last generating hypothesis on
    hs = np.searchsorted(cdf, u_pick, side="right")
    y_v = mu_v[0, hs] + np.maximum(sg_v[0, hs], _SIGMA_FLOOR) * z_v
    y_d = mu_d[0, hs] + np.maximum(sg_d[0, hs], _SIGMA_FLOOR) * z_d
    loglik = _loglik(y_v[:, None], y_d[:, None], mu_v, sg_v, mu_d, sg_d, _broad(ids, catch_all), catch_all)
    post = _posterior_rows(p, loglik, informative)
    safe = np.where(post > 0.0, post, 1.0)
    h_post = -(post * np.log2(safe)).sum(axis=1)
    return float(max(0.0, entropy_bits(p) - float(h_post.mean())))


# --- probe ranking (SPEC 12.3 bidding) ---------------------------------------------------------------------


def rank_probes(
    eig_table: Mapping[str, float] | Sequence[EigRow],
    bids: Mapping[str, str],
    credibility: Mapping[str, float],
    tie: float = EIG_TIE,
) -> list[str]:
    """Probe keys best first: by EIG, with probes within ``tie`` of the best ordered by the summed credibility
    of the agents bidding for them (then EIG, then key). Bids never override EIG beyond that band."""
    table = {row.probe_key: row.eig_bits for row in eig_table} if not isinstance(eig_table, Mapping) else dict(eig_table)
    rows = sorted(table.items(), key=lambda kv: (-kv[1], kv[0]))
    if not rows:
        return []
    best = rows[0][1]
    threshold = best * (1.0 - tie)
    support: dict[str, float] = {}
    for agent, key in bids.items():
        support[key] = support.get(key, 0.0) + credibility.get(agent, 1.0)
    tied = [kv for kv in rows if kv[1] >= threshold - _SIGMA_FLOOR]
    rest = rows[len(tied) :]
    tied.sort(key=lambda kv: (-support.get(kv[0], 0.0), -kv[1], kv[0]))
    return [key for key, _ in tied + rest]


# --- hypotheses (SPEC 12.2) ---------------------------------------------------------------------------------


class MergeResult(BaseModel):
    """What :func:`merge_hypotheses` produced: the new hypotheses, and every hypothesis id (new or already on
    the table) with the agents that proposed it in this batch."""

    new: list[Hypothesis] = Field(default_factory=list)
    proposers: dict[str, list[str]] = Field(default_factory=dict)


def h0_hypothesis(prior: float = 0.0) -> Hypothesis:
    """The "no fault / unmodeled" hypothesis the protocol always carries (SPEC 12.3)."""
    return Hypothesis(
        id=H0_ID,
        agent="protocol",
        fault_kind="no_fault",
        location="none",
        mutation={"op": "scale", "factor": 1.0, "target": "none"},
        statement="No modelled fault: the board behaves like the nominal design",
        prior=prior,
    )


def merge_hypotheses(
    specs: Sequence[tuple[str, HypothesisSpec]], existing: Sequence[Hypothesis] = (), step: int = 0
) -> MergeResult:
    """Dedupe on ``(fault_kind, location)`` (SPEC 12.2). A spec matching an existing hypothesis adds its agent
    to that hypothesis's proposers; the first agent to propose a new one becomes its ``agent``."""
    by_key: dict[tuple[str, str], Hypothesis] = {(h.fault_kind, h.location): h for h in existing}
    result = MergeResult()
    for agent, spec in specs:
        key = (spec.fault_kind, spec.location)
        hyp = by_key.get(key)
        if hyp is None:
            hyp = Hypothesis(
                agent=agent,
                fault_kind=spec.fault_kind,
                location=spec.location,
                mutation=spec.mutation,
                statement=spec.statement,
                step=step,
            )
            by_key[key] = hyp
            result.new.append(hyp)
        proposers = result.proposers.setdefault(hyp.id, [])
        if agent not in proposers:
            proposers.append(agent)
    for hyp in result.new:
        others = result.proposers[hyp.id][1:]
        if others:
            hyp.statement = f"{hyp.statement} (also proposed by {', '.join(others)})"
    return result


def priors(
    hypotheses: Sequence[Hypothesis],
    credibility: Mapping[str, float],
    base_rates: Mapping[str, float],
    proposers: Mapping[str, Sequence[str]] | None = None,
    default_rate: float = DEFAULT_BASE_RATE,
) -> dict[str, float]:
    """SPEC 12.2: ``prior_h ∝ credibility[agent_h] · base_rate[fault_kind]``, normalized.

    ``credibility[agent_h]`` is the credibility of the hypothesis' most credible proposer (``max`` over the
    proposers of a merged hypothesis): agreement does not add prior mass, so a hypothesis several agents
    share cannot reach the diagnosis threshold on votes alone. An agent not in ``credibility``
    (``"protocol"`` for h0) weighs 1.0; a kind missing from ``base_rates`` gets ``default_rate``. Uniform
    when every weight is zero.
    """
    weights: dict[str, float] = {}
    for h in hypotheses:
        agents = list(proposers.get(h.id, [h.agent])) if proposers is not None else [h.agent]
        cred = max((credibility.get(a, 1.0) for a in agents), default=1.0)
        weights[h.id] = cred * base_rates.get(h.fault_kind, default_rate)
    total = sum(weights.values())
    if total <= 0.0:
        n = len(weights)
        return {hid: 1.0 / n for hid in weights} if n else {}
    return {hid: w / total for hid, w in weights.items()}
