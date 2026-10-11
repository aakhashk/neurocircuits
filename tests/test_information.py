"""information.py: every branch (SPEC 12.2-12.4, 24.11)."""

from __future__ import annotations

import math

import numpy as np
import pytest
from app.domain import H0_ID, Hypothesis, HypothesisSpec, Prediction
from app.domain.steps import EigRow
from app.protocol import information as info


def pred(vpp: float, sigma: float = 0.05, dc: float = 1.65, dc_sigma: float = 0.01) -> Prediction:
    return Prediction(vpp_mean=vpp, vpp_sigma=sigma, dc_mean=dc, dc_sigma=dc_sigma)


def spec(kind: str, location: str, statement: str = "s") -> HypothesisSpec:
    return HypothesisSpec(fault_kind=kind, location=location, mutation={"op": "scale", "factor": 10}, statement=statement)


# --- entropy and noise ---------------------------------------------------------------------------------


def test_entropy_bits():
    assert info.entropy_bits({"a": 0.5, "b": 0.5}) == pytest.approx(1.0)
    assert info.entropy_bits([0.25, 0.25, 0.25, 0.25]) == pytest.approx(2.0)
    assert info.entropy_bits(np.array([1.0, 0.0])) == 0.0
    assert info.entropy_bits({"a": 2.0, "b": 2.0}) == pytest.approx(1.0)  # unnormalized
    assert info.entropy_bits({}) == 0.0 and info.entropy_bits([0.0, 0.0]) == 0.0


def test_is_informative_and_usable():
    assert info.is_informative(pred(1.0)) and not info.is_informative(None)
    nan = Prediction.model_construct(vpp_mean=math.nan, vpp_sigma=0.1, dc_mean=1.0, dc_sigma=0.1)
    assert not info.is_informative(nan)
    assert info.usable({"a": pred(1.0), "b": nan}) == {"a": pred(1.0)}


def test_with_measurement_noise_adds_in_quadrature():
    p = info.with_measurement_noise(pred(2.0, 0.03, 1.0, 0.0))
    assert p.vpp_sigma == pytest.approx(math.sqrt(0.03**2 + 0.04**2))
    assert p.dc_sigma == pytest.approx(0.02)  # max(0.02 * 1.0, 0.01)
    assert info.with_measurement_noise(pred(0.1, 0.0)).vpp_sigma == pytest.approx(0.01)  # floor 10 mV


# --- posterior update ------------------------------------------------------------------------------------


def test_posterior_update_moves_mass_to_the_matching_hypothesis():
    prior = {"a": 0.5, "b": 0.5}
    preds = {"a": pred(1.0), "b": pred(2.0)}
    post = info.posterior_update(prior, preds, 1.0, 1.65)
    assert post["a"] > 0.99 and sum(post.values()) == pytest.approx(1.0)
    only_dc = info.posterior_update(prior, {"a": pred(1.0, dc=1.0), "b": pred(1.0, dc=2.0)}, None, 1.0)
    assert only_dc["a"] > 0.99
    only_vpp = info.posterior_update(prior, preds, 2.0, None)
    assert only_vpp["b"] > 0.99


def test_posterior_update_skips_missing_readings_and_degenerate_priors():
    prior = {"a": 0.3, "b": 0.7}
    assert info.posterior_update(prior, {"a": pred(1.0)}, None, None) == pytest.approx(prior)
    assert info.posterior_update({"a": 0.0, "b": 0.0}, {"a": pred(1.0)}, 1.0, 1.0) == {"a": 0.0, "b": 0.0}
    assert info.posterior_update({"a": 2.0, "b": 2.0}, {}, 1.0, 1.0) == {"a": 0.5, "b": 0.5}  # nothing informative
    assert info.posterior_update({}, {}, 1.0, 1.0) == {}


def test_uninformative_hypothesis_keeps_its_share():
    prior = {"a": 0.4, "b": 0.4, "c": 0.2}
    post = info.posterior_update(prior, {"a": pred(1.0), "b": pred(2.0)}, 1.0, None)
    assert post["c"] == pytest.approx(0.2)
    assert post["a"] + post["b"] == pytest.approx(0.8) and post["a"] > 0.79


def test_zero_informative_mass_keeps_the_prior_instead_of_nan():
    """Only a hypothesis with no mass predicts the probe: the reading carries no information (review fix)."""
    post = info.posterior_update({"a": 1.0, "b": 0.0}, {"b": pred(1.0)}, 1.0, None)
    assert post == {"a": 1.0, "b": 0.0} and all(math.isfinite(v) for v in post.values())
    post = info.posterior_update({"a": 0.0, "b": 1.0}, {"a": pred(1.0, 0.1)}, 1.0, None)
    assert post == {"a": 0.0, "b": 1.0}


def test_non_finite_readings_and_predictions_are_skipped():
    prior = {"a": 0.5, "b": 0.5}
    preds = {"a": pred(1.0), "b": pred(2.0)}
    assert info.posterior_update(prior, preds, math.nan, None) == pytest.approx(prior)
    assert info.posterior_update(prior, preds, math.inf, 1.65) == pytest.approx(prior)  # dc identical for both
    broken = {"a": Prediction.model_construct(vpp_mean=math.nan, vpp_sigma=0.1, dc_mean=1.65, dc_sigma=0.01), "b": pred(2.0)}
    post = info.posterior_update(prior, broken, 1.0, None)
    assert post["a"] == pytest.approx(0.5) and all(math.isfinite(v) for v in post.values())


def test_catch_all_is_a_floored_gaussian():
    """h0: a nominal reading costs it nothing against a hypothesis predicting the same; a reading far from
    everything flows to it."""
    ca = info.CatchAll(hypothesis_id=H0_ID, weight=0.1, range_v=3.3)
    prior = {H0_ID: 0.5, "a": 0.5}
    nominal = info.posterior_update(prior, {H0_ID: pred(1.0), "a": pred(1.0)}, 1.0, 1.65, ca)
    assert nominal[H0_ID] == pytest.approx(0.5) and nominal["a"] == pytest.approx(0.5)
    far = info.posterior_update(prior, {H0_ID: pred(1.0), "a": pred(2.0)}, 3.0, 1.65, ca)
    assert far[H0_ID] > 0.999
    only_vpp = info.posterior_update(prior, {H0_ID: pred(1.0), "a": pred(2.0)}, 3.0, None, ca)
    assert only_vpp[H0_ID] > 0.999
    # per reading: a far vpp with a dc that matches every hypothesis still flows to h0
    tight_dc = info.posterior_update(prior, {H0_ID: pred(1.0), "a": pred(2.0)}, 2.25, 1.65, ca)
    assert tight_dc[H0_ID] > 0.9
    # without the floor the same far reading favours whichever Gaussian tail is closer
    assert info.posterior_update(prior, {H0_ID: pred(1.0), "a": pred(2.0)}, 3.0, 1.65)["a"] > 0.999
    # a catch-all that predicts nothing is simply uninformative
    assert info.posterior_update(prior, {"a": pred(1.0)}, 1.0, None, ca)[H0_ID] == pytest.approx(0.5)


def test_no_phantom_information_between_a_fault_and_h0_that_predict_the_same():
    """Review case: with the old (1 - w) N + w / range mixture a probe where a fault and h0 predict the same
    reading showed ~0.06 bits (above MIN_EIG_BITS) and each nominal probe multiplied h0 by 0.81, so one fault
    reached 0.85 on readings that cannot tell it from h0 and the unidentifiable rule never fired."""
    from app.protocol.phase2 import DIAGNOSIS_THRESHOLD, H0_OUTLIER_WEIGHT, MIN_EIG_BITS

    ca = info.CatchAll(hypothesis_id=H0_ID, weight=H0_OUTLIER_WEIGHT, range_v=3.3)
    same = {"f1": pred(1.0, 0.0224, 1.65, 0.0334), H0_ID: pred(1.0, 0.0224, 1.65, 0.0334)}
    for p_h0 in (0.1, 0.22, 0.3, 0.8):
        prior = {"f1": 1.0 - p_h0, H0_ID: p_h0}
        for seed in range(5):
            eig = info.expected_information_gain(prior, same, 300, np.random.default_rng(seed), ca)
            assert eig < MIN_EIG_BITS / 5
    belief = {"f1": 0.78, H0_ID: 0.22}
    for _ in range(5):
        belief = info.posterior_update(belief, same, 1.0, 1.65, ca)
    assert belief["f1"] == pytest.approx(0.78) and belief["f1"] < DIAGNOSIS_THRESHOLD
    # a probe that does separate them is valued like the plain Gaussian model values it
    apart = {"f1": pred(1.02, 0.0224, 1.65, 0.0334), H0_ID: pred(1.0, 0.0224, 1.65, 0.0334)}
    plain = info.expected_information_gain(belief, apart, 2000, np.random.default_rng(1))
    floored = info.expected_information_gain(belief, apart, 2000, np.random.default_rng(1), ca)
    assert floored == pytest.approx(plain, abs=0.01)


def test_evidence_factor_scores_a_newcomer_on_past_readings():
    prior = {"a": 0.5, "b": 0.5}
    preds = {"a": pred(1.0), "b": pred(2.0)}
    # the newcomer explains the reading as well as a (which held half the mass): factor 2
    assert info.evidence_factor(prior, preds, pred(1.0), 1.0, None) == pytest.approx(2.0, rel=1e-6)
    assert info.evidence_factor(prior, preds, pred(5.0), 1.0, None) < 1e-100  # far off: dead on arrival
    assert info.evidence_factor(prior, preds, None, 1.0, None) == 1.0  # no prediction
    assert info.evidence_factor(prior, preds, pred(1.0), None, math.nan) == 1.0  # no reading
    assert info.evidence_factor(prior, {}, pred(1.0), 1.0, None) == 1.0  # nothing to compare with
    ca = info.CatchAll(hypothesis_id="b", weight=0.1, range_v=3.3)
    assert info.evidence_factor(prior, preds, pred(1.0), 1.0, 1.65, ca) > 1.0


def test_posterior_floor_keeps_far_readings_finite():
    prior = {"a": 0.5, "b": 0.5}
    post = info.posterior_update(prior, {"a": pred(1.0, 1e-6), "b": pred(1.0001, 1e-6)}, 50.0, None)
    assert all(math.isfinite(v) for v in post.values()) and sum(post.values()) == pytest.approx(1.0)
    assert post["b"] > post["a"]


# --- expected information gain ------------------------------------------------------------------------------


def test_eig_separated_hypotheses_is_about_one_bit():
    prior = {"a": 0.5, "b": 0.5}
    rng = np.random.default_rng(1)
    eig = info.expected_information_gain(prior, {"a": pred(1.0, 0.01), "b": pred(2.0, 0.01)}, 300, rng)
    assert 0.95 < eig <= 1.0


def test_eig_identical_hypotheses_is_zero_and_edge_cases():
    prior = {"a": 0.5, "b": 0.5}
    assert info.expected_information_gain(prior, {"a": pred(1.0), "b": pred(1.0)}) < 1e-6
    assert info.expected_information_gain({"a": 1.0}, {"a": pred(1.0)}) == 0.0
    assert info.expected_information_gain({"a": 0.5, "b": 0.5, "c": 0.0}, {"c": pred(9.0)}) == 0.0
    assert info.expected_information_gain(prior, {}) == 0.0
    assert info.expected_information_gain({"a": 0.5, "b": 0.0}, {"a": pred(1.0), "b": pred(2.0)}) == 0.0


def test_eig_uses_common_random_numbers():
    """Same seed per probe -> a slightly better probe ranks above a slightly worse one on every seed."""
    prior = {"a": 0.5, "b": 0.5}
    better = {"a": pred(1.0, 0.1), "b": pred(1.20, 0.1)}
    worse = {"a": pred(1.0, 0.1), "b": pred(1.19, 0.1)}
    for seed in range(40):
        a = info.expected_information_gain(prior, better, 300, np.random.default_rng(seed))
        b = info.expected_information_gain(prior, worse, 300, np.random.default_rng(seed))
        assert a > b


def test_eig_with_a_catch_all():
    ca = info.CatchAll(hypothesis_id=H0_ID, weight=0.1, range_v=3.3)
    prior = {H0_ID: 0.5, "a": 0.5}
    eig = info.expected_information_gain(prior, {H0_ID: pred(1.0, 0.01), "a": pred(2.0, 0.01)}, 300, np.random.default_rng(3), ca)
    assert 0.9 < eig <= 1.0
    same = info.expected_information_gain(prior, {H0_ID: pred(1.0), "a": pred(1.0)}, 300, np.random.default_rng(3), ca)
    assert same < 0.05  # only the broad component can tell them apart


def test_eig_is_seeded_and_counts_uninformative_hypotheses():
    prior = {"a": 0.4, "b": 0.4, "c": 0.2}
    preds = {"a": pred(1.0, 0.05), "b": pred(1.3, 0.05)}
    one = info.expected_information_gain(prior, preds, 200, np.random.default_rng(7))
    two = info.expected_information_gain(prior, preds, 200, np.random.default_rng(7))
    assert one == two and 0.4 < one < 1.0  # c (uninformative) keeps 0.2 -> gain stays below H(prior)
    assert info.expected_information_gain(prior, {"a": pred(1.0)}) == 0.0  # one informative: nothing moves


# --- probe ranking ----------------------------------------------------------------------------------------------


def test_rank_probes_breaks_ties_by_bidder_credibility():
    table = {"p1": 1.00, "p2": 0.97, "p3": 0.5, "p4": 0.96}
    cred = {"kit": 1.5, "sel": 0.6, "rob": 1.0}
    assert info.rank_probes(table, {}, cred) == ["p1", "p2", "p4", "p3"]
    assert info.rank_probes(table, {"kit": "p2", "sel": "p1"}, cred) == ["p2", "p1", "p4", "p3"]
    assert info.rank_probes(table, {"kit": "p4", "sel": "p4", "rob": "p2"}, cred) == ["p4", "p2", "p1", "p3"]
    assert info.rank_probes(table, {"kit": "p3"}, cred) == ["p1", "p2", "p4", "p3"]  # bids outside the band do nothing
    rows = [EigRow(probe_key="x", eig_bits=0.1), EigRow(probe_key="y", eig_bits=0.2)]
    assert info.rank_probes(rows, {"nobody": "x"}, {}) == ["y", "x"]
    assert info.rank_probes({}, {"a": "x"}, {}) == []
    assert info.rank_probes({"x": 0.0, "y": 0.0}, {"a": "y"}, {}) == ["y", "x"]


# --- hypotheses ------------------------------------------------------------------------------------------------


def test_h0_hypothesis():
    h0 = info.h0_hypothesis(0.1)
    assert h0.id == H0_ID and h0.fault_kind == "no_fault" and h0.mutation.is_no_op and h0.prior == 0.1


def test_merge_hypotheses_dedupes_and_keeps_proposers():
    existing = Hypothesis(agent="kit", fault_kind="open", location="bpf2.R3", mutation={"op": "set", "value": 1e12}, statement="open")
    merged = info.merge_hypotheses(
        [
            ("selectivity", spec("value_wrong", "bpf3.R2", "decade")),
            ("robustness", spec("value_wrong", "bpf3.R2", "dup")),
            ("assembly", spec("open", "bpf2.R3", "again")),
            ("assembly", spec("short", "bpf1.C1")),
            ("selectivity", spec("value_wrong", "bpf3.R2", "dup2")),
        ],
        existing=[existing],
        step=2,
    )
    assert [h.location for h in merged.new] == ["bpf3.R2", "bpf1.C1"]
    first = merged.new[0]
    assert first.agent == "selectivity" and first.step == 2
    assert first.statement == "decade (also proposed by robustness)"
    assert merged.proposers[first.id] == ["selectivity", "robustness"]
    assert merged.proposers[existing.id] == ["assembly"]
    assert merged.proposers[merged.new[1].id] == ["assembly"] and merged.new[1].statement == "s"
    assert info.merge_hypotheses([]).new == []


def test_priors_follow_credibility_times_base_rate():
    a = Hypothesis(agent="kit", fault_kind="open", location="bpf2.R3", mutation={"op": "set", "value": 1e12}, statement="x")
    b = Hypothesis(agent="sel", fault_kind="value_wrong", location="bpf3.R2", mutation={"op": "scale", "factor": 0.1}, statement="y")
    h0 = info.h0_hypothesis()
    cred = {"kit": 2.0, "sel": 1.0}
    rates = {"open": 0.1, "value_wrong": 0.3, "no_fault": 0.1}
    p = info.priors([a, b, h0], cred, rates)
    weights = {a.id: 0.2, b.id: 0.3, H0_ID: 0.1}
    for hid, w in weights.items():
        assert p[hid] == pytest.approx(w / 0.6)
    # a merged hypothesis weighs its most credible proposer, not the sum: agreement adds no prior mass
    p2 = info.priors([a, b, h0], cred, rates, proposers={b.id: ["sel", "kit"]})
    assert p2[b.id] == pytest.approx(0.6 / 0.9)
    p4 = info.priors([a, b, h0], cred, rates, proposers={b.id: ["sel", "sel2", "sel3", "sel4"]})
    assert p4 == pytest.approx(p)
    p3 = info.priors([a, b], {}, {})  # unknown kinds share the default rate, unknown agents weigh 1
    assert p3 == pytest.approx({a.id: 0.5, b.id: 0.5})
    assert info.priors([a, b], cred, {"open": 0.0, "value_wrong": 0.0}) == {a.id: 0.5, b.id: 0.5}
    assert info.priors([], cred, rates) == {}
