"""credibility.py: every branch, with numbers checked by hand (SPEC 11.3, 12.4, 24.11)."""

from __future__ import annotations

import math

import pytest
from app.protocol import credibility as c


def test_ranks_average_ties():
    assert c.ranks([10.0, 20.0, 20.0, 5.0]) == [2.0, 3.5, 3.5, 1.0]
    assert c.ranks([]) == []
    assert c.ranks([1.0]) == [1.0]
    assert c.ranks([3.0, 3.0, 3.0]) == [2.0, 2.0, 2.0]


def test_spearman_edge_cases_and_values():
    assert c.spearman([1.0, 2.0, 3.0], [10.0, 20.0, 30.0]) == pytest.approx(1.0)
    assert c.spearman([1.0, 2.0, 3.0], [3.0, 2.0, 1.0]) == pytest.approx(-1.0)
    assert c.spearman([], []) == 0.0
    assert c.spearman([1.0], [2.0]) == 0.0
    assert c.spearman([1.0, 1.0, 1.0], [1.0, 2.0, 3.0]) == 0.0  # no variance
    assert c.spearman([1.0, 2.0, 3.0], [5.0, 5.0, 5.0]) == 0.0
    # ties: x ranks (2.5, 2.5, 1), y ranks (3, 1, 2): covariance 0
    assert c.spearman([0.7, 0.7, 0.2], [0.95, 0.7, 0.8]) == pytest.approx(0.0)
    with pytest.raises(ValueError):
        c.spearman([1.0, 2.0], [1.0])


def test_update_phase1_hand_checked():
    """Scores vs Monte Carlo yields (0.55, 0.90, 0.95) for proposals A, B, C.

    selectivity (1.0, .667, .6) ranks (3,2,1) vs (1,2,3) -> rho -1   -> 1.0 * 0.5  = 0.5
    robustness  (.6, .9, .95)   ranks (1,2,3)             -> rho +1   -> 1.0 * 1.5  = 1.5
    headroom    (.5, .8, .8)    ranks (1,2.5,2.5)          -> rho 1.5/sqrt(3) = 0.8660 -> 1.4330
    kit         (.4, .6, .5)    ranks (1,3,2)              -> rho 0.5  -> 1.25
    """
    yields = {"A": 0.55, "B": 0.90, "C": 0.95}
    scores = {
        "selectivity": {"A": 1.0, "B": 0.667, "C": 0.6},
        "robustness": {"A": 0.6, "B": 0.9, "C": 0.95},
        "headroom": {"A": 0.5, "B": 0.8, "C": 0.8},
        "kit": {"A": 0.4, "B": 0.6, "C": 0.5},
        "lonely": {"A": 0.3},  # one common proposal: rho 0, unchanged
        "stranger": {"X": 0.3},  # nothing in common: unchanged
    }
    out = c.update_phase1({"selectivity": 1.0, "robustness": 1.0, "headroom": 1.0, "kit": 1.0, "idle": 1.3}, scores, yields)
    assert out["selectivity"] == pytest.approx(0.5)
    assert out["robustness"] == pytest.approx(1.5)
    assert out["headroom"] == pytest.approx(1.0 + 0.5 * 1.5 / math.sqrt(3.0))
    assert out["headroom"] == pytest.approx(1.4330127, abs=1e-6)
    assert out["kit"] == pytest.approx(1.25)
    assert out["lonely"] == 1.0 and out["stranger"] == 1.0 and out["idle"] == 1.3
    # the clamp: an agent already at 1.8 with rho = 1 stops at 2.0; one at 0.6 with rho -1 stops at 0.5
    out2 = c.update_phase1({"robustness": 1.8, "selectivity": 0.6}, scores, yields)
    assert out2["robustness"] == 2.0 and out2["selectivity"] == 0.5


def test_update_phase2_and_clamp():
    out = c.update_phase2({"a": 1.0, "c": 0.9}, {"a": 0.5, "b": -0.2})
    assert out == {"a": pytest.approx(1.15), "c": 0.9, "b": pytest.approx(0.94)}
    assert c.update_phase2({"a": 1.9}, {"a": 1.0})["a"] == 2.0
    assert c.update_phase2({"a": 0.52}, {"a": -1.0})["a"] == 0.5
    assert c.clamp(3.0) == 2.0 and c.clamp(0.1) == 0.5 and c.clamp(1.2) == 1.2
    assert c.clamp(5.0, 0.0, 1.0) == 1.0
