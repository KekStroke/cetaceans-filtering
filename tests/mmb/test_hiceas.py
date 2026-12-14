import numpy as np
import pytest
from sklearn.metrics import average_precision_score

from mmb.hiceas import paired, select, verdict, weighted_ap


def test_tied_pooled_precision_with_repeated_days():
    rng = np.random.default_rng(12)
    for _ in range(40):
        scores = rng.integers(4, size=80).astype(float)
        y = rng.integers(2, size=len(scores))
        day = rng.integers(6, size=len(y))
        weights = rng.multinomial(6, np.ones(6)/6, size=10)
        result = weighted_ap(y, scores, day, weights)
        for j, w in enumerate(weights):
            ids = np.repeat(np.arange(len(y)), w[day])
            assert result[j] == pytest.approx(average_precision_score(y[ids], scores[ids]))


def test_constant_prevalence_and_identity():
    y = np.tile([0, 0, 1], 8)
    scores = np.ones_like(y)
    result, arrays = paired(y, scores, scores, np.repeat(np.arange(8), 3))
    assert result["ap8"] == result["prevalence"]
    assert result["delta"] == 0.
    assert np.all(arrays["ap8"] == arrays["ap16"])
    assert arrays["day_counts"].shape == (10000, 8)
    assert result["verdict"] == "sufficient"


def test_no_positive_is_undefined_and_equality_is_not_success():
    value = weighted_ap([1,0], [.2,.1], [0,1], [[0,2],[2,0]])
    assert np.isnan(value[0]) and value[1] == 1
    assert verdict(dict(low=-.02, high=0)) == "inconclusive"
    assert verdict(dict(low=-.1, high=-.02)) == "inconclusive"
    assert verdict(dict(low=-.1, high=-.02001)) == "loss_exceeds_margin"


def test_training_only_scaler_and_tie_break():
    x = np.array([[0],[0],[0],[0],[1],[1],[1e6]])
    y = np.array([0,1,0,1,0,1,0])
    idx = np.arange(len(y))
    scale, probe, details = select(x, y, idx<4, (idx>=4) & (idx<6))
    assert scale.mean_[0] == 0 and probe.C == .01
    assert details["best"]["ap"] == .5
