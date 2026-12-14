import numpy as np
import pytest
from scipy.stats import kendalltau, rankdata

from mmb.ranking import BASE, WEIGHTS, compare, order, ranks, score, shares, validate_roster


def test_roster_and_weights():
    validate_roster(sorted(BASE))
    validate_roster([*BASE, "eat", "birdaves"])
    for roster in ([*BASE, "perch_v2/2"], [*BASE, "eat", "perch"], [*BASE, "aves"]):
        with pytest.raises(ValueError):
            validate_roster(roster)
    assert WEIGHTS.sum() == 12
    assert score([1, 3, 2, 1, 3]) == 2
    assert score([1, 1, np.nan, 1, np.nan], False) == 1


def test_pairs_and_ties():
    rng = np.random.default_rng(19)
    for n in (8, 10):
        a = np.arange(n)
        assert compare(a, a)["tau_b"] == 1
        assert compare(a, a[::-1])["inversions"] == (28 if n == 8 else 45)
        assert compare(a*0, a)["tau_b"] is None
        for _ in range(40):
            p, q = rng.integers(0, 5, size=(2, n))
            v = compare(p, q)
            assert v["pairs"] == v["inversions"]+v["concordant"]+v["ties"]
            assert np.allclose(ranks(p), rankdata(p))
            assert v["tau_b"] == pytest.approx(kendalltau(p, q).statistic)


def test_missing_and_shared_first():
    x = np.tile(np.array([3, 3, 1])[:, None], (2, 1, 5)).astype(float)
    x[1, 0, 2] = np.nan
    places, total, ranking = order(x)
    assert ranking[0].tolist() == [1.5, 1.5, 3.]
    assert np.isnan(ranking[1]).all()
    assert np.isnan(shares(ranking)[1]).all()
    assert np.array_equal(shares(ranking)[0], [.5, .5, 0])
    assert np.array_equal(order(x, False)[2][1], ranking[0])
