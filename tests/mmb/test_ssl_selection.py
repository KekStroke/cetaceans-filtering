"""Synthetic windows only. No network, recordings or GPU."""
import itertools

import numpy as np
import pytest

from mmb.v5.ssl_selection import exclude_overlaps, extend_support, independent_intervals, quotas


def test_half_open_intervals():
    t = np.arange(11, dtype=np.int64) + 2**44
    site = np.array(["one"] * len(t))
    site[4] = "two"
    assert exclude_overlaps(range(11), [5], site, t, 2).tolist() == [0, 1, 2, 3, 4, 7, 8, 9, 10]
    assert exclude_overlaps([5, 2], [], site, t, 2).tolist() == [5, 2]


def test_multiple_sensors_and_scrambled_input():
    gen = np.random.default_rng(9)
    clock = gen.integers(0, 1000, 360, dtype=np.int64) * 50 + 2**40
    sensor = gen.integers(0, 6, 360)
    exc = gen.permutation(360)[:25]
    cand = gen.permutation(360)
    keep = exclude_overlaps(cand, exc, sensor, clock, 1000)
    assert keep.tolist() == [i for i in cand if all(
        sensor[i] != sensor[j] or abs(clock[i] - clock[j]) >= 1000 for j in exc)]
    thin = independent_intervals(keep, sensor, clock, 1000)
    for i, j in itertools.combinations(thin, 2):
        assert sensor[i] != sensor[j] or abs(clock[i] - clock[j]) >= 1000
    np.testing.assert_array_equal(thin, independent_intervals(keep[::-1], sensor, clock, 1000))


def test_ties_before_ranking():
    sensor = np.zeros(5, dtype=int)
    kept = independent_intervals([4, 3, 2, 1, 0], sensor, [0, 0, 4, 5, 10], 5)
    assert len(kept) == 3 and kept[0] in (0, 1)
    assert kept[1:].tolist() == [3, 4]


def test_proportions_and_large_numbers():
    assert quotas([0, 2, 1, 1], 3).tolist() == [0, 1, 1, 1]
    assert quotas([4, 4, 4], 2).tolist() == [1, 1, 0]
    assert quotas([2**60, 2**60], 21).tolist() == [11, 10]
    assert quotas([], 0).tolist() == []
    for need in range(10):
        result = quotas([1, 6, 2], need)
        assert sum(result) == need
        assert np.all(np.abs(result - np.array([1, 6, 2]) * need / 9) < 1)


def test_core_first_then_score_and_id():
    ids = [11, 5, 9, 10, 8, 6, 7]
    scores = [2., 2., 5., 0., 1., 4., 4.]
    support, ledger = extend_support([4, 0], range(5), ids, list("aabbbba"), scores, 6)
    assert ledger == [("a", 2), ("b", 2)]
    assert support.tolist() == [0, 4, 5, 6, 7, 9]
    same, _ = extend_support([0, 4], range(5), ids[::-1], list("aabbbba")[::-1], scores[::-1], 6)
    np.testing.assert_array_equal(support, same)


@pytest.mark.parametrize("core,cand,score,budget", [
    ([1], [3], [0.2], 2),      # original validation or unused training candidate
    ([4], [5], [0.2], 2),      # non-original core
    ([0, 0], [5], [0.2], 3),
    ([0], [5, 5], [0.2, 0.3], 2),
    ([0], [5], [np.inf], 2),
    ([0], [5], [np.nan], 2),
    ([0], [5], [0.2], 3),
    ([0], [5], [0.2], 0),
])
def test_reject_bad_support(core, cand, score, budget):
    with pytest.raises(ValueError):
        extend_support(core, range(4), cand, ["g"] * len(cand), score, budget)


@pytest.mark.parametrize("t,w", [([1.5], 2), ([0], 0), ([2**63 - 1], 1), ([-2**63], 1)])
def test_reject_invalid_timing(t, w):
    with pytest.raises(ValueError):
        independent_intervals([0], ["k"], t, w)
