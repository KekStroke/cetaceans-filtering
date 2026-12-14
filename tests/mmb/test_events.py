from itertools import combinations

import numpy as np

from mmb.events import (H, calibrate, ceilings, event_ap, match, match_detail, peaks, radius,
                        tp_increments)
from mmb.grids import blocks, file_grid


def test_suppression_plateaus_and_edges():
    x = np.arange(7)
    assert peaks(x, [1, 1, 0, 3, 3, 0, 2], 0).tolist() == [0, 3, 6]
    assert peaks(x, [1, 1, 0, 3, 3, 0, 2], 3).tolist() == [3]
    assert peaks(x, np.ones(7), 0).tolist() == [0]
    assert peaks([], [], 0).size == 0
    assert peaks(x, [2, 0, 2, 0, 2, 0, 2], 2).tolist() == [0, 4]
    assert radius([np.arange(100)*2*H]) == 0
    assert radius([np.arange(101)*2*H]) == H
    assert radius([np.r_[0, np.arange(100)*20*H]]) == 0
    assert radius([np.arange(101)*20*H]) == 8*H


def test_coverage_and_free_assignment():
    for duration in [300_000_000, 2_500_000_000, 2_500_000_001, 3_750_000_000, 6_822_315_727]:
        grid = (87_500_000, 160_000_000, 15)
        b = list(blocks(duration))
        t, owner, _ = file_grid(duration, grid)
        np.testing.assert_array_equal(t, np.arange(0, duration, H, dtype=np.int64))
        for native in (True, False):
            t, owner, _ = file_grid(duration, grid, native)
            for time, k in zip(t, owner):
                feasible = [(abs(2*time-2*g.start-g.duration), i) for i, g in enumerate(b)
                            if g.start <= time < g.start+g.duration]
                assert min(feasible)[1] == k


def test_incremental_is_repeated_matching():
    rng = np.random.default_rng(17)
    for _ in range(500):
        p = np.sort(rng.choice(51, rng.integers(16), replace=False))
        scores = rng.integers(-2, 3, size=len(p))
        r = rng.integers(0, 51, size=rng.integers(12))
        tol = int(rng.integers(7))
        inc = tp_increments(p, scores, r, tol)
        ap = prev = 0
        for level in sorted(set(scores), reverse=True):
            ix = scores >= level
            tp, fp, fn = match(p[ix], r, tol)
            assert inc[ix].sum() == tp
            assert tuple(match_detail(p[ix], r, tol)[:3]) == (tp, fp, fn)
            if len(r):
                ap += (tp-prev) / len(r) * tp / (tp+fp)
            prev = tp
        result = event_ap([(p, scores, r)], tol)
        assert np.isclose(result, ap) if len(r) else result is None
    assert tuple(match_detail([2, 3, 6], [3], 1)) == (1, 2, 0, 1)
    assert event_ap([([], [], [4])]) == 0
    assert calibrate([([], [], [4])])["f1"] is None
    assert calibrate([([4], [0], [4])])["f1"]["threshold"] == 50


def test_bounds_exhaustively():
    rng = np.random.default_rng(20)
    for _ in range(250):
        t = np.sort(rng.choice(20, rng.integers(9), replace=False))
        y = rng.integers(0, 20, size=rng.integers(7))
        tol, rad = rng.integers(0, 6, 2)
        a, b, c, n = ceilings(t, y, tol, rad)
        exact = 0
        for k in range(len(t)+1):
            for ix in combinations(range(len(t)), k):
                if (np.diff(ix) > 1).all() and (np.diff(t[list(ix)]) > rad).all():
                    exact = max(exact, match(t[list(ix)], y, tol)[0])
        assert n >= a >= b >= c == exact
        assert b == match(t, y, tol)[0]
