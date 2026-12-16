import numpy as np

from mmb.events import H, match_detail, peaks
from mmb.v4.alarm_curves import CUTS, prefix, summarize


def test_sweep_matches_independent_thresholds():
    x = np.array(
        [2.0, 2.0, -8.0, 2.0, -9.0, -10.0, 1.0, 0.0, 0.0, -1.0, 1.0, -9.0, -8.0, -1.0, -3.0]
    )
    t = np.arange(len(x)) * H
    refs = [2 * H, 11 * H]
    for radius in [0, 2 * H, 5 * H]:
        idx = peaks(t, x, radius)
        count, hits = prefix(x, refs, len(x) * H, radius)
        night, empty = prefix(x, None, len(x) * H, radius)
        assert empty is None
        np.testing.assert_equal(night, count)
        for i, cut in enumerate(CUTS):
            pred = t[idx[x[idx] >= cut]]
            assert count[i] == len(pred)
            assert hits[i] == match_detail(pred, refs, 20_000_000)[0]
    assert summarize(dict(rate=[[1, 3], [5, 4]]))["rate"]["mean"] == [3.0, 3.5]


def test_tied_threshold_and_empty_stream():
    c, t = prefix(np.array([-6.0, 0.0, 0.0, -10.0]), [], 4 * H, 0)
    assert c[49] == 1 and c[50] == 0
    assert not t.any()
    c, t = prefix(np.array([-100.0, -90.0]), [0], H + 1, 0)
    assert not c.any() and not t.any()
