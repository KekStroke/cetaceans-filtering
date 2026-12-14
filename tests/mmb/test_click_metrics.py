import numpy as np

from mmb.click_metrics import suppress, combine
from mmb.events import event_ap, peaks, tp_increments


def test_nms_matches_stable_greedy():
    rng = np.random.default_rng(18)
    for _ in range(700):
        t = np.cumsum(rng.integers(1, 12, rng.integers(1, 350)))
        z = rng.integers(-3, 4, size=len(t))
        r = int(rng.integers(0, 100))
        assert np.array_equal(suppress(t, z, peaks(t, z, 0), r), peaks(t, z, r))


def test_ap_pooled_by_file_with_equal_logits():
    rows = [(np.array([2, 4, 11]), np.array([2., 2., 1.]), [2, 3]),
            (np.array([1, 4, 6]), np.array([3., 2., 1.]), [3, 4, 7])]
    records = [dict(scores=z, count=[0, 0, len(y), 0], n=len(y), threshold=99,
                    increment=tp_increments(t, z, y, 2)) for t, z, y in rows]
    combo = combine(records)
    assert combo["sensitivity_ap"] == event_ap(rows, 2)
    assert combo["primary_ap"] is None
    assert combo["known_point_recall"] == 0
