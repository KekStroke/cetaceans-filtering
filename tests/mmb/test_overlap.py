import numpy as np

from mmb.verify import probe, similarity


def test_reencoded_cut_and_negative():
    rng = np.random.default_rng(18)
    for rate in [16000, 22050, 32000, 48000, 156250]:
        x = rng.normal(0, .1, 4*rate).astype(np.float32)
        y = rng.normal(0, .1, 32000).astype(np.float32)
        values = probe(x, rate, y)
        assert not values["unrelated"]["found"]
        for tag in ("original", "renamed", "cut", "reencoded"):
            assert values[tag]["found"], (rate, values)


def test_lag_and_gain():
    x = np.random.default_rng(11).normal(size=6000)
    rho, lag, n = similarity(x, 3000, -x*2, 3010)
    assert rho < -.9999 and lag == -10 and n > 2000
