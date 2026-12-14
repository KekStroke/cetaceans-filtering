import numpy as np

from mmb.aggregate import Samples, f1, macro
from mmb.uncertainty import draws, interval


def test_keep_answers_on_reduced_taxonomy():
    cm = np.eye(11)[None]
    cm[0, 2, 2] = 0
    cm[0, 2, 9] = 1
    cm[0, 9, 9] = 0
    cm[0, 9, 2] = 1
    assert np.allclose(macro(cm, drop=True), [.9])
    cm[:, 9] = 0
    assert np.isnan(macro(cm)).all()
    assert np.allclose(macro(cm, drop=True), [.9])


def test_joint_group_draws():
    groups = dict(W=["a", "b", "a"], D=["x", "y", "z"], A=["1", "2", "3"])
    sample = Samples(groups)
    totals = sample.total("W", np.array([[1, 1, 0], [1, 1, 2]]))
    assert f1(totals)[0] == .5
    assert sample.boot == 9
    assert (sample.weights["W"][sample.boot:].sum(1) == 2).all()
    assert np.array_equal(sample.weights["W"], Samples(groups).weights["W"])
    assert not np.isnan(f1(totals)).any()
    assert np.isnan(f1(np.array([[0, 0, 0]]))).all()
    assert interval([1, 2, np.nan])["undefined"] == 1
    assert len(draws(["a", "a"])[0]) == 1
