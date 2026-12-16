import numpy as np
import pytest

from mmb.v4.coverage import FRACTIONS, budgets, by_group, components, evidence


def test_ties_and_permutation():
    x = np.array([0.0, 1.0, 1.0, 1.0])
    w = budgets(x, [25, 50, 100])
    np.testing.assert_allclose(w[:, 0], [0, 0, 1])
    np.testing.assert_allclose(w[0, 1:], 1 / 3)
    np.testing.assert_allclose(w.sum(1), [1, 2, 4])
    ix = np.array([1, 3, 0, 2])
    np.testing.assert_allclose(w[:, ix], budgets(x[ix], [25, 50, 100]))
    with pytest.raises(ValueError):
        budgets([0.0, np.nan])


def test_stratified_and_paired():
    g = np.array([0, 1, 0, 1, 2, 2])
    x = np.array([1, 3, 0, 2, 0, 1])
    w = by_group(x, g)
    for i in range(3):
        np.testing.assert_allclose(w[:, g == i].mean(1), np.array(FRACTIONS) / 100)
    y = np.array([1.0, 0.5, 0.0, 0.0, 0.0, 0.0])
    r = evidence(dict(any=y), g, dict(energy=x, activity=x), reps=120)
    assert 0 < r["valid"] < 120
    for v in r["records"]:
        if v["method"] == "activity":
            assert v["paired_ci"] == [0.0, 0.0]
        if v["budget"] == 100:
            assert v["coverage"] == pytest.approx(1.0)
        if v["mode"] == "within" and v["budget"] == 50:
            assert v["coverage"] == pytest.approx(1.0)
        if v["mode"] == "global" and v["budget"] == 25:
            assert v["coverage"] == pytest.approx(1 / 3)
            assert v["support"] == 1


def test_exclusion_does_not_remove_windows():
    y = np.array([1.0, 0.5, 0])
    x = np.array([0.0, 0.5, 0])
    v = components(dict(any=y, one=x, two=y - x))
    np.testing.assert_allclose(v["without one"], y - x)
    with pytest.raises(ValueError, match="overlap"):
        components(dict(any=y, one=x, two=y))
