"""Model-selection loss compared to the observed maximum of a fixed roster."""

import numpy as np
import pytest

from mmb.v4.choice import choose


def test_loss_from_a_tied_selector():
    actual = choose(["x", "y", "z"], {"a": [0.8, 0.8, 0.5], "b": [0.9, 0.5, 0.7]})
    row, back = actual["choices"]
    assert row["chosen"] == ["x", "y"] and row["best"] == ["x"]
    assert row["place"] == 2 and row["gap_pp"] == pytest.approx(20)
    assert back["place"] == 1.5 and back["gap_pp"] == 0
    assert actual["agreement"][0]["ties"] == 1
    assert actual["agreement"][0]["inversions"] == 1


@pytest.mark.parametrize("x", [[0.1], [0.1, 0.5, 0.3], [0.3, np.nan], [-0.1, 0.4], [1.1, 1.0]])
def test_no_missing_rows_or_rescaling(x):
    with pytest.raises(ValueError):
        choose(["x", "y"], {"a": [0.1, 0.1], "b": x})


def test_no_duplicate_models():
    with pytest.raises(ValueError):
        choose(["x", "x"], {"a": [0.1, 0.2], "b": [0.3, 0.4]})
