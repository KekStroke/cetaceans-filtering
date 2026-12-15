"""Checks for the additional species solver budget."""

import copy

import pytest

from mmb import species
from mmb.v4.solver_check import chosen, validate_grid


def grid():
    rows = [
        dict(depth=d, C=c, folds=[0.5] * 3, accuracy=0.5) for d in (1, 2) for c in species.C_VALUES
    ]
    return dict(
        candidates=rows,
        selected=copy.deepcopy(rows[4]),
        optimization=dict(
            max_iter=3000,
            inner_fits=3 * len(rows),
            outer_iter=2999,
            inner_limit=[dict(depth=2, C=0.01, inner=1)],
        ),
    )


def test_decisions_do_not_use_outer_scores():
    d = grid()
    assert validate_grid(d, [1, 2]) == [(2, 0.01, 1)]
    assert chosen(d["candidates"]) == d["selected"]
    d["candidates"][4].update(accuracy=0.25, folds=[0.25] * 3)
    assert chosen(d["candidates"])["depth"] == 1
    with pytest.raises(ValueError, match="validation decision"):
        validate_grid(d, [1, 2])


def test_invalid_caps_and_missing_fits():
    d = grid()
    d["optimization"]["inner_limit"] *= 2
    with pytest.raises(ValueError, match="capped fits"):
        validate_grid(d, [1, 2])
    d = grid()
    d["candidates"].pop()
    with pytest.raises(ValueError, match="incomplete search"):
        validate_grid(d, [1, 2])
    d = grid()
    d["optimization"]["max_iter"] = 12000
    with pytest.raises(ValueError, match="budget"):
        validate_grid(d, [1, 2])
