from pathlib import Path

import numpy as np
from mmb.cells import truth, interior, PATCH
from mmb.io import save, sha256, write_rows, read, rows
from mmb.timing import linear_probe, bootstrap_ba, permute_ba, fit, evaluate


def test_quarter_boundaries():
    cells = [dict(start=160*i, end=160*(i+1)) for i in range(7)]
    labels, info = truth(cells, [0, 160+40, 400, 600, 960, 1000, 1120])
    assert labels.tolist() == [0, 1, 2, 3, -1, -1, -1]
    assert info == dict(n0=2, n1=4, n2plus=1, annotations=7, covered=6, quarters=[1]*4)


def test_center():
    for period, delta in ((20_000_000, -10_000_000), (40_000_000, -20_000_000)):
        first = PATCH[0] - 80_000_000 + period//2
        result, _ = interior((first, period, 2_500_000_000//period), 2_500_000_000, 0, 2_500_000_000)
        assert len(result) == 13
        assert all(item[-1] == delta for item in result)


def test_probe_and_resampling():
    y = np.tile(np.arange(4), 8)
    features = np.eye(4)[y]
    train = np.arange(16)
    p, fit_data = linear_probe(features, train, y[train])
    assert np.array_equal(p, y) and np.allclose(fit_data["mean"], .25)
    assert linear_probe(features, train[:3], y[train[:3]])[1] is None
    pred = np.array([p, (p+1)%4, np.full_like(p, -1)])
    files = np.repeat([1, 2, 3, 4], 8)
    point, boot = bootstrap_ba(y, pred, files)
    assert np.allclose(point[:2], [1, 0]) and np.isnan(point[2])
    assert np.allclose(boot[:, :2], [1, 0]) and np.isnan(boot[:, 2]).all()
    null = permute_ba(y, pred, files, repetitions=25)
    assert np.array_equal(null, permute_ba(y, pred, files, repetitions=25), equal_nan=True)
    assert 0 < null[:, 0].mean() < 1
    point, boot = bootstrap_ba(y, pred, y)
    assert np.isnan(boot[:, 0]).any()
    assert np.allclose(permute_ba(y, pred, y, repetitions=25)[:, 0], 1.)


def test_fit_all_before_score(tmp_path: Path):
    records = {}
    cells = []
    for i in range(4):
        k = str(i)
        common = dict(id=k, group=k, full_coverage_verified=False,
                      toa_ns=[160*j+40*(j%4) for j in range(8)])
        records[k] = (dict(common, archive="W", strict=True, roles=["train"]*10)
                      if i >= 2 else dict(common, archive="D", role=["train", "test"][i]))
        cells.extend(dict(id=k, start=160*j, end=160*j+160, delta=0) for j in range(10))
    fn = tmp_path/"tokens.npy"
    features = np.vstack([np.eye(4)[np.arange(10)%4]]*4)
    np.save(fn, np.tile(features[:, None], (1, 4, 1)))
    files = {"tokens.npy": sha256(fn), "cells.jsonl": write_rows(tmp_path/"cells.jsonl", cells)}
    save(tmp_path/"timing.json", dict(cells=40, by_file={k: dict(kept=10) for k in records},
                                      files=files, axis=PATCH, model="test"))
    write_rows(tmp_path/"clicks.jsonl", records.values())
    out = tmp_path/"score"
    fit(tmp_path, records, out, [tmp_path])
    assert read(out/"frozen.json")["paired"] == 40
    assert (np.load(out/"predictions.npy") >= 0).all()
    evaluate(tmp_path, tmp_path, out)
    assert all(row["estimate"] == 1. for row in rows(out/"scores.jsonl") if row["probe"] == "last")
