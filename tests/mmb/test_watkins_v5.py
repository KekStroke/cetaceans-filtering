"""Small synthetic, deterministic inputs. No audio or weights required."""
import csv
import json
import numpy as np
import pytest

from mmb.v5.adapter import evaluate, export
from mmb.v5.evaluation import Design, FOLDS, PREDICTIONS, ROUTES, checksum, rows, score
from mmb.v5.selector import select, select_arrays, sig


def write(path, records):
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FOLDS)
        w.writeheader()
        w.writerows(records)


@pytest.fixture
def task(tmp_path):
    records = []
    preds = []
    labels = ["A, B", "B", "C"]
    for p in ROUTES:
        for i in range(45):
            k = i // 9
            item = f"item{i}"
            y = labels[i % 3]
            group = f"block{i//3}"
            records.append(
                dict(
                    protocol=p,
                    item_id=item,
                    label=y,
                    group_id=group,
                    joint_id=group,
                    outer=k,
                    **{f"inner{j}": -1 if k == j else (i // 3) % 3 for j in range(5)},
                )
            )
            for model in ["first", "second", "third"]:
                good = (p == "C5" and model != "second") or (p == "T5" and model == "second")
                preds.append(
                    dict(
                        mode="nested",
                        model=model,
                        protocol=p,
                        item_id=item,
                        outer=str(k),
                        truth=y,
                        prediction=y if good else labels[(i + 1) % 3],
                    )
                )
    path = tmp_path / "folds.csv"
    write(path, records)
    return path, records, preds


def test_paired_order_and_resampling(task):
    path, _, preds = task
    m = score(Design.read(path), reversed(preds), ["first", "second", "third"], "nested")
    assert m["items"] == 45 and m["groups"] == 15
    assert m["paired_pp"]["second"] == -100
    assert m["delta_pp"] == 100 and m["ci95_pp"] == [100, 100]


@pytest.mark.parametrize("fault", ["duplicate", "missing", "prediction", "truth", "outer"])
def test_reject_bad_responses(task, fault):
    path, _, v = task
    if fault == "duplicate":
        v.append(v[0])
    elif fault == "missing":
        v.pop(0)
    else:
        v[0][fault] = "wrong"
    with pytest.raises(ValueError):
        score(Design.read(path), v, ["first"], "nested")


@pytest.mark.parametrize(
    "key,value", [("inner1", 2), ("inner0", 0), ("outer", 2), ("joint_id", "mixed")]
)
def test_protect_groups(task, key, value):
    path, records, _ = task
    records[0][key] = value
    write(path, records)
    with pytest.raises(ValueError):
        Design.read(path)


def test_joint_must_cover_related_clips(task):
    path, records, _ = task
    # Same class support, valid folds but the uncertainty unit splits the clip group.
    for row in records:
        if row["item_id"] == "item1":
            row["joint_id"] = "separate"
            if row["protocol"] == "J5":
                row["group_id"] = "separate"
    write(path, records)
    with pytest.raises(ValueError, match="split group"):
        Design.read(path)


def test_copies_must_stay_in_one_tape_group(task):
    path, records, _ = task
    # Identical outer/inner numbers and a shared joint group can hide this split.
    for row in records:
        if row["protocol"] == "T5" and row["item_id"] == "item1":
            row["group_id"] = "other-tape"
    write(path, records)
    with pytest.raises(ValueError, match="C5 component spans multiple T5 groups"):
        Design.read(path)


def test_different_group_names_are_allowed(task):
    path, records, _ = task
    for row in records:
        if row["protocol"] == "C5":
            row["group_id"] = "copy-" + row["item_id"]
    write(path, list(reversed(records)))
    assert len(Design.read(path).truth) == 45


def test_support_and_tie():
    y = np.tile(np.arange(3), 6)
    y[0] = 3
    n = len(y)
    inner = np.repeat(np.arange(3), 6)
    r = select_arrays(list(map(str, range(n))), np.zeros((n, 2, 1)), y, inner, [2, 7], np.arange(4))
    assert sum(r["supported"]) == n - 1
    assert all(c["denominator"] == n - 1 for c in r["candidates"])
    assert (r["selected"]["depth"], r["selected"]["C"]) == (7, 0.01)
    with pytest.raises(ValueError, match="empty supported denominator"):
        select_arrays(
            list(map(str, range(n))), np.zeros((n, 1, 2)), inner, inner, [0], np.arange(3)
        )


def test_strided_features_and_isolation(task):
    path, _, _ = task
    design = Design.read(path)
    ids = list(design.truth)
    x = np.random.default_rng(48).normal(size=(len(ids), 3, 2)).transpose(0, 2, 1)
    assert sig({"a": x}) == sig({"a": x.copy(order="C")})
    view = design.training_view("T5", 1)
    assert view["labels"].count(None) == 9
    a = select(ids, x, [1, 3], view, "T5", None, 1)
    for i in a["test_ids"]:
        design.truth[i] = "withheld"
    b = select(ids[::-1], x[::-1], [1, 3], design.training_view("T5", 1), "T5", None, 1)
    assert a["selection_sha"] == b["selection_sha"]
    np.testing.assert_array_equal(a["proba"], b["proba"])


def test_feature_handoff(task, tmp_path):
    path, _, _ = task
    design = Design.read(path)
    ids = list(design.truth)
    features = np.eye(3)[np.arange(len(ids)) % 3, None, :]
    out = tmp_path / "run"
    f = tmp_path / "x.npz"
    options = dict(weights_sha256="a" * 64, inputs_sha256="3" * 64)
    export(f, ids[::-1], [1], features[::-1], **options)
    evaluate(path, f, out, "demo", fixed_layer=1)
    csv_path = out / "predictions.csv"
    assert json.loads((out / "complete.json").read_text())["predictions"] == checksum(csv_path)
    r = score(design, rows(csv_path, PREDICTIONS), ["demo"], "fixed")
    assert r["delta_pp"] == 0 and r["correct"]["demo"]["C5"] == len(ids)
    with pytest.raises(FileExistsError):
        evaluate(path, f, out, "demo")
    with pytest.raises(ValueError, match="IDs"):
        export(tmp_path / "bad.npz", ids[:-1] + [ids[0]], [1], features, **options)
