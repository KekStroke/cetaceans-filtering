"""Fix within-update duplicates using the frozen control order, without changing the sample histogram."""

import hashlib
import os
from pathlib import Path

import numpy as np

from mmb.io import log, read, rows, save, sha256


def read_order(original, n):
    streams = [rows(original / "trace" / f"training-rank{i}.jsonl") for i in range(2)]
    order = np.array([a["rows"] + b["rows"] for a, b in zip(*streams)], dtype="<i8")
    assert order.shape == (20000, 80) and order.min() == 0 and order.max() == n - 1
    for u in (10000, 20000):
        assert (
            hashlib.sha256(order[:u]).hexdigest() == read(original / f"checked-{u}.json")["order"]
        )
    return order


def collisions(order, mapping):
    sorted_ids = np.sort(mapping[order], axis=1)
    return np.flatnonzero(np.any(sorted_ids[:, 1:] == sorted_ids[:, :-1], axis=1))


def balance(mapping, targeted, group, order):
    # Preserve group, membership of the unchanged half, and the audio multiset.
    bad = collisions(order, mapping)
    at = np.full((len(mapping), 4), -1, dtype=np.int32)
    for i, part in enumerate(np.array_split(order, [5130, 10260, 15390])):
        at[part.ravel(), i] = np.repeat(np.arange(len(part)) + 5130 * i, 80)
    assert np.all(at[:, :3] >= 0)
    before = mapping.copy()
    swaps = 0
    for b in bad:
        slots = order[b]
        seen = set()
        for s in sorted(slots, key=lambda k: bool(targeted[k])):
            x = mapping[s]
            if x not in seen:
                seen.add(x)
                continue
            assert targeted[s]
            # Exclude all batches that contain s or a potential partner t with conflict.
            aa = at[s]
            aa = aa[aa >= 0]
            for t in np.flatnonzero((group == group[s]) & targeted):
                y = mapping[t]
                if y == x or np.any(mapping[order[aa]] == y):
                    continue
                bb = at[t]
                if np.any(mapping[order[bb[bb >= 0]]] == x):
                    continue
                mapping[s], mapping[t] = y, x
                seen.add(y)
                swaps += 1
                break
    assert np.array_equal(np.sort(before), np.sort(mapping))
    assert np.array_equal(mapping[~targeted], before[~targeted])
    assert np.array_equal(group[mapping], group)
    remaining = collisions(order, mapping)
    return dict(before=len(bad), swaps=swaps, remaining=remaining.tolist())


def run(root, original, activity, out):
    index = root / "release/windows.jsonl"
    receipt = read(activity / "verified.json")
    assert sha256(index) == receipt["windows_sha"]
    items = [
        (r["group_id"], int(r["window_id"][:15], 16)) for r in rows(index) if r["split"] == "train"
    ]
    order = read_order(original, len(items))
    group = np.unique([g for g, _ in items], return_inverse=True)[1]
    receipt["batches"] = {}
    for key in ("sample", "energy"):
        path = activity / (key + ".npz")
        assert sha256(path) == receipt[key]
        a = dict(np.load(path, allow_pickle=False))
        assert np.array_equal(a["identities"], [i for _, i in items])
        b = balance(a["mapping"], a["targeted"], group, order)
        assert a["active"][a["mapping"][a["targeted"]]].all()
        np.savez(out / path.name, **a)
        receipt["batches"][key] = b
        receipt["initial_" + key] = receipt[key]
        receipt[key] = sha256(out / path.name)
        log("balanced", key=key, **b)
    receipt["paired"] = {
        str(u): {
            k: t[k]
            for k in (
                "initial_student",
                "order",
                "masks",
                "validation_mask",
                "train_count",
                "valid_steps",
                "windows",
            )
        }
        for u in (10000, 20000)
        for t in [read(original / f"checked-{u}.json")]
    }
    save(out / "verified.json", receipt)
    log("sampling_ready", sample=receipt["sample"], energy=receipt["energy"], errors=0)


if __name__ == "__main__":
    import sys

    base = Path(os.environ["MMB_Y"])
    reports = base / "reports/marine-mammal-bench"
    run(
        base / "datasets/marine-mammal-bench/ssl300-random-v2",
        reports / "v3_uniform/T16000",
        reports / sys.argv[1],
        Path(os.environ["MMB_OUT"]),
    )
