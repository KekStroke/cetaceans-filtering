"""Internal field scoring. No output of this module belongs in a public release."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching

from .catalogue import TYPES, SEEDS, confusion
from .owner import owner
from .io import log, read, rows, save, sha256, write_rows

BIN = 100_000_000
NS = 1_000_000_000


def ratio(a, b):
    return float(a/b) if b else None


def overlap_masks(events, duration):
    """Partition time into silence, one event, repeated type and distinct types."""
    n = (duration+BIN-1)//BIN
    edges = np.minimum(np.arange(n+1, dtype=np.int64)*BIN, duration)
    masks = np.zeros((n, 4), dtype=np.int64)
    transitions = defaultdict(list)
    for ev in events:
        if not 0 <= ev["start"] < ev["end"] <= duration:
            raise ValueError("invalid event")
        transitions[ev["start"]].append((ev["label"], 1))
        transitions[ev["end"]].append((ev["label"], -1))
    active, left = Counter(), 0
    for right in sorted(set(transitions) | {duration}):
        if left < right:
            ntypes = sum(v > 0 for v in active.values())
            cls = 3 if ntypes > 1 else min(2, sum(active.values()))
            lo, end = left//BIN, (right+BIN-1)//BIN
            masks[lo:end, cls] += np.minimum(right, edges[lo+1:end+1])-np.maximum(left, edges[lo:end])
        for k, v in transitions[right]:
            active[k] += v
        left = right
    if np.any(masks < 0) or not np.array_equal(masks.sum(1), np.diff(edges)):
        raise ValueError("non-exclusive masks")
    return masks


def time_ap(score, p, w):
    if not np.isfinite(score).all() or np.any((p < 0) | (w < p)):
        raise ValueError("invalid time contributions")
    if not p.sum():
        return None
    order = np.argsort(-score, kind="stable")
    tied = score[order]
    end = np.r_[tied[:-1] != tied[1:], True]
    tp = np.cumsum(p[order])[end]
    weight = np.cumsum(w[order])[end]
    delta = np.diff(tp, prepend=0).astype(np.float64)
    return float(np.sum(delta * (tp/weight)) / tp[-1])


def time_summary(prob, masks, hit):
    w, p = masks.sum(1), masks[:, 1:].sum(1)
    tp, pos, truth = int(p[hit].sum()), int(w[hit].sum()), int(p.sum())
    per = {k: ratio(masks[hit, i].sum(), masks[:, i].sum()) for i, k in
           enumerate(("single", "same", "different"), 1)}
    return dict(tp_s=tp/NS, fp_s=(pos-tp)/NS, fn_s=(truth-tp)/NS, total_s=int(w.sum())/NS,
                precision=ratio(tp, pos), recall=ratio(tp, truth), f1=ratio(2*tp, pos+truth),
                ap=time_ap(prob, p, w), prevalence=ratio(truth, w.sum()), recall_overlap=per)


def type_summary(matrix):
    support = matrix.sum(1)
    den = support + matrix.sum(0)
    f = [ratio(2*matrix[i, i], den[i]) for i in range(11)]
    available = [f[i] for i in range(11) if support[i]]
    return dict(macro_f1=float(np.mean(available)) if len(available) == 11 else None,
                presented=float(np.mean(available)) if available else None,
                precision_by_type=[ratio(matrix[i, i], matrix[:, i].sum()) for i in range(11)],
                f1_types=f, support=support.tolist(), confusion=matrix.tolist())


def matched_events(pred, duration, events):
    """Maximum one-to-one interval matching in chronological input order."""
    changes = np.diff(np.r_[False, pred, False].astype(np.int8))
    starts = np.flatnonzero(changes == 1)*BIN
    stops = np.minimum(np.flatnonzero(changes == -1)*BIN, duration)
    if not events or not len(starts):
        return np.zeros(len(events), bool)
    a = np.array([e["start"] for e in events])[:, None]
    b = np.array([e["end"] for e in events])[:, None]
    allowed = (abs(starts[None]-a) <= 2*BIN) & (2*abs(stops[None]-b) <= np.maximum(4*BIN, b-a))
    return maximum_bipartite_matching(csr_matrix(allowed), perm_type="column") >= 0


def load_field(folder, truth):
    receipt = read(folder/"predicted.json")
    if sha256(folder/"time.jsonl") != receipt["steps"] or sha256(folder/"prompts.jsonl") != receipt["prompts"]:
        raise ValueError("field metadata changed")
    times = list(rows(folder/"time.jsonl"))
    prompts = list(rows(folder/"prompts.jsonl"))
    for r in times:
        ref = truth[r["id"]]
        if r["duration"] != ref["duration_ns"]:
            raise ValueError("duration mismatch")
        r["mask"] = overlap_masks(ref["events"], r["duration"])
        if len(r["mask"]) != r["stop"] - r["start"]:
            raise ValueError("time cells")
    if len(times) != owner()["files"] or {i["id"] for i in times} != set(truth):
        raise ValueError("field coverage")
    expected = {(key, i) for key, v in truth.items() for i in range(len(v["events"]))}
    seen = set()
    for r in prompts:
        a = [truth[r["id"]]["events"][i] for i in r["indices"]]
        if r["kind"] == "pair":
            events = truth[r["id"]]["events"]
            active = [i for i, e in enumerate(events) if e["start"] < r["end"] and r["start"] < e["end"]]
            if len(active) != 2 or active != r["indices"]:
                raise ValueError("unexpected pair composition")
            if (max(v["start"] for v in a) > r["start"] or min(v["end"] for v in a) < r["end"]
                    or r["start"] >= r["end"]):
                raise ValueError("pair not inside intersection")
        elif max(v["start"] for v in a) != r["start"] or min(v["end"] for v in a) != r["end"]:
            raise ValueError("prompt boundaries")
        if r["kind"] == "event":
            seen.add((r["id"], r["indices"][0]))
    if expected != seen or len(seen) != owner()["events"]:
        raise ValueError("prompt coverage")
    return times, prompts, receipt


def type_and_pairs(prompts, probs, truth):
    examples, pairs = [], []
    for prompt in prompts:
        ref = truth[prompt["id"]]
        ev = [ref["events"][i] for i in prompt["indices"]]
        labels = sorted({TYPES.index(e["label"]) for e in ev})
        average = probs[prompt["first"]:prompt["stop"]].mean(0, dtype=np.float64)
        v = dict(group=ref["group"], id=prompt["id"], indices=prompt["indices"])
        if len(ev) == 1 and ev[0]["usable"]:
            examples.append(dict(v, label=labels[0], predicted=int(average[:11].argmax()), p=average.tolist()))
        if len(labels) == 2:
            order = np.argsort(-average[:11], kind="stable")[:2]
            pairs.append(dict(v, label=labels, predicted=sorted(map(int, order))))
    return examples, pairs


def pair_control(pairs, common, draws=10000):
    def encode(a):
        return a[0]*11+a[1]

    pred = np.array([encode(p["predicted"]) for p in pairs])
    truth = np.array([encode(p["label"]) for p in pairs])
    if not len(truth):
        return None
    dist = np.zeros(draws)
    days = np.array([p["group"] for p in pairs])
    rng = np.random.default_rng(2027)
    for d in np.unique(days):
        subset = days == d
        shuffle = rng.permuted(np.tile(pred[subset], (draws, 1)), axis=1)
        dist += (shuffle == truth[subset]).sum(1)
    dist /= len(truth)
    return dict(n=len(truth), hits=int(np.sum(pred == truth)), accuracy=float(np.mean(pred == truth)),
                frequent_pair=common, frequent_accuracy=float(np.mean(encode(common) == truth)),
                shuffled_mean=float(dist.mean()), shuffled_95=np.quantile(dist, [.025, .975]).tolist())


def summary(by_file, examples, pairs, common, exclude=None):
    kept = [v for v in by_file if v["group"] != exclude]
    ex = [r for r in examples if r["group"] != exclude]
    pair = [r for r in pairs if r["group"] != exclude]
    y = np.array([r["label"] for r in ex], dtype=np.int64)
    predicted = np.array([r["predicted"] for r in ex], dtype=np.int64)
    matrix = confusion(y, predicted, 11)
    o = time_summary(*(np.concatenate([v[k] for v in kept]) for k in ("p", "mask", "hit")))
    for tag in ("isolated", "overlap"):
        count, total = np.sum([v[tag] for v in kept], axis=0)
        o[tag] = dict(matched=int(count), n=int(total), recall=ratio(count, total))
    return dict(O=o, K=type_summary(matrix), pairs=pair_control(pair, common))


def score_seed(folder, truth, times, prompts, common, seed, out, meta, mode="A"):
    path = folder/(str(seed)+".npz")
    if sha256(path) != meta["seeds"][str(seed)]:
        raise ValueError("changed predictions")
    with np.load(path, allow_pickle=False) as values:
        time_prob = values["time_probs"]
        prompt_prob = values["prompt_probs"]
        if not all(np.isfinite(v).all() and np.allclose(v.sum(1), 1, atol=1e-6)
                   for v in (time_prob, prompt_prob)):
            raise ValueError("probability mismatch")
        thresholds = np.broadcast_to(values["threshold"], (len(times),))
        if mode == "A":
            info = read(folder.parent/"source"/str(seed)/"lock.json")
            if (float(values["threshold"]) != info["calibration"]["threshold"]
                    or int(values["depth"]) != info["depth"] or int(values["step"]) != info["step"]):
                raise ValueError("catalogue selection changed")
    examples, pairs = type_and_pairs(prompts, prompt_prob, truth)
    if len(examples) != owner()["usable"] or len(pairs) != owner()["pairs"]:
        raise ValueError(f"unexpected eligible and mixed pair counts {len(examples)}, {len(pairs)}")
    by_file, contributions = [], []
    for r, threshold in zip(times, thresholds):
        ref = truth[r["id"]]
        p = 1-time_prob[r["start"]:r["stop"], 11].astype(np.float64)
        hit = p >= threshold
        matches = matched_events(hit, r["duration"], ref["events"])
        isolated = np.array([e["isolated"] for e in ref["events"]], bool)
        counts = dict(isolated=[int(matches[isolated].sum()), int(isolated.sum())],
                      overlap=[int(matches[~isolated].sum()), int((~isolated).sum())])
        group = ref["group"]
        by_file.append(dict(group=group, p=p, hit=hit, mask=r["mask"], **counts))
        contributions.append(dict(group=group, id=r["id"], time=time_summary(p, r["mask"], hit),
                                  matched=matches.tolist(), threshold=float(threshold), **counts))
    full = summary(by_file, examples, pairs, common)
    if (full["O"]["isolated"]["n"] != owner()["isolated"]
            or full["O"]["overlap"]["n"] != owner()["events"]-owner()["isolated"]
            or full["K"]["support"] != owner()["support"]):
        raise ValueError("event denominators")
    if abs(full["O"]["tp_s"] + full["O"]["fn_s"] - owner()["seconds"]) > .001:
        raise ValueError("positive-time union")
    days = sorted(set(v["group"] for v in by_file))
    leave = {d: summary(by_file, examples, pairs, common, d) for d in days}
    if len(leave) != owner()["days"]:
        raise ValueError("unexpected day groups")
    out = out/str(seed)
    paths = {k: write_rows(out/(k+".jsonl"), v) for k, v in (
        ("files", contributions), ("types", examples), ("intersections", pairs))}
    result = dict(seed=seed, mode=mode, internal_only=True, full=full, omit_day=leave, files=paths,
                  days_by_type={TYPES[i]: sorted({e["group"] for e in examples if e["label"] == i})
                                for i in range(11)}, thresholds=thresholds.tolist())
    if mode == "A":
        result["calibration"] = info["calibration"]
    save(out/"score.json", result)
    return result


def run(roles, root, out, mode, alternate=None):
    meta = read(roles/"roles.json")
    if any(sha256(roles/(k+".jsonl")) != meta[k] for k in ("field", "clips")):
        raise ValueError("cohort changed")
    truth = {r["id"]: r for r in rows(roles/"field.jsonl")}
    frequencies = Counter(r["label"] for r in rows(roles/"clips.jsonl")
                          if r["role"] == "train" and r["version"] == "original")
    frequent = sorted(sorted(range(11), key=lambda i: (-frequencies[TYPES[i]], i))[:2])
    transfer = read(root/"transfer.json")
    scores, schedules = {}, {}
    for name, output in transfer.items():
        log("field_score", model=name, mode=mode)
        model = root/name
        if (sha256(model/"source/trained.json") != output["source"]
                or sha256(model/"field/predicted.json") != output["field"]):
            raise ValueError("field output receipt")
        table = read(model/"source/trained.json")
        for seed in SEEDS:
            lock = model/"source"/str(seed)/"lock.json"
            if sha256(lock) != table["heads"][str(seed)]:
                raise ValueError("head changed")
            digest = read(lock)["plan_sha"]
            if schedules.setdefault(seed, digest) != digest:
                raise ValueError("unpaired source schedule")
        times, prompts, receipt = load_field(model/"field", truth)
        folder = model/"field" if mode == "A" else alternate/name/mode
        if mode != "A":
            receipt = read(folder/"predicted.json")
        result = [score_seed(folder, truth, times, prompts, frequent, s, out/name/mode, receipt, mode)
                  for s in SEEDS]
        scores[name] = {k: float(np.mean([r["full"][task][metric] for r in result]))
                        for k, task, metric in (("O", "O", "f1"), ("AP", "O", "ap"), ("K", "K", "macro_f1"))}
        save(out/("internal_"+mode+".json"), scores)
    log("field_score_complete", models=len(scores), mode=mode)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("roles", type=Path)
    ap.add_argument("root", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--mode", default="A", choices=("A", "B", "C"))
    ap.add_argument("--alternate", type=Path)
    args = ap.parse_args()
    run(args.roles, args.root, args.out, args.mode, args.alternate)
