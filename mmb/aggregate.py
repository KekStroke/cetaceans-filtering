"""Reconstruct internal-only rankings and uncertainty from verified contributions.

For point-only TOA annotations a ranking is a sensitivity analysis. There is
no automatic promotion to a primary leaderboard or public artifact.
"""
from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from .owner import owner
from .io import log, read, rows, save, sha256, write_rows
from .ranking import COMPONENTS, compare, order, positions, validate_roster
from .uncertainty import draws, finite, interval, ratio

NAMES = ["base", "native", "time_ap", "event_ap", "strict", "control37", "clips", "without_field"]
HEADS = ("common", "native")
SEEDS = (5, 11, 23)
TAGS = ["D0"]+[f"W{i}" for i in range(10)]
MAIN = 20_000_000
K21 = 9


def verified(path, digest):
    if sha256(path) != digest:
        raise ValueError("changed file: "+path.name)
    return path


def keyed(records, ref):
    group = {}
    for r in records:
        if r["id"] in group or r["id"] not in ref:
            raise ValueError("repeated or unexpected prediction")
        group[r["id"]] = r
    if set(ref) != group.keys():
        raise ValueError("incomplete predictions")
    return group


def role_data(roles):
    info = read(roles/"roles.json")
    lock = read(roles/"roster-lock.json")
    verified(Path(__file__).with_name("protocol.json"), lock["sha"])
    roster = lock["protocol"]["frozen_public_set"]
    validate_roster(roster)
    src = {}
    for k in ("clicks", "species", "field"):
        path = verified(roles/(k+".jsonl"), info[k])
        src[k] = {r["id"]: r for r in rows(path)}
    c = list(src["clicks"].values())
    d = {r["id"]: r for r in c if r["archive"] == "D" and r["role"] == "test"}
    w = {r["id"]: r for r in c if r["archive"] == "W"}
    s, a = src["species"], src["field"]
    groups = dict(D={r["group"] for r in d.values()},
                  W={r["joint"] for r in list(w.values())+list(s.values())},
                  A={r["group"] for r in a.values()})
    if ((len(d), len(w), len(s), len(a)) != (8, 38, 1579, owner()["files"]) or len(groups["D"]) != 8 or
            len(groups["A"]) != owner()["days"] or sum(len(r["events"]) for r in a.values()) != owner()["events"] or
            sum(len(r["toa_ns"]) for r in w.values()) != 1738 or
            sum(int(r["strict"]) for r in w.values()) != 37 or
            sum(len(r["toa_ns"]) for r in w.values() if r["strict"]) != 1660 or
            sum(len(r["toa_ns"]) for r in d.values()) != 5766):
        raise ValueError("wrong target cohorts")
    if any(r["full_coverage_verified"] for r in c):
        raise ValueError("use interval-based evaluation for revised annotations")
    return roster, info, dict(D=d, W=w, S=s, A=a), groups


class Samples:
    """Row zero is observed. Then leave-one-group-out, then shared bootstrap rows."""
    def __init__(self, groups):
        self.omit = [(k, g) for k in sorted(groups) for g in sorted(set(groups[k]))]
        self.boot = len(self.omit)+1
        self.weights = {}
        self.index = {}
        rng = np.random.Generator(np.random.PCG64(2027))
        for domain in sorted(groups):
            levels, counts = draws(groups[domain], rng)
            self.index[domain] = {g: i for i, g in enumerate(levels)}
            fixed = np.ones((self.boot, len(levels)))
            for j, (k, g) in enumerate(self.omit, start=1):
                if k == domain:
                    fixed[j, self.index[k][g]] = 0
            self.weights[domain] = np.vstack([fixed, counts])
        self.n = self.boot+10000

    def total(self, domain, array):
        values = self.weights[domain] @ array.reshape(len(array), -1)
        return values.reshape((self.n,)+array.shape[1:])


def f1(counts):
    tp, fp, fn = np.moveaxis(counts[..., :3], -1, 0)
    return ratio(2*tp, 2*tp+fp+fn)


def macro(confusion, drop=False):
    """Exclude true K21 only and count predictions of K21 on all other classes."""
    indices = np.delete(np.arange(11), K21) if drop else np.arange(11)
    sub = confusion[..., indices, :]
    truth = sub.sum(-1)
    predicted = sub.sum(-2)[..., indices]
    tp = sub[..., np.arange(len(indices)), indices]
    values = ratio(2*tp, truth+predicted)
    return np.where((truth > 0).all(-1), values.mean(-1), np.nan)


def species(root, name, ref, samples, hashes):
    out = {}
    for grouping in ("linked", "pcm_f32"):
        p = root/name/grouping
        lock = read(p/"scores.json")
        if (lock["hashes"]["cohort"] != hashes["species"] or
                lock["hashes"]["splits"] != hashes["species_"+grouping]):
            raise ValueError("species data mismatch")
        pred = verified(p/"predictions.jsonl", lock["hashes"]["predictions"])
        records = keyed(rows(pred), ref)
        terms = np.zeros((len(samples.index["W"]), 2))
        for k, r in records.items():
            if r["label"] != ref[k]["label"] or r["group"] != ref[k]["joint"]:
                raise ValueError("species truth mismatch")
            terms[samples.index["W"][r["group"]]] += [r["predicted"] == r["label"], 1]
        good, n = samples.total("W", terms).T
        result = ratio(good, n)
        if not np.isclose(result[0], lock["scores"]["accuracy"], atol=1e-12, rtol=0):
            raise ValueError("species accuracy mismatch")
        out[grouping] = result
    return out


def field(root, name, ref, samples, by_seed=False):
    nt = len(samples.index["A"])
    t = np.zeros((nt, 3, 3), dtype=np.int64)
    cm = np.zeros((nt, 3, 11, 11), dtype=np.int64)
    ap = []
    for i, seed in enumerate(SEEDS):
        p = root/name/"A"/str(seed)
        lock = read(p/"score.json")
        if not lock["internal_only"] or lock["seed"] != seed or lock["mode"] != "A":
            raise ValueError("expected internal transfer A")
        for k, r in keyed(rows(verified(p/"files.jsonl", lock["files"]["files"])), ref).items():
            j = samples.index["A"][r["group"]]
            if r["group"] != ref[k]["group"] or len(r["matched"]) != len(ref[k]["events"]):
                raise ValueError("field days or event counts changed")
            t[j, i] += [round(r["time"][label]*1e9) for label in ("tp_s", "fp_s", "fn_s")]
        seen = set()
        for v in rows(verified(p/"types.jsonl", lock["files"]["types"])):
            key = v["id"], tuple(v["indices"])
            if key in seen or v["group"] != ref[v["id"]]["group"] or len(key[1]) != 1:
                raise ValueError("unaligned field prompt")
            seen.add(key)
            cm[samples.index["A"][v["group"]], i, v["label"], v["predicted"]] += 1
        if len(seen) != owner()["usable"] or not np.array_equal(cm[:, i].sum((0, 2)), lock["full"]["K"]["support"]):
            raise ValueError("type counts")
        ap.append(lock["full"]["O"]["ap"])
    if np.sum(cm[:, :, K21]) != owner()["support"][K21]*len(SEEDS):
        raise ValueError("unexpected type support")
    time_f1 = f1(samples.total("A", t))
    mat = samples.total("A", cm)
    k11 = macro(mat)
    k10 = macro(mat, drop=True)
    if by_seed:
        support = (cm[:, 0].sum(-1) > 0).sum(0).tolist()
        return dict(O=time_f1, K=k11, K10=k10, AP=ap, days_per_class=support)
    return dict(O=time_f1.mean(-1), K=k11.mean(-1), K10=k10.mean(-1), AP=float(np.mean(ap)))


def clicks(cfg, name, ref, samples, hashes):
    root, source = Path(cfg["score"]), Path(cfg["fit"])
    lock = read(root/"scored.json")
    trained = read(verified(source/"fit_complete.json", lock["source"]))
    if (name != lock["model"] or name != trained["model"] or lock["roles"] != hashes["clicks"]
            or lock["scope"] != "exploratory_full_file_negatives"):
        raise ValueError("detector scores or coverage do not match")
    out = {}
    models = {}
    detail = {}
    scores = list(rows(verified(root/"scores.jsonl", lock["scores"])))
    if len(scores) != 1920 or any(r["primary_f1"] is not None or r["primary_ap"] is not None for r in scores):
        raise ValueError("incomplete sensitivity or unapproved primary results")
    for direction, target, tags in [("D", "W", TAGS[:1]), ("W", "D", TAGS[1:])]:
        expected = ref[target]
        cohort = "W38" if target == "W" else "D8"
        linked = samples.index[target]
        n = 3*len(tags)
        grid = np.zeros((len(linked), n, 4, 3), np.int64)
        selections = []
        for rot, tag in enumerate(tags):
            receipt = trained["trained"][tag]
            for s, seed in enumerate(SEEDS):
                k = 3*rot+s
                selected = read(verified(source/tag/str(seed)/"selected.json", receipt["selection_hashes"][str(seed)]))
                selections.append(dict(model=name, seed=seed, source=direction, tag=tag, gate=receipt["gate"],
                                       depth=selected["selected"], fixed=selected["fixed"]))
                paths = {}
                for layer in ("selected", "fixed"):
                    for head in HEADS:
                        token = head+str(selected[layer])
                        key = f"{tag}/{seed}/{token}"
                        p = root/"contributions"/key
                        if token not in paths:
                            record = read(verified(p/"counts.json", lock["heads"][key]))
                            if record["lock"] != selected["heads"][token]:
                                raise ValueError("selection and counts disagree")
                            files = verified(p/"files.jsonl", record["contributions"])
                            paths[token] = keyed((r for r in rows(files) if r["role"] == "transfer"), expected)
                        index = 2*int(layer == "fixed")+int(head == "native")
                        for wav, r in paths[token].items():
                            x = expected[wav]
                            if (r["group"] != x["group"] or r["joint"] != x.get("joint") or
                                    r["strict"] != x.get("strict", True)):
                                raise ValueError("wrong group or timing coverage")
                            g = linked[r["joint"] if target == "W" else r["group"]]
                            result = r["results"]["main"][str(MAIN)]
                            count = result["count"]
                            if not count or count[0]+count[2] != len(x["toa_ns"]):
                                raise ValueError("missing threshold or different targets")
                            grid[g, k, index] += count[:3]
        pooled = f1(samples.total(target, grid))
        observed = pooled[0].reshape(len(tags), 3, 4)
        estimate = pooled.mean(1)
        out[direction] = estimate[:, 0]
        for label, offset in (("selected", 0), ("fixed", 2)):
            delta = estimate[:, offset]-estimate[:, offset+1]
            detail[direction+"_"+label] = dict(
                source=direction, layer=label, common=finite(estimate[0, offset]),
                native=finite(estimate[0, offset+1]), difference=finite(delta[0]),
                by_seed=(observed[:, :, offset]-observed[:, :, offset+1]).mean(0).tolist(),
                **interval(delta[samples.boot:]))
        models[direction] = selections
        rows_used = [v for v in scores if v["role"] == "transfer" and v["nms"] == "main"
                     and v["source"] == direction and v["layer"] == "selected"]
        for choice, member, region, tol in (
                ("base", "common", cohort, MAIN), ("native", "native", cohort, MAIN),
                ("strict", "common", "W37" if target == "W" else "D8", 2_500_000),
                ("control37", "common", "W37" if target == "W" else "D8", MAIN)):
            data = [r for r in rows_used if r["head"] == member and r["tol"] == tol and r["cohort"] == region]
            if len(data) != n or {(r["seed"], r["rotation"]) for r in data} != {
                    (seed, j) for seed in SEEDS for j in range(len(tags))}:
                raise ValueError("incomplete seed/rotation table")
            value = float(np.mean([r["counts"]["f1"] for r in data]))
            if choice == "base":
                if not np.isclose(value, out[direction][0], atol=1e-12, rtol=0):
                    raise ValueError("contributions do not reproduce click scores")
                out[direction+"_event_ap"] = float(np.mean([r["sensitivity_ap"] for r in data]))
                out[direction+"_recall"] = float(np.mean([r["known_point_recall"] for r in data]))
            else:
                out[direction+"_"+choice] = value
    return out, detail, models


def plain(values):
    return [finite(x) for x in values]


def report(config, out):
    """Regenerate internal tables without access to audio, GPUs or feature tensors."""
    if config.get("scope") != "internal_full_file_sensitivity":
        raise ValueError("explicit sensitivity opt-in required")
    roster, hashes, ref, groups = role_data(Path(config["roles"]))
    if set(config["clicks"]) != set(roster):
        raise ValueError("missing or extra model")
    samples = Samples(groups)
    base = np.empty((samples.n, len(roster), 5))
    k10 = np.empty((samples.n, len(roster)))
    variants = {k: np.full((len(roster), 5), np.nan) for k in NAMES}
    heads, selections, raw, comments = [], [], [], {}
    species_rows = []
    for i, name in enumerate(roster):
        log("aggregate", model=name)
        s = species(Path(config["species"]), name, ref["S"], samples, hashes)
        for variant, values in (("tapes", s["linked"]), ("clips", s["pcm_f32"]),
                                ("clips_minus_tapes", s["pcm_f32"]-s["linked"])):
            leave_w = [values[j] for j, (domain, _) in enumerate(samples.omit, start=1) if domain == "W"]
            species_rows.append(dict(model=name, grouping=variant, estimate=finite(values[0]),
                                     leave_min=finite(min(leave_w)), leave_max=finite(max(leave_w)),
                                     **interval(values[samples.boot:])))
        field_results = field(Path(config["field"]), name, ref["A"], samples)
        c, detail, picks = clicks(config["clicks"][name], name, ref, samples, hashes)
        heads.extend(dict(model=name, **v) for v in detail.values())
        for selected in picks.values():
            selections.extend(selected)
        base[:, i, :] = np.stack([c["D"], c["W"], field_results["O"], s["linked"], field_results["K"]], -1)
        k10[:, i] = field_results["K10"]
        for key, array in variants.items():
            array[i] = base[0, i]
            if key == "time_ap":
                array[i, 2] = field_results["AP"]
            if key == "clips":
                array[i, 3] = s["pcm_f32"][0]
            if key in ("event_ap", "strict", "control37", "native"):
                array[i, :2] = [c[source+"_"+key] for source in ("D", "W")]
        raw.append(dict(model=name, D_recall=c["D_recall"], W_recall=c["W_recall"],
                        K10=k10[0, i], primary_D=None, primary_W=None, scope=config["scope"]))
    out.mkdir(exist_ok=True, parents=True)
    if not np.isfinite(base[0]).all() or not all(np.isfinite(v).all() for v in variants.values()):
        raise ValueError("undefined observed component")
    ranks = {}
    panel = []
    for key, matrix in variants.items():
        columns = matrix.copy()
        if key == "without_field":
            columns[:, [2, 4]] = np.nan
        component, total, rank = order(columns, key != "without_field")
        ranks[key] = rank
        comments[key] = compare(ranks["base"], rank)
        for i, name in enumerate(roster):
            panel.append(dict(model=name, variant=key, metrics=plain(columns[i]), places=plain(component[i]),
                              score=float(total[i]), rank=float(rank[i])))
    comments["strict_vs_control37"] = compare(ranks["control37"], ranks["strict"])
    point = base[:samples.boot]
    _, _, observed = order(point)
    leave = observed[1:]
    if not np.array_equal(observed[0], ranks["base"]):
        raise ValueError("order mismatch")
    # Keep the K11 sensitivity to missing days separate from the K10 bootstrap.
    resampled = base.copy()
    resampled[:, :, 4] = k10
    _, _, alternative = order(resampled)
    boots = alternative[samples.boot:]
    missing = Counter()
    for j, key in enumerate(("D", "W", "O", "S", "K10")):
        missing[key] = int(np.sum(~np.isfinite(resampled[samples.boot:, :, j]).all(-1)))
    uncertainty = positions(roster, leave, boots)
    for i, row in enumerate(uncertainty):
        row.update(point_K11=finite(observed[0, i]), point_K10=finite(alternative[0, i]))
    pair = base[:, roster.index("oceanbeats")]-base[:, roster.index("beats")]
    contrast = []
    for j, label in enumerate(COMPONENTS):
        # K11 is undefined if a true type vanishes. Keep the original contrast and show K10 separately.
        delta = pair[:, j]
        contrast.append(dict(component=label, difference=finite(delta[0]), **interval(delta[samples.boot:])))
    delta = k10[:, roster.index("oceanbeats")]-k10[:, roster.index("beats")]
    contrast.append(dict(component="K10", difference=finite(delta[0]), **interval(delta[samples.boot:])))
    files = {k: write_rows(out/(k+".jsonl"), data) for k, data in (
        ("panel_A", panel), ("uncertainty", uncertainty), ("paired_heads", heads),
        ("species_sensitivity", species_rows),
        ("ocean_minus_beats", contrast), ("click_choices", selections), ("coverage", raw),
        ("leave_one_out", (dict(archive=k, group=g, places=plain(leave[i]))
                           for i, (k, g) in enumerate(samples.omit))))}
    np.savez(out/"paired.npz", components=base, K10=k10, K10_places=alternative)
    files["paired"] = sha256(out/"paired.npz")
    result = dict(internal_only=True, scope=config["scope"], primary_ranking=None, models=roster,
                  components=COMPONENTS, groups={k: len(v) for k, v in groups.items()},
                  undefined_leaveout=int(np.sum(~np.isfinite(leave).all(-1))),
                  undefined_bootstrap=int(np.sum(~np.isfinite(boots).all(-1))),
                  undefined_components=missing, comparisons=comments, files=files)
    save(out/"internal.json", result)
    log("aggregated", models=len(roster), pairs=comments["base"]["pairs"], products=len(files))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("config", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    report(read(args.config), args.out)
