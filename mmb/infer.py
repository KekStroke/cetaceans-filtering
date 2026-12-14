"""Apply all locked detectors and save raw logits, without loading test labels."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import time

import torch

from . import cells
from .clickdata import Nodes, encode, routes, source_split
from .detect import MODE, gate, make_head, save_logits
from .features import Inputs
from .frozen import Frozen
from .io import log, read, reserve, save, sha256

TAGS = ["D0"] + [f"W{i}" for i in range(10)]
SEEDS = (5, 11, 23)


def validate_plan(folder, snapshots, records, source_digest, route_digest):
    fit = read(folder/"fit_complete.json")
    if (set(fit["trained"]) != set(TAGS) or fit["sources"] != source_digest or fit["scope"] != MODE
            or fit["route"] != route_digest or fit["model"] != folder.name):
        raise ValueError("incomplete or incompatible detector")
    locked = {}
    for tag in TAGS:
        stats = fit["trained"][tag]
        if stats["seeds"] != list(SEEDS):
            raise ValueError("missing training seed")
        root = folder/tag
        roles = read(root/"roles.json")
        split = source_split(records, tag[0], int(tag[1:]))
        if roles["split"] != {k: split[k] for k in ("train", "dev", "calibration")}:
            raise ValueError("training cohorts differ")
        items = []
        for seed in SEEDS:
            name = str(seed)
            path = root/name/"selected.json"
            signed = read(path.with_name("signed.json"))
            if (sha256(root/"roles.json") != signed["split"] or sha256(path) != signed["selection"]
                    or signed["selection"] != stats["selection_hashes"][name]):
                raise ValueError("training receipt changed")
            pick = read(path)
            history = read(path.with_name("search.json"))
            best = min(range(4), key=lambda k: (history[f"common{k}"]["best"]["dev"], -k))
            if (best != pick["selected"] or pick["fixed"] != 1 or pick["status"] != MODE or
                    pick["history_sha"] != sha256(path.with_name("search.json"))):
                raise ValueError("source search differs")
            if set(pick["heads"]) != {n+str(k) for k in {1, best} for n in ("native", "common")}:
                raise ValueError("missing secondary head")
            for head, lock in pick["heads"].items():
                model = snapshots/tag/name/head
                if (read(model/"lock.json") != lock or sha256(model/"head.pt") != lock["weights"]
                        or lock["seed"] != seed or lock["scope"] != MODE or lock["radius"] != roles["radius"]
                        or not {str(roles["radius"]), "0"}.issubset(lock["tuning"])):
                    raise ValueError("model or threshold mismatch")
            items.append(pick)
        if gate(items) != stats["gate"]:
            raise ValueError("development gate changed")
        locked[tag] = (split, items)
    return fit, locked


def apply(bank, saved, snapshots, locked, path):
    if list(bank.axis) != saved["axis"]:
        raise ValueError("incompatible time axis")
    nodes = [Nodes(bank, {}, native) for native in (False, True)]
    summary = dict(axis=bank.axis, scope=MODE, trained=saved["trained"], model=saved["model"], outputs={})
    last = time.monotonic()
    for tag in TAGS:
        split, picks = locked[tag]
        total = split["test"] + split["transfer"] + split["night"]
        if (len(set(total)) != len(total) or set(total) & set(split["train"] + split["dev"] +
                split["calibration"]) or len(split["night"]) != 43):
            raise ValueError("test leakage in detector inputs")
        output = dict(roles={k: split[k] for k in ("test", "transfer", "night")}, raw={})
        for seed, pick in zip(SEEDS, picks):
            folder = path/"raw"/tag/str(seed)
            folder.mkdir(parents=True, exist_ok=True)
            result = {}
            for name, lock in pick["heads"].items():
                data = nodes[int(lock["native"])]
                model = make_head(data, seed)
                source = snapshots/tag/str(seed)/name/"head.pt"
                if sha256(source) != lock["weights"]:
                    raise ValueError("weights changed")
                model.load_state_dict(torch.load(source, weights_only=True, map_location="cpu"), strict=True)
                z = data.predict(model, lock["depth"], total, batch_size=128)
                result[name] = save_logits(folder/(name+".npz"), z)
                if time.monotonic()-last > 55:
                    log("inference", model=saved["model"], tag=tag, head=name, seed=seed)
                    last = time.monotonic()
                del model, z
            output["raw"][str(seed)] = result
        summary["outputs"][tag] = output
        save(path/"infer.json", summary)
        log("inferred", model=saved["model"], tag=tag, free=reserve(path))
    save(path/"infer_complete.json", summary)


def main():
    p = argparse.ArgumentParser()
    for arg in ("local", "route", "training", "snapshots", "out"):
        p.add_argument(arg, type=Path)
    p.add_argument("--models", nargs="+", required=True)
    p.add_argument("--full-file-sensitivity", required=True, action="store_true")
    args = p.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    audio = Inputs(os.environ["MMB_AUDIO"])
    records, _ = routes(args.route, audio)
    digests = sha256(audio.root/"source.jsonl"), sha256(args.route/"route.jsonl")
    plan = {n: validate_plan(args.training/n, args.snapshots/n, records, *digests) for n in args.models}
    log("source_accepted", models=args.models, checks={n: {k: v["gate"] for k, v in p[0]["trained"].items()}
                                                    for n, p in plan.items()})
    receipt = args.out/"inference.json"
    totals = read(receipt) if receipt.exists() else {}
    if set(totals).intersection(plan):
        raise ValueError("model already predicted")
    for name in args.models:
        net = Frozen(args.local, name).cuda()
        saved, locked = plan[name]
        if net.checksums != saved["files"]:
            raise ValueError("backbone changed")
        out = args.out/name
        out.mkdir(exist_ok=False, parents=True)
        reserve(out, 6*2**30)
        bank = encode(net, audio, records)
        cells.extract(bank, audio, name, out/"timing")
        apply(bank, saved, args.snapshots/name, locked, out)
        totals[name] = dict(fit=sha256(args.training/name/"fit_complete.json"),
                            predicted=sha256(out/"infer_complete.json"),
                            timing=sha256(out/"timing/timing.json"))
        save(args.out/"inference.json", totals)
        del bank, net
        torch.cuda.empty_cache()
    log("inference_complete", models=args.models, peak=torch.cuda.max_memory_allocated())


if __name__ == "__main__":
    main()
