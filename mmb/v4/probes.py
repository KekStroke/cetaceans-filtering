"""The same v3 HICEAS and Watkins probes at both checkpoints of each v4 arm."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import numpy as np
import sklearn
from threadpoolctl import threadpool_limits

from mmb import band_species as species
from mmb import hiceas
from mmb.io import log, read, save, sha256

HZ = 16000


def check(folder, update, backbone):
    receipt = read(folder / "features.json")
    digest = receipt["student_sha256"]
    if backbone == "animal2vec":
        state = read(folder.parent / f"checked-{update}.json")["state"]
        if state["checkpoint"] != digest:
            raise ValueError("wrong animal2vec checkpoint")
        return [4, 8, 12, 16], 1024
    if folder.parent.name == "original":
        if read(folder.parent.parent / "recipe.json")["teacher"]["model.pt"] != digest:
            raise ValueError("wrong teacher")
    else:
        ready = read(folder.parent / f"ready-{update}.json")
        if ready["sha256"] != digest or ready["step"] != update:
            raise ValueError("wrong student")
    if (receipt["encoder"], receipt["embedding_width"], receipt["mode"]) != (
        "BEATs",
        768,
        "direct_16k",
    ):
        raise ValueError("invalid encoder contract")
    return [3, 6, 9, 12], 768


def structure(x, depths):
    """Descriptive diagnostics. Only probe-training IDs contribute during development."""
    prev = None
    report = {}
    for depth, layer in zip(depths, x.transpose(1, 0, 2)):
        scale = np.sqrt(np.square(layer).sum(1, keepdims=True))
        z = layer - layer.mean(0)
        spectrum = np.linalg.eigvalsh(z.T @ z / len(z)).clip(min=0)
        if not np.isfinite(spectrum).all() or spectrum.sum() <= 0:
            raise ValueError("constant features")
        weights = spectrum[spectrum > 0] / spectrum.sum()
        gram = z @ z.T
        gram /= np.linalg.norm(gram)
        unit = layer / np.maximum(1e-12, scale)
        item = dict(
            variance=float(spectrum.sum()),
            effective_rank=float(np.exp(-(weights * np.log(weights)).sum())),
            top_one=float(weights[-1]),
            top_ten=float(weights[-10:].sum()),
            mean_norm=float(scale.mean()),
            cosine=float(
                (np.square(unit.sum(0)).sum() - np.square(unit).sum()) / (len(z) * (len(z) - 1))
            ),
            adjacent_cka=float((prev * gram).sum()) if prev is not None else None,
        )
        report[str(depth)] = item
        prev = gram
    return report


def evaluate(roles, inputs, root, dest, task, step, workers):
    folder = root / f"U{step}"
    out = dest / f"U{step}"
    early = step == 10000
    depths, width = check(folder, step, task)
    plan, y, tapes = species.cohort(roles, inputs, HZ)
    if early:
        plan, mask = species.dev_only(plan)
        y = y[mask]
    x, student = species.features(
        folder, inputs, HZ, HZ, plan["ids"], early, depths=depths, width=width
    )
    hd = hiceas.windows(roles, early)
    log("probe_start", arm=root.name, step=step, files=len(x), boing=len(hd), width=width)
    hiceas.evaluate(folder, hd, out / "boing", HZ, early, width=width)
    h = read(out / "boing/score.json")
    if early:
        fit = np.array(plan["inner"][0]["fold"]) > 0
        species.interim(plan, y, x[:, -1], out / "dev.json", student)
        s = read(out / "dev.json")
        if (s["n_train"], s["n_dev"]) != (721, 288):
            raise ValueError("wrong development partition")
    else:
        fit = np.ones(len(x), bool)
        species.run_condition(plan, y, tapes, x, out / "species", student, workers, depths=depths)
        s = read(out / "species/evaluation.json")
    detail = structure(x[fit], depths)
    save(out / "structure.json", dict(observations=int(fit.sum()), layers=detail))
    info = dict(
        name=root.name,
        step=step,
        dev=early,
        student=student,
        features=sha256(folder / "features.json"),
        species={k: s[k] for k in ("accuracy", "macro_f1")},
        boing_ap=h["ap"],
        boing_n=h["windows"],
        cohort=sha256(inputs / "species_16000.json"),
        roles=sha256(roles / "roles.json"),
        structure=sha256(out / "structure.json"),
        species_receipt=sha256(out / ("dev.json" if early else "species/evaluation.json")),
        hiceas_receipt=sha256(out / "boing/score.json"),
    )
    save(out / "verified.json", info)
    log("probes_complete", arm=root.name, step=step, accuracy=s["accuracy"], ap=h["ap"], errors=0)
    return info


def main():
    p = argparse.ArgumentParser()
    p.add_argument("backbone", choices=["beats", "animal2vec"])
    p.add_argument("inputs", type=Path, nargs="+")
    p.add_argument("--steps", type=int, nargs="+", default=[10000, 20000], choices=[10000, 20000])
    args = p.parse_args()
    root = Path(os.environ["MMB_Y"]) / "reports/marine-mammal-bench"
    dest = Path(os.environ["MMB_OUT"])
    workers = min(5, int(os.environ["MMB_CPU"]))
    if sklearn.__version__ != "1.2.2" or len({p.name for p in args.inputs}) != len(args.inputs):
        raise ValueError("environment or ambiguous receipt")
    result = []
    with threadpool_limits(limits=1):
        for step in args.steps:
            for folder in args.inputs:
                if not folder.is_absolute():
                    raise ValueError("absolute feature path required")
                info = evaluate(
                    root / "v3_roles",
                    root / "v3_controls",
                    folder,
                    dest / folder.name,
                    args.backbone,
                    step,
                    workers,
                )
                result.append(info)
                save(dest / "summary.json", result)


if __name__ == "__main__":
    main()
