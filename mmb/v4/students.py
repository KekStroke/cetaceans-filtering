"""Frozen transfer of the final masked-regression checkpoints.

Use one process per stage group and keep the completed receipts if a later stage
fails. Test inference retains just the dev-selected depth on each time grid.
"""

from __future__ import annotations

import argparse
import gc
import os
import time
import traceback
from pathlib import Path
from types import SimpleNamespace

import torch
from torch import nn

from mmb import detect, infer
from mmb.clickdata import encode, routes
from mmb.features import Inputs, extract
from mmb.frozen import Frozen
from mmb.io import log, read, reserve, save, sha256

from .reference import catalogue
from .whistle_encode import emit, validate


class Student(nn.Module):
    """Keep the original frozen pooling code and change just its parameter state."""

    def __init__(self, root, state, reports, name, condition):
        super().__init__()
        self.name = name
        ckpt = state / condition / "U20000.pt"
        signature = read(ckpt.with_suffix(".json"))
        check = reports / condition
        ready, done = read(check / "ready-20000.json"), read(check / "done.json")
        digest = sha256(ckpt)
        if (
            ready["step"] != 20000
            or signature["step"] != 20000
            or signature["next_lr"] is not None
            or digest != ready["sha256"]
            or digest != signature["sha256"]
            or digest != done["checkpoint"]
            or done["config"] != signature["contract"]
            or signature["contract"]["name"] != condition
            or signature["contract"]["total"] != 20000
        ):
            raise ValueError("unverified final checkpoint")
        model = Frozen(root, "beats")
        if signature["contract"]["teacher"] != model.checksums:
            raise ValueError("incompatible teacher/frontend")
        saved = torch.load(ckpt, weights_only=True, map_location="cpu")
        if (
            saved["step"] != 20000
            or saved["contract"] != signature["contract"]
            or saved["next_lr"] is not None
        ):
            raise ValueError("resume state differs from receipt")
        params = dict(saved["model"])
        params.pop("mask")
        if not all(k.startswith("net.") for k in params):
            raise ValueError("unexpected projection or objective")
        model.net.load_state_dict({k[4:]: v for k, v in params.items()}, strict=True)
        self.model = model
        self.axis = model.axis
        self.checksums = dict(
            teacher=model.checksums, checkpoint=digest, ready=sha256(check / "ready-20000.json")
        )
        self.eval().requires_grad_(False)

    @torch.no_grad()
    def forward(self, x, first=None, stop=None):
        return self.model(x, first, stop)


def selected(plan):
    """Take a view of the signed selection without modifying a single lock."""
    result = {}
    for tag, (split, records) in plan.items():
        picks = []
        for old in records:
            depth = old["selected"]
            names = ("common" + str(depth), "native" + str(depth))
            locks = {k: old["heads"][k] for k in names}
            if not all(v["depth"] == depth for v in locks.values()):
                raise ValueError("inconsistent development selection")
            picks.append(dict(old, heads=locks))
        result[tag] = (split, picks)
    return result


def click_probe(net, audio, route, out, models, previous=None):
    records, labels = routes(route, audio)
    fit = (previous or out) / "fit" / net.name
    snap = models / net.name
    target = out / "pred" / net.name
    if previous is None:
        opts = SimpleNamespace(route=route, seeds=list(infer.SEEDS))
        detect.train(net, audio, records, labels, snap, fit, opts, infer.TAGS)
    saved, locked = infer.validate_plan(
        fit, snap, records, sha256(audio.root / "source.jsonl"), sha256(route / "route.jsonl")
    )
    if saved["files"] != net.checksums:
        raise ValueError("backbone changed between selection and transfer")
    target.mkdir(parents=True, exist_ok=False)
    reserve(target, 3 * 2**30)
    bank = encode(net, audio, records)
    infer.apply(bank, saved, snap, selected(locked), target)
    return dict(
        fit=sha256(fit / "fit_complete.json"),
        predicted=sha256(target / "infer_complete.json"),
        coverage="selected_both_grids",
        timing=None,
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("pretraining", type=Path, help="report directory with sealed checkpoints")
    p.add_argument("view", type=Path)
    p.add_argument("view_sha")
    p.add_argument(
        "conditions",
        nargs="+",
        choices=(
            "A17",
            "B17",
            "RMS17",
            "A29",
            "B29",
            "RMS29",
            "small",
            "full",
            "uniform300",
            "ranked300",
        ),
    )
    stages = ("species", "whistle", "field", "clicks")
    p.add_argument("--stages", nargs="+", choices=stages, default=stages)
    p.add_argument("--reuse-clicks", type=Path)
    opt = p.parse_args()
    if opt.reuse_clicks and opt.stages != ["clicks"]:
        p.error("resume only a frozen click detector")
    if torch.cuda.device_count() != 1:
        raise ValueError("single GPU expected")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.manual_seed(2027)
    base = Path(os.environ["MMB_Y"])
    runs = base / "models/marine-mammal-bench/runs"
    out = Path(os.environ["MMB_OUT"])
    local = runs / (opt.reuse_clicks or out).name
    audio = Inputs(os.environ["MMB_AUDIO"])
    route = base / "reports/marine-mammal-bench/v4_route"
    strict = route.with_name("v4_strict")
    if "whistle" in opt.stages:
        validate(opt.view, opt.view_sha)
    log(
        "transfer_plan",
        conditions=opt.conditions,
        stages=opt.stages,
        gpu=torch.cuda.get_device_name(0),
        free=reserve(out, 5 * 2**30),
        intra=torch.get_num_threads(),
        inter=torch.get_num_interop_threads(),
    )
    success, errors = {}, []
    for arm in opt.conditions:
        name = (
            "p_"
            if arm in ("uniform300", "ranked300")
            else "d_"
            if arm in ("small", "full")
            else "c_"
        ) + arm.lower()
        net = Student(opt.root, runs / opt.pretraining.name, opt.pretraining, name, arm).cuda()
        for task in opt.stages:
            tag = task + "/" + name
            start = time.monotonic()
            try:
                log("transfer_start", key=tag, free=reserve(out, 4 * 2**30))
                if task == "species":
                    target = out / "species" / name
                    target.mkdir(exist_ok=False, parents=True)
                    extract(net, audio, "species", target)
                    result = dict(receipt=sha256(target / "receipt.json"))
                elif task == "whistle":
                    result = dict(receipt=emit(net, opt.view, out / "whistle" / name))
                elif task == "field":
                    result = catalogue(net, audio, route, strict, opt.root, out / "field" / name)
                else:
                    result = click_probe(net, audio, route, out, local, opt.reuse_clicks)
                success[tag] = dict(
                    result,
                    clock="beats",
                    name=arm,
                    model=net.checksums,
                    seconds=time.monotonic() - start,
                )
                save(out / "verified.json", success)
                log("student_checked", key=tag, free=reserve(out), seconds=success[tag]["seconds"])
            except Exception as err:
                traceback.print_exc()
                errors.append(dict(task=tag, error=str(err)[:420]))
                save(out / "errors.json", errors)
                if isinstance(err, OSError):
                    raise
            gc.collect()
            torch.cuda.empty_cache()
        del net
        gc.collect()
        torch.cuda.empty_cache()
    if errors or len(success) != len(opt.stages) * len(opt.conditions):
        raise RuntimeError("retry only unverified stages")
    log("student_complete", stages=len(success), errors=0)


if __name__ == "__main__":
    main()
