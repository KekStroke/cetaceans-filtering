"""One allocation for verified adapters, species, catalogue transfer and locked click heads."""

from __future__ import annotations

import argparse
import gc
import os
import time
import traceback
from pathlib import Path

import torch

from mmb import cells, detect, infer
from mmb.catalogue import source_heads
from mmb.clickdata import encode, routes
from mmb.features import Inputs, extract
from mmb.field import apply_field
from mmb.frozen import DEPTHS
from mmb.io import log, reserve, save, sha256

from .encoders import EATS, NAMES, Reference


def probe(net):
    from torchaudio.compliance import kaldi

    values = {}
    for n in (net.axis.minimum, 16000, 40000, 48000):
        x = (
            torch.randn(
                (2, n), device="cuda", generator=torch.Generator(device="cuda").manual_seed(n)
            )
            * 0.007
        )
        x[0, n // 3 :] = 0
        lengths = torch.tensor([n // 3, n], device=x.device)
        y = net(x, torch.zeros_like(lengths), lengths)
        assert torch.isfinite(y).all() and (y[0] - y[1]).abs().mean() > 1e-6
        c = net.axis.centers(n, x.device)
        assert c.min() >= 0 and c.max() < n
        assert y.shape == (2, 4, len(c), 768)
        values[n] = dict(shape=list(y.shape), variation=float((y[1] - y[0]).abs().mean()))
        if net.name in EATS and n == 16000:
            z = net.net.frontend(x)
            for j, a in enumerate(x):
                b = kaldi.fbank(
                    (a - a.mean())[None],
                    sample_frequency=16000,
                    num_mel_bins=128,
                    htk_compat=True,
                    window_type="hanning",
                    frame_shift=10,
                    dither=0.0,
                    use_energy=False,
                )
                torch.testing.assert_close(
                    z[j, : len(b)], (b + 4.268) / (2 * 4.569), atol=1e-4, rtol=1e-4
                )
            values[n]["mel_checked"] = True
    log("adapter_verified", model=net.name, channels=768, grid=values[40000]["shape"][2])
    return dict(files=net.checksums, geometry=values, axis=vars(net.axis))


def catalogue(net, audio, route, strict, local, dest):
    features = local / "clips" / net.name
    features.mkdir(parents=True, exist_ok=False)
    extract(net, audio, "clips", features)
    source_heads(audio.root, features, dest / "source", list(DEPTHS))
    apply_field(net, audio, route, strict, dest / "source", dest / "field")
    return dict(
        source=sha256(dest / "source/trained.json"), field=sha256(dest / "field/predicted.json")
    )


def clicks(net, audio, route, out, models, *, fitted=None):
    from types import SimpleNamespace

    records, labels = routes(route, audio)
    fit = (out if fitted is None else fitted) / "fit" / net.name
    dest = out / "pred" / net.name
    snapshots = models / net.name
    opts = SimpleNamespace(route=route, seeds=list(infer.SEEDS))
    if fitted is None:
        detect.train(net, audio, records, labels, snapshots, fit, opts, infer.TAGS)
    saved, locked = infer.validate_plan(
        fit, snapshots, records, sha256(audio.root / "source.jsonl"), sha256(route / "route.jsonl")
    )
    if net.checksums != saved["files"]:
        raise ValueError("changed frozen model")
    dest.mkdir(exist_ok=False, parents=True)
    reserve(dest, 6 * 2**30)
    bank = encode(net, audio, records)
    cells.extract(bank, audio, net.name, dest / "timing")
    infer.apply(bank, saved, snapshots, locked, dest)
    return dict(
        fit=sha256(fit / "fit_complete.json"),
        predicted=sha256(dest / "infer_complete.json"),
        timing=sha256(dest / "timing/timing.json"),
    )


def run():
    p = argparse.ArgumentParser()
    p.add_argument("local", type=Path)
    p.add_argument("weights", type=Path)
    p.add_argument("--names", nargs="+", choices=NAMES, default=list(NAMES))
    p.add_argument(
        "--stages",
        nargs="+",
        choices=["species", "field", "clicks"],
        default=["species", "field", "clicks"],
    )
    p.add_argument(
        "--reuse-clicks", type=Path, help="Report root with locked heads from a previous fit"
    )
    args = p.parse_args()
    if args.reuse_clicks and args.stages != ["clicks"]:
        p.error("--reuse-clicks applies to inference only")
    plan = vars(args).copy()
    plan.update(
        local=str(args.local), weights=str(args.weights), reuse_clicks=str(args.reuse_clicks)
    )
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    assert torch.cuda.device_count() == 1
    audio = Inputs(os.environ["MMB_AUDIO"])
    base = Path(os.environ["MMB_Y"])
    reports = base / "reports/marine-mammal-bench"
    models = base / "models/marine-mammal-bench/runs" / os.environ["MMB_JOB"]
    out = Path(os.environ["MMB_OUT"])
    if args.reuse_clicks:
        models = models.parent / args.reuse_clicks.name
    route = reports / "v4_route"
    strict = reports / "v4_strict"
    success = {}
    errors = []
    log(
        "reference_start",
        torch=torch.__version__,
        gpu=torch.cuda.get_device_name(0),
        plan=plan,
        free=reserve(out, 12 * 2**30),
        intra=torch.get_num_threads(),
        inter=torch.get_num_interop_threads(),
    )
    for task in args.stages:
        for name in args.names:
            if any(e["name"] == name and e["stage"] == "species" for e in errors):
                continue
            key = task + "/" + name
            log("reference_stage", task=key, free=reserve(out, 8 * 2**30))
            start = time.monotonic()
            net = None
            try:
                net = Reference(args.local, args.weights, name).cuda()
                proof = probe(net)
                if task == "species":
                    dest = out / "species" / name
                    dest.mkdir(parents=True, exist_ok=False)
                    extract(net, audio, task, dest)
                    result = dict(receipt=sha256(dest / "receipt.json"))
                elif task == "field":
                    result = catalogue(net, audio, route, strict, args.local, out / "field" / name)
                else:
                    result = clicks(net, audio, route, out, models, fitted=args.reuse_clicks)
                success[key] = dict(probe=proof, seconds=time.monotonic() - start, **result)
                save(out / "verified.json", success)
                log("reference_done", task=key, seconds=success[key]["seconds"], errors=len(errors))
            except Exception as err:
                traceback.print_exc()
                errors.append(dict(name=name, stage=task, message=str(err)[:512]))
                save(out / "errors.json", errors)
                log("reference_failure", task=key, errors=len(errors))
            finally:
                del net
                gc.collect()
                torch.cuda.empty_cache()
    if errors:
        raise RuntimeError("some adapters failed; see errors.json and reuse all verified stages")
    assert len(success) == len(args.names) * len(args.stages)
    log("reference_checked", results=len(success), errors=0)


if __name__ == "__main__":
    run()
