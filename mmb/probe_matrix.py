"""Development-only coverage and resource probe for high-rate downstream features."""
from __future__ import annotations

import argparse
from pathlib import Path
import shutil
import time

import numpy as np
import torch

from .band_click import Mel, Representations, SEEDS, cuda, inputs, produce
from .head import ClickHead
from .io import log, save
from .logmel import transform
from .student import Student


def check(args):
    cuda()
    reader, records, labels = inputs(args)
    # Read only a development waveform. No held-out labels or input signals.
    record = next(r for r in records if r.get("role") == "dev" and r["id"] in labels)
    x, lengths = next(produce(reader,[record],16000,8))
    if len(x) != 8 or set(lengths) != {80000}:
        raise ValueError("short probe")
    x = x.copy()
    x[1,40171:] = 0
    lengths[1] = 40171
    mel = Mel("cuda:0")
    manual = transform(x)
    gpu = mel(x,lengths)[:,0].cpu().numpy()
    err = np.abs(manual-gpu)
    if not np.allclose(gpu,manual,atol=2e-3,rtol=2e-4):
        raise ValueError(("mel parity",float(err.max())))
    stats = dict(mel=float(err.max()), dimensions=manual.shape, free=shutil.disk_usage(args.work).free)
    log("probe_mel",**stats)
    student = Student(args.checkpoint,40,digest=args.digest)
    rep = Representations(student)
    t0=time.monotonic()
    mixed = rep(x,lengths)
    first = rep(x[:1],lengths[:1])
    last = rep(x[1:2],lengths[1:2])
    packed = torch.cat([first[:,:],last[:,:]])
    scale = (mixed[:2]-packed).float().norm()/packed.float().norm()
    if not (scale < 2e-4 and mixed.shape == (8,4,1999,1024)):
        raise ValueError(("variable padding",float(scale),mixed.shape))
    stats.update(relative=float(scale),elapsed=time.monotonic()-t0, memory=torch.cuda.max_memory_allocated())
    log("probe_features",**stats)
    timings = {}
    for batch in (2,4,8):
        dt = []
        torch.cuda.reset_peak_memory_stats()
        for i in range(6):
            torch.cuda.synchronize()
            t0 = time.monotonic()
            z = rep(x[:batch],[80000]*batch)
            torch.cuda.synchronize()
            dt.append(time.monotonic()-t0)
            del z
        timings[str(batch)] = dict(seconds_per_block=float(np.median(dt[1:]))/batch,
                                   peak=torch.cuda.max_memory_allocated())
        log("capacity",batch=batch,**timings[str(batch)])
    torch.manual_seed(SEEDS[0])
    head = ClickHead(1024).cuda()
    opt = torch.optim.AdamW(head.parameters(),lr=.001,weight_decay=.01)
    dt = []
    bank = mixed[:,0].repeat(2,1,1).clone()
    idx = torch.arange(1999,device="cuda")
    pos = torch.zeros((1999,16),device="cuda")
    for i in range(6):
        torch.cuda.synchronize()
        t0 = time.monotonic()
        opt.zero_grad(set_to_none=True)
        score = head(bank,idx,pos)
        loss = score.square().mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(head.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        torch.cuda.synchronize()
        dt.append(time.monotonic()-t0)
    stats.update(block=timings, step=float(np.median(dt[1:])), memory_with_head=torch.cuda.max_memory_allocated())
    save(args.out/"checked.json",stats)
    log("verified",**stats)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("inputs","audio","route","out","work","checkpoint"):
        parser.add_argument(name,type=Path)
    parser.add_argument("digest")
    check(parser.parse_args())
