"""32 kHz controlled click front ends and the fixed log-mel detector."""
from __future__ import annotations

import argparse
from pathlib import Path
import time

import numpy as np
import torch

from .clickdata import Bank, Nodes, routes, source_split
from .controlled import Reader
from .detect import MODE, bounds, candidate, criterion, gate, lock, make_head, save_logits
from .events import H, radius
from .features import Inputs
from .grids import blocks
from .io import log, read, reserve, save, sha256

TAGS = ("D0", *(f"W{k}" for k in range(10)))
SEEDS = (5, 11, 23)
SIZE = 80000
MEL_AXIS = (3_984_375, H, 1994)
STUDENT_AXIS = (1_296_875, H, 1999)


def filters():
    """HTK triangle centres including the two boundary frequencies, no area scaling."""
    freq = np.arange(129, dtype=float)*125.
    edges = 700.*(10.**np.linspace(0., np.log10(1+16000/700.), 66)-1.)
    edges[-1] = 16000.
    rising = (freq[:,None]-edges[None,:-2])/np.diff(edges)[None,:-1]
    falling = (edges[None,2:]-freq[:,None])/np.diff(edges)[None,1:]
    return np.maximum(np.minimum(rising, falling), 0.).astype(np.float32)


class Mel:
    axis = MEL_AXIS
    width = 64
    depths = 1

    def __init__(self, device):
        self.device = torch.device(device)
        self.window = torch.hann_window(256, periodic=True, device=device)
        self.filter = torch.tensor(filters(),device=device)

    @torch.no_grad()
    def __call__(self, x, lengths):
        a = torch.as_tensor(x, dtype=torch.float32, device=self.device)
        z = torch.stft(a, n_fft=256, hop_length=40, window=self.window, center=False,
                       normalized=False, onesided=True, return_complex=True)
        power = z.abs().square().transpose(1,2)
        y = (power@self.filter).clamp_min_(1e-10).log_()
        if y.shape[1:] != (self.axis[2],64):
            raise ValueError("wrong STFT grid")
        return y[:,None]


class Representations:
    axis = STUDENT_AXIS
    width = 1024
    depths = 4

    def __init__(self, student):
        self.student = student
        self.device = student.device
        if student.clock["center2"] != 83 or student.clock["stride"] != 40 or student.fast:
            raise ValueError("unexpected student or padding support")

    @torch.no_grad()
    def __call__(self, x, lengths):
        y, valid, fallback = self.student.features(x, lengths)
        if fallback.any() or valid[:,self.axis[2]:].any():
            raise ValueError("student centre bound")
        return y[:,:self.axis[2]].transpose(1,2).contiguous()


def describe(records):
    spans, geometry = {}, []
    for r in records:
        first = len(geometry)
        geometry.extend((b.duration,b.left,b.right) for b in blocks(r["duration_ns"]))
        spans[r["id"]] = first, len(geometry)
    if len(spans) != len(records):
        raise ValueError("duplicate waveform")
    return spans, geometry


def produce(reader, records, rate, batch_size):
    """Filter continuous parents before any block slicing. Pad once on the right."""
    data = np.empty((batch_size, SIZE), dtype=np.float32)
    lengths = []
    for r in records:
        x = reader.signal(r["id"], rate)
        if abs(len(x)-r["duration_ns"]*32000/1e9) > 2:
            raise ValueError("different waveform clock")
        for b in blocks(r["duration_ns"]):
            start = b.start//31250
            if start*31250 != b.start:
                raise ValueError("block off grid")
            count = min(SIZE, len(x)-start, (b.duration+31249)//31250)
            if count < 800:
                raise ValueError("shorter than supported front end")
            i = len(lengths)
            data[i,:count] = x[start:start+count]
            data[i,count:] = 0
            lengths.append(count)
            if len(lengths) == batch_size:
                yield data, lengths
                lengths = []
    if lengths:
        yield data[:len(lengths)], lengths


def bank(net, reader, records, rate, batch_size=48):
    spans, geometry = describe(records)
    shape = (len(geometry), net.depths, net.axis[2], net.width)
    required = int(np.prod(shape))*4
    if required + 9*2**30 >= torch.cuda.mem_get_info(torch.cuda.current_device())[0]:
        raise MemoryError("use the bounded depth cache for full-rate students")
    x = torch.empty(shape, dtype=torch.float32, device=net.device)
    n, last = 0, time.monotonic()
    for data, length in produce(reader, records, rate, batch_size):
        values = net(data, length)
        if not values.isfinite().all():
            raise ValueError("non-finite block")
        x[n:n+len(data)].copy_(values)
        n += len(data)
        if time.monotonic()-last > 55:
            log("encoded", n=n, total=len(geometry), hz=rate)
            last = time.monotonic()
    if n != len(geometry):
        raise ValueError("wrong segment count")
    log("bank", blocks=n, hz=rate, bytes=required)
    return Bank(x,records,spans,geometry,net.axis)


def inputs(a):
    records, labels = routes(a.route, Inputs(a.audio))
    reader = Reader(a.inputs)
    if any(set(reader.items[r["id"]]["digital_rates"]) != {8000,16000,32000} for r in records):
        raise ValueError("mismatched physical cohort")
    return reader, records, labels


def cuda():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    log("device", name=torch.cuda.get_device_name(), torch=torch.__version__)


def pilot(data, split):
    """Time a bounded train-only step and verify that padded nodes are excluded."""
    ids = data.indices(split["train"])[:16]
    head = make_head(data, SEEDS[0])
    weight = torch.tensor(data.weight(split["train"]),device=data.bank.x.device)
    elapsed = []
    for _ in range(5):
        torch.cuda.synchronize()
        start = time.monotonic()
        head.zero_grad(set_to_none=True)
        loss, count = criterion(data,head,ids,0,weight)
        (loss/count).backward()
        torch.cuda.synchronize()
        elapsed.append(time.monotonic()-start)
        if not torch.isfinite(loss) or not all(torch.isfinite(p.grad).all() for p in head.parameters()):
            raise ValueError("invalid training signal")
    log("train_only_probe", loss=float(loss/count), seconds=elapsed, nodes=int(count),
        memory=torch.cuda.max_memory_allocated())


def predict(nodes, model_dir, locked, split, seed, name, depth, path):
    h = make_head(nodes, seed)
    pt = model_dir/name/"head.pt"
    if sha256(pt) != locked["weights"]:
        raise ValueError("changed weights")
    h.load_state_dict(torch.load(pt, weights_only=True, map_location="cpu"),strict=True)
    targets = [k for role in ("test","transfer","night") for k in split[role]]
    seen = set(k for role in ("train","dev","calibration") for k in split[role])
    if len(set(targets)) != len(targets) or set(targets) & seen:
        raise ValueError("target leakage")
    raw = nodes.predict(h,depth,targets,batch_size=48)
    path.parent.mkdir(parents=True,exist_ok=True)
    return save_logits(path,raw)



def create_fit(data, records, labels, a):
    root = a.out/"fit"
    root.mkdir(exist_ok=True, parents=True)
    reserve(root, 3*2**30)
    model_name = "logmel_"+str(a.rate)
    contract = dict(model=model_name, axis=list(data.bank.axis), scope=MODE,
                    sources=sha256(a.audio/"source.jsonl"), route=sha256(a.route/"route.jsonl"),
                    pack=sha256(a.inputs/"pack.json"), training_records=len(data.bank.records),
                    code={f.name:sha256(f) for f in sorted(Path(__file__).parent.glob("*.py"))})
    if (root/"contract.json").exists() and read(root/"contract.json") != contract:
        raise ValueError("refuse to mix experiments")
    save(root/"contract.json", contract)
    result = dict(**contract, trained={})
    for tag in TAGS:
        split = source_split(records, tag[0], int(tag[1:]))
        r = radius(labels[k] for k in split["dev"])
        upper = bounds(data, split, labels, r)
        begin = time.monotonic()
        roles = {key:split[key] for key in ("train","dev","calibration")}
        save(root/tag/"roles.json", dict(split=roles, radius=r, ceilings=[upper], status=MODE))
        picks, selections = [], {}
        for seed in SEEDS:
            p, m = root/tag/str(seed), a.models/tag/str(seed)
            p.mkdir(exist_ok=True, parents=True)
            stamp = dict(split=sha256(root/tag/"roles.json"), code=sha256(root/"contract.json"))
            if (p/"signed.json").exists():
                if read(p/"signed.json") != dict(stamp,selection=sha256(p/"selected.json")):
                    raise ValueError("invalid intermediate state")
                chosen = read(p/"selected.json")
                lk = chosen["heads"]["common0"]
                if (sha256(m/"common0/head.pt") != lk["weights"]
                        or sha256(p/"search.json") != chosen["history_sha"]
                        or any(sha256(p/"common0"/(k+".npz")) != lk[k+"_sha"] for k in ("calibration","dev"))):
                    raise ValueError("changed saved calibration")
            else:
                fit, state = candidate(data,split,seed,0,model_name+"/"+tag)
                lk = lock(data,split,labels,m,p,state,fit,r,upper)
                save(p/"search.json",dict(common0=fit))
                chosen = dict(seed=seed, selected=0, fixed=None, heads=dict(common0=lk),
                              history_sha=sha256(p/"search.json"), status=MODE)
                save(p/"selected.json",chosen)
                save(p/"signed.json",dict(stamp,selection=sha256(p/"selected.json")))
            picks.append(chosen)
            selections[str(seed)] = sha256(p/"selected.json")
        result["trained"][tag] = dict(gate=gate(picks), seeds=list(SEEDS), seconds=time.monotonic()-begin,
                                      selection_hashes=selections)
        log("fit_rotation", tag=tag, seconds=time.monotonic()-begin, gate=gate(picks))
        save(root/"fit.json", result)
    save(root/"fit_complete.json", result)


def run(a):
    cuda()
    reader, records, labels = inputs(a)
    net = Mel("cuda")
    src = bank(net, reader, [r for r in records if r["id"] in labels], a.rate)
    data = Nodes(src,labels,False)
    pilot(data, source_split(records,"D",0))
    create_fit(data, records, labels, a)
    del data, src
    torch.cuda.empty_cache()
    fit = read(a.out/"fit/fit_complete.json")
    dest = a.out/"pred"
    proof = dict(fit, outputs={})
    ids = {k for tag in TAGS for role in ("test","transfer","night")
           for k in source_split(records,tag[0],int(tag[1:]))[role]}
    data = Nodes(bank(net,reader,[r for r in records if r["id"] in ids],a.rate),{},False)
    for tag in TAGS:
        split = source_split(records,tag[0],int(tag[1:]))
        receipt = dict(roles={k:split[k] for k in ("test","transfer","night")},raw={})
        for seed in SEEDS:
            p = a.out/"fit"/tag/str(seed)/"selected.json"
            if sha256(p) != fit["trained"][tag]["selection_hashes"][str(seed)]:
                raise ValueError("selection changed")
            lk = read(p)["heads"]["common0"]
            path = dest/"raw"/tag/str(seed)/"common0.npz"
            digest = predict(data,a.models/tag/str(seed),lk,split,seed,"common0",0,path)
            receipt["raw"][str(seed)] = dict(common0=digest)
            log("predict", tag=tag, seed=seed, sha=digest)
        proof["outputs"][tag] = receipt
        save(dest/"inference.json",proof)
    save(dest/"infer_complete.json",proof)
    log("band_click_complete", rate=a.rate, sha=sha256(dest/"infer_complete.json"),
        peak_bytes=torch.cuda.max_memory_allocated())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("inputs","audio","route","out","models"):
        parser.add_argument(name, type=Path)
    parser.add_argument("rate", type=int, choices=(8000,16000,32000))
    parser.add_argument("--full-file-sensitivity", action="store_true", required=True)
    run(parser.parse_args())
