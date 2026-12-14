"""Training and locked transfer for one student and one downstream passband.

The four-depth cache uses ephemeral storage, bounded by the number
of *source* blocks. Targets are streamed one group of recordings at a time.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path
import tempfile
import time

import numpy as np
import torch

from .band_click import Representations, SEEDS, STUDENT_AXIS, TAGS, bank, cuda, describe, inputs, produce
from .clickdata import Bank, Nodes, source_split
from .depth_cache import DepthCache
from .detect import MODE, bounds, candidate, candidates, gate, lock, make_head, save_logits
from .events import calibrate, radius
from .io import log, read, reserve, save, sha256
from .student import DEPTHS, Student


def name(depth):
    return "common"+str(depth)


def split(rows, tag):
    return source_split(rows,tag[0],int(tag[1:]))


def thinned(b, factor, phase):
    if factor not in (2,4) or not 0 <= phase < factor:
        raise ValueError("unexpected vector stride")
    first, stride, n = b.axis
    if (first,stride,n) != STUDENT_AXIS:
        raise ValueError("expected full student grid")
    z = b.x[:,:,phase::factor]
    return Bank(z,b.records,b.spans,b.geometry,(first+stride*phase,stride*factor,z.shape[2]))


class SingleDepth(Nodes):
    def __init__(self, selected, tensor, records, labels, spans, geometry):
        self.selected = selected
        super().__init__(Bank(tensor,records,spans,geometry,STUDENT_AXIS),labels,False)

    def forward(self,model,batch,depth):
        if depth != self.selected:
            raise ValueError("wrong cached depth")
        return super().forward(model,batch,0)


def source_cache(folder, net, reader, records, hz, size, compact=False):
    spans, geometry = describe(records)
    n = len(geometry)
    shape = (4, n, STUDENT_AXIS[-1], 1024)
    needed = int(np.prod(shape))*4
    if needed//4+10*2**30 >= torch.cuda.mem_get_info()[0]:
        raise MemoryError("student training must fit one depth on the accelerator")
    file = folder/"depths.f32"
    if compact:
        x = DepthCache(folder, shape, net.device)
        needed = x.disk_bytes
    else:
        reserve(folder,needed)
        x = np.memmap(file, mode="w+",dtype="<f4",shape=shape)
    log("cache", blocks=n, hz=hz, bytes=needed, scratch=reserve(folder), batch=size)
    start = last = time.monotonic()
    i = 0
    for data,lengths in produce(reader,records,hz,size):
        values = net(data,lengths)
        if not values.isfinite().all():
            raise ValueError("invalid student features")
        if compact:
            x.append(values)
        else:
            x[:,i:i+len(lengths)] = values.transpose(0,1).contiguous().cpu().numpy()
        i += len(lengths)
        if time.monotonic()-last > 55:
            last = time.monotonic()
            log("encoded_source",blocks=i,total=n,hz=hz,seconds=last-start,free=reserve(folder))
    if compact:
        x.finish()
    else:
        x.flush()
    if i != n or (not compact and file.stat().st_size != needed):
        raise ValueError("incomplete source cache")
    log("cached",blocks=i,hz=hz,seconds=time.monotonic()-start)
    return x,spans,geometry


def load_depth(cache, depth, records, labels, device):
    array, spans, geometry = cache
    start = time.monotonic()
    if isinstance(array, DepthCache):
        x = array.select(depth)
    else:
        x = torch.empty((len(geometry),1,*array.shape[2:]),dtype=torch.float32,device=device)
        for k in range(0,len(geometry),48):
            t = torch.from_numpy(array[depth,k:k+48])
            x[k:k+len(t),0].copy_(t)
    log("depth_loaded",depth=depth,seconds=time.monotonic()-start,memory=torch.cuda.memory_allocated())
    return SingleDepth(depth,x,records,labels,spans,geometry)


def search(data, tag, roles, seed, root, models, contract):
    d = data.selected
    par = root/tag/str(seed)/"search"
    proof = par/(name(d)+".json")
    temp = models/tag/str(seed)/"candidates"/(name(d)+".pt")
    temp.parent.mkdir(exist_ok=True,parents=True)
    if proof.exists():
        item = read(proof)
        if (sha256(temp) != item["state"] or item["contract"] != contract or
                item["fit"]["seed"] != seed or item["fit"]["depth"] != d):
            raise ValueError("changed candidate")
        return item["fit"],temp
    fit,state = candidate(data,roles,seed,d,tag)
    torch.save(state,temp)
    save(proof,dict(state=sha256(temp),fit=fit,contract=contract))
    return fit,temp


def prepare_source(args, net, reader, rows, labels, folder, tags=TAGS, seeds=SEEDS, technical=False):
    root = args.out/"fit"
    root.mkdir(exist_ok=True,parents=True)
    reserve(root,3*2**30)
    training = [r for r in rows if r["id"] in labels]
    model = f"P{args.pre//2000}_D{args.rate//2000}"
    plan = {tag:split(rows,tag) for tag in tags}
    if technical:
        # The small rehearsal never touches the test cohort.
        plan = {tag:{role:keys[:1] for role,keys in roles.items()
                     if role in ("train","dev","calibration")} for tag,roles in plan.items()}
        subset = {k for roles in plan.values() for keys in roles.values() for k in keys}
        training = [r for r in training if r["id"] in subset]
    contract = dict(model=model, axis=list(STUDENT_AXIS),scope=MODE,pre=args.pre,rate=args.rate,
                    index=sha256(args.inputs/"pack.json"),source=sha256(args.audio/"source.jsonl"),
                    route=sha256(args.route/"route.jsonl"),student=net.student.digest,
                    layer=list(DEPTHS),technical=technical,order=list(tags),seeds=list(seeds),
                    code={f.name:sha256(f) for f in sorted(Path(__file__).parent.glob("*.py"))})
    path = root/"contract.json"
    if path.exists() and read(path) != contract:
        raise ValueError("changed inputs or source code")
    save(path,contract)
    digest = sha256(path)
    results = dict(contract,trained={})
    winners, history, ceilings = {}, defaultdict(dict), {}
    cache = source_cache(folder,net,reader,training,args.rate,args.batch,args.compact_cache)
    for depth in range(4):
        data = load_depth(cache, depth, training, labels, net.device)
        for tag,roles in plan.items():
            if tag not in ceilings:
                r = radius(labels[k] for k in roles["dev"])
                upper = bounds(data,roles,labels,r)
                ceilings[tag] = r,upper
                reserve(root,2**29)
                save(root/tag/"roles.json",dict(split={k:roles[k] for k in ("train","dev","calibration")},
                                                 radius=r,ceilings=[upper],status=MODE))
            for seed in seeds:
                k = tag,seed
                fit,path = search(data,tag,roles,seed,root,args.models,digest)
                if k in winners and winners[k][0]["order"] != fit["order"]:
                    raise ValueError("different order across layers")
                history[k][name(depth)] = fit
                if k not in winners or fit["best"]["dev"] <= winners[k][0]["best"]["dev"]:
                    winners[k] = fit,path
        del data
        torch.cuda.empty_cache()
    selections = defaultdict(dict)
    for depth in sorted({v[0]["depth"] for v in winners.values()}):
        data = load_depth(cache,depth,training,labels,net.device)
        for (tag,seed),(fit,path) in winners.items():
            if fit["depth"] != depth:
                continue
            p = root/tag/str(seed)
            choice = read(p/"search"/(name(depth)+".json"))
            if choice["state"] != sha256(path) or choice["contract"] != digest:
                raise ValueError("changed depth decision")
            state = torch.load(path,map_location="cpu",weights_only=True)
            roles = plan[tag]
            r,upper = ceilings[tag]
            locked = lock(data,roles,labels,args.models/tag/str(seed),p,state,fit,r,upper)
            save(p/"search.json",history[tag,seed])
            pick = dict(seed=seed,selected=depth,fixed=None,heads={name(depth):locked},
                        history_sha=sha256(p/"search.json"),status=MODE)
            save(p/"selected.json",pick)
            selections[tag][str(seed)] = pick
            log("locked",tag=tag,seed=seed,layer=DEPTHS[depth])
        del data
        torch.cuda.empty_cache()
    if args.compact_cache:
        cache[0].close()
    for tag in tags:
        picks = selections[tag]
        if set(picks) != set(map(str,seeds)):
            raise ValueError("missing selection")
        results["trained"][tag] = dict(gate=gate(list(picks.values())) if not technical else "technical",
                        selection_hashes={k:sha256(root/tag/k/"selected.json") for k in picks})
    save(root/"fit_complete.json",results)
    return results


def views(matrix):
    yield 1,0
    if matrix:
        for factor in (2,4):
            for phase in range(factor):
                yield factor,phase


def buckets(rows, maximum=900):
    part = []
    count = 0
    for r in rows:
        n = len(describe([r])[1])
        if n > maximum:
            raise ValueError("one WAV exceeds provisioned block cache")
        if count+n > maximum:
            yield part
            part,count = [],0
        part.append(r)
        count += n
    if part:
        yield part


def vector_tag(factor,phase):
    return f"v{factor}.{phase}"


def fit_root(args):
    return args.reuse_fit if args.reuse_fit is not None else args.out/"fit"


def reuse_source(args, net, plan):
    """Verify the frozen source run before opening any target features."""
    root = fit_root(args)
    receipt = root/"fit_complete.json"
    if (args.technical or not root.is_absolute() or args.compact_cache
            or sha256(receipt) != args.fit_sha256):
        raise ValueError("a frozen, complete fit and its original digest are required")
    fit = read(receipt)
    contract = read(root/"contract.json")
    expected = dict(model=f"P{args.pre//2000}_D{args.rate//2000}", axis=list(STUDENT_AXIS),
                    scope=MODE, pre=args.pre, rate=args.rate, index=sha256(args.inputs/"pack.json"),
                    source=sha256(args.audio/"source.jsonl"), route=sha256(args.route/"route.jsonl"),
                    student=net.student.digest, layer=list(DEPTHS), technical=False,
                    order=list(TAGS), seeds=list(SEEDS), code=fit["code"])
    if (contract != expected or {k:v for k,v in fit.items() if k != "trained"} != expected
            or set(fit["trained"]) != set(TAGS) or set(plan) != set(TAGS)):
        raise ValueError("fit data or student mismatch")
    for tag, split_plan in plan.items():
        roles = read(root/tag/"roles.json")["split"]
        if roles != {k:split_plan[k] for k in ("train","dev","calibration")}:
            raise ValueError("changed source roles")
        indices = fit["trained"][tag]["selection_hashes"]
        if set(indices) != set(map(str, SEEDS)):
            raise ValueError("missing head seed")
        for seed, digest in indices.items():
            p = root/tag/seed/"selected.json"
            if sha256(p) != digest:
                raise ValueError("changed source selection")
            pick = read(p)
            head = name(pick["selected"])
            lock = pick["heads"][head]
            if (pick["seed"] != int(seed) or lock["native"] or lock["scope"] != MODE or
                    sha256(args.models/tag/seed/head/"head.pt") != lock["weights"]):
                raise ValueError("changed source weights")
    log("reused_fit", heads=len(TAGS)*len(SEEDS), digest=args.fit_sha256)
    return fit


def restored(args, fit, tag, seed, data):
    d = str(seed)
    p = fit_root(args)/tag/d/"selected.json"
    if sha256(p) != fit["trained"][tag]["selection_hashes"][d]:
        raise ValueError("changed selection")
    pick = read(p)
    n = name(pick["selected"])
    lk = pick["heads"][n]
    f = args.models/tag/d/n/"head.pt"
    if sha256(f) != lk["weights"]:
        raise ValueError("unexpected head")
    head = make_head(data,seed)
    head.load_state_dict(torch.load(f,map_location="cpu",weights_only=True))
    return head,lk,n


def recalibrate(args, net, reader, records, labels, fit, plan):
    """Only the original source calibration can change the vector-control threshold."""
    ids = {k for split in plan.values() for k in split["calibration"]}
    source = [r for r in records if r["id"] in ids]
    if len(source) != len(ids) or not ids <= set(labels):
        raise ValueError("missing source calibration")
    info = defaultdict(dict)
    for tag in plan:
        info[tag] = {str(seed):{} for seed in fit["seeds"]}
    root = args.out/"vectors"
    path = root/"calibration.json"
    store = {}
    for chunk in buckets(source):
        b = bank(net,reader,chunk,args.rate,args.batch)
        for factor,phase in list(views(True))[1:]:
            part = Nodes(thinned(b,factor,phase),{},False)
            sub = vector_tag(factor,phase)
            for tag,roles in plan.items():
                sample = [k for k in roles["calibration"] if k in part.times]
                if not sample:
                    continue
                for seed in fit["seeds"]:
                    head,lk,_ = restored(args,fit,tag,seed,part)
                    signals = part.predict(head,lk["depth"],sample,batch_size=48)
                    store.setdefault((tag,seed,sub),{}).update(signals)
            del part
        del b
        torch.cuda.empty_cache()
        log("calibration_vectors",n=len(chunk))
    for tag,roles in plan.items():
        for seed in fit["seeds"]:
            root_file = fit_root(args)/tag/str(seed)/"selected.json"
            pick = read(root_file)
            lk = pick["heads"][name(pick["selected"])]
            r = lk["radius"]
            for factor,phase in list(views(True))[1:]:
                sub = vector_tag(factor,phase)
                raw = store.pop((tag,seed,sub))
                wave = {k:raw[k] for k in roles["calibration"]}
                if set(raw) != set(wave):
                    raise ValueError("changed calibration targets")
                from types import SimpleNamespace
                grid = SimpleNamespace(times={k:np.arange(len(z),dtype=np.int64)*STUDENT_AXIS[1]
                                              for k,z in wave.items()})
                new = calibrate(candidates(grid,wave,labels,r))
                loc = root/sub/tag/str(seed)
                loc.mkdir(exist_ok=True,parents=True)
                info[tag][str(seed)][sub] = dict(tuning=new,
                    raw=save_logits(loc/"calibration.npz",wave),selection=sha256(root_file))
            log("vector_thresholds",tag=tag,seed=seed)
    save(path,info)
    return sha256(path)


def apply(args,net,reader,records,fit,plan,hz,output,diagnostic=False):
    """Never load target labels here. Emit raw logits, with the original full grid."""
    controls = args.pre==args.rate==32000 and not diagnostic
    predicted = defaultdict(dict)
    receipt = dict(fit,outputs={},applied_hz=hz,unexpected_narrowing=diagnostic)
    refs = ("transfer",) if diagnostic else ("test","transfer","night")
    need = set()
    for tag,roles in plan.items():
        by_role = {role:roles[role] for role in refs}
        ids = [k for v in by_role.values() for k in v]
        seen = {k for role in ("train","dev","calibration") for k in roles.get(role,())}
        if len(set(ids)) != len(ids) or set(ids) & seen:
            raise ValueError("leakage in target map")
        need.update(ids)
        receipt["outputs"][tag] = dict(roles=by_role,raw={},vectors={})
    targets = [r for r in records if r["id"] in need]
    if len(targets)!=len(need):
        raise ValueError("missing recording")
    output.mkdir(parents=True,exist_ok=True)
    reserve(output, 4*2**30)
    for chunk in buckets(targets):
        b = bank(net,reader,chunk,hz,args.batch)
        for factor,phase in views(controls):
            sub = vector_tag(factor,phase)
            foreign = factor != 1
            if foreign and not any(set(roles["transfer"]) & set(b.spans) for roles in plan.values()):
                continue
            part = Nodes(thinned(b,factor,phase) if foreign else b,{},False)
            last = time.monotonic()
            for tag,roles in plan.items():
                current = ("transfer",) if foreign else refs
                sample = [k for role in current for k in roles[role] if k in b.spans]
                if not sample:
                    continue
                for seed in fit["seeds"]:
                    head,lk,n = restored(args,fit,tag,seed,part)
                    outputs = part.predict(head,lk["depth"],sample,batch_size=48)
                    predicted[tag,str(seed),sub,n].update(outputs)
                    if time.monotonic()-last > 55:
                        log("target_logits",tag=tag,seed=seed,variant=sub)
                        last = time.monotonic()
            del part
        del b
        torch.cuda.empty_cache()
        log("predicted_chunk",files=len(chunk),hz=hz)
    for (tag,seed,sub,n),wave in predicted.items():
        roles = receipt["outputs"][tag]
        normal = sub == vector_tag(1,0)
        want = (set(k for v in roles["roles"].values() for k in v) if normal
                else set(roles["roles"]["transfer"]))
        if set(wave) != want:
            raise ValueError("incomplete logits")
        path = (output/"raw"/tag/seed if normal else output/"vectors"/sub/tag/seed)
        path.mkdir(parents=True,exist_ok=True)
        digest = save_logits(path/(n+".npz"),wave)
        if normal:
            roles["raw"][seed] = {n:digest}
        else:
            roles["vectors"].setdefault(seed,{})[sub] = digest
    for item in receipt["outputs"].values():
        if (set(item["raw"]) != set(map(str,fit["seeds"])) or
                controls and any(len(item["vectors"][str(seed)]) != 6 for seed in fit["seeds"])):
            raise ValueError("missing variant")
    save(output/"infer_complete.json",receipt)
    return sha256(output/"infer_complete.json")


def run(a):
    cuda()
    a.out.mkdir(parents=True,exist_ok=True)
    reader,records,labels = inputs(a)
    step = 40 if a.technical else 20000
    student = Student(a.checkpoint,step,digest=a.digest)
    net = Representations(student)
    tags,seeds = (("W0",),(5,)) if a.technical else (TAGS,SEEDS)
    plan = {s:split(records,s) for s in tags}
    if not a.work.is_absolute() or a.work == a.out or a.work == a.models:
        raise ValueError("separate absolute local scratch path required")
    if (a.reuse_fit is None) != (a.fit_sha256 is None):
        raise ValueError("supply both --reuse-fit and --fit-sha256")
    if a.reuse_fit is not None:
        fit = reuse_source(a,net,plan)
    else:
        with tempfile.TemporaryDirectory(dir=a.work) as scratch:
            fit = prepare_source(a,net,reader,records,labels,Path(scratch),tags,seeds,a.technical)
    # The prior active slot must be returned to the CUDA driver before the
    # inference capacity check, which reads driver free memory.
    torch.cuda.empty_cache()
    log("inference_memory", allocated=torch.cuda.memory_allocated(), free=torch.cuda.mem_get_info()[0])
    receipt = dict(model=fit["model"],fit=sha256(fit_root(a)/"fit_complete.json"),technical=a.technical)
    if a.technical:
        roles = plan["W0"]
        # Exercise every inference path with disjoint training/validation-only IDs.
        plan = {"W0":{"train":roles["train"][:1],"dev":roles["dev"][:1],"calibration":roles["calibration"][:1],
                      "test":roles["train"][1:2],"transfer":roles["train"][2:3],"night":roles["train"][3:4]}}
    if a.pre == a.rate == 32000:
        receipt["calibration"] = recalibrate(a,net,reader,records,labels,fit,plan)
    receipt["pred"] = apply(a,net,reader,records,fit,plan,a.rate,a.out/"pred")
    if a.pre == a.rate == 32000:
        receipt["narrow"] = apply(a,net,reader,records,fit,plan,8000,a.out/"narrow",True)
    save(a.out/"complete.json",receipt)
    log("matrix_finished",**receipt)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name_arg in ("inputs","audio","route","out","models","work","checkpoint"):
        p.add_argument(name_arg,type=Path)
    p.add_argument("digest")
    for n in ("pre","rate"):
        p.add_argument(n,type=int,choices=(8000,16000,32000))
    p.add_argument("--batch",type=int,default=8)
    p.add_argument("--reuse-fit", type=Path, help="Read-only completed source fit for inference only")
    p.add_argument("--fit-sha256", help="Frozen fit_complete.json digest")
    p.add_argument("--compact-cache", action="store_true", help="Keep one depth on the GPU during encoding")
    p.add_argument("--technical",action="store_true")
    p.add_argument("--full-file-sensitivity",action="store_true",required=True)
    run(p.parse_args())
