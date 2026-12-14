"""Locked source-to-field evaluation for controlled students, owner site only."""
from __future__ import annotations

import argparse
from collections import Counter
import gc
from pathlib import Path
import shutil
import tempfile
import time

import numpy as np
import torch

from .band_click import cuda
from .bandwidth import band_view
from .catalogue import SEEDS,restore,source_heads,train
from .controlled import Reader
from .features import Inputs,Segment,clip_windows,save_array
from .io import log,read,reserve,rows,save,sha256,write_rows
from .student import DEPTHS,Student

RATE=32000
STEP=100_000_000
SEC=1_000_000_000


class Sequence:
    """Windows retain both physical left and right edges after padding."""
    def __init__(self,net,batch):
        self.net=net
        self.batch=batch
        self.audio=np.zeros((batch,RATE),dtype=np.float32)
        self.count=0
        self.values=[]
        self.flags=[]
        self.length=[]
        self.first=[]
        self.last=time.monotonic()

    def add(self,x,segment):
        offset=segment.offset
        k=segment.pad_left
        n=segment.length
        if offset<0 or n<1 or offset+n>len(x) or k<0 or k+n>RATE:
            raise ValueError("invalid window")
        i=len(self.first)
        self.audio[i,:k]=0
        self.audio[i,k:k+n]=x[offset:offset+n]
        self.audio[i,k+n:]=0
        self.first.append(k)
        self.length.append(n)
        self.count+=1
        if len(self.first)==self.batch:
            self.emit()

    def emit(self):
        if not self.first:
            return
        a,k,empty=self.net.pool(self.audio[:len(self.first)],self.length,first=self.first)
        if min(k)<1 or a.shape!=(len(self.first),4,1024) or not np.isfinite(a).all():
            raise ValueError("incomplete features")
        a/=np.maximum(np.linalg.norm(a,axis=-1,keepdims=True),1e-8)
        self.values.append(a)
        self.flags.extend(empty)
        self.first.clear()
        self.length.clear()
        if time.monotonic()-self.last>=50:
            self.last=time.monotonic()
            log("field_embedding",windows=self.count,fallback=sum(self.flags))

    def finish(self):
        self.emit()
        values=np.concatenate(self.values)
        if self.count!=len(values):
            raise ValueError("window count")
        self.values.clear()
        return values,np.flatnonzero(self.flags).tolist()


def bins(samples,duration):
    for start in range(0,duration,STEP):
        stop=min(start+STEP,duration)
        center=round((start+stop)*RATE/(2*SEC))
        a,b=center-RATE//2,center+RATE//2
        lo,hi=max(0,a),min(samples,b)
        yield Segment(lo,hi-lo,lo-a)


def source(net,reader,audio,a,out,scratch,hz):
    records=list(audio.records("clips"))
    folder=scratch/"catalogue"
    folder.mkdir()
    labels={}
    if a.technical:
        labels={r["id"]:r for r in rows(a.audio/"source.jsonl") if r["task"]=="clips"}
        counts=Counter()
        def take(i):
            r=labels[i]
            k=r["role"],r["label"]
            counts[k]+=1
            return counts[k]<=2
        records=[r for r in records if take(r["id"])]
    data=Sequence(net,a.batch)
    index=[]
    for r in records:
        k=r["id"]
        x=reader.signal(k,hz)
        edge=data.count
        for segment in clip_windows(0,len(x),RATE):
            data.add(x,segment)
        index.append(dict(id=k,start=edge,stop=data.count))
    features,empties=data.finish()
    proof=dict(task="clips",student=net.digest,axis=net.clock,rate=hz,shape=list(features.shape),
               fallback=empties,inputs=sha256(a.inputs/"pack.json"),
               index_sha=write_rows(folder/"index.jsonl",index),
               features_sha=save_array(folder/"features.npy",features))
    save(folder/"receipt.json",proof)
    if a.technical:
        subset=[dict(labels[r["id"]],**r) for r in index]
        scores=train(torch.from_numpy(features).cuda(),subset,list(DEPTHS),5,
                     out/"source"/"5",updates=4,every=2)
        log("development_only",selection=scores["selected"],clips=len(index),windows=data.count)
        return proof
    source_heads(a.audio,folder,out/"source",list(DEPTHS))
    return proof


def targets(net,reader,audio,a,hz):
    meta=read(a.route/"route.json")
    if sha256(a.route/"route.jsonl")!=meta["route"] or sha256(a.audio/"audio.json")!=meta["base"]:
        raise ValueError("changed field routing")
    times={r["id"]:r["duration_ns"] for r in rows(a.route/"route.jsonl") if r["task"]=="field"}
    ordered=[r["id"] for r in audio.records("field")]
    if len(ordered)!=len(times) or set(ordered)!=set(times):
        raise ValueError("incomplete route")
    index=[]
    field=Sequence(net,a.batch)
    for k in ordered:
        x=reader.signal(k,hz)
        if abs(len(x)-times[k]*RATE/SEC)>2:
            raise ValueError("changed recording clock")
        initial=field.count
        for segment in bins(len(x),times[k]):
            field.add(x,segment)
        index.append(dict(id=k,start=initial,stop=field.count,clean_stop=field.count,duration=times[k]))
    steps,miss=field.finish()
    proof=read(a.prompts/"pack.json")
    if (not proof["internal_only"] or proof["master"]!=sha256(a.inputs/"pack.json")
            or proof["index"]!=sha256(a.prompts/"prompts.jsonl") or proof["data"]!=sha256(a.prompts/"prompts.f32")):
        raise ValueError("changed prompt inputs")
    pcm=np.memmap(a.prompts/"prompts.f32",mode="r",dtype="<f4")
    calls=Sequence(net,a.batch)
    index2=[]
    for r in rows(a.prompts/"prompts.jsonl"):
        if r["id"] not in times or r["offset"]<0 or r["offset"]+r["samples"]>len(pcm):
            raise ValueError("invalid isolated prompt")
        part=pcm[r["offset"]:r["offset"]+r["samples"]]
        x=band_view(part,RATE,hz,RATE)
        start=calls.count
        for clip in clip_windows(0,len(x),RATE):
            calls.add(x,clip)
        index2.append(dict(r,first=start,stop=calls.count))
    windows,missing=calls.finish()
    for k in ordered:
        if reader.items[k]["prompts"]!=[[r["start"],r["end"]] for r in index2
                                       if r["id"]==k and r["kind"]=="event"]:
            raise ValueError("event membership")
    return index,steps,miss,index2,windows,missing


def predict(net,reader,audio,a,hz,label,out):
    locks=[restore(out/"source",seed) for seed in SEEDS]
    index,steps,miss,prompts,features,missing=targets(net,reader,audio,a,hz)
    dest=out/"field"
    dest.mkdir(exist_ok=True)
    record=dict(model=label,heads_sha=sha256(out/"source/trained.json"),
                steps=write_rows(dest/"time.jsonl",index),prompts=write_rows(dest/"prompts.jsonl",prompts),
                no_center_steps=miss,no_center_prompts=missing,seeds={},internal_only=True,
                inputs=sha256(a.inputs/"pack.json"),cuts=sha256(a.prompts/"pack.json"))
    for seed,(lock,w,b) in zip(SEEDS,locks):
        selected=lock["selected"]
        weight=torch.from_numpy(w[selected]).cuda()
        bias=torch.from_numpy(b[selected]).cuda()

        def probability(x):
            z=torch.from_numpy(x[:,selected]).contiguous().cuda()@weight+bias
            if not z.isfinite().all():
                raise ValueError("invalid field predictions")
            return z.cpu().numpy(),z.softmax(-1).cpu().numpy()

        tz,tp=probability(steps)
        pz,pp=probability(features)
        f=dest/(str(seed)+".npz")
        np.savez(f,time_logits=tz,time_probs=tp,prompt_logits=pz,prompt_probs=pp,
                 threshold=lock["calibration"]["threshold"],seed=seed,depth=lock["depth"],step=lock["step"])
        record["seeds"][str(seed)]=sha256(f)
    save(dest/"predicted.json",record)


def run(a):
    cuda()
    reader=Reader(a.inputs)
    audio=Inputs(a.audio)
    if not reader.report["internal_only"] or any(
            set(v["digital_rates"])!={8000,16000,32000} for v in reader.items.values()):
        raise ValueError("physical cohort must match across conditions")
    if any({r["id"] for r in audio.records(task)}!={k for k,r in reader.items.items() if r["task"]==task}
           for task in ("clips","field")):
        raise ValueError("different asset map")
    net=Student(a.checkpoint,40 if a.technical else 20000,digest=a.digest)
    receipts={}
    schedules={}
    for hz in sorted({16000,a.pre}):
        start=time.monotonic()
        label=f"P{a.pre//2000}_D{hz//2000}"
        target=a.out/label
        target.mkdir(exist_ok=False,parents=True)
        reserve(target,2**29)
        with tempfile.TemporaryDirectory(dir=a.work) as scratch:
            proof=source(net,reader,audio,a,target,Path(scratch),hz)
        if a.technical:
            save(target/"technical.json",proof)
            continue
        for seed in SEEDS:
            lock=read(target/"source"/str(seed)/"lock.json")
            if schedules.setdefault(seed,lock["plan_sha"])!=lock["plan_sha"]:
                raise ValueError("changed pairing schedule")
            dest=a.models/label/str(seed)
            dest.mkdir(exist_ok=False,parents=True)
            for name in ("lock.json","catalogue.npz"):
                f=target/"source"/str(seed)/name
                shutil.copyfile(f,dest/name)
                if sha256(f)!=sha256(dest/name):
                    raise ValueError("field checkpoint changed")
        gc.collect()
        torch.cuda.empty_cache()
        predict(net,reader,audio,a,hz,label,target)
        receipts[label]=dict(source=sha256(target/"source/trained.json"),
                             field=sha256(target/"field/predicted.json"),seconds=time.monotonic()-start,
                             pre=a.pre,rate=hz,student=a.digest)
        save(a.out/"transfer.json",receipts)
        log("field_control",label=label,seconds=time.monotonic()-start)
    log("done",technical=a.technical,conditions=len(receipts),peak=torch.cuda.max_memory_allocated())


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for name in ("inputs","audio","route","prompts","out","models","work","checkpoint"):
        p.add_argument(name,type=Path)
    p.add_argument("digest")
    p.add_argument("pre",type=int,choices=(8000,16000,32000))
    p.add_argument("--batch",type=int,default=16)
    p.add_argument("--technical",action="store_true")
    run(p.parse_args())
