"""Anonymous, strictly cropped prompts for matched-bandwidth field transfer."""
from __future__ import annotations

import argparse
from pathlib import Path
import time

import numpy as np
import soundfile as sf

from .bandwidth import convert
from .io import log,read,reserve,rows,save,sha256,write_rows
from .owner import owner
from .strict import prompts,slice_samples


def pack(roles, source, dest):
    base = read(roles/"roles.json")
    receipt = read(source/"pack.json")
    if (not receipt["internal_only"] or sha256(roles/"field.jsonl")!=base["field"]
            or receipt["roles"]!=sha256(roles/"roles.json") or
            sha256(source/"views.jsonl")!=receipt["hashes"]["views.jsonl"]):
        raise ValueError("different owner roles")
    kept = {v["id"]:v for v in rows(source/"views.jsonl") if v["task"]=="field"}
    index = []
    first = time.monotonic()
    reserve(dest,2**28)
    with (dest/"prompts.f32").open("xb") as out:
        for r in rows(roles/"field.jsonl"):
            item = kept.pop(r["id"])
            f = Path(r["path"])
            if (sha256(f)!=r["sha256"] or set(item["digital_rates"])!={8000,16000,32000}
                    or item["prompts"]!=[[e["start"],e["end"]] for e in r["events"]]):
                raise ValueError("changed signal or prompts")
            signal,rate=sf.read(f,dtype="float32",always_2d=True)
            wave=signal[:,r["channel"]]
            if len(wave)!=r["frames"] or rate!=r["rate"] or rate<32000:
                raise ValueError("source clock")
            for kind, ids, a, b in prompts(r["events"]):
                lo,hi=slice_samples(a,b,rate)
                if not 0<=lo<hi<=len(wave):
                    raise ValueError("empty or invalid boundary")
                piece=convert(wave[lo:hi],rate,32000).astype("<f4")
                if not np.isfinite(piece).all():
                    raise ValueError("nonfinite prompt")
                # No samples beyond this exact interval enter either filter.
                index.append(dict(id=r["id"],kind=kind,indices=ids,start=a,end=b,
                                  offset=out.tell()//4,samples=len(piece),original_begin=lo,
                                  original_end=hi,rate=32000))
                out.write(piece.tobytes())
            if time.monotonic()-first>55:
                log("prompt_progress",count=len(index))
                first=time.monotonic()
    if kept or sum(r["kind"]=="event" for r in index)!=owner()["events"]:
        raise ValueError("missing field recordings")
    save(dest/"pack.json",dict(data=sha256(dest/"prompts.f32"),
         index=write_rows(dest/"prompts.jsonl",index),master=sha256(source/"pack.json"),
         roles=receipt["roles"],internal_only=True))
    log("prompts_verified",sha=sha256(dest/"pack.json"))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("roles","inputs","dest"):
        p.add_argument(k,type=Path)
    args=p.parse_args()
    pack(args.roles,args.inputs,args.dest)
