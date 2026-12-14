"""Freeze the public eight. No execution of downloaded model code during acquisition."""
from __future__ import annotations

import argparse
import base64
import hashlib
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .assets import pinned, validate
from .collection import get
from .io import log, read, reserve, save, sha256

OCEAN_REV = "1dbc3eddf973c3ce59fed607cf78b8881bb191bd"
OCEAN_SHA = "2a2d1d93f53ec29227bdd52da087fd0abcf0ce797c3c4a8629cd1435a314a6f9"
BEATS_SHA = "d43cbfad4d7b56381c061d7a24774f908d4d94c72961f6eb1d9090ff18cd8d34"
HUBERT_REV = "dba3bb02fda4248b6e082697eee756de8fe8aa8a"
NAMES = ("hubert", "wav2vec2", "aves", "beats", "oceanbeats", "ssast_patch", "ssast_frame", "dasheng")
HF = {"hubert": "facebook/hubert-base-ls960", "wav2vec2": "facebook/wav2vec2-base",
      "oceanbeats": "BiologgingSolutions/OceanBEATs", "dasheng": "mispeech/dasheng-base"}
DROPBOX = {"ssast_patch": "ewrzpco95n9jdz6/SSAST-Base-Patch-400.pth",
           "ssast_frame": "nx6nl4d4bl71sm8/SSAST-Base-Frame-400.pth"}


def download(url, dest, expected=None, size=None):
    if dest.exists():
        digest = sha256(dest)
        if expected is None or digest != expected:
            raise ValueError("unrecognized existing artifact")
        return dict(url=url, path=str(dest), sha256=digest, size=dest.stat().st_size)
    reserve(dest.parent, size or 2**30)
    tmp = dest.with_suffix(dest.suffix + ".part")
    for attempt in range(5):
        try:
            start = time.monotonic()
            with get(url, stream=True, headers={"Accept-Encoding": "identity"}) as r:
                h, md5, count = hashlib.sha256(), hashlib.md5(), 0
                total = int(r.headers.get("Content-Length", 0))
                with tmp.open("wb") as f:
                    for block in r.iter_content(2**20):
                        h.update(block)
                        md5.update(block)
                        f.write(block)
                        count += len(block)
                        if count > (size or 2**31):
                            raise ValueError("size ceiling exceeded")
                        if time.monotonic() - start > 55:
                            log("transfer", artifact=dest.name, bytes=count)
                            start = time.monotonic()
                    f.flush()
                    os.fsync(f.fileno())
                if (total and total != count) or (size and count != size):
                    raise IOError("truncated object")
                if expected and h.hexdigest() != expected:
                    raise ValueError("bad source digest")
                md5s = [v.strip()[4:] for v in r.headers.get("x-goog-hash", "").split(",")
                        if v.strip().startswith("md5=")]
                if md5s and base64.b64encode(md5.digest()).decode() not in md5s:
                    raise ValueError("bad GCS checksum")
                if dest.suffix in (".pt", ".bin", ".safetensors", ".pth") and count < 100_000_000:
                    raise ValueError("model replaced by pointer or error response")
                if sha256(tmp) != h.hexdigest():
                    raise IOError("readback mismatch")
                os.replace(tmp, dest)
                return dict(url=url, path=str(dest), sha256=h.hexdigest(), size=count,
                            etag=r.headers.get("ETag"), generation=r.headers.get("x-goog-generation"))
        except Exception as e:
            log("retry", artifact=dest.name, attempt=attempt, reason=type(e).__name__,
                status=getattr(getattr(e, "response", None), "status_code", None))
            if attempt == 4 or isinstance(e, ValueError):
                raise
            time.sleep(2**attempt)


def acquire(name, root, reuse):
    target = root / name
    target.mkdir(parents=True, exist_ok=True)
    receipt = target / "model.json"
    if receipt.exists():
        meta = read(receipt)
        validate(name,meta)
        if all(sha256(Path(f["path"])) == f["sha256"] for f in meta["files"]):
            return meta
        raise ValueError("retained asset changed")
    meta = dict(name=name, files=[])
    log("model", name=name)

    def fetch(url, local, expected=None, size=None):
        if Path(local).name != local:
            raise ValueError("invalid asset path")
        fields = pinned(name)["files"][local]
        if (expected and expected!=fields["sha256"]) or (size and size!=fields["size"]):
            raise ValueError("changed provider object")
        expected, size = fields["sha256"], fields["size"]
        single = target / (local + ".receipt.json")
        if single.exists():
            f = read(single)
            if f["url"] != url or sha256(target / local) != f["sha256"] or (expected and f["sha256"] != expected):
                raise ValueError("partial acquisition changed")
        else:
            f = download(url, target / local, expected, size)
            save(single, f)
        meta["files"].append(f)

    if name == "beats" and reuse:
        path = reuse / "modern-published-v1/beats-iter3-plus-as2m-pretrained"
        if sha256(path / "model.pt") != BEATS_SHA:
            raise ValueError("unexpected BEATs revision")
        for file in sorted((path / "source/beats").glob("*.py")) + [path / "model.pt"]:
            meta["files"].append(dict(path=str(file), size=file.stat().st_size, sha256=sha256(file)))
        meta["source"] = "Microsoft BEATs iter3+ AS2M"
    elif name == "hubert" and reuse and (reuse / "hubert-base-ls960" / HUBERT_REV).is_dir():
        path = reuse / "hubert-base-ls960" / HUBERT_REV
        meta.update(revision=HUBERT_REV, source=HF[name])
        for local in ["config.json", "preprocessor_config.json", "pytorch_model.bin"]:
            file = path / local
            digest = sha256(file)
            if digest != read(path / (local + ".receipt.json"))["sha256"]:
                raise ValueError("unverified HuBERT file")
            meta["files"].append(dict(path=str(file), size=file.stat().st_size, sha256=digest))
    elif name == "aves":
        base = "https://storage.googleapis.com/esp-public-files/ported_aves/"
        for suffix in ("model_config.json", "pt"):
            local = "aves-base-bio.torchaudio." + suffix
            fetch(base + local, local)
    elif name in DROPBOX:
        fetch("https://www.dropbox.com/s/" + DROPBOX[name] + "?dl=1", DROPBOX[name].split("/")[1])
    elif name in HF:
        hub = HF[name]
        pin = pinned(name)["revision"]
        info_file = target / "source.json"
        if not info_file.exists():
            info = get(f"https://huggingface.co/api/models/{hub}/revision/{pin}?blobs=true").json()
            save(info_file, dict(sha=info["sha"], siblings=info["siblings"]))
        info = read(info_file)
        rev = info["sha"]
        if rev != pin:
            raise ValueError("wrong revision")
        meta.update(revision=rev, source=hub)
        files = {r["rfilename"]: r for r in info["siblings"]}
        if name == "oceanbeats":
            wanted = [f for f in files if f.split("/")[-1] == "BEATs_DAPT_MAM_fixed_step127641.pt"]
            if len(wanted) != 1:
                raise ValueError("ambiguous OceanBEATs")
        else:
            wanted = ["config.json", "preprocessor_config.json",
                      "model.safetensors" if "model.safetensors" in files else "pytorch_model.bin"]
            if name == "dasheng":
                wanted.extend(["configuration_dasheng.py", "feature_extraction_dasheng.py", "modeling_dasheng.py"])
        for local in wanted:
            item = files[local]
            digest = OCEAN_SHA if name == "oceanbeats" else item.get("lfs", {}).get("sha256")
            fetch(f"https://huggingface.co/{hub}/resolve/{rev}/{local}", local.split("/")[-1],
                  digest, item.get("size"))
    else:
        raise ValueError("prestage BEATs iter3+ AS2M in --reuse")
    validate(name,meta)
    save(receipt, meta)
    log("verified", name=name, n=len(meta["files"]), bytes=sum(f["size"] for f in meta["files"]))
    return meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path)
    ap.add_argument("--reuse", type=Path)
    ap.add_argument("--models", nargs="+", choices=NAMES, default=NAMES)
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args()
    errors, done = {}, []
    with ThreadPoolExecutor(args.workers) as pool:
        futures = {name: pool.submit(acquire, name, args.root, args.reuse) for name in args.models}
        for name, f in futures.items():
            try:
                f.result()
                done.append(name)
            except Exception as e:
                errors[name] = (type(e).__name__, getattr(getattr(e, "response", None), "status_code", None),
                                str(e)[:90] if type(e) in (KeyError, ValueError) else "")
                log("failed", model=name, error=errors[name])
    log("finished", verified=done, errors=errors)
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
