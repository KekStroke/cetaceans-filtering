"""The supervised, reference-only BEANS species encoder, isolated from rankings."""
from __future__ import annotations

import argparse
import hashlib
import os
from pathlib import Path
import tarfile
import time

import numpy as np

from .io import log, read, reserve, rows, save, sha256, write_rows

MODEL = "perch_v2_2"
HANDLE = "google/bird-vocalization-classifier/tensorFlow2/perch_v2/2"
PAGE = "https://www.kaggle.com/models/" + HANDLE
DOWNLOADS = ("https://api.kaggle.com/v1/models/" + HANDLE + "/download",
             "https://www.kaggle.com/api/v1/models/" + HANDLE + "/download",
             PAGE + "?tf-hub-format=compressed")


def acquire(path):
    import requests
    target = path/"perch_v2_2.tar.gz"
    path.mkdir(exist_ok=True, parents=True)
    if target.is_file():
        if sha256(target) != read(path/"weights.json")["sha256"]:
            raise ValueError("changed reference")
        return
    reserve(path, 2**30)
    stage = target.with_suffix(".part")
    for url in DOWNLOADS:
        try:
            with requests.get(url, stream=True, timeout=(12, 75)) as response:
                log("perch", code=response.status_code, content=response.headers.get("content-type"))
                if response.status_code != 200 or "text/html" in response.headers.get("content-type", ""):
                    continue
                md5 = hashlib.md5()
                last = time.monotonic()
                with stage.open("wb") as f:
                    for block in response.iter_content(2**20):
                        f.write(block)
                        md5.update(block)
                        if f.tell() > 1024**3:
                            raise ValueError("archive limit")
                        if time.monotonic()-last >= 55:
                            log("download", bytes=f.tell())
                            last = time.monotonic()
                if "Content-Length" in response.headers and not response.headers.get("Content-Encoding"):
                    if stage.stat().st_size != int(response.headers["Content-Length"]):
                        raise IOError("archive transfer incomplete")
                with tarfile.open(stage) as z:
                    members = z.getmembers()
                    if not any(Path(m.name).name == "saved_model.pb" for m in members):
                        raise IOError("no saved model")
                digest = sha256(stage)
                save(path/"weights.json", dict(name=MODEL, url=url, page=PAGE, license="Apache-2.0",
                                               upstream="Google", sha256=digest, bytes=stage.stat().st_size,
                                               md5=md5.hexdigest(), files=len(members)))
                os.replace(stage, target)
                log("perch_received", bytes=target.stat().st_size, sha=digest)
                return
        except Exception as e:
            log("unavailable", kind=type(e).__name__)
    raise IOError("public Perch v2/2 archive unavailable")


def pack(roles, out):
    from .bandwidth import convert
    import soundfile as sf
    meta = read(roles/"roles.json")
    path = roles / "species.jsonl"
    if sha256(path) != meta["species"]:
        raise ValueError("changed roles")
    reserve(out, 2**30)
    first = time.monotonic()
    index = []
    with (out/"clips.f32").open("wb") as pcm:
        for i, r in enumerate(rows(path)):
            if sha256(Path(r["path"])) != r["sha256"]:
                raise ValueError("changed clip")
            x, fs = sf.read(r["path"], dtype="float32", always_2d=True)
            x = convert(x[:3*fs, r["channel"]], fs, 32000)
            if len(x) > 96000 or not np.isfinite(x).all():
                raise ValueError("bad width")
            pcm.write(np.pad(x, (0, 96000-len(x))).astype("<f4"))
            index.append(dict(id=r["id"], start=i, stop=i+1, samples=len(x)))
            if time.monotonic() - first >= 55:
                log("perch_inputs", count=i+1)
                first = time.monotonic()
    if len(index) != 1579:
        raise ValueError("species coverage")
    save(out/"audio32.json", dict(inputs=sha256(out/"clips.f32"), ids=write_rows(out/"index.jsonl", index),
                                   cohort=meta["species"], count=len(index)))


def infer(root, out, local):
    import tensorflow as tf
    receipt = read(root/"weights.json")
    inputs = read(root/"audio32.json")
    if sha256(root/"perch_v2_2.tar.gz") != receipt["sha256"] or receipt["page"] != PAGE:
        raise ValueError("model hash")
    if sha256(root/"clips.f32") != inputs["inputs"] or sha256(root/"index.jsonl") != inputs["ids"]:
        raise ValueError("inputs changed")
    gpus = tf.config.list_physical_devices("GPU")
    if not gpus or tuple(map(int, tf.__version__.split(".")[:2])) < (2, 20):
        raise RuntimeError("Perch v2/2 requires TF 2.20 and GPU")
    for gpu in gpus:
        tf.config.experimental.set_memory_growth(gpu, True)
    log("perch_env", tensorflow=tf.__version__, device=gpus[0].name)
    with tarfile.open(root/"perch_v2_2.tar.gz") as z:
        if any(not (m.isfile() or m.isdir()) or not (local/m.name).resolve().is_relative_to(local.resolve())
               for m in z.getmembers()) or sum(m.size for m in z.getmembers()) > 2**31:
            raise ValueError("unsafe archive")
        z.extractall(local)
    folder, = [f.parent for f in local.rglob("saved_model.pb")]
    model = tf.saved_model.load(str(folder))
    predict = model.signatures["serving_default"]
    x = np.memmap(root/"clips.f32", mode="r", dtype="<f4").reshape(inputs["count"], 96000)
    v = []
    for i in range(0, len(x), 32):
        batch = np.pad(x[i:i+32], ((0, 0), (0, 64000)))
        embedding = predict(inputs=tf.constant(batch))["embedding"].numpy()
        if embedding.shape != (len(batch), 1536) or not np.isfinite(embedding).all():
            raise ValueError("embedding signature")
        v.append(embedding[:, None])
        if i % 512 == 0:
            log("perch_inference", count=i+len(batch))
    folder = out/"species"/MODEL
    folder.mkdir(exist_ok=True, parents=True)
    np.save(folder/"features.npy", np.concatenate(v), allow_pickle=False)
    save(folder/"receipt.json", dict(model=MODEL, task="species", reference=True, depths=[1],
                                    files=receipt, inputs=inputs, tensorflow=tf.__version__,
                                    features_sha=sha256(folder/"features.npy"),
                                    index_sha=write_rows(folder/"index.jsonl", rows(root/"index.jsonl"))))
    log("complete", count=len(x))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=("acquire", "pack", "infer"))
    ap.add_argument("root", type=Path)
    ap.add_argument("out", type=Path)
    a = ap.parse_args()
    if a.mode == "acquire":
        acquire(a.out)
    elif a.mode == "pack":
        pack(a.root, a.out)
    else:
        infer(a.root, a.out, Path(os.environ["TMPDIR"])/"perch")
