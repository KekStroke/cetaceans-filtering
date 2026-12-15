"""Self-contained Google Multispecies Whale and BirdNET+ inference."""

import os
import tarfile
import time
from pathlib import Path

import numpy as np

from mmb.io import log, read, save, sha256


def weights(key):
    base = Path(os.environ["MMB_Y"])
    meta = read(base / "reports/marine-mammal-bench/v4_catalog/receipts.json")
    (r,) = [m for m in meta if m["key"] == key and m["ok"]]
    f = base / "models/marine-mammal-bench/baselines/v4" / key / r["file"]
    if sha256(f) != r["digest"]:
        raise ValueError("checksum")
    return f, r["digest"]


class Whale:
    name = "gmwm"

    def __init__(self):
        import tensorflow as tf

        self.tf = tf
        root = Path(os.environ["TMPDIR"]) / "gmwm"
        raw, self.digest = weights(self.name)
        root.mkdir(parents=True, exist_ok=True)
        with tarfile.open(raw) as z:
            if sum(m.size for m in z.getmembers()) > 2**30:
                raise ValueError("unexpected size")
            for m in z.getmembers():
                if m.isdir():
                    continue
                p = (root / m.name).resolve()
                if not m.isfile() or not p.is_relative_to(root.resolve()):
                    raise ValueError("tar path")
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_bytes(z.extractfile(m).read())
        self.module = tf.saved_model.load(str(next(root.rglob("saved_model.pb")).parent))
        self.api = self.module.signatures
        meta = self.api["metadata"]()
        self.hz = int(meta["input_sample_rate"])
        self.width = int(meta["context_width_samples"])
        self.classes = [v.decode("utf8") for v in meta["class_names"].numpy()]
        self.version = tf.__version__
        log(
            "whale_loaded",
            classes=self.classes,
            sr=self.hz,
            width=self.width,
            version=self.version,
            intra=os.environ.get("TF_NUM_INTRAOP_THREADS"),
            inter=os.environ.get("TF_NUM_INTEROP_THREADS"),
        )

    def __call__(self, x):
        spec = self.api["front_end"](waveform=self.tf.convert_to_tensor(x[:, :, None]))["output_0"]
        if spec.shape[1] < 128:
            raise ValueError(f"frontend produced {spec.shape}")
        start = (int(spec.shape[1]) - 128) // 2
        patches = spec[:, start : start + 128, :]
        return (
            self.api["features"](spectrogram=patches)["output_0"].numpy(),
            self.api["logits"](spectrogram=patches)["output_0"].numpy(),
        )


class Bird:
    name = "bird"
    hz = 32000
    width = 96000
    classes = []

    def __init__(self):
        import onnxruntime as ort

        raw, self.digest = weights(self.name)
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = int(os.environ.get("MMB_CPU", 2))
        opts.inter_op_num_threads = 1
        self.session = ort.InferenceSession(str(raw), opts, providers=["CPUExecutionProvider"])
        self.version = ort.__version__
        log(
            "bird_loaded",
            ort=self.version,
            sr=self.hz,
            width=self.width,
            intra=opts.intra_op_num_threads,
            inter=opts.inter_op_num_threads,
        )

    def __call__(self, x):
        return self.session.run(["embeddings"], {"input": x})[0], None


def probe(k):
    net = (Whale if k == "gmwm" else Bird)()
    rng = np.random.default_rng(17)
    x = (rng.standard_normal((4, net.width)) * 0.007).astype(np.float32)
    x[0, net.width // 10 :] = 0
    if k == "gmwm":
        tf = net.tf
        y = tf.convert_to_tensor(x[:, :, None])
        f = net.api["front_end"](waveform=y)["output_0"]
        log("tensor_shapes", spec=f.shape.as_list())
        r = net.api["score"](
            waveform=y, context_step_samples=tf.constant(net.width, dtype=tf.int64)
        )["score"]
        log("whale_score", shape=r.shape.as_list(), first=r[0, 0, :].numpy().tolist())
    z, u = net(x)
    assert z.shape == (4, 1280) and np.isfinite(z).all() and np.std(z, axis=0).mean() > 1e-8
    info = dict(
        hz=net.hz, width=net.width, sha256=net.digest, version=net.version, classes=net.classes
    )
    if u is not None:
        info.update(
            logits=u[0].tolist(),
            score=r[0, 0, :].numpy().tolist(),
            sigmoid_error=float(np.max(np.abs(r[:, 0, :].numpy() - tf.sigmoid(u).numpy()))),
        )
    if "sigmoid_error" in info:
        log("serving_parity", error=info["sigmoid_error"])
        assert info["sigmoid_error"] < 0.00005
    t = time.monotonic()
    for _ in range(4):
        a, _ = net(np.tile(x, (4, 1)))
    assert np.allclose(a[:4], z, rtol=0.002, atol=0.0003)
    info["samples_per_second"] = 64 / (time.monotonic() - t)
    save(Path(os.environ["MMB_OUT"]) / (k + ".json"), info)
    log("clip_probe", model=k, per_s=info["samples_per_second"], errors=0)


if __name__ == "__main__":
    import sys

    probe(sys.argv[1])
