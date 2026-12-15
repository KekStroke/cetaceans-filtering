"""Frozen intermediate and final transfer. The GPU process receives no target labels."""

from __future__ import annotations

import time

import numpy as np
import torch

from mmb.band_features import selected
from mmb.bandwidth import convert
from mmb.controlled import Reader
from mmb.frozen import DEPTHS, Fbank, axis, valid_mask
from mmb.io import key, log, save, sha256

from .distill_data import bounded


def input_windows(reader, ident):
    x, rate = reader.master(ident)
    a = convert(x, rate, 16000)
    if reader.items[ident]["task"] == "species":
        n = min(48000, len(a))
        return [(ident, np.pad(a[:n], (0, 48000 - n)), n)]
    if rate != 22050:
        raise ValueError("HICEAS source clock")
    total = max(0, 1 + (len(x) - 220500) // 110250)
    return [
        (key("boing", ident, 5 * j), a[j * 80000 : j * 80000 + 160000], 160000)
        for j in range(total)
    ]


class Transfer:
    def __init__(self, root):
        self.reader = Reader(root)
        self.inputs = sha256(root / "pack.json")
        self.cache = {}
        self.axis = axis("beats")
        self.fbank = Fbank(True).cuda()

    @torch.no_grad()
    def examples(self, task, step):
        item = (task, step)
        if item not in self.cache:
            ids = selected(self.reader, task, 16000, step)
            groups = bounded(lambda k: input_windows(self.reader, k), ids, 6)
            tic = time.monotonic()
            stack = []
            packs = []
            batch_size = 8 if task == "hiceas" else 48

            def emit():
                labels, wave, n = zip(*stack)
                inp = torch.from_numpy(np.stack(wave)).cuda()
                m = self.fbank(inp)
                packs.append((labels, n, m.cpu()))
                stack.clear()

            for index, group in enumerate(groups, 1):
                for row in group:
                    if row[1].shape != (48000 if task == "species" else 160000,):
                        raise ValueError("waveform duration")
                    stack.append(row)
                    if len(stack) == batch_size:
                        emit()
                if time.monotonic() - tic > 55:
                    log("transfer_input", task=task, files=index, total=len(ids))
                    tic = time.monotonic()
            if stack:
                emit()
            log("transfer_ready", task=task, files=len(ids), batches=len(packs), step=step)
            self.cache[item] = packs
        return self.cache[item]

    @torch.no_grad()
    def extract(self, net, dest, step, digest):
        net.eval()
        dest.mkdir(exist_ok=False, parents=True)
        output = dict(
            technical=False,
            interim=step == 10000,
            band=16000,
            physical_rate=16000,
            update=step,
            layers=list(DEPTHS),
            student_sha256=digest,
            inputs=self.inputs,
            species={},
            embedding_width=768,
            encoder="BEATs",
            mode="direct_16k",
        )
        for task in ("species", "hiceas"):
            selected_layers = DEPTHS if task == "species" else (12,)
            width = 48000 if task == "species" else 160000
            centers = self.axis.centers(width, "cuda")
            names = []
            features = []
            counts = []
            fallback = []
            activations = []
            handles = []

            def capture(module, args, out):
                y = out[0].transpose(0, 1)
                activations.append(y.reshape(len(y), -1, 8, 768).mean(2))

            for d in selected_layers:
                handles.append(net.encoder.layers[d - 1].register_forward_hook(capture))
            try:
                tick = time.monotonic()
                for ids, n, spec in self.examples(task, step):
                    activations.clear()
                    mel = spec.cuda()
                    x = net.patch_embedding(mel[:, None]).flatten(2).transpose(1, 2)
                    x = net.layer_norm(x)
                    if net.post_extract_proj is not None:
                        x = net.post_extract_proj(x)
                    net.encoder(net.dropout_input(x), padding_mask=None)
                    u = torch.stack(activations, 1)
                    assert u.shape == (len(ids), len(selected_layers), len(centers), 768)
                    end = torch.as_tensor(n, device=x.device)
                    keep, miss = valid_mask(centers, torch.zeros_like(end), end)
                    y = (u * keep[:, None, :, None]).sum(2) / keep.sum(1)[:, None, None]
                    if miss.any():
                        activations.clear()
                        h = net.patch_embedding(mel[miss, None, :16, :]).flatten(2).transpose(1, 2)
                        h = net.layer_norm(h)
                        if net.post_extract_proj is not None:
                            h = net.post_extract_proj(h)
                        net.encoder(net.dropout_input(h), padding_mask=None)
                        y[miss] = torch.stack(activations, 1)[:, :, 0]
                    names.extend(ids)
                    counts.extend(keep.sum(1).cpu().tolist())
                    fallback.extend(miss.cpu().tolist())
                    features.append((y[:, 0] if task == "hiceas" else y).cpu().numpy())
                    if time.monotonic() - tick > 55:
                        log("transfer_encode", n=len(names), task=task, step=step)
                        tick = time.monotonic()
            finally:
                for hook in handles:
                    hook.remove()
            f = dest / ("hiceas.npz" if task == "hiceas" else "species_16000.npz")
            values = np.concatenate(features)
            if not np.isfinite(values).all() or len(names) != len(set(names)):
                raise ValueError("downstream features")
            np.savez(f, id=np.array(names), features=values, counts=counts, fallback=fallback)
            if task == "species":
                output["species"]["16000"] = dict(
                    sha256=sha256(f), n=len(names), fallback=sum(fallback)
                )
            else:
                output.update(windows=len(names), hiceas=sha256(f))
            log("transfer_frozen", name=dest.parent.name, task=task, step=step, n=len(names))
        save(dest / "features.json", output)
