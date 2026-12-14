"""The v3 recurrent head. A block never inherits state from another block."""
from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .io import log, save

H = 1_250_000


def nearest(centres, query):
    """All times are integer ns. The earlier centre wins an exact tie."""
    c = np.asarray(centres, dtype=np.int64)
    if c.size == 0 or (np.diff(c) <= 0).any():
        raise ValueError("empty or non-increasing centres")
    v = np.searchsorted(c, query)
    a, b = (v - 1).clip(0), v.clip(max=c.size - 1)
    return np.where(np.abs(query - c[a]) <= np.abs(query - c[b]), a, b)


def coordinates(centres, q, duration):
    c = np.asarray(centres, dtype=np.int64)
    q = np.asarray(q, dtype=np.int64)
    if c[0] < 0 or c[-1] >= duration or np.any((q < 0) | (q >= duration)):
        raise ValueError("coordinates outside the valid block")
    idx = nearest(c, q)
    edges = np.r_[0, (c[1:] + c[:-1]) / 2, duration]
    u = (q - edges[idx]) / np.diff(edges)[idx]
    phase = 2 * np.pi * u[:, None] * (2 ** np.arange(7))
    z = np.column_stack([u, (q - c[idx]) / 160_000_000,
                         np.stack([np.sin(phase), np.cos(phase)], axis=-1).reshape(len(q), 14)])
    return idx, z.astype(np.float32)


class ClickHead(nn.Module):
    def __init__(self, width, native=False, initialization="orthogonal"):
        super().__init__()
        self.native = native
        self.rnn = nn.LSTM(width, 64, 6, dropout=0.1, batch_first=True, bidirectional=True)
        self.readout = (nn.Linear(128, 1) if native else
                        nn.Sequential(nn.Linear(144, 128), nn.GELU(), nn.Linear(128, 1)))

        if initialization == "orthogonal":
            self.reset_gates()
        elif initialization != "torch":
            raise ValueError(initialization)

    @torch.no_grad()
    def reset_gates(self):
        """Keep a signal path through six layers at initialization.

        PyTorch stores two biases for each gate. Set the desired sum once.
        This is shared across datasets, encoder widths and head variants.
        """
        for name, weight in self.rnn.named_parameters():
            if name.startswith("bias"):
                weight.zero_()
                if name.startswith("bias_ih"):
                    i, f, _, o = weight.chunk(4)
                    i.fill_(1.5)
                    f.fill_(-2.)
                    o.fill_(1.5)
            else:
                for gate, block in enumerate(weight.chunk(4)):
                    gain = 2. if name.startswith("weight_ih") and gate == 2 else 1.
                    nn.init.orthogonal_(block, gain=gain)

    def forward(self, x, ix=None, z=None, lengths=None):
        if lengths is None:
            h, _ = self.rnn(x)
        else:
            packed = nn.utils.rnn.pack_padded_sequence(x, lengths, batch_first=True, enforce_sorted=False)
            packed, _ = self.rnn(packed)
            h, _ = nn.utils.rnn.pad_packed_sequence(packed, batch_first=True, total_length=x.shape[1])
        if not self.native:
            if ix.ndim == 1:
                ix = ix.unsqueeze(0).expand(x.size(0), -1)
            h = h.gather(1, ix.unsqueeze(-1).expand(-1, -1, h.size(-1)))
            h = torch.cat((h, z.expand(x.size(0), -1, -1)), -1)
        return self.readout(h).squeeze(-1)


def fixture(n, seed):
    rng = np.random.Generator(np.random.PCG64(seed))
    sign = rng.choice([-1, 1], (n, 8))
    x = np.concatenate([sign[..., None], rng.normal(0, .05, (n, 8, 15))], -1)
    y = np.zeros((n, 8, 128), np.float32)
    for s, pair in [(-1, [24, 72]), (1, [48, 104])]:
        for i in pair:
            y[..., i] = sign == s
    return torch.tensor(x, dtype=torch.float32), torch.from_numpy(y.reshape(n, -1))


def synthetic(device, out, initialization="orthogonal"):
    """Run the prescribed control without tuning or validation selection."""
    torch.manual_seed(5)
    net = ClickHead(16, initialization=initialization).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=.001, weight_decay=.01)
    x, y = [v.to(device) for v in fixture(512, 1701)]
    xt, yt = [v.to(device) for v in fixture(128, 1702)]
    ix, z = [torch.from_numpy(v).to(device) for v in
             coordinates(np.arange(8) * 128 * H + 64 * H, np.arange(1024) * H, 1024 * H)]
    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(50., device=device))
    generator = torch.Generator().manual_seed(5)
    start = time.monotonic()
    for epoch in range(20):
        for batch in torch.randperm(512, generator=generator).split(16):
            opt.zero_grad(set_to_none=True)
            loss = criterion(net(x[batch], ix, z), y[batch])
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1., error_if_nonfinite=True)
            opt.step()
        if epoch in (0, 4, 9, 14, 19):
            log("control", epoch=epoch + 1, loss=float(loss), elapsed=time.monotonic() - start)
    net.eval()
    with torch.inference_mode():
        preds = net(xt, ix, z).cpu().numpy()
    from .events import peaks
    counts = {s: [0, 0] for s in (-1, 1)}
    for v, truth, scores in zip(xt.cpu().numpy(), yt.cpu().numpy(), preds):
        accepted = peaks(np.arange(len(scores)) * H, scores, 8 * H)
        accepted = accepted[scores[accepted] >= 0]
        for j in range(8):
            idx = accepted[accepted // 128 == j]
            targets = np.flatnonzero(truth[j * 128:(j + 1) * 128])
            correct = len(idx) == 2 and np.max(np.abs(idx % 128 - targets)) <= 1
            tally = counts[int(v[j, 0])]
            tally[0] += int(correct)
            tally[1] += 1
    result = dict(correct_total=counts, passed=all(a / b >= .95 for a, b in counts.values()),
                  seconds=time.monotonic() - start, seed=5, epochs=20, initialization=initialization)
    log("acceptance", **result)
    np.savez_compressed(out / "control.npz", logits=preds, target=yt.cpu().numpy(), x=xt.cpu().numpy())
    save(out / "control.json", result)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--initialization", choices=["orthogonal", "torch"], default="orthogonal")
    args = p.parse_args()
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    args.out.mkdir(parents=True, exist_ok=True)
    gpu = args.device == "cuda"
    log("runtime", torch=torch.__version__, device=torch.cuda.get_device_name() if gpu else "cpu",
        cuda=torch.version.cuda, intra=torch.get_num_threads(), inter=torch.get_num_interop_threads(),
        limits={k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")})
    synthetic(args.device, args.out, args.initialization)


if __name__ == "__main__":
    main()
