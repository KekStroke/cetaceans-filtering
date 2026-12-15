"""Frozen v4 time-resolved adapters, sharing v3 pooling and 16 kHz input."""

from __future__ import annotations

import sys
from dataclasses import dataclass
from functools import partial
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from mmb.frozen import DEPTHS, Fbank, axis, check_files, load_tensors, substate
from mmb.io import read, sha256

EATS = ("eat", "aves2bio", "aves2all", "aves2sl")
NAMES = ("openwhistle", "birdaves", "ocean2", *EATS)


def verify(root, name):
    receipt = read(root / "receipts.json")
    spec = read(Path(__file__).with_name("sources.json"))
    expected = [r for r in spec["models"] if r["key"] == name]
    files = {r["file"]: r for r in receipt if r["key"] == name and r["ok"]}
    if not expected or set(files) != {r["file"] for r in expected}:
        raise ValueError("unexpected bundle " + name)
    result = {}
    for meta in expected:
        filename = meta["file"]
        record = files[filename]
        path = root / name / filename
        if (
            not all(meta[k] == record[k] for k in meta)
            or path.stat().st_size != record["bytes"]
            or sha256(path) != record["digest"]
            or record["digest"] != meta.get("sha256", record["digest"])
        ):
            raise ValueError("changed weights " + filename)
        result[filename] = record["digest"]
    return result


@dataclass(frozen=True)
class WhistleClock:
    first: float = 600 * 16000 / 44100
    stride: float = 960 * 16000 / 44100
    minimum: int = 436

    def centers(self, samples, device="cpu"):
        n = (samples * 441 + 159) // 160
        return (600 + 960 * torch.arange(1 + (n - 1200) // 960, device=device)) * 16000 / 44100


class EatBlock(nn.Module):
    """Post-norm EAT block. Inference uses no dropout, stochastic depth or mask."""

    def __init__(self):
        super().__init__()
        self.attn = nn.ModuleDict(dict(qkv=nn.Linear(768, 2304), proj=nn.Linear(768, 768)))
        self.norm1 = nn.LayerNorm(768, eps=1e-6)
        self.norm2 = nn.LayerNorm(768, eps=1e-6)
        self.mlp = nn.ModuleDict(dict(fc1=nn.Linear(768, 3072), fc2=nn.Linear(3072, 768)))

    def forward(self, x):
        b, n, d = x.shape
        q, k, v = self.attn["qkv"](x).reshape(b, n, 3, 12, 64).permute(2, 0, 3, 1, 4).unbind()
        z = F.scaled_dot_product_attention(q, k, v)
        h = self.norm1(x + self.attn["proj"](z.transpose(1, 2).reshape(b, n, d)))
        return self.norm2(h + self.mlp["fc2"](F.gelu(self.mlp["fc1"](h))))


class Eat(nn.Module):
    """12-layer EAT backbone, official fixed 1024 x 128 preprocessing."""

    def __init__(self):
        super().__init__()
        self.filters = Fbank(False)
        self.local_encoder = nn.ModuleDict(dict(proj=nn.Conv2d(1, 768, 16, 16)))
        self.fixed_positional_encoder = nn.ParameterDict(
            dict(positions=nn.Parameter(torch.empty(1, 6144, 768)))
        )
        self.extra_tokens = nn.Parameter(torch.empty(1, 1, 768))
        self.pre_norm = nn.LayerNorm(768, eps=1e-6)
        self.blocks = nn.ModuleList([EatBlock() for _ in range(12)])

    def frontend(self, x):
        mel = self.filters(x) * (2 * 4.5689974) - 4.2677393
        return (F.pad(mel, (0, 0, 0, 1024 - mel.shape[1])) + 4.268) / (2 * 4.569)

    def forward(self, x):
        # Only complete physical patches participate in pooling or time localization.
        count = ((x.shape[1] - 400) // 160 + 1) // 16
        tokens = self.local_encoder["proj"](self.frontend(x)[:, None]).flatten(2).transpose(1, 2)
        tokens = tokens + self.fixed_positional_encoder["positions"][:, : tokens.shape[1]]
        tokens = self.pre_norm(torch.cat([self.extra_tokens.expand(len(x), -1, -1), tokens], 1))
        parts = []
        for j, block in enumerate(self.blocks, 1):
            tokens = block(tokens)
            if j in DEPTHS:
                parts.append(tokens[:, 1 : 1 + 8 * count].reshape(len(x), count, 8, 768).mean(2))
        return torch.stack(parts, 1)


class Reference(nn.Module):
    def __init__(self, root, weights, name):
        import torchaudio as ta
        from safetensors.torch import load_file

        super().__init__()
        self.name = name
        self.checksums = verify(weights, name)
        path = weights / name
        self.axis = axis("beats")
        self.layers = {}
        if name in EATS:
            self.net = Eat()
            state = load_file(str(next(path.glob("*.safetensors"))))
            self.net.load_state_dict(
                substate(state, "model." if name == "eat" else "backbone.model.")
            )
        elif name == "ocean2":
            check_files(root, "beats")
            sys.path.insert(0, str(root / "weights/beats"))
            try:
                from BEATs import BEATs, BEATsConfig
            finally:
                sys.path.pop(0)
            data = load_tensors(next(path.glob("*.pt")))
            self.net = BEATs(BEATsConfig(data["cfg"]))
            self.net.load_state_dict(data["model"])
            self.mel = Fbank(True)
            self.hooks(self.net.encoder.layers, True)
        elif name == "birdaves":
            self.axis = axis("aves")
            config = read(next(path.glob("*model_config.json")))
            config.setdefault("aux_num_out", None)
            self.net = ta.models.wav2vec2_model(**config)
            self.net.load_state_dict(load_tensors(next(path.glob("*.pt"))))
            self.hooks(self.net.encoder.transformer.layers)
        elif name == "openwhistle":
            from transformers import Wav2Vec2Config, Wav2Vec2Model

            self.axis = WhistleClock()
            self.resampler = ta.transforms.Resample(16000, 44100, lowpass_filter_width=16)
            cfg = Wav2Vec2Config.from_json_file(str(path / "config.json"))
            prep = read(path / "preprocessor_config.json")
            assert (
                prep["sampling_rate"] == 44100
                and prep["do_normalize"]
                and not prep["return_attention_mask"]
            )
            self.net = Wav2Vec2Model(cfg)
            state = substate(load_file(str(path / "model.safetensors")), "wav2vec2.")
            key = "encoder.pos_conv_embed.conv."
            if (
                key + "parametrizations.weight.original0" in self.net.state_dict()
                and key + "weight_g" in state
            ):
                for idx, s in enumerate("gv"):
                    state[key + "parametrizations.weight.original" + str(idx)] = state.pop(
                        key + "weight_" + s
                    )
            self.net.load_state_dict(state)
            self.hooks(self.net.encoder.layers)
        else:
            raise ValueError(name)
        self.eval().requires_grad_(False)

    def hooks(self, layers, freq=False):
        assert len(layers) == 12
        for depth in DEPTHS:
            layers[depth - 1].register_forward_hook(partial(self.capture, depth, freq))

    def capture(self, depth, freq, module, inputs, result):
        y = result[0] if isinstance(result, tuple) else result
        if freq:
            y = y.transpose(0, 1)
            y = y.reshape(y.shape[0], -1, 8, 768).mean(2)
        self.layers[depth] = y

    def whistle(self, y, first, stop):
        k = torch.arange(y.shape[1], device=y.device)
        use = (k[None] >= first[:, None]) & (k[None] < stop[:, None])
        n = use.sum(-1, keepdim=True).clamp_min(1)
        y = (y - (y * use).sum(1, keepdim=True) / n) * use
        y = y * torch.rsqrt(y.square().sum(1, keepdim=True) / n + 1e-7)
        self.net(y)

    @torch.no_grad()
    def forward(self, x, first=None, stop=None):
        assert not self.training and x.dtype == torch.float32
        self.layers.clear()
        if self.name in EATS:
            y = self.net(x)
        else:
            if self.name == "openwhistle":
                if first is None:
                    first = torch.zeros(len(x), device=x.device, dtype=torch.long)
                if stop is None:
                    stop = torch.full_like(first, x.shape[1])
                self.whistle(
                    self.resampler(x), (first * 441 + 159) // 160, (stop * 441 + 159) // 160
                )
            elif self.name == "birdaves":
                self.net.extract_features(x)
            else:
                a = self.net
                patches = a.patch_embedding(self.mel(x)[:, None])
                u = a.layer_norm(patches.flatten(2).transpose(1, 2))
                if a.post_extract_proj is not None:
                    u = a.post_extract_proj(u)
                a.encoder(a.dropout_input(u), padding_mask=None)
            y = torch.stack([self.layers[i] for i in DEPTHS], 1)
            self.layers.clear()
        if y.shape != (len(x), 4, len(self.axis.centers(x.shape[1])), 768):
            raise ValueError("grid mismatch for " + self.name + " " + str(y.shape))
        return y
