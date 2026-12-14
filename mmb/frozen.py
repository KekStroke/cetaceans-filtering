"""Time-resolved, frozen public encoders. All inputs are [batch, samples] at 16 kHz."""
from __future__ import annotations

from dataclasses import dataclass
from functools import partial
from pathlib import Path
import sys

import torch
from torch import nn
from torch.nn import functional as F

from .io import read, sha256

NAMES = ("hubert", "wav2vec2", "aves", "beats", "oceanbeats", "ssast_patch",
         "ssast_frame", "dasheng")
DEPTHS = (3, 6, 9, 12)
RATE = 16000


@dataclass(frozen=True)
class Axis:
    """Centre of the receptive field, using the half-open sample clock."""
    first: int
    stride: int
    minimum: int

    def centers(self, samples, device="cpu"):
        if samples < self.minimum:
            raise ValueError("pad shorter inputs before encoding")
        n = 1 + (samples - self.minimum) // self.stride
        return self.first + torch.arange(n, device=device) * self.stride


def axis(name):
    if name in ("hubert", "wav2vec2", "aves"):
        return Axis(200, 320, 400)
    if name == "dasheng":
        # Centred STFT at 0, 160, ..., 480 for the first patch.
        return Axis(240, 640, 480)
    if name in ("beats", "oceanbeats", "ssast_patch", "ssast_frame"):
        patch = 2 if name == "ssast_frame" else 16
        width = 400 + (patch - 1) * 160
        return Axis(width // 2, patch * 160, width)
    raise ValueError(name)


def valid_mask(centers, first, stop):
    """One mask per signal. Fall back to the nearest centre only for empty clips."""
    mask = (centers[None] >= first[:, None]) & (centers[None] < stop[:, None])
    empty = ~mask.any(1)
    distance = (2 * centers[None] - first[:, None] - stop[:, None]).abs()
    mask = mask | (empty[:, None] & (distance.argmin(1)[:, None] ==
                                    torch.arange(len(centers), device=centers.device)))
    return mask, empty


def load_tensors(path):
    return torch.load(path, map_location="cpu", weights_only=True)


def substate(state, prefix):
    return {k[len(prefix):]: v for k, v in state.items() if k.startswith(prefix)}


def check_files(root, name):
    """Use relative bundle paths. Validate all upstream code before importing."""
    meta = read(root / "weights" / name / "model.json")
    from .assets import validate
    validate(name,meta)
    for f in meta["files"]:
        path = (root / f["path"]).resolve()
        if (path != (root/"weights"/name/path.name).absolute() or path.stat().st_size != f["size"]
                or sha256(path) != f["sha256"]):
            raise IOError("model receipt mismatch " + path.name)
    return {Path(f["path"]).name: f["sha256"] for f in meta["files"]}


class Fbank(nn.Module):
    """Native Kaldi fbank. Join at shift multiples, discard every crossing frame."""
    def __init__(self, beats):
        super().__init__()
        self.beats = beats

    def forward(self, x):
        from torchaudio.compliance import kaldi
        n = x.shape[1]
        step = 160
        width = (n - 400) // step + 1
        pitch = (n + step-1) // step
        source = x * 32768 if self.beats else x - x.mean(-1, keepdim=True)
        joined = F.pad(source, (0, pitch*step-n)).reshape(1, -1)
        feats = kaldi.fbank(joined, num_mel_bins=128, sample_frequency=16000,
                            frame_length=25, frame_shift=10, dither=0., snip_edges=True,
                            use_energy=False, htk_compat=not self.beats,
                            window_type="povey" if self.beats else "hanning")
        indexes = (torch.arange(len(x), device=x.device)[:, None] * pitch
                   + torch.arange(width, device=x.device)[None])
        y = feats[indexes]
        if self.beats:
            return (y - 15.41663) / (2 * 6.55582)
        return (y + 4.2677393) / (2 * 4.5689974)

    def reference(self, x):
        from torchaudio.compliance import kaldi
        if self.beats:
            y = kaldi.fbank(x[None] * 32768, num_mel_bins=128, sample_frequency=16000,
                            frame_length=25, frame_shift=10)
            return (y - 15.41663) / (2 * 6.55582)
        y = kaldi.fbank((x - x.mean())[None], htk_compat=True, sample_frequency=16000,
                        use_energy=False, window_type="hanning", num_mel_bins=128,
                        dither=0., frame_shift=10)
        return (y + 4.2677393) / (2 * 4.5689974)


class SSAST(nn.Module):
    """Load only the pretraining encoder, keep the native non-overlapping patch grid."""
    def __init__(self, path, frame):
        super().__init__()
        from timm.models.vision_transformer import Block
        state = substate(load_tensors(path), "module.v.")
        shape = (128, 2) if frame else (16, 16)
        self.proj = nn.Conv2d(1, 768, shape, stride=shape)
        self.proj.load_state_dict(substate(state, "patch_embed.proj."))
        self.nfreq = 128 // shape[0]
        self.blocks = nn.ModuleList(Block(768, 12, qkv_bias=True, norm_layer=partial(
            nn.LayerNorm, eps=1e-6)) for _ in range(12))
        self.blocks.load_state_dict(substate(state, "blocks."))
        self.register_buffer("special", torch.cat((state["cls_token"], state["dist_token"]), 1))
        self.register_buffer("pos", state["pos_embed"])
        self.fbank = Fbank(False)

    def forward(self, x):
        tokens = self.proj(self.fbank(x).transpose(1, 2).unsqueeze(1))
        b, d, f, t = tokens.shape
        if f != self.nfreq:
            raise ValueError("SSAST patch order")
        positions = self.pos[:, 2:].view(1, f, -1, d)
        start = positions.shape[2] // 2 - t // 2
        if start < 0 or start+t > positions.shape[2]:
            raise ValueError("exceeds pretrained duration")
        pos = positions[:, :, start:start+t].reshape(1, f*t, d)
        y = tokens.flatten(2).transpose(1, 2) + pos
        y = torch.cat(((self.special + self.pos[:, :2]).expand(b, -1, -1), y), 1)
        for block in self.blocks:
            y = block(y)
        return y


class Frozen(nn.Module):
    """Frozen forward with synchronized layer hooks. Outputs have order [B,L,T,D]."""
    def __init__(self, root, name):
        super().__init__()
        import torchaudio as ta
        root = Path(root)
        self.name = name
        self.axis = axis(name)
        self.checksums = check_files(root, name)
        path = root / "weights" / name
        self.captured = {}
        if name in ("hubert", "wav2vec2"):
            from transformers import HubertConfig, HubertModel, Wav2Vec2Config, Wav2Vec2Model
            cfg, model = ((HubertConfig, HubertModel) if name == "hubert"
                          else (Wav2Vec2Config, Wav2Vec2Model))
            self.net = model(cfg.from_json_file(str(path / "config.json")))
            state = load_tensors(path / "pytorch_model.bin")
            if name == "wav2vec2":
                state = substate(state, "wav2vec2.")
            self.net.load_state_dict(state)
            prep = read(path / "preprocessor_config.json")
            if not prep["do_normalize"] or prep["return_attention_mask"]:
                raise ValueError("unexpected waveform frontend")
            layers = self.net.encoder.layers
        elif name == "aves":
            opts = read(next(path.glob("*model_config.json")))
            opts.setdefault("aux_num_out", None)
            self.net = ta.models.wav2vec2_model(**opts)
            self.net.load_state_dict(load_tensors(next(path.glob("*.pt"))))
            layers = self.net.encoder.transformer.layers
        elif name in ("beats", "oceanbeats"):
            if name != "beats":
                self.beats_code = check_files(root, "beats")
            sys.path.insert(0, str(root / "weights" / "beats"))
            try:
                from BEATs import BEATs, BEATsConfig
            finally:
                sys.path.pop(0)
            checkpoint = load_tensors(next(path.glob("*.pt")))
            self.net = BEATs(BEATsConfig(checkpoint["cfg"]))
            self.net.load_state_dict(checkpoint["model"])
            if self.net.predictor is not None:
                raise ValueError("expected pretraining weights")
            self.fbank = Fbank(True)
            layers = self.net.encoder.layers
        elif name.startswith("ssast_"):
            self.net = SSAST(next(path.glob("*.pth")), name == "ssast_frame")
            layers = self.net.blocks
        elif name == "dasheng":
            from safetensors.torch import load_file
            sys.path.insert(0, str(root))
            try:
                from weights.dasheng.modeling_dasheng import DashengModel, DashengConfig
            finally:
                sys.path.pop(0)
            self.net = DashengModel(DashengConfig.from_json_file(str(path / "config.json")))
            self.net.load_state_dict(load_file(str(path / "model.safetensors")))
            self.mel = nn.Sequential(ta.transforms.MelSpectrogram(
                sample_rate=16000, n_fft=512, win_length=512, hop_length=160,
                n_mels=64, f_min=0, f_max=8000, center=True),
                ta.transforms.AmplitudeToDB(top_db=120))
            layers = self.net.encoder.blocks
        else:
            raise ValueError(name)
        if len(layers) != 12:
            raise ValueError("unregistered number of layers")
        self.eval().requires_grad_(False)
        for k in DEPTHS:
            layers[k - 1].register_forward_hook(partial(self.capture, k))

    def capture(self, layer, module, inputs, output):
        y = output[0] if isinstance(output, tuple) else output
        if self.name in ("beats", "oceanbeats"):
            y = y.transpose(0, 1)
            y = y.reshape(y.shape[0], -1, 8, y.shape[2]).mean(2)
        elif self.name.startswith("ssast_"):
            y = y[:, 2:].reshape(y.shape[0], self.net.nfreq, -1, y.shape[2]).mean(1)
        elif self.name == "dasheng" and self.net.encoder.pooling == "token":
            y = y[:, 1:]
        self.captured[layer] = y

    def beats_forward(self, x):
        net = self.net
        patches = net.patch_embedding(self.fbank(x).unsqueeze(1))
        if patches.shape[-1] != 8:
            raise ValueError("BEATs frequency tokens")
        y = net.layer_norm(patches.flatten(2).transpose(1, 2))
        if net.post_extract_proj is not None:
            y = net.post_extract_proj(y)
        return net.encoder(net.dropout_input(y), padding_mask=None)

    @torch.no_grad()
    def forward(self, x, first=None, stop=None):
        if self.training or x.ndim != 2 or x.dtype != torch.float32:
            raise ValueError("expected frozen model and mono float32 batches")
        self.captured.clear()
        if self.name in ("hubert", "wav2vec2"):
            # Normalize real audio, then zero-pad. No attention mask in these processors.
            samples = torch.arange(x.shape[1], device=x.device)
            if first is None:
                first = torch.zeros(len(x), device=x.device, dtype=torch.long)
            if stop is None:
                stop = torch.full_like(first, x.shape[1])
            keep = (samples[None] >= first[:, None]) & (samples[None] < stop[:, None])
            count = (stop - first)[:, None].clamp_min(1)
            x = (x - (x * keep).sum(1, keepdim=True) / count) * keep
            x = x * torch.rsqrt(x.square().sum(1, keepdim=True) / count + 1e-7)
            self.net(x)
        elif self.name == "aves":
            self.net.extract_features(x)
        elif self.name in ("beats", "oceanbeats"):
            self.beats_forward(x)
        elif self.name == "dasheng":
            # 4-D input for independent top_db clipping within each example.
            self.net.encoder(self.mel(x[:, None]))
        else:
            self.net(x)
        features = torch.stack([self.captured[k] for k in DEPTHS], 1)
        self.captured.clear()
        if features.shape != (len(x), len(DEPTHS), len(self.axis.centers(x.shape[1])), 768):
            raise ValueError(f"wrong time geometry {self.name} {features.shape}")
        return features
