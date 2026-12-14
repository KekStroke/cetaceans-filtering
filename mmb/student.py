"""Strict student-only restore, convolutional clock and frozen block probes."""
from __future__ import annotations

import torch
from torch.nn import functional as F

from .io import log, sha256

DEPTHS = (4, 8, 12, 16)


def geometry(model):
    """Twice the nominal sample index of the first centre, and the frame stride."""
    from animal2vec.nn.sinc import SincConv
    from animal2vec.nn.utils import ConvFeatureExtractionModel
    front, = (m for m in model.modules() if isinstance(m, ConvFeatureExtractionModel))
    convs = []
    shift2, stride = 0, 1
    for block in front.conv_layers:
        layer, = [m for m in block.modules() if isinstance(m, (torch.nn.Conv1d, SincConv))]
        if isinstance(layer, SincConv):
            if layer.padding != "same" or layer.stride != 1 or layer.kernel_size % 2 == 0:
                raise ValueError("unrecognized SincNet geometry")
            k, s, p = layer.kernel_size, 1, layer.kernel_size//2
        else:
            k, s = layer.kernel_size[0], layer.stride[0]
            p = getattr(layer, "same_padding", layer.padding)[0]
            if layer.dilation[0] != 1:
                raise ValueError("unexpected dilation")
        convs.append((int(k), int(s), int(p)))
        shift2 += stride * (k - 1 - 2*p)
        stride *= s
    if stride != 40:
        raise ValueError("unexpected frame stride")
    return dict(center2=int(shift2), stride=int(stride), convs=convs)


def mask_on_centres(lengths, frames, clock, first=None):
    if first is None:
        first = torch.zeros_like(lengths)
    samples2 = torch.arange(frames, device=lengths.device) * (clock["stride"]*2) + clock["center2"]
    valid = (samples2 >= 2*first[:,None]) & (samples2[None,:] < (first+lengths)[:,None]*2)
    empty = ~valid.any(1)
    if empty.any():
        idx = (samples2[None, :]-(2*first+lengths)[empty, None]).abs().argmin(1)
        valid[empty, idx] = True
    return valid, empty


def file_state(path, expected, digest=None):
    """Read only checkpoints produced by the authorized training pipeline."""
    from animal2vec.torch2_compat import apply_torch2_fairseq_compat
    apply_torch2_fairseq_compat()
    from animal2vec.nn import Modality
    from animal2vec.nn.data2vec2 import Data2VecMultiModel
    from omegaconf import OmegaConf

    h = sha256(path)
    if digest is not None and h != digest:
        raise ValueError("checkpoint hash mismatch")
    data = torch.load(path, map_location="cpu", weights_only=False)
    if data["optimizer_history"][-1]["num_updates"] != expected or not data["model"].get("_ema"):
        raise ValueError("wrong step or missing teacher state")
    cfg = OmegaConf.create(data["cfg"])
    if not cfg.task.normalize or cfg.task.sample_rate != 32000 or cfg.model.depth != 16:
        raise ValueError("unrecognized source model")
    # Fairseq stores Enum names in unstructured checkpoint dictionaries.
    if str(cfg.model.modalities.audio.type).split(".")[-1] != "AUDIO":
        raise ValueError("unexpected modality")
    cfg.model.modalities.audio.type = Modality.AUDIO
    cfg.model.supported_modality = Modality.AUDIO
    weights = data["model"]
    weights.pop("_ema")
    del data
    student = Data2VecMultiModel(cfg.model, [Modality.AUDIO], skip_ema=True)
    torch.nn.Module.load_state_dict(student, weights, strict=True)
    student.remove_pretraining_modules()
    student.requires_grad_(False)
    student.eval()
    return student, h, Modality.AUDIO


class Student:
    """The same real-input mask is applied to every requested block."""
    def __init__(self, path, expected, device="cuda:0", digest=None, fast=False):
        self.model, self.digest, self.mode = file_state(path, expected, digest)
        self.clock = geometry(self.model)
        self.device = torch.device(device)
        self.model.to(self.device)
        self.selected = {}
        self.fast = fast
        self.size = None
        self.encoder = self.model.modality_encoders[self.mode.name]
        self.extra = self.encoder.modality_cfg.num_extra_tokens
        if self.extra:
            raise ValueError("unexpected non-audio tokens")
        if fast:
            from .teacher import accelerate
            self.model.bfloat16()
            accelerate(self.model, (2000, 8000))
        for n in DEPTHS:
            self.model.blocks[n-1].register_forward_hook(self.capture(n))
        self.encoder.convert_padding_mask = self.convert_mask
        log("student", update=expected, device=device, digest=self.digest, clock=self.clock, extra=self.extra)

    def capture(self, depth):
        def hook(module, args, result):
            self.selected[depth] = result[0]
        return hook

    def convert_mask(self, x, padding_mask):
        real = (~padding_mask).long()
        valid, _ = mask_on_centres(real.sum(1), x.shape[1], self.clock, real.argmax(1))
        return ~valid

    @torch.inference_mode()
    def features(self, x, lengths=None, first=None):
        """Return B x T x depths x width. Apply the upstream per-record normalization."""
        a = torch.as_tensor(x, device=self.device, dtype=torch.float32)
        if a.ndim != 2 or a.shape[1] % 40 != 0 or a.shape[1] < 800:
            raise ValueError("expected B x samples on the common grid")
        batch, n = a.shape
        if not torch.isfinite(a).all():
            raise ValueError("non-finite input")
        frames = n//40
        lengths = [n]*batch if lengths is None else list(map(int, lengths))
        if len(lengths) != batch or not all(0 < v <= n for v in lengths):
            raise ValueError("input lengths")
        offsets = [0]*batch if first is None else list(map(int,first))
        if len(offsets) != batch or any(k<0 or k+v>n for k,v in zip(offsets,lengths)):
            raise ValueError("invalid start on padded clock")
        # Separate fully observed and padded examples. A short neighbour
        # must not change the context mask on a complete waveform.
        if min(lengths) < n == max(lengths):
            order = sorted(range(batch), key=lambda i: lengths[i] < n)
            cut = lengths.count(n)
            indices = torch.tensor(order, device=self.device)
            parts = [self.features(a[indices[i:j]], [lengths[k] for k in order[i:j]],
                                   [offsets[k] for k in order[i:j]])
                     for i,j in ((0,cut),(cut,batch))]
            undo = torch.argsort(indices)
            return tuple(torch.cat(group).index_select(0,undo) for group in zip(*parts))
        lengths_gpu = torch.tensor(lengths, device=self.device)
        left = torch.tensor(offsets,device=self.device)
        valid, fallback = mask_on_centres(lengths_gpu, frames, self.clock,left)
        raw_mask = None
        if min(lengths) < n:
            t = torch.arange(n, device=self.device)[None, :]
            raw_mask = (t < left[:,None]) | (t >= (left+lengths_gpu)[:,None])
            a = torch.stack([F.pad(F.layer_norm(row[start:start+count], (count,)), (start, n-start-count))
                             for row, count, start in zip(a, lengths, offsets)])
        else:
            a = F.layer_norm(a, (n,))
        # The full context is used for complete windows, including a possible
        # last frame centred beyond the physical end. Pool only valid centres.
        if self.fast:
            if raw_mask is not None:
                raise ValueError("fused attention requires unpadded inputs")
            a = a.bfloat16()
        if self.size != n:
            self.model.alibi_biases.clear()
            self.size = n
        self.selected.clear()
        result = self.model.extract_features(a, mode=self.mode, padding_mask=raw_mask, mask=False)
        if (result["x"].shape != (batch, frames, 1024) or sorted(self.selected) != list(DEPTHS)
                or (raw_mask is not None and not torch.equal(result["padding_mask"], ~valid))):
            raise ValueError("output axes or centre mask")
        layers = torch.stack([self.selected[k] for k in DEPTHS], dim=2)
        self.selected.clear()
        if not torch.isfinite(layers).all():
            raise ValueError("non-finite hidden state")
        return layers, valid, fallback

    def pool(self, x, lengths=None, last=False, first=None):
        z, valid, fallback = self.features(x, lengths, first)
        if last:
            z = z[:, :, -1:]
        value = (z.float()*valid[:, :, None, None]).sum(1) / valid.sum(1)[:, None, None]
        return value.cpu().numpy(), valid.sum(1).cpu().tolist(), fallback.cpu().tolist()
