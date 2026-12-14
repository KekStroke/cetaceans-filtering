"""Opt-in forward-only, two-pass BF16 attention for the frozen teacher.

The student and all gradient computations use the reference implementation.
Same scaled bf16 Q, bf16 dot outputs, FP32 additive biases and normalized
softmax, bf16 probabilities and values. FP32 reduction order and ALiBi multiplication order can differ.
The learned multiplicative scales remain per head. The fused path requires
a linear symmetric bias and validates it against the unfused calculation.
"""
import torch
import triton
import triton.language as tl


@triton.jit
def _teacher(Q, K, V, Bias, Output, q0, q1, q2, b0, b1, b2,
             N: tl.constexpr, H: tl.constexpr, M: tl.constexpr, L: tl.constexpr):
    batch = tl.program_id(1) // H
    head = tl.program_id(1) % H
    rows = tl.program_id(0)*M + tl.arange(0, M)
    dim = tl.arange(0, 64)
    cols = tl.arange(0, L)
    base = batch*q0 + head*q1
    ab = Bias + batch*b0 + head*b1
    q = tl.load(Q + base + rows[:, None]*q2 + dim[None, :], rows[:, None] < N, other=0.)
    k = K + base + cols[None, :]*q2 + dim[:, None]
    v = V + base + cols[:, None]*q2 + dim[None, :]
    slope = tl.load(ab + 1)
    prev = tl.full((M,), -float("inf"), tl.float32)
    denom = tl.zeros((M,), tl.float32)
    # Keep the normalizer in fp32. The second pass rounds probabilities
    # after normalization, as in AltAttention.forward.
    for offset in range(0, N, L):
        inside = offset + cols < N
        kt = tl.load(k + offset*q2, inside[None, :], other=0.)
        diff = tl.abs(rows[:, None]-offset-cols[None, :])
        bias = slope * diff.to(tl.float32)
        scores = tl.dot(q, kt).to(tl.bfloat16).to(tl.float32) + bias
        scores = tl.where(inside[None, :], scores, -float("inf"))
        high = tl.maximum(prev, tl.max(scores, 1))
        denom = tl.exp(prev-high)*denom + tl.sum(tl.exp(scores-high[:, None]), 1)
        prev = high
    inv = 1. / denom
    result = tl.zeros((M, 64), tl.float32)
    for offset in range(0, N, L):
        inside = offset + cols < N
        kt = tl.load(k + offset*q2, inside[None, :], other=0.)
        diff = tl.abs(rows[:, None]-offset-cols[None, :])
        bias = slope * diff.to(tl.float32)
        scores = tl.dot(q, kt).to(tl.bfloat16).to(tl.float32) + bias
        scores = tl.where(inside[None, :], scores, -float("inf"))
        prob = (tl.exp(scores - prev[:, None]) * inv[:, None]).to(tl.bfloat16)
        weights = tl.load(v + offset*q2, inside[:, None], other=0.)
        result += tl.dot(prob, weights)
    dst = Output + (batch*N + rows[:, None])*H*64 + head*64 + dim[None, :]
    tl.store(dst, result.to(tl.bfloat16), rows[:, None] < N)


def fused(q, k, v, bias, m=64, n=64, warps=4):
    b, h, length, d = q.shape
    if (torch.is_grad_enabled() or q.dtype != torch.bfloat16 or d != 64 or
            not q.is_cuda or q.stride(-1) != 1 or bias.dtype != torch.float32 or
            bias.shape != (b, h, length, length) or bias.stride(-1) != 1 or
            any(a.shape != q.shape or a.stride() != q.stride() or a.dtype != q.dtype for a in (k, v))):
        raise ValueError("unsupported teacher input")
    output = torch.empty((b, length, h, d), device=q.device, dtype=q.dtype)
    _teacher[(triton.cdiv(length, m), h*b)](q, k, v, bias, output, *q.stride()[:3], *bias.stride()[:3],
                                             length, h, m, n, num_warps=warps, num_stages=2)
    return output.transpose(1, 2)

def attention(layer, x, padding_mask=None, alibi_bias=None, position_ids=None):
    if layer.training or torch.is_grad_enabled() or layer.use_rope or layer.cosine_attention or layer.gate_proj is not None:
        raise ValueError("fast path only valid for the unmasked frozen teacher")
    b, n, d = x.shape
    if padding_mask is not None and bool(padding_mask.any()):
        raise ValueError("teacher input contains invalid samples")
    if alibi_bias is None or n not in layer._mmb_lengths or position_ids is not None:
        raise ValueError("unsupported context length or bias")
    q, k, v = layer.qkv(x).reshape(b, n, 3, layer.num_heads, d//layer.num_heads).permute(2, 0, 3, 1, 4).unbind(0)
    # Preserve the common interleaved Q/K/V strides.
    q.mul_(layer.scale)
    output = fused(q, k, v, alibi_bias)
    if not layer._checked:
        # Full equality to the symmetric distance lookup is a precondition.
        index = torch.arange(n, device=q.device)
        if not torch.equal(alibi_bias, alibi_bias[:, :, 0, (index[None, :]-index[:, None]).abs()]):
            raise ValueError("teacher bias is not a function of absolute lag")
        lags = alibi_bias[:, :, 0, :]
        if not torch.allclose(lags, lags[:, :, 1:2]*index, rtol=4e-7, atol=1e-8):
            raise ValueError("nonlinear ALiBi lag")
        reference = ((q@k.transpose(-2,-1)).float()+alibi_bias).softmax(-1).to(q.dtype)@v
        rel = (output.float()-reference.float()).norm()/reference.float().norm()
        if not rel < .001:
            raise ValueError(f"teacher difference {rel.item()}")
        layer._checked = True
        if not torch.distributed.is_initialized() or torch.distributed.get_rank()==0:
            from .io import log
            log("teacher_parity", layer=layer._index, n=n, rel=rel.item())
    out = output.transpose(1, 2).reshape(b, n, d)
    return layer.proj_drop(layer.proj(out))


def accelerate(teacher, lengths=(2000,)):
    if hasattr(teacher, "_frozen_layers"):
        return
    from animal2vec.nn.modalities.modules import AltAttention
    found = []
    for layer in teacher.modules():
        if isinstance(layer, AltAttention):
            if layer.training:
                raise ValueError("teacher eval required")
            layer._checked = False
            layer._index = len(found)
            layer._mmb_lengths = lengths
            layer._mmb_teacher = True
            found.append(layer)
    if len(found) != 24:
        raise ValueError(f"teacher attention layer count {len(found)}")
    teacher._frozen_layers = len(found)
