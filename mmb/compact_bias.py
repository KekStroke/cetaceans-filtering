"""Select time lags before applying the learned per-head scale.

The fixed symmetric bias is identical for all examples. Its scaled gradient
is reduced over the kept tokens instead of explicitly scattering gradients
onto a (batch x copies x heads x full length x full length) array.
"""
import torch

_CHECKED = set()


def kept_bias(table, kept):
    if table.shape[0] != 1 or table.shape[2] != table.shape[3] or table.requires_grad:
        raise ValueError("expected one fixed square distance table")
    positions = kept[..., 0]
    lag = (positions[:, :, None]-positions[:, None, :]).abs()
    out = table[0, :, 0, :][:, lag].permute(1, 0, 2, 3).contiguous()
    shape = (tuple(table.shape), tuple(kept.shape), table.device)
    if shape not in _CHECKED:
        ids = torch.arange(table.shape[2], device=table.device)
        if not torch.equal(table, table[:, :, 0, (ids[:, None]-ids[None, :]).abs()]):
            raise ValueError("bias is not symmetric in lag")
        for i, where in enumerate(positions):
            original = table[0].index_select(1, where).index_select(2, where)
            if not torch.equal(out[i], original):
                raise ValueError("kept distance mismatch")
        _CHECKED.add(shape)
    return out
