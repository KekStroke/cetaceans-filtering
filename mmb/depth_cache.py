"""Float32 scratch storage with one active accelerator slot.

Each depth has exactly one location. Changing the active depth exchanges it
with the requested slot, in bounded chunks. Callers release the previous
training bank before selecting again. Calibration may revisit any depth.
"""
from __future__ import annotations

import math
import os
from pathlib import Path

import numpy as np
import torch

from .io import log, reserve


def cgroup_budget():
    root = Path("/sys/fs/cgroup")
    for limit, used in (("memory.max","memory.current"),
                        ("memory/memory.limit_in_bytes","memory/memory.usage_in_bytes")):
        try:
            cap = int((root/limit).read_text(encoding="ascii"))
            current = int((root/used).read_text(encoding="ascii"))
        except (OSError, ValueError):
            continue
        if 0 < cap < 2**60:
            return cap, current
    return 0, 0


class DepthCache:
    def __init__(self, folder, shape, device, host=None):
        self.shape = tuple(shape)
        depth, blocks, width, hidden = self.shape
        if depth != 4 or min(self.shape) <= 0:
            raise ValueError("four non-empty depths required")
        self.capacity = math.prod(self.shape[1:])*4
        cap, current = cgroup_budget()
        if host is None:
            host = int(cap-current >= self.capacity+28*2**30)
        if host not in (0,1):
            raise ValueError("expected at most one host depth")
        self.disk_bytes = self.capacity*(3-host)
        reserve(folder, self.disk_bytes)
        log("cache_layout", device_bytes=self.capacity, host_bytes=self.capacity*host,
            disk_bytes=self.disk_bytes, cgroup_limit=cap, cgroup_current=current)
        self.active = torch.empty((blocks,1,width,hidden), dtype=torch.float32, device=device)
        self.depth = self.count = 0
        self.ready = False
        self.slots = {i:(torch.empty(self.shape[1:], dtype=torch.float32, device="cpu") if i <= host
                         else (folder/f"slot{i}.f32").open("x+b", buffering=0)) for i in range(1,4)}

    @staticmethod
    def _sync(slot):
        if isinstance(slot, torch.Tensor):
            return
        getattr(os, "fdatasync", os.fsync)(slot.fileno())
        if hasattr(os, "posix_fadvise"):
            os.posix_fadvise(slot.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)

    @staticmethod
    def _store(slot, index, data):
        if isinstance(slot, torch.Tensor):
            slot[index:index+len(data)].copy_(data)
        else:
            flat = memoryview(data.numpy()).cast("B")
            slot.seek(index*(len(flat)//len(data)))
            if slot.write(flat) != len(flat):
                raise OSError("short scratch write")

    @torch.no_grad()
    def append(self, source):
        if self.ready or self.count+len(source) > self.shape[1] or not len(source):
            raise ValueError("source outside cache")
        x = source.transpose(0,1).contiguous().to(device="cpu",dtype=torch.float32)
        if x.shape != (self.shape[0], len(source), *self.shape[2:]):
            raise ValueError("wrong depth shape")
        self.active[self.count:self.count+len(source),0].copy_(x[0])
        for i, slot in self.slots.items():
            self._store(slot, self.count, x[i])
            if self.count//128 != (self.count+len(source))//128:
                self._sync(slot)
        self.count += len(source)

    def finish(self):
        if self.count != self.shape[1]:
            raise ValueError("incomplete source cache")
        for slot in self.slots.values():
            self._sync(slot)
            if not isinstance(slot, torch.Tensor) and os.fstat(slot.fileno()).st_size != self.capacity:
                raise ValueError("truncated scratch file")
        self.ready = True

    @torch.no_grad()
    def select(self, depth, chunk=32):
        if not self.ready or depth not in range(4) or chunk < 1:
            raise ValueError("invalid depth selection")
        if depth == self.depth:
            return self.active
        slot = self.slots[depth]
        for j in range(0, self.count, chunk):
            current = self.active[j:j+chunk,0]
            if isinstance(slot, torch.Tensor):
                requested = slot[j:j+len(current)]
            else:
                size = current.numel()*4
                slot.seek(j*(size//len(current)))
                raw = np.empty(tuple(current.shape), dtype=np.float32)
                if slot.readinto(raw) != size:
                    raise OSError("short scratch read")
                requested = torch.from_numpy(raw)
            previous = current.to(device="cpu", copy=True)
            current.copy_(requested)
            self._store(slot, j, previous)
            if j//256 != (j+len(current))//256:
                self._sync(slot)
        self._sync(slot)
        self.slots[self.depth] = self.slots.pop(depth)
        self.depth = depth
        return self.active

    def close(self):
        for slot in self.slots.values():
            if not isinstance(slot, torch.Tensor):
                slot.close()
        self.slots.clear()
        self.active = None
        self.ready = False
