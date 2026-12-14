"""Construct paired context controls for independently verified donor intervals.

All times are indices on the continuous 16 kHz signal after resampling.
A caller must supply verified intervals plus flags for any reflectors,
dropouts, saturation and interfering transients. Point data have no donors.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .io import key

MS = 16
NS = 62500
FADE = 5*MS
GUARD = 25*MS
CHUNK = 80*MS


@dataclass(frozen=True)
class Scene:
    wav: str
    channel: int
    first: int
    stop: int
    center: int
    toa_ns: tuple
    covered: tuple
    artifacts: tuple

    @property
    def support(self):
        # Include the full physical extent of all sixteen 25 ms fbank frames.
        return self.center-1400, self.center+1400

    def digest(self, side, pos, *insert):
        return key("MMB23",self.wav,self.channel,(self.center-1280)*NS,(self.center+1280)*NS,
                   side,pos*NS,*insert)

    def candidates(self, size, length):
        """A donor can use only fully observed samples in this channel."""
        left, right = self.support
        if not (0 <= self.first <= left-GUARD and right+GUARD <= self.stop <= size):
            return np.empty(0,dtype=int)
        hits = np.asarray(self.toa_ns,dtype=np.int64)
        in_cell = np.count_nonzero((hits >= (self.center-1280)*NS) & (hits < (self.center+1280)*NS))
        nearby = np.count_nonzero((hits >= (left-GUARD)*NS) & (hits < (right+GUARD)*NS))
        if in_cell != 1 or nearby != 1:
            return np.empty(0,dtype=int)
        if not any(a <= left-GUARD and b >= right+GUARD for a,b in self.covered):
            return np.empty(0,dtype=int)
        good = np.zeros(size,dtype=bool)
        for a,b in self.covered:
            if not 0 <= a < b <= size:
                raise ValueError("unverified coverage")
            good[a:b] = True
        for a,b in self.artifacts:
            if not 0 <= a < b <= size:
                raise ValueError("invalid exclusion")
            good[a:b] = False
        good[left-GUARD:right+GUARD] = False
        for t in self.toa_ns:
            if not 0 <= t < size*NS:
                raise ValueError("click outside recording")
            good[max(0,t//NS-20*MS):t//NS+20*MS+1] = False
        # Work with contiguous runs so a donor cannot jump across an excluded sample.
        edges = np.flatnonzero(np.diff(good,prepend=False,append=False))
        starts = [np.arange((a+MS-1)//MS*MS, b-length+1, MS,dtype=np.int64)
                  for a,b in edges.reshape(-1,2) if b-a >= length]
        return np.concatenate(starts) if starts else np.empty(0,dtype=int)


def splice(original, left, right, lpad, rpad):
    """The first 20 ms are identical in the two interventions, including the fade."""
    x = np.asarray(original)
    if not (x.ndim == 1 and np.issubdtype(x.dtype,np.floating) and
            GUARD <= left < right <= len(x)-GUARD and len(lpad)==left and len(rpad)==len(x)-right):
        raise ValueError("invalid splice")
    if not all(np.isfinite(a).all() for a in (x,lpad,rpad)):
        raise ValueError("nonfinite PCM")
    changed, seam = x.copy(), x.copy()
    ramp = ((1.-np.cos(np.linspace(0.,np.pi,FADE)))/2.).astype(x.dtype)
    for region, donor in ((slice(left-1,None,-1),lpad[::-1]), (slice(right,None),rpad)):
        mix = changed[region]
        control = seam[region]
        mix[:] = donor
        # x + w*(d-x) preserves exact zeros and unchanged PCM.
        mix[:FADE] = x[region][:FADE]+ramp*(donor[:FADE]-x[region][:FADE])
        control[:20*MS] = mix[:20*MS]
        tail = slice(20*MS,GUARD)
        control[tail] = x[region][tail]+ramp[::-1]*(mix[tail]-x[region][tail])
    for result in (changed,seam):
        if result[left:right].tobytes() != x[left:right].tobytes():
            raise ValueError("inside protected support")
    return x.copy(),changed,seam


def donors(scene, x, side, need, composite=False):
    if side not in ("left","right"):
        raise ValueError(side)
    options = scene.candidates(len(x),CHUNK if composite else need)
    if not len(options):
        return None
    if not composite:
        first = min(map(int,options),key=lambda p:(scene.digest(side,p),p))
        return x[first:first+need],[first]
    chunks = []
    occupied = np.zeros(len(x),dtype=bool)
    for p in sorted(map(int,options),key=lambda p:(scene.digest(side,p),p)):
        if not occupied[p:p+CHUNK].any():
            chunks.append(p)
            occupied[p:p+CHUNK] = True
    if len(chunks)<2:
        return None
    picked = []
    wave = np.empty(0,dtype=x.dtype)
    ramp = ((1.-np.cos(np.linspace(0.,np.pi,FADE)))/2.).astype(x.dtype)
    while len(wave)<need:
        p = min((i for i in chunks if not picked or i != picked[-1]),
                key=lambda i:(scene.digest(side,i,len(picked)),i))
        part = x[p:p+CHUNK]
        if picked:
            wave[-FADE:] += ramp*(part[:FADE]-wave[-FADE:])
            part = part[FADE:]
        wave = np.concatenate((wave,part))
        picked.append(p)
    return wave[:need],picked


def triple(scene,x,composite=False):
    if x.ndim != 1:
        raise ValueError("one recording, one physical channel")
    l0,r0 = scene.support
    ls, rs = l0-scene.first,scene.stop-r0
    if min(ls,rs)<GUARD:
        return None
    a = donors(scene,x,"left",ls,composite)
    b = donors(scene,x,"right",rs,composite)
    if a is None or b is None:
        return None
    arrays = splice(x[scene.first:scene.stop],ls,r0-scene.first,a[0],b[0])
    return arrays, dict(left=a[1],right=b[1],support=[l0,r0],composite=composite)


def validate_fbank(features, patch):
    """Features must be computed with the frozen original scaling and dither."""
    steps = slice(patch*16,(patch+1)*16)
    if features.ndim != 3 or features.shape[0]!=3 or len(features[0,steps])!=16:
        raise ValueError("missing fbank triplet")
    if not all(np.allclose(a[steps],features[0,steps],atol=1e-5,rtol=1e-5) for a in features[1:]):
        raise ValueError("protected fbank mismatch")
