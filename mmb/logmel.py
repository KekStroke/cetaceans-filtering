"""Single-depth, fixed-grid mel control at the common sample rate."""
from __future__ import annotations

import numpy as np


def filters():
    """HTK triangle centres including the two boundary frequencies, no area scaling."""
    freq = np.arange(129, dtype=float)*125.
    edges = 700.*(10.**np.linspace(0., np.log10(1+16000/700.), 66)-1.)
    edges[-1] = 16000.
    rising = (freq[:,None]-edges[None,:-2])/np.diff(edges)[None,:-1]
    falling = (edges[None,2:]-freq[:,None])/np.diff(edges)[None,1:]
    return np.maximum(np.minimum(rising, falling), 0.).astype(np.float32)

def transform(x):
    """FP32 periodic Hann, 256 samples, valid FFT windows without centering."""
    from scipy.fft import rfft
    a = np.asarray(x,dtype=np.float32)
    window = np.hanning(257)[:-1].astype(np.float32)
    y = np.lib.stride_tricks.sliding_window_view(a, 256, axis=-1)[...,::40,:]
    power = np.abs(rfft(y*window, n=256, axis=-1, workers=1))**2
    return np.log(np.maximum(power@filters(),1e-10))


def pool(x):
    if not len(x):
        raise ValueError("empty clip")
    signals = np.zeros(96000, np.float32)
    n = min(len(x),len(signals))
    signals[:n] = x[:n]
    features = transform(signals)
    valid = max(1,min(len(features), (2*n-255+79)//80))
    return features[:valid].mean(axis=0,dtype=np.float64), n, valid, n < 128
