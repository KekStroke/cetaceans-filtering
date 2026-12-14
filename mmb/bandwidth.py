from math import gcd
import numpy as np
from scipy.signal import resample_poly

def convert(x, src, dst):
    x = np.asarray(x, dtype=np.float32)
    if src == dst:
        return x
    d = gcd(src, dst)
    return resample_poly(x, dst // d, src // d,
                         window=("kaiser", 8.6), padtype="constant")

def band_view(master, master_hz, rate, eligible_max_hz):
    if rate not in (8000, 16000, 32000):
        raise ValueError("unsupported experimental rate")
    if rate > min(master_hz, eligible_max_hz):
        raise ValueError("unsupported by this source")
    physical_view = convert(master, master_hz, rate)
    model_frames = (len(master) * 32000 + master_hz - 1) // master_hz
    return convert(physical_view, rate, 32000)[:model_frames]
