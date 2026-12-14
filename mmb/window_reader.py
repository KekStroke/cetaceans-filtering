import numpy as np
import soundfile as sf

from .bandwidth import band_view


def read_ssl_window(row, rate):
    origin = int(row["block_start_sample_32k"])
    start = int(row["start_sample_32k"]) - origin
    end = start + 80000
    if origin < 0 or origin % 4 or row["n_samples_32k"] != 80000:
        raise ValueError(row["window_id"])
    if row["master_hz"] != 32000 or row["eligible_max_hz"] != 32000:
        raise ValueError("SSL requires a verified 32 kHz master")
    with sf.SoundFile(row["master_path"]) as stream:
        if stream.channels != 1 or stream.samplerate != 32000:
            raise ValueError(row["master_path"])
        parent_len = int(row["parent_n_samples_32k"])
        if origin + len(stream) > parent_len or start < 0 or end > len(stream):
            raise ValueError(row["window_id"])
        left = max(0, (start - 512) // 4 * 4)
        right = min(len(stream), end + 512)
        if (origin and start - left < 512) or (origin + right < parent_len and right - end < 512):
            raise ValueError("incomplete context at an internal block boundary")
        stream.seek(left)
        x = stream.read(right - left, dtype="float32")
    y = band_view(x, 32000, rate, 32000)[start - left:end - left]
    if y.shape != (80000,) or not np.isfinite(y).all():
        raise ValueError(row["window_id"])
    return np.ascontiguousarray(y)
