"""Synthetic checks for the common input grid, arm bindings and partial roster."""

import json

import numpy as np
import pytest

from mmb.io import sha256
from mmb.v4.student_probes import on_grid


def test_input_grid_uses_real_samples_only():
    x = np.arange(50000, dtype="f4") / 50000
    a, n = on_grid(x, 5, 1500)
    b, m = on_grid(x[5:1505], 0, 1500)
    assert n == m == 3000 and a.shape == (96000,)
    assert np.array_equal(a, b) and not a[3000:].any()
    assert np.array_equal(on_grid(x, 0, len(x))[0], on_grid(x[:48000], 0, 48000)[0])
    for pos, length in [(-1, 1), (0, 0), (50, 50000), (50000, 1)]:
        with pytest.raises(ValueError):
            on_grid(x, pos, length)


def test_primary_coverage_explicit():
    from mmb.v4.secondary import PRIMARY, REPLICATES, require_roster

    assert set(require_roster(PRIMARY, False, True)) == REPLICATES
    assert not require_roster(PRIMARY | REPLICATES, True, False)
    for cases, full, primary in [
        (PRIMARY, True, False),
        (PRIMARY - {"B"}, False, True),
        (PRIMARY | {"A29"}, False, True),
        (PRIMARY, True, True),
    ]:
        with pytest.raises(ValueError):
            require_roster(cases, full, primary)


def test_checkpoint_binding(tmp_path):
    from mmb.v4.secondary import common_proof

    def put(path, data):
        dest = tmp_path / path
        dest.parent.mkdir(exist_ok=True, parents=True)
        dest.write_text(json.dumps(data), encoding="utf8")
        return sha256(dest)

    s = put("species/P8_D8/receipt.json", dict(checkpoint="a", features_sha="audio"))
    w = put("whistle/a_uniform/receipt.json", dict(checkpoint="a"))
    put("verified.json", dict(arm="A", checkpoint="a", species=s, whistle=w))
    for split in ("linked", "pcm_f32"):
        put("P8_D8/" + split + "/scores.json", dict(hashes=dict(features="audio")))
    put("whistle_summary.json", dict(a_uniform=dict(evidence=w)))
    row = dict(common=tmp_path, species=tmp_path, whistle=tmp_path)
    assert common_proof("A", "P8_D8", row, "a")["whistle"] == w
    with pytest.raises(ValueError):
        common_proof("A", "P8_D8", row, "b")
    put("whistle_summary.json", dict(a_uniform=dict(evidence="different")))
    with pytest.raises(ValueError):
        common_proof("A", "P8_D8", row, "a")
