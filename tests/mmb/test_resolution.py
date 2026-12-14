import numpy as np
import pytest

from mmb.events import H
from mmb.resolution import Lattice, analyze, rounded, summarize_rerounding, thinning


def test_rounding_preserves_event_multiplicity_and_score():
    grid = Lattice(0, 40*H, np.arange(40, dtype=np.int64)*H, np.array([2,8,17], dtype=np.int64)*H)
    z = np.full(40, -1.)
    z[[2,8,17]] = [2.,5.,3.]
    m, raw = rounded(grid, z, 0, 50, grid.t[::16])
    assert raw["logits"].tolist() == [2.,5.,3.]
    assert raw["rounded_ns"].tolist() == [0,0,16*H]
    assert m["decisions"] == 3 and m["collisions"] == 1
    assert m["scores"]["2500000"]["fine"] == dict(tp=3, fp=0, fn=0)
    assert m["scores"]["2500000"]["rounded"] == dict(tp=2, fp=1, fn=1)
    records = [dict(group=g, tag="W3", seed=s, id=g, analysis=dict(round_16=m))
               for g in ("tape1", "tape2") for s in (5, 11, 23)]
    result = summarize_rerounding(records)
    assert result["difference"] == pytest.approx(1/3)
    assert result["interval"]["defined"] == 10000
    with pytest.raises(ValueError):
        summarize_rerounding(records[:-1])


def test_cropped_interval_uses_absolute_phase_and_earlier_tie():
    g = Lattice(3*H, 12*H, np.arange(3,12,dtype=np.int64)*H, np.array([5*H],dtype=np.int64))
    assert g.t[g.phase(4,0)].tolist() == [4*H, 8*H]
    assert g.t[g.phase(4,3)].tolist() == [3*H,7*H,11*H]
    z = np.array([-1., -1., 2., 1., -1., 0., -1., 1., -2.])
    report, raw = analyze(g, z, 0, 50, np.array([5*H+H//2,12*H]))
    assert raw["beats_offset_ns"].tolist() == [-H//2]
    assert report["round_16"]["excluded_ns"] == 9*H
    assert not report["round_16"]["included"]
    assert len([k for k in report if k.startswith("thin_")]) == 150
    assert sum(report["thin_128_"+str(k)]["included"] for k in range(128)) == 9


def test_thinning_recomputes_local_peaks_and_physical_suppression():
    t = np.arange(8, dtype=np.int64)*H
    grid = Lattice(0, 8*H, t, np.asarray([t[2]]))
    z = np.array([-1., -1., 2., 5., -1., -1., 1., 0.])
    out = thinning(grid, z, 4*H, 50, np.array([0,2,4,6]))
    assert out["scores"]["2500000"]["fp"] == 0
    with pytest.raises(ValueError):
        thinning(grid, z, 4*H, 50, np.array([2,2]))
    with pytest.raises(ValueError):
        grid.phase(16,16)
