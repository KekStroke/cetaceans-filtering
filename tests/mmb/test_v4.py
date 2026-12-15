"""Small, deterministic checks for the v4 protocol. Real recordings are never used."""

import numpy as np
import pytest
from scipy.stats import kendalltau

from mmb.calendar_check import dates
from mmb.cells import CELL, PATCH, WHISTLE, interior
from mmb.v4 import activity, scale_check
from mmb.v4.balance import collisions
from mmb.v4.paired_ssl import Replicates, macro
from mmb.v4.ranking import variable_tau
from mmb.v4.whistle_score import threshold


def test_archive_rotation_locks_whole_parents():
    pytest.importorskip("torch")
    from mmb.v4 import boundary

    d_roles = ["train", "dev", "calibration"] + ["test"] * 8 + ["night"]
    d = [dict(archive="D", role=role, id=f"d{i}") for i, role in enumerate(d_roles)]
    w = [
        dict(
            archive="W", roles=["train", "dev", "calibration", "test"] * 3, strict=True, id=f"w{i}"
        )
        for i in range(38)
    ]
    for i, rec in enumerate(w):
        rec["roles"] = (rec["roles"][i % 4 :] + rec["roles"])[:10]
    data = d + w
    parents = {r["id"]: r["id"] for r in data}
    split = boundary.split_checked(data, "D0", parents)
    assert split["transfer"] == [r["id"] for r in w]
    assert split["night"] == ["d11"]
    for i in range(10):
        split = boundary.split_checked(data, f"W{i}", parents)
        assert split["transfer"] == [r["id"] for r in d if r["role"] == "test"]
        assert all(name.startswith("w") for name in split["train"])
    for key in ("d1", "d2", "d3", "d11", "w0"):
        with pytest.raises(ValueError, match="shared recording across roles"):
            boundary.split_checked(data, "D0", dict(parents, **{key: "d0"}))


def test_effective_field_stride_and_nce_gradients():
    torch = pytest.importorskip("torch")
    from mmb.v4 import boundary

    torch.manual_seed(5)
    model = boundary.Detector()
    x = torch.randn(2, boundary.WIDTH)
    y = model(x)
    assert y.shape == (2, 501, 32)
    assert abs(float(model.hp.sum())) < 1e-6
    assert len(list(model.buffers())) > 2
    loss = boundary.objective(y, torch.Generator().manual_seed(17))
    loss.backward()
    assert torch.isfinite(loss)
    for param in model.parameters():
        assert param.grad is not None and torch.isfinite(param.grad).all()
    other = boundary.Detector()
    assert all(
        module.num_batches_tracked == 0
        for module in other.modules()
        if isinstance(module, torch.nn.BatchNorm1d)
    )


@pytest.mark.parametrize("energy", [True, False])
def test_paired_slots_are_group_local_deterministic_and_bounded(energy):
    rng = np.random.default_rng(2027)
    features = rng.normal(size=(103, 6))
    features[:, -1] = 0
    features[2, -1] = 1  # silence cannot win on an otherwise strong score
    features[2, 0] = 99
    groups = {"c": range(41, 103), "b": range(6, 41), "a": range(6)}
    mapping, scores, active, changed = activity.select(features, groups, energy=energy)
    again = activity.select(features, dict(reversed(list(groups.items()))), energy=energy)
    for got, expected in zip((mapping, scores, active, changed), again):
        np.testing.assert_array_equal(got, expected)
    assert scores[2] == -5 and not active[2]
    assert changed.sum() == len(features) // 2
    assert active[mapping[changed]].all()
    assert np.bincount(mapping).max() <= 3
    assert np.all(mapping[~changed] == np.flatnonzero(~changed))
    for g in groups.values():
        assert np.isin(mapping[g], list(g)).all()
        assert active[g].sum() == (len(g) + 3) // 4
    # Absolute station gain must not choose a different member of the group.
    features[41:, :2] += 31
    np.testing.assert_array_equal(activity.select(features, groups, energy=energy)[0], mapping)


def test_duplicate_windows_in_an_update_are_counted():
    order = np.arange(12).reshape(3, 4)
    mapping = np.array([0, 0, 1, 2, 1, 2, 3, 4, 5, 6, 6, 7])
    np.testing.assert_array_equal(collisions(order, mapping), [0, 2])


def test_mask_budget_and_restore_boundary():
    pytest.importorskip("torch")
    from mmb.v4 import distill

    rng = np.random.default_rng(17)
    first = distill.masks(rng, 80)
    assert first.shape == (80, 120)
    assert (first.sum(axis=1) == 90).all()
    state = rng.bit_generator.state
    second = distill.masks(rng, 80)
    assert not np.array_equal(first, second)
    rng.bit_generator.state = state
    np.testing.assert_array_equal(distill.masks(rng, 80), second)
    assert distill.schedule(2000) == pytest.approx(2e-5)
    assert distill.schedule(1999) < distill.schedule(2000)
    assert distill.schedule(10001) < distill.schedule(10000)
    assert distill.schedule(20000) == 0
    for step in (0, 20001):
        with pytest.raises(ValueError):
            distill.schedule(step)


def test_scale_subset_preserves_versions_and_skips_reserved_positions():
    pytest.importorskip("torch")
    from mmb.v4 import scale_train

    groups = {"original/a": range(4), "additional/a": range(11, 44), "additional/b": range(44, 107)}
    subset, full = scale_train.nested(groups, small=30)
    assert len(np.unique(subset)) == 30 and len(full) == 100
    assert not set(full).intersection(range(4, 11))
    assert set(subset).issubset(full)
    assert [np.isin(subset, list(g)).sum() for g in groups.values()] == [1, 10, 19]
    with pytest.raises(ValueError, match="not an extension"):
        scale_train.nested(groups, small=100)


def test_offset_exports_cannot_double_count_the_same_interval():
    unit = scale_check.UNIT
    items = [
        dict(
            family="source",
            station="one",
            day="2020-02-29",
            first_frame=offset,
            slots=[0, 1],
            starts=[0, unit],
        )
        for offset in (0, unit - 1, 2 * unit)
    ]
    assert scale_check.disjoint(items)["source"] == 4
    assert [r["slots"] for r in items] == [[0, 1], [], [0, 1]]


def test_nondivisor_clock_counts_half_open_cells_and_excludes_padding():
    valid, excluded = interior(WHISTLE, 2_500_000_000, 0, 2_500_000_000)
    assert len(valid) == PATCH[2] - 2 and excluded[1] == 0
    t = WHISTLE[0] + np.arange(WHISTLE[2], dtype=np.int64) * WHISTLE[1]
    counts = set()
    for a, b, j, i, delta in valid:
        counts.add(((a <= t) & (t < b)).sum())
        assert b - a == CELL and a <= t[i] < b
        assert t[i] == PATCH[0] + j * CELL + delta
        assert abs(delta) <= WHISTLE[1] // 2
    assert counts == {7, 8}
    short, _ = interior(WHISTLE, 470_000_000, 0, 290_000_000)
    assert all(b <= 290_000_000 for _, b, *_ in short)
    with pytest.raises(ValueError, match="unsupported timing"):
        interior((WHISTLE[0], WHISTLE[1] + 1, WHISTLE[2]), 2_500_000_000, 0, 2_500_000_000)


def test_reference_fir_and_group_delay():
    from mmb.v4 import echo_response

    phase, band, report = echo_response.test_filters()
    for name, coeff in (("phase", phase), ("bandpass", band)):
        rec = report[name]
        np.testing.assert_allclose(coeff, coeff[::-1], atol=1.0e-11)
        assert rec["delay"] * 2 + 1 == len(coeff)
        assert np.all(np.array(rec["errors"]) <= rec["budget"])
    assert report["phase"]["edges"][2] == pytest.approx(3784.86)


def test_threshold_ties_select_highest_cut_and_cannot_split_tied_candidates():
    pytest.importorskip("torch")
    from mmb.v4.teager import fit

    # F1=2/3 for top one and top four. The middle two are false positives.
    y = np.array([1, 0, 0, 1])
    score = np.array([4.0, 3.0, 3.0, 2.0])
    assert threshold(y, score) == 4.0
    times = np.arange(4) * 100_000_000
    result = fit([(times, score, times[y == 1])])
    assert result["threshold"] == 4.0 and result["trials"] == 3
    assert result["best"] == pytest.approx(2 / 3)
    with pytest.raises(ValueError, match="no identifiable threshold"):
        fit([(times, score, np.array([2_000_000_000]))])


def test_rank_ties_and_missing_classes_remain_visible():
    x = np.array([[2.0, 2.0, 1.0], [1.0, 1.0, 1.0], [1.0, 2.0, 3.0]])
    y = np.array([[2.0, 3.0, 1.0], [1.0, 2.0, 3.0], [3.0, 2.0, 1.0]])
    got = variable_tau(x, y)
    assert got[0] == pytest.approx(kendalltau(x[0], y[0])[0])
    assert np.isnan(got[1]) and got[2] == -1
    rep = Replicates(["s1", "s1", "s2", "s3"])
    truth = np.array([0, 0, 1, 0])
    summary = rep.summary(macro(truth, truth, [0, 1], rep))
    assert summary["estimate"] == 1 and summary["defined_leave_one"] == 2
    assert 0 < summary["ci95"]["undefined"] < 10_000


def test_fractional_utc_midnight_across_python_releases():
    record = dict(utc="2020-02-29T23:59:59.9Z", source_frames=4, source_header_hz=20)
    stamp, included = dates(record)
    assert stamp.microsecond == 900_000 and len(included) == 2
    assert dates(dict(record, utc="2020-02-29T23:59:59.9000+00:00"))[0] == stamp
    with pytest.raises(ValueError, match="UTC"):
        dates(dict(record, utc="2020-02-29T23:59:59.9+02:00"))


def test_scale_support_survives_restricted_checkpoint_reader(tmp_path):
    torch = pytest.importorskip("torch")
    from mmb.v4 import scale_train

    metadata = scale_train.describe(
        np.array([0, 1]), {"parent": ("version/source", "group", np.array([0, 1]))}, 2
    )
    path = tmp_path / "support.pt"
    torch.save(metadata, path)
    assert torch.load(path, map_location="cpu", weights_only=True) == metadata


def test_public_whistle_pack_works_without_species_inputs(tmp_path, monkeypatch):
    from mmb.io import read, rows, save, sha256, write_rows
    from mmb.v4 import whistle_pack

    monkeypatch.setattr(whistle_pack, "reserve", lambda *args: 1)
    src, dest = tmp_path / "source", tmp_path / "view"
    src.mkdir()
    dest.mkdir()
    x = np.random.default_rng(41).normal(0, 0.05, 48000).astype("<f4")
    raw = src / "raw.f32"
    raw.write_bytes(x.tobytes())
    row = dict(task="binary", file=raw.name, start=0, n=len(x), pcm=sha256(raw), rate=96000)
    index = write_rows(src / "roles.jsonl", [dict(row, id=str(i)) for i in range(2)])
    save(src / "receipt.json", dict(index=index, rows=2, files={raw.name: row["pcm"]}))
    whistle_pack.make(dest, src)
    lock = read(dest / "pack.json")
    assert lock["unique"] == 1 and lock["n"] == 2 and lock["species"] is None
    assert set(lock["files"]) == {"audio16000.f32", "audio44100.f32"}
    assert [r["ix"] for r in rows(dest / "ids.jsonl")] == [0, 0]
    assert (dest / "audio16000.f32").stat().st_size == 8000 * 4
