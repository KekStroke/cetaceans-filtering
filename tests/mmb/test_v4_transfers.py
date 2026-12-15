"""Tests for the optional size extension, selected-head inference and grouped scores."""

from hashlib import sha256

import pytest

from mmb.io import save, write_rows
from mmb.v4.assemble import assemble
from mmb.v4.scale_calendar import assignment
from mmb.v4.whistle_score import task_index


def test_calendar_respects_gaps_and_rejects_insufficient_support():
    candidates = [
        dict(day=f"2025-02-{k:02d}", station="s", validation_ok=k != 1, slots=range(3600))
        for k in [1, 2, 3, 5, 8]
    ]
    a = assignment(candidates, 20)
    assert a == assignment(candidates[::-1], 20)
    assert len(a["held"]) == 1 and a["held"][0] in ("2025-02-05", "2025-02-08")
    assert len(a["excluded"]) == 3 and set(a["held"]) <= set(a["excluded"])
    assert (a["train"], a["validation"]) == (19 * 720, 720)
    assert assignment(candidates, 25) is None
    assert assignment([dict(r, validation_ok=False) for r in candidates], 20) is None


def test_selected_view_does_not_mutate_signed_choices():
    pytest.importorskip("torch")
    from mmb.v4.students import selected

    heads = {grid + str(k): dict(depth=k) for grid in ("native", "common") for k in (1, 3)}
    plan = {"W0": ({"train": ["x"]}, [dict(selected=3, heads=heads)])}
    pick = selected(plan)["W0"][1][0]
    assert list(pick["heads"]) == ["common3", "native3"] and len(heads) == 4
    heads["native3"]["depth"] = 1
    with pytest.raises(ValueError, match="inconsistent"):
        selected(plan)


def test_session_overlap_blocks_probe_even_when_ids_differ():
    manifest = [
        dict(task="binary", use=True, session=role, role=role, label=label, id=f"{role}{label}")
        for role in ("train", "validation", "test")
        for label in (0, 1)
    ]
    _, roles = task_index(manifest, "binary", 2)
    assert all(len(ix) == 2 for ix in roles)
    manifest[-1]["session"] = "train"
    with pytest.raises(ValueError, match="session overlap"):
        task_index(manifest, "binary", 2)


def test_reused_pack_reconstructs_only_expected_ranges_and_detects_changes(tmp_path, monkeypatch):
    monkeypatch.setattr("mmb.v4.assemble.reserve", lambda root, more: 128)
    previous, update = tmp_path / "previous", tmp_path / "update"
    for p in (previous, update):
        p.mkdir()

    def digest(buf):
        return sha256(buf).hexdigest()

    def member(uid, payload, key, offset=0):
        return dict(
            id=uid,
            packed_sha=digest(payload),
            bytes=len(payload),
            slots=[2],
            frames=[160000],
            pack=key,
            offset=offset,
            station="site",
            family="a",
            day="2025-03-05",
        )

    def seal(path, index, sizes, **extra):
        d = write_rows(path / "selected.jsonl", index)
        save(path / "checked.json", dict(parents=d, files=len(index), packs=sizes, **extra))
        return digest((path / "checked.json").read_bytes())

    old = member("r", b"aaa", "base.bin", 3)
    (previous / "base.bin").write_bytes(b"xyzaaa")
    old_sha = seal(previous, [old], {"base.bin": digest(b"xyzaaa")})
    reuse = dict(old, pack="reuse-000.bin", offset=0)
    new = member("t", b"bb", "addition-000.bin")
    (update / new["pack"]).write_bytes(b"bb")
    head = seal(
        update,
        [reuse, new],
        {reuse["pack"]: digest(b"aaa"), new["pack"]: digest(b"bb")},
        bytes=5,
        additional_bytes=2,
        parent_release=old_sha,
    )
    assemble(previous, update, head, tmp_path / "restored")
    assert (tmp_path / "restored" / reuse["pack"]).read_bytes() == b"aaa"
    assert (tmp_path / "restored" / new["pack"]).read_bytes() == b"bb"
    (previous / "base.bin").write_bytes(b"xyzaab")
    with pytest.raises(ValueError, match="changed FLAC"):
        assemble(previous, update, head, tmp_path / "broken")
