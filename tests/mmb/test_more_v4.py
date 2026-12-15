"""Checks of input eligibility, matched clocks, and a development-only scale rule."""

import hashlib
import json
import struct
import zipfile

import numpy as np
import pytest

from mmb.io import sha256
from mmb.v4.scale_decision import decide, paired
from mmb.v4.whistle_compare import CLIP, rename, view_mapping


def test_gate_is_tied_to_same_outcome_and_no_material_loss():
    def run(a, b, x, y):
        return decide(
            {
                "accuracy": {"difference": a, "positive_fraction": x},
                "ap": {"difference": b, "positive_fraction": y},
            }
        )

    assert run(0.01, -0.009, 0.8, 0)
    assert run(0, 0.02, 0, 1)
    assert not run(0.03, -0.01, 1, 0)
    assert not run(0.03, 0.009, 0.79, 1)
    assert not run(0.009, 0.009, 1, 1)
    with pytest.raises(ValueError):
        run(np.nan, 0.02, 1, 1)
    with pytest.raises(ValueError):
        decide({})


def test_gate_undefined_groups_stay_in_denominator():
    groups = np.array(["a", "a", "b", "b", "c", "c"])
    y = np.array([0, 0, 0, 0, 1, 1])
    p = paired(y, 1.0 - y, y, groups, "ap")
    assert p["groups"] == 3 and p["positive_fraction"] == pytest.approx(2 / 3)
    assert p["leave_one_out"][2]["difference"] is None
    q = paired(y, 1 - y, y, groups, "accuracy")
    assert q["difference"] == 1 and q["positive_fraction"] == 1
    with pytest.raises(ValueError):
        paired(y, 1 - y, y, groups[:-1], "ap")


def test_human_intervals_exclude_pseudolabels_and_partial_hits():
    pytest.importorskip("soundfile")
    from mmb.v4.more_marks import hits, labels, span_days

    entry = dict(
        species_label_source="DORI (human-generated)",
        species_label_clean="orca",
        license="CC BY 4.0",
        segment_start="0",
        segment_end="2.5",
    )
    boxes, reject = labels(
        [
            entry,
            dict(entry),
            dict(entry, species_label_source="automatic"),
            dict(entry, segment_start="nan"),
            dict(entry, species_label_clean="noise"),
        ]
    )
    assert len(boxes) == 1 and sum(reject.values()) == 3
    assert hits(boxes, 0) == ["orca"] and hits(boxes, 1) == []
    assert len(span_days("2019-01-01T23:59:00Z", 60)) == 1
    assert len(span_days("2019-01-01T23:59:00Z", 61)) == 2


def test_wav_header_and_calendar():
    pytest.importorskip("requests")
    from mmb.v4.mbari_probe import allowed, layout

    n = 16000 * 3 * 3600 * 5
    prefix = struct.pack(
        "<4sI4s4sIHHIIHH4sI",
        b"RIFF",
        n + 36,
        b"WAVE",
        b"fmt ",
        16,
        1,
        1,
        16000,
        48000,
        3,
        24,
        b"data",
        n,
    )
    assert layout(prefix, n + 44)["frames"] == n // 3
    with pytest.raises(ValueError):
        layout(prefix, n)
    rows = [dict(day=f"2024-01-0{i}", etag=str(i), size=n) for i in range(1, 6)]
    assert [r["etag"] for r in allowed(rows, ["2024-01-03"])] == ["1", "5"]
    assert allowed(rows + [rows[0]], ["2024-01-03"]) == [rows[-1]]


def test_dryad_local_file_identity(tmp_path):
    pytest.importorskip("soundfile")
    from mmb.v4.baleen import local_copy

    outer = tmp_path / "archive.zip"
    with zipfile.ZipFile(outer, "w") as arc:
        arc.writestr("provider/part.zip", b"test")
    receipt = dict(
        name="part.zip", size=4, sha256=hashlib.sha256(b"test").hexdigest(), role="train"
    )
    assert local_copy(outer, receipt, tmp_path / "copy.zip") == "part.zip"
    with pytest.raises(ValueError):
        local_copy(outer, dict(receipt, size=5), tmp_path / "fail")
    with pytest.raises(ValueError):
        local_copy(outer, dict(receipt, sha256="wrong"), tmp_path / "fail")


def test_keep_wide_and_common_as_paired_views(tmp_path):
    src = {}
    evidence = {}
    for k in sorted(CLIP):
        src[k] = {}
        for view, hz, label in [("wide", 44100, k), ("common", 16000, k + "_16")]:
            p = tmp_path / label
            p.mkdir()
            meta = dict(
                pack="pack",
                weights="weight",
                version="v",
                model=label,
                original=hz,
                width=4,
                n=13954,
                pad=[0, 1],
                rate=32000,
                depths=[1],
                features=label,
            )
            (p / "receipt.json").write_text(json.dumps(meta), encoding="utf8")
            evidence[label] = sha256(p / "receipt.json")
            src[k][view] = p
    m = view_mapping(src, evidence, "pack")
    assert rename({"bird": "all", "bird_16": "limited"}, m) == {
        "bird": "limited",
        "bird_wide": "all",
    }
    with pytest.raises(ValueError):
        rename({"bird": 0, "bird_wide": 1}, m)
    with pytest.raises(ValueError):
        view_mapping(src, evidence, "foreign")
    with pytest.raises(ValueError):
        view_mapping(src, dict(evidence, bird="different"), "pack")


def _dryad_rows():
    path = "02_OOI_2017/HYDBBA105OOI_20170203-095715.wav"
    wav = dict(path=path, peak=0.5, hz=400, frames=120000, seconds=300, channels=1, pcm="abcd")
    sel = dict(
        path="02_OOI_2017/Annotations.txt",
        fields={
            "Annotation": "20 Hz",
            "Selection": "5",
            "Channel": "1",
            "Begin Time (s)": "2215.25",
            "End Time (s)": "2216.25",
            "File Offset (s)": "1.5",
            "Low Freq (Hz)": "13",
            "High Freq (Hz)": "27",
            "Begin File": path.split("/")[-1],
        },
    )
    return wav, sel


def test_dryad_file_offset_and_roles():
    from mmb.v4 import baleen_index as bi

    wav, sel = _dryad_rows()
    aligned, errors, pool, stats = bi.audit("train", [wav], [sel, sel], set(), set())
    assert [r["reason"] for r in errors] == ["duplicate_box"]
    assert pool == aligned and stats["proposed_seconds"] == 1
    assert (pool[0]["start_frame"], pool[0]["end_frame"]) == (600, 1000)
    assert pool[0]["groups"] == ["OOI/2017-02-03"]
    assert not bi.audit("evaluation", [wav], [sel], set(), set())[2]
    assert not bi.audit("train", [wav], [sel], {"abcd"}, set())[2]
    assert not bi.audit("train", [wav], [sel], set(), {"OOI/2017-02-03"})[2]
    assert bi.union_seconds(pool * 2) == 1


def test_dryad_reject_ambiguous_or_invalid():
    from mmb.v4 import baleen_index as bi

    wav, sel = _dryad_rows()
    for key, value, why in [
        ("File Offset (s)", "299.4", "boundary"),
        ("End Time (s)", "nan", "non_finite"),
        ("Channel", "2", "channel"),
        ("Annotation", "noise", "label"),
        ("High Freq (Hz)", "205", "band"),
        ("Begin File", "else.wav", "missing_file"),
    ]:
        mark = dict(sel, fields={**sel["fields"], key: value})
        audit = bi.audit("train", [wav], [mark], set(), set())
        assert audit[1][0]["reason"] == why and not audit[2]
    dup = dict(wav, path="backup/" + wav["path"])
    sel["path"] = "02_OOI_2017/other/marks.txt"
    assert bi.audit("train", [wav, dup], [sel], set(), set())[1][0]["reason"] == "ambiguous_file"


def test_dryad_calendar_and_label_contract():
    from mmb.v4 import baleen_index as bi

    assert bi.normalize(" 18Hz ") == "18 Hz"
    assert bi.normalize("Bb") == "Bb"
    assert bi.normalize("B") == "B"
    assert bi.normalize("UNID") is None
    wav, sel = _dryad_rows()
    wav["path"] = "Wake_S_10_210302_235920.x.wav"
    assert bi.groups(wav) == {"WAKE/2021-03-02", "WAKE/2021-03-03"}
    assert bi.file_start("CINMS19B_d06_121104_.wav")[1] is False
    assert (
        bi.file_start("1208791071.180404012233.wav")[0].isoformat() == "2018-04-04T01:22:33+00:00"
    )


def test_scale_hash_uses_logical_axes_on_a_noncontiguous_tensor():
    torch = pytest.importorskip("torch")
    from mmb.v4.scale_train import target_digest

    values = torch.arange(12, dtype=torch.float16).reshape(3, 4)
    view = values.T
    assert not view.is_contiguous()
    assert target_digest(view) == target_digest(view.contiguous())
    assert target_digest(view) != target_digest(values)


def test_nested_provider_inventory_and_path_safety(tmp_path):
    import io

    sf = pytest.importorskip("soundfile")
    from mmb.v4.baleen import inspect

    sound = io.BytesIO()
    sf.write(sound, np.ones(400, dtype=np.float32) * 0.25, 400, format="WAV")
    child = io.BytesIO()
    with zipfile.ZipFile(child, "w") as arc:
        arc.writestr("sample.wav", sound.getvalue())
        arc.writestr("marks.txt", "Selection\tBegin Time (s)\tAnnotation\n1\t0.5\tA\n")
    path = tmp_path / "part.zip"
    with zipfile.ZipFile(path, "w") as arc:
        arc.writestr("rec.zip", child.getvalue())
        arc.writestr("SanctSound.zip", b"excluded")
    stat = inspect({"role": "train"}, path, tmp_path)
    assert stat["archives"] == 2 and stat["excluded"] == 1
    assert stat["waves"] == stat["annotations"] == 1
    assert stat["rates"] == {400: 1} and not stat["errors"]
    with zipfile.ZipFile(path, "w") as arc:
        arc.writestr("../rec.zip", child.getvalue())
    with pytest.raises(ValueError):
        inspect({"role": "train"}, path, tmp_path)


def test_provider_clocks_and_measured_classes():
    from mmb.v4 import baleen_index as bi

    assert bi.normalize("40-80 Hz") == "40-80 Hz"
    wav, _ = _dryad_rows()
    first = dict(wav, path="04_ONR_2021/SP_1010_20210724-085600.wav")
    other = dict(wav, path="03_ONR_Eval/SP_1010_20210724-090000.wav")
    (pair,) = bi.clock_overlap([first], [other])
    assert pair["same_instrument"] and pair["seconds"] == 60
    shifted = dict(other, path="03_ONR_Eval/SP_1010_20210724-090100.wav")
    assert not bi.clock_overlap([first], [shifted])


def test_streamed_release_hashes_match_rebuilt_bytes(tmp_path, monkeypatch):
    from mmb.io import save, write_rows
    from mmb.v4 import assemble

    monkeypatch.setattr(assemble, "reserve", lambda *args: 1 << 36)
    base, refined = tmp_path / "base", tmp_path / "refined"
    base.mkdir()
    refined.mkdir()

    def sign(blob):
        return hashlib.sha256(blob).hexdigest()

    def record(key, pack, offset, blob):
        return dict(
            id=key,
            pack=pack,
            offset=offset,
            packed_sha=sign(blob),
            bytes=len(blob),
            family="acoustic",
            day="2020-05-04",
            station="station",
            slots=[1],
            frames=[80000],
        )

    prev = b"12345"
    fresh = b"6789"
    old = record("a", "pack.bin", 3, prev)
    (base / "pack.bin").write_bytes(b"old" + prev)
    release = dict(
        parents=write_rows(base / "selected.jsonl", [old]),
        files=1,
        packs={"pack.bin": sign(b"old" + prev)},
    )
    save(base / "checked.json", release)
    new = [dict(old, pack="reuse-1.bin", offset=0), record("b", "addition-1.bin", 0, fresh)]
    save(
        refined / "checked.json",
        dict(
            parent_release=sha256(base / "checked.json"),
            files=2,
            parents=write_rows(refined / "selected.jsonl", new),
            packs={"reuse-1.bin": sign(prev), "addition-1.bin": sign(fresh)},
            additional_bytes=len(fresh),
            bytes=len(prev + fresh),
        ),
    )
    (refined / "addition-1.bin").write_bytes(fresh)
    args = base, refined, sha256(refined / "checked.json")
    mapping = assemble.assemble(*args)
    assert mapping == {"a": (base / "pack.bin", 3), "b": (refined / "addition-1.bin", 0)}
    scratch = tmp_path / "assembled"
    assert assemble.assemble(*args, scratch) == mapping
    assert (scratch / "reuse-1.bin").read_bytes() == prev
    assert (scratch / "addition-1.bin").read_bytes() == fresh
    (base / "pack.bin").write_bytes(b"old12346")
    with pytest.raises(ValueError, match="changed FLAC"):
        assemble.assemble(*args)


def test_level_probe_preserves_silence_and_caps_gain():
    from mmb.v4.amplitude import count_hits, matched_ids, normalize

    x = np.zeros((4, 1000), np.float32)
    x[1] = 1e-9
    x[2] = 0.25
    x[3, -1] = 0.7
    y, power, gain = normalize(x)
    assert x[2, 0] == 0.25 and not y[0].any() and power[0] == 0 and gain[0] == 1
    assert gain[1] == 100
    np.testing.assert_allclose(y[2, 0], 10 ** (-24 / 20), rtol=1e-6)
    assert np.isclose(y[3, -1], 0.98)
    ids = np.arange(8, 20)
    marked = np.array([True, False, False] * 4)
    kept, pos = matched_ids(ids, marked)
    assert len(kept) == 8 and set(pos) <= set(kept) and np.all(np.diff(kept) > 0)
    np.testing.assert_array_equal(matched_ids(ids, marked)[0], kept)
    with pytest.raises(ValueError):
        matched_ids(ids, ~marked)
    hits = count_hits(np.array([0.1, 0.5, 0.9]), np.array([0, 2, 1, 1]), 0.5)
    assert (hits["hits"], hits["unique"], hits["repeat"]) == (3, 2, 1)
    assert count_hits(np.array([0.0]), np.array([0]), 0.5)["repeat_share"] is None
