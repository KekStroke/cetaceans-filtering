import datetime as dt
import io
import re

import numpy as np
import pytest
import soundfile as sf

from mmb.bandwidth import convert
from mmb.calendar_check import physical_intervals
from mmb.choose import balanced, choose, split_blocks
from mmb.eligibility import screen
from mmb.harvest import extend_validation, shorten
from mmb.io import key, save
from mmb.prefix_check import PREFIX, evidence
from mmb.release import Windows


SPEC = {"test": dict(stratum="test", utc_from_inclusive="2025-01-01", utc_until_exclusive="2026-01-01")}


def record(day, split="train", station="A", **extra):
    return dict(utc="2025-01-"+day, node=station, split=split, starts=[0], source_frames=48000*30,
                source_header_hz=48000, stratum="test", family="example", parent_n_samples_32k=960000,
                **extra)


def test_midnight_links_and_embargo():
    items = dict(a=record("04T23:59:59.9", "validation"), b=record("05T02:00:00", "validation"),
                 c=record("06T23:00:00"), d=record("01T01:00:00", "validation"))
    groups, usage, problems = physical_intervals(items, SPEC)
    assert groups["a"] == groups["b"]
    assert usage[groups["a"]] == 2
    assert [q["reason"] for q in problems] == ["embargo"]
    items["c"]["node"] = "other"
    assert not physical_intervals(items, SPEC)[2]
    del items["d"]
    assert physical_intervals(items, SPEC)[2][0]["reason"] == "validation_support"


def test_subsecond_boundary_and_independent_stations():
    items = dict(a=record("01T00:00:00"), b=record("01T00:00:02.499999"))
    assert physical_intervals(items, SPEC)[2][0]["seconds"] == pytest.approx(.000001)
    items["b"] = record("01T00:00:02.500")
    assert not physical_intervals(items, SPEC)[2]
    items["c"] = record("01T00:00:00", station="B")
    assert not physical_intervals(items, SPEC)[2]


def test_all_hours_and_balancing():
    assert list(split_blocks(dt.datetime(2025, 1, 1, 5, 59, 58), 4)) == [
        ("2025-01-01", 0, 0, 1), ("2025-01-01", 1, 1, 4)]
    assert balanced(7, {"s/a": 10, "s/b": 2}) == {"s/a": 5, "s/b": 2}
    with pytest.raises(ValueError, match="fewer"):
        balanced(4, {"s/a": 100, "t/a": 100})


def test_incremental_selection_equals_rebuild():
    params = dict(stratum="rpi_test:Q1", family="Orcasound", train=18)
    clock = ("2025-01-07", 0)
    pool = {clock: [(str(j), str(j), 0, 12, {"name": str(j)}) for j in range(5)]}
    short = shorten(pool, {"1": 10, "3": 0}, {"0"})
    fresh = {clock: [(str(j), str(j), 0, n, {"name": str(j)}) for j, n in [(1,10),(2,12),(4,12)]]}
    assert choose(params, short, "train") == choose(params, fresh, "train")


def test_failed_date_follows_the_original_queue(tmp_path):
    spec = dict(stratum="rpi_test:Q1", family="Orcasound", validation=18)
    station = "Orcasound/rpi_test"
    order = sorted(["2025-01-0"+str(i) for i in range(1, 6)], key=lambda d: key("MMB21", "val", station+"/"+d))
    save(tmp_path/"inventory/rpi_test_Q1.jsonl.receipt", dict(days=dict.fromkeys(order, 30)))
    protected = {station: set(order[:2])}
    exhausted = set()
    pools = {(order[0], 1): [("a", "p", 0, 25, {})]}
    assert extend_validation(spec, tmp_path, pools, protected, exhausted)
    assert exhausted == {order[1]}
    assert protected[station] == {order[0], order[2]}
    pools[order[2], 0] = [("b", "q", 0, 5, {})]
    assert not extend_validation(spec, tmp_path, pools, protected, exhausted)


def test_full_and_prefix_decisions():
    rnd = np.random.default_rng(345)
    x = rnd.normal(0, .04, (48000*2, 2))
    x[:, 1] = np.sign(x[:, 1])*.99
    f = io.BytesIO()
    sf.write(f, x, 48000, format="FLAC", subtype="PCM_24")
    raw = f.getvalue()[:PREFIX]
    assert evidence(raw, 0) is None
    hit = evidence(raw, 1)
    assert hit
    i, value = map(int, re.search(r"sample=(\d+), value=(-?\d+)", hit).groups())
    v = sf.read(io.BytesIO(f.getvalue()), dtype="float32")[0]
    assert np.rint(convert(v[:, 1], 48000, 32000)[i]*8388608) == value


def test_bandwidth_requires_channel_and_support():
    r = dict(stratum="rpi_port_townsend:Q4", recorder="rpi_port_townsend", channel=1,
             source_header_hz=48000, family="Orcasound", split="train", parent_id="id",
             master_sha256="s", clipped=0)
    spectral = dict(collection="ssl", id="id", stratum=r["stratum"], role="train",
                    frames=50, silence=0, clipped_input=0, sha="s", rate=32000, upper_db=[-100]*32)
    ok = screen(r, spectral)
    assert ok["eligible_max_hz"] == 32000 and ok["passband_hz"] is None
    spectral["upper_db"][-5:] = [-170]*5
    assert not screen(r, spectral)["eligible_max_hz"]
    with pytest.raises(ValueError):
        screen({**r, "channel": 0}, spectral)


def test_window_identity_is_unique():
    row = record("01", parent_id="x", group_id="A/2025-01-01", source_uri="file", revision="1",
                 source_sha256="hash", channel=1, master_path="/tmp/abc.flac", master_hz=32000,
                 eligible_max_hz=32000, block_start_sample_32k=0, source_valid_bits=24)
    row["starts"] = [80000, 0]
    refs = list(Windows({"x": row}))
    assert refs[0]["window_id"] == key("ssl300-random-v2", "x", 1, 0)
    assert refs[0]["window_id"] != refs[1]["window_id"]
    row["starts"] = [0, 0]
    with pytest.raises(ValueError, match="duplicate"):
        list(Windows({"x": row}))

def test_heterogeneous_parent_provenance(tmp_path):
    import csv
    from mmb.io import sha256
    from mmb.release import COLUMNS, table

    common={k:"example" for k in COLUMNS}
    common.update(master_bytes=10,master_sha256="f"*64,relative_path="audio/sample.flac",starts=[0,80000])
    plain=dict(common,parent_id="a",metadata={"channel":0})
    changed=dict(common,parent_id="b",revision_dir="replacement")
    p=tmp_path/"parents.tsv"
    assert table(p,{"b":changed,"a":plain})==sha256(p)
    with p.open(encoding="utf-8",newline="") as stream:
        rows=list(csv.DictReader(stream,delimiter="\t"))
    assert [r["parent_id"] for r in rows]==["a","b"]
    assert [r["revision_dir"] for r in rows]==["","replacement"]
    assert rows[0]["metadata"]=='{"channel":0}' and rows[1]["metadata"]==""
    assert "starts" not in rows[0]
    del plain["source_sha256"]
    with pytest.raises(ValueError,match="source_sha256"):
        table(tmp_path/"broken.tsv",{"a":plain,"b":changed})
