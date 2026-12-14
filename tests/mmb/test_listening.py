import zipfile

import numpy as np
import pytest
import soundfile as sf

from mmb import listening as listen
from mmb.io import read, rows, write_rows
from mmb.reader_agreement import proportion, score, timing


def test_dual_packets_and_import(tmp_path, monkeypatch):
    monkeypatch.setitem(listen.SIZES, "clicks", 3)
    blind, private, public = [tmp_path/p for p in ("blind", "keys", "public")]
    blind.mkdir()
    template = [dict(sample_id=f"{i:064x}", uncertain=None, direct_pulse_sample=None) for i in range(3)]
    write_rows(blind/"reader1.jsonl", template)
    write_rows(blind/"reader2.jsonl", reversed(template))
    for i, r in enumerate(template):
        fs = [48000, 156250, 48000][i]
        signal = np.zeros(round(fs*.16), np.float32)
        signal[42] = (i+1)/10
        sf.write(blind/(r["sample_id"]+".wav"), signal, fs, subtype="FLOAT")
    listen.build(blind, "clicks", public, private)
    paths = []
    for reader in "AB":
        with zipfile.ZipFile(public/f"clicks_{reader}.zip") as z:
            assert sorted(z.namelist()) == ["START.html", f"clicks_{reader}.md"]
            page = z.read("START.html")
            assert b"__PACKET__" not in page
            assert not any(r["sample_id"].encode() in page for r in template)
            assert str(tmp_path).encode() not in page
        answer = []
        for r in rows(private/f"join_{reader}.jsonl"):
            i = int(r["alias"], 16)
            point = None if reader == "A" and i == 2 else (80 if reader == "A" else 200)
            answer.append(dict(id=r["id"], reader=reader, packet=r["packet"],
                               direct_pulse_sample=point, uncertain=i == 2))
        path = tmp_path/f"{reader}.jsonl"
        write_rows(path, answer)
        paths.append(path)
    result = tmp_path/"result.json"
    score(private, *paths, result)
    p = read(result)["agreement"]["paired_coordinates"]
    assert p["within_2_5_ms"] == 1 and p["paired"] == 2 and p["missing_or_excluded"] == 1
    assert p["median_ms"] == pytest.approx((2.5+.768)/2)
    with pytest.raises(ValueError):
        score(private, *reversed(paths), result)
    for invalid in (answer[:-1], [answer[0]]*3, [{**answer[0], "uncertain":None}, *answer[1:]],
                    [{**answer[0], "direct_pulse_sample":True}, *answer[1:]],
                    [{**answer[0], "direct_pulse_sample":7680}, *answer[1:]]):
        write_rows(paths[1], invalid)
        with pytest.raises(ValueError):
            score(private, *paths, result)


def test_missing_pairs_and_constant_tags():
    r = dict(uncertain=True, direct_pulse_sample=None)
    assert timing([(r, r, 48000)])["paired_coordinates"]["median_ms"] is None
    assert proportion([True], [True])["kappa"] is None
    assert proportion([True, False], [False, True])["kappa"] == -1
