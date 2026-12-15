import numpy as np
import pytest

from mmb.v4 import filter_draw as draw
from mmb.v4 import filter_roles as roles


def test_between_training_and_scoring():
    a = roles.buffer({"2024-03-01"})
    assert a == {"2024-02-29", "2024-03-01", "2024-03-02"}
    assert {roles.date_bucket(d) for d in a} <= set(range(5))
    x = np.random.default_rng(0).normal(0, 0.1, (8, 40000))
    x[4] = x[0]
    x[7] = x[6]
    x[2] = 0
    codes, valid = draw.hashes(x)
    idx, y, metrics = draw.clean(
        np.array([-1, -1, -1, 0, 0, 1, 1]), np.array([1, 3, 4, 0, 0, 0, 0]), codes, valid
    )
    assert idx.tolist() == [-1, -1, -1, 0, -1, 1, -1]
    assert y.tolist() == [0, 3, 0, 0, 0, 0, 0]
    assert metrics["repeated_candidates"] == 2 and metrics["constant"] == 1


def test_partial_labels_and_untimed_sources():
    base = dict(
        species_label_source="DORI (human-generated)",
        species_label_clean="orca",
        segment_start="15",
        segment_end="20",
        license="CC BY 4.0",
    )
    spans, bad = roles.manual(
        [base, dict(base, species_label_source="DORI (pseudo-label)", segment_start="0")], 40.0
    )
    assert not bad and len(spans) == 1
    for a, expected in [
        (0, 2),
        (7.5, 2),
        (10, 0),
        (14, 0),
        (15, 1),
        (17.5, 1),
        (18, 0),
        (22, 0),
        (25, 2),
    ]:
        assert roles.pu(spans, bad, round(a * 16000))[0] == expected
    spans, bad = roles.manual([dict(base, segment_start=None)], 40.0)
    assert bad and roles.pu(spans, bad, 0)[0] == 0
    spans, bad = roles.manual([dict(base, species_label_clean="sea lion")], 40.0)
    assert roles.pu(spans, bad, 240000)[0] == 0


def test_matching_and_ties():
    g = np.array([0, 1, 2, 1, 1, 0, -1, 0, 2, 2])
    names = ["z", "b", "c"]
    value = np.array([9.0, 8.0, 5.0, 3.0, 0.0, 9.0, 100.0, 0.0, 5.0, 1.0])
    arms, rec = draw.choose(g, names, value, 5)
    x, y = arms.values()
    assert [r["k"] for r in rec] == [2, 2, 1]
    assert np.array_equal(g[x], g[y]) and np.all(g[x] >= 0)
    assert set(y) & {0, 5} and set(y) >= {1, 3, 2, 8}
    assert np.array_equal(x, draw.choose(g, names, -value, 5)[0]["uniform300"])
    with pytest.raises(ValueError):
        draw.choose(g, names, value, 11)
    with pytest.raises(ValueError):
        draw.choose(g, names, value * np.nan, 5)
    assert draw.quota({"a": 1, "b": 999}, 1) == dict(a=0, b=1)


def test_detector_round_trip(tmp_path):
    torch = pytest.importorskip("torch")
    from mmb.io import sha256
    from mmb.v4 import filter_model as filt

    net = filt.Detector()
    x = torch.randn(4, 240, 128)
    pred = net(x)
    assert pred.shape == (4,)
    pred.sum().backward()
    assert torch.isfinite(net.output.weight.grad).all()
    net.eval()
    path = tmp_path / "model.pt"
    torch.save(dict(model=net.state_dict(), channels=list(filt.WIDTHS), version=1), path)
    restored = filt.restore(path, sha256(path), "cpu")
    torch.testing.assert_close(net(x), restored(x))
    torch.testing.assert_close(net(x), restored(x + 1), rtol=1.0e-4, atol=1.0e-5)
    with pytest.raises(ValueError):
        filt.restore(path, "bad", "cpu")
    assert filt.average_precision([0, 1, 1, 0], [1.0, 1.0, 1.0, 1.0]) == 0.5
    assert filt.rate(100, 4) == 0.0


def test_detector_known_reserves():
    pytest.importorskip("torch")
    from mmb.v4.filter_train import Fingerprints

    f = Fingerprints(3)
    f.observe(np.random.default_rng(17).normal(0, 0.1, (2, 40000)), [2, 1])
    assert f.seen.tolist() == [0, 1, 1] and f.good[1:].all()


def test_overlap_is_not_single_annotation():
    from mmb.v4.filter_metrics import TAXA, duration

    marks, full = duration(
        [0, 40000, 80000],
        [
            (0, 22000, "orca"),
            (21000, 47000, "minke"),
            (39000, 44000, "orca"),
            (100, 74000, "sea lion"),
            (80000, 120000, "noise"),
        ],
    )
    assert marks[:, 0].tolist() == [40000, 7000, 0]
    assert not full[:, 0].any()
    assert marks[:, list(TAXA).index("orca")].tolist() == [23000, 4000, 0]
    assert marks[:, 2].tolist() == [40000, 34000, 0]


def test_hydrophones_share_a_day_and_are_not_extra_replicates():
    from mmb.v4.filter_metrics import TAXA, report_taxa

    n = 10
    windows = np.arange(4 * n)
    first = windows % 2 == 0
    marks = np.zeros((4 * n, len(TAXA)), np.int32)
    marks[first, 0] = 30000
    marks[~first, 0] = 10000
    z, days = report_taxa(
        windows,
        windows // 2,
        windows // 4,
        marks,
        marks == 40000,
        dict(uniform300=~first, ranked300=first, activity=first, rms=~first),
        np.full(len(first), 0.5),
    )
    assert z["days"] == n and len(days) == n * 5
    assert z["decision"] == dict(enriched=True, over_both_heuristics=False, positive_days=n)
    a = z["paired"]["cetacean"]
    assert a["uniform300"]["difference"]["ci95"] == [0.5, 0.5]
    assert a["expected"]["ratio"]["estimate"] == 1.5
    assert z["paired"]["non_orca"]["uniform300"]["ratio"]["defined"] == 0


def test_rule_requires_both_references_and_enough_dates():
    from mmb.v4.filter_metrics import REFERENCES, decision, evaluate_dates

    alternatives = ["ranked300", *REFERENCES]
    p = evaluate_dates([[100, 40, 30, 36, 20, 40]] * 5, alternatives)
    assert decision(p, 4)["enriched"] is None
    assert decision(p, 5)["enriched"] is False
    r = evaluate_dates([[100, 30, 0, 20, 5, 5]] * 6, alternatives)
    assert decision(r, 6)["enriched"] is None
    assert decision(r, 6)["over_both_heuristics"]


def test_filter_decision_json_with_numpy_intervals():
    import json
    from mmb.v4.paired_ssl import filter_decision, Replicates

    rep = Replicates([0, 1, 2, 3, 4])
    for effect in (0.015, -0.011, 0.0):
        scores = rep.summary(np.full(len(rep.weights), effect))
        out = filter_decision({"accuracy": scores, "ap": scores})
        assert json.loads(json.dumps(out, allow_nan=False)) == out
        assert out["tasks"]["accuracy"]["loss_excluded"] is (effect > -0.01)
        assert out["transfer"] is (effect > 0)


def test_practical_gain_is_not_a_single_task_improvement():
    from mmb.v4.paired_ssl import Replicates, filter_decision
    from mmb.v4.secondary import FILTER_ARMS, PRIMARY, require_roster

    require_roster(PRIMARY | FILTER_ARMS, False, True)
    with pytest.raises(ValueError):
        require_roster(PRIMARY | {"uniform300"}, False, True)
    rep = Replicates([0, 1, 2, 3, 4])
    values = np.full(len(rep.weights), 0.012)
    values[1] = -0.01
    a = rep.summary(values)
    assert a["positive_leave"] == 0.8
    b = rep.summary(np.full(len(values), -0.01))
    assert not filter_decision(dict(accuracy=a, ap=b))["transfer"]
    b["ci975"]["low"] = -0.009
    assert filter_decision(dict(accuracy=a, ap=b))["transfer"]
    values[-501:] = np.nan
    assert filter_decision(dict(accuracy=rep.summary(values), ap=b))["transfer"] is None


@pytest.mark.parametrize("hz", [16000, 32000])
def test_physical_order_readback(tmp_path, hz):
    import soundfile as sf

    from mmb.bandwidth import convert
    from mmb.io import sha256
    from mmb.v4.filter_release import decoded

    source = tmp_path / "test.flac"
    x = np.random.default_rng(120).uniform(-0.3, 0.3, 5 * hz).astype(np.float32)
    sf.write(source, x, hz, subtype="PCM_16" if hz == 16000 else "PCM_24")
    rec = dict(
        root="base",
        path=source.name,
        offset=0,
        length=source.stat().st_size,
        sha=sha256(source),
        native=hz,
        frames=len(x),
    )
    expect = convert(sf.read(source, dtype="float32")[0], hz, 16000)
    got = list(decoded(dict(base=tmp_path), rec, [40000, 0], batch=1))
    assert np.array_equal(got[0][1][0], expect[40000:]) and np.array_equal(
        got[1][1][0], expect[:40000]
    )
    with pytest.raises(ValueError):
        list(decoded(dict(base=tmp_path), rec, [40001]))
    with pytest.raises(ValueError):
        list(decoded(dict(base=tmp_path), dict(rec, sha="other"), [0]))


def test_exact_quotas_for_heuristics():
    from mmb.v4.filter_audit import controls

    z = np.ones((8, 6))
    z[:, 0] = list(range(8))
    z[:, 5] = 0
    g = np.arange(8) // 4
    k = {key: np.arange(8) % 2 == 0 for key in roles.ARMS}
    quotas = [dict(group=j, n=4, k=2, fraction=0.5, stratum=str(j)) for j in range(2)]
    picks, p, _ = controls(g, z, k, quotas)
    assert np.flatnonzero(picks["rms"]).tolist() == [2, 3, 6, 7]
    assert np.all(p == 0.5)
    with pytest.raises(ValueError):
        controls(g, z, dict(k, ranked300=g == 1), quotas)


def test_streaming_top_k_records():
    pytest.importorskip("torch")
    from mmb.v4.filter_stream import top_k

    rows = [
        dict(file="x.wav", first_frame=i * 40000, frames=40000, logit=v)
        for i, v in enumerate([-1.0, 3.0, 2.0, 3.0, 4.0, 1.0])
    ]
    top, n = top_k(iter(rows), 3)
    assert n == 6 and [x["logit"] for x in top] == [4.0, 3.0, 3.0]
    assert top_k(reversed(rows), 2)[0] == top[:2]
    for k in [0, 7]:
        with pytest.raises(ValueError):
            top_k(iter(rows), k)
    with pytest.raises(ValueError):
        top_k([dict(rows[0], logit=np.nan)], 1)
