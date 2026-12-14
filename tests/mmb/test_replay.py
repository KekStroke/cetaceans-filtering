import xml.etree.ElementTree as ET

import pytest

from mmb import aggregate, replay
from mmb.io import save, sha256


def test_frozen_panel_detects_replacement(tmp_path):
    index = tmp_path/"rebuild.json"
    panel = tmp_path/"internal.json"
    save(panel, {"example":1})
    digest = sha256(panel)
    save(index, {"expected":digest})
    save(tmp_path/"reconstructed.json", {"index":sha256(index),"output":digest})
    replay.verify_panel(tmp_path, index)
    save(panel, {"example":2})
    with pytest.raises(ValueError, match="rebuilt panel"):
        replay.verify_panel(tmp_path, index)


def test_same_models_across_rank_and_probe_figure():
    names = ["A & B","<reference>"]
    panel = [dict(model=model, variant=v, rank=i+1)
             for i,model in enumerate(names) for v in aggregate.NAMES]
    probes = [dict(model=model, source=s, quarter=0.51, middle=0.32, three_quarter=0.39, last=0.27)
              for model in names for s in "DW"]
    xml = ET.fromstring(replay.diagnostic_figure(panel, probes))
    assert len(xml.findall(".//{*}rect")) == 33
    assert names[1] in list(xml.itertext())
    with pytest.raises(ValueError, match="incomplete"):
        replay.diagnostic_figure(panel, probes + probes[:1])


def test_diagonal_plot_keeps_owner_material_out():
    rows = [dict(task=task, comparison="diagonal", left="P8_D8", right="P16_D16",
                 difference=-.02, low=-.05, high=.01)
            for task in ("species_32000","species_32000","species_16000",
                         *(["click_from_D"]*3),*(["click_from_W"]*3))]
    rows.append(dict(task="HICEAS", comparison="diagonal", left="8000", right="16000",
                     difference=.04, low=.02, high=.06))
    svg = replay.rate_figure([*rows,dict(task="owner_A"),dict(task="click_from_D", comparison="H1")])
    assert "owner_A" not in svg and "8 vs 16" in svg
    assert len(ET.fromstring(svg).findall(".//{*}circle")) == 10
    with pytest.raises(ValueError, match="diagonal figure"):
        replay.rate_figure(rows[:-1])


def test_no_cross_collection_inputs(tmp_path):
    root = tmp_path/"approved"
    root.mkdir()
    index = tmp_path/"release.json"
    save(index, dict(internal_only=True, version=1, paths={"rebuild":"../elsewhere"}, locks={}))
    with pytest.raises(ValueError, match="authorized collection"):
        replay.run(replay.SimpleNamespace(root=root, out=root/"new", index=index))
    assert not (root/"new").exists()

def test_one_night_is_not_counted_once_per_fit():
    import math

    data = [dict(head="common", layer="selected", nms="main", source=t[0], rotation=int(t[1:]),
                 model="model", seed=s, files=43, exposure="one_provider_noise_night",
                 hours=2., alarms=0, far_per_hour=0., poisson95_if_zero=-math.log(.05)/2)
            for t in aggregate.TAGS for s in aggregate.SEEDS]
    data[0].update(alarms=8, far_per_hour=4., poisson95_if_zero=None)
    data[1].update(alarms=None, far_per_hour=None, poisson95_if_zero=None)
    hours, by_source, records = replay.summarize_night(data,"model")
    assert len(records)==33 and hours==2 and by_source["D"]["far_mean"]==2
    assert by_source["D"]["defined"]==2 and by_source["W"]["zero"]==30
    with pytest.raises(ValueError, match="missing background fit"):
        replay.summarize_night(data[1:],"model")
