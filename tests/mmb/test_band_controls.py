"""Small artificial groups. No project recordings or support counts are included."""
from itertools import product

import numpy as np
import pytest

from mmb.aggregate import SEEDS, Samples
from mmb.band_contrasts import BANDS, comparisons, describe, name, student
from mmb.events import H
from mmb.io import save, sha256
from mmb.owner import owner
from mmb.resolution import Lattice, analyze
from mmb.resolution_run import VECTORS, geometry, outcome, paired, summarize


def test_private_scope(tmp_path,monkeypatch):
    spec=dict(files=6,days=2,events=34,isolated=6,pairs=2,clips=120,background=9,
              seconds=60.,support=[2]*11,version=1,manifest="a0"*32)
    f=tmp_path/"synthetic.json"
    save(f,spec)
    monkeypatch.setenv("MMB_FIELD_SPEC",str(f))
    monkeypatch.setenv("MMB_FIELD_SHA","00"*32)
    with pytest.raises(ValueError):
        owner()
    monkeypatch.setenv("MMB_FIELD_SHA",sha256(f))
    assert owner()["usable"]==22
    save(f,dict(spec,seconds=-1))
    monkeypatch.setenv("MMB_FIELD_SHA",sha256(f))
    with pytest.raises(ValueError):
        owner()


def test_shared_draws_and_strict_margin():
    s=Samples({"W":["a","b"]})
    v=np.ones((s.n,30))
    v[:,::3]=0
    r=describe(v,s)
    assert r["by_seed"]=={"5":0.,"11":1.,"23":1.}
    assert r["value"]==pytest.approx(2/3)
    cells={name(i,j):np.full((s.n,3),i/100) for i,j in product(BANDS,repeat=2)}
    h1,h2,*rest=comparisons(cells,s,"click")
    assert len(rest)==5 and h1["value"]==pytest.approx(.12)
    assert h2["value"]==pytest.approx(-.08) and h2["digital_margin"]=="loss_exceeds_margin"
    assert h2["interval"]["defined"]==10000 and len(h2["leave_one_out"])==2
    assert comparisons(cells,s,"field",False)[0]["digital_margin"]=="insufficient_support"
    with pytest.raises(ValueError):
        describe(v[:,:1],s)


def test_reuse_same_student():
    d={}
    student(d,"P4_D8",dict(pre=8000,rate=16000,student="ab"*32))
    with pytest.raises(ValueError):
        student(d,"P4_D4",dict(pre=8000,rate=8000,student="bc"*32))


def examples():
    t=np.arange(128,dtype=np.int64)*H
    g=Lattice(0,128*H,t,t[[5,7]])
    z=np.full(len(t),-3.,np.float32)
    z[[5,7]]=3.
    a,raw=analyze(g,z,0,50,[87_500_000])
    assert raw["round_16"].tolist()==[0,0]
    sc=outcome(g,z,0,50)
    trials={k:dict(original=sc,recalibrated=sc) for k in VECTORS}
    return [dict(id="id"+j,group=j,seed=s,tag="D0",duration=g.hi,strict=j!="c",
                 reference=2,analysis=a,narrow=sc,vectors=trials) for j,s in product("abc",SEEDS)]


def test_h3_one_to_one_and_fixed_seed_counts():
    records=examples()
    r=summarize(records)
    a=r["primary"]
    assert a["files"]==a["groups"]==2 and a["annotations"]==4
    assert a["original_minus_alternative"]["value"]==1.
    b=r["controls"]["20000000"]
    assert b["round"]["round_16"]["files"]==3
    assert b["unexpected_narrowing"]["original_minus_alternative"]["value"]==0.
    assert b["vectors"]["v4.3"]["recalibrated"]["original"]==1
    assert len(b["geometry"])==155
    assert geometry(records,"round_16",2_500_000)["mean_collisions"]==2
    with pytest.raises(ValueError):
        paired(records[:-1],"round_16",2_500_000,False)


def test_locked_final_contrast_reuse(tmp_path):
    from mmb.band_species import reuse_primary
    from mmb.io import sha256, write_rows

    p=tmp_path/"32000"/"P8_D8"
    p.mkdir(parents=True)
    y=np.array([0,1])
    ids=["a","b"]
    tapes=np.array(["x","y"])
    plan=dict(ids=ids,classes=["l","r"],inner=[{},{}],outer=[0,1],rate=32000)
    probabilities=np.eye(2).tolist()
    scores=write_rows(p/"predictions.jsonl",[
        dict(id=ids[j],fold=j,truth=j,prediction=j,linked=str(tapes[j]),probability=probabilities[j])
        for j in range(2)])
    choices=[]
    for j in range(2):
        path=p/f"head-{j}.npz"
        np.savez(path,intercept=np.ones(2))
        choices.append(dict(fold=j,model=sha256(path)))
    save(p/"evaluation.json",dict(choices=choices,predictions=scores,source="fixture",cohort=32000,
                                 classes=plan["classes"],accuracy=1.,macro_f1=1.))
    save(p.parent/"paired.json",{})
    save(tmp_path/"primary.json",dict(contract="ok",pairs=sha256(p.parent/"paired.json"),
                                     evaluations={p.name:sha256(p/"evaluation.json")}))
    assert reuse_primary(tmp_path,p.name,"ok",plan,y,tapes,"fixture").all()
    for record in [(tapes,"different"),(tapes[::-1],"fixture")]:
        with pytest.raises(ValueError):
            reuse_primary(tmp_path,p.name,"ok",plan,y,*record)
    (p/"head-0.npz").write_bytes(b"changed")
    with pytest.raises(ValueError):
        reuse_primary(tmp_path,p.name,"ok",plan,y,tapes,"fixture")


def test_logistic_iteration_cap_retains_finite_candidates(monkeypatch):
    from sklearn.exceptions import ConvergenceWarning
    from mmb import species

    monkeypatch.setattr(species, "MAX_ITER", 1)
    y = np.tile(np.arange(3), 5)
    outer = np.repeat([0, 1], [3, 12])
    inner = np.repeat([-1, 0, 1, 2, 0], 3)
    plan = dict(outer=outer, inner=[dict(fold=inner)])
    x = np.random.default_rng(17).normal(size=(15, 1, 5))
    with pytest.warns(ConvergenceWarning):
        test, p, choices, state = species.nested_fold(0, x, y, 3, plan, [4])
    assert test.tolist() == [0, 1, 2] and np.allclose(p.sum(1), 1)
    assert len(choices["candidates"]) == len(species.C_VALUES)
    diag = choices["optimization"]
    assert diag["outer_iter"] == state["n_iter"][0] == 1
    assert len(diag["inner_limit"]) == diag["inner_fits"] == 12


def test_logistic_invalid_coefficients_are_fatal(monkeypatch):
    from mmb import species

    def invalid(model, x, y):
        model.coef_, model.intercept_ = np.array([np.nan]), np.ones(1)
        return model

    monkeypatch.setattr(species.LogisticRegression, "fit", invalid)
    with pytest.raises(FloatingPointError, match="coefficients"):
        species.fit(np.eye(4), np.arange(4), [0, 1, 2], [3], 1., 4)
