from dataclasses import replace
import numpy as np
import pytest

from mmb.context import Scene, NS, splice, triple, validate_fbank


def case():
    scene = Scene("wav",1,0,40000,20000,(20000*NS,),((0,115000),),((60000,68000),))
    return scene,np.random.default_rng(17).normal(size=115000).astype(np.float32)


def test_exclusions_and_noop():
    s,x = case()
    assert triple(replace(s,covered=()),x) is None
    assert triple(replace(s,toa_ns=(20000*NS,21600*NS)),x) is None
    assert triple(replace(s,first=18300),x) is None
    for z in splice(x,18600,21400,x[:18600],x[21400:]):
        np.testing.assert_array_equal(x,z)


def test_continuous_and_composite_donors():
    s,x = case()
    for composite in (False,True):
        (original,edited,seam),info = triple(s,x,composite)
        assert info == triple(s,x,composite)[1]
        for side in ("left","right"):
            starts=info[side]
            assert all(i%16==0 for i in starts)
            for i in starts:
                end=i+(1280 if composite else 18600)
                assert end <= 60000 or i>=68000
                assert end <= 18200 or i>=21800
            assert all(a!=b for a,b in zip(starts,starts[1:]))
        assert not np.array_equal(original,edited)
        assert not np.array_equal(seam,edited)
        assert np.array_equal(original[18600:21400],edited[18600:21400])
        assert np.array_equal(seam[18280:21720],edited[18280:21720])
        assert np.array_equal(seam[:18200],original[:18200])
        assert np.array_equal(seam[21800:],original[21800:])


def test_guarded_filterbank():
    x=np.zeros((3,100,2))
    x[1,:16] = 2.
    validate_fbank(x,1)
    x[1,16] = 1.
    with pytest.raises(ValueError,match="protected"):
        validate_fbank(x,1)
