"""Independent pulse schedules, an occurrence oracle and adverse overlaps."""
import numpy as np
import pytest

from formal.verify_streams import reference, sparse, tensor
from neuron.streams.association import association
from neuron.streams.graph import Graph


def fixture(n=5, groups=2, width=4, frozen=False):
    g = Graph()
    rows = [g.sensors(f"cue{i}", n) for i in range(groups)]
    teachers = g.sensors("teacher",width)
    return g,association(g,"trace",rows,teachers,frozen=frozen)


def drive(n, groups, width, length, seed):
    x = np.zeros((length,n*groups+width),np.float32)
    rng = np.random.default_rng(seed)
    for k in range(length-3):
        for group in range(groups):
            cue = int(rng.integers(n+1))
            if cue<n:
                x[k,group*n+cue] = 1
        if k%4==0:
            x[k,groups*n+int(rng.integers(width))] = 1
    return x


@pytest.mark.parametrize("seed",[11,23,44,77])
@pytest.mark.parametrize("frozen",[False,True])
def test_recurrence_and_inactive_gaps(seed,frozen):
    n, groups, width, length = 23,3,5,432
    g,v = fixture(n,groups,width,frozen)
    ports = [(j,i) for j in v.cells for i in range(n+1)]
    x = drive(n,groups,width,length,seed)
    a = g.compile()
    out = a.run(x,trace=ports)
    expected = np.zeros((length,groups,width),np.uint8)
    stored = np.zeros((groups,width,n))
    weights = out.trace[:,:,8].reshape(length,groups,width,n+1)
    for tick in range(1,length):
        on = x[tick-1,-width:]
        for group in range(groups):
            incoming = x[tick-1,group*n:(group+1)*n]
            expected[tick,group] = (stored[group] @ incoming + on >= .5)
            if not frozen:
                stored[group] = np.minimum(1.,stored[group]+np.outer(on,incoming)*.5)
        np.testing.assert_array_equal(weights[tick,:,:,:-1],stored)
        np.testing.assert_array_equal(weights[tick,:,:,-1],1.)
    np.testing.assert_array_equal(out.spikes(v.cells).reshape(expected.shape),expected)
    np.testing.assert_array_equal(out.spikes(v.multiple)[1:],expected[:-1].sum(-1)>1)
    split = g.compile()
    before = split.run(x[:177])
    after = split.branch().run(x[177:])
    np.testing.assert_array_equal(out.packed,np.concatenate((before.packed,after.packed)))


def test_high_degree_does_not_force_a_false_on():
    n=175
    g,v = fixture(n,1,3)
    x = np.zeros((64,n+3))
    x[0,[59,n+2]]=1
    x[1:17,59]=1
    x[17,[71,n]]=1
    x[18,71]=1
    x[19,[71,n+1]]=1
    x[20,71]=1
    x[21:,59]=1
    p = [(v.cells[2],i) for i in (59,71,n)]
    z = g.compile().run(x,trace=p)
    np.testing.assert_array_equal(z.spikes(v.cells)[19],[1,0,0])
    np.testing.assert_array_equal(z.spikes(v.cells)[21],[1,1,0])
    assert z.spikes(v.multiple)[22,0]==1
    np.testing.assert_array_equal(z.trace[1:,:,8],np.tile([.5,0.,1.],(63,1)))
    assert z.trace[18,0,5]>1  # a prior spike can still fall in the learning window


def test_teacher_alone_is_not_a_memory_and_overlap_can_block_learning():
    g,v = fixture(2,1,2)
    x = np.zeros((8,4))
    x[0,2] = 1
    x[1,:3] = 1
    x[2,0] = 1
    x[3,[0,2]] = 1
    x[4,0] = 1
    engine = g.compile()
    z = engine.branch().run(x,trace=[(v.cells[0],0)])
    np.testing.assert_array_equal(z.spikes(v.cells[0:1])[:,0],[0,1,1,0,1,1,0,0])
    assert z.trace[2,0,6]==2 and z.trace[2,0,7]==1
    assert z.trace[2,0,8]==0 and z.trace[4,0,8]==.5
    broken = engine.cut_branch([(v.cells[0],2)]).run(x)
    assert not broken.spikes(v.cells).any()


def test_reference_trajectories():
    g,_ = fixture(5,2,3)
    x = drive(5,2,3,55,935)
    original = reference(g,x,False)
    for observed,tol in ((reference(g,x,True),1e-12),(sparse(g,x),1e-12),(tensor(g,x),1e-6)):
        np.testing.assert_allclose(observed,original,atol=tol,rtol=0)
        np.testing.assert_array_equal(observed[:,:,1:3],original[:,:,1:3])
        np.testing.assert_array_equal(observed[:,:,9:],original[:,:,9:])


def test_input_geometry():
    g = Graph()
    v = g.sensors("x",4)
    with pytest.raises(ValueError):
        association(g,"empty",[[]],v[2:])
    with pytest.raises(ValueError):
        association(g,"duplicate",[(0,0)],v[2:])
    with pytest.raises(ValueError):
        association(g,"reuse",[v],v[2:])
    with pytest.raises(IndexError):
        association(g,"missing",[(5,)],v[2:])
    projection = association(g,"ok",[v[:2]],v[2:])
    with pytest.raises(IndexError):
        projection.outcomes(-1)


def test_shared_instructor_also_registers_a_concurrent_query_in_another_group():
    g,v = fixture(2,2,3)
    x = np.zeros((10,7))
    x[0,[0,3,4]] = 1
    x[1,[1,4]] = 1
    x[2,[0,3]] = 1
    x[3,[0,5]] = 1
    x[4,0] = 1
    x[5,[0,6]] = 1
    x[6,0] = 1
    z = g.compile().run(x)
    np.testing.assert_array_equal(z.spikes(v.outcomes(1))[3],[1,0,0])
    assert z.spikes(v.outcomes(0))[5].sum()==2
    assert z.spikes(v.outcomes(0))[7].sum()==3
    np.testing.assert_array_equal(z.spikes(v.multiple)[[6,8]],[[1,0],[1,0]])
