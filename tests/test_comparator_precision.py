"""Regression for an exactly representable weight lost to adjacent soma cancellation."""
import numpy as np
import pytest

from formal.verify_streams import reference, sparse, tensor
from neuron.streams.competition import oscillator
from neuron.streams.graph import Graph
from neuron.streams.prospective import prospective


def adjacent(bins, spacing):
    g = Graph()
    birth, cue, motor, outcome = g.sensors("drive",4)
    clock = oscillator(g,"clock",birth,8)
    p = prospective(g,"future",[cue],[motor],[outcome],clock,period=8,context_tick=2,
                    motor_tick=7,outcome_tick=1,bins=bins,eta=float(spacing*2*bins))
    x = np.zeros((8,4),np.float32)
    x[0,0] = x[2,1] = 1.
    return g,p,x


@pytest.mark.parametrize("bins",[1,4,8])
@pytest.mark.parametrize("units",[1,2,3])
def test_off_then_unpaired_read(bins,units):
    # The clock issues an OFF before any committed choice. It sets S=-1
    # one tick before the query. The cue should remain below threshold.
    spacing = units*2.**-24
    g,p,x = adjacent(bins,spacing)
    baseline = reference(g,x,False)
    post = p.comparator.start
    assert baseline[3,post,0]==-1.
    assert baseline[4,post,0]==.5-spacing
    assert not baseline[:,p.comparator,1].any()
    assert not baseline[:,p.readouts[0],1].any()
    for observed in (reference(g,x,True),sparse(g,x),tensor(g,x)):
        np.testing.assert_array_equal(observed[:,:,[1,2]],baseline[:,:,[1,2]])
        np.testing.assert_array_equal(observed[:,:,9:],baseline[:,:,9:])
        np.testing.assert_array_equal(observed[4,post,0],.5-spacing)
        np.testing.assert_allclose(observed,baseline,rtol=0.,atol=1e-6)
