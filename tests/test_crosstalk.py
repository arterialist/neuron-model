"""Excluded construction tests. The paired endpoint belongs to the study."""
from dataclasses import replace

import numpy as np
import pytest

from frontier_lab.event_prediction.crosstalk import (
    CHANNELS, GAPS, PERIOD, anatomy, equal, inspect_grades, inspect_pulses, observer,
    probes, random_stream, routing, stimulus, upstream,
)


def test_ports_and_permutation_direction():
    pi = np.tile((np.arange(32)+3) % 32, (CHANNELS, 1))
    a = anatomy(33, "permuted", pi)
    for i in range(CHANNELS):
        for j in range(32):
            early, echo, extra = a.graph.inputs[a.forecast.relay[32*i+j]]
            assert early.src == echo.src == a.cues[32*i+j]
            assert extra.src == a.cues[32*i+(j-3) % 32]
            assert [e.delay for e in (early, echo, extra)] == [0, 42, 9]
    with pytest.raises(ValueError):
        routing("permuted", pi.astype(float))
    pi[:, 1] = 1
    with pytest.raises(ValueError):
        anatomy(33, "permuted", pi)
    with pytest.raises(ValueError):
        anatomy(1, "identity")
    with pytest.raises(ValueError):
        stimulus(np.ones((17, CHANNELS), int))


@pytest.mark.parametrize("gap", GAPS)
def test_splits_suffix_and_fault(gap):
    data, p = random_stream(913)
    x = data[:43]
    a = anatomy(gap, "permuted", p)
    ports = probes(a, False)
    z, t = stimulus(x), 17
    expected = observer(x, gap, "permuted", p)
    stream = a.graph.compile()
    out = stream.run(z, PERIOD, trace=ports)
    inspect_pulses(a, out, x, expected, gap, "permuted")
    inspect_grades(a, out, x, expected, gap, ports)
    upstream(a, out, x, ports)
    assert (expected["faults"].sum() > 0) == (gap < 34)
    split = a.graph.compile()
    first = split.run(z[:t], PERIOD, trace=ports)
    second = split.run(z[t:], PERIOD, trace=ports)
    equal(np.vstack((first.packed, second.packed)), out.packed)
    equal(np.vstack((first.trace, second.trace)), out.trace)
    z[t:, :-1] = 1-z[t:, :-1]
    new = a.graph.compile().run(z, PERIOD, trace=ports)
    equal(new.trace[:t*PERIOD], first.trace)
    equal(new.packed[:t*PERIOD], first.packed)
    inverse = observer(x, gap, "permuted", np.argsort(p))
    with pytest.raises(AssertionError):
        inspect_pulses(a, out, x, inverse, gap, "permuted")


@pytest.mark.parametrize("case", ["swap", "identity", "masked", "swap_frozen",
                                   "identity_frozen", "removed"])
def test_perturbations_and_corrupt_history(case):
    x = random_stream(971)[0][:18]
    a = anatomy(33, case)
    inp = stimulus(x)
    ports = probes(a, True)
    out = a.graph.compile().run(inp, PERIOD, trace=ports)
    theory = observer(x, 33, case)
    inspect_pulses(a, out, x, theory, 33, case)
    inspect_grades(a, out, x, theory, 33, ports)
    broken = replace(out, trace=out.trace.copy(), packed=out.packed.copy())
    broken.trace[100, 0, 8] += 2**-24
    with pytest.raises(AssertionError):
        inspect_grades(a, broken, x, theory, 33, ports)
    id0 = a.graph.regions["read"][0]
    broken.packed[8, id0//8] ^= 1 << (id0 % 8)
    with pytest.raises(AssertionError):
        inspect_pulses(a, broken, x, theory, 33, case)


@pytest.mark.parametrize("reverse", (False, True))
def test_endpoint_indexes_subset_of_physical_channels(reverse):
    from frontier_lab.event_prediction.crosstalk import A, B, FOCI, SIZE, TRACE
    from frontier_lab.event_prediction.crosstalk_study import endpoint
    expected = {"cue": np.zeros((SIZE, CHANNELS), int)}
    channels = list(FOCI[::-1] if reverse else FOCI)
    expected["cue"][:4, channels] = [[B, B], [17, 17], [2, 2], [12, 4]]
    expected["cue"][4:, channels] = np.tile([[A, B], [B, A]], ((SIZE-4)//2, 1))
    observation = np.zeros((SIZE, CHANNELS, 8), bool)
    observation[:, channels, :4] = True
    votes = np.zeros((SIZE, CHANNELS), bool)
    trace = np.zeros((SIZE*PERIOD, 24, len(TRACE)), np.float64)
    trace[222, :12, 0] = 1.
    trace[222, 12:, 0] = 2.
    result = endpoint(observation, votes, expected, trace, reverse, 33, "swap_frozen")
    assert result["contrast"] == 0.
    assert result["first_before"][0][0] == (2. if reverse else 1.)
