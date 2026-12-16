"""Causal timing and observer identities on separate construction fixtures."""
from fractions import Fraction

import numpy as np
import pytest

from frontier_lab.event_prediction import age_study as study
from frontier_lab.event_prediction.age_score import (
    UNITS, attenuation, check_timing, metrics, origin_masks, paid, signs,
)
from frontier_lab.event_prediction.pool_audit import groups, prior
from frontier_lab.event_prediction.pool_record import capture, restore
from neuron.streams.pooling import GATE, PERIOD, PoolStream, pooling


def test_physical_delay_is_a_single_contact_change_per_return():
    study.preflight(964)
    p, _, _ = study.assemble(964, "intact_0")
    q, _, _ = study.assemble(964, "intact_19")
    assert p.graph.cells == q.graph.cells
    assert p.graph.regions == q.graph.regions
    diff = [(i, k) for i, (a, b) in enumerate(zip(p.graph.inputs, q.graph.inputs, strict=True))
            for k, (left, right) in enumerate(zip(a, b, strict=True)) if left != right]
    assert sorted(p.returns) == sorted(diff)
    assert all(q.graph.inputs[i][k].delay == 3 for i, k in diff)
    for settings in (dict(advice_delay=1), dict(relay_depth=19, advice_delay=20),
                     dict(relay_depth=-1), dict(relay_depth=True), dict(advice_delay=.5)):
        with pytest.raises(ValueError):
            pooling(((0,), (1,)), (1, 0), **settings)


def test_small_delayed_projection_has_complete_state_parity():
    from formal.verify_streams import reference, sparse
    p = pooling(((0,), (1,)), (1, 0), horizons=(1,), slots=2, bins=2,
                window=1, relay_depth=19, advice_delay=19)
    y = np.random.default_rng(942).integers(0, 2, (48, 2))
    x = np.zeros((480, 3), np.float32)
    x[::PERIOD, :2] = y
    x[0, 2] = 1
    actual = sparse(p.graph, x)
    assert actual[:, p.delivered, 1].any() and actual[:, p.report, 1].any()
    for native in (True, False):
        exact = reference(p.graph, x, native)
        np.testing.assert_allclose(actual, exact, rtol=0, atol=1e-12)
        np.testing.assert_array_equal(actual[:, :, 1:3], exact[:, :, 1:3])
        np.testing.assert_array_equal(actual[:, :, 9:], exact[:, :, 9:])


def test_deferred_advice_uses_recent_recipient_with_matched_payment_counts():
    seed = 978
    y = study.generate(seed, "shared")[0][:384]
    donors, address = groups([0]*8+[1]*8, seed)
    results = {}
    for delay in study.DELAYS:
        for case in study.DIRECT:
            name = f"{case}_{delay}"
            p, _, _ = study.assemble(seed, name)
            data = capture(p, y, "intact", at=128)
            results[name] = data
            z = PoolStream(p).run(y)
            np.testing.assert_array_equal(np.concatenate(list(restore(p, data, step=33))), z.packed)
            base = z.spikes(p.gates)
            assert np.any(base)
            for j, cells in enumerate(p.relayed, start=1):
                train = z.spikes(cells)
                assert not train[:PERIOD*j].any()
                np.testing.assert_array_equal(train[PERIOD*j:], base[:-PERIOD*j])
            assert len(data["cut_change_ticks"]) > 0
            assert data["cut_change_ticks"][0]%PERIOD == 6
            assert np.all(z.spikes(p.delivered).nonzero()[0]%PERIOD == GATE)
    check_timing(results, y, np.array(donors), np.array(address))
    # The observer fails even when a substituted transmission has the
    # same candidates and identical aggregate activity upstream.
    results["intact_19"]["forecast"] = results["intact_0"]["forecast"]
    with pytest.raises(ValueError, match="physical selector delay"):
        check_timing(results, y, np.array(donors), np.array(address))


def test_matched_ages_agree_only_on_the_candidate_currents():
    y = np.random.default_rng(974).integers(0, 2, (233, 4), dtype=np.uint8)
    m = np.random.default_rng(990).integers(0, 17, (233, 2, 4), dtype=np.uint8)
    groups_ = np.array([[0, 3], [1, 2]])
    terms = [paid(y, m, groups_, lag, 20-lag) for lag in study.INTERVALS]
    for a, v, x in terms[1:]:
        np.testing.assert_array_equal(a, terms[0][0])
        np.testing.assert_array_equal(v, terms[0][1])
        assert np.any(x != terms[0][2])
    with pytest.raises(ValueError):
        prior(m, -1)


def test_exact_timing_signs_and_known_origin_masks():
    y = np.array([0, 0, 1, 1, 1])
    s = np.array([1, -1, -1, 1, 1])
    for a, b, unit in ((np.array([4, 63, 8, 16, 21]), np.array([18, 55, 26, 3, 12]), UNITS),
                       (y, 1-y, 1)):
        binary = []
        for h in study.HORIZONS:
            ratio = attenuation("shared", h)
            r = Fraction(71, 72)**h
            assert r == Fraction(*ratio)
            mu = .5+.4*float(r)*s
            out = metrics(a, b, s, unit, y, mu, ratio)
            exact = sum(((Fraction(int(q-p), unit)) *
                         (Fraction(int(q+p), unit)-1-Fraction(4*int(sign), 5)*r))
                        for p, q, sign in zip(a, b, s, strict=True))/len(a)
            assert float(exact) == out["C"]
            assert abs(out["G"]-np.mean((b/unit-y)**2-(a/unit-y)**2)) < 1e-13
            if unit == 1:
                assert out["U"] == 0
                binary.append(np.sign(out["C"]))
        if binary:
            assert len(set(binary)) == 1
    assert metrics(a[:0], b[:0], s[:0], unit, y[:0], mu[:0], ratio) is None
    events = np.zeros((study.LENGTH, 16), bool)
    events[507, 2] = events[532, 2] = True
    m = origin_masks(events)
    assert np.all(m["early"][:52, 2]) and not m["early"][52:, 2].any()
    assert m["late"][:, 1].all()
    np.testing.assert_array_equal(signs(~events, events[0], "shared"), np.where(events, -1, 1))
    np.testing.assert_array_equal(signs(~events, events[0], "pulse"), -1)


def test_specificity_comparison_rejects_exact_ties_near_float_boundaries():
    from frontier_lab.event_prediction.age_score import exact
    n = 90112
    a = np.zeros(n, np.int64)
    ones = np.ones(n, np.int64)
    mu = np.full(n, .5+.4*(71/72))
    def measure(i):
        q = a.copy()
        q[:i] = 1
        return metrics(a, q, ones, 64, a, mu, (71, 72))
    for scale, i, j in (("G", 1, 3), ("C", 13, 1)):
        x, y, z, w = map(measure, [i, i-1, j, j-1])
        assert exact(x, scale)-exact(y, scale) == exact(z, scale)-exact(w, scale)
        for row in (x, y, z, w):
            assert abs(row["C"]-(row["U"]-.8*(71/72)*row["Z"])) < 1e-15
            assert row["events"] == 0
