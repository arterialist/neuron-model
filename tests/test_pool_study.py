"""Engineering trials only. Never run the research cohort or short-history search here."""
from itertools import product

import numpy as np
import pytest

from frontier_lab.event_prediction import pool_study as study
from frontier_lab.event_prediction.pool_observers import (
    access, decomposition, past_estimators, posterior,
)
from frontier_lab.event_prediction.pool_record import capture, digest, keep_anatomy, restore
from neuron.streams.pooling import pooling


def test_physical_controls_and_inert_rewire_fail_closed(monkeypatch):
    study.preflight(988)
    def broken(*args, **kwargs):
        kwargs.pop("spread_order")
        return pooling(*args, **kwargs)
    monkeypatch.setattr(study, "pooling", broken)
    with pytest.raises(ValueError, match="incorrect donor"):
        study.preflight(988)


@pytest.mark.parametrize("name", ["intact", "displaced_D", "displaced_V", "no_return",
                                  "frozen", "no_teacher", "competition"])
def test_trial_capture_and_spike_reconstruction(name, tmp_path):
    arm, case, order = study.wiring(948, name)
    y = study.world(947, "independent")[0][:384]
    path = tmp_path/"wiring.z"
    h = keep_anatomy(path, arm, True)
    assert keep_anatomy(path, arm, False) == h
    intact = name == "intact"
    if not intact:
        with pytest.raises(ValueError, match="changed contact or cell"):
            keep_anatomy(path, study.wiring(948, "intact")[0], False)
    data = capture(arm, y, case, at=128 if intact else None, spread_order=order)
    assert data["pre_read"].shape == (384, 2)
    if intact:
        assert data["branch_tick"] == 1280
        assert np.any(data["cut_response"] != data["response"][128:256])
        assert data["cut_change_ticks"][0]%10 == 6
    before = data["packed_sha"][1]
    data["response"][135, 1, 3] ^= 1
    second = list(restore(arm, data, name == "no_return"))[1]
    assert digest(second) != before


@pytest.mark.parametrize("name", study.WORLDS)
def test_posterior_by_enumerating_every_latent_path(name):
    # Integrate over complete sign and transition paths, including the future.
    y = np.array([[1, 0], [1, 1], [0, 0]], np.uint8)
    got = posterior(y, name, np.array([[1], [0]]), (1,))[-1, 0]
    total = np.zeros(2)
    mass = 0.
    n = (2 if name == "independent" else 1) * 3
    for start in product((0, 1), repeat=2):
        for events in product((0, 1), repeat=n):
            if name == "stationary" and any(events):
                continue
            p = 0.25*(1/144)**sum(events)*(143/144)**(n-sum(events))
            v = np.asarray(events).reshape(3, -1)
            if name != "pulse":
                v = np.cumsum(v, 0)%2
            high = np.concatenate([np.array(start)[None, :], np.array(start)^v])
            prob = np.where(high, .9, .1)
            likelihood = p*np.where(y, prob[:3], 1-prob[:3]).prod()
            mass += likelihood
            total += likelihood*prob[-1]
    np.testing.assert_allclose(got, total/mass, atol=1e-14, rtol=0)


def test_observers_see_only_matured_predictions_and_no_suffix():
    rng = np.random.default_rng(954)
    y = rng.integers(0, 2, (316, 4), np.uint8)
    q = rng.integers(0, 17, (316, 2, 4), np.uint8)
    groups = np.array([[2, 3], [2, 3], [0, 1], [0, 1]])
    for h in (1, 4, 20):
        before, d, v = past_estimators(y[:198], q[:198], groups, h)
        full, _, _ = past_estimators(y, q, groups, h)
        for key in before:
            np.testing.assert_array_equal(before[key], full[key][:198])
        f, s = q.astype(float).transpose(1, 0, 2)/16
        for i in (0, h-1, h, h+3, 50, 197):
            u = np.arange(max(h, i-3), i+1)
            rows = np.s_[u-h, 2:]
            d0 = ((s[rows]-y[u, 2:])**2-(f[rows]-y[u, 2:])**2).sum()
            assert d[i, 0] == d0*256
            assert v[i, 0] == ((s[rows]-f[rows])**2).sum()*256
            for name in ("past_ls", "sign_ls", "exponential"):
                t = np.arange(max(0, i-h+1))
                if name == "sign_ls":
                    t = t[(d[t, 0] > 0) == (d[i, 0] > 0)]
                a = f[t, 0]-s[t, 0]
                b = y[t+h, 0]-s[t, 0]
                if name == "exponential":
                    grid = np.arange(5)/4
                    w = np.exp(-.5*((a[:, None]*grid-b[:, None])**2).sum(0))
                    alpha = w@grid/w.sum()
                else:
                    alpha = np.clip(a@b/(a@a), 0, 1) if a@a else 0.
                expected = s[i, 0]+alpha*(f[i, 0]-s[i, 0])
                assert abs(before[name][i, 0]-expected) < 1e-13
        alpha = access(y, q, groups, h)[2]
        decomposition(f, s, alpha, full["remote_ls"], y)
        with pytest.raises(ValueError, match="timing identity"):
            decomposition(f, s, alpha, full["remote_ls"]+1, y)


def test_world_marginals_and_focal_restriction():
    x, truth = zip(*(study.world(961, label) for label in study.WORLDS))
    for a in truth:
        np.testing.assert_array_equal(a["initial"], truth[0]["initial"])
        np.testing.assert_array_equal(a["initial"], a["high"][0])
    assert not truth[2]["event"].any()
    np.testing.assert_array_equal(truth[0]["event"], truth[3]["event"])
    np.testing.assert_array_equal(truth[0]["high"][1:] ^ truth[0]["high"][:-1],
                                  truth[0]["event"][1:])
    np.testing.assert_array_equal(truth[3]["high"] ^ truth[3]["initial"], truth[0]["event"])
    same = truth[3]["high"] == truth[2]["high"]
    np.testing.assert_array_equal(x[3][same], x[2][same])
    assert np.any(x[3][~same] != x[2][~same])


def test_tiny_posterior_can_recover_after_almost_certain_initial_run():
    y = np.repeat([0, 1], [512, 514]).reshape(-1, 1).astype(np.uint8)
    p = posterior(y, "stationary")
    np.testing.assert_array_equal(p[1023], .5)
    assert np.all(p[1022] < .5) and np.all(p[1024] > .5)
    # For pulse, bin 0 cannot be a pulse but every later observation can.
    flipped = posterior(y, "pulse")
    assert np.all(flipped[1023] < .5) and np.all(flipped[-1] > .5)
    mixed = posterior(np.repeat(y, 2, axis=1), "pulse", np.array([[1], [0]]))
    assert np.all(mixed[1023] < .5) and np.all(mixed[-1] > .5)


def test_calibration_decile_edges_and_open_conditional_support():
    from frontier_lab.event_prediction.pool_score import deciles
    edges = np.array([0., .1, .5, np.nextafter(.9, 0), .9, 1.])
    np.testing.assert_array_equal(deciles(edges), [0, 1, 5, 8, 9, 9])
    for bit, group in ((0, 1), (1, 8)):
        p = posterior(np.full((2048, 2), bit), "stationary")[-1]
        np.testing.assert_array_equal(deciles(p, informed=True), group)
    with pytest.raises(ValueError, match="Bayes support"):
        deciles(edges, informed=True)
