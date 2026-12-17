"""P4a synthetic engineering tests. No cohort or animal observations."""
from dataclasses import replace
from fractions import Fraction

import numpy as np
import pytest

from frontier_lab.event_prediction import (
    persistence_audit as audit, persistence_challenge as challenge, persistence_observers as obs,
    persistence_record as log, persistence_wiring as wiring, persistence_world as world,
)
from neuron.streams.persistence import PERIOD, REPORT, PersistenceStream

eq = np.testing.assert_array_equal


def test_nonrepeating_final_schedule():
    data = world.generate(903, "alternating")
    idx = [0, 2047, 2048, 4095, 4096, 6143, 6144, 8191, 8192, 8194, 8211]
    eq(data.theta[idx], [1, 1, 0, 0, 1, 1, 0, 0, 0, 0, 0])
    assert data.theta.sum() == 4096
    assert data.perturbation[8194].sum() == 8 and not data.persisting[6144:].any()
    eq(data.carried[8194], data.carried[8193])
    eq(data.high[8194], data.carried[8193] ^ data.perturbation[8194])
    for h in world.HORIZONS:
        mu = world.conditional("alternating", data, h)
        for change in (2048, 4096, 6144, 8192):
            for t in range(change-h-1, min(change+2, len(mu))):
                # Count the allowed persistent sites in the intermediate interval.
                n = 1 + sum(k < 2048 or 4096 <= k < 6144 for k in range(t+1, t+h))
                truth = float(Fraction(2, 5)*Fraction(71, 72)**n)
                target = np.where(data.carried[t], .5+truth, .5-truth)
                np.testing.assert_allclose(mu[t], target, atol=1e-15, rtol=0)


def test_literal_generator():
    seed, n = 930, world.LENGTH
    rng = np.random.default_rng([seed, 410])
    start = rng.random(16) < .5
    common = np.repeat(rng.random((n, 2)) < 1/144, 8, 1)
    individual = rng.random((n, 16)) < 1/144
    fate = np.repeat(rng.random((n, 2)), 8, 1)
    noise = rng.random((n, 16))
    synchronous = np.repeat(rng.random((n, 2)) < 1/8, 8, 1)
    independent = rng.random((n, 16)) < 1/8
    common[0] = individual[0] = False
    for name in world.WORLDS:
        d = world.generate(seed, name)
        eq(start, d.initial)
        shock = common
        prob = np.zeros(n)
        if name == "individual":
            shock = individual
            prob[:] = 1
        elif name == "alternating":
            prob[:2048] = prob[4096:6144] = 1
        elif name in ("fixed", "synchronous", "iid"):
            shock = np.zeros_like(common)
        else:
            prob[:] = {"shared": 1, "pulse": 0, "quarter": .25, "half": .5,
                       "three_quarters": .75}[name]
        eq(shock, d.perturbation)
        eq(prob, d.theta)
        state = start.copy()
        actual = np.empty_like(shock)
        expected = np.empty_like(shock)
        for i in range(n):
            actual[i] = state ^ shock[i]
            state = np.where(fate[i] < prob[i], actual[i], state)
            expected[i] = state
        eq(d.carried, expected)
        eq(d.high, actual)
        eq(d.persisting, (fate < prob[:, None]) & shock)
        target = {"synchronous": start ^ synchronous, "iid": start ^ independent}
        eq(d.x, target.get(name, noise < np.where(actual, .9, .1)))


def test_allocated_paths_and_mutations():
    seed = 957
    assert len(wiring.preflight(seed)) == 15
    a = wiring.build(seed, "intact")
    b = wiring.build(seed, "delayed")
    first, i = b.projections[0]
    b.graph.inputs[first][i] = replace(b.graph.inputs[first][i], delay=PERIOD-1)
    with pytest.raises(ValueError, match="altered"):
        wiring.validate(a, b, "delayed")
    with pytest.raises(ValueError):
        wiring.validate(a, a, "displaced")


def test_bounds_and_replay_dtype():
    rng = np.random.default_rng(979)
    x = rng.integers(2, size=(44, 4))
    permission = rng.integers(2, size=x.shape)
    a = audit.writes(x, permission, "intact")
    b = audit.writes(x.astype(np.uint8), permission, "intact")
    eq(a.weight, b.weight)
    with pytest.raises(ValueError):
        audit.writes(x+1, permission, "intact")
    for base in (8, 32):
        w = Fraction(0)
        retain = Fraction((base-1)**2, base**2)
        for t, y in enumerate(x[:, 0]):
            old = w*Fraction(base-1, base)
            w = w*retain+(1-retain)*int(y)
            for credit, value in ((True, old), (False, w)):
                bits = x[:t+int(not credit), 0]
                for edge in range(1, 32, 2):
                    assert audit.rational(bits, base, edge, 32, credit) == (value >= Fraction(edge, 32))


@pytest.mark.parametrize("label", wiring.CONDITIONS)
def test_recover_all_spikes_and_hash(label):
    p = wiring.build(915, label)
    x = np.random.default_rng(954).integers(2, size=(263, 16))
    data = log.capture(p, x, twin=True)
    z = PersistenceStream(p).run(x, trace=log.probes(p))
    rebuilt, history = audit.restore(p, x)
    eq(rebuilt, z.packed)
    eq(log.digest(rebuilt), data["raster_hash"])
    for i, d in enumerate(data["trace_sha"]):
        a = slice(i*log.STEP*PERIOD, (i+1)*log.STEP*PERIOD)
        eq(log.digest(z.trace[a]).encode(), d)
        eq(log.digest(rebuilt[a]).encode(), data["packed_sha"][i])
    eq(data["forecast"], history.recipient.at("read"))
    if label == "delayed":
        eq(data["received"][1:], data["permit"][:-1, p.routes])
        assert not data["received"][0].any()
    if label == "consecutive":
        prev = data["mismatch"][:-1] >= 3
        eq(data["permit"][1:], prev & (data["mismatch"][1:] >= 3))
    if label in ("no_counter", "mandatory", "frozen"):
        assert not data["received"].any()


def test_broken_spike_and_missing_modulator():
    p = wiring.build(918, "always")
    x = np.ones((11, 16), dtype=np.uint8)
    z = PersistenceStream(p).run(x, trace=log.probes(p))
    trace = z.trace.reshape(len(x), PERIOD, len(log.probes(p)), -1)[..., [6, 7, 8, 9, 11]]
    changed = z.packed.copy()
    changed[REPORT-1, -2] ^= 64
    with pytest.raises(ValueError, match="complete packed"):
        log.validate(p, x, changed, trace)
    trace[1, 7, 5:7, 1] = 0.
    with pytest.raises(ValueError, match="local M1"):
        log.validate(p, x, z.packed, trace)


def test_timing_boundary_on_other_recipient_history():
    x = np.random.default_rng(963).integers(2, size=(37, 8), dtype=np.uint8)
    for i, c in enumerate("ABAAABBAAAABA"):
        x[i, :4] = (1, 1, 0, 0) if c == "A" else (0, 0, 1, 1)
    result = challenge.assay(challenge.probe("intact"), x, True)
    eq(result["cut6_forecast"], result["forecast"][11])
    eq(result["cut5_received"][4:], 0)
    eq(result["cut6_received"][4:], 1)
    assert not np.array_equal(result["cut5_forecast"], result["forecast"][11])

def test_causal_alternatives_at_each_offset():
    p = wiring.build(914, "intact")
    x = np.random.default_rng(915).integers(2, size=(79, 16), dtype=np.uint8)

    def outcomes(xx):
        h = audit.history(p, xx)
        return h, dict(obs.causal(xx, p.donors, p.routes, h))

    state, actual = outcomes(x)
    corrupted = x.copy()
    corrupted[35:] ^= 1
    _, other = outcomes(corrupted)
    neighborhood = np.array(p.donors)[list(p.routes)]
    preceding = obs.prior(state.reference.at("read"), 1)
    count = (x != preceding)[:, neighborhood].sum(2)
    for h in world.HORIZONS:
        methods = actual[h]
        assert len(methods) == 30
        for name, values in methods.items():
            eq(values[:35], other[h][name][:35])
        eq(methods["last"], x)
        eq(methods["same_grid"], state.recipient.at("read")/16)
        low, high = methods["low"], methods["high"]
        phi = obs.features(x, low, high, neighborhood, preceding, count, state.received)
        assert phi.shape[2] == 21
        for ch in (0, 5, 11, 15):
            candidates = np.column_stack([methods[k][:, ch] for k in obs.RATES])
            w = np.full(len(obs.RATES), 1/len(obs.RATES))
            for t in range(len(x)):
                if t >= h:
                    w *= np.exp(-.5*(candidates[t-h]-x[t, ch])**2)
                    w = w/w.sum()*(127/128)+1/128/len(w)
                assert abs(w@candidates[t]-methods["share"][t, ch]) < 1e-14
            for t in (h, h+1, 49, 78):
                u = phi[:t+1-h, ch]
                y = x[h:t+1, ch]
                beta = np.linalg.solve(u.T@u+4*np.eye(21), u.T@y)
                fitted = np.clip(phi[t, ch]@beta, 0., 1.)
                assert abs(fitted-methods["ridge"][t, ch]) < 1e-13
                w = np.exp(-.5*((candidates[:len(y)]-y[:, None])**2).sum(0))
                assert abs(w@candidates[t]/w.sum()-methods["ewa"][t, ch]) < 1e-13
                for key, label in (("fit_gate", state.received), ("fit_mismatch", count)):
                    mask = label[:len(y), ch] == label[t, ch]
                    dv = (high[:len(y), ch]-low[:len(y), ch])[mask]
                    cost = (y-low[:len(y), ch])[mask]
                    a = np.clip(dv@cost/(dv@dv), 0., 1.) if dv@dv else 0.
                    assert abs(a*high[t, ch]+(1-a)*low[t, ch]-methods[key][t, ch]) < 1e-13


def test_selector_exhaustive_payments():
    rng = np.random.default_rng(944)
    n = 44
    y = rng.integers(2, size=(n, 16))
    memory = rng.integers(17, size=(n, 2, 16))
    p = wiring.build(932, "intact")
    ids = np.array(p.donors)[list(p.routes)]
    for h in world.HORIZONS:
        v = obs.p3(y, memory, ids, h)["p3_selector"]
        f, s = memory.transpose(1, 0, 2)
        for t in range(0, n, 2):
            for j in range(0, 16, 3):
                loss = []
                for k in range(5):
                    prediction = k*f+(4-k)*s
                    cost = sum(int(((prediction[i-h, ids[j]]-64*y[i, ids[j]])**2).sum())
                               for i in range(max(h, t-3), t+1))
                    loss.append(cost)
                best = int(np.argmin(loss))
                assert 64*v[t, j] == best*f[t, j]+(4-best)*s[t, j]

def test_provenance_anti_mixup(tmp_path):
    from frontier_lab.event_prediction import persistence_study as study
    from copy import deepcopy
    label = "910-always"
    resource = dict(wall=1, cpu=1, maxrss=100, rss_unit="bytes")
    parent = dict(label=label, stamp="A", assignment="B")
    first = dict(identity=parent, operation="record", record=None, resources=resource,
                 times={k: resource for k in world.WORLDS}, files={k: k+"-hash" for k in world.WORLDS})
    second = {**first, "operation": "verify", "record": "sha"}
    study.check_evidence(first, second, label, parent, "sha")
    for bad in (first, {**second, "identity": dict(parent, label="900-intact")},
                {**second, "record": "wrong"}, {**second, "times": {}},
                {**second, "files": {**second["files"], "fixed": "tampered"}},
                {**second, "resources": dict(resource, wall=-1)}):
        with pytest.raises(ValueError):
            study.check_evidence(first, bad, label, parent, "sha")
    incomplete = deepcopy(first)
    del incomplete["files"]["pulse"]
    with pytest.raises(ValueError):
        study.check_evidence(incomplete, dict(second, files=incomplete["files"]), label, parent, "sha")
    manifest = tmp_path/"x.json"
    manifest.write_text('{"a":1,"a":1}')
    with pytest.raises(ValueError, match="duplicate"):
        study.read(manifest)
    raw = tmp_path/"example.npz"
    study.archive(raw, {"q": np.arange(3)}, True)
    with pytest.raises(FileExistsError):
        study.archive(raw, {"q": np.arange(3)}, True)
    with pytest.raises(ValueError, match="changed"):
        study.archive(raw, {"q": np.arange(3)[::-1]}, False)


def test_generated_events_not_exposed_via_sensors(monkeypatch):
    import inspect
    from frontier_lab.event_prediction import persistence_study as study
    assert list(inspect.signature(log.capture).parameters) == ["p", "x", "twin"]
    assert len(list(study.order())) == 8*len(wiring.CONDITIONS)+1
    assert len(study.challenge_keys()) == 240
    assert set(study.design()["sources"]) >= {"tests/test_persistence_study.py",
                                            "neuron/streams/persistence.py", "rust/src/stream.rs"}
    d = world.generate(910, "pulse", n=183)
    p = wiring.build(910, "intact")
    called = []
    runner = PersistenceStream.run

    def instrument(self, x, *, trace=()):
        called.append(x.copy())
        return runner(self, x, trace=trace)

    monkeypatch.setattr(PersistenceStream, "run", instrument)
    log.capture(p, d.x)
    eq(np.concatenate(called), d.x)

@pytest.mark.parametrize("attack", ["tail_spike", "early_release", "teaching", "receipt",
                                    "off_phase", "potential", "current", "nonfinite"])
def test_reject_corrupt_cut(monkeypatch, attack):
    from neuron.streams.graph import Stream
    x = np.random.default_rng(965).integers(2, size=(37, 8), dtype=np.uint8)
    for i, c in enumerate("ABAAABBAAAABA"):
        x[i, :4] = (1, 1, 0, 0) if c == "A" else (0, 0, 1, 1)
    p = challenge.probe("intact")
    cut_branch = Stream.cut_branch

    def altered(self, ports):
        result = cut_branch(self, ports)
        simulate = result.run

        def inject(*args, **kwargs):
            packet = simulate(*args, **kwargs)
            raster = packet.packed.copy()
            wave = packet.trace.copy()
            if len(raster) == 24*PERIOD and attack == "tail_spike":
                j = p.estimates[4]
                raster[-2, j//8] ^= 1 << (j%8)
            if len(raster) == 43 and attack == "early_release":
                j = p.regions["release"][4]
                raster[30:32, j//8] ^= 1 << (j%8)
            if len(raster) == 24*PERIOD and attack == "teaching":
                wave[7, 12, 7] = 1.
            if len(raster) == 43 and attack == "receipt":
                wave[0, -4, 9] = 1.
            if len(raster) == 43 and attack == "off_phase":
                wave[1, -4, 9] = 1.
            if len(raster) == 43 and attack == "potential":
                wave[0, -4, 10] = .5
            if len(raster) == 24*PERIOD and attack == "current":
                wave[39, -4, 11] = .25
            if len(raster) == 43 and attack == "nonfinite":
                wave[-2, 125, 3] = np.nan
            return replace(packet, packed=raster, trace=wave)

        result.run = inject
        return result

    monkeypatch.setattr(Stream, "cut_branch", altered)
    with pytest.raises(ValueError, match="raster|analog|receipt"):
        challenge.assay(p, x, True)


def test_no_delivery_is_a_measurement():
    x = np.zeros((37, 8), dtype=np.uint8)
    d = challenge.assay(challenge.probe("intact"), x, True)
    assert not d["timing_active"]
    eq(d["cut5_forecast"], d["cut6_forecast"])

def test_gates_distinguish_losses_ties_and_empty_subgroups():
    from frontier_lab.event_prediction import persistence_score as score
    from copy import deepcopy
    seed = 913
    labels = (*wiring.CONDITIONS, "share", "hindsight", "same_grid", "same_continuous",
              "filter_group", "base_truth")

    def group(label):
        value = .1 if label == "intact" else .11
        return dict(G=value, C=value)

    def series(label):
        window = {k: dict(rate=group(label), duty=[7 if k == "persistent" else 1, 10])
                  for k in ("persistent", "transient")}
        return {1: dict(spike=group(label), windows=window)}

    def build(name):
        effect = float(name == "synchronous")
        return dict(scores={1: {k: group(k) for k in labels}},
                    neural={k: series(k) for k in labels},
                    diagnostics={k: dict(issued=[8 if name == "shared" else 2, 10],
                                         bias=dict(b=effect*(k == "raw"), e=effect*(k == "raw")))
                                 for k in labels})

    challenge_pass = dict(intact=True, boundary={seed: True})
    cases = {k: build(k) for k in world.WORLDS}
    for key in ("hindsight", "same_grid", "same_continuous", "filter_group", "base_truth", "tie_high"):
        cases["shared"]["scores"][1][key] = dict(G=0., C=0.)
    cases["individual"]["scores"][1]["displaced"] = dict(G=.101, C=.101)

    def evaluate(sample, metric="G"):
        return score.passes(seed, sample, challenge_pass, metric)["passed"]

    assert all(evaluate(cases).values()) and all(evaluate(cases, "C").values())
    shifted = deepcopy(cases)
    shifted["shared"]["scores"][1]["share"]["G"] = .1
    assert not evaluate(shifted)["competitive"] and evaluate(shifted)["primary"]
    assert evaluate(shifted, "C")["competitive"]
    shifted["pulse"]["scores"][1]["mandatory"]["G"] = .098+5e-13
    assert not evaluate(shifted)["primary"] and evaluate(shifted, "C")["primary"]
    shifted["pulse"]["scores"][1]["mandatory"]["G"] = .098+2e-12
    assert evaluate(shifted)["primary"]
    shifted["shared"]["diagnostics"]["intact"]["issued"] = [0, 0]
    assert not evaluate(shifted)["primary"]
    assert not score.duty_gap([6, 10], [2, 5])
    assert score.duty_gap([61, 100], [2, 5])
    shifted["alternating"]["neural"]["intact"][1]["windows"]["persistent"]["duty"] = [0, 0]
    assert not evaluate(shifted)["transfer"]
    shifted["synchronous"]["diagnostics"]["intact"]["bias"]["e"] = 1.
    assert not evaluate(shifted)["bias"]
    challenge_pass["boundary"][seed] = False
    assert not evaluate(cases)["primary"]


def test_no_restart_at_scoring_boundary():
    from frontier_lab.event_prediction import persistence_measures as m
    x = np.random.default_rng(962).integers(2, size=(world.LENGTH, 4))
    admitted = x[:, ::-1].astype(bool)
    w = obs.variable(x, admitted)
    result = m.covariance(x, w, admitted)
    expected = (w[world.END-1]-w[world.START-1])/(world.END-world.START)
    np.testing.assert_allclose(result["drift"], expected, atol=1e-14, rtol=0)
    w[world.START-1] = 0
    with pytest.raises(ValueError, match="finite-horizon"):
        m.covariance(x, w, admitted)

def test_input_binding_not_just_duplicate_reproduction(monkeypatch, tmp_path):
    from frontier_lab.event_prediction import persistence_study as study
    def independent(h, j, shift, prefix):
        return np.random.default_rng([988, h, j, shift, prefix]).integers(2, size=(37, 8),
                                                                       dtype=np.uint8)
    monkeypatch.setattr(challenge, "make_input", independent)
    tapes = study.probe_inputs()
    assert len(set(tapes.values())) == 48 and len(tapes) == 240
    k = challenge.key("count", 0, 2, 1, 0)
    path = tmp_path/"check.npz"
    x = independent(0, 0, 2, 1)
    wrong = x.copy()
    wrong[-1, -1] ^= 1
    np.savez(path, input=x)
    study.assigned(path, k, tapes)
    for fake in (wrong, x.astype(int), x.reshape(8, 37), independent(0, 1, 2, 1)):
        np.savez(path, input=fake)
        with pytest.raises(ValueError, match="assignment"):
            study.assigned(path, k, tapes)
    cfg = {"probe_circuits": study.probe_circuits()}
    study.check_probe_anatomy(tmp_path, cfg, True)
    with pytest.raises(ValueError, match="changed"):
        (tmp_path/"intact.z").write_bytes((tmp_path/"raw.z").read_bytes())
        study.check_probe_anatomy(tmp_path, cfg, False)
