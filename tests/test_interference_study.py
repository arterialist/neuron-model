"""Instrument checks only. No registered wiring and tape combination is stimulated."""
from collections import Counter
from dataclasses import replace
import io
import json

import numpy as np
import pytest

from neuron.streams.interference import deliver, afferents
from frontier_lab.event_prediction import interference_study as study
from frontier_lab.event_prediction.interference_certificate import audit, selected
from frontier_lab.event_prediction.interference_design import Panel, stimulus, CASES, partitions
from frontier_lab.event_prediction.interference_export import export, invert, isolated
from frontier_lab.event_prediction.interference_record import initial, observe, confirm
from frontier_lab.event_prediction.interference_score import distance, score, inversion, Checks


RING = tuple(tuple(sorted((j, (j+1) % 8))) for j in range(8))
DENSE = tuple((j,) for j in range(8))*2+(tuple(range(8)),)*2
SCRIPT = ((3, 0, 9), (4, 1, 23), (2, 0, 7), (4, 1, 3))


class Fixture(Panel):
    def supports(self):
        return RING if self.d == 3 else DENSE

    def script(self, k):
        # Distinct conditioning dose on a ring with shared neighboring supports.
        return ((k[0], 1, 2),)+super().script(k)

    def payments(self, k):
        return 2+super().payments(k)


def fixture():
    return (Fixture("invert", 3, 9467, 4, "count"),)


def test_symbolic_plan():
    jobs = study.registered()
    book = study.plan(jobs)
    assert book["samples"]*24 == 91488960
    total = Counter()
    lengths = Counter()
    for p in jobs:
        keys = list(p.keys())
        total[p.family] += len(keys)
        lengths[p.h] += len(keys)
    assert total == dict(invert=19344, reverse=1344, survivor=2016, lower=792, dose=4608)
    assert lengths == {1: 6640, 4: 15568, 20: 5896}
    with pytest.raises(ValueError):
        study.plan([jobs[0], jobs[0]])
    for r in (2, 4):
        cols = partitions(r, 9965)
        assert all(col and tuple(sorted(set(col))) == col for col in cols)
        assert Counter(i for col in cols for i in col) == {i: r for i in range(8)}


@pytest.mark.parametrize("mode", ("linear", "fast", "fast_prior", "count", "quarter"))
@pytest.mark.parametrize("h", (1, 4, 20))
def test_causal_pending_continuation(mode, h):
    p = Fixture("excluded", 4, 9467, h, mode)
    b, root, _, _ = proto = initial(p, DENSE)
    x = stimulus(SCRIPT, 7, h)
    ports = selected(b)
    base = deliver(root.branch(), x, start=0, trace=ports)
    altered = x.copy()
    split = 27
    altered[split:] = 1-altered[split:]
    other = deliver(root.branch(), altered, start=0, trace=ports)
    assert not np.array_equal(base.packed[split*24], other.packed[split*24])
    for field in ("packed", "trace"):
        np.testing.assert_array_equal(getattr(base, field)[:split*24], getattr(other, field)[:split*24])
    branch = root.branch()
    head = deliver(branch, x[:split], start=0, trace=ports)
    first = deliver(branch.branch(), x[split:], start=split, trace=ports)
    second = deliver(branch.branch(), altered[split:], start=split, trace=ports)
    unchanged = deliver(branch, x[split:], start=split, trace=ports)
    for part, full in ((first, base), (unchanged, base), (second, other)):
        for field in ("packed", "trace"):
            actual = np.concatenate((getattr(head, field), getattr(part, field)))
            np.testing.assert_array_equal(actual, getattr(full, field))
    assert root.tick == 0
    row, blob = observe(p, DENSE, proto, x, {})
    confirm(b, x, row, blob, p)
    with np.load(io.BytesIO(blob), allow_pickle=False) as a:
        raw = dict(a)
    raw["wave"][0, 0, 0, 0] += .125
    buf = io.BytesIO()
    np.savez(buf, **raw)
    with pytest.raises(ValueError, match="excerpt receipt"):
        confirm(b, x, row, buf.getvalue(), p)
    raw["wave"][0, 0, 0, 0] -= .125
    for field in ("drive", "lo", "hi", "totals"):
        edited = {k: v.copy() for k, v in raw.items()}
        if field in ("lo", "hi"):
            edited[field].flat[0] = np.nan
        else:
            edited[field].flat[0] -= 1
        buf = io.BytesIO()
        np.savez(buf, **edited)
        with pytest.raises(ValueError):
            confirm(b, x, row, buf.getvalue(), p)
    for field in ("exposure", "receipts", "active", "margin", "equalities", "spikes",
                  "lost", "deliveries", "minimum", "maximum"):
        value = row[field]
        forged = [0]*len(value) if isinstance(value, list) else value+1
        with pytest.raises(ValueError):
            confirm(b, x, {**row, field: forged}, blob, p)
    # Head includes pending delays. Emit a chunked replay at a non-period boundary too.
    pulses = np.zeros((len(x)*24, 5), dtype=np.float32)
    pulses[::24] = afferents(x, start=0)
    work = root.branch()
    for a, end in ((0, 651), (651, len(pulses))):
        part = work.run(pulses[a:end], trace=ports)
        np.testing.assert_array_equal(part.packed, base.packed[a:end])
        np.testing.assert_array_equal(part.trace, base.trace[a:end])


@pytest.mark.parametrize("lesion", CASES)
def test_observer_rejects_faults(lesion):
    p = Fixture("excluded", 3, 9501, 4, "count", lesion=lesion)
    b, root, _, _ = initial(p, RING)
    x = stimulus(SCRIPT, 6, p.h)
    raw = deliver(root.branch(), x, start=0, trace=selected(b))
    packed = raw.packed.reshape(len(x), 24, -1)
    wave = raw.trace.reshape(len(x), 24, 8, 12)
    z, _ = audit(p, RING, b, x, packed, wave)
    if lesion not in ("no_echo", "frozen"):
        assert z["low"].sum()+z["high"].sum() > 0
    for j in range(12):
        bad = wave.copy()
        bad[p.h+3, 3, j % 8, j] += .25
        with pytest.raises(ValueError):
            audit(p, RING, b, x, packed, bad)
    with pytest.raises(ValueError):
        audit(p, RING, b, x, np.roll(packed, 1, axis=1), wave)
    changed = x.copy()
    changed[p.h+2, 3] ^= 1
    with pytest.raises(ValueError):
        audit(p, RING, b, changed, packed, wave)
    with pytest.raises(ValueError):
        audit(replace(p, h=1), RING, b, x, packed, wave)


def test_anonymous_inversion_and_replay(tmp_path):
    data = tmp_path/"record"
    study.run(data, design=fixture)
    replay = study.run(data, replay=True, design=fixture)
    for i in (1, 2):
        out = tmp_path/str(i)
        export(data, replay, out, design=fixture)
        invert(out)
        score(data, replay, out, tmp_path/f"s{i}", design=fixture)
    assert (tmp_path/"s1").read_bytes() == (tmp_path/"s2").read_bytes()
    report = json.loads((tmp_path/"s1").read_bytes())
    assert not report["failures"] and report["panels"][0]["decoded"] == "exact"
    table, = json.loads((out/"observed.json").read_bytes())
    assert table[1][0][1] == [] and len(table[1]) == 232
    table[1][0][2] = 0
    response, = isolated((table,))
    assert response == {"rejected": True}
    check = Checks()
    assert inversion(check, fixture()[0], RING,
                     [dict(key=[i, *j], measured=c) for i, j, c in table[1]],
                     response) == "rejected"
    assert {e[0] for e in check.failures} == {
        "raw_recovery", "incident_count", "corruption", "erasure"}
    with pytest.raises(ValueError, match="invalid alternate code"):
        inversion(Checks(), replace(fixture()[0], lesion="no_echo"), RING,
                  [dict(key=[i, *j], measured=c) for i, j, c in table[1]],
                  {"rejected": False, "recovered": [[]]})
    (out/"inferred.json").write_text("[]")
    with pytest.raises(ValueError):
        score(data, replay, out, tmp_path/"s3", design=fixture)
    with pytest.raises(ValueError):
        study.check_receipts(data, data, fixture())
    (data/"order.jsonl").write_text("[]")
    with pytest.raises(ValueError):
        study.check_receipts(data, replay, fixture())


def test_valid_alternatives():
    for d in (3, 4):
        assert len(distance(d, False)["differing"]) == d
        assert len(distance(d, True)["differing"]) == 2*d
