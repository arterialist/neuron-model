"""P5a engineering fixtures, disjoint from the registered samples."""
import io
from pathlib import Path

import numpy as np
import pytest

from frontier_lab.event_prediction.overlap_certificate import audit, past_sum
from frontier_lab.event_prediction.overlap_probes import CASES, HORIZONS, Probe, lives
from frontier_lab.event_prediction.overlap_record import initial, interventions, observe
from frontier_lab.event_prediction.overlap_score import (aggregate, cycle_bounds, polynomial_risk,
                                                        quantize, spectrum, tower_bounds)
from frontier_lab.event_prediction.overlap_study import load, run
from neuron.streams.overlap import PERIOD


def fixture(case="intact", h=4):
    rng = np.random.default_rng(9669)
    history = tuple((int(i), int(y)) for i, y in zip(rng.integers(8, size=21),
                                                     rng.integers(2, size=21), strict=True))
    return Probe(("fixture", h, case), "four", h, 64, case, history, (5, 1, 3))


def experiments():
    yield "electrodes", (fixture(k) for k in CASES)
    yield "long", iter([fixture("late", 20), fixture("reroute", 20)])


@pytest.mark.parametrize("case", CASES)
def test_independent_spikes_and_local_credit(case):
    for h in HORIZONS:
        p = fixture(case, h)
        summary, raw = observe(p, alternative=True)
        assert summary["ticks"] == (p.end+len(p.query))*PERIOD
        with np.load(io.BytesIO(raw), allow_pickle=False) as data:
            assert data["counts"][-3:].tolist() == summary["measured"]
            assert data["wave"].shape[-2:] == (8, 12)
        assert (summary["wrong_logged"] > 0) == (case == "late")


def test_broken_traces():
    p = fixture()
    brain, start, _, _ = initial(p.params)
    x = p.tape()
    # Single actual continuation to simplify deliberate trajectory corruption.
    p = Probe(p.key, p.code, p.h, p.levels, p.case, p.paid, (p.query[0],))
    x = x[:p.end+1]
    from frontier_lab.event_prediction.overlap_certificate import selected
    frames = np.column_stack((x, np.arange(len(x)) == 0))
    obs = start.branch().run(frames, PERIOD, trace=selected(brain))
    packed = obs.packed.reshape(len(x), PERIOD, -1)
    trace = obs.trace.reshape(len(x), PERIOD, 8, 12)
    audit(p, brain, x, packed, trace)
    for tick, port, col in ((a, s, j) for a, s in ((5, 1), (4, 0), (3, 2), (3, 3),
                                                  (6, 6), (7, 7)) for j in range(12)):
        broken = trace.copy()
        broken[-1, tick, port, col] += 1e-6
        with pytest.raises(ValueError):
            audit(p, brain, x, packed, broken)
    for row, channel in ((0, 0), (p.h-1, 3), (p.h, 3), (-1, 2)):
        altered = x.copy()
        altered[row, channel] ^= 1
        with pytest.raises(ValueError):
            audit(p, brain, altered, packed, trace)
    broken = packed.copy()
    broken[-1, 6, brain.report[0]//8] ^= 1 << (brain.report[0] % 8)
    with pytest.raises(ValueError):
        audit(p, brain, x, broken, trace)


def test_alternative_prefix_and_cut():
    for h in HORIZONS:
        from frontier_lab.event_prediction.overlap_certificate import selected
        p = Probe(("electrical",), "B", h, 16, "intact", ((3, 1),)*7, (3,))
        a, fresh, _, _ = initial(p.params)
        x = p.tape()
        data = np.column_stack([x, np.arange(len(x)) == 0])
        before = fresh.branch()
        before.run(data[:-1], PERIOD, trace=selected(a))
        ctrl = before.branch().run(data[-1:], PERIOD, trace=selected(a))
        cuts = interventions(a, before, data[-1], ctrl)
        assert {"before", "after", "receiver"} <= cuts.keys()
    assert past_sum(np.arange(6), 3).tolist() == [0, 1, 3, 6, 7, 8]


def test_archive_replay_and_integrity(tmp_path: Path):
    path = tmp_path/"e"
    run(path, experiments=experiments)
    run(path, replay=True, experiments=experiments)
    rows = list(load(path, experiments=experiments))
    assert len(rows) == 12
    with pytest.raises(ValueError, match="coverage"):
        aggregate({probe.key: row for probe, row in rows})
    with pytest.raises(FileExistsError):
        run(path, experiments=experiments)
    block = path/"electrodes.zip"
    block.write_bytes(block.read_bytes()[:-12])
    with pytest.raises(ValueError, match="block receipt"):
        list(load(path, experiments=experiments))


def test_negative_and_extreme_cases():
    assert not cycle_bounds([[0]*3]*3, 16)["positive"]
    assert not cycle_bounds([[16]*3]*3, 16)["positive"]
    assert cycle_bounds([[9, 14, 1], [1, 9, 14], [14, 1, 9]], 16)["disjoint"]
    assert not cycle_bounds([[9, 3, 1], [3, 9, 2], [1, 2, 9]], 16)["disjoint"]
    with pytest.raises(ValueError):
        cycle_bounds([[1, -2], [0, 1]], 16)
    assert tower_bounds([8]*4, 16)[0] < 0 < tower_bounds([8]*4, 16)[1]
    assert quantize(.5, 7) == 4
    assert polynomial_risk(6, 18, "full")[0] > 0


def test_excluded_population_forks():
    data, hist = {}, {}
    for h in HORIZONS:
        for p in lives(h, 9502, n=5):
            data[p.key] = observe(p)[0]
            hist[p.key] = np.bincount([i for i, y in p.paid if y], minlength=8)
    spectrum(data, hist, seeds=(9502,), n=5)
    data[("life", 4, 9502, 6, "A", "intact")]["measured"][1] = 20
    with pytest.raises(ValueError):
        spectrum(data, hist, seeds=(9502,), n=5)


def test_malformed_shifted_rejected_before_conversion_and_on_audit():
    for i, y in [(5, 2), (-1, 0), (8, 1), (260, 1), (0, -1), (5, .5)]:
        p = Probe(("malformed",), "C", 1, 16, "shifted", ((i, y),), (3, 4, 7))
        with pytest.raises(ValueError, match="preconversion"):
            observe(p)
    p = Probe(("malformed",), "C", 1, 16, "shifted", ((5, 1),), (3, 4, 7))
    x = p.tape()
    x[-1, 3] = 2
    with pytest.raises(ValueError, match="nonbinary"):
        audit(p, None, x, None, None)
    row, raw = observe(p, alternative=True)
    assert row["suffix"][0] == 1
    with np.load(io.BytesIO(raw), allow_pickle=False) as a:
        assert set(a["keep"]) == set(range(4))
        assert np.unpackbits(a["raster"]).sum() == row["spikes"]


@pytest.mark.parametrize("count", [1, 5])
def test_acquisition_loss_preserves_first_failure(tmp_path, monkeypatch, count):
    import json
    from frontier_lab.event_prediction import overlap_record as rc
    observe_once = rc.audit
    remaining = count

    def corrupt(*args):
        nonlocal remaining
        remaining -= 1
        if not remaining:
            raise ValueError("deliberate drift")
        return observe_once(*args)

    monkeypatch.setattr(rc, "audit", corrupt)
    root = tmp_path/"record"
    with pytest.raises(ValueError, match="deliberate drift"):
        run(root, experiments=experiments)
    failure = json.loads((root/"failure.json").read_bytes())
    assert failure["index"] == count-1 and failure["stage"] == "audit"
    assert failure["probe"]["key"] == ["fixture", 4, CASES[count-1]]
    assert not (root/"success.txt").exists()
    assert len((root/"order.jsonl").read_text().splitlines()) == count
    with np.load(root/"failure.npz", allow_pickle=False) as a:
        assert len(a["frames"]) == len(a["raster"]) == len(a["trace"])


def test_midcut_and_replay_failure_retains_evidence(tmp_path, monkeypatch):
    import json
    from frontier_lab.event_prediction import overlap_record as rc
    from frontier_lab.event_prediction import overlap_study as runner
    root = tmp_path/"record"
    run(root, experiments=experiments)
    original = {p: p.read_bytes() for p in root.iterdir()}

    def fail(branch, *, alternative, journal):
        journal["stage"] = "cut"
        journal["acute"] = {}
        p, start, _, _ = initial(branch.params)
        rows = branch.tape()
        data = np.column_stack([rows, np.arange(len(rows)) == 0])
        engine = start.branch()
        engine.run(data[:branch.end], PERIOD)
        row = data[branch.end]
        normal = engine.branch().run(row[None], PERIOD, trace=rc.selected(p))
        journal["normal"] = normal.trace
        interventions(p, engine, row, normal, journal["acute"])
        raise ValueError("forced cut failure")

    monkeypatch.setattr(runner, "observe", fail)
    p = Probe(("other",), "four", 4, 64, "intact", ((5, 1),)*6, (5,))
    with pytest.raises(ValueError, match="forced cut"):
        run(root, replay=True, experiments=lambda: iter([("electrodes", iter([p]))]))
    assert original == {p: p.read_bytes() for p in root.iterdir()}
    log = next(tmp_path.glob("replay-*"))
    assert json.loads((log/"failure.json").read_bytes())["stage"] == "cut"
    with np.load(log/"failure.npz", allow_pickle=False) as f:
        assert "before_trace" in f and "before_ports" in f and "receiver_trace" in f
