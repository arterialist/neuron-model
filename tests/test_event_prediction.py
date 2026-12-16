"""Small end-to-end P1 controls. No data archives required."""
from dataclasses import replace
import gzip
from hashlib import sha256
import json

import numpy as np
import pytest

from frontier_lab.event_prediction.data import Cohort
from frontier_lab.event_prediction.metrics import comparator, Scores
from frontier_lab.event_prediction.study import chunks, decode, run_order
from neuron.streams.prediction import TemporalStream


def test_causal_reference_and_timing_check():
    x = np.zeros((3, 50, 3), dtype=bool)
    x[:, ::2, 0] = True
    x[:, 1::2, 1] = True
    x[:, :, 2] = True
    a = comparator(x, {0, 1})
    assert a.scores["ema"].rows[-1, 2] < .001
    assert a.scores["persistence"].rows[-1, 2] == 98
    assert a.scores["quiet"].rows[-1, 2] == 98
    model = TemporalStream(3)
    r = model.run(x.reshape(-1, 3))
    pred = decode(r, model.predictor.forecast, 3, 3)
    np.testing.assert_array_equal(pred[-1, :-1], 8*x[-1, 1:])
    x[1:] = ~x[1:]
    b = comparator(x, {0})
    np.testing.assert_array_equal(a.states[0], b.states[0])
    with pytest.raises(ValueError, match="off-window"):
        decode(replace(r, packed=np.roll(r.packed, 1, axis=0)), model.predictor.forecast, 3, 3)


def test_order_and_stream_scores(tmp_path):
    source = np.random.default_rng(77).random((21, 50, 4)) < .5
    x = Cohort(source, np.arange(len(source)), np.full(len(source), -1), 14, {"seed": 11})
    out = tmp_path/"run"
    run_order(out, x)
    scores = json.loads((out/"summary.json").read_text())["scores"]
    for k in ("one", "shifted", "rate"):
        wire = gzip.decompress((out/f"{k}-graph.json.gz").read_bytes())
        ledger = json.loads((out/f"{k}-ledger.json").read_text())
        g = json.loads(wire)
        assert sha256(wire).hexdigest() == ledger["anatomy"]
        assert len(g["cells"]) == len(g["inputs"]) == ledger["cells"]
        assert sum(map(len, g["inputs"])) == ledger["contacts"]
        assert {r[0]: r[1:] for r in g["regions"]} == ledger["regions"]
    assert scores["one"] == scores["four"] == scores["two"]
    for k in ("delayed", "frozen", "noecho", "noteach"):
        assert scores["quiet"] == scores[k]
    assert scores["one"]["validation"]["n"] == 7*49*4
    assert [j for start, stop in chunks(21, {0, 14, 20}) for j in range(start, stop)] == list(range(21))
    with pytest.raises(FileExistsError):
        run_order(out, x)
    with pytest.raises(ValueError):
        Scores(2).add(np.full((2, 50, 4), np.nan), source[:2])


def test_member_shape_and_selection():
    import io
    from zipfile import ZipFile
    from frontier_lab.event_prediction.data import _read
    buf = io.BytesIO()
    np.savez(buf, X_train=np.zeros((4, 3), dtype=np.uint8))
    with ZipFile(buf) as z:
        with pytest.raises(ValueError):
            _read(z, "X_train", 3, (3,), np.uint8, {})
        with pytest.raises(ValueError):
            _read(z, "y_train", 4, (3,), np.uint8, {})
        assert _read(z, "X_train", 3, (3,), np.uint8, {}, prefix=True).shape == (3, 3)
