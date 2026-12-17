"""Excluded cyclic support, short tapes and stand-alone scoring falsifiers."""
import json

import numpy as np
import pytest

from frontier_lab.event_prediction.incidence import schedule
from frontier_lab.event_prediction.temporal_design import Life, PAIR, cases, budget
from frontier_lab.event_prediction.temporal_record import measure, stimulation
from frontier_lab.event_prediction.temporal_score import invert, score, sample_law, contrast
from frontier_lab.event_prediction.temporal_study import BUDGET, run, plan
from neuron.streams.temporal_readout import CASES


class Detached(Life):
    """Fixed cyclic code, disjoint from the registered input design."""

    def geometry(self):
        return tuple(tuple(sorted((j+k) % 8 for k in range(self.r))) for j in range(8)), tuple(range(8))

    def keys(self):
        return tuple((i, j) for i in range(6) for j in range(6) if i != j)

    def script(self, key):
        i, j = key
        return ((i, 1, 2), (j, 0, 5), (i, 1, 2))


class FullIndex(Detached):
    def keys(self):
        return tuple((i, *js) for i, js in schedule(8, self.r))

    def script(self, key):
        return super().script((key[0], (key[0]+2) % 8))


def detached():
    return tuple(FullIndex("counts", 3, 999, 4, m)
                 for m in ("intact", "rename", "reverse_ports", "disperse", "immediate"))


def test_plan_only():
    assert budget(cases()) == BUDGET
    assert PAIR == "DDDD"+"UD"*3+"D"*3+"U"*3+"D"*3+"UD"*2
    with pytest.raises(ValueError):
        plan([detached()[0]]*2)


def test_detached_repeated_delivery_across_tile_edges():
    for i, m in enumerate(CASES):
        p = Detached("counts", 3+i % 2, 999, (1, 4, 20)[i % 3], m)
        _, _, ends = stimulation(p)
        a = measure(p, {})
        ledger = json.loads(a[1])
        assert ledger["samples"] == ends[-1]+1
        assert ledger["payments"] == len(ends)*9+(len(ends)-1)*p.h
        assert sum(ledger["contact_payments"]) == (0 if m == "no_echo" else ledger["payments"]*p.r)
        assert len(ledger["cuts"]) == 3


def test_detached_replay_and_bad_receipts(tmp_path):
    path = tmp_path/"data"
    run(path, design=detached)
    replay = run(path, design=detached, replay=True)
    with pytest.raises(ValueError):
        score(path, path, tmp_path/"self", design=detached)
    score(path, replay, tmp_path/"one", design=detached)
    score(path, replay, tmp_path/"two", design=detached)
    assert (tmp_path/"one/score.json").read_bytes() == (tmp_path/"two/score.json").read_bytes()
    stamp = replay/"profile.jsonl"
    valid = stamp.read_bytes()
    stamp.write_bytes(valid[:-10])
    with pytest.raises(ValueError):
        score(path, replay, tmp_path/"missing", design=detached)
    stamp.write_bytes(valid)
    with next(path.glob("*.zip")).open("ab") as f:
        f.write(b"mismatch")
    with pytest.raises(ValueError):
        score(path, replay, tmp_path/"bad", design=detached)


def test_count_only_inversion():
    supports = detached()[0].geometry()[0]
    rows = [((i, *js), sum(i in s and not set(js).intersection(s) for s in supports))
            for i, js in schedule(8, 2)]
    assert invert(2, rows) == tuple(sorted(supports))
    with pytest.raises(ValueError):
        invert(2, rows[:-1])
    with pytest.raises(ValueError):
        invert(2, [*rows, rows[0]])
    rows[0] = (rows[0][0], 0)
    assert invert(2, rows) is None


def test_binary_windows_from_counterfeit_outputs():
    p = Life("law", 4, 999, 4, label=7)
    fake = np.zeros(28, dtype=np.uint8)
    fake[22] = 1
    assert sample_law(p, [27], fake)["matches"]
    assert not sample_law(p, [27], np.roll(fake, -1))["matches"]
    with pytest.raises(ValueError):
        sample_law(p, [26], fake)


def test_sham_can_spare_an_uninvolved_contact():
    p = Life("sham", 3, 999, 1)
    keys = tuple((0, 2, 4, 1, 1, order) for order in (0, 1))
    supports = ((0, 3, 5), (0, 2, 4))
    ends = np.array([15, 31])
    bits = np.zeros(32, dtype=np.uint8)
    bits[[12, 13, 28, 29]] = 1
    posts = np.zeros((32, 4), dtype=np.uint8)
    posts[ends, :2] = 1
    raw = dict(weights=np.zeros((33, 2), dtype=np.uint8))
    good = contrast(p, keys, ends, bits, posts, supports, raw)
    assert not good["absolute_error"] and not good["opposed_error"]
    posts[15, 2] = 1
    bad = contrast(p, keys, ends, bits, posts, supports, raw)
    assert bad["absolute_error"] == bad["opposed_error"] == bad["read_error"] == 1


def test_sham_requires_loss_despite_positive_original():
    p = Life("sham", 3, 999, 1)
    keys = tuple((0, 2, 4, 3, 1, order) for order in (0, 1))
    supports = ((0, 3, 5), (0, 2, 4))
    ends = np.array([15, 31])
    bits = np.zeros(32, dtype=np.uint8)
    bits[[12, 13, 28, 29]] = 1
    posts = np.zeros((32, 4), dtype=np.uint8)
    posts[ends, :2] = 1
    raw = dict(weights=np.zeros((33, 2), dtype=np.uint8))
    raw["weights"][[5, 21]] = [[8, 12], [8, 4]]
    good = contrast(p, keys, ends, bits, posts, supports, raw)
    assert good["original_positive"] == 1
    assert not any(good[k] for k in ("pre_error", "changed", "opposed_error", "correct_positive"))
    bits[14:16] = 1
    posts[15, 2:] = 1
    bad = contrast(p, keys, ends, bits, posts, supports, raw)
    assert bad["unexpected_difference"] == bad["opposed_error"] == bad["absolute_error"] == 1
    assert not bad["pre_error"] and not bad["correct_positive"] and not bad["read_error"]
    raw["weights"][5] = raw["weights"][21]
    assert contrast(p, keys, ends, bits, posts, supports, raw)["pre_error"] == 1


def test_early_exact_word_is_independent_of_collision():
    p = Life("law", 4, 999, 4, label=7)
    fake = np.zeros(28, dtype=np.uint8)
    fake[22] = 1
    rec = sample_law(p, [27], fake)
    assert rec["matches"] and rec["timing_error"] and not rec["collision"]
    fake[[10, 21, 26]] = 1
    assert not sample_law(p, [27], fake)["timing_error"]


def test_branch_packet_survives_failure(tmp_path, monkeypatch):
    import frontier_lab.event_prediction.temporal_record as recorder
    check = recorder.same

    def challenge(a, b, message):
        if message == "acute readout":
            raise ValueError("diagnostic stop")
        return check(a, b, message)
    monkeypatch.setattr(recorder, "same", challenge)
    with pytest.raises(ValueError, match="diagnostic stop"):
        run(tmp_path/"abort", design=detached)
    failure = json.loads((tmp_path/"abort/failure.json").read_bytes())
    assert failure["stage"].startswith("delayed cut row ")
    with np.load(tmp_path/"abort/failure.npz", allow_pickle=False) as packet:
        assert packet["alternate_inputs"].shape == (1, 4)
        assert packet["alternate_raster"].shape[0] == packet["alternate_trace"].shape[0] == 24
