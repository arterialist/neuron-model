"""A falsifiable peak-memory check. No measured statistic returns to a neuron."""
from hashlib import sha256
import json
from pathlib import Path
import resource
import sys
import time

import numpy as np

from neuron.streams.evidence import PERIOD, LEVELS, MAX_SAMPLES, evidence_graph
from neuron.streams.graph import TRACE
from .data import cohort, SEEDS
from .study import digest, sources, save_graph, write, HERE, ROOT, chunks
from .window_study import fixture, CHANNELS, save
from .count_study import SHAPES


def source_manifest():
    return {**sources(), **{str(p.relative_to(ROOT)): digest(p.read_bytes()) for p in (
        HERE/"PEAK_PROTOCOL.md", HERE/"WINDOW_STUDY.md", HERE/"COUNT_PROTOCOL.md",
        ROOT/"formal/Paula/Peak.lean", ROOT/"formal/Paula/Evidence.lean")}}


def sample(seed):
    gen = np.random.default_rng(seed)
    scales = gen.integers(1, 16, size=(8, CHANNELS))
    return gen.integers(0, 16, size=(2048, CHANNELS)) < scales.repeat(256, axis=0)


def surrounding(data, shape):
    """Independent local surround. Never use wrap-around at an image edge."""
    if len(shape) == 1:
        n = np.zeros(data.shape, np.int16)
        for k in (1, 2):
            n[:, :-k] += data[:, k:]
            n[:, k:] += data[:, :-k]
    else:
        a = data.reshape(-1, *shape)
        n = np.zeros_like(a, dtype=np.int16)
        n[:, :, :-1, :] += a[:, :, 1:, :]
        n[:, :, 1:, :] += a[:, :, :-1, :]
        n[:, :, :, :-1] += a[:, :, :, 1:]
        n[:, :, :, 1:] += a[:, :, :, :-1]
    return n.reshape(data.shape) >= 2


class Counts:
    """Integer scoring reference for each sensory channel and local address."""
    def __init__(self, shape):
        self.shape = shape
        c = int(np.prod(shape))
        self.index = np.arange(c)
        self.n = np.zeros((32, c), np.int32)
        self.k = np.zeros_like(self.n)
        self.peak = np.zeros((32, c), np.uint8)
        self.last = None
        self.total = 0

    def extend(self, a):
        if a.ndim != 2 or a.shape[1] != len(self.index) or a.dtype != bool:
            raise ValueError("expected binary channels")
        if self.total + len(a) > MAX_SAMPLES:
            raise ValueError("outside finite domain")
        self.total += len(a)
        field = surrounding(a, self.shape)
        cue = np.zeros(a.shape, np.uint8)
        current = np.empty_like(cue)
        high = np.empty_like(cue)
        for t, x in enumerate(a):
            if self.last is not None:
                self.n[self.last, self.index] += 1
                self.k[self.last, self.index] += x
                cue[t] = (self.last << 1) & 22
            key = cue[t]
            key |= x
            key |= field[t].astype(np.uint8) << 3
            n, k = self.n[key, self.index], self.k[key, self.index]
            current[t] = (16*k+8+n+1)//(2*(n+1))
            high[t] = np.maximum(current[t], self.peak[key, self.index])
            self.peak[key, self.index] = high[t]
            self.last = key.copy()
        return cue, current, high


def unpack(packed, ids):
    b = packed[:, ids.start//8:(ids.stop+7)//8]
    return np.unpackbits(b, axis=1, bitorder="little")[:, ids.start % 8:ids.start % 8 + len(ids)]


def analyze(packed, a, x, cue, expected, gap, previous=None):
    """Check each forecast bit and event time. Process one block at a time."""
    n, c = x.shape
    if len(packed) != n*PERIOD:
        raise ValueError("misaligned ticks")
    out = unpack(packed, a.forecast.forecast).reshape(n, PERIOD, c, LEVELS)
    np.testing.assert_array_equal(out[:, 6], expected[:, :, None] > np.arange(LEVELS))
    np.testing.assert_equal(out.sum(), expected.sum())
    del out
    for ids, target in ((a.on, x), (a.off, ~x)):
        y = unpack(packed, ids)
        np.testing.assert_array_equal(y[2::PERIOD], target)
        np.testing.assert_equal(y.sum(), target.sum())
    # The dense cue bank is much wider than the receptors. Check it in
    # small slices to bound temporary memory on the DVS sheet.
    prior = np.roll(cue, 1, axis=0)
    if previous is not None:
        prior[0] = previous
    for start in range(0, c, 16):
        stop = min(c, start+16)
        for pop, events in ((a.cues, (3,)), (a.forecast.relay, (4, PERIOD-42))):
            b = unpack(packed, pop[start*32:stop*32]).reshape(n, PERIOD, stop-start, 32)
            phases = {events[0]: (cue, 0)}
            if len(events) == 2:
                offset = int(previous is None)
                phases[2] = prior, offset
                if gap is not None:
                    phases[(46-gap) % PERIOD] = (prior, offset) if gap <= 2 else (cue, 0)
            count = 0
            for tick, (key, off) in phases.items():
                wanted = key[off:, start:stop, None] == np.arange(32)
                np.testing.assert_array_equal(b[off:, tick], wanted)
                count += wanted.sum()
            np.testing.assert_equal(b.sum(), count)


def neural(a, x, *, probes=True):
    inputs = np.zeros((len(x), CHANNELS+1), np.float32)
    inputs[:, :-1] = x
    inputs[0, -1] = 1.
    ports = [(a.forecast.plastic[0][0], p) for p in (0, 32, 33)] if probes else []
    result = a.graph.compile().run(inputs, PERIOD, trace=ports)
    if not np.isfinite(result.trace).all():
        raise ValueError("nonfinite probe")
    return result, inputs, ports


def short_reference():
    # The first two outcomes exercise the time boundary on a silent cue.
    x = np.zeros((5, CHANNELS), bool)
    x[3:, [0, 2, 4]] = True
    result = {}
    for h in (33, 34):
        a = fixture(h)
        y, inputs, _ = neural(a, x, probes=False)
        sequence = np.zeros((len(y.packed), len(a.graph.receptors)), np.float32)
        sequence[::PERIOD] = inputs
        for native in (False, True):
            ref = a.graph.reference(native=native)
            actual = np.stack([ref.step(row) for row in sequence])
            np.testing.assert_array_equal(actual, y.spikes())
        read = y.spikes(a.forecast.forecast).reshape(len(sequence), CHANNELS, LEVELS)
        np.testing.assert_array_equal(read[6].sum(1), 4)
        np.testing.assert_array_equal(read[50].sum(1), 4 if h == 33 else 2)
        if h == 33:
            prior = read[:50].copy()
        else:
            np.testing.assert_array_equal(prior, read[:50])
        result[h] = dict(ticks=len(sequence), sha256=digest(y.packed),
                         first_change=int(read[50, 0].sum()))
    if result[33]["sha256"] == result[34]["sha256"]:
        raise ValueError("no effect")
    return result


def synth(dest, seed):
    dest.mkdir()
    wall, cpu = time.perf_counter(), time.process_time()
    x = sample(seed)
    ref = Counts((CHANNELS,))
    cue, current, high = ref.extend(x)
    wrong = np.maximum.accumulate(current, axis=0)
    # A distinct wrong control holds the first rise above prior for each
    # address instead of allowing subsequent increases.
    held = np.full_like(ref.peak, LEVELS//2)
    first = np.empty_like(high)
    for i, key in enumerate(cue):
        p = held[key, ref.index]
        first[i] = np.where((p == LEVELS//2) & (current[i] > p), current[i], p)
        held[key, ref.index] = first[i]
    broken = {k: int((high != y).sum()) for k, y in (
        ("current", current), ("global", wrong), ("floor", LEVELS//2), ("first", first))}
    if min(broken.values()) == 0:
        raise ValueError("inert alternative")
    records = dict(seed=seed, broken=broken, compared=int(high.size*LEVELS),
                   reached=int((ref.n > 0).sum()), runs={})
    save(dest, "reference", dict(samples=x, cue=cue, current=current, high=high,
                                 n=ref.n, k=ref.k, first=first, global_peak=wrong))
    anchors = np.arange(len(x))
    keep = (anchors % 256 < 5) | (anchors % 256 > 252)
    shape = (CHANNELS,)
    cases = [(str(h), h, False) for h in range(2, 42)]
    cases += [("single", None, False), ("frozen33", 33, True), ("frozen34", 34, True)]
    for label, gap, frozen in cases:
        a = fixture(gap, frozen=frozen) if gap else evidence_graph(shape)
        out, inputs, ports = neural(a, x)
        expect = high if gap and gap < 34 else current
        if frozen:
            expect = np.full_like(high, LEVELS//2)
        analyze(out.packed, a, x, cue, expect, gap)
        if gap in (33, 34) and not frozen:
            other = x.copy()
            other[1024:] = ~x[1024:]
            y, _, _ = neural(a, other)
            np.testing.assert_array_equal(y.packed[:1024*PERIOD], out.packed[:1024*PERIOD])
            np.testing.assert_array_equal(y.trace[:1024*PERIOD], out.trace[:1024*PERIOD])
            del y
        # The tail after the last completed credit is unequal. A final
        # repeat can be generated, still in flight or absent at shutdown.
        limit = (len(x)-1)*PERIOD+4
        events = out.spikes(a.forecast.relay[:32]).sum(1)
        arrivals = out.trace[:, 0, 9]  # context 0 only
        np.testing.assert_equal(events[:limit-1].sum(), (len(x)-1)*(2+int(gap is not None)))
        np.testing.assert_equal(events[limit-1:].sum(), 1+int(gap is not None and gap >= 3))
        np.testing.assert_array_equal(arrivals[1:], out.spikes(a.forecast.relay[:1])[:-1, 0])
        np.testing.assert_equal(events[limit-1:-1].sum(), 1+int(gap is not None and gap >= 4))
        graph = save_graph(dest/f"{label}.json.gz", a.graph)
        states = out.trace.reshape(len(x), PERIOD, len(ports), -1)
        save(dest, label, dict(packed=out.packed, inputs=inputs, ports=ports, columns=TRACE,
                                anchors=anchors[keep], states=states[keep],
                                teaching=states[:, 3], read=states[:, 5]))
        records["runs"][label] = dict(gap=gap, frozen=frozen, graph=graph,
            packed=digest(out.packed), states=digest(out.trace), forecast=digest(expect),
            completed=int(events[:limit-1].sum()), tail_sent=int(events[limit-1:].sum()),
            tail_received=int(events[limit-1:-1].sum()))
        del out, states
    records.update(wall=time.perf_counter()-wall, cpu=time.process_time()-cpu,
                   peak_rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    write(dest/"report.json", records)
    print(seed, broken, flush=True)


def recordings(p2, dest, name, seed):
    """Check a completed P2 order using only its permitted input members."""
    data = cohort(name, seed)
    original = p2/f"{name}-{seed}"
    info = json.loads((original/"order.json").read_text())
    if info["sha256"] != data.manifest["sha256"] or info["split"] != data.split:
        raise ValueError("input order")
    shape = SHAPES[name]
    ref = Counts(shape)
    keys = ("local", "late")
    ledgers = {k: json.loads((original/f"{k}-ledger.json").read_text()) for k in keys}
    h = {k: sha256() for k in keys}
    schedule = list(chunks(len(data.samples), info["retained"]))
    for ledger in ledgers.values():
        if ledger["unordered"] or len(ledger["chunks"]) != len(schedule):
            raise ValueError("missing or unordered outputs")
    discrepancy = np.zeros(2, np.int64)
    totals = np.zeros(2, np.int64)
    previous = None
    for i, (start, stop) in enumerate(schedule):
        x = data.samples[start:stop].reshape((stop-start)*50, -1)
        cue, current, high = ref.extend(x)
        j = int(start >= data.split)
        discrepancy[j] += np.count_nonzero(current != high)
        totals[j] += current.size
        for k, expect in zip(keys, (current, high), strict=True):
            row = ledgers[k]["chunks"][i]
            if row[:3] != [start, stop, digest(x)] or row[4] != digest(expect):
                raise ValueError((name, seed, k, i))
            h[k].update(expect)
            if start in info["retained"]:
                a = evidence_graph(shape, k)
                with np.load(original/f"{k}-{start}-ticks.npz") as raw:
                    packed = raw["packed"]
                    if digest(packed) != row[3]:
                        raise ValueError("raster mismatch")
                    np.testing.assert_array_equal(raw["inputs"].reshape(x.shape), x)
                    np.testing.assert_array_equal(raw["forecast"].reshape(x.shape), expect)
                    analyze(packed, a, x, cue, expect, 2 if k == "late" else None, previous)
                del packed, a
        previous = cue[-1].copy()
    for k in keys:
        if h[k].hexdigest() != ledgers[k]["forecast_sha256"]:
            raise ValueError("final hash")
    result = dict(seed=seed, name=name, compared=totals.tolist(), different=discrepancy.tolist(),
                  bits=int(totals.sum()*LEVELS), chunks=len(schedule), input=info["sha256"],
                  matched={k: h[k].hexdigest() for k in keys}, sources=source_manifest())
    write(dest/f"{name}-{seed}.json", result)
    print(name, seed, result["compared"], result["different"], flush=True)


if __name__ == "__main__":
    if len(sys.argv) == 2:
        p = Path(sys.argv[1])
        p.mkdir()
        write(p/"sources.json", source_manifest())
        write(p/"short.json", short_reference())
        for seed in SEEDS:
            synth(p/str(seed), seed)
    elif len(sys.argv) == 4 and sys.argv[3] in SHAPES:
        for seed in SEEDS:
            recordings(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3], seed)
    else:
        raise SystemExit("NEW_SYNTHETIC_DIR | P2_ROOT EXISTING_SYNTHETIC_DIR DATASET")
