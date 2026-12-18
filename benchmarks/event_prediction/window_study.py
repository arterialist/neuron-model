"""Synthetic timing and nonstationarity controls for P2. See WINDOW_STUDY.md."""
from dataclasses import replace
from pathlib import Path
import resource
import sys
import time

import numpy as np

from neuron.streams.evidence import PERIOD, LEVELS, evidence_graph
from neuron.streams.graph import TRACE
from .study import digest, sources, save_graph, write, HERE

CHANNELS = 6
SEEDS = (11, 23, 44, 77)
FRAMES = 1537
STEP = 512
TICK = 2.0**-24
OFFSETS = (0, -1, 1, -64, 64)
WINDOWS = {"all": (0, 1536), "before": (384, 512), "immediate": (512, 640),
           "middle": (896, 1024), "end": (1408, 1536)}


def fixture(gap, *, frozen=False, read=True, constant=False, offset=0):
    """Build an intervention before birth. No edge is changed during execution."""
    if type(gap) is not int or not 2 <= gap <= 41 or type(offset) is not int or offset not in OFFSETS:
        raise ValueError("undeclared intervention")
    a = evidence_graph((CHANNELS,), "late")
    g = a.graph
    for i in a.forecast.relay:
        early, echo, extra = g.inputs[i]
        if extra.delay != 40 or echo.delay != 42 or early.delay:
            raise ValueError("changed repeat anatomy")
        # Cue at 3, early at 5, repeat at 47-gap, teaching at 47.
        g.inputs[i] = [replace(early, weight=float(read)), echo,
                       replace(extra, delay=42-gap, weight=float(read))]
    for i in a.forecast.forecast:
        drive, suppress, extra = g.inputs[i]
        if extra.delay or suppress.delay != 2:
            raise ValueError("changed suppression anatomy")
        # If gap=2, keep the original collateral from the following pulse.
        g.inputs[i][2] = replace(extra, delay=0 if gap == 2 else 46-gap)
    for bank in a.forecast.plastic:
        for i in bank:
            cell = g.cells[i]
            g.cells[i] = replace(cell, threshold=.5+offset*TICK, eta=0. if frozen else cell.eta)
    if constant:
        for key in ("pair", "triple"):
            for i in g.regions[key]:
                g.inputs[i][1:] = [replace(e, weight=0.) for e in g.inputs[i][1:]]
    return a


def changed_rate(seed):
    levels = np.array([1]*3+[7]*3)
    rate = np.empty((FRAMES-1, CHANNELS), np.uint8)
    rate[:STEP], rate[STEP:] = levels, 8-levels
    samples = np.zeros((FRAMES, CHANNELS), np.uint8)
    samples[1:] = np.random.default_rng(seed).integers(0, 8, size=rate.shape) < rate
    return samples, rate/8


def observe(a, samples, *, trace_all=False):
    x = np.zeros((len(samples), CHANNELS+1), np.float32)
    x[:, :CHANNELS] = samples
    x[0, -1] = 1.
    ports = [(bank[0], p) for bank in a.forecast.plastic for p in (0, 32, 33)]
    if not trace_all:
        ports = ports[:3]
    result = a.graph.compile().run(x, PERIOD, trace=ports)
    if not np.isfinite(result.trace).all():
        raise ValueError("nonfinite states")
    for pop, y in ((a.on, samples), (a.off, 1-samples)):
        pulses = result.spikes(pop)
        np.testing.assert_array_equal(pulses[2::PERIOD], y)
        np.testing.assert_equal(pulses.sum(), y.sum())
    cue = result.spikes(a.cues).reshape(len(samples), PERIOD, CHANNELS, 32)
    np.testing.assert_array_equal(cue[:, 3, :, 0], 1)
    np.testing.assert_equal(cue.sum(), samples.size)
    q = result.spikes(a.forecast.forecast).reshape(len(samples), PERIOD, CHANNELS, LEVELS)
    if q[:, np.arange(PERIOD) != 6].any():
        raise ValueError("off-phase forecast")
    n = (len(samples)-1)*PERIOD + 4
    repeats = result.spikes(a.forecast.relay[:32])[:n].sum(0)
    return {"inputs": x, "ports": ports, "columns": TRACE, "packed": result.packed,
            "states": result.trace, "readout": q[:, 6], "completed_counts": repeats}


def crossing_reference(x, offset):
    n = np.arange(len(x))[:, None, None]
    # Prior on the first query has count 0. Initial sample does not teach it.
    k = np.cumsum(x.astype(np.int64), axis=0)[:, :, None] - x[0][None, :, None]
    return 16*k+8 >= np.arange(1, 16, 2)*(n+1)+offset


def save(directory, name, data):
    with (directory/f"{name}.npz").open("xb") as fp:
        np.savez_compressed(fp, **data)


def first_difference(a, b):
    times = np.flatnonzero(np.any(a != b, axis=tuple(range(1, a.ndim))))
    return int(times[0]) if len(times) else None


def timing(root):
    root.mkdir()
    y = np.zeros((37, CHANNELS), np.uint8)
    rows = {}
    for cond in ("read", "frozen", "noread"):
        ref = None
        for h in range(41, 1, -1) if cond == "read" else (41, 2):
            label = f"{cond}-{h}"
            a = fixture(h, frozen=cond == "frozen", read=cond != "noread")
            obs = observe(a, y, trace_all=True)
            np.testing.assert_array_equal(obs["completed_counts"], [36*(1 if cond == "noread" else 3)]+[0]*31)
            if ref is None:
                ref = obs
                if cond == "read":
                    np.testing.assert_array_equal(obs["readout"], crossing_reference(y, 0))
            for pop in (a.on, a.off):
                ids = np.asarray(pop)
                def bits(data):
                    return (data["packed"][:, ids//8] >> (ids % 8)) & 1
                np.testing.assert_array_equal(bits(ref), bits(obs))
            ticks = obs["states"]
            weights = ticks[..., 8]
            wtime = first_difference(weights, ref["states"][..., 8])
            ptime = first_difference(obs["readout"], ref["readout"])
            if (cond != "read" or h > 34) and (wtime is not None or ptime is not None):
                raise AssertionError("disagreement outside plastic timing condition")
            t = PERIOD + 3
            rows[label] = dict(gap=h, condition=cond, weight_tick=wtime,
                forecast_tick=None if ptime is None else ptime*PERIOD+6,
                prior_fire=t-int(ticks[t, 0, 2]), window=float(ticks[t, 0, 5]),
                delta_units=((weights[t, :3]-ref["states"][t, :3, 8])/TICK).tolist(),
                final_units=((weights[-1, :3]-ref["states"][-1, :3, 8])/TICK).tolist(),
                counts=int(obs["completed_counts"][0]),
                anatomy=save_graph(root/f"{label}.json.gz", a.graph))
            save(root, label, obs)
    a = evidence_graph((CHANNELS,), "local")
    base = observe(a, y, trace_all=True)
    np.testing.assert_array_equal(base["readout"], crossing_reference(y, 0))
    np.testing.assert_array_equal(base["completed_counts"], [72]+[0]*31)
    save(root, "single", base)
    rows["single"] = dict(counts=72, anatomy=save_graph(root/"single.json.gz", a.graph))
    if rows["read-2"]["weight_tick"] is None:
        raise AssertionError("missing positive control")
    write(root/"timing.json", rows)


def references(samples, rate):
    n = len(samples)
    x = samples[1:].astype(np.float64)
    cumulative = np.cumsum(samples, axis=0, dtype=np.int64)-samples[0]
    full = (.5+cumulative[:-1])/np.arange(1, n)[:, None]
    ema = np.full(x.shape, .5)
    for i in range(1, len(x)):
        ema[i] = ema[i-1]+(x[i-1]-ema[i-1])/32
    return dict(raw=full, ema=ema, source=rate)


def metrics(p, y):
    p = p.astype(np.float64)
    if p.shape != y.shape or not np.isfinite(p).all() or p.min() < 0 or p.max() > 1:
        raise ValueError("bad forecast")
    sign = np.array([1]*3+[-1]*3)
    d = (p[STEP:]-.5) * sign
    def hit(mask):
        return [int(np.argmax(col)) if col.any() else None for col in mask.T]
    result = dict(first=hit(d > 0), margin=hit(d >= .125))
    for name, (i, j) in WINDOWS.items():
        e = np.square(p[i:j]-y[i:j])
        result[name] = dict(pairs=int(e.size), brier=float(e.mean()),
                            prediction=p[i:j].reshape(j-i, 2, 3).mean(axis=(0, 2)).tolist(),
                            target=y[i:j].reshape(j-i, 2, 3).mean(axis=(0, 2)).tolist())
    return result


def switch(root, seed):
    root.mkdir()
    samples, rate = changed_rate(seed)
    result = {k: metrics(p, samples[1:]) for k, p in references(samples, rate).items()}
    exact = crossing_reference(samples, 0)
    for gap, offset in [(41, d) for d in OFFSETS] + [(2, 0)]:
        label = "late" if gap == 2 else f"early{offset:+d}"
        a = fixture(gap, constant=True, offset=offset)
        obs = observe(a, samples)
        q = obs["readout"]
        np.testing.assert_array_equal(obs["completed_counts"], [3*(len(samples)-1)]+[0]*31)
        if gap > 34:
            np.testing.assert_array_equal(q, crossing_reference(samples, offset))
        result[label] = dict(**metrics(q[:-1].sum(2)/LEVELS, samples[1:]),
            differing_bins=int(np.sum(q[:-1] != exact[:-1])), bins=int(exact[:-1].size),
            unordered=int(np.any(q[:, :, 1:] > q[:, :, :-1], axis=-1).sum()),
            anatomy=save_graph(root/f"{label}.json.gz", a.graph))
        save(root, label, obs)
        del obs
    write(root/"switch.json", result)


def run(path):
    path.mkdir()
    manifest = sources()
    manifest.update({p.name: digest(p.read_bytes()) for p in (HERE/"WINDOW_STUDY.md", HERE/"COUNT_PROTOCOL.md")})
    write(path/"sources.json", manifest)
    t, c = time.perf_counter(), time.process_time()
    timing(path/"timing")
    for seed in SEEDS:
        switch(path/str(seed), seed)
    write(path/"runtime.json", dict(wall=time.perf_counter()-t, cpu=time.process_time()-c,
          rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss, python=sys.version,
          system=sys.platform, numpy=np.__version__))


if __name__ == "__main__":
    run(Path(sys.argv[1]))
