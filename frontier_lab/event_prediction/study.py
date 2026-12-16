"""Reproduce P1 on training and development validation splits only.

Run as python -m frontier_lab.event_prediction.study OUT [DATASET SEED].
The output path is always created exclusively.
"""
import argparse
import gzip
import hashlib
import json
from dataclasses import astuple
from pathlib import Path
import os
import platform
import resource
import subprocess
import sys
import time

import numpy as np

from neuron import _paula_rust
from neuron.streams.graph import TRACE
from neuron.streams.prediction import TemporalStream
from .data import ARCHIVES, SEEDS, cohort
from .metrics import FIELDS, Scores, comparator

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
MATCH = ("one", "two", "four")
PERIOD = 8
CONDITIONS = {
    "one": {}, "two": {"reads": 2}, "four": {"reads": 4},
    "fixed": {"reads": 4, "rho": 16/31}, "uncorrected": {"rho": 1.},
    "frozen": {"frozen": True}, "noecho": {"drop_echo": True},
    "noteach": {"drop_teaching": True}, "delayed": {"teaching_delay": 1},
    "shifted": {"teaching_shift": None}, "current": {"history": 1}, "rate": {"history": 0},
}


def digest(blob):
    return hashlib.sha256(blob).hexdigest()


def sources():
    files = [*HERE.glob("*.py"), HERE/"PROTOCOL.md", ROOT/"RESEARCH_PROTOCOL.md",
             *sorted((ROOT/"neuron/streams").glob("*.py")),
             ROOT/"rust/src/stream.rs", ROOT/"rust/src/lib.rs", ROOT/"uv.lock",
             ROOT/"neuron/neuron.py", ROOT/"neuron/network.py", ROOT/"frontier_lab/data_loaders.py",
             Path(_paula_rust.__file__)]
    return {str(f.relative_to(ROOT)) if f.is_relative_to(ROOT) else f.name: digest(f.read_bytes())
            for f in files}


def write(path, obj):
    with path.open("x") as fp:
        json.dump(obj, fp, sort_keys=True, indent=2, allow_nan=False)
        fp.write("\n")


def chunks(n, retain):
    start = 0
    for i in sorted(retain):
        for j in range(start, i, 8):
            yield j, min(i, j + 8)
        yield i, i + 1
        start = i + 1
    for j in range(start, n, 8):
        yield j, min(n, j + 8)


def monitor(g):
    """All assigned ports of the first channel, including the zero-info teacher."""
    ids = []
    for key, r in g.regions.items():
        count = 1
        if key in ("temporal", "prediction.relay"):
            count = len(r)//len(g.regions["afferent"])
        if key == "prediction.forecast":
            count = 8
        ids.extend(r[:count])
    return [(i, s) for i in ids for s in range(max(1, len(g.inputs[i])))]


def save_graph(path, graph):
    """Lossless ordered wiring. Index within inputs[i] is the synapse ID."""
    obj = {
        "regions": [(k, r.start, r.stop) for k, r in graph.regions.items()],
        "receptors": graph.receptors,
        "cell_fields": list(graph.cells[0].__dataclass_fields__),
        "contact_fields": list(next(e for row in graph.inputs for e in row).__dataclass_fields__),
        "cells": [astuple(x) for x in graph.cells],
        "inputs": [[astuple(e) for e in row] for row in graph.inputs],
    }
    buf = json.dumps(obj, separators=(",", ":"), allow_nan=False).encode()
    with path.open("xb") as fp:
        fp.write(gzip.compress(buf, compresslevel=3, mtime=0))
    return digest(buf)


def decode(activity, forecast, count, channels):
    # This function is an observer. Include every output spike at every tick
    # in the timing check, even when forecasting is not expected.
    start, stop = forecast.start, forecast.stop
    block = activity.packed[:, start//8:(stop+7)//8]
    b = block.reshape(count*50, PERIOD, -1)
    ever = np.bitwise_or.reduce(b, axis=0)
    fired = np.unpackbits(ever, axis=1, bitorder="little")[:, start%8:start%8+len(forecast)]
    if np.any(fired[np.arange(PERIOD) != 5]):
        raise ValueError("off-window forecast")
    q = np.unpackbits(b[:, 5], axis=1, bitorder="little")[:, start%8:start%8+len(forecast)]
    q = q.reshape(count, 50, channels, 8)
    if np.any(q[..., 1:] > q[..., :-1]):
        raise ValueError("unordered forecast thresholds")
    return q.sum(axis=-1, dtype=np.uint8)


def run_case(dest, data, key, ref, retain):
    begin, cpu = time.perf_counter(), time.process_time()
    params = CONDITIONS[key].copy()
    n, _, c = data.samples.shape
    if key == "shifted":
        params["teaching_shift"] = int(np.random.default_rng(data.manifest["seed"]+400).integers(1, c))
    model = TemporalStream(c, **params)
    g = model.graph
    ports = monitor(g)
    ids = [model.predictor.plastic[0][0]]
    w_probes = [ports.index((ids[0], i)) for i in range(4)] if key in MATCH else []
    stats = Scores(n)
    records = []
    h = hashlib.sha256()
    spike_count, worst = 0, 0.
    for start, end in chunks(n, retain):
        collect = start in retain
        block = data.samples[start:end]
        y = model.run(block.reshape(-1, c), trace=ports if collect else ())
        q = decode(y, model.predictor.forecast, end - start, c)
        if key in ("frozen", "noecho", "noteach", "delayed") and q.any():
            raise ValueError(f"unexpected driven response in {key}")
        h.update(q)
        stats.add(q * .125, block)
        spike_count += int(np.bitwise_count(y.packed).sum())
        records.append([start, end, digest(block), digest(y.packed), digest(q)])
        if collect:
            if not np.isfinite(y.trace).all():
                raise ValueError("nonfinite monitored state")
            if key in MATCH:
                weights = y.trace[3::PERIOD, :, 8][:, w_probes]
                worst = max(worst, float(np.max(np.abs(weights - ref.states[start]))))
                if worst >= 1e-11:
                    raise ValueError(f"weight mismatch at record {start}")
            np.savez_compressed(dest / f"{key}-{start}-ticks.npz", inputs=block, packed=y.packed,
                                trace=y.trace, ports=ports, columns=TRACE, forecast=q)
    if model.tick != n * 50 * PERIOD:
        raise ValueError("clock mismatch")
    summary = dict(parameters=params, cells=len(g.cells), contacts=sum(map(len, g.inputs)),
                   regions={k: [r.start, r.stop] for k, r in g.regions.items()},
                   receptors=g.receptors, anatomy=save_graph(dest/f"{key}-graph.json.gz", g),
                   ticks=model.tick, spikes=spike_count, forecast_sha256=h.hexdigest(),
                   observed_weight_error=worst if key in MATCH else None,
                   wall=time.perf_counter()-begin, cpu=time.process_time()-cpu)
    write(dest/f"{key}-ledger.json", dict(**summary, chunks=records))
    if key in MATCH and h.hexdigest() != ref.quantized:
        raise ValueError(f"analytic quantization mismatch for {key}")
    return stats, summary


def save_scores(dest, key, scores, split):
    np.savez_compressed(dest/f"{key}-scores.npz", fields=FIELDS, rows=scores.rows,
                        calibration=scores.calibration)
    return {"acquisition": scores.summarize(slice(None, split)),
            "validation": scores.summarize(slice(split, None))}


def run_order(dest, data):
    start, cpu = time.perf_counter(), time.process_time()
    dest.mkdir()
    retain = {0, data.split, len(data.samples)-1}
    source = sources()
    rev = os.environ.get("PAULA_ARCHIVE_TREE")
    if not rev and (ROOT/".git").exists():
        rev = subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip()
    write(dest/"order.json", dict(**data.manifest, revision=rev, sources=source, python=sys.version,
          platform=platform.platform(), numpy=np.__version__, retained=sorted(retain)))
    np.savez_compressed(dest/"order.npz", rows=data.rows, subjects=data.subject)
    ref = comparator(data.samples, retain)
    scores = {k: save_scores(dest, k, s, data.split) for k, s in ref.scores.items()}
    info = {"analytic": dict(sha256=ref.quantized, wall=time.perf_counter()-start,
                              cpu=time.process_time()-cpu)}
    for name in CONDITIONS:
        measured, info[name] = run_case(dest, data, name, ref, retain)
        scores[name] = save_scores(dest, name, measured, data.split)
        print(dest.name, name, f"{info[name]['wall']:.2f}s", flush=True)
    if source != sources():
        raise RuntimeError("source changed during run")
    write(dest/"summary.json", dict(scores=scores, info=info, wall=time.perf_counter()-start,
          cpu=time.process_time()-cpu, peak_rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dest", type=Path)
    parser.add_argument("dataset", nargs="?", choices=tuple(ARCHIVES))
    parser.add_argument("seed", type=int, nargs="?", choices=SEEDS)
    args = parser.parse_args()
    if (args.dataset is None) != (args.seed is None):
        parser.error("specify dataset and seed together")
    if args.dataset:
        run_order(args.dest, cohort(args.dataset, args.seed))
    else:
        args.dest.mkdir()
        for name in ARCHIVES:
            for seed in SEEDS:
                run_order(args.dest/f"{name}-{seed}", cohort(name, seed))


if __name__ == "__main__":
    main()
