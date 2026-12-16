"""P2. Run a single predeclared development order. Never load test arrays."""
import argparse
import hashlib
import os
from pathlib import Path
import platform
import resource
import subprocess
import sys
import time

import numpy as np

from neuron.streams.evidence import EvidenceStream, PERIOD, ETA, LEVELS, VARIANTS
from neuron.streams.graph import TRACE
from .count_baselines import compare, MATCHED
from .data import cohort, SEEDS
from .metrics import Scores
from .study import chunks, digest, sources, write, save_scores, save_graph, ROOT, HERE

SHAPES = {"shd": (140,), "ssc": (140,), "dvs": (2, 16, 16)}


def signature():
    manifest = sources()
    for f in (HERE/"COUNT_PROTOCOL.md", ROOT/"formal/Paula/Evidence.lean",
              ROOT/"formal/verify_streams.py", ROOT/"formal/Paula/Oracle.lean"):
        manifest[str(f.relative_to(ROOT))] = digest(f.read_bytes())
    return manifest


def decode(packed, ids, rows, channels, *, late):
    # Collapse ticks only for the off-window test. Never discard a stray spike.
    first = ids.start % 8
    take = slice(first, first+len(ids))
    block = packed[:, ids.start//8:(ids.stop+7)//8].reshape(rows*50, PERIOD, -1)
    ever = np.unpackbits(np.bitwise_or.reduce(block, axis=0), axis=1, bitorder="little")[:, take]
    if ever[np.arange(PERIOD) != 6].any():
        raise ValueError("spike outside forecast time")
    fired = np.unpackbits(block[:, 6], axis=1, bitorder="little")[:, take]
    fired = fired.reshape(rows, 50, channels, LEVELS)
    unordered = int(np.any(fired[..., 1:] > fired[..., :-1], axis=-1).sum())
    if not late and unordered:
        raise ValueError("threshold order violated")
    return np.ascontiguousarray(fired.sum(axis=-1, dtype=np.uint8)), unordered


def probe_ids(anatomy):
    ids = [(bank[0], p) for bank in anatomy.forecast.plastic for p in range(34)]
    widths = {"pair": 4, "triple": 8, "conjunction": 32, "repeat": 32,
              "optional_read": 32, "forecast": LEVELS}
    for key, cells in anatomy.graph.regions.items():
        if not key.startswith("evidence"):
            for cell in cells[:widths.get(key, 1)]:
                ids.extend((cell, p) for p in range(max(len(anatomy.graph.inputs[cell]), 1)))
    return ids


def validate_trace(y, anatomy, start, key, reference, samples):
    if not np.isfinite(y.trace).all():
        raise ValueError("nonfinite activity")
    observed = y.trace[3::PERIOD, :LEVELS*34, 8].reshape(50, LEVELS, 34)
    forecast = anatomy.forecast
    target = samples.reshape(50, -1)
    if key == "shifted":
        target = np.roll(target, -1, axis=1)
    for pop, spike in ((anatomy.on, target), (anatomy.off, np.logical_not(target))):
        traces = y.spikes(pop)
        np.testing.assert_array_equal(traces[2::PERIOD], spike)
        if traces.sum() != spike.sum():
            raise ValueError("mistimed instructor")
    # Check circuit identity without constructing an uncompressed dense graph.
    cue = y.spikes(anatomy.cues[:32])
    np.testing.assert_array_equal(cue[3::PERIOD].sum(axis=1), 1)
    if cue.sum() != 50:
        raise ValueError("mistimed context")
    selected = cue[3::PERIOD].argmax(axis=1)
    base = key if key in MATCHED else "local"
    code = MATCHED.index(base)
    expected = np.array([c[code] for _, _, c in reference.states[start]])
    np.testing.assert_array_equal(selected, expected)
    releases = y.spikes(forecast.relay[:32]).reshape(50, PERIOD, 32)
    count = releases.sum(axis=2)
    wanted = np.zeros_like(count)
    wanted[:, [2, 4]] = 1
    if start == 0:
        wanted[0, 2] = 0
    if key == "four":
        wanted[:, 5:8] = 1
    if key == "irregular":
        wanted[:, 6] = ((np.arange(50) + 50*start) % 7 == 0)
    if key == "late":
        wanted[:, 0] = 1
        if start == 0:
            wanted[0, 0] = 0
    np.testing.assert_array_equal(count, wanted)
    np.testing.assert_array_equal(releases[:, 4], cue[3::PERIOD])
    np.testing.assert_array_equal(releases[1:, 2], cue[3::PERIOD][:-1])
    if key == "late":
        np.testing.assert_array_equal(releases[1:, 0], cue[3::PERIOD][:-1])
    for t in (5, 6, 7):
        np.testing.assert_array_equal(releases[:, t], cue[3::PERIOD]*wanted[:, t, None])
    if key != "late":
        quantile = (np.arange(LEVELS) + .5)[None, :, None]/LEVELS
        k = np.stack([a[code] for a, _, _ in reference.states[start]])[:, None, :]
        n = np.stack([b[code] for _, b, _ in reference.states[start]])[:, None, :]
        if key == "frozen":
            k.fill(0)
            n.fill(0)
        ideal = .5+ETA*(k+.5-quantile*(n+1))
        np.testing.assert_array_equal(observed[..., :32], ideal)
        all_weights = y.trace[:, :LEVELS*34, 8].reshape(-1, LEVELS, 34)
        np.testing.assert_array_equal(all_weights[..., 32], 1)
        np.testing.assert_array_equal(all_weights[..., 33], 0)
        for a in range(3, len(y.trace), PERIOD):
            np.testing.assert_array_equal(np.ptp(all_weights[a:a+PERIOD], axis=0), 0)
    return int(wanted.sum()), float(observed[:, :, 33].max())


def run_case(dest, data, shape, key, blocks, ref, retain):
    t0, cpu = time.perf_counter(), time.process_time()
    n, _, c = data.samples.shape
    model = EvidenceStream(shape, key)
    net = model.anatomy
    ports = probe_ids(net)
    stats = Scores(n)
    records = []
    h = hashlib.sha256()
    spikes = unordered = differing_chunks = 0
    inspections = {}
    for index, (start, end) in enumerate(blocks):
        block = data.samples[start:end]
        retain_now = start in retain
        y = model.run(block.reshape(-1, c), trace=ports if retain_now else ())
        q, errors = decode(y.packed, net.forecast.forecast, end-start, c, late=key == "late")
        unordered += errors
        h.update(q)
        base = key if key in MATCHED else "local"
        if digest(block) != ref.inputs[index]:
            raise ValueError("sample order invalid")
        if digest(q) != ref.hashes[base][index]:
            differing_chunks += 1
            if key not in ("frozen", "late"):
                raise ValueError(f"{key} disagrees with the integer comparison at {start}")
        if key == "frozen" and not (q == 4).all():
            raise ValueError("nonconstant frozen output")
        stats.add(q/LEVELS, block)
        spikes += int(np.bitwise_count(y.packed).sum())
        records.append([start, end, digest(block), digest(y.packed), digest(q)])
        if retain_now:
            inspections[start] = validate_trace(y, net, start, key, ref, block)
            # Retain all comparator port weights and events. Identical cell
            # variables across 34 ports are stored once per cell and tick.
            p = 34*LEVELS
            selected = [*range(0, p, 34), *range(p, len(ports))]
            np.savez_compressed(dest/f"{key}-{start}-ticks.npz", inputs=block, packed=y.packed, forecast=q,
                    trace=y.trace[:, selected], columns=TRACE, ports=np.asarray(ports)[selected],
                    contacts=y.trace[:, :p, 8:11], contact_ports=ports[:p], contact_columns=TRACE[8:11])
        del y
    if model.engine.tick != n*50*PERIOD:
        raise ValueError("incomplete trajectory")
    g = net.graph
    summary = dict(cells=len(g.cells), contacts=sum(map(len, g.inputs)), ticks=model.engine.tick, spikes=spikes,
                   anatomy=save_graph(dest/f"{key}-graph.json.gz", g), forecast_sha256=h.hexdigest(),
                   differing_chunks=differing_chunks, unordered=unordered, release_count_off_max=inspections,
                   wall=time.perf_counter()-t0, cpu=time.process_time()-cpu)
    write(dest/f"{key}-ledger.json", dict(**summary, chunks=records))
    return stats, summary


def run_order(dest, data, shape):
    t0, cpu = time.perf_counter(), time.process_time()
    dest.mkdir()
    retain = {0, data.split, len(data.samples)-1}
    blocks = list(chunks(len(data.samples), retain))
    source = signature()
    rev = os.environ.get("PAULA_ARCHIVE_TREE")
    if not rev and (ROOT/".git").exists():
        rev = subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip()
    write(dest/"order.json", dict(**data.manifest, revision=rev, sources=source, python=sys.version,
          platform=platform.platform(), numpy=np.__version__, retained=sorted(retain), shape=shape))
    np.savez_compressed(dest/"order.npz", rows=data.rows, subjects=data.subject)
    ref = compare(data.samples, shape, blocks, retain)
    scores = {k: save_scores(dest, k, s, data.split) for k, s in ref.scores.items()}
    info = {"analytic": dict(wall=time.perf_counter()-t0, cpu=time.process_time()-cpu)}
    write(dest/"analytic-ledger.json", dict(hashes=ref.hashes, inputs=ref.inputs))
    for key in VARIANTS:
        measured, info[key] = run_case(dest, data, shape, key, blocks, ref, retain)
        scores[key] = save_scores(dest, key, measured, data.split)
        print(dest.name, key, f"{info[key]['wall']:.2f}s", flush=True)
    if source != signature():
        raise RuntimeError("source changed during study")
    write(dest/"summary.json", dict(scores=scores, info=info, wall=time.perf_counter()-t0,
          cpu=time.process_time()-cpu, peak_rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("dest", type=Path)
    cli.add_argument("dataset", choices=tuple(SHAPES))
    cli.add_argument("seed", type=int, choices=SEEDS)
    args = cli.parse_args()
    run_order(args.dest, cohort(args.dataset, args.seed), SHAPES[args.dataset])


if __name__ == "__main__":
    main()
