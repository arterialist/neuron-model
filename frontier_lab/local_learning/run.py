"""D1 execution and passive spike records. Run via python -m from neuron-model."""
import argparse
import hashlib
import platform
import resource
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from frontier_lab.event_prediction.study import digest, save_graph, write
from neuron import _paula_rust
from neuron.streams.graph import Activity, TRACE
from .design import CLASSES, CONDITIONS, ROOT, SEEDS, TASKS, circuit, material


def sources():
    here = Path(__file__).resolve().parent
    files = [ROOT/x for x in (
        "RESEARCH_PROTOCOL.md", "uv.lock", "neuron/neuron.py", "neuron/network.py",
        "neuron/_rust_bridge.py", "rust/src/stream.rs", "rust/src/lib.rs", "rust/src/sim.rs",
        "formal/Paula/Hierarchy.lean", "formal/verify_hierarchy.py", "tests/test_hierarchy.py",
        "neuron/streams/HIERARCHY.md", "frontier_lab/event_prediction/study.py",
        "frontier_lab/event_prediction/data.py", "frontier_lab/data_loaders.py")]
    files.extend([here/"PROTOCOL.md", here/"run.py", here/"design.py", here/"score.py", here/"replay.py"])
    files.extend(sorted((ROOT/"neuron/streams").glob("*.py")))
    files.append(Path(_paula_rust.__file__))
    return {str(p.relative_to(ROOT)): digest(p.read_bytes()) for p in files}


def ensure(condition, message):
    if not condition:
        raise ValueError(message)


def intervals(n, keep):
    i = 0
    for bound in sorted(keep):
        while i < bound:
            end = min(bound, i+32)
            yield i, end
            i = end
        yield i, i+1
        i += 1
    ensure(i == n, "last period must be retained")


def read(bits, ids):
    a, b = ids.start, ids.stop
    return np.unpackbits(bits[..., a//8:(b+7)//8], axis=-1, bitorder="little")[..., a%8:a%8+b-a]


def record(c, f, packet, tick, paired):
    """Spike timing and polarity, never used as inputs."""
    width = packet.packed.shape[-1]
    stack = packet.packed.reshape(-1, c.period, width)
    ever = np.bitwise_or.reduce(stack, axis=0)

    def single(ids, phase):
        matrix = read(ever, ids)
        when = tick+phase
        if matrix[:when].any() or matrix[when+1:].any():
            raise ValueError(("stray discharge", ids, phase))
        return read(stack[:, when], ids)

    def poles(x, name):
        a, b = single(x.on, x.time), single(x.off, x.time)
        ensure(((a+b) == 1).all(), name+" polarity")
        return a

    ensure(single(range(c.clock, c.clock+1), 0).all(), "lost oscillator")
    observed = single(c.observed, 17)
    obs = dict(stim=poles(c.source, "prompt"), seen=observed)
    for i, a in enumerate(c.areas):
        obs[f"q{i}"] = poles(a.early, "prediction")
        obs[f"r{i}"] = poles(a.late, "reactivation")
        pos, neg = (single(z, a.request.time) for z in (a.request.on, a.request.off))
        ensure(not (pos & neg).any(), "simultaneous signs")
        obs[f"pos{i}"], obs[f"neg{i}"] = pos, neg
    if paired:
        report = single(c.report, c.decision)
        ensure(c.decision < 16 and (report.sum(1) == 1).all(), "missing decision")
        obs["report"] = report
    else:
        expect = obs[f"q{len(c.areas)-1}"]
        np.testing.assert_array_equal(single(f.mismatch, 18), expect ^ observed)
    return {key: np.packbits(z, axis=1, bitorder="little") for key, z in obs.items()}


def ports(c):
    traced = []
    for key, ids in c.graph.regions.items():
        i = ids[0]
        n = max(1, len(c.graph.inputs[i]))
        traced.extend((i, p) for p in range(n if key.endswith(".principal") else 1))
    full = [(j, p) for area in c.areas for j in area.cells for p in range(2*area.afferents.shape[1])]
    return traced, full


def preserve(path, i, engine, stimulus, monitor, synapses, c):
    """Save all cells plus full temporal traces on sentinel contacts and final weights."""
    m = len(monitor)
    a = engine.run(stimulus[:-1], trace=monitor)
    b = engine.run(stimulus[-1:], trace=monitor+synapses)
    trace = np.concatenate((a.trace, b.trace[:, :m]))
    ensure(np.isfinite(trace).all() and np.isfinite(b.trace).all(), "nonfinite state")
    weights = b.trace[0, m:, 8].copy()
    ensure((weights >= 0.).all() and (weights <= 1.).all(), "contact outside bounds")
    if c.case != "long":
        np.testing.assert_array_equal(weights[::2]+weights[1::2], 1.)
    packet = Activity(np.concatenate((a.packed, b.packed)), trace, a.count)
    np.savez_compressed(path/f"tick_{i}.npz", stimulus=stimulus, spikes=packet.packed,
                        trace=trace, weights=weights, after_tick=engine.tick-1)
    return packet


def acquire(path, task, name, seed, depth, variant, data):
    path.mkdir()
    t0, cpu0 = time.perf_counter(), time.process_time()
    f = circuit(task, name, seed, depth, variant)
    c, paired = f.cortex, task == "associate"
    g = c.graph
    tick = f.clock_tick if paired else 1
    train = data.split * (1 if paired else 50)
    if paired:
        x = data.samples
        tokens = np.full(len(x), -1, np.int64)
        tokens[:train] = data.labels[:train]
    else:
        ensure(data.labels is None, "label-free panel")
        x = data.samples.reshape(-1, data.samples.shape[-1])
    n = len(x)
    keep = {0, 1, train//2, train-1, train, train+2, n-1}
    ensure(train >= 4 and train+3 < n, "insufficient exposure")
    table = save_graph(path/"graph.json.gz", g)
    engine = g.compile()
    monitor, synapses = ports(c)
    paths = {f"{key}{i}": getattr(a, key) for i, a in enumerate(c.areas)
             for key in ("afferents", "distal", "sign")}
    np.savez_compressed(path/"ports.npz", monitored=monitor, all_weights=synapses,
                        columns=np.asarray(TRACE), code=c.code, **paths)
    per_area = [dict(n=len(a.cells), inputs=a.afferents.shape[1], first=a.cells.start,
                     query=a.query, write=a.write, revisit=a.revisit, eta=a.gain, fresh=a.fresh,
                     returning=a.distal.shape[1], request=a.request.time) for a in c.areas]
    record_spec = dict(depth=depth, variant=variant, table=table, clock=tick, train=train,
                       n=n, keep=sorted(keep), period=c.period, areas=per_area,
                       neurons=len(g.cells), contacts=sum(map(len, g.inputs)),
                       data_contacts=len(synapses), covered_width=len(c.source.on))
    write(path/"spec.json", record_spec)
    packed, stimulus = hashlib.sha256(), hashlib.sha256()
    ledger = {}
    t1, cpu1 = time.perf_counter(), time.process_time()
    event_time = 0.
    for i, j in intervals(n, keep):
        u = f.exposures(x[i:j], tokens[i:j], birth=(i == 0)) if paired else (
            f.exposures(x[i:j], birth=(i == 0)))
        stimulus.update(u)
        s = time.perf_counter()
        if i in keep:
            p = preserve(path, i, engine, u, monitor, synapses, c)
        else:
            p = engine.run(u)
        event_time += time.perf_counter()-s
        packed.update(p.packed)
        ensure(engine.tick == j*c.period, "sample clock drift")
        result = record(c, f, p, tick, paired)
        result["spikes"] = np.bitwise_count(p.packed).reshape(j-i, -1).sum(1, dtype=np.int64)
        for key, val in result.items():
            if key not in ledger:
                ledger[key] = np.empty((n, *val.shape[1:]), dtype=val.dtype)
            ledger[key][i:j] = val
    np.savez_compressed(path/"events.npz", **ledger)
    storage = {p.name: digest(p.read_bytes()) for p in sorted(path.iterdir()) if p.is_file()}
    summary = dict(input_sha256=stimulus.hexdigest(), spikes_sha256=packed.hexdigest(), files=storage,
                   ticks=engine.tick, spikes=int(ledger["spikes"].sum()), engine_and_trace_s=event_time,
                   build_and_log_s=t1-t0, stream_s=time.perf_counter()-t1, build_cpu_s=cpu1-cpu0,
                   stream_cpu_s=time.process_time()-cpu1, rss_process_peak=resource.getrusage(0).ru_maxrss)
    write(path/"receipt.json", summary)
    return summary


def run(out, task, name, seed):
    out.mkdir(parents=True)
    signature = sources()
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    write(out/"run.json", dict(commit=commit, python=sys.version, platform=platform.platform(),
                                numpy=np.__version__, sources=signature))
    d = material(task, name, seed)
    write(out/"material.json", d.manifest)
    meta = dict(rows=d.rows, subjects=d.subjects, samples=d.samples)
    if task == "associate":
        meta["labels"] = d.labels
    np.savez_compressed(out/"rows.npz", **meta)
    for depth, cases in CONDITIONS.items():
        for case in cases:
            info = acquire(out/f"{depth}-{case}", task, name, seed, depth, case, d)
            print(task, name, seed, depth, case, round(info["stream_s"], 3), flush=True)
    ensure(sources() == signature, "source changed during the run")
    from .score import evaluate
    write(out/"results.json", evaluate(out))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("out", type=Path)
    cli.add_argument("task", choices=TASKS)
    cli.add_argument("name", choices=CLASSES)
    cli.add_argument("seed", type=int, choices=SEEDS)
    args = cli.parse_args()
    run(**vars(args))
