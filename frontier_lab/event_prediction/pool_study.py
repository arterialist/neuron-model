"""P3a exposure and exact second pass. See POOL_STUDY.md for the design."""
import argparse
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import platform
import resource
import sys
import time

import numpy as np

from neuron.streams.pooling import CASES, pooling
from .pool_audit import check, equal, groups
from .pool_record import capture, keep_anatomy
from .study import HERE, ROOT, SEEDS, sources, write

WORLDS = ("shared", "independent", "stationary", "pulse")
CONDITIONS = (*CASES, "displaced", "local", "displaced_D", "displaced_V")
AT, N, HAZARD = 2048, 6144, 1/144
FOLD = (2, 3, 0, 1)


def sha(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()


def design():
    files = sources()
    for path in ("neuron/streams/POOLING.md", "formal/Paula/Pooling.lean",
                 "tests/test_pooling.py", "tests/test_pool_study.py", "rust/Cargo.lock"):
        files[path] = sha(ROOT/path)
    return dict(seeds=list(SEEDS), trials=N, at=AT, hazard=HAZARD,
                worlds=list(WORLDS), cases=list(CONDITIONS),
                protocol=sha(HERE/"POOL_STUDY.md"), sources=files,
                python=sys.version, numpy=np.__version__, machine=platform.machine(),
                platform=platform.platform())


def world(seed, name, *, family=310, rows=N):
    check(name in WORLDS, "unknown world")
    rng = np.random.Generator(np.random.PCG64([seed, family]))
    initial = rng.random(16) < .5
    common = np.repeat(rng.random((rows, 2)) < HAZARD, 8, axis=1)
    individual = rng.random((rows, 16)) < HAZARD
    common[0] = individual[0] = False
    innovation = rng.random((rows, 16))
    event = dict(shared=common, independent=individual,
                 stationary=np.zeros_like(common), pulse=common)[name]
    flip = event if name == "pulse" else np.cumsum(event, axis=0)%2 == 1
    high = initial ^ flip
    y = (innovation < np.where(high, .9, .1)).astype(np.uint8)
    return y, dict(initial=initial, event=event, high=high)


def wiring(seed, condition, *, relay_depth=0, advice_delay=0):
    check(condition in CONDITIONS, "unknown condition")
    donors, dest = groups(np.repeat([0, 1], 8), seed)
    check(len(donors) == 4 and all(len(t) == 4 for t in donors), "donor coverage")
    if condition in ("displaced", "displaced_D"):
        dest = tuple(i^2 for i in dest)
    if condition == "local":
        dest = tuple(i^1 for i in dest)
    order = FOLD if condition in ("displaced_V", "displaced_D") else None
    equal(np.bincount(dest, minlength=4), np.full(4, 4), "group exposure")
    for ch, index in enumerate(dest):
        for route, remote in ((index, ("displaced", "displaced_D")),
                              (index if order is None else order[index],
                               ("displaced", "displaced_V"))):
            check((ch in donors[route]) == (condition == "local"), "unexpected self-inclusion")
            check(all((i//8 != ch//8) == (condition in remote) for i in donors[route]),
                  "wrong receiving field")
    case = condition if condition in CASES else "intact"
    brain = pooling(donors, dest, case=case, spread_order=order,
                    relay_depth=relay_depth, advice_delay=advice_delay)
    return brain, case, order


def preflight(seed):
    """Audit the allocated endpoints before any sensory exposure."""
    ref, _, _ = wiring(seed, "intact")
    for name in CONDITIONS:
        p, _, _ = wiring(seed, name)
        check(p.graph.regions == ref.graph.regions and p.returns == ref.returns and
              p.teacher == ref.teacher, "changed cell/port geometry")
        a, b = ref.graph.inputs, p.graph.inputs
        check(all(len(i) == len(j) for i, j in zip(a, b, strict=True)), "changed fan-in")
        for idx, cell in enumerate(p.gates):
            swap = name in ("displaced_D", "displaced_V")
            if name not in ("fast", "half", "slow", "competition"):
                source = p.gates[idx ^ (2*p.slots)] if swap else cell
                check(b[cell][3::3] == a[source][3::3] and b[cell][1::3] == a[cell][1::3]
                      and b[cell][2::3] == a[cell][2::3] and b[cell][0] == a[cell][0],
                      "incorrect donor binding")
                check((a[cell][3::3] != b[cell][3::3]) == swap, "inert terminal swap")
            else:
                for port, e in enumerate(a[cell]):
                    if name == "competition":
                        expected = 0. if port%3 == 0 else e.weight
                    else:
                        bias = name == "fast" or (name == "half" and idx%p.slots < p.slots//2)
                        expected = float(port == 0 and bias)
                    check(b[cell][port] == replace(e, weight=expected), "wrong constant or competition")
        shift = 2 if name in ("displaced", "displaced_D") else int(name == "local")
        for i, port in p.returns:
            e = b[i][port]
            expected = p.gates[(a[i][port].src - p.gates.start) ^ (shift*p.slots)]
            check(e.src == expected and e.delay == a[i][port].delay and
                  e.weight == (0 if name == "no_return" else a[i][port].weight),
                  "incorrect return address")
        for i, port in p.teacher:
            check(b[i][port].mod[1] == float(name != "no_teacher") and
                  (p.graph.cells[i].eta == 0) == (name == "frozen"), "credit control")


def stats(start):
    return dict(wall=time.perf_counter()-start[0], cpu=time.process_time()-start[1],
                maxrss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                rss_unit="bytes" if sys.platform == "darwin" else "KiB")


def validate_record(path, data):
    with np.load(path, allow_pickle=False) as other:
        check(set(other) == set(data), "missing trajectory field")
        for k, v in data.items():
            a, b = other[k], np.asarray(v)
            check(a.shape == b.shape and a.dtype == b.dtype and a.tobytes() == b.tobytes(),
                  "changed trajectory array " + k)


def record(root, seed, condition, *, verify):
    check(seed in SEEDS, "unexpected seed")
    record_frozen(root, seed, condition, verify, design(), wiring, world, condition == "intact")


def record_frozen(root, seed, condition, verify, stamp_data, assemble, generate, paired):
    start = time.perf_counter(), time.process_time()
    stamp = root/"freeze.json"
    check(json.loads(stamp.read_text()) == stamp_data, "unfrozen source or design")
    job = root/f"{seed}-{condition}"
    if not verify:
        job.mkdir()
    p, case, order = assemble(seed, condition)
    g = p.graph
    identity = dict(seed=seed, condition=condition, inputs=list(p.recipients),
                    neurons=len(g.cells), contacts=sum(map(len, g.inputs)),
                    graph=keep_anatomy(job/"wiring.z", p, not verify), stamp=sha(stamp))
    if verify:
        original = json.loads((job/"record.json").read_text())
        check(original["identity"] == identity, "changed graph")
    files, times = {}, {}
    for name in WORLDS:
        before = time.perf_counter(), time.process_time()
        x, truth = generate(seed, name)
        # Only the fixed binary signal crosses the receptor boundary.
        result = capture(p, x, case, at=AT if paired else None, spread_order=order)
        result.update(truth)
        path = job/f"{name}.npz"
        if not verify:
            with path.open("xb") as f:
                np.savez_compressed(f, **result)
        validate_record(path, result)
        files[name] = sha(path)
        times[name] = stats(before)
    if verify:
        check(original["files"] == files, "changed record")
    summary = dict(identity=identity, files=files, times=times, resources=stats(start))
    write(job/("replay.json" if verify else "record.json"), summary)
    print(job.name, "verified" if verify else "recorded", summary["resources"], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("operation", choices=("freeze", "record", "verify"))
    parser.add_argument("seed", type=int, nargs="?", choices=SEEDS)
    parser.add_argument("condition", nargs="?", choices=CONDITIONS)
    args = parser.parse_args()
    if args.operation == "freeze":
        check(args.seed is None and args.condition is None, "cannot select runs")
        args.out.mkdir()
        for seed in SEEDS:
            preflight(seed)
        write(args.out/"freeze.json", design())
        for case in CONDITIONS:
            for seed in SEEDS:
                print(seed, case)
    else:
        record(args.out, args.seed, args.condition, verify=args.operation == "verify")


if __name__ == "__main__":
    main()
