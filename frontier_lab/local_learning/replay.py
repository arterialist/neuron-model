"""Independent chunking and checkpoint replay from a D1 life."""
import argparse
import gzip
from hashlib import sha256
from pathlib import Path

import numpy as np

from .design import circuit
from .score import load, check, unpack, CLASSES
from .run import sources


def _check_distal(graph, endpoint, edge, sign, elapsed):
    # Each synapse consumes its explicit delay plus the transfer tick.
    # Follow 64-tick relays *backwards* from the postsynaptic terminal.
    while True:
        src, weight, delay, release, mod, fixed = edge
        check((weight, release, mod, fixed) == (sign, 1., [0., 0.], 0.), "distal drive")
        check(0 <= delay < 64, "distal delay")
        elapsed -= 1+delay
        if src == endpoint:
            check(elapsed == 0, "distal timing")
            break
        check(elapsed >= 64 and len(graph["inputs"][src]) == 1, "distal address")
        edge, = graph["inputs"][src]
        check(edge[2] == 63, "span latency")
        sign = 1


def audit_wires(c, path):
    from tempfile import TemporaryDirectory
    from frontier_lab.event_prediction.study import save_graph
    import json
    compressed = gzip.decompress((path/"graph.json.gz").read_bytes())
    info = load(path/"spec.json")
    check(sha256(compressed).hexdigest() == info["table"], "graph digest")
    with TemporaryDirectory() as tmp:
        check(save_graph(Path(tmp)/"graph.gz", c.graph) == info["table"], "wiring changed")
    graph = json.loads(compressed)
    check([list(v) for v in c.graph.regions.values()] == [
        list(range(first, stop)) for _, first, stop in graph["regions"]], "anatomy changed")
    check(sum(len(v) for v in graph["inputs"]) == info["contacts"], "geometry")
    # Independently check present and missing feedback edge bundles.
    for i, a in enumerate(c.areas[:-1]):
        target = c.areas[-1] if c.case == "direct" else c.areas[i+1]
        gone = c.case == "cut" or (info["variant"] == "early_cut" and i == 0)
        for j, low in enumerate(a.request.on):
            for sign, neuron in ((1, low), (-1, a.request.off[j])):
                row = graph["inputs"][neuron]
                check(len(row) == (1 if gone else 1+2*a.distal.shape[1]), "anatomical cut")
                if gone:
                    continue
                for n, col in enumerate(a.distal[j]):
                    pos, neg = row[1+2*n:3+2*n]
                    polarity = sign*int(a.sign[j, n])
                    elapsed = a.request.time - target.request.time
                    if c.case == "shift":
                        elapsed += c.period
                    _check_distal(graph, target.request.on[col], pos, polarity, elapsed)
                    _check_distal(graph, target.request.off[col], neg, -polarity, elapsed)
    return info


def replay(out, case):
    manifest = load(out/"material.json")
    check(sources() == load(out/"run.json")["sources"], "version mismatch")
    task, name, seed = (manifest[k] for k in ("task", "name", "seed"))
    path = out/case
    number, variant = case.split("-", 1)
    depth = int(number)
    f = circuit(task, name, seed, depth, variant)
    c = f.cortex
    spec = audit_wires(c, path)
    activation = unpack(path, spec, CLASSES[name])
    with np.load(out/"rows.npz") as material:
        x = material["samples"]
        if task == "associate":
            y = material["labels"].copy()
            y[manifest["train"]:] = -1
        else:
            x = x.reshape(-1, x.shape[-1])
    with np.load(path/"ports.npz") as keys:
        monitor = keys["monitored"].tolist()
        weights = keys["all_weights"].tolist()
    sim = c.graph.compile()
    recorded, spikes = sha256(), sha256()
    cursor = 0
    prefix = []
    while cursor < len(x):
        end = min(cursor+17, len(x))
        for k in spec["keep"]:
            if cursor < k < end:
                end = k
        retained = cursor in spec["keep"]
        if retained:
            end = cursor+1
        if task == "associate":
            u = f.exposures(x[cursor:end], y[cursor:end], birth=(cursor == 0))
        else:
            u = f.exposures(x[cursor:end], birth=(cursor == 0))
        recorded.update(u)
        if retained:
            with np.load(path/f"tick_{cursor}.npz") as saved:
                np.testing.assert_array_equal(saved["stimulus"], u)
                # Query the final port history on a fork. Advance the parent
                # in one call, unlike the original split execution.
                fork = sim.branch()
                fork.run(u[:-1])
                final = fork.run(u[-1:], trace=[tuple(v) for v in weights])
                np.testing.assert_array_equal(saved["weights"], final.trace[0, :, 8])
                p = sim.run(u, trace=[tuple(v) for v in monitor])
                np.testing.assert_array_equal(saved["trace"], p.trace)
                np.testing.assert_array_equal(saved["spikes"], p.packed)
        else:
            p = sim.run(u)
        spikes.update(p.packed)
        z = np.unpackbits(p.packed[spec["clock"]+c.areas[-1].early.time::c.period],
                          axis=1, bitorder="little")[:, c.areas[-1].early.on]
        prefix.append(z)
        cursor = end
    receipt = load(path/"receipt.json")
    np.testing.assert_array_equal(np.concatenate(prefix), activation[f"q{depth}"])
    check(sim.tick == spec["n"]*c.period, "tick count")
    check(recorded.hexdigest() == receipt["input_sha256"], "raw stimuli")
    check(spikes.hexdigest() == receipt["spikes_sha256"], "packed spikes")
    return dict(case=case, ticks=sim.tick, digest=spikes.hexdigest())


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("out", type=Path)
    cli.add_argument("case")
    print(replay(**vars(cli.parse_args())))
