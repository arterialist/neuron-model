"""Exact short-history causal challenge from POOL_STUDY.md, independent of trial seeds."""
from collections import defaultdict
from itertools import combinations

import numpy as np

from neuron.streams.graph import Activity, TRACE
from neuron.streams.pooling import PoolStream, pooling
from .pool_audit import check, continuous, doublet, equal, observe, oracle, precision
from .pool_record import keep_anatomy, witnesses
from .pool_study import sha, validate_record
from .study import write


def search():
    # Most significant bit first. The last four outcomes have origins 7 through 10.
    x = ((np.arange(4096) >> np.arange(11, -1, -1)[:, None]) & 1).astype(np.uint8)
    q, boundary = precision(x, 16, continuous(x), doublet(x))
    f, s = q[7:11, 0], q[7:11, 1]
    y = x[8:].astype(np.int64)*16
    d = ((s-y)**2-(f-y)**2).sum(0)
    v = ((s-f)**2).sum(0)
    costs = np.array([((i*f+(4-i)*s-4*y)**2).sum(0) for i in range(5)])
    a = costs.argmin(0)
    groups = defaultdict(list)
    for i in np.flatnonzero(d > 0).tolist():
        groups[int(d[i])].append(i)
    response = np.stack([i*q[-1, 0]+(4-i)*q[-1, 1] >= 32 for i in range(5)])
    choices = {(i, j): np.flatnonzero(response[i] != response[j]).tolist()
               for i in range(5) for j in range(5)}
    totals = np.zeros((3, 2), dtype=np.int64)
    best = None
    count = x.sum(0)
    for ids in groups.values():
        for i, j in combinations(ids, 2):
            if v[i] == v[j] or a[i] == a[j]:
                continue
            depth = 1 if i%16 != j%16 else (2 if count[i] != count[j] else 3)
            totals[:depth, 0] += 1
            compatible = choices[a[i], a[j]]
            if compatible:
                totals[:depth, 1] += 1
                key = (i, j, compatible[0])
                if best is None or key < best:
                    best = key
    return dict(triple=best, totals=totals.tolist()), dict(
        inputs=x, boundary=boundary, advantages=d, discrepancies=v,
        gates=a, costs=costs, final=q[-1], possible_responses=response)


def trial(p, case, y):
    ports = witnesses(p)
    run = PoolStream(p)
    past = run.run(y[:-1], trace=ports)
    branch = run.branch()
    tail = run.run(y[-1:], trace=ports)
    elapsed = branch.branch().run(y[-1:], trace=ports)
    for key in ("packed", "trace"):
        equal(getattr(elapsed, key), getattr(tail, key), "changed challenge replay")
    block = branch.branch(p.returns).run(y[-1:], trace=ports)
    disconnected = observe(p, block, disconnected=True)
    whole = Activity(np.concatenate([past.packed, tail.packed]),
                     np.concatenate([past.trace, tail.trace]), tail.count)
    equal(tail.spikes(range(p.transmission.start)), block.spikes(range(p.transmission.start)),
          "cut upstream spike")
    check(np.isfinite(whole.trace).all() and np.isfinite(block.trace).all(), "nonfinite challenge")
    live = observe(p, whole)
    info = {}
    oracle(p, y, live, case, diagnostics=info)
    record = dict(input=y, ports=ports, fields=TRACE, packed=whole.packed, trace=whole.trace,
                  cut=block.packed, cut_trace=block.trace, boundary=info["boundary"], **vars(live))
    # Recipient is channel 1, donor is channel 0.
    result = dict(memory=live.memory[-1, :, 1].tolist(), slots=int(live.gates[-1, 0, 0]),
                  transmitted=int(live.forecast[-1, 0, 1]), spike=int(live.response[-1, 0, 1]),
                  cut=int(disconnected.response[-1, 0, 1]))
    return result, record


def challenge(root, verify):
    folder = root/"challenge"
    if not verify:
        folder.mkdir()
    out, data = search()
    files = {}
    def keep(name, arrays):
        dest = folder/f"{name}.npz"
        if not verify:
            with dest.open("xb") as f:
                np.savez_compressed(f, **arrays)
        validate_record(dest, arrays)
        files[name] = sha(dest)
    keep("enumeration", data)
    out["files"] = files
    out["success"] = False
    if out["triple"] is not None:
        first, second, fixed = out["triple"]
        out["input"] = ["".join(map(str, data["inputs"][:, i])) for i in out["triple"]]
        for key in ("advantages", "discrepancies"):
            out[key] = data[key][[first, second]].tolist()
        for case in ("intact", "competition"):
            p = pooling(((0,), (1,)), (1, 0), case=case)
            files[case] = keep_anatomy(folder/(case+".z"), p, not verify)
            out[case] = []
            for side, donor in enumerate((first, second)):
                y = data["inputs"][:, [donor, fixed]]
                result, arrays = trial(p, case, y)
                check(result["slots"] == (data["gates"][donor] if case == "intact" else 4),
                      "challenge induction")
                out[case].append(result)
                keep(f"{case}-{side}", arrays)
        a, b = out["intact"]
        c, d = out["competition"]
        out["success"] = (a["memory"] == b["memory"] == c["memory"] == d["memory"]
                          and a["spike"] != b["spike"] and c["spike"] == d["spike"]
                          and a["cut"] == b["cut"] == c["cut"] == d["cut"])
    write(folder/("replay.json" if verify else "record.json"), out)
    if verify:
        check(sha(folder/"replay.json") == sha(folder/"record.json"), "challenge mismatch")
    return out
