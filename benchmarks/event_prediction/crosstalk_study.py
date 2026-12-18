"""P2e predeclared reciprocal order experiment. No task data or training labels."""
from pathlib import Path
import platform
import resource
import sys
import time

import numpy as np

from .crosstalk import (A, B, CASES, CHANNELS, FOCI, GAPS, PERIOD, RANDOM, SCALE, SIZE,
                        TRACE, anatomy, equal, inspect_grades, inspect_pulses, observer, pair,
                        probes, random_stream, routing, stimulus, upstream)
from .peak_study import source_manifest
from .study import HERE, ROOT, SEEDS, digest, save_graph, write
from .window_study import save


def sources():
    return {**source_manifest(), **{str(p.relative_to(ROOT)): digest(p.read_bytes()) for p in
            (HERE/"CROSSTALK_STUDY.md", ROOT/"formal/Paula/Crosstalk.lean")}}


def short_reference():
    """Exact spike trajectories including both orders and the second read of each cue."""
    x = pair(size=8)
    ref = {}
    for g in (33, 34):
        a = anatomy(g, "swap")
        inps = stimulus(x)
        out = a.graph.compile().run(inps, PERIOD)
        schedule = np.zeros((len(x)*PERIOD, inps.shape[1]), np.float32)
        schedule[::PERIOD] = inps
        for native in (True, False):
            network = a.graph.reference(native=native)
            equal(np.stack([network.step(u) for u in schedule]), out.spikes())
        ref[g] = dict(ticks=len(schedule), cells=out.count, sha256=digest(out.packed))
    return ref


def trial(dest, x, gap, case, permutation=None):
    wall, cpu = time.perf_counter(), time.process_time()
    paired = permutation is None
    a = anatomy(gap, case, permutation)
    ports = probes(a, paired)
    inputs = stimulus(x)
    out = a.graph.compile().run(inputs, PERIOD, trace=ports)
    theory = observer(x, gap, case, permutation)
    inspect_pulses(a, out, x, theory, gap, case)
    inspect_grades(a, out, x, theory, gap, ports)
    upstream(a, out, x, ports)
    name = f"{gap}-{case}"
    pi, enabled = routing(case, permutation)
    # Storage grouped by port and variable to preserve the trace losslessly.
    save(dest, name, dict(inputs=inputs, packed=out.packed, columns=TRACE, ports=ports,
                          grades=out.trace.transpose(1, 2, 0).copy(), pi=pi, enabled=enabled,
                          faults=theory["faults"]))
    wiring = save_graph(dest/(name+".json.gz"), a.graph)
    obs = out.spikes(a.forecast.forecast)[6::PERIOD].reshape(len(x), CHANNELS, 8)
    votes = out.spikes(a.graph.regions["read"])[7::PERIOD]
    result = dict(gap=gap, case=case, packed=digest(out.packed), wiring=wiring,
                  grades=digest(out.trace), cells=out.count, contacts=sum(map(len, a.graph.inputs)),
                  ticks=len(out.packed), spikes=int(np.unpackbits(out.packed).sum()),
                  bytes=(dest/(name+".npz")).stat().st_size,
                  faults=int(theory["faults"].sum()), readouts=obs.size,
                  consumers=int(votes.sum()), comparisons=(len(x)-1)*CHANNELS*8,
                  cpu=time.process_time()-cpu, wall=time.perf_counter()-wall)
    return result, obs, votes, theory, out.trace


def endpoint(obs, vote, expected, traces, reverse, gap, case):
    idx = list(FOCI[::-1] if reverse else FOCI)
    equal(expected["cue"][:4, idx], [[B, B], [17, 17], [2, 2], [12, 4]])
    equal(expected["cue"][4:, idx], np.tile([[A, B], [B, A]], ((SIZE-4)//2, 1)))
    # Index by alternating order, threshold j, port, measurement.
    v = traces.reshape(-1, 2, 2, 6, len(TRACE))[:, [FOCI.index(i) for i in idx]]
    equal(v[:181, 0], v[:181, 1][:, :, [0, 1, 3, 2, 4, 5]])
    h = obs[4:, idx].sum(-1).reshape(-1, 2, 2)
    hv = vote[4:, idx].reshape(-1, 2, 2)

    def by_identity(a):
        return np.stack((a[:, :, 0], a[:, ::-1, 1]), axis=1)

    paired = by_identity(h)
    consumer = by_identity(hv)
    target = [[2, 4]]*2
    if case.endswith("_frozen"):
        target = [[4, 4]]*2
    elif gap < 34 and case == "swap":
        target = [[6, 6], [4, 4]]
    elif gap < 34 and case == "identity":
        target = [[4, 6]]*2
    equal(paired[1], target)
    if gap < 34 and case == "swap":
        equal(paired[1:], np.broadcast_to(target, paired[1:].shape))
        equal(consumer[1:], paired[1:] >= 6)
    if not case.endswith("_frozen") and (gap >= 34 or case == "masked"):
        equal(paired[-1], 0)
    raw = (v[..., :2, TRACE.index("weight")]-.5)*SCALE
    if case == "swap" and gap < 34:
        equal(raw[222], np.tile([[[-1, 6], [-3, 2]]], (2, 1, 1)))
        equal(raw[223], [[[8, 6], [8, 2]], [[-1, -3], [-3, -9]]])
        equal(raw[267], [[[8, 15], [8, 13]], [[-10, -3], [-14, -9]]])
    # All first-A receiver states are retained, even in negative controls.
    return dict(return_codes=paired[1].tolist(), last_codes=paired[-1].tolist(),
                return_spikes=consumer[1].tolist(), last_spikes=consumer[-1].tolist(),
                contrast=float(paired[1, 0].mean()-paired[1, 1].mean())/8,
                first_offsets=raw[[222, 223, 267]].astype(int).tolist(),
                first_before=v[222, 0, :, 0].tolist(), first_at=v[223, 0, :, 0].tolist(),
                first_teacher=v[223, 0, :, -1].tolist())


def anchor(records):
    def contrast(g, case):
        return records[f"{g}-{case}"]["contrast"]
    for near, far in ((33, 34), (2, 41)):
        interaction = ((contrast(near, "swap")-contrast(near, "identity")) -
                       (contrast(far, "swap")-contrast(far, "identity")))
        equal(interaction, .25)
    near = records["33-swap"]
    for label, last, target in (("33-swap", 190, [8, 8]), ("34-swap", 189, [-10, -14]),
                                ("33-identity", None, [-10, -14])):
        row = records[label]
        if last is not None:
            equal(np.array(row["first_at"])[:, 2], last)
        elif (np.array(row["first_at"])[:, 2] > 181).any():
            raise ValueError("the silent read fired")
        equal(np.array(row["first_before"])[:, 8], np.array(near["first_before"])[:, 8])
        for key in ("first_at", "first_teacher"):
            indices = [6, 7, 9, 10, 11]
            equal(np.array(row[key])[:, indices], np.array(near[key])[:, indices])
        equal(np.array(row["first_offsets"])[1, 0, :, 0], target)


def matched(dest, reverse):
    dest.mkdir()
    x = pair(reverse)
    records = {}
    for gap in GAPS:
        for case in CASES:
            stats, obs, vote, theory, z = trial(dest, x, gap, case)
            stats.update(endpoint(obs, vote, theory, z, reverse, gap, case))
            records[f"{gap}-{case}"] = stats
            del z
    anchor(records)
    write(dest/"summary.json", records)
    return records


def disagreement(x, y):
    d = x != y
    return dict(bits=int(d.sum()), bit_total=d.size, forecasts=int(d.any(2).sum()),
                forecast_total=d.shape[0]*d.shape[1], channels=int(d.any((0, 2)).sum()),
                channel_total=d.shape[1])


def random_trials(dest, seed):
    dest.mkdir()
    x, pi = random_stream(seed)
    records = {}
    for gap in GAPS:
        comparisons = {}
        for case in RANDOM:
            metrics, obs, _, theory, z = trial(dest, x, gap, case, pi)
            comparisons[case] = obs
            records[f"{gap}-{case}"] = metrics
            if case == "removed":
                equal(obs.sum(-1), theory["kt"])
            del z
        for control in ("identity", "removed"):
            differences = disagreement(comparisons["permuted"], comparisons[control])
            equal(differences["bits"] > 0, gap < 34)
            records[f"{gap}-permuted"]["versus_"+control] = differences
    for case in RANDOM:
        for g, h in ((2, 33), (34, 41)):
            equal(records[f"{g}-{case}"]["faults"], records[f"{h}-{case}"]["faults"])
    write(dest/"summary.json", records)
    return records


def run(dest):
    dest.mkdir()
    start, cpu = time.perf_counter(), time.process_time()
    src = sources()
    write(dest/"sources.json", src)
    write(dest/"reference.json", short_reference())
    print("reference passed", flush=True)
    r = matched(dest/"pair", False)
    mirror = matched(dest/"mirror", True)
    for key, stats in r.items():
        for field in ("first_before", "first_at", "first_teacher", "first_offsets",
                      "return_codes", "last_codes", "return_spikes", "last_spikes", "contrast"):
            equal(mirror[key][field], stats[field])
    print("orders passed", flush=True)
    for seed in SEEDS:
        random_trials(dest/str(seed), seed)
        print(seed, "passed", flush=True)
    if src != sources():
        raise ValueError("sources changed")
    hashes = {str(p.relative_to(dest)): digest(p.read_bytes()) for p in sorted(dest.glob("**/*"))
              if p.is_file()}
    write(dest/"done.json", dict(hashes=hashes, python=sys.version, system=platform.platform(),
          numpy=np.__version__, rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
          cpu=time.process_time()-cpu, wall=time.perf_counter()-start))


if __name__ == "__main__":
    run(Path(sys.argv[1]))
