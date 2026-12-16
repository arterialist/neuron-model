"""P2f. Prescribed spike trains with fixed interval multiset, one PAULA comparator."""
from collections import Counter, defaultdict
from fractions import Fraction
from functools import lru_cache
from itertools import combinations
from pathlib import Path
import platform
import resource
import sys
import time

import numpy as np

from neuron.streams.evidence import ETA, PERIOD
from neuron.streams.graph import Cell, Graph, TRACE
from .crosstalk import A, B, SCALE, anatomy, pair, stimulus
from .crosstalk_study import sources as previous_sources
from .study import HERE, ROOT, SEEDS, digest, save_graph, write
from .window_study import save


T, N = 48, 56
ANCHOR = ((32, 31, 30, 29, 9), (32, 12, 11, 10, 9))
CONTROLS = ("test", "frozen", "omit_target", "omit_teacher", "on", "weak", "disconnect")
AGE = {i: Fraction(7**(i-1), 8**i) for i in range(1, 41)}
equal = np.testing.assert_array_equal


def require(ok, tag):
    if not ok:
        raise ValueError(tag)


def sources():
    return {**previous_sources(), **{str(p.relative_to(ROOT)): digest(p.read_bytes()) for p in
            (HERE/"BURST_STUDY.md", ROOT/"formal/Paula/Burst.lean", ROOT/"formal/verify_streams.py")}}


def circuit(b, case):
    require(type(b) is int and 7 <= b <= 14 and case in CONTROLS, "invalid condition")
    graph = Graph()
    contacts = graph.sensors("stimulation", b)
    gate = graph.sensors("probe", 1)[0]
    comparator = graph.population("plastic", 1, Cell(.5, eta=0. if case == "frozen" else ETA))[0]
    reader = graph.population("read", 1, Cell(1.5))[0]
    for j, src in enumerate(contacts[:-2]):
        # Port 0 is the target. Port 1 is the donor. All other context inputs stay quiet.
        offset = 1 if j == 1 and case != "weak" else -1
        graph.connect(src, comparator, .5+offset/SCALE, mod=(1., 0.))
    graph.connect(contacts[-2], comparator, 1., mod=(0., 7/16))
    graph.connect(contacts[-1], comparator, 0., mod=(0., 9/16), fixed=-1.)
    graph.connect(comparator, reader, float(case != "disconnect"))
    graph.connect(gate, reader, 1.)
    return graph


def inputs(b, ages, case):
    require(all(type(h) is int and 2 <= h <= 40 for h in ages)
            and tuple(sorted(set(ages), reverse=True)) == ages and 2 <= len(ages) <= 11,
            "invalid history")
    x = np.zeros((N, b+1), np.float32)
    x[T-1-np.array(ages), 1] = 1
    x[T-1, 0] = int(case != "omit_target")
    if case != "omit_teacher":
        x[T-1, b-1-int(case == "on")] = 1
    x[T+2, 0] = 1
    x[T+3, b] = 1
    return x


def exact(b, ages):
    rate = sum((AGE[h] for h in ages), Fraction())
    window = b-(b-2)*rate
    age = ages[-1]
    require(window != age, "boundary tie")
    return rate, window, window >= age


def reverse(ages):
    return tuple(ages[0]+ages[-1]-h for h in reversed(ages))


def rectangle(b, ages):
    length = np.arange(1, 41, dtype=int)
    number = (np.asarray(ages)[:, None] <= length).sum(0)
    return (b-ages[-1])*length >= (b-2)*number


@lru_cache(maxsize=16)
def setup(b, case):
    g = circuit(b, case)
    ports = [(i, k) for i, row in enumerate(g.inputs) for k in range(max(1, len(row)))]
    return g, ports, g.compile()


def observe(b, ages, case="test"):
    g, ports, base = setup(b, case)
    x = inputs(b, ages, case)
    require(base.tick == 0, "non-pristine template")
    out = base.branch().run(x, trace=ports)
    require(base.tick == 0, "branch modified template")
    require(np.isfinite(out.trace).all(), "nonfinite")
    cmp = g.regions["plastic"][0]
    reader = g.regions["read"][0]
    idx = np.array([ports.index((cmp, k)) for k in range(b)])
    v = out.trace[:, idx]
    rate, win, recent = exact(b, ages)
    if case == "weak":
        rate, win, recent = Fraction(), Fraction(b), False
    if case in ("frozen", "omit_target", "omit_teacher"):
        step = 0
    elif case == "on":
        step = 7
    else:
        step = 9 if recent else -9
    # Post-tick weights include the instruction at T.
    target = np.full(N, -1)
    target[T:] += step
    equal((v[:, 0, 8]-.5)*SCALE, target)
    equal((v[:, 1, 8]-.5)*SCALE, -1 if case == "weak" else 1)
    equal((v[:, 2:b-2, 8]-.5)*SCALE, -1)
    equal(v[:, -2, 8], 1)
    off = np.zeros(N, int)
    if recent and case not in ("frozen", "omit_teacher", "on"):
        off[T:] = 25 if case == "omit_target" else 9
    equal(v[:, -1, 8]*SCALE, off)
    equal(v[1:, :, 9], x[:-1, :b])
    equal(v[0, :, 9], 0.)
    equal(out.spikes(g.receptors), x)
    expected = np.zeros(N, np.uint8)
    if case != "weak":
        expected[T-np.array(ages)] = 1
    expected[T] = int(case == "on")
    expected[T+3] = int(step > 0)
    equal(out.spikes([cmp])[:, 0], expected)
    equal(np.flatnonzero(out.spikes([reader])), [T+4] if step > 0 and case != "disconnect" else [])
    error = max(abs(float(rate)-v[T, 0, 3]), abs(float(win)-v[T, 0, 5]))
    require(error <= 1.e-12, "rate or window error")
    prior_age = T+1000000 if case == "weak" else ages[-1]
    require(abs(float(win)-prior_age) > error, "ambiguous boundary")
    equal(v[T, 0, 6], float(case != "omit_target"))
    equal(v[T, 0, 7], 0 if case == "omit_teacher" else 7/16 if case == "on" else 9/16)
    if case != "on":
        require(v[T, 0, -1] < .5, "unintended spike")
        equal(v[T, 0, 2], T-ages[-1] if case != "weak" else -1000000)
        equal(bool(T-v[T, 0, 2] <= v[T, 0, 5]), recent)
    return dict(b=b, condition=case, ages=ages, rate=float(rate), window=float(win),
                measured_rate=float(v[T, 0, 3]), measured_window=float(v[T, 0, 5]),
                prior_age=prior_age, last_at_instruction=int(v[T, 0, 2]), error=float(error),
                comparison=bool(recent), step=step, current=float(v[T, 0, -1]),
                positive=bool(v[T, 0, 8] > v[T-1, 0, 8]),
                observed=int((v[T, 0, 8]-.5)*SCALE)), x, out


def reference():
    from formal.verify_streams import reference as ref, sparse
    rows = []
    for b, h in ((10, (28, 25, 24, 9)), (10, (27, 13, 12, 11, 10, 9)),
                 (7, (8, 7, 6, 5, 4)), (14, (40, 33, 21, 14))):
        for case in CONTROLS:
            g = circuit(b, case)
            x = inputs(b, h, case)
            s = sparse(g, x)
            for native in (False, True):
                actual = ref(g, x, native)
                np.testing.assert_allclose(s, actual, rtol=0, atol=1e-12)
                equal(s[:, :, 1], actual[:, :, 1])
                rows.append(dict(b=b, h=h, case=case, native=native,
                                 max_abs=float(np.abs(s-actual).max())))
    return rows


def histories(seed):
    rng = np.random.default_rng(np.random.SeedSequence([seed, 206]))
    for i in range(512):
        b = int(rng.integers(7, 15))
        g = int(rng.integers(max(2, b-3), b+1))
        n = int(rng.integers(1, 11))
        extra = rng.choice(np.arange(g+1, 41), n, replace=False)
        h = tuple(sorted(map(int, extra), reverse=True))+(g,)
        yield b, h, "test"
        yield b, reverse(h), "test"


def anchors():
    for h in ANCHOR:
        for case in CONTROLS:
            yield 10, h, case
        for b in (9, 11):
            yield b, h, "test"


def exhaustive():
    for mid in combinations(range(10, 32), 3):
        yield 10, (32, *mid[::-1], 9), "test"


def permutation_counts(rows):
    classes = defaultdict(Counter)
    seen = {}
    for row in rows:
        a = row["ages"]
        key = (row["b"], a[-1], tuple(sorted(int(g) for g in -np.diff(a))))
        classes[key][row["positive"]] += 1
        seen[a] = row["positive"]
    return dict(classes=len(classes), mixed=sum(len(c) == 2 for c in classes.values()),
                affected=sum(sum(c.values()) for c in classes.values() if len(c) == 2),
                unavoidable=sum(min(c[True], c[False]) for c in classes.values()),
                opposite_pairs=sum(y != seen[reverse(h)] for h, y in seen.items())//2)


def random_scores(rows):
    y = np.array([r["positive"] for r in rows], bool).reshape(-1, 2)
    pair = y[:, 0] != y[:, 1]
    errs = np.stack([rectangle(r["b"], r["ages"]) != r["positive"] for r in rows])
    losses = errs.sum(0)
    missed = errs.reshape(-1, 2, 40).any(1)[pair].sum(0)
    return dict(true_reversals=int(pair.sum()), errors=losses.tolist(), misses=missed.tolist(),
                best_lengths=(np.flatnonzero(losses == losses.min())+1).tolist(),
                best_sign_errors=int(losses.min()), best_pair_errors=int(missed.min()),
                reject=bool(pair.any() and losses.min() > 0 and missed.min() > 0))


def record(dest, label, design):
    """Small independent snapshots, padded only on disk. No inter-trial state."""
    folder = dest/label
    folder.mkdir()
    records, blocks, specs = [], [], {}
    pack, trace, trial_in = [], [], []
    width = 14+1+14+2
    for b, h, case in design:
        row, x, activity = observe(b, h, case)
        g, ports, _ = setup(b, case)
        name = f"{b}-{case}"
        if name not in specs:
            specs[name] = dict(ports=ports, receptors=g.receptors, cells=activity.count,
                               wiring=save_graph(folder/(name+".json.gz"), g))
        row.update(graph=name, block=len(blocks), position=len(pack), input=digest(x),
                   spikes=digest(activity.packed), state=digest(activity.trace))
        records.append(row)
        pack.append(np.pad(activity.packed, ((0, 0), (0, 3-activity.packed.shape[1]))))
        trial_in.append(np.pad(x, ((0, 0), (0, 15-x.shape[1]))))
        trace.append(np.pad(activity.trace, ((0, 0), (0, width-len(ports)), (0, 0))))
        if len(pack) == 96:
            archive(folder, pack, trace, trial_in, blocks)
    if pack:
        archive(folder, pack, trace, trial_in, blocks)
    write(folder/"records.json", dict(specs=specs, trials=records, columns=TRACE, blocks=blocks))
    summary = dict(n=len(records), max_error=max(r["error"] for r in records),
                   min_margin=min(abs(r["prior_age"]-r["window"]) for r in records),
                   signs=dict(Counter(str(r["step"]) for r in records)))
    if label == "anchors":
        main = [r for r in records if r["condition"] == "test"]
        equal([r["step"] for r in main], [9, -9, 9, -9, -9, 9])
        equal([r["current"] for r in main], np.full(len(main), -.5-1/SCALE))
        summary["anchors"] = main
    elif label == "exhaustive":
        require(len(records) == 1540, "incomplete grid")
        summary.update(permutation_counts(records))
        require(summary["classes"] == 94, "incomplete permutations")
    else:
        require(len(records) == 1024, "incomplete random grid")
        summary.update(random_scores(records))
    return summary


def archive(folder, pack, trace, trial_in, blocks):
    name = f"block-{len(blocks)}"
    save(folder, name, dict(packed=np.stack(pack), stimulus=np.stack(trial_in),
                            traces=np.stack(trace).transpose(2, 3, 0, 1).copy()))
    blocks.append(name)
    for buf in (pack, trace, trial_in):
        buf.clear()


def interrupt(dest):
    """An already admitted dendritic potential must survive a later axonal cut."""
    a = anatomy(33, "swap")
    g = a.graph
    src, dst = a.cues[2*32+A], a.forecast.relay[2*32+B]
    match = [(dst, p) for p, e in enumerate(g.inputs[dst]) if e.src == src and e.delay == 9]
    require(len(match) == 1, "misaddressed collateral")
    watch = [k[2] for k in a.forecast.plastic]
    ports = [*match, *[(i, k) for k in (A, B, 33) for i in watch]]
    # Explicit afferent schedule. The intervention changes no input current.
    frames = stimulus(pair(size=6))
    x = np.zeros((224, frames.shape[1]), np.float32)
    x[::PERIOD] = frames
    engine = g.compile()
    truth = engine.branch().run(x, trace=ports)
    spikes = [truth.packed]
    states = [truth.trace]
    for cursor in (180, 181):
        prefix = engine.branch()
        early = prefix.run(x[:cursor], trace=ports)
        equal(early.trace, truth.trace[:cursor])
        equal(early.packed, truth.packed[:cursor])
        same = prefix.branch().run(x[cursor:], trace=ports)
        equal(same.trace, truth.trace[cursor:])
        equal(same.packed, truth.packed[cursor:])
        later = prefix.cut_branch(match).run(x[cursor:], trace=ports)
        spikes.append(np.vstack((early.packed, later.packed)))
        states.append(np.vstack((early.trace, later.trace)))
    spikes, states = np.stack(spikes), np.stack(states)
    equal(spikes[0], spikes[2])
    equal(states[0], states[2])
    equal(spikes[0, :189], spikes[1, :189])
    equal(states[0, :180], states[1, :180])
    equal(states[:, 179, 9:17, 8], .5+np.array([22, 18, 14, 10, 6, 2, -2, -6])[None]/SCALE +
          np.zeros((3, 8)))
    expected = np.array([1]*6+[0]*2)
    equal(states[:, 190, 1:9, 1], np.stack((expected, np.zeros(8), expected)))
    offset = (states[:, 223, 1:9, 8]-.5)*SCALE
    high = [8, 8, 8, 8, 8, 8, -18, -22]
    equal(offset, [high, [6, 2, -2, -6, -10, -14, -18, -22], high])
    save(dest, "collateral", dict(ports=ports, stimuli=x, packed=spikes, grades=states, columns=TRACE,
                                  cursor=[-1, 180, 181]))
    return dict(wiring=save_graph(dest/"collateral.json.gz", g), lesion=match,
                source=src, targets=watch, offset=offset.astype(int).tolist())


def run(dest):
    dest.mkdir()
    src = sources()
    write(dest/"sources.json", src)
    start, cpu = time.perf_counter(), time.process_time()
    write(dest/"parity.json", reference())
    result = {}
    for key, data in (("anchors", anchors()), ("exhaustive", exhaustive()),
                      *((str(s), histories(s)) for s in SEEDS)):
        result[key] = record(dest, key, data)
        print(key, result[key]["signs"], result[key].get("reject"), flush=True)
    result["collateral"] = interrupt(dest)
    require(sources() == src, "source drift")
    hashes = {str(p.relative_to(dest)): digest(p.read_bytes())
              for p in sorted(dest.rglob("*")) if p.is_file()}
    write(dest/"summary.json", dict(results=result, hashes=hashes,
          elapsed=time.perf_counter()-start, cpu=time.process_time()-cpu, system=platform.platform(),
          rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss, python=sys.version, numpy=np.__version__))


if __name__ == "__main__":
    run(Path(sys.argv[1]))
