"""D1b isolated causal interventions. Never called from the acquisition path."""
import argparse
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

import numpy as np

from frontier_lab.event_prediction.study import save_graph, write
from neuron.streams.graph import Cell
from .design import CLASSES, circuit
from .run import intervals, sources, record
from .score import check, load, same_hidden
from .survival import (hashes, horizons, prefix, read_case, signed, transitions, votes)


@dataclass(frozen=True)
class Switch:
    original: int
    positive: tuple[int, int]
    sham: tuple[int, int]
    negative: tuple[int, int]
    gates: tuple[range, ...]


def instrument(c):
    """Before birth, replace just two clocked volleys on an experimental copy."""
    g = c.graph
    prior, top = c.areas[-2:]
    early, bus, w = prior.early, top.bus, top.write
    check(prior.revisit == w-3, "need simultaneous selection and re-elicitation")
    before = len(g.cells)
    s = g.population("instrument.selector", 1, Cell(.5))[0]
    ports = [(s, g.connect(c.clock, s, sign, delay=w-4)) for sign in (1., 1., -1.)]
    gates = tuple(g.population("instrument."+name, len(prior.cells), Cell(q)) for name, q in
                  zip(("old_on", "old_off", "new_on", "new_off"), (.5, .5, 1.5, .5)))
    for i, cell in enumerate(prior.cells):
        # Keep the first, predictive volley and last, post-induction volley.
        for rail in (bus.on, bus.off):
            edges = g.inputs[rail[i]]
            check(len(edges) == 4 and edges[2].delay-edges[1].delay == 4, "bus layout")
            del edges[1:3]
        p, m, v, z = (ids[i] for ids in gates)
        for bit, src in ((p, early.on[i]), (m, early.off[i])):
            g.connect(src, bit, 1., delay=w-3-early.time)
            g.connect(s, bit, -1.)
        for bit, sign in ((v, 1.), (z, -1.)):
            g.connect(cell, bit, sign)
            g.connect(s, bit, 1.)
        for on, off in ((p, m), (v, z)):
            g.connect(on, bus.on[i], 1.)
            g.connect(off, bus.off[i], 1.)
            g.connect(on, bus.off[i], 1., delay=4)
            g.connect(off, bus.on[i], 1., delay=4)
    g.validate()
    return Switch(before, *ports, gates)


def original(packed, n):
    """Remove appended intervention cells, including the last partial byte."""
    z = packed[:, :(n+7)//8].copy()
    if n % 8:
        z[:, -1] &= (1 << (n % 8))-1
    return z


def choose(x, v, d, axons, train):
    for i in range(3*train//4, train):
        if ((x[i, axons] != v[i, axons]) & (d[i, :, None] != 0)).any():
            return i
    return None


def desired(mode, k, n):
    """Schedule used only for auditing the observation on isolated copies."""
    if mode in ("old", "last"):
        return np.full(n, mode == "last", dtype=bool)
    first, event = mode.split(".")
    return np.where(np.arange(n) == k, event == "last",
                    (np.arange(n) < k) == (first == "last"))


def terminal_states(x, v, d, ax, mode, k, bound, anchors):
    """Independent observer. Returns exact projected states and predictions."""
    fresh = desired(mode, k, len(x))
    states = {i: np.empty(ax.shape, np.int16) for i in anchors}
    q, r = np.empty_like(d, np.int32), np.empty_like(d, np.int32)
    for j in range(0, len(ax), 8):
        s = slice(j, j+8)
        a, b = x[:, ax[s]], v[:, ax[s]]
        inc = np.where(fresh[:, None, None], b, a) * d[:, s, None]
        w = prefix(inc, bound)
        q[0, s] = 0
        q[1:, s] = np.einsum("tij,tij->ti", w[:-1].astype(np.int32), a[1:])
        r[:, s] = np.einsum("tij,tij->ti", w.astype(np.int32), b)
        for i in anchors:
            states[i][s] = w[i]
    return q, r, states


@dataclass
class History:
    panel: Path
    dest: Path
    f: object
    switch: Switch
    anchor: int
    k: int
    train: int
    raw: np.ndarray
    labels: np.ndarray | None
    data: dict
    x: np.ndarray
    v: np.ndarray
    d: np.ndarray
    ax: np.ndarray

    @property
    def paired(self):
        return self.labels is not None

    @property
    def n(self):
        return len(self.d)

    @property
    def eta(self):
        return self.f.cortex.areas[-1].gain

    def expose(self, i, j):
        if self.paired:
            token = np.full(j-i, -1, np.int64)
            if i < self.train:
                token[:self.train-i] = self.labels[i:min(j, self.train)]
            return self.f.exposures(self.raw[i:j], token, birth=(i == 0))
        return self.f.exposures(self.raw[i:j], birth=(i == 0))

    def audit(self, p, i, j, q, r, fresh):
        """Check every exposed period. Inspect the public consumer as well."""
        c, n = self.f.cortex, j-i
        top = c.areas[-1]
        e = record(c, self.f, p, self.anchor, self.paired)
        for key, a in e.items():
            if key not in ("q3", "r3", "report"):
                np.testing.assert_array_equal(a, np.packbits(self.data[key][i:j], axis=1,
                                                              bitorder="little"))
        firing = q[i:j]*self.eta >= 1/1024
        np.testing.assert_array_equal(e["q3"], np.packbits(firing, axis=1, bitorder="little"))
        np.testing.assert_array_equal(e["r3"], np.packbits(r[i:j]*self.eta >= 1/1024,
                                                          axis=1, bitorder="little"))
        bus = top.bus
        z = p.packed.reshape(n, c.period, -1)
        a, b = self.x[i:j] == 1, self.v[i:j] == 1
        chosen = np.where(fresh[i:j, None], b, a)
        for moment, target in ((top.query-1, a), (top.write-1, chosen),
                               (top.write+3, ~chosen), (top.revisit-1, b)):
            for ids, expected in ((bus.on, target), (bus.off, ~target)):
                ids = np.asarray(ids)
                rail = z[:, self.anchor+moment, :]
                np.testing.assert_array_equal((rail[:, ids//8] >> (ids % 8)) & 1, expected)
        sid = self.switch.positive[0]
        gate = (z[:, :, sid//8] >> (sid % 8)) & 1
        np.testing.assert_array_equal(gate[:, self.anchor+top.write-3], fresh[i:j])
        check(int(gate.sum()) == int(fresh[i:j].sum()), "stray selector")
        if self.paired:
            score = votes(firing, c.code)
            answer = len(c.report)-1-score[:, ::-1].argmax(1)
            np.testing.assert_array_equal(e["report"], np.packbits(
                np.eye(len(c.report), dtype=bool)[answer], axis=1, bitorder="little"))

    def capture(self, sim, i, u, w, mode):
        """Full contact measurements on a fork at a preselected endpoint."""
        top = self.f.cortex.areas[-1]
        taps = [(j, a) for j in top.cells for a in range(2*self.ax.shape[1])]
        trace = [(j, 0) for j in top.cells]
        fork = sim.branch()
        t = self.anchor+top.write+4
        first = fork.run(u[:t])
        snap = fork.run(u[t:t+1], trace=taps)
        last = fork.run(u[t+1:-1])
        final = fork.run(u[-1:], trace=taps)
        p = sim.run(u, trace=trace)
        np.testing.assert_array_equal(p.packed, np.concatenate((first.packed, snap.packed,
                                                               last.packed, final.packed)))
        check(np.isfinite(snap.trace).all() and np.isfinite(p.trace).all(), "nonfinite state")
        expected = .5+self.eta*w.ravel()
        observed = snap.trace[0, :, 8]
        np.testing.assert_array_equal(observed[::2], expected)
        np.testing.assert_array_equal(observed[1::2], 1.-expected)
        # Verify the terminal weights again after the final read.
        np.testing.assert_array_equal(final.trace[0, :, 8], observed)
        np.testing.assert_array_equal(p.trace[-1, :, 8], .5+self.eta*w[:, 0])
        np.savez_compressed(self.dest/f"{mode}_{i}.npz", stimulus=u, raster=p.packed,
                            principal=p.trace, weights=observed, taps=taps)
        return p

    def run(self, start, mode, spec):
        pure = "." not in mode
        sim = start.branch()
        begin = 0 if pure else self.k
        saved = None
        c = self.f.cortex
        anchors = set(spec["keep"]) | {self.k-1, self.k, self.k+1, self.train+3}
        anchors.update(t-1 for t in horizons(spec, self.paired))
        anchors.update(horizons(spec, self.paired))
        q, r, states = terminal_states(self.x, self.v, self.d, self.ax, mode, self.k,
                                      int(.5/self.eta), anchors)
        fresh = desired(mode, self.k, self.n)
        relay = self.switch
        dig, full, stimuli = sha256(), sha256(), sha256()
        cuts = []
        if mode.split(".")[0] == "old":
            cuts.append((0, relay.positive))
            if pure:
                sim = sim.cut_branch([relay.positive])
        if not pure:
            initial, side = mode.split(".")
            when = self.k + int(side == initial)
            target = relay.negative if initial == "old" else relay.positive
            cuts.append((when*c.period, target))

        for i, j in intervals(self.n, anchors):
            if i < begin:
                continue
            check(sim.tick == i*c.period, "intervention timing")
            u = self.expose(i, j)
            if pure and i == self.k:
                saved = sim.branch()
                untouched = saved.branch().run(u)
            if not pure and i == when:
                sim = sim.cut_branch([target])
            if i in anchors:
                p = self.capture(sim, i, u, states[i], mode)
                if pure and i in spec["keep"]:
                    path = self.panel/f"3-{mode}"
                    with np.load(path/"ports.npz") as fp:
                        tap = fp["monitored"].tolist().index([c.areas[-1].cells.start, 0])
                    with np.load(path/f"tick_{i}.npz") as ref:
                        np.testing.assert_array_equal(ref["trace"][:, tap], p.trace[:, 0])
                        tail = ref["weights"][-2*self.ax.size:]
                        np.testing.assert_array_equal(tail[::2], .5+self.eta*states[i].ravel())
                        np.testing.assert_array_equal(tail[1::2], .5-self.eta*states[i].ravel())
            else:
                p = sim.run(u)
            if pure and i == self.k:
                np.testing.assert_array_equal(untouched.packed, p.packed)
            full.update(p.packed)
            stimuli.update(u)
            dig.update(original(p.packed, relay.original))
            self.audit(p, i, j, q, r, fresh)
        check(sim.tick == self.n*c.period, "horizon")
        if pure:
            receipt = load(self.panel/f"3-{mode}"/"receipt.json")
            check(dig.hexdigest() == receipt["spikes_sha256"], "original graph spikes")
            check(stimuli.hexdigest() == receipt["input_sha256"], "original graph inputs")
        write(self.dest/f"{mode}.json", dict(begin=begin, axotomies=cuts,
              original_cells=dig.hexdigest(), expanded=full.hexdigest(), inputs=stimuli.hexdigest()))
        return saved, q, r, states


def contrast(hist, mode, a, b):
    k, t = hist.k, hist.train
    q0, r0, a0 = a
    q1, r1, a1 = b
    ax = hist.ax
    eta = hist.eta
    # One complete period of altered terminal induction. This intervention
    # typically affects many synapses at once.
    np.testing.assert_array_equal(q0[:k+1], q1[:k+1])
    np.testing.assert_array_equal(a0[k-1], a1[k-1])
    affected = (hist.v[k, ax] != hist.x[k, ax]) & (hist.d[k, :, None] != 0)
    impulse = hist.d[k, :, None] * hist.v[k, ax] * affected
    after = a1[k]-a0[k]
    np.testing.assert_array_equal(np.sign(after), impulse)
    check(np.max(np.abs(after)) <= 2, "excess increment")
    # The common suffix is old after 'last' prefix, revised after 'old'.
    reference = hist.x if mode == "last" else hist.v
    bound = int(.5/eta)
    lo, hi = np.minimum(a0[k], a1[k]), np.maximum(a0[k], a1[k])
    total = np.zeros(ax.shape, np.int32)
    minimum, maximum = total.copy(), total.copy()
    width = np.abs(after)
    checkpoints = {str(k): int(width.sum())}
    for i in range(k+1, hist.n):
        expected = (impulse*width*hist.x[i, ax]).sum(1)
        np.testing.assert_array_equal(q1[i]-q0[i], expected)
        # At depth three every receiving cell listens to the same 64 inputs.
        agree = int(((hist.v[k] != hist.x[k])*hist.v[k]*hist.x[i]).sum())
        error = np.abs(hist.d[k]*expected-2*agree)
        allowed = (2*affected-width).sum(1)
        check((error[hist.d[k] != 0] <= allowed[hist.d[k] != 0]).all(), "rank-one bound")
        total += hist.d[i, :, None] * reference[i, ax]
        np.minimum(minimum, total, out=minimum)
        np.maximum(maximum, total, out=maximum)
        width = np.maximum(0, np.minimum(hi, bound-maximum) - np.maximum(lo, -bound-minimum))
        if i in a0:
            np.testing.assert_array_equal(a1[i]-a0[i], impulse*width)
            checkpoints[str(i)] = int(width.sum())

    idx = np.arange(len(q0))
    use = (idx >= t+3) if hist.paired else (idx >= t) & (idx % 50 >= 3)
    c = hist.f.cortex
    correct = c.code[hist.labels[use]] if hist.paired else hist.data["seen"][use]
    f0, f1 = (q*eta >= 1/1024 for q in (q0, q1))
    j = np.flatnonzero(np.any(f0 != f1, axis=1))
    report = dict(source_flips=int((hist.v[k] != hist.x[k]).sum()),
                  active=int(np.count_nonzero(hist.d[k])), paid_pairs=int(affected.sum()),
                  at_limit=int((np.abs(a0[k-1][affected]) == bound).sum()),
                  first_later=int(j[0]) if len(j) else None, survival=checkpoints,
                  immediate_bits=int(((r0[k]*eta >= 1/1024) != (r1[k]*eta >= 1/1024)).sum()),
                  queries=transitions(correct, f0[use], f1[use]))
    prior = hist.anchor+c.areas[-1].write-1
    with (np.load(hist.dest/f"{mode}.old_{k}.npz") as earlier,
          np.load(hist.dest/f"{mode}.last_{k}.npz") as revised):
        read = [original(p["raster"], hist.switch.original) for p in (earlier, revised)]
        check(np.flatnonzero(np.any(read[0] != read[1], axis=1))[0] == prior, "wrong first change")
    files = []
    for label in ("old", "last"):
        files.append(load(hist.dest/f"{mode}.{label}.json")["inputs"])
    check(files[0] == files[1], "unequal deliveries")
    records = dict(q0=q0, q1=q1, r0=r0, r1=r1, use=use, truth=correct)
    if hist.paired:
        scores = [votes(f[use], c.code) for f in (f0, f1)]
        records.update(score0=scores[0], score1=scores[1])
        report["choices"] = transitions(hist.labels[use],
            *(len(c.code)-1-z[:, ::-1].argmax(1) for z in scores))
    else:
        # record() has required the physical mismatch cells to realize
        # exactly this XOR. Scores come only from early prediction spikes.
        records.update(xor0=f0[use] ^ correct, xor1=f1[use] ^ correct)
    np.savez_compressed(hist.dest/f"{mode}_paired.npz", **records)
    return report


def version():
    here = Path(__file__).resolve().parent
    files = {p.name: sha256(p.read_bytes()).hexdigest()
             for p in [here/"exchange.py", here/"EXCHANGE_DESIGN.md"]}
    return dict(acquisition=sources(), observer=hashes(), operation=files)


def material(panel, meta, paired):
    expected = {"rows", "subjects", "samples"} | ({"labels"} if paired else set())
    with np.load(panel/"rows.npz") as rows:
        check(set(rows.files) == expected, "unexpected material")
        for name in expected:
            part = rows[name]
            check(len(part) == meta["train"]+meta["development"], "split lengths")
            check(sha256(part).hexdigest() == meta[name+"_sha256"], "changed "+name)
        check(len(np.unique(rows["rows"])) == len(rows["rows"]), "duplicate row")
        return rows["samples"], rows["labels"] if paired else None


def timing(spec, alt, meta, paired):
    m = 1 if paired else 50
    t = meta["train"]*m
    n = t+meta["development"]*m
    event = paired and meta["name"] != "fashion"
    keep = sorted({0, 1, t//2, t-1, t, t+2, n-1})
    for info in (spec, alt):
        check(info["n"] == n and info["train"] == t and t >= 4 and t+3 < n, "case split")
        check(info["clock"] == (50 if event else 1) and info["period"] == (112 if event else 56),
              "exposure timing")
        check(info["keep"] == keep, "sample snapshots")
    check(spec["areas"][:-1] == alt["areas"][:-1], "different hidden layouts")
    check(not spec["areas"][-1]["fresh"] and
          {**spec["areas"][-1], "fresh": True} == alt["areas"][-1], "different terminal layouts")


def evidence(panel):
    return {str(p.relative_to(panel)): sha256(p.read_bytes()).hexdigest()
            for p in (panel/"run.json", panel/"material.json", panel/"rows.npz",
                      panel/"3-old/receipt.json", panel/"3-last/receipt.json")}


def experiment(panel, dest):
    dest.mkdir(parents=True)
    meta = load(panel/"material.json")
    methods = version()
    check(methods["acquisition"] == load(panel/"run.json")["sources"], "acquisition changed")
    task, name, seed = (meta[k] for k in ("task", "name", "seed"))
    paired = task == "associate"
    certificate = evidence(panel)
    raw, labels = material(panel, meta, paired)
    if not paired:
        raw = raw.reshape(-1, raw.shape[-1])
    n = CLASSES[name]
    spec, data, ax, code = read_case(panel, "3-old", n, labels)
    alt, other, rhs, token = read_case(panel, "3-last", n, labels)
    timing(spec, alt, meta, paired)
    same_hidden(data, other, 3)
    for key in ("stim", "seen"):
        np.testing.assert_array_equal(data[key], other[key])
    np.testing.assert_array_equal(ax, rhs)
    np.testing.assert_array_equal(code, token)
    check(not spec["areas"][-1]["fresh"] and alt["areas"][-1]["fresh"], "wrong pair")
    x, v = signed(data["q2"]), signed(data["r2"])
    d = data["pos3"].astype(np.int8) - data["neg3"]
    train = spec["train"]
    check(len(raw) == len(x) and len(ax[0]) == x.shape[1], "partial addressing")
    k = choose(x, v, d, ax, train)
    write(dest/"selection.json", dict(task=task, name=name, seed=seed, train=train, k=k,
                                     methods=methods, source=certificate))
    if k is None:
        write(dest/"result.json", dict(k=None, reason="no eligible period"))
        return
    f = circuit(task, name, seed, 3, "old")
    switch = instrument(f.cortex)
    graph = save_graph(dest/"graph.json.gz", f.cortex.graph)
    h = History(panel, dest, f, switch, spec["clock"], k, train, raw, labels, data, x, v, d, ax)
    sim = f.cortex.graph.compile()
    copies = {mode: h.run(sim, mode, spec)[0] for mode in ("old", "last")}
    result = {}
    for mode, pre in copies.items():
        cases = [h.run(pre, f"{mode}.{choice}", spec)[1:] for choice in ("old", "last")]
        result[mode] = contrast(h, mode, *cases)
    check(methods == version() and certificate == evidence(panel), "changed experiment")
    files = {p.name: sha256(p.read_bytes()).hexdigest() for p in dest.iterdir() if p.is_file()}
    write(dest/"result.json", dict(k=k, graph=graph, effects=result, files=files))


if __name__ == "__main__":
    cmd = argparse.ArgumentParser(description=__doc__)
    cmd.add_argument("panel", type=Path)
    cmd.add_argument("dest", type=Path)
    experiment(**vars(cmd.parse_args()))
