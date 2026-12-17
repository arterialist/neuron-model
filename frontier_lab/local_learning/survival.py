"""D1a. Integer observer of matched sensory histories. No path to an agent."""
import argparse
from hashlib import sha256
from pathlib import Path

import numpy as np

from frontier_lab.event_prediction.study import write
from .design import CLASSES
from .score import check, load, same_hidden, unpack, terminal_check, teaching


def prefix(increments, bound):
    """States after each local payment, starting neutral."""
    check(0 < len(increments) <= 10000 and 1 <= bound <= 1024, "integer audit domain")
    check(increments.dtype == np.int8 and increments.min() >= -1 and increments.max() <= 1,
          "unit payments")
    paid = np.empty(increments.shape, np.int16)
    a = np.zeros(increments.shape[1:], np.int16)
    for i, x in enumerate(increments):
        a += x
        a.clip(-bound, bound, out=a)
        paid[i] = a
    return paid


def exchange(paid, alternative, bound):
    """Switch in chronological or reverse order. Return unsigned widths.

    paid is the state of the common prefix followed by its own update.
    alternative is the other increment and supplies the common suffix.
    """
    alt = np.empty_like(paid)
    alt[0] = alternative[0]
    np.add(paid[:-1], alternative[1:], out=alt[1:])
    alt.clip(-bound, bound, out=alt)
    a, b = np.minimum(paid, alt), np.maximum(paid, alt)
    initial = int((b-a).sum())
    # Include the endpoint and empty continuation. The translated suffix
    # after event t has extremes min/max(S[t:]) - S[t].
    s = alternative.cumsum(axis=0, dtype=np.int16)
    lower = np.minimum.accumulate(s[::-1], axis=0)[::-1]
    upper = np.maximum.accumulate(s[::-1], axis=0)[::-1]
    span = np.maximum(0, upper[0]) - np.minimum(0, lower[0])
    erased = int((span >= 2*bound).sum())
    np.maximum(a, s-lower-bound, out=a)
    np.minimum(b, s-upper+bound, out=b)
    return np.maximum(0, b-a), initial, erased


def both(old, new, bound):
    """Work in steps, on any number of contact columns."""
    check(old.shape == new.shape, "unaligned increments")
    a, b = prefix(old, bound), prefix(new, bound)
    sign = np.sign(new-old)
    results = {}
    for key, (paid, alternative) in {
        "earliest_first": (b, old), "latest_first": (a, new),
    }.items():
        w, w0, erased = exchange(paid, alternative, bound)
        np.testing.assert_array_equal((w*sign).sum(0), b[-1]-a[-1])
        check((w <= 2).all() and not w[sign == 0].any() and int(w.sum()) <= w0,
              "exchange gained width")
        results[key] = (w, w0, erased)
    return a[-1], b[-1], results


def rates(row):
    for attr, top, base in (
        ("changes_per_payment", "changed", "paid"),
        ("retained", "survived", "initial"),
        ("uncancelled", "net", "survived"),
        ("lost_initial_dependence", "erased", "contacts"),
    ):
        row[attr] = row[top]/row[base] if row[base] else None
    if "same_sum" in row:
        n, mass = row["n"], row["same_mass"]
        row.update(same=row["same_sum"]/mass if mass else None,
                   random=row["random_sum"]/(n*mass) if mass else None,
                   excess=(n*row["same_sum"]-row["random_sum"])/(n*mass) if mass else None)
    return row


def signed(x):
    return 2*x.astype(np.int8)-1


def score_future(early, outcome, axons, delta, eta):
    """Observed and centered signed changes in physical drive units."""
    u, z = (v.astype(np.int32) for v in (early, outcome))
    check(len(u) == len(z) and 0 < len(u) <= 4096, "query alignment")
    j = np.arange(len(axons))[:, None]
    n = len(z)
    cross = (z.T @ u)[j, axons]
    raw = int((delta * cross).sum())
    perm = int((delta * z.sum(0)[:, None] * u.sum(0)[axons]).sum())
    return dict(samples=n, cells=len(axons), signed_sum=raw, shuffled_sum=perm,
                current=eta*raw/(n*len(axons)),
                centered=eta*(n*raw-perm)/(n*n*len(axons)))


def same_tokens(w, late, sources, trained, held, test, nc):
    """Reduce the surviving inputs by label without constructing trial pairs."""
    counts = np.bincount(held, minlength=nc)
    pooled = test.sum(0)
    mass, actual, random = 0, 0, 0
    for k, n in enumerate(counts.tolist()):
        idx = trained == k
        if n == 0 or not idx.any():
            continue
        a = w[idx]
        mass += n*int(a.sum())
        # On these pairs Z * D = 1 for every induction with W > 0.
        strength = (a*late[idx, :][:, sources]).sum(0)
        actual += int((strength * test[held == k].sum(0)[sources]).sum())
        random += n*int((strength * pooled[sources]).sum())
    return dict(same_mass=mass, same_sum=actual, random_sum=random)


def partition(x, v, d, axons, bound, *, training=None, held=None, test=None, nclasses=None):
    """Decompose the whole change in blocks of eight postsynaptic neurons."""
    a = np.empty(axons.shape, np.int16)
    b = np.empty_like(a)
    parts = {}
    for start in range(0, len(a), 8):
        s = slice(start, start+8)
        src = axons[s]
        p = x[:, src] * d[:, s, None]
        q = v[:, src] * d[:, s, None]
        a[s], b[s], values = both(p, q, bound)
        for order, (w, w0, erased) in values.items():
            stats = dict(paid=int(np.count_nonzero(p)), changed=int(np.count_nonzero(p != q)),
                         contacts=src.size, initial=w0, survived=int(w.sum()), erased=erased,
                         net=int(np.abs(b[s]-a[s]).sum()))
            if training is not None:
                stats.update(same_tokens(w, v, src, training, held, test, nclasses))
            row = parts.setdefault(order, {})
            for k, n in stats.items():
                row[k] = row.get(k, 0)+n
    for row in parts.values():
        if held is not None:
            row["n"] = len(held)
        rates(row)
    return a, b, parts


def horizons(spec, paired):
    t = spec["train"]
    return [t] if paired else [t+3+50*i for i in (0, 16, 32, 48)]


def forecast_snapshots(panel, role, scenario, dest):
    """Unchanged neural replay, with a branch for extra endpoint measurements."""
    from .design import circuit
    from .replay import audit_wires
    from .run import sources

    check(sources() == load(panel/"run.json")["sources"], "changed source")
    path = panel/role
    receipt = load(path/"receipt.json")
    d, case = role.split("-")
    f = circuit("forecast", scenario["name"], scenario["seed"], int(d), case)
    c = f.cortex
    spec = audit_wires(c, path)
    limit = horizons(spec, False)
    with np.load(panel/"rows.npz") as rows:
        x = rows["samples"]
        check(sha256(x).hexdigest() == scenario["samples_sha256"], "wrong sequence")
        x = x.reshape(-1, x.shape[-1])
    sim = c.graph.compile()
    top = c.areas[-1]
    taps = [(j, p) for j in top.cells for p in range(2*top.afferents.shape[1])]
    digest, raw, output = sha256(), sha256(), {}
    n = 0
    for e in limit+[len(x)]:
        while n < e:
            u = f.exposures(x[n:min(n+47, e)], birth=(n == 0))
            n = min(n+47, e)
            if n in limit:
                fork = sim.branch()
                cropped = fork.run(u[:-1])
                end = fork.run(u[-1:], trace=taps)
                r = sim.run(u)
                np.testing.assert_array_equal(cropped.packed, r.packed[:-1])
                np.testing.assert_array_equal(end.packed, r.packed[-1:])
                output[f"w{e}"] = end.trace[0, :, 8]
            else:
                r = sim.run(u)
            digest.update(r.packed)
            raw.update(u)
    check(digest.hexdigest() == receipt["spikes_sha256"], "spike mismatch")
    check(raw.hexdigest() == receipt["input_sha256"], "input mismatch")
    np.savez_compressed(dest/f"{role}.npz", **output)


def read_case(panel, role, count, labels):
    path = panel/role
    receipt = load(path/"receipt.json")
    for file, value in receipt["files"].items():
        check(sha256((path/file).read_bytes()).hexdigest() == value, file)
    spec = load(path/"spec.json")
    check(role == f"{spec['depth']}-{spec['variant']}", "wrong anatomy")
    data = unpack(path, spec, count)
    with np.load(path/"ports.npz") as p:
        teaching(data, p, spec, labels is not None, labels)
        axons = p[f"afferents{spec['depth']}"]
        terminal_check(path, data, spec, axons)
        code = p["code"]
    return spec, data, axons, code


def endpoint(path, dest, paired, e, a, eta):
    if paired:
        with np.load(path/f"tick_{e-1}.npz") as fp:
            measured = fp["weights"][-2*a.size:]
    else:
        with np.load(dest/f"{path.name}.npz") as fp:
            measured = fp[f"w{e}"]
    np.testing.assert_array_equal(measured[::2], .5+eta*a.ravel())
    np.testing.assert_array_equal(measured[1::2], .5-eta*a.ravel())


def transitions(y, a, b):
    check(y.shape == a.shape == b.shape, "incompatible decisions")
    changes = (a != b)
    return dict(n=y.size, changed=int(changes.sum()), fixes=int((changes & (b == y)).sum()),
                harms=int((changes & (a == y)).sum()),
                both_wrong=int((changes & (a != y) & (b != y)).sum()))


def votes(read, code):
    return signed(read).astype(np.int16) @ signed(code).T


def verify_reads(w, x, axons, z, report, code, eta):
    current = np.einsum("ij,tij->ti", w.astype(np.int32), x[:, axons])
    fired = current*eta >= 1/1024
    np.testing.assert_array_equal(fired, z)
    if report is not None:
        score = votes(fired, code)
        winner = len(code)-1-score[:, ::-1].argmax(1)
        np.testing.assert_array_equal(winner, report.argmax(1))
        check((report.sum(1) == 1).all(), "simultaneous choices")
    return current


def depth_effect(panel, dest, scenario, labels, depth):
    earlier = f"{depth}-old"
    revised = f"{depth}-" + ("fresh" if depth == 1 else "last")
    count = CLASSES[scenario["name"]]
    paired = scenario["task"] == "associate"
    spec, old, axons, code = read_case(panel, earlier, count, labels)
    other, new, addr, tokens = read_case(panel, revised, count, labels)
    same_hidden(old, new, depth)
    for key in ("stim", "seen"):
        np.testing.assert_array_equal(old[key], new[key])
    np.testing.assert_array_equal(axons, addr)
    np.testing.assert_array_equal(code, tokens)
    top = spec["areas"][-1]
    check(not top["fresh"] and other["areas"][-1] == {**top, "fresh": True}, "pairing")
    for key in ("clock", "period", "n", "train", "keep"):
        check(spec[key] == other[key], key)
    eta = top["eta"]
    bound = int(.5/eta)
    check(eta*bound == .5, "bound off grid")
    x, v = (signed(old[f"{prefix}{depth-1}"]) for prefix in ("q", "r"))
    d = old[f"pos{depth}"].astype(np.int8) - old[f"neg{depth}"]
    z0, z1 = [r[f"q{depth}"] for r in (old, new)]
    t = spec["train"]
    idx = np.arange(len(d))
    if paired:
        check(not d[t:].any(), "unplanned update")
        selection = idx >= t+3
        truth = code[labels[selection]]
        args = dict(training=labels[:t], held=labels[selection], test=x[selection], nclasses=count)
    else:
        for key in (earlier, revised):
            forecast_snapshots(panel, key, scenario, dest)
        selection = (idx >= t) & (idx % 50 >= 3)
        truth = old["seen"][selection]
        args = {}
    result = dict(bits=transitions(truth, z0[selection], z1[selection]), checkpoints=[])
    if paired:
        result["choices"] = transitions(labels[selection],
                                        *(r["report"][selection].argmax(1) for r in (old, new)))
    for e in horizons(spec, paired):
        a, b, parts = partition(x[:e], v[:e], d[:e], axons, bound, **args)
        take = selection if paired else idx == e
        z = signed(truth if paired else old["seen"][take])
        currents = []
        for role, data, w in [(earlier, old, a), (revised, new, b)]:
            endpoint(panel/role, dest, paired, e, w, eta)
            report = data["report"][take] if paired else None
            currents.append(verify_reads(w, x[take], axons, data[f"q{depth}"][take],
                                         report, code, eta))
        measure = score_future(x[take], z, axons, b-a, eta)
        diff = currents[1]-currents[0]
        check(int((diff*z).sum()) == measure["signed_sum"], "current mismatch")
        record = dict(prefix=e, orders=parts, changes=measure, altered=int(np.count_nonzero(diff)),
                      responses=transitions(z == 1, z0[take], z1[take]))
        if paired:
            result["transfer"] = measure
        result["checkpoints"].append(record)
    return result


def hashes():
    here = Path(__file__).resolve().parent
    files = [here/"TRANSFER_DESIGN.md", here/"survival.py",
             here.parents[1]/"formal/Paula/Survival.lean"]
    return {p.name: sha256(p.read_bytes()).hexdigest() for p in files}


def analyze(panel, dest):
    dest.mkdir(parents=True)
    signature = hashes()
    manifest = load(panel/"material.json")
    check((panel/"results.json").is_file(), "incomplete panel")
    paired = manifest["task"] == "associate"
    with np.load(panel/"rows.npz") as fp:
        labels = fp["labels"] if paired else None
        if paired:
            check(sha256(labels).hexdigest() == manifest["labels_sha256"], "wrong tokens")
        else:
            check("labels" not in fp, "extra input")
    source = sha256((panel/"results.json").read_bytes()).hexdigest()
    check(paired or manifest["development"] == 64, "unexpected development horizon")
    results = {str(d): depth_effect(panel, dest, manifest, labels, d) for d in (1, 2, 3)}
    check(signature == hashes(), "analysis changed")
    stored = {p.name: sha256(p.read_bytes()).hexdigest() for p in dest.glob("*.npz")}
    write(dest/"analysis.json", dict(source=source, methods=signature, measurements=stored,
                                     effects=results))


if __name__ == "__main__":
    cmd = argparse.ArgumentParser(description=__doc__)
    cmd.add_argument("panel", type=Path)
    cmd.add_argument("dest", type=Path)
    analyze(**vars(cmd.parse_args()))
