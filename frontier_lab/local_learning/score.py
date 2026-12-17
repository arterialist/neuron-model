"""Offline checks and numerical baselines. No neural state or tuning interface."""
import hashlib
import json

import numpy as np

from .design import CLASSES, CONDITIONS, WARMUP, class_coverage, ssc_members


def load(path):
    return json.loads(path.read_text())


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def stats(y, z):
    if y.shape != z.shape or not y.size:
        raise ValueError("need comparable nonempty binary data")
    hit = int((y & z).sum())
    miss = int((y & ~z).sum())
    right = int((~y & ~z).sum())
    false = int((~y & z).sum())
    check(hit+miss > 0 and right+false > 0, "missing outcome polarity")
    return dict(n=y.size, positive=hit+miss, hit=hit, miss=miss, reject=right, false=false,
                sensitivity=hit/(hit+miss), specificity=right/(right+false),
                accuracy=(hit+right)/y.size,
                balanced=.5*(hit/(hit+miss)+right/(right+false)))


def class_stats(y, z, who, n):
    check(len(y) == len(z) == len(who) and len(z), "bad token comparison")
    pred = z == y
    rows = np.bincount(y, minlength=n)
    hits = np.bincount(y[pred], minlength=n)
    subset = rows > 0
    return dict(n=len(y), correct=int(pred.sum()), accuracy=float(pred.mean()),
                balanced=float((hits[subset]/rows[subset]).mean()),
                counts=rows.tolist(), hits=hits.tolist(),
                by_subject={str(s): [int((pred & (who == s)).sum()), int((who == s).sum())]
                            for s in np.unique(who)})


def lag(x, n=1):
    return np.concatenate((np.zeros_like(x[:n]), x[:-n]))


def kt(history, *, balance=False):
    # Each target bit has eight Jeffreys-prior contexts.
    prev = np.zeros(history.shape[1], np.intp)
    hits = np.zeros((8, history.shape[1]), np.int64)
    totals = hits.copy()
    out = np.empty_like(history)
    indices = np.arange(history.shape[1])
    count = total = 0
    for i, y in enumerate(history):
        if balance:
            out[i] = ((2*hits[prev, indices]+1)*(total+1) >
                      (2*count+1)*(totals[prev, indices]+1))
        else:
            out[i] = 2*hits[prev, indices] > totals[prev, indices]
        count += int(y.sum())
        total += len(y)
        hits[prev, indices] += y
        totals[prev, indices] += 1
        prev = (2*prev+y) % 8
    return out


def classify(train, y, n):
    # An observation-only comparison using the mechanical sensory windows.
    sizes = np.bincount(y, minlength=n)
    sums = np.zeros((n, train.shape[1]), np.int64)
    np.add.at(sums, y, train[:len(y)])
    normal = np.maximum(1, (sums*sums).sum(1)).tolist()
    supported = np.flatnonzero(sizes).tolist()
    # Inputs are binary, so all dot products are nonnegative integers.
    # Exact cross-products resolve proportional prototypes without overflow.
    prediction = []
    for row in (train @ sums.T).tolist():
        best = supported[0]
        for j in supported[1:]:
            if row[j]**2 * normal[best] > row[best]**2 * normal[j]:
                best = j
        prediction.append(best)
    return {"centroid": np.array(prediction), "majority": np.full(len(train), sizes.argmax())}


def unpack(path, spec, nt):
    data = {}
    with np.load(path/"events.npz") as fp:
        for k in fp.files:
            if k == "spikes":
                data[k] = fp[k]
                continue
            if k == "stim":
                n = spec["covered_width"]
            elif k == "report":
                n = nt
            elif k == "seen":
                n = spec["areas"][-1]["n"]
            else:
                n = spec["areas"][int(k[-1])]["n"]
            data[k] = np.unpackbits(fp[k], axis=1, count=n, bitorder="little").view(bool)
    check(all(len(z) == spec["n"] for z in data.values()), "incomplete time series")
    return data


def teaching(events, ports, spec, paired, labels):
    variant = spec["variant"]
    depth, t, n = spec["depth"], spec["train"], spec["n"]
    seen = events["seen"]
    valid = np.ones((n, 1), dtype=bool)
    if paired:
        np.testing.assert_array_equal(seen[:t], ports["code"][labels[:t]])
        check(not seen[t:].any(), "token in development")
        valid[t:] = False
    else:
        prior = [lag(seen, i) for i in (1, 2, 3)]
        np.testing.assert_array_equal(events["stim"], np.column_stack(prior))
    y = seen.astype(np.int8)
    delta = (2*y-1 if variant == "raw" else y-lag(y)) * (valid & lag(valid))
    messages = [events[f"pos{i}"].astype(np.int8) - events[f"neg{i}"] for i in range(depth+1)]
    np.testing.assert_array_equal(messages[-1], delta)
    info = []
    for i in range(depth+1):
        q, r = events[f"q{i}"], events[f"r{i}"]
        actual = messages[i]
        item = dict(nonzero=int(np.count_nonzero(actual)), positive=int((actual > 0).sum()),
                    size=actual.size, fired=int(q.sum()), flips=int((q != r).sum()),
                    train_flips=int((q[:t] != r[:t]).sum()))
        if i < depth:
            z = messages[-1 if variant == "direct" else i+1]
            if variant == "shift":
                z = lag(z)
            if variant == "cut" or (variant == "early_cut" and i == 0):
                z = np.zeros_like(z)
            b = (z[:, ports[f"distal{i}"]] * ports[f"sign{i}"].astype(np.int8)).sum(2)
            own = np.roll(q, -1, 1) if variant == "scramble" else q
            if variant == "uncoupled":
                own = np.zeros_like(own)
            want = np.sign(b)*(np.abs(b)+own >= 2)
            np.testing.assert_array_equal(actual, want)
            item.update(available=int((np.abs(b) == 1).sum()),
                        enabled=int(((np.abs(b) == 1) & own).sum()))
        info.append(item)
    return info


def same_hidden(data, other, depth):
    for i in range(depth):
        for prefix in ("q", "r", "pos", "neg"):
            key = f"{prefix}{i}"
            np.testing.assert_array_equal(data[key], other[key])
    for key in ("pos", "neg"):
        np.testing.assert_array_equal(data[f"{key}{depth}"], other[f"{key}{depth}"])


def sensory(raw, paired):
    """Independent grouping of recorded channels. Never call into the graph."""
    n, frames, width = raw.shape
    if width == 784:
        check(paired and frames == 1, "wrong image contract")
        return raw[:, 0] >= 128
    check(frames == 50 and width in (140, 512), "wrong recording contract")
    x = raw > 0
    if paired:
        if width == 140:
            counts = x.reshape(n, 10, 5, 35, 4).sum((2, 4))
        else:
            counts = x.reshape(n, 10, 5, 2, 8, 2, 8, 2).sum((2, 5, 7))
        return counts.reshape(n, -1) >= 2
    if width == 140:
        return x.reshape(-1, 35, 4).any(axis=-1)
    return x.reshape(-1, 2, 4, 4, 4, 4).any((3, 5)).reshape(-1, 32)


def terminal_check(path, data, spec, addresses):
    """Independent integer audit, after simulation. Never drives a spike."""
    if spec["variant"] == "long":
        return  # The window intervention can destroy paired complementarity.
    level = spec["depth"]
    top = spec["areas"][-1]
    old = data[f"q{level-1}"] if level else data["stim"]
    new = data[f"r{level-1}"] if level else old
    scale = 1024
    step = round(top["eta"]*scale)
    check(step == top["eta"]*scale, "nonintegral terminal audit scale")
    act = np.zeros(addresses.shape, np.int32)
    delta = data[f"pos{level}"].astype(np.int32)-data[f"neg{level}"]
    early = np.empty_like(delta)
    late = np.empty_like(delta)
    for start in range(0, len(old), 128):
        xs = (2*old[start:start+128].astype(np.int8)-1)[:, addresses]
        vs = (2*new[start:start+128].astype(np.int8)-1)[:, addresses]
        for t, (x, v) in enumerate(zip(xs, vs, strict=True), start=start):
            early[t] = np.einsum("ij,ij->i", act, x)
            act += (step*delta[t, :, None])*(v if top["fresh"] else x)
            np.clip(act, -512, 512, out=act)
            late[t] = np.einsum("ij,ij->i", act, v)
            if t in spec["keep"]:
                with np.load(path/f"tick_{t}.npz") as picked:
                    w = picked["weights"][-2*act.size::2]
                np.testing.assert_array_equal((w-.5)*scale, act.ravel())
    np.testing.assert_array_equal(data[f"q{level}"], early >= 1)
    np.testing.assert_array_equal(data[f"r{level}"], late >= 1)


def evaluate(out):
    manifest = load(out/"material.json")
    paired = manifest["task"] == "associate"
    regimes = {}
    with np.load(out/"rows.npz") as meta:
        labels = meta["labels"] if paired else None
        subjects = meta["subjects"]
        raw, rows = meta["samples"], meta["rows"]
        check(len(raw) == len(rows) == len(np.unique(rows)) == len(subjects), "item IDs")
        check(hashlib.sha256(raw).hexdigest() == manifest["samples_sha256"], "raw row hash")
        check(hashlib.sha256(rows).hexdigest() == manifest["rows_sha256"], "row IDs")
        check(hashlib.sha256(subjects).hexdigest() == manifest["subjects_sha256"], "subject IDs")
        if paired:
            check(hashlib.sha256(labels).hexdigest() == manifest["labels_sha256"], "ID hash")
            coverage = class_coverage(labels, manifest["train"], CLASSES[manifest["name"]])
            check(coverage == manifest.get("class_counts", coverage), "class count drift")
        if manifest["name"] == "ssc":
            train, dev = ssc_members()
            split = manifest["train"]
            check(np.isin(rows[:split], train).all() and np.isin(rows[split:], dev).all(),
                  "SSC membership mismatch, original prefix experiment withdrawn")
        target = sensory(raw, paired)
        check(paired or "labels" not in meta, "labels present in forecast")
    classes = CLASSES[manifest["name"]]
    stimuli = set()
    budgets, baselines = [], {}
    ref = None
    for depth, cases in CONDITIONS.items():
        for variant in cases:
            role = f"{depth}-{variant}"
            path = out/role
            spec = load(path/"spec.json")
            check(spec["depth"] == depth and spec["variant"] == variant, "case mismatch")
            t, n = spec["train"], spec["n"]
            view = np.arange(n)
            check((t, n-t) == tuple(manifest[k]*(1 if paired else 50)
                                    for k in ("train", "development")), "split mismatch")
            use = (view >= t+WARMUP) if paired else ((view >= t) & (view % 50 >= WARMUP))
            mid = (view >= t) & (10 <= view % 50) & (view % 50 < 40)
            receipt = load(path/"receipt.json")
            ensure_files = {"spec.json", "events.npz", "ports.npz", "graph.json.gz"}
            ensure_files.update(f"tick_{i}.npz" for i in spec["keep"])
            check(set(receipt["files"]) == ensure_files, "missing records")
            for filename, expected in receipt["files"].items():
                check(hashlib.sha256((path/filename).read_bytes()).hexdigest() == expected, filename)
            stimuli.add(receipt["input_sha256"])
            data = unpack(path, spec, classes)
            with np.load(path/"ports.npz") as ports:
                audit = teaching(data, ports, spec, paired, labels)
                terminal_check(path, data, spec, ports[f"afferents{depth}"])
                code = ports["code"]
                check(receipt["ticks"] == n*spec["period"], "clock mismatch")
            if depth and variant == "fresh":
                budgets.append((spec["contacts"], spec["data_contacts"]))
            np.testing.assert_array_equal(target, data["stim" if paired else "seen"])
            if ref is None:
                ref = data
                if paired:
                    for key, yhat in classify(target, labels[:t], classes).items():
                        baselines[key] = class_stats(labels[use], yhat[use], subjects[use], classes)
                else:
                    for key, yhat in (("persist", lag(target)), ("kt", kt(target)),
                                      ("kt_balanced", kt(target, balance=True)),
                                      ("silence", np.zeros_like(target))):
                        baselines[key] = stats(data["seen"][use], yhat[use])
                        baselines[key]["middle"] = stats(data["seen"][mid], yhat[mid])
            np.testing.assert_array_equal(ref["stim"], data["stim"])
            np.testing.assert_array_equal(ref["seen"], data["seen"])
            if variant == "old":
                prior = data
            if variant == "last" or (variant == "fresh" and depth == 1):
                same_hidden(data, prior, depth)
            if variant == "cut":
                disconnected = data
            if variant == "frozen":
                for i in range(depth+1):
                    for s in ("q", "r"):
                        np.testing.assert_array_equal(disconnected[f"{s}{i}"], data[f"{s}{i}"])
            with np.load(path/f"tick_{n-1}.npz") as fp:
                w = fp["weights"]
                saturated = int(((w == 0) | (w == 1)).sum())
            z = data[f"q{depth}"]
            if variant == "static":
                check(not z.any(), "neutral static terminal emitted early predictions")
            if paired:
                votes = (2*z.astype(np.int16)-1) @ (2*code.astype(np.int16)-1).T
                guess = classes-1-votes[:, ::-1].argmax(1)
                np.testing.assert_array_equal(data["report"].argmax(1), guess)
                check((data["report"].sum(1) == 1).all(), "non-unique neural report")
                outcome = class_stats(labels[use], guess[use], subjects[use], classes)
                tied = (votes == votes.max(axis=1, keepdims=True)).sum(1) > 1
                outcome.update(ties=int(tied[use].sum()), prequential=float((labels[:t] == guess[:t]).mean()))
            else:
                outcome = stats(data["seen"][use], z[use])
                outcome["middle"] = stats(data["seen"][mid], z[mid])
                outcome["train"] = stats(data["seen"][:t], z[:t])
            outcome.update(saturated=saturated, exposure=audit, contacts=spec["contacts"],
                           data_contacts=spec["data_contacts"], neurons=spec["neurons"], **receipt)
            regimes[role] = outcome
    check(len(stimuli) == 1, "unequal inputs")
    counts = np.asarray(budgets)
    check((counts.max(axis=0) <= counts.min(axis=0)*1.05).all(), "unmatched budgets")
    return dict(baselines=baselines, conditions=regimes)
