"""Independent timing contrasts on P3b recordings. Never imported by the simulator."""
import argparse
from fractions import Fraction
from pathlib import Path

import numpy as np

from .age_study import (
    CASES, DELAYS, HORIZONS, INTERVALS, LENGTH, SEEDS, design, generate,
)
from .pool_audit import check, equal, groups, prior, rolling
from .pool_observers import baselines, best_fixed, past_estimators
from .pool_score import COMPETE, validate
from .pool_study import AT, WORLDS, sha
from .pool_record import STEP
from .study import write

START, END = 512, LENGTH-max(HORIZONS)
S = slice(START, END)
UNITS = 64
TOL = 1e-12


def attenuation(name, h):
    if name in ("shared", "independent"):
        return 71**h, 72**h
    if name == "stationary":
        return 1, 1
    check(name == "pulse", "unknown generator")
    return 71, 72


def signs(high, initial, name):
    value = high if name in ("shared", "independent") else np.broadcast_to(initial, high.shape)
    return 2*value.astype(np.int64)-1


def outcome(y, s, name, h):
    lo, hi = attenuation(name, h)
    t = lo/hi
    return y[START+h:END+h].astype(np.int64), .5+.4*t*s, (lo, hi)


def origin_masks(event):
    last = np.maximum.accumulate(np.where(event, np.arange(len(event))[:, None], -LENGTH), 0)
    early = np.arange(START, END)[:, None]-last[S] < 32
    return {"all": None, "early": early, "late": ~early}


def metrics(a, b, s, unit, y, mu, ratio):
    """Use only observed digital outputs. Positive contrasts favor a, the intact route."""
    n = a.size
    if not n:
        return None
    u = int(((b-a)*(b+a-unit)).sum())
    z = int(((b-a)*s).sum())
    low, high = ratio
    r = low/high
    exact = 5*high*u - 4*low*z*unit
    scale = n*unit*unit
    c = exact/(5*high*scale)
    first = int(((a-unit*y)**2).sum())
    second = int(((b-unit*y)**2).sum())
    g = (second-first)/scale
    p, q = a/unit, b/unit
    expected = float(((p-mu)**2+mu*(1-mu)).mean())
    other = float(((q-mu)**2+mu*(1-mu)).mean())
    check(abs(other-expected-c) < TOL, "conditional contrast")
    noise = 2*((q-p)*(mu-y)).mean()
    check(abs(g-c-noise) < TOL, "sample contrast")
    x, w = .5+r*(p-.5), .5+r*(q-.5)
    shrunk = float(((w-mu)**2-(x-mu)**2).mean())
    check(abs(shrunk-r*r*(u-.8*z*unit)/scale) < TOL, "contraction contrast")
    if unit == 1:
        check(u == 0, "nonzero binary intercept")
    # Python integer division rounds only the reported magnitude. The sign
    # is also checked independently of the floating-point loss reduction.
    check(np.sign(c) == ((exact > 0)-(exact < 0)), "rounded-away contrast")
    return dict(n=n, events=int(y.sum()), U=u/scale, Z=z/(n*unit), raw_u=u, raw_z=z,
                exact_G=(second-first, scale), exact_C=(exact, 5*high*scale),
                G=g, C=c, A=first/scale, B=second/scale, EA=expected, EB=other,
                contracted=shrunk, changed=int((b != a).sum()))


def contrast(first, second, s, unit, target, masks):
    a, b = first.astype(np.int64), second.astype(np.int64)
    y, mu, ratio = target
    result = {}
    for key, mask in masks.items():
        item = (a, b, s, y, mu)
        x, w, signs_, t, m = (item if mask is None else tuple(v[mask] for v in item))
        result[key] = metrics(x, w, signs_, unit, t, m, ratio)
    return result


def paid(y, memory, donors, interval, delay):
    """Separate the three contributions to signed advantages in count units."""
    y = y.astype(np.int64)
    f, s = memory.astype(np.int64).transpose(1, 0, 2)
    f, s = prior(f, interval), prior(s, interval)
    def total(field):
        return prior(rolling(field, 4)[:, donors].sum(2), delay)
    return total(s**2-f**2), total((f-s)**2), total(32*(f-s)*y)


def check_timing(data, x, donors, address):
    memory = data["intact_0"]["memory"]
    terms = {}
    for j, lag in enumerate(INTERVALS):
        terms[lag] = paid(x, memory, donors, lag, 0)
        a, v, m = terms[lag]
        slope = np.array([3, 1, -1, -3])
        current = 4*(a+m)[..., None]+v[..., None]*slope
        expected = (current > 0).sum(2)
        base = data["intact_0"]
        equal(expected, base["gates"][:, j], "comparator timing")
        if j in (0, 2):
            end = 0 if j == 0 else -1
            equal(current[:, end, end]/512, base["gate_current"][:, end], "sample current")
        f, s = memory.astype(np.int64).transpose(1, 0, 2)
        for delay in DELAYS:
            slots = prior(expected, delay)
            for route, shift in (("intact", 0), ("displaced", 2)):
                a1 = slots[:, address ^ shift]
                got = data[f"{route}_{delay}"]["forecast"][:, j]
                equal(a1*f+(4-a1)*s, got, "physical selector delay")
    ref_base, ref_v, ref_product = terms[20]
    for lag, delay in ((1, 19), (4, 16)):
        const, v, product = (prior(z, delay) for z in terms[lag])
        # All pre-birth F and S are zero. A matching date also matches all
        # four counts in the whole prefix, without exclusions.
        equal(const, ref_base, "matched candidate square currents")
        equal(v, ref_v, "matched candidate spread")
        delta = prior(f-s, 20)
        direct = rolling(32*delta*(x.astype(np.int64)-prior(x, delay)), 4)
        equal(direct[:, donors].sum(2), ref_product-product, "outcome coincidence difference")


def trials(root, seed, name):
    x, truth = generate(seed, name)
    data = {}
    for label in CASES:
        with np.load(root/f"{seed}-{label}"/(name+".npz"), allow_pickle=False) as row:
            equal(x, row["input"], "unpaired input")
            for k, v in truth.items():
                equal(v, row[k], "changed world")
            data[label] = {k: row[k] for k in row.files if k not in
                           (*truth, "input", "wave", "excerpt", "indices")}
    live = data["intact_0"]
    for label, row in data.items():
        if label in ("no_teacher", "frozen"):
            check(not any(row[k].any() for k in ("memory", "pre_read", "post_read",
                                                "forecast", "response")), "credit leak")
        else:
            for k in ("memory", "instructed", "pre_read", "post_read", "boundary"):
                equal(row[k], live[k], "candidate drift")
        if CASES[label][0] in ("intact", "displaced", "no_return"):
            for k in ("gates", "gate_current"):
                equal(row[k], live[k], "selector drift")
        equal(row["response"], row["forecast"] >= UNITS//2, "threshold")
    for k in ("forecast", "response"):
        equal(data["slow"][k], data["no_return"][k], "chronic change")
        for delay in DELAYS:
            equal(data["slow"][k][AT:AT+STEP], data[f"intact_{delay}"]["cut_"+k],
                  "different after acute cut")
    return x, truth, data


def acute(row, j):
    result = {}
    for key in ("forecast", "response"):
        mask = row[key][AT:AT+STEP, j] != row["cut_"+key][:, j]
        when = np.flatnonzero(mask.any(1))
        result[key] = dict(changed=int(mask.sum()), first=AT+int(when[0]) if when.size else None)
    return result


def rivals(x, data, donors, address, target, s):
    """Registered comparison at shared (1,0,1). Score all positions equally."""
    y, mu, _ = target
    live = data["intact_0"]
    neighborhood = donors[address]
    memory = live["memory"]
    naive, own, both = baselines(x, memory, neighborhood, "shared")
    causal, _, _ = past_estimators(x, memory, neighborhood, 1)
    a = live["gates"][:, 0, address]/4
    sharp = a*naive["exact_fast"]+(1-a)*naive["exact_slow"]
    forecasts = {**naive, **causal, "unrounded_read": sharp,
                 "bayes_own": own[:, 0], "bayes_joint": both[:, 0]}
    array = {k: v[S] for k, v in forecasts.items()}
    array.update({k: data[k]["forecast"][S, 0]/UNITS for k in
                  ("intact_0", "displaced_0", "fast", "half", "slow", "competition",
                   "no_teacher", "frozen", "no_return")})
    array["hindsight"] = best_fixed(*memory[S].transpose(1, 0, 2).astype(float)/16, y)[0]
    results = {}
    for k, p in array.items():
        check(np.isfinite(p).all() and p.min() >= -TOL and p.max() <= 1+TOL, "rival probability")
        results[k] = dict(G=float(((p-y)**2).mean()),
                          C=float(((p-mu)**2+mu*(1-mu)).mean()),
                          binary=int(((p >= .5) != y).sum()))
        if k in data:
            results[k]["contrast"] = metrics(
                live["forecast"][S, 0].astype(np.int64),
                data[k]["forecast"][S, 0].astype(np.int64), s, UNITS, *target)
    return results


def episode(x, truth, data, seed, name):
    groups_, dest = groups(np.repeat([0, 1], 8), seed)
    donors, address = np.array(groups_), np.array(dest)
    check_timing(data, x, donors, address)
    s = signs(truth["high"], truth["initial"], name)[S]
    check(s.size == 90112, "coverage")
    targets = {h: outcome(x, s, name, h) for h in HORIZONS}
    masks = origin_masks(truth["event"])
    result = dict(counts=truth["event"].sum(0).tolist(), early=int(masks["early"].sum()),
                  boundary=len(data["intact_0"]["boundary"]), pairs={})
    for j, lag in enumerate(INTERVALS):
        for d in DELAYS:
            a, b = data[f"intact_{d}"], data[f"displaced_{d}"]
            # Keep a separate cold-start record for each emitted signal.
            row = dict(cut=acute(a, j), evaluation={})
            for h, target in targets.items():
                cold = x[h:START+h]
                report = dict(
                    acquisition=[float(((q["forecast"][:START, j]/UNITS-cold)**2).mean())
                                 for q in (a, b)])
                for field, scale in (("forecast", UNITS), ("response", 1)):
                    report[field] = contrast(a[field][S, j], b[field][S, j], s, scale,
                                             target, masks)
                row["evaluation"][str(h)] = report
            result["pairs"][f"{lag}_{d}"] = row
    if name == "shared":
        result["rivals"] = rivals(x, data, donors, address, targets[1], s)
    return result


def item(results, lag, delay, h, *, name="shared", read="forecast", stratum="all"):
    return results[name]["pairs"][f"{lag}_{delay}"]["evaluation"][str(h)][read][stratum]


def exact(measure, scale):
    return Fraction(*measure["exact_"+scale])


def criteria(results):
    rep = {}
    for scale in ("C", "G"):
        def val(l, d, h, name="shared"):
            return exact(item(results, l, d, h, name=name), scale)
        def sign(read):
            return (exact(item(results, 1, 0, 1, read=read), scale) > 0 and
                    exact(item(results, 20, 0, 1, read=read), scale) < 0 and
                    exact(item(results, 1, 0, 20, read=read), scale) > 0 and
                    exact(item(results, 20, 0, 20, read=read), scale) < 0)
        short = item(results, 1, 0, 1, stratum="early")
        long = item(results, 20, 0, 1, stratum="early")
        delta = {name: val(1, 0, 1, name)-val(20, 0, 1, name) for name in WORLDS}
        specificity = {k: delta["shared"] > v for k, v in delta.items() if k != "shared"}
        specificity["early"] = bool(short and long and exact(short, scale) > exact(long, scale))
        rivals_ = results["shared"]["rivals"]
        wins = {k: rivals_[k][scale]-rivals_["intact_0"][scale] > TOL for k in COMPETE}
        for k in ("fast", "half", "slow", "competition"):
            wins[k] = exact(rivals_[k]["contrast"], scale) > 0
        rep[scale] = dict(
            reversal=val(1, 0, 1) > 0 > val(20, 0, 20),
            primary=sign("forecast"), binary=sign("response"),
            delayed=val(1, 0, 1) > val(1, 19, 1), equal_age=val(1, 19, 1) > val(20, 0, 1),
            specificity=all(specificity.values()), components=specificity,
            competitive=all(wins.values()), beats=wins)
    cut = results["shared"]["pairs"]["1_0"]["cut"]
    rep["acute"] = all(v["changed"] > 0 for v in cut.values())
    rep["joint"] = (rep["acute"] and all(rep[scale][k] for scale in ("C", "G")
                    for k in ("reversal", "primary", "delayed", "equal_age", "specificity")))
    return rep


def spread(series):
    if any(v is None for v in series):
        return dict(values=series, mean=None, low=None, high=None)
    return dict(values=series, mean=float(np.mean(series)), low=min(series), high=max(series))


def aggregate(records):
    ordered = [records[str(s)] for s in SEEDS]
    def combine(rows):
        return {k: combine([r[k] for r in rows]) if isinstance(v, dict)
                else all(r[k] for r in rows) for k, v in rows[0].items()}
    out = {}
    for w in WORLDS:
        for lag in INTERVALS:
            for d in DELAYS:
                for h in HORIZONS:
                    for read in ("forecast", "response"):
                        for part in ("all", "early", "late"):
                            key = f"{w}/{lag}/{d}/{h}/{read}/{part}"
                            series = [item(r["trials"], lag, d, h, name=w, read=read,
                                           stratum=part) for r in ordered]
                            out[key] = {k: spread([None if a is None else a[k] for a in series])
                                        for k in ("C", "G", "EA", "EB", "A", "B", "contracted")}
    changes = {}
    for pair in (((1, 0), (1, 19)), ((1, 19), (20, 0)), ((1, 0), (20, 0)),
                 ((1, 19), (4, 16)), ((4, 16), (20, 0))):
        first, second = ([item(r["trials"], *k, 1) for r in ordered] for k in pair)
        changes[str(pair)] = {k: spread([a[k]-b[k] for a, b in zip(first, second, strict=True)])
                              for k in ("C", "G", "EA", "EB", "A", "B")}
    return dict(order=SEEDS, passes=combine([r["criteria"] for r in ordered]),
                summary=out, shared_differences=changes)


def score(root, verify=False):
    files = validate(root, stamp_data=design())
    records = {}
    for seed in SEEDS:
        runs = {k: episode(*trials(root, seed, k), seed, k) for k in WORLDS}
        records[str(seed)] = dict(trials=runs, criteria=criteria(runs))
    report = dict(files=files, freeze=sha(root/"freeze.json"), records=records,
                  cohort=aggregate(records))
    write(root/("check.json" if verify else "report.json"), report)
    if verify:
        check(sha(root/"check.json") == sha(root/"report.json"), "score mismatch")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out", type=Path)
    ap.add_argument("--verify", action="store_true")
    args = ap.parse_args()
    score(args.out, args.verify)
