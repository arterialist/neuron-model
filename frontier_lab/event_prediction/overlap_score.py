"""Score the complete P5a register with exact finite probabilities.

Output tables contain fractions as reduced strings where arithmetic is exact.
The final score function receives observed decisions rather than a fitted
readout. No part of this module supplies inputs to the brain.
"""
import argparse
from collections import Counter
from fractions import Fraction as F
from itertools import product
from math import comb, prod
from pathlib import Path

import numpy as np

from .overlap_certificate import addresses, overlap_matrix, require
from .overlap_probes import (BACKGROUNDS, CASES, CYCLES, CYCLE_CONTROLS, DOSES, HORIZONS,
                             LEVELS, LIVES, MASKS, SEEDS)
from .overlap_record import canonical
from .overlap_study import load, sha

HALF = F(1, 2)


def quantize(p, b):
    y = F(p)*b+HALF
    return int(y.numerator//y.denominator)


def cycle_bounds(counts, b):
    """Only the integer differences of actual report counts are used here."""
    n = len(counts)
    low = [[max(0, int(x)-1) for x in row] for row in counts]
    high = [[min(b, int(x)+1) for x in row] for row in counts]
    require(all(low[i][j] <= high[i][j] for i, j in product(range(n), repeat=2)),
            "empty contrast interval")

    def direction(d):
        edges = [(i, (i+d) % n) for i in range(n)]
        return (prod(low[i][j]*(b-high[j][i]) for i, j in edges),
                prod(high[i][j]*(b-low[j][i]) for i, j in edges))

    f, g = direction(1), direction(-1)
    return dict(forward=f, reverse=g, denominator=b**(2*n),
                disjoint=max(f[0], g[0]) > min(f[1], g[1]),
                positive=f[0] > 0 and g[0] > 0,
                diagonal_zeros=sum(low[i][i] == 0 for i in range(n)))


def odd(d):
    return d/(1-d)


def along(mat, step):
    return prod(mat[i][(i+step) % len(mat)] for i in range(len(mat)))


def transfer(data):
    table, covariance = [], []
    for code, h, b, case, bg, m in product(CYCLES, HORIZONS, LEVELS, CYCLE_CONTROLS,
                                           range(len(BACKGROUNDS)), DOSES):
        order = CYCLES[code]
        n = len(order)
        reroute = case == "reroute"
        a = overlap_matrix(code, reroute)
        r = int(addresses(code)[0].sum())
        count = [[0]*n for _ in order]
        ideal = [[F(0)]*n for _ in order]
        for j, target in enumerate(order):
            exposure = r+sum(int(a[k, target]) for k, _ in BACKGROUNDS[bg])
            positive = F(r, 2)+sum(int(a[k, target])*v for k, v in BACKGROUNDS[bg])
            for i, src in enumerate(order):
                effective = m*int(a[src, target])
                key = ("dose", code, h, b, case, bg, m, src)
                for y in (0, 1):
                    prob = (positive+y*effective)/(exposure+effective)
                    observation = data[(*key, y)]
                    observed = observation["measured"][j]
                    require(observed == quantize(prob, b), "dose oracle")
                    if not reroute:
                        normal = data[(*key[:4], "intact", *key[5:], y)]
                        require(all(observation[z] == normal[z] for z in ("measured", "decisions")),
                                "rename/extra early read changed decision")
                    sign = 2*y-1
                    count[i][j] += sign*observed
                    ideal[i][j] += sign*prob
                require(odd(ideal[i][j]) == F(effective, exposure), "dose linearity")
                require(abs(ideal[i][j]*b-count[i][j]) <= 1, "difference bound")
        odds = [[odd(d) for d in row] for row in ideal]
        bands = cycle_bounds(count, b)
        assertive = b == 64 and bg == 0 and m == 1
        asym = sum((ideal[i][j] > 0) != (ideal[j][i] > 0)
                   for i in range(n) for j in range(i))
        if not reroute:
            require(not asym and along(odds, 1) == along(odds, -1) > 0, "reciprocal product")
            require(not bands["disjoint"], "false rejection")
            if assertive:
                require(bands["positive"], "uninformative cycle")
            if bg and b == 64 and m == 2:
                for matrix in (ideal, count):
                    require(any(matrix[i][i-1] != matrix[i-1][i] for i in range(n)),
                            "direction not resolved")
                if code == "four":
                    require(along(count, 1) != along(count, -1), "raw count triangle tie")
            if bg and code == "four":
                require(along(ideal, 1) != along(ideal, -1), "raw triangle tie")
            k = [[odds[i][j]/odds[j][j] for j in range(n)] for i in range(n)]
            for i, j in product(range(n), repeat=2):
                require(k[i][j] == k[j][i] == F(int(a[order[i], order[j]]), r), "self probe")
                require(odds[i][j]*odds[j][i] == k[i][j]**2*odds[i][i]*odds[j][j],
                        "scale invariance")
                require(all(k[i][j]+k[j][z] <= 1+k[i][z] for z in range(n)), "triangle")
            require(np.linalg.eigvalsh(np.array(k, dtype=float)).min() >= -1e-12, "Gram PSD")
        elif assertive and code == "four":
            require(bands["disjoint"], "directed alternative not detected")
        if case == "intact" and code == "A" and bg == 0 and m == 1:
            for i in range(n):
                def bracket(x):
                    return x[i]+x[(i+2) % n]-x[i-1]-x[(i+1) % n]

                require(bracket(ideal[i]) == F(-1, 6), "covariance bracket")
                upper = F(bracket(count[i])+4, b)
                if b == 64:
                    require(upper < 0, "coherence not rejected")
                covariance.append(dict(h=h, b=b, src=order[i], values=count[i],
                                       ideal="-1/6", observed=str(F(bracket(count[i]), b)),
                                       upper=str(upper), lower=str(upper-F(8, b))))
        table.append(dict(code=code, h=h, b=b, case=case, background=bg, m=m,
                          unidirectional_pairs=int(asym), differences=count,
                          structural_zeros=sum(d == 0 for row in ideal for d in row),
                          measured_zeros=sum(d == 0 for row in count for d in row),
                          intervals_touching_zero=sum(d <= 1 for row in count for d in row),
                          ideal=[[str(d) for d in row] for row in ideal],
                          raw=[str(along(ideal, s)) for s in (1, -1)],
                          raw_counts=[along(count, s) for s in (1, -1)],
                          odds=[str(along(odds, s)) for s in (1, -1)], **bands))
    return table, covariance


def tower_gap(pi, pj, plus, minus):
    return pi*plus+(1-pi)*minus-pj


def tower_bounds(counts, b):
    edges = [[max(F(0), F(2*z-1, 2*b)), min(F(1), F(2*z+1, 2*b))] for z in counts]
    values = [tower_gap(*q) for q in product(*edges)]
    return min(values), max(values)


def coherence(data):
    table = []
    for h, b, first, rev in product(HORIZONS, LEVELS, (0, 1), (0, 1)):
        key = ("tower", h, b, first, rev)
        base = data[key]["measured"]
        for j, i in enumerate((2, 4, 6), start=1):
            obs = [base[j], base[0], *(data[(*key, i, y)]["measured"][0] for y in (1, 0))]
            sign = (2*first-1)*({2: 1, 4: -1, 6: 0}[i])
            ideal = [HALF+F(sign, 4), HALF, HALF+F(abs(sign), 10), HALF-F(abs(sign), 10)]
            require([quantize(x, b) for x in ideal] == obs, "tower predictions")
            exact = tower_gap(*ideal)
            gap = tower_gap(*(F(x, b) for x in obs))
            lower, upper = tower_bounds(obs, b)
            require(exact == F(sign, 20) and lower <= exact <= upper, "tower drift")
            if i == 6:
                require(gap == 0, "orthogonal negative control")
            elif b == 64:
                require((lower > 0 if sign > 0 else upper < 0), "tower not resolved")
            table.append(dict(h=h, b=b, positive2=first, reverse=rev, source=i, counts=obs,
                              exact=str(exact), gap=str(gap), bounds=[str(lower), str(upper)]))
    # Structural negative checks. Under the independent prior only the
    # repeated trial shares a latent rate, under the common prior all do.
    rival = {}
    for common in (True, False):
        def conditional(pairs, target):
            ys = [y for src, y in pairs if common or src == target]
            return (HALF+sum(ys))/(len(ys)+1)

        delta = [conditional([(0, 1)], j)-conditional([(0, 0)], j) for j in CYCLES["A"]]
        bracket = delta[0]-delta[1]+delta[2]-delta[3]
        require(bracket >= 0, "coherent comparator rejected")
        for first, i in product((0, 1), (2, 4, 6)):
            pairs = [(2, first), (4, 1-first)]
            gap = tower_gap(conditional(pairs, i), conditional(pairs, 0),
                            conditional([*pairs, (i, 1)], 0), conditional([*pairs, (i, 0)], 0))
            require(gap == 0, "coherent comparator drift")
        rival["common" if common else "independent"] = dict(bracket=str(bracket), gap="0")
    return table, rival


def controls(data):
    table = []
    for h, b, case in product(HORIZONS, LEVELS, CASES):
        rows = [data[("one", h, b, case, i, y)] for y in (1, 0) for i in (0, 2, 6)]
        rows += [data[("bias", h, b, case, rev)] for rev in (0, 1)]
        obs = [row["measured"][0] for row in rows]
        reference = [row["reference"][0] for row in rows]
        decisions = [row["decisions"][0] for row in rows]
        predicted = [quantize(p, b) for p in (F(3, 4), F(2, 3), HALF, F(1, 4),
                                               F(1, 3), HALF, F(2, 103), F(2, 103))]
        separate = quantize((F(1, 202)+F(3, 4))/2, b)
        if case in ("intact", "early", "rename"):
            require(obs == predicted and obs[-1] != separate, "normalized pooling")
            require([d[1] for d in decisions] == [1]+[0]*7, "high reader")
            if case == "intact":
                require(rows[0]["cuts"] == 3, "missing receipt interventions")
            if b == 16:
                require(obs[:6] == [12, 11, 8, 4, 5, 8], "single payment")
        elif case in ("frozen", "full_mod", "no_echo"):
            require(obs == [b//2]*8, "learning leak")
        elif case == "severed":
            require(not any(obs) and reference == predicted and sum(map(sum, decisions)) == 0,
                    "severed output")
        else:
            require(obs != predicted, "inert alternative")
        if case == "late":
            require(sum(r["wrong_logged"] for r in rows) > 0, "no mature wrong sign")
            if h > 1:
                require(all(r["early_off"] for r in rows), "missing unpaired instructor movement")
        table.append(dict(h=h, b=b, case=case, count=obs, reference=reference, decisions=decisions,
                          separate=separate, wrong=sum(r["errors"] for r in rows),
                          witnessed=sum(r["wrong_logged"] for r in rows),
                          early=sum(r["early_off"] for r in rows)))
    return table


def probabilities(n, positive):
    a, b = (3, 1) if positive else (1, 3)
    return [F(comb(n, k)*a**k*b**(n-k), 4**n) for k in range(n+1)]


def polynomial_risk(n, b, code):
    """Independent convolution of the law of 2U+V+W or the full cue U."""
    f = [3, 10, 12, 30, 9] if code == "A" else [1, 3]
    p = [1]
    for _ in range(n):
        q = [0]*(len(p)+len(f)-1)
        for i, x in enumerate(p):
            for j, y in enumerate(f):
                q[i+j] += x*y
        p = q
    ideal, measured = F(0), F(0)
    for plus in (0, 1):
        target = F(1+2*plus, 4)
        for k, weight in enumerate(p if plus else p[::-1]):
            m = F(weight, 2*sum(p))
            x = F(1+k, 2+4*n) if code == "A" else F(1+2*k, 2+2*n)
            ideal += m*(x-target)**2
            measured += m*(F(quantize(x, b), b)-target)**2
    return ideal, measured


def enumerate_risk(data, n, b, h, code):
    total = F(0)
    by_sign = [[F(0), F(0)], [F(0), F(0)]]
    exact, emitted, above, high = F(0), F(0), F(0), F(0)
    for successes in product(range(n+1), repeat=3):
        key = ("risk", h, b, n, *successes, code)
        a, rev = data[(*key, 0)], data[(*key, 1)]
        require(all(a[z] == rev[z] for z in ("measured", "decisions")), "order dependence")
        u, v, w = successes
        x = F(1+2*u+v+w, 2+4*n) if code == "A" else F(1+2*u, 2+2*n)
        count = a["measured"][0]
        require(count == quantize(x, b), "risk count")
        for plus in (0, 1):
            target = F(1+2*plus, 4)
            ps = probabilities(n, plus)
            m = ps[u]*ps[w]*ps[n-v]/2
            total += m
            exact += m*(x-target)**2
            emitted += m*(F(count, b)-target)**2
            above += m*a["decisions"][0][0]
            high += m*a["decisions"][0][1]
            for j, value in enumerate(a["decisions"][0]):
                by_sign[plus][j] += 2*m*value
    require(total == 1, "incomplete probability mass")
    require((exact, emitted) == polynomial_risk(n, b, code), "independent convolution")
    return exact, emitted, above, high, [[str(q) for q in x] for x in by_sign]


def risk(data):
    table = []
    for n, h, b in product(range(1, 5), HORIZONS, LEVELS):
        a, f = (enumerate_risk(data, n, b, h, code) for code in ("A", "full"))
        diff, observed = a[0]-f[0], a[1]-f[1]
        require(diff == F(n*(2*n**3-7*n*n-2*n+3), 32*(2*n+1)**2*(n+1)**2), "bias/variance")
        require((diff < 0) == (n <= 3), "ideal sign")
        if b == 16:
            require((observed < 0) == (n in (1, 3)) and observed != 0, "16-bin sign")
        else:
            require(observed < 0, "64-bin sign")
        require(all(data[("risk", k, b, n, *acc, code, 0)]["measured"] ==
                    data[("risk", h, b, n, *acc, code, 0)]["measured"]
                    for k, acc, code in product(HORIZONS, product(range(n+1), repeat=3),
                                               ("A", "full"))), "delay mismatch")
        entry = dict(n=n, h=h, b=b, mass="1", ideal_difference=str(diff),
                     measured_difference=str(observed), rank_flip=diff*observed < 0)
        for name, values in (("A", a), ("full", f)):
            entry[name] = dict(ideal=str(values[0]), measured=str(values[1]),
                               regret=str(values[1]-values[0]), above=str(values[2]), high=str(values[3]),
                               readers_low_then_high_sign=values[4])
        table.append(entry)
    return table


def spectrum(data, histories, *, seeds=SEEDS, n=64):
    table, tests = [], []
    signs = np.array([[(-1)**((i & mask).bit_count()) for i in range(8)] for mask in range(8)])
    masks = {"A": (3, 5), "B": (3, 6), "C": (5, 6), "full": (7, 7)}
    for h, seed, signal in product(HORIZONS, seeds, MASKS):
        obs = {}
        for code, case in LIVES:
            key = ("life", h, seed, signal, code, case)
            row = data[key]
            counts = np.asarray(row["measured"])
            decoded = signs@counts/128
            obs[code, case] = decoded[signal].item()
            hist = histories[key]
            empirical = signs@hist/(8*n)
            estimated = None
            if case in ("intact", "rename", "early", "wrong_time"):
                r = 2
                c = overlap_matrix(code)
                trials = n*c.sum(1)
                delivered = c@hist
                forecast = (r+2*delivered)/(2*(r+trials))
                multiplier = np.array([sum((u & m) == u for m in masks[code])/2 for u in range(8)])
                shrunk = n if code == "full" else 2*n
                target = (empirical-.5*(np.arange(8) == 0))*multiplier*shrunk/(1+shrunk)
                target[0] += .5
                require(np.max(np.abs(signs@forecast/8-target)) < 1e-12, "spectral eigenvalue")
                compare = (16*(r+2*delivered)+(r+trials))//(2*(r+trials))
                require(np.array_equal(counts, compare), "finite lifetime count")
                require(np.max(abs(decoded-target)) <= 1/32+1e-14, "discrete coefficient")
                estimated = target.tolist()
            table.append(dict(h=h, seed=seed, signal=signal, code=code, case=case,
                              hits=hist.tolist(), emitted=counts.tolist(), decisions=row["decisions"],
                              coeff=decoded.tolist(), reference=estimated))
        contrasts = {}
        if signal in (1, 2):
            best = "A" if signal == 1 else "B"
            contrasts = {best+"-"+k: obs[best, "intact"]-obs[k, "intact"]
                         for k in "ABC" if k != best}
            if signal == 1:
                for which in ("frozen", "full_mod", "no_echo", "severed", "wrong_time"):
                    contrasts[best+"-"+which] = obs[best, "intact"]-obs[best, which]
        if signal == 6:
            contrasts = {k+"-A": obs[k, "intact"]-obs["A", "intact"] for k in ("B", "C")}
        results = {k: bool(v >= .08) for k, v in contrasts.items()}
        if signal == 7:
            contrasts = {k: obs[k, "intact"] for k in ("A", "B", "C", "full")}
            results = {k: abs(contrasts[k]) <= 1/32 for k in "ABC"}
            results["full"] = contrasts["full"] > .2
        tests.append(dict(h=h, seed=seed, signal=signal, contrasts=contrasts, assertions=results))
    return table, tests


def bootstrap_checks(data):
    for h, b in product(HORIZONS, LEVELS):
        for i in CYCLES["A"]:
            # The first payment occurs only after the initial report.
            for y in (0, 1):
                require(data[("dose", "A", h, b, "intact", 0, 1, i, y)]["initial"] == b//2,
                        "nonneutral birth")


def timing(data):
    table = []
    for h, b, case, last in product((4, 20), LEVELS, ("intact", "early", "late"), (0, 6)):
        z = data[("timing", h, b, case, last)]
        require(z["at_h"] == (3*b//4 if last == 0 else b//2), "nondiscriminating read")
        require(z["info"] == 1., "missing matured port")
        flip = case == "late" and last == 0
        require((z["age"] == 2) == flip, "late-read causality")
        q = (b+1)/(2*b)
        require(z["direction_change"] == (1 if flip else -1)*q/(2**18), "wrong OFF change")
        table.append({k: z[k] for k in ("key", "at_h", "direction_change", "age", "info")})
    return table


def aggregate(data):
    by_family = Counter()
    totals = Counter()
    resource = {}
    for key, trial in data.items():
        by_family[key[0]] += len(trial["measured"])
        totals.update({k: trial.get(k, 0) for k in ("ticks", "spikes", "deliveries", "cuts")})
        tag = "/".join(map(str, trial["params"]))
        entry = resource.setdefault(tag, dict(cells=trial["cells"], contacts=trial["contacts"],
                                              ticks=0, spikes=0, deliveries=0, records=0))
        entry["records"] += 1
        for k in ("ticks", "spikes", "deliveries"):
            entry[k] += trial[k]
    require(by_family == dict(dose=9600, one=360, bias=120, timing=24, tower=240, risk=5376,
                              life=16128) and totals["cuts"] == 18 and len(data) == 10752,
            "coverage")
    return dict(endpoints=by_family, totals=totals, resources=resource, records=len(data))


def verdict(decision):
    # Require an explicit outcome for each preregistered directional contrast.
    values, failed = {}, []
    for z in decision:
        require(set(z["assertions"]) == set(z["contrasts"]), "unjudged contrast")
        for name, ok in z["assertions"].items():
            label = f"{z['h']}/{z['signal']}/{name}"
            values.setdefault(label, []).append(z["contrasts"][name])
            if not ok:
                failed.append(dict(label=label, seed=z["seed"], value=z["contrasts"][name]))
    require(len(values) == 45 and all(len(v) == 8 for v in values.values()), "contrast coverage")
    return dict(pass_all=not failed, checked=360, failures=failed,
                estimates={k: [sum(v)/8, min(v), max(v)] for k, v in values.items()})


def score(path):
    data, hist = {}, {}
    for p, z in load(path):
        require(p.key not in data, "duplicate trial")
        data[p.key] = z
        if p.key[0] == "life":
            require(Counter(i for i, _ in p.paid) == {i: 64 for i in range(8)}, "unbalanced")
            hist[p.key] = np.bincount([i for i, y in p.paid if y], minlength=8)
    summary = aggregate(data)
    bootstrap_checks(data)
    dose, cov = transfer(data)
    tower, rival = coherence(data)
    spectra, decision = spectrum(data, hist)
    return dict(summary=summary, transfer=dose, covariance=cov, controls=controls(data),
                timing=timing(data), tower=tower, coherent_models=rival, risk=risk(data),
                spectra=spectra, criteria=decision, verdict=verdict(decision), manifest=sha(path/"manifest.json"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("records", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    result = score(args.records)
    with args.out.open("xb") as f:
        f.write(canonical(result))
    print(sha(args.out), result["summary"]["totals"], "directional success",
          result["verdict"]["pass_all"], "failures", result["verdict"]["failures"])
