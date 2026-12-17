"""Registered P5b scientific comparisons, after one-way inversion."""
import argparse
from collections import Counter
from dataclasses import replace
from itertools import combinations
from pathlib import Path

from .incidence import measurements, recover, schedule, check_redundancy
from .interference_export import anonymous, results
from .interference_study import registered, check_receipts, read_archive, sha, write
from .overlap_certificate import require
from .overlap_record import canonical


def truth(supports, key):
    i, *blocked = key
    return sum(i in col and set(blocked).isdisjoint(col) for col in supports)


def distance(d, equal):
    """Analytical controls on eight labels, separately from acquisition."""
    r = 2**(d-2)
    pair = []
    for side in (0, 1):
        supports = []
        for j in range(2):
            sign = side if j == 0 else 1-side if equal else 0
            for k in range(1, d+1):
                if k % 2 == sign:
                    supports += list(combinations(range(j*d, (j+1)*d), k))
        if d == 3:
            supports += [(6, 7)]*r
        counts = {key: truth(supports, (key[0], *key[1])) for key in schedule(8, r)}
        require(recover(8, r, counts) == tuple(sorted(supports)), "detached recovery")
        require(check_redundancy(8, r, counts) == (counts, []), "valid alternate")
        pair.append((counts, len(supports)))
    x, y = pair
    differing = [k for k in x[0] if x[0][k] != y[0][k]]
    require(len(differing) == d*(1+equal) and (x[1] == y[1]) == equal, "distance")
    return dict(d=d, equal=equal, budget=[x[1], y[1]], differing=differing)


class Checks:
    """Record all scientific failures. Bad provenance or malformed data fail closed."""
    def __init__(self):
        self.trials = Counter()
        self.failures = []

    def __call__(self, metric, p, ok, key=()):
        self.trials[metric] += 1
        if not ok:
            self.failures.append((metric, p.tag, key))


def inversion(check, p, cols, rows, response):
    # This second check runs after both anonymous result files are sealed.
    # It must validate any proposed alternate code as rigorously as a match.
    table = measurements(8, p.r, (((row["key"][0], tuple(row["key"][1:])), row["measured"])
                                  for row in rows))
    require(type(response) is dict and type(response.get("rejected")) is bool,
            "invalid inversion response")
    try:
        decoded_again = recover(8, p.r, table)
    except ValueError:
        require(response == {"rejected": True}, "invalid alternate code")
    else:
        require(not response["rejected"] and
                canonical(response.get("recovered")) == canonical(decoded_again),
                "inversion inconsistent with recorded measurements")
        require(all(s and tuple(sorted(set(s))) == s for s in decoded_again) and
                all(truth(decoded_again, (i, *j)) == v for (i, j), v in table.items()),
                "nonreproducing supports")
    good = p.lesion in ("intact", "rename")
    decoded = ("rejected" if response["rejected"] else
               "exact" if canonical(response["recovered"]) == canonical(sorted(cols))
               else "alternate")
    check("raw_recovery" if good else "disrupted_recovery", p, (decoded == "exact") == good)
    if p.lesion == "intact":
        # The path diagnostic sorts changes lexicographically, not by schedule index.
        erased = sorted([[[r["key"][0], r["key"][1:]], None, r["measured"]]
                          for r in rows[:p.d-1]])
        row = next(t for t in rows if len(t["key"]) == p.d)
        damaged = [[[row["key"][0], row["key"][1:]], (row["measured"]+1) % (p.r+1),
                    row["measured"]]]
        for label, errors in (("corruption", damaged), ("erasure", erased)):
            check(label, p, response.get(label) ==
                  dict(strict_rejection=True, recovered=True, changes=errors))
    for row in rows:
        key, value = row["key"], row["measured"]
        if good:
            check("incident_count", p, value == truth(cols, key), key)
        elif p.lesion in ("frozen", "no_echo", "severed"):
            check(p.lesion+"_read", p, value == (0 if p.lesion == "severed" else p.r//2), key)
    return decoded


def compare_inversion(check, p, rows, previous):
    info = {}
    if p.lesion != "intact":
        ref = previous[replace(p, lesion="intact")]
        diff = 0
        for a, b in zip(rows, ref, strict=True):
            require(a["key"] == b["key"] and a["input_sha"] == b["input_sha"],
                    "unmatched intervention")
            diff += a["measured"] != b["measured"]
            if p.lesion == "severed":
                check("preserved_input_side", p, a["upstream_sha"] == b["upstream_sha"] and
                      a["evidence_sha"] == b["evidence_sha"], a["key"])
            if p.lesion == "rename":
                check("rename_history", p, a["responses_sha"] == b["responses_sha"], a["key"])
        info.update(changed=diff, unchanged=len(rows)-diff)
        if p.lesion in ("reroute", "shifted"):
            check(p.lesion+"_effective", p, diff > 0)
    if p.ident == 1 and p.lesion in ("intact", "rename"):
        ref = previous[replace(p, ident=0)]
        counts = [[0]*4 for _ in range(p.d)]
        for a, b in zip(rows, ref, strict=True):
            require(a["key"] == b["key"] and a["input_sha"] == b["input_sha"],
                    "unmatched parity")
            stat = counts[len(a["key"])-1]
            stat[0] += 1
            stat[1] += a["measured"] != b["measured"]
            for j in (0, 1):
                stat[2+j] += a["decisions"][j] != b["decisions"][j]
        check("lower_raw", p, all(not any(row[1:]) for row in counts[:-1]))
        check("higher_raw", p, counts[-1][1] > 0)
        info["by_order_n_count_any_complete"] = counts
    return info


def paired_history(check, p, rows, previous):
    for a, b in zip(rows, previous[replace(p, ident=0)], strict=True):
        require(a["input_sha"] == b["input_sha"] and a["key"] == b["key"],
                "unmatched histories")
        check("lower_history" if p.family == "lower" else "linear_history", p,
              a["responses_sha"] == b["responses_sha"], a["key"])


def witness(check, p, cols, index):
    totals = Counter()
    for k, row in index.items():
        observed = row["measured"]
        if p.family == "lower":
            check("lower_clipped", p, row["low"]+row["high"] > 0, k)
            check("lower_coverage", p, len(k) == p.d-1 and
                  all(row["exposure"][i] >= 24 for i in k), k)
            continue
        if p.mode == "linear":
            check("linear_unclipped", p, row["low"]+row["high"] == 0, k)
            if p.family == "reverse" and k[-1] == 0:
                other = index[(*k[:-1], 1)]
                check("linear_order", p, observed == other["measured"] and
                      row["report"] == other["report"] and row["decisions"] == other["decisions"], k)
            continue
        if p.family == "reverse":
            shared = any(set(k[:3]) <= set(col) for col in cols)
            expect = k[-1] == 1 or not shared
            if k[-1] == 0:
                other = index[(*k[:-1], 1)]
                delta = other["measured"]-observed
                check("reverse_minus_forward", p, delta == p.levels*shared, k)
                totals["shared" if shared else "separate"] += 1
                totals["order_delta"] += delta
        else:
            expect = any(set(k[:2]) <= set(col) and set(k[2:]).isdisjoint(col) for col in cols)
        check(p.family+"_count", p, observed == p.levels*expect, k)
        check(p.family+"_readers", p, row["decisions"] == [int(expect)]*2, k)
        bound = 1/(8*p.levels)
        check("margin", p, row["margin"] >= bound if p.perturb == 0 else row["margin"] > 0, k)
        totals["observed_all"] += observed == p.levels
        totals["observed_none"] += observed == 0
    return dict(totals)


def dose(check, p, cols, index):
    totals = Counter()
    for key in index:
        if key[-1] != 0:
            continue
        k, i, j, n, start, _ = key
        v = sum({k, i, j} <= set(c) for c in cols)
        a, b, c, d = (index[(*key[:-1], t)] for t in range(4))
        diff = a["measured"]-b["measured"]
        check("opposite_dose", p, diff == v*(max(0, 2*n-4) if start == 1 else n), key)
        check("same_sign", p, c["measured"] == d["measured"], key)
        totals["opposite_pairs"] += 1
        totals["same_sign_differences"] += c["measured"] != d["measured"]
        if diff:
            totals["unequal"] += 1
            totals["any"] += a["decisions"][0] != b["decisions"][0]
            totals["complete"] += a["decisions"][1] != b["decisions"][1]
            totals["missed"] += a["decisions"] == b["decisions"]
        if n == 2 and start != 1:
            mid = index[k, i, j, n, 1, 0]["measured"]-index[k, i, j, n, 1, 1]["measured"]
            check("affine_contrast", p, abs(diff-mid) >= 2 if v else diff == mid, key)
            totals["with_triple" if v else "without_triple"] += 1
            totals["above_one"] += abs(diff-mid) > 1
    return dict(totals)


def score(data, replay, folder, path, design=registered):
    jobs = design()
    receipt = check_receipts(data, replay, jobs)
    inferred = results(folder, data)
    check, summaries, previous = Checks(), [], {}
    for p, block in zip(jobs, receipt["blocks"], strict=True):
        rows = read_archive(data, p, block)
        cols = p.supports()
        info = dict(tag=p.tag, panel=vars(p), columns=len(cols), unique=len(set(cols)),
                    multiplicities=sorted(Counter(cols).values()), trials=len(rows),
                    margin=min(row["margin"] for row in rows),
                    minimum=min(row["minimum"] for row in rows),
                    maximum=max(row["maximum"] for row in rows),
                    nominal_pairs=sum(sum(row["exposure"]) for row in rows),
                    address_receipts=sum(sum(row["receipts"]) for row in rows),
                    cells=rows[0]["cells"], contacts=rows[0]["contacts"])
        for k in ("ticks", "spikes", "deliveries", "low", "high", "lost", "equalities"):
            info[k] = sum(row[k] for row in rows)
        for row in rows:
            key = row["key"]
            expected = 0 if p.lesion == "no_echo" else p.r*sum(row["exposure"])
            check("address_exposure", p, sum(row["receipts"]) == expected, key)
            labels = key[:3] if p.family in ("reverse", "dose") else key
            check("probe_order", p, {i for i, n in enumerate(row["active"]) if n}
                  == set(labels), key)
        if p.family == "invert":
            observed, response = next(inferred)
            require(anonymous(p, rows) == observed, "wrong anonymous table")
            info["decoded"] = inversion(check, p, cols, rows, response)
            info.update(compare_inversion(check, p, rows, previous))
            if p.ident in (0, 1) and p.lesion in ("intact", "rename"):
                previous[p] = rows
        else:
            index = {tuple(row["key"]): row for row in rows}
            if p.family == "dose":
                info.update(dose(check, p, cols, index))
            else:
                if p.mode == "linear" or p.family == "lower":
                    if p.ident == 0:
                        previous[p] = rows
                    else:
                        paired_history(check, p, rows, previous)
                info.update(witness(check, p, cols, index))
        summaries.append(info)
    require(next(inferred, None) is None, "extra result")
    detached = [distance(d, equal) for d in (3, 4) for equal in (False, True)]
    write(path, dict(inversion=sha(folder/"inversion.json"), observed=sha(folder/"observed.json"),
                     checks=check.trials, failures=check.failures, panels=summaries,
                     analytical=detached))
    print("observer", sha(path), "failed criteria", len(check.failures), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "replay", "folder", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    score(args.data, args.replay, args.folder, args.output)
