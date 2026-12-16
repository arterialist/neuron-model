"""Reader for P3b reports. Use after both independent scoring passes.

Generate one row per condition and seed, plus means and ranges. The
reweighting in mixture.csv and extrapolation in endpoints.csv are post hoc.
No code from this module is imported by the study.
"""
import argparse
import csv
from fractions import Fraction
from hashlib import file_digest
import json
from pathlib import Path
from statistics import mean

FIELDS = ("G", "C", "A", "B", "EA", "EB", "U", "Z", "contracted")
METADATA = ("world", "interval", "delay", "horizon", "readout", "stratum")


def digest(path):
    with path.open("rb") as f:
        return file_digest(f, "sha256").hexdigest()


def table(path, rows):
    rows = iter(rows)
    first = next(rows)
    with path.open("x", newline="") as f:
        out = csv.DictWriter(f, fieldnames=first.keys())
        out.writeheader()
        out.writerow(first)
        out.writerows(rows)


def observations(report):
    cohort = report["cohort"]
    seeds = [str(k) for k in cohort["order"]]
    for key, series in cohort["summary"].items():
        meta = dict(zip(METADATA, key.split("/"), strict=True))
        condition = f"{meta['interval']}_{meta['delay']}"
        records = {}
        for seed in seeds:
            trial = report["records"][seed]["trials"][meta["world"]]
            pair = trial["pairs"][condition]
            item = pair["evaluation"][meta["horizon"]][meta["readout"]][meta["stratum"]]
            records[seed] = item
        for metric in ("G", "C"):
            values = [v[metric] if v else None for v in records.values()]
            if values != series[metric]["values"]:
                raise ValueError(f"inconsistent {key} {metric}")
        yield meta, records


def rows(report):
    for meta, panel in observations(report):
        for seed, item in panel.items():
            data = item or {}
            yield dict(**meta, seed=seed, n=data.get("n", 0), positives=data.get("events"),
                       different=data.get("changed"), **{k: data.get(k) for k in FIELDS})


def spreads(report):
    for meta, panel in observations(report):
        data = [x for x in panel.values() if x]
        out = dict(**meta, n=sum(x["n"] for x in data), births=len(data))
        for k in FIELDS:
            values = [x[k] for x in data]
            for function in (mean, min, max):
                out[f"{k}_{function.__name__}"] = function(values) if len(data) == len(panel) else None
        yield out


def mixture(report):
    # Hold realized stratum-specific gains fixed. Changing the fraction
    # algebraically is NOT an intervention on the generator's transition rate.
    for key in report["cohort"]["order"]:
        trial = report["records"][str(key)]["trials"]["shared"]
        estimates = trial["pairs"]["20_0"]["evaluation"]["1"]["forecast"]
        a, b, c = (estimates[k] for k in ("early", "late", "all"))
        f = Fraction(a["n"], c["n"])
        for metric in ("G", "C"):
            plus, minus, net = (Fraction(*x["exact_"+metric]) for x in (a, b, c))
            if f*plus+(1-f)*minus != net:
                raise ValueError("inexact partition")
            crossover = minus/(minus-plus) if plus*minus < 0 else None
            yield dict(seed=key, endpoint=metric, field_switches=sum(trial["counts"])//8,
                       early_n=a["n"], late_n=b["n"], fraction=float(f), early=float(plus),
                       late=float(minus), average=float(net),
                       indifference=float(crossover) if crossover is not None else None)


def endpoints(report):
    # C is affine in (71/72)^h. A positive difference at both endpoints
    # suffices to order conditional gains for any finite horizon.
    for seed in report["cohort"]["order"]:
        pairs = report["records"][str(seed)]["trials"]["shared"]["pairs"]
        for left, right in (("1_19", "20_0"), ("4_16", "20_0"), ("1_19", "4_16")):
            a, b = (pairs[k]["evaluation"]["1"]["forecast"]["all"] for k in (left, right))
            n = a["n"]
            if n != b["n"] or not n:
                raise ValueError("mismatched origins")
            u = Fraction(a["raw_u"]-b["raw_u"], n*64*64)
            z = Fraction(a["raw_z"]-b["raw_z"], n*64)
            far, near = u, u-Fraction(4, 5)*z
            observed = Fraction(*a["exact_C"])-Fraction(*b["exact_C"])
            if observed != (far+71*near)/72:
                raise ValueError("inconsistent interpolation")
            yield dict(seed=seed, left=left, right=right, at_zero=far, at_one=near,
                       positive_at_both=min(far, near) > 0)


def interventions(report):
    for seed in report["cohort"]["order"]:
        for world, trials in report["records"][str(seed)]["trials"].items():
            for pair, entry in trials["pairs"].items():
                interval, delay = pair.split("_")
                for field, cut in entry["cut"].items():
                    yield dict(seed=seed, world=world, interval=interval, delay=delay,
                               readout=field, **cut)


def write(root, out):
    report = json.loads((root/"report.json").read_text())
    if (digest(root/"report.json") != digest(root/"check.json")
            or digest(root/"freeze.json") != report["freeze"]):
        raise ValueError("missing provenance or failed duplicate scoring")
    out.mkdir()
    for name, source in (("cells", rows), ("ranges", spreads), ("mixture", mixture),
                         ("cuts", interventions), ("endpoints", endpoints)):
        table(out/(name+".csv"), source(report))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    write(args.data, args.output)
