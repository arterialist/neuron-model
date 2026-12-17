"""Descriptive tables for a completed P5a score file. No agent or study imports."""

import argparse
import csv
import hashlib
import json
from collections import defaultdict
from fractions import Fraction
from itertools import product
from math import comb
from pathlib import Path
from statistics import fmean


def table(root, name, rows):
    """Keep any vector-valued field in score order as JSON, never rounded."""
    rows = iter(rows)
    first = next(rows)
    with (root / f"{name}.csv").open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(first), lineterminator="\n")
        writer.writeheader()

        def record(row):
            writer.writerow({
                k: json.dumps(v, separators=(",", ":")) if isinstance(v, (list, dict)) else v
                for k, v in row.items()
            })

        record(first)
        for row in rows:
            record(row)


def spectra(rows):
    """Sign agreement is a descriptive comparison. Null has no true sign."""
    for row in rows:
        mask = row["signal"]
        result = {k: row[k] for k in ("code", "case", "signal", "h", "seed")}
        result.update(target_coeff=row["coeff"][mask])
        for index, reader in enumerate(("above", "high")):
            bits = [pair[index] for pair in row["decisions"]]
            result[f"{reader}_on"] = sum(bits)
            for sign in (0, 1):
                result[f"{reader}_on_sign_{sign}"] = (
                    sum(bit for i, bit in enumerate(bits)
                        if (i & mask).bit_count() % 2 == 1 - sign)
                    if mask else ""
                )
        yield result


def spread(rows):
    by_arm = defaultdict(list)
    for row in rows:
        key = tuple(row[k] for k in ("code", "case", "signal", "h"))
        by_arm[key].append(row)
    for (code, case, mask, h), group in sorted(by_arm.items()):
        values = [x["target_coeff"] for x in group]
        if sorted(x["seed"] for x in group) != [11, 23, 44, 77, 101, 131, 157, 193]:
            raise ValueError("Incomplete or duplicate P5a seed group")
        yield dict(code=code, case=case, signal=mask, h=h, mean=fmean(values),
                   minimum=min(values), maximum=max(values),
                   **{field: sum(x[field] for x in group) if group[0][field] != "" else ""
                      for field in group[0] if field.startswith(("above_", "high_"))})


def directed(rows):
    for row in rows:
        cycle = [0, 2, 6, 4] if row["code"] == "A" else [0, 2, 4]
        settings = {k: row[k] for k in ("code", "case", "b", "h", "background", "m")}
        for i, src in enumerate(cycle):
            for j, dst in enumerate(cycle):
                yield dict(**settings, source=src, target=dst,
                           ideal=row["ideal"][i][j], counts=row["differences"][i][j])


def risk(rows):
    for row in rows:
        for code in ("A", "full"):
            s = row[code]
            neg, pos = s["readers_low_then_high_sign"]
            yield dict(h=row["h"], b=row["b"], n=row["n"], code=code, mass=row["mass"],
                       ideal=s["ideal"], measured=s["measured"], rounding=s["regret"],
                       ideal_gap=row["ideal_difference"], measured_gap=row["measured_difference"],
                       rank_flip=row["rank_flip"], above_neg=neg[0], above_pos=pos[0],
                       high_neg=neg[1], high_pos=pos[1])


def reader_differences():
    """Exploratory, independent finite-alphabet prediction to compare with the score.

    Enumerate sufficient counts at cue 0 under each sign, retaining every case
    where either reader would change under the two report precisions.
    """
    for n in range(1, 5):
        for x, y, z in product(range(n + 1), repeat=3):
            for code, p in (("A", Fraction(1 + 2*x + y + z, 2 + 4*n)),
                            ("full", Fraction(1 + 2*x, 2 + 2*n))):
                values = [int(b * p + Fraction(1, 2)) for b in (16, 64)]
                low = [int(2*v > b) for b, v in zip((16, 64), values)]
                high = [int(4*v >= 3*b) for b, v in zip((16, 64), values)]
                if low[0] == low[1] and high[0] == high[1]:
                    continue
                ways = comb(n, x) * comb(n, y) * comb(n, z)
                k = x + n - y + z
                yield dict(n=n, code=code, x0=x, x2=y, x4=z, p=str(p),
                           count16=values[0], count64=values[1], above=low, high=high,
                           neg_mass=str(Fraction(ways * 3**(3*n-k), 64**n)),
                           pos_mass=str(Fraction(ways * 3**k, 64**n)))


def export(path: Path, out: Path):
    blob = path.read_bytes()
    data = json.loads(blob)
    expected = dict(spectra=2016, transfer=384, controls=60, timing=24, tower=72,
                    covariance=24, risk=24, criteria=144)
    if any(len(data[k]) != n for k, n in expected.items()):
        raise ValueError("Expected a complete P5a score file")
    out.mkdir(exist_ok=False)
    for k in ("controls", "timing", "tower", "covariance", "criteria", "transfer", "spectra"):
        table(out, k, data[k])
    table(out, "directions", directed(data["transfer"]))
    table(out, "risk", risk(data["risk"]))
    table(out, "exploratory_reader_differences", reader_differences())
    responses = list(spectra(data["spectra"]))
    table(out, "individual", responses)
    table(out, "groups", spread(responses))
    table(out, "resources", (dict(graph=k, **v) for k, v in data["summary"]["resources"].items()))
    checksums = {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                 for p in sorted(out.glob("*.csv"))}
    receipt = dict(score=hashlib.sha256(blob).hexdigest(), manifest=data["manifest"],
                   verdict=data["verdict"], tables=checksums)
    (out / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("score", type=Path)
    cli.add_argument("out", type=Path)
    args = cli.parse_args()
    export(args.score, args.out)
