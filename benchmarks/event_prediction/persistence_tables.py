"""Post-study P4a tables. Requires two matching completed scoring folders."""
import argparse
from contextlib import ExitStack
import csv
from hashlib import sha256
import json
from pathlib import Path
import zlib

from .persistence_world import SEEDS, WORLDS, HORIZONS
from .persistence_wiring import CONDITIONS
from .persistence_score import rivals
from .pool_audit import check


def value(cell):
    if isinstance(cell, (list, dict)):
        return json.dumps(cell, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    return cell


def flat(record):
    return {key: value(v) for key, v in record.items()}


def identity(path):
    return sha256(path.read_bytes()).hexdigest()


def verify(left, right):
    check(not left.samefile(right), "need two scores")
    x, y = (folder/"manifest.json" for folder in (left, right))
    check(x.read_bytes() == y.read_bytes(), "manifest disagreement")
    seen = json.loads(x.read_bytes())["files"]
    expect = {"summary", "challenge"} | {f"{i}-{w}" for i in SEEDS for w in WORLDS}
    check(set(seen) == expect, "missing score")
    for key, digest in seen.items():
        fname = key+(".json" if key == "summary" else ".z")
        for folder in (left, right):
            check(identity(folder/fname) == digest, "changed score "+fname)
    return identity(x)


def flatten_trial(name, seed, data, summary, index, put):
    check((name, seed) == (data["name"], data["seed"])
          and set(data["diagnostics"]) == set(data["neural"]) == set(CONDITIONS),
          "incomplete trial")
    common = dict(world=name, seed=seed)
    for k in map(str, HORIZONS):
        scores = data["scores"][k]
        rank = {m: min(rivals(scores), key=lambda r: scores[r][m]) for m in ("G", "C")}
        for method, row in scores.items():
            diff = {m: row[m]-scores["intact"][m] for m in ("G", "C")}
            for m, delta in diff.items():
                entry = summary["results"][name][k]["scores"][method][m]
                check(entry["loss"]["per_seed"][index] == row[m] and
                      entry["gain"]["per_seed"][index] == delta, "score disparity")
            put("scores", dict(**common, h=k, method=method, **row, gain_G=diff["G"],
                               gain_C=diff["C"], best_G=rank["G"], best_C=rank["C"]))
        put("hindsight", dict(**common, h=k, indices=data["hindsight"][k]))
    for method, diagnostics in data["diagnostics"].items():
        who = dict(**common, method=method)
        summary_row = {k: v for k, v in diagnostics.items()
                       if k not in ("gates", "covariance", "shocks", "adaptation",
                                    "bias", "analog_bias")}
        shocks = diagnostics["shocks"]
        put("activity", dict(**who, **summary_row, physical=shocks["physical"],
                             group_onsets=shocks["group_onsets"]))
        for values in shocks["segments"]:
            put("segments", dict(**who, **dict(zip(shocks["columns"], values, strict=True))))
        for tag, d in diagnostics["gates"].items():
            put("gates", dict(**who, stratum=tag, **d))
        for tag in ("analog_bias", "bias", "covariance"):
            if tag in diagnostics:
                put(tag, dict(**who, **diagnostics[tag]))
        for epoch, d in enumerate(diagnostics.get("adaptation", [])):
            put("adaptation", dict(**who, epoch=epoch, **d))
        for k, d in data["neural"][method].items():
            issued = dict(**who, h=k)
            put("calibration", dict(**issued, **d["deciles"]))
            for m in ("G", "C"):
                put("residuals", dict(**issued, risk=m, **d["residual_"+m]))
            for group, fields in (("overall", {"scored": d, "cold": d["cold"]}),
                                  ("subset", d["subsets"]), ("window", d.get("windows", {}))):
                for tag, measures in fields.items():
                    for variable in ("rate", "spike"):
                        row = measures[variable]
                        check((row["n"] > 0) == (row["G"] is not None) ==
                              (row["C"] is not None), "missing stratum")
                        put("neural", dict(**issued, group=group, stratum=tag, output=variable,
                                           **row, duty=measures.get("duty")))


def export(left, right, destination):
    sha = verify(left, right)
    destination.mkdir()
    stats, writers = {}, {}
    with ExitStack() as stack:
        def put(table, row):
            if table not in writers:
                f = stack.enter_context((destination/(table+".csv")).open("x", newline=""))
                writers[table] = csv.DictWriter(f, fieldnames=list(row))
                writers[table].writeheader()
                stats[table] = 0
            check(set(writers[table].fieldnames) == set(row), "schema drift "+table)
            writers[table].writerow(flat(row))
            stats[table] += 1

        def load(key):
            return json.loads(zlib.decompress((left/(key+".z")).read_bytes()))

        challenges = load("challenge")
        for name in ("pairs", "continuations"):
            for entry in challenges[name]:
                put(name, entry)
        summary = json.loads((left/"summary.json").read_bytes())
        check(summary["seeds"] == list(SEEDS), "seed order")
        for i, seed in enumerate(SEEDS):
            for m, row in summary["decisions"][str(seed)].items():
                for group, fields in row["criteria"].items():
                    check(row["passed"][group] == all(fields.values()), "gate disagreement")
                    for key, result in fields.items():
                        put("criteria", dict(seed=seed, risk=m, group=group, test=key,
                                             met=result, passed=row["passed"][group]))
            for name in WORLDS:
                flatten_trial(name, seed, load(f"{seed}-{name}"), summary, i, put)
        for name, result in summary["results"].items():
            for horizon, outcomes in result.items():
                for method, values in outcomes["scores"].items():
                    for metric, d in values.items():
                        put("summary", dict(world=name, h=horizon, method=method, risk=metric,
                                            wins=d["wins"], best=outcomes["best"][metric],
                                            **{f"{k}_{field}": a for k in ("loss", "gain")
                                               for field, a in d[k].items()}))
    check(sha == verify(left, right), "source changed while exporting")
    result = {k: dict(rows=n, sha256=identity(destination/(k+".csv"))) for k, n in stats.items()}
    with (destination/"index.json").open("x") as out:
        json.dump(dict(source=sha, files=result), out, sort_keys=True, indent=2)
    print(stats)
    print(identity(destination/"index.json"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("left", type=Path)
    p.add_argument("right", type=Path)
    p.add_argument("destination", type=Path)
    a = p.parse_args()
    export(a.left, a.right, a.destination)
