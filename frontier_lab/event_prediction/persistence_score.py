"""P4a scoring. Run twice into independent directories after verified replay."""
import argparse
import json
from pathlib import Path
import zlib

import numpy as np

from . import persistence_challenge as probe
from . import persistence_observers as observers
from .persistence_measures import ALL, S, TOL, description, loss, neural_loss, probabilities, strata
from .persistence_study import paths, validate
from .persistence_wiring import CONDITIONS, build
from .persistence_world import HORIZONS, SEEDS, WORLDS, conditional, generate
from .pool_audit import check, equal, prior
from .pool_record import digest
from .pool_study import sha
from .study import write


def load(path):
    with np.load(path, allow_pickle=False) as f:
        return {k: f[k] for k in f}


def store(path, data):
    body = json.dumps(data, separators=(",", ":"), allow_nan=False, sort_keys=True).encode()
    with path.open("xb") as f:
        f.write(zlib.compress(body, 4))
    check(zlib.decompress(path.read_bytes()) == body, "unreadable panel")
    return sha(path)


def panel(path):
    return json.loads(zlib.decompress(path.read_bytes()))


def compare_records(rows):
    base = rows["intact"]
    for k, row in rows.items():
        if k in ("frozen", "no_teacher"):
            check(not row["forecast"].any() and not row["response"].any(), "control leak")
        if k not in ("count", "rotated", "frozen"):
            equal(row["mismatch"], base["mismatch"], "mismatch before intervention")
            if k != "no_counter":
                equal(row["confidence"], base["confidence"], "unexpected credit change")
        if k in ("displaced", "delayed", "tie_high", "extra_decay", "no_teacher"):
            equal(row["permit"], base["permit"], "permission drift")
        if k in ("tie_high", "extra_decay", "no_teacher"):
            equal(row["received"], base["received"], "unintended delivery")
    equal(rows["displaced"]["received"].sum(1), base["received"].sum(1), "burst exposure")
    equal(rows["delayed"]["received"], prior(base["received"], 1), "stale activation")
    equal(rows["mandatory"]["forecast"], rows["no_counter"]["forecast"], "neutral equivalent")
    equal(base["forecast"], rows["tie_high"]["forecast"], "reader feedback")
    equal(rows["tie_high"]["response"]-base["response"], base["forecast"] == 8, "tie mechanism")


def score_world(root, seed, name):
    world = generate(seed, name)
    x = world.x
    rows = {k: load(paths(root/f"{seed}-{k}", name)) for k in CONDITIONS}
    compare_records(rows)
    check(all(str(row["input_hash"]) == digest(x) for row in rows.values()), "input mismatch")
    intact = build(seed, "intact")
    donors = np.array(intact.donors)
    neighborhood = donors[list(intact.routes)]
    mu = {h: conditional(name, world, h) for h in HORIZONS}
    masks = {h: strata(world, x[ALL+h]) for h in HORIZONS}
    neural, diagnostics = {}, {}
    for label, row in rows.items():
        p = build(seed, label)
        details, history = description(p, name, label, world, row)
        if label == "intact":
            issues = history
        diagnostics[label] = details
        neural[label] = {
            h: neural_loss(world, name, row, h, mu[h], donors, masks[h]) for h in HORIZONS
        }
    extra = observers.informed(x, name, neighborhood, world.initial)
    summary, retrospective = {}, {}
    for h, methods in observers.causal(x, intact.donors, intact.routes, issues):
        y = x[ALL+h]
        methods.update(extra[h])
        chosen, k = observers.hindsight(x, methods, ALL, h)
        retrospective[h] = k.tolist()
        scores = {label: neural[label][h]["rate"] for label in CONDITIONS}
        for key, q in methods.items():
            probabilities(q)
            check(key not in scores, "method name collision")
            scores[key] = loss(q[S], y, mu[h][S])
        scores["hindsight"] = loss(chosen, y, mu[h][S])
        for a, b in (("same_grid", "intact"), ("last", "unit"), ("silence", "frozen")):
            check(scores[a] == scores[b], "unexpected inequivalence")
        check(all(v["n"] == len(ALL)*16 for v in scores.values()), "unequal observations")
        summary[h] = scores
    return dict(seed=seed, name=name, scores=summary, neural=neural, diagnostics=diagnostics,
                hindsight=retrospective)


def matched(root):
    folder = root/"probe"
    pairs, utility = [], []
    coverage = np.zeros(4, int)
    correct = True
    for case, history, shift, prefix in probe.design():
        a, b = [load(paths(folder, probe.key(case, history, shift, prefix, j))) for j in (0, 1)]
        report = probe.comparison(case, history, shift, prefix, a, b)
        pairs.append(report)
        if case == "intact":
            coverage += np.array(report["BA"]["coverage"])+np.array(report["AB"]["coverage"])
            correct &= report["valid"]
            if history == 0:
                for seed in SEEDS:
                    u = load(paths(root/"input", f"{seed}-utility"))["u"]
                    utility.extend(probe.utility(seed, u, shift, prefix, a))
    check(len(pairs) == 120 and len(utility) == len(SEEDS)*12*20, "challenge count")
    passes = {seed: all(r["passed"] for r in utility if r["seed"] == seed and r["required"])
              for seed in SEEDS}
    check(sum(r["required"] for r in utility) == len(SEEDS)*32, "boundary coverage")
    return dict(intact=correct and bool(np.all(coverage > 0)), boundary=passes,
                coverage=coverage.tolist(), pairs=pairs, continuations=utility)


def duty_gap(a, b):
    """Strict .20 by integer arithmetic. No rounding buffer on this endpoint."""
    i, n = a
    j, m = b
    return bool(m and n and 5*(i*m-j*n) > m*n)


def rivals(keys):
    return sorted(k for k in keys if k not in ("intact", *observers.EXCLUDE))


def passes(seed, worlds, challenge, metric):
    def gain(name, label):
        scores = worlds[name]["scores"][1]
        return scores[label][metric]-scores["intact"][metric]

    def win(name, label, margin=0.):
        return gain(name, label) > margin+TOL

    def binary(name, label):
        scores = worlds[name]["neural"]
        return scores[label][1]["spike"][metric]-scores["intact"][1]["spike"][metric] > TOL

    def arm(name, label="intact"):
        return worlds[name]["diagnostics"][label]

    primary = dict(mechanism=challenge["intact"], endpoints=challenge["boundary"][seed],
                   mandatory=win("shared", "mandatory", .002),
                   displaced=win("shared", "displaced", .002),
                   raw=win("pulse", "raw", .002), noninferior=win("pulse", "mandatory", -.002),
                   duty=duty_gap(arm("shared")["issued"], arm("pulse")["issued"]))
    specificity = {k: win("shared", k) for k in ("delayed", "count", "rotated", "extra_decay")}
    specificity["field"] = gain("shared", "displaced")-gain("individual", "displaced") > TOL
    spike = dict(shared=binary("shared", "displaced"), pulse=binary("pulse", "raw"))
    consecutive = {k: win(k, "consecutive") for k in ("shared", "pulse")}
    alternating = worlds["alternating"]["neural"]
    def window(label, kind):
        return alternating[label][1]["windows"][kind]
    def improve(label, kind):
        return window(label, kind)["rate"][metric]-window("intact", kind)["rate"][metric] > TOL

    transfer = dict(persistent=improve("mandatory", "persistent"), transient=improve("raw", "transient"),
                    duty=duty_gap(window("intact", "persistent")["duty"],
                                  window("intact", "transient")["duty"]))
    bias = {}
    for field in ("b", "e"):
        def amplification(name, comparator):
            return arm(name, "raw")["bias"][field]-arm(name, comparator)["bias"][field]
        difference = amplification("synchronous", "mandatory")
        bias[field+"_positive"] = difference > TOL
        bias[field+"_interaction"] = difference-amplification("iid", "mandatory") > TOL
        bias[field+"_reduced"] = amplification("synchronous", "intact") > TOL
    candidates = rivals(worlds["shared"]["scores"][1])
    competitive = {key: win("shared", key) for key in candidates}
    outcomes = dict(primary=primary, specificity=specificity, binary=spike, extra_history=consecutive,
                    transfer=transfer, bias=bias, competitive=competitive)
    return dict(criteria=outcomes, passed={k: all(v.values()) for k, v in outcomes.items()},
                strongest=min(candidates, key=lambda k: gain("shared", k)),
                relative_to_raw=gain("shared", "raw"), pulse_counter=gain("pulse", "no_counter"))


def spread(data):
    return dict(per_seed=data, min=min(data), mean=float(np.mean(data)), max=max(data))


def combine(all_seeds, decisions):
    out, gates = {}, {}
    for metric in ("G", "C"):
        chosen = [d[metric]["passed"] for d in decisions.values()]
        gates[metric] = {k: sum(r[k] for r in chosen) for k in chosen[0]}
    gates["both"] = {k: sum(d["G"]["passed"][k] and d["C"]["passed"][k]
                            for d in decisions.values()) for k in gates["G"]}
    for name in WORLDS:
        out[name] = {}
        for h in HORIZONS:
            rows = [all_seeds[seed][name][h] for seed in SEEDS]
            check(all(sorted(d) == sorted(rows[0]) for d in rows), "comparator coverage")
            scores = {}
            for k in rows[0]:
                values = {}
                for metric in ("G", "C"):
                    series = [d[k][metric] for d in rows]
                    gap = [d[k][metric]-d["intact"][metric] for d in rows]
                    values[metric] = dict(loss=spread(series), gain=spread(gap),
                                          wins=sum(v > TOL for v in gap))
                scores[k] = values
            best = {}
            for metric in ("G", "C"):
                best[metric] = min(rivals(scores), key=lambda k: scores[k][metric]["loss"]["mean"])
            out[name][h] = dict(scores=scores, best=best)
    return dict(seeds=list(SEEDS), counts=gates, decisions=decisions, results=out)


def score(root, folder):
    evidence = validate(root)
    folder.mkdir()
    challenge = matched(root)
    outputs = {"challenge": store(folder/"challenge.z", challenge)}
    statistics, decisions = {}, {}
    for seed in SEEDS:
        worlds = {}
        for name in WORLDS:
            data = score_world(root, seed, name)
            key = f"{seed}-{name}"
            outputs[key] = store(folder/f"{key}.z", data)
            worlds[name] = data
        decisions[seed] = {m: passes(seed, worlds, challenge, m) for m in ("G", "C")}
        statistics[seed] = {k: v["scores"] for k, v in worlds.items()}
        print("complete", seed, flush=True)
    combined = combine(statistics, decisions)
    write(folder/"summary.json", combined)
    outputs["summary"] = sha(folder/"summary.json")
    check(evidence == validate(root), "data changed during scoring")
    write(folder/"manifest.json", dict(files=outputs, evidence=evidence,
                                       stamp=sha(root/"freeze.json"), inputs=sha(root/"inputs.json")))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    score(args.root, args.folder)


if __name__ == "__main__":
    main()
