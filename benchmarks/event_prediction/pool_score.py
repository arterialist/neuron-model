"""Paired P3a endpoints. Require both complete passes before computing any scores."""
import argparse
import json
from pathlib import Path
import zlib

import numpy as np

from .pool_audit import check, equal, groups
from .pool_challenge import challenge
from .pool_observers import (
    OFFSETS, baselines, best_fixed, decomposition, orthogonal_errors, past_estimators,
)
from .pool_record import STEP
from .pool_study import AT, CONDITIONS, N, SEEDS, WORLDS, design, sha, world
from .study import digest, write

START, END = 512, N-max(OFFSETS)
SCORE = slice(START, END)
COMPETE = ("zero", "persistence", "jeffreys", "exact_fast", "exact_slow", "exact_half",
           "remote_ls", "past_ls", "sign_ls", "exponential")


def validate(root, *, stamp_data=None):
    scoped = design() if stamp_data is None else stamp_data
    stamp = root/"freeze.json"
    check(json.loads(stamp.read_text()) == scoped, "stamp no longer matches")
    files = {}
    for seed in scoped["seeds"]:
        for name in scoped["cases"]:
            folder = root/f"{seed}-{name}"
            first, second = (json.loads((folder/(k+".json")).read_text())
                             for k in ("record", "replay"))
            check(first["identity"] == second["identity"] and first["files"] == second["files"],
                  "irreproducible life")
            observed = first["identity"]
            check((observed["seed"], observed["condition"], observed["stamp"]) ==
                  (seed, name, sha(stamp)), "cohort changed")
            check(observed["graph"] == digest(zlib.decompress((folder/"wiring.z").read_bytes())),
                  "graph drift")
            for key in WORLDS:
                check(sha(folder/(key+".npz")) == first["files"][key], "file changed")
            files[folder.name] = [sha(folder/(k+".json")) for k in ("record", "replay")]
    return files


def trials(root, seed, name):
    y, truth = world(seed, name)
    data = {}
    for condition in CONDITIONS:
        with np.load(root/f"{seed}-{condition}"/(name+".npz"), allow_pickle=False) as r:
            equal(r["input"], y, "paired sensory inputs")
            for key in truth:
                equal(r[key], truth[key], "paired generator")
            data[condition] = {k: r[k] for k in r.files if k not in (
                "input", "initial", "event", "high", "excerpt", "indices", "wave")}
    base = data["intact"]
    for key, item in data.items():
        if key in ("frozen", "no_teacher"):
            for a in ("memory", "gates", "forecast", "response", "pre_read", "post_read"):
                check(not item[a].any(), "ineffective " + key)
        else:
            for a in ("memory", "pre_read", "post_read", "instructed", "boundary"):
                equal(item[a], base[a], "memory during " + key)
    for key in ("local", "displaced", "no_return"):
        equal(data[key]["gates"], base["gates"], "selector activity")
        equal(data[key]["gate_current"], base["gate_current"], "selector current")
    equal(data["displaced_V"]["gates"], data["displaced_D"]["gates"], "aligned V swap")
    for key in ("response", "forecast"):
        equal(data["slow"][key], data["no_return"][key], "chronically disconnected")
        equal(data["slow"][key][AT:AT+STEP], base["cut_"+key], "acute isolation")
    return y, truth, data


def strata(y, events, h):
    t = np.arange(START, END)
    recent = np.maximum.accumulate(np.where(events, np.arange(len(y))[:, None], -N), 0)
    early = t[:, None]-recent[SCORE] < 32
    running = np.cumsum(events, 0)
    between = running[t+h] != running[t]
    target = y[t+h].astype(bool)
    return dict(positive=target, quiet=~target, early=early, late=~early,
                intervening=between, stable=~between)


def deciles(prob, *, informed=False):
    index = np.searchsorted(np.arange(1, 10)/10, prob, side="right")
    if informed:
        # For any finite history every pattern has positive likelihood.
        # The true conditional mean is in the OPEN interval (.1,.9) even
        # when the last bit of the numerical estimate rounds to an endpoint.
        check(np.all((prob >= .1-1e-13) & (prob <= .9+1e-13)), "Bayes support")
        index = np.clip(index, 1, 8)
    return index


def measure(prob, target, donors, initial, masks, response=None, *, informed=False):
    check(np.isfinite(prob).all() and prob.min() >= -1e-13 and prob.max() <= 1+1e-13,
          "invalid forecast")
    err = prob.astype(float)-target
    loss, drive = (err**2).mean(), (err.mean(1)**2).mean()
    residual = ((err-err.mean(1, keepdims=True))**2).mean()
    check(abs(loss-drive-residual) < 1e-12, "residual decomposition")
    group, projected = orthogonal_errors(err, donors, initial)
    spike = prob >= .5 if response is None else response
    if response is not None:
        equal(response, prob >= .5, "actual threshold")
    decile = deciles(prob, informed=informed).ravel()
    count, sent, arrived = (np.bincount(decile, weights=w, minlength=10).tolist()
                            for w in (None, prob.ravel(), target.ravel()))
    def mean(mask):
        return float(np.mean(err[mask]**2)) if mask.any() else None
    return dict(loss=float(loss), binary=int(np.sum(spike != target)), fired=int(spike.sum()),
                high=int((prob == 1).sum()), low=int((prob == 0).sum()),
                strata={key: mean(v) for key, v in masks.items()},
                calibration=dict(n=count, forecasts=sent, events=arrived),
                drive=float(drive), residual=float(residual), centered=group, projected=projected)


def horizon(y, truth, data, donors, address, index, baselines_):
    h = OFFSETS[index]
    target = y[START+h:END+h]
    check(target.size == 89792, "coverage")
    idx = np.asarray(address)
    neighbors = donors[idx]
    fixed, one, joint = baselines_
    live = data["intact"]
    fast, slow = live["memory"].astype(float).transpose(1, 0, 2)/16
    past, d, v = past_estimators(y, live["memory"], neighbors, h)
    a = live["gates"][:, index, idx]/4
    exact = fixed["exact_slow"]+a*(fixed["exact_fast"]-fixed["exact_slow"])
    # Extra independent test against the signed energy and channel identities.
    slope = np.arange(3, -4, -2)
    recomputed = (4*d[..., None]+v[..., None]*slope > 0).sum(2)
    equal(a*4, recomputed, "selector sign")
    equal(data["competition"]["gates"][:, index, idx], 4*(d > 0), "competition sign")
    other = idx ^ 2
    # Reassess the actual four D,V pairings with a separate reduction by
    # recipient, including a live current witness at both ends of the array.
    dg, vg = (field[:, [address.index(i) for i in range(4)]] for field in (d, v))
    for name, dc, vc in (("intact", idx, idx), ("displaced", other, other),
                         ("displaced_D", other, idx), ("displaced_V", idx, other)):
        gates = data[name]["gates"][:, index, dc]
        expected = (4*dg[:, dc, None]+vg[:, vc, None]*slope > 0).sum(2)
        equal(gates, expected, name+" evidence")
        if index in (0, 2):
            side = 0 if index == 0 else -1
            group = side%4
            vgroup = (group ^ 2) if name in ("displaced_V", "displaced_D") else group
            current = (4*dg[:, group]+vg[:, vgroup]*slope[side])/512
            equal(data[name]["gate_current"][:, side], current, name+" witness current")
    check(np.all(d[:h] == 0) and np.all(v[:h] == 0), "pre-birth payment")
    observed = {k: u["forecast"][:, index]/64 for k, u in data.items()}
    rest = {**fixed, **past, "bayes_own": one[:, index], "bayes_joint": joint[:, index],
            "unrounded_read": exact}
    available = {**observed, **rest}
    scores = {k: q[SCORE] for k, q in available.items()}
    scores["hindsight"], alpha = best_fixed(fast[SCORE], slow[SCORE], target)
    masks = strata(y, truth["event"], h)
    common = (target, donors, truth["initial"], masks)
    comparison = {}
    for k, prob in scores.items():
        spikes = data[k]["response"][SCORE, index] if k in data else None
        metrics = measure(prob, *common, response=spikes, informed=k.startswith("bayes_"))
        if k in available:
            error = available[k][:START].astype(float)-y[h:START+h]
            metrics["acquisition"] = float((error**2).mean())
        if k in data:
            z = data[k]
            metrics["changed"] = int((spikes != live["response"][SCORE, index]).sum())
            metrics["different"] = int((prob != scores["intact"]).sum())
            metrics["gate_counts"] = np.bincount(z["gates"][SCORE, index].ravel(),
                                                  minlength=5).tolist()
            mask = z["forecast"][SCORE, index] != live["forecast"][SCORE, index]
            spike_mask = spikes != live["response"][SCORE, index]
            for label, changed in (("first_forecast", mask), ("first_spike", spike_mask)):
                when = np.flatnonzero(changed.any(1))
                metrics[label] = START+int(when[0]) if len(when) else None
        comparison[k] = metrics
    changes = {}
    for key in ("forecast", "response"):
        delta = live[key][AT:AT+STEP, index] != live["cut_"+key][:, index]
        where = np.flatnonzero(delta.any(1))
        changes[key] = [int(delta.sum()), AT+int(where[0]) if where.size else None]
    return dict(n=target.size, events=int(target.sum()), scored_origins=END-START,
                n_by_stratum={k: int(v.sum()) for k, v in masks.items()},
                mixture=alpha.tolist(), cut=changes, comparison=comparison,
                paid_positive=int((d[SCORE] > 0).sum()), disagreement=int((v[SCORE] > 0).sum()),
                timing=decomposition(fast[SCORE], slow[SCORE], a[SCORE], scores["intact"], target))


def episode(root, seed, name):
    x, truth, data = trials(root, seed, name)
    donors, address = groups(np.repeat([0, 1], 8), seed)
    donors = np.array(donors)
    baseline = baselines(x, data["intact"]["memory"], donors[list(address)], name)
    bounds = data["intact"]["boundary"]
    return dict(source_onsets=truth["event"].sum(0).tolist(), near=len(bounds),
                exact_disagreements=int((bounds[:, 4] != bounds[:, 6]).sum()),
                approximation_disagreements=int((bounds[:, 5] != bounds[:, 6]).sum()),
                results={str(h): horizon(x, truth, data, donors, address, i, baseline)
                         for i, h in enumerate(OFFSETS)})


def criteria(results):
    shared = results["shared"]["results"]["1"]
    a = shared["comparison"]
    b = results["independent"]["results"]["1"]["comparison"]
    def gain(k):
        return a[k]["loss"] - a["intact"]["loss"]
    checks = {k: gain(k) > 0 for k in ("displaced", "fast", "slow", "half", "hindsight")}
    checks["residual"] = a["displaced"]["residual"] > a["intact"]["residual"]
    checks["interaction"] = gain("displaced") > b["displaced"]["loss"]-b["intact"]["loss"]
    return dict(primary=all(checks.values()), components=checks,
                acute=all(shared["cut"][k][0] > 0 for k in ("response", "forecast")),
                competition=gain("competition") > 0,
                specific_V=gain("competition") > 0 and gain("displaced_V") > 0,
                specific_D=gain("displaced_D") > 0,
                spikes=(a["displaced"]["changed"] > 0 and
                        a["displaced"]["binary"] > a["intact"]["binary"]),
                self_included=gain("local") > 0,
                competitive=all(gain(k) > 0 for k in COMPETE),
                competitive_checks={k: gain(k) > 0 for k in COMPETE})


def aggregate(report):
    """Contrasts are comparator minus intact. No events are independent replicates."""
    seeds = [report["seeds"][str(seed)] for seed in SEEDS]
    def combine(rows):
        return {k: combine([row[k] for row in rows]) if isinstance(v, dict)
                else all(row[k] for row in rows) for k, v in rows[0].items()}
    def spread(values):
        return dict(paired=values, mean=float(np.mean(values)), low=min(values), high=max(values))
    out = {}
    for name in WORLDS:
        out[name] = {}
        for h in OFFSETS:
            comp = [row["trials"][name]["results"][str(h)]["comparison"] for row in seeds]
            out[name][str(h)] = {k: {
                metric: spread([row[k][metric]-row["intact"][metric] for row in comp])
                for metric in ("loss", "binary", "residual", "drive", "centered", "projected")}
                for k in comp[0] if k != "intact"}
    interaction = spread([i-j for i, j in zip(
        out["shared"]["1"]["displaced"]["loss"]["paired"],
        out["independent"]["1"]["displaced"]["loss"]["paired"], strict=True)])
    return dict(order=list(SEEDS), passes=combine([r["criteria"] for r in seeds]),
                contrasts=out, interaction=interaction)


def score(root, verify=False):
    files = validate(root)
    test = challenge(root, verify)
    report = dict(files=files, stamp=sha(root/"freeze.json"), challenge=test, seeds={})
    for seed in SEEDS:
        results = {k: episode(root, seed, k) for k in WORLDS}
        report["seeds"][str(seed)] = dict(criteria=criteria(results), trials=results)
    report["summary"] = aggregate(report)
    write(root/("check.json" if verify else "report.json"), report)
    if verify:
        check(sha(root/"check.json") == sha(root/"report.json"), "nonreproducible report")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    score(args.out, args.verify)
