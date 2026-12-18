"""P4a preregistered one-way measures on verified recordings."""
import numpy as np

from neuron.streams.persistence import BINS, H, L
from .persistence_audit import history
from .persistence_world import END, RARE, START
from .pool_audit import check, equal, prior
from .pool_observers import orthogonal_errors

S = slice(START, END)
ALL = np.arange(START, END)
TOL = 1e-12


def loss(q, y, mu):
    check(y.shape == q.shape == mu.shape, "score alignment")
    if not q.size:
        return dict(n=0, G=None, C=None)
    return dict(n=int(q.size), G=float(np.mean((q-y)**2)),
                C=float(np.mean((q-mu)**2+mu*(1-mu))))


def probabilities(q):
    check(np.isfinite(q).all() and q.min() >= -TOL and q.max() <= 1+TOL,
          "invalid probability")


def by_mask(q, response, y, mu, mask):
    target, oracle = y[mask], mu[mask]
    return dict(rate=loss(q[mask], target, oracle),
                spike=loss(response[mask], target, oracle))


def strata(world, future):
    event = world.perturbation
    t = np.arange(len(event))[:, None]
    latest = np.maximum.accumulate(np.where(event, t, -len(t)), axis=0)
    age = (t-latest)[S]
    on = event[S]
    high = world.high[S]
    durable = world.persisting[S]
    return dict(positive=future == 1, negative=future == 0, event=on,
                lag1_3=(age > 0) & (age < 4), lag4_31=(age >= 4) & (age < 32),
                later=age >= 32, first=on & ~prior(event, 1)[S],
                up_stay=high & durable, down_stay=~high & durable,
                up_revert=high & on & ~durable, down_revert=~high & on & ~durable)


def calibration(q, y, mu):
    group = np.minimum((10*q).astype(int), 9).ravel()
    return {k: np.bincount(group, a.ravel(), minlength=10).tolist() for k, a in
            (("count", np.ones_like(q)), ("forecast", q), ("observed", y), ("expected", mu))}


def splits():
    for i in range(4):
        for half in (0, 1):
            start = 2048*i+1024*half
            yield f"epoch{i}_{half}", np.arange(max(start, START), start+1024)
    for key, t in (("persistent", 1024), ("transient", 3072)):
        yield key, np.r_[t:t+1024, t+4096:t+5120]


def duty(world, row, origins):
    where = world.perturbation[origins]
    return [int(row["received"][origins][where].sum()), int(where.sum())]


def neural_loss(world, name, row, h, mu, donors, masks):
    x = world.x
    rate = row["forecast"]/BINS
    emitted = row["response"].astype(float)
    q, response = rate[S], emitted[S]
    y = x[ALL+h]
    result = by_mask(q, response, y, mu[S], slice(None))
    result["cold"] = by_mask(rate[:START], emitted[:START], x[h:h+START], mu[:START], slice(None))
    result["subsets"] = {k: by_mask(q, response, y, mu[S], mask) for k, mask in masks.items()}
    for truth in ("positive", "negative"):
        check(result["subsets"][truth]["rate"]["n"] == int(masks[truth].sum()), "bad sign subset")
    result["deciles"] = calibration(q, y, mu[S])
    for k, target in (("G", y), ("C", mu[S])):
        residual = q-target
        a, b = orthogonal_errors(residual, donors, world.initial)
        common = float(np.mean(residual[:, donors].mean(2)**2))
        check(abs(common+a-float(np.mean(residual**2))) <= TOL, "projection identity")
        result["residual_"+k] = dict(mean_component=common, remainder=a, orthogonal=b)
    if name == "alternating":
        panels = {}
        for key, rows in splits():
            out = by_mask(rate[rows], emitted[rows], x[rows+h], mu[rows], slice(None))
            out["duty"] = duty(world, row, rows)
            panels[key] = out
        result["windows"] = panels
    return result


def bias(initial, q):
    centered = np.where(initial, 1-q, q)-1/8
    return dict(b=float(centered.mean()), e=float((centered**2).mean()))


def covariance(x, w, admitted):
    earlier, current = w[START-1:END-1], w[S]
    target = x[S].astype(float)
    A = np.where(admitted[S], H, L)
    a = A.mean(0)
    means = a*(target.mean(0)-earlier.mean(0))
    def cov(z):
        return ((A-a)*(z-z.mean(0))).mean(0)
    left = (current-earlier).mean(0)
    cx, cw = cov(target), cov(earlier)
    gap = float(np.abs(left-(means+cx-cw)).max())
    check(gap <= TOL, "finite-horizon identity")
    return dict(drift=left.tolist(), product=means.tolist(), cov_x=cx.tolist(),
                cov_w=cw.tolist(), max_error=gap)


def grouped_exposure(h, p, world, origins):
    ids = np.array(p.routes)
    # Eligibility belongs to the issuing instant. Actual delivery may differ.
    m = h.mismatch[origins][:, ids]
    eligible = h.confidence[origins][:, ids] >= 4
    event = world.perturbation[origins]
    active = h.received[origins]
    def counts(mask):
        return dict(n=int(mask.sum()), three=int((mask & (m == 3)).sum()),
                    four=int((mask & (m == 4)).sum()),
                    eligible=int((mask & (m >= 3) & eligible).sum()),
                    permitted=int((mask & h.permit[origins][:, ids]).sum()),
                    received=int((mask & active).sum()))
    return dict(event=counts(event), nonevent=counts(~event))


def shock_payment(p, h, world, name):
    """Partition votes by their ISSUE date and the latest physical perturbation.

    A group spans four independent channels in individual. Include any event
    on those four, with simultaneous events counted separately as physical shocks.
    A common shock is shared across both groups in its field. The two groups
    still have two distinct counters. Report both levels of accounting.
    """
    mask = world.perturbation[:, np.array(p.donors)]
    shock = mask.any(2)
    physical = (int(world.perturbation[S].sum()) if name == "individual"
                else int(world.perturbation[S, ::8].sum()))
    paid_for = np.vstack([h.paid[1:], np.zeros_like(h.paid[:1])])
    changes_for = np.vstack([(h.after != h.confidence)[1:], np.zeros_like(h.paid[:1])])
    # The segment after each event is cut at END or just before the next event.
    segments = []
    for j in range(len(p.donors)):
        onset = np.flatnonzero(shock[S, j])+START
        for a, b in zip(onset, np.r_[onset[1:], END]):
            segments.append([int(a), j, int(b-a), int((h.mismatch[a:b, j] >= 3).sum()),
                             int(paid_for[a:b, j].sum()), int(changes_for[a:b, j].sum()),
                             int(h.permit[a:b, j].sum())])
    return dict(physical=physical, group_onsets=int(shock[S].sum()),
                columns=["t", "group", "rows", "quorums", "paid", "changed", "permitted"],
                segments=segments)


def adaptations(h):
    results = []
    for i in range(4):
        a, b = 2048*i, 2048*(i+1)
        weight = h.after[a:b]
        old = h.confidence[a:b]
        moved = old != weight
        crossed = (old >= 4) != (weight >= 4)
        desired = (weight >= 4) == (i%2 == 0)
        def first(values):
            return [int(v.argmax()) if v.any() else None for v in values.T]
        results.append(dict(initial=old[0].tolist(), final=weight[-1].tolist(),
                            first_move=first(moved), first_flip=first(crossed),
                            first_regime_side=first(desired),
                            transitions=crossed.sum(0).tolist(), changes=moved.sum(0).tolist(),
                            payments=h.paid[a:b].sum(0).tolist()))
    return results


def description(p, name, label, world, row):
    h = history(p, world.x)
    w = h.recipient.at("weight")
    q = row["forecast"]/BINS
    for key in ("received", "mismatch", "confidence", "permit"):
        equal(getattr(h, key), row[key], "observer reproducibility " + key)
    equal(h.recipient.at("read"), row["forecast"], "analog forecast check")
    hits = h.received
    on = world.x.astype(bool)
    extra = hits.astype(np.int64)*15
    instructor = on*(1+extra*(label != "extra_decay"))
    r = p.regions
    spikes = row["spikes"]
    equal(spikes[r["release"]], (2*(1+extra)).sum(0), "effective exposure")
    equal(spikes[r["instruction"]], instructor.sum(0), "teaching exposure")
    equal(spikes[r["received"]], hits.sum(0), "incoming duty")
    equal(row["response"], row["forecast"] >= (8 if label == "tie_high" else 9), "binary threshold")
    # Final sample is silent for the remaining seven phases. No axon fires
    # on the last tick, so all axonal receipts are in the observation interval.
    fanout = np.zeros_like(spikes)
    for ports in p.graph.inputs:
        for contact in ports:
            fanout[contact.src] += 1
    moved = h.confidence != h.after
    pairs = int(extra.sum()+on.size)
    report = dict(issued=duty(world, row, ALL), gates=grouped_exposure(h, p, world, ALL),
                  active_pairs=pairs, on_pairs=int((on*(1+extra)).sum()),
                  off_pairs=int(((~on)*(1+extra)).sum()), teacher_spikes=int(instructor.sum()),
                  release_spikes=int(spikes[r["release"]].sum()), cue_receipts=2*pairs*BINS,
                  teacher_receipts=int(instructor.sum())*BINS,
                  positive_M1=int(instructor.sum())*BINS*int(label != "no_teacher"),
                  axonal_deliveries=int(spikes@fanout), spikes=int(spikes.sum()),
                  reader_ties=int((row["forecast"][S] == 8).sum()),
                  reads_high=int(row["response"][S].sum()),
                  active_cost=int(spikes[p.estimates].sum()), admissions=int(h.paid.sum()),
                  counter_moves=int(moved.sum()), counter_clipped=int((h.paid & ~moved).sum())
                  if label != "frozen" else 0,
                  near_reference=len(row["reference_boundary"]), near_recipient=len(row["boundary"]),
                  exact_disagreement=sum(int((row[k][:, 5] != row[k][:, 6]).sum())
                                         for k in ("reference_boundary", "boundary")),
                  gaps=row["gaps"].tolist(), max_quantization=float(np.max(np.abs(w-q))),
                  min_rate=float(w.min()), max_rate=float(w.max()),
                  changes=int((np.diff(w, axis=0) != 0).sum()),
                  reader_histogram=np.bincount(row["forecast"][S].ravel(), minlength=17).tolist(),
                  shocks=shock_payment(p, h, world, name))
    if name in RARE:
        report.update(bias=bias(world.initial, q[S]), analog_bias=bias(world.initial, w[S]))
    if label in ("intact", "raw"):
        report["covariance"] = covariance(world.x, w, hits)
    if name == "alternating":
        report["adaptation"] = adaptations(h)
    return report, h
