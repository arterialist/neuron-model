"""P5c offline scoring. Separate the spike-only inference from truth and audits."""
import argparse
from collections import Counter
from hashlib import sha256
import io
import json
from pathlib import Path
import traceback
from zipfile import ZipFile

import numpy as np

from .incidence import measurements, recover
from .interference_study import write
from .overlap_certificate import require, same
from .overlap_record import canonical, digest
from .overlap_study import sha
from .temporal_certificate import predicted, predict_raster
from .temporal_record import anatomy, stimulation, CHUNK
from .temporal_study import authorize, registered, FILES


def emitted(p, block, archive):
    """Verify integrity, then extract spikes. The decoder cannot see the contacts."""
    b, proto, supports, priors = anatomy(p)
    keys, x, ends = stimulation(p)
    require(block["sha"] == sha(archive) and len(keys) == block["blocks"], "changed archive")
    with ZipFile(archive) as z:
        require(z.namelist() == list(FILES) and z.read(FILES[0]) == proto, "anatomy drift")
        table = json.loads(z.read(FILES[1]))
        blob = z.read(FILES[2])
    require(canonical(table["records"]) == canonical(keys) and sha256(blob).hexdigest() == block["raw"],
            "changed ledger or bytes")
    with np.load(io.BytesIO(blob), allow_pickle=False) as handle:
        raw = {k: handle[k] for k in handle.files}
    same(x, raw["tape"], "afferents")
    same(ends, raw["ends"], "tile boundaries")
    z = predicted(p, supports, priors, x)
    y, _ = predict_raster(p, b, x, z)
    same(np.packbits(y, axis=-1, bitorder="little"), raw["packed"], "all emitted cells")
    for field, name in (("weights", "values"), ("read", "drive"), ("teach", "taught"),
                        ("active", "read"), ("paid", "credit")):
        same(raw[field], z[name], "observer drift "+name)
    for a, line in zip(range(0, len(x), CHUNK), table["chunks"], strict=True):
        e = min(len(x), a+CHUNK)
        require(line[:3] == [a, e, digest(raw["packed"][a:e])], "block mismatch")
    report = np.unpackbits(raw["packed"][:, 6], axis=-1, bitorder="little")[:, b.report]
    output = np.unpackbits(raw["packed"][:, 7], axis=-1, bitorder="little")[:, b.recipient]
    same(report, raw["report"], "wrong primitive bit")
    same(output, raw["recipients"], "wrong recipient")
    same(output, output.sum(1)[:, None] > np.arange(p.width), "nonordinal count")
    hist = Counter()
    watch = sorted(set(ends[::16].tolist()+[int(ends[-1])]))
    require([row[0] for row in table["cuts"]] == watch, "missing or duplicate cut")
    for t, intact, branches in table["cuts"]:
        require(intact == output[t].sum() and len(branches) == 2 and
                branches[0][2] == report[t] and branches[1][2] == 0, "branch verification")
        hist["n"] += 1
        hist["changed"] += int(intact != branches[0][2])
        hist["active"] += int(intact > 0)
    periods = np.array(table["sustained"])
    same(periods, y[:, :, b.recipient].sum(0), "off-phase response")
    summary = dict(tag=p.tag, life=vars(p), rows=len(x), ticks=len(x)*24, tiles=len(keys),
                   cells=table["cells"], ports=table["ports"], clipped=table["clipped"],
                   margin=table["min_margin"], spikes=table["spikes"],
                   paid=table["contact_payments"], cuts=dict(hist),
                   off_phase=int(periods.sum()-periods[7].sum()),
                   higher=int(periods[:, 1:].sum()), off_low=int(periods[:, 0].sum()-periods[7, 0]),
                   primitive=digest(report), downstream=digest(output))
    return keys, ends, report, output, summary, supports, raw


def invert(r, rows):
    """Receive just the stimulus index and the final instantaneous spike count."""
    tests = [((key[0], key[1:]), value) for key, value in rows]
    complete = measurements(8, r, tests)
    try:
        return recover(8, r, complete)
    except ValueError:
        return None


def cluster_counts(p, keys, ends, report, output, supports):
    cut = np.array([1, 2] if p.r == 2 else [2, 1, 3, 4])
    signals = report[ends[:, None]+np.arange(1-p.r, 1)]
    delivered = output[ends].sum(1).astype(int)
    rows = list(zip(keys, delivered.tolist(), strict=True))
    inferred = invert(p.r, rows)
    truth = np.array([sum(k in s and all(j not in s for j in js) for s in supports)
                      for k, *js in keys])
    correct = tuple(sorted(supports))
    return dict(exact=inferred == correct, rejected=inferred is None,
                truth=canonical(correct).decode(), reconstruction=inferred,
                wrong=int((delivered != truth).sum()),
                words=int((signals != (truth[:, None] >= cut)).any(1).sum()),
                read_errors=int((signals.sum(1) != delivered).sum()),
                range=np.bincount(truth, minlength=p.r+1).tolist(),
                issued=np.bincount(delivered, minlength=p.r+1).tolist())


def contrast(p, keys, ends, report, output, supports, raw):
    """Return differences on the two matched histories. Truth is evaluated separately."""
    events = {key: int(t) for key, t in zip(keys, ends, strict=True)}
    counts = {key: int(output[t].sum()) for key, t in events.items()}
    u = Counter()
    for key, t in events.items():
        k, i, j, dose, start, order = key
        occupied = sum(all(q in s for q in (k, i, j)) for s in supports)
        require(occupied <= 1, "unexpected surviving multiplicity")
        initial = 2*start
        if order < 2:
            level = (max(initial, dose) if order == 0 else min(initial, 4-dose))
        else:
            level = min(4, initial+2*dose)
        spared = sum(k in s and i not in s and j not in s for s in supports)
        require(spared <= 1, "unexpected sham multiplicity")
        expected = occupied*level if p.family == "erase" else spared*initial
        u["word_error"] += int(not np.array_equal(report[t-3:t+1], np.arange(4) < expected))
        u["absolute_error"] += int(counts[key] != expected)
        u["read_error"] += int(counts[key] != report[t-3:t+1].sum())
        if order % 2:
            continue
        partner = (*key[:-1], order+1)
        delta = counts[key]-counts[partner]
        original = occupied*(max(initial, dose)-min(initial, 4-dose)) if not order else 0
        # Independent original difference, one row after the last original
        # write in the state ledger, before 8 erasers and 3 depletions.
        cols = [a for a, labels in enumerate(supports) if k in labels]
        if p.lesion == "rename":
            cols = [len(supports)-1-a for a in cols]
        def before(tick):
            return int(raw["weights"][tick-10, cols].sum())
        received = before(t)-before(events[partner])
        u["pre_error"] += int(received != 4*original)
        u["original_positive"] += int(original != 0)
        target = 0 if p.family == "sham" else original
        u["missed"] += int(target > 0 and delta == 0)
        u["wrong_size_or_sign"] += int(target > 0 and delta not in (0, target))
        u["reversed"] += int(target > 0 and delta < 0)
        u["same" if order else "opposed"] += 1
        u["same_error" if order else "opposed_error"] += int(delta != target)
        u["unexpected_difference"] += int(delta != 0 and target == 0)
        u["changed"] += int(target != 0)
        u["differences"] += int(delta != 0)
        u["correct_positive"] += int(delta == target and target > 0)
    return dict(u)


def sample_law(p, ends, report):
    signature = "010" if p.family == "law" else "0110"
    where = (8, 19, 24) if p.family == "law" else (10, 14, 18, 23)
    rows = np.array(where)+p.h-1
    require(len(ends) == 1 and rows[-1] == ends[0], "law window")
    word = "".join(map(str, report[rows]))
    early = "".join(map(str, report[rows-1]))
    return dict(word=word, early=early, matches=word == signature, collision=early == signature,
                timing_error=(early != "111") if p.family == "law" else None)


def diagnostic_law(p, raw):
    """Grading only. The classifier never sees signs, analog currents or credit."""
    ticks = np.array((8, 19, 24) if p.family == "law" else (10, 14, 18, 23))+p.h-1
    x = raw["tape"]
    return dict(rows=ticks.tolist(), current=raw["read"][ticks].tolist(),
                nominal="".join(map(str, x[p.h:, 3])),
                delivered="".join(map(str, x[p.h:, 0 if p.lesion == "shifted" else 3])),
                credited=raw["paid"].sum(axis=1)[p.h:].tolist(),
                teacher=raw["teach"][ticks].tolist())


def collect(actual, jobs, manifest):
    table = []
    for p, block in zip(jobs, manifest["records"], strict=True):
        keys, ends, report, output, summary, supports, raw = emitted(p, block, actual/(p.tag+".zip"))
        if p.family == "counts":
            summary["score"] = cluster_counts(p, keys, ends, report, output, supports)
        elif p.family in ("erase", "sham"):
            summary["score"] = contrast(p, keys, ends, report, output, supports, raw)
        else:
            summary["score"] = sample_law(p, ends, report)
            summary["audit"] = diagnostic_law(p, raw)
        table.append(summary)
    return table


def verify_pairs(table):
    def index(s):
        p = s["life"]
        return tuple(p[k] for k in ("family", "d", "seed", "h", "label"))
    base = {index(row): row for row in table if row["life"]["lesion"] == "intact"}
    for row in table:
        lesion = row["life"]["lesion"]
        ref = base[index(row)]
        if lesion in ("rename", "reverse_ports", "disperse", "immediate"):
            require(row["primitive"] == ref["primitive"], "wrong upstream response")
        if lesion in ("rename", "reverse_ports"):
            require(row["downstream"] == ref["downstream"] and row["score"] == ref["score"],
                    "changed responses under identity control")
        if lesion == "severed":
            require(row["spikes"] > 0 and row["cuts"]["active"] == 0, "broken report control")
        if lesion != "disperse":
            require(row["off_phase"] == 0, "off-phase receipt")


def score(data, replay, out, *, design=registered):
    out.mkdir(exist_ok=False)
    try:
        jobs = design()
        manifest = authorize(data, replay, jobs)
        rows = collect(data, jobs, manifest)
        verify_pairs(rows)
        write(out/"score.json", dict(manifest=sha(data/"manifest.json"), results=rows))
        print(sha(out/"score.json"), len(rows), flush=True)
    except BaseException:
        (out/"failure.txt").write_text(traceback.format_exc())
        raise


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("data", type=Path)
    cli.add_argument("replay", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    score(args.data, args.replay, args.output)
