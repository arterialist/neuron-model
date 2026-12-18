"""P5b acquisition, unchanged replay and raw receipts. Single numerical thread."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import resource
import tempfile
from time import monotonic, process_time
from zipfile import ZipFile

import numpy as np

from .interference_design import panels
from .interference_record import confirm, initial, observe
from .overlap_certificate import require
from .overlap_record import canonical
from .overlap_study import environment as stream_environment
from .overlap_study import ROOT, put, sha, snapshot_failure, verify


def environment():
    base = stream_environment()
    place = Path(__file__).resolve().parent
    paths = [*sorted(place.glob("interference_*.py")),
             place/"incidence.py", place/"INTERFERENCE_STUDY.md", ROOT/"uv.lock"]
    base["sources"].update({str(p.relative_to(ROOT)): sha(p) for p in paths})
    return base


def write(path, data):
    with path.open("xb") as f:
        f.write(canonical(data))


def plan(jobs):
    """Schedule identity before the first support is drawn."""
    seen, n, payments, samples = set(), 0, 0, 0
    out = []
    for p in jobs:
        require(p.tag not in seen, "duplicated panel")
        seen.add(p.tag)
        keys = list(p.keys())
        require(keys and len(keys) == len(set(keys)), "duplicated or empty trial set")
        out.append(dict(tag=p.tag, panel=vars(p), keys=keys))
        m = sum(p.payments(k) for k in keys)
        payments += m
        n += len(keys)
        samples += m + len(keys)*p.h
    return dict(panels=out, total=n, payments=payments, samples=samples)


def registered():
    require(np.__version__ == "2.4.4", "required design generator")
    jobs = tuple(panels())
    expected = plan(jobs)
    require((len(jobs), expected["total"], expected["payments"], expected["samples"]) ==
            (352, 28104, 3625208, 3812040), "registered schedule")
    return jobs


def capture(path, p, save, journal, state):
    supports = p.supports()
    state["supports"] = supports
    proto = initial(p, supports)
    archive = path/(p.tag+".zip")
    trials = []
    with ZipFile(archive, "r" if save == verify else "x") as log:
        save(log, "anatomy.json", proto[2])
        for j, key in enumerate(p.keys()):
            state.update(index=j, key=key, journal=dict(stage="tape"))
            journal.write(canonical([p.tag, j, key])+b"\n")
            journal.flush()
            x = p.tape(key)
            require(len(x) == p.h+p.payments(key), "wrong length")
            entry, blob = observe(p, supports, proto, x, state["journal"])
            state["journal"]["stage"] = "archive"
            save(log, f"{j}.npz", blob)
            entry.update(key=key, record_sha=sha256(blob).hexdigest())
            trials.append(entry)
        save(log, "trials.json", canonical(trials))
        require(len(log.namelist()) == len(trials)+2, "archive size")
    return dict(tag=p.tag, trials=len(trials), sha=sha(archive), size=archive.stat().st_size)


def run(path, replay=False, design=registered):
    start, cpu = monotonic(), process_time()
    if replay:
        logs = Path(tempfile.mkdtemp(prefix="verify-", dir=path.parent))
    else:
        path.mkdir(exist_ok=False)
        logs = path
    print("receipts", logs, flush=True)
    state = dict(replay=replay, completed=[], journal={})
    try:
        jobs = design()
        write(logs/"plan.json", plan(jobs))
        write(logs/"environment.json", environment())
        if replay:
            for k in ("plan.json", "environment.json"):
                require(sha(logs/k) == sha(path/k), "different "+k)
        with (logs/"order.jsonl").open("xb") as journal:
            for i, p in enumerate(jobs):
                state.update(panel=vars(p), index=None, key=None, supports=None, journal={})
                block = capture(path, p, verify if replay else put, journal, state)
                state["completed"].append(block)
                print(i+1, p.tag, block["sha"], flush=True)
        write(logs/"manifest.json", dict(plan=sha(logs/"plan.json"),
              execution=sha(logs/"order.jsonl"), environment=sha(logs/"environment.json"),
              blocks=state["completed"]))
        if replay:
            require(sha(logs/"manifest.json") == sha(path/"manifest.json"), "changed receipt")
        write(logs/"success.json", dict(manifest=sha(logs/"manifest.json"), replay=replay,
              wall=monotonic()-start, cpu=process_time()-cpu,
              maxrss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
        print((logs/"success.json").read_text(), flush=True)
    except BaseException as err:
        snapshot_failure(logs, state, err)
        raise
    return logs


def check_receipts(data, replay, jobs):
    require(data.resolve() != replay.resolve(), "independent execution required")
    manifest = json.loads((data/"manifest.json").read_bytes())
    for path in (data, replay):
        stamp = json.loads((path/"success.json").read_bytes())
        require(stamp["replay"] is (path == replay) and not (path/"failure.json").exists(),
                "invalid replay attribution or failed run")
        require(stamp["manifest"] == sha(path/"manifest.json") == sha(data/"manifest.json"),
                "manifest mismatch")
        for field, name in (("plan", "plan.json"), ("environment", "environment.json"),
                            ("execution", "order.jsonl")):
            require(sha(path/name) == manifest[field], "changed "+field)
    require((data/"plan.json").read_bytes() == canonical(plan(jobs)), "changed job set")
    require((data/"environment.json").read_bytes() == canonical(environment()), "wrong source")
    require({f.name for f in data.glob("*.zip")} == {p.tag+".zip" for p in jobs},
            "incorrect archive set")
    return manifest


def read_archive(data, p, block, *, verify_raw=True):
    archive = data/(p.tag+".zip")
    require(p.tag == block["tag"] and sha(archive) == block["sha"] and
            block["size"] == archive.stat().st_size, "panel receipt")
    with ZipFile(archive) as z:
        rows = json.loads(z.read("trials.json"))
        require(len(rows) == block["trials"] and len(z.namelist()) == len(rows)+2,
                "missing or extra members")
        if verify_raw:
            brain, _, anatomy, _ = initial(p, p.supports())
            verify(z, "anatomy.json", anatomy)
        for j, (k, row) in enumerate(zip(p.keys(), rows, strict=True)):
            require(canonical(k) == canonical(row["key"]), "wrong trial key")
            if verify_raw:
                blob = z.read(f"{j}.npz")
                require(sha256(blob).hexdigest() == row["record_sha"], "wrong raw record")
                confirm(brain, p.tape(k), row, blob, p)
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--verify", action="store_true")
    arg = parser.parse_args()
    run(arg.directory, replay=arg.verify)
