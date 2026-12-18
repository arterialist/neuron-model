"""Sealed one-life recordings for P5c. Verify by complete second execution."""
import argparse
import json
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path
import resource
import secrets
import tempfile
from time import monotonic, process_time
from zipfile import ZipFile

import numpy as np

from .interference_study import environment as previous, write
from .overlap_certificate import require
from .overlap_record import canonical
from .overlap_study import ROOT, put, sha, snapshot_failure, verify
from .temporal_design import budget, cases
from .temporal_record import measure

FILES = ("graph.json", "ledger.json", "raw.npz")
BUDGET = {"counts": [104, 38688, 777920, 777400], "law": [512, 512, 15168, 12288],
          "pair": [256, 256, 7328, 5888], "erase": [48, 18432, 474624, 474380],
          "sham": [12, 4608, 133632, 133532]}


def environment():
    base = previous()
    folder = Path(__file__).parent
    paths = [*sorted(folder.glob("temporal_*.py")), folder/"saturated.py",
             folder/"binary_identification.py", folder/"TEMPORAL_STUDY.md"]
    base["sources"].update({str(f.relative_to(ROOT)): sha(f) for f in paths})
    return base


def plan(jobs):
    require(len({p.tag for p in jobs}) == len(jobs), "duplicate life")
    result = budget(jobs)
    entries = [dict(life=vars(p), key_sha=sha256(canonical(p.keys())).hexdigest()) for p in jobs]
    return dict(jobs=entries, totals=result)


def registered():
    jobs = tuple(cases())
    require(np.__version__ == "2.4.4" and budget(jobs) == BUDGET, "design version")
    return jobs


def run(data, *, replay=False, design=registered):
    mark, cpu = monotonic(), process_time()
    if not replay:
        data.mkdir(exist_ok=False)
    logs = Path(tempfile.mkdtemp(prefix="verify-", dir=data.parent)) if replay else data
    print("receipts", logs, flush=True)
    state = dict(replay=replay, completed=[], journal={})
    token = secrets.token_hex(16)
    try:
        jobs = design()
        for filename, row in (("environment.json", environment()), ("plan.json", plan(jobs))):
            write(logs/filename, row)
            if replay:
                require(sha(logs/filename) == sha(data/filename), "changed "+filename)
        with (logs/"profile.jsonl").open("xb") as log:
            for i, p in enumerate(jobs):
                state.update(life=vars(p), journal={})
                started = datetime.now(timezone.utc).isoformat()
                before = monotonic()
                spec, entries, blob = measure(p, state["journal"])
                checked = monotonic()
                archive = data/(p.tag+".zip")
                with ZipFile(archive, "r" if replay else "x") as z:
                    for name, payload in zip(FILES, (spec, entries, blob), strict=True):
                        (verify if replay else put)(z, name, payload)
                    require(z.namelist() == list(FILES), "unexpected archive inventory")
                rec = dict(tag=p.tag, sha=sha(archive), blocks=len(p.keys()), raw=sha256(blob).hexdigest())
                state["completed"].append(rec)
                receipt = dict(started=started, finished=datetime.now(timezone.utc).isoformat(),
                               token=token, replay=replay, i=i, measurement=checked-before,
                               stored=monotonic()-checked, cpu=process_time()-cpu,
                               wall=monotonic()-mark, rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                               record=rec)
                log.write(canonical(receipt)+b"\n")
                log.flush()
                if i % 50 == 0:
                    print(i, p.tag, round(receipt["wall"], 2), flush=True)
        write(logs/"manifest.json", dict(environment=sha(logs/"environment.json"),
              plan=sha(logs/"plan.json"), records=state["completed"]))
        if replay:
            require(sha(logs/"manifest.json") == sha(data/"manifest.json"), "different pass")
        write(logs/"success.json", dict(replay=replay, token=token,
              manifest=sha(logs/"manifest.json"), profile=sha(logs/"profile.jsonl")))
    except BaseException as err:
        snapshot_failure(logs, state, err)
        raise
    return logs


def authorize(data, replay, jobs):
    require(data.resolve() != replay.resolve(), "independent second pass required")
    manifests = [sha(x/"manifest.json") for x in (data, replay)]
    require(manifests[0] == manifests[1], "different life manifests")
    m = json.loads((data/"manifest.json").read_bytes())
    require(len(m["records"]) == len(jobs), "missing jobs")
    tokens = set()
    for trial, root in enumerate((data, replay)):
        stamp = json.loads((root/"success.json").read_bytes())
        require(not (root/"failure.json").exists() and stamp["replay"] is bool(trial)
                and stamp["manifest"] == manifests[0] and stamp["profile"] == sha(root/"profile.jsonl")
                and m["plan"] == sha(root/"plan.json") and m["environment"] == sha(root/"environment.json"),
                "receipt mismatch")
        tokens.add(stamp["token"])
        profile = [json.loads(line) for line in (root/"profile.jsonl").read_bytes().splitlines()]
        for i, (row, entry, p) in enumerate(zip(profile, m["records"], jobs, strict=True)):
            require(row["i"] == i and row["record"] == entry and row["replay"] is bool(trial)
                    and row["token"] == stamp["token"] and row["measurement"] > 0 and row["stored"] > 0
                    and entry["tag"] == p.tag and row["rss"] > 0, "missing executed life")
    require(len(tokens) == 2 and (data/"environment.json").read_bytes() == canonical(environment())
            and (data/"plan.json").read_bytes() == canonical(plan(jobs)), "unverified source or schedule")
    require({f.name for f in data.glob("*.zip")} == {p.tag+".zip" for p in jobs}, "wrong archives")
    return m


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("--verify", action="store_true")
    args = cli.parse_args()
    run(args.folder, replay=args.verify)
