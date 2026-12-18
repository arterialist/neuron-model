"""P5b one-way export and isolated inversion. No wiring comparison here."""
import argparse
import json
from pathlib import Path
from shutil import copyfile
import subprocess
import sys
from tempfile import TemporaryDirectory

from .interference_study import registered, check_receipts, read_archive, sha, write
from .overlap_certificate import require
from .overlap_record import canonical


def anonymous(p, rows):
    return [p.r, [[r["key"][0], r["key"][1:], r["measured"]] for r in rows]]


def export(data, replay, out, design=registered):
    jobs = design()
    manifest = check_receipts(data, replay, jobs)
    out.mkdir(exist_ok=False)
    transfers = []
    for p, block in zip(jobs, manifest["blocks"], strict=True):
        if p.family == "invert":
            rows = read_archive(data, p, block, verify_raw=False)
            transfers.append(anonymous(p, rows))
    write(out/"observed.json", transfers)
    receipt = dict(manifest=sha(data/"manifest.json"), observed=sha(out/"observed.json"),
                   tables=len(transfers))
    write(out/"export.json", receipt)
    print("measurement receipt", receipt, flush=True)


def isolated(tables):
    """Reset interpreter, temp directory and all Python bindings for each table."""
    base = Path(__file__).resolve().parent
    for table in tables:
        with TemporaryDirectory() as place:
            for name in ("incidence.py", "interference_blind.py"):
                copyfile(base/name, Path(place)/name)
            code = "import sys; sys.path.insert(0, '.'); import interference_blind as b; b.main()"
            response = subprocess.run([sys.executable, "-B", "-I", "-S", "-c", code],
                                      cwd=place, env={}, input=canonical(table),
                                      stdout=subprocess.PIPE, check=True)
            yield json.loads(response.stdout)


def invert(folder):
    raw = folder/"observed.json"
    export = json.loads((folder/"export.json").read_bytes())
    require(sha(raw) == export["observed"], "altered export")
    tables = json.loads(raw.read_bytes())
    require(len(tables) == export["tables"], "missing table")
    write(folder/"inferred.json", list(isolated(tables)))
    stamp = dict(export=sha(folder/"export.json"), inferred=sha(folder/"inferred.json"))
    write(folder/"inversion.json", stamp)
    print("inversion receipt", stamp, flush=True)


def results(folder, data):
    original = json.loads((folder/"export.json").read_bytes())
    responses = json.loads((folder/"inversion.json").read_bytes())
    require(sha(data/"manifest.json") == original["manifest"] and
            sha(folder/"observed.json") == original["observed"] and
            sha(folder/"export.json") == responses["export"] and
            sha(folder/"inferred.json") == responses["inferred"], "changed inversion receipts")
    return iter(zip(json.loads((folder/"observed.json").read_bytes()),
                    json.loads((folder/"inferred.json").read_bytes()), strict=True))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--export", type=Path, nargs=2, metavar=("DATA", "REPLAY"))
    args = parser.parse_args()
    if args.export is None:
        invert(args.folder)
    else:
        export(*args.export, args.folder)
