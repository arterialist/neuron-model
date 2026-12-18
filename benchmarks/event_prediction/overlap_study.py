"""One frozen CPU process per P5a pass. Run as a module from neuron-model."""
import argparse
from hashlib import sha256
import io
import json
from pathlib import Path
import platform
import tempfile
import traceback
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED

import numpy as np

from neuron import _paula_rust
from .overlap_certificate import require, same
from .overlap_probes import jobs
from .overlap_record import canonical, digest, initial, observe

ROOT = Path(__file__).resolve().parents[2]


def sha(path):
    with path.open("rb") as f:
        h = sha256()
        while data := f.read(1024*1024):
            h.update(data)
        return h.hexdigest()


def environment():
    paths = [ROOT/"RESEARCH_PROTOCOL.md", Path(_paula_rust.__file__).resolve(),
             *sorted((ROOT/"neuron"/"streams").glob("*.py")),
             ROOT/"neuron/neuron.py", ROOT/"neuron/network.py",
             *sorted(Path(__file__).parent.glob("overlap_*.py")),
             Path(__file__).with_name("OVERLAP_STUDY.md")]
    return dict(sources={str(path.relative_to(ROOT)): sha(path) for path in paths},
                python=platform.python_version(), platform=platform.platform(),
                numpy=np.__version__)


def put(log, name, data):
    info = ZipInfo(name)
    info.compress_type = ZIP_DEFLATED
    log.writestr(info, data)


def verify(log, name, data):
    require(log.read(name) == data, "replay mismatch "+name)


def snapshot_failure(logs, state, err):
    raw = state["journal"]
    extra = raw.get("acute", {})
    arrays = {k: v for k, v in raw.items() if isinstance(v, np.ndarray)}
    details = {k: v for k, v in state.items() if k != "journal"}
    details.update(stage=raw.get("stage", "dispatch"), error=repr(err),
                   traceback=traceback.format_exc(), arrays=list(arrays), cuts=list(extra))
    with (logs/"failure.json").open("x") as f:
        json.dump(details, f, default=str, indent=2)
    with (logs/"failure.npz").open("xb") as f:
        np.savez_compressed(f, **arrays, **extra)


def run(path, *, replay=False, experiments=jobs):
    if not replay:
        path.mkdir(exist_ok=False)
    logs = Path(tempfile.mkdtemp(prefix="replay-", dir=path.parent)) if replay else path
    print("audit path", logs, flush=True)
    state = dict(replay=replay, setup=environment(), completed=[], journal={})
    with (logs/"environment.json").open("xb") as f:
        f.write(canonical(state["setup"]))
    try:
        with (logs/"order.jsonl").open("x") as plan:
            _run(path, state, plan, experiments)
        with (logs/"success.txt").open("x") as f:
            f.write(sha(path/"manifest.json")+"\n")
    except BaseException as err:
        snapshot_failure(logs, state, err)
        raise
    return logs


def _run(path, state, plan, experiments):
    replay = state["replay"]
    manifest = {"environment": state["setup"], "blocks": state["completed"]}
    for tag, probes in experiments():
        state.update(tag=tag, journal={}, index=None, probe=None)
        archive = path/(tag+".zip")
        entries, anatomy, checked = [], set(), set()
        with ZipFile(archive, "r" if replay else "x") as log:
            save = verify if replay else put
            for j, probe in enumerate(probes):
                state.update(index=j, probe=vars(probe), journal=dict(stage="anatomy"))
                plan.write(json.dumps([tag, j, probe.key, probe.params], default=str)+"\n")
                plan.flush()
                name = "-".join(map(str, probe.params))
                if name not in anatomy:
                    save(log, name+".json", initial(probe.params)[2])
                    anatomy.add(name)
                alternative = probe.key[0] not in checked
                trial, record = observe(probe, alternative=alternative, journal=state["journal"])
                checked.add(probe.key[0])
                state["journal"]["stage"] = "archive"
                trial["record_sha"] = sha256(record).hexdigest()
                save(log, f"{j}.npz", record)
                entries.append(trial)
            save(log, "trials.json", canonical(entries))
            require(len(log.namelist()) == 1+len(anatomy)+len(entries), "extra archive members")
        block = dict(tag=tag, trials=len(entries), sha=sha(archive), size=archive.stat().st_size)
        manifest["blocks"].append(block)
        print(tag, len(entries), block["sha"], flush=True)
    meta = path/"manifest.json"
    if replay:
        require(meta.read_bytes() == canonical(manifest), "changed source or data")
    else:
        with meta.open("xb") as f:
            f.write(canonical(manifest))
    print("manifest", sha(meta), flush=True)


def load(path, *, experiments=jobs):
    manifest = json.loads((path/"manifest.json").read_bytes())
    require(manifest["environment"] == environment(), "unfrozen environment")
    for (tag, probes), block in zip(experiments(), manifest["blocks"], strict=True):
        archive = path/(tag+".zip")
        require(tag == block["tag"] and sha(archive) == block["sha"], "block receipt")
        with ZipFile(archive) as z:
            trials = json.loads(z.read("trials.json"))
            require(len(trials) == block["trials"], "incomplete block")
            for j, (probe, row) in enumerate(zip(probes, trials, strict=True)):
                require(tuple(row["key"]) == probe.key and tuple(row["params"]) == probe.params,
                        "unknown trial")
                blob = z.read(f"{j}.npz")
                require(sha256(blob).hexdigest() == row["record_sha"], "record receipt")
                proto = initial(probe.params)
                verify(z, "-".join(map(str, probe.params))+".json", proto[2])
                n = probe.end
                with np.load(io.BytesIO(blob), allow_pickle=False) as a:
                    x = a["frames"]
                    same(x[:, :4], probe.tape(), "stimuli")
                    same(x[:, 4], np.arange(len(x)) == 0, "birth")
                    same(a["query"], probe.query, "query branch order")
                    markers = {0, min(n, probe.h), max(0, n-1), *range(n, len(x))}
                    if probe.key[0] == "timing":
                        markers.add(probe.h+1)
                    same(a["keep"], sorted(markers), "excerpt coverage")
                    require(a["wave"].shape == (len(markers), 24, 8, 12), "wave coverage")
                    packed = a["raster"]
                    require(digest(packed) == row["raster_sha"] and digest(x) == row["input_sha"],
                            "ordered digest")
                    p = proto[0]
                    out = np.unpackbits(packed[n:, 6:8], axis=-1, bitorder="little")
                    same(out[:, 0, p.report].sum(1), row["measured"], "issued fraction")
                    same(out[:, 1, [p.above_half, p.high]], row["decisions"], "decisions")
                yield probe, row


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    run(args.directory, replay=args.verify)
