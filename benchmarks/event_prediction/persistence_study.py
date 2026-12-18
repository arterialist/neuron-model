"""P4a provenance, exposure and replay. See PERSISTENCE_STUDY.md.

Freeze an empty directory, prepare immutable inputs and run both record and
verify on every line of the fixed order, including the intervention job.
Only then can the separate scoring module evaluate outcomes.
"""
import argparse
import hashlib
import json
from pathlib import Path
import platform
import sys
import time

import numpy as np

from neuron.streams.persistence import PERIOD
from . import persistence_challenge as probe
from .persistence_record import STEP, capture
from .persistence_wiring import CONDITIONS, anatomy, build, preflight, wire
from .persistence_world import END, HORIZONS, LENGTH, SEEDS, START, WORLDS, generate
from .pool_audit import check
from .pool_record import digest
from .pool_study import sha, stats, validate_record
from .study import HERE, ROOT, sources, write


def clock():
    return time.perf_counter(), time.process_time()


def read(path):
    def unique(pairs):
        out = dict(pairs)
        check(len(out) == len(pairs), "duplicate key")
        return out
    return json.loads(path.read_text(), object_pairs_hook=unique)


def design():
    files = sources()
    for item in ("neuron/streams/PERSISTENCE.md", "formal/Paula/Persistence.lean",
                 "formal/verify_persistence.py", "tests/test_persistence.py",
                 "tests/test_persistence_study.py", "pyproject.toml", "rust/Cargo.toml",
                 "rust/Cargo.lock", "neuron/__init__.py", "neuron/network_config.py",
                 "neuron/nn_core.py", "neuron/extensions/__init__.py", "neuron/extensions/graded.py",
                 "neuron/extensions/conjunctive.py"):
        files[item] = sha(ROOT/item)
    for f in (ROOT/"rust/src").glob("*.rs"):
        files[str(f.relative_to(ROOT))] = sha(f)
    return dict(seeds=list(SEEDS), trials=LENGTH, start=START, end=END, step=STEP,
                horizons=list(HORIZONS), family=410, utility=411, period=PERIOD,
                worlds=list(WORLDS), cases=list(CONDITIONS), order=list(order()),
                protocol=sha(HERE/"PERSISTENCE_STUDY.md"), sources=files,
                python=sys.version, numpy=np.__version__, machine=platform.machine(),
                platform=platform.platform())


def order():
    yield "probe"
    for case in CONDITIONS:
        for seed in SEEDS:
            yield f"{seed}-{case}"


def probe_circuits():
    return {name: hashlib.sha256(anatomy(probe.probe(name))).hexdigest()
            for name in probe.CHALLENGES}


def probe_inputs():
    records = {}
    for case, history, shift, prefix in probe.design():
        for j in (0, 1):
            frame = probe.make_input(history, j, shift, prefix)
            check(frame.dtype == np.uint8 and frame.shape == (37, 8)
                  and np.isin(frame, (0, 1)).all(), "invalid probe input")
            key = probe.key(case, history, shift, prefix, j)
            records[key] = digest(frame)
            intact = probe.key("intact", history, shift, prefix, j)
            check(records[key] == records[intact], "different treatment input")
    check(len(records) == 240 and len(set(records.values())) == 48, "assay tape identities")
    return records


def assigned(path, key, tapes):
    with np.load(path, allow_pickle=False) as packet:
        value = packet["input"]
        # digest includes dtype, full shape and all C-order bytes.
        check(digest(value) == tapes[key], "archived probe assignment " + key)


def check_probe_anatomy(folder, cfg, create):
    for name in probe.CHALLENGES:
        ident = wire(folder/f"{name}.z", probe.probe(name), create)
        check(ident == cfg["probe_circuits"][name], "changed probe anatomy")


def freeze(root):
    root.mkdir()
    stamp = design()
    graphs = {str(seed): preflight(seed) for seed in SEEDS}
    write(root/"freeze.json", dict(stamp=stamp, graphs=graphs, probe_circuits=probe_circuits()))
    for label in order():
        print(label)


def sealed(root):
    stamp = read(root/"freeze.json")
    check(stamp["stamp"] == design() and set(stamp["graphs"]) == {str(i) for i in SEEDS},
          "unfrozen source or design")
    check(stamp["probe_circuits"] == probe_circuits(), "unstamped challenge wiring")
    return stamp


def archive(path, data, create):
    if create:
        with path.open("xb") as f:
            np.savez_compressed(f, **data)
    validate_record(path, data)
    return sha(path)


def distribution(root, create=False):
    """Generate and verify the complete set once before enrollment and at scoring."""
    folder = root/"input"
    if create:
        folder.mkdir()
    records = {}
    for seed in SEEDS:
        for name in WORLDS:
            k = f"{seed}-{name}"
            d = generate(seed, name)
            file = archive(folder/f"{k}.npz", vars(d), create)
            records[k] = dict(file=file, x=digest(d.x))
        k = f"{seed}-utility"
        records[k] = archive(folder/f"{k}.npz", dict(u=probe.sample_utility(seed)), create)
    check({x.name for x in folder.iterdir()} == {k+".npz" for k in records}, "input coverage")
    body = dict(stamp=sha(root/"freeze.json"), inputs=records, probe_inputs=probe_inputs())
    if create:
        write(root/"inputs.json", body)
    check(read(root/"inputs.json") == body, "input identity")
    return records


def identity(root, label):
    return dict(label=label, stamp=sha(root/"freeze.json"), assignment=sha(root/"inputs.json"))


def paths(folder, key):
    return folder/f"{key}.npz"


def challenge_keys():
    return [probe.key(*item, j) for item in probe.design() for j in (0, 1)]


def check_evidence(first, second, label, parent, original):
    check(first["operation"] == "record" and second["operation"] == "verify" and
          first["identity"] == second["identity"] == parent and parent["label"] == label and
          second["record"] == original and first["record"] is None, "unlinked passes")
    check(first["files"] == second["files"], "different runs")
    keys = challenge_keys() if label == "probe" else list(WORLDS)
    check(len(keys) == len(set(keys)) and set(first["files"]) == set(keys), "outcome coverage")
    for receipt in first, second:
        check(set(receipt["times"]) == set(keys), "time coverage")
        for item in (*receipt["times"].values(), receipt["resources"]):
            check(item["rss_unit"] in ("bytes", "KiB") and all(
                0 < item[k] < float("inf") for k in ("maxrss", "cpu", "wall")), "resource missing")


def execute(root, label, operation):
    start = clock()
    check(operation in ("record", "verify") and label in order(), "unassigned run")
    cfg = sealed(root)
    inputs = read(root/"inputs.json")
    check(inputs["stamp"] == sha(root/"freeze.json"), "assignment mismatch")
    folder = root/label
    first = folder/"record.json"
    create = operation == "record"
    if create:
        folder.mkdir()
    check(not (folder/f"{operation}.json").exists(), "receipt already exists")
    parent = identity(root, label)
    previous = None if create else sha(first)
    times, files = {}, {}
    if label == "probe":
        check_probe_anatomy(folder, cfg, create)
        tapes = probe_inputs()
        check(tapes == inputs["probe_inputs"], "altered probe inputs")
        for case, history, shift, prefix in probe.design():
            p = probe.probe(case)
            for j in (0, 1):
                t = clock()
                k = probe.key(case, history, shift, prefix, j)
                frame = probe.make_input(history, j, shift, prefix)
                check(digest(frame) == tapes[k], "mismatched assignment")
                frame.flags.writeable = False
                measured = probe.assay(p, frame, case == "intact" and history == j == 0)
                files[k] = archive(paths(folder, k), measured, create)
                assigned(paths(folder, k), k, tapes)
                times[k] = stats(t)
    else:
        sid, case = label.split("-")
        seed = int(sid)
        p = build(seed, case)
        serialized = wire(folder/"anatomy.z", p, create)
        check(serialized == cfg["graphs"][sid][case], "unknown graph")
        parent.update(anatomy=serialized, seed=seed, case=case)
        for name in WORLDS:
            t = clock()
            k = f"{seed}-{name}"
            entry = inputs["inputs"][k]
            path = paths(root/"input", k)
            check(sha(path) == entry["file"], "wrong file")
            with np.load(path, allow_pickle=False) as stream:
                x = stream["x"]
            check(digest(x) == entry["x"], "changed sample")
            x.flags.writeable = False
            measured = capture(p, x, twin=case == "intact")
            check(measured["input_hash"] == entry["x"], "changed exposure")
            files[name] = archive(paths(folder, name), measured, create)
            times[name] = stats(t)
    result = dict(identity=parent, operation=operation, files=files, record=previous,
                  times=times, resources=stats(start))
    check(parent["assignment"] == sha(root/"inputs.json") and
          parent["stamp"] == sha(root/"freeze.json"), "stamp drift")
    if not create:
        check_evidence(read(first), result, label, parent, sha(first))
    write(folder/f"{operation}.json", result)
    print(label, operation, result["resources"], flush=True)


def validate(root):
    cfg = sealed(root)
    distribution(root)
    evidence = {}
    check({x.name for x in root.iterdir()} == {*order(), "freeze.json", "input", "inputs.json"},
          "unexpected contents")
    for label in order():
        folder = root/label
        parent = identity(root, label)
        extra = set()
        if label == "probe":
            check_probe_anatomy(folder, cfg, False)
            extra.update(f"{name}.z" for name in probe.CHALLENGES)
            tapes = probe_inputs()
            for k in tapes:
                assigned(paths(folder, k), k, tapes)
        else:
            sid, case = label.split("-")
            graph = wire(folder/"anatomy.z", build(int(sid), case), False)
            extra.add("anatomy.z")
            check(graph == cfg["graphs"][sid][case], "anatomy changed")
            parent.update(anatomy=graph, seed=int(sid), case=case)
        a, b = folder/"record.json", folder/"verify.json"
        left, right = read(a), read(b)
        check_evidence(left, right, label, parent, sha(a))
        for k, expected in left["files"].items():
            check(expected == sha(paths(folder, k)), "altered trajectory")
        check({x.name for x in folder.iterdir()} ==
              {a.name, b.name, *extra, *(k+".npz" for k in left["files"])}, "extra trajectory")
        evidence[label] = [sha(a), sha(b)]
    return evidence


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("operation", choices=("freeze", "prepare", "record", "verify"))
    parser.add_argument("label", nargs="?")
    args = parser.parse_args()
    if args.operation in ("freeze", "prepare"):
        check(args.label is None, "no selective preparation")
        if args.operation == "freeze":
            freeze(args.root)
        else:
            sealed(args.root)
            distribution(args.root, True)
    else:
        execute(args.root, args.label, args.operation)


if __name__ == "__main__":
    main()
