"""Design-only adapter for released discrete events. See STEINMETZ_SPLIT.md.

Files in the public inventory for every other mouse are deliberately unreachable.
The graph receives neither the metadata nor any other recording-derived statistic.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import re
import tempfile
import urllib.request

import numpy as np

VERSION = "10.6084/m9.figshare.9974357.v2"
INVENTORY = "0841d878236c0efd30d592972735d8c0e06ca6d69d0c17beaf8ca580b9d4c77d"
MICE = ("Cori", "Muller", "Moniz", "Lederberg", "Hench", "Richards", "Forssmann",
        "Radnitz", "Theiler", "Tatum")
DESIGN = MICE[:2]
N_UNITS = 64
N_BINS = 36_000
RATE = 20
META = ("clusters._phy_annotation.npy", "clusters.probes.npy", "clusters.depths.npy")
EVENTS = ("spikes.times.npy", "spikes.clusters.npy")
TIMING = ".imec.lf.timestamps.npy"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def hashed(value):
    return hashlib.sha256(value.encode()).hexdigest()


def serial(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=True, allow_nan=False, separators=(",", ":"))


@dataclass(frozen=True, order=True)
class Session:
    mouse: str
    day: str
    number: str

    def __post_init__(self):
        require(self.mouse in DESIGN, "reserved animal")
        require(re.fullmatch(r"\d{4}-\d{2}-\d{2}", self.day) and re.fullmatch(r"\d{3}", self.number),
                "invalid recording identity")

    @property
    def key(self):
        return f"{self.mouse}/{self.day}/{self.number}"

    @property
    def prefix(self):
        return f"nicklab~Subjects~{self.mouse}~{self.day}~{self.number}~alf~"


def inventory(path):
    raw = json.loads(Path(path).read_text())
    require(raw["doi"] == VERSION, "wrong release")
    rows = sorted((q["name"], q["id"], q["size"], q["computed_md5"]) for q in raw["files"])
    require(len(rows) == 2162 and hashed(serial(rows)) == INVENTORY, "inventory changed")
    animals = {name.split("~")[2] for name, *_ in rows if "~" in name}
    order = tuple(sorted(animals, key=lambda k: hashed("PAULA-ST19-v1/" + k)))
    require(order == MICE, "animal partition changed")
    allowed = {}
    for name, num, length, md5 in rows:
        if not name.startswith(tuple(f"nicklab~Subjects~{mouse}~" for mouse in DESIGN)):
            continue
        study, group, mouse, date, code, kind, part = name.split("~")
        session = Session(mouse, date, code)
        if part not in META + EVENTS and not part.endswith(TIMING):
            continue
        require(name == session.prefix + part and Path(part).name == part, "invalid part")
        row = allowed.setdefault(session, {})
        require(part not in row, "duplicate part")
        row[part] = num, length, md5
    require(len(allowed) == 6, "design coverage")
    for session, row in allowed.items():
        require(set(META + EVENTS) <= set(row) and any(k.endswith(TIMING) for k in row),
                "missing parts for " + session.key)
    return allowed


def fetch(destination, item):
    number, length, check = item
    url = f"https://ndownloader.figshare.com/files/{number}"
    require(not destination.exists(), "use a new download location")
    sha = hashlib.sha256()
    source = hashlib.md5(usedforsecurity=False)
    size = 0
    with urllib.request.urlopen(url, timeout=90) as src, destination.open("xb") as f:
        while block := src.read(2**18):
            size += len(block)
            require(size <= length, "source larger than manifest")
            source.update(block)
            sha.update(block)
            f.write(block)
    require(size == length and source.hexdigest() == check, "source hash mismatch")
    return sha.hexdigest()


def vector(x, label):
    require(x.ndim == 1 or (x.ndim == 2 and x.shape[1] == 1), "shape of " + label)
    return x.reshape(-1)


def integers(x, label):
    y = vector(x, label)
    require(y.dtype.kind in "iuf" and np.isfinite(y).all() and np.all(y == np.floor(y)),
            "non-integral " + label)
    require((y >= 0).all() and (y < 2**31).all(), "out-of-range " + label)
    return y.astype(np.int32)


def select(session, annotation, probe, depth):
    ann = integers(annotation, "annotation")
    probe = integers(probe, "probe")
    depth = vector(depth, "depth")
    require(np.isin(ann, [0, 1, 2, 3]).all() and len(ann) == len(probe) == len(depth),
            "bad unit inventory")
    eligible = np.flatnonzero(ann >= 2)
    require(len(eligible) >= N_UNITS, "insufficient clusters")
    take = sorted(eligible, key=lambda u: hashed(f"PAULA-ST19-unit-v1/{session.key}/{u}"))[:N_UNITS]
    require(np.isfinite(depth[take]).all(), "selected depth unavailable")
    ids = np.array(sorted(take, key=lambda u: (probe[u], depth[u], u)), dtype=np.int32)
    return ids, probe[ids], depth[ids]


def interval(stamps):
    require(len(stamps) > 0, "no acquisition records")
    for s in stamps:
        require(s.shape == (2, 2) and np.isfinite(s).all() and s[0, 0] == 0 and
                (s[1] > s[0]).all(), "invalid timestamp endpoints")
    first = max(0, int(np.ceil(max(t[0, 1] for t in stamps))))
    last = min(t[1, 1] for t in stamps)
    require(first + N_BINS / RATE <= last, "insufficient acquisition time")
    return first


def bin_counts(times, clusters, ids, inventory_size, origin, block=262_144):
    times, clusters = vector(times, "timestamps"), vector(clusters, "events")
    require(block > 0 and len(times) == len(clusters) and times.dtype.kind == "f",
            "unpaired timestamps")
    require(len(set(ids)) == N_UNITS and min(ids) >= 0 and max(ids) < inventory_size,
            "bad selected cluster list")
    edges = origin + np.arange(N_BINS + 1, dtype=np.float64) / RATE
    address = np.full(inventory_size, -1, np.int32)
    address[ids] = np.arange(N_UNITS)
    out = np.zeros((N_BINS, N_UNITS), np.uint32)
    require(len(times) < np.iinfo(out.dtype).max, "count overflow")
    for start in range(0, len(times), block):
        span = slice(start, start + block)
        t = times[span].astype(np.float64)
        u = integers(clusters[span], "cluster id")
        require(np.isfinite(t).all() and (u < inventory_size).all(), "invalid spike")
        j = address[u]
        take = (j >= 0) & (t >= edges[0]) & (t < edges[-1])
        idx = np.searchsorted(edges, t[take], side="right") - 1
        np.add.at(out, (idx, j[take]), 1)
    return out


def metadata(session, files):
    def read(part):
        return np.load(files[part], allow_pickle=False)
    ann, probes, depth = map(read, META)
    ids, shanks, levels = select(session, ann, probes, depth)
    stamps = [read(k) for k in sorted(files) if k.endswith(TIMING)]
    require(len(stamps) == len(np.unique(probes)), "probe coverage mismatch")
    require(all(np.isfinite(levels)), "unavailable depth")
    return dict(recording=session.key, inventory=len(ann), eligible=int((ann >= 2).sum()),
                selected=ids.tolist(), probes=shanks.tolist(), depths=levels.tolist(),
                timing=[t.tolist() for t in stamps], origin=interval(stamps))


def write(path, item):
    with path.open("x") as f:
        f.write(serial(item) + "\n")


def stage(public, root, *, events=False):
    """One new directory per stage. Event acquisition requires exact prior metadata."""
    permitted = inventory(public)
    folder = root / ("events" if events else "preflight")
    folder.mkdir(parents=True, exist_ok=False)
    ledger = {}
    for session, specs in sorted(permitted.items()):
        place = folder / session.key
        place.mkdir(parents=True, exist_ok=False)
        base = root / "preflight" / session.key
        print(session.key, folder.name, flush=True)
        paths, hashes = {}, {}
        for part, item in specs.items():
            if part in EVENTS:
                continue
            p = base / part
            if events:
                with p.open("rb") as f:
                    require(hashlib.file_digest(f, "md5").hexdigest() == item[2],
                            "metadata drift")
                hashes[part] = digest(p)
            else:
                hashes[part] = fetch(p, item)
            paths[part] = p
        meta = metadata(session, paths)
        record = dict(metadata=meta, source=hashes, inventory=INVENTORY)
        if events:
            prior = base / "record.json"
            require((root / "preflight/manifest.json").is_file() and
                    json.loads(prior.read_text()) == record and
                    json.loads((root / "preflight/manifest.json").read_text())[session.key] == digest(prior),
                    "metadata preflight mismatch")
            with tempfile.TemporaryDirectory(dir=place) as temp:
                times, clusters = (Path(temp) / k for k in EVENTS)
                for p in (times, clusters):
                    hashes[p.name] = fetch(p, specs[p.name])
                counts = bin_counts(np.load(times, mmap_mode="r", allow_pickle=False),
                                    np.load(clusters, mmap_mode="r", allow_pickle=False),
                                    np.array(meta["selected"]), meta["inventory"], meta["origin"])
            path = place / "counts.npz"
            with path.open("xb") as f:
                np.savez_compressed(f, counts=counts)
            record["counts"] = digest(path)
        output = place / "record.json"
        write(output, record)
        ledger[session.key] = digest(output)
    write(folder / "manifest.json", ledger)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("inventory", type=Path)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--events", action="store_true", help="after successful metadata preflight")
    args = parser.parse_args()
    stage(args.inventory, args.directory, events=args.events)
