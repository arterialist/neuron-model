"""Post-study diagnostic for P5c. Recount actual recipient spikes over an entire cycle.

No study, decoder or network imports. Use only after verification and both scoring
passes. Compare a simultaneous reader with the post hoc full-cycle observation.
"""
from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
import io
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np


def check(predicate, message):
    if not predicate:
        raise ValueError(message)


def paired(early, shifted, ends):
    """Inputs are two observed binary rasters of shape (rows, 24, cells)."""
    check(early.shape == shifted.shape and early.ndim == 3 and early.shape[1] == 24
          and early.shape[2] in (2, 4), "incompatible recordings")
    check(np.isin(early, (0, 1)).all() and np.isin(shifted, (0, 1)).all(), "malformed spikes")
    check(ends.dtype.kind in 'iu' and ends.ndim == 1 and ends.size > 0
          and 0 <= ends[0] and (ends[1:] > ends[:-1]).all() and ends[-1] == len(early)-1,
          "terminal indices")
    spatial = early[:, 7].sum(axis=-1)
    check(early.sum() == spatial.sum(), "off-phase in original")
    lower = shifted[:, :, 0].sum(axis=-1)
    remaining = shifted[:, 7].sum(axis=-1)
    wrong = spatial != remaining
    return Counter(rows=len(spatial), tiles=len(ends), higher=int(shifted[:, :, 1:].sum()),
                   single_tick_errors=int(wrong.sum()), terminal_errors=int(wrong[ends].sum()),
                   low_cycle_errors=int(np.sum(spatial != lower)),
                   off_phase=int(shifted.sum()-remaining.sum()),
                   multiple=int(np.sum(spatial[ends] > 1)),
                   multiple_wrong=int(np.sum((spatial[ends] > 1) & wrong[ends])))


def read(path, entry):
    check(sha256(path.read_bytes()).hexdigest() == entry["sha"], "raw checksum")
    with ZipFile(path) as z:
        graph = json.loads(z.read("graph.json"))
        packet = z.read("raw.npz")
        check(sha256(packet).hexdigest() == entry["raw"], "changed observations")
        with np.load(io.BytesIO(packet), allow_pickle=False) as p:
            ends = p["ends"]
            raster = p["packed"]
    width = 1 << (graph["life"]["d"]-2) if graph["life"]["family"] == "counts" else 4
    regions = graph["regions"]
    ids = [regions[f"recipient{i}"][0] for i in range(width)]
    channels = [regions["report"][0]]+ids
    fields = np.stack([((raster[:, :, i//8] >> (i % 8)) & 1) for i in channels], axis=-1)
    return graph["life"], ends, fields[:, :, 0], fields[:, :, 1:]


def summarize(root):
    data = root/"data"
    replay, = root.glob("verify-*")
    a = (root/"score1/score.json").read_bytes()
    check(a == (root/"score2/score.json").read_bytes(), "score mismatch")
    m = (data/"manifest.json").read_bytes()
    check(m == (replay/"manifest.json").read_bytes()
          and json.loads(a)["manifest"] == sha256(m).hexdigest(), "broken receipt")
    cases, result = {}, {}
    for entry in json.loads(m)["records"]:
        name = entry["tag"]
        if not name.startswith(("counts-", "erase-")) or not any(
                x in name for x in ("-4-intact-", "-4-disperse-", "-4-immediate-")):
            continue
        p, ends, report, raster = read(data/(name+".zip"), entry)
        if p["h"] != 4:
            continue
        k = p["family"], p["d"], p["seed"]
        slots = cases.setdefault(k, {})
        check(p["lesion"] not in slots, "duplicate role")
        slots[p["lesion"]] = ends, report, raster
    check(Counter(k[0] for k in cases) == {"counts": 8, "erase": 4}, "unexpected census")
    for (family, _, _), roles in cases.items():
        ends, report, raster = roles["intact"]
        for mode in ("disperse", "immediate"):
            boundary, output, receiver = roles[mode]
            check(np.array_equal(boundary, ends) and np.array_equal(output, report), "upstream difference")
            summary = result.setdefault(family+"-"+mode, Counter())
            summary.update(paired(raster, receiver, ends))
    return result


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    print(json.dumps(summarize(parser.parse_args().root), sort_keys=True, indent=2))
