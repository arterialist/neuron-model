"""P4a anatomy, isolation and canonical serialization, independent of observations."""
from dataclasses import astuple, replace
import hashlib
import json
import zlib

import numpy as np

from neuron.streams.persistence import CASES, PERIOD, persistence
from .pool_audit import check, groups

CONDITIONS = (
    "intact", "displaced", "delayed", "rotated", "count", "raw", "consecutive",
    "inverted", "mandatory", "always", "no_counter", "extra_decay", "no_teacher",
    "frozen", "tie_high",
)


def build(seed, condition):
    check(condition in CONDITIONS, "unknown arm")
    donors, address = groups(np.repeat([0, 1], 8), seed)
    if condition == "displaced":
        address = tuple(i ^ 2 for i in address)
    for ch, i in enumerate(address):
        check(all((k//8 == ch//8) != (condition == "displaced") for k in donors[i]),
              "wrong field")
    return persistence(donors, address, case="intact" if condition == "displaced" else condition)


def expected(p, label, cell):
    """Change only the specified contact or cell fields of an intact anatomy."""
    r = p.regions
    spec = p.graph.cells[cell]
    row = p.graph.inputs[cell].copy()
    if label == "frozen":
        spec = replace(spec, eta=0.)
    if cell in r["response"] and label == "tie_high":
        spec = replace(spec, threshold=7.5)
    if cell in r["unexpected_on"] or cell in r["unexpected_off"]:
        if label == "rotated":
            ch = row[0].src-r["sensor"].start
            group, = [g for g in p.donors if ch in g]
            target = group[(group.index(ch)+1)%4]
            row[1] = replace(row[1], src=r["prediction"][target])
        if label == "count":
            row[1] = replace(row[1], weight=0.)
    if cell in r["query"] and label == "no_counter":
        row[1] = replace(row[1], weight=0.)
    if cell in r["permission"]:
        if label == "consecutive":
            row[0] = replace(row[0], weight=1., src=row[1].src, delay=PERIOD)
            row[2] = replace(row[2], weight=0.)
        bias = {"raw": [0, 2, 0], "always": [2, 0, 0], "inverted": [0, 2, -1],
                "mandatory": [0, 0, 0]}
        if label in bias:
            row = [replace(e, weight=float(w)) for e, w in zip(row, bias[label], strict=True)]
    if cell in r["received"]:
        if label == "delayed":
            row[0] = replace(row[0], delay=PERIOD)
        if label == "displaced":
            src = row[0].src - r["permission"].start
            row[0] = replace(row[0], src=r["permission"][src ^ 2])
    if cell in r["instruction"] and label == "extra_decay":
        row = [replace(e, weight=0.) if e.src in r["received"] else e for e in row]
    if cell in p.estimates and label == "no_teacher":
        row[1] = replace(row[1], mod=(0., 0.))
    return spec, row


def validate(p, q, label):
    a, b = p.graph, q.graph
    b.validate()
    for key in ("estimates", "donors", "projections", "admissions", "teachers", "regions"):
        check(getattr(q, key) == getattr(p, key), "anatomy mismatch " + key)
    check(len(a.cells) == len(b.cells) == 735 and len(b.inputs) == 735 and
          a.receptors == b.receptors and sum(map(len, b.inputs)) == 2673, "changed dimensions")
    check(q.case == ("intact" if label == "displaced" else label) and
          q.routes == tuple(k ^ (2 if label == "displaced" else 0) for k in p.routes),
          "misidentified case")
    changed = False
    for i, cell in enumerate(b.cells):
        target, row = expected(p, label, i)
        check(cell == target and row == b.inputs[i], f"{label} altered cell or port {i}")
        changed |= cell != a.cells[i] or row != a.inputs[i]
    check(changed == (label != "intact"), "inert intervention")


def anatomy(p):
    g = p.graph
    data = dict(case=p.case, period=PERIOD, receptors=g.receptors, routes=p.routes,
                donors=p.donors, cuts=p.projections, teachers=p.teachers, admissions=p.admissions,
                regions=[(k, v.start, v.stop) for k, v in g.regions.items()],
                cell_fields=list(g.cells[0].__dataclass_fields__),
                port_fields=["src", "weight", "delay", "release", "mod", "fixed"],
                cells=[astuple(v) for v in g.cells],
                inputs=[[astuple(e) for e in row] for row in g.inputs])
    return json.dumps(data, separators=(",", ":"), allow_nan=False).encode()


def wire(path, p, create):
    body = anatomy(p)
    if create:
        with path.open("xb") as f:
            f.write(zlib.compress(body))
    check(zlib.decompress(path.read_bytes()) == body, "anatomy archive changed")
    return hashlib.sha256(body).hexdigest()


def preflight(seed):
    check(set(CONDITIONS) == {"displaced", *CASES}, "case coverage")
    p = build(seed, "intact")
    ids = {}
    for label in CONDITIONS:
        q = build(seed, label)
        validate(p, q, label)
        ids[label] = hashlib.sha256(anatomy(q)).hexdigest()
    check(len(set(ids.values())) == len(CONDITIONS), "duplicate")
    return ids
