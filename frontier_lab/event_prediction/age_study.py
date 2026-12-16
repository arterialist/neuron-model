"""Frozen exposure driver for AGE_STUDY.md. No scoring or learning in this file."""
import argparse
from dataclasses import replace
from pathlib import Path

from neuron.streams.graph import Cell, Contact
from neuron.streams.pooling import PERIOD
from .pool_audit import check
from .pool_study import design as base, record_frozen, sha, wiring, world
from .study import HERE, ROOT, write

SEEDS = (11, 23, 44, 77, 101, 131, 157, 193)
DELAYS = (0, 3, 16, 19)
INTERVALS = (1, 4, 20)
HORIZONS = (1, 4, 20, 64, 128)
LENGTH = 6272
DIRECT = ("intact", "displaced")
CONTROLS = ("fast", "slow", "half", "competition", "frozen", "no_teacher", "no_return")
CASES = {f"{k}_{d}": (k, d) for d in DELAYS for k in DIRECT}
CASES.update({k: (k, 0) for k in CONTROLS})


def design():
    cfg = base()
    cfg.update(seeds=list(SEEDS), trials=LENGTH, family=320, intervals=list(INTERVALS),
               delays=list(DELAYS), horizons=list(HORIZONS), cases=list(CASES),
               parent=cfg["protocol"], protocol=sha(HERE/"AGE_STUDY.md"))
    for key in ("formal/Paula/Timing.lean", "tests/test_age_study.py"):
        cfg["sources"][key] = sha(ROOT/key)
    return cfg


def generate(seed, name):
    return world(seed, name, family=320, rows=LENGTH)


def assemble(seed, label):
    name, delay = CASES[label]
    return wiring(seed, name, relay_depth=max(DELAYS), advice_delay=delay)


def preflight(seed):
    p, _, _ = assemble(seed, "intact_0")
    check(p.horizons == INTERVALS and len(p.relayed) == max(DELAYS), "bad timing layout")
    prev = p.gates
    for group in p.relayed:
        for src, dst in zip(prev, group, strict=True):
            check(p.graph.cells[dst] == Cell(.5) and p.graph.inputs[dst] ==
                  [Contact(src, 1., PERIOD-1, 1., (0., 0.), 0.)], "incorrect propagation")
        prev = group
    for label, (case, delay) in CASES.items():
        q, _, order = assemble(seed, label)
        check(order is None and q.advice_delay == delay and q.returns == p.returns and
              p.teacher == q.teacher and p.graph.regions == q.graph.regions, "different graph")
        active = p.relayed[delay-1] if delay else p.gates
        check(q.delivered == active, "wrong stage")
        # Build expectations from the immediate intact anatomy, independent of
        # observation. Neither the terminal count nor the final delay varies.
        for cell, (a, b) in enumerate(zip(p.graph.cells, q.graph.cells, strict=True)):
            check((replace(a, eta=0.) if case == "frozen" else a) == b, "changed dynamics")
            left, right = p.graph.inputs[cell], q.graph.inputs[cell]
            if cell in p.transmission:
                src = left[1].src-p.gates.start
                if case == "displaced":
                    src ^= 2*p.slots
                gain = 0. if case == "no_return" else left[1].weight
                left = [left[0], replace(left[1], src=active[src], weight=gain)]
            elif cell in p.gates and case in ("fast", "slow", "half", "competition"):
                if case == "competition":
                    left = [(replace(e, weight=0.) if j%3 == 0 else e) for j, e in enumerate(left)]
                else:
                    slot = (cell-p.gates.start)%p.slots
                    bias = case == "fast" or (case == "half" and slot < p.slots//2)
                    left = [replace(e, weight=float(j == 0 and bias)) for j, e in enumerate(left)]
            elif case == "no_teacher" and (cell in p.fast.plastic or cell in p.slow.plastic):
                left = [left[0], replace(left[1], mod=(0., 0.))]
            check(left == right, "unexpected projection "+label)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("operation", choices=("freeze", "record", "verify"))
    parser.add_argument("seed", type=int, nargs="?", choices=SEEDS)
    parser.add_argument("label", nargs="?", choices=CASES)
    args = parser.parse_args()
    if args.operation == "freeze":
        check(args.seed is None and args.label is None, "no selection")
        args.out.mkdir()
        for seed in SEEDS:
            preflight(seed)
        write(args.out/"freeze.json", design())
        for label in CASES:
            for seed in SEEDS:
                print(seed, label)
    else:
        check(args.seed in SEEDS and args.label in CASES, "unassigned life")
        record_frozen(args.out, args.seed, args.label, args.operation == "verify", design(),
                      assemble, generate, CASES[args.label][0] == "intact")


if __name__ == "__main__":
    main()
