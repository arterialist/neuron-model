"""One anonymous table on standard input. One independent result on standard output.

Run in a clean process alongside only incidence.py and this module.
"""
import json
import sys


def answer(payload):
    from incidence import measurements, recover, check_redundancy, schedule

    r, records = payload
    if type(r) is not int or r not in (2, 4):
        raise ValueError("fan-in")
    counts = measurements(8, r, (((i, tuple(j)), c) for i, j, c in records))
    try:
        columns = recover(8, r, counts)
    except ValueError:
        return {"rejected": True}

    def check(table):
        strict = False
        try:
            restored = measurements(8, r, table.items())
            recover(8, r, restored)
        except ValueError:
            strict = True
        try:
            proposed, changes = check_redundancy(8, r, table)
        except ValueError:
            return dict(strict_rejection=strict, recovered=False, changes=[])
        return dict(strict_rejection=strict, recovered=proposed == counts, changes=changes)

    # Diagnostic copies are never substituted for original measurements.
    keys = list(schedule(8, r))
    k = next(key for key in keys if len(key[1]) == r.bit_length())
    damaged = dict(counts)
    damaged[k] = (damaged[k]+1) % (r+1)
    missing = {key: counts[key] for key in keys[r.bit_length():]}
    return dict(rejected=False, recovered=columns, corruption=check(damaged),
                erasure=check(missing))


def main():
    obj = answer(json.load(sys.stdin))
    json.dump(obj, sys.stdout, sort_keys=True, separators=(",", ":"), allow_nan=False)
