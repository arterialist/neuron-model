"""Do dormant dendrites postpone the last gap with irreversible learning?"""
from dataclasses import replace
from pathlib import Path
import platform
import resource
import sys
import time

import numpy as np

from neuron.streams.evidence import PERIOD, LEVELS
from neuron.streams.graph import TRACE
from .peak_study import source_manifest, unpack
from .study import SEEDS, HERE, ROOT, digest, save_graph, write
from .window_study import fixture, crossing_reference, save, CHANNELS

WIDTHS = range(3, 45)
GAPS = range(2, 42)
SIZE = 256
SCALE = 2**24


def circuit(width, gap, *, release_zero=False, frozen=False, natural=False):
    """A physical reallocation before birth. Leave all instructor signs unaltered."""
    if width not in range(3, 46) or natural and width < 34 or natural and release_zero:
        raise ValueError("unsupported wiring")
    a = fixture(gap, constant=not natural, frozen=frozen)
    g = a.graph
    for bank in a.forecast.plastic:
        for i, dst in enumerate(bank):
            contacts = g.inputs[dst]
            active, unused = contacts[0], contacts[31]
            if release_zero:
                # Same active axon as port zero, no released information or modulation.
                silent = replace(active, release=0., mod=(0., 0.))
                row = [active]+[silent]*(width-3)
            else:
                # On the constant cue fixture all but 0 are dormant. The
                # natural fixture checks silence of the extra source separately.
                row = contacts[:min(32, width-2)]+[unused]*max(0, width-34)
            g.inputs[dst] = row + contacts[-2:]
            if len(g.inputs[dst]) != width or active.src != a.forecast.relay[32*i]:
                raise ValueError("misassigned contacts")
    return a


def data(seed):
    a = np.random.default_rng(seed+49000).integers(0, 2, (SIZE, CHANNELS)).astype(bool)
    a[:8] = False
    return a


def sequence(x):
    inputs = np.zeros((len(x), CHANNELS+1), np.float32)
    inputs[:, :-1] = x
    inputs[0, -1] = 1
    return inputs


def observe(a, x, gap, width, *, expected=None, natural=False):
    src = 1 if natural else 0
    bank = a.forecast.plastic[-1 if natural else 0]
    ports = [(bank[0], p) for p in (src, width-2, width-1)]
    inp = sequence(x)
    out = a.graph.compile().run(inp, PERIOD, trace=ports)
    if not np.isfinite(out.trace).all():
        raise ValueError("nonfinite state")
    cue = unpack(out.packed, a.cues).reshape(len(x), PERIOD, CHANNELS, 32)
    if natural:
        np.testing.assert_equal(cue[:, :, :, 31].sum(), 0)
        np.testing.assert_array_equal(cue[[0, 3], 3, 0, 1], 1)
    else:
        np.testing.assert_array_equal(cue[:, 3, :, 0], 1)
    np.testing.assert_equal(cue.sum(), x.size)
    q = unpack(out.packed, a.forecast.forecast).reshape(len(x), PERIOD, CHANNELS, LEVELS)
    if q[:, np.arange(PERIOD) != 6].any():
        raise ValueError("off-phase forecast")
    if expected is not None:
        np.testing.assert_array_equal(q[:, 6], expected)
    for pop, target in ((a.on, x), (a.off, ~x)):
        times = unpack(out.packed, pop)
        np.testing.assert_array_equal(times[2::PERIOD], target)
        np.testing.assert_equal(times.sum(), target.sum())
    # Contact zero is read twice and reopened at teaching. The only
    # permitted difference in the last partial transition is the extra read.
    t = out.trace
    relay = unpack(out.packed, a.forecast.relay[src:src+1])[:, 0]
    np.testing.assert_array_equal(t[1:, 0, 9], relay[:-1])
    np.testing.assert_array_equal(t[3::PERIOD, 1, 9], x[:, 0])
    np.testing.assert_array_equal(t[3::PERIOD, 2, 9], ~x[:, 0])
    if not natural:
        arrivals = np.zeros(len(x)*PERIOD, int)
        arrivals[5::PERIOD] = 1
        arrivals[47::PERIOD] = 1
        arrivals[47-gap::PERIOD] = 1
        np.testing.assert_array_equal(t[:, 0, 9], arrivals)
        np.testing.assert_equal(relay.sum(), 3*(len(x)-1)+1+int(gap >= 3))
    return out, q[:, 6].copy(), ports


def parity(a, x, out):
    sequence_ticks = np.zeros((len(out.packed), CHANNELS+1), np.float32)
    sequence_ticks[::PERIOD] = sequence(x)
    for native in (True, False):
        ref = a.graph.reference(native=native)
        np.testing.assert_array_equal(out.spikes(), np.stack([ref.step(t) for t in sequence_ticks]))


def controls(folder):
    folder.mkdir()
    report = {}
    challenge = np.zeros((5, CHANNELS), bool)
    challenge[[0, 3], 0] = True
    for width in (43, 44, 45):
        a = circuit(width, 2, natural=True)
        y, q, ports = observe(a, challenge, 2, width, natural=True)
        parity(a, challenge, y)
        np.testing.assert_equal(q[3, 0].sum(), 4 if width <= 44 else 8)
        age = 47-int(y.trace[47, 0, 2])
        window = y.trace[47, 0, 5]
        np.testing.assert_equal(age, 44)
        np.testing.assert_equal(age <= window, width == 45)
        delta = y.trace[47, 0, 8]-y.trace[46, 0, 8]
        np.testing.assert_equal(delta*SCALE, 15 if width == 45 else -15)
        report[width] = dict(age=age, window=float(window), delta_units=int(delta*SCALE),
                    first=int(q[0, 0].sum()), return_count=int(q[3, 0].sum()),
                    graph=save_graph(folder/f"{width}.json.gz", a.graph))
        save(folder, str(width), dict(packed=y.packed, states=y.trace, ports=ports,
                                      columns=TRACE, inputs=sequence(challenge)))
    write(folder/"boundary.json", report)


def run_gap(folder, gap, samples):
    folder.mkdir()
    predictions = {s: crossing_reference(x, 0) for s, x in samples.items()}
    peaks = {s: np.maximum.accumulate(q, axis=0) for s, q in predictions.items()}
    entries, raster, selected, drive = {}, {}, {}, {}
    # Through tick 46, and even on the teaching tick for the delivered
    # release and current, the informative drive must be identical.
    for special in ("ordinary", "zero", "frozen") if gap in (33, 34) else ("ordinary",):
        for width in WIDTHS if special == "ordinary" else (33, 34, 35):
            name = f"{special}-{width}"
            fixed = special == "frozen"
            a = circuit(width, gap, frozen=fixed, release_zero=special == "zero")
            h = save_graph(folder/f"{name}.json.gz", a.graph)
            records = {}
            for seed, x in samples.items():
                z = x
                reference = peaks[seed] if gap < width else predictions[seed]
                if fixed:
                    reference = np.broadcast_to(reference[:1], reference.shape)
                out, q, ports = observe(a, z, gap, width, expected=reference)
                tr = out.trace
                # Monitor O, voltage, last firing, weights, stimuli and current.
                # The learning window itself must change with width.
                onset = tr[:48, :, [0, 1, 2, 6, 7, 9, 10, 11]]
                if seed not in drive:
                    drive[seed] = onset.copy()
                np.testing.assert_array_equal(onset, drive[seed])
                if special == "ordinary":
                    selected[seed, width] = q
                    raster[seed, width] = digest(out.packed)
                elif special == "zero":
                    np.testing.assert_equal(digest(out.packed), raster[seed, width])
                if (3 <= gap <= 41 and width == gap+1 and special == "ordinary"):
                    np.testing.assert_equal(selected[seed, gap][1, 0].sum(), 2)
                    np.testing.assert_equal(q[1, 0].sum(), 4)
                age = 47-int(tr[47, 0, 2])
                if age != gap or (age <= tr[47, 0, 5]) != (width > gap):
                    raise AssertionError("eligibility boundary")
                records[seed] = dict(packed=digest(out.packed), states=digest(tr),
                    threshold_bits=int(q.size), peak=bool(not fixed and gap < width), age=age,
                    window=float(tr[47, 0, 5]), delta_units=int((tr[47, 0, 8]-tr[46, 0, 8])*SCALE))
                anchors = np.array([0, 1, 2, 7, 8, 127, SIZE-1])
                save(folder, f"{name}-{seed}", dict(packed=out.packed, ports=ports,
                    columns=TRACE, states=tr.reshape(SIZE, PERIOD, len(ports), -1)[anchors],
                    anchors=anchors, contact_at_echo=tr[3::PERIOD, 0],
                    final=tr[-1], source_hash=digest(z)))
            entries[name] = dict(width=width, graph=h, seeds=records)
    write(folder/"cases.json", entries)


def run(path):
    path.mkdir()
    files = source_manifest()
    for p in (HERE/"PORT_PROTOCOL.md", ROOT/"formal/Paula/Ports.lean"):
        files[str(p.relative_to(ROOT))] = digest(p.read_bytes())
    write(path/"sources.json", files)
    start, cpu = time.perf_counter(), time.process_time()
    controls(path/"checks")
    inputs = {s: data(s) for s in SEEDS}
    for s, x in inputs.items():
        save(path, f"stimulus-{s}", dict(samples=x, inputs=sequence(x)))
    for gap in GAPS:
        run_gap(path/f"gap-{gap}", gap, inputs)
        print(gap, round(time.perf_counter()-start, 2), flush=True)
    write(path/"runtime.json", dict(wall=time.perf_counter()-start, cpu=time.process_time()-cpu,
          rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss, python=sys.version,
          environment=platform.platform(), numpy=np.__version__))


if __name__ == "__main__":
    run(Path(sys.argv[1]))
