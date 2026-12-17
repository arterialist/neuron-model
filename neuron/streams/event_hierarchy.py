"""Causal event sensing for a deep PAULA graph.

Input rows contain raw nonnegative hardware-bin counts. The only extra
channel in the predictive circuit triggers a single oscillator at birth.
"""
from dataclasses import dataclass

import numpy as np

from .competition import oscillator, relay
from .graph import Cell, Graph
from .hierarchy import OUTCOME, PERIOD, Circuit, wire


def fields(width):
    """Auditory quartets or four-by-four tiles of one event polarity."""
    if width == 140:
        return np.arange(width).reshape(35, 4)
    if width == 512:
        return np.arange(width).reshape(2, 4, 4, 4, 4).transpose(0, 1, 3, 2, 4).reshape(32, 16)
    raise ValueError("unsupported event geometry")


@dataclass(frozen=True)
class Forecast:
    cortex: Circuit
    sensory: range
    recent: tuple[range, ...]
    present: range
    unexpected: range
    absent: range
    mismatch: range

    @property
    def inputs(self):
        return len(self.sensory) + 1

    def exposures(self, frames, *, birth):
        """Advance one fixed period per frame. No trial or score markers."""
        x = np.asarray(frames)
        if (type(birth) is not bool or x.ndim != 2 or x.shape[1]+1 != self.inputs or len(x) == 0 or
                not np.isfinite(x).all() or (x < 0).any() or (x > 65535).any()):
            raise ValueError("need a nonempty matrix of bounded event counts")
        p = np.zeros((len(x), PERIOD, self.inputs), np.float32)
        p[:, OUTCOME, :-1] = x
        p[0, 0, -1] = float(birth)
        return p.reshape(-1, self.inputs)


def forecasting(width, layouts, seed, *, history=3, fresh, case="intact", cut=None):
    """Predict a sensory event before it reaches the receptors.

    Consecutive samples share the same sensors. A collateral carries each
    observed volley forward in time as context for subsequent predictions.
    """
    if type(history) is not int or not 1 <= history <= 8:
        raise ValueError("unsupported sensory history")
    groups = fields(width)
    k = len(groups)
    g = Graph()
    sensory = g.sensors("events", width)
    birth = g.sensors("birth", 1)[0]
    clock = oscillator(g, "sample", birth, PERIOD)
    present = g.population("fields", k, Cell(.5))
    for tile, dst in zip(groups, present, strict=True):
        for i in tile:
            g.connect(sensory[i], dst, 1.)
    recent = [relay(g, "age1", present, PERIOD-OUTCOME)]
    for age in range(2, history+1):
        recent.append(relay(g, f"age{age}", recent[-1], PERIOD))
    x = tuple(i for past in recent for i in past)
    cortex = wire(g, clock, x, present, layouts, np.eye(k, dtype=bool), seed,
                  fresh=fresh, case=case, cut=cut, observed_always=True, recognize=False)
    # Independent recipient. The coincidence detectors have no return
    # axons to any region involved in prediction or induction.
    forecast = cortex.areas[-1].early
    dt = OUTCOME - forecast.time
    unexpected = g.population("unexpected", k, Cell(1.5))
    absent = g.population("absent", k, Cell(1.5))
    mismatch = g.population("violation", k, Cell(.5))
    for i, p in enumerate(present):
        g.connect(p, unexpected[i], 1.)
        g.connect(forecast.off[i], unexpected[i], 1., delay=dt)
        g.connect(p, absent[i], -1.)
        g.connect(clock, absent[i], 1., delay=OUTCOME)
        g.connect(forecast.on[i], absent[i], 1., delay=dt)
        g.connect(unexpected[i], mismatch[i], 1.)
        g.connect(absent[i], mismatch[i], 1.)
    g.validate()
    return Forecast(cortex, sensory, tuple(recent), present, unexpected, absent, mismatch)


@dataclass(frozen=True)
class Conditioning:
    cortex: Circuit
    sensory: range
    tokens: range
    frames: int
    clock_tick: int

    def exposures(self, x, tokens, *, birth):
        """Present a recording and optionally a subsequent paired stimulus.

        Use -1 to withhold the second stimulus. No marker arrives for a gap.
        """
        x, tokens = np.asarray(x), np.asarray(tokens)
        if (type(birth) is not bool or tokens.ndim != 1 or x.shape != (len(tokens), self.frames, len(self.sensory)) or not len(x)
                or tokens.shape != (len(x),) or tokens.dtype.kind not in "iu"
                or (tokens < -1).any() or (tokens >= len(self.tokens)).any()
                or not np.isfinite(x).all() or (x < 0).any() or (x > 65535).any()):
            raise ValueError("malformed observations")
        width = len(self.cortex.graph.receptors)
        p = np.zeros((len(x), self.cortex.period, width), np.float32)
        end = self.clock_tick if self.frames > 1 else self.clock_tick+1
        p[:, end-self.frames:end, :len(self.sensory)] = x
        idx, = np.nonzero(tokens >= 0)
        p[idx, self.clock_tick+OUTCOME, len(self.sensory)+tokens[idx].astype(np.intp)] = 1.
        p[0, 0, -1] = float(birth)
        return p.reshape(-1, width)


def conditioning(width, layouts, code, seed, *, fresh, case="intact", cut=None):
    """Pair a presegmented recording with a subsequent token.

    Static 28 by 28 images are graded sensory inputs. Events occupy 50
    consecutive bins. Ten time windows reach the cortex by fixed delays.
    """
    g = Graph()
    picture = width == 784
    sensory = g.sensors("events", width, 127.5 if picture else .5)
    tokens = g.sensors("tokens", len(code))
    birth = g.sensors("birth", 1)[0]
    if picture:
        frames, anchor, period = 1, 1, PERIOD
        clock = oscillator(g, "sample", birth, period)
        x = sensory
    else:
        frames, anchor, period = 50, 50, 2*PERIOD
        clock = g.population("sample", 1, Cell(.5))[0]
        g.connect(birth, clock, 1., delay=anchor-1)
        half = relay(g, "half", (clock,), PERIOD)[0]
        g.connect(half, clock, 1., delay=PERIOD-1)
        # Match the area of the spatial field at four sensory afferents.
        if width == 512:
            groups = np.arange(width).reshape(2, 8, 2, 8, 2).transpose(0, 1, 3, 2, 4).reshape(-1, 4)
        else:
            groups = fields(width)
        # A phase gate limits the physical response to the sample. The
        # twenty contacts can deliver at most 20, with a one-tick delay.
        prior = g.population("sampling", 1, Cell(.5))[0]
        g.connect(birth, prior, 1., delay=anchor-2)
        g.connect(half, prior, 1., delay=PERIOD-2)
        x = g.population("windows", len(groups)*10, Cell(21.5))
        for j, dst in enumerate(x):
            block, idx = divmod(j, len(groups))
            for sample in range(5*block, 5*block+5):
                for channel in groups[idx]:
                    g.connect(sensory[channel], dst, 1., delay=anchor-sample-1)
            g.connect(prior, dst, 20.)
    cortex = wire(g, clock, x, tokens, layouts, code, seed, fresh=fresh, case=case,
                  cut=cut, period=period)
    return Conditioning(cortex, sensory, tokens, frames, anchor)
