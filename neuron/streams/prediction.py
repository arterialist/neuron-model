"""Predictive doublets on the original reward_hebb graph.

An active cue drives one presynaptic relay twice via different dendrites.
Its early release evokes a forecast. Its late release coincides with any
modulator released one tick earlier by a teaching cell.
The same synapse carries both events. A delayed inhibitory collateral
prevents late activity from reaching downstream forecast consumers.
"""
from dataclasses import dataclass
import math

import numpy as np

from .graph import Graph, Cell


@dataclass(frozen=True)
class Predictor:
    relay: range
    plastic: tuple[range, ...]
    forecast: range


def compensated_decay(eta: float, reads: int = 1) -> float:
    """Choose rho so (1-eta*rho)**(reads+1) = 1-eta."""
    if not 0 < eta <= 1 or reads < 1:
        raise ValueError("need 0 < eta <= 1 and one or more reads")
    if eta == 1:
        return 1.0
    return -math.expm1(math.log1p(-eta) / (reads + 1)) / eta


def doublets(graph: Graph, name: str, contexts, targets, *, bins=8, lag=7,
             eta=31 / 256, rho=None, reads=1, frozen=False, drop_echo=False,
             drop_teaching=False):
    """One exclusive cue population per target, firing lag ticks before the target spike.

    Each context lists all cells that may signal that channel. Exactly one cue
    per channel can fire at a time. Its relay repeats after lag-1 ticks.
    The instructive target carries sensory spikes, directly or via a relay.
    """
    if bins < 1 or not 3 <= lag <= 62 or len(targets) != len(contexts):
        raise ValueError("invalid predictor geometry")
    if not isinstance(reads, int) or not 1 <= reads < lag or not 0 < eta <= 1:
        raise ValueError("invalid number of reads or learning rate")
    if rho is None:
        rho = compensated_decay(eta, reads)
    if not 0 <= eta * rho <= 1:
        raise ValueError("read retention must lie in [0, 1]")
    channels = len(targets)
    relay = graph.population(name + ".relay", sum(map(len, contexts)), Cell(0.5))
    # The small constitutive conductance on a cue port ensures the same
    # relay will drive a teaching spike even when the learned weight is zero.
    floor = 1 / 16
    plastic = []
    for j in range(bins):
        threshold = (j + 0.5) / bins
        spec = Cell(floor + threshold, eta=0.0 if frozen else eta,
                    rho=rho, teaching_drop=threshold + floor / 2)
        plastic.append(graph.population(f"{name}.quantile{j}", channels, spec))
    forecast = graph.population(name + ".forecast", bins * channels, Cell(0.5))
    at = iter(relay)
    for ch, (cues, target) in enumerate(zip(contexts, targets, strict=True)):
        if not cues:
            raise ValueError("empty context population")
        for cue in cues:
            pre = next(at)
            for d in range(reads):
                graph.connect(cue, pre, 1.0, delay=d)
            graph.connect(cue, pre, 0.0 if drop_echo else 1.0, delay=lag - 1)
            for j, bank in enumerate(plastic):
                graph.connect(pre, bank[ch], 0.0, mod=(1.0, 0.0), fixed=floor)
                # Only the first read is visible to the consumer.
                for d in range(1, reads):
                    graph.connect(cue, forecast[ch * bins + j], -2.0, delay=d + 2)
                # Early pulse reaches output after three ticks. The late
                # pulse (at cue + lag + 2) meets this inhibitory collateral.
                graph.connect(cue, forecast[ch * bins + j], -2.0, delay=lag + 1)
        for j, bank in enumerate(plastic):
            graph.connect(target, bank[ch], 0.0, release=0.0,
                          mod=(0.0, 0.0 if drop_teaching else 1.0))
            graph.connect(bank[ch], forecast[ch * bins + j], 1.0)
    return Predictor(relay, tuple(plastic), forecast)


def temporal_graph(channels, *, period=8, history=2, bins=8, teaching_shift=0,
                   teaching_delay=0, **params):
    """Binary channel prediction with a fixed receptor clock and no host phases.

    After birth, the sampler's recurrent spike supplies a bias every period.
    Signed immediate/delayed afferents implement selective ON, OFF, sustained
    and quiet responses. Shorter histories omit one or both contrast inputs.
    The shift and delay apply to the teaching projection only, at graph
    construction, for specificity and timing controls.
    """
    if history not in (0, 1, 2) or not 6 <= period <= 62:
        raise ValueError("unsupported temporal context")
    graph = Graph()
    y = graph.sensors("afferent", channels)
    birth = graph.sensors("birth", 1)[0]
    # Start the recurrent sampler at tick 1, coincident with first afferent arrival.
    clock = graph.population("sampler", 1, Cell(0.5))[0]
    graph.connect(birth, clock, 1)
    graph.connect(clock, clock, 1, delay=period - 1)
    # Align both signs of the context with the same sampling pulse.
    pairs = graph.population("temporal", (2**history) * channels,
                             Cell(max(0.5, history - 0.5)))
    contexts = []
    for ch, aff in enumerate(y):
        cues = pairs[ch * 2**history:(ch + 1) * 2**history]
        for code, cell in enumerate(cues):
            graph.connect(clock, cell, max(1, history) - code.bit_count())
            for i in range(history):
                graph.connect(aff, cell, 1 if (code >> i) & 1 else -1, delay=1 + i * period)
        contexts.append(cues)
    # Context t+2, read t+4, forecast t+5. A delayed afferent copy
    # supplies the teaching modulator at t+period+2.
    teacher = graph.population("teaching", channels, Cell(0.5))
    for ch, teach in enumerate(teacher):
        graph.connect(y[(ch + teaching_shift) % channels], teach, 1, delay=teaching_delay)
    pc = doublets(graph, "prediction", contexts, teacher, bins=bins, lag=period - 1, **params)
    return graph, pc


class TemporalStream:
    """Fixed-frequency, binary afferents. No channel for extra drive or extra births."""

    def __init__(self, channels, *, period=8, **params):
        self.graph, self.predictor = temporal_graph(channels, period=period, **params)
        self._engine = self.graph.compile()
        self._period = period
        self._channels = channels

    @property
    def tick(self):
        return self._engine.tick

    def run(self, samples, *, trace=()):
        if (samples.ndim != 2 or samples.shape[1] != self._channels or
                not np.all((samples == 0) | (samples == 1))):
            raise ValueError("expected a matrix of binary sensory events")
        x = np.zeros((len(samples), self._channels + 1), dtype=np.float32)
        x[:, :-1] = samples
        if self.tick == 0 and len(x):
            x[0, -1] = 1
        return self._engine.run(x, self._period, trace=trace)
