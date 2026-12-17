"""Static wiring for a restricted domain of the original PAULA connectome.

No region callbacks or host-side updates. A receptor has one sensory port.
Axons take one tick, dendrites take an additional 0..63 ticks. Release is
fixed (no retrograde learning), modulation has two channels, and cells use
the reference reward_hebb rule with explicitly bounded input weights.
"""
from dataclasses import dataclass
import math

import numpy as np

from neuron.network import NeuronNetwork
from neuron.neuron import Neuron, NeuronParameters


@dataclass(frozen=True, slots=True)
class Cell:
    threshold: float
    eta: float = 0.0
    rho: float = 0.0
    teaching_drop: float = 0.0
    refractory: int = 1
    tau: float = 1.0
    gamma: tuple[float, float] = (0.0, 0.0)
    threshold_rise: float = 0.0
    window_mod: float = 0.0


@dataclass(frozen=True, slots=True)
class Contact:
    src: int
    weight: float
    delay: int
    release: float
    mod: tuple[float, float]
    fixed: float


class Graph:
    """Append-only anatomical graph. Cell IDs are assigned in population order."""

    def __init__(self):
        self.regions: dict[str, range] = {}
        self.cells: list[Cell] = []
        self.inputs: list[list[Contact]] = []
        self.receptors: list[int] = []

    def population(self, name: str, size: int, spec: Cell) -> range:
        if name in self.regions or size < 1:
            raise ValueError(f"invalid population {name} of size {size}")
        if not all(math.isfinite(v) and abs(v) <= 1e15 for v in (spec.threshold, spec.eta, spec.rho,
                spec.teaching_drop, spec.tau, *spec.gamma, spec.threshold_rise, spec.window_mod)):
            raise ValueError("nonfinite cell parameter")
        if (spec.threshold <= 0 or spec.tau < 1 or not 1 <= spec.refractory <= 1_000_000 or
                not isinstance(spec.refractory, int) or spec.eta < 0 or spec.rho < 0 or
                len(spec.gamma) != 2 or any(v < 0 or v > 1 for v in spec.gamma)):
            raise ValueError("cell parameters outside the supported domain")
        ids = range(len(self.cells), len(self.cells) + size)
        self.regions[name] = ids
        self.cells.extend([spec] * size)
        self.inputs.extend([] for _ in ids)
        return ids

    def sensors(self, name: str, size: int, threshold: float = 0.5) -> range:
        ids = self.population(name, size, Cell(threshold))
        self.receptors.extend(ids)
        return ids

    def connect(self, src: int, dst: int, weight: float, *, delay: int = 0,
                release: float = 1.0, mod=(0.0, 0.0), fixed: float = 0.0) -> int:
        if not (0 <= src < len(self.cells) and 0 <= dst < len(self.cells)):
            raise IndexError("unknown endpoint")
        if not isinstance(delay, int) or not 0 <= delay < 64:
            raise ValueError("unsupported dendritic delay")
        if not all(math.isfinite(x) for x in (weight, release, *mod, fixed)):
            raise ValueError("nonfinite contact")
        if not -100 <= weight <= 100 or release < 0 or len(mod) != 2 or abs(fixed) > 1e15 or any(
                abs(v) > float(np.finfo(np.float32).max) for v in (release, *mod)):
            raise ValueError("unsupported contact")
        if self.cells[dst].eta and not 0 <= weight <= 1:
            raise ValueError("plastic weights must start in [0, 1]")
        syn = len(self.inputs[dst])
        self.inputs[dst].append(Contact(src, weight, delay, release, tuple(mod), fixed))
        return syn

    def validate(self):
        if not self.cells or not self.receptors:
            raise ValueError("missing neural population or sensory input")
        ports = set(self.receptors)
        for i, incoming in enumerate(self.inputs):
            if bool(incoming) == (i in ports):
                raise ValueError(f"cell {i} requires exclusively sensory or synaptic inputs")
            if len(incoming) >= 4096:
                raise ValueError("fan-in exceeds the reference ID budget")

            if i in ports and self.cells[i] != Cell(self.cells[i].threshold):
                raise ValueError("receptor must use sensory defaults")
        terms = [set() for _ in self.cells]
        for contacts in self.inputs:
            for edge in contacts:
                terms[edge.src].add((edge.release, edge.mod))
        if any(len(keys) + max(2, len(self.inputs[i])) > 4096 for i, keys in enumerate(terms)):
            raise ValueError("overlapping axon and dendrite IDs")

    def compile(self):
        """Materialize a sparse, single-clock executable. No mutable neuron hooks."""
        from neuron._paula_rust import StreamKernel

        self.validate()
        params = [(p.threshold, p.eta, p.rho, p.teaching_drop, p.refractory, p.tau,
                   p.gamma, p.threshold_rise) for p in self.cells]
        inputs = [[(e.src, e.weight, e.delay, e.release, e.mod, e.fixed) for e in contacts]
                  for contacts in self.inputs]
        gains = [p.window_mod for p in self.cells]
        options = dict(window_mod=gains) if any(gains) else {}
        kernel = StreamKernel(params, inputs, self.receptors, **options)
        return Stream(kernel, len(self.receptors), len(self.cells))

    def reference(self, *, native=False):
        """Materialize a single original NeuronNetwork, optionally accelerated by NetworkCore."""
        self.validate()
        sim = NeuronNetwork(0, 0) if native else _PythonNetwork(0, 0)
        top = sim.network
        top.num_neurons = len(self.cells)
        terms: dict[tuple, int] = {}
        next_term = [4095] * len(self.cells)
        # The reference constructors draw random defaults. Replace all of them
        # explicitly and leave the caller's NumPy RNG unchanged.
        rng = np.random.get_state()
        try:
            for i, spec in enumerate(self.cells):
                p = NeuronParameters(
                    num_inputs=max(2, len(self.inputs[i])), c=spec.refractory,
                    lambda_param=spec.tau, p=1.0, r_base=spec.threshold, b_base=spec.threshold,
                    delta_decay=1.0, beta_avg=0.875, gamma=np.array(spec.gamma, dtype=float),
                    w_r=np.array([spec.threshold_rise, -spec.teaching_drop]),
                    w_b=np.array([spec.threshold_rise, -spec.teaching_drop]), w_tref=np.array([spec.window_mod, 0.]),
                    plasticity_mode="reward_hebb", eta_post=spec.eta, rh_decay=spec.rho,
                    nm_plasticity_kappa=1.0, eta_retro=0.0, weight_baseline=0.0,
                    w_min=0.0 if spec.eta else -100.0, w_max=1.0 if spec.eta else 100.0,
                )
                n = Neuron(i, p, log_level="CRITICAL", ablation="retrograde_disabled")
                n.t_last_fire = -1_000_000.0
                top.neurons[i] = n
                for s in range(p.num_inputs):
                    edge = self.inputs[i][s] if s < len(self.inputs[i]) else None
                    n.add_synapse(s, edge.delay if edge else 0)
                    u = n.postsynaptic_points[s].u_i
                    # A Python float and a NumPy float32 otherwise multiply in
                    # single precision on NumPy 2, unlike NetworkCore.
                    u.info = np.float64(edge.weight if edge else 0.)
                    u.plast = np.float64(edge.fixed if edge else 0.)
                    u.adapt = np.ones(2)
            for i in self.receptors:
                n = top.neurons[i]
                n.postsynaptic_points[0].u_i.info = 1.0
                top.free_synapses.append((i, 0))
                top.set_external_input((i, 0), 0.0)
            for i, contacts in enumerate(self.inputs):
                for s, edge in enumerate(contacts):
                    src = top.neurons[edge.src]
                    key = (edge.src, edge.release, edge.mod)
                    if key not in terms:
                        t = next_term[edge.src]
                        if t < src.params.num_inputs:
                            raise ValueError("overlapping axon and dendrite IDs")
                        terms[key] = t
                        next_term[edge.src] -= 1
                        src.add_axon_terminal(t, 1)
                        term = src.presynaptic_points[t]
                        term.u_i_retro = 0.0
                        term.u_o.info = edge.release
                        term.u_o.mod = np.array(edge.mod, dtype=float)
                    top.connections.append((edge.src, terms[key], i, s))
        finally:
            np.random.set_state(rng)
        top.optimize_runtime_connections()
        if native and sim._ensure_rust_engine() is None:
            raise RuntimeError("compiled PAULA unavailable")
        return Reference(sim, self.receptors)


class _PythonNetwork(NeuronNetwork):
    def _ensure_rust_engine(self):
        return None


class Reference:
    def __init__(self, network, receptors):
        self.network = network
        self.receptors = tuple(receptors)

    def step(self, currents=None):
        if currents is not None:
            data = np.asarray(currents, dtype=np.float32)
            if data.shape != (len(self.receptors),) or not np.isfinite(data).all() or (data < 0).any():
                raise ValueError("expected one nonnegative finite value per receptor")
            for idx in np.flatnonzero(data):
                self.network.set_external_input(self.receptors[idx], 0, float(data[idx]))
        self.network.run_tick()
        engine = self.network._rust_engine
        if engine is not None:
            return np.asarray(engine.get_all_o(), dtype=np.uint8)
        return np.fromiter((n.O for n in self.network.network.neurons.values()), dtype=np.uint8)


TRACE = ("S", "O", "last", "F_avg", "r", "t_ref", "M0", "M1", "weight", "info",
         "potential", "current")


@dataclass(frozen=True)
class Activity:
    """Rows are ticks, columns use little-endian bit order or the requested ports."""

    packed: np.ndarray
    trace: np.ndarray
    count: int

    def spikes(self, cells=None):
        if cells is None:
            return np.unpackbits(self.packed, axis=1, count=self.count, bitorder="little")
        ids = np.asarray(cells, dtype=np.intp)
        if (ids < 0).any() or (ids >= self.count).any():
            raise IndexError("invalid cell")
        return (self.packed[:, ids // 8] >> (ids % 8).astype(np.uint8)) & 1


class Stream:
    def __init__(self, engine, receptors, count):
        self._engine = engine
        self.receptors = receptors
        self.count = count

    @property
    def tick(self):
        return self._engine.tick

    def branch(self):
        """Isolated experimental clone including undelivered releases and dendrites."""
        return Stream(self._engine.branch(), self.receptors, self.count)

    def cut_branch(self, ports):
        """Disconnect (cell, port) entries only on a diagnostic copy.

        Block axonal deliveries starting next tick. Preserve previously
        delivered potentials in the dendrites and all learning-window bounds.
        """
        return Stream(self._engine.cut_branch(list(ports)), self.receptors, self.count)

    def run(self, frames, period=1, *, trace=()):
        """Deliver one row per period with no external currents between samples."""
        x = np.ascontiguousarray(frames, dtype=np.float32)
        if x.ndim != 2 or x.shape[1] != self.receptors or not isinstance(period, int) or period < 1:
            raise ValueError("expected a matrix of samples and a positive integer period")
        ports = tuple(trace)
        packed, values = self._engine.run(x.tobytes(), period, ports)
        n = len(x) * period
        return Activity(np.frombuffer(packed, dtype=np.uint8).reshape(n, (self.count + 7) // 8),
                        np.frombuffer(values, dtype="<f8").reshape(n, len(ports), len(TRACE)),
                        self.count)
