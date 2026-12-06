#
# A Proof-of-Concept (PoC) implementation of the Consolidated Formal Neuron Model.
# This code translates the formal model into a runnable Python structure.
#

import heapq
import numpy as np
import time
from dataclasses import dataclass, field
from typing import Dict, Any, List, Tuple, Union
from loguru import logger

# Global constants for numerical stability bounds
MAX_MEMBRANE_POTENTIAL = 1000.0  # Reasonable biological limit for membrane potential
MIN_MEMBRANE_POTENTIAL = -1000.0  # Lower bound for membrane potential
MAX_SYNAPTIC_WEIGHT = 100.0  # Maximum allowed synaptic weight
MIN_SYNAPTIC_WEIGHT = -100.0  # Allow negative synaptic weights for inhibition


_neuron_logger_level: str | None = None


def setup_neuron_logger(level: str = "INFO") -> None:
    """Setup colored logging for neuron model with specified level.
    Cached per level to avoid redundant remove/add on every neuron creation.
    """
    global _neuron_logger_level
    if _neuron_logger_level == level:
        return
    _neuron_logger_level = level
    logger.remove()
    logger.add(
        lambda msg: print(msg, end=""),
        format="<green>{time:YYYY-MM-DD HH:mm:ss.SSS}</green> | "
        + "<level>{level: <8}</level> | "
        + "<cyan>N:{extra[neuron_int]}({extra[neuron_hex]})</cyan> | "
        + "<level>{message}</level>",
        level=level,
        colorize=True,
    )


class PostsynapticInputVector:
    """Represents the u_i vector for a postsynaptic point."""

    __slots__ = ["_info", "_plast", "_adapt", "_rust_ref", "_adapt_cache"]

    def __init__(
        self,
        info: float | None = None,
        plast: float | None = None,
        adapt: np.ndarray | None = None,
    ):
        self._info: float = float(np.random.uniform(0.5, 1.5)) if info is None else info
        self._plast: float = float(np.random.uniform(0.5, 1.5)) if plast is None else plast
        self._adapt: np.ndarray = np.zeros(2) if adapt is None else adapt
        self._rust_ref = None
        self._adapt_cache = None

    @property
    def info(self) -> float:
        ref = self._rust_ref
        if ref is not None:
            return ref[0].get_ui_info(ref[1], ref[2])
        return self._info

    @info.setter
    def info(self, value: float) -> None:
        ref = self._rust_ref
        if ref is not None:
            ref[0].set_ui_info(ref[1], ref[2], float(value))
        else:
            self._info = value

    @property
    def plast(self) -> float:
        ref = self._rust_ref
        if ref is not None:
            return ref[0].get_ui_plast(ref[1], ref[2])
        return self._plast

    @plast.setter
    def plast(self, value: float) -> None:
        ref = self._rust_ref
        if ref is not None:
            ref[0].set_ui_plast(ref[1], ref[2], float(value))
        else:
            self._plast = value

    @property
    def adapt(self) -> np.ndarray:
        ref = self._rust_ref
        if ref is not None:
            if self._adapt_cache is None:
                self._adapt_cache = np.array(
                    ref[0].get_ui_adapt(ref[1], ref[2]), dtype=np.float64
                )
                ref[3].append(("ui_adapt", self))
            return self._adapt_cache
        return self._adapt

    @adapt.setter
    def adapt(self, value: np.ndarray) -> None:
        ref = self._rust_ref
        if ref is not None:
            arr = np.asarray(value, dtype=np.float64)
            ref[0].set_ui_adapt(ref[1], ref[2], [float(x) for x in arr])
            self._adapt_cache = None
        else:
            self._adapt = value

    def __getstate__(self):
        return {
            "_info": self.info,
            "_plast": self.plast,
            "_adapt": self.adapt.copy() if isinstance(self.adapt, np.ndarray) else self.adapt,
        }

    def __setstate__(self, state):
        self._info = state["_info"]
        self._plast = state["_plast"]
        self._adapt = state["_adapt"]
        self._rust_ref = None
        self._adapt_cache = None

    def __repr__(self) -> str:
        return f"PostsynapticInputVector(info={self.info!r}, plast={self.plast!r}, adapt={self.adapt!r})"


class PresynapticOutputVector:
    """Represents the u_o vector for a presynaptic point."""

    __slots__ = ["_info", "_mod", "_rust_ref", "_mod_cache"]

    def __init__(
        self,
        info: float | None = None,
        mod: np.ndarray | None = None,
    ):
        self._info: float = float(np.random.uniform(0.5, 1.5)) if info is None else info
        self._mod: np.ndarray = np.zeros(2) if mod is None else mod
        self._rust_ref = None
        self._mod_cache = None

    @property
    def info(self) -> float:
        ref = self._rust_ref
        if ref is not None:
            return ref[0].get_uo_info(ref[1], ref[2])
        return self._info

    @info.setter
    def info(self, value: float) -> None:
        ref = self._rust_ref
        if ref is not None:
            ref[0].set_uo_info(ref[1], ref[2], float(value))
        else:
            self._info = value

    @property
    def mod(self) -> np.ndarray:
        ref = self._rust_ref
        if ref is not None:
            if self._mod_cache is None:
                self._mod_cache = np.array(
                    ref[0].get_uo_mod(ref[1], ref[2]), dtype=np.float64
                )
                ref[3].append(("uo_mod", self))
            return self._mod_cache
        return self._mod

    @mod.setter
    def mod(self, value: np.ndarray) -> None:
        ref = self._rust_ref
        if ref is not None:
            arr = np.asarray(value, dtype=np.float64)
            ref[0].set_uo_mod(ref[1], ref[2], [float(x) for x in arr])
            self._mod_cache = None
        else:
            self._mod = value

    def __getstate__(self):
        return {
            "_info": self.info,
            "_mod": self.mod.copy() if isinstance(self.mod, np.ndarray) else self.mod,
        }

    def __setstate__(self, state):
        self._info = state["_info"]
        self._mod = state["_mod"]
        self._rust_ref = None
        self._mod_cache = None

    def __repr__(self) -> str:
        return f"PresynapticOutputVector(info={self.info!r}, mod={self.mod!r})"


@dataclass
class PresynapticReleaseEvent:
    __slots__ = ["source_neuron_id", "source_terminal_id", "signal_vector", "timestamp"]
    """Represents a presynaptic release event when the axon hillock fires."""

    source_neuron_id: int
    source_terminal_id: int
    signal_vector: PresynapticOutputVector
    timestamp: float


@dataclass
class RetrogradeSignalEvent:
    __slots__ = [
        "source_neuron_id",
        "source_synapse_id",
        "target_neuron_id",
        "target_terminal_id",
        "error_vector",
        "timestamp",
    ]
    """Represents a retrograde signal sent from a postsynaptic point back to the presynaptic terminal."""

    source_neuron_id: int
    source_synapse_id: int
    target_neuron_id: int
    target_terminal_id: int
    error_vector: np.ndarray
    timestamp: float


# Type alias for all possible neuron output events
# OPTIMIZATION: Allow tuples for lightweight event passing
NeuronEvent = Union[
    PresynapticReleaseEvent, RetrogradeSignalEvent, Tuple[int, int, float]
]


class PostsynapticPoint:
    """Represents a postsynaptic point (P'_in) on the neuron's graph."""

    __slots__ = ["u_i", "_potential", "_rust_ref"]

    def __init__(self, u_i: PostsynapticInputVector, potential: float = 0.0):
        self.u_i = u_i
        self._potential = potential
        self._rust_ref = None

    @property
    def potential(self) -> float:
        ref = self._rust_ref
        if ref is not None:
            return ref[0].get_syn_potential(ref[1], ref[2])
        return self._potential

    @potential.setter
    def potential(self, value: float) -> None:
        ref = self._rust_ref
        if ref is not None:
            ref[0].set_syn_potential(ref[1], ref[2], float(value))
        else:
            self._potential = value

    def __getstate__(self):
        return {"u_i": self.u_i, "_potential": self.potential}

    def __setstate__(self, state):
        self.u_i = state["u_i"]
        self._potential = state["_potential"]
        self._rust_ref = None


class PresynapticPoint:
    __slots__ = ["u_o", "_u_i_retro", "_rust_ref"]
    """Represents a presynaptic point (P'_out) on the neuron's graph."""

    def __init__(self, u_o: PresynapticOutputVector, u_i_retro: float | None = None):
        self.u_o = u_o
        self._u_i_retro = (
            u_i_retro if u_i_retro is not None else np.random.uniform(0.5, 1.5)
        )
        self._rust_ref = None

    @property
    def u_i_retro(self) -> float:
        ref = self._rust_ref
        if ref is not None:
            return ref[0].get_ui_retro(ref[1], ref[2])
        return self._u_i_retro

    @u_i_retro.setter
    def u_i_retro(self, value: float) -> None:
        ref = self._rust_ref
        if ref is not None:
            ref[0].set_ui_retro(ref[1], ref[2], float(value))
        else:
            self._u_i_retro = value

    def __getstate__(self):
        return {"u_o": self.u_o, "_u_i_retro": self.u_i_retro}

    def __setstate__(self, state):
        self.u_o = state["u_o"]
        self._u_i_retro = state["_u_i_retro"]
        self._rust_ref = None

    def process_retrograde_signal(
        self, error_vector: np.ndarray, eta_retro: float
    ) -> None:
        """
        Process a retrograde signal according to Section 5.E.2.4 of the formal model.

        Args:
            error_vector: The error vector E_dir from the postsynaptic terminal
            eta_retro: The presynaptic learning rate
        """
        # According to the model: Δu_o = η_retro * O_retro
        # where O_retro = E_dir (direct copy)

        # Error vector components: [E_dir_info, E_dir_plast, E_dir_mod1, E_dir_mod2, ...]
        # u_o vector components: [info, mod1, mod2, ...]

        # Extract relevant components for presynaptic update
        if len(error_vector) >= 1:
            # Update info component
            delta_info = eta_retro * error_vector[0]  # E_dir_info
            self.u_o.info += delta_info

            # Apply bounds to prevent instability
            self.u_o.info = np.clip(
                self.u_o.info, MIN_SYNAPTIC_WEIGHT, MAX_SYNAPTIC_WEIGHT
            )

        if len(error_vector) >= 3:
            # Update modulator components (skip plast component at index 1)
            mod_components = error_vector[2:]  # E_dir_mod components
            if len(mod_components) == len(self.u_o.mod):
                delta_mod = eta_retro * mod_components
                self.u_o.mod += delta_mod

                # Apply reasonable bounds to modulator outputs
                self.u_o.mod = np.clip(self.u_o.mod, -2.0, 2.0)


@dataclass
class NeuronParameters:
    """Parameters for the Consolidated Formal Neuron Model."""

    delta_decay: float = 0.95  # Per-tick potential decay factor for signals
    beta_avg: float = 0.999  # Decay factor for the average firing rate (EMA)
    eta_post: float = 0.01  # Postsynaptic learning rate
    eta_retro: float = 0.01  # Presynaptic learning rate for retrograde adaptation
    # --- Plasticity rule selection (opt-in; defaults preserve legacy behavior) ---
    # "legacy_multiplicative": Δw = eta*dir*|E|*w*(1-w/10) - eta*0.02*w
    #     (magnitude-based multiplicative growth to a fixed ceiling; saturates
    #      content-independently — see EXP13 / C. elegans notes).
    # "error_correcting": Δw = lr_error*dir*(info_val - w)
    #     (additive, SIGNED error toward the input signal; equilibrium w->info_val,
    #      content-specific. Weight is still multiplicative throughput in the
    #      forward pass V_local = info_val*(u_i.info+u_i.plast); only the UPDATE
    #      is additive.)
    # "reward_hebb": Δw = eta_post*nm*dir*info_val - eta_post*rh_decay*w
    #     (reward-modulated Hebbian with LINEAR weight decay. Fixed point
    #      w* = nm*dir*info_val/rh_decay is content-dependent AND bounded -- it does
    #      NOT rail to a content-free ceiling the way legacy does, and it is not the
    #      error-correcting rule. Three-factor: nm gates by (reward-stress). Opt-in.)
    plasticity_mode: str = "legacy_multiplicative"
    lr_error: float = 0.05  # learning rate for error_correcting mode
    rh_decay: float = 0.1   # linear weight-decay coeff for reward_hebb mode (sets the
                            # bounded fixed point; larger = tighter bound, faster forget)
    # Three-factor neuromodulated plasticity (error_correcting mode only). The
    # native w_tref->t_ref->direction path is drowned out when t_ref saturates
    # near its ceiling (>> inter-spike interval), so reward/stress cannot flip
    # LTP<->LTD through it. This directly gates the update magnitude by the
    # neuromodulator state: mod = max(0, 1 + kappa*(M[reward] - M[stress])).
    # kappa=0 (default) => no neuromod gating (plain error_correcting).
    nm_plasticity_kappa: float = 0.0
    nm_reward_index: int = 1  # M_vector index for reward (m1)
    nm_stress_index: int = 0  # M_vector index for stress (m0)
    # Per-tick passive weight decay toward weight_baseline (forgetting). Runs for
    # ALL synapses every tick when tau>0, independent of whether they got input.
    weight_decay_tau: float = 0.0   # 0 = off; else per-tick rate = 1/tau
    weight_baseline: float = 1.0    # decay target (initial-weight scale)
    c: int = 10  # Activation cooldown in ticks
    lambda_param: float = 20.0  # Membrane time constant for axon hillock potential
    p: float = 1.0  # Constant magnitude of every output signal
    r_base: float = 1.0  # Initial pre-cooldown firing threshold
    b_base: float = 1.2  # Initial post-cooldown firing threshold
    gamma: np.ndarray = field(
        default_factory=lambda: np.array([0.99, 0.995])
    )  # vector of decay factors for each of the neuromodulatory state vectors (EMA) (2 neuromodulators by default)

    # Group of sensitivity vectors for neuromodulator influence
    w_r: np.ndarray = field(
        default_factory=lambda: np.array([-0.2, 0.05])
    )  # Sensitivity vector for the primary threshold (excitability) (2 neuromodulators by default)
    w_b: np.ndarray = field(
        default_factory=lambda: np.array([-0.2, 0.05])
    )  # Sensitivity vector for the post-cooldown threshold (metaplasticity) (2 neuromodulators by default)
    w_tref: np.ndarray = field(
        default_factory=lambda: np.array([-20.0, 10.0])
    )  # Sensitivity vector for the learning window (metaplasticity) (2 neuromodulators by default)

    num_neuromodulators: int = 2  # number of neuromodulators (2 by default)
    num_inputs: int = 10  # number of postsynaptic inputs (10 by default)

    # Per-neuron synaptic weight bounds. Default to the module-wide limits, so a network that does not set
    # them behaves EXACTLY as before. Set w_min=0.0 to enforce sign-constancy (Dale's law) on an excitatory
    # neuron, i.e. plasticity may weaken a synapse to silence but never invert it into an inhibitory one --
    # which the reward_hebb rule can otherwise do, collapsing an excitatory pathway.
    w_min: float = MIN_SYNAPTIC_WEIGHT
    w_max: float = MAX_SYNAPTIC_WEIGHT

    # Gain on neuromodulation arriving from OTHER NEURONS (as opposed to external injection).
    # network.py writes a presynaptic terminal's u_o.mod into input_buffer[:, 2:], but Section 5.A below
    # historically aggregated M_vector only from `external_inputs`, so a neuron could never neuromodulate
    # another neuron -- terminals carried a mod value that went nowhere. This gain switches that path on and
    # is ON BY DEFAULT, which is safe because ckit terminals now default to mod=0: a circuit only gets
    # neuron-delivered neuromodulation if it explicitly asks for it by setting a terminal's mod.
    nm_internal: float = 1.0

    def __post_init__(self):
        """Automatically resize parameter vectors to match num_neuromodulators."""
        # Resize gamma vector
        if len(self.gamma) != self.num_neuromodulators:
            if len(self.gamma) > self.num_neuromodulators:
                # Truncate if too long
                self.gamma = self.gamma[: self.num_neuromodulators]
            else:
                # Extend with default values if too short
                default_gamma = 0.99  # Conservative default decay factor
                extension = np.full(
                    self.num_neuromodulators - len(self.gamma), default_gamma
                )
                self.gamma = np.concatenate([self.gamma, extension])

        # Resize w_r vector (sensitivity for primary threshold)
        if len(self.w_r) != self.num_neuromodulators:
            if len(self.w_r) > self.num_neuromodulators:
                self.w_r = self.w_r[: self.num_neuromodulators]
            else:
                default_w_r = 0.0  # Neutral influence by default
                extension = np.full(
                    self.num_neuromodulators - len(self.w_r), default_w_r
                )
                self.w_r = np.concatenate([self.w_r, extension])

        # Resize w_b vector (sensitivity for post-cooldown threshold)
        if len(self.w_b) != self.num_neuromodulators:
            if len(self.w_b) > self.num_neuromodulators:
                self.w_b = self.w_b[: self.num_neuromodulators]
            else:
                default_w_b = 0.0  # Neutral influence by default
                extension = np.full(
                    self.num_neuromodulators - len(self.w_b), default_w_b
                )
                self.w_b = np.concatenate([self.w_b, extension])

        # Resize w_tref vector (sensitivity for learning window)
        if len(self.w_tref) != self.num_neuromodulators:
            if len(self.w_tref) > self.num_neuromodulators:
                self.w_tref = self.w_tref[: self.num_neuromodulators]
            else:
                default_w_tref = 0.0  # Neutral influence by default
                extension = np.full(
                    self.num_neuromodulators - len(self.w_tref), default_w_tref
                )
                self.w_tref = np.concatenate([self.w_tref, extension])


class Neuron:
    __slots__ = [
        "_ablation",
        "id",
        "logger",
        "logger_active",
        "_debug_ticks",
        "params",
        "metadata",
        "postsynaptic_points",
        "presynaptic_points",
        "distances",
        "input_buffer",
        "synapse_sources",
        "_S",
        "_O",
        "_t_last_fire",
        "_F_avg",
        "_M_vector",
        "_r",
        "_b",
        "upper_t_ref_bound",
        "lower_t_ref_bound",
        "_t_ref",
        "propagation_queue",
        "_rust_ref",
        "_m_vec_cache",
    ]
    """
    Represents the entire Consolidated Formal Neuron Model, including its state,
    parameters, and graph structure.
    """

    def __init__(
        self,
        neuron_id: int,
        params: NeuronParameters,
        log_level: str = "INFO",
        metadata: Dict[str, Any] = None,  # type: ignore
        ablation: str | None = None,
    ):
        # Validate neuron ID range (0 to 2^36 - 1)
        if not (0 <= neuron_id < 2**36):
            raise ValueError(f"Neuron ID {neuron_id} must be in range [0, {2**36 - 1}]")

        self._rust_ref = None
        self._m_vec_cache = None
        self._ablation = set(ablation.split(",")) if ablation else set()
        self.id = neuron_id
        setup_neuron_logger(log_level)

        # Performance: skip all logging when CRITICAL to avoid f-string eval (numpy→str)
        self.logger_active = log_level.upper() != "CRITICAL"
        # Per-tick debug paths format numpy vectors in f-strings; only run at DEBUG/TRACE
        # so ERROR/WARNING builds (e.g. evolution) do not pay array2string every tick×neuron.
        self._debug_ticks = log_level.upper() in ("DEBUG", "TRACE")

        # Create logger context with neuron ID (both int and hex)
        self.logger = logger.bind(neuron_int=neuron_id, neuron_hex=f"{neuron_id:09x}")

        if self.logger_active:
            self.logger.info(f"Initializing neuron {neuron_id} (0x{neuron_id:09x})")

        # Store parameters directly
        self.params = params

        # Store metadata (e.g., layer index, group, etc.)
        self.metadata = metadata or {}

        # --- Section 1: Graph Architecture ---
        # Using integer IDs for synaptic points (0 to 2^12 - 1)
        self.postsynaptic_points: Dict[int, PostsynapticPoint] = {}
        self.presynaptic_points: Dict[int, PresynapticPoint] = {}
        self.distances: Dict[int, int] = {}  # {synapse_id: distance_to_hillock}

        # PERFORMANCE OPTIMIZATION: Pre-allocated input buffer
        # Shape: [num_inputs, 4] where columns are [info, plast, mod_0, mod_1, ...]
        self.input_buffer = np.zeros((self.params.num_inputs, 4), dtype=np.float32)

        # Cache source mapping for retrograde signals: {synapse_id: (source_neuron_id, source_terminal_id)}
        self.synapse_sources: Dict[int, Tuple[int, int]] = {}

        # --- Section 4: System State Variables and Parameters ---

        # Tick-Dependent State Variables
        self._S: float = 0.0  # Internal potential at the axon hillock H
        self._O: float = 0.0  # Output signal from H (1 on spike, 0 otherwise)
        self._t_last_fire: float = -np.inf
        self._F_avg: float = 0.0  # Long-term average firing rate (EMA)
        self._M_vector: np.ndarray = np.zeros(
            self.params.num_neuromodulators
        )  # neuromodulatory state vector (EMA)
        self._r: float = self.params.r_base  # primary threshold (excitability)
        self._b: float = self.params.b_base  # post-cooldown threshold (metaplasticity)

        # Calculate initial t_ref based on bounds
        self.upper_t_ref_bound: float = self.params.c * self.params.num_inputs
        self.lower_t_ref_bound: float = 2 * self.params.c
        self._t_ref: float = self.upper_t_ref_bound

        # Internal signal propagation queue (min-heap): (arrival_tick, target_node, V_local, source_synapse_id)
        self.propagation_queue: List[Tuple[int, str, float, int]] = []

        if self.logger_active:
            self.logger.info(
                f"Neuron {neuron_id} (0x{neuron_id:09x}) initialized with parameters: r_base={self.params.r_base}, "
                f"b_base={self.params.b_base}, "
                f"num_neuromodulators={self.params.num_neuromodulators}, "
                f"num_inputs={self.params.num_inputs}"
            )
            self.logger.debug(
                f"Initial state - S={self.S}, r={self.r}, b={self.b}, t_ref={self.t_ref}"
            )
            if self.metadata:
                self.logger.info(
                    f"Neuron {neuron_id} initialized with metadata: {self.metadata}"
                )

    @property
    def S(self) -> float:
        ref = self._rust_ref
        return ref[0].get_s(ref[1]) if ref is not None else self._S

    @S.setter
    def S(self, value: float) -> None:
        ref = self._rust_ref
        if ref is not None:
            ref[0].set_s(ref[1], float(value))
        else:
            self._S = value

    @property
    def O(self) -> float:
        ref = self._rust_ref
        return ref[0].get_o(ref[1]) if ref is not None else self._O

    @O.setter
    def O(self, value: float) -> None:
        ref = self._rust_ref
        if ref is not None:
            ref[0].set_o(ref[1], float(value))
        else:
            self._O = value

    @property
    def t_last_fire(self) -> float:
        ref = self._rust_ref
        return ref[0].get_t_last_fire(ref[1]) if ref is not None else self._t_last_fire

    @t_last_fire.setter
    def t_last_fire(self, value: float) -> None:
        ref = self._rust_ref
        if ref is not None:
            ref[0].set_t_last_fire(ref[1], float(value))
        else:
            self._t_last_fire = value

    @property
    def F_avg(self) -> float:
        ref = self._rust_ref
        return ref[0].get_f_avg(ref[1]) if ref is not None else self._F_avg

    @F_avg.setter
    def F_avg(self, value: float) -> None:
        ref = self._rust_ref
        if ref is not None:
            ref[0].set_f_avg(ref[1], float(value))
        else:
            self._F_avg = value

    @property
    def r(self) -> float:
        ref = self._rust_ref
        return ref[0].get_r(ref[1]) if ref is not None else self._r

    @r.setter
    def r(self, value: float) -> None:
        ref = self._rust_ref
        if ref is not None:
            ref[0].set_r(ref[1], float(value))
        else:
            self._r = value

    @property
    def b(self) -> float:
        ref = self._rust_ref
        return ref[0].get_b(ref[1]) if ref is not None else self._b

    @b.setter
    def b(self, value: float) -> None:
        ref = self._rust_ref
        if ref is not None:
            ref[0].set_b(ref[1], float(value))
        else:
            self._b = value

    @property
    def t_ref(self) -> float:
        ref = self._rust_ref
        return ref[0].get_t_ref(ref[1]) if ref is not None else self._t_ref

    @t_ref.setter
    def t_ref(self, value: float) -> None:
        ref = self._rust_ref
        if ref is not None:
            ref[0].set_t_ref(ref[1], float(value))
        else:
            self._t_ref = value

    @property
    def M_vector(self) -> np.ndarray:
        ref = self._rust_ref
        if ref is not None:
            if self._m_vec_cache is None:
                self._m_vec_cache = np.array(ref[0].get_m_vec(ref[1]), dtype=np.float64)
                ref[2].append(("neuron_m", self))
            return self._m_vec_cache
        return self._M_vector

    @M_vector.setter
    def M_vector(self, value: np.ndarray) -> None:
        ref = self._rust_ref
        if ref is not None:
            arr = np.asarray(value, dtype=np.float64)
            ref[0].set_m_vec(ref[1], [float(x) for x in arr])
            self._m_vec_cache = None
        else:
            self._M_vector = value

    def _bind_rust(self, engine: Any, idx: int, dirty_tracker: list) -> None:
        self._rust_ref = (engine, idx, dirty_tracker)
        self._m_vec_cache = None
        for sid, pp in self.postsynaptic_points.items():
            sid_i = int(sid)
            pp._rust_ref = (engine, idx, sid_i)
            pp.u_i._rust_ref = (engine, idx, sid_i, dirty_tracker)
            pp.u_i._adapt_cache = None
        for tid, tp in self.presynaptic_points.items():
            tid_i = int(tid)
            tp._rust_ref = (engine, idx, tid_i)
            tp.u_o._rust_ref = (engine, idx, tid_i, dirty_tracker)
            tp.u_o._mod_cache = None

    def _unbind_rust(self, engine: Any, idx: int) -> None:
        self._S = engine.get_s(idx)
        self._O = engine.get_o(idx)
        self._t_last_fire = engine.get_t_last_fire(idx)
        self._F_avg = engine.get_f_avg(idx)
        self._M_vector = np.array(engine.get_m_vec(idx), dtype=np.float64)
        self._r = engine.get_r(idx)
        self._b = engine.get_b(idx)
        self._t_ref = engine.get_t_ref(idx)
        self._rust_ref = None
        self._m_vec_cache = None
        for sid, pp in self.postsynaptic_points.items():
            sid_i = int(sid)
            pp._potential = engine.get_syn_potential(idx, sid_i)
            pp._rust_ref = None
            pp.u_i._info = engine.get_ui_info(idx, sid_i)
            pp.u_i._plast = engine.get_ui_plast(idx, sid_i)
            pp.u_i._adapt = np.array(engine.get_ui_adapt(idx, sid_i), dtype=np.float64)
            pp.u_i._rust_ref = None
            pp.u_i._adapt_cache = None
        for tid, tp in self.presynaptic_points.items():
            tid_i = int(tid)
            tp._u_i_retro = engine.get_ui_retro(idx, tid_i)
            tp._rust_ref = None
            tp.u_o._info = engine.get_uo_info(idx, tid_i)
            tp.u_o._mod = np.array(engine.get_uo_mod(idx, tid_i), dtype=np.float64)
            tp.u_o._rust_ref = None
            tp.u_o._mod_cache = None

    def __getstate__(self):
        state = {
            "_ablation": self._ablation,
            "id": self.id,
            "logger": self.logger,
            "logger_active": self.logger_active,
            "_debug_ticks": self._debug_ticks,
            "params": self.params,
            "metadata": self.metadata,
            "postsynaptic_points": self.postsynaptic_points,
            "presynaptic_points": self.presynaptic_points,
            "distances": self.distances,
            "input_buffer": self.input_buffer,
            "synapse_sources": self.synapse_sources,
            "_S": self.S,
            "_O": self.O,
            "_t_last_fire": self.t_last_fire,
            "_F_avg": self.F_avg,
            "_M_vector": self.M_vector.copy() if isinstance(self.M_vector, np.ndarray) else self.M_vector,
            "_r": self.r,
            "_b": self.b,
            "upper_t_ref_bound": self.upper_t_ref_bound,
            "lower_t_ref_bound": self.lower_t_ref_bound,
            "_t_ref": self.t_ref,
            "propagation_queue": self.propagation_queue,
        }
        try:
            d = object.__getattribute__(self, "__dict__")
        except AttributeError:
            d = None
        if d is not None:
            state["__dict__"] = d.copy()
        return state

    def __setstate__(self, state):
        d = state.pop("__dict__", None)
        for k, v in state.items():
            setattr(self, k, v)
        if d is not None:
            object.__getattribute__(self, "__dict__").update(d)
        self._rust_ref = None
        self._m_vec_cache = None

    def add_synapse(self, synapse_id: int, distance_to_hillock: int) -> None:
        """Helper to build the neuron's structure."""
        assert self.params.num_inputs >= len(self.postsynaptic_points.keys())
        assert 0 <= synapse_id < 2**12

        u_i_vector = PostsynapticInputVector(
            adapt=np.random.uniform(0.1, 0.5, self.params.num_neuromodulators)
        )
        self.postsynaptic_points[synapse_id] = PostsynapticPoint(u_i=u_i_vector)
        self.distances[synapse_id] = distance_to_hillock

        if self.logger_active:
            self.logger.info(
                f"Added synapse {synapse_id} (0x{synapse_id:03x}) at distance {distance_to_hillock} from hillock"
            )
            self.logger.debug(
                f"Synapse {synapse_id} (0x{synapse_id:03x}) - info={u_i_vector.info:.3f}, "
                f"adapt={u_i_vector.adapt}"
            )

    def set_metadata(self, key: str, value: Any) -> None:
        """Set a metadata key-value pair."""
        self.metadata[key] = value
        self.logger.debug(f"Set metadata {key}={value}")

    def get_metadata(self, key: str, default: Any = None) -> Any:
        """Get a metadata value by key."""
        return self.metadata.get(key, default)

    def has_metadata(self, key: str) -> bool:
        """Check if a metadata key exists."""
        return key in self.metadata

    def register_source(
        self, synapse_id: int, source_neuron_id: int, source_terminal_id: int
    ) -> None:
        """Register the source neuron and terminal for a synapse (for retrograde signaling)."""
        self.synapse_sources[synapse_id] = (source_neuron_id, source_terminal_id)

    def add_axon_terminal(self, terminal_id: int, distance_from_hillock: int) -> None:
        """Helper to build the neuron's structure."""
        assert 0 <= terminal_id < 2**12

        u_o_vector = PresynapticOutputVector(
            info=self.params.p,
            mod=np.random.uniform(0.1, 0.5, self.params.num_neuromodulators),
        )
        self.presynaptic_points[terminal_id] = PresynapticPoint(u_o=u_o_vector)
        self.distances[terminal_id] = distance_from_hillock

        if self.logger_active:
            self.logger.info(
                f"Added axon terminal {terminal_id} (0x{terminal_id:03x}) at distance {distance_from_hillock} from hillock"
            )
            self.logger.debug(
                f"Terminal {terminal_id} (0x{terminal_id:03x}) - info={u_o_vector.info:.3f}, "
                f"mod={u_o_vector.mod}"
            )

    # --- 2. State Transition Implementation ---

    def _hillock_current(self, current_tick: int, dt: float):
        """Consume queued arrivals. Extensions may add local current dynamics.

        The ordinary path retains the original accumulation order and numeric
        types. Receptor plasticity is handled by tick(), not by current tails.
        """
        I_t = 0.0
        signals_processed = 0
        while self.propagation_queue and self.propagation_queue[0][0] <= current_tick:
            arrival_tick, target_node, V_initial, source_synapse_id = heapq.heappop(
                self.propagation_queue
            )
            signals_processed += 1
            distance = self.distances[source_synapse_id]
            V_arriving = V_initial * (self.params.delta_decay**distance)
            I_t += V_arriving
            if self._debug_ticks:
                self.logger.debug(
                    f"Signal from synapse {source_synapse_id} (0x{source_synapse_id:03x}): V_initial={V_initial:.3f}, "
                    f"distance={distance}, V_arriving={V_arriving:.3f}"
                )
        if self._debug_ticks:
            self.logger.debug(
                f"Processing {signals_processed} signals arriving at hillock"
            )
        if I_t > 0 and self._debug_ticks:
            self.logger.debug(f"Total integrated current: I_t={I_t:.3f}")
        return I_t

    def tick(
        self,
        external_inputs: Dict[int, Dict[str, Any]],
        current_tick: int,
        dt: float = 1.0,
    ) -> List[NeuronEvent]:
        """
        Executes a single time step (tick) of the neuron model.
        This function encapsulates all of Section 5: State Transitions.

        Returns:
            List of output events (presynaptic releases and retrograde signals)
        """
        # Prohibit ticks for misconfigured neurons
        assert self.params.num_inputs == len(self.postsynaptic_points)

        # Initialize list to collect output events
        output_events: List[NeuronEvent] = []

        # Start timing the tick execution (only used for the lazy timing log below, which
        # emits only when logging is active -- so skip the syscall entirely otherwise).
        tick_start_time = time.perf_counter_ns() if self.logger_active else 0

        if self._debug_ticks:
            self.logger.debug(f"--- Tick {current_tick} ---")
            self.logger.debug(f"Received inputs from {len(external_inputs)} synapses")

        # --- Section 5.A: Neuromodulation and Dynamic Parameter Update ---

        # 5.A.1 & 5.A.2: Aggregate Neuromodulatory Input and Update State Vector
        total_adapt_signal = np.zeros(self.params.num_neuromodulators)

        # Neuromodulation delivered by other NEURONS (opt-in via nm_internal; see the parameter comment).
        _nm_int = getattr(self.params, "nm_internal", 0.0)
        if _nm_int:
            _nm_cols = self.input_buffer[:, 2:]
            if _nm_cols.any():
                for _sid in np.where(np.abs(_nm_cols).sum(axis=1) > 0)[0]:
                    # Externally injected neuromodulation is already aggregated below via
                    # `external_inputs`; network.py ALSO mirrors it into the buffer, so counting the buffer
                    # unconditionally would double it (measured: M_max 0.8869 -> 1.7738). Skip those.
                    if int(_sid) in external_inputs:
                        continue
                    _pp = self.postsynaptic_points.get(int(_sid))
                    if _pp is not None:
                        total_adapt_signal += (
                            _nm_int * _nm_cols[_sid][: self.params.num_neuromodulators] * _pp.u_i.adapt
                        )

        for synapse_id, O_ext in external_inputs.items():
            if synapse_id in self.postsynaptic_points and "mod" in O_ext:
                # For PoC, assume u_adapt throughput is proportional to input and receptor efficacy
                u_adapt_throughput = (
                    O_ext["mod"] * self.postsynaptic_points[synapse_id].u_i.adapt
                )
                total_adapt_signal += u_adapt_throughput
                if self._debug_ticks:
                    self.logger.debug(
                        f"Modulation from {synapse_id} (0x{synapse_id:03x}): {O_ext['mod']} -> throughput: {u_adapt_throughput}"
                    )

        # EMA update rule for the neuromodulatory state vector M(t)
        if self._debug_ticks:
            old_M_vector = self.M_vector.copy()
        self.M_vector = (self.params.gamma * self.M_vector) + (
            (1 - self.params.gamma) * total_adapt_signal
        )

        if self._debug_ticks and not np.array_equal(old_M_vector, self.M_vector):
            self.logger.debug(
                f"Neuromodulatory state updated: {old_M_vector} -> {self.M_vector}"
            )

        # 5.A.3: Update Average Firing Rate (using neuron.O from previous tick)
        old_F_avg = self.F_avg
        self.F_avg = (self.params.beta_avg * self.F_avg) + (
            (1 - self.params.beta_avg) * self.O
        )

        if abs(old_F_avg - self.F_avg) > 1e-6 and self._debug_ticks:
            self.logger.debug(
                f"Average firing rate updated: {old_F_avg:.6f} -> {self.F_avg:.6f}"
            )

        # 5.A.4: Calculate Final Dynamic Parameters
        # Excitability (Model H thresholds r and b)
        if "thresholds_frozen" not in self._ablation:
            old_r, old_b = self.r, self.b
            self.r = self.params.r_base + np.dot(self.params.w_r, self.M_vector)
            self.b = self.params.b_base + np.dot(self.params.w_b, self.M_vector)

            if (
                abs(old_r - self.r) > 1e-6 or abs(old_b - self.b) > 1e-6
            ) and self._debug_ticks:
                self.logger.debug(
                    f"Thresholds updated: r={old_r:.4f}->{self.r:.4f}, b={old_b:.4f}->{self.b:.4f}"
                )

        # Metaplasticity (learning window t_ref)
        if "tref_frozen" not in self._ablation:
            old_t_ref = self.t_ref
            normalized_F_avg = np.clip(self.F_avg * self.params.c, 0, 1)
            t_ref_homeostatic = (
                self.upper_t_ref_bound
                - (self.upper_t_ref_bound - self.lower_t_ref_bound) * normalized_F_avg
            )

            self.t_ref = t_ref_homeostatic + np.dot(self.params.w_tref, self.M_vector)
            self.t_ref = np.clip(
                self.t_ref, self.lower_t_ref_bound, self.upper_t_ref_bound
            )

            if abs(old_t_ref - self.t_ref) > 1e-6 and self._debug_ticks:
                self.logger.debug(
                    f"Learning window updated: t_ref={old_t_ref:.3f}->{self.t_ref:.3f}"
                )

        # --- Section 5.B: Input Processing & Propagation ---
        # 5.B.1: Generate local potentials from input buffer (vectorized)
        # Find active inputs (info > 0)
        active_mask = self.input_buffer[:, 0] > 0
        active_synapse_ids = np.where(active_mask)[0]

        if self._debug_ticks:
            self.logger.debug(
                f"Processing {len(active_synapse_ids)} active inputs from buffer"
            )

        for synapse_id in active_synapse_ids:
            if synapse_id in self.postsynaptic_points:
                synapse = self.postsynaptic_points[synapse_id]

                # Read from buffer: [info, plast, mod_0, mod_1, ...]
                info_val = self.input_buffer[synapse_id, 0]
                plast_val = self.input_buffer[synapse_id, 1]
                mod_vals = self.input_buffer[synapse_id, 2:]

                # Calculate local potential
                V_local = info_val * (synapse.u_i.info + synapse.u_i.plast)
                synapse.potential = V_local

                # 5.B.2: Schedule signal propagation to the hillock
                arrival_tick = current_tick + self.distances[synapse_id]
                heapq.heappush(
                    self.propagation_queue,
                    (arrival_tick, "hillock", V_local, synapse_id),
                )

                if self._debug_ticks:
                    self.logger.debug(
                        f"Synapse {synapse_id} (0x{synapse_id:03x}): input={info_val:.3f}, "
                        f"V_local={V_local:.3f}, arrival_tick={arrival_tick}"
                    )

        # --- Section 5.C: Signal Integration ---
        # 5.C.1: Integrate signals arriving at the axon hillock at this tick
        I_t = self._hillock_current(current_tick, dt)

        # --- Section 5.D: Somatic Firing (Model H) ---
        # 5.D.1: State Evolution using the discrete update rule
        old_S = self.S
        dS = (dt / self.params.lambda_param) * (-self.S + I_t)
        self.S += dS

        # Add numerical stability safeguards
        # Prevent numerical overflow by clamping S to reasonable bounds
        if self.S > MAX_MEMBRANE_POTENTIAL:
            self.logger.warning(
                f"Membrane potential S={self.S:.4f} exceeded maximum {MAX_MEMBRANE_POTENTIAL}, clamping"
            )
            self.S = MAX_MEMBRANE_POTENTIAL
        elif self.S < MIN_MEMBRANE_POTENTIAL:
            self.logger.warning(
                f"Membrane potential S={self.S:.4f} below minimum {MIN_MEMBRANE_POTENTIAL}, clamping"
            )
            self.S = MIN_MEMBRANE_POTENTIAL

        # Check for numerical instability (NaN or infinity)
        if not np.isfinite(self.S):
            self.logger.error(
                f"Numerical instability detected: S={self.S}, resetting to 0"
            )
            self.S = 0.0

        if self._debug_ticks:
            self.logger.debug(
                f"Membrane potential: S={old_S:.4f} -> {self.S:.4f} (dS={dS:.4f})"
            )

        # Determine the active threshold based on the cooldown period
        cooldown_remaining = self.params.c - (current_tick - self.t_last_fire)
        active_threshold = (
            self.b if (current_tick - self.t_last_fire) <= self.params.c else self.r
        )

        if self._debug_ticks:
            self.logger.debug(
                f"Cooldown remaining: {cooldown_remaining}, active_threshold: {active_threshold:.4f}"
            )

        # 5.D.4: Threshold Reset for inactivity
        if abs(self.S) < 0.005:  # A near-zero resting state
            active_threshold = self.r
            if self._debug_ticks:
                self.logger.debug("Near-zero state detected, using threshold r")

        # 5.D.2: Firing Condition
        time_since_last_fire = current_tick - self.t_last_fire
        will_fire = self.S >= active_threshold and time_since_last_fire >= self.params.c

        if will_fire:
            # 5.D.3: Firing Dynamics
            self.O = self.params.p
            self.S = 0.0
            self.t_last_fire = current_tick

            self.logger.success(
                f"🔥 SPIKE at tick {current_tick}! S={old_S:.4f} >= {active_threshold:.4f}"
            )
            if self._debug_ticks:
                self.logger.debug(
                    f"Post-spike state: S={self.S}, O={self.O}, t_last_fire={self.t_last_fire}"
                )

            # Generate presynaptic release tuples for all axon terminals
            for terminal_id, terminal in self.presynaptic_points.items():
                # Create lightweight tuple: (source_id, terminal_id, info_value)
                event_tuple = (self.id, terminal_id, terminal.u_o.info)
                output_events.append(event_tuple)

                if self._debug_ticks:
                    self.logger.debug(
                        f"Generated presynaptic release from terminal {terminal_id} (0x{terminal_id:03x}), "
                        f"signal=[info={terminal.u_o.info:.4f}, mod={terminal.u_o.mod}]"
                    )
        else:
            self.O = 0.0
            if (
                self.S > 0.1 and self._debug_ticks
            ):  # Only log if there's significant activity
                self.logger.debug(
                    f"No spike: S={self.S:.4f} < {active_threshold:.4f} or cooldown active"
                )

        # --- Per-tick passive weight decay (forgetting) ---
        # Runs EVERY tick for ALL synapses, not only driven ones, so unused
        # traces relax toward baseline (directive #1: decay outside the input
        # loop). Off by default (tau=0).
        if self.params.weight_decay_tau > 0.0:
            rate = 1.0 / self.params.weight_decay_tau
            base = self.params.weight_baseline
            for _syn in self.postsynaptic_points.values():
                _syn.u_i.info += -rate * (_syn.u_i.info - base)

        # --- Section 5.E.2: Dendritic Computation & Plasticity ---
        plasticity_updates = []
        # Process plasticity for synapses that received input this tick
        for synapse_id in active_synapse_ids:
            if synapse_id in self.postsynaptic_points:
                synapse = self.postsynaptic_points[synapse_id]

                # Read from buffer: [info, plast, mod_0, mod_1, ...]
                info_val = self.input_buffer[synapse_id, 0]
                plast_val = self.input_buffer[synapse_id, 1]
                mod_vals = self.input_buffer[synapse_id, 2:]

                # compute error vector from 5.E.2.1
                E_dir_info = info_val - synapse.u_i.info
                E_dir_plast = plast_val - synapse.u_i.plast
                # O_mod is the modulation values from buffer
                E_dir = np.array([E_dir_info, E_dir_plast, *mod_vals])
                E_dir_magnitude = float(np.linalg.norm(E_dir))

                # Temporal Correlation from 5.E.2.2
                delta_t = current_tick - self.t_last_fire
                if "directional_error_disabled" in self._ablation:
                    direction = 1.0  # Always treat as causal (no temporal distinction)
                else:
                    direction = 1.0 if delta_t <= self.t_ref else -1.0

                # Postsynaptic Update from 5.E.2.3
                old_u_i_info = synapse.u_i.info
                delta_u_i = 0.0
                if "weight_update_disabled" not in self._ablation:
                    if self.params.plasticity_mode == "error_correcting":
                        # Additive, SIGNED error toward the input signal. Sign of
                        # E_dir_info moves w toward info_val when causal
                        # (direction=+1) and away when acausal (LTD). No *w factor
                        # => no multiplicative runaway; equilibrium w -> info_val,
                        # so distinct inputs settle at distinct weights. The weight
                        # is STILL multiplicative throughput in the forward pass.
                        nm = 1.0
                        if self.params.nm_plasticity_kappa != 0.0:
                            # three-factor gate: reward amplifies consolidation,
                            # stress suppresses it (floored at 0 = halt learning).
                            m_r = self.M_vector[self.params.nm_reward_index]
                            m_s = self.M_vector[self.params.nm_stress_index]
                            nm = max(0.0, 1.0 + self.params.nm_plasticity_kappa
                                     * (m_r - m_s))
                        delta_u_i = (
                            self.params.lr_error * nm * direction * E_dir_info
                        )
                        synapse.u_i.info += delta_u_i
                    elif self.params.plasticity_mode == "reward_hebb":
                        # Reward-modulated Hebbian with linear decay. LTP is driven by
                        # the presynaptic signal (info_val), NOT by w, so it cannot
                        # multiplicatively run away; the linear -rh_decay*w term sets a
                        # content-dependent bounded fixed point. nm is the three-factor
                        # reward gate (defaults to 1 when kappa=0 -> unsupervised Hebb).
                        nm = 1.0
                        if self.params.nm_plasticity_kappa != 0.0:
                            m_r = self.M_vector[self.params.nm_reward_index]
                            m_s = self.M_vector[self.params.nm_stress_index]
                            nm = max(0.0, 1.0 + self.params.nm_plasticity_kappa
                                     * (m_r - m_s))
                        delta_u_i = self.params.eta_post * (
                            nm * direction * info_val
                            - self.params.rh_decay * synapse.u_i.info
                        )
                        synapse.u_i.info += delta_u_i
                    else:
                        delta_u_i = (
                            self.params.eta_post
                            * direction
                            * E_dir_magnitude
                            * synapse.u_i.info
                        )
                        # Apply homeostatic weight decay to prevent exponential explosion
                        # The decay is proportional to the weight, creating a soft limit
                        homeostatic_decay = self.params.eta_post * 0.02 * synapse.u_i.info

                        # Soft upper bound to prevent weights from shooting to 100.0
                        if delta_u_i > 0:
                            delta_u_i *= max(0.0, 1.0 - (synapse.u_i.info / 10.0))

                        synapse.u_i.info += delta_u_i - homeostatic_decay

                    # Add bounds to prevent synaptic weights from growing unboundedly
                    _wmax = getattr(self.params, "w_max", MAX_SYNAPTIC_WEIGHT)
                    _wmin = getattr(self.params, "w_min", MIN_SYNAPTIC_WEIGHT)
                    if synapse.u_i.info > _wmax:
                        if self._debug_ticks:
                            self.logger.debug(
                                f"Synaptic weight {synapse_id} (0x{synapse_id:03x}) exceeded maximum, clamping from {synapse.u_i.info:.4f} to {_wmax}"
                            )
                        synapse.u_i.info = _wmax
                    elif synapse.u_i.info < _wmin:
                        if self._debug_ticks:
                            self.logger.debug(
                                f"Synaptic weight {synapse_id} (0x{synapse_id:03x}) below minimum, clamping from {synapse.u_i.info:.4f} to {_wmin}"
                            )
                        synapse.u_i.info = _wmin

                if abs(delta_u_i) > 1e-6 and self._debug_ticks:  # Only log significant changes
                    plasticity_updates.append(
                        f"{synapse_id} (0x{synapse_id:03x}): {old_u_i_info:.4f}->{synapse.u_i.info:.4f} "
                        f"(Δ={delta_u_i:.6f}, dir={direction:.1f}, E_dir={E_dir_magnitude:.4f})"
                    )

                # Retrograde signaling from 5.E.2.4
                # Generate retrograde signal using cached source information
                if (
                    "retrograde_disabled" not in self._ablation
                    and synapse_id in self.synapse_sources
                ):
                    source_neuron_id, source_terminal_id = self.synapse_sources[
                        synapse_id
                    ]
                    # Create retrograde signal event according to the mathematical model
                    # O_retro = E_dir * direction
                    retrograde_event = RetrogradeSignalEvent(
                        source_neuron_id=self.id,
                        source_synapse_id=synapse_id,
                        target_neuron_id=source_neuron_id,
                        target_terminal_id=source_terminal_id,
                        error_vector=E_dir * direction,
                        timestamp=current_tick,
                    )
                    output_events.append(retrograde_event)

                    if self._debug_ticks:
                        self.logger.debug(
                            f"Generated retrograde signal from synapse {synapse_id} (0x{synapse_id:03x}) "
                            f"to neuron {source_neuron_id} terminal {source_terminal_id}, "
                            f"E_dir=[{E_dir_info:.4f}, {E_dir_plast:.4f}, ...]"
                        )

        if plasticity_updates and self._debug_ticks:
            self.logger.debug(f"Plasticity updates: {', '.join(plasticity_updates)}")

        # Emit the per-tick timing log only when logging is active. Previously this used
        # `if not self.logger_active:` (inverted), so at CRITICAL it computed the timestamp,
        # formatted the message, and dispatched logger.info() every tick only for loguru to
        # filter it out -- pure per-neuron-per-tick waste. The record is unchanged when logging
        # is on; production (logging off) now does zero timing work.
        if self.logger_active:
            tick_end_time = time.perf_counter_ns()
            tick_duration_ms = (tick_end_time - tick_start_time) / 1000000
            self.logger.info(
                f"Tick {current_tick} execution time: {tick_duration_ms:.3f}ms"
            )

        # Debug logging with lazy evaluation (only when debug is active)
        if self._debug_ticks:
            self.logger.debug(
                f"Tick {current_tick} complete: S={self.S:.4f}, O={self.O}"
            )

        # Reset input buffer for next tick (fast vectorized operation)
        self.input_buffer.fill(0)

        # Return all generated events
        return output_events

    def process_retrograde_signal(
        self, retrograde_event: RetrogradeSignalEvent
    ) -> None:
        """
        Process an incoming retrograde signal at a presynaptic terminal.

        Args:
            retrograde_event: The retrograde signal to process
        """
        terminal_id = retrograde_event.target_terminal_id

        if terminal_id in self.presynaptic_points:
            terminal = self.presynaptic_points[terminal_id]
            terminal.process_retrograde_signal(
                retrograde_event.error_vector, self.params.eta_retro
            )

            if self._debug_ticks:
                self.logger.debug(
                    f"Processed retrograde signal at terminal {terminal_id} (0x{terminal_id:03x}) "
                    f"from neuron {retrograde_event.source_neuron_id}, "
                    f"updated u_o=[info={terminal.u_o.info:.4f}, mod={terminal.u_o.mod}]"
                )
        else:
            self.logger.warning(
                f"Received retrograde signal for non-existent terminal {terminal_id}"
            )
