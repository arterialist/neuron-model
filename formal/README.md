# `formal/` — Lean 4 Formal Specification, Consistency Proofs & Cross-Language Port Conformance

Machine-checked Lean 4 (`v4.34.1`, zero external dependencies, zero `sorryAx`) formalization of the **PAULA neuron model** (`dt = 1`), covering:

- **`Paula/Spec.lean`** — Canonical single-source-of-truth formalization of `ValidParams`, `NeuronState`, Sections 5.A–5.E (`stepTick`), multi-tick rollout (`runTicks`), all three postsynaptic plasticity modes (`reward_hebb`, `error_correcting`, `legacy_multiplicative`), passive weight decay, retrograde presynaptic updates, and PAULA v2 extensions (E–I shunting, SFA, fractional delay binning).
- **`Paula/Consistency.lean`** — Inductive multi-tick invariant preservation (`S ∈ [-1000, 1000]`, `t_ref ∈ [lower, upper]`, `O ∈ {0, p}`, `F_avg ∈ [0, p]`, `M_k` EMA bounds, `u_info ∈ [w_min, w_max]`, `uo_mod ∈ [-2, 2]`), refractory ISI guarantee (`tick - t_last_fire ≥ c`), rest stability, plasticity fixed-point contraction theorems, fractional delay mass conservation, AND 5 machine-checked mathematical hazards discovered in the original `neuron.py` / `PAULA Model.md`.
- **`Paula/Equivalence.lean`** — Ring-buffer & event-wheel injectivity/exactness proofs (Python heap ↔ Rust `hillock_ring`/`pre_wheel` ↔ PyTorch `prop_ring`), Rust `sim.rs` equivalence + `mlen ≠ 2` retrograde counterexample, PyTorch `PAULASpikingLayer` counterexamples + patched exactness, and the **Master Port Conformance Bisimulation Theorem** (`port_conformance_multi_tick_bisimulation`).
- **`Paula/Connectome.lean`** — Full **$N$-neuron closed-loop unified PAULA connectome** formalization on ONE global clock (`stepConnectome`, `runConnectome`, anatomical `RegionSlice`), proving $N$-neuron inductive invariant preservation (`runConnectome_preserves_invariant`), strict axonal delay causality (`connectome_delay_causality`), zero-hidden-bridge synaptic isolation (`connectome_synaptic_isolation`), Rust multi-neuron event-wheel exactness, and the **Master $N$-Neuron Connectome Bisimulation Theorem** (`connectome_multi_tick_bisimulation`).
- **`Paula/Oracle.lean`** & **`verify_ports.py`** — Executable Lean 4 reference oracle compiled directly from `Paula.Spec` & `Paula.Connectome`, paired with a live 15-check differential test harness verifying single-neuron AND 3-neuron closed-loop recurrent connectome trajectories across Pure Python (`neuron.py` / `NeuronNetwork`), Compiled Rust (`sim.rs` / `NetworkCore`), PyTorch `PAULASpikingLayer`, and PyTorch single-clock `PAULAConnectome` tick-by-tick against the Lean 4 exact-rational golden traces.

## Quick Run

```bash
cd formal
lake build
lake env lean Paula/AuditAxioms.lean
cd .. && uv run python formal/verify_ports.py
```

### What the checks cover

The port comparisons are finite tests. The multi-tick equivalence theorem assumes a matching one-step transition. It does not prove every implementation meets that assumption. The single-cell checks compare four fixtures. The recurrent fixture uses three cells, two modulator channels, fixed terminal releases, one-tick axonal delays and no retrograde plasticity. The comparator requires complete, finite trajectories with matching ticks, spike outputs and last-fire times.

In the exact-rational legacy rule the scalar error magnitude applies when the plastic and modulation errors vanish. The general Python legacy rule uses the full vector norm. The Lean connectome consumes pending retrograde events but does not generate new ones. The vanilla tensor port accepts integer dendritic delays from 0 through 63 and axonal delays from 1 to one less than the wheel size. The batched matrix kernel and task-specific circuits need independent checks.

Run `python -m pytest tests/test_event_conformance.py` to exercise malformed traces, delay boundaries and a simultaneous spike and retrograde arrival.

### Local predictive circuit

`Paula/Doublet.lean` proves conditional read attenuation and the compensated moving average for a repeatedly active reward-Hebbian synapse. Run `uv run python formal/verify_streams.py` after building the oracle. The additional fixture checks all five cells over 154 ticks, including real delays, two releases on the same synapse, a zero-information teaching axon and inhibition at the output. It checks both Rust ports, Python and the vanilla tensor connectome. See [the circuit notes](../neuron/streams/README.md) for the numerical domain, assumptions and counterexamples.
