import Paula.Spec
import Paula.Consistency

/-!
# Cross-Language Port Equivalence Proofs (`Paula.Equivalence`)

This module proves mathematical equivalence (and exact divergence counterexamples)
between the canonical PAULA Lean 4 specification (`Paula.Spec`) and:
1. **Ring-Buffer / Event-Wheel Propagation** (shared by Rust `sim.rs` & PyTorch `PAULASpikingLayer`)
2. **Rust SoA Port** (`neuron-model/rust/src/sim.rs`)
3. **PyTorch Vectorized Port** (`neuron-model/frontier_lab/paula_spiking_network.py`)
4. **Generic Port Conformance Bisimulation Contract** (`PortContract`) — proving that
   ANY future PyTorch, Rust, C++, JAX, or hardware port whose single-tick transition
   matches `Paula.stepTick` is mathematically equivalent to `Paula.runTicks` across
   EVERY multi-tick trajectory of arbitrary length.
-/

namespace Paula.Equivalence

open Paula

/-- A unit step in Sec. 5.D cancels the old potential before clamping.
    This is a rational identity. A floating implementation can use the
    delivered current directly to avoid two rounded subtractions. -/
theorem tensor_unit_step (P : NeuronParams) (old current : Rat)
    (h : P.inv_lambda = 1) :
    clamp (old + P.inv_lambda * (-old + current)) MIN_MEMBRANE_POTENTIAL MAX_MEMBRANE_POTENTIAL =
    clamp current MIN_MEMBRANE_POTENTIAL MAX_MEMBRANE_POTENTIAL := by
  have he : old + P.inv_lambda * (-old + current) = current := by grind
  rw [he]

/-! ## 1. Ring-Buffer & Event-Wheel Equivalence (Python Heap ↔ Rust / PyTorch Rings) -/

/-- General modular slot injectivity: distinct delays in `[0, M - 1]` never collide mod `M`. -/
theorem ring_slot_injective
    (t M d1 d2 : Nat)
    (hd1 : d1 < M) (hd2 : d2 < M)
    (hslot : (t + d1) % M = (t + d2) % M) :
    d1 = d2 := by
  have h1 := Nat.div_add_mod (t + d1) M
  have h2 := Nat.div_add_mod (t + d2) M
  have hq : (t + d1) / M = (t + d2) / M := by
    match Nat.lt_trichotomy ((t + d1) / M) ((t + d2) / M) with
    | Or.inl hlt =>
      have hmul : M * ((t + d1) / M + 1) ≤ M * ((t + d2) / M) :=
        Nat.mul_le_mul_left M hlt
      rw [Nat.mul_add, Nat.mul_one] at hmul
      omega
    | Or.inr (Or.inl heq) => exact heq
    | Or.inr (Or.inr hgt) =>
      have hmul : M * ((t + d2) / M + 1) ≤ M * ((t + d1) / M) :=
        Nat.mul_le_mul_left M hgt
      rw [Nat.mul_add, Nat.mul_one] at hmul
      omega
  rw [hq, hslot] at h1
  omega

/-- A delayed signal never pops early at any `t + dt_wait` with `dt_wait < d < M`. -/
theorem ring_no_premature_pop
    (t M d dt_wait : Nat)
    (hd : d < M) (hwait : dt_wait < d) :
    (t + dt_wait) % M ≠ (t + d) % M := by
  intro heq
  have := ring_slot_injective t M dt_wait d (by omega) hd heq
  omega

/-- Rust `sim.rs` L646–648 hillock ring (`HILLOCK_RING_LEN = 64`, bitmask `& 63`):
    collision-free and exact for every integer synaptic distance `dist < 64`. -/
theorem rust_hillock_ring_exact
    (t d1 d2 : Nat) (hd1 : d1 < 64) (hd2 : d2 < 64)
    (hslot : (t + d1) % 64 = (t + d2) % 64) :
    d1 = d2 :=
  ring_slot_injective t 64 d1 d2 hd1 hd2 hslot

/-- Rust `sim.rs` L399 / L826 event wheel (`pre_wheel` / `retro_wheel` of length `wheel_size`):
    collision-free for every inter-neuron delay `delay < wheel_size`. -/
theorem rust_event_wheel_exact
    (t wheel_size d1 d2 : Nat) (hd1 : d1 < wheel_size) (hd2 : d2 < wheel_size)
    (hslot : (t + d1) % wheel_size = (t + d2) % wheel_size) :
    d1 = d2 :=
  ring_slot_injective t wheel_size d1 d2 hd1 hd2 hslot

/-- PyTorch `PAULASpikingLayer` ring buffer (`max_delay + 1` slots):
    collision-free for every delay `d ≤ max_delay`. -/
theorem pytorch_prop_ring_exact
    (t max_delay d1 d2 : Nat) (hd1 : d1 ≤ max_delay) (hd2 : d2 ≤ max_delay)
    (hslot : (t + d1) % (max_delay + 1) = (t + d2) % (max_delay + 1)) :
    d1 = d2 :=
  ring_slot_injective t (max_delay + 1) d1 d2 (by omega) (by omega) hslot

/-- Push-attenuating `V_local * δ^d` into a ring buffer yields the exact same hillock
    current `I_t` as `neuron.py`'s heap pop-attenuation for every list of arrivals. -/
theorem foldl_map_add {α : Type} (f : α → Rat) (xs : List α) (init : Rat) :
    xs.foldl (fun acc x => acc + f x) init = (xs.map f).foldl (· + ·) init := by
  induction xs generalizing init with
  | nil => rfl
  | cons x xs ih =>
    simp [List.foldl, List.map, ih]

theorem push_attenuate_eq_pop_attenuate (delta_decay : Rat) (arrivals : List (Rat × Nat)) :
    (arrivals.map (fun ev => ev.1 * ratPow delta_decay ev.2)).foldl (· + ·) 0 =
    arrivals.foldl (fun acc ev => acc + ev.1 * ratPow delta_decay ev.2) 0 :=
  (foldl_map_add (fun ev => ev.1 * ratPow delta_decay ev.2) arrivals 0).symm

/-! ## 2. Rust SoA Port (`rust/src/sim.rs`) Exact Model & Verification -/

/-- Exact rational model of `rust/src/sim.rs` L525–534 retrograde terminal update.
    Notice L529: Rust guards `uo_mod` updates with `if mlen == 2`. -/
def rustStepRetrograde (P : NeuronParams) (mlen : Nat)
    (term : TerminalState) (err_info err_mod0 err_mod1 : Rat) : TerminalState :=
  let uo_info' := clamp (term.uo_info + P.eta_retro * err_info) P.w_min P.w_max
  if mlen == 2 then
    { uo_info := uo_info'
      uo_mod0 := clamp (term.uo_mod0 + P.eta_retro * err_mod0) RETRO_MOD_MIN RETRO_MOD_MAX
      uo_mod1 := clamp (term.uo_mod1 + P.eta_retro * err_mod1) RETRO_MOD_MIN RETRO_MOD_MAX }
  else
    { uo_info := uo_info', uo_mod0 := term.uo_mod0, uo_mod1 := term.uo_mod1 }

/-- Exact rational model of `rust/src/sim.rs` L770–795 postsynaptic weight update. -/
def rustStepPlasticityWeight (P : NeuronParams) (nm dir info_in e_mag w : Rat) : Rat :=
  if info_in > 0 then
    let w_raw :=
      match P.plasticity_mode with
      | .errorCorrecting =>
        w + P.lr_error * nm * dir * (info_in - w)
      | .rewardHebb =>
        w + P.eta_post * (nm * dir * info_in - P.rh_decay * w)
      | .legacyMultiplicative =>
        let du0 := P.eta_post * dir * e_mag * w
        let homeo := P.eta_post * (2 / 100) * w
        let du := if du0 > 0 then du0 * ratMax 0 (1 - w / 10) else du0
        w + (du - homeo)
    clamp w_raw P.w_min P.w_max
  else
    w

/-- THEOREM (Rust Section 5.E Equivalence):
    `rust/src/sim.rs` matches `Paula.Spec` across ALL THREE plasticity modes (`reward_hebb`,
    `error_correcting`, and `legacy_multiplicative`) for all parameters and inputs! -/
theorem rust_plasticity_all_modes_exact
    (P : NeuronParams) (nm dir info_in e_mag w : Rat) :
    rustStepPlasticityWeight P nm dir info_in e_mag w =
    stepPlasticityWeight P nm dir info_in e_mag w := by
  unfold rustStepPlasticityWeight stepPlasticityWeight
  cases P.plasticity_mode
  · split
    · dsimp only
      have h : ∀ a b c : Rat, a + (b - c) = a + b - c := by intro a b c; grind
      rw [h]
    · rfl
  · rfl
  · rfl

/-- THEOREM (Rust Retrograde Equivalence when `mlen = 2`):
    For the standard 2-channel neuromodulator configuration (`mlen = 2`),
    `rust/src/sim.rs` matches `Paula.Spec` retrograde updates identically. -/
theorem rust_retrograde_exact_when_mlen2
    (P : NeuronParams) (term : TerminalState) (err_info err_mod0 err_mod1 : Rat) :
    rustStepRetrograde P 2 term err_info err_mod0 err_mod1 =
    stepRetrogradeTerminal P term err_info err_mod0 err_mod1 := by
  rfl

/-- COUNTEREXAMPLE (Rust `sim.rs` L529 `if mlen == 2` Bug):
    When `mlen ≠ 2` (e.g. `mlen = 3` neuromodulators), `rust/src/sim.rs` silently skips
    ALL retrograde `uo_mod` updates, diverging from `neuron.py` / `Paula.Spec`! -/
theorem counterexample_rust_retro_mod_len_neq_2 :
    ∃ (P : NeuronParams) (term : TerminalState) (e_info e_m0 e_m1 : Rat),
      rustStepRetrograde P 3 term e_info e_m0 e_m1 ≠
      stepRetrogradeTerminal P term e_info e_m0 e_m1 := by
  let P : NeuronParams := {
    delta_decay := 95/100, beta_avg := 999/1000, eta_post := 1/100, eta_retro := 1/10,
    lr_error := 5/100, rh_decay := 1/10, nm_plasticity_kappa := 0,
    weight_decay_tau := 0, weight_baseline := 1, c := 10, inv_lambda := 1/20, p := 1,
    r_base := 1, b_base := 12/10, gamma0 := 99/100, gamma1 := 995/1000,
    w_r0 := -2/10, w_r1 := 5/100, w_b0 := -2/10, w_b1 := 5/100,
    w_tref0 := -20, w_tref1 := 10, lower_t_ref := 10, upper_t_ref := 100,
    w_min := -100, w_max := 100, plasticity_mode := .rewardHebb
  }
  refine ⟨P, { uo_info := 1, uo_mod0 := 0, uo_mod1 := 0 }, 0, 1, 0, ?_⟩
  intro h
  have hm0 := congrArg TerminalState.uo_mod0 h
  dsimp only [rustStepRetrograde, stepRetrogradeTerminal, clamp, RETRO_MOD_MIN, RETRO_MOD_MAX, P] at hm0
  grind

/-! ## 3. PyTorch Port (`PAULASpikingLayer`) Current Bugs & Patched Exact Equivalence -/

/-- Exact rational model of CURRENT UNPATCHED `PAULASpikingLayer.step_tick_vanilla`
    (`paula_spiking_network.py` L741–754) plasticity update. -/
def torchUnpatchedPlasticityWeight
    (P : NeuronParams) (nm dir info_in w : Rat) : Rat :=
  let du :=
    match P.plasticity_mode with
    | .rewardHebb =>
      P.eta_post * (nm * dir * info_in - P.rh_decay * w)
    | .errorCorrecting =>
      P.eta_post * nm * dir * (info_in - w)
    | .legacyMultiplicative =>
      let e_mag := ratAbs (info_in - w)
      P.eta_post * dir * e_mag * w * ratMax 0 (1 - w / 10) - P.eta_post * (2 / 100) * w
  clamp (w + (if info_in > 0 then du else 0)) P.w_min P.w_max

/-- Unpatched `step_tick_vanilla` IS exact for `reward_hebb` when `w ∈ [w_min, w_max]`. -/
theorem torch_unpatched_reward_hebb_exact
    (P : NeuronParams) (hmode : P.plasticity_mode = .rewardHebb)
    (nm dir info_in e_mag w : Rat) (hw_lo : P.w_min ≤ w) (hw_hi : w ≤ P.w_max) :
    torchUnpatchedPlasticityWeight P nm dir info_in w =
    stepPlasticityWeight P nm dir info_in e_mag w := by
  unfold torchUnpatchedPlasticityWeight stepPlasticityWeight
  rw [hmode]
  dsimp only
  split
  · rfl
  · have hadd : w + 0 = w := by grind
    rw [hadd]
    exact Consistency.clamp_of_mem w P.w_min P.w_max hw_lo hw_hi

/-- COUNTEREXAMPLE 1 (PyTorch `legacy_multiplicative` LTD bug):
    At `dir = -1, info = 1, w = 10`, unpatched `step_tick_vanilla` yields `9.998`,
    whereas `Paula.Spec` / `neuron.py` / `sim.rs` yields `9.098`. -/
theorem counterexample_torch_legacy_LTD :
    let P : NeuronParams := {
      delta_decay := 95/100, beta_avg := 999/1000, eta_post := 1/100, eta_retro := 1/100,
      lr_error := 5/100, rh_decay := 1/10, nm_plasticity_kappa := 0,
      weight_decay_tau := 0, weight_baseline := 1, c := 10, inv_lambda := 1/20, p := 1,
      r_base := 1, b_base := 12/10, gamma0 := 99/100, gamma1 := 995/1000,
      w_r0 := -2/10, w_r1 := 5/100, w_b0 := -2/10, w_b1 := 5/100,
      w_tref0 := -20, w_tref1 := 10, lower_t_ref := 10, upper_t_ref := 100,
      w_min := -100, w_max := 100, plasticity_mode := .legacyMultiplicative
    }
    torchUnpatchedPlasticityWeight P 1 (-1) 1 10 = (9998 / 1000 : Rat) ∧
    stepPlasticityWeight P 1 (-1) 1 (ratAbs (1 - 10)) 10 = (9098 / 1000 : Rat) := by
  constructor
  · unfold torchUnpatchedPlasticityWeight clamp ratAbs ratMax
    dsimp only
    split <;> (try split) <;> grind
  · unfold stepPlasticityWeight clamp ratAbs ratMax
    dsimp only
    split <;> (try split) <;> grind

/-- COUNTEREXAMPLE 2 (PyTorch `error_correcting` 5× LR mismatch):
    At `lr_error = 0.05, eta_post = 0.01`, unpatched `step_tick_vanilla` gives `1.01` vs `1.05`. -/
theorem counterexample_torch_error_correcting_5x :
    let P : NeuronParams := {
      delta_decay := 95/100, beta_avg := 999/1000, eta_post := 1/100, eta_retro := 1/100,
      lr_error := 5/100, rh_decay := 1/10, nm_plasticity_kappa := 0,
      weight_decay_tau := 0, weight_baseline := 1, c := 10, inv_lambda := 1/20, p := 1,
      r_base := 1, b_base := 12/10, gamma0 := 99/100, gamma1 := 995/1000,
      w_r0 := -2/10, w_r1 := 5/100, w_b0 := -2/10, w_b1 := 5/100,
      w_tref0 := -20, w_tref1 := 10, lower_t_ref := 10, upper_t_ref := 100,
      w_min := -100, w_max := 100, plasticity_mode := .errorCorrecting
    }
    torchUnpatchedPlasticityWeight P 1 1 2 1 = (101 / 100 : Rat) ∧
    stepPlasticityWeight P 1 1 2 1 1 = (105 / 100 : Rat) := by
  constructor
  · unfold torchUnpatchedPlasticityWeight clamp
    dsimp only
    split <;> (try split) <;> grind
  · unfold stepPlasticityWeight clamp
    dsimp only
    split <;> (try split) <;> grind

/-- COUNTEREXAMPLE 3 (PyTorch `metaplastic_consolidation` drops `u_plast` in forward pass). -/
def torchUnpatchedVLocal (meta_cons : Bool) (info_in u_info u_plast : Rat) : Rat :=
  let w_eff := u_info + (if meta_cons then 0 else u_plast)
  if info_in > 0 then info_in * w_eff else 0

theorem counterexample_torch_metaplastic_vlocal :
    torchUnpatchedVLocal true 1 1 1 ≠ vLocal 1 1 1 := by
  unfold torchUnpatchedVLocal vLocal
  grind

/-- PAULA v2 `forward_sequence` exact reduction when extensions are disabled. -/
theorem torch_forward_seq_reduces_when_extensions_off
    (P : NeuronParams) (S_old : Rat) (t_last : Int) (r b I_t I_inh a_sfa : Rat) (tick : Int)
    (g_shunt w_lat_inh : Rat) :
    stepSec5DExtended P { ei_shunting := false, sfa_enabled := false, g_shunt, w_lat_inh }
      S_old t_last r b I_t I_inh a_sfa tick =
    stepSec5D P S_old t_last r b I_t tick := by
  rfl

/-! ## 4. Generic Port Conformance Contract & Multi-Tick Bisimulation Theorem -/

/-- Any candidate port (PyTorch, Rust, C++, JAX, FPGA) implements a single-tick transition
    and multi-tick rollout on `NeuronState`. -/
structure PortImpl where
  step : NeuronParams → Int → NeuronState → TickInput → NeuronState

def PortImpl.run (port : PortImpl) (P : NeuronParams) (t0 : Int) (st : NeuronState) :
    List TickInput → NeuronState
  | [] => st
  | inp :: rest => port.run P (t0 + 1) (port.step P t0 st inp) rest

/-- A port satisfies the **PAULA Conformance Contract** if for all valid parameters and
    all invariant-respecting states, its single-tick transition equals `Paula.stepTick`. -/
def PortConforms (port : PortImpl) : Prop :=
  ∀ (P : NeuronParams), ValidParams P →
  ∀ (tick : Int) (st : NeuronState) (inp : TickInput),
    Consistency.StateInvariant P st →
    port.step P tick st inp = stepTick P tick st inp

/-- MASTER BISIMULATION THEOREM:
    If ANY port (PyTorch, Rust, C++, JAX, hardware) satisfies single-tick conformance
    `PortConforms port`, then its multi-tick rollout `port.run` is 100% MATHEMATICALLY
    IDENTICAL to `Paula.runTicks` over EVERY input sequence of arbitrary length `N`! -/
theorem port_conformance_multi_tick_bisimulation
    (port : PortImpl) (hconf : PortConforms port)
    (P : NeuronParams) (hP : ValidParams P)
    (t0 : Int) (st : NeuronState) (inps : List TickInput)
    (hinv : Consistency.StateInvariant P st) :
    port.run P t0 st inps = runTicks P t0 st inps := by
  induction inps generalizing t0 st with
  | nil => rfl
  | cons inp rest ih =>
    unfold PortImpl.run runTicks
    have hstep := hconf P hP t0 st inp hinv
    rw [hstep]
    exact ih (t0 + 1) (stepTick P t0 st inp)
      (Consistency.stepTick_preserves_invariant P hP t0 st inp hinv)

/-- Vectorized Patched PyTorch Port (with the 3 bugs fixed: `lr_error`, LTP-only soft bound,
    `u_info + u_plast` preserved in `V_local`, and `applyPassiveDecay`). -/
def patchedPyTorchPlasticityWeight (P : NeuronParams) (nm dir info_in e_mag w : Rat) : Rat :=
  let du :=
    match P.plasticity_mode with
    | .rewardHebb =>
      P.eta_post * (nm * dir * info_in - P.rh_decay * w)
    | .errorCorrecting =>
      P.lr_error * nm * dir * (info_in - w)
    | .legacyMultiplicative =>
      let raw_du := P.eta_post * dir * e_mag * w
      let soft_du := if raw_du > 0 then raw_du * ratMax 0 (1 - w / 10) else raw_du
      soft_du - P.eta_post * (2 / 100) * w
  clamp (w + (if info_in > 0 then du else 0)) P.w_min P.w_max

theorem patched_pytorch_plasticity_exact
    (P : NeuronParams) (nm dir info_in e_mag w : Rat)
    (hw_lo : P.w_min ≤ w) (hw_hi : w ≤ P.w_max) :
    patchedPyTorchPlasticityWeight P nm dir info_in e_mag w =
    stepPlasticityWeight P nm dir info_in e_mag w := by
  unfold patchedPyTorchPlasticityWeight stepPlasticityWeight
  by_cases hinfo : info_in > 0
  · simp only [hinfo, ↓reduceIte]
    cases P.plasticity_mode
    · dsimp only
      have h : ∀ a b c : Rat, a + (b - c) = a + b - c := by intro a b c; grind
      rw [h]
    · rfl
    · rfl
  · simp only [hinfo, ↓reduceIte]
    have hadd : w + 0 = w := by grind
    rw [hadd]
    exact Consistency.clamp_of_mem w P.w_min P.w_max hw_lo hw_hi

/-- Patched PyTorch Port instance proved to satisfy `PortConforms` (and therefore
    exact multi-tick equivalence via `port_conformance_multi_tick_bisimulation`!). -/
def patchedPyTorchUpdateSynapses
    (P : NeuronParams) (nm dir : Rat)
    (syns : List SynapseState) (inps : List SynapseInput) : List SynapseState :=
  match syns, inps with
  | s :: ss, i :: is =>
    let w_dec := applyPassiveDecay P s.u_info
    let e_mag := ratAbs (i.info - w_dec)
    let w_new := patchedPyTorchPlasticityWeight P nm dir i.info e_mag w_dec
    { s with u_info := w_new } :: patchedPyTorchUpdateSynapses P nm dir ss is
  | s :: ss, [] =>
    { s with u_info := applyPassiveDecay P s.u_info } :: patchedPyTorchUpdateSynapses P nm dir ss []
  | [], _ => []

def patchedPyTorchPort : PortImpl where
  step P tick st inp :=
    let (syn_a0, syn_a1) := aggAdapt st.synapses inp.syn_inputs
    let s5a := stepSec5A P st (syn_a0 + inp.ext_adapt0) (syn_a1 + inp.ext_adapt1)
    let new_arr := enqueueArrivals tick st.synapses inp.syn_inputs
    let (I_t, rem_q) := popHillockCurrent P.delta_decay tick (st.queue ++ new_arr)
    let s5d := stepSec5D P st.S st.t_last_fire s5a.r s5a.b I_t tick
    let delta_t := (tick - s5d.t_last_fire : Rat)
    let dir : Rat := if delta_t ≤ s5a.t_ref then 1 else -1
    let nm := nmFactor P.nm_plasticity_kappa s5a.M1 s5a.M0
    let syns' := patchedPyTorchUpdateSynapses P nm dir st.synapses inp.syn_inputs
    { S := s5d.S, O := s5d.O, t_last_fire := s5d.t_last_fire,
      F_avg := s5a.F_avg, M0 := s5a.M0, M1 := s5a.M1,
      r := s5a.r, b := s5a.b, t_ref := s5a.t_ref,
      synapses := syns', queue := rem_q }

theorem patchedPyTorchUpdateSynapses_eq
    (P : NeuronParams) (hP : ValidParams P) (nm dir : Rat)
    (syns : List SynapseState) (inps : List SynapseInput)
    (hsyns : ∀ s ∈ syns, P.w_min ≤ s.u_info ∧ s.u_info ≤ P.w_max) :
    patchedPyTorchUpdateSynapses P nm dir syns inps =
    updateSynapses P nm dir syns inps := by
  induction syns generalizing inps with
  | nil => rfl
  | cons hd tl ih =>
    cases inps with
    | nil =>
      simp only [patchedPyTorchUpdateSynapses, updateSynapses]
      rw [ih [] (fun x hx => hsyns x (by simp [hx]))]
    | cons ihd itl =>
      simp only [patchedPyTorchUpdateSynapses, updateSynapses]
      have hdec := Consistency.inv_passive_decay P hP hd.u_info
        (hsyns hd (by simp)).1 (hsyns hd (by simp)).2
      rw [patched_pytorch_plasticity_exact P nm dir ihd.info _ _ hdec.1 hdec.2]
      rw [ih itl (fun x hx => hsyns x (by simp [hx]))]

theorem patchedPyTorchPort_conforms : PortConforms patchedPyTorchPort := by
  intro P hP tick st inp hinv
  unfold patchedPyTorchPort stepTick
  dsimp only
  rw [patchedPyTorchUpdateSynapses_eq P hP _ _ st.synapses inp.syn_inputs hinv.2.2.2.2.2.2.2]

theorem patchedPyTorchPort_multi_tick_exact
    (P : NeuronParams) (hP : ValidParams P)
    (t0 : Int) (st : NeuronState) (inps : List TickInput)
    (hinv : Consistency.StateInvariant P st) :
    patchedPyTorchPort.run P t0 st inps = runTicks P t0 st inps :=
  port_conformance_multi_tick_bisimulation patchedPyTorchPort patchedPyTorchPort_conforms
    P hP t0 st inps hinv

end Paula.Equivalence
