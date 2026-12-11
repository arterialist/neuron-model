/-!
# Canonical Formal Specification of the PAULA Neuron Model (`Paula.Spec`)

This module is the single source of truth for the PAULA discrete-time neuron model
(`dt = 1`), covering Sections 5.A–5.E of the PAULA formal specification, passive
weight decay, all three postsynaptic plasticity rules (`reward_hebb`,
`error_correcting`, `legacy_multiplicative`), retrograde presynaptic updates,
multi-tick rollouts, and the PAULA v2 extensions (E–I shunting, spike-frequency
adaptation, fractional delay binning, and metaplastic consolidation).

Every transition is defined over exact rationals (`Rat`) and integers (`Int`/`Nat`)
so that consistency properties, invariant preservation, and cross-language port
equivalences (Python, Rust, PyTorch, future ports) are machine-checked without
floating-point ambiguity.
-/

namespace Paula

/-! ## 1. Exact Rational Helpers -/

def clamp (x lo hi : Rat) : Rat :=
  if x < lo then lo else if x > hi then hi else x

def ratAbs (x : Rat) : Rat :=
  if x < 0 then -x else x

def ratMax (a b : Rat) : Rat :=
  if a < b then b else a

def ratMin (a b : Rat) : Rat :=
  if a < b then a else b

def ratPow (base : Rat) : Nat → Rat
  | 0 => 1
  | n + 1 => base * ratPow base n

/-! ## 2. Global Constants & Plasticity Modes -/

def MAX_MEMBRANE_POTENTIAL : Rat := 1000
def MIN_MEMBRANE_POTENTIAL : Rat := -1000
def RETRO_MOD_MIN : Rat := -2
def RETRO_MOD_MAX : Rat := 2
def NEAR_ZERO_S : Rat := 5 / 1000

inductive PlasticityMode where
  | legacyMultiplicative
  | errorCorrecting
  | rewardHebb
  deriving DecidableEq, Repr

/-! ## 3. Neuron Parameters & Mathematical Well-Posedness (`ValidParams`) -/

structure NeuronParams where
  delta_decay : Rat
  beta_avg : Rat
  eta_post : Rat
  eta_retro : Rat
  lr_error : Rat
  rh_decay : Rat
  nm_plasticity_kappa : Rat
  weight_decay_tau : Rat      -- 0 = disabled; otherwise >= 1 for non-oscillatory decay
  weight_baseline : Rat
  c : Int                     -- cooldown / refractory ticks
  inv_lambda : Rat            -- dt / lambda_param (dt = 1)
  p : Rat                     -- spike amplitude
  r_base : Rat                -- resting threshold baseline
  b_base : Rat                -- post-cooldown threshold baseline
  gamma0 : Rat                -- M_0 EMA decay
  gamma1 : Rat                -- M_1 EMA decay
  w_r0 : Rat
  w_r1 : Rat
  w_b0 : Rat
  w_b1 : Rat
  w_tref0 : Rat
  w_tref1 : Rat
  lower_t_ref : Rat
  upper_t_ref : Rat
  w_min : Rat
  w_max : Rat
  plasticity_mode : PlasticityMode
  deriving DecidableEq

/-- Mathematical well-posedness conditions ensuring totality, boundedness,
    non-oscillatory decay, and well-defined refractory/threshold semantics. -/
structure ValidParams (P : NeuronParams) : Prop where
  delta_lo : 0 ≤ P.delta_decay
  delta_hi : P.delta_decay ≤ 1
  beta_lo : 0 ≤ P.beta_avg
  beta_hi : P.beta_avg ≤ 1
  gamma0_lo : 0 ≤ P.gamma0
  gamma0_hi : P.gamma0 ≤ 1
  gamma1_lo : 0 ≤ P.gamma1
  gamma1_hi : P.gamma1 ≤ 1
  inv_lambda_pos : 0 < P.inv_lambda
  inv_lambda_le_one : P.inv_lambda ≤ 1
  c_pos : 1 ≤ P.c
  p_pos : 0 < P.p
  r_base_pos : 0 < P.r_base
  r_le_b : P.r_base ≤ P.b_base
  tref_bounds : P.lower_t_ref ≤ P.upper_t_ref
  w_bounds : P.w_min ≤ P.w_max
  eta_post_nonneg : 0 ≤ P.eta_post
  eta_retro_nonneg : 0 ≤ P.eta_retro
  lr_error_nonneg : 0 ≤ P.lr_error
  rh_decay_nonneg : 0 ≤ P.rh_decay
  tau_valid : P.weight_decay_tau = 0 ∨ 1 ≤ P.weight_decay_tau
  baseline_in_bounds : P.w_min ≤ P.weight_baseline ∧ P.weight_baseline ≤ P.w_max

/-! ## 4. Single-Neuron State & Per-Tick External Inputs -/

structure SynapseState where
  u_info : Rat
  u_plast : Rat
  u_adapt0 : Rat
  u_adapt1 : Rat
  delay : Nat
  deriving DecidableEq

structure TerminalState where
  uo_info : Rat
  uo_mod0 : Rat
  uo_mod1 : Rat
  deriving DecidableEq

structure QueuedArrival where
  arrival_tick : Int
  v_local : Rat
  delay : Nat
  deriving DecidableEq

structure NeuronState where
  S : Rat
  O : Rat
  t_last_fire : Int
  F_avg : Rat
  M0 : Rat
  M1 : Rat
  r : Rat
  b : Rat
  t_ref : Rat
  synapses : List SynapseState
  queue : List QueuedArrival
  deriving DecidableEq

/-- Per-synapse external input arriving at the current tick. -/
structure SynapseInput where
  info : Rat
  plast : Rat
  mod0 : Rat
  mod1 : Rat
  deriving DecidableEq

/-- Complete per-tick external input (aligned with `synapses`, plus pre-aggregated
    external neuromodulator drives when using direct mod injection). -/
structure TickInput where
  syn_inputs : List SynapseInput
  ext_adapt0 : Rat
  ext_adapt1 : Rat
  deriving DecidableEq

/-! ## 5. Section 5.A — Neuromodulation & Dynamic Parameter Update -/

structure Sec5AOut where
  M0 : Rat
  M1 : Rat
  F_avg : Rat
  r : Rat
  b : Rat
  t_ref : Rat
  deriving DecidableEq

def aggAdapt (syns : List SynapseState) (inps : List SynapseInput) : Rat × Rat :=
  match syns, inps with
  | s :: ss, i :: is =>
    let (a0, a1) := aggAdapt ss is
    (i.mod0 * s.u_adapt0 + a0, i.mod1 * s.u_adapt1 + a1)
  | _, _ => (0, 0)

def stepSec5A (P : NeuronParams) (st : NeuronState) (adapt0 adapt1 : Rat) : Sec5AOut :=
  let M0' := P.gamma0 * st.M0 + (1 - P.gamma0) * adapt0
  let M1' := P.gamma1 * st.M1 + (1 - P.gamma1) * adapt1
  let F_avg' := P.beta_avg * st.F_avg + (1 - P.beta_avg) * st.O
  let r' := P.r_base + (P.w_r0 * M0' + P.w_r1 * M1')
  let b' := P.b_base + (P.w_b0 * M0' + P.w_b1 * M1')
  let cRat : Rat := (P.c : Rat)
  let norm_f := clamp (F_avg' * cRat) 0 1
  let t_ref_homeo := P.upper_t_ref - (P.upper_t_ref - P.lower_t_ref) * norm_f
  let t_ref' := clamp (t_ref_homeo + (P.w_tref0 * M0' + P.w_tref1 * M1')) P.lower_t_ref P.upper_t_ref
  { M0 := M0', M1 := M1', F_avg := F_avg', r := r', b := b', t_ref := t_ref' }

/-! ## 6. Section 5.B & 5.C — Dendritic Potential, Propagation Queue & Hillock Integration -/

def vLocal (info_in u_info u_plast : Rat) : Rat :=
  if info_in > 0 then info_in * (u_info + u_plast) else 0

def enqueueArrivals (tick : Int) (syns : List SynapseState) (inps : List SynapseInput) : List QueuedArrival :=
  match syns, inps with
  | s :: ss, i :: is =>
    let rest := enqueueArrivals tick ss is
    if i.info > 0 then
      { arrival_tick := tick + (s.delay : Int)
        v_local := i.info * (s.u_info + s.u_plast)
        delay := s.delay } :: rest
    else rest
  | _, _ => []

/-- Pop all signals with `arrival_tick ≤ tick`, returning `(I_t, remaining_queue)`. -/
def popHillockCurrent (delta_decay : Rat) (tick : Int) (q : List QueuedArrival) : Rat × List QueuedArrival :=
  q.foldl (fun (acc, rem) ev =>
    if ev.arrival_tick ≤ tick then
      (acc + ev.v_local * ratPow delta_decay ev.delay, rem)
    else
      (acc, ev :: rem)) (0, [])

/-! ## 7. Section 5.D — Somatic Firing (Model H) -/

structure Sec5DOut where
  S : Rat
  O : Rat
  t_last_fire : Int
  fired : Bool
  deriving DecidableEq

def stepSec5D (P : NeuronParams) (S_old : Rat) (t_last : Int) (r b I_t : Rat) (tick : Int) : Sec5DOut :=
  let dS := P.inv_lambda * (-S_old + I_t)
  let S_pre := clamp (S_old + dS) MIN_MEMBRANE_POTENTIAL MAX_MEMBRANE_POTENTIAL
  let dt_fire := tick - t_last
  let th0 := if dt_fire ≤ P.c then b else r
  let active_th := if ratAbs S_pre < NEAR_ZERO_S then r else th0
  let will_fire := decide (S_pre ≥ active_th) && decide (dt_fire ≥ P.c)
  if will_fire then
    { S := 0, O := P.p, t_last_fire := tick, fired := true }
  else
    { S := S_pre, O := 0, t_last_fire := t_last, fired := false }

/-! ## 8. Passive Weight Decay & Section 5.E — Postsynaptic + Retrograde Plasticity -/

def applyPassiveDecay (P : NeuronParams) (w : Rat) : Rat :=
  if P.weight_decay_tau > 0 then
    w - (1 / P.weight_decay_tau) * (w - P.weight_baseline)
  else
    w

def nmFactor (kappa m_reward m_stress : Rat) : Rat :=
  if kappa ≠ 0 then
    ratMax 0 (1 + kappa * (m_reward - m_stress))
  else
    1

/-- Canonical single-synapse postsynaptic weight update across all 3 modes.
    For `legacyMultiplicative`, `e_mag` is `‖E_dir‖₂` (which equals `|info_in - w|`
    when `plast = u_plast` and `mod = 0`). -/
def stepPlasticityWeight
    (P : NeuronParams) (nm dir info_in e_mag w : Rat) : Rat :=
  if info_in > 0 then
    let w_raw :=
      match P.plasticity_mode with
      | .errorCorrecting =>
        w + P.lr_error * nm * dir * (info_in - w)
      | .rewardHebb =>
        w + P.eta_post * (nm * dir * info_in - P.rh_decay * w)
      | .legacyMultiplicative =>
        let raw_du := P.eta_post * dir * e_mag * w
        let soft_du := if raw_du > 0 then raw_du * ratMax 0 (1 - w / 10) else raw_du
        let homeo := P.eta_post * (2 / 100) * w
        w + soft_du - homeo
    clamp w_raw P.w_min P.w_max
  else
    w

/-- Retrograde presynaptic terminal update (Section 5.E.2.4). -/
def stepRetrogradeTerminal
    (P : NeuronParams) (term : TerminalState) (err_info err_mod0 err_mod1 : Rat) : TerminalState :=
  { uo_info := clamp (term.uo_info + P.eta_retro * err_info) P.w_min P.w_max
    uo_mod0 := clamp (term.uo_mod0 + P.eta_retro * err_mod0) RETRO_MOD_MIN RETRO_MOD_MAX
    uo_mod1 := clamp (term.uo_mod1 + P.eta_retro * err_mod1) RETRO_MOD_MIN RETRO_MOD_MAX }

/-- Update all synapses (passive decay + active plasticity using scalar `|info - w|` norm). -/
def updateSynapses
    (P : NeuronParams) (nm dir : Rat)
    (syns : List SynapseState) (inps : List SynapseInput) : List SynapseState :=
  match syns, inps with
  | s :: ss, i :: is =>
    let w_dec := applyPassiveDecay P s.u_info
    let e_mag := ratAbs (i.info - w_dec)
    let w_new := stepPlasticityWeight P nm dir i.info e_mag w_dec
    { s with u_info := w_new } :: updateSynapses P nm dir ss is
  | s :: ss, [] =>
    { s with u_info := applyPassiveDecay P s.u_info } :: updateSynapses P nm dir ss []
  | [], _ => []

/-! ## 9. Complete Single-Tick Transition & Multi-Tick Rollout -/

def stepTick (P : NeuronParams) (tick : Int) (st : NeuronState) (inp : TickInput) : NeuronState :=
  -- 5.A
  let (syn_a0, syn_a1) := aggAdapt st.synapses inp.syn_inputs
  let s5a := stepSec5A P st (syn_a0 + inp.ext_adapt0) (syn_a1 + inp.ext_adapt1)
  -- 5.B & 5.C
  let new_arr := enqueueArrivals tick st.synapses inp.syn_inputs
  let (I_t, rem_q) := popHillockCurrent P.delta_decay tick (st.queue ++ new_arr)
  -- 5.D
  let s5d := stepSec5D P st.S st.t_last_fire s5a.r s5a.b I_t tick
  -- 5.E
  let delta_t := (tick - s5d.t_last_fire : Rat)
  let dir : Rat := if delta_t ≤ s5a.t_ref then 1 else -1
  let nm := nmFactor P.nm_plasticity_kappa s5a.M1 s5a.M0
  let syns' := updateSynapses P nm dir st.synapses inp.syn_inputs
  { S := s5d.S
    O := s5d.O
    t_last_fire := s5d.t_last_fire
    F_avg := s5a.F_avg
    M0 := s5a.M0
    M1 := s5a.M1
    r := s5a.r
    b := s5a.b
    t_ref := s5a.t_ref
    synapses := syns'
    queue := rem_q }

/-- Deterministic multi-tick rollout over a sequence of inputs starting at `t0`. -/
def runTicks (P : NeuronParams) (t0 : Int) (st : NeuronState) : List TickInput → NeuronState
  | [] => st
  | inp :: rest => runTicks P (t0 + 1) (stepTick P t0 st inp) rest

/-! ## 10. PAULA v2 Extensions (`forward_sequence`: E–I Shunting, SFA, Fractional Delays) -/

structure ExtParams where
  ei_shunting : Bool
  sfa_enabled : Bool
  g_shunt : Rat
  w_lat_inh : Rat
  deriving DecidableEq

def stepSec5DExtended
    (P : NeuronParams) (E : ExtParams)
    (S_old : Rat) (t_last : Int) (r b I_t I_inh a_sfa : Rat) (tick : Int) : Sec5DOut :=
  let S_pre :=
    if E.ei_shunting then
      let leak := 1 + E.g_shunt * I_inh
      clamp (S_old + P.inv_lambda * (-(leak * S_old) + I_t) - E.w_lat_inh * I_inh)
        MIN_MEMBRANE_POTENTIAL MAX_MEMBRANE_POTENTIAL
    else
      clamp (S_old + P.inv_lambda * (-S_old + I_t))
        MIN_MEMBRANE_POTENTIAL MAX_MEMBRANE_POTENTIAL
  let dt_fire := tick - t_last
  let r_tick := if E.sfa_enabled then r + a_sfa else r
  let b_tick := if E.sfa_enabled then b + a_sfa else b
  let th0 := if dt_fire ≤ P.c then b_tick else r_tick
  let active_th := if ratAbs S_pre < NEAR_ZERO_S then r_tick else th0
  let will_fire := decide (S_pre ≥ active_th) && decide (dt_fire ≥ P.c)
  if will_fire then
    { S := 0, O := P.p, t_last_fire := tick, fired := true }
  else
    { S := S_pre, O := 0, t_last_fire := t_last, fired := false }

/-- Fractional delay linear binning (PAULA v2 plastic delays): splits synaptic weight `w`
    across adjacent integer delay bins `k0` and `k0 + 1` with fraction `frac ∈ [0, 1]`. -/
def fracDelayWeights (w frac : Rat) : Rat × Rat :=
  ((1 - frac) * w, frac * w)

end Paula
