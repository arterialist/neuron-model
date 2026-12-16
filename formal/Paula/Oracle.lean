import Paula.Spec
import Paula.Connectome

/-!
# Executable Lean 4 Golden Reference Oracle (`Paula.Oracle`)

Compiled directly from the formally verified `Paula.Spec.stepTick` transition function.
Emits deterministic JSON golden traces (exact rational + IEEE-754 float64) across six
multi-tick scenarios so that Python (`neuron.py`), Rust (`sim.rs`), PyTorch
(`PAULASpikingLayer`), and any future port can be differentially verified tick-by-tick
against the exact Lean 4 mathematical specification.
-/

namespace Paula.Oracle

open Paula

/-- Exact 12-decimal fixed-point formatting directly from arbitrary-precision `Rat` (zero float rounding). -/
def formatRatFloat (q : Rat) : String :=
  let scale : Nat := 1000000000000 -- 10^12
  let neg := q.num < 0
  let absNum : Nat := q.num.natAbs
  let scaled : Nat := (absNum * scale + q.den / 2) / q.den
  let whole : Nat := scaled / scale
  let frac : Nat := scaled % scale
  let fracStr := toString frac
  let pad := String.ofList (List.replicate (12 - fracStr.length) '0')
  (if neg && scaled != 0 then "-" else "") ++ s!"{whole}.{pad}{fracStr}"

def baseParams (mode : PlasticityMode) (kappa : Rat := 0) (tau : Rat := 0) : NeuronParams := {
  delta_decay := 95 / 100
  beta_avg := 99 / 100
  eta_post := 1 / 100
  eta_retro := 1 / 100
  lr_error := 5 / 100
  rh_decay := 1 / 10
  nm_plasticity_kappa := kappa
  weight_decay_tau := tau
  weight_baseline := 5 / 10
  c := 5
  inv_lambda := 2 / 10       -- lambda = 5.0, dt = 1.0
  p := 1
  r_base := 1
  b_base := 12 / 10
  gamma0 := 9 / 10
  gamma1 := 95 / 100
  w_r0 := -1 / 10
  w_r1 := 5 / 100
  w_b0 := -1 / 10
  w_b1 := 5 / 100
  w_tref0 := -5
  w_tref1 := 5
  lower_t_ref := 5
  upper_t_ref := 15
  w_min := -100
  w_max := 100
  plasticity_mode := mode
}

def initState (P : NeuronParams) (w0 w1 u_plast0 u_plast1 : Rat) (d0 d1 : Nat) : NeuronState := {
  S := 0
  O := 0
  t_last_fire := -1000000
  F_avg := 0
  M0 := 0
  M1 := 0
  r := P.r_base
  b := P.b_base
  t_ref := P.upper_t_ref
  synapses := [
    { u_info := w0, u_plast := u_plast0, u_adapt0 := 2 / 10, u_adapt1 := 3 / 10, delay := d0 },
    { u_info := w1, u_plast := u_plast1, u_adapt0 := 4 / 10, u_adapt1 := 1 / 10, delay := d1 }
  ]
  queue := []
}

def makeInputs (n : Nat) (modOn : Bool) : List TickInput :=
  (List.range n).map fun t =>
    let i0 : Rat := if t % 3 == 0 then 2 else if t % 3 == 1 then 1 else 0
    let i1 : Rat := if t % 4 == 0 then 3 / 2 else 0
    let m0 : Rat := if modOn && (t % 5 == 0) then 1 / 2 else 0
    let m1 : Rat := if modOn && (t % 7 == 0) then 8 / 10 else 0
    { syn_inputs := [
        { info := i0, plast := 0, mod0 := m0, mod1 := m1 },
        { info := i1, plast := 0, mod0 := 0, mod1 := 0 }
      ]
      ext_adapt0 := 0
      ext_adapt1 := 0 }

def stateToJson (tick : Int) (st : NeuronState) : String :=
  let w0 := match st.synapses[0]? with | some s => s.u_info | none => 0
  let w1 := match st.synapses[1]? with | some s => s.u_info | none => 0
  let w2 := match st.synapses[2]? with | some s => s.u_info | none => 0
  s!"\{\"tick\":{tick},\"S\":{formatRatFloat st.S},\"O\":{formatRatFloat st.O},\"t_last_fire\":{st.t_last_fire},\"F_avg\":{formatRatFloat st.F_avg},\"M0\":{formatRatFloat st.M0},\"M1\":{formatRatFloat st.M1},\"r\":{formatRatFloat st.r},\"b\":{formatRatFloat st.b},\"t_ref\":{formatRatFloat st.t_ref},\"w0\":{formatRatFloat w0},\"w1\":{formatRatFloat w1},\"w2\":{formatRatFloat w2}}"

def traceScenario (name : String) (P : NeuronParams) (st0 : NeuronState) (inps : List TickInput) : String :=
  let rec go (t : Int) (st : NeuronState) (xs : List TickInput) (acc : List String) : List String :=
    match xs with
    | [] => acc.reverse
    | inp :: rest =>
      let st' := stepTick P t st inp
      go (t + 1) st' rest (stateToJson t st' :: acc)
  let rows := String.intercalate "," (go 0 st0 inps [])
  s!"\"{name}\":[{rows}]"

def makeConnectome3N : Paula.Connectome.ConnectomeState :=
  let P := baseParams .rewardHebb (kappa := 5 / 10) (tau := 0)
  let n0 := initState P (3 / 2) (8 / 10) 0 0 1 2
  let n1 := initState P (14 / 10) 1 0 0 1 2
  let n2 := initState P (16 / 10) 1 0 0 1 2
  { params := [P, P, P]
    neurons := [n0, n1, n2]
    terminals := [
      [{ uo_info := 4, uo_mod0 := 2 / 10, uo_mod1 := 3 / 10 }],
      [{ uo_info := 4, uo_mod0 := 1 / 10, uo_mod1 := 4 / 10 }],
      [{ uo_info := 35 / 10, uo_mod0 := 0, uo_mod1 := 2 / 10 }]
    ]
    edges := [
      { src := 0, term_idx := 0, dst := 1, dst_syn := 0, delay := 1 },
      { src := 1, term_idx := 0, dst := 2, dst_syn := 0, delay := 1 },
      { src := 2, term_idx := 0, dst := 0, dst_syn := 1, delay := 1 }
    ]
    pre_wheel := []
    retro_wheel := [] }

def makeConnectomeInputs (n : Nat) : List (List Paula.Connectome.ExtSpike) :=
  (List.range n).map fun t =>
    if t % 2 == 0 then
      [{ neuron_idx := 0, syn_idx := 0, info := 2, mod0 := 0, mod1 := 0 }]
    else []

def connectomeTickToJson (tick : Int) (cs : Paula.Connectome.ConnectomeState) : String :=
  let nJson := cs.neurons.map (fun st => stateToJson tick st)
  "[" ++ String.intercalate "," nJson ++ "]"

def traceConnectome (name : String) (cs0 : Paula.Connectome.ConnectomeState)
    (traj : List (List Paula.Connectome.ExtSpike)) : String :=
  let rec go (t : Int) (cs : Paula.Connectome.ConnectomeState)
      (xs : List (List Paula.Connectome.ExtSpike)) (acc : List String) : List String :=
    match xs with
    | [] => acc.reverse
    | exts :: rest =>
      let cs' := Paula.Connectome.stepConnectome t cs exts
      go (t + 1) cs' rest (connectomeTickToJson t cs' :: acc)
  let rows := String.intercalate "," (go 0 cs0 traj [])
  s!"\"{name}\":[{rows}]"

/-- Two receptors, a relay with two dendritic delays, one predictive cell and
    a consumer with delayed inhibition of the teaching pulse. -/
def makeDoublet : Paula.Connectome.ConnectomeState :=
  let p := { baseParams .rewardHebb 1 with
    delta_decay := 1, beta_avg := 7 / 8, eta_post := 0, eta_retro := 0,
    c := 1, inv_lambda := 1, r_base := 1 / 2, b_base := 1 / 2,
    gamma0 := 0, gamma1 := 0, w_r0 := 0, w_r1 := 0, w_b0 := 0, w_b1 := 0,
    w_tref0 := 0, w_tref1 := 0, lower_t_ref := 2, upper_t_ref := 2 }
  let h := { p with
    eta_post := 31 / 256, rh_decay := 16 / 31,
    r_base := 9 / 16, b_base := 9 / 16, w_r1 := -17 / 32, w_b1 := -17 / 32,
    w_min := 0, w_max := 1 }
  let sense := initState p 1 0 0 0 0 0
  let relay := initState p 1 1 0 0 0 6
  let plastic := initState h 0 0 (1/16) 0 0 0
  let bank := { plastic with synapses := plastic.synapses.map fun s =>
    { s with u_adapt0 := 1, u_adapt1 := 1 } }
  let out := initState p (-2) 1 0 0 8 0
  let signal : TerminalState := { uo_info := 1, uo_mod0 := 0, uo_mod1 := 0 }
  { params := [p, p, p, h, p]
    neurons := [sense, sense, relay, bank, out]
    terminals := [[signal], [{ signal with uo_info := 0, uo_mod1 := 1 }],
      [{ signal with uo_mod0 := 1 }], [signal], []]
    edges := [
      { src := 0, term_idx := 0, dst := 2, dst_syn := 0, delay := 1 },
      { src := 0, term_idx := 0, dst := 2, dst_syn := 1, delay := 1 },
      { src := 2, term_idx := 0, dst := 3, dst_syn := 0, delay := 1 },
      { src := 1, term_idx := 0, dst := 3, dst_syn := 1, delay := 1 },
      { src := 0, term_idx := 0, dst := 4, dst_syn := 0, delay := 1 },
      { src := 3, term_idx := 0, dst := 4, dst_syn := 1, delay := 1 }
    ]
    pre_wheel := []
    retro_wheel := [] }

def doubletInputs : List (List Paula.Connectome.ExtSpike) :=
  (List.range 154).map fun t =>
    let spike : Paula.Connectome.ExtSpike :=
      { neuron_idx := 0, syn_idx := 0, info := 1, mod0 := 0, mod1 := 0 }
    if t % 9 == 0 && t < 153 then [spike]
    else if t % 9 == 7 && (t < 90 || t >= 135) then [{ spike with neuron_idx := 1 }]
    else []

/-- Isolated evidence comparator. The same context is read twice,
    either safely or with the second read inside the OFF learning window. -/
def makeEvidence (late : Bool) : Paula.Connectome.ConnectomeState :=
  let p := { baseParams .rewardHebb 1 with
    delta_decay := 1, beta_avg := 7 / 8, eta_post := 0, eta_retro := 0,
    c := 1, inv_lambda := 1, r_base := 1 / 2, b_base := 1 / 2,
    gamma0 := 0, gamma1 := 0, w_r0 := 0, w_r1 := 0, w_b0 := 0, w_b1 := 0,
    w_tref0 := 0, w_tref1 := 0, lower_t_ref := 2, upper_t_ref := 2 }
  let r := { p with upper_t_ref := 3 }
  let e := { r with eta_post := 1 / 1048576, rh_decay := 0, w_min := 0, w_max := 1 }
  let sense := initState p 1 0 0 0 0 0
  let three (a : NeuronState) (w f : Rat) (d : Nat) : NeuronState :=
    { a with synapses := (a.synapses.map fun s => {s with u_adapt0 := 1, u_adapt1 := 1}) ++
        [{ u_info := w, u_plast := f, u_adapt0 := 1, u_adapt1 := 1, delay := d }] }
  let relay := three (initState r 1 1 0 0 0 6) 1 0 (if late then 4 else 1)
  let bank := three (initState e (1/2+5/16777216) 1 0 0 0 0) 0 (-1) 0
  let out := three (initState r 1 (-2) 0 0 0 8) (-2) 0 (if late then 6 else 3)
  let signal : TerminalState := { uo_info := 1, uo_mod0 := 0, uo_mod1 := 0 }
  { params := [p, p, p, r, e, r]
    neurons := [sense, sense, sense, relay, bank, out]
    terminals := [[signal], [{ signal with uo_mod1 := 13/16 }], [{ signal with uo_mod1 := 3/16 }],
      [{ signal with uo_mod0 := 1 }], [signal], []]
    edges := [
      { src := 0, term_idx := 0, dst := 3, dst_syn := 0, delay := 1 },
      { src := 0, term_idx := 0, dst := 3, dst_syn := 1, delay := 1 },
      { src := 0, term_idx := 0, dst := 3, dst_syn := 2, delay := 1 },
      { src := 3, term_idx := 0, dst := 4, dst_syn := 0, delay := 1 },
      { src := 1, term_idx := 0, dst := 4, dst_syn := 1, delay := 1 },
      { src := 2, term_idx := 0, dst := 4, dst_syn := 2, delay := 1 },
      { src := 4, term_idx := 0, dst := 5, dst_syn := 0, delay := 1 },
      { src := 0, term_idx := 0, dst := 5, dst_syn := 1, delay := 1 },
      { src := 0, term_idx := 0, dst := 5, dst_syn := 2, delay := 1 }
    ]
    pre_wheel := []
    retro_wheel := [] }

def evidenceInputs : List (List Paula.Connectome.ExtSpike) :=
  (List.range 190).map fun t =>
    let spike : Paula.Connectome.ExtSpike :=
      { neuron_idx := 0, syn_idx := 0, info := 1, mod0 := 0, mod1 := 0 }
    if t % 9 == 0 && t < 189 then [spike]
    else if t % 9 == 7 then [{ spike with neuron_idx := if 45 ≤ t && t < 81 then 1 else 2 }]
    else []

end Paula.Oracle

open Paula.Oracle

def main : IO Unit := do
  let s1 :=
    let P := baseParams .rewardHebb (kappa := 5 / 10) (tau := 0)
    let st0 := initState P (3 / 2) 1 0 0 1 3
    traceScenario "reward_hebb_multitick" P st0 (makeInputs 30 true)
  let s2 :=
    let P := baseParams .errorCorrecting (kappa := 5 / 10) (tau := 0)
    let st0 := initState P (3 / 2) 1 0 0 1 3
    traceScenario "error_correcting_multitick" P st0 (makeInputs 25 true)
  let s3 :=
    let P := baseParams .legacyMultiplicative (kappa := 0) (tau := 0)
    let st0 := initState P 10 2 0 0 1 2
    traceScenario "legacy_multiplicative_ltd_ltp" P st0 (makeInputs 8 false)
  let s4 :=
    let P := baseParams .rewardHebb (kappa := 0) (tau := 20)
    let st0 := initState P (3 / 2) 1 1 1 1 2
    traceScenario "passive_decay_and_uplast" P st0 (makeInputs 20 false)
  let s5 :=
    traceConnectome "connectome_3n_closed_loop" makeConnectome3N (makeConnectomeInputs 30)
  let s6 := traceConnectome "predictive_doublet" makeDoublet doubletInputs
  let s7 := traceConnectome "evidence_safe" (makeEvidence false) evidenceInputs
  let s8 := traceConnectome "evidence_late" (makeEvidence true) evidenceInputs
  IO.println ("{" ++ String.intercalate "," [s1, s2, s3, s4, s5, s6, s7, s8] ++ "}")
