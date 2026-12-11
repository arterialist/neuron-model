import Paula.Spec
import Paula.Connectome

/-!
# Executable Lean 4 Golden Reference Oracle (`Paula.Oracle`)

Compiled directly from the formally verified `Paula.Spec.stepTick` transition function.
Emits deterministic JSON golden traces (exact rational + IEEE-754 float64) across 4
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
  s!"\{\"tick\":{tick},\"S\":{formatRatFloat st.S},\"O\":{formatRatFloat st.O},\"t_last_fire\":{st.t_last_fire},\"F_avg\":{formatRatFloat st.F_avg},\"M0\":{formatRatFloat st.M0},\"M1\":{formatRatFloat st.M1},\"r\":{formatRatFloat st.r},\"b\":{formatRatFloat st.b},\"t_ref\":{formatRatFloat st.t_ref},\"w0\":{formatRatFloat w0},\"w1\":{formatRatFloat w1}}"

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
  IO.println ("{" ++ String.intercalate "," [s1, s2, s3, s4, s5] ++ "}")
