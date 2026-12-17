import Paula.Initiative

/-! Electrical and synaptic obligations for post-outcome recall.
    Theorems condition on the pulse schedule and local parameter domain.
    No theorem assumes that an action is effective or preferred. -/
namespace Paula.Revisit
open Paula Paula.Consistency Paula.Doublet

theorem flight (q : Nat) :
    q+34+60+60+15+1 = q+168+2 ∧ q+34+60+60+16+1 = q+168+3 ∧
    q+34+60+60+18 = q+168+4 ∧ q+4+24 = q+24+4 := by omega

def update (e v y : Rat) : Rat := (1-e)*(1-e)*v + (1-(1-e)*(1-e))*y

theorem bounds (e v y : Rat) (he : 0 ≤ e ∧ e ≤ 1) (hv : 0 ≤ v ∧ v ≤ 1)
    (hy : 0 ≤ y ∧ y ≤ 1) : 0 ≤ update e v y ∧ update e v y ≤ 1 := by
  have lo := Rat.mul_nonneg (show 0 ≤ 1-e by grind) (show 0 ≤ 1-e by grind)
  have hi := Rat.mul_nonneg he.1 (show 0 ≤ 2-e by grind)
  exact convex_comb_bounds _ v y 0 1 lo (by grind) hv.1 hv.2 hy.1 hy.2

theorem drive (w q : Rat) (hw : 0 ≤ w) (hq : q ≤ 1) : q ≤ w+1 := by grind

theorem factor (e d : Rat) (he : 0 ≤ e ∧ e ≤ 1) (y : Bool) :
    nmFactor 1 (if y then 2-e else 0) 1 * (if y then 1 else d) =
    (2-e) * (if y then 1 else 0) := by
  cases y <;> unfold nmFactor ratMax <;> grind

theorem payment (P : NeuronParams) (hp : UnitHebb P) (hr : P.rh_decay = 1)
    (v d : Rat) (hv : 0 ≤ v ∧ v ≤ 1) (y : Bool) :
    stepPlasticityWeight P (nmFactor 1 (if y then 2-P.eta_post else 0) 1)
      (if y then 1 else d) 1 0 ((1-P.eta_post)*v) =
        update P.eta_post v (if y then 1 else 0) := by
  have hy : 0 ≤ (if y then (1:Rat) else 0) ∧ (if y then (1:Rat) else 0) ≤ 1 := by
    cases y <;> decide
  have hb := bounds P.eta_post v _ hp.rate hv hy
  simp only [stepPlasticityWeight, hp.mode, hp.lo, hp.hi, hr,
    ite_eq_left (show (1:Rat) > 0 by decide), factor P.eta_post d hp.rate y]
  unfold update at *
  rw [clamp_of_mem] <;> grind

theorem store (P : NeuronParams) (hp : UnitHebb P) (hr : P.rh_decay = 1)
    (v d : Rat) (hv : 0 ≤ v ∧ v ≤ 1) (y : Rat) (hy : 0 ≤ y ∧ y ≤ 1) :
    stepPlasticityWeight P (nmFactor 1 0 1) d 1 0 (update P.eta_post v y) =
      (1-P.eta_post)*update P.eta_post v y := by
  rw [read P hp d _ (bounds _ _ _ hp.rate hv hy), hr, Rat.mul_one]

theorem instructor (P : NeuronParams) (hp : UnitHebb P) (hr : P.rh_decay = 1)
    (s : Rat) (hs : 0 ≤ s ∧ s ≤ 1) :
    stepPlasticityWeight P (nmFactor 1 (2-P.eta_post) s) 1 1 0 1 = 1 := by
  have he := hp.rate
  have hm : 1 ≤ nmFactor 1 (2-P.eta_post) s := by unfold nmFactor ratMax; grind
  have := Rat.mul_nonneg he.1 (show 0 ≤ nmFactor 1 (2-P.eta_post) s - 1 by grind)
  simp only [stepPlasticityWeight, hp.mode, hp.lo, hp.hi, hr,
    ite_eq_left (show (1:Rat) > 0 by decide)]
  unfold clamp
  split <;> grind

theorem dormant (P : NeuronParams) (v nm dir : Rat) :
    stepPlasticityWeight P nm dir 0 0 v = v := by
  simp [stepPlasticityWeight]

theorem hold (last paid bit : Bool) (h : bit = true → paid = true) :
    ((5 : Int) ≤ 4+(if last then 2 else 0)-(if paid then 2 else 0)
       + (if bit then 4 else 0)) ↔ (if paid then bit else last) = true := by
  cases last <;> cases paid <;> cases bit <;> simp_all

theorem rejects_teacher (bit : Bool) :
    (if bit then (4 : Int) else 0) < 5 := by cases bit <;> decide

def retained (e prior y : Rat) (n : Nat) :=
  y + ((1-e)*(1-e))^n*(prior-y)

theorem repeated (e prior y : Rat) (n : Nat) :
    retained e prior y 0 = prior ∧
    update e (retained e prior y n) y = retained e prior y (n+1) := by
  simp only [update, retained, Rat.pow_zero, Rat.pow_succ]
  grind

theorem gains : 1-(1-(1/4 : Rat))*(1-1/4) = 7/16 ∧
    1-(1-(1/16 : Rat))*(1-1/16) = 31/256 := by decide +kernel

theorem high_to_low :
    retained (1/4) 1 0 1 = 9/16 ∧
    5/16 ≤ retained (1/4) 1 0 2 ∧ retained (1/4) 1 0 2 < 7/16 ∧
    1/16 ≤ retained (1/4) 1 0 3 ∧ retained (1/4) 1 0 3 < 3/16 := by decide +kernel

theorem low_to_high :
    retained (1/4) 0 1 1 = 7/16 ∧
    9/16 ≤ retained (1/4) 0 1 2 ∧ retained (1/4) 0 1 2 < 11/16 ∧
    13/16 ≤ retained (1/4) 0 1 3 ∧ retained (1/4) 0 1 3 < 15/16 := by decide +kernel

theorem recovery_step (z : Rat) (u : Bool) :
    2047/2048*z + (1-2047/2048)*(if u then 2048 else 0) =
    2047/2048*z + (if u then 1 else 0) := by cases u <;> simp <;> grind

theorem recency (z : Rat) : 1/2+z ≤ 1 ↔ z ≤ 1/2 := by grind

theorem ceiling : 77 + 2*29 + 20 < 160 ∧ 77 + 32 + 20 < 160 ∧
     146 = 74+72 ∧ 146 < 160 ∧ 160 ≤ 146+20 ∧ 160 ≤ 146+29 := by decide +kernel

theorem redistribute (n m : Rat) :
    4*(n*(29/256)) = n*(29/64) ∧ 5*(m*(4/64)) = m*(20/64) := by grind

set_option maxRecDepth 16384 in
set_option maxHeartbeats 8000000 in
theorem half_time :
    (2047/2048 : Rat)^1420 < 1/2 ∧ 1/2 < (2047/2048 : Rat)^1419 := by
  decide +kernel

def learned : Rat := retained (1/4) (1/2) 1 4

theorem first_saturated :
    15/16 ≤ learned ∧ learned < 1 ∧
    7/16 ≤ retained (1/4) learned 0 1 ∧ retained (1/4) learned 0 1 < 9/16 ∧
    3/16 ≤ retained (1/4) learned 0 2 ∧ retained (1/4) learned 0 2 < 5/16 ∧
    1/16 ≤ retained (1/4) learned 0 3 ∧ retained (1/4) learned 0 3 < 3/16 := by
  decide +kernel

theorem first_opposite (v : Rat) (hv : 15/16 ≤ v ∧ v < 1) :
    7/16 ≤ update (1/4) v 0 ∧ update (1/4) v 0 < 9/16 := by
  unfold update
  grind

theorem alternating :
    update (1/4) (9/25) 1 = 16/25 ∧ update (1/4) (16/25) 0 = 9/25 ∧
    update (1/16) (225/481) 1 = 256/481 ∧ update (1/16) (256/481) 0 = 225/481 := by
  decide +kernel

theorem needs_maintenance (i j k : Nat) (hi : i < 24) (hj : j < 24)
    (eligible : 9+i+308 ≤ 168+9+j+24*k) : 5 ≤ k := by omega

theorem no_hold (i j : Nat) (hi : i < 24) (hj : j < 24) :
    145 ≤ 168+9+j-(9+i) ∧ 168+9+j-(9+i) ≤ 191 ∧ 191 < 308 := by omega

theorem saturated_boost (x : Nat) (hx : x ≤ 77 ∨ 104 ≤ x) :
    (160 ≤ x+58+20 ↔ 160 ≤ x+58) := by omega

def learn : List Rat → Rat
  | [] => 1/2
  | y :: ys => update (1/4) (learn ys) y

/-- The list is newest first. Chronological outcomes 010110 and 001110. -/
theorem latent :
    let u := learn [0,1,1,0,1,0]
    let v := learn [0,1,1,1,0,0]
    u = 14903505/33554432 ∧ v = 16046577/33554432 ∧
    7/16 ≤ u ∧ u < 9/16 ∧ 7/16 ≤ v ∧ v < 9/16 ∧
    9/16 ≤ update (1/4) u 1 ∧ update (1/4) u 1 < 11/16 ∧
    11/16 ≤ update (1/4) v 1 ∧ update (1/4) v 1 < 13/16 ∧
    55+77+20 < 160 ∧ 160 ≤ 55+77+29 := by decide +kernel

end Paula.Revisit
