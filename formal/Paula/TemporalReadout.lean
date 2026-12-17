import Paula.Interference

/-!
One calibrated comparator for extreme-state counts. The capacity obstruction
uses two possibly different prefixes. No observation-dependent action is
needed in the constructive PAULA schedules.
-/
namespace Paula.TemporalReadout
open Paula Paula.Interference

-- F full contacts, the rest empty, followed by a common sign sequence.
def drive (r F H L : Nat) := F*H+(r-F)*L

theorem capacity (r Q h₀ l₀ h₁ l₁ T : Nat)
    (hr : 1 ≤ r) (hq : h₀ ≤ Q)
    (small : r*l₀ < T ∧ T ≤ (r-1)*l₀+h₀)
    (large : (r-1)*h₁+l₁ < T ∧ T ≤ r*h₁) :
    r ≤ Q := by
  have hlt : l₀ < h₁ := by
    by_cases hc : l₀ < h₁
    · exact hc
    have := Nat.mul_le_mul_left r (show h₁ ≤ l₀ by omega)
    omega
  have hm := Nat.mul_le_mul_left (r-1) (show l₀+1 ≤ h₁ from hlt)
  rw [Nat.mul_add, Nat.mul_one] at hm
  omega

theorem span (r Q h₀ l₀ h₁ l₁ T ε : Rat)
    (hr : 1 ≤ r) (hq : h₀ ≤ Q) (hp : 0 ≤ l₁)
    (hl : l₀+1 ≤ h₁)
    (small : T+ε ≤ (r-1)*l₀+h₀)
    (large : (r-1)*h₁+l₁+ε < T) :
    2*ε < Q-r+1 := by
  have := Rat.mul_nonneg (show 0 ≤ r-1 by grind) (show 0 ≤ h₁-l₀-1 by grind)
  grind

theorem two (F : Nat) (hf : F ≤ 2) :
    (4 ≤ drive 2 F 4 0 ↔ 1 ≤ F) ∧ (4 ≤ drive 2 F 3 0 ↔ 2 ≤ F) := by
  unfold drive
  omega

theorem four (F : Nat) (hf : F ≤ 4) :
    (7 ≤ drive 4 F 4 0 ↔ 2 ≤ F) ∧ (7 ≤ drive 4 F 4 1 ↔ 1 ≤ F) ∧
    (7 ≤ drive 4 F 3 0 ↔ 3 ≤ F) ∧ (7 ≤ drive 4 F 2 0 ↔ 4 ≤ F) := by
  unfold drive
  omega

def bit (t v : Nat) : Nat := if t ≤ v then 1 else 0

def pairRead (F : Nat) :=
  bit 4 (drive 2 F 4 0) + bit 4 (drive 2 F 3 0)

def fourRead (F : Nat) :=
  bit 7 (drive 4 F 4 0) + bit 7 (drive 4 F 4 1) +
  bit 7 (drive 4 F 3 0) + bit 7 (drive 4 F 2 0)

theorem exactCount : (∀ F : Fin 3, pairRead F = F.val) ∧
    (∀ F : Fin 5, fourRead F = F.val) := by decide +kernel

theorem anyDepletion (F : Nat) (hF : F ≤ 4) :
    bit 1 F + bit 1 (F-1) + bit 1 (F-2) + bit 1 (F-3) = F := by
  unfold bit
  split <;> split <;> split <;> split <;> omega

theorem diagnose (j f : Nat) :
    (2*j+1 ≤ 2*f ↔ j < f) := by omega

theorem arrival (n k : Nat) (hk : k ≤ n) :
    (n-k)*24+6+k*(1+23)+1 = n*24+7 := by omega

theorem disperse (n k : Nat) (hk : k ≤ n) :
    (n-k)*24+6+k*(1+24)+1 = n*24+7+k := by omega

theorem credit (n h : Nat) (hh : 1 ≤ h) :
    n*24+2+(h-1)*24+23+1+1 = (n+h)*24+3 := by omega

theorem silent (v j : Nat) (hv : v ≤ 1) (hj : 1 ≤ j) :
    2*v < 2*j+1 := by omega

theorem erase (w : Rat) (h : 0 ≤ w ∧ w ≤ 1) :
    write w (-(1/4)) 4 = 0 := (full w h).2

end Paula.TemporalReadout
