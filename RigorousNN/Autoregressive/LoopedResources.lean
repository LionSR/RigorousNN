/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
module

public import RigorousNN.Autoregressive.LoopedRounding

/-!
# Arithmetic resource bounds for the one-head tied tape

For a width at most `2^b`, `2b+3` unsigned magnitude bits suffice for every
query, key, score and stabilized score. Positional growth is necessary for this
feature map, as the final diagonal score is exactly twice the squared index.
The rounded arithmetic on binary channels needs only a small accumulator.
-/

@[expose] public section

namespace RigorousNN.Autoregressive.LoopedTape

private theorem position_product {w : ℕ} (i j : Fin w) :
    0 ≤ (i.val : ℤ) * j.val ∧ (i.val : ℤ) * j.val ≤ (w : ℤ) ^ 2 := by
  constructor
  · positivity
  · rw [pow_two]
    exact mul_le_mul (by exact_mod_cast i.isLt.le) (by exact_mod_cast j.isLt.le)
      (by positivity) (by positivity)

theorem score_diagonal {w : ℕ} (i : Fin w) : score i i = 2 * (i.val : ℤ) ^ 2 := by
  rw [score_eq]
  ring

/-- Magnitudes of the positional dot-product ingredients and both score conventions. -/
theorem integer_bounds {w : ℕ} (i j : Fin w) (a : Fin 2) :
    |queryInt i a| ≤ 4 * (w : ℤ) ^ 2 ∧
    |keyInt j a| ≤ (w : ℤ) ^ 2 ∧
    |score i j| ≤ 4 * (w : ℤ) ^ 2 ∧
    |score i j - score i i| ≤ 2 * (w : ℤ) ^ 2 := by
  have hi : (i.val : ℤ) < w := by exact_mod_cast i.isLt
  have hj : (j.val : ℤ) < w := by exact_mod_cast j.isLt
  have hws : (w : ℤ) ≤ (w : ℤ) ^ 2 := by exact_mod_cast (Nat.le_self_pow (by decide) w)
  have hpos : (1 : ℤ) ≤ w := by omega
  have hsq : (j.val : ℤ) ^ 2 ≤ (w : ℤ) ^ 2 := pow_le_pow_left₀ (by positivity) hj.le 2
  obtain ⟨hp, hu⟩ := position_product i j
  have hd : (Nat.dist i.val j.val : ℤ) ≤ w := by
    rcases le_total i.val j.val with h | h
    · rw [Nat.dist_eq_sub_of_le h]
      omega
    · rw [Nat.dist_eq_sub_of_le_right h]
      omega
  have hds := pow_le_pow_left₀ (by positivity : 0 ≤ (Nat.dist i.val j.val : ℤ)) hd 2
  refine ⟨?_, ?_, ?_, ?_⟩
  · fin_cases a <;> simp [queryInt] <;> omega
  · fin_cases a <;> simp [keyInt] <;> omega
  · rw [score_eq]
    apply abs_le.mpr
    constructor <;> nlinarith [sq_nonneg (j.val : ℤ)]
  · rw [score_sub_self, abs_le]
    constructor <;> nlinarith [sq_nonneg (Nat.dist i.val j.val : ℤ)]

/-- A separate sign bit together with `2b+3` magnitude bits covers every exact
integer positional quantity at widths at most `2^b`. -/
theorem integer_magnitude_bits {w b : ℕ} (hw : w ≤ 2 ^ b) (i j : Fin w) (a : Fin 2) :
    |queryInt i a| < (2 : ℤ) ^ (2*b+3) ∧
    |keyInt j a| < (2 : ℤ) ^ (2*b+3) ∧
    |score i j| < (2 : ℤ) ^ (2*b+3) ∧
    |score i j - score i i| < (2 : ℤ) ^ (2*b+3) := by
  obtain ⟨hq, hk, hs, hd⟩ := integer_bounds i j a
  have h : (w : ℤ) ≤ 2 ^ b := by exact_mod_cast hw
  have h2 := pow_le_pow_left₀ (by positivity : 0 ≤ (w : ℤ)) h 2
  have hh : (2 : ℤ) ^ (2*b+3) = (2 ^ b : ℤ)^2 * 8 := by
    rw [pow_add, Nat.mul_comm, pow_mul]
    norm_num
  rw [hh]
  have hp : 0 < ((2 : ℤ) ^ b) ^ 2 := by positivity
  omega

/-- Integer numerator of one binary channel. -/
def binaryNumerator {w : ℕ} (i : Fin w) (bit : Fin w → Bool) : ℕ :=
  ∑ j, if bit j then units (Nat.dist i.val j.val) else 0

theorem binary_accumulator_bounds {w : ℕ} (i : Fin w) (bit : Fin w → Bool) :
    binaryNumerator i bit ≤ denominator i ∧ denominator i ≤ 10 := by
  refine ⟨Finset.sum_le_sum (fun j _ => ?_), (rounded_denominator_bounds i).2⟩
  change (if bit j then units _ else 0) ≤ units _
  split <;> omega

end RigorousNN.Autoregressive.LoopedTape
