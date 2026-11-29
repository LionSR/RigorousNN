/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
module

public import Mathlib.Data.Nat.Choose.Bounds
public import Mathlib.Data.Nat.Choose.Sum
public import Mathlib.Basic.Real.Basic
public import Mathlib.Algebra.BigOperators.Field
public import Mathlib.Algebra.BigOperators.Fin

/-! # Bounded binomial position weights with an exact prefix surplus -/

@[expose] public section
namespace RigorousNN.Autoregressive.CausalDiagonal

open Finset

/-- The stars-and-bars weight at position `i` with concentration parameter `M`. -/
def binomialKey (M i : ℕ) : ℝ := (i + M).choose M

@[simp] theorem binomialKey_zero (M : ℕ) : binomialKey M 0 = 1 := by simp [binomialKey]

theorem binomialKey_pos (M i : ℕ) : 0 < binomialKey M i := by
  unfold binomialKey
  exact_mod_cast Nat.choose_pos (Nat.le_add_left M i)

theorem one_le_binomialKey (M i : ℕ) : 1 ≤ binomialKey M i := by
  unfold binomialKey
  exact_mod_cast (show 1 ≤ (i + M).choose M from Nat.choose_pos (Nat.le_add_left M i))

theorem binomialKey_mono (M : ℕ) : Monotone (binomialKey M) := by
  intro i j hij
  unfold binomialKey
  exact_mod_cast Nat.choose_le_choose M (Nat.add_le_add_right hij M)

/-- Cap the largest key on the finitely many positions that receive a nonzero query. -/
theorem binomialKey_le_pow_four (M : ℕ) {i : ℕ} (hi : i ≤ M) :
    binomialKey M i ≤ (4 : ℝ) ^ M := by
  have hb : (i + M).choose M ≤ 4 ^ M := calc
    _ ≤ 2 ^ (i + M) := Nat.choose_le_two_pow _ _
    _ ≤ 2 ^ (2 * M) := Nat.pow_le_pow_right (by decide) (by omega)
    _ = 4 ^ M := by rw [pow_mul]; rfl
  unfold binomialKey
  exact_mod_cast hb

/-- The hockey-stick binomial identity gives the exact total of all earlier
scores when the current position is normalized to one. -/
theorem binomialKey_sum_ratio_range (M i : ℕ) :
    (∑ j ∈ range i, binomialKey M j / binomialKey M i) = (i : ℝ) / ((M : ℝ) + 1) := by
  rw [← sum_div]
  apply (div_eq_div_iff (binomialKey_pos M i).ne' (by positivity)).mpr
  have h : (∑ j ∈ range i, (j + M).choose M) * (M + 1) = i * (i + M).choose M := by
    cases i with
    | zero => simp
    | succ i =>
      rw [Nat.sum_range_add_choose]
      have hh := Nat.choose_succ_right_eq (i + M + 1) M
      simpa only [show i + M + 1 - M = i + 1 by omega,
        show (i + 1) + M = i + M + 1 by omega, Nat.mul_comm (i + 1)] using hh
  unfold binomialKey
  exact_mod_cast h

theorem binomialKey_sum_ratio (M i : ℕ) :
    (∑ j : Fin i, binomialKey M j.val / binomialKey M i) = (i : ℝ) / ((M : ℝ) + 1) := by
  rw [Fin.sum_univ_eq_sum_range (fun j => binomialKey M j / binomialKey M i)]
  exact binomialKey_sum_ratio_range M i

end RigorousNN.Autoregressive.CausalDiagonal
