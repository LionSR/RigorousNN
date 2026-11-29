/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
module

public import Mathlib.LinearAlgebra.Matrix.Gershgorin
public import Mathlib.LinearAlgebra.Matrix.Rank
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Ring

/-! # Stability of the discrete ramp matrix under entrywise perturbations -/

@[expose] public section

namespace RigorousNN.Autoregressive.Attention

private def ramp (i j : ℕ) : ℝ := max 0 ((j : ℝ) + 1 - i)

private theorem ramp_second (i j : ℕ) :
    ramp i j - 2 * ramp (i+1) j + ramp (i+2) j = if i = j then 1 else 0 := by
  rcases lt_trichotomy i j with h | rfl | h
  · have hij : (i : ℝ) + 1 ≤ j := by exact_mod_cast h
    simp only [ramp, Nat.cast_add, Nat.cast_one, Nat.cast_ofNat, ite_eq_right h.ne]
    rw [max_eq_right (by linarith), max_eq_right (by linarith), max_eq_right (by linarith)]
    ring
  · simp [ramp]
  · have hji : (j : ℝ) + 1 ≤ i := by exact_mod_cast h
    simp only [ramp, Nat.cast_add, Nat.cast_one, Nat.cast_ofNat, ite_eq_right h.ne']
    rw [max_eq_left (by linarith), max_eq_left (by linarith), max_eq_left (by linarith)]
    ring

private noncomputable def pick {n : ℕ} (k : ℕ) (j : Fin n) : ℝ := if j.val = k then 1 else 0

private def rowAt {n : ℕ} (A : Matrix (Fin n) (Fin n) ℝ) (k : ℕ) (j : Fin n) : ℝ :=
  if h : k < n then A ⟨k,h⟩ j else 0

private theorem pick_sum {n : ℕ} (A : Matrix (Fin n) (Fin n) ℝ) (k : ℕ) (j : Fin n) :
    ∑ l, pick k l * A l j = rowAt A k j := by
  by_cases hk : k < n
  · have hi (l : Fin n) : l.val = k ↔ l = ⟨k,hk⟩ :=
      ⟨fun h => Fin.ext h, fun h => congrArg Fin.val h⟩
    simp [pick, rowAt, hk, hi, ite_mul]
  · have hi (l : Fin n) : l.val ≠ k := fun he => hk (he ▸ l.isLt)
    simp [pick, rowAt, hk, hi]

private noncomputable def second (n : ℕ) : Matrix (Fin n) (Fin n) ℝ :=
  fun i j => pick i.val j - 2 * pick (i.val+1) j + pick (i.val+2) j

private theorem second_mul {n : ℕ} (A : Matrix (Fin n) (Fin n) ℝ) (i j : Fin n) :
    (second n * A) i j =
      rowAt A i.val j - 2 * rowAt A (i.val+1) j + rowAt A (i.val+2) j := by
  simp only [Matrix.mul_apply, second, add_mul, sub_mul, Finset.sum_add_distrib,
    Finset.sum_sub_distrib, mul_assoc, ← Finset.mul_sum, pick_sum]

/-- The inverse discrete second difference has row sum of absolute coefficients at most
four. Thus an entrywise perturbation below t/(4n) preserves the rank of the scaled ramp,
including the endpoint rows where unavailable entries are extended by zero. -/
theorem stable_ramp_rank {n : ℕ} (A : Matrix (Fin n) (Fin n) ℝ) {t δ : ℝ}
    (hδ : 0 ≤ δ) (hgap : 4 * (n : ℝ) * δ < t)
    (herr : ∀ i j, |A i j - t * max 0 ((j.val : ℝ) + 1 - i.val)| ≤ δ) : A.rank = n := by
  have he (k : ℕ) (j : Fin n) : |rowAt A k j - t * ramp k j.val| ≤ δ := by
    by_cases hk : k < n
    · simpa only [rowAt, dite_eq_left hk, ramp] using herr ⟨k,hk⟩ j
    · have h₁ : j.val + 1 ≤ k := by have := j.isLt; omega
      have h₂ : (j.val : ℝ) + 1 ≤ k := by exact_mod_cast h₁
      simpa only [rowAt, dite_eq_right hk, ramp, max_eq_left (by linarith : (j.val:ℝ)+1-k ≤ 0),
        mul_zero, sub_zero, abs_zero] using hδ
  let B := second n * A
  have hb (i j : Fin n) : |B i j - t * (if i = j then 1 else 0)| ≤ 4 * δ := by
    have h₀ := abs_le.mp (he i.val j)
    have h₁ := abs_le.mp (he (i.val+1) j)
    have h₂ := abs_le.mp (he (i.val+2) j)
    have hd := congrArg (t * ·) (ramp_second i.val j.val)
    simp only [Fin.val_eq_val, mul_add, mul_sub] at hd
    rw [show B i j = _ from second_mul A i j]
    apply abs_le.mpr
    constructor <;> linarith
  have hdiag (i : Fin n) : ∑ j ∈ Finset.univ.erase i, ‖B i j‖ < ‖B i i‖ := by
    have hd := (abs_le.mp (hb i i)).1
    simp only [ite_true, mul_one] at hd
    have ho (j : Fin n) (hj : j ∈ Finset.univ.erase i) : ‖B i j‖ ≤ 4 * δ := by
      have hne : i ≠ j := (Finset.ne_of_mem_erase hj).symm
      simpa only [ite_eq_right hne, mul_zero, sub_zero, Real.norm_eq_abs] using hb i j
    have hs := Finset.sum_le_sum ho
    have hcard : ((Finset.univ.erase i).card : ℝ) = n - 1 := by
      rw [Finset.card_erase_of_mem (Finset.mem_univ i), Finset.card_univ, Fintype.card_fin,
        Nat.cast_sub (by have := i.isLt; omega), Nat.cast_one]
    rw [Finset.sum_const, nsmul_eq_mul, hcard] at hs
    rw [Real.norm_eq_abs]
    nlinarith [le_abs_self (B i i)]
  have hr := Matrix.rank_of_det_ne_zero (det_ne_zero_of_sum_row_lt_diag hdiag)
  apply Nat.le_antisymm (by simpa using A.rank_le_card_height)
  calc n = B.rank := by simpa using hr.symm
       _ ≤ A.rank := Matrix.rank_mul_le_right _ _

end RigorousNN.Autoregressive.Attention
