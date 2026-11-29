/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
module

public import RigorousNN.Autoregressive.FrozenAttentionAdapter
public import Mathlib.LinearAlgebra.FiniteDimensional.Lemmas
public import Mathlib.LinearAlgebra.Matrix.Permutation
public import Mathlib.Logic.Equiv.Fin.Rotate
public import Mathlib.Order.Interval.Finset.Fin

/-!
# The rank of a low-rank update after weight sharing

A rank-limited adapter applied to the same transition at every step can change
more independent directions as depth grows. The general rank bound is attained
by closing a broken cyclic shift. An invariant update range prevents this growth.
-/

@[expose] public section

open Matrix
open scoped Matrix

namespace RigorousNN.Autoregressive.TiedAdapter

variable {F D : Type*} [Field F] [Fintype D] [DecidableEq D]

omit [DecidableEq D] in
private theorem rank_sum_le (A B : Matrix D D F) : (A+B).rank ≤ A.rank + B.rank := by
  rw [Matrix.rank, Matrix.rank, Matrix.rank, mulVecLin_add]
  exact (Submodule.finrank_mono (LinearMap.range_add_le _ _)).trans
    (Submodule.finrank_add_le_finrank_add_finrank _ _)

/-- The change after `t` tied linear steps has rank at most `t` times the
one-step adapter rank. All base dynamics and scalar fields are allowed. -/
theorem power_difference_rank (A B : Matrix D D F) (t : ℕ) :
    (B^t - A^t).rank ≤ t * (B - A).rank := by
  induction t with
  | zero => simp
  | succ t ih =>
    have h : B^(t+1) - A^(t+1) = A * (B^t - A^t) + (B - A) * B^t := by
      rw [pow_succ' B, pow_succ' A, Matrix.mul_sub, Matrix.sub_mul]
      abel
    rw [h, Nat.succ_mul]
    exact (rank_sum_le _ _).trans (Nat.add_le_add ((rank_mul_le_right ..).trans ih)
      (rank_mul_le_left ..))

/-- Every output change lives in any base-invariant subspace containing the
adapter range. This can bound the effective rank much more tightly than depth. -/
theorem power_difference_range (A B : Matrix D D F) (U : Submodule F (D → F))
    (hU : LinearMap.range (B - A).mulVecLin ≤ U)
    (hA : ∀ x ∈ U, A *ᵥ x ∈ U) (t : ℕ) :
    LinearMap.range (B^t - A^t).mulVecLin ≤ U := by
  induction t with
  | zero => simp
  | succ t ih =>
    have h : B^(t+1) - A^(t+1) = A * (B^t - A^t) + (B - A) * B^t := by
      rw [pow_succ' B, pow_succ' A, Matrix.mul_sub, Matrix.sub_mul]
      abel
    rintro _ ⟨x, rfl⟩
    rw [h, Matrix.mulVecLin_apply, add_mulVec, ← mulVec_mulVec, ← mulVec_mulVec]
    exact U.add_mem (hA _ (ih (LinearMap.mem_range_self _ x)))
      (hU (LinearMap.mem_range_self _ _))

/-- In particular an identity skip with the same linear adapter at every step
cannot acquire additional rank by repetition. -/
theorem identity_skip_rank (E : Matrix D D F) (t : ℕ) :
    ((1+E)^t - 1).rank ≤ E.rank := by
  have h := power_difference_range (1 : Matrix D D F) (1+E) (LinearMap.range E.mulVecLin)
    (by simp) (fun x hx => by simpa using hx) t
  rw [one_pow] at h
  exact Submodule.finrank_mono h

private abbrev Slot (r n : ℕ) := Fin r × Fin (n+1)

private def rotate (r n : ℕ) : Equiv.Perm (Slot r n) :=
  (Equiv.refl (Fin r)).prodCongr (finRotate (n+1))

private def cycle (r n : ℕ) : Matrix (Slot r n) (Slot r n) F :=
  (rotate r n).permMatrix F

private def shift (r n : ℕ) : Matrix (Slot r n) (Slot r n) F :=
  (diagonal fun i : Slot r n => if i.2.val + 1 < n+1 then 1 else 0) * cycle r n

private theorem cycle_read (r n : ℕ) (x : Slot r n → F) (i : Slot r n) :
    (cycle r n *ᵥ x) i = x ((rotate r n) i) := by
  rw [cycle, Matrix.permMatrix_mulVec]
  rfl

private theorem shift_read (r n : ℕ) (x : Slot r n → F) (i : Slot r n) :
    (shift r n *ᵥ x) i = if i.2.val + 1 < n+1 then x ((rotate r n) i) else 0 := by
  rw [shift, ← mulVec_mulVec, mulVec_diagonal, cycle_read]
  split <;> simp

private theorem shift_power (r n t : ℕ) (x : Slot r n → F) (i : Slot r n) :
    (shift r n ^ t *ᵥ x) i =
      if i.2.val + t < n+1 then (cycle r n ^ t *ᵥ x) i else 0 := by
  induction t generalizing i with
  | zero => simp only [Nat.add_zero, i.2.isLt, ite_true, pow_zero]
  | succ t ih =>
    rw [pow_succ' (shift r n), pow_succ' (cycle r n), ← mulVec_mulVec, ← mulVec_mulVec,
      shift_read, cycle_read]
    by_cases h : i.2.val + 1 < n+1
    · have hnext : ((rotate r n) i).2.val = i.2.val + 1 := by
        change (finRotate (n+1) i.2).val = _
        exact congrArg Fin.val (finRotate_of_lt (k := i.2.val) (by omega : i.2.val < n))
      rw [ite_eq_left h, ih, hnext]
      rw [show i.2.val + 1 + t = i.2.val + (t+1) by omega]
    · rw [ite_eq_right h, ite_eq_right (by omega)]

private def wrapped {r n : ℕ} (t : ℕ) : Slot r n → F :=
  fun i => if i.2.val + t < n+1 then 0 else 1

private theorem cycle_minus_shift (r n t : ℕ) :
    (cycle r n ^ t - shift r n ^ t : Matrix _ _ F) =
      diagonal (wrapped t) * cycle r n ^ t := by
  apply Matrix.toLin'.injective
  apply LinearMap.ext
  intro x
  funext i
  simp only [Matrix.toLin'_apply, sub_mulVec, ← mulVec_mulVec, mulVec_diagonal, Pi.sub_apply,
    shift_power, wrapped]
  split <;> simp

open scoped Classical in
private theorem wrapped_card (r n t : ℕ) :
    Fintype.card {i : Slot r n // (wrapped t i : F) ≠ 0} = r * min t (n+1) := by
  classical
  let d := n+1-min t (n+1)
  let e : {i : Slot r n // (wrapped t i : F) ≠ 0} ≃ Fin r × Fin (min t (n+1)) := {
    toFun i := (i.val.1, ⟨i.val.2.val - d, by
      have H := i.property
      simp [wrapped] at H
      have := i.val.2.isLt
      dsimp [d]
      omega⟩)
    invFun j := ⟨(j.1, ⟨j.2.val + d, by have := j.2.isLt; dsimp [d]; omega⟩), by
      simp only [wrapped, ne_eq]
      rw [ite_eq_right (by dsimp [d]; omega)]
      exact one_ne_zero⟩
    left_inv i := by
      apply Subtype.ext
      apply Prod.ext
      · rfl
      apply Fin.ext
      have H := i.property
      simp [wrapped] at H
      dsimp [d]
      omega
    right_inv j := by ext <;> simp }
  simpa using Fintype.card_congr e

/-- Sharp for every depth and adapter rank. On `r` parallel length-`n+1` chains,
a rank-`r` update closes one missing edge of each chain. After `t` repeats the
change has rank `r min(t,n+1)`, including all times beyond the chain length. -/
theorem exists_sharp_tied_rank (F : Type*) [Field F] (r n : ℕ) :
    ∃ A B : Matrix (Fin r × Fin (n+1)) (Fin r × Fin (n+1)) F,
      (B - A).rank = r ∧ ∀ t : ℕ, (B^t - A^t).rank = r * min t (n+1) := by
  classical
  have all_t (t : ℕ) : (cycle r n ^ t - shift r n ^ t : Matrix _ _ F).rank =
      r * min t (n+1) := by
    rw [cycle_minus_shift, rank_mul_eq_left_of_det_ne_zero, rank_diagonal, wrapped_card]
    rw [det_pow]
    apply pow_ne_zero
    rw [cycle, det_permutation]
    exact ((Units.isUnit (Equiv.Perm.sign (rotate r n))).map (Int.castRingHom F)).ne_zero
  exact ⟨shift r n, cycle r n, by simpa using all_t 1, all_t⟩

end RigorousNN.Autoregressive.TiedAdapter
