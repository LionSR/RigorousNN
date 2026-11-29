/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
module

public import Mathlib.FieldTheory.Finiteness
public import Mathlib.LinearAlgebra.Matrix.Rank
public import Mathlib.Analysis.Complex.Basic
public import Mathlib.Algebra.BigOperators.Fin
public import Mathlib.Algebra.Field.ZMod
public import Mathlib.Data.Fintype.Pi
public import Mathlib.Tactic.FinCases
public import Mathlib.Tactic.NormNum

/-!
# Schmidt rank of binary bilinear phases

The complex matrix of amplitudes `(-1)^⟨Ax,y⟩` has rank exactly `2^rank(A)`, where
the exponent is the rank over the binary field. Repeated Walsh characters give equal rows,
and distinct Walsh characters are orthogonal. Multiplication by row- or column-dependent
nonzero factors preserves the formula.
-/

@[expose] public section

open scoped BigOperators Matrix

namespace RigorousNN.Autoregressive

/-- Walsh characters sampled at the binary frequency vector `f x` in each row. -/
def walshRows {α β : Type*} [Fintype β] (f : α → β → ZMod 2) :
    Matrix α (β → ZMod 2) ℂ :=
  fun x y => ∏ i, (-1 : ℂ) ^ ((f x i).val * (y i).val)

private lemma binaryWalshPair (u v : ZMod 2) :
    (∑ y : ZMod 2, (-1 : ℂ) ^ (u.val * y.val) * (-1 : ℂ) ^ (v.val * y.val)) =
      if u = v then 2 else 0 := by
  have h (a b : Fin 2) :
      (∑ y : Fin 2, (-1 : ℂ) ^ (a.val * y.val) * (-1 : ℂ) ^ (b.val * y.val)) =
        if a = b then 2 else 0 := by
    rw [Fin.sum_univ_two]
    fin_cases a <;> fin_cases b <;> norm_num
  exact h u v

/-- The rows have the same norm and orthogonal distinct frequencies. -/
theorem walshRows_gram {α β : Type*} [Fintype β] [DecidableEq β] (f : α → β → ZMod 2) (x z : α) :
    (walshRows f * (walshRows f)ᴴ) x z =
      if f x = f z then (2 : ℂ) ^ Fintype.card β else 0 := by
  classical
  rw [Matrix.mul_apply]
  simp only [Matrix.conjTranspose_apply, walshRows, star_prod, star_pow, star_neg, star_one,
    ← Finset.prod_mul_distrib]
  rw [← Fintype.prod_sum (fun i (y : ZMod 2) =>
    (-1 : ℂ) ^ ((f x i).val * y.val) * (-1 : ℂ) ^ ((f z i).val * y.val))]
  simp_rw [binaryWalshPair]
  by_cases h : f x = f z
  · simp [h]
  · obtain ⟨i, hi⟩ := Function.ne_iff.mp h
    rw [ite_eq_right h]
    exact Finset.prod_eq_zero (Finset.mem_univ i) (by simp [hi])

/-- Distinct frequencies are exactly the independent rows, even for a nonlinear
or noninjective choice of frequency map. -/
theorem walshRows_rank {α β : Type*} [Finite α] [Fintype β] [DecidableEq β] (f : α → β → ZMod 2) :
    (walshRows f).rank = Nat.card (Set.range f) := by
  classical
  let R := Set.range f
  let := Fintype.ofFinite R
  let W := walshRows (fun a : R => a.val)
  have hgram : W * Wᴴ = ((2 : ℂ) ^ Fintype.card β) • 1 := by
    ext x z
    rw [show (W * Wᴴ) x z = _ from walshRows_gram (fun a : R => a.val) x z,
      Matrix.smul_apply, Matrix.one_apply]
    by_cases h : x = z
    · simp [h]
    · simp [h, Subtype.coe_ne_coe.mpr h]
  have hW : W.rank = Fintype.card R := by
    refine (Matrix.rank_le_card_height W).antisymm ?_
    calc
      _ = (W * Wᴴ).rank := by
        rw [hgram, Matrix.rank_smul_of_mem_nonZeroDivisors _
          (mem_nonZeroDivisors_of_ne_zero (pow_ne_zero _ (by norm_num))), Matrix.rank_one]
      _ ≤ _ := Matrix.rank_mul_le_left _ _
  have hr : Set.range (walshRows f).row = Set.range W.row := by
    ext v
    constructor
    · rintro ⟨x, rfl⟩
      exact ⟨⟨f x, x, rfl⟩, rfl⟩
    · rintro ⟨⟨_, x, rfl⟩, rfl⟩
      exact ⟨x, rfl⟩
  rw [Matrix.rank_eq_finrank_span_row, hr, ← Matrix.rank_eq_finrank_span_row, hW,
    Nat.card_eq_fintype_card]

/-- The complex Schmidt rank of a rectangular binary bilinear phase is the cardinality
of the image of the cross matrix over `𝔽₂`. -/
theorem binaryBilinearPhase_rank {α β : Type*} [Fintype α] [Fintype β] [DecidableEq β]
    (A : Matrix β α (ZMod 2)) : (walshRows A.mulVec).rank = 2 ^ A.rank := by
  rw [walshRows_rank]
  change Nat.card A.mulVecLin.range = _
  rw [Module.natCard_eq_pow_finrank (K := ZMod 2), Nat.card_eq_fintype_card, ZMod.card]
  rfl

/-- Local weights on either side of a cut, including arbitrary local phases and
nonzero normalizations, preserve the bilinear cut-rank formula. -/
theorem weightedBinaryBilinearPhase_rank {α β : Type*} [Fintype α] [Fintype β] [DecidableEq β]
    (A : Matrix β α (ZMod 2)) (l : (α → ZMod 2) → ℂ) (r : (β → ZMod 2) → ℂ)
    (hl : ∀ x, l x ≠ 0) (hr : ∀ y, r y ≠ 0) :
    (Matrix.of (fun x y => l x * walshRows A.mulVec x y * r y)).rank = 2 ^ A.rank := by
  classical
  have hmat : Matrix.of (fun x y => l x * walshRows A.mulVec x y * r y) =
      Matrix.diagonal l * walshRows A.mulVec * Matrix.diagonal r := by
    ext x y
    simp [Matrix.mul_diagonal, Matrix.diagonal_mul]
  rw [hmat, Matrix.rank_mul_eq_left_of_det_ne_zero, Matrix.rank_mul_eq_right_of_det_ne_zero,
    binaryBilinearPhase_rank]
  · rw [Matrix.det_diagonal]
    exact Finset.prod_ne_zero_iff.mpr (fun i _ => hl i)
  · rw [Matrix.det_diagonal]
    exact Finset.prod_ne_zero_iff.mpr (fun i _ => hr i)

end RigorousNN.Autoregressive
