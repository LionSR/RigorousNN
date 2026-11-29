/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
module

public import Mathlib.Data.Nat.ModEq
public import Mathlib.LinearAlgebra.Matrix.Block
public import Mathlib.LinearAlgebra.Matrix.Rank

/-! # Exact dot-product width for causal diagonal reference log-odds -/

@[expose] public section
namespace RigorousNN.Autoregressive.CausalDiagonal

open Matrix Finset
open scoped Matrix

variable {F : Type*} [Field F] {n d : ℕ}

/-- The causal mask observes the diagonal and all earlier ordinary keys. -/
def Agrees (M : Matrix (Fin n) (Fin n) F) (a : Fin n → F) : Prop :=
  ∀ i j, j ≤ i → M i j = if i = j then a i else 0

/-- Hidden entries above the diagonal have no influence on the determinant. -/
theorem det_of_agrees {M : Matrix (Fin n) (Fin n) F} {a : Fin n → F} (h : Agrees M a) :
    M.det = ∏ i, a i := by
  have ht : M.IsUpperTriangular := fun i j hji => by
    have hij : i ≠ j := ne_of_gt hji
    simpa only [ite_eq_right hij] using h i j (le_of_lt hji)
  rw [Matrix.det_of_isUpperTriangular ht]
  exact prod_congr rfl fun i _ => by simpa using h i i le_rfl

/-- Every completion has full rank if all observed diagonal entries are nonzero. -/
theorem rank_of_agrees {M : Matrix (Fin n) (Fin n) F} {a : Fin n → F}
    (ha : ∀ i, a i ≠ 0) (h : Agrees M a) : M.rank = n := by
  have hd : M.det ≠ 0 := by
    rw [det_of_agrees h]
    exact prod_ne_zero_iff.mpr fun i _ => ha i
  simpa using M.rank_of_isUnit ((Matrix.isUnit_iff_isUnit_det M).mpr (isUnit_iff_ne_zero.mpr hd))

/-- A constant diagonal has determinant `A^n` for every assignment of the hidden scores. -/
theorem det_eq_pow {M : Matrix (Fin n) (Fin n) F} {A : F}
    (h : Agrees M (fun _ => A)) : M.det = A ^ n := by simpa using det_of_agrees h

/-- Any width at least the number of ordinary sites realizes the completed
diagonal. Queries and keys use the first `n` coordinates of the larger width. -/
theorem exists_diagonal_factors (a : Fin n → F) (hw : n ≤ d) :
    ∃ Q K : Matrix (Fin n) (Fin d) F, Q * K.transpose = Matrix.diagonal a := by
  classical
  let Q : Matrix (Fin n) (Fin d) F := fun i t => if t = i.castLE hw then a i else 0
  let K : Matrix (Fin n) (Fin d) F := fun i t => if t = i.castLE hw then 1 else 0
  refine ⟨Q, K, ?_⟩
  ext i j
  simp only [Matrix.mul_apply, Matrix.transpose_apply]
  by_cases h : i = j
  · subst j
    simp [Q, K, Matrix.diagonal]
  · simp [Q, K, Matrix.diagonal, h, Ne.symm h]

/-- Sharp width for a rooted causal mask. Keys in the second factor are the
ordinary keys minus the always-visible reference key. -/
theorem width_iff {A : F} (hA : A ≠ 0) :
    (∃ Q K : Matrix (Fin n) (Fin d) F, Agrees (Q * K.transpose) (fun _ => A)) ↔ n ≤ d := by
  constructor
  · rintro ⟨Q, K, h⟩
    rw [← rank_of_agrees (fun _ => hA) h]
    exact (Matrix.rank_mul_le_left Q K.transpose).trans Q.rank_le_width
  · intro hw
    obtain ⟨Q, K, h⟩ := exists_diagonal_factors (fun _ => A) hw
    refine ⟨Q, K, ?_⟩
    rw [h]
    exact fun _ _ _ => rfl

/-- With an arbitrary shared reference key, subtracting its score from each
ordinary score gives precisely the differenced-key factorization. -/
theorem sub_reference_score (Q K : Matrix (Fin n) (Fin d) F) (ref : Fin d → F) (i j : Fin n) :
    (Q * K.transpose) i j - (Q *ᵥ ref) i =
      (Q * (Matrix.of (fun j t => K j t - ref t)).transpose) i j := by
  simp only [Matrix.mul_apply, Matrix.transpose_apply, Matrix.of_apply, Matrix.mulVec,
    dotProduct, mul_sub, sum_sub_distrib]

/-- Window radius zero observes only the current ordinary key. Each increase
of the radius exposes one additional preceding key where available. -/
def WindowAgrees (W : ℕ) (M : Matrix (Fin n) (Fin n) F) (a : Fin n → F) : Prop :=
  ∀ i j, j ≤ i → i.val - j.val ≤ W → M i j = if i = j then a i else 0

private theorem colored_factors (a : Fin n → F) (c : Fin n → Fin d) :
    ∃ Q K : Matrix (Fin n) (Fin d) F, ∀ i j,
      (Q * K.transpose) i j = if c i = c j then a i else 0 := by
  let Q : Matrix (Fin n) (Fin d) F := fun i t => if t = c i then a i else 0
  let K : Matrix (Fin n) (Fin d) F := fun i t => if t = c i then 1 else 0
  refine ⟨Q, K, fun i j => ?_⟩
  simp only [Matrix.mul_apply, Matrix.transpose_apply]
  by_cases h : c i = c j
  · simp [Q, K, h]
  · simp [Q, K, h, Ne.symm h]

/-- The exact causal-window width is the number of ordinary keys that can
occur together in the longest visible window. The reference is visible in every row. -/
theorem window_width_iff (W : ℕ) {a : Fin n → F} (ha : ∀ i, a i ≠ 0) :
    (∃ Q K : Matrix (Fin n) (Fin d) F, WindowAgrees W (Q * K.transpose) a) ↔
      min n (W + 1) ≤ d := by
  constructor
  · rintro ⟨Q, K, h⟩
    let c := Fin.castLE (min_le_left n (W + 1))
    let M := (Q * K.transpose).submatrix c c
    have hM : Agrees M (fun i => a (c i)) := by
      intro i j hji
      have hij := h (c i) (c j) (by exact hji) (by
        change i.val - j.val ≤ W
        have := i.isLt
        omega)
      simpa only [M, Matrix.submatrix_apply, c, Fin.castLE_inj] using hij
    rw [← rank_of_agrees (fun i => ha (c i)) hM]
    exact ((Q * K.transpose).rank_submatrix_le c c).trans
      ((Matrix.rank_mul_le_left _ _).trans Q.rank_le_width)
  · intro hw
    by_cases hn : n ≤ W + 1
    · obtain ⟨Q, K, h⟩ := exists_diagonal_factors a (by simpa [min_eq_left hn] using hw)
      refine ⟨Q, K, ?_⟩
      rw [h]
      exact fun _ _ _ _ => rfl
    · have hWd : W + 1 ≤ d := by simpa [min_eq_right (by omega : W + 1 ≤ n)] using hw
      let c (i : Fin n) : Fin d := (⟨i.val % (W + 1), Nat.mod_lt _ (Nat.succ_pos W)⟩ :
        Fin (W + 1)).castLE hWd
      obtain ⟨Q, K, h⟩ := colored_factors a c
      refine ⟨Q, K, fun i j hji hsep => ?_⟩
      have heq : c i = c j ↔ i = j := by
        constructor
        · intro hij
          have hmod : Nat.ModEq (W + 1) i.val j.val := congrArg Fin.val hij
          exact Fin.ext (le_antisymm (hmod.le_of_lt_add (by omega)) hji)
        · exact congrArg c
      simpa only [heq] using h i j

end RigorousNN.Autoregressive.CausalDiagonal
