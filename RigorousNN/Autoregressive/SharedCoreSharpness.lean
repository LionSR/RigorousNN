/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
module

public import RigorousNN.Autoregressive.SharedCoreTesting
public import Mathlib.LinearAlgebra.Vandermonde
public import Mathlib.Algebra.BigOperators.Fin

/-! # The finite equivalence horizon is attained by diagonal unary models -/

@[expose] public section
namespace RigorousNN.Autoregressive.SharedCore

open Finset Matrix
open scoped Matrix

variable {K : Type*} [Field K]

/-- A unary diagonal linear recurrence. Each hidden coordinate is multiplied
by its own rate at every step. The readout adds these coordinates. -/
def diagonalModes {d : ℕ} (rate weight : Fin d → K) : SharedCore K Unit (Fin d → K) where
  initial := weight
  transition _ := LinearMap.pi fun b => rate b • LinearMap.proj b
  readout := ∑ b, LinearMap.proj b

theorem diagonalModes_advance {d : ℕ} (rate weight : Fin d → K) (w : List Unit)
    (x : Fin d → K) (b : Fin d) :
    (diagonalModes rate weight).advance w x b = rate b ^ w.length * x b := by
  induction w generalizing x with
  | nil => simp
  | cons a w ih =>
    rw [advance_cons, ih]
    change _ * (rate b * x b) = _
    simp [pow_succ, mul_assoc]

theorem diagonalModes_score {d : ℕ} (rate weight : Fin d → K) (w : List Unit) :
    (diagonalModes rate weight).score w = ∑ b, rate b ^ w.length * weight b := by
  unfold score
  change (∑ b : Fin d, LinearMap.proj (R := K) b) _ = _
  simp only [LinearMap.sum_apply, LinearMap.proj_apply, diagonalModes_advance]
  rfl

/-- Prescribe the first `d+e` differences between two diagonal recurrences
at any distinct rates. The proof solves a transposed Vandermonde system. -/
theorem interpolate_difference {d e : ℕ} (rate : Fin (d + e) → K)
    (hr : Function.Injective rate) (y : Fin (d + e) → K) :
    ∃ (u : Fin d → K) (v : Fin e → K), ∀ (w : List Unit) (hw : w.length < d + e),
      (diagonalModes (fun i => rate (Fin.castAdd e i)) u).score w -
        (diagonalModes (fun j => rate (Fin.natAdd d j)) v).score w = y ⟨w.length, hw⟩ := by
  classical
  let B := (Matrix.vandermonde rate).transpose
  have hB : IsUnit B.det := by
    rw [isUnit_iff_ne_zero, show B.det = (Matrix.vandermonde rate).det from Matrix.det_transpose _]
    exact Matrix.det_vandermonde_ne_zero_iff.mpr hr
  obtain ⟨c, hc⟩ := (Matrix.mulVec_surjective_iff_isUnit.mpr
    ((Matrix.isUnit_iff_isUnit_det B).mpr hB)) y
  refine ⟨fun i => c (Fin.castAdd e i), fun j => -c (Fin.natAdd d j), fun w hw => ?_⟩
  have h := congrFun hc (⟨w.length, hw⟩ : Fin (d + e))
  simp only [B, Matrix.mulVec, dotProduct, Matrix.transpose_apply, Matrix.vandermonde_apply] at h
  rw [Fin.sum_univ_add] at h
  simpa only [diagonalModes_score, mul_neg, sum_neg_distrib, sub_neg_eq_add] using h

/-- One cannot shorten the equivalence horizon even with a one-letter alphabet
and diagonal state updates. Any distinct prescribed rates can be used. -/
theorem short_horizon_sharp {d e : ℕ} (hde : 0 < d + e) (rate : Fin (d + e) → K)
    (hr : Function.Injective rate) :
    ∃ (u : Fin d → K) (v : Fin e → K),
      let M := diagonalModes (fun i => rate (Fin.castAdd e i)) u
      let N := diagonalModes (fun j => rate (Fin.natAdd d j)) v
      (∀ w, w.length + 1 < d + e → M.score w = N.score w) ∧
      ∃ w : List Unit, w.length + 1 = d + e ∧ M.score w - N.score w = 1 := by
  let y (i : Fin (d + e)) : K := if i.val + 1 = d + e then 1 else 0
  obtain ⟨u, v, huv⟩ := interpolate_difference rate hr y
  refine ⟨u, v, fun w hw => sub_eq_zero.mp ?_, List.replicate (d + e - 1) (), by simp; omega, ?_⟩
  · rw [huv w (by omega)]
    exact ite_eq_right (show w.length + 1 ≠ d + e from hw.ne)
  · rw [huv _ (by simp; omega)]
    simp [y, Nat.sub_add_cancel hde]

end RigorousNN.Autoregressive.SharedCore
