/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
module

public import Mathlib.Analysis.Calculus.Deriv.Comp
public import Mathlib.Analysis.Calculus.Deriv.MeanValue
public import Mathlib.Analysis.Calculus.Deriv.Pow
public import Mathlib.Analysis.Calculus.Deriv.AffineMap
public import Mathlib.Analysis.Normed.Affine.AddTorsor
public import Mathlib.Tactic.Linarith

/-!
# Quadratic tangent bounds for interpolation on convex domains

Derivative information is needed only within the domain. Both operator-norm
Lipschitz derivatives and directional anisotropic curvature estimates imply
the half-quadratic Taylor remainder.
-/

@[expose] public section

namespace RigorousNN.FNN.SimplicialGrid
open Set
open scoped BigOperators NNReal

variable {V : Type*} [NormedAddCommGroup V] [NormedSpace ℝ V]
variable {A : Set V} {f : V → ℝ} {D : V → V →L[ℝ] ℝ}

private theorem line_remainder (hA : Convex ℝ A) (hf : ∀ z ∈ A, HasFDerivWithinAt f (D z) A z)
    {x y : V} (hx : x ∈ A) (hy : y ∈ A) (C : ℝ)
    (hdir : ∀ t ∈ Icc (0 : ℝ) 1,
      |(D (AffineMap.lineMap x y t) - D x) (y - x)| ≤ C * t) :
    |f y - f x - D x (y - x)| ≤ C / 2 := by
  let p : ℝ → V := AffineMap.lineMap x y
  have hmem : MapsTo p (Icc 0 1) A := fun _ ht => hA.lineMap_mem hx hy ht
  let slope := D x (y-x)
  have dh (t : ℝ) (ht : t ∈ Icc (0 : ℝ) 1) :
      HasDerivWithinAt (fun u => f (p u)) (D (p t) (y-x)) (Icc 0 1) t :=
    (hf _ (hmem ht)).comp_hasDerivWithinAt t AffineMap.hasDerivWithinAt_lineMap hmem
  have go (s : ℝ) (hs : s = 1 ∨ s = -1) :
      s * f x ≤ s * (f y - slope) + C / 2 := by
    let q (t : ℝ) := s * (f (p t) - t*slope) + C*t^2/2
    let v (t : ℝ) := s * (D (p t) (y-x) - slope) + C*t
    have dq (t) (ht : t ∈ Icc (0 : ℝ) 1) : HasDerivWithinAt q (v t) (Icc 0 1) t := by
      have d₁ := ((dh t ht).sub ((hasDerivAt_id t).mul_const slope).hasDerivWithinAt).const_mul s
      have d₂ := ((((hasDerivAt_id t).pow 2).const_mul C).div_const 2).hasDerivWithinAt
        (s := Icc 0 1)
      convert d₁.add d₂ using 1 <;> simp [q, v, Pi.add_def]
      ring
    have hmono : MonotoneOn q (Icc 0 1) := by
      apply monotoneOn_of_hasDerivWithinAt_nonneg (f' := v) (convex_Icc _ _)
        (fun t ht => (dq t ht).continuousWithinAt)
        (fun t ht => (dq t (interior_subset ht)).mono interior_subset)
      intro t ht
      have h := abs_le.mp (hdir t (interior_subset ht))
      simp only [sub_apply] at h
      dsimp [v, slope, p]
      rcases hs with rfl | rfl <;> linarith [h.1, h.2]
    have e := hmono (left_mem_Icc.mpr zero_le_one) (right_mem_Icc.mpr zero_le_one) zero_le_one
    simpa [q, p] using e
  have h₁ := go 1 (Or.inl rfl)
  have h₂ := go (-1) (Or.inr rfl)
  rw [abs_le]
  dsimp [slope] at h₁ h₂
  constructor <;> linarith

/-- The standard smoothness inequality on an arbitrary convex subset of a real
normed space, allowing Fréchet derivatives taken within that subset. -/
theorem lipschitz_derivative_remainder (hA : Convex ℝ A)
    (hf : ∀ z ∈ A, HasFDerivWithinAt f (D z) A z) {K : ℝ≥0} (hD : LipschitzOnWith K D A)
    {x y : V} (hx : x ∈ A) (hy : y ∈ A) :
    |f y - f x - D x (y - x)| ≤ (K : ℝ) * ‖y-x‖^2 / 2 := by
  apply line_remainder hA hf hx hy
  intro t ht
  let p := AffineMap.lineMap x y t
  have hp := hA.lineMap_mem hx hy ht
  have h := hD.dist_le_mul p hp x hx
  rw [dist_eq_norm, dist_comm p x, dist_left_lineMap, Real.norm_eq_abs, abs_of_nonneg ht.1,
    dist_eq_norm, norm_sub_rev x y] at h
  calc |(D p - D x) (y - x)| ≤ ‖D p - D x‖ * ‖y-x‖ := (D p - D x).le_opNorm _
       _ ≤ ((K : ℝ) * (t * ‖y-x‖)) * ‖y-x‖ := mul_le_mul_of_nonneg_right h (norm_nonneg _)
       _ = _ := by ring

/-- Taylor error controlled by a diagonal quadratic form in the mesh coordinates. -/
def DiagonalRemainder {k : ℕ} (A : Set (Fin k → ℝ)) (K : Fin k → ℝ)
    (f : (Fin k → ℝ) → ℝ) : Prop :=
  ∀ x ∈ A, ∃ L : (Fin k → ℝ) →ₗ[ℝ] ℝ, ∀ y ∈ A,
    |f y - f x - L (y - x)| ≤ (∑ i, K i * (y i - x i)^2) / 2

/-- A directional derivative bound supplies the anisotropic remainder. In
particular, mixed-coordinate effects must obey the stated quadratic bound. -/
theorem diagonal_remainder_of_derivative {k : ℕ} {S : Set (Fin k → ℝ)}
    (hS : Convex ℝ S) {f : (Fin k → ℝ) → ℝ} {D : (Fin k → ℝ) → (Fin k → ℝ) →L[ℝ] ℝ}
    (hf : ∀ z ∈ S, HasFDerivWithinAt f (D z) S z) (K : Fin k → ℝ)
    (hD : ∀ x ∈ S, ∀ y ∈ S,
      |(D y - D x) (y - x)| ≤ ∑ i, K i * (y i - x i) ^ 2) :
    DiagonalRemainder S K f := by
  intro x hx
  refine ⟨(D x).toLinearMap, fun y hy => ?_⟩
  apply line_remainder hS hf hx hy
  intro t ht
  let p := AffineMap.lineMap x y t
  have hp := hS.lineMap_mem hx hy ht
  have h := hD x hx p hp
  rcases eq_or_lt_of_le ht.1 with he | hpos
  · subst t
    simp
  have hdiff : p-x = t • (y-x) := by simp [p, AffineMap.lineMap_apply_module']
  have hcoord (i : Fin k) : p i - x i = t * (y i - x i) := congrFun hdiff i
  rw [hdiff, map_smul, smul_eq_mul, abs_mul, abs_of_pos hpos] at h
  simp only [hcoord, mul_pow] at h
  have hsum : ∑ i, K i * (t^2 * (y i-x i)^2) = t^2 * ∑ i, K i * (y i-x i)^2 := by
    rw [Finset.mul_sum]
    apply Finset.sum_congr rfl
    intro i _
    ring
  rw [hsum, sq, mul_assoc] at h
  exact ((mul_le_mul_iff_right₀ hpos).mp h).trans_eq (mul_comm _ _)

end RigorousNN.FNN.SimplicialGrid
