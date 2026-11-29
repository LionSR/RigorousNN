/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
module

public import RigorousNN.FNN.DirectionalTaylor
public import Mathlib.Analysis.Calculus.FDeriv.Prod
public import Mathlib.Algebra.Order.BigOperators.Ring.Finset

/-!
# Euclidean gradient smoothness in coordinates

The Euclidean gradient is written as a vector of partial derivatives. The
squared Euclidean Lipschitz condition avoids norm coercions between the
coordinate space used by the network and a Hilbert-space presentation.
-/

@[expose] public section

namespace RigorousNN.FNN.SimplicialGrid
open Set
open scoped NNReal BigOperators
noncomputable section

/-- Fréchet derivative represented by taking the dot product with its gradient. -/
def gradientForm {k : ℕ} (g : Fin k → ℝ) : (Fin k → ℝ) →L[ℝ] ℝ :=
  ∑ i, g i • ContinuousLinearMap.proj i

theorem gradientForm_apply {k : ℕ} (g v : Fin k → ℝ) :
    gradientForm g v = ∑ i, g i * v i := by
  simp [gradientForm]

/-- A Fréchet differentiable function whose gradient is `K`-Lipschitz in
Euclidean norm on `A`. Both squared Euclidean norms are written as coordinate
sums. The derivative is taken within `A`. -/
def EuclideanSmoothOn {k : ℕ} (A : Set (Fin k → ℝ)) (K : ℝ≥0) (f : (Fin k → ℝ) → ℝ) : Prop :=
  ∃ g : (Fin k → ℝ) → Fin k → ℝ,
    (∀ x ∈ A, HasFDerivWithinAt f (gradientForm (g x)) A x) ∧
    ∀ x ∈ A, ∀ y ∈ A, (∑ i, (g y i - g x i) ^ 2) ≤ (K : ℝ)^2 * ∑ i, (y i - x i) ^ 2

theorem EuclideanSmoothOn.diagonalRemainder {k : ℕ} {A : Set (Fin k → ℝ)}
    (hA : Convex ℝ A) {K : ℝ≥0} {f : (Fin k → ℝ) → ℝ} (hf : EuclideanSmoothOn A K f) :
    DiagonalRemainder A (fun _ => (K : ℝ)) f := by
  obtain ⟨g, hd, hl⟩ := hf
  apply diagonal_remainder_of_derivative hA hd
  intro x hx y hy
  have h := hl x hx y hy
  let u (i : Fin k) := g y i - g x i
  let v (i : Fin k) := y i - x i
  have hs : 0 ≤ ∑ i, (v i)^2 := Finset.sum_nonneg fun i _ => sq_nonneg _
  have hc := Finset.sum_mul_sq_le_sq_mul_sq Finset.univ u v
  have hb : |∑ i, u i * v i| ≤ K * ∑ i, (v i)^2 := by
    apply (sq_le_sq₀ (abs_nonneg _) (mul_nonneg K.2 hs)).mp
    rw [sq_abs]
    calc _ ≤ _ := hc
         _ ≤ ((K : ℝ)^2 * ∑ i, (v i)^2) * ∑ i, (v i)^2 := mul_le_mul_of_nonneg_right h hs
         _ = _ := by
           rw [mul_pow]
           ring_nf
           ac_rfl
  simp only [sub_apply, gradientForm_apply, Pi.sub_apply, ← Finset.sum_sub_distrib, ← sub_mul,
    ← Finset.mul_sum]
  exact hb

end
end RigorousNN.FNN.SimplicialGrid
