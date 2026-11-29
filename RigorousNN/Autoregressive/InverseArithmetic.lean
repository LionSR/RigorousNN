/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
module

public import RigorousNN.Autoregressive.NewtonAttention

/-!
# Arithmetic error and stopping accuracy in tied inverse attention

Errors may change adversarially at each round and need satisfy only the stated
norm bounds. A scalar comparison recurrence is attained already in dimension
one. Its smaller fixed point gives the asymptotic accuracy floor and its larger
fixed point marks the edge of the guaranteed basin.
-/

@[expose] public section

open Matrix
open scoped Matrix Matrix.Norms.L2Operator

namespace RigorousNN.Autoregressive.ParallelIteration

/-- Each Newton round uses one signed attention head and an affine skip. The
perturbation accounts for the aggregate error of that round. -/
def perturbedInverse {D : Type*} [Fintype D] (A B : Matrix D D ℝ)
    (E : ℕ → Matrix D D ℝ) : ℕ → Matrix D D ℝ
  | 0 => B
  | t + 1 => inverseHead A (perturbedInverse A B E t) + E t

/-- Scalar error propagated by successive residual squarings. -/
def errorOrbit (u x : ℝ) : ℕ → ℝ
  | 0 => x
  | t + 1 => errorOrbit u x t ^ 2 + u

theorem perturbed_residual_le {D : Type*} [Fintype D] [DecidableEq D] (A B : Matrix D D ℝ)
    (E : ℕ → Matrix D D ℝ) {u x : ℝ} (hx : ‖inverseResidual A B‖ ≤ x)
    (hu : ∀ t, ‖E t‖ * ‖A‖ ≤ u) (t : ℕ) :
    ‖inverseResidual A (perturbedInverse A B E t)‖ ≤ errorOrbit u x t := by
  induction t with
  | zero => exact hx
  | succ t ih =>
    exact (inverseHead_perturbed_norm _ _ _).trans
      (add_le_add (pow_le_pow_left₀ (norm_nonneg _) ih 2) (hu t))

/-- An explicit finite-time error certificate. A floor `a` and a basin radius
`s` may be chosen using only scalar arithmetic. The excess over the floor decays
geometrically whenever `a+s<1`. -/
theorem errorOrbit_floor_bound {u x a s : ℝ} (hu : 0 ≤ u) (hx : 0 ≤ x)
    (ha : 0 ≤ a) (hs : x ≤ s) (hfloor : a ^ 2 + u ≤ a)
    (hbasin : s ^ 2 + u ≤ s) (t : ℕ) :
    errorOrbit u x t ≤ s ∧ errorOrbit u x t ≤ a + (s+a)^t * max 0 (x-a) := by
  have hnon (k : ℕ) : 0 ≤ errorOrbit u x k := by
    cases k with
    | zero => exact hx
    | succ k => exact add_nonneg (sq_nonneg _) hu
  induction t with
  | zero =>
    refine ⟨hs, ?_⟩
    simp only [errorOrbit, pow_zero, one_mul]
    linarith [le_max_right 0 (x-a)]
  | succ t ih =>
    let y := errorOrbit u x t
    change y^2 + u ≤ s ∧ y^2 + u ≤ _
    refine ⟨(add_le_add (pow_le_pow_left₀ (hnon t) ih.1 2) le_rfl).trans hbasin, ?_⟩
    have hgap : y - a ≤ (s+a)^t * max 0 (x-a) := by dsimp [y]; linarith [ih.2]
    have hpos : 0 ≤ s+a := by linarith
    by_cases hy : y ≤ a
    · have hb := add_le_add (pow_le_pow_left₀ (hnon t) hy 2) (le_refl u)
      have hn : 0 ≤ (s+a)^(t+1) * max 0 (x-a) := by positivity
      linarith
    · have hprod : (y-a)*(y+a) ≤ ((s+a)^t * max 0 (x-a))*(s+a) := by
        exact mul_le_mul hgap (by dsimp [y]; linarith [ih.1]) (by dsimp [y]; linarith [hnon t])
          (by positivity)
      rw [pow_succ (s + a) t]
      nlinarith

/-- Closed form of the two fixed points when the local error is at most one quarter. -/
theorem inverse_error_fixed_points {u : ℝ} (hu : 0 ≤ u) (h : u ≤ 1 / 4) :
    let a := (1 - Real.sqrt (1-4*u))/2
    let b := (1 + Real.sqrt (1-4*u))/2
    0 ≤ a ∧ a ≤ b ∧ b ≤ 1 ∧ a + b = 1 ∧ a^2 + u = a ∧ b^2 + u = b := by
  have hr := Real.sq_sqrt (by linarith : 0 ≤ 1-4*u)
  have hn := Real.sqrt_nonneg (1-4*u)
  dsimp only
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_⟩ <;> nlinarith [sq_nonneg (Real.sqrt (1-4*u)-1)]

/-- The scalar worst-case recurrence occurs exactly in a one-token attention head
with a constant perturbation in its mutable estimate. -/
theorem scalar_errorOrbit_attained (u x : ℝ) (t : ℕ) :
    let I : Matrix Unit Unit ℝ := 1
    let B : Matrix Unit Unit ℝ := (1 - x) • I
    let E : ℕ → Matrix Unit Unit ℝ := fun _ => (-u) • I
    (inverseResidual I (perturbedInverse I B E t)) () () = errorOrbit u x t := by
  dsimp only
  induction t with
  | zero => simp [perturbedInverse, inverseResidual, errorOrbit]
  | succ t ih =>
    rw [perturbedInverse, inverseHead_perturbed, errorOrbit, pow_two, Matrix.sub_apply,
      Matrix.mul_apply, Fintype.sum_unique]
    simp only [Matrix.smul_apply, Matrix.one_apply_eq, smul_eq_mul, mul_one]
    rw [ih]
    ring

end RigorousNN.Autoregressive.ParallelIteration
