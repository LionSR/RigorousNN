/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
import Mathlib.Analysis.Normed.Group.Constructions
import Mathlib.Analysis.SpecialFunctions.Sqrt

/-!
# Euclidean Geometry on `Fin d → ℝ`

Shared elementary Euclidean norm and inner-product inequalities on `Fin d → ℝ` used across
universal approximation theorems (`MinWidthUAT`, `FourierBarron`):

* `sqNorm`, `dot`, `eucNorm` — squared Euclidean norm, inner product, and Euclidean norm.
* `two_mul_sqNorm_sub_dot` — paraboloid identity `2 (‖p‖² - ⟨p, x⟩) = ‖x - p‖² + ‖p‖² - ‖x‖²`.
* `abs_dot_le_eucNorm_mul`, `eucNorm_add_le`, `norm_inf_le_eucNorm`, `continuous_eucNorm`.
-/

open scoped BigOperators

namespace RigorousNN
namespace FNN

/-- Squared Euclidean norm `∑ i, (x i)^2` on `Fin d → ℝ`. -/
noncomputable def sqNorm {d : ℕ} (x : Fin d → ℝ) : ℝ :=
  ∑ i : Fin d, (x i) ^ 2

/-- Euclidean inner product `∑ i, x i * y i` on `Fin d → ℝ`. -/
noncomputable def dot {d : ℕ} (x y : Fin d → ℝ) : ℝ :=
  ∑ i : Fin d, x i * y i

/-- Euclidean norm `√(∑ i, (x i)^2)` on `Fin d → ℝ`. -/
noncomputable def eucNorm {d : ℕ} (x : Fin d → ℝ) : ℝ :=
  Real.sqrt (sqNorm x)

/-- The squared Euclidean norm is nonnegative. -/
lemma sqNorm_nonneg {d : ℕ} (x : Fin d → ℝ) : 0 ≤ sqNorm x :=
  Finset.sum_nonneg fun _ _ => sq_nonneg _

/-- The Euclidean norm is nonnegative. -/
lemma eucNorm_nonneg {d : ℕ} (x : Fin d → ℝ) : 0 ≤ eucNorm x :=
  Real.sqrt_nonneg _

/-- Squaring `eucNorm` recovers `sqNorm`. -/
lemma sq_eucNorm {d : ℕ} (x : Fin d → ℝ) : eucNorm x ^ 2 = sqNorm x :=
  Real.sq_sqrt (sqNorm_nonneg x)

lemma sqNorm_zero {d : ℕ} : sqNorm (0 : Fin d → ℝ) = 0 := by
  simp [sqNorm]

lemma eucNorm_zero {d : ℕ} : eucNorm (0 : Fin d → ℝ) = 0 := by
  simp [eucNorm, sqNorm_zero]

lemma dot_comm {d : ℕ} (x y : Fin d → ℝ) : dot x y = dot y x :=
  Finset.sum_congr rfl fun i _ => mul_comm (x i) (y i)

lemma sqNorm_add {d : ℕ} (x y : Fin d → ℝ) :
    sqNorm (x + y) = sqNorm x + 2 * dot x y + sqNorm y := by
  unfold sqNorm dot
  have h : ∑ i : Fin d, ((x + y) i) ^ 2 =
      ∑ i : Fin d, ((x i) ^ 2 + 2 * (x i * y i) + (y i) ^ 2) :=
    Finset.sum_congr rfl fun i _ => by simp only [Pi.add_apply]; ring
  rw [h, Finset.sum_add_distrib, Finset.sum_add_distrib, ← Finset.mul_sum]

lemma sqNorm_sub {d : ℕ} (x y : Fin d → ℝ) :
    sqNorm (x - y) = sqNorm x - 2 * dot x y + sqNorm y := by
  unfold sqNorm dot
  have h : ∑ i : Fin d, ((x - y) i) ^ 2 =
      ∑ i : Fin d, ((x i) ^ 2 - 2 * (x i * y i) + (y i) ^ 2) :=
    Finset.sum_congr rfl fun i _ => by simp only [Pi.sub_apply]; ring
  rw [h, Finset.sum_add_distrib, Finset.sum_sub_distrib, ← Finset.mul_sum]

lemma sqNorm_sub_comm {d : ℕ} (x y : Fin d → ℝ) :
    sqNorm (x - y) = sqNorm (y - x) :=
  Finset.sum_congr rfl fun i _ => by simp only [Pi.sub_apply]; ring

lemma eucNorm_sub_comm {d : ℕ} (x y : Fin d → ℝ) :
    eucNorm (x - y) = eucNorm (y - x) :=
  congrArg Real.sqrt (sqNorm_sub_comm x y)

lemma dot_sub_self_right {d : ℕ} (p x : Fin d → ℝ) :
    dot p (p - x) = sqNorm p - dot p x := by
  unfold dot sqNorm
  rw [← Finset.sum_sub_distrib]
  refine Finset.sum_congr rfl fun i _ => ?_
  simp only [Pi.sub_apply]
  ring

/-- Key paraboloid identity: `2 (‖p‖² - ⟨p, x⟩) = ‖x - p‖² + ‖p‖² - ‖x‖²`. -/
lemma two_mul_sqNorm_sub_dot {d : ℕ} (p x : Fin d → ℝ) :
    2 * (sqNorm p - dot p x) = sqNorm (x - p) + sqNorm p - sqNorm x := by
  rw [sqNorm_sub, dot_comm x p]
  ring

/-- Cauchy--Schwarz inequality: `|⟨x, y⟩| ≤ ‖x‖₂ ‖y‖₂`. -/
lemma abs_dot_le_eucNorm_mul {d : ℕ} (x y : Fin d → ℝ) :
    |dot x y| ≤ eucNorm x * eucNorm y := by
  have hnn : 0 ≤ ∑ i : Fin d, ∑ j : Fin d, (x i * y j - x j * y i) ^ 2 :=
    Finset.sum_nonneg fun _ _ => Finset.sum_nonneg fun _ _ => sq_nonneg _
  have hexp : ∑ i : Fin d, ∑ j : Fin d, (x i * y j - x j * y i) ^ 2 =
      2 * (sqNorm x * sqNorm y) - 2 * (dot x y) ^ 2 := by
    have h1 : ∀ i j : Fin d, (x i * y j - x j * y i) ^ 2 =
        (x i) ^ 2 * (y j) ^ 2 - 2 * ((x i * y i) * (x j * y j)) + (x j) ^ 2 * (y i) ^ 2 :=
      fun i j => by ring
    simp_rw [h1, Finset.sum_add_distrib, Finset.sum_sub_distrib, ← Finset.mul_sum,
      ← Finset.sum_mul, ← Finset.mul_sum]
    unfold sqNorm dot
    ring
  have hsq : (dot x y) ^ 2 ≤ (eucNorm x * eucNorm y) ^ 2 := by
    rw [mul_pow, sq_eucNorm, sq_eucNorm]
    linarith
  exact abs_le_of_sq_le_sq hsq (mul_nonneg (eucNorm_nonneg x) (eucNorm_nonneg y))

/-- Triangle inequality for the Euclidean norm. -/
lemma eucNorm_add_le {d : ℕ} (x y : Fin d → ℝ) :
    eucNorm (x + y) ≤ eucNorm x + eucNorm y := by
  have hdot : dot x y ≤ eucNorm x * eucNorm y :=
    le_trans (le_abs_self _) (abs_dot_le_eucNorm_mul x y)
  have hsq : sqNorm (x + y) ≤ (eucNorm x + eucNorm y) ^ 2 := by
    rw [sqNorm_add]
    nlinarith [sq_eucNorm x, sq_eucNorm y]
  calc eucNorm (x + y)
      = Real.sqrt (sqNorm (x + y)) := rfl
    _ ≤ Real.sqrt ((eucNorm x + eucNorm y) ^ 2) := Real.sqrt_le_sqrt hsq
    _ = eucNorm x + eucNorm y :=
        Real.sqrt_sq (add_nonneg (eucNorm_nonneg x) (eucNorm_nonneg y))

lemma eucNorm_le_add_eucNorm_sub {d : ℕ} (x p : Fin d → ℝ) :
    eucNorm x ≤ eucNorm p + eucNorm (x - p) := by
  have h : x = p + (x - p) := by
    ext i
    simp
  conv_lhs => rw [h]
  exact eucNorm_add_le p (x - p)

/-- The `ℓ∞` norm on `Fin d → ℝ` is bounded above by the Euclidean norm. -/
lemma norm_inf_le_eucNorm {d : ℕ} (x : Fin d → ℝ) : ‖x‖ ≤ eucNorm x := by
  rw [pi_norm_le_iff_of_nonneg (eucNorm_nonneg x)]
  intro i
  rw [Real.norm_eq_abs]
  have hle : (x i) ^ 2 ≤ sqNorm x :=
    Finset.single_le_sum (fun j _ => sq_nonneg (x j)) (Finset.mem_univ i)
  calc |x i|
      = Real.sqrt ((x i) ^ 2) := (Real.sqrt_sq_eq_abs _).symm
    _ ≤ Real.sqrt (sqNorm x) := Real.sqrt_le_sqrt hle
    _ = eucNorm x := rfl

/-- The Euclidean norm is continuous on `Fin d → ℝ`. -/
lemma continuous_eucNorm {d : ℕ} : Continuous (eucNorm (d := d)) := by
  have hsq : Continuous (sqNorm (d := d)) :=
    continuous_finsetSum _ fun i _ => (continuous_apply i).pow 2
  exact Real.continuous_sqrt.comp hsq

end FNN
end RigorousNN
