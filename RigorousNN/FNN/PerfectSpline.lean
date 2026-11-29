/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
module

public import RigorousNN.FNN.DirectionalTaylor
public import Mathlib.MeasureTheory.Integral.IntervalIntegral.FundThmCalculus
public import Mathlib.Analysis.SpecialFunctions.Integrals.Basic
public import Mathlib.Topology.MetricSpace.HausdorffDistance

/-!
# An extremal univariate spline invisible on a regular grid

The distance to the odd grid nodes is a triangular wave. Subtract its mean
and integrate. The resulting function is continuously differentiable with a
one-Lipschitz derivative, vanishes at every node, and reaches one eighth of a
squared mesh width at the first midpoint.
-/

@[expose] public section

namespace RigorousNN.FNN.SimplicialGrid
noncomputable section
open Set MeasureTheory

/-- Odd integer multiples of the mesh width. -/
def oddSites (h : ℝ) : Set ℝ := range (fun j : ℤ => (2 * j + 1:ℝ) * h)

private theorem odd_ne (h : ℝ) : (oddSites h).Nonempty := range_nonempty _

/-- The derivative of the alternating parabolic spline of mesh width `h`. -/
def alternatingSlope (h t : ℝ) : ℝ := Metric.infDist t (oddSites h) - h/2

theorem alternatingSlope_lipschitz (h : ℝ) : LipschitzWith 1 (alternatingSlope h) := by
  apply LipschitzWith.of_dist_le_mul
  intro x y
  have h' := (Metric.lipschitz_infDist_pt (oddSites h)).dist_le_mul x y
  simpa [alternatingSlope, Real.dist_eq] using h'

private theorem odd_dist_left {h : ℝ} (hh : 0 < h) (j : ℤ) {x : ℝ}
    (hl : 2 * j * h ≤ x) (hr : x ≤ (2 * j + 1) * h) :
    Metric.infDist x (oddSites h) = (2 * j + 1) * h - x := by
  apply le_antisymm
  · apply (Metric.infDist_le_dist_of_mem
      (Set.mem_range_self (f := fun q : ℤ => (2*q+1:ℝ) * h) j)).trans
    rw [Real.dist_eq, abs_of_nonpos (sub_nonpos.mpr hr)]
    linarith
  · apply (Metric.le_infDist (odd_ne h)).mpr
    rintro _ ⟨q, rfl⟩
    rw [Real.dist_eq]
    rcases le_or_gt j q with hq | hq
    · have e : (j:ℝ) ≤ q := by exact_mod_cast hq
      nlinarith [mul_le_mul_of_nonneg_right e hh.le, neg_le_abs (x-(2*q+1) * h)]
    · have e : (q:ℝ) + 1 ≤ j := by exact_mod_cast hq
      nlinarith [mul_le_mul_of_nonneg_right e hh.le, le_abs_self (x-(2*q+1) * h)]

private theorem odd_dist_right {h : ℝ} (hh : 0 < h) (j : ℤ) {x : ℝ}
    (hl : (2 * j + 1) * h ≤ x) (hr : x ≤ (2 * j + 2) * h) :
    Metric.infDist x (oddSites h) = x - (2 * j + 1) * h := by
  apply le_antisymm
  · apply (Metric.infDist_le_dist_of_mem
      (Set.mem_range_self (f := fun q : ℤ => (2*q+1:ℝ) * h) j)).trans
    rw [Real.dist_eq, abs_of_nonneg (sub_nonneg.mpr hl)]
  · apply (Metric.le_infDist (odd_ne h)).mpr
    rintro _ ⟨q, rfl⟩
    rw [Real.dist_eq]
    rcases le_or_gt q j with hq | hq
    · have e : (q:ℝ) ≤ j := by exact_mod_cast hq
      nlinarith [mul_le_mul_of_nonneg_right e hh.le, le_abs_self (x-(2*q+1) * h)]
    · have e : (j:ℝ) + 1 ≤ q := by exact_mod_cast hq
      nlinarith [mul_le_mul_of_nonneg_right e hh.le, neg_le_abs (x-(2*q+1) * h)]

private theorem slope_on_cell {h : ℝ} (hh : 0 < h) (i : ℕ) :
    ∃ s : ℝ, |s| = 1 ∧ ∀ x ∈ Icc ((i:ℝ) * h) ((i+1:ℝ) * h),
      alternatingSlope h x = s * ((i:ℝ) * h + h/2 - x) := by
  rcases Nat.even_or_odd i with ⟨j, hj⟩ | ⟨j, hj⟩
  · refine ⟨1, by norm_num, fun x hx => ?_⟩
    have ei : (i:ℝ) = 2*(j:ℝ) := by exact_mod_cast (show i=2 * j by omega)
    have h₁ : 2*(j:ℤ) * h ≤ x := by simpa [ei] using hx.1
    have h₂ : x ≤ (2*(j:ℤ)+1) * h := by simpa [ei] using hx.2
    rw [alternatingSlope, odd_dist_left hh (j:ℤ) h₁ h₂, ei]
    push_cast
    ring
  · refine ⟨-1, by norm_num, fun x hx => ?_⟩
    have ei : (i:ℝ) = 2*(j:ℝ)+1 := by exact_mod_cast (show i=2 * j + 1 by omega)
    have h₁ : (2*(j:ℤ)+1) * h ≤ x := by simpa [ei] using hx.1
    have h₂ : x ≤ (2*(j:ℤ)+2) * h := by
      push_cast
      rw [ei] at hx
      linarith [hx.2]
    rw [alternatingSlope, odd_dist_right hh (j:ℤ) h₁ h₂, ei]
    push_cast
    ring

/-- Alternating parabolic spline with zero values at the grid nodes. -/
def alternatingSpline (h x : ℝ) : ℝ := ∫ t in 0..x, alternatingSlope h t

theorem alternatingSpline_deriv (h x : ℝ) :
    HasDerivAt (alternatingSpline h) (alternatingSlope h x) x :=
  ((alternatingSlope_lipschitz h).continuous.integral_hasStrictDerivAt 0 x).hasDerivAt

theorem alternatingSpline_zero {h : ℝ} (hh : 0 < h) (i : ℕ) :
    alternatingSpline h ((i:ℝ) * h) = 0 := by
  induction i with
  | zero => simp [alternatingSpline]
  | succ i ih =>
    have hc := (alternatingSlope_lipschitz h).continuous
    let a := (i:ℝ) * h
    obtain ⟨s, _, hs⟩ := slope_on_cell hh i
    have he : (∫ x in a..a+h, alternatingSlope h x) = ∫ x in a..a+h, s*(a+h/2-x) := by
      apply intervalIntegral.integral_congr
      intro x hx
      rw [uIcc_of_le (by linarith)] at hx
      apply hs
      exact ⟨hx.1, by dsimp [a] at hx; linarith [hx.2]⟩
    rw [intervalIntegral.integral_const_mul, intervalIntegral.integral_sub
      (f := fun _ => a+h/2) (g := fun x : ℝ => x) (continuous_const.intervalIntegrable _ _)
      (continuous_id.intervalIntegrable _ _), intervalIntegral.integral_const, integral_id] at he
    simp only [smul_eq_mul] at he
    have hz : (∫ x in a..a+h, alternatingSlope h x) = 0 := by rw [he]; ring
    have hcombine := intervalIntegral.integral_add_adjacent_intervals (μ := volume)
      (hc.intervalIntegrable 0 a) (hc.intervalIntegrable a (a+h))
    change (∫ t in 0..a, alternatingSlope h t) = 0 at ih
    rw [hz, ih, add_zero] at hcombine
    simpa [alternatingSpline, a, add_mul] using hcombine.symm

theorem alternatingSpline_midpoint {h : ℝ} (hh : 0 < h) :
    alternatingSpline h (h/2) = h^2/8 := by
  have he : (∫ x in 0..h/2, alternatingSlope h x) = ∫ x in 0..h/2, h/2-x := by
    apply intervalIntegral.integral_congr
    intro x hx
    rw [uIcc_of_le (by linarith)] at hx
    have h₁ : 2*(0:ℤ) * h ≤ x := by simpa using hx.1
    have h₂ : x ≤ (2*(0:ℤ)+1) * h := by simpa using (show x ≤ h by linarith [hx.2])
    rw [alternatingSlope, odd_dist_left hh 0 h₁ h₂]
    push_cast
    ring
  rw [alternatingSpline, he, intervalIntegral.integral_sub (f := fun _ => h/2) (g := fun x : ℝ => x)
    (continuous_const.intervalIntegrable _ _) (continuous_id.intervalIntegrable _ _)]
  rw [intervalIntegral.integral_const, integral_id, smul_eq_mul]
  ring


/-- The extremal error at every relative position of every grid cell. -/
theorem alternatingSpline_cell_abs {h : ℝ} (hh : 0 < h) (i : ℕ) {t : ℝ}
    (ht : t ∈ Icc 0 1) :
    |alternatingSpline h (((i:ℝ)+t) * h)| = t*(1-t) * h^2/2 := by
  let a := (i:ℝ) * h
  have hc := (alternatingSlope_lipschitz h).continuous
  obtain ⟨s, hs, hcell⟩ := slope_on_cell hh i
  have he : (∫ x in a..a+t*h, alternatingSlope h x) = ∫ x in a..a+t*h, s*(a+h/2-x) := by
    apply intervalIntegral.integral_congr
    intro x hx
    rw [uIcc_of_le (by linarith [mul_nonneg ht.1 hh.le])] at hx
    apply hcell
    refine ⟨hx.1, ?_⟩
    have ht' := mul_le_mul_of_nonneg_right ht.2 hh.le
    dsimp [a] at hx
    linarith [hx.2]
  rw [intervalIntegral.integral_const_mul, intervalIntegral.integral_sub
    (f := fun _ => a+h/2) (g := fun x : ℝ => x) (continuous_const.intervalIntegrable _ _)
    (continuous_id.intervalIntegrable _ _), intervalIntegral.integral_const, integral_id,
    smul_eq_mul] at he
  have hz := alternatingSpline_zero hh i
  change (∫ x in 0..a, alternatingSlope h x) = 0 at hz
  have hcombine := intervalIntegral.integral_add_adjacent_intervals (μ := volume)
    (hc.intervalIntegrable 0 a) (hc.intervalIntegrable a (a+t*h))
  rw [hz, zero_add, he] at hcombine
  rw [alternatingSpline, add_mul]
  change |∫ x in 0..a+t*h, alternatingSlope h x| = _
  rw [← hcombine, abs_mul, hs, one_mul]
  have hq : (a+t*h-a)*(a+h/2) - ((a+t*h)^2-a^2)/2 = t*(1-t) * h^2/2 := by ring
  rw [hq, abs_of_nonneg (div_nonneg (mul_nonneg (mul_nonneg ht.1 (sub_nonneg.mpr ht.2))
    (sq_nonneg _)) (by norm_num))]

/-- Uniform quadratic Taylor control, valid on the entire real line. -/
theorem alternatingSpline_tangent (h x y : ℝ) :
    |alternatingSpline h y - alternatingSpline h x - alternatingSlope h x * (y-x)| ≤ (y-x)^2/2 := by
  let D (t : ℝ) := alternatingSlope h t • (ContinuousLinearMap.id ℝ ℝ)
  have hd (t : ℝ) : HasFDerivAt (alternatingSpline h) (D t) t := by
    convert (alternatingSpline_deriv h t).hasFDerivAt using 1
    ext
    simp [D, mul_comm]
  have hD : LipschitzWith 1 D := by
    apply LipschitzWith.of_dist_le_mul
    intro t s
    have := (alternatingSlope_lipschitz h).dist_le_mul t s
    have e : D t - D s =
        (alternatingSlope h t - alternatingSlope h s) • ContinuousLinearMap.id ℝ ℝ := by
      ext
      simp [D]
    rw [dist_eq_norm, e, norm_smul]
    simpa [Real.dist_eq] using this
  have e := lipschitz_derivative_remainder convex_univ
    (fun t _ => (hd t).hasFDerivWithinAt) hD.lipschitzOnWith (mem_univ x) (mem_univ y)
  simpa [D, Real.norm_eq_abs, sq_abs] using e

end
end RigorousNN.FNN.SimplicialGrid
