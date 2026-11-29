/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
module

public import RigorousNN.FNN.EuclideanCurvature
public import Mathlib.Analysis.InnerProductSpace.PiL2
public import Mathlib.MeasureTheory.Integral.IntervalIntegral.FundThmCalculus
public import Mathlib.Analysis.SpecialFunctions.Integrals.Basic

/-!
# Euclidean smooth functions supported inside a coordinate cube

A rescaled quartic bump has globally Lipschitz Euclidean gradient, vanishes
outside a ball in the sup norm, and attains a dimension-independent fraction
of its squared radius at the center.
-/

@[expose] public section

namespace RigorousNN.FNN.SimplicialGrid
noncomputable section
open Set MeasureTheory
open scoped BigOperators NNReal

private def posPrimitive (t : ℝ) := ∫ s in 0..t, 2 * max s 0

private lemma primitive_deriv (t : ℝ) : HasDerivAt posPrimitive (2 * max t 0) t := by
  have hc : Continuous (fun s : ℝ => 2 * max s 0) := by fun_prop
  exact (hc.integral_hasStrictDerivAt 0 t).hasDerivAt

private lemma primitive_zero {t : ℝ} (ht : t ≤ 0) : posPrimitive t = 0 := by
  unfold posPrimitive
  calc _ = ∫ _ in 0..t, (0:ℝ) := by
         apply intervalIntegral.integral_congr
         intro s hs
         rw [uIcc_of_ge ht] at hs
         simp [max_eq_right hs.2]
       _ = _ := by simp

private lemma primitive_one : posPrimitive 1 = 1 := by
  unfold posPrimitive
  calc _ = ∫ s in (0:ℝ)..1, 2*s := by
         apply intervalIntegral.integral_congr
         intro s hs
         rw [uIcc_of_le zero_le_one] at hs
         simp [max_eq_left hs.1]
       _ = _ := by rw [intervalIntegral.integral_const_mul, integral_id]; norm_num

private def ballGate {V : Type*} [NormedAddCommGroup V] (x : V) : ℝ := max (1 - ‖x‖^2) 0

private theorem ballGate_lip {V : Type*} [NormedAddCommGroup V] (x y : V) :
    |ballGate x - ballGate y| ≤ 2*‖x-y‖ := by
  wlog hxy : ‖x‖ ≤ ‖y‖ generalizing x y
  · simpa only [abs_sub_comm (ballGate y), norm_sub_rev y] using this y x (le_of_not_ge hxy)
  have hd := norm_sub_norm_le y x
  rw [norm_sub_rev y x] at hd
  by_cases hy : ‖y‖ ≤ 1
  · have hx := hxy.trans hy
    rw [ballGate, ballGate,
      max_eq_left (by nlinarith [(sq_le_sq₀ (norm_nonneg x) zero_le_one).mpr hx]),
      max_eq_left (by nlinarith [(sq_le_sq₀ (norm_nonneg y) zero_le_one).mpr hy])]
    rw [abs_of_nonneg (by nlinarith [(sq_le_sq₀ (norm_nonneg x) (norm_nonneg y)).mpr hxy])]
    nlinarith [mul_le_mul_of_nonneg_left (show ‖x‖+‖y‖ ≤ 2 by linarith) (sub_nonneg.mpr hxy)]
  · have hy' : 1 ≤ ‖y‖ := (le_of_not_ge hy)
    have hg : ballGate y = 0 :=
      max_eq_right (by nlinarith [(sq_le_sq₀ zero_le_one (norm_nonneg y)).mpr hy'])
    rw [hg, sub_zero, abs_of_nonneg (le_max_right _ _)]
    dsimp [ballGate]
    apply max_le _ (by positivity)
    nlinarith [sq_nonneg (‖x‖-1)]

private theorem kernel_gradient_lip {V : Type*} [NormedAddCommGroup V] [NormedSpace ℝ V] (x y : V) :
    ‖ballGate x • x - ballGate y • y‖ ≤ 3*‖x-y‖ := by
  wlog hxy : ‖x‖ ≤ ‖y‖ generalizing x y
  · simpa only [norm_sub_rev (ballGate y • y), norm_sub_rev y] using this y x (le_of_not_ge hxy)
  by_cases hx : ‖x‖ ≤ 1
  · have he : ballGate x • x - ballGate y • y =
        (ballGate x - ballGate y) • x + ballGate y • (x-y) := by
      rw [sub_smul, smul_sub]
      abel
    rw [he]
    apply (norm_add_le _ _).trans
    rw [norm_smul, norm_smul, Real.norm_eq_abs, Real.norm_eq_abs,
      abs_of_nonneg (show 0 ≤ ballGate y from le_max_right _ _)]
    have h := mul_le_mul (ballGate_lip x y) hx (norm_nonneg x) (by positivity)
    have hy : ballGate y ≤ 1 := max_le (by nlinarith [sq_nonneg ‖y‖]) zero_le_one
    linarith [mul_le_mul_of_nonneg_right hy (norm_nonneg (x-y))]
  · have hg (z : V) (hz : 1 ≤ ‖z‖) : ballGate z = 0 :=
      max_eq_right (by nlinarith [(sq_le_sq₀ zero_le_one (norm_nonneg z)).mpr hz])
    simp [hg x (le_of_not_ge hx), hg y ((le_of_not_ge hx).trans hxy)]

private def unitVector {k : ℕ} (c : Fin k → ℝ) (r : ℝ) (x : Fin k → ℝ) (i : Fin k) : ℝ :=
  (x i - c i) / r

private def smoothBall {k : ℕ} (c : Fin k → ℝ) (r : ℝ) (x : Fin k → ℝ) : ℝ :=
  (r^2/12) * posPrimitive (1 - ∑ i, (unitVector c r x i)^2)

private theorem smoothBall_center {k : ℕ} (c : Fin k → ℝ) (r : ℝ) : smoothBall c r c = r^2/12 := by
  simp [smoothBall, unitVector, primitive_one]

private theorem smoothBall_outside {k : ℕ} (c x : Fin k → ℝ) {r : ℝ} (hr : 0 < r)
    (hout : r ≤ dist c x) : smoothBall c r x = 0 := by
  suffices h : 1 ≤ ∑ i, (unitVector c r x i)^2 by
    simp [smoothBall, primitive_zero (sub_nonpos.mpr h)]
  by_contra! h
  apply hout.not_gt
  apply (dist_pi_lt_iff hr).mpr
  intro i
  have hi := Finset.single_le_sum (fun j (_ : j ∈ Finset.univ) => sq_nonneg (unitVector c r x j))
    (Finset.mem_univ i)
  have hv : |unitVector c r x i| < 1 := by
    nlinarith [sq_abs (unitVector c r x i), abs_nonneg (unitVector c r x i)]
  rw [unitVector, abs_div, abs_of_pos hr, div_lt_one hr, abs_sub_comm] at hv
  simpa only [Real.dist_eq] using hv


private theorem smoothBall_euclidean {k : ℕ} (c : Fin k → ℝ) {r : ℝ} (hr : 0 < r) :
    EuclideanSmoothOn Set.univ 1 (smoothBall c r) := by
  let W (x : Fin k → ℝ) : EuclideanSpace ℝ (Fin k) := WithLp.toLp 2 (unitVector c r x)
  let g (x : Fin k → ℝ) (i : Fin k) := -(r/3) * (ballGate (W x) * W x i)
  have hgate (x) : ballGate (W x) = max (1 - ∑ i, (unitVector c r x i)^2) 0 := by
    simp [ballGate, EuclideanSpace.real_norm_sq_eq, W]
  refine ⟨g, fun x _ => ?_, fun x _ y _ => ?_⟩
  · let v (i : Fin k) := unitVector c r x i
    have hu (i : Fin k) : HasFDerivAt (fun y => unitVector c r y i)
        ((1/r) • (ContinuousLinearMap.proj i : (Fin k → ℝ) →L[ℝ] ℝ)) x := by
      have h := ((hasFDerivAt_apply (𝕜 := ℝ) i x).sub_const (c i)).const_smul (1/r)
      simpa [unitVector, Pi.smul_def, div_eq_mul_inv, mul_comm] using h
    have hpow (i : Fin k) : HasFDerivAt (fun y => (unitVector c r y i)^2)
        ((2 * v i / r) • (ContinuousLinearMap.proj i : (Fin k → ℝ) →L[ℝ] ℝ)) x := by
      have h := ((hasDerivAt_id (v i)).pow 2).comp_hasFDerivAt x (hu i)
      convert h using 1
      · rfl
      · norm_num [smul_smul, div_eq_mul_inv, mul_assoc]
    have hs := (HasFDerivAt.fun_sum (u := Finset.univ) (fun i _ => hpow i)).const_sub 1
    have hd := ((primitive_deriv _).comp_hasFDerivAt x hs).const_smul (r^2/12)
    apply HasFDerivAt.hasFDerivWithinAt
    convert hd using 1
    · rfl
    ext w
    simp only [gradientForm_apply, g, hgate, v, smul_apply,
      smul_eq_mul, neg_apply, sum_apply, ContinuousLinearMap.proj_apply]
    simp only [Finset.mul_sum, W, mul_neg, ← Finset.sum_neg_distrib]
    apply Finset.sum_congr rfl
    intro i _
    field_simp
    ring
  · let X : EuclideanSpace ℝ (Fin k) := WithLp.toLp 2 (fun i => y i-x i)
    let V : EuclideanSpace ℝ (Fin k) := WithLp.toLp 2 (fun i => g y i-g x i)
    have hV : V = -(r/3) • (ballGate (W y) • W y - ballGate (W x) • W x) := by
      ext i
      change -(r/3)*(ballGate (W y)*W y i) - (-(r/3)*(ballGate (W x)*W x i)) =
        -(r/3)*(ballGate (W y)*W y i - ballGate (W x)*W x i)
      ring
    have hW : W y-W x = (1/r) • X := by
      ext i
      change (y i-c i)/r - (x i-c i)/r = (1/r)*(y i-x i)
      ring
    have hn : ‖V‖ ≤ ‖X‖ := by
      rw [hV, norm_smul, Real.norm_eq_abs, abs_neg, abs_of_nonneg (by positivity)]
      apply (mul_le_mul_of_nonneg_left (kernel_gradient_lip (W y) (W x))
        (by positivity : 0 ≤ r/3)).trans
      rw [hW, norm_smul, Real.norm_eq_abs, abs_of_nonneg (by positivity)]
      field_simp
      rfl
    have hs := (sq_le_sq₀ (norm_nonneg V) (norm_nonneg X)).mpr hn
    simpa [V, X, EuclideanSpace.real_norm_sq_eq] using hs

/-- A globally Euclidean-smooth bump of radius `r` and height `r²/12`.
The support bound uses the ambient sup metric on coordinate functions. -/
theorem exists_smooth_hole_bump {k : ℕ} (c : Fin k → ℝ) {r : ℝ} (hr : 0 < r) :
    ∃ f, EuclideanSmoothOn univ 1 f ∧ f c = r^2/12 ∧ ∀ y, r ≤ dist c y → f y = 0 :=
  ⟨smoothBall c r, smoothBall_euclidean c hr, smoothBall_center c r,
    fun y => smoothBall_outside c y hr⟩

/-- Scaling and translating a unit-smooth function multiplies its gradient
Lipschitz constant by the absolute scale factor. -/
theorem EuclideanSmoothOn.scale_shift {k : ℕ} {A : Set (Fin k → ℝ)} {f : (Fin k → ℝ) → ℝ}
    (hf : EuclideanSmoothOn A 1 f) (a b : ℝ) (K : ℝ≥0) (ha : |a| = K) :
    EuclideanSmoothOn A K (fun x => a * f x + b) := by
  obtain ⟨g, hd, hl⟩ := hf
  refine ⟨fun x i => a * g x i, fun x hx => ?_, fun x hx y hy => ?_⟩
  · apply HasFDerivWithinAt.add_const
    have he : gradientForm (fun i => a * g x i) = a • gradientForm (g x) := by
      ext w
      simp [gradientForm_apply, Finset.mul_sum, mul_assoc]
    rw [he]
    exact (hd x hx).const_smul a
  · have h := hl x hx y hy
    simp only [NNReal.coe_one, one_pow, one_mul] at h
    have hs : a^2 = (K : ℝ)^2 := by rw [← ha, sq_abs]
    simp only [← mul_sub, mul_pow, ← Finset.mul_sum, hs]
    exact mul_le_mul_of_nonneg_left h (sq_nonneg _)

end
end RigorousNN.FNN.SimplicialGrid
