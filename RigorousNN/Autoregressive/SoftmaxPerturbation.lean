/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
module

public import RigorousNN.Autoregressive.SoftmaxMargin
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-!
# Sharp finite-context softmax sensitivity

Perturbing each logit by at most δ changes a scalar attention output with
values in [−1,1] by at most 2(exp δ−1)/(exp δ+1). Two keys attain the bound
at every δ≥0. An arbitrary common row shift is allowed. The result applies
to multiplicative kernel approximations before normalization as well.
-/

@[expose] public section

namespace RigorousNN.Autoregressive.Streaming

open Finset

variable {I : Type*} [Fintype I]

/-- A scalar value coordinate after positive kernel normalization. -/
noncomputable def mean (w x : I → ℝ) : ℝ := (∑ i, w i * x i) / ∑ i, w i

private theorem mass_pos [Nonempty I] {w : I → ℝ} (hw : ∀ i, 0 < w i) : 0 < ∑ i, w i :=
  sum_pos (fun i _ => hw i) univ_nonempty

/-- Relative perturbations by factors in [1/A,A] produce a sharp signed
difference for every value vector in [0,1]. -/
private theorem unit_mean_sub [Nonempty I] (w u x : I → ℝ) (A : ℝ)
    (hA : 1 ≤ A) (hw : ∀ i, 0 < w i) (hu : ∀ i, 0 < u i)
    (hup : ∀ i, u i ≤ A * w i) (hlo : ∀ i, w i ≤ A * u i)
    (hx : ∀ i, 0 ≤ x i ∧ x i ≤ 1) :
    mean u x - mean w x ≤ (A - 1) / (A + 1) := by
  let a := ∑ i, w i * x i
  let b := ∑ i, w i * (1 - x i)
  let c := ∑ i, u i * x i
  let d := ∑ i, u i * (1 - x i)
  have splitMass (z : I → ℝ) :
      (∑ i, z i * x i) + ∑ i, z i * (1 - x i) = ∑ i, z i := by
    rw [← sum_add_distrib]
    exact sum_congr rfl fun i _ => by ring
  have hab : a + b = ∑ i, w i := splitMass w
  have hcd : c + d = ∑ i, u i := splitMass u
  have habp : 0 < a + b := hab ▸ mass_pos hw
  have hcdp : 0 < c + d := hcd ▸ mass_pos hu
  have ha : 0 ≤ a := sum_nonneg fun i _ => mul_nonneg (hw i).le (hx i).1
  have hb : 0 ≤ b := sum_nonneg fun i _ => mul_nonneg (hw i).le (sub_nonneg.mpr (hx i).2)
  have hc : c ≤ A * a := by
    dsimp [c, a]
    rw [mul_sum]
    refine sum_le_sum fun i _ => ?_
    simpa only [mul_assoc] using mul_le_mul_of_nonneg_right (hup i) (hx i).1
  have hd : b ≤ A * d := by
    dsimp [b, d]
    rw [mul_sum]
    refine sum_le_sum fun i _ => ?_
    simpa only [mul_assoc] using mul_le_mul_of_nonneg_right (hlo i) (sub_nonneg.mpr (hx i).2)
  have hA₀ : 0 ≤ A := by linarith
  have hp : 0 < A ^ 2 * a + b := by
    nlinarith only [habp, mul_nonneg (show 0 ≤ A ^ 2 - 1 by nlinarith) ha]
  have hcd' : c / (c + d) ≤ A ^ 2 * a / (A ^ 2 * a + b) := by
    rw [div_le_div_iff₀ hcdp hp]
    have hcross := mul_le_mul hc hd hb (mul_nonneg hA₀ ha)
    linarith only [hcross]
  change c / (∑ i, u i) - a / (∑ i, w i) ≤ _
  rw [← hcd, ← hab]
  refine (sub_le_sub_right hcd' _).trans ?_
  rw [div_sub_div _ _ hp.ne' habp.ne', div_le_div_iff₀ (mul_pos hp habp) (by linarith)]
  nlinarith only [mul_nonneg (sub_nonneg.mpr hA) (sq_nonneg (A * a - b))]

private theorem mean_shift_unit [Nonempty I] (w x : I → ℝ) (hw : ∀ i, 0 < w i) :
    mean w (fun i => (1 + x i) / 2) = (1 + mean w x) / 2 := by
  unfold mean
  have he (i : I) : w i * ((1 + x i) / 2) = (w i + w i * x i) * (2 : ℝ)⁻¹ := by ring
  simp only [he, ← sum_mul, sum_add_distrib]
  field_simp [(mass_pos hw).ne']

/-- A sharp dimension- and context-length-independent normalization bound.
The two kernels may have been jointly rescaled by any positive row constant. -/
theorem mean_kernel_perturbation [Nonempty I] (w u x : I → ℝ) {A : ℝ}
    (hA : 1 ≤ A) (hw : ∀ i, 0 < w i) (hu : ∀ i, 0 < u i)
    (hup : ∀ i, u i ≤ A * w i) (hlo : ∀ i, w i ≤ A * u i)
    (hx : ∀ i, |x i| ≤ 1) :
    |mean u x - mean w x| ≤ 2 * ((A - 1) / (A + 1)) := by
  let y i := (1 + x i) / 2
  have hy (i : I) : 0 ≤ y i ∧ y i ≤ 1 := by
    dsimp [y]
    constructor <;> linarith [(abs_le.mp (hx i)).1, (abs_le.mp (hx i)).2]
  have upper := unit_mean_sub w u y A hA hw hu hup hlo hy
  have lower := unit_mean_sub u w y A hA hu hw hlo hup hy
  rw [show y = _ from rfl, mean_shift_unit u x hu, mean_shift_unit w x hw] at upper lower
  rw [abs_le]
  constructor <;> linarith only [upper, lower]

/-- A positive common rescaling disappears on normalization. -/
theorem mean_scale (w x : I → ℝ) (c : ℝ) (hc : c ≠ 0) :
    mean (fun i => c * w i) x = mean w x := by
  simp only [mean, mul_assoc, ← Finset.mul_sum, mul_div_mul_left _ _ hc]

/-- Sharp asymmetric multiplicative interval bound. Independent lower and upper
kernel errors enter as square roots after optimizing the common rescaling. -/
theorem mean_ratio_interval [Nonempty I] (w u x : I → ℝ) (L H : ℝ)
    (hL : 0 < L) (hLH : L ≤ H) (hw : ∀ i, 0 < w i)
    (hlo : ∀ i, L * w i ≤ u i) (hhi : ∀ i, u i ≤ H * w i) (hx : ∀ i, |x i| ≤ 1) :
    |mean u x - mean w x| ≤
      2 * ((Real.sqrt H - Real.sqrt L) / (Real.sqrt H + Real.sqrt L)) := by
  let l := Real.sqrt L
  let h := Real.sqrt H
  have hl : 0 < l := Real.sqrt_pos.2 hL
  have hh : 0 < h := Real.sqrt_pos.2 (hL.trans_le hLH)
  have hl2 : l ^ 2 = L := Real.sq_sqrt hL.le
  have hh2 : h ^ 2 = H := Real.sq_sqrt (hL.le.trans hLH)
  have he : h / l * (h * l) = H := by field_simp; nlinarith
  have he' : h / l * L = h * l := by rw [← hl2]; field_simp
  have ha : 1 ≤ h / l := (one_le_div hl).2 (Real.sqrt_le_sqrt hLH)
  have hr := mean_kernel_perturbation (fun i => h * l * w i) u x ha
    (fun i => mul_pos (mul_pos hh hl) (hw i)) (fun i => (mul_pos hL (hw i)).trans_le (hlo i))
    (fun i => by rw [← mul_assoc, he]; exact hhi i) (fun i => by
      have hlow := mul_le_mul_of_nonneg_left (hlo i) (div_nonneg hh.le hl.le)
      rwa [← mul_assoc, he'] at hlow) hx
  rw [mean_scale w x (h * l) (mul_pos hh hl).ne'] at hr
  apply hr.trans_eq
  change _ = 2 * ((h - l) / (h + l))
  field_simp

/-- Keeping the same kernel, coordinatewise perturbations of the values
are amplified by at most one by a normalized attention head. -/
theorem mean_value_perturbation [Nonempty I] (w x y : I → ℝ) (hw : ∀ i, 0 < w i)
    {ε : ℝ} (herr : ∀ i, |y i - x i| ≤ ε) : |mean w y - mean w x| ≤ ε := by
  have hZ := mass_pos hw
  rw [mean, mean, ← sub_div, ← sum_sub_distrib, abs_div, abs_of_pos hZ, div_le_iff₀ hZ]
  calc
    _ ≤ ∑ i, |w i * y i - w i * x i| := abs_sum_le_sum_abs _ _
    _ ≤ ∑ i, w i * ε := by
      refine sum_le_sum fun i _ => ?_
      rw [← mul_sub, abs_mul, abs_of_pos (hw i)]
      exact mul_le_mul_of_nonneg_left (herr i) (hw i).le
    _ = _ := by rw [← sum_mul, mul_comm]

/-- A common shift of all the logits has no effect on a softmax average. -/
theorem softmaxAverage_shift (s x : I → ℝ) (b : ℝ) :
    softmaxAverage (fun i => s i + b) x = softmaxAverage s x := by
  unfold softmaxAverage
  simp only [Real.exp_add, mul_right_comm (Real.exp _) (Real.exp b), ← sum_mul]
  field_simp [(Real.exp_pos b).ne']

/-- Radius δ measured after removing an arbitrary common row shift.
The value-vector approximation contributes its own absolute rounding error. -/
theorem softmax_perturbation [Nonempty I] (s t x y : I → ℝ) (b δ ε : ℝ)
    (hδ : 0 ≤ δ) (hs : ∀ i, |t i - (s i + b)| ≤ δ) (hx : ∀ i, |x i| ≤ 1)
    (hy : ∀ i, |y i - x i| ≤ ε) :
    |softmaxAverage t y - softmaxAverage s x| ≤
      ε + 2 * ((Real.exp δ - 1) / (Real.exp δ + 1)) := by
  rw [← softmaxAverage_shift s x b]
  let w i := Real.exp (s i + b)
  let u i := Real.exp (t i)
  have hup (i : I) : u i ≤ Real.exp δ * w i := by
    dsimp [u, w]
    rw [← Real.exp_add]
    exact Real.exp_le_exp.mpr (by linarith [(abs_le.mp (hs i)).2])
  have hlo (i : I) : w i ≤ Real.exp δ * u i := by
    dsimp [u, w]
    rw [← Real.exp_add]
    exact Real.exp_le_exp.mpr (by linarith [(abs_le.mp (hs i)).1])
  have hs' := mean_kernel_perturbation w u x (Real.one_le_exp_iff.mpr hδ)
    (fun _ => Real.exp_pos _) (fun _ => Real.exp_pos _) hup hlo hx
  exact (abs_sub_le (mean u y) (mean u x) (mean w x)).trans
    (add_le_add (mean_value_perturbation u x y (fun _ => Real.exp_pos _) hy) hs')

/-- Two keys attain the bound for every radius δ. The scores are shifted toward
opposite ends in the two rows and the values have opposite signs. -/
theorem softmax_perturbation_sharp (δ : ℝ) (hδ : 0 ≤ δ) :
    ∃ (s t x : Fin 2 → ℝ), (∀ i, |t i - s i| ≤ δ) ∧ (∀ i, |x i| ≤ 1) ∧
      |softmaxAverage t x - softmaxAverage s x| =
        2 * ((Real.exp δ - 1) / (Real.exp δ + 1)) := by
  let s (i : Fin 2) : ℝ := if i = 0 then - δ else 0
  let t (i : Fin 2) : ℝ := if i = 0 then 0 else - δ
  let x (i : Fin 2) : ℝ := if i = 0 then 1 else - 1
  refine ⟨s, t, x, ?_, ?_, ?_⟩
  · intro i; by_cases hi : i = 0 <;> simp [s, t, hi, abs_of_nonneg hδ]
  · intro i; by_cases hi : i = 0 <;> simp [x, hi]
  · have ha := Real.exp_pos δ
    have hb := Real.one_le_exp_iff.mpr hδ
    have hcalc : softmaxAverage t x - softmaxAverage s x =
        2 * ((Real.exp δ - 1) / (Real.exp δ + 1)) := by
      simp only [softmaxAverage, Fin.sum_univ_two, s, t, x]
      norm_num [Real.exp_neg]
      field_simp [ha.ne', show Real.exp δ + 1 ≠ 0 by positivity,
        show 1 + Real.exp δ ≠ 0 by positivity]
      ring
    rw [hcalc, abs_of_nonneg (mul_nonneg (by norm_num) (div_nonneg (by linarith) (by positivity)))]

end RigorousNN.Autoregressive.Streaming
