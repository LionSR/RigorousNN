/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
import Mathlib.Analysis.Calculus.MeanValue
import Mathlib.Analysis.SpecialFunctions.Complex.Arg
import Mathlib.Analysis.SpecialFunctions.Trigonometric.Deriv
import RigorousNN.FNN.Euclidean
import RigorousNN.FNN.SharpUAT

/-!
# Classical Fourier Barron Theorem (Barron 1993, Theorem 1)

This file formalizes the classical Fourier Barron dimension-independent `O(r C_f / √m)` `L²`
approximation theorem for finite trigonometric polynomials and complex Fourier sums, natively
over `RigorousNN.NN.Layer` and building directly on the centered bounded-range Barron `L²`
theorems in `RigorousNN.FNN.SharpUAT`.

Because the ramp and logistic sigmoid activations lie in `[0, 1]`, centering via an output bias
in `barron_l2_rate_ramp_sharp` and `barron_l2_rate_sigmoid_sharp` yields the sharpened constant
`r C_f / √m` (twice as sharp as Barron's original `2 r C_f / √m`).

## Main definitions and results

1. **Euclidean norm and empirical weighted `L²` geometry**:
   * `eucNorm`, `abs_dot_le_eucNorm_mul` — Euclidean norm and Cauchy–Schwarz on `Fin d → ℝ`.
   * `weighted_l2_triangle`, `weighted_l2_le_of_abs_le` — triangle inequality and `L^∞`-to-`L²`
     bound for empirical probability weights `μ`.
2. **Cosine-to-ramp decomposition with `2 a` total variation**:
   * `cosPosRamp`, `cosRamp`, `cosPosRamp_approx`, `cosRamp_approx`, `cos_approx_by_ramp` —
     piecewise-linear approximation of `z ↦ cos(z + θ) - cos θ` on `[-a, a]` within `a² / M`
     and `ℓ₁` weight at most `2 a`.
3. **Cosine-to-sigmoid decomposition on finite point sets**:
   * `step`, `cosPosStep`, `cosStep`, `abs_sigmoid_sub_step_le`, `cos_approx_by_sigmoid` —
     shifted step and sharp logistic sigmoid approximation of `z ↦ cos(z + θ) - cos θ` on any
     finite set of points in `[-a, a]` with `ℓ₁` weight at most `2 a`.
4. **Classical Fourier Barron `L²` theorems**:
   * `fourierBarronNorm`, `complexFourierBarronNorm` — first Fourier moment `∑ |a_j| ‖ω_j‖₂`.
   * `fourier_barron_l2_rate_ramp` — depth-`1`, width-`m` `NN.ramp` network with error
     `≤ r C_f / √m + η`.
   * `fourier_barron_l2_rate_sigmoid` — depth-`1`, width-`m` `Layer.sigmoid` network with
     error `≤ r C_f / √m + η`.
   * `fourier_barron_l2_rate_relu` — depth-`1`, width-`2 m` native `IsReLUMLP` with error
     `≤ r C_f / √m + η`.
   * `complex_fourier_barron_l2_rate` — polar reduction of complex finite Fourier sums giving
     both depth-`1` width-`m` `Layer.sigmoid` and depth-`1` width-`2 m` `IsReLUMLP` bounds.
-/

open scoped BigOperators

namespace RigorousNN
namespace FNN

open RigorousNN.NN
open scoped RigorousNN.NN.Layer

/-! ## 1. Euclidean Norm and Weighted `L²` Geometry -/

section Geometry

/-- **Triangle inequality** for the empirical weighted `L²(μ)` seminorm. -/
theorem weighted_l2_triangle {K : ℕ} (μ : Fin K → ℝ) (hμ : ∀ k : Fin K, 0 ≤ μ k)
    (f g h : Fin K → ℝ) :
    Real.sqrt (∑ k : Fin K, μ k * (f k - h k) ^ 2) ≤
      Real.sqrt (∑ k : Fin K, μ k * (f k - g k) ^ 2) +
        Real.sqrt (∑ k : Fin K, μ k * (g k - h k) ^ 2) := by
  let Φ : (Fin K → ℝ) → EuclideanSpace ℝ (Fin K) :=
    fun u => WithLp.toLp 2 (fun k : Fin K => Real.sqrt (μ k) * u k)
  have hΦ_norm : ∀ u : Fin K → ℝ,
      ‖Φ u‖ = Real.sqrt (∑ k : Fin K, μ k * (u k) ^ 2) := by
    intro u
    have hsq : ‖Φ u‖ ^ 2 = ∑ k : Fin K, μ k * (u k) ^ 2 := by
      rw [EuclideanSpace.real_norm_sq_eq]
      refine Finset.sum_congr rfl fun k _ => ?_
      change (Real.sqrt (μ k) * u k) ^ 2 = μ k * (u k) ^ 2
      rw [mul_pow, Real.sq_sqrt (hμ k)]
    rw [← hsq, Real.sqrt_sq (norm_nonneg _)]
  have hadd : Φ (fun k => f k - h k) =
      Φ (fun k => f k - g k) + Φ (fun k => g k - h k) := by
    ext k
    simp only [Φ, WithLp.ofLp_add, Pi.add_apply]
    ring
  rw [← hΦ_norm, ← hΦ_norm, ← hΦ_norm, hadd]
  exact norm_add_le _ _

/-- A uniform pointwise bound `|f k - g k| ≤ η` implies the same empirical `L²(μ)` bound
under any probability weights `μ`. -/
theorem weighted_l2_le_of_abs_le {K : ℕ} (μ : Fin K → ℝ)
    (hμ_nonneg : ∀ k : Fin K, 0 ≤ μ k) (hμ_sum : ∑ k : Fin K, μ k = 1)
    (f g : Fin K → ℝ) {η : ℝ} (hη : 0 ≤ η) (hfg : ∀ k : Fin K, |f k - g k| ≤ η) :
    Real.sqrt (∑ k : Fin K, μ k * (f k - g k) ^ 2) ≤ η := by
  have hsum : ∑ k : Fin K, μ k * (f k - g k) ^ 2 ≤ η ^ 2 := by
    calc
      ∑ k : Fin K, μ k * (f k - g k) ^ 2
          ≤ ∑ k : Fin K, μ k * η ^ 2 := by
            refine Finset.sum_le_sum fun k _ =>
              mul_le_mul_of_nonneg_left ?_ (hμ_nonneg k)
            have h1 := (sq_le_sq₀ (abs_nonneg _) hη).mpr (hfg k)
            rwa [sq_abs] at h1
      _ = (∑ k : Fin K, μ k) * η ^ 2 := (Finset.sum_mul _ _ _).symm
      _ = η ^ 2 := by rw [hμ_sum, one_mul]
  calc
    Real.sqrt (∑ k : Fin K, μ k * (f k - g k) ^ 2)
        ≤ Real.sqrt (η ^ 2) := Real.sqrt_le_sqrt hsum
    _ = η := Real.sqrt_sq hη

end Geometry

/-! ## 2. Cosine-to-Ramp Decomposition with `2 a` Total Variation -/

section CosineRamp

/-- Positive-side piecewise-linear ramp sum approximating `cos(z + θ) - cos θ` on `[0, a]`. -/
noncomputable def cosPosRamp (a θ : ℝ) (M : ℕ) (z : ℝ) : ℝ :=
  let h : ℝ := a / (M : ℝ)
  ∑ j : Fin M, (-h * Real.sin ((j : ℝ) * h + θ)) * ramp ((z - (j : ℝ) * h) / h)

/-- Two-sided ramp sum approximating `cos(z + θ) - cos θ` on `[-a, a]`. -/
noncomputable def cosRamp (a θ : ℝ) (M : ℕ) (z : ℝ) : ℝ :=
  cosPosRamp a θ M z + cosPosRamp a (-θ) M (-z)

private lemma ramp_eq_self_of_mem_Icc {t : ℝ} (ht0 : 0 ≤ t) (ht1 : t ≤ 1) : ramp t = t := by
  unfold ramp
  rw [relu_of_nonneg ht0, relu_of_nonpos (sub_nonpos.mpr ht1), sub_zero]

private lemma fin_sum_sub (M : ℕ) (g : ℕ → ℝ) :
    ∑ j : Fin M, (g (j.val + 1) - g j.val) = g M - g 0 := by
  induction M with
  | zero => simp
  | succ M ih =>
    rw [Fin.sum_univ_castSucc]
    simp only [Fin.val_castSucc, Fin.val_last]
    rw [ih]
    ring

private lemma abs_sin_sub_sin_le (x y : ℝ) : |Real.sin x - Real.sin y| ≤ |x - y| := by
  have h := Convex.norm_image_sub_le_of_norm_hasDerivWithin_le
    (f := Real.sin) (f' := Real.cos) (s := Set.univ) (C := 1)
    (fun t _ => (Real.hasDerivAt_sin t).hasDerivWithinAt)
    (fun t _ => by rw [Real.norm_eq_abs]; exact Real.abs_cos_le_one t)
    convex_univ (Set.mem_univ y) (Set.mem_univ x)
  simpa [Real.norm_eq_abs] using h

private lemma abs_cos_sub_linear_le {θ u v h : ℝ} (huv : u ≤ v) (hvh : v - u ≤ h) :
    |(Real.cos (v + θ) - Real.cos (u + θ)) - (-Real.sin (u + θ)) * (v - u)| ≤ h * (v - u) := by
  let ψ : ℝ → ℝ := fun t => Real.cos (t + θ) + Real.sin (u + θ) * t
  let ψ' : ℝ → ℝ := fun t => -Real.sin (t + θ) + Real.sin (u + θ)
  have hderiv : ∀ t ∈ Set.Icc u v, HasDerivWithinAt ψ (ψ' t) (Set.Icc u v) t := by
    intro t _
    have hcos : HasDerivAt (fun s => Real.cos (s + θ)) (-Real.sin (t + θ)) t := by
      simpa using ((hasDerivAt_id t).add_const θ).cos
    have hlin : HasDerivAt (fun s => Real.sin (u + θ) * s) (Real.sin (u + θ)) t := by
      simpa using (hasDerivAt_id t).const_mul (Real.sin (u + θ))
    exact (hcos.add hlin).hasDerivWithinAt
  have hbound : ∀ t ∈ Set.Icc u v, ‖ψ' t‖ ≤ h := by
    intro t ht
    rw [Real.norm_eq_abs]
    have hsub : -Real.sin (t + θ) + Real.sin (u + θ) = Real.sin (u + θ) - Real.sin (t + θ) := by
      ring
    dsimp [ψ']
    rw [hsub]
    calc
      |Real.sin (u + θ) - Real.sin (t + θ)|
          ≤ |(u + θ) - (t + θ)| := abs_sin_sub_sin_le _ _
      _ = |u - t| := by ring_nf
      _ = t - u := by
            rw [abs_of_nonpos (sub_nonpos.mpr ht.1)]
            ring
      _ ≤ v - u := by linarith [ht.2]
      _ ≤ h := hvh
  have hmvt := Convex.norm_image_sub_le_of_norm_hasDerivWithin_le hderiv hbound (convex_Icc u v)
    ⟨le_rfl, huv⟩ ⟨huv, le_rfl⟩
  have hψ : ψ v - ψ u =
      (Real.cos (v + θ) - Real.cos (u + θ)) - (-Real.sin (u + θ)) * (v - u) := by
    dsimp [ψ]
    ring
  rw [hψ, Real.norm_eq_abs, Real.norm_eq_abs, abs_of_nonneg (sub_nonneg.mpr huv)] at hmvt
  exact hmvt

/-- **Positive-side cosine-to-ramp bound**: on `[0, a]`, `cosPosRamp a θ M z` approximates
`cos(z + θ) - cos θ` uniformly within `a² / M`. -/
theorem cosPosRamp_approx {a : ℝ} (ha : 0 < a) (θ : ℝ) {M : ℕ} (hM : 1 ≤ M)
    {z : ℝ} (hz0 : 0 ≤ z) (hza : z ≤ a) :
    |(Real.cos (z + θ) - Real.cos θ) - cosPosRamp a θ M z| ≤ a ^ 2 / (M : ℝ) := by
  have hM_pos : (0 : ℝ) < (M : ℝ) := Nat.cast_pos.mpr (by omega)
  set h : ℝ := a / (M : ℝ)
  have hh_pos : 0 < h := div_pos ha hM_pos
  have hMh : (M : ℝ) * h = a := mul_div_cancel₀ a hM_pos.ne'
  let c : ℕ → ℝ := fun k => min z ((k : ℝ) * h)
  have hc0 : c 0 = 0 := by
    simp only [c, Nat.cast_zero, zero_mul]
    exact min_eq_right hz0
  have hcM : c M = z := by
    simp only [c, hMh]
    exact min_eq_left hza
  have hramp_eq : ∀ j : Fin M,
      h * ramp ((z - (j : ℝ) * h) / h) = c (j.val + 1) - c j.val := by
    intro j
    rcases le_total z ((j : ℝ) * h) with hj1 | hj1
    · have hj2 : z ≤ ((j.val + 1 : ℕ) : ℝ) * h := by
        push_cast
        linarith
      have harg : (z - (j : ℝ) * h) / h ≤ 0 :=
        div_nonpos_of_nonpos_of_nonneg (by linarith) hh_pos.le
      rw [ramp_eq_zero_of_le_zero harg, mul_zero]
      simp only [c, min_eq_left hj1, min_eq_left hj2, sub_self]
    · rcases le_total z (((j.val + 1 : ℕ) : ℝ) * h) with hj2 | hj2
      · have harg0 : 0 ≤ (z - (j : ℝ) * h) / h := div_nonneg (by linarith) hh_pos.le
        have harg1 : (z - (j : ℝ) * h) / h ≤ 1 := by
          rw [div_le_one hh_pos]
          push_cast at hj2
          linarith
        rw [ramp_eq_self_of_mem_Icc harg0 harg1, mul_div_cancel₀ _ hh_pos.ne']
        simp only [c, min_eq_right hj1, min_eq_left hj2]
      · have harg1 : 1 ≤ (z - (j : ℝ) * h) / h := by
          rw [one_le_div hh_pos]
          push_cast at hj2
          linarith
        rw [ramp_eq_one_of_one_le harg1, mul_one]
        simp only [c, min_eq_right hj1, min_eq_right hj2]
        push_cast
        ring
  have hstep_err : ∀ j : Fin M,
      |(Real.cos (c (j.val + 1) + θ) - Real.cos (c j.val + θ)) -
        (-h * Real.sin ((j : ℝ) * h + θ)) * ramp ((z - (j : ℝ) * h) / h)| ≤
        h * (c (j.val + 1) - c j.val) := by
    intro j
    have hmul : (-h * Real.sin ((j : ℝ) * h + θ)) * ramp ((z - (j : ℝ) * h) / h) =
        (-Real.sin ((j : ℝ) * h + θ)) * (c (j.val + 1) - c j.val) := by
      rw [← hramp_eq j]
      ring
    rw [hmul]
    rcases le_total z ((j : ℝ) * h) with hj1 | hj1
    · have hj2 : z ≤ ((j.val + 1 : ℕ) : ℝ) * h := by
        push_cast
        linarith
      simp only [c, min_eq_left hj1, min_eq_left hj2, sub_self, mul_zero, abs_zero, le_refl]
    · have hcj : c j.val = (j : ℝ) * h := min_eq_right hj1
      have hle : c j.val ≤ c (j.val + 1) := by
        rw [hcj]
        exact le_min hj1 (by push_cast; linarith)
      have hdiff : c (j.val + 1) - c j.val ≤ h := by
        rw [hcj]
        have h1 : c (j.val + 1) ≤ ((j.val + 1 : ℕ) : ℝ) * h := min_le_right _ _
        push_cast at h1
        linarith
      simpa [hcj] using abs_cos_sub_linear_le (θ := θ) hle hdiff
  have htele_cos :
      Real.cos (z + θ) - Real.cos θ =
        ∑ j : Fin M, (Real.cos (c (j.val + 1) + θ) - Real.cos (c j.val + θ)) := by
    rw [fin_sum_sub M (fun k => Real.cos (c k + θ)), hcM, hc0, zero_add]
  have htele_len : ∑ j : Fin M, h * (c (j.val + 1) - c j.val) = h * z := by
    rw [← Finset.mul_sum, fin_sum_sub M c, hcM, hc0, sub_zero]
  rw [htele_cos]
  change |∑ j : Fin M, (Real.cos (c (j.val + 1) + θ) - Real.cos (c j.val + θ)) -
      ∑ j : Fin M, (-h * Real.sin ((j : ℝ) * h + θ)) * ramp ((z - (j : ℝ) * h) / h)| ≤
    a ^ 2 / (M : ℝ)
  rw [← Finset.sum_sub_distrib]
  calc
    |∑ j : Fin M, ((Real.cos (c (j.val + 1) + θ) - Real.cos (c j.val + θ)) -
        (-h * Real.sin ((j : ℝ) * h + θ)) * ramp ((z - (j : ℝ) * h) / h))|
        ≤ ∑ j : Fin M, |(Real.cos (c (j.val + 1) + θ) - Real.cos (c j.val + θ)) -
            (-h * Real.sin ((j : ℝ) * h + θ)) * ramp ((z - (j : ℝ) * h) / h)| :=
          Finset.abs_sum_le_sum_abs _ _
    _ ≤ ∑ j : Fin M, h * (c (j.val + 1) - c j.val) :=
          Finset.sum_le_sum fun j _ => hstep_err j
    _ = h * z := htele_len
    _ ≤ h * a := mul_le_mul_of_nonneg_left hza hh_pos.le
    _ = a ^ 2 / (M : ℝ) := by dsimp [h]; ring

/-- On `(-∞, 0]`, the positive-side ramp sum vanishes identically. -/
lemma cosPosRamp_eq_zero_of_nonpos {a : ℝ} (ha : 0 < a) (θ : ℝ) {M : ℕ} (hM : 1 ≤ M)
    {z : ℝ} (hz : z ≤ 0) : cosPosRamp a θ M z = 0 := by
  have hM_pos : (0 : ℝ) < (M : ℝ) := Nat.cast_pos.mpr (by omega)
  have hh_pos : 0 < a / (M : ℝ) := div_pos ha hM_pos
  unfold cosPosRamp
  refine Finset.sum_eq_zero fun j _ => ?_
  have harg : (z - (j : ℝ) * (a / (M : ℝ))) / (a / (M : ℝ)) ≤ 0 :=
    div_nonpos_of_nonpos_of_nonneg
      (by nlinarith [Nat.cast_nonneg (α := ℝ) j.val]) hh_pos.le
  rw [ramp_eq_zero_of_le_zero harg, mul_zero]

/-- **Two-sided cosine-to-ramp bound**: on `[-a, a]`, `cosRamp a θ M z` approximates
`cos(z + θ) - cos θ` uniformly within `a² / M`. -/
theorem cosRamp_approx {a : ℝ} (ha : 0 < a) (θ : ℝ) {M : ℕ} (hM : 1 ≤ M)
    {z : ℝ} (hz : |z| ≤ a) :
    |(Real.cos (z + θ) - Real.cos θ) - cosRamp a θ M z| ≤ a ^ 2 / (M : ℝ) := by
  unfold cosRamp
  rcases le_total 0 z with hz0 | hz0
  · rw [cosPosRamp_eq_zero_of_nonpos ha (-θ) hM (neg_nonpos.mpr hz0), add_zero]
    exact cosPosRamp_approx ha θ hM hz0 (le_trans (le_abs_self z) hz)
  · rw [cosPosRamp_eq_zero_of_nonpos ha θ hM hz0, zero_add]
    have hcos_neg : Real.cos (z + θ) - Real.cos θ = Real.cos (-z + -θ) - Real.cos (-θ) := by
      have h1 : -z + -θ = -(z + θ) := by ring
      rw [h1, Real.cos_neg, Real.cos_neg]
    rw [hcos_neg]
    exact cosPosRamp_approx ha (-θ) hM (neg_nonneg.mpr hz0)
      (by linarith [neg_abs_le z])

/-- Total `ℓ₁` weight of the positive-side ramp sum is at most `a`. -/
lemma cosPosRamp_l1_le {a : ℝ} (ha : 0 < a) (θ : ℝ) {M : ℕ} (hM : 1 ≤ M) :
    ∑ j : Fin M, |-(a / (M : ℝ)) * Real.sin ((j : ℝ) * (a / (M : ℝ)) + θ)| ≤ a := by
  have hM_pos : (0 : ℝ) < (M : ℝ) := Nat.cast_pos.mpr (by omega)
  have hh_pos : 0 < a / (M : ℝ) := div_pos ha hM_pos
  calc
    ∑ j : Fin M, |-(a / (M : ℝ)) * Real.sin ((j : ℝ) * (a / (M : ℝ)) + θ)|
        ≤ ∑ _j : Fin M, (a / (M : ℝ)) := by
          refine Finset.sum_le_sum fun j _ => ?_
          rw [abs_mul, abs_neg, abs_of_pos hh_pos]
          calc
            (a / (M : ℝ)) * |Real.sin ((j : ℝ) * (a / (M : ℝ)) + θ)|
                ≤ (a / (M : ℝ)) * 1 :=
                  mul_le_mul_of_nonneg_left (Real.abs_sin_le_one _) hh_pos.le
            _ = a / (M : ℝ) := mul_one _
    _ = (M : ℝ) * (a / (M : ℝ)) := by simp
    _ = a := mul_div_cancel₀ a hM_pos.ne'

/-- **Uniform cosine-to-ramp dictionary lemma**: for any `a > 0`, `θ : ℝ`, and `η > 0`,
`z ↦ cos(z + θ) - cos θ` is uniformly approximated on `[-a, a]` within `η` by a finite
linear combination of affine `NN.ramp` units whose `ℓ₁` weight sum is at most `2 a`. -/
theorem cos_approx_by_ramp {a : ℝ} (ha : 0 < a) (θ : ℝ) {η : ℝ} (hη : 0 < η) :
    ∃ (L : ℕ) (c u b : Fin L → ℝ),
      (∑ q : Fin L, |c q| ≤ 2 * a) ∧
      ∀ z : ℝ, |z| ≤ a →
        |(Real.cos (z + θ) - Real.cos θ) - ∑ q : Fin L, c q * ramp (u q * z + b q)| ≤ η := by
  let M : ℕ := Nat.floor (a ^ 2 / η) + 1
  have hM : 1 ≤ M := by omega
  have hM_pos : (0 : ℝ) < (M : ℝ) := Nat.cast_pos.mpr (by omega)
  have hM_gt : a ^ 2 / η < (M : ℝ) := by
    dsimp [M]
    push_cast
    exact Nat.lt_floor_add_one (a ^ 2 / η)
  have hbound : a ^ 2 / (M : ℝ) ≤ η := by
    rw [div_le_iff₀ hM_pos]
    have := (div_lt_iff₀ hη).mp hM_gt
    linarith
  set h : ℝ := a / (M : ℝ)
  have hh_pos : 0 < h := div_pos ha hM_pos
  let cPos : Fin M → ℝ := fun j => -h * Real.sin ((j : ℝ) * h + θ)
  let cNeg : Fin M → ℝ := fun j => -h * Real.sin ((j : ℝ) * h + (-θ))
  let uPos : Fin M → ℝ := fun _ => 1 / h
  let uNeg : Fin M → ℝ := fun _ => -(1 / h)
  let bBoth : Fin M → ℝ := fun j => -(j : ℝ)
  refine ⟨M + M, Fin.append cPos cNeg, Fin.append uPos uNeg, Fin.append bBoth bBoth, ?_, ?_⟩
  · rw [Fin.sum_univ_add]
    simp only [Fin.append_left, Fin.append_right]
    have h1 := cosPosRamp_l1_le ha θ hM
    have h2 := cosPosRamp_l1_le ha (-θ) hM
    linarith
  · intro z hz
    have hsum :
        (∑ q : Fin (M + M),
          Fin.append cPos cNeg q * ramp (Fin.append uPos uNeg q * z + Fin.append bBoth bBoth q)) =
          cosRamp a θ M z := by
      rw [Fin.sum_univ_add]
      simp only [Fin.append_left, Fin.append_right, cosRamp, cosPosRamp]
      congr 1
      · refine Finset.sum_congr rfl fun j _ => ?_
        congr 2
        dsimp [uPos, bBoth, h]
        field_simp [ha.ne', hM_pos.ne']
        ring
      · refine Finset.sum_congr rfl fun j _ => ?_
        congr 2
        dsimp [uNeg, bBoth, h]
        field_simp [ha.ne', hM_pos.ne']
        ring
    rw [hsum]
    exact le_trans (cosRamp_approx ha θ hM hz) hbound

end CosineRamp

/-! ## 3. Cosine-to-Sigmoid Decomposition on Finite Point Sets -/

section CosineSigmoid

/-- The right-open Heaviside step function `1_{(0, ∞)}`. -/
noncomputable def step (t : ℝ) : ℝ := if 0 < t then 1 else 0

/-- The Heaviside step function is nonnegative everywhere. -/
lemma step_nonneg (t : ℝ) : 0 ≤ step t := by
  unfold step
  split_ifs <;> norm_num

/-- The Heaviside step function is bounded above by `1` everywhere. -/
lemma step_le_one (t : ℝ) : step t ≤ 1 := by
  unfold step
  split_ifs <;> norm_num

/-- Positive-side shifted step sum approximating `cos(z + θ) - cos θ` on `[0, a]`. -/
noncomputable def cosPosStep (a θ : ℝ) (M : ℕ) (s z : ℝ) : ℝ :=
  let h : ℝ := a / (M : ℝ)
  ∑ j : Fin M, (-h * Real.sin ((j : ℝ) * h + θ)) * step (z - ((j : ℝ) * h + s))

/-- Two-sided shifted step sum approximating `cos(z + θ) - cos θ` on `[-a, a]`. -/
noncomputable def cosStep (a θ : ℝ) (M : ℕ) (s z : ℝ) : ℝ :=
  cosPosStep a θ M s z + cosPosStep a (-θ) M s (-z)

private lemma cosPosStep_eq_zero_of_nonpos {a : ℝ} (ha : 0 < a) (θ : ℝ) {M : ℕ} (hM : 1 ≤ M)
    {s z : ℝ} (hs : 0 < s) (hz : z ≤ 0) : cosPosStep a θ M s z = 0 := by
  have hM_pos : (0 : ℝ) < (M : ℝ) := Nat.cast_pos.mpr (by omega)
  have hh_pos : 0 < a / (M : ℝ) := div_pos ha hM_pos
  unfold cosPosStep
  refine Finset.sum_eq_zero fun j _ => ?_
  have harg : ¬ (0 < z - ((j : ℝ) * (a / (M : ℝ)) + s)) := by
    nlinarith [Nat.cast_nonneg (α := ℝ) j.val]
  simp [step, harg]

private lemma abs_cosPosStep_sub_cosPosRamp_le {a : ℝ} (ha : 0 < a) (θ : ℝ) {M : ℕ} (hM : 1 ≤ M)
    {s z : ℝ} (hs0 : 0 < s) (hsh : s < a / (M : ℝ)) :
    |cosPosStep a θ M s z - cosPosRamp a θ M z| ≤ a / (M : ℝ) := by
  have hM_pos : (0 : ℝ) < (M : ℝ) := Nat.cast_pos.mpr (by omega)
  set h : ℝ := a / (M : ℝ)
  have hh_pos : 0 < h := div_pos ha hM_pos
  let diff : Fin M → ℝ := fun j =>
    (-h * Real.sin ((j : ℝ) * h + θ)) *
      (step (z - ((j : ℝ) * h + s)) - ramp ((z - (j : ℝ) * h) / h))
  have hdiff_eq : cosPosStep a θ M s z - cosPosRamp a θ M z = ∑ j : Fin M, diff j := by
    unfold cosPosStep cosPosRamp
    rw [← Finset.sum_sub_distrib]
    refine Finset.sum_congr rfl fun j _ => ?_
    dsimp [diff, h]
    ring
  have hzero_out : ∀ j : Fin M,
      ¬ ((j : ℝ) * h < z ∧ z < ((j.val + 1 : ℕ) : ℝ) * h) → diff j = 0 := by
    intro j hj
    dsimp [diff]
    rcases le_or_gt z ((j : ℝ) * h) with hle | hgt
    · have hst : step (z - ((j : ℝ) * h + s)) = 0 := by
        have : ¬ (0 < z - ((j : ℝ) * h + s)) := by linarith
        simp [step, this]
      have hrmp : ramp ((z - (j : ℝ) * h) / h) = 0 :=
        ramp_eq_zero_of_le_zero (div_nonpos_of_nonpos_of_nonneg (by linarith) hh_pos.le)
      rw [hst, hrmp, sub_self, mul_zero]
    · have hge : ((j.val + 1 : ℕ) : ℝ) * h ≤ z := by
        by_contra hlt
        push Not at hlt
        exact hj ⟨hgt, hlt⟩
      have hst : step (z - ((j : ℝ) * h + s)) = 1 := by
        have : 0 < z - ((j : ℝ) * h + s) := by
          push_cast at hge
          linarith
        simp [step, this]
      have hrmp : ramp ((z - (j : ℝ) * h) / h) = 1 := by
        refine ramp_eq_one_of_one_le ?_
        rw [one_le_div hh_pos]
        push_cast at hge
        linarith
      rw [hst, hrmp, sub_self, mul_zero]
  have hterm_le : ∀ j : Fin M, |diff j| ≤ h := by
    intro j
    dsimp [diff]
    rw [abs_mul, abs_mul, abs_neg, abs_of_pos hh_pos]
    have h1 : |step (z - ((j : ℝ) * h + s)) - ramp ((z - (j : ℝ) * h) / h)| ≤ 1 := by
      rw [abs_le]
      constructor <;> linarith [step_nonneg (z - ((j : ℝ) * h + s)),
        step_le_one (z - ((j : ℝ) * h + s)), ramp_nonneg ((z - (j : ℝ) * h) / h),
        ramp_le_one ((z - (j : ℝ) * h) / h)]
    have h2 : |Real.sin ((j : ℝ) * h + θ)| ≤ 1 := Real.abs_sin_le_one _
    have hprod : |Real.sin ((j : ℝ) * h + θ)| *
        |step (z - ((j : ℝ) * h + s)) - ramp ((z - (j : ℝ) * h) / h)| ≤ 1 := by
      calc
        |Real.sin ((j : ℝ) * h + θ)| *
            |step (z - ((j : ℝ) * h + s)) - ramp ((z - (j : ℝ) * h) / h)|
            ≤ 1 * 1 := mul_le_mul h2 h1 (abs_nonneg _) zero_le_one
        _ = 1 := one_mul 1
    calc
      h * |Real.sin ((j : ℝ) * h + θ)| *
          |step (z - ((j : ℝ) * h + s)) - ramp ((z - (j : ℝ) * h) / h)|
          = h * (|Real.sin ((j : ℝ) * h + θ)| *
              |step (z - ((j : ℝ) * h + s)) - ramp ((z - (j : ℝ) * h) / h)|) := by ring
      _ ≤ h * 1 := mul_le_mul_of_nonneg_left hprod hh_pos.le
      _ = h := mul_one h
  rw [hdiff_eq]
  by_cases hex : ∃ j₀ : Fin M, (j₀ : ℝ) * h < z ∧ z < ((j₀.val + 1 : ℕ) : ℝ) * h
  · obtain ⟨j₀, hj₀⟩ := hex
    have huniq : ∀ j : Fin M, j ≠ j₀ → diff j = 0 := by
      intro j hjne
      refine hzero_out j ?_
      rintro ⟨hjl, hjr⟩
      have hne_val : j.val ≠ j₀.val := fun hval => hjne (Fin.ext hval)
      rcases lt_or_gt_of_ne hne_val with hlt | hgt
      · have hle : ((j.val + 1 : ℕ) : ℝ) ≤ (j₀ : ℝ) := by exact_mod_cast hlt
        nlinarith
      · have hle : ((j₀.val + 1 : ℕ) : ℝ) ≤ (j : ℝ) := by exact_mod_cast hgt
        nlinarith
    rw [Finset.sum_eq_single j₀ (fun j _ hjne => huniq j hjne)
      (fun hm => absurd (Finset.mem_univ j₀) hm)]
    exact hterm_le j₀
  · push Not at hex
    have hsum0 : ∑ j : Fin M, diff j = 0 :=
      Finset.sum_eq_zero fun j _ => hzero_out j fun h => not_lt_of_ge (hex j h.1) h.2
    rw [hsum0, abs_zero]
    exact hh_pos.le

/-- **Two-sided cosine-to-step bound**: for `s ∈ (0, a / M)` and `|z| ≤ a`, `cosStep a θ M s z`
approximates `cos(z + θ) - cos θ` within `(a² + a) / M`. -/
theorem cosStep_approx {a : ℝ} (ha : 0 < a) (θ : ℝ) {M : ℕ} (hM : 1 ≤ M)
    {s : ℝ} (hs0 : 0 < s) (hsh : s < a / (M : ℝ)) {z : ℝ} (hz : |z| ≤ a) :
    |(Real.cos (z + θ) - Real.cos θ) - cosStep a θ M s z| ≤ (a ^ 2 + a) / (M : ℝ) := by
  have hstep_ramp : |cosStep a θ M s z - cosRamp a θ M z| ≤ a / (M : ℝ) := by
    unfold cosStep cosRamp
    rcases le_total 0 z with hz0 | hz0
    · rw [cosPosStep_eq_zero_of_nonpos ha (-θ) hM hs0 (neg_nonpos.mpr hz0),
        cosPosRamp_eq_zero_of_nonpos ha (-θ) hM (neg_nonpos.mpr hz0), add_zero, add_zero]
      exact abs_cosPosStep_sub_cosPosRamp_le ha θ hM hs0 hsh
    · rw [cosPosStep_eq_zero_of_nonpos ha θ hM hs0 hz0,
        cosPosRamp_eq_zero_of_nonpos ha θ hM hz0, zero_add, zero_add]
      exact abs_cosPosStep_sub_cosPosRamp_le ha (-θ) hM hs0 hsh
  have h1 := cosRamp_approx ha θ hM hz
  calc
    |(Real.cos (z + θ) - Real.cos θ) - cosStep a θ M s z|
        = |((Real.cos (z + θ) - Real.cos θ) - cosRamp a θ M z) -
            (cosStep a θ M s z - cosRamp a θ M z)| := by ring_nf
    _ ≤ |(Real.cos (z + θ) - Real.cos θ) - cosRamp a θ M z| +
          |cosStep a θ M s z - cosRamp a θ M z| := abs_sub _ _
    _ ≤ a ^ 2 / (M : ℝ) + a / (M : ℝ) := add_le_add h1 hstep_ramp
    _ = (a ^ 2 + a) / (M : ℝ) := by ring

/-- **Exponential convergence of scaled logistic sigmoid to the Heaviside step**: for any
`β : ℝ` and `t ≠ 0`, `|sigmoid(β t) - step t| ≤ exp(-β |t|)`. -/
theorem abs_sigmoid_sub_step_le (β : ℝ) {t : ℝ} (ht : t ≠ 0) :
    |Real.sigmoid (β * t) - step t| ≤ Real.exp (-(β * |t|)) := by
  have hsig_le : ∀ u : ℝ, Real.sigmoid (-u) ≤ Real.exp (-u) := by
    intro u
    rw [Real.sigmoid_def, neg_neg, Real.exp_neg]
    exact inv_anti₀ (Real.exp_pos u) (by linarith)
  rcases lt_or_gt_of_ne ht with ht_neg | ht_pos
  · have hst : step t = 0 := by simp [step, not_lt.mpr ht_neg.le]
    rw [hst, sub_zero, abs_of_pos (Real.sigmoid_pos _), abs_of_neg ht_neg]
    have heq : β * t = -(β * -t) := by ring
    rw [heq]
    exact hsig_le (β * -t)
  · have hst : step t = 1 := by simp [step, ht_pos]
    rw [hst, abs_sub_comm, abs_of_pos (sub_pos.mpr (Real.sigmoid_lt_one _)),
      abs_of_pos ht_pos]
    have hneg : 1 - Real.sigmoid (β * t) = Real.sigmoid (-(β * t)) := by
      linarith [Real.sigmoid_neg (β * t)]
    rw [hneg]
    exact hsig_le (β * t)

private lemma exists_mem_Ioo_notMem_finset {h : ℝ} (hh : 0 < h) (S : Finset ℝ) :
    ∃ s ∈ Set.Ioo (0 : ℝ) h, s ∉ S := by
  have hinf : (Set.Ioo (0 : ℝ) h).Infinite := by
    refine Set.infinite_of_injective_forall_mem (f := fun n : ℕ => h / ((n : ℝ) + 2)) ?_ ?_
    · intro m n hmn
      have hm : (0 : ℝ) < (m : ℝ) + 2 := by positivity
      have hn : (0 : ℝ) < (n : ℝ) + 2 := by positivity
      have h1 : h * ((n : ℝ) + 2) = h * ((m : ℝ) + 2) := by
        have := (div_eq_div_iff hm.ne' hn.ne').mp hmn
        linarith
      have h2 : (n : ℝ) + 2 = (m : ℝ) + 2 := mul_left_cancel₀ hh.ne' h1
      exact Nat.cast_injective (by linarith : (m : ℝ) = (n : ℝ))
    · intro n
      have hn : (0 : ℝ) < (n : ℝ) + 2 := by positivity
      exact ⟨div_pos hh hn, (div_lt_iff₀ hn).mpr (by nlinarith)⟩
  by_contra hall
  push Not at hall
  exact hinf (S.finite_toSet.subset fun s hs => hall s hs)

private lemma exp_neg_le_of_inv_le {u ε : ℝ} (hε : 0 < ε) (hu : 1 / ε ≤ u) :
    Real.exp (-u) ≤ ε := by
  have hu_pos : 0 < u := lt_of_lt_of_le (div_pos one_pos hε) hu
  have hexp : u ≤ Real.exp u := by linarith [Real.add_one_le_exp u]
  calc
    Real.exp (-u) = (Real.exp u)⁻¹ := Real.exp_neg u
    _ ≤ u⁻¹ := inv_anti₀ hu_pos hexp
    _ ≤ (1 / ε)⁻¹ := inv_anti₀ (div_pos one_pos hε) hu
    _ = ε := by simp

/-- **Finite-point cosine-to-sigmoid dictionary lemma**: for any `a > 0`, `θ : ℝ`, finite
points `zs : Fin K → ℝ` with `|zs k| ≤ a`, and `η > 0`, there is a finite linear combination
of affine `Real.sigmoid` units with total `ℓ₁` weight at most `2 a` approximating
`cos(zs k + θ) - cos θ` within `η` at every `k : Fin K`. -/
theorem cos_approx_by_sigmoid {a : ℝ} (ha : 0 < a) (θ : ℝ) {K : ℕ} (zs : Fin K → ℝ)
    (hzs : ∀ k : Fin K, |zs k| ≤ a) {η : ℝ} (hη : 0 < η) :
    ∃ (L : ℕ) (c u b : Fin L → ℝ),
      (∑ q : Fin L, |c q| ≤ 2 * a) ∧
      ∀ k : Fin K,
        |(Real.cos (zs k + θ) - Real.cos θ) -
          ∑ q : Fin L, c q * Real.sigmoid (u q * zs k + b q)| ≤ η := by
  classical
  let M : ℕ := Nat.floor (2 * (a ^ 2 + a) / η) + 1
  have hM : 1 ≤ M := by omega
  have hM_pos : (0 : ℝ) < (M : ℝ) := Nat.cast_pos.mpr (by omega)
  have hM_gt : 2 * (a ^ 2 + a) / η < (M : ℝ) := by
    dsimp [M]
    push_cast
    exact Nat.lt_floor_add_one (2 * (a ^ 2 + a) / η)
  have hstep_bd : (a ^ 2 + a) / (M : ℝ) ≤ η / 2 := by
    rw [div_le_iff₀ hM_pos]
    have := (div_lt_iff₀ hη).mp hM_gt
    linarith
  set h : ℝ := a / (M : ℝ)
  have hh_pos : 0 < h := div_pos ha hM_pos
  let bad : Finset ℝ :=
    Finset.univ.biUnion fun k : Fin K =>
      Finset.univ.biUnion fun j : Fin M => {zs k - (j : ℝ) * h, -zs k - (j : ℝ) * h}
  obtain ⟨s, hs_mem, hs_notMem⟩ := exists_mem_Ioo_notMem_finset hh_pos bad
  have hs_ne_pos : ∀ (k : Fin K) (j : Fin M), zs k - ((j : ℝ) * h + s) ≠ 0 := by
    intro k j heq
    apply hs_notMem
    refine Finset.mem_biUnion.mpr ⟨k, Finset.mem_univ k, Finset.mem_biUnion.mpr ⟨j,
      Finset.mem_univ j, ?_⟩⟩
    have hs_eq : s = zs k - (j : ℝ) * h := by linarith
    simp [hs_eq]
  have hs_ne_neg : ∀ (k : Fin K) (j : Fin M), -zs k - ((j : ℝ) * h + s) ≠ 0 := by
    intro k j heq
    apply hs_notMem
    refine Finset.mem_biUnion.mpr ⟨k, Finset.mem_univ k, Finset.mem_biUnion.mpr ⟨j,
      Finset.mem_univ j, ?_⟩⟩
    have hs_eq : s = -zs k - (j : ℝ) * h := by linarith
    simp [hs_eq]
  set δ : ℝ := η / (4 * a)
  have hδ_pos : 0 < δ := div_pos hη (by positivity)
  let β : ℝ := 1 + ∑ k : Fin K, ∑ j : Fin M,
    (1 / (δ * |zs k - ((j : ℝ) * h + s)|) + 1 / (δ * |-zs k - ((j : ℝ) * h + s)|))
  have hsig_pos_err : ∀ (k : Fin K) (j : Fin M),
      |Real.sigmoid (β * (zs k - ((j : ℝ) * h + s))) - step (zs k - ((j : ℝ) * h + s))| ≤ δ := by
    intro k j
    have hne := hs_ne_pos k j
    have habs_pos : 0 < |zs k - ((j : ℝ) * h + s)| := abs_pos.mpr hne
    have hge : 1 / (δ * |zs k - ((j : ℝ) * h + s)|) ≤ β := by
      have h1 : 1 / (δ * |zs k - ((j : ℝ) * h + s)|) ≤
          1 / (δ * |zs k - ((j : ℝ) * h + s)|) + 1 / (δ * |-zs k - ((j : ℝ) * h + s)|) :=
        le_add_of_nonneg_right (div_nonneg zero_le_one (mul_nonneg hδ_pos.le (abs_nonneg _)))
      have h2 := Finset.single_le_sum (f := fun j' : Fin M =>
          1 / (δ * |zs k - ((j' : ℝ) * h + s)|) + 1 / (δ * |-zs k - ((j' : ℝ) * h + s)|))
        (fun j' _ => add_nonneg (div_nonneg zero_le_one (mul_nonneg hδ_pos.le (abs_nonneg _)))
          (div_nonneg zero_le_one (mul_nonneg hδ_pos.le (abs_nonneg _))))
        (Finset.mem_univ j)
      have h3 := Finset.single_le_sum (f := fun k' : Fin K => ∑ j' : Fin M,
          (1 / (δ * |zs k' - ((j' : ℝ) * h + s)|) + 1 / (δ * |-zs k' - ((j' : ℝ) * h + s)|)))
        (fun k' _ => Finset.sum_nonneg fun j' _ =>
          add_nonneg (div_nonneg zero_le_one (mul_nonneg hδ_pos.le (abs_nonneg _)))
            (div_nonneg zero_le_one (mul_nonneg hδ_pos.le (abs_nonneg _))))
        (Finset.mem_univ k)
      linarith
    have hmul : 1 / δ ≤ β * |zs k - ((j : ℝ) * h + s)| := by
      have hmul' := mul_le_mul_of_nonneg_right hge habs_pos.le
      have hcancel : 1 / (δ * |zs k - ((j : ℝ) * h + s)|) * |zs k - ((j : ℝ) * h + s)| =
          1 / δ := by
        field_simp [hδ_pos.ne', habs_pos.ne']
      linarith
    exact le_trans (abs_sigmoid_sub_step_le β hne) (exp_neg_le_of_inv_le hδ_pos hmul)
  have hsig_neg_err : ∀ (k : Fin K) (j : Fin M),
      |Real.sigmoid (β * (-zs k - ((j : ℝ) * h + s))) -
        step (-zs k - ((j : ℝ) * h + s))| ≤ δ := by
    intro k j
    have hne := hs_ne_neg k j
    have habs_pos : 0 < |-zs k - ((j : ℝ) * h + s)| := abs_pos.mpr hne
    have hge : 1 / (δ * |-zs k - ((j : ℝ) * h + s)|) ≤ β := by
      have h1 : 1 / (δ * |-zs k - ((j : ℝ) * h + s)|) ≤
          1 / (δ * |zs k - ((j : ℝ) * h + s)|) + 1 / (δ * |-zs k - ((j : ℝ) * h + s)|) :=
        le_add_of_nonneg_left (div_nonneg zero_le_one (mul_nonneg hδ_pos.le (abs_nonneg _)))
      have h2 := Finset.single_le_sum (f := fun j' : Fin M =>
          1 / (δ * |zs k - ((j' : ℝ) * h + s)|) + 1 / (δ * |-zs k - ((j' : ℝ) * h + s)|))
        (fun j' _ => add_nonneg (div_nonneg zero_le_one (mul_nonneg hδ_pos.le (abs_nonneg _)))
          (div_nonneg zero_le_one (mul_nonneg hδ_pos.le (abs_nonneg _))))
        (Finset.mem_univ j)
      have h3 := Finset.single_le_sum (f := fun k' : Fin K => ∑ j' : Fin M,
          (1 / (δ * |zs k' - ((j' : ℝ) * h + s)|) + 1 / (δ * |-zs k' - ((j' : ℝ) * h + s)|)))
        (fun k' _ => Finset.sum_nonneg fun j' _ =>
          add_nonneg (div_nonneg zero_le_one (mul_nonneg hδ_pos.le (abs_nonneg _)))
            (div_nonneg zero_le_one (mul_nonneg hδ_pos.le (abs_nonneg _))))
        (Finset.mem_univ k)
      linarith
    have hmul : 1 / δ ≤ β * |-zs k - ((j : ℝ) * h + s)| := by
      have hmul' := mul_le_mul_of_nonneg_right hge habs_pos.le
      have hcancel : 1 / (δ * |-zs k - ((j : ℝ) * h + s)|) * |-zs k - ((j : ℝ) * h + s)| =
          1 / δ := by
        field_simp [hδ_pos.ne', habs_pos.ne']
      linarith
    exact le_trans (abs_sigmoid_sub_step_le β hne) (exp_neg_le_of_inv_le hδ_pos hmul)
  let cPos : Fin M → ℝ := fun j => -h * Real.sin ((j : ℝ) * h + θ)
  let cNeg : Fin M → ℝ := fun j => -h * Real.sin ((j : ℝ) * h + (-θ))
  let uPos : Fin M → ℝ := fun _ => β
  let uNeg : Fin M → ℝ := fun _ => -β
  let bBoth : Fin M → ℝ := fun j => -β * ((j : ℝ) * h + s)
  have hl1_pos : ∑ j : Fin M, |cPos j| ≤ a := cosPosRamp_l1_le ha θ hM
  have hl1_neg : ∑ j : Fin M, |cNeg j| ≤ a := cosPosRamp_l1_le ha (-θ) hM
  refine ⟨M + M, Fin.append cPos cNeg, Fin.append uPos uNeg, Fin.append bBoth bBoth, ?_, ?_⟩
  · rw [Fin.sum_univ_add]
    simp only [Fin.append_left, Fin.append_right]
    linarith
  · intro k
    have hsplit :
        (∑ q : Fin (M + M), Fin.append cPos cNeg q *
            Real.sigmoid (Fin.append uPos uNeg q * zs k + Fin.append bBoth bBoth q)) -
          cosStep a θ M s (zs k) =
          (∑ j : Fin M, cPos j * (Real.sigmoid (β * (zs k - ((j : ℝ) * h + s))) -
            step (zs k - ((j : ℝ) * h + s)))) +
          (∑ j : Fin M, cNeg j * (Real.sigmoid (β * (-zs k - ((j : ℝ) * h + s))) -
            step (-zs k - ((j : ℝ) * h + s)))) := by
      rw [Fin.sum_univ_add]
      simp only [Fin.append_left, Fin.append_right, cosStep, cosPosStep, cPos, cNeg, uPos, uNeg,
        bBoth, h]
      have harg1 : ∀ j : Fin M,
          β * zs k + -β * ((j : ℝ) * (a / (M : ℝ)) + s) =
            β * (zs k - ((j : ℝ) * (a / (M : ℝ)) + s)) := fun j => by ring
      have harg2 : ∀ j : Fin M,
          -β * zs k + -β * ((j : ℝ) * (a / (M : ℝ)) + s) =
            β * (-zs k - ((j : ℝ) * (a / (M : ℝ)) + s)) := fun j => by ring
      simp_rw [harg1, harg2, mul_sub, Finset.sum_sub_distrib]
      ring
    have hsig_step_le :
        |(∑ q : Fin (M + M), Fin.append cPos cNeg q *
            Real.sigmoid (Fin.append uPos uNeg q * zs k + Fin.append bBoth bBoth q)) -
          cosStep a θ M s (zs k)| ≤ η / 2 := by
      rw [hsplit]
      have hpos_bd :
          |∑ j : Fin M, cPos j * (Real.sigmoid (β * (zs k - ((j : ℝ) * h + s))) -
            step (zs k - ((j : ℝ) * h + s)))| ≤ a * δ := by
        calc
          |∑ j : Fin M, cPos j * (Real.sigmoid (β * (zs k - ((j : ℝ) * h + s))) -
              step (zs k - ((j : ℝ) * h + s)))|
              ≤ ∑ j : Fin M, |cPos j * (Real.sigmoid (β * (zs k - ((j : ℝ) * h + s))) -
                  step (zs k - ((j : ℝ) * h + s)))| := Finset.abs_sum_le_sum_abs _ _
          _ ≤ ∑ j : Fin M, |cPos j| * δ := by
                refine Finset.sum_le_sum fun j _ => ?_
                rw [abs_mul]
                exact mul_le_mul_of_nonneg_left (hsig_pos_err k j) (abs_nonneg _)
          _ = (∑ j : Fin M, |cPos j|) * δ := (Finset.sum_mul _ _ _).symm
          _ ≤ a * δ := mul_le_mul_of_nonneg_right hl1_pos hδ_pos.le
      have hneg_bd :
          |∑ j : Fin M, cNeg j * (Real.sigmoid (β * (-zs k - ((j : ℝ) * h + s))) -
            step (-zs k - ((j : ℝ) * h + s)))| ≤ a * δ := by
        calc
          |∑ j : Fin M, cNeg j * (Real.sigmoid (β * (-zs k - ((j : ℝ) * h + s))) -
              step (-zs k - ((j : ℝ) * h + s)))|
              ≤ ∑ j : Fin M, |cNeg j * (Real.sigmoid (β * (-zs k - ((j : ℝ) * h + s))) -
                  step (-zs k - ((j : ℝ) * h + s)))| := Finset.abs_sum_le_sum_abs _ _
          _ ≤ ∑ j : Fin M, |cNeg j| * δ := by
                refine Finset.sum_le_sum fun j _ => ?_
                rw [abs_mul]
                exact mul_le_mul_of_nonneg_left (hsig_neg_err k j) (abs_nonneg _)
          _ = (∑ j : Fin M, |cNeg j|) * δ := (Finset.sum_mul _ _ _).symm
          _ ≤ a * δ := mul_le_mul_of_nonneg_right hl1_neg hδ_pos.le
      calc
        |(∑ j : Fin M, cPos j * (Real.sigmoid (β * (zs k - ((j : ℝ) * h + s))) -
              step (zs k - ((j : ℝ) * h + s)))) +
            (∑ j : Fin M, cNeg j * (Real.sigmoid (β * (-zs k - ((j : ℝ) * h + s))) -
              step (-zs k - ((j : ℝ) * h + s))))|
            ≤ |∑ j : Fin M, cPos j * (Real.sigmoid (β * (zs k - ((j : ℝ) * h + s))) -
                step (zs k - ((j : ℝ) * h + s)))| +
              |∑ j : Fin M, cNeg j * (Real.sigmoid (β * (-zs k - ((j : ℝ) * h + s))) -
                step (-zs k - ((j : ℝ) * h + s)))| := abs_add_le _ _
        _ ≤ a * δ + a * δ := add_le_add hpos_bd hneg_bd
        _ = η / 2 := by
              dsimp [δ]
              field_simp [ha.ne']
              ring
    have hcos_step := le_trans (cosStep_approx ha θ hM hs_mem.1 hs_mem.2 (hzs k)) hstep_bd
    calc
      |(Real.cos (zs k + θ) - Real.cos θ) -
          ∑ q : Fin (M + M), Fin.append cPos cNeg q *
            Real.sigmoid (Fin.append uPos uNeg q * zs k + Fin.append bBoth bBoth q)|
          = |((Real.cos (zs k + θ) - Real.cos θ) - cosStep a θ M s (zs k)) -
              ((∑ q : Fin (M + M), Fin.append cPos cNeg q *
                Real.sigmoid (Fin.append uPos uNeg q * zs k + Fin.append bBoth bBoth q)) -
                cosStep a θ M s (zs k))| := by ring_nf
      _ ≤ |(Real.cos (zs k + θ) - Real.cos θ) - cosStep a θ M s (zs k)| +
            |(∑ q : Fin (M + M), Fin.append cPos cNeg q *
              Real.sigmoid (Fin.append uPos uNeg q * zs k + Fin.append bBoth bBoth q)) -
              cosStep a θ M s (zs k)| := abs_sub _ _
      _ ≤ η / 2 + η / 2 := add_le_add hcos_step hsig_step_le
      _ = η := add_halves η

end CosineSigmoid

/-! ## 4. Classical Fourier Barron Theorems (Barron 1993, Theorem 1) -/

section FourierBarronTheorems

/-- The Fourier Barron first moment `∑_j |a_j| ‖ω_j‖₂` of a real finite trigonometric
polynomial `c₀ + ∑_j a_j cos(⟨ω_j, x⟩ + θ_j)`. -/
noncomputable def fourierBarronNorm {d N : ℕ} (a : Fin N → ℝ) (ω : Fin N → Fin d → ℝ) : ℝ :=
  ∑ j : Fin N, |a j| * eucNorm (ω j)

/-- The complex Fourier Barron first moment `∑_j ‖cHat_j‖ ‖ω_j‖₂` of a complex finite Fourier
sum `Re (∑_j cHat_j exp(i ⟨ω_j, x⟩))`. -/
noncomputable def complexFourierBarronNorm {d N : ℕ} (cHat : Fin N → ℂ)
    (ω : Fin N → Fin d → ℝ) : ℝ :=
  ∑ j : Fin N, ‖cHat j‖ * eucNorm (ω j)

/-- A real finite trigonometric polynomial minus its value at `0` is uniformly approximated on
`pts` within `η` by a finite ridge dictionary in `σ` of total `ℓ₁` weight at most
`2 r · fourierBarronNorm a ω`, given a 1D cosine-approximation oracle for `σ`. -/
private lemma fourier_trig_approx_by_ridge {d N K : ℕ} (σ : ℝ → ℝ)
    (hcos : ∀ (A : ℝ), 0 < A → ∀ (θ : ℝ) (zs : Fin K → ℝ),
      (∀ k : Fin K, |zs k| ≤ A) → ∀ (ε : ℝ), 0 < ε →
      ∃ (L : ℕ) (c u b : Fin L → ℝ),
        (∑ q : Fin L, |c q| ≤ 2 * A) ∧
        ∀ k : Fin K,
          |(Real.cos (zs k + θ) - Real.cos θ) - ∑ q : Fin L, c q * σ (u q * zs k + b q)| ≤ ε)
    (a : Fin N → ℝ) (ω : Fin N → Fin d → ℝ) (θ : Fin N → ℝ)
    (pts : Fin K → Fin d → ℝ) {r : ℝ} (hr : 0 ≤ r) (hpts : ∀ k : Fin K, eucNorm (pts k) ≤ r)
    {η : ℝ} (hη : 0 < η) :
    ∃ (N' : ℕ) (C' : Fin N' → ℝ) (W' : Fin N' → Fin d → ℝ) (B' : Fin N' → ℝ),
      (∑ q : Fin N', |C' q| ≤ 2 * r * fourierBarronNorm a ω) ∧
      ∀ k : Fin K,
        |(∑ j : Fin N, a j * (Real.cos ((∑ i : Fin d, ω j i * pts k i) + θ j) -
            Real.cos (θ j))) -
          ∑ q : Fin N', C' q * σ ((∑ i : Fin d, W' q i * pts k i) + B' q)| ≤ η := by
  have hterm : ∀ j : Fin N,
      ∃ (L : ℕ) (c : Fin L → ℝ) (w : Fin L → Fin d → ℝ) (b : Fin L → ℝ),
        (∑ q : Fin L, |c q| ≤ 2 * r * (|a j| * eucNorm (ω j))) ∧
        ∀ k : Fin K,
          |a j * (Real.cos ((∑ i : Fin d, ω j i * pts k i) + θ j) - Real.cos (θ j)) -
            ∑ q : Fin L, c q * σ ((∑ i : Fin d, w q i * pts k i) + b q)| ≤ η / (N : ℝ) := by
    intro j
    have hN_pos : (0 : ℝ) < (N : ℝ) := Nat.cast_pos.mpr (Fin.pos j)
    have hdot_bd : ∀ k : Fin K, |∑ i : Fin d, ω j i * pts k i| ≤ r * eucNorm (ω j) := by
      intro k
      calc
        |∑ i : Fin d, ω j i * pts k i|
            ≤ eucNorm (ω j) * eucNorm (pts k) := abs_dot_le_eucNorm_mul (ω j) (pts k)
        _ ≤ eucNorm (ω j) * r := mul_le_mul_of_nonneg_left (hpts k) (eucNorm_nonneg _)
        _ = r * eucNorm (ω j) := mul_comm _ _
    have hA_nonneg : 0 ≤ r * eucNorm (ω j) := mul_nonneg hr (eucNorm_nonneg _)
    by_cases htriv : a j = 0 ∨ r * eucNorm (ω j) = 0
    · refine ⟨0, Fin.elim0, Fin.elim0, Fin.elim0, ?_, ?_⟩
      · simp only [Finset.univ_eq_empty, Finset.sum_empty]
        exact mul_nonneg (mul_nonneg zero_le_two hr)
          (mul_nonneg (abs_nonneg _) (eucNorm_nonneg _))
      · intro k
        have hzero :
            a j * (Real.cos ((∑ i : Fin d, ω j i * pts k i) + θ j) - Real.cos (θ j)) = 0 := by
          rcases htriv with ha0 | hA0
          · simp [ha0]
          · have hdot0 : ∑ i : Fin d, ω j i * pts k i = 0 :=
              abs_eq_zero.mp (le_antisymm (hA0 ▸ hdot_bd k) (abs_nonneg _))
            simp [hdot0]
        simp only [hzero, Finset.univ_eq_empty, Finset.sum_empty, sub_self, abs_zero]
        exact div_nonneg hη.le hN_pos.le
    · push Not at htriv
      have ha_pos : 0 < |a j| := abs_pos.mpr htriv.1
      have hA_pos : 0 < r * eucNorm (ω j) := lt_of_le_of_ne hA_nonneg (Ne.symm htriv.2)
      have hε_pos : 0 < η / ((N : ℝ) * |a j|) := div_pos hη (mul_pos hN_pos ha_pos)
      obtain ⟨L, c, u, b, hl1, happ⟩ :=
        hcos (r * eucNorm (ω j)) hA_pos (θ j) (fun k => ∑ i : Fin d, ω j i * pts k i)
          hdot_bd (η / ((N : ℝ) * |a j|)) hε_pos
      refine ⟨L, fun q => a j * c q, fun q i => u q * ω j i, b, ?_, ?_⟩
      · calc
          ∑ q : Fin L, |a j * c q|
              = |a j| * ∑ q : Fin L, |c q| := by
                simp_rw [abs_mul]
                rw [← Finset.mul_sum]
          _ ≤ |a j| * (2 * (r * eucNorm (ω j))) := mul_le_mul_of_nonneg_left hl1 ha_pos.le
          _ = 2 * r * (|a j| * eucNorm (ω j)) := by ring
      · intro k
        have harg : ∀ q : Fin L,
            (∑ i : Fin d, u q * ω j i * pts k i) + b q =
              u q * (∑ i : Fin d, ω j i * pts k i) + b q := by
          intro q
          rw [Finset.mul_sum]
          congr 1
          exact Finset.sum_congr rfl fun i _ => by ring
        simp_rw [harg, mul_assoc, ← Finset.mul_sum, ← mul_sub, abs_mul]
        calc
          |a j| * |(Real.cos ((∑ i : Fin d, ω j i * pts k i) + θ j) - Real.cos (θ j)) -
              ∑ q : Fin L, c q * σ (u q * (∑ i : Fin d, ω j i * pts k i) + b q)|
              ≤ |a j| * (η / ((N : ℝ) * |a j|)) := mul_le_mul_of_nonneg_left (happ k) ha_pos.le
          _ = η / (N : ℝ) := by field_simp [hN_pos.ne', ha_pos.ne']
  choose L c w b hl1 happ using hterm
  let ι := Σ j : Fin N, Fin (L j)
  let N' : ℕ := Fintype.card ι
  let e : ι ≃ Fin N' := Fintype.equivFin ι
  let C' : Fin N' → ℝ := fun q => c (e.symm q).1 (e.symm q).2
  let W' : Fin N' → Fin d → ℝ := fun q => w (e.symm q).1 (e.symm q).2
  let B' : Fin N' → ℝ := fun q => b (e.symm q).1 (e.symm q).2
  refine ⟨N', C', W', B', ?_, ?_⟩
  · have hsum_l1 : ∑ q : Fin N', |C' q| = ∑ j : Fin N, ∑ r : Fin (L j), |c j r| := by
      rw [← e.sum_comp]
      have hpoint : ∀ p : ι, |C' (e p)| = |c p.1 p.2| := fun p => by
        dsimp only [C']
        rw [e.symm_apply_apply]
      simp_rw [hpoint]
      exact Fintype.sum_sigma _
    rw [hsum_l1, fourierBarronNorm, Finset.mul_sum]
    exact Finset.sum_le_sum fun j _ => hl1 j
  · intro k
    have hsum_val :
        ∑ q : Fin N', C' q * σ ((∑ i : Fin d, W' q i * pts k i) + B' q) =
          ∑ j : Fin N, ∑ r : Fin (L j),
            c j r * σ ((∑ i : Fin d, w j r i * pts k i) + b j r) := by
      rw [← e.sum_comp]
      have hpoint : ∀ p : ι,
          C' (e p) * σ ((∑ i : Fin d, W' (e p) i * pts k i) + B' (e p)) =
            c p.1 p.2 * σ ((∑ i : Fin d, w p.1 p.2 i * pts k i) + b p.1 p.2) := fun p => by
        dsimp only [C', W', B']
        rw [e.symm_apply_apply]
      simp_rw [hpoint]
      exact Fintype.sum_sigma _
    rw [hsum_val, ← Finset.sum_sub_distrib]
    calc
      |∑ j : Fin N, (a j * (Real.cos ((∑ i : Fin d, ω j i * pts k i) + θ j) - Real.cos (θ j)) -
          ∑ r : Fin (L j), c j r * σ ((∑ i : Fin d, w j r i * pts k i) + b j r))|
          ≤ ∑ j : Fin N,
              |a j * (Real.cos ((∑ i : Fin d, ω j i * pts k i) + θ j) - Real.cos (θ j)) -
                ∑ r : Fin (L j), c j r * σ ((∑ i : Fin d, w j r i * pts k i) + b j r)| :=
            Finset.abs_sum_le_sum_abs _ _
      _ ≤ ∑ _j : Fin N, (η / (N : ℝ)) := Finset.sum_le_sum fun j _ => happ j k
      _ ≤ η := by
            rcases Nat.eq_zero_or_pos N with rfl | hN
            · simp [hη.le]
            · simp only [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
              rw [mul_div_cancel₀ _ (Nat.cast_ne_zero.mpr hN.ne')]

/-- Exact realization of a single-hidden-layer `NN.ramp` network of width `m` by a native
depth-`1`, width-`2 * m` ReLU MLP via `ramp t = relu t - relu (t - 1)`. -/
theorem ramp_layer_to_relu_mlp {d m : ℕ}
    (netW : Fin m → Fin d → ℝ) (netB netC : Fin m → ℝ) (bOut : ℝ) :
    ∃ net : Layer d 1, net.IsReLUMLP ∧ net.depth = 1 ∧ net.width = 2 * m ∧
      ∀ x : Fin d → ℝ,
        net.eval x 0 =
          (Layer.dense netW netB ⨟ Layer.act ramp ⨟
            Layer.dense (fun _ : Fin 1 => netC) (fun _ : Fin 1 => bOut)).eval x 0 := by
  let reluW : Fin (2 * m) → Fin d → ℝ := fun q =>
    if h : q.val < m then netW ⟨q.val, h⟩ else netW ⟨q.val - m, by omega⟩
  let reluB : Fin (2 * m) → ℝ := fun q =>
    if h : q.val < m then netB ⟨q.val, h⟩ else netB ⟨q.val - m, by omega⟩ - 1
  let reluC : Fin (2 * m) → ℝ := fun q =>
    if h : q.val < m then netC ⟨q.val, h⟩ else -netC ⟨q.val - m, by omega⟩
  let net : Layer d 1 :=
    Layer.dense reluW reluB ⨟ Layer.relu ⨟ Layer.dense (fun _ => reluC) (fun _ => bOut)
  refine ⟨net, ⟨⟨trivial, rfl⟩, trivial⟩, rfl, by simp [net, Layer.width, Layer.relu], ?_⟩
  intro x
  simp only [net, Layer.relu, Layer.eval_seq, Layer.eval_dense, Layer.eval_act]
  congr 1
  rw [← (finCongr (two_mul m).symm).sum_comp, Fin.sum_univ_add]
  have hleft :
      ∑ j : Fin m,
          reluC (finCongr (two_mul m).symm (Fin.castAdd m j)) *
            relu ((∑ i : Fin d,
              reluW (finCongr (two_mul m).symm (Fin.castAdd m j)) i * x i) +
              reluB (finCongr (two_mul m).symm (Fin.castAdd m j))) =
        ∑ j : Fin m, netC j * relu ((∑ i : Fin d, netW j i * x i) + netB j) := by
    refine Finset.sum_congr rfl fun j _ => ?_
    simp [reluW, reluB, reluC, j.isLt]
  have hright :
      ∑ j : Fin m,
          reluC (finCongr (two_mul m).symm (Fin.natAdd m j)) *
            relu ((∑ i : Fin d,
              reluW (finCongr (two_mul m).symm (Fin.natAdd m j)) i * x i) +
              reluB (finCongr (two_mul m).symm (Fin.natAdd m j))) =
        ∑ j : Fin m, (-netC j) * relu ((∑ i : Fin d, netW j i * x i) + netB j - 1) := by
    refine Finset.sum_congr rfl fun j _ => ?_
    have hnot : ¬ (m + j.val < m) := by omega
    simp only [reluW, reluB, reluC, finCongr_apply, Fin.val_cast, Fin.val_natAdd, hnot,
      ↓reduceDIte, Nat.add_sub_cancel_left, Fin.eta]
    ring_nf
  rw [hleft, hright, ← Finset.sum_add_distrib]
  refine Finset.sum_congr rfl fun j _ => ?_
  unfold ramp
  ring

/-- **Classical Fourier Barron `L²` Rate (`NN.ramp`, Barron 1993 Theorem 1 — 2× sharp)**:
any real finite trigonometric polynomial `f(x) = c₀ + ∑_j a_j cos(⟨ω_j, x⟩ + θ_j)` on points
in the closed Euclidean ball of radius `r` is approximated in weighted `L²(μ)` by a native
depth-`1`, width-`m` `NN.ramp` network within `r · fourierBarronNorm a ω / √m + η`. -/
theorem fourier_barron_l2_rate_ramp {d N K m : ℕ} (hm : 1 ≤ m)
    (c₀ : ℝ) (a : Fin N → ℝ) (ω : Fin N → Fin d → ℝ) (θ : Fin N → ℝ)
    (pts : Fin K → Fin d → ℝ) {r : ℝ} (hr : 0 ≤ r) (hpts : ∀ k : Fin K, eucNorm (pts k) ≤ r)
    (μ : Fin K → ℝ) (hμ_nonneg : ∀ k : Fin K, 0 ≤ μ k) (hμ_sum : ∑ k : Fin K, μ k = 1)
    {η : ℝ} (hη : 0 < η) :
    let f : (Fin d → ℝ) → ℝ := fun x =>
      c₀ + ∑ j : Fin N, a j * Real.cos ((∑ i : Fin d, ω j i * x i) + θ j)
    ∃ (netW : Fin m → Fin d → ℝ) (netB netC : Fin m → ℝ) (bOut : ℝ),
      let net : Layer d 1 :=
        Layer.dense netW netB ⨟ Layer.act ramp ⨟
          Layer.dense (fun _ => netC) (fun _ => bOut)
      net.depth = 1 ∧ net.width = m ∧
      Real.sqrt (∑ k : Fin K, μ k * (f (pts k) - net.eval (pts k) 0) ^ 2) ≤
        r * fourierBarronNorm a ω / Real.sqrt m + η := by
  intro f
  obtain ⟨N', C', W', B', hl1, happ⟩ :=
    fourier_trig_approx_by_ridge ramp
      (fun A hA θ' zs hzs ε hε => by
        obtain ⟨L, c, u, b, h1, h2⟩ := cos_approx_by_ramp hA θ' hε
        exact ⟨L, c, u, b, h1, fun k => h2 (zs k) (hzs k)⟩)
      a ω θ pts hr hpts hη
  let C₀ : ℝ := c₀ + ∑ j : Fin N, a j * Real.cos (θ j)
  let g : (Fin d → ℝ) → ℝ := fun x =>
    ∑ q : Fin N', C' q * ramp ((∑ i : Fin d, W' q i * x i) + B' q)
  obtain ⟨netW, netB, netC, bOut', _, _, hbarron⟩ :=
    barron_l2_rate_ramp_sharp hm C' W' B' pts μ hμ_nonneg hμ_sum
  let bOut : ℝ := bOut' + C₀
  let net : Layer d 1 :=
    Layer.dense netW netB ⨟ Layer.act ramp ⨟ Layer.dense (fun _ => netC) (fun _ => bOut)
  let net' : Layer d 1 :=
    Layer.dense netW netB ⨟ Layer.act ramp ⨟ Layer.dense (fun _ => netC) (fun _ => bOut')
  refine ⟨netW, netB, netC, bOut, rfl, by simp [Layer.width], ?_⟩
  have hshift : ∀ k : Fin K, f (pts k) - net.eval (pts k) 0 =
      (f (pts k) - C₀) - net'.eval (pts k) 0 := by
    intro k
    have hnet_eq : net.eval (pts k) 0 = net'.eval (pts k) 0 + C₀ := by
      simp only [net, net', bOut, Layer.eval_seq, Layer.eval_dense, Layer.eval_act]
      ring
    linarith
  have hsub_eq : ∀ k : Fin K,
      f (pts k) - C₀ =
        ∑ j : Fin N, a j * (Real.cos ((∑ i : Fin d, ω j i * pts k i) + θ j) - Real.cos (θ j)) := by
    intro k
    dsimp [f, C₀]
    simp_rw [mul_sub, Finset.sum_sub_distrib]
    ring
  have hfg_l2 : Real.sqrt (∑ k : Fin K, μ k * ((f (pts k) - C₀) - g (pts k)) ^ 2) ≤ η := by
    refine weighted_l2_le_of_abs_le μ hμ_nonneg hμ_sum
      (fun k => f (pts k) - C₀) (fun k => g (pts k)) hη.le fun k => ?_
    rw [hsub_eq k]
    exact happ k
  have hbarron' :
      Real.sqrt (∑ k : Fin K, μ k * (g (pts k) - net'.eval (pts k) 0) ^ 2) ≤
        r * fourierBarronNorm a ω / Real.sqrt m := by
    have hden_pos : 0 < 2 * Real.sqrt m := by
      have hm_pos : (0 : ℝ) < (m : ℝ) := Nat.cast_pos.mpr (by omega)
      exact mul_pos zero_lt_two (Real.sqrt_pos.mpr hm_pos)
    calc
      Real.sqrt (∑ k : Fin K, μ k * (g (pts k) - net'.eval (pts k) 0) ^ 2)
          ≤ (∑ q : Fin N', |C' q|) / (2 * Real.sqrt m) := hbarron
      _ ≤ (2 * r * fourierBarronNorm a ω) / (2 * Real.sqrt m) :=
            div_le_div_of_nonneg_right hl1 hden_pos.le
      _ = r * fourierBarronNorm a ω / Real.sqrt m := by ring
  have hsum_shift :
      (∑ k : Fin K, μ k * (f (pts k) - net.eval (pts k) 0) ^ 2) =
        ∑ k : Fin K, μ k * ((f (pts k) - C₀) - net'.eval (pts k) 0) ^ 2 :=
    Finset.sum_congr rfl fun k _ => by rw [hshift k]
  change Real.sqrt (∑ k : Fin K, μ k * (f (pts k) - net.eval (pts k) 0) ^ 2) ≤
    r * fourierBarronNorm a ω / Real.sqrt m + η
  rw [hsum_shift]
  calc
    Real.sqrt (∑ k : Fin K, μ k * ((f (pts k) - C₀) - net'.eval (pts k) 0) ^ 2)
        ≤ Real.sqrt (∑ k : Fin K, μ k * ((f (pts k) - C₀) - g (pts k)) ^ 2) +
            Real.sqrt (∑ k : Fin K, μ k * (g (pts k) - net'.eval (pts k) 0) ^ 2) :=
          weighted_l2_triangle μ hμ_nonneg
            (fun k => f (pts k) - C₀) (fun k => g (pts k)) (fun k => net'.eval (pts k) 0)
    _ ≤ η + r * fourierBarronNorm a ω / Real.sqrt m := add_le_add hfg_l2 hbarron'
    _ = r * fourierBarronNorm a ω / Real.sqrt m + η := add_comm _ _

/-- **Classical Fourier Barron `L²` Rate (`Layer.sigmoid`, Barron 1993 Theorem 1 — 2× sharp)**:
any real finite trigonometric polynomial `f(x) = c₀ + ∑_j a_j cos(⟨ω_j, x⟩ + θ_j)` on points
in the closed Euclidean ball of radius `r` is approximated in weighted `L²(μ)` by a native
depth-`1`, width-`m` logistic `Layer.sigmoid` network within
`r · fourierBarronNorm a ω / √m + η`. -/
theorem fourier_barron_l2_rate_sigmoid {d N K m : ℕ} (hm : 1 ≤ m)
    (c₀ : ℝ) (a : Fin N → ℝ) (ω : Fin N → Fin d → ℝ) (θ : Fin N → ℝ)
    (pts : Fin K → Fin d → ℝ) {r : ℝ} (hr : 0 ≤ r) (hpts : ∀ k : Fin K, eucNorm (pts k) ≤ r)
    (μ : Fin K → ℝ) (hμ_nonneg : ∀ k : Fin K, 0 ≤ μ k) (hμ_sum : ∑ k : Fin K, μ k = 1)
    {η : ℝ} (hη : 0 < η) :
    let f : (Fin d → ℝ) → ℝ := fun x =>
      c₀ + ∑ j : Fin N, a j * Real.cos ((∑ i : Fin d, ω j i * x i) + θ j)
    ∃ (netW : Fin m → Fin d → ℝ) (netB netC : Fin m → ℝ) (bOut : ℝ),
      let net : Layer d 1 :=
        Layer.dense netW netB ⨟ Layer.sigmoid ⨟
          Layer.dense (fun _ => netC) (fun _ => bOut)
      net.depth = 1 ∧ net.width = m ∧
      Real.sqrt (∑ k : Fin K, μ k * (f (pts k) - net.eval (pts k) 0) ^ 2) ≤
        r * fourierBarronNorm a ω / Real.sqrt m + η := by
  intro f
  obtain ⟨N', C', W', B', hl1, happ⟩ :=
    fourier_trig_approx_by_ridge Real.sigmoid
      (fun A hA θ' zs hzs ε hε => cos_approx_by_sigmoid hA θ' zs hzs hε)
      a ω θ pts hr hpts hη
  let C₀ : ℝ := c₀ + ∑ j : Fin N, a j * Real.cos (θ j)
  let g : (Fin d → ℝ) → ℝ := fun x =>
    ∑ q : Fin N', C' q * Real.sigmoid ((∑ i : Fin d, W' q i * x i) + B' q)
  obtain ⟨netW, netB, netC, bOut', _, _, hbarron⟩ :=
    barron_l2_rate_sigmoid_sharp hm C' W' B' pts μ hμ_nonneg hμ_sum
  let bOut : ℝ := bOut' + C₀
  let net : Layer d 1 :=
    Layer.dense netW netB ⨟ Layer.sigmoid ⨟ Layer.dense (fun _ => netC) (fun _ => bOut)
  let net' : Layer d 1 :=
    Layer.dense netW netB ⨟ Layer.sigmoid ⨟ Layer.dense (fun _ => netC) (fun _ => bOut')
  refine ⟨netW, netB, netC, bOut, rfl, by simp [Layer.width, Layer.sigmoid], ?_⟩
  have hshift : ∀ k : Fin K, f (pts k) - net.eval (pts k) 0 =
      (f (pts k) - C₀) - net'.eval (pts k) 0 := by
    intro k
    have hnet_eq : net.eval (pts k) 0 = net'.eval (pts k) 0 + C₀ := by
      simp only [net, net', bOut, Layer.sigmoid, Layer.eval_seq, Layer.eval_dense, Layer.eval_act]
      ring
    linarith
  have hsub_eq : ∀ k : Fin K,
      f (pts k) - C₀ =
        ∑ j : Fin N, a j * (Real.cos ((∑ i : Fin d, ω j i * pts k i) + θ j) - Real.cos (θ j)) := by
    intro k
    dsimp [f, C₀]
    simp_rw [mul_sub, Finset.sum_sub_distrib]
    ring
  have hfg_l2 : Real.sqrt (∑ k : Fin K, μ k * ((f (pts k) - C₀) - g (pts k)) ^ 2) ≤ η := by
    refine weighted_l2_le_of_abs_le μ hμ_nonneg hμ_sum
      (fun k => f (pts k) - C₀) (fun k => g (pts k)) hη.le fun k => ?_
    rw [hsub_eq k]
    exact happ k
  have hbarron' :
      Real.sqrt (∑ k : Fin K, μ k * (g (pts k) - net'.eval (pts k) 0) ^ 2) ≤
        r * fourierBarronNorm a ω / Real.sqrt m := by
    have hden_pos : 0 < 2 * Real.sqrt m := by
      have hm_pos : (0 : ℝ) < (m : ℝ) := Nat.cast_pos.mpr (by omega)
      exact mul_pos zero_lt_two (Real.sqrt_pos.mpr hm_pos)
    calc
      Real.sqrt (∑ k : Fin K, μ k * (g (pts k) - net'.eval (pts k) 0) ^ 2)
          ≤ (∑ q : Fin N', |C' q|) / (2 * Real.sqrt m) := hbarron
      _ ≤ (2 * r * fourierBarronNorm a ω) / (2 * Real.sqrt m) :=
            div_le_div_of_nonneg_right hl1 hden_pos.le
      _ = r * fourierBarronNorm a ω / Real.sqrt m := by ring
  have hsum_shift :
      (∑ k : Fin K, μ k * (f (pts k) - net.eval (pts k) 0) ^ 2) =
        ∑ k : Fin K, μ k * ((f (pts k) - C₀) - net'.eval (pts k) 0) ^ 2 :=
    Finset.sum_congr rfl fun k _ => by rw [hshift k]
  change Real.sqrt (∑ k : Fin K, μ k * (f (pts k) - net.eval (pts k) 0) ^ 2) ≤
    r * fourierBarronNorm a ω / Real.sqrt m + η
  rw [hsum_shift]
  calc
    Real.sqrt (∑ k : Fin K, μ k * ((f (pts k) - C₀) - net'.eval (pts k) 0) ^ 2)
        ≤ Real.sqrt (∑ k : Fin K, μ k * ((f (pts k) - C₀) - g (pts k)) ^ 2) +
            Real.sqrt (∑ k : Fin K, μ k * (g (pts k) - net'.eval (pts k) 0) ^ 2) :=
          weighted_l2_triangle μ hμ_nonneg
            (fun k => f (pts k) - C₀) (fun k => g (pts k)) (fun k => net'.eval (pts k) 0)
    _ ≤ η + r * fourierBarronNorm a ω / Real.sqrt m := add_le_add hfg_l2 hbarron'
    _ = r * fourierBarronNorm a ω / Real.sqrt m + η := add_comm _ _

/-- **Classical Fourier Barron `L²` Rate (`IsReLUMLP`)**: expanding each `NN.ramp` unit into
two ReLUs gives a native depth-`1`, width-`2 * m` ReLU MLP approximating any real finite
trigonometric polynomial within `r · fourierBarronNorm a ω / √m + η`. -/
theorem fourier_barron_l2_rate_relu {d N K m : ℕ} (hm : 1 ≤ m)
    (c₀ : ℝ) (a : Fin N → ℝ) (ω : Fin N → Fin d → ℝ) (θ : Fin N → ℝ)
    (pts : Fin K → Fin d → ℝ) {r : ℝ} (hr : 0 ≤ r) (hpts : ∀ k : Fin K, eucNorm (pts k) ≤ r)
    (μ : Fin K → ℝ) (hμ_nonneg : ∀ k : Fin K, 0 ≤ μ k) (hμ_sum : ∑ k : Fin K, μ k = 1)
    {η : ℝ} (hη : 0 < η) :
    let f : (Fin d → ℝ) → ℝ := fun x =>
      c₀ + ∑ j : Fin N, a j * Real.cos ((∑ i : Fin d, ω j i * x i) + θ j)
    ∃ net : Layer d 1,
      net.IsReLUMLP ∧ net.depth = 1 ∧ net.width = 2 * m ∧
      Real.sqrt (∑ k : Fin K, μ k * (f (pts k) - net.eval (pts k) 0) ^ 2) ≤
        r * fourierBarronNorm a ω / Real.sqrt m + η := by
  intro f
  obtain ⟨netW, netB, netC, bOut, _, _, hbd⟩ :=
    fourier_barron_l2_rate_ramp hm c₀ a ω θ pts hr hpts μ hμ_nonneg hμ_sum hη
  obtain ⟨net, hrelu, hd, hw, heval⟩ := ramp_layer_to_relu_mlp netW netB netC bOut
  refine ⟨net, hrelu, hd, hw, ?_⟩
  have hsum :
      (∑ k : Fin K, μ k * (f (pts k) - net.eval (pts k) 0) ^ 2) =
        ∑ k : Fin K, μ k * (f (pts k) -
          (Layer.dense netW netB ⨟ Layer.act ramp ⨟
            Layer.dense (fun _ => netC) (fun _ => bOut)).eval (pts k) 0) ^ 2 :=
    Finset.sum_congr rfl fun k _ => by rw [heval (pts k)]
  rw [hsum]
  exact hbd

private lemma complex_mul_exp_I_re (c : ℂ) (t : ℝ) :
    (c * Complex.exp (Complex.I * (t : ℂ))).re = ‖c‖ * Real.cos (t + Complex.arg c) := by
  conv_lhs => rw [← Complex.norm_mul_exp_arg_mul_I c]
  rw [mul_assoc, ← Complex.exp_add]
  have hexp : (Complex.arg c : ℂ) * Complex.I + Complex.I * (t : ℂ) =
      ((t + Complex.arg c : ℝ) : ℂ) * Complex.I := by
    push_cast
    ring
  rw [hexp, Complex.re_ofReal_mul, Complex.exp_ofReal_mul_I_re]

/-- **Complex Fourier Barron `L²` Rate (Barron 1993, Theorem 1)**: any real-valued complex
finite Fourier sum `f(x) = Re (∑_j cHat_j exp(i ⟨ω_j, x⟩))` with Barron first moment
`C_f = ∑_j ‖cHat_j‖ ‖ω_j‖₂` is approximated on the radius-`r` Euclidean ball within
`r C_f / √m + η` by both a native depth-`1`, width-`m` `Layer.sigmoid` network and a native
depth-`1`, width-`2 * m` `IsReLUMLP`. -/
theorem complex_fourier_barron_l2_rate {d N K m : ℕ} (hm : 1 ≤ m)
    (cHat : Fin N → ℂ) (ω : Fin N → Fin d → ℝ)
    (pts : Fin K → Fin d → ℝ) {r : ℝ} (hr : 0 ≤ r) (hpts : ∀ k : Fin K, eucNorm (pts k) ≤ r)
    (μ : Fin K → ℝ) (hμ_nonneg : ∀ k : Fin K, 0 ≤ μ k) (hμ_sum : ∑ k : Fin K, μ k = 1)
    {η : ℝ} (hη : 0 < η) :
    let f : (Fin d → ℝ) → ℝ := fun x =>
      (∑ j : Fin N, cHat j * Complex.exp (Complex.I * ((∑ i : Fin d, ω j i * x i) : ℂ))).re
    let C_f : ℝ := complexFourierBarronNorm cHat ω
    (∃ (netW : Fin m → Fin d → ℝ) (netB netC : Fin m → ℝ) (bOut : ℝ),
      let net : Layer d 1 :=
        Layer.dense netW netB ⨟ Layer.sigmoid ⨟
          Layer.dense (fun _ => netC) (fun _ => bOut)
      net.depth = 1 ∧ net.width = m ∧
      Real.sqrt (∑ k : Fin K, μ k * (f (pts k) - net.eval (pts k) 0) ^ 2) ≤
        r * C_f / Real.sqrt m + η) ∧
    (∃ net : Layer d 1,
      net.IsReLUMLP ∧ net.depth = 1 ∧ net.width = 2 * m ∧
      Real.sqrt (∑ k : Fin K, μ k * (f (pts k) - net.eval (pts k) 0) ^ 2) ≤
        r * C_f / Real.sqrt m + η) := by
  intro f C_f
  let a : Fin N → ℝ := fun j => ‖cHat j‖
  let θ : Fin N → ℝ := fun j => Complex.arg (cHat j)
  have hf_eq : ∀ x : Fin d → ℝ,
      f x = 0 + ∑ j : Fin N, a j * Real.cos ((∑ i : Fin d, ω j i * x i) + θ j) := by
    intro x
    dsimp [f, a, θ]
    rw [zero_add, Complex.re_sum]
    refine Finset.sum_congr rfl fun j _ => ?_
    have hcast :
        (∑ i : Fin d, (ω j i : ℂ) * (x i : ℂ)) = ((∑ i : Fin d, ω j i * x i : ℝ) : ℂ) := by
      push_cast
      rfl
    rw [hcast]
    exact complex_mul_exp_I_re (cHat j) (∑ i : Fin d, ω j i * x i)
  have hnorm_eq : fourierBarronNorm a ω = C_f := by
    unfold fourierBarronNorm
    dsimp [C_f, complexFourierBarronNorm, a]
    refine Finset.sum_congr rfl fun j _ => ?_
    rw [abs_of_nonneg (norm_nonneg (cHat j))]
  constructor
  · obtain ⟨netW, netB, netC, bOut, hd, hw, hbd⟩ :=
      fourier_barron_l2_rate_sigmoid hm 0 a ω θ pts hr hpts μ hμ_nonneg hμ_sum hη
    refine ⟨netW, netB, netC, bOut, hd, hw, ?_⟩
    rw [← hnorm_eq]
    simpa [hf_eq] using hbd
  · obtain ⟨net, hrelu, hd, hw, hbd⟩ :=
      fourier_barron_l2_rate_relu hm 0 a ω θ pts hr hpts μ hμ_nonneg hμ_sum hη
    refine ⟨net, hrelu, hd, hw, ?_⟩
    rw [← hnorm_eq]
    simpa [hf_eq] using hbd

end FourierBarronTheorems

end FNN
end RigorousNN
