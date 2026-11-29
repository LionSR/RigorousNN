/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
module

public import Mathlib.Analysis.Convex.Deriv
public import Mathlib.Analysis.Calculus.Deriv.Pow
public import Mathlib.Analysis.Calculus.Deriv.Add
public import Mathlib.Analysis.Calculus.Deriv.Mul
public import Mathlib.Tactic.Linarith

/-!
# Sharp linear interpolation for a Lipschitz derivative

The secant error is bounded by one eighth of the curvature constant times the
squared cell width. This supplies the analytic estimate for quantized splines.
-/

@[expose] public section

namespace RigorousNN.FNN.SmoothRecovery
open Set
open scoped NNReal

/-- Regularity on the closed unit interval. Differentiability and the
derivative Lipschitz bound are required only on its interior. -/
structure SmoothOnUnit (K : ℝ≥0) (f : ℝ → ℝ) : Prop where
  continuousOn : ContinuousOn f (Icc 0 1)
  differentiableOn : DifferentiableOn ℝ f (Ioo 0 1)
  derivative_lipschitz : LipschitzOnWith K (deriv f) (Ioo 0 1)

private theorem semiconvex {K : ℝ≥0} {f : ℝ → ℝ} (hf : SmoothOnUnit K f)
    {s : ℝ} (hs : s = 1 ∨ s = -1) :
    ConvexOn ℝ (Icc 0 1) (fun x => s * f x + (K : ℝ) * x ^ 2 / 2) := by
  let q (x : ℝ) := s * f x + (K : ℝ) * x ^ 2 / 2
  have dq (x) (hx : x ∈ Ioo (0 : ℝ) 1) :
      HasDerivAt q (s * deriv f x + K * x) x := by
    have hf' := (hf.differentiableOn x hx).differentiableAt (isOpen_Ioo.mem_nhds hx)
    have h := (hf'.hasDerivAt.const_mul s).add
      ((((hasDerivAt_id x).pow 2).const_mul (K : ℝ)).div_const 2)
    convert h using 1 <;> norm_num [q, Pi.pow_def, Pi.add_def, id_def]
    ring
  apply MonotoneOn.convexOn_of_deriv (convex_Icc _ _)
  · exact (continuousOn_const.mul hf.continuousOn).add
      ((continuousOn_const.mul (continuousOn_id.pow 2)).div_const 2)
  · rw [interior_Icc]
    exact fun x hx => (dq x hx).differentiableAt.differentiableWithinAt
  · rw [interior_Icc]
    intro x hx y hy hxy
    change deriv q x ≤ deriv q y
    rw [(dq x hx).deriv, (dq y hy).deriv]
    have h := hf.derivative_lipschitz.dist_le_mul x hx y hy
    rw [Real.dist_eq, Real.dist_eq, abs_of_nonpos (sub_nonpos.mpr hxy)] at h
    obtain hs | hs := hs <;> rw [hs] <;>
      nlinarith [neg_le_abs (deriv f x - deriv f y), le_abs_self (deriv f x - deriv f y)]

/-- The error of a secant at relative position `t` is controlled by the
variance of its two endpoints. The coefficient `1/2` is attained by quadratics. -/
theorem chord_error {K : ℝ≥0} {f : ℝ → ℝ} (hf : SmoothOnUnit K f)
    {a b t : ℝ} (ha : a ∈ Icc 0 1) (hb : b ∈ Icc 0 1) (ht : t ∈ Icc 0 1) :
    |(1-t) * f a + t * f b - f ((1-t)*a + t*b)| ≤ (K : ℝ) / 2 * t * (1-t) * (b-a)^2 := by
  have go (s : ℝ) (hs : s = 1 ∨ s = -1) :=
    (semiconvex hf hs).2 ha hb (sub_nonneg.mpr ht.2) ht.1 (show 1-t+t = 1 by ring)
  have h₁ := go 1 (Or.inl rfl)
  have h₂ := go (-1) (Or.inr rfl)
  simp only [smul_eq_mul, one_mul, neg_one_mul] at h₁ h₂
  rw [abs_le]
  constructor <;> nlinarith only [h₁, h₂]

/-- The mesh-uniform curvature bound. -/
theorem uniform_chord_error {K : ℝ≥0} {f : ℝ → ℝ} (hf : SmoothOnUnit K f)
    {a b t : ℝ} (ha : a ∈ Icc 0 1) (hb : b ∈ Icc 0 1) (ht : t ∈ Icc 0 1) :
    |(1-t) * f a + t * f b - f ((1-t)*a + t*b)| ≤ (K : ℝ) * (b-a)^2 / 8 := by
  apply (chord_error hf ha hb ht).trans
  have h : t * (1-t) ≤ 1 / 4 := by nlinarith [sq_nonneg (t - 1/2)]
  calc (K : ℝ) / 2 * t * (1-t) * (b-a)^2 = ((K : ℝ) / 2 * (b-a)^2) * (t*(1-t)) := by ring
       _ ≤ ((K : ℝ) / 2 * (b-a)^2) * (1/4) :=
         mul_le_mul_of_nonneg_left h (by positivity)
       _ = _ := by ring

/-- The three-point curvature test used to encode consecutive slope changes. -/
theorem second_difference_error {K : ℝ≥0} {f : ℝ → ℝ} (hf : SmoothOnUnit K f)
    {a h : ℝ} (ha : a ∈ Icc 0 1) (hb : a + 2 * h ∈ Icc 0 1) :
    |f (a+2*h) - 2*f (a+h) + f a| ≤ (K : ℝ) * h^2 := by
  have e := uniform_chord_error hf ha hb (t := 1/2) (by constructor <;> norm_num)
  rw [show (1 - 1 / 2) * a + 1 / 2 * (a + 2 * h) = a + h by ring] at e
  rw [abs_le] at e ⊢
  constructor <;> nlinarith only [e.1, e.2]

end RigorousNN.FNN.SmoothRecovery
