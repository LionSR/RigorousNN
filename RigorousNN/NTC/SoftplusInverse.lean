/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
import Mathlib.Analysis.Calculus.MeanValue
import Mathlib.Analysis.SpecialFunctions.Log.Deriv
import Mathlib.Data.Nat.Log
import RigorousNN.FNN.DeepProduct
import RigorousNN.NN.Layer

/-!
# Inverse Softplus Bisection Network (`softplusInvNet`)

Formalizes Appendix D.3.1 of Sharir, Shashua & Carleo (2022) (`arXiv:2103.10293`) natively over
`RigorousNN.NN.Layer`, reusing `RigorousNN.FNN.signedProductNet` from `DeepProduct`:

* `softplusInv` — exact inverse `x ↦ log (exp x - 1)` of `softplus` on `(0, ∞)`, with high-`x`
  asymptotic `0 ≤ x - softplusInv x ≤ ε` and local Lipschitz constant `1 + 1 / (exp xMin - 1)`.
* `heavisideApprox`, `heavisideLayer` — depth-`1`, `2`-neuron ReLU ramp step approximation.
* `softplusInvBisectNet`, `softplusInvCoreNet`, `softplusInvNet` — `T`-step bisection + high-`x`
  regime switch approximating `softplusInv` on `[xMin, xBound]` within `ε` in `O(log²(...))`
  depth and neurons.
-/

open scoped BigOperators

namespace RigorousNN
namespace NTC

open RigorousNN.NN RigorousNN.FNN
open scoped RigorousNN.NN.Layer

/-! ## 1. Exact Mathematical Identities for Log-Polar Conversion -/

/-- Inverse of `softplus` on `(0, ∞)`: `softplusInv x = log (exp x - 1)`. -/
noncomputable def softplusInv (x : ℝ) : ℝ :=
  Real.log (Real.exp x - 1)

/-- `softplus` is strictly increasing on `ℝ`. -/
lemma softplus_strictMono : StrictMono softplus := fun _ _ hab =>
  Real.log_lt_log (add_pos one_pos (Real.exp_pos _)) (by linarith [Real.exp_lt_exp.mpr hab])

/-- `softplus` is a left inverse of `softplusInv` on `(0, ∞)`. -/
lemma softplus_softplusInv {x : ℝ} (hx : 0 < x) : softplus (softplusInv x) = x := by
  have h1 : 1 < Real.exp x := Real.one_lt_exp_iff.mpr hx
  unfold softplus softplusInv
  rw [Real.exp_log (sub_pos.mpr h1)]
  ring_nf
  exact Real.log_exp x

/-- `softplusInv` is a left inverse of `softplus` on `ℝ`. -/
lemma softplusInv_softplus (y : ℝ) : softplusInv (softplus y) = y := by
  unfold softplusInv softplus
  rw [Real.exp_log (add_pos one_pos (Real.exp_pos y))]
  ring_nf
  exact Real.log_exp y

/-- `softplusInv` is strictly increasing on `(0, ∞)`. -/
lemma strictMonoOn_softplusInv : StrictMonoOn softplusInv (Set.Ioi 0) := by
  intro u hu v hv huv
  have hu1 : 0 < Real.exp u - 1 := sub_pos.mpr (Real.one_lt_exp_iff.mpr hu)
  exact Real.log_lt_log hu1 (sub_lt_sub_right (Real.exp_lt_exp.mpr huv) 1)

/-- For every `x > 0`, `softplusInv x < x`. -/
lemma softplusInv_lt_self {x : ℝ} (hx : 0 < x) : softplusInv x < x := by
  have h1 : 0 < Real.exp x - 1 := sub_pos.mpr (Real.one_lt_exp_iff.mpr hx)
  calc softplusInv x = Real.log (Real.exp x - 1) := rfl
    _ < Real.log (Real.exp x) := Real.log_lt_log h1 (by linarith)
    _ = x := Real.log_exp x

/-- High-`x` asymptotic for `softplusInv`: for `0 < ε ≤ 1` and `x ≥ log (2 / ε)`,
`0 ≤ x - softplusInv x ≤ ε`. -/
theorem abs_sub_softplusInv_le {ε x : ℝ} (hε : 0 < ε) (hε1 : ε ≤ 1)
    (hx : Real.log (2 / ε) ≤ x) :
    0 ≤ x - softplusInv x ∧ x - softplusInv x ≤ ε := by
  have h2ε_gt1 : 1 < 2 / ε := by
    rw [one_lt_div hε]
    linarith
  have hlog_pos : 0 < Real.log (2 / ε) := Real.log_pos h2ε_gt1
  have hx_pos : 0 < x := lt_of_lt_of_le hlog_pos hx
  refine ⟨sub_nonneg.mpr (softplusInv_lt_self hx_pos).le, ?_⟩
  have hexp_ge : 2 / ε ≤ Real.exp x := by
    calc 2 / ε = Real.exp (Real.log (2 / ε)) := (Real.exp_log (by positivity)).symm
      _ ≤ Real.exp x := Real.exp_le_exp.mpr hx
  set u : ℝ := Real.exp (-x)
  have hu_pos : 0 < u := Real.exp_pos (-x)
  have hu_le : u ≤ ε / 2 := by
    have hinv : (Real.exp x)⁻¹ ≤ (2 / ε)⁻¹ := inv_anti₀ (by positivity) hexp_ge
    simpa [u, Real.exp_neg, inv_div] using hinv
  have h1mu_ge : 1 / 2 ≤ 1 - u := by linarith
  have h1mu_pos : 0 < 1 - u := by linarith
  have hfac : Real.exp x - 1 = Real.exp x * (1 - u) := by
    have hmul : Real.exp x * u = 1 := by
      simp only [u, ← Real.exp_add, add_neg_cancel, Real.exp_zero]
    linarith
  have hdiff : x - softplusInv x = Real.log ((1 - u)⁻¹) := by
    unfold softplusInv
    rw [hfac, Real.log_mul (Real.exp_pos x).ne' h1mu_pos.ne', Real.log_exp, Real.log_inv]
    ring
  rw [hdiff]
  have hlog_le : Real.log ((1 - u)⁻¹) ≤ (1 - u)⁻¹ - 1 :=
    Real.log_le_sub_one_of_pos (inv_pos.mpr h1mu_pos)
  have hsub_eq : (1 - u)⁻¹ - 1 = u / (1 - u) := by
    field_simp [h1mu_pos.ne']
    ring
  calc Real.log ((1 - u)⁻¹) ≤ u / (1 - u) := hsub_eq ▸ hlog_le
    _ ≤ u / (1 / 2) := div_le_div_of_nonneg_left hu_pos.le (by norm_num) h1mu_ge
    _ = 2 * u := by ring
    _ ≤ ε := by linarith

/-- Lipschitz bound for `softplusInv` on `[xMin, ∞)` for `xMin > 0`. -/
theorem abs_softplusInv_sub_le {xMin u v : ℝ} (hxMin : 0 < xMin)
    (hu : xMin ≤ u) (hv : xMin ≤ v) :
    |softplusInv u - softplusInv v| ≤ (1 + 1 / (Real.exp xMin - 1)) * |u - v| := by
  have hexMin : 0 < Real.exp xMin - 1 := sub_pos.mpr (Real.one_lt_exp_iff.mpr hxMin)
  have hderiv : ∀ t ∈ Set.Icc (min u v) (max u v),
      HasDerivWithinAt softplusInv (Real.exp t / (Real.exp t - 1))
        (Set.Icc (min u v) (max u v)) t := by
    intro t ht
    have htx : xMin ≤ t := (le_min hu hv).trans ht.1
    have het : 0 < Real.exp t - 1 :=
      lt_of_lt_of_le hexMin (sub_le_sub_right (Real.exp_le_exp.mpr htx) 1)
    exact (((Real.hasDerivAt_exp t).sub_const 1).log het.ne').hasDerivWithinAt
  have hbound : ∀ t ∈ Set.Icc (min u v) (max u v),
      ‖Real.exp t / (Real.exp t - 1)‖ ≤ 1 + 1 / (Real.exp xMin - 1) := by
    intro t ht
    have htx : xMin ≤ t := (le_min hu hv).trans ht.1
    have het_ge : Real.exp xMin - 1 ≤ Real.exp t - 1 :=
      sub_le_sub_right (Real.exp_le_exp.mpr htx) 1
    have het : 0 < Real.exp t - 1 := lt_of_lt_of_le hexMin het_ge
    have heq : Real.exp t / (Real.exp t - 1) = 1 + 1 / (Real.exp t - 1) := by
      field_simp [het.ne']
      ring
    rw [Real.norm_eq_abs, abs_of_pos (div_pos (Real.exp_pos t) het), heq]
    have hinv : 1 / (Real.exp t - 1) ≤ 1 / (Real.exp xMin - 1) :=
      one_div_le_one_div_of_le hexMin het_ge
    linarith
  have hmvt := (convex_Icc (min u v) (max u v)).norm_image_sub_le_of_norm_hasDerivWithin_le
    hderiv hbound ⟨min_le_right u v, le_max_right u v⟩ ⟨min_le_left u v, le_max_left u v⟩
  simpa only [Real.norm_eq_abs] using hmvt

/-- Exact log-magnitude identity for the difference of two distinct positive reals. -/
theorem log_abs_sub_eq_softplusInv {zp zm : ℝ} (hzp : 0 < zp) (hzm : 0 < zm) (hne : zp ≠ zm) :
    Real.log |zp - zm| =
      min (Real.log zp) (Real.log zm) +
        softplusInv (max (Real.log zp) (Real.log zm) - min (Real.log zp) (Real.log zm)) := by
  have haux : ∀ a b : ℝ, 0 < b → b < a →
      Real.log (a - b) = Real.log b + softplusInv (Real.log a - Real.log b) := by
    intro a b hb hba
    have ha : 0 < a := lt_trans hb hba
    have hratio : Real.exp (Real.log a - Real.log b) - 1 = (a - b) / b := by
      rw [Real.exp_sub, Real.exp_log ha, Real.exp_log hb]
      field_simp [hb.ne']
    unfold softplusInv
    rw [hratio, Real.log_div (sub_pos.mpr hba).ne' hb.ne']
    ring
  rcases lt_or_gt_of_ne hne with hlt | hgt
  · have hlog : Real.log zp < Real.log zm := Real.log_lt_log hzp hlt
    rw [abs_of_neg (sub_neg.mpr hlt), neg_sub, min_eq_left hlog.le, max_eq_right hlog.le]
    exact haux zm zp hzp hlt
  · have hlog : Real.log zm < Real.log zp := Real.log_lt_log hzm hgt
    rw [abs_of_pos (sub_pos.mpr hgt), min_eq_right hlog.le, max_eq_left hlog.le]
    exact haux zp zm hzm hgt

/-- Exact log-magnitude identity in log-space inputs `(op, om)`. -/
theorem log_abs_exp_sub_exp_eq_softplusInv {op om : ℝ} (hne : op ≠ om) :
    Real.log |Real.exp op - Real.exp om| = min op om + softplusInv (max op om - min op om) := by
  have h := log_abs_sub_eq_softplusInv (Real.exp_pos op) (Real.exp_pos om)
    (Real.exp_injective.ne hne)
  simpa only [Real.log_exp] using h


/-! ## 2. ReLU Gadgets: Approximate Heaviside, Signed Product, and Exact Bit-Gating -/

/-- Approximate Heaviside step function with transition half-width `δ > 0`:
equals `0` on `(-∞, -δ]`, `1` on `[δ, ∞)`, and interpolates linearly on `[-δ, δ]`. -/
noncomputable def heavisideApprox (δ t : ℝ) : ℝ :=
  ramp (t / (2 * δ) + 1 / 2)

lemma heavisideApprox_nonneg (δ t : ℝ) : 0 ≤ heavisideApprox δ t := by
  unfold heavisideApprox ramp
  rcases le_total (t / (2 * δ) + 1 / 2) 1 with h | h
  · rw [relu_of_nonpos (sub_nonpos.mpr h), sub_zero]
    exact le_max_right _ 0
  · rw [relu_of_nonneg (by linarith), relu_of_nonneg (sub_nonneg.mpr h)]
    linarith

lemma heavisideApprox_le_one (δ t : ℝ) : heavisideApprox δ t ≤ 1 := by
  unfold heavisideApprox ramp
  rcases le_total (t / (2 * δ) + 1 / 2) 0 with h0 | h0
  · rw [relu_of_nonpos h0, relu_of_nonpos (by linarith)]
    norm_num
  · rcases le_total (t / (2 * δ) + 1 / 2) 1 with h1 | h1
    · rw [relu_of_nonneg h0, relu_of_nonpos (sub_nonpos.mpr h1)]
      linarith
    · rw [relu_of_nonneg h0, relu_of_nonneg (sub_nonneg.mpr h1)]
      linarith

lemma heavisideApprox_eq_one {δ t : ℝ} (hδ : 0 < δ) (ht : δ ≤ t) :
    heavisideApprox δ t = 1 := by
  unfold heavisideApprox
  refine ramp_eq_one_of_one_le ?_
  have h1 : 1 / 2 ≤ t / (2 * δ) := by
    rw [le_div_iff₀ (by positivity)]
    linarith
  linarith

lemma heavisideApprox_eq_zero {δ t : ℝ} (hδ : 0 < δ) (ht : t ≤ -δ) :
    heavisideApprox δ t = 0 := by
  unfold heavisideApprox
  refine ramp_eq_zero_of_le_zero ?_
  have h1 : t / (2 * δ) ≤ -(1 / 2) := by
    rw [div_le_iff₀ (by positivity)]
    linarith
  linarith

/-- Native depth-`1`, width-`2` ReLU MLP realizing `heavisideApprox δ`. -/
noncomputable def heavisideLayer (δ : ℝ) : Layer 1 1 :=
  Layer.dense (fun _ _ => 1 / (2 * δ)) ![1 / 2, -(1 / 2)] ⨟
    Layer.relu ⨟
    Layer.dense (fun _ => ![1, -1]) 0

lemma heavisideLayer_eval (δ t : ℝ) :
    (heavisideLayer δ).eval (fun _ => t) 0 = heavisideApprox δ t := by
  simp only [heavisideLayer, Layer.relu, Layer.eval_seq, Layer.eval_dense, Layer.eval_act,
    Fin.sum_univ_two, Fin.sum_univ_one, Matrix.cons_val_zero, Matrix.cons_val_one,
    Pi.zero_apply, add_zero, one_mul, neg_mul]
  unfold heavisideApprox ramp
  rw [show 1 / (2 * δ) * t + 1 / 2 = t / (2 * δ) + 1 / 2 by ring,
    show 1 / (2 * δ) * t + -(1 / 2) = t / (2 * δ) + 1 / 2 - 1 by ring]
  ring

lemma heavisideLayer_isReLUMLP (δ : ℝ) : (heavisideLayer δ).IsReLUMLP :=
  ⟨⟨trivial, rfl⟩, trivial⟩

lemma heavisideLayer_isReLU (δ : ℝ) : (heavisideLayer δ).IsReLU :=
  (heavisideLayer_isReLUMLP δ).isReLU

lemma heavisideLayer_depth (δ : ℝ) : (heavisideLayer δ).depth = 1 := rfl

lemma heavisideLayer_numNeurons (δ : ℝ) : (heavisideLayer δ).numNeurons = 2 := rfl


/-! ## 3. Bisection Network for `softplus⁻¹` -/

/-- Stage computing `(heavisideApprox δ (softplus ((lo + hi) / 2) - x), x, lo, hi)`
from the bisection state `(x, lo, hi)`. -/
noncomputable def bisectHeavisideLayer (δ : ℝ) : Layer 3 4 :=
  Layer.concat
      (Layer.dense (fun (_ : Fin 1) => ![0, 1 / 2, 1 / 2]) 0 ⨟ Layer.softplus)
      Layer.identity ⨟
    Layer.concat
      (Layer.dense (fun (_ : Fin 1) => ![1, -1, 0, 0]) 0 ⨟ heavisideLayer δ)
      (Layer.dense ![![0, 1, 0, 0], ![0, 0, 1, 0], ![0, 0, 0, 1]] 0)

/-- Linear routing layer preparing inputs `(1 - c, d)`, `(c, d)`, and `(x, lo, hi)` for the
two parallel product networks in a bisection step, where `d = (hi - lo) / 2`. -/
noncomputable def bisectPrepLayer : Layer 4 (2 + (2 + 3)) :=
  Layer.dense
    (Fin.append
      ![![-1, 0, 0, 0], ![0, 0, -(1 / 2), 1 / 2]]
      (Fin.append
        ![![1, 0, 0, 0], ![0, 0, -(1 / 2), 1 / 2]]
        ![![0, 1, 0, 0], ![0, 0, 1, 0], ![0, 0, 0, 1]]))
    (Fin.append ![1, 0] (Fin.append ![0, 0] ![0, 0, 0]))

/-- Linear recombination layer mapping `(p₁, p₂, x, lo, hi) ↦ (x, lo + p₁, hi - p₂)`. -/
noncomputable def bisectCombineLayer : Layer (1 + (1 + 3)) 3 :=
  Layer.dense
    (fun r =>
      Fin.append
        (fun _ : Fin 1 => if r = 1 then 1 else 0)
        (Fin.append
          (fun _ : Fin 1 => if r = 2 then -1 else 0)
          (fun i : Fin 3 => if r = i then 1 else 0)))
    0

/-- One bisection step `(x, lo, hi) ↦ (x, lo', hi')` for inverting `softplus` using `1`
`Layer.softplus`, `1` `heavisideLayer δ`, and `2` parallel `signedProductNet k B` modules. -/
noncomputable def bisectStepLayer (δ : ℝ) (k : ℕ) (B : ℝ) : Layer 3 3 :=
  bisectHeavisideLayer δ ⨟
    bisectPrepLayer ⨟
    Layer.par (signedProductNet k B) (Layer.par (signedProductNet k B) Layer.identity) ⨟
    bisectCombineLayer

lemma bisectHeavisideLayer_depth (δ : ℝ) : (bisectHeavisideLayer δ).depth = 2 := rfl

lemma bisectHeavisideLayer_numNeurons (δ : ℝ) : (bisectHeavisideLayer δ).numNeurons = 3 := rfl

lemma bisectStepLayer_depth (δ : ℝ) (k : ℕ) (B : ℝ) :
    (bisectStepLayer δ k B).depth = k + 3 := by
  change (bisectHeavisideLayer δ).depth + 0 +
    max (signedProductNet k B).depth (max (signedProductNet k B).depth 0) + 0 = k + 3
  rw [bisectHeavisideLayer_depth, signedProductNet_depth]
  omega

lemma bisectStepLayer_numNeurons (δ : ℝ) (k : ℕ) (B : ℝ) :
    (bisectStepLayer δ k B).numNeurons = 18 * k + 21 := by
  change (bisectHeavisideLayer δ).numNeurons + 0 +
    ((signedProductNet k B).numNeurons + ((signedProductNet k B).numNeurons + 0)) + 0 = 18 * k + 21
  rw [bisectHeavisideLayer_numNeurons, signedProductNet_numNeurons]
  omega

private lemma bisectHeavisideLayer_eval (δ : ℝ) (s : Fin 3 → ℝ) :
    (bisectHeavisideLayer δ).eval s =
      ![heavisideApprox δ (softplus ((s 1 + s 2) / 2) - s 0), s 0, s 1, s 2] := by
  have h1 :
      (Layer.concat
        (Layer.dense (fun (_ : Fin 1) => ![0, 1 / 2, 1 / 2]) 0 ⨟ Layer.softplus)
        Layer.identity).eval s =
      Fin.append (fun _ : Fin 1 => softplus ((s 1 + s 2) / 2)) s := by
    simp only [Layer.eval_concat, Layer.eval_identity]
    congr 1
    funext i
    fin_cases i
    simp only [Layer.softplus, Layer.eval_seq, Layer.eval_act, Layer.eval_dense,
      Fin.sum_univ_three, Pi.zero_apply, add_zero]
    congr 1
    change 0 * s 0 + (1 / 2) * s 1 + (1 / 2) * s 2 = (s 1 + s 2) / 2
    ring
  have h2 :
      (Layer.dense (fun (_ : Fin 1) => ![1, -1, 0, 0]) 0).eval
        (Fin.append (fun _ : Fin 1 => softplus ((s 1 + s 2) / 2)) s) =
      fun _ => softplus ((s 1 + s 2) / 2) - s 0 := by
    funext i
    simp only [Layer.eval_dense, Pi.zero_apply, add_zero]
    rw [Fin.sum_univ_add (a := 1) (b := 3)]
    simp only [Fin.append_left, Fin.append_right, Fin.sum_univ_one, Fin.sum_univ_three]
    change 1 * softplus ((s 1 + s 2) / 2) + (-1 * s 0 + 0 * s 1 + 0 * s 2) = _
    ring
  have h3 :
      (Layer.dense ![![0, 1, 0, 0], ![0, 0, 1, 0], ![0, 0, 0, 1]] 0).eval
        (Fin.append (fun _ : Fin 1 => softplus ((s 1 + s 2) / 2)) s) = s := by
    funext i
    simp only [Layer.eval_dense, Pi.zero_apply, add_zero]
    rw [Fin.sum_univ_add (a := 1) (b := 3)]
    simp only [Fin.append_left, Fin.append_right, Fin.sum_univ_one, Fin.sum_univ_three]
    match i with
    | ⟨0, _⟩ => change 0 * _ + (1 * s 0 + 0 * s 1 + 0 * s 2) = s 0; ring
    | ⟨1, _⟩ => change 0 * _ + (0 * s 0 + 1 * s 1 + 0 * s 2) = s 1; ring
    | ⟨2, _⟩ => change 0 * _ + (0 * s 0 + 0 * s 1 + 1 * s 2) = s 2; ring
  have hconc :
      (bisectHeavisideLayer δ).eval s =
        Fin.append (fun _ : Fin 1 => heavisideApprox δ (softplus ((s 1 + s 2) / 2) - s 0)) s := by
    change (Layer.concat
        (Layer.dense (fun (_ : Fin 1) => ![1, -1, 0, 0]) 0 ⨟ heavisideLayer δ)
        (Layer.dense ![![0, 1, 0, 0], ![0, 0, 1, 0], ![0, 0, 0, 1]] 0)).eval
        ((Layer.concat
          (Layer.dense (fun (_ : Fin 1) => ![0, 1 / 2, 1 / 2]) 0 ⨟ Layer.softplus)
          Layer.identity).eval s) = _
    rw [h1, Layer.eval_concat, h3]
    congr 1
    funext i
    fin_cases i
    change (heavisideLayer δ).eval
      ((Layer.dense (fun (_ : Fin 1) => ![1, -1, 0, 0]) 0).eval
        (Fin.append (fun _ : Fin 1 => softplus ((s 1 + s 2) / 2)) s)) 0 = _
    rw [h2, heavisideLayer_eval]
  rw [hconc]
  funext i
  match i with
  | ⟨0, _⟩ => rfl
  | ⟨1, _⟩ => rfl
  | ⟨2, _⟩ => rfl
  | ⟨3, _⟩ => rfl

private lemma bisectPrepLayer_eval (c : ℝ) (s : Fin 3 → ℝ) :
    bisectPrepLayer.eval ![c, s 0, s 1, s 2] =
      Fin.append ![1 - c, (s 2 - s 1) / 2] (Fin.append ![c, (s 2 - s 1) / 2] s) := by
  funext r
  induction r using Fin.addCases with
  | left i =>
    simp only [bisectPrepLayer, Layer.eval_dense, Fin.append_left, Fin.sum_univ_four]
    match i with
    | ⟨0, _⟩ => change -1 * c + 0 * s 0 + 0 * s 1 + 0 * s 2 + 1 = 1 - c; ring
    | ⟨1, _⟩ => change 0 * c + 0 * s 0 + -(1 / 2) * s 1 + (1 / 2) * s 2 + 0 = (s 2 - s 1) / 2; ring
  | right q =>
    induction q using Fin.addCases with
    | left i =>
      simp only [bisectPrepLayer, Layer.eval_dense, Fin.append_left, Fin.append_right,
        Fin.sum_univ_four]
      match i with
      | ⟨0, _⟩ => change 1 * c + 0 * s 0 + 0 * s 1 + 0 * s 2 + 0 = c; ring
      | ⟨1, _⟩ =>
        change 0 * c + 0 * s 0 + -(1 / 2) * s 1 + (1 / 2) * s 2 + 0 = (s 2 - s 1) / 2
        ring
    | right i =>
      simp only [bisectPrepLayer, Layer.eval_dense, Fin.append_right, Fin.sum_univ_four]
      match i with
      | ⟨0, _⟩ => change 0 * c + 1 * s 0 + 0 * s 1 + 0 * s 2 + 0 = s 0; ring
      | ⟨1, _⟩ => change 0 * c + 0 * s 0 + 1 * s 1 + 0 * s 2 + 0 = s 1; ring
      | ⟨2, _⟩ => change 0 * c + 0 * s 0 + 0 * s 1 + 1 * s 2 + 0 = s 2; ring

private lemma bisectCombineLayer_eval (p1 p2 : Fin 1 → ℝ) (s : Fin 3 → ℝ) :
    bisectCombineLayer.eval (Fin.append p1 (Fin.append p2 s)) 0 = s 0 ∧
    bisectCombineLayer.eval (Fin.append p1 (Fin.append p2 s)) 1 = s 1 + p1 0 ∧
    bisectCombineLayer.eval (Fin.append p1 (Fin.append p2 s)) 2 = s 2 - p2 0 := by
  have hgen : ∀ r : Fin 3,
      bisectCombineLayer.eval (Fin.append p1 (Fin.append p2 s)) r =
        (if r = 1 then (1 : ℝ) else 0) * p1 0 +
          (if r = 2 then (-1 : ℝ) else 0) * p2 0 + s r := by
    intro r
    unfold bisectCombineLayer
    rw [Layer.eval_dense, Pi.zero_apply, add_zero, Fin.sum_univ_add (a := 1) (b := 1 + 3),
      Fin.sum_univ_add (a := 1) (b := 3)]
    simp only [Fin.append_left, Fin.append_right, Fin.sum_univ_one]
    have hs : ∑ i : Fin 3, (if r = i then (1 : ℝ) else 0) * s i = s r := by
      rw [Finset.sum_eq_single r]
      · simp
      · intro j _ hjr
        simp [Ne.symm hjr]
      · intro h
        exact absurd (Finset.mem_univ r) h
    rw [hs]
    ring
  refine ⟨?_, ?_, ?_⟩
  · rw [hgen 0]
    norm_num
  · rw [hgen 1]
    norm_num
    ring
  · rw [hgen 2]
    norm_num
    ring

lemma bisectStepLayer_eval (δ : ℝ) (k : ℕ) (B : ℝ) (s : Fin 3 → ℝ) :
    (bisectStepLayer δ k B).eval s 0 = s 0 ∧
    (bisectStepLayer δ k B).eval s 1 =
      s 1 + (signedProductNet k B).eval
        ![1 - heavisideApprox δ (softplus ((s 1 + s 2) / 2) - s 0), (s 2 - s 1) / 2] 0 ∧
    (bisectStepLayer δ k B).eval s 2 =
      s 2 - (signedProductNet k B).eval
        ![heavisideApprox δ (softplus ((s 1 + s 2) / 2) - s 0), (s 2 - s 1) / 2] 0 := by
  set c := heavisideApprox δ (softplus ((s 1 + s 2) / 2) - s 0)
  set d := (s 2 - s 1) / 2
  have hstep :
      (bisectStepLayer δ k B).eval s =
        bisectCombineLayer.eval
          (Fin.append ((signedProductNet k B).eval ![1 - c, d])
            (Fin.append ((signedProductNet k B).eval ![c, d]) s)) := by
    simp only [bisectStepLayer, Layer.eval_seq, bisectHeavisideLayer_eval, bisectPrepLayer_eval,
      Layer.eval_par_append, Layer.eval_identity, c, d]
  rw [hstep]
  exact bisectCombineLayer_eval _ _ _

/-- `T` sequential iterations of `bisectStepLayer δ k B`. -/
noncomputable def bisectIterLayer (δ : ℝ) (k : ℕ) (B : ℝ) : ℕ → Layer 3 3
  | 0 => Layer.identity
  | t + 1 => bisectIterLayer δ k B t ⨟ bisectStepLayer δ k B

lemma bisectIterLayer_depth (δ : ℝ) (k : ℕ) (B : ℝ) (T : ℕ) :
    (bisectIterLayer δ k B T).depth = T * (k + 3) := by
  induction T with
  | zero => simp [bisectIterLayer, Layer.depth]
  | succ t ih =>
    change (bisectIterLayer δ k B t).depth + (bisectStepLayer δ k B).depth = (t + 1) * (k + 3)
    rw [ih, bisectStepLayer_depth]
    ring

lemma bisectIterLayer_numNeurons (δ : ℝ) (k : ℕ) (B : ℝ) (T : ℕ) :
    (bisectIterLayer δ k B T).numNeurons = T * (18 * k + 21) := by
  induction T with
  | zero => simp [bisectIterLayer, Layer.numNeurons]
  | succ t ih =>
    change (bisectIterLayer δ k B t).numNeurons + (bisectStepLayer δ k B).numNeurons =
      (t + 1) * (18 * k + 21)
    rw [ih, bisectStepLayer_numNeurons]
    ring

/-- Bisection network approximating `softplusInv x` on `[yMin, yMax]` via `T` steps of
approximate bisection. -/
noncomputable def softplusInvBisectNet (yMin yMax δ : ℝ) (k T : ℕ) (B : ℝ) : Layer 1 1 :=
  Layer.dense ![![1], ![0], ![0]] ![0, yMin, yMax] ⨟
    bisectIterLayer δ k B T ⨟
    Layer.dense (fun (_ : Fin 1) => ![0, 1 / 2, 1 / 2]) 0

lemma softplusInvBisectNet_depth (yMin yMax δ : ℝ) (k T : ℕ) (B : ℝ) :
    (softplusInvBisectNet yMin yMax δ k T B).depth = T * (k + 3) := by
  change (0 + (bisectIterLayer δ k B T).depth) + 0 = T * (k + 3)
  rw [bisectIterLayer_depth]
  omega

lemma softplusInvBisectNet_numNeurons (yMin yMax δ : ℝ) (k T : ℕ) (B : ℝ) :
    (softplusInvBisectNet yMin yMax δ k T B).numNeurons = T * (18 * k + 21) := by
  change (0 + (bisectIterLayer δ k B T).numNeurons) + 0 = T * (18 * k + 21)
  rw [bisectIterLayer_numNeurons]
  omega

private lemma bisectInit_eval (yMin yMax x : ℝ) :
    (Layer.dense ![![1], ![0], ![0]] ![0, yMin, yMax]).eval (fun _ => x) = ![x, yMin, yMax] := by
  funext i
  match i with
  | ⟨0, _⟩ => simp [Layer.eval_dense]
  | ⟨1, _⟩ => simp [Layer.eval_dense]
  | ⟨2, _⟩ => simp [Layer.eval_dense]

/-- Global stability invariant of `bisectIterLayer` valid for every `x : ℝ`: the bracket width
contracts geometrically up to `4 η` and both endpoints drift by at most `3 t η`. -/
private lemma bisectIterLayer_bounds {yMin yMax δ B : ℝ} {k : ℕ}
    (hy : yMin ≤ yMax) (hB1 : 1 ≤ B)
    (hBW : (yMax - yMin) / 2 + 2 * ((B ^ 2 / 2) * (1 / 4 : ℝ) ^ k) ≤ B)
    (x : ℝ) (t : ℕ) :
    let s := (bisectIterLayer δ k B t).eval ![x, yMin, yMax]
    let η := (B ^ 2 / 2) * (1 / 4 : ℝ) ^ k
    s 0 = x ∧
    -(4 * η) ≤ s 2 - s 1 ∧
    s 2 - s 1 ≤ (yMax - yMin) / (2 : ℝ) ^ t + 4 * η ∧
    yMin - 3 * (t : ℝ) * η ≤ s 1 ∧
    s 2 ≤ yMax + 3 * (t : ℝ) * η := by
  set η : ℝ := (B ^ 2 / 2) * (1 / 4 : ℝ) ^ k
  have hB_pos : 0 < B := lt_of_lt_of_le zero_lt_one hB1
  have hη_nn : 0 ≤ η := by positivity
  induction t with
  | zero =>
    refine ⟨rfl, ?_, ?_, ?_, ?_⟩
    · change -(4 * η) ≤ yMax - yMin; linarith
    · change yMax - yMin ≤ (yMax - yMin) / (2 : ℝ) ^ 0 + 4 * η; norm_num; linarith
    · change yMin - 3 * ((0 : ℕ) : ℝ) * η ≤ yMin; simp
    · change yMax ≤ yMax + 3 * ((0 : ℕ) : ℝ) * η; simp
  | succ t ih =>
    obtain ⟨hs0, hlo_d, hhi_d, hlo_b, hhi_b⟩ := ih
    set s : Fin 3 → ℝ := (bisectIterLayer δ k B t).eval ![x, yMin, yMax]
    set c : ℝ := heavisideApprox δ (softplus ((s 1 + s 2) / 2) - s 0)
    set d : ℝ := (s 2 - s 1) / 2
    have hstep := bisectStepLayer_eval δ k B s
    change (bisectStepLayer δ k B).eval s 0 = x ∧
      -(4 * η) ≤ (bisectStepLayer δ k B).eval s 2 - (bisectStepLayer δ k B).eval s 1 ∧
      (bisectStepLayer δ k B).eval s 2 - (bisectStepLayer δ k B).eval s 1 ≤
        (yMax - yMin) / (2 : ℝ) ^ (t + 1) + 4 * η ∧
      yMin - 3 * ((t + 1 : ℕ) : ℝ) * η ≤ (bisectStepLayer δ k B).eval s 1 ∧
      (bisectStepLayer δ k B).eval s 2 ≤ yMax + 3 * ((t + 1 : ℕ) : ℝ) * η
    rw [hstep.1, hstep.2.1, hstep.2.2]
    have hc0 : 0 ≤ c := heavisideApprox_nonneg _ _
    have hc1 : c ≤ 1 := heavisideApprox_le_one _ _
    have hpow_ge : (1 : ℝ) ≤ (2 : ℝ) ^ t := one_le_pow₀ (by norm_num)
    have hdiv_le : (yMax - yMin) / (2 : ℝ) ^ t ≤ yMax - yMin :=
      div_le_self (sub_nonneg.mpr hy) hpow_ge
    have hd_abs : |d| ≤ B := by
      rw [abs_le]
      constructor <;> dsimp [d] <;> linarith
    have hc_abs : |c| ≤ B := by rw [abs_of_nonneg hc0]; linarith
    have h1mc_abs : |1 - c| ≤ B := by rw [abs_of_nonneg (by linarith)]; linarith
    have hp1 : |(signedProductNet k B).eval ![1 - c, d] 0 - (1 - c) * d| ≤ η := by
      simpa only [Matrix.cons_val_zero, Matrix.cons_val_one] using
        signedProductNet_error k hB_pos (x := ![1 - c, d]) h1mc_abs hd_abs
    have hp2 : |(signedProductNet k B).eval ![c, d] 0 - c * d| ≤ η := by
      simpa only [Matrix.cons_val_zero, Matrix.cons_val_one] using
        signedProductNet_error k hB_pos (x := ![c, d]) hc_abs hd_abs
    have hp1' := abs_le.mp hp1
    have hp2' := abs_le.mp hp2
    have hd_lo : -(2 * η) ≤ d := by dsimp [d]; linarith
    have h1mc_mul : -(2 * η) ≤ (1 - c) * d := by nlinarith only [hc0, hc1, hd_lo, hη_nn]
    have hc_mul : -(2 * η) ≤ c * d := by nlinarith only [hc0, hc1, hd_lo, hη_nn]
    have hdiv_step : ((yMax - yMin) / (2 : ℝ) ^ t) / 2 = (yMax - yMin) / (2 : ℝ) ^ (t + 1) := by
      rw [pow_succ]
      ring
    change s 0 = x ∧
      -(4 * η) ≤ s 2 - (signedProductNet k B).eval ![c, d] 0 -
        (s 1 + (signedProductNet k B).eval ![1 - c, d] 0) ∧
      s 2 - (signedProductNet k B).eval ![c, d] 0 -
        (s 1 + (signedProductNet k B).eval ![1 - c, d] 0) ≤
        (yMax - yMin) / (2 : ℝ) ^ (t + 1) + 4 * η ∧
      yMin - 3 * ((t + 1 : ℕ) : ℝ) * η ≤ s 1 + (signedProductNet k B).eval ![1 - c, d] 0 ∧
      s 2 - (signedProductNet k B).eval ![c, d] 0 ≤ yMax + 3 * ((t + 1 : ℕ) : ℝ) * η
    have hsum_d : (1 - c) * d + c * d = (s 2 - s 1) / 2 := by dsimp [d]; ring
    refine ⟨hs0, ?_, ?_, ?_, ?_⟩
    · linarith only [hp1'.2, hp2'.2, hlo_d, hsum_d]
    · linarith only [hp1'.1, hp2'.1, hhi_d, hsum_d, hdiv_step]
    · push_cast; linarith only [hp1'.1, hlo_b, h1mc_mul]
    · push_cast; linarith only [hp2'.1, hhi_b, hc_mul]

/-- Bracketing invariant of `bisectIterLayer`: when `softplusInv x ∈ [yMin, yMax]`,
`softplusInv x` remains inside `[lo_t - (L δ + t η), hi_t + (L δ + t η)]` at every step `t`. -/
private lemma bisectIterLayer_bracket {xMin yMin yMax δ B x : ℝ} {k : ℕ}
    (hxMin : 0 < xMin) (hx : xMin ≤ x) (hδ : 0 < δ) (hδ_half : δ ≤ xMin / 2)
    (hyMin : yMin ≤ softplusInv x) (hyMax : softplusInv x ≤ yMax)
    (hB1 : 1 ≤ B) (hBW : (yMax - yMin) / 2 + 2 * ((B ^ 2 / 2) * (1 / 4 : ℝ) ^ k) ≤ B)
    (t : ℕ) :
    let s := (bisectIterLayer δ k B t).eval ![x, yMin, yMax]
    let L := 1 + 1 / (Real.exp (xMin / 2) - 1)
    let η := (B ^ 2 / 2) * (1 / 4 : ℝ) ^ k
    s 1 - (L * δ + (t : ℝ) * η) ≤ softplusInv x ∧
    softplusInv x ≤ s 2 + (L * δ + (t : ℝ) * η) := by
  set L : ℝ := 1 + 1 / (Real.exp (xMin / 2) - 1)
  set η : ℝ := (B ^ 2 / 2) * (1 / 4 : ℝ) ^ k
  set yStar : ℝ := softplusInv x
  have hB_pos : 0 < B := lt_of_lt_of_le zero_lt_one hB1
  have hy : yMin ≤ yMax := le_trans hyMin hyMax
  have hx_pos : 0 < x := lt_of_lt_of_le hxMin hx
  have hhalf_pos : 0 < xMin / 2 := half_pos hxMin
  have hexp_pos : 0 < Real.exp (xMin / 2) - 1 :=
    sub_pos.mpr (Real.one_lt_exp_iff.mpr hhalf_pos)
  have hL_pos : 0 < L := by positivity
  have hη_nn : 0 ≤ η := by positivity
  induction t with
  | zero =>
    constructor
    · change yMin - (L * δ + ((0 : ℕ) : ℝ) * η) ≤ yStar
      simp only [Nat.cast_zero, zero_mul, add_zero]
      nlinarith
    · change yStar ≤ yMax + (L * δ + ((0 : ℕ) : ℝ) * η)
      simp only [Nat.cast_zero, zero_mul, add_zero]
      nlinarith
  | succ t ih =>
    obtain ⟨hlo_y, hhi_y⟩ := ih
    have hb := bisectIterLayer_bounds (δ := δ) hy hB1 hBW x t
    set s : Fin 3 → ℝ := (bisectIterLayer δ k B t).eval ![x, yMin, yMax]
    have hb0 : s 0 = x := hb.1
    have hb_lo : -(4 * η) ≤ s 2 - s 1 := hb.2.1
    have hb_hi : s 2 - s 1 ≤ (yMax - yMin) / (2 : ℝ) ^ t + 4 * η := hb.2.2.1
    set m : ℝ := (s 1 + s 2) / 2
    set c : ℝ := heavisideApprox δ (softplus m - s 0)
    set d : ℝ := (s 2 - s 1) / 2
    set r : ℝ := L * δ + (t : ℝ) * η
    have hr_nn : 0 ≤ r := by positivity
    have hstep := bisectStepLayer_eval δ k B s
    change (bisectStepLayer δ k B).eval s 1 - (L * δ + ((t + 1 : ℕ) : ℝ) * η) ≤ yStar ∧
      yStar ≤ (bisectStepLayer δ k B).eval s 2 + (L * δ + ((t + 1 : ℕ) : ℝ) * η)
    rw [hstep.2.1, hstep.2.2]
    change s 1 + (signedProductNet k B).eval ![1 - c, d] 0 -
        (L * δ + ((t + 1 : ℕ) : ℝ) * η) ≤ yStar ∧
      yStar ≤ s 2 - (signedProductNet k B).eval ![c, d] 0 + (L * δ + ((t + 1 : ℕ) : ℝ) * η)
    have hc0 : 0 ≤ c := heavisideApprox_nonneg _ _
    have hc1 : c ≤ 1 := heavisideApprox_le_one _ _
    have hpow_ge : (1 : ℝ) ≤ (2 : ℝ) ^ t := one_le_pow₀ (by norm_num)
    have hdiv_le : (yMax - yMin) / (2 : ℝ) ^ t ≤ yMax - yMin :=
      div_le_self (sub_nonneg.mpr hy) hpow_ge
    have hd_abs : |d| ≤ B := by
      rw [abs_le]
      constructor <;> dsimp [d] <;> linarith only [hb_lo, hb_hi, hdiv_le, hBW, hy]
    have hc_abs : |c| ≤ B := by rw [abs_of_nonneg hc0]; linarith
    have h1mc_abs : |1 - c| ≤ B := by rw [abs_of_nonneg (by linarith)]; linarith
    have hp1 : -(η) ≤ (signedProductNet k B).eval ![1 - c, d] 0 - (1 - c) * d ∧
        (signedProductNet k B).eval ![1 - c, d] 0 - (1 - c) * d ≤ η := by
      simpa only [Matrix.cons_val_zero, Matrix.cons_val_one] using
        abs_le.mp (signedProductNet_error k hB_pos (x := ![1 - c, d]) h1mc_abs hd_abs)
    have hp2 : -(η) ≤ (signedProductNet k B).eval ![c, d] 0 - c * d ∧
        (signedProductNet k B).eval ![c, d] 0 - c * d ≤ η := by
      simpa only [Matrix.cons_val_zero, Matrix.cons_val_one] using
        abs_le.mp (signedProductNet_error k hB_pos (x := ![c, d]) hc_abs hd_abs)
    have hce : c = heavisideApprox δ (softplus m - x) := by simp only [c, m, hb0]
    have hexact : s 1 + (1 - c) * d - r ≤ yStar ∧ yStar ≤ s 2 - c * d + r := by
      by_cases h1 : δ ≤ softplus m - x
      · have hc_eq : c = 1 := hce ▸ heavisideApprox_eq_one hδ h1
        have hm_gt : yStar < m := by
          have hsp : softplus yStar < softplus m := by
            rw [softplus_softplusInv hx_pos]
            linarith
          exact softplus_strictMono.lt_iff_lt.mp hsp
        rw [hc_eq]
        dsimp [d, m] at hm_gt ⊢
        constructor <;> linarith only [hlo_y, hm_gt, hr_nn]
      · by_cases h2 : softplus m - x ≤ -δ
        · have hc_eq : c = 0 := hce ▸ heavisideApprox_eq_zero hδ h2
          have hm_lt : m < yStar := by
            have hsp : softplus m < softplus yStar := by
              rw [softplus_softplusInv hx_pos]
              linarith
            exact softplus_strictMono.lt_iff_lt.mp hsp
          rw [hc_eq]
          dsimp [d, m] at hm_lt ⊢
          constructor <;> linarith only [hhi_y, hm_lt, hr_nn]
        · push Not at h1 h2
          have hsm_ge : xMin / 2 ≤ softplus m := by linarith
          have hx_ge : xMin / 2 ≤ x := by linarith
          have hlip := abs_softplusInv_sub_le hhalf_pos hsm_ge hx_ge
          rw [softplusInv_softplus] at hlip
          have hdiff_le : |softplus m - x| ≤ δ := abs_le.mpr ⟨h2.le, h1.le⟩
          have hmy : |m - yStar| ≤ r := by
            calc |m - yStar| ≤ L * |softplus m - x| := hlip
              _ ≤ L * δ := mul_le_mul_of_nonneg_left hdiff_le hL_pos.le
              _ ≤ r := by dsimp [r]; linarith [mul_nonneg (Nat.cast_nonneg t) hη_nn]
          have hmy' := abs_le.mp hmy
          have hconv1 : s 1 + (1 - c) * d - r = c * (s 1 - r) + (1 - c) * (m - r) := by
            dsimp [d, m]; ring
          have hconv2 : s 2 - c * d + r = c * (m + r) + (1 - c) * (s 2 + r) := by
            dsimp [d, m]; ring
          rw [hconv1, hconv2]
          constructor
          · nlinarith only [hc0, hc1, hlo_y, hmy'.2]
          · nlinarith only [hc0, hc1, hhi_y, hmy'.1]
    push_cast
    constructor
    · linarith only [hexact.1, hp1.2, show r = L * δ + (t : ℝ) * η from rfl]
    · linarith only [hexact.2, hp2.2, show r = L * δ + (t : ℝ) * η from rfl]

/-- Global range bound for `softplusInvBisectNet` valid for every `x : ℝ`. -/
theorem softplusInvBisectNet_mem_Icc {yMin yMax δ B : ℝ} {k T : ℕ}
    (hy : yMin ≤ yMax) (hB1 : 1 ≤ B)
    (hBW : (yMax - yMin) / 2 + 2 * ((B ^ 2 / 2) * (1 / 4 : ℝ) ^ k) ≤ B) (x : ℝ) :
    let η := (B ^ 2 / 2) * (1 / 4 : ℝ) ^ k
    yMin - (3 * (T : ℝ) + 2) * η ≤ (softplusInvBisectNet yMin yMax δ k T B).eval (fun _ => x) 0 ∧
    (softplusInvBisectNet yMin yMax δ k T B).eval (fun _ => x) 0 ≤
      yMax + (3 * (T : ℝ) + 2) * η := by
  have hb := bisectIterLayer_bounds (δ := δ) hy hB1 hBW x T
  set s := (bisectIterLayer δ k B T).eval ![x, yMin, yMax]
  have heval : (softplusInvBisectNet yMin yMax δ k T B).eval (fun _ => x) 0 =
      (s 1 + s 2) / 2 := by
    simp only [softplusInvBisectNet, Layer.eval_seq, bisectInit_eval, Layer.eval_dense,
      Fin.sum_univ_three, Matrix.cons_val_zero, Matrix.cons_val_one, Pi.zero_apply, add_zero, s]
    change 0 * s 0 + (1 / 2) * s 1 + (1 / 2) * s 2 = (s 1 + s 2) / 2
    ring
  rw [heval]
  constructor <;> linarith [hb.2.1, hb.2.2.2.1, hb.2.2.2.2]

/-- **Bisection accuracy theorem for `softplusInv`.** Whenever `softplusInv x ∈ [yMin, yMax]`,
the `T`-step bisection network approximates `softplusInv x` within
`(yMax - yMin) / 2^(T + 1) + L δ + (T + 2) η`. -/
theorem softplusInvBisectNet_approx {xMin yMin yMax δ B x : ℝ} {k T : ℕ}
    (hxMin : 0 < xMin) (hx : xMin ≤ x) (hδ : 0 < δ) (hδ_half : δ ≤ xMin / 2)
    (hyMin : yMin ≤ softplusInv x) (hyMax : softplusInv x ≤ yMax)
    (hB1 : 1 ≤ B) (hBW : (yMax - yMin) / 2 + 2 * ((B ^ 2 / 2) * (1 / 4 : ℝ) ^ k) ≤ B) :
    |(softplusInvBisectNet yMin yMax δ k T B).eval (fun _ => x) 0 - softplusInv x| ≤
      (yMax - yMin) / (2 : ℝ) ^ (T + 1) +
        (1 + 1 / (Real.exp (xMin / 2) - 1)) * δ +
        ((T : ℝ) + 2) * ((B ^ 2 / 2) * (1 / 4 : ℝ) ^ k) := by
  have hy : yMin ≤ yMax := le_trans hyMin hyMax
  have hb := bisectIterLayer_bounds (δ := δ) hy hB1 hBW x T
  have hbr := bisectIterLayer_bracket hxMin hx hδ hδ_half hyMin hyMax hB1 hBW T
  set s := (bisectIterLayer δ k B T).eval ![x, yMin, yMax]
  have heval : (softplusInvBisectNet yMin yMax δ k T B).eval (fun _ => x) 0 =
      (s 1 + s 2) / 2 := by
    simp only [softplusInvBisectNet, Layer.eval_seq, bisectInit_eval, Layer.eval_dense,
      Fin.sum_univ_three, Matrix.cons_val_zero, Matrix.cons_val_one, Pi.zero_apply, add_zero, s]
    change 0 * s 0 + (1 / 2) * s 1 + (1 / 2) * s 2 = (s 1 + s 2) / 2
    ring
  rw [heval]
  have hpow : ((yMax - yMin) / (2 : ℝ) ^ T) / 2 = (yMax - yMin) / (2 : ℝ) ^ (T + 1) := by
    rw [pow_succ]
    ring
  rw [abs_le]
  constructor <;> linarith [hb.2.2.1, hbr.1, hbr.2]

/-- Upper cutoff `max xMin (log (8 / ε) + 2)` of the core bisection regime for `softplusInv`. -/
noncomputable def softplusInvClamp (xMin ε : ℝ) : ℝ :=
  max xMin (Real.log (8 / ε) + 2)

/-- Number of bisection steps `T` for `softplusInvCoreNet xMin ε`. -/
noncomputable def softplusInvBisectSteps (xMin ε : ℝ) : ℕ :=
  Nat.clog 2 ⌈8 * (softplusInvClamp xMin ε - softplusInv xMin) / ε⌉₊

/-- Product-network depth parameter `k` inside each bisection step of `softplusInvCoreNet`. -/
noncomputable def softplusInvProdDepth (xMin ε : ℝ) : ℕ :=
  let W := softplusInvClamp xMin ε - softplusInv xMin
  let B := max 1 ((W + 1) / 2)
  let T := softplusInvBisectSteps xMin ε
  Nat.clog 4 ⌈4 * B ^ 2 * ((T : ℝ) + 2) / ε⌉₊

/-- Core bisection network approximating `softplusInv` within `ε / 2` on
`[xMin, softplusInvClamp xMin ε]`. -/
noncomputable def softplusInvCoreNet (xMin ε : ℝ) : Layer 1 1 :=
  let yMin := softplusInv xMin
  let yMax := softplusInvClamp xMin ε
  let W := yMax - yMin
  let L := 1 + 1 / (Real.exp (xMin / 2) - 1)
  let δ := min (xMin / 2) (ε / (8 * L))
  let B := max 1 ((W + 1) / 2)
  let T := softplusInvBisectSteps xMin ε
  let k := softplusInvProdDepth xMin ε
  softplusInvBisectNet yMin yMax δ k T B

lemma softplusInvCoreNet_depth (xMin ε : ℝ) :
    (softplusInvCoreNet xMin ε).depth =
      softplusInvBisectSteps xMin ε * (softplusInvProdDepth xMin ε + 3) :=
  softplusInvBisectNet_depth _ _ _ _ _ _

lemma softplusInvCoreNet_numNeurons (xMin ε : ℝ) :
    (softplusInvCoreNet xMin ε).numNeurons =
      softplusInvBisectSteps xMin ε * (18 * softplusInvProdDepth xMin ε + 21) :=
  softplusInvBisectNet_numNeurons _ _ _ _ _ _

private lemma softplusInvCoreNet_params {xMin ε : ℝ} (hxMin : 0 < xMin) (hε : 0 < ε)
    (hε1 : ε ≤ 1) :
    let yMin := softplusInv xMin
    let yMax := softplusInvClamp xMin ε
    let W := yMax - yMin
    let L := 1 + 1 / (Real.exp (xMin / 2) - 1)
    let δ := min (xMin / 2) (ε / (8 * L))
    let B := max 1 ((W + 1) / 2)
    let T := softplusInvBisectSteps xMin ε
    let k := softplusInvProdDepth xMin ε
    let η := (B ^ 2 / 2) * (1 / 4 : ℝ) ^ k
    0 < W ∧ 0 < δ ∧ δ ≤ xMin / 2 ∧ L * δ ≤ ε / 8 ∧ 1 ≤ B ∧
    W / (2 : ℝ) ^ (T + 1) ≤ ε / 16 ∧ ((T : ℝ) + 2) * η ≤ ε / 8 ∧
    W / 2 + 2 * η ≤ B ∧ (3 * (T : ℝ) + 2) * η ≤ 1 := by
  intro yMin yMax W L δ B T k η
  have hyMin_lt : yMin < yMax := lt_of_lt_of_le (softplusInv_lt_self hxMin) (le_max_left _ _)
  have hW_pos : 0 < W := sub_pos.mpr hyMin_lt
  have hhalf_pos : 0 < xMin / 2 := half_pos hxMin
  have hexp_pos : 0 < Real.exp (xMin / 2) - 1 :=
    sub_pos.mpr (Real.one_lt_exp_iff.mpr hhalf_pos)
  have hL_pos : 0 < L := by positivity
  have hδ_pos : 0 < δ := lt_min hhalf_pos (by positivity)
  have hδ_half : δ ≤ xMin / 2 := min_le_left _ _
  have hLδ : L * δ ≤ ε / 8 := by
    calc L * δ ≤ L * (ε / (8 * L)) := mul_le_mul_of_nonneg_left (min_le_right _ _) hL_pos.le
      _ = ε / 8 := by field_simp [hL_pos.ne']
  have hB1 : 1 ≤ B := le_max_left _ _
  have hB_pos : 0 < B := lt_of_lt_of_le zero_lt_one hB1
  have h2T : 8 * W / ε ≤ (2 : ℝ) ^ T := by
    have h1 : 8 * W / ε ≤ (⌈8 * W / ε⌉₊ : ℝ) := Nat.le_ceil _
    have h2 : (⌈8 * W / ε⌉₊ : ℝ) ≤ (2 : ℝ) ^ T := by
      exact_mod_cast Nat.le_pow_clog (by norm_num : 1 < 2) ⌈8 * W / ε⌉₊
    exact h1.trans h2
  have hW_div : W / (2 : ℝ) ^ (T + 1) ≤ ε / 16 := by
    have h2T_pos : (0 : ℝ) < (2 : ℝ) ^ T := by positivity
    rw [pow_succ, div_le_iff₀ (by positivity)]
    have h8W : 8 * W ≤ (2 : ℝ) ^ T * ε := (div_le_iff₀ hε).mp h2T
    linarith
  have h4k : 4 * B ^ 2 * ((T : ℝ) + 2) / ε ≤ (4 : ℝ) ^ k := by
    have h1 : 4 * B ^ 2 * ((T : ℝ) + 2) / ε ≤ (⌈4 * B ^ 2 * ((T : ℝ) + 2) / ε⌉₊ : ℝ) :=
      Nat.le_ceil _
    have h2 : (⌈4 * B ^ 2 * ((T : ℝ) + 2) / ε⌉₊ : ℝ) ≤ (4 : ℝ) ^ k := by
      have hnat : ⌈4 * B ^ 2 * ((T : ℝ) + 2) / ε⌉₊ ≤ 4 ^ k :=
        Nat.le_pow_clog (by norm_num : 1 < 4) ⌈4 * B ^ 2 * ((T : ℝ) + 2) / ε⌉₊
      exact_mod_cast hnat
    exact h1.trans h2
  have hTη : ((T : ℝ) + 2) * η ≤ ε / 8 := by
    have h4k_pos : (0 : ℝ) < (4 : ℝ) ^ k := by positivity
    have hq : (1 / 4 : ℝ) ^ k = ((4 : ℝ) ^ k)⁻¹ := by
      rw [one_div, inv_pow]
    have hη_eq : η = B ^ 2 / (2 * (4 : ℝ) ^ k) := by
      dsimp [η]
      rw [hq]
      ring
    rw [hη_eq]
    have hmul : 4 * B ^ 2 * ((T : ℝ) + 2) ≤ (4 : ℝ) ^ k * ε := (div_le_iff₀ hε).mp h4k
    have hden : 0 < 2 * (4 : ℝ) ^ k := by positivity
    rw [mul_div_assoc', div_le_iff₀ hden]
    linarith
  have hη_nn : 0 ≤ η := by positivity
  have h2η : 2 * η ≤ 1 / 2 := by
    have hT2 : (2 : ℝ) ≤ (T : ℝ) + 2 := by linarith [Nat.cast_nonneg (α := ℝ) T]
    nlinarith
  have hBW : W / 2 + 2 * η ≤ B := by
    have hB2 : (W + 1) / 2 ≤ B := le_max_right _ _
    linarith
  have h3Tη : (3 * (T : ℝ) + 2) * η ≤ 1 := by
    nlinarith [Nat.cast_nonneg (α := ℝ) T]
  exact ⟨hW_pos, hδ_pos, hδ_half, hLδ, hB1, hW_div, hTη, hBW, h3Tη⟩

/-- Accuracy of `softplusInvCoreNet xMin ε` on `[xMin, softplusInvClamp xMin ε]`:
uniform error at most `ε / 2`. -/
theorem softplusInvCoreNet_approx {xMin ε x : ℝ} (hxMin : 0 < xMin) (hε : 0 < ε) (hε1 : ε ≤ 1)
    (hx_lo : xMin ≤ x) (hx_hi : x ≤ softplusInvClamp xMin ε) :
    |(softplusInvCoreNet xMin ε).eval (fun _ => x) 0 - softplusInv x| ≤ ε / 2 := by
  have hp := softplusInvCoreNet_params hxMin hε hε1
  dsimp only at hp
  have hyMin : softplusInv xMin ≤ softplusInv x := by
    rcases eq_or_lt_of_le hx_lo with rfl | hlt
    · exact le_rfl
    · exact (strictMonoOn_softplusInv hxMin (lt_of_lt_of_le hxMin hx_lo) hlt).le
  have hyMax : softplusInv x ≤ softplusInvClamp xMin ε :=
    (softplusInv_lt_self (lt_of_lt_of_le hxMin hx_lo)).le.trans hx_hi
  have happrox := softplusInvBisectNet_approx (T := softplusInvBisectSteps xMin ε)
    hxMin hx_lo hp.2.1 hp.2.2.1 hyMin hyMax
    hp.2.2.2.2.1 hp.2.2.2.2.2.2.2.1
  calc |(softplusInvCoreNet xMin ε).eval (fun _ => x) 0 - softplusInv x|
      ≤ (softplusInvClamp xMin ε - softplusInv xMin) /
            (2 : ℝ) ^ (softplusInvBisectSteps xMin ε + 1) +
          (1 + 1 / (Real.exp (xMin / 2) - 1)) *
            min (xMin / 2) (ε / (8 * (1 + 1 / (Real.exp (xMin / 2) - 1)))) +
          ((softplusInvBisectSteps xMin ε : ℝ) + 2) *
            ((max 1 ((softplusInvClamp xMin ε - softplusInv xMin + 1) / 2) ^ 2 / 2) *
              (1 / 4 : ℝ) ^ softplusInvProdDepth xMin ε) := happrox
    _ ≤ ε / 16 + ε / 8 + ε / 8 := by linarith [hp.2.2.2.1, hp.2.2.2.2.2.1, hp.2.2.2.2.2.2.1]
    _ ≤ ε / 2 := by linarith

/-- Global range bound for `softplusInvCoreNet xMin ε` valid for every `x : ℝ`. -/
theorem softplusInvCoreNet_mem_Icc {xMin ε : ℝ} (hxMin : 0 < xMin) (hε : 0 < ε) (hε1 : ε ≤ 1)
    (x : ℝ) :
    softplusInv xMin - 1 ≤ (softplusInvCoreNet xMin ε).eval (fun _ => x) 0 ∧
    (softplusInvCoreNet xMin ε).eval (fun _ => x) 0 ≤ softplusInvClamp xMin ε + 1 := by
  have hp := softplusInvCoreNet_params hxMin hε hε1
  dsimp only at hp
  have hm := softplusInvBisectNet_mem_Icc
    (δ := min (xMin / 2) (ε / (8 * (1 + 1 / (Real.exp (xMin / 2) - 1)))))
    (T := softplusInvBisectSteps xMin ε)
    (by linarith [hp.1] : softplusInv xMin ≤ softplusInvClamp xMin ε)
    hp.2.2.2.2.1 hp.2.2.2.2.2.2.2.1 x
  dsimp only at hm
  unfold softplusInvCoreNet
  exact ⟨by linarith [hm.1, hp.2.2.2.2.2.2.2.2], by linarith [hm.2, hp.2.2.2.2.2.2.2.2]⟩

/-- Product-network depth parameter `kSw` for the high-`x` switch of `softplusInvNet`. -/
noncomputable def softplusInvSwitchProdDepth (xMin xBound ε : ℝ) : ℕ :=
  let BSw := max 1 (xBound + |softplusInv xMin| + |softplusInvClamp xMin ε| + 2)
  Nat.clog 4 ⌈2 * BSw ^ 2 / ε⌉₊

/-- High-`x` switch combining a core bisection network `core` with the identity `x` via
`m + signedProductNet (heavisideApprox (1 / 2) (x - xSwitch), x - m)`. -/
noncomputable def softplusInvSwitchLayer (core : Layer 1 1) (xSwitch : ℝ)
    (kSw : ℕ) (BSw : ℝ) : Layer 1 1 :=
  Layer.concat core Layer.identity ⨟
    Layer.concat
      (Layer.dense (fun (_ : Fin 1) => ![0, 1]) (fun _ => -xSwitch) ⨟ heavisideLayer (1 / 2))
      Layer.identity ⨟
    Layer.dense
      (Fin.append ![![1, 0, 0], ![0, -1, 1]] (fun (_ : Fin 1) => ![0, 1, 0]))
      0 ⨟
    Layer.par (signedProductNet kSw BSw) Layer.identity ⨟
    Layer.dense (fun (_ : Fin 1) => ![1, 1]) 0

/-- Full native `Layer 1 1` approximating `softplusInv x` within `ε` on `[xMin, xBound]` by
combining `softplusInvCoreNet xMin ε` with the asymptotic `x` for `x ≥ log (8 / ε) + 1`. -/
noncomputable def softplusInvNet (xMin xBound ε : ℝ) : Layer 1 1 :=
  let BSw := max 1 (xBound + |softplusInv xMin| + |softplusInvClamp xMin ε| + 2)
  softplusInvSwitchLayer (softplusInvCoreNet xMin ε) (Real.log (8 / ε) + 1)
    (softplusInvSwitchProdDepth xMin xBound ε) BSw

lemma softplusInvNet_depth (xMin xBound ε : ℝ) :
    (softplusInvNet xMin xBound ε).depth =
      softplusInvBisectSteps xMin ε * (softplusInvProdDepth xMin ε + 3) +
        softplusInvSwitchProdDepth xMin xBound ε + 2 := by
  unfold softplusInvNet softplusInvSwitchLayer
  change max (softplusInvCoreNet xMin ε).depth 0 +
      max (0 + (heavisideLayer (1 / 2)).depth) 0 + 0 +
      max (signedProductNet (softplusInvSwitchProdDepth xMin xBound ε) _).depth 0 + 0 = _
  rw [softplusInvCoreNet_depth, heavisideLayer_depth, signedProductNet_depth]
  omega

lemma softplusInvNet_numNeurons (xMin xBound ε : ℝ) :
    (softplusInvNet xMin xBound ε).numNeurons =
      softplusInvBisectSteps xMin ε * (18 * softplusInvProdDepth xMin ε + 21) +
        9 * softplusInvSwitchProdDepth xMin xBound ε + 11 := by
  unfold softplusInvNet softplusInvSwitchLayer
  change ((softplusInvCoreNet xMin ε).numNeurons + 0) +
      ((0 + (heavisideLayer (1 / 2)).numNeurons) + 0) + 0 +
      ((signedProductNet (softplusInvSwitchProdDepth xMin xBound ε) _).numNeurons + 0) + 0 = _
  rw [softplusInvCoreNet_numNeurons, heavisideLayer_numNeurons, signedProductNet_numNeurons]
  omega

private lemma softplusInvSwitchLayer_eval (core : Layer 1 1) (xSwitch : ℝ) (kSw : ℕ)
    (BSw x : ℝ) :
    let m := core.eval (fun _ => x) 0
    let h := heavisideApprox (1 / 2) (x - xSwitch)
    (softplusInvSwitchLayer core xSwitch kSw BSw).eval (fun _ => x) 0 =
      (signedProductNet kSw BSw).eval ![h, x - m] 0 + m := by
  intro m h
  have h1 : (Layer.concat core Layer.identity).eval (fun _ => x) = ![m, x] := by
    funext i
    match i with
    | ⟨0, _⟩ => rfl
    | ⟨1, _⟩ => rfl
  have h2 :
      (Layer.concat
        (Layer.dense (fun (_ : Fin 1) => ![0, 1]) (fun _ => -xSwitch) ⨟ heavisideLayer (1 / 2))
        Layer.identity).eval ![m, x] = ![h, m, x] := by
    have hd : (Layer.dense (fun (_ : Fin 1) => ![0, 1]) (fun _ => -xSwitch)).eval ![m, x] =
        fun _ => x - xSwitch := by
      funext i
      simp only [Layer.eval_dense, Fin.sum_univ_two, Matrix.cons_val_zero, Matrix.cons_val_one]
      ring
    funext i
    match i with
    | ⟨0, _⟩ =>
      change (heavisideLayer (1 / 2)).eval
        ((Layer.dense (fun (_ : Fin 1) => ![0, 1]) (fun _ => -xSwitch)).eval ![m, x]) 0 = h
      rw [hd, heavisideLayer_eval]
    | ⟨1, _⟩ => rfl
    | ⟨2, _⟩ => rfl
  have h3 :
      (Layer.dense
        (Fin.append ![![1, 0, 0], ![0, -1, 1]] (fun (_ : Fin 1) => ![0, 1, 0]))
        0).eval ![h, m, x] = Fin.append ![h, x - m] (fun _ : Fin 1 => m) := by
    funext r
    induction r using Fin.addCases with
    | left i =>
      simp only [Layer.eval_dense, Fin.append_left, Fin.sum_univ_three, Pi.zero_apply, add_zero]
      match i with
      | ⟨0, _⟩ => change 1 * h + 0 * m + 0 * x = h; ring
      | ⟨1, _⟩ => change 0 * h + -1 * m + 1 * x = x - m; ring
    | right i =>
      simp only [Layer.eval_dense, Fin.append_right, Fin.sum_univ_three, Pi.zero_apply, add_zero]
      change 0 * h + 1 * m + 0 * x = m
      ring
  have h4 :
      (softplusInvSwitchLayer core xSwitch kSw BSw).eval (fun _ => x) 0 =
        (Layer.dense (fun (_ : Fin 1) => ![1, 1]) 0).eval
          (Fin.append ((signedProductNet kSw BSw).eval ![h, x - m]) (fun _ : Fin 1 => m)) 0 := by
    simp only [softplusInvSwitchLayer, Layer.eval_seq, h1, h2, h3, Layer.eval_par_append,
      Layer.eval_identity]
  rw [h4, Layer.eval_dense, Pi.zero_apply, add_zero, Fin.sum_univ_add (a := 1) (b := 1)]
  simp only [Fin.append_left, Fin.append_right, Fin.sum_univ_one]
  change 1 * (signedProductNet kSw BSw).eval ![h, x - m] 0 + 1 * m = _
  ring

/-- **Uniform approximation of `softplusInv` on `[xMin, xBound]`.** For any `0 < xMin ≤ xBound`
and `0 < ε ≤ 1`, `softplusInvNet xMin xBound ε` approximates `softplusInv x` within `ε`
for every `x ∈ [xMin, xBound]`. -/
theorem softplusInvNet_approx {xMin xBound ε : ℝ} (hxMin : 0 < xMin) (hε : 0 < ε) (hε1 : ε ≤ 1)
    {x : ℝ} (hx_lo : xMin ≤ x) (hx_hi : x ≤ xBound) :
    |(softplusInvNet xMin xBound ε).eval (fun _ => x) 0 - softplusInv x| ≤ ε := by
  set xSw : ℝ := Real.log (8 / ε) + 1
  set BSw : ℝ := max 1 (xBound + |softplusInv xMin| + |softplusInvClamp xMin ε| + 2)
  set kSw : ℕ := softplusInvSwitchProdDepth xMin xBound ε
  set m : ℝ := (softplusInvCoreNet xMin ε).eval (fun _ => x) 0
  set h : ℝ := heavisideApprox (1 / 2) (x - xSw)
  have heval : (softplusInvNet xMin xBound ε).eval (fun _ => x) 0 =
      (signedProductNet kSw BSw).eval ![h, x - m] 0 + m :=
    softplusInvSwitchLayer_eval _ _ _ _ _
  have hBSw1 : 1 ≤ BSw := le_max_left _ _
  have hBSw_pos : 0 < BSw := lt_of_lt_of_le zero_lt_one hBSw1
  have hm_range := softplusInvCoreNet_mem_Icc hxMin hε hε1 x
  have hm_abs : |m| ≤ |softplusInv xMin| + |softplusInvClamp xMin ε| + 1 := by
    rw [abs_le]
    constructor
    · linarith [neg_abs_le (softplusInv xMin), abs_nonneg (softplusInvClamp xMin ε), hm_range.1]
    · linarith [le_abs_self (softplusInvClamp xMin ε), abs_nonneg (softplusInv xMin), hm_range.2]
  have hxm_abs : |x - m| ≤ BSw := by
    have hx_pos : 0 < x := lt_of_lt_of_le hxMin hx_lo
    calc |x - m| ≤ |x| + |m| := abs_sub _ _
      _ = x + |m| := by rw [abs_of_pos hx_pos]
      _ ≤ xBound + (|softplusInv xMin| + |softplusInvClamp xMin ε| + 1) := by linarith
      _ ≤ BSw := le_trans (by linarith) (le_max_right _ _)
  have hh0 : 0 ≤ h := heavisideApprox_nonneg _ _
  have hh1 : h ≤ 1 := heavisideApprox_le_one _ _
  have hh_abs : |h| ≤ BSw := by rw [abs_of_nonneg hh0]; linarith
  have h4k : 2 * BSw ^ 2 / ε ≤ (4 : ℝ) ^ kSw := by
    have h1 : 2 * BSw ^ 2 / ε ≤ (⌈2 * BSw ^ 2 / ε⌉₊ : ℝ) := Nat.le_ceil _
    have h2 : (⌈2 * BSw ^ 2 / ε⌉₊ : ℝ) ≤ (4 : ℝ) ^ kSw := by
      have hnat : ⌈2 * BSw ^ 2 / ε⌉₊ ≤ 4 ^ kSw :=
        Nat.le_pow_clog (by norm_num : 1 < 4) ⌈2 * BSw ^ 2 / ε⌉₊
      exact_mod_cast hnat
    exact h1.trans h2
  have hprod_err : |(signedProductNet kSw BSw).eval ![h, x - m] 0 - h * (x - m)| ≤ ε / 4 := by
    have hp := signedProductNet_error kSw hBSw_pos (x := ![h, x - m]) hh_abs hxm_abs
    simp only [Matrix.cons_val_zero, Matrix.cons_val_one] at hp
    have hq : (1 / 4 : ℝ) ^ kSw = ((4 : ℝ) ^ kSw)⁻¹ := by rw [one_div, inv_pow]
    have hmul : 2 * BSw ^ 2 ≤ (4 : ℝ) ^ kSw * ε := (div_le_iff₀ hε).mp h4k
    have h4k_pos : (0 : ℝ) < (4 : ℝ) ^ kSw := by positivity
    refine hp.trans ?_
    rw [hq, show BSw ^ 2 / 2 * ((4 : ℝ) ^ kSw)⁻¹ = BSw ^ 2 / (2 * (4 : ℝ) ^ kSw) by ring,
      div_le_iff₀ (by positivity)]
    linarith
  have hcomb_err : |(1 - h) * m + h * x - softplusInv x| ≤ ε / 2 := by
    have hasymp : ∀ y : ℝ, Real.log (8 / ε) ≤ y → |y - softplusInv y| ≤ ε / 4 := by
      intro y hy
      have hlog_eq : Real.log (2 / (ε / 4)) = Real.log (8 / ε) := by
        congr 1; ring
      have ha := abs_sub_softplusInv_le (ε := ε / 4) (by linarith) (by linarith) (hlog_eq ▸ hy)
      rw [abs_of_nonneg ha.1]
      exact ha.2
    by_cases hlow : x ≤ xSw - 1 / 2
    · have hh_eq : h = 0 := heavisideApprox_eq_zero (by norm_num) (by linarith)
      have hx_cl : x ≤ softplusInvClamp xMin ε :=
        le_trans (by linarith [show xSw = Real.log (8 / ε) + 1 from rfl]) (le_max_right _ _)
      rw [hh_eq]
      simpa using softplusInvCoreNet_approx hxMin hε hε1 hx_lo hx_cl
    · by_cases hhigh : xSw + 1 / 2 ≤ x
      · have hh_eq : h = 1 := heavisideApprox_eq_one (by norm_num) (by linarith)
        rw [hh_eq]
        have hx_log : Real.log (8 / ε) ≤ x := by dsimp [xSw] at hhigh; linarith
        simpa using (hasymp x hx_log).trans (by linarith : ε / 4 ≤ ε / 2)
      · push Not at hlow hhigh
        have hx_cl : x ≤ softplusInvClamp xMin ε :=
          le_trans (by dsimp [xSw] at hhigh; linarith) (le_max_right _ _)
        have hm_err := softplusInvCoreNet_approx hxMin hε hε1 hx_lo hx_cl
        have hx_err : |x - softplusInv x| ≤ ε / 2 :=
          (hasymp x (by dsimp [xSw] at hlow; linarith)).trans (by linarith)
        have hid : (1 - h) * m + h * x - softplusInv x =
            (1 - h) * (m - softplusInv x) + h * (x - softplusInv x) := by ring
        rw [hid]
        calc |(1 - h) * (m - softplusInv x) + h * (x - softplusInv x)|
            ≤ |(1 - h) * (m - softplusInv x)| + |h * (x - softplusInv x)| := abs_add_le _ _
          _ = (1 - h) * |m - softplusInv x| + h * |x - softplusInv x| := by
                rw [abs_mul, abs_mul, abs_of_nonneg (by linarith), abs_of_nonneg hh0]
          _ ≤ (1 - h) * (ε / 2) + h * (ε / 2) := by
                have h1 := mul_le_mul_of_nonneg_left hm_err (by linarith : 0 ≤ 1 - h)
                have h2 := mul_le_mul_of_nonneg_left hx_err hh0
                linarith
          _ = ε / 2 := by ring
  rw [heval]
  have hsplit : (signedProductNet kSw BSw).eval ![h, x - m] 0 + m - softplusInv x =
      ((signedProductNet kSw BSw).eval ![h, x - m] 0 - h * (x - m)) +
        ((1 - h) * m + h * x - softplusInv x) := by ring
  rw [hsplit]
  calc |((signedProductNet kSw BSw).eval ![h, x - m] 0 - h * (x - m)) +
          ((1 - h) * m + h * x - softplusInv x)|
      ≤ |(signedProductNet kSw BSw).eval ![h, x - m] 0 - h * (x - m)| +
          |(1 - h) * m + h * x - softplusInv x| := abs_add_le _ _
    _ ≤ ε / 4 + ε / 2 := add_le_add hprod_err hcomb_err
    _ ≤ ε := by linarith

/-- Elementary logarithmic upper bound on `Nat.clog 2 ⌈x⌉₊` for `x ≥ 1`. -/
lemma clog_two_ceil_le {x : ℝ} (hx : 1 ≤ x) :
    (Nat.clog 2 ⌈x⌉₊ : ℝ) ≤ Real.log (2 * x) / Real.log 2 + 1 := by
  set n : ℕ := ⌈x⌉₊
  have hn_pos : 1 ≤ n := Nat.one_le_iff_ne_zero.mpr (by
    intro h0
    have := Nat.le_ceil x
    rw [show ⌈x⌉₊ = 0 from h0] at this
    norm_num at this
    linarith)
  have hlog2_pos : 0 < Real.log 2 := Real.log_pos (by norm_num)
  by_cases hn1 : n ≤ 1
  · have hneq : n = 1 := le_antisymm hn1 hn_pos
    rw [hneq, Nat.clog_one_right]
    have hlog_nn : 0 ≤ Real.log (2 * x) := Real.log_nonneg (by linarith)
    have hdiv_nn : 0 ≤ Real.log (2 * x) / Real.log 2 := div_nonneg hlog_nn hlog2_pos.le
    norm_num
    linarith
  · push Not at hn1
    set m : ℕ := Nat.clog 2 n
    have hm_pos : 1 ≤ m := by
      by_contra h0
      have hm0 : m = 0 := by omega
      have hle := Nat.le_pow_clog (by norm_num : 1 < 2) n
      rw [show Nat.clog 2 n = 0 from hm0] at hle
      omega
    have hpow_lt : 2 ^ (m - 1) < n := Nat.pow_pred_clog_lt_self (by norm_num) hn1
    have hn_lt : (n : ℝ) < 2 * x := by
      have h1 : (n : ℝ) < x + 1 := Nat.ceil_lt_add_one (by linarith)
      linarith
    have hpow_real : (2 : ℝ) ^ (m - 1) < 2 * x := by
      have hcast : ((2 ^ (m - 1) : ℕ) : ℝ) < (n : ℝ) := Nat.cast_lt.mpr hpow_lt
      push_cast at hcast
      exact lt_trans hcast hn_lt
    have hlog_lt : ((m - 1 : ℕ) : ℝ) * Real.log 2 < Real.log (2 * x) := by
      have h := Real.log_lt_log (by positivity) hpow_real
      rwa [Real.log_pow] at h
    have hm_cast : ((m - 1 : ℕ) : ℝ) = (m : ℝ) - 1 := by
      simpa only [Nat.cast_one] using Nat.cast_sub (R := ℝ) hm_pos
    rw [hm_cast] at hlog_lt
    have hdiv : (m : ℝ) - 1 < Real.log (2 * x) / Real.log 2 := (lt_div_iff₀ hlog2_pos).mpr hlog_lt
    linarith

private lemma exp_one_le_four : Real.exp 1 ≤ 4 := by
  have hhalf : (1 / 2 : ℝ) ≤ Real.exp (-(1 / 2)) := by
    linarith [Real.add_one_le_exp (-(1 / 2 : ℝ))]
  have hinv : Real.exp (1 / 2) ≤ 2 := by
    rw [Real.exp_neg] at hhalf
    have hpos : 0 < Real.exp (1 / 2) := Real.exp_pos _
    have hmul : (1 / 2 : ℝ) * Real.exp (1 / 2) ≤ 1 := by
      calc (1 / 2 : ℝ) * Real.exp (1 / 2)
          ≤ (Real.exp (1 / 2))⁻¹ * Real.exp (1 / 2) :=
            mul_le_mul_of_nonneg_right hhalf hpos.le
        _ = 1 := inv_mul_cancel₀ hpos.ne'
    linarith
  have hsq : Real.exp 1 = Real.exp (1 / 2) * Real.exp (1 / 2) := by
    rw [← Real.exp_add]
    norm_num
  rw [hsq]
  have hpos : 0 ≤ Real.exp (1 / 2) := (Real.exp_pos _).le
  nlinarith

/-- `Nat.clog 4 n ≤ Nat.clog 2 n` for all `n : ℕ`. -/
lemma clog_four_le_clog_two (n : ℕ) : Nat.clog 4 n ≤ Nat.clog 2 n := by
  refine (Nat.clog_le_iff_le_pow (by norm_num : 1 < 4)).mpr ?_
  have h1 : n ≤ 2 ^ Nat.clog 2 n := Nat.le_pow_clog (by norm_num) n
  exact h1.trans (Nat.pow_le_pow_left (by norm_num) _)

/-- Explicit `O(log(1 / (xMin * ε)))` bounds on `softplusInvBisectSteps` and
`softplusInvProdDepth` for `0 < xMin ≤ 1`, `0 < ε ≤ 1`. -/
theorem softplusInvCore_params_le {xMin ε : ℝ} (hxMin : 0 < xMin) (hxMin1 : xMin ≤ 1)
    (hε : 0 < ε) (hε1 : ε ≤ 1) :
    let Q := 1 / (xMin * ε)
    (softplusInvBisectSteps xMin ε : ℝ) ≤ 2 * Real.log (12 * Q) / Real.log 2 + 1 ∧
    (softplusInvProdDepth xMin ε : ℝ) ≤ 5 * Real.log (8 * Q) / Real.log 2 + 1 := by
  intro Q
  have hQ_ge : 1 ≤ Q := by
    dsimp [Q]
    rw [one_le_div (mul_pos hxMin hε)]
    nlinarith
  have hQ_pos : 0 < Q := lt_of_lt_of_le zero_lt_one hQ_ge
  have hinv_ε : 1 / ε ≤ Q := by
    dsimp [Q]
    rw [div_le_div_iff₀ hε (mul_pos hxMin hε)]
    nlinarith
  have hlog2_pos : 0 < Real.log 2 := Real.log_pos (by norm_num)
  have hlog8_gt : 1 < Real.log (8 / ε) := by
    have h8 : Real.exp 1 < 8 / ε := by
      have : (8 : ℝ) ≤ 8 / ε := by rw [le_div_iff₀ hε]; linarith
      linarith [exp_one_le_four]
    have := Real.log_lt_log (Real.exp_pos 1) h8
    rwa [Real.log_exp] at this
  have hclamp : softplusInvClamp xMin ε = Real.log (8 / ε) + 2 :=
    max_eq_right (by linarith)
  have hyMin_ge : Real.log xMin ≤ softplusInv xMin := by
    unfold softplusInv
    exact Real.log_le_log hxMin (by linarith [Real.add_one_le_exp xMin])
  have hW_le : softplusInvClamp xMin ε - softplusInv xMin ≤ 9 * Q := by
    have h8Q : Real.log (8 / ε) - Real.log xMin = Real.log (8 * Q) := by
      rw [← Real.log_div (by positivity) hxMin.ne']
      congr 1
      dsimp [Q]
      field_simp [hxMin.ne', hε.ne']
    have hlog_le : Real.log (8 * Q) ≤ 8 * Q - 1 := Real.log_le_sub_one_of_pos (by positivity)
    rw [hclamp]
    linarith
  have hW_pos : 0 < softplusInvClamp xMin ε - softplusInv xMin :=
    sub_pos.mpr (lt_of_lt_of_le (softplusInv_lt_self hxMin) (le_max_left _ _))
  set W : ℝ := softplusInvClamp xMin ε - softplusInv xMin
  have h8W_le : 8 * W / ε ≤ 72 * Q ^ 2 := by
    calc 8 * W / ε = 8 * W * (1 / ε) := by ring
      _ ≤ 8 * (9 * Q) * Q := by
            have h1 : 8 * W ≤ 8 * (9 * Q) := by linarith
            exact mul_le_mul h1 hinv_ε (by positivity) (by positivity)
      _ = 72 * Q ^ 2 := by ring
  have hT_le : (softplusInvBisectSteps xMin ε : ℝ) ≤ 2 * Real.log (12 * Q) / Real.log 2 + 1 := by
    have hmono : softplusInvBisectSteps xMin ε ≤ Nat.clog 2 ⌈72 * Q ^ 2⌉₊ :=
      Nat.clog_mono_right 2 (Nat.ceil_mono h8W_le)
    have hcast : (softplusInvBisectSteps xMin ε : ℝ) ≤ (Nat.clog 2 ⌈72 * Q ^ 2⌉₊ : ℝ) :=
      Nat.cast_le.mpr hmono
    have hcl := clog_two_ceil_le (x := 72 * Q ^ 2) (by nlinarith)
    have hlog_eq : Real.log (2 * (72 * Q ^ 2)) = 2 * Real.log (12 * Q) := by
      rw [show 2 * (72 * Q ^ 2) = (12 * Q) ^ 2 by ring, Real.log_pow]
      norm_num
    rw [hlog_eq] at hcl
    exact hcast.trans hcl
  have hT_poly : (softplusInvBisectSteps xMin ε : ℝ) + 2 ≤ 75 * Q ^ 2 := by
    have hle_n : softplusInvBisectSteps xMin ε ≤ ⌈8 * W / ε⌉₊ := by
      refine (Nat.clog_le_iff_le_pow (by norm_num : 1 < 2)).mpr ?_
      exact (Nat.lt_two_pow_self).le
    have hcast : (softplusInvBisectSteps xMin ε : ℝ) ≤ (⌈8 * W / ε⌉₊ : ℝ) :=
      Nat.cast_le.mpr hle_n
    have hceil : (⌈8 * W / ε⌉₊ : ℝ) < 8 * W / ε + 1 := Nat.ceil_lt_add_one (by positivity)
    nlinarith
  have hB_le : max 1 ((W + 1) / 2) ≤ 5 * Q := by
    refine max_le (by linarith) ?_
    linarith
  set B : ℝ := max 1 ((W + 1) / 2)
  have hB_pos : 0 < B := lt_of_lt_of_le zero_lt_one (le_max_left _ _)
  have hk_arg : 4 * B ^ 2 * ((softplusInvBisectSteps xMin ε : ℝ) + 2) / ε ≤ 7500 * Q ^ 5 := by
    have hB2 : B ^ 2 ≤ (5 * Q) ^ 2 := sq_le_sq' (by linarith) hB_le
    have hprod1 : 4 * B ^ 2 * ((softplusInvBisectSteps xMin ε : ℝ) + 2) ≤
        4 * (25 * Q ^ 2) * (75 * Q ^ 2) := by
      have h1 : 4 * B ^ 2 ≤ 4 * (25 * Q ^ 2) := by nlinarith
      exact mul_le_mul h1 hT_poly (by positivity) (by positivity)
    calc 4 * B ^ 2 * ((softplusInvBisectSteps xMin ε : ℝ) + 2) / ε
        = (4 * B ^ 2 * ((softplusInvBisectSteps xMin ε : ℝ) + 2)) * (1 / ε) := by ring
      _ ≤ (4 * (25 * Q ^ 2) * (75 * Q ^ 2)) * Q :=
            mul_le_mul hprod1 hinv_ε (by positivity) (by positivity)
      _ = 7500 * Q ^ 5 := by ring
  have hk_le : (softplusInvProdDepth xMin ε : ℝ) ≤ 5 * Real.log (8 * Q) / Real.log 2 + 1 := by
    have h1 : softplusInvProdDepth xMin ε ≤ Nat.clog 2 ⌈7500 * Q ^ 5⌉₊ :=
      (clog_four_le_clog_two _).trans (Nat.clog_mono_right 2 (Nat.ceil_mono hk_arg))
    have hcast : (softplusInvProdDepth xMin ε : ℝ) ≤ (Nat.clog 2 ⌈7500 * Q ^ 5⌉₊ : ℝ) :=
      Nat.cast_le.mpr h1
    have hcl := clog_two_ceil_le (x := 7500 * Q ^ 5) (by
      have : (1 : ℝ) ≤ Q ^ 5 := one_le_pow₀ hQ_ge
      linarith)
    have hlog_le : Real.log (2 * (7500 * Q ^ 5)) ≤ 5 * Real.log (8 * Q) := by
      have hpow : 2 * (7500 * Q ^ 5) ≤ (8 * Q) ^ 5 := by
        have hQ5 : (0 : ℝ) < Q ^ 5 := by positivity
        rw [mul_pow]
        linarith
      calc Real.log (2 * (7500 * Q ^ 5)) ≤ Real.log ((8 * Q) ^ 5) :=
            Real.log_le_log (by positivity) hpow
        _ = 5 * Real.log (8 * Q) := by rw [Real.log_pow]; norm_num
    have hdiv_le : Real.log (2 * (7500 * Q ^ 5)) / Real.log 2 ≤
        5 * Real.log (8 * Q) / Real.log 2 :=
      div_le_div_of_nonneg_right hlog_le hlog2_pos.le
    linarith
  exact ⟨hT_le, hk_le⟩

/-- Explicit `O(log(max xBound (1 / (xMin * ε))))` bound on `softplusInvSwitchProdDepth`. -/
theorem softplusInvSwitchProdDepth_le {xMin xBound ε : ℝ} (hxMin : 0 < xMin) (hxMin1 : xMin ≤ 1)
    (hxB : 1 ≤ xBound) (hε : 0 < ε) (hε1 : ε ≤ 1) :
    let R := max xBound (1 / (xMin * ε))
    (softplusInvSwitchProdDepth xMin xBound ε : ℝ) ≤ 3 * Real.log (9 * R) / Real.log 2 + 1 := by
  intro R
  set Q : ℝ := 1 / (xMin * ε)
  have hQ_ge : 1 ≤ Q := by
    dsimp [Q]; rw [one_le_div (mul_pos hxMin hε)]; nlinarith
  have hR_ge : 1 ≤ R := le_trans hxB (le_max_left _ _)
  have hQR : Q ≤ R := le_max_right _ _
  have hxBR : xBound ≤ R := le_max_left _ _
  have hinv_ε : 1 / ε ≤ R := by
    have : 1 / ε ≤ Q := by dsimp [Q]; rw [div_le_div_iff₀ hε (mul_pos hxMin hε)]; nlinarith
    exact this.trans hQR
  have hlog2_pos : 0 < Real.log 2 := Real.log_pos (by norm_num)
  have hlog8_gt : 1 < Real.log (8 / ε) := by
    have h8 : Real.exp 1 < 8 / ε := by
      have : (8 : ℝ) ≤ 8 / ε := by rw [le_div_iff₀ hε]; linarith
      linarith [exp_one_le_four]
    have := Real.log_lt_log (Real.exp_pos 1) h8
    rwa [Real.log_exp] at this
  have hclamp : softplusInvClamp xMin ε = Real.log (8 / ε) + 2 :=
    max_eq_right (by linarith)
  have hyMin_abs : |softplusInv xMin| ≤ Q := by
    have hlo : Real.log xMin ≤ softplusInv xMin := by
      unfold softplusInv
      exact Real.log_le_log hxMin (by linarith [Real.add_one_le_exp xMin])
    have hhi : softplusInv xMin < xMin := softplusInv_lt_self hxMin
    have hneg : -Real.log xMin ≤ Q := by
      rw [← Real.log_inv]
      have h1 : Real.log xMin⁻¹ ≤ xMin⁻¹ - 1 := Real.log_le_sub_one_of_pos (inv_pos.mpr hxMin)
      have h2 : xMin⁻¹ ≤ Q := by
        dsimp [Q]; rw [inv_eq_one_div, div_le_div_iff₀ hxMin (mul_pos hxMin hε)]; nlinarith
      linarith
    rw [abs_le]
    exact ⟨by linarith, by linarith⟩
  have hyMax_abs : |softplusInvClamp xMin ε| ≤ 9 * Q := by
    rw [hclamp, abs_of_pos (by linarith)]
    have h1 : Real.log (8 / ε) ≤ 8 / ε - 1 := Real.log_le_sub_one_of_pos (by positivity)
    have h2 : 8 / ε ≤ 8 * Q := by
      dsimp [Q]; rw [div_le_iff₀ hε]; field_simp [hxMin.ne', hε.ne']; nlinarith
    linarith
  have hBSw_le :
      max 1 (xBound + |softplusInv xMin| + |softplusInvClamp xMin ε| + 2) ≤ 13 * R := by
    refine max_le (by linarith) ?_
    linarith
  set BSw : ℝ := max 1 (xBound + |softplusInv xMin| + |softplusInvClamp xMin ε| + 2)
  have hBSw_pos : 0 < BSw := lt_of_lt_of_le zero_lt_one (le_max_left _ _)
  have harg : 2 * BSw ^ 2 / ε ≤ 338 * R ^ 3 := by
    have hB2 : BSw ^ 2 ≤ (13 * R) ^ 2 := sq_le_sq' (by linarith) hBSw_le
    calc 2 * BSw ^ 2 / ε = (2 * BSw ^ 2) * (1 / ε) := by ring
      _ ≤ (2 * (13 * R) ^ 2) * R :=
            mul_le_mul (by linarith) hinv_ε (by positivity) (by positivity)
      _ = 338 * R ^ 3 := by ring
  have h1 : softplusInvSwitchProdDepth xMin xBound ε ≤ Nat.clog 2 ⌈338 * R ^ 3⌉₊ :=
    (clog_four_le_clog_two _).trans (Nat.clog_mono_right 2 (Nat.ceil_mono harg))
  have hcast : (softplusInvSwitchProdDepth xMin xBound ε : ℝ) ≤ (Nat.clog 2 ⌈338 * R ^ 3⌉₊ : ℝ) :=
    Nat.cast_le.mpr h1
  have hcl := clog_two_ceil_le (x := 338 * R ^ 3) (by
    have : (1 : ℝ) ≤ R ^ 3 := one_le_pow₀ hR_ge
    linarith)
  have hlog_le : Real.log (2 * (338 * R ^ 3)) ≤ 3 * Real.log (9 * R) := by
    have hpow : 2 * (338 * R ^ 3) ≤ (9 * R) ^ 3 := by
      have : (0 : ℝ) < R ^ 3 := by positivity
      rw [mul_pow]
      linarith
    calc Real.log (2 * (338 * R ^ 3)) ≤ Real.log ((9 * R) ^ 3) :=
          Real.log_le_log (by positivity) hpow
      _ = 3 * Real.log (9 * R) := by rw [Real.log_pow]; norm_num
  have hdiv_le : Real.log (2 * (338 * R ^ 3)) / Real.log 2 ≤ 3 * Real.log (9 * R) / Real.log 2 :=
    div_le_div_of_nonneg_right hlog_le hlog2_pos.le
  linarith

/-- Explicit `O(log²(max xBound (1 / (xMin * ε))))` depth bound for `softplusInvNet`. -/
theorem softplusInvNet_depth_le {xMin xBound ε : ℝ} (hxMin : 0 < xMin) (hxMin1 : xMin ≤ 1)
    (hxB : 1 ≤ xBound) (hε : 0 < ε) (hε1 : ε ≤ 1) :
    let R := max xBound (1 / (xMin * ε))
    let L := Real.log (12 * R) / Real.log 2 + 1
    ((softplusInvNet xMin xBound ε).depth : ℝ) ≤ 10 * L ^ 2 + 16 * L + 2 := by
  intro R L
  set Q : ℝ := 1 / (xMin * ε)
  have hQ_ge : 1 ≤ Q := by dsimp [Q]; rw [one_le_div (mul_pos hxMin hε)]; nlinarith
  have hQR : Q ≤ R := le_max_right _ _
  have hR_ge : 1 ≤ R := hQ_ge.trans hQR
  have hlog2_pos : 0 < Real.log 2 := Real.log_pos (by norm_num)
  have hL_ge : 1 ≤ L := by
    have : 0 ≤ Real.log (12 * R) := Real.log_nonneg (by linarith)
    dsimp [L]
    linarith [div_nonneg this hlog2_pos.le]
  have hcore := softplusInvCore_params_le hxMin hxMin1 hε hε1
  have hsw := softplusInvSwitchProdDepth_le hxMin hxMin1 hxB hε hε1
  dsimp only at hcore hsw
  have hlog12 : Real.log (12 * Q) / Real.log 2 ≤ Real.log (12 * R) / Real.log 2 :=
    div_le_div_of_nonneg_right (Real.log_le_log (by positivity) (by linarith)) hlog2_pos.le
  have hlog8 : Real.log (8 * Q) / Real.log 2 ≤ Real.log (12 * R) / Real.log 2 :=
    div_le_div_of_nonneg_right (Real.log_le_log (by positivity) (by linarith)) hlog2_pos.le
  have hlog9 : Real.log (9 * R) / Real.log 2 ≤ Real.log (12 * R) / Real.log 2 :=
    div_le_div_of_nonneg_right (Real.log_le_log (by positivity) (by linarith)) hlog2_pos.le
  have hT : (softplusInvBisectSteps xMin ε : ℝ) ≤ 2 * L := by
    have h1 : (softplusInvBisectSteps xMin ε : ℝ) ≤ 2 * Real.log (12 * Q) / Real.log 2 + 1 :=
      hcore.1
    have h2 : 2 * Real.log (12 * Q) / Real.log 2 = 2 * (Real.log (12 * Q) / Real.log 2) := by ring
    dsimp [L]; linarith [h1, h2, hlog12]
  have hk : (softplusInvProdDepth xMin ε : ℝ) ≤ 5 * L := by
    have h1 : (softplusInvProdDepth xMin ε : ℝ) ≤ 5 * Real.log (8 * Q) / Real.log 2 + 1 :=
      hcore.2
    have h2 : 5 * Real.log (8 * Q) / Real.log 2 = 5 * (Real.log (8 * Q) / Real.log 2) := by ring
    dsimp [L]; linarith [h1, h2, hlog8]
  have hkSw : (softplusInvSwitchProdDepth xMin xBound ε : ℝ) ≤ 3 * L := by
    have h1 : (softplusInvSwitchProdDepth xMin xBound ε : ℝ) ≤
        3 * Real.log (9 * R) / Real.log 2 + 1 := hsw
    have h2 : 3 * Real.log (9 * R) / Real.log 2 = 3 * (Real.log (9 * R) / Real.log 2) := by ring
    dsimp [L]; linarith [h1, h2, hlog9]
  rw [softplusInvNet_depth]
  push_cast
  have hT_nn : 0 ≤ (softplusInvBisectSteps xMin ε : ℝ) := Nat.cast_nonneg _
  have hk_nn : 0 ≤ (softplusInvProdDepth xMin ε : ℝ) := Nat.cast_nonneg _
  nlinarith only [hT, hk, hkSw, hT_nn, hk_nn, hL_ge]

/-- Explicit `O(log²(max xBound (1 / (xMin * ε))))` neuron-count bound for `softplusInvNet`. -/
theorem softplusInvNet_numNeurons_le {xMin xBound ε : ℝ} (hxMin : 0 < xMin) (hxMin1 : xMin ≤ 1)
    (hxB : 1 ≤ xBound) (hε : 0 < ε) (hε1 : ε ≤ 1) :
    let R := max xBound (1 / (xMin * ε))
    let L := Real.log (12 * R) / Real.log 2 + 1
    ((softplusInvNet xMin xBound ε).numNeurons : ℝ) ≤ 180 * L ^ 2 + 69 * L + 11 := by
  intro R L
  set Q : ℝ := 1 / (xMin * ε)
  have hQ_ge : 1 ≤ Q := by dsimp [Q]; rw [one_le_div (mul_pos hxMin hε)]; nlinarith
  have hQR : Q ≤ R := le_max_right _ _
  have hR_ge : 1 ≤ R := hQ_ge.trans hQR
  have hlog2_pos : 0 < Real.log 2 := Real.log_pos (by norm_num)
  have hL_ge : 1 ≤ L := by
    have : 0 ≤ Real.log (12 * R) := Real.log_nonneg (by linarith)
    dsimp [L]
    linarith [div_nonneg this hlog2_pos.le]
  have hcore := softplusInvCore_params_le hxMin hxMin1 hε hε1
  have hsw := softplusInvSwitchProdDepth_le hxMin hxMin1 hxB hε hε1
  dsimp only at hcore hsw
  have hlog12 : Real.log (12 * Q) / Real.log 2 ≤ Real.log (12 * R) / Real.log 2 :=
    div_le_div_of_nonneg_right (Real.log_le_log (by positivity) (by linarith)) hlog2_pos.le
  have hlog8 : Real.log (8 * Q) / Real.log 2 ≤ Real.log (12 * R) / Real.log 2 :=
    div_le_div_of_nonneg_right (Real.log_le_log (by positivity) (by linarith)) hlog2_pos.le
  have hlog9 : Real.log (9 * R) / Real.log 2 ≤ Real.log (12 * R) / Real.log 2 :=
    div_le_div_of_nonneg_right (Real.log_le_log (by positivity) (by linarith)) hlog2_pos.le
  have hT : (softplusInvBisectSteps xMin ε : ℝ) ≤ 2 * L := by
    have h1 : (softplusInvBisectSteps xMin ε : ℝ) ≤ 2 * Real.log (12 * Q) / Real.log 2 + 1 :=
      hcore.1
    have h2 : 2 * Real.log (12 * Q) / Real.log 2 = 2 * (Real.log (12 * Q) / Real.log 2) := by ring
    dsimp [L]; linarith [h1, h2, hlog12]
  have hk : (softplusInvProdDepth xMin ε : ℝ) ≤ 5 * L := by
    have h1 : (softplusInvProdDepth xMin ε : ℝ) ≤ 5 * Real.log (8 * Q) / Real.log 2 + 1 :=
      hcore.2
    have h2 : 5 * Real.log (8 * Q) / Real.log 2 = 5 * (Real.log (8 * Q) / Real.log 2) := by ring
    dsimp [L]; linarith [h1, h2, hlog8]
  have hkSw : (softplusInvSwitchProdDepth xMin xBound ε : ℝ) ≤ 3 * L := by
    have h1 : (softplusInvSwitchProdDepth xMin xBound ε : ℝ) ≤
        3 * Real.log (9 * R) / Real.log 2 + 1 := hsw
    have h2 : 3 * Real.log (9 * R) / Real.log 2 = 3 * (Real.log (9 * R) / Real.log 2) := by ring
    dsimp [L]; linarith [h1, h2, hlog9]
  rw [softplusInvNet_numNeurons]
  push_cast
  have hT_nn : 0 ≤ (softplusInvBisectSteps xMin ε : ℝ) := Nat.cast_nonneg _
  have hk_nn : 0 ≤ (softplusInvProdDepth xMin ε : ℝ) := Nat.cast_nonneg _
  nlinarith only [hT, hk, hkSw, hT_nn, hk_nn, hL_ge]


end NTC
end RigorousNN
