/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
import Mathlib.Analysis.Calculus.Deriv.Basic
import Mathlib.Analysis.SpecialFunctions.ExpDeriv
import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Analysis.SpecialFunctions.Sigmoid
import Mathlib.Analysis.SpecialFunctions.Sqrt
import Mathlib.Analysis.SpecialFunctions.Trigonometric.Basic

/-!
# Activation functions and normalization maps

The standard nonlinearities of deep-learning libraries (`torch.nn.functional`, `jax.nn`,
`flax.linen`), with the facts needed to reason about networks built from them.

## Pointwise activations

* `RigorousNN.NN.relu` — rectified linear unit `max t 0`; `RigorousNN.NN.ramp` is the
  sigmoidal ramp `relu t - relu (t - 1)`.
* `RigorousNN.NN.IsSigmoidal` — sigmoidal limit conditions at `-∞` and `+∞`.
* `RigorousNN.NN.leakyRelu` — `max t 0 + α · min t 0`; a difference of two ReLUs
  (`leakyRelu_eq_relu`).
* `Real.sigmoid` — the logistic function of Mathlib; it is sigmoidal in the sense of
  Cybenko (`isSigmoidal_sigmoid`).
* `Real.tanh` — continuous (`continuous_tanh`), and `(1 + tanh) / 2` is sigmoidal.
* `RigorousNN.NN.softplus` — `log (1 + exp t)`; it lies between `relu` and
  `relu + log 2` (`relu_le_softplus`, `softplus_le_relu_add_log_two`).
* `RigorousNN.NN.silu` — SiLU / Swish `t · sigmoid t`; approximates `relu` within `e⁻¹`
  and satisfies `silu t - silu (-t) = t`.
* `RigorousNN.NN.elu` — exponential linear unit; continuous, bounded below by `-α`, and
  differentiable with derivative `1` at `0` when `α = 1`.
* `RigorousNN.NN.hardSigmoid`, `RigorousNN.NN.hardSwish` — piecewise-linear/quadratic
  approximations saturating outside `[-3, 3]`.
* `RigorousNN.NN.geluTanh` — tanh-approximated GELU; satisfies `geluTanh t - geluTanh (-t) = t`.

## Vector maps

* `RigorousNN.NN.softmax`, `RigorousNN.NN.logSoftmax` — positive entries summing to one
  and their logarithms, both invariant under adding a constant to all logits.
* `RigorousNN.NN.glu`, `RigorousNN.NN.swiglu`, `RigorousNN.NN.geglu`, `RigorousNN.NN.reglu` —
  gated linear units `(u, v) ↦ u ⊙ σ(v)`.
* `RigorousNN.NN.layerNorm` — layer normalization with gain `γ`, bias `β` and stabilizer
  `ε`; invariant under constant shifts, scale-invariant at `ε = 0`, continuous for `ε > 0`.
* `RigorousNN.NN.rmsNorm` — root-mean-square normalization; odd, positive-scale invariant at
  `ε = 0`, unit-RMS bounded, and strictly injective with explicit inverse `rmsNormInv` for
  `ε > 0` and nonzero gain.
* `RigorousNN.NN.groupNorm`, `RigorousNN.NN.batchNormTrain` — group and batch normalization.
-/

open scoped BigOperators

namespace RigorousNN
namespace NN

/-! ## Pointwise activations -/

/-- An activation function `σ : ℝ → ℝ` is sigmoidal if it tends to `0` at `-∞`
and to `1` at `+∞`. -/
def IsSigmoidal (σ : ℝ → ℝ) : Prop :=
  Filter.Tendsto σ Filter.atBot (nhds 0) ∧ Filter.Tendsto σ Filter.atTop (nhds 1)

/-- The rectified linear unit `ReLU(t) = max(t, 0)` (`torch.nn.ReLU`). -/
def relu (t : ℝ) : ℝ := max t 0

/-- The piecewise-linear sigmoidal ramp `ramp(t) = ReLU(t) - ReLU(t - 1)`. -/
def ramp (t : ℝ) : ℝ := relu t - relu (t - 1)

/-- `relu t = t` for `t ≥ 0`. -/
lemma relu_of_nonneg {t : ℝ} (ht : 0 ≤ t) : relu t = t :=
  max_eq_left ht

/-- `relu t = 0` for `t ≤ 0`. -/
lemma relu_of_nonpos {t : ℝ} (ht : t ≤ 0) : relu t = 0 :=
  max_eq_right ht

/-- The odd part of `relu` is the identity: `relu t - relu (-t) = t`. -/
lemma relu_sub_relu_neg (t : ℝ) : relu t - relu (-t) = t := by
  rcases le_total 0 t with ht | ht
  · rw [relu_of_nonneg ht, relu_of_nonpos (neg_nonpos.mpr ht), sub_zero]
  · rw [relu_of_nonpos ht, relu_of_nonneg (neg_nonneg.mpr ht), zero_sub, neg_neg]

/-- `b + relu (a - b) = max a b`. -/
lemma add_relu_sub_eq_max (a b : ℝ) : b + relu (a - b) = max a b := by
  rw [relu, ← max_add_add_left, add_sub_cancel, add_zero]

/-- `ramp t = t` for `t ∈ [0, 1]`. -/
lemma ramp_of_mem_Icc {t : ℝ} (h0 : 0 ≤ t) (h1 : t ≤ 1) : ramp t = t := by
  rw [ramp, relu_of_nonneg h0, relu_of_nonpos (sub_nonpos.mpr h1), sub_zero]

lemma continuous_relu : Continuous relu :=
  continuous_id.max continuous_const

lemma continuous_ramp : Continuous ramp :=
  continuous_relu.sub (continuous_relu.comp (continuous_id.sub continuous_const))

lemma ramp_eq_zero_of_le_zero {t : ℝ} (ht : t ≤ 0) : ramp t = 0 := by
  have ht1 : t - 1 ≤ 0 := by linarith
  simp [ramp, relu, max_eq_right ht, max_eq_right ht1]

lemma ramp_eq_one_of_one_le {t : ℝ} (ht : 1 ≤ t) : ramp t = 1 := by
  have ht0 : 0 ≤ t := by linarith
  have ht1 : 0 ≤ t - 1 := by linarith
  simp [ramp, relu, max_eq_left ht0, max_eq_left ht1]

/-- The ramp activation `ReLU(t) - ReLU(t - 1)` is sigmoidal. -/
theorem isSigmoidal_ramp : IsSigmoidal ramp := by
  constructor
  · refine tendsto_const_nhds.congr' ?_
    filter_upwards [Filter.eventually_le_atBot (0 : ℝ)] with t ht
    exact (ramp_eq_zero_of_le_zero ht).symm
  · refine tendsto_const_nhds.congr' ?_
    filter_upwards [Filter.eventually_ge_atTop (1 : ℝ)] with t ht
    exact (ramp_eq_one_of_one_le ht).symm

/-- Leaky rectified linear unit with negative slope `α` (`torch.nn.LeakyReLU`). -/
def leakyRelu (α t : ℝ) : ℝ := max t 0 + α * min t 0

lemma leakyRelu_of_nonneg (α : ℝ) {t : ℝ} (ht : 0 ≤ t) : leakyRelu α t = t := by
  simp [leakyRelu, max_eq_left ht, min_eq_right ht]

lemma leakyRelu_of_nonpos (α : ℝ) {t : ℝ} (ht : t ≤ 0) : leakyRelu α t = α * t := by
  simp [leakyRelu, max_eq_right ht, min_eq_left ht]

/-- A leaky ReLU is a difference of two ReLUs, so leaky-ReLU networks are ReLU networks
of twice the width. -/
lemma leakyRelu_eq_relu (α t : ℝ) : leakyRelu α t = relu t - α * relu (-t) := by
  rcases le_total 0 t with ht | ht
  · rw [leakyRelu_of_nonneg α ht]
    simp [relu, max_eq_left ht, max_eq_right (neg_nonpos.mpr ht)]
  · rw [leakyRelu_of_nonpos α ht]
    simp [relu, max_eq_right ht, max_eq_left (neg_nonneg.mpr ht)]

/-- With slope `0` the leaky ReLU is the ReLU. -/
lemma leakyRelu_zero (t : ℝ) : leakyRelu 0 t = relu t := by
  simp [leakyRelu, relu]

lemma continuous_leakyRelu (α : ℝ) : Continuous (leakyRelu α) :=
  (continuous_id.max continuous_const).add
    (continuous_const.mul (continuous_id.min continuous_const))

/-- The logistic function is sigmoidal, so Cybenko's theorem applies to it. -/
theorem isSigmoidal_sigmoid : IsSigmoidal Real.sigmoid :=
  ⟨Real.tendsto_sigmoid_atBot, Real.tendsto_sigmoid_atTop⟩

lemma continuous_tanh : Continuous Real.tanh := by
  have h : Real.tanh = fun t => Real.sinh t / Real.cosh t :=
    funext Real.tanh_eq_sinh_div_cosh
  rw [h]
  exact Real.continuous_sinh.div Real.continuous_cosh fun t => (Real.cosh_pos t).ne'

/-- The hyperbolic tangent is an affine reparametrization of the logistic function. -/
lemma tanh_eq_sigmoid (t : ℝ) : Real.tanh t = 2 * Real.sigmoid (2 * t) - 1 := by
  rw [Real.tanh_eq_sinh_div_cosh, Real.sinh_eq, Real.cosh_eq, Real.sigmoid_def]
  have h2 : Real.exp (-(2 * t)) = Real.exp (-t) * Real.exp (-t) := by
    rw [← Real.exp_add]
    ring_nf
  have h1 : Real.exp t * Real.exp (-t) = 1 := by
    rw [← Real.exp_add, add_neg_cancel, Real.exp_zero]
  have hp : 0 < Real.exp t := Real.exp_pos t
  have hn : 0 < Real.exp (-t) := Real.exp_pos (-t)
  rw [h2]
  have hden : (1 + Real.exp (-t) * Real.exp (-t)) =
      Real.exp (-t) * (Real.exp t + Real.exp (-t)) := by
    rw [mul_add, mul_comm (Real.exp (-t)) (Real.exp t), h1]
  rw [hden]
  field_simp
  nlinarith [h1]

/-- The rescaled hyperbolic tangent `(1 + tanh t) / 2` is sigmoidal. -/
theorem isSigmoidal_tanh : IsSigmoidal fun t => (1 + Real.tanh t) / 2 := by
  have h : (fun t => (1 + Real.tanh t) / 2) = fun t => Real.sigmoid (2 * t) := by
    funext t
    rw [tanh_eq_sigmoid]
    ring
  rw [h]
  constructor
  · exact Real.tendsto_sigmoid_atBot.comp
      (Filter.Tendsto.const_mul_atBot (by norm_num : (0 : ℝ) < 2) Filter.tendsto_id)
  · exact Real.tendsto_sigmoid_atTop.comp
      (Filter.Tendsto.const_mul_atTop (by norm_num : (0 : ℝ) < 2) Filter.tendsto_id)

/-- The softplus function `log (1 + exp t)` (`torch.nn.Softplus`, `jax.nn.softplus`). -/
noncomputable def softplus (t : ℝ) : ℝ := Real.log (1 + Real.exp t)

lemma continuous_softplus : Continuous softplus :=
  (continuous_const.add Real.continuous_exp).log fun t =>
    (add_pos one_pos (Real.exp_pos t)).ne'

/-- Softplus dominates the ReLU. -/
lemma relu_le_softplus (t : ℝ) : relu t ≤ softplus t := by
  have hpos : (0 : ℝ) < Real.exp t := Real.exp_pos t
  refine max_le ?_ ?_
  · calc t = Real.log (Real.exp t) := (Real.log_exp t).symm
      _ ≤ Real.log (1 + Real.exp t) := Real.log_le_log hpos (by linarith)
  · calc (0 : ℝ) = Real.log 1 := Real.log_one.symm
      _ ≤ Real.log (1 + Real.exp t) := Real.log_le_log one_pos (by linarith)

/-- Softplus exceeds the ReLU by at most `log 2`, uniformly on the real line. -/
lemma softplus_le_relu_add_log_two (t : ℝ) : softplus t ≤ relu t + Real.log 2 := by
  have hpos : (0 : ℝ) < Real.exp t := Real.exp_pos t
  have h1 : (1 : ℝ) ≤ Real.exp (relu t) := by
    rw [← Real.exp_zero]
    exact Real.exp_le_exp.mpr (le_max_right t 0)
  have h2 : Real.exp t ≤ Real.exp (relu t) := Real.exp_le_exp.mpr (le_max_left t 0)
  calc softplus t = Real.log (1 + Real.exp t) := rfl
    _ ≤ Real.log (Real.exp (relu t) * 2) := Real.log_le_log (by linarith) (by linarith)
    _ = relu t + Real.log 2 := by
        rw [Real.log_mul (Real.exp_pos _).ne' (by norm_num), Real.log_exp]

/-- Softplus approximates the ReLU uniformly within `log 2`. -/
theorem abs_softplus_sub_relu_le (t : ℝ) : |softplus t - relu t| ≤ Real.log 2 := by
  rw [abs_le]
  have h1 := relu_le_softplus t
  have h2 := softplus_le_relu_add_log_two t
  have h3 : 0 ≤ Real.log 2 := Real.log_nonneg (by norm_num)
  constructor <;> linarith

/-! ## Softmax -/

/-- The softmax map `x ↦ exp (x j) / ∑ i, exp (x i)`. -/
noncomputable def softmax {n : ℕ} (x : Fin n → ℝ) : Fin n → ℝ :=
  fun j => Real.exp (x j) / ∑ i : Fin n, Real.exp (x i)

lemma softmax_denom_pos {n : ℕ} (x : Fin n → ℝ) (j : Fin n) :
    0 < ∑ i : Fin n, Real.exp (x i) :=
  Finset.sum_pos (fun i _ => Real.exp_pos (x i)) ⟨j, Finset.mem_univ j⟩

lemma softmax_pos {n : ℕ} (x : Fin n → ℝ) (j : Fin n) : 0 < softmax x j :=
  div_pos (Real.exp_pos _) (softmax_denom_pos x j)

/-- Softmax outputs sum to one. -/
lemma softmax_sum {n : ℕ} [NeZero n] (x : Fin n → ℝ) : ∑ j : Fin n, softmax x j = 1 := by
  unfold softmax
  rw [← Finset.sum_div]
  exact div_self (softmax_denom_pos x 0).ne'

lemma softmax_le_one {n : ℕ} (x : Fin n → ℝ) (j : Fin n) : softmax x j ≤ 1 := by
  unfold softmax
  rw [div_le_one (softmax_denom_pos x j)]
  exact Finset.single_le_sum (f := fun i => Real.exp (x i))
    (fun i _ => (Real.exp_pos (x i)).le) (Finset.mem_univ j)

/-- Softmax is invariant under adding the same constant to every logit. -/
lemma softmax_add_const {n : ℕ} (x : Fin n → ℝ) (c : ℝ) :
    softmax (fun i => x i + c) = softmax x := by
  funext j
  unfold softmax
  simp only [Real.exp_add]
  rw [← Finset.sum_mul, mul_div_mul_right _ _ (Real.exp_pos c).ne']

/-- Two-class softmax is the logistic function of the logit difference. -/
lemma softmax_two (a b : ℝ) : softmax ![a, b] 0 = Real.sigmoid (a - b) := by
  unfold softmax
  rw [Fin.sum_univ_two, Real.sigmoid_def]
  simp only [Matrix.cons_val_zero, Matrix.cons_val_one]
  have hb : Real.exp (-(a - b)) = Real.exp b / Real.exp a := by
    rw [← Real.exp_sub]
    ring_nf
  have ha : 0 < Real.exp a := Real.exp_pos a
  rw [hb]
  field_simp

lemma continuous_softmax {n : ℕ} : Continuous (softmax (n := n)) := by
  refine continuous_pi fun j => ?_
  unfold softmax
  exact Continuous.div (Real.continuous_exp.comp (continuous_apply j))
    (continuous_finsetSum _ fun i _ => Real.continuous_exp.comp (continuous_apply i))
    fun x => (softmax_denom_pos x j).ne'

/-! ## Layer normalization -/

/-- The mean of the entries of a vector. -/
noncomputable def mean {n : ℕ} (x : Fin n → ℝ) : ℝ := (∑ i : Fin n, x i) / (n : ℝ)

/-- The (biased) variance of the entries of a vector. -/
noncomputable def variance {n : ℕ} (x : Fin n → ℝ) : ℝ :=
  (∑ i : Fin n, (x i - mean x) ^ 2) / (n : ℝ)

lemma variance_nonneg {n : ℕ} (x : Fin n → ℝ) : 0 ≤ variance x :=
  div_nonneg (Finset.sum_nonneg fun _ _ => sq_nonneg _) (Nat.cast_nonneg n)

lemma mean_add_const {n : ℕ} [NeZero n] (x : Fin n → ℝ) (c : ℝ) :
    mean (fun i => x i + c) = mean x + c := by
  have hn : (n : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr (NeZero.ne n)
  unfold mean
  rw [Finset.sum_add_distrib, Finset.sum_const, Finset.card_univ, Fintype.card_fin,
    nsmul_eq_mul]
  field_simp

lemma variance_add_const {n : ℕ} [NeZero n] (x : Fin n → ℝ) (c : ℝ) :
    variance (fun i => x i + c) = variance x := by
  unfold variance
  rw [mean_add_const]
  congr 1
  exact Finset.sum_congr rfl fun i _ => by ring

/-- Layer normalization (`torch.nn.LayerNorm`, `flax.linen.LayerNorm`): subtract the mean,
divide by `sqrt (variance + ε)`, then apply the gain `γ` and bias `β` entrywise. -/
noncomputable def layerNorm {n : ℕ} (γ β : Fin n → ℝ) (ε : ℝ) (x : Fin n → ℝ) : Fin n → ℝ :=
  fun j => γ j * ((x j - mean x) / Real.sqrt (variance x + ε)) + β j

/-- Layer normalization is invariant under adding the same constant to every input. -/
lemma layerNorm_add_const {n : ℕ} (γ β : Fin n → ℝ) (ε : ℝ) (x : Fin n → ℝ) (c : ℝ) :
    layerNorm γ β ε (fun i => x i + c) = layerNorm γ β ε x := by
  funext j
  have : NeZero n := ⟨fun h => (h ▸ j).elim0⟩
  unfold layerNorm
  rw [mean_add_const, variance_add_const]
  congr 3
  ring

lemma continuous_mean {n : ℕ} : Continuous (mean (n := n)) :=
  (continuous_finsetSum _ fun i _ => continuous_apply i).div_const _

lemma continuous_variance {n : ℕ} : Continuous (variance (n := n)) :=
  (continuous_finsetSum _ fun i _ =>
    ((continuous_apply i).sub continuous_mean).pow 2).div_const _

/-- Layer normalization is continuous as soon as the stabilizer `ε` is positive. -/
lemma continuous_layerNorm {n : ℕ} (γ β : Fin n → ℝ) {ε : ℝ} (hε : 0 < ε) :
    Continuous (layerNorm γ β ε) := by
  refine continuous_pi fun j => ?_
  unfold layerNorm
  refine (continuous_const.mul (Continuous.div ((continuous_apply j).sub continuous_mean)
    (Real.continuous_sqrt.comp (continuous_variance.add continuous_const)) fun x => ?_)).add
    continuous_const
  have hv := variance_nonneg x
  exact (Real.sqrt_pos.mpr (show 0 < variance x + ε by linarith)).ne'

/-- With zero stabilizer, layer normalization is invariant under positive rescaling. -/
lemma layerNorm_smul_pos {n : ℕ} (γ β : Fin n → ℝ) {c : ℝ} (hc : 0 < c) (x : Fin n → ℝ) :
    layerNorm γ β 0 (fun i => c * x i) = layerNorm γ β 0 x := by
  funext j
  have hmean : mean (fun i => c * x i) = c * mean x := by
    unfold mean
    rw [← Finset.mul_sum, mul_div_assoc]
  have hvar : variance (fun i => c * x i) = c ^ 2 * variance x := by
    unfold variance
    rw [hmean]
    have hsum : ∑ i : Fin n, (c * x i - c * mean x) ^ 2 =
        c ^ 2 * ∑ i : Fin n, (x i - mean x) ^ 2 := by
      rw [Finset.mul_sum]
      exact Finset.sum_congr rfl fun i _ => by ring
    rw [hsum, mul_div_assoc]
  unfold layerNorm
  rw [hmean, hvar, add_zero, add_zero, Real.sqrt_mul (sq_nonneg c), Real.sqrt_sq hc.le]
  have hsub : c * x j - c * mean x = c * (x j - mean x) := by ring
  rw [hsub, mul_div_mul_left _ _ hc.ne']

/-! ## Modern pointwise activations -/

/-- The SiLU / Swish activation `t · sigmoid t` (`torch.nn.SiLU`, `flax.linen.silu`). -/
noncomputable def silu (t : ℝ) : ℝ := t * Real.sigmoid t

@[simp] lemma silu_zero : silu 0 = 0 := by simp [silu]

lemma continuous_silu : Continuous silu :=
  continuous_id.mul _root_.continuous_sigmoid

/-- The odd part of `silu` is the identity: `silu t - silu (-t) = t`. -/
lemma silu_sub_silu_neg (t : ℝ) : silu t - silu (-t) = t := by
  unfold silu
  rw [Real.sigmoid_neg]
  ring

/-- SiLU approximates ReLU uniformly within `e⁻¹` on the entire real line. -/
theorem abs_silu_sub_relu_le (t : ℝ) : |silu t - relu t| ≤ Real.exp (-1) := by
  have haux : ∀ u : ℝ, 0 ≤ u → u / (1 + Real.exp u) ≤ Real.exp (-1) := by
    intro u hu
    have hle : u ≤ Real.exp (u - 1) := by linarith [Real.add_one_le_exp (u - 1)]
    have hpos : 0 < 1 + Real.exp u := add_pos one_pos (Real.exp_pos u)
    rw [div_le_iff₀ hpos]
    calc u ≤ Real.exp (u - 1) := hle
      _ = Real.exp (-1) * Real.exp u := by rw [← Real.exp_add]; congr 1; ring
      _ ≤ Real.exp (-1) * (1 + Real.exp u) := by
          have : 0 ≤ Real.exp (-1) := (Real.exp_pos _).le
          nlinarith
  rcases le_total 0 t with ht | ht
  · have hrelu : relu t = t := max_eq_left ht
    have hdiff : relu t - silu t = t / (1 + Real.exp t) := by
      rw [hrelu, silu, Real.sigmoid_def]
      have h1 : Real.exp t * Real.exp (-t) = 1 := by
        rw [← Real.exp_add, add_neg_cancel, Real.exp_zero]
      have hpos : 0 < Real.exp t := Real.exp_pos t
      have hden : 1 + Real.exp (-t) = (1 + Real.exp t) / Real.exp t := by
        field_simp
        linarith [h1]
      rw [hden]
      field_simp
      ring
    have hnn : 0 ≤ relu t - silu t := by
      rw [hdiff]
      exact div_nonneg ht (add_pos one_pos (Real.exp_pos t)).le
    rw [abs_sub_comm, abs_of_nonneg hnn, hdiff]
    exact haux t ht
  · have hrelu : relu t = 0 := max_eq_right ht
    have hsilu_neg : silu t = -((-t) / (1 + Real.exp (-t))) := by
      rw [silu, Real.sigmoid_def]
      ring
    have hnn : 0 ≤ (-t) / (1 + Real.exp (-t)) :=
      div_nonneg (by linarith) (add_pos one_pos (Real.exp_pos (-t))).le
    rw [hrelu, sub_zero, hsilu_neg, abs_neg, abs_of_nonneg hnn]
    exact haux (-t) (by linarith)

/-- Exponential linear unit with slope `α` (`torch.nn.ELU`, `flax.linen.elu`). -/
noncomputable def elu (α t : ℝ) : ℝ := if 0 ≤ t then t else α * (Real.exp t - 1)

@[simp] lemma elu_zero (α : ℝ) : elu α 0 = 0 := by simp [elu]

lemma continuous_elu (α : ℝ) : Continuous (elu α) := by
  unfold elu
  refine Continuous.if_le continuous_id
    (continuous_const.mul (Real.continuous_exp.sub continuous_const))
    continuous_const continuous_id fun t ht => ?_
  simp [← ht]

lemma neg_le_elu {α : ℝ} (hα : 0 ≤ α) (t : ℝ) : -α ≤ elu α t := by
  unfold elu
  split_ifs with h
  · linarith
  · have := (Real.exp_pos t).le
    nlinarith

/-- For `α = 1`, ELU is differentiable at `0` with derivative `1` (unlike ReLU). -/
theorem hasDerivAt_elu_one_zero : HasDerivAt (elu 1) 1 0 := by
  rw [hasDerivAt_iff_tendsto_slope_zero]
  have hL : Filter.Tendsto (fun t : ℝ => t⁻¹ • (elu 1 (0 + t) - elu 1 0))
      (nhdsWithin 0 (Set.Iio 0)) (nhds 1) := by
    have hexp : HasDerivAt (fun t => Real.exp t - 1) 1 0 := by
      simpa using (Real.hasDerivAt_exp 0).sub_const 1
    have hsub : Set.Iio (0 : ℝ) ⊆ ({0}ᶜ : Set ℝ) := fun _ ht => ne_of_lt ht
    have ht := (hasDerivAt_iff_tendsto_slope_zero.mp hexp).mono_left (nhdsWithin_mono 0 hsub)
    refine ht.congr' ?_
    filter_upwards [self_mem_nhdsWithin] with t ht
    have hlt : ¬ (0 ≤ t) := not_le.mpr ht
    simp [elu, hlt]
  have hR : Filter.Tendsto (fun t : ℝ => t⁻¹ • (elu 1 (0 + t) - elu 1 0))
      (nhdsWithin 0 (Set.Ioi 0)) (nhds 1) := by
    refine tendsto_const_nhds.congr' ?_
    filter_upwards [self_mem_nhdsWithin] with t (ht : 0 < t)
    simp [elu, ht.le, ht.ne']
  have hunion : nhdsWithin (0 : ℝ) {0}ᶜ =
      nhdsWithin 0 (Set.Iio 0) ⊔ nhdsWithin 0 (Set.Ioi 0) := by
    rw [← nhdsWithin_union, Set.Iio_union_Ioi]
  rw [hunion]
  exact hL.sup hR

/-- Hard sigmoid `max 0 (min 1 (t / 6 + 1 / 2))` (`torch.nn.Hardsigmoid`). -/
noncomputable def hardSigmoid (t : ℝ) : ℝ := max 0 (min 1 (t / 6 + 1 / 2))

lemma continuous_hardSigmoid : Continuous hardSigmoid :=
  continuous_const.max (continuous_const.min ((continuous_id.div_const 6).add continuous_const))

lemma hardSigmoid_nonneg (t : ℝ) : 0 ≤ hardSigmoid t := le_max_left _ _

lemma hardSigmoid_le_one (t : ℝ) : hardSigmoid t ≤ 1 :=
  max_le zero_le_one (min_le_left _ _)

lemma hardSigmoid_neg (t : ℝ) : hardSigmoid (-t) = 1 - hardSigmoid t := by
  unfold hardSigmoid
  rcases le_total t (-3) with h1 | h1
  · have a : min 1 (-t / 6 + 1 / 2) = 1 := min_eq_left (by linarith)
    have b : min 1 (t / 6 + 1 / 2) = t / 6 + 1 / 2 := min_eq_right (by linarith)
    rw [a, b, max_eq_right zero_le_one, max_eq_left (by linarith)]
    ring
  · rcases le_total t 3 with h2 | h2
    · have a : min 1 (-t / 6 + 1 / 2) = -t / 6 + 1 / 2 := min_eq_right (by linarith)
      have b : min 1 (t / 6 + 1 / 2) = t / 6 + 1 / 2 := min_eq_right (by linarith)
      rw [a, b, max_eq_right (by linarith), max_eq_right (by linarith)]
      ring
    · have a : min 1 (-t / 6 + 1 / 2) = -t / 6 + 1 / 2 := min_eq_right (by linarith)
      have b : min 1 (t / 6 + 1 / 2) = 1 := min_eq_left (by linarith)
      rw [a, b, max_eq_left (by linarith), max_eq_right zero_le_one]
      ring

/-- Hard swish `t · hardSigmoid t` (`torch.nn.Hardswish`). -/
noncomputable def hardSwish (t : ℝ) : ℝ := t * hardSigmoid t

lemma continuous_hardSwish : Continuous hardSwish :=
  continuous_id.mul continuous_hardSigmoid

lemma hardSwish_of_le_neg_three {t : ℝ} (ht : t ≤ -3) : hardSwish t = 0 := by
  unfold hardSwish hardSigmoid
  have h1 : min 1 (t / 6 + 1 / 2) = t / 6 + 1 / 2 := min_eq_right (by linarith)
  rw [h1, max_eq_left (by linarith), mul_zero]

lemma hardSwish_of_three_le {t : ℝ} (ht : 3 ≤ t) : hardSwish t = t := by
  unfold hardSwish hardSigmoid
  have h1 : min 1 (t / 6 + 1 / 2) = 1 := min_eq_left (by linarith)
  rw [h1, max_eq_right zero_le_one, mul_one]

/-- Tanh-approximated GELU (`torch.nn.GELU(approximate='tanh')`, `flax.linen.gelu`). -/
noncomputable def geluTanh (t : ℝ) : ℝ :=
  (t / 2) * (1 + Real.tanh (Real.sqrt (2 / Real.pi) * (t + 0.044715 * t ^ 3)))

@[simp] lemma geluTanh_zero : geluTanh 0 = 0 := by simp [geluTanh]

lemma continuous_geluTanh : Continuous geluTanh :=
  (continuous_id.div_const 2).mul
    (continuous_const.add (continuous_tanh.comp
      (continuous_const.mul (continuous_id.add (continuous_const.mul (continuous_id.pow 3))))))

/-- The odd part of `geluTanh` is the identity: `geluTanh t - geluTanh (-t) = t`. -/
lemma geluTanh_sub_geluTanh_neg (t : ℝ) : geluTanh t - geluTanh (-t) = t := by
  unfold geluTanh
  have hodd : Real.sqrt (2 / Real.pi) * (-t + 0.044715 * (-t) ^ 3) =
      -(Real.sqrt (2 / Real.pi) * (t + 0.044715 * t ^ 3)) := by ring
  rw [hodd, Real.tanh_neg]
  ring

/-! ## Log-softmax and gated linear units -/

/-- Log-softmax `x_j - log ∑_i exp(x_i)` (`torch.nn.LogSoftmax`, `jax.nn.log_softmax`). -/
noncomputable def logSoftmax {n : ℕ} (x : Fin n → ℝ) : Fin n → ℝ :=
  fun j => x j - Real.log (∑ i : Fin n, Real.exp (x i))

lemma exp_logSoftmax {n : ℕ} (x : Fin n → ℝ) (j : Fin n) :
    Real.exp (logSoftmax x j) = softmax x j := by
  unfold logSoftmax softmax
  rw [Real.exp_sub, Real.exp_log (softmax_denom_pos x j)]

lemma logSoftmax_eq_log_softmax {n : ℕ} (x : Fin n → ℝ) (j : Fin n) :
    logSoftmax x j = Real.log (softmax x j) := by
  rw [← exp_logSoftmax x j, Real.log_exp]

lemma logSoftmax_nonpos {n : ℕ} (x : Fin n → ℝ) (j : Fin n) : logSoftmax x j ≤ 0 := by
  rw [logSoftmax_eq_log_softmax]
  exact Real.log_nonpos (softmax_pos x j).le (softmax_le_one x j)

/-- Log-softmax is invariant under adding a constant to every logit. -/
lemma logSoftmax_add_const {n : ℕ} (x : Fin n → ℝ) (c : ℝ) :
    logSoftmax (fun i => x i + c) = logSoftmax x := by
  funext j
  rw [logSoftmax_eq_log_softmax, softmax_add_const, ← logSoftmax_eq_log_softmax]

lemma continuous_logSoftmax {n : ℕ} : Continuous (logSoftmax (n := n)) := by
  refine continuous_pi fun j => ?_
  have h : (fun x : Fin n → ℝ => logSoftmax x j) = fun x => Real.log (softmax x j) :=
    funext fun x => logSoftmax_eq_log_softmax x j
  rw [h]
  exact ((continuous_apply j).comp continuous_softmax).log fun x => (softmax_pos x j).ne'

/-- Gated linear unit `(u, v) ↦ u ⊙ σ(v)` (`torch.nn.GLU`, `flax.linen.glu`). -/
def glu {n : ℕ} (σ : ℝ → ℝ) (x : Fin (n + n) → ℝ) : Fin n → ℝ :=
  fun j => x (Fin.castAdd n j) * σ (x (Fin.natAdd n j))

/-- SwiGLU gated activation (`σ = silu`). -/
noncomputable def swiglu {n : ℕ} : (Fin (n + n) → ℝ) → (Fin n → ℝ) := glu silu

/-- GeGLU gated activation (`σ = geluTanh`). -/
noncomputable def geglu {n : ℕ} : (Fin (n + n) → ℝ) → (Fin n → ℝ) := glu geluTanh

/-- ReGLU gated activation (`σ = relu`). -/
def reglu {n : ℕ} : (Fin (n + n) → ℝ) → (Fin n → ℝ) := glu relu

lemma continuous_glu {n : ℕ} {σ : ℝ → ℝ} (hσ : Continuous σ) : Continuous (glu (n := n) σ) :=
  continuous_pi fun _ => (continuous_apply _).mul (hσ.comp (continuous_apply _))

/-! ## RMSNorm, GroupNorm, and BatchNorm -/

/-- Mean square `(1 / n) ∑_i x_i²` of a vector. -/
noncomputable def meanSq {n : ℕ} (x : Fin n → ℝ) : ℝ := (∑ i : Fin n, x i ^ 2) / (n : ℝ)

lemma meanSq_nonneg {n : ℕ} (x : Fin n → ℝ) : 0 ≤ meanSq x :=
  div_nonneg (Finset.sum_nonneg fun _ _ => sq_nonneg _) (Nat.cast_nonneg n)

lemma continuous_meanSq {n : ℕ} : Continuous (meanSq (n := n)) :=
  (continuous_finsetSum _ fun i _ => (continuous_apply i).pow 2).div_const _

/-- Root-mean-square normalization (`torch.nn.RMSNorm`, `flax.nnx.RMSNorm`):
`RMSNorm_{γ,ε}(x)_j = γ_j · x_j / √(meanSq(x) + ε)`. -/
noncomputable def rmsNorm {n : ℕ} (γ : Fin n → ℝ) (ε : ℝ) (x : Fin n → ℝ) : Fin n → ℝ :=
  fun j => γ j * (x j / Real.sqrt (meanSq x + ε))

/-- RMS normalization is an odd map. -/
lemma rmsNorm_neg {n : ℕ} (γ : Fin n → ℝ) (ε : ℝ) (x : Fin n → ℝ) :
    rmsNorm γ ε (fun i => -x i) = fun j => -rmsNorm γ ε x j := by
  funext j
  have hms : meanSq (fun i => -x i) = meanSq x := by
    unfold meanSq
    congr 1
    exact Finset.sum_congr rfl fun i _ => neg_sq (x i)
  unfold rmsNorm
  rw [hms]
  ring

/-- With zero stabilizer, RMS normalization is invariant under positive rescaling. -/
lemma rmsNorm_smul_pos {n : ℕ} (γ : Fin n → ℝ) {c : ℝ} (hc : 0 < c) (x : Fin n → ℝ) :
    rmsNorm γ 0 (fun i => c * x i) = rmsNorm γ 0 x := by
  funext j
  have hms : meanSq (fun i => c * x i) = c ^ 2 * meanSq x := by
    unfold meanSq
    have hsum : ∑ i : Fin n, (c * x i) ^ 2 = c ^ 2 * ∑ i : Fin n, x i ^ 2 := by
      rw [Finset.mul_sum]
      exact Finset.sum_congr rfl fun i _ => mul_pow c (x i) 2
    rw [hsum, mul_div_assoc]
  unfold rmsNorm
  rw [hms, add_zero, add_zero, Real.sqrt_mul (sq_nonneg c), Real.sqrt_sq hc.le,
    mul_div_mul_left _ _ hc.ne']

/-- Unit-gain RMS normalization maps every vector into the sphere of radius `√n`. -/
theorem rmsNorm_unit_sum_sq_le {n : ℕ} {ε : ℝ} (hε : 0 ≤ ε) (x : Fin n → ℝ) :
    ∑ j : Fin n, (rmsNorm (fun _ => 1) ε x j) ^ 2 ≤ (n : ℝ) := by
  rcases Nat.eq_zero_or_pos n with rfl | hn
  · simp
  have hn' : (0 : ℝ) < (n : ℝ) := Nat.cast_pos.mpr hn
  have hden : 0 ≤ meanSq x + ε := add_nonneg (meanSq_nonneg x) hε
  have hsum : ∑ j : Fin n, (rmsNorm (fun _ => 1) ε x j) ^ 2 =
      (∑ j : Fin n, x j ^ 2) / (meanSq x + ε) := by
    unfold rmsNorm
    simp only [one_mul, div_pow, Real.sq_sqrt hden]
    rw [← Finset.sum_div]
  rw [hsum]
  by_cases hzero : meanSq x + ε = 0
  · rw [hzero, div_zero]
    exact hn'.le
  · have hpos : 0 < meanSq x + ε := lt_of_le_of_ne hden (Ne.symm hzero)
    rw [div_le_iff₀ hpos]
    have hms : ∑ j : Fin n, x j ^ 2 = (n : ℝ) * meanSq x := by
      unfold meanSq
      exact (mul_div_cancel₀ _ hn'.ne').symm
    rw [hms]
    nlinarith

/-- At `ε = 0`, unit-gain RMS normalization projects every nonzero vector onto the
sphere of radius `√n` exactly. -/
theorem rmsNorm_unit_sum_sq_eq {n : ℕ} {x : Fin n → ℝ} (hx : x ≠ 0) :
    ∑ j : Fin n, (rmsNorm (fun _ => 1) 0 x j) ^ 2 = (n : ℝ) := by
  have hex : ∃ j : Fin n, x j ≠ 0 := by
    by_contra h
    push Not at h
    exact hx (funext h)
  rcases hex with ⟨j₀, hj₀⟩
  have hn : (0 : ℝ) < (n : ℝ) := Nat.cast_pos.mpr (Fin.pos j₀)
  have hsum_pos : 0 < ∑ j : Fin n, x j ^ 2 :=
    Finset.sum_pos' (fun j _ => sq_nonneg (x j)) ⟨j₀, Finset.mem_univ j₀, sq_pos_of_ne_zero hj₀⟩
  have hms_pos : 0 < meanSq x := div_pos hsum_pos hn
  unfold rmsNorm
  simp only [one_mul, add_zero, div_pow, Real.sq_sqrt hms_pos.le]
  rw [← Finset.sum_div]
  unfold meanSq
  field_simp [hn.ne', hsum_pos.ne']

/-- Explicit inverse of `rmsNorm γ ε` on its image when `ε > 0` and all gains `γ j ≠ 0`. -/
noncomputable def rmsNormInv {n : ℕ} (γ : Fin n → ℝ) (ε : ℝ) (y : Fin n → ℝ) : Fin n → ℝ :=
  let u : Fin n → ℝ := fun j => y j / γ j
  fun j => Real.sqrt (ε / (1 - meanSq u)) * u j

/-- For `ε > 0` and everywhere-nonzero gain `γ`, RMS normalization is strictly injective
with explicit left inverse `rmsNormInv γ ε`. -/
theorem rmsNormInv_rmsNorm {n : ℕ} {γ : Fin n → ℝ} (hγ : ∀ j, γ j ≠ 0)
    {ε : ℝ} (hε : 0 < ε) (x : Fin n → ℝ) :
    rmsNormInv γ ε (rmsNorm γ ε x) = x := by
  have hden : 0 < meanSq x + ε := add_pos_of_nonneg_of_pos (meanSq_nonneg x) hε
  have hu : (fun j => rmsNorm γ ε x j / γ j) =
      fun j => x j / Real.sqrt (meanSq x + ε) := by
    funext j
    unfold rmsNorm
    exact mul_div_cancel_left₀ _ (hγ j)
  have hmsu : meanSq (fun j => rmsNorm γ ε x j / γ j) = meanSq x / (meanSq x + ε) := by
    rw [hu]
    have hsum : ∑ i : Fin n, (x i / Real.sqrt (meanSq x + ε)) ^ 2 =
        (∑ i : Fin n, x i ^ 2) / (meanSq x + ε) := by
      simp only [div_pow, Real.sq_sqrt hden.le]
      rw [← Finset.sum_div]
    change (∑ i : Fin n, (x i / Real.sqrt (meanSq x + ε)) ^ 2) / (n : ℝ) =
      meanSq x / (meanSq x + ε)
    rw [hsum, div_div, mul_comm (meanSq x + ε), ← div_div]
    rfl
  have hfrac : ε / (1 - meanSq x / (meanSq x + ε)) = meanSq x + ε := by
    field_simp [hden.ne', hε.ne']
    ring
  funext j
  simp only [rmsNormInv, hmsu, hfrac]
  rw [show rmsNorm γ ε x j / γ j = x j / Real.sqrt (meanSq x + ε) from congrFun hu j]
  exact mul_div_cancel₀ (x j) (Real.sqrt_pos.mpr hden).ne'

/-- RMS normalization is injective whenever `ε > 0` and every gain coordinate is nonzero. -/
theorem rmsNorm_injective {n : ℕ} {γ : Fin n → ℝ} (hγ : ∀ j, γ j ≠ 0)
    {ε : ℝ} (hε : 0 < ε) : Function.Injective (rmsNorm γ ε) :=
  (show Function.LeftInverse (rmsNormInv γ ε) (rmsNorm γ ε) from
    rmsNormInv_rmsNorm hγ hε).injective

/-- RMS normalization is continuous whenever `ε > 0`. -/
lemma continuous_rmsNorm {n : ℕ} (γ : Fin n → ℝ) {ε : ℝ} (hε : 0 < ε) :
    Continuous (rmsNorm γ ε) := by
  refine continuous_pi fun j => ?_
  unfold rmsNorm
  exact continuous_const.mul (Continuous.div (continuous_apply j)
    (Real.continuous_sqrt.comp (continuous_meanSq.add continuous_const)) fun x =>
      (Real.sqrt_pos.mpr (add_pos_of_nonneg_of_pos (meanSq_nonneg x) hε)).ne')

/-- Group normalization (`torch.nn.GroupNorm`, `flax.nnx.GroupNorm`): layer normalization
applied independently to each of `G` channel groups of size `C`. -/
noncomputable def groupNorm {G C : ℕ} (γ β : Fin G → Fin C → ℝ) (ε : ℝ)
    (x : Fin G → Fin C → ℝ) : Fin G → Fin C → ℝ :=
  fun g => layerNorm (γ g) (β g) ε (x g)

lemma groupNorm_one {C : ℕ} (γ β : Fin 1 → Fin C → ℝ) (ε : ℝ) (x : Fin 1 → Fin C → ℝ) :
    groupNorm γ β ε x 0 = layerNorm (γ 0) (β 0) ε (x 0) := rfl

lemma groupNorm_add_const {G C : ℕ} (γ β : Fin G → Fin C → ℝ) (ε : ℝ)
    (x : Fin G → Fin C → ℝ) (c : Fin G → ℝ) :
    groupNorm γ β ε (fun g i => x g i + c g) = groupNorm γ β ε x := by
  funext g
  exact layerNorm_add_const (γ g) (β g) ε (x g) (c g)

lemma continuous_groupNorm {G C : ℕ} (γ β : Fin G → Fin C → ℝ) {ε : ℝ} (hε : 0 < ε) :
    Continuous (groupNorm γ β ε) :=
  continuous_pi fun g => (continuous_layerNorm (γ g) (β g) hε).comp (continuous_apply g)

/-- Batch normalization in training mode (`torch.nn.BatchNorm1d`, `flax.nnx.BatchNorm`):
normalizes each feature channel across a batch of `B` examples. -/
noncomputable def batchNormTrain {B d : ℕ} (γ β : Fin d → ℝ) (ε : ℝ)
    (X : Fin B → Fin d → ℝ) : Fin B → Fin d → ℝ :=
  fun b j => layerNorm (fun _ => γ j) (fun _ => β j) ε (fun b' => X b' j) b

lemma batchNormTrain_add_const {B d : ℕ} (γ β : Fin d → ℝ) (ε : ℝ)
    (X : Fin B → Fin d → ℝ) (c : Fin d → ℝ) :
    batchNormTrain γ β ε (fun b j => X b j + c j) = batchNormTrain γ β ε X := by
  funext b j
  unfold batchNormTrain
  exact congrFun (layerNorm_add_const (fun _ => γ j) (fun _ => β j) ε (fun b' => X b' j) (c j)) b

/-- After batch normalization, the batch mean of channel `j` equals its bias `β j`. -/
theorem batchNormTrain_mean_eq_bias {B d : ℕ} [NeZero B] (γ β : Fin d → ℝ) (ε : ℝ)
    (X : Fin B → Fin d → ℝ) (j : Fin d) :
    mean (fun b => batchNormTrain γ β ε X b j) = β j := by
  have hB : (B : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr (NeZero.ne B)
  have hzero : ∑ b : Fin B, (X b j - mean (fun b' => X b' j)) = 0 := by
    rw [Finset.sum_sub_distrib, Finset.sum_const, Finset.card_univ, Fintype.card_fin,
      nsmul_eq_mul]
    unfold mean
    rw [mul_div_cancel₀ _ hB, sub_self]
  unfold mean batchNormTrain layerNorm
  simp only [Finset.sum_add_distrib, ← Finset.mul_sum, ← Finset.sum_div, hzero, zero_div,
    mul_zero, zero_add, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
  exact mul_div_cancel_left₀ (β j) hB

lemma continuous_batchNormTrain {B d : ℕ} (γ β : Fin d → ℝ) {ε : ℝ} (hε : 0 < ε) :
    Continuous (batchNormTrain (B := B) γ β ε) :=
  continuous_pi fun b => continuous_pi fun j =>
    (continuous_apply b).comp ((continuous_layerNorm _ _ hε).comp
      (continuous_pi fun b' => (continuous_apply j).comp (continuous_apply b')))

end NN
end RigorousNN
