/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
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

## Vector maps

* `RigorousNN.NN.softmax` — positive entries summing to one, invariant under adding a
  constant to all logits.
* `RigorousNN.NN.layerNorm` — layer normalization with gain `γ`, bias `β` and stabilizer
  `ε`; continuous for `ε > 0` and invariant under adding a constant to all inputs.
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

end NN
end RigorousNN
