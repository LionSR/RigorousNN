/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
import Mathlib.Analysis.Calculus.MeanValue
import Mathlib.Analysis.SpecialFunctions.Log.Deriv
import Mathlib.Analysis.SpecialFunctions.Pow.Deriv
import Mathlib.Topology.MetricSpace.Lipschitz
import RigorousNN.NN.Layer

/-!
# Quantitative `ℓ∞` Lipschitz stability calculus for neural-network layers

Sharp `ℓ∞` Lipschitz bounds directly on the native `RigorousNN.NN.Layer` inductive type
and its building-block activations, normalizations, pooling, and dense maps, with no bridge
layers or duplicate definitions.

## Main definitions

* `RigorousNN.NN.layerNormLipConst`, `RigorousNN.NN.rmsNormLipConst` — explicit `ℓ∞`
  Lipschitz constants for `layerNorm` and `rmsNorm` with stabilizer `ε > 0`.
* `RigorousNN.NN.matInfNorm` — matrix `ℓ∞` operator norm `max_j ∑_i |W j i|`.
* `RigorousNN.NN.Layer.HasLip` — structural Lipschitz judgment on `Layer a b`.
* `RigorousNN.NN.Layer.reluLipConst` — structurally recursive `ℓ∞` Lipschitz bound on
  `Layer a b`, certifying ReLU architectures (`Layer.IsReLU`).

## Main results

* `lipschitzWith_relu`, `lipschitzWith_ramp`, `lipschitzWith_leakyRelu`,
  `lipschitzWith_sigmoid`, `lipschitzWith_tanh`, `lipschitzWith_softplus`,
  `lipschitzWith_hardSigmoid` — sharp Lipschitz constants for pointwise activations.
* `lipschitzWith_softmax` — exact `1 / 2` Lipschitz constant for `softmax` in `ℓ∞` norm.
* `lipschitzWith_layerNorm`, `lipschitzWith_rmsNorm` — quantitative `ℓ∞` Lipschitz bounds
  for `layerNorm` and `rmsNorm` via a shared 1D path-derivative argument.
* `lipschitzWith_maxPool`, `lipschitzWith_dense` — `1`-Lipschitz max-pooling and
  `matInfNorm W`-Lipschitz dense layers.
* `Layer.lipschitzWith_of_hasLip`, `Layer.norm_eval_sub_le` — soundness of the structural
  Lipschitz calculus and perturbation stability bound.
* `Layer.lipschitzWith_of_isReLU`, `Layer.lipschitzWith_shallow` — automatic Lipschitz
  bounds for ReLU architectures and single-hidden-layer networks.
-/

open scoped BigOperators

namespace RigorousNN
namespace NN

/-! ## Pointwise activations -/

/-- ReLU is `1`-Lipschitz. -/
theorem lipschitzWith_relu : LipschitzWith 1 relu := by
  refine LipschitzWith.of_dist_le_mul fun x y => ?_
  simp only [Real.dist_eq, NNReal.coe_one, one_mul, relu]
  exact abs_max_sub_max_le_abs x y 0

/-- The ramp activation `ReLU(t) - ReLU(t - 1)` is the unit clamp `min 1 (max 0 t)`. -/
lemma ramp_eq_min_max (t : ℝ) : ramp t = min 1 (max 0 t) := by
  unfold ramp relu
  rcases le_total t 0 with h0 | h0
  · rw [max_eq_right h0, max_eq_right (by linarith : t - 1 ≤ 0), max_eq_left h0,
      min_eq_right zero_le_one, sub_self]
  · rcases le_total t 1 with h1 | h1
    · rw [max_eq_left h0, max_eq_right (by linarith : t - 1 ≤ 0), max_eq_right h0,
        min_eq_right h1, sub_zero]
    · rw [max_eq_left h0, max_eq_left (by linarith : 0 ≤ t - 1), max_eq_right h0,
        min_eq_left h1]
      ring

private lemma abs_min_sub_min_le (c a b : ℝ) : |min c a - min c b| ≤ |a - b| := by
  have h1 : a - b ≤ |a - b| := le_abs_self _
  have h2 : b - a ≤ |a - b| := by rw [abs_sub_comm]; exact le_abs_self _
  rw [abs_sub_le_iff]
  rcases le_total c a with hca | hca <;> rcases le_total c b with hcb | hcb <;>
    simp only [min_eq_left, min_eq_right, hca, hcb] <;> constructor <;> linarith

/-- The sigmoidal ramp activation is `1`-Lipschitz. -/
theorem lipschitzWith_ramp : LipschitzWith 1 ramp := by
  refine LipschitzWith.of_dist_le_mul fun x y => ?_
  simp only [Real.dist_eq, NNReal.coe_one, one_mul, ramp_eq_min_max]
  calc |min 1 (max 0 x) - min 1 (max 0 y)|
      ≤ |max 0 x - max 0 y| := abs_min_sub_min_le 1 (max 0 x) (max 0 y)
    _ ≤ |x - y| := by
        rw [max_comm 0 x, max_comm 0 y]
        exact abs_max_sub_max_le_abs x y 0

/-- Leaky ReLU with negative slope `α` is `(max 1 |α|)`-Lipschitz. -/
theorem lipschitzWith_leakyRelu (α : ℝ) :
    LipschitzWith ⟨max 1 |α|, by positivity⟩ (leakyRelu α) := by
  refine LipschitzWith.of_dist_le_mul fun x y => ?_
  simp only [Real.dist_eq]
  change |leakyRelu α x - leakyRelu α y| ≤ max 1 |α| * |x - y|
  have h1 : (1 : ℝ) ≤ max 1 |α| := le_max_left _ _
  have hα : |α| ≤ max 1 |α| := le_max_right _ _
  rcases le_total 0 x with hx | hx <;> rcases le_total 0 y with hy | hy
  · rw [leakyRelu_of_nonneg α hx, leakyRelu_of_nonneg α hy]
    nlinarith [abs_nonneg (x - y)]
  · rw [leakyRelu_of_nonneg α hx, leakyRelu_of_nonpos α hy, abs_of_nonneg (by linarith : 0 ≤ x - y)]
    calc |x - α * y| ≤ |x| + |α * y| := abs_sub x (α * y)
      _ = x + |α| * (-y) := by rw [abs_of_nonneg hx, abs_mul, abs_of_nonpos hy]
      _ ≤ max 1 |α| * (x - y) := by nlinarith
  · rw [leakyRelu_of_nonpos α hx, leakyRelu_of_nonneg α hy, abs_sub_comm x y,
      abs_of_nonneg (by linarith : 0 ≤ y - x)]
    calc |α * x - y| ≤ |α * x| + |y| := abs_sub (α * x) y
      _ = |α| * (-x) + y := by rw [abs_mul, abs_of_nonpos hx, abs_of_nonneg hy]
      _ ≤ max 1 |α| * (y - x) := by nlinarith
  · rw [leakyRelu_of_nonpos α hx, leakyRelu_of_nonpos α hy, ← mul_sub, abs_mul]
    nlinarith [abs_nonneg (x - y)]

/-- The logistic sigmoid is `(1 / 4)`-Lipschitz. -/
theorem lipschitzWith_sigmoid : LipschitzWith (1 / 4 : NNReal) Real.sigmoid := by
  refine lipschitzWith_of_nnnorm_deriv_le (fun t => (Real.hasDerivAt_sigmoid t).differentiableAt)
    fun t => ?_
  rw [(Real.hasDerivAt_sigmoid t).deriv]
  change ‖Real.sigmoid t * (1 - Real.sigmoid t)‖₊ ≤ (1 / 4 : NNReal)
  rw [← NNReal.coe_le_coe]
  simp only [coe_nnnorm, Real.norm_eq_abs, NNReal.coe_div, NNReal.coe_one, NNReal.coe_ofNat]
  have hpos : 0 ≤ Real.sigmoid t * (1 - Real.sigmoid t) :=
    mul_nonneg (Real.sigmoid_pos t).le (sub_nonneg.mpr (Real.sigmoid_lt_one t).le)
  rw [abs_of_nonneg hpos]
  nlinarith [sq_nonneg (Real.sigmoid t - 1 / 2)]

/-- The hyperbolic tangent is `1`-Lipschitz. -/
theorem lipschitzWith_tanh : LipschitzWith 1 Real.tanh := by
  refine LipschitzWith.of_dist_le_mul fun x y => ?_
  have hsig := lipschitzWith_sigmoid.dist_le_mul (2 * x) (2 * y)
  simp only [Real.dist_eq, NNReal.coe_div, NNReal.coe_one, NNReal.coe_ofNat] at hsig ⊢
  rw [tanh_eq_sigmoid, tanh_eq_sigmoid]
  have h1 : 2 * Real.sigmoid (2 * x) - 1 - (2 * Real.sigmoid (2 * y) - 1) =
      2 * (Real.sigmoid (2 * x) - Real.sigmoid (2 * y)) := by ring
  have h2 : 2 * x - 2 * y = 2 * (x - y) := by ring
  rw [h1, abs_mul, abs_of_pos (by norm_num : (0 : ℝ) < 2)]
  rw [h2, abs_mul, abs_of_pos (by norm_num : (0 : ℝ) < 2)] at hsig
  linarith

/-- Softplus `log (1 + exp t)` is `1`-Lipschitz. -/
theorem lipschitzWith_softplus : LipschitzWith 1 softplus := by
  have hd : ∀ t : ℝ, HasDerivAt softplus (Real.exp t / (1 + Real.exp t)) t := fun t => by
    unfold softplus
    exact ((Real.hasDerivAt_exp t).const_add 1).log (add_pos one_pos (Real.exp_pos t)).ne'
  refine lipschitzWith_of_nnnorm_deriv_le (fun t => (hd t).differentiableAt) fun t => ?_
  rw [(hd t).deriv, ← NNReal.coe_le_coe]
  simp only [coe_nnnorm, Real.norm_eq_abs, NNReal.coe_one]
  have hpos : 0 < 1 + Real.exp t := add_pos one_pos (Real.exp_pos t)
  rw [abs_of_nonneg (div_nonneg (Real.exp_pos t).le hpos.le), div_le_one hpos]
  linarith

/-- Hard sigmoid `max 0 (min 1 (t / 6 + 1 / 2))` is `(1 / 6)`-Lipschitz. -/
theorem lipschitzWith_hardSigmoid : LipschitzWith (1 / 6 : NNReal) hardSigmoid := by
  refine LipschitzWith.of_dist_le_mul fun x y => ?_
  simp only [Real.dist_eq, NNReal.coe_div, NNReal.coe_one, NNReal.coe_ofNat, hardSigmoid]
  calc |max 0 (min 1 (x / 6 + 1 / 2)) - max 0 (min 1 (y / 6 + 1 / 2))|
      ≤ |min 1 (x / 6 + 1 / 2) - min 1 (y / 6 + 1 / 2)| := by
        rw [max_comm 0, max_comm 0]
        exact abs_max_sub_max_le_abs _ _ 0
    _ ≤ |(x / 6 + 1 / 2) - (y / 6 + 1 / 2)| :=
        abs_min_sub_min_le 1 (x / 6 + 1 / 2) (y / 6 + 1 / 2)
    _ = 1 / 6 * |x - y| := by
        rw [show (x / 6 + 1 / 2) - (y / 6 + 1 / 2) = (1 / 6) * (x - y) by ring, abs_mul,
          abs_of_pos (by norm_num : (0 : ℝ) < 1 / 6)]

/-! ## Softmax, layer normalization, RMS normalization, and max-pooling -/

/-- **Softmax is `(1 / 2)`-Lipschitz in `ℓ∞` norm** (sharp constant). -/
theorem lipschitzWith_softmax {n : ℕ} : LipschitzWith (1 / 2 : NNReal) (softmax (n := n)) := by
  refine LipschitzWith.of_dist_le_mul fun x y => ?_
  rw [dist_pi_le_iff (by positivity)]
  intro j
  have : NeZero n := ⟨fun h => (h ▸ j).elim0⟩
  let v : Fin n → ℝ := fun i => y i - x i
  let M : ℝ := ‖y - x‖
  have hM : 0 ≤ M := norm_nonneg _
  have hv : ∀ i : Fin n, |v i| ≤ M := fun i => by
    simpa only [v, Pi.sub_apply, Real.norm_eq_abs] using norm_le_pi_norm (y - x) i
  let z : ℝ → Fin n → ℝ := fun t i => x i + t * v i
  let φ : ℝ → ℝ := fun t => softmax (z t) j
  have hφ : ∀ t : ℝ, HasDerivAt φ
      (softmax (z t) j * (v j - ∑ k : Fin n, softmax (z t) k * v k)) t := by
    intro t
    have hz : ∀ i : Fin n, HasDerivAt (fun s => z s i) (v i) t := fun i => by
      simpa only [one_mul] using ((hasDerivAt_id' t).mul_const (v i)).const_add (x i)
    have hexp : ∀ i : Fin n, HasDerivAt (fun s => Real.exp (z s i))
        (Real.exp (z t i) * v i) t := fun i => (hz i).exp
    have hsum : HasDerivAt (fun s => ∑ i : Fin n, Real.exp (z s i))
        (∑ i : Fin n, Real.exp (z t i) * v i) t :=
      HasDerivAt.fun_sum fun i _ => hexp i
    have hS : 0 < ∑ i : Fin n, Real.exp (z t i) := softmax_denom_pos (z t) j
    have hdiv : HasDerivAt φ
        ((Real.exp (z t j) * v j * ∑ i : Fin n, Real.exp (z t i) -
          Real.exp (z t j) * ∑ i : Fin n, Real.exp (z t i) * v i) /
          (∑ i : Fin n, Real.exp (z t i)) ^ 2) t :=
      (hexp j).fun_div hsum hS.ne'
    convert hdiv using 1
    unfold softmax
    have hsum_div : ∑ k : Fin n, Real.exp (z t k) / (∑ i : Fin n, Real.exp (z t i)) * v k =
        (∑ k : Fin n, Real.exp (z t k) * v k) / ∑ i : Fin n, Real.exp (z t i) := by
      simp_rw [div_mul_eq_mul_div, ← Finset.sum_div]
    rw [hsum_div]
    field_simp [hS.ne']
  have hbound : ∀ t ∈ Set.Icc (0 : ℝ) 1,
      ‖softmax (z t) j * (v j - ∑ k : Fin n, softmax (z t) k * v k)‖ ≤ (1 / 2) * M := by
    intro t _
    set p : Fin n → ℝ := softmax (z t)
    have hp_pos : ∀ k, 0 < p k := fun k => softmax_pos (z t) k
    have hp_sum : ∑ k : Fin n, p k = 1 := softmax_sum (z t)
    have hdiff : v j - ∑ k : Fin n, p k * v k =
        ∑ k ∈ Finset.univ.erase j, p k * (v j - v k) := by
      have h1 : v j - ∑ k : Fin n, p k * v k = ∑ k : Fin n, p k * (v j - v k) := by
        simp_rw [mul_sub, Finset.sum_sub_distrib, ← Finset.sum_mul, hp_sum, one_mul]
      rw [h1, ← Finset.add_sum_erase _ _ (Finset.mem_univ j), sub_self, mul_zero, zero_add]
    have herase_sum : ∑ k ∈ Finset.univ.erase j, p k = 1 - p j := by
      have h := Finset.add_sum_erase Finset.univ p (Finset.mem_univ j)
      linarith
    have hinner : |v j - ∑ k : Fin n, p k * v k| ≤ (1 - p j) * (2 * M) := by
      rw [hdiff]
      calc |∑ k ∈ Finset.univ.erase j, p k * (v j - v k)|
          ≤ ∑ k ∈ Finset.univ.erase j, |p k * (v j - v k)| := Finset.abs_sum_le_sum_abs _ _
        _ ≤ ∑ k ∈ Finset.univ.erase j, p k * (2 * M) := by
            refine Finset.sum_le_sum fun k _ => ?_
            rw [abs_mul, abs_of_pos (hp_pos k)]
            have hvk : |v j - v k| ≤ 2 * M := by
              calc |v j - v k| ≤ |v j| + |v k| := abs_sub _ _
                _ ≤ M + M := add_le_add (hv j) (hv k)
                _ = 2 * M := by ring
            exact mul_le_mul_of_nonneg_left hvk (hp_pos k).le
        _ = (1 - p j) * (2 * M) := by rw [← Finset.sum_mul, herase_sum]
    rw [Real.norm_eq_abs, abs_mul, abs_of_pos (hp_pos j)]
    have hquad : p j * (1 - p j) ≤ 1 / 4 := by nlinarith [sq_nonneg (p j - 1 / 2)]
    calc p j * |v j - ∑ k : Fin n, p k * v k|
        ≤ p j * ((1 - p j) * (2 * M)) := mul_le_mul_of_nonneg_left hinner (hp_pos j).le
      _ = (p j * (1 - p j)) * (2 * M) := by ring
      _ ≤ (1 / 4) * (2 * M) := by nlinarith
      _ = (1 / 2) * M := by ring
  have hmvt := (convex_Icc (0 : ℝ) 1).norm_image_sub_le_of_norm_hasDerivWithin_le
    (fun t _ => (hφ t).hasDerivWithinAt) hbound
    (Set.left_mem_Icc.mpr zero_le_one) (Set.right_mem_Icc.mpr zero_le_one)
  have hφ0 : φ 0 = softmax x j := by
    simp only [φ, z, zero_mul, add_zero]
  have hφ1 : φ 1 = softmax y j := by
    have hz1 : z 1 = y := funext fun i => by simp only [z, v, one_mul]; ring
    simp only [φ, hz1]
  have hdist : M = dist x y := by rw [dist_comm, dist_eq_norm]
  rw [hφ1, hφ0, sub_zero, norm_one, mul_one, hdist] at hmvt
  simpa only [Real.dist_eq, Real.norm_eq_abs, abs_sub_comm, NNReal.coe_div, NNReal.coe_one,
    NNReal.coe_ofNat] using hmvt

/-- Elementary Cauchy-Schwarz bound `∑_i |a_i| ≤ √(n · ∑_i a_i²)`. -/
private lemma sum_abs_sq_le {n : ℕ} (a : Fin n → ℝ) :
    (∑ i : Fin n, |a i|) ^ 2 ≤ (n : ℝ) * ∑ i : Fin n, (a i) ^ 2 := by
  have hnn : 0 ≤ ∑ i : Fin n, ∑ j : Fin n, (|a i| - |a j|) ^ 2 :=
    Finset.sum_nonneg fun _ _ => Finset.sum_nonneg fun _ _ => sq_nonneg _
  have hexp : ∑ i : Fin n, ∑ j : Fin n, (|a i| - |a j|) ^ 2 =
      2 * ((n : ℝ) * ∑ i : Fin n, (a i) ^ 2) - 2 * (∑ i : Fin n, |a i|) ^ 2 := by
    have h1 : ∀ i j : Fin n, (|a i| - |a j|) ^ 2 =
        (a i) ^ 2 - 2 * (|a i| * |a j|) + (a j) ^ 2 := fun i j => by
      have hi : |a i| ^ 2 = (a i) ^ 2 := sq_abs (a i)
      have hj : |a j| ^ 2 = (a j) ^ 2 := sq_abs (a j)
      nlinarith
    simp_rw [h1, Finset.sum_add_distrib, Finset.sum_sub_distrib, Finset.sum_const,
      Finset.card_univ, Fintype.card_fin, nsmul_eq_mul, ← Finset.mul_sum, ← Finset.sum_mul]
    ring
  linarith

/-- Shared 1D path-derivative bound for `u t j / √((1 / n) ∑_i (u t i)² + ε)` used by both
`lipschitzWith_layerNorm` (`c = 2`) and `lipschitzWith_rmsNorm` (`c = 1`). -/
private lemma abs_normed_sub_le {n : ℕ} {ε c M : ℝ} (hε : 0 < ε) (hc : 0 ≤ c) (hM : 0 ≤ M)
    (j : Fin n) (u : ℝ → Fin n → ℝ) (du v : Fin n → ℝ)
    (hderiv : ∀ t i, HasDerivAt (fun s => u s i) (du i) t)
    (hsum : ∀ t, ∑ i : Fin n, u t i * du i = ∑ i : Fin n, u t i * v i)
    (hdu : |du j| ≤ c * M) (hv : ∀ i, |v i| ≤ M) :
    |u 1 j / Real.sqrt ((∑ i : Fin n, (u 1 i) ^ 2) / (n : ℝ) + ε) -
      u 0 j / Real.sqrt ((∑ i : Fin n, (u 0 i) ^ 2) / (n : ℝ) + ε)| ≤
      ((c + Real.sqrt n) / Real.sqrt ε) * M := by
  have hn : (0 : ℝ) < (n : ℝ) := Nat.cast_pos.mpr (Fin.pos j)
  let V : ℝ → ℝ := fun t => (∑ i : Fin n, (u t i) ^ 2) / (n : ℝ)
  let s : ℝ → ℝ := fun t => V t + ε
  let s' : ℝ → ℝ := fun t => (2 / (n : ℝ)) * ∑ i : Fin n, u t i * v i
  let ψ : ℝ → ℝ := fun t => u t j / Real.sqrt (s t)
  let ψ' : ℝ → ℝ := fun t =>
    du j / Real.sqrt (s t) - u t j * s' t / (2 * s t * Real.sqrt (s t))
  have hV_nn : ∀ t, 0 ≤ V t := fun t =>
    div_nonneg (Finset.sum_nonneg fun _ _ => sq_nonneg _) hn.le
  have hs_pos : ∀ t, 0 < s t := fun t => by linarith [hV_nn t]
  have hψ : ∀ t : ℝ, HasDerivAt ψ (ψ' t) t := by
    intro t
    have hsq_deriv : ∀ i : Fin n,
        HasDerivAt (fun r => (u r i) ^ 2) (2 * u t i * du i) t := fun i => by
      simpa [pow_one, mul_assoc] using (hderiv t i).fun_pow 2
    have hsum_deriv : HasDerivAt (fun r => ∑ i : Fin n, (u r i) ^ 2)
        (∑ i : Fin n, 2 * u t i * du i) t :=
      HasDerivAt.fun_sum fun i _ => hsq_deriv i
    have hs_deriv : HasDerivAt s (s' t) t := by
      have h1 := (hsum_deriv.div_const (n : ℝ)).add_const ε
      convert h1 using 1
      simp only [s']
      rw [← hsum t, div_mul_eq_mul_div, Finset.mul_sum]
      congr 1
      exact Finset.sum_congr rfl fun i _ => by ring
    have hsqrt_deriv := hs_deriv.sqrt (hs_pos t).ne'
    have hsq_pos : 0 < Real.sqrt (s t) := Real.sqrt_pos.mpr (hs_pos t)
    have hdiv := (hderiv t j).fun_div hsqrt_deriv hsq_pos.ne'
    convert hdiv using 1
    simp only [ψ']
    field_simp [(hs_pos t).ne', hsq_pos.ne']
    rw [Real.sq_sqrt (hs_pos t).le]
    ring
  have hbound : ∀ t ∈ Set.Icc (0 : ℝ) 1, ‖ψ' t‖ ≤ ((c + Real.sqrt n) / Real.sqrt ε) * M := by
    intro t _
    have hVt : 0 ≤ V t := hV_nn t
    have hst : 0 < s t := hs_pos t
    have hsq_st : 0 < Real.sqrt (s t) := Real.sqrt_pos.mpr hst
    have hsq_eps : 0 < Real.sqrt ε := Real.sqrt_pos.mpr hε
    have hsq_ge : Real.sqrt ε ≤ Real.sqrt (s t) := Real.sqrt_le_sqrt (by linarith)
    have hterm1 : |du j / Real.sqrt (s t)| ≤ (c / Real.sqrt ε) * M := by
      rw [abs_div, abs_of_pos hsq_st]
      calc |du j| / Real.sqrt (s t)
          ≤ (c * M) / Real.sqrt (s t) := div_le_div_of_nonneg_right hdu hsq_st.le
        _ ≤ (c * M) / Real.sqrt ε :=
            div_le_div_of_nonneg_left (mul_nonneg hc hM) hsq_eps hsq_ge
        _ = (c / Real.sqrt ε) * M := by ring
    have hsum_sq : ∑ i : Fin n, (u t i) ^ 2 = (n : ℝ) * V t := by
      simp only [V]
      exact (mul_div_cancel₀ _ hn.ne').symm
    have huj : |u t j| ≤ Real.sqrt n * Real.sqrt (V t) := by
      have hle : (u t j) ^ 2 ≤ (n : ℝ) * V t := by
        rw [← hsum_sq]
        exact Finset.single_le_sum (fun i _ => sq_nonneg (u t i)) (Finset.mem_univ j)
      calc |u t j| = Real.sqrt ((u t j) ^ 2) := (Real.sqrt_sq_eq_abs _).symm
        _ ≤ Real.sqrt ((n : ℝ) * V t) := Real.sqrt_le_sqrt hle
        _ = Real.sqrt n * Real.sqrt (V t) := Real.sqrt_mul hn.le (V t)
    have hsum_abs : ∑ i : Fin n, |u t i| ≤ (n : ℝ) * Real.sqrt (V t) := by
      have hcs := sum_abs_sq_le (u t)
      rw [hsum_sq] at hcs
      have hrhs : (n : ℝ) * ((n : ℝ) * V t) = ((n : ℝ) * Real.sqrt (V t)) ^ 2 := by
        rw [mul_pow, Real.sq_sqrt hVt]
        ring
      rw [hrhs] at hcs
      have hnn : 0 ≤ (n : ℝ) * Real.sqrt (V t) := mul_nonneg hn.le (Real.sqrt_nonneg _)
      have habs : |(∑ i : Fin n, |u t i|)| ≤ (n : ℝ) * Real.sqrt (V t) :=
        abs_le_of_sq_le_sq hcs hnn
      rwa [abs_of_nonneg (Finset.sum_nonneg fun _ _ => abs_nonneg _)] at habs
    have hs'_bound : |s' t| ≤ 2 * Real.sqrt (V t) * M := by
      simp only [s']
      rw [abs_mul, abs_of_pos (div_pos (by norm_num) hn)]
      calc (2 / (n : ℝ)) * |∑ i : Fin n, u t i * v i|
          ≤ (2 / (n : ℝ)) * ∑ i : Fin n, |u t i * v i| :=
            mul_le_mul_of_nonneg_left (Finset.abs_sum_le_sum_abs _ _) (by positivity)
        _ ≤ (2 / (n : ℝ)) * ∑ i : Fin n, |u t i| * M := by
            refine mul_le_mul_of_nonneg_left (Finset.sum_le_sum fun i _ => ?_) (by positivity)
            rw [abs_mul]
            exact mul_le_mul_of_nonneg_left (hv i) (abs_nonneg _)
        _ = (2 / (n : ℝ)) * (∑ i : Fin n, |u t i|) * M := by rw [← Finset.sum_mul]; ring
        _ ≤ (2 / (n : ℝ)) * ((n : ℝ) * Real.sqrt (V t)) * M := by
            have h1 := mul_le_mul_of_nonneg_left hsum_abs
              (div_nonneg (by norm_num : (0 : ℝ) ≤ 2) hn.le)
            exact mul_le_mul_of_nonneg_right h1 hM
        _ = 2 * Real.sqrt (V t) * M := by field_simp [hn.ne']
    have hprod : |u t j * s' t| ≤ 2 * Real.sqrt n * V t * M := by
      rw [abs_mul]
      calc |u t j| * |s' t|
          ≤ (Real.sqrt n * Real.sqrt (V t)) * (2 * Real.sqrt (V t) * M) :=
            mul_le_mul huj hs'_bound (abs_nonneg _) (by positivity)
        _ = 2 * Real.sqrt n * (Real.sqrt (V t) * Real.sqrt (V t)) * M := by ring
        _ = 2 * Real.sqrt n * V t * M := by rw [Real.mul_self_sqrt hVt]
    have hterm2 : |u t j * s' t / (2 * s t * Real.sqrt (s t))| ≤
        (Real.sqrt n / Real.sqrt ε) * M := by
      have hden_pos : 0 < 2 * s t * Real.sqrt (s t) := by positivity
      have hden_ge : 2 * s t * Real.sqrt ε ≤ 2 * s t * Real.sqrt (s t) := by nlinarith
      rw [abs_div, abs_of_pos hden_pos]
      calc |u t j * s' t| / (2 * s t * Real.sqrt (s t))
          ≤ (2 * Real.sqrt n * V t * M) / (2 * s t * Real.sqrt (s t)) :=
            div_le_div_of_nonneg_right hprod hden_pos.le
        _ ≤ (2 * Real.sqrt n * s t * M) / (2 * s t * Real.sqrt (s t)) := by
            refine div_le_div_of_nonneg_right ?_ hden_pos.le
            have hVs : V t ≤ s t := by simp only [s]; linarith
            have hnn : 0 ≤ 2 * Real.sqrt n * M := by positivity
            nlinarith
        _ ≤ (2 * Real.sqrt n * s t * M) / (2 * s t * Real.sqrt ε) :=
            div_le_div_of_nonneg_left (by positivity) (by positivity) hden_ge
        _ = (Real.sqrt n / Real.sqrt ε) * M := by
            field_simp [hst.ne', hsq_eps.ne']
    rw [Real.norm_eq_abs]
    calc |ψ' t|
        ≤ |du j / Real.sqrt (s t)| + |u t j * s' t / (2 * s t * Real.sqrt (s t))| := abs_sub _ _
      _ ≤ (c / Real.sqrt ε) * M + (Real.sqrt n / Real.sqrt ε) * M := add_le_add hterm1 hterm2
      _ = ((c + Real.sqrt n) / Real.sqrt ε) * M := by ring
  have hmvt := (convex_Icc (0 : ℝ) 1).norm_image_sub_le_of_norm_hasDerivWithin_le
    (fun t _ => (hψ t).hasDerivWithinAt) hbound
    (Set.left_mem_Icc.mpr zero_le_one) (Set.right_mem_Icc.mpr zero_le_one)
  simpa only [ψ, s, V, sub_zero, norm_one, mul_one, Real.norm_eq_abs] using hmvt

/-- Explicit `ℓ∞` Lipschitz constant for `layerNorm γ β ε` with stabilizer `ε > 0`. -/
noncomputable def layerNormLipConst {n : ℕ} (γ : Fin n → ℝ) (ε : ℝ) : NNReal :=
  ⟨‖γ‖ * (2 + Real.sqrt n) / Real.sqrt ε, by positivity⟩

/-- **Layer normalization is `layerNormLipConst γ ε`-Lipschitz in `ℓ∞` norm** for `ε > 0`. -/
theorem lipschitzWith_layerNorm {n : ℕ} (γ β : Fin n → ℝ) {ε : ℝ} (hε : 0 < ε) :
    LipschitzWith (layerNormLipConst γ ε) (layerNorm γ β ε) := by
  refine LipschitzWith.of_dist_le_mul fun x y => ?_
  rw [dist_pi_le_iff (by positivity)]
  intro j
  have hn : (0 : ℝ) < (n : ℝ) := Nat.cast_pos.mpr (Fin.pos j)
  let v : Fin n → ℝ := fun i => y i - x i
  let M : ℝ := ‖y - x‖
  have hM : 0 ≤ M := norm_nonneg _
  have hv : ∀ i : Fin n, |v i| ≤ M := fun i => by
    simpa only [v, Pi.sub_apply, Real.norm_eq_abs] using norm_le_pi_norm (y - x) i
  let z : ℝ → Fin n → ℝ := fun t i => x i + t * v i
  let u : ℝ → Fin n → ℝ := fun t i => z t i - mean (z t)
  let du : Fin n → ℝ := fun i => v i - mean v
  have hderiv : ∀ t i, HasDerivAt (fun s => u s i) (du i) t := fun t i => by
    have hz : ∀ k : Fin n, HasDerivAt (fun s => z s k) (v k) t := fun k => by
      simpa only [one_mul] using ((hasDerivAt_id' t).mul_const (v k)).const_add (x k)
    have hmean : HasDerivAt (fun s => mean (z s)) (mean v) t :=
      (HasDerivAt.fun_sum fun k _ => hz k).div_const (n : ℝ)
    exact (hz i).sub hmean
  have hsum : ∀ t, ∑ i : Fin n, u t i * du i = ∑ i : Fin n, u t i * v i := fun t => by
    have hu_zero : ∑ i : Fin n, u t i = 0 := by
      simp only [u, mean, Finset.sum_sub_distrib, Finset.sum_const, Finset.card_univ,
        Fintype.card_fin, nsmul_eq_mul]
      rw [mul_div_cancel₀ _ hn.ne', sub_self]
    simp only [du, mul_sub, Finset.sum_sub_distrib, ← Finset.sum_mul, hu_zero, zero_mul, sub_zero]
  have hmean_v : |mean v| ≤ M := by
    unfold mean
    rw [abs_div, abs_of_pos hn, div_le_iff₀ hn]
    calc |∑ i : Fin n, v i|
        ≤ ∑ i : Fin n, |v i| := Finset.abs_sum_le_sum_abs _ _
      _ ≤ ∑ _i : Fin n, M := Finset.sum_le_sum fun i _ => hv i
      _ = M * (n : ℝ) := by
          rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul, mul_comm]
  have hdu : |du j| ≤ 2 * M := by
    calc |v j - mean v| ≤ |v j| + |mean v| := abs_sub _ _
      _ ≤ M + M := add_le_add (hv j) hmean_v
      _ = 2 * M := by ring
  have hcore := abs_normed_sub_le hε (by norm_num : (0 : ℝ) ≤ 2) hM j u du v hderiv hsum hdu hv
  have hz0 : z 0 = x := funext fun i => by simp only [z, zero_mul, add_zero]
  have hz1 : z 1 = y := funext fun i => by simp only [z, v, one_mul]; ring
  have hu0 : u 0 = fun i => x i - mean x := by simp only [u, hz0]
  have hu1 : u 1 = fun i => y i - mean y := by simp only [u, hz1]
  rw [hu1, hu0] at hcore
  have hγ : |γ j| ≤ ‖γ‖ := by simpa only [Real.norm_eq_abs] using norm_le_pi_norm γ j
  have hdist : M = dist x y := by rw [dist_comm, dist_eq_norm]
  rw [Real.dist_eq, abs_sub_comm]
  unfold layerNorm variance
  have hfactor : γ j * ((y j - mean y) / Real.sqrt ((∑ i, (y i - mean y) ^ 2) / (n : ℝ) + ε)) +
      β j - (γ j * ((x j - mean x) / Real.sqrt ((∑ i, (x i - mean x) ^ 2) / (n : ℝ) + ε)) +
      β j) = γ j * ((y j - mean y) / Real.sqrt ((∑ i, (y i - mean y) ^ 2) / (n : ℝ) + ε) -
      (x j - mean x) / Real.sqrt ((∑ i, (x i - mean x) ^ 2) / (n : ℝ) + ε)) := by ring
  rw [hfactor, abs_mul]
  calc |γ j| * |(y j - mean y) / Real.sqrt ((∑ i, (y i - mean y) ^ 2) / (n : ℝ) + ε) -
          (x j - mean x) / Real.sqrt ((∑ i, (x i - mean x) ^ 2) / (n : ℝ) + ε)|
      ≤ ‖γ‖ * (((2 + Real.sqrt n) / Real.sqrt ε) * M) :=
        mul_le_mul hγ hcore (abs_nonneg _) (norm_nonneg _)
    _ = (layerNormLipConst γ ε : ℝ) * dist x y := by
        rw [show (layerNormLipConst γ ε : ℝ) = ‖γ‖ * (2 + Real.sqrt n) / Real.sqrt ε from rfl,
          hdist]
        ring

/-- Explicit `ℓ∞` Lipschitz constant for `rmsNorm γ ε` with stabilizer `ε > 0`. -/
noncomputable def rmsNormLipConst {n : ℕ} (γ : Fin n → ℝ) (ε : ℝ) : NNReal :=
  ⟨‖γ‖ * (1 + Real.sqrt n) / Real.sqrt ε, by positivity⟩

/-- **RMS normalization is `rmsNormLipConst γ ε`-Lipschitz in `ℓ∞` norm** for `ε > 0`. -/
theorem lipschitzWith_rmsNorm {n : ℕ} (γ : Fin n → ℝ) {ε : ℝ} (hε : 0 < ε) :
    LipschitzWith (rmsNormLipConst γ ε) (rmsNorm γ ε) := by
  refine LipschitzWith.of_dist_le_mul fun x y => ?_
  rw [dist_pi_le_iff (by positivity)]
  intro j
  let v : Fin n → ℝ := fun i => y i - x i
  let M : ℝ := ‖y - x‖
  have hM : 0 ≤ M := norm_nonneg _
  have hv : ∀ i : Fin n, |v i| ≤ M := fun i => by
    simpa only [v, Pi.sub_apply, Real.norm_eq_abs] using norm_le_pi_norm (y - x) i
  let u : ℝ → Fin n → ℝ := fun t i => x i + t * v i
  have hderiv : ∀ t i, HasDerivAt (fun s => u s i) (v i) t := fun t i => by
    simpa only [one_mul] using ((hasDerivAt_id' t).mul_const (v i)).const_add (x i)
  have hdu : |v j| ≤ 1 * M := by simpa only [one_mul] using hv j
  have hcore := abs_normed_sub_le hε zero_le_one hM j u v v hderiv (fun _ => rfl) hdu hv
  have hu0 : u 0 = x := funext fun i => by simp only [u, zero_mul, add_zero]
  have hu1 : u 1 = y := funext fun i => by simp only [u, v, one_mul]; ring
  rw [hu1, hu0] at hcore
  have hγ : |γ j| ≤ ‖γ‖ := by simpa only [Real.norm_eq_abs] using norm_le_pi_norm γ j
  have hdist : M = dist x y := by rw [dist_comm, dist_eq_norm]
  rw [Real.dist_eq, abs_sub_comm]
  unfold rmsNorm meanSq
  rw [← mul_sub, abs_mul]
  calc |γ j| * |y j / Real.sqrt ((∑ i, (y i) ^ 2) / (n : ℝ) + ε) -
          x j / Real.sqrt ((∑ i, (x i) ^ 2) / (n : ℝ) + ε)|
      ≤ ‖γ‖ * (((1 + Real.sqrt n) / Real.sqrt ε) * M) :=
        mul_le_mul hγ hcore (abs_nonneg _) (norm_nonneg _)
    _ = (rmsNormLipConst γ ε : ℝ) * dist x y := by
        rw [show (rmsNormLipConst γ ε : ℝ) = ‖γ‖ * (1 + Real.sqrt n) / Real.sqrt ε from rfl,
          hdist]
        ring

/-- Groupwise max-pooling / Maxout is `1`-Lipschitz (non-expansive) in `ℓ∞` norm. -/
theorem lipschitzWith_maxPool {a k : ℕ} :
    LipschitzWith 1 (Layer.maxPool (a := a) (k := k)).eval := by
  refine LipschitzWith.of_dist_le_mul fun x y => ?_
  rw [dist_pi_le_iff (by positivity)]
  intro i
  simp only [Layer.eval_maxPool, Real.dist_eq, NNReal.coe_one, one_mul]
  rw [abs_sub_le_iff]
  constructor
  · rw [sub_le_iff_le_add]
    refine Finset.sup'_le _ _ fun r _ => ?_
    have hxy : x (finProdFinEquiv (i, r)) - y (finProdFinEquiv (i, r)) ≤ dist x y :=
      (le_abs_self _).trans (by simpa only [Real.dist_eq] using dist_le_pi_dist x y _)
    have hle := Finset.le_sup' (f := fun r : Fin (k + 1) => y (finProdFinEquiv (i, r)))
      (Finset.mem_univ r)
    linarith
  · rw [sub_le_iff_le_add]
    refine Finset.sup'_le _ _ fun r _ => ?_
    have hyx : y (finProdFinEquiv (i, r)) - x (finProdFinEquiv (i, r)) ≤ dist x y :=
      (le_abs_self _).trans (by
        rw [abs_sub_comm]
        simpa only [Real.dist_eq] using dist_le_pi_dist x y _)
    have hle := Finset.le_sup' (f := fun r : Fin (k + 1) => x (finProdFinEquiv (i, r)))
      (Finset.mem_univ r)
    linarith

/-! ## Matrix `ℓ∞` operator norm and dense layers -/

/-- The `ℓ∞ → ℓ∞` operator norm of a matrix `W`, equal to the maximum row `ℓ₁` norm
`max_j ∑_i |W j i|`. -/
noncomputable def matInfNorm {a b : ℕ} (W : Fin b → Fin a → ℝ) : NNReal :=
  Finset.univ.sup fun j => ∑ i : Fin a, ‖W j i‖₊

/-- A dense layer `x ↦ W x + b` is `(matInfNorm W)`-Lipschitz in `ℓ∞` norm. -/
theorem lipschitzWith_dense {a b : ℕ} (W : Fin b → Fin a → ℝ) (bias : Fin b → ℝ) :
    LipschitzWith (matInfNorm W) (Layer.dense W bias).eval := by
  refine LipschitzWith.of_dist_le_mul fun x y => ?_
  rw [dist_pi_le_iff (by positivity)]
  intro j
  simp only [Layer.eval_dense, Real.dist_eq]
  have hsub : (∑ i : Fin a, W j i * x i) + bias j - ((∑ i : Fin a, W j i * y i) + bias j) =
      ∑ i : Fin a, W j i * (x i - y i) := by
    rw [add_sub_add_right_eq_sub, ← Finset.sum_sub_distrib]
    exact Finset.sum_congr rfl fun i _ => by ring
  rw [hsub]
  have hrow : (∑ i : Fin a, ‖W j i‖₊ : NNReal) ≤ matInfNorm W :=
    Finset.le_sup (f := fun j => ∑ i : Fin a, ‖W j i‖₊) (Finset.mem_univ j)
  calc |∑ i : Fin a, W j i * (x i - y i)|
      ≤ ∑ i : Fin a, |W j i * (x i - y i)| := Finset.abs_sum_le_sum_abs _ _
    _ ≤ ∑ i : Fin a, |W j i| * dist x y := by
        refine Finset.sum_le_sum fun i _ => ?_
        rw [abs_mul]
        exact mul_le_mul_of_nonneg_left
          (by simpa only [Real.dist_eq] using dist_le_pi_dist x y i) (abs_nonneg _)
    _ = ((∑ i : Fin a, ‖W j i‖₊ : NNReal) : ℝ) * dist x y := by
        rw [← Finset.sum_mul, NNReal.coe_sum]
        rfl
    _ ≤ (matInfNorm W : ℝ) * dist x y :=
        mul_le_mul_of_nonneg_right (NNReal.coe_le_coe.mpr hrow) dist_nonneg

/-! ## Structural Lipschitz calculus on native `Layer` -/

namespace Layer

/-- Structural `ℓ∞` Lipschitz judgment directly on native `Layer` terms. -/
inductive HasLip : {a b : ℕ} → Layer a b → NNReal → Prop
  /-- Dense affine map `x ↦ W x + b` with operator norm `matInfNorm W`. -/
  | dense {a b : ℕ} (W : Fin b → Fin a → ℝ) (bias : Fin b → ℝ) :
      HasLip (Layer.dense W bias) (matInfNorm W)
  /-- Pointwise activation `σ` with Lipschitz constant `K`. -/
  | act {a : ℕ} {σ : ℝ → ℝ} {K : NNReal} (hσ : LipschitzWith K σ) :
      HasLip (Layer.act (a := a) σ) K
  /-- Softmax layer with sharp `ℓ∞` Lipschitz constant `1 / 2`. -/
  | softmax {a : ℕ} :
      HasLip (Layer.softmax (a := a)) (1 / 2)
  /-- Layer normalization with positive stabilizer `ε > 0`. -/
  | layerNorm {a : ℕ} (γ β : Fin a → ℝ) {ε : ℝ} (hε : 0 < ε) :
      HasLip (Layer.layerNorm γ β ε) (layerNormLipConst γ ε)
  /-- RMS normalization with positive stabilizer `ε > 0`. -/
  | rmsNorm {a : ℕ} (γ : Fin a → ℝ) {ε : ℝ} (hε : 0 < ε) :
      HasLip (Layer.rmsNorm γ ε) (rmsNormLipConst γ ε)
  /-- Groupwise max-pooling / Maxout is `1`-Lipschitz. -/
  | maxPool {a k : ℕ} :
      HasLip (Layer.maxPool (a := a) (k := k)) 1
  /-- Identity map is `1`-Lipschitz. -/
  | identity {a : ℕ} :
      HasLip (Layer.identity (a := a)) 1
  /-- Sequential composition multiplies Lipschitz constants. -/
  | seq {a b c : ℕ} {l₁ : Layer a b} {l₂ : Layer b c} {K₁ K₂ : NNReal}
      (h₁ : l₁.HasLip K₁) (h₂ : l₂.HasLip K₂) :
      HasLip (l₁ ⨟ l₂) (K₂ * K₁)
  /-- Parallel towers take the maximum of their Lipschitz constants in `ℓ∞` norm. -/
  | par {a b c d : ℕ} {l₁ : Layer a b} {l₂ : Layer c d} {K₁ K₂ : NNReal}
      (h₁ : l₁.HasLip K₁) (h₂ : l₂.HasLip K₂) :
      HasLip (Layer.par l₁ l₂) (max K₁ K₂)
  /-- Branch concatenation takes the maximum of its branches' Lipschitz constants in `ℓ∞` norm. -/
  | concat {a b c : ℕ} {l₁ : Layer a b} {l₂ : Layer a c} {K₁ K₂ : NNReal}
      (h₁ : l₁.HasLip K₁) (h₂ : l₂.HasLip K₂) :
      HasLip (Layer.concat l₁ l₂) (max K₁ K₂)
  /-- Residual skip connection `x ↦ x + l x` adds `1` to the Lipschitz constant. -/
  | residual {a : ℕ} {l : Layer a a} {K : NNReal} (h : l.HasLip K) :
      HasLip (Layer.residual l) (1 + K)

private lemma lipschitzWith_append {X : Type*} [PseudoMetricSpace X] {b c : ℕ}
    {f : X → Fin b → ℝ} {g : X → Fin c → ℝ} {K₁ K₂ : NNReal}
    (hf : LipschitzWith K₁ f) (hg : LipschitzWith K₂ g) :
    LipschitzWith (max K₁ K₂) (fun x => Fin.append (f x) (g x)) := by
  refine LipschitzWith.of_dist_le_mul fun x y => ?_
  rw [dist_pi_le_iff (by positivity)]
  intro j
  refine Fin.addCases (fun i => ?_) (fun i => ?_) j
  · simp only [Fin.append_left]
    calc dist (f x i) (f y i) ≤ dist (f x) (f y) := dist_le_pi_dist _ _ i
      _ ≤ (K₁ : ℝ) * dist x y := hf.dist_le_mul x y
      _ ≤ ((max K₁ K₂ : NNReal) : ℝ) * dist x y :=
          mul_le_mul_of_nonneg_right (NNReal.coe_le_coe.mpr (le_max_left _ _)) dist_nonneg
  · simp only [Fin.append_right]
    calc dist (g x i) (g y i) ≤ dist (g x) (g y) := dist_le_pi_dist _ _ i
      _ ≤ (K₂ : ℝ) * dist x y := hg.dist_le_mul x y
      _ ≤ ((max K₁ K₂ : NNReal) : ℝ) * dist x y :=
          mul_le_mul_of_nonneg_right (NNReal.coe_le_coe.mpr (le_max_right _ _)) dist_nonneg

/-- **Soundness of the structural Lipschitz calculus.** Any layer deriving `l.HasLip K`
computes a `K`-Lipschitz map in the `ℓ∞` norm. -/
theorem lipschitzWith_of_hasLip {a b : ℕ} {l : Layer a b} {K : NNReal} (h : l.HasLip K) :
    LipschitzWith K l.eval := by
  induction h with
  | dense W bias => exact lipschitzWith_dense W bias
  | @act a σ K hσ =>
    refine LipschitzWith.of_dist_le_mul fun x y => ?_
    rw [dist_pi_le_iff (by positivity)]
    intro j
    calc dist (σ (x j)) (σ (y j)) ≤ (K : ℝ) * dist (x j) (y j) := hσ.dist_le_mul _ _
      _ ≤ (K : ℝ) * dist x y :=
          mul_le_mul_of_nonneg_left (dist_le_pi_dist x y j) K.coe_nonneg
  | softmax => exact lipschitzWith_softmax
  | layerNorm γ β hε => exact lipschitzWith_layerNorm γ β hε
  | rmsNorm γ hε => exact lipschitzWith_rmsNorm γ hε
  | maxPool => exact lipschitzWith_maxPool
  | identity => exact LipschitzWith.id
  | seq _ _ ih₁ ih₂ => exact ih₂.comp ih₁
  | @par a b c d l₁ l₂ K₁ K₂ _ _ ih₁ ih₂ =>
    have hleft : LipschitzWith 1 (fun x : Fin (a + c) → ℝ => fun i => x (Fin.castAdd c i)) := by
      refine LipschitzWith.of_dist_le_mul fun x y => ?_
      rw [dist_pi_le_iff (by positivity)]
      intro i
      simpa only [NNReal.coe_one, one_mul] using dist_le_pi_dist x y (Fin.castAdd c i)
    have hright : LipschitzWith 1 (fun x : Fin (a + c) → ℝ => fun i => x (Fin.natAdd a i)) := by
      refine LipschitzWith.of_dist_le_mul fun x y => ?_
      rw [dist_pi_le_iff (by positivity)]
      intro i
      simpa only [NNReal.coe_one, one_mul] using dist_le_pi_dist x y (Fin.natAdd a i)
    have hl₁ : LipschitzWith K₁ (l₁.eval ∘ fun x : Fin (a + c) → ℝ =>
        fun i => x (Fin.castAdd c i)) := by
      simpa only [mul_one] using ih₁.comp hleft
    have hl₂ : LipschitzWith K₂ (l₂.eval ∘ fun x : Fin (a + c) → ℝ =>
        fun i => x (Fin.natAdd a i)) := by
      simpa only [mul_one] using ih₂.comp hright
    exact lipschitzWith_append hl₁ hl₂
  | concat _ _ ih₁ ih₂ => exact lipschitzWith_append ih₁ ih₂
  | @residual a l K _ ih =>
    refine LipschitzWith.of_dist_le_mul fun x y => ?_
    rw [dist_eq_norm, dist_eq_norm]
    have hsub : (residual l).eval x - (residual l).eval y = (x - y) + (l.eval x - l.eval y) := by
      ext j
      simp only [Pi.sub_apply, Pi.add_apply, eval_residual]
      ring
    rw [hsub]
    have hlip : ‖l.eval x - l.eval y‖ ≤ (K : ℝ) * ‖x - y‖ := by
      simpa only [dist_eq_norm] using ih.dist_le_mul x y
    calc ‖(x - y) + (l.eval x - l.eval y)‖
        ≤ ‖x - y‖ + ‖l.eval x - l.eval y‖ := norm_add_le _ _
      _ ≤ ‖x - y‖ + (K : ℝ) * ‖x - y‖ := add_le_add le_rfl hlip
      _ = ((1 + K : NNReal) : ℝ) * ‖x - y‖ := by
          simp only [NNReal.coe_add, NNReal.coe_one]
          ring

/-- **Robustness perturbation bound.** A layer satisfying `l.HasLip K` amplifies `ℓ∞` input
perturbations by at most `K`. -/
theorem norm_eval_sub_le {a b : ℕ} {l : Layer a b} {K : NNReal} (h : l.HasLip K)
    (x y : Fin a → ℝ) : ‖l.eval x - l.eval y‖ ≤ (K : ℝ) * ‖x - y‖ := by
  simpa only [dist_eq_norm] using (lipschitzWith_of_hasLip h).dist_le_mul x y

/-! ### Helper judgments for named layers -/

/-- ReLU activation layer is `1`-Lipschitz. -/
lemma HasLip.relu {a : ℕ} : (Layer.relu (a := a)).HasLip 1 :=
  HasLip.act lipschitzWith_relu

/-- Logistic sigmoid activation layer is `(1 / 4)`-Lipschitz. -/
lemma HasLip.sigmoid {a : ℕ} : (Layer.sigmoid (a := a)).HasLip (1 / 4) :=
  HasLip.act lipschitzWith_sigmoid

/-- Hyperbolic tangent activation layer is `1`-Lipschitz. -/
lemma HasLip.tanh {a : ℕ} : (Layer.tanh (a := a)).HasLip 1 :=
  HasLip.act lipschitzWith_tanh

/-- Softplus activation layer is `1`-Lipschitz. -/
lemma HasLip.softplus {a : ℕ} : (Layer.softplus (a := a)).HasLip 1 :=
  HasLip.act lipschitzWith_softplus

/-- Leaky ReLU activation layer is `(max 1 |α|)`-Lipschitz. -/
lemma HasLip.leakyRelu {a : ℕ} (α : ℝ) :
    (Layer.leakyRelu (a := a) α).HasLip ⟨max 1 |α|, by positivity⟩ :=
  HasLip.act (lipschitzWith_leakyRelu α)

/-- Hard sigmoid activation layer is `(1 / 6)`-Lipschitz. -/
lemma HasLip.hardSigmoid {a : ℕ} : (Layer.hardSigmoid (a := a)).HasLip (1 / 6) :=
  HasLip.act lipschitzWith_hardSigmoid

/-- Bias-free linear layer is `(matInfNorm W)`-Lipschitz. -/
lemma HasLip.linear {a b : ℕ} (W : Fin b → Fin a → ℝ) :
    (Layer.linear W).HasLip (matInfNorm W) :=
  HasLip.dense W 0

/-- A sequential chain of endo-layers has Lipschitz constant equal to the product of the
layer constants. -/
lemma HasLip.chain {d : ℕ} {ls : List (Layer d d)} {K : Layer d d → NNReal}
    (h : ∀ l ∈ ls, l.HasLip (K l)) : (Layer.chain ls).HasLip (ls.map K).prod := by
  induction ls with
  | nil => exact HasLip.identity
  | cons l ls ih =>
    simp only [Layer.chain, List.map_cons, List.prod_cons]
    rw [mul_comm]
    exact HasLip.seq (h l List.mem_cons_self)
      (ih fun l' hl' => h l' (List.mem_cons_of_mem _ hl'))

/-! ### Explicit Lipschitz constants for ReLU and shallow networks -/

/-- Structurally recursive `ℓ∞` Lipschitz bound on `Layer a b`, certifying every ReLU
architecture (`l.IsReLU`). -/
noncomputable def reluLipConst : {a b : ℕ} → Layer a b → NNReal
  | _, _, .dense W _ => matInfNorm W
  | _, _, .act _ => 1
  | _, _, .softmax => 1 / 2
  | _, _, .layerNorm γ _ ε => layerNormLipConst γ ε
  | _, _, .rmsNorm γ ε => rmsNormLipConst γ ε
  | _, _, .glu _ => 0
  | _, _, .maxPool => 1
  | _, _, .identity => 1
  | _, _, .seq l₁ l₂ => l₂.reluLipConst * l₁.reluLipConst
  | _, _, .par l₁ l₂ => max l₁.reluLipConst l₂.reluLipConst
  | _, _, .concat l₁ l₂ => max l₁.reluLipConst l₂.reluLipConst
  | _, _, .residual l => 1 + l.reluLipConst

/-- Every ReLU architecture satisfies `HasLip` with its structurally computed constant
`reluLipConst`. -/
lemma hasLip_of_isReLU {a b : ℕ} {l : Layer a b} (h : l.IsReLU) : l.HasLip l.reluLipConst := by
  induction l with
  | dense W bias => exact HasLip.dense W bias
  | act σ =>
    have hσ : σ = NN.relu := h
    subst hσ
    exact HasLip.act lipschitzWith_relu
  | softmax => exact False.elim h
  | layerNorm _ _ _ => exact False.elim h
  | rmsNorm _ _ => exact False.elim h
  | glu _ => exact False.elim h
  | maxPool => exact False.elim h
  | identity => exact HasLip.identity
  | seq _ _ ih₁ ih₂ => exact HasLip.seq (ih₁ h.1) (ih₂ h.2)
  | par _ _ ih₁ ih₂ => exact HasLip.par (ih₁ h.1) (ih₂ h.2)
  | concat _ _ ih₁ ih₂ => exact HasLip.concat (ih₁ h.1) (ih₂ h.2)
  | residual _ ih => exact HasLip.residual (ih h)

/-- Every ReLU architecture is `l.reluLipConst`-Lipschitz in `ℓ∞` norm. -/
theorem lipschitzWith_of_isReLU {a b : ℕ} {l : Layer a b} (h : l.IsReLU) :
    LipschitzWith l.reluLipConst l.eval :=
  lipschitzWith_of_hasLip (hasLip_of_isReLU h)

/-- A single-hidden-layer network `Sequential(Linear, σ, Linear)` with `K`-Lipschitz
activation `σ` is `(matInfNorm C * K * matInfNorm W)`-Lipschitz in `ℓ∞` norm. -/
theorem lipschitzWith_shallow {d m k : ℕ} {σ : ℝ → ℝ} {K : NNReal} (hσ : LipschitzWith K σ)
    (W : Fin m → Fin d → ℝ) (b : Fin m → ℝ) (C : Fin k → Fin m → ℝ) :
    LipschitzWith (matInfNorm C * K * matInfNorm W) (shallow σ W b C).eval := by
  have h : (shallow σ W b C).HasLip (matInfNorm C * K * matInfNorm W) := by
    rw [mul_assoc]
    exact HasLip.seq (HasLip.seq (HasLip.dense W b) (HasLip.act hσ)) (HasLip.linear C)
  exact lipschitzWith_of_hasLip h

end Layer

end NN
end RigorousNN
