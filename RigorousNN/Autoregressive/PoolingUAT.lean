/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
import RigorousNN.Autoregressive.LinearAttention
import RigorousNN.FNN.Cybenko

/-!
# Sharp head count for continuous positional softmax pooling

A bank of `H` scalar heads pools `n` real token values using position-only
scores. A single-hidden-layer ReLU network reads the vector of pooled values.
The bank has universal approximation on all compact subsets precisely at
`H ≥ n`. For sufficiency, one fixed choice of scalar queries and keys works for
all targets. For necessity, the same continuous target defeats every smaller
bank, even if the readout is chosen without continuity constraints.
-/

namespace RigorousNN.Autoregressive.Attention

open RigorousNN.FNN
open RigorousNN.NN
open scoped Matrix

/-- Scalar value pooling. Row `i` is the full-context output of scalar head `i`;
the scalar positional keys are shared across heads. -/
noncomputable def poolingBank {H n : ℕ} (q : Fin H → ℝ) (k : Fin n → ℝ) :
    Matrix (Fin H) (Fin n) ℝ := softmax (Matrix.of fun i j => q i * k j)

/-- Uniform ReLU approximation after a fixed bank of linear summaries. -/
def universalAfter {H n : ℕ} (A : Matrix (Fin H) (Fin n) ℝ) : Prop :=
  ∀ (K : Set (Fin n → ℝ)), IsCompact K → ∀ f : (Fin n → ℝ) → ℝ, ContinuousOn f K →
    ∀ ε : ℝ, 0 < ε → ∃ g ∈ fnnSpace H relu, ∀ x ∈ K, |f x - g (A *ᵥ x)| < ε

private theorem readout_comp_matrix {H n : ℕ} {σ : ℝ → ℝ} (B : Matrix (Fin n) (Fin H) ℝ)
    {f : (Fin n → ℝ) → ℝ} (hf : f ∈ fnnSpace n σ) : f ∘ B.mulVec ∈ fnnSpace H σ := by
  obtain ⟨m, weights, biases, outWeights, hnet⟩ := mem_fnnSpace_iff.mp hf
  let W : Matrix (Fin m) (Fin n) ℝ := Matrix.of weights
  refine mem_fnnSpace_iff.mpr ⟨m, W * B, biases, outWeights, fun x => ?_⟩
  rw [Function.comp_apply, ← hnet]
  apply Finset.sum_congr rfl
  intro j _
  have hrow := congrFun (Matrix.mulVec_mulVec x W B) j
  change outWeights j * σ (((W * B) *ᵥ x) j + biases j) =
    outWeights j * σ ((W *ᵥ B *ᵥ x) j + biases j)
  rw [hrow]

private theorem universalAfter_of_injective {H n : ℕ} (A : Matrix (Fin H) (Fin n) ℝ)
    (hi : Function.Injective A.mulVec) : universalAfter A := by
  obtain ⟨B, hB⟩ := A.mulVecLin.exists_leftInverse_of_injective (LinearMap.ker_eq_bot.mpr hi)
  intro K hK f hf ε hε
  obtain ⟨g, hg, happrox⟩ := relu_uat hK f hf hε
  refine ⟨g ∘ (LinearMap.toMatrix' B).mulVec, readout_comp_matrix _ hg, fun x hx => ?_⟩
  rw [Function.comp_apply, LinearMap.toMatrix'_mulVec]
  have hleft : B (A *ᵥ x) = x := LinearMap.congr_fun hB x
  simpa [hleft] using happrox x hx

private theorem exists_unit_kernel {H n : ℕ} (A : Matrix (Fin H) (Fin n) ℝ)
    (h : ¬ Function.Injective A.mulVec) : ∃ u, ‖u‖ = 1 ∧ A *ᵥ u = 0 := by
  have hker : A.mulVecLin.ker ≠ ⊥ := fun he => h (LinearMap.ker_eq_bot.mp he)
  obtain ⟨v, hv, hv₀⟩ := A.mulVecLin.ker.ne_bot_iff.mp hker
  have hvnorm : ‖v‖ ≠ 0 := norm_ne_zero_iff.mpr hv₀
  refine ⟨(‖v‖⁻¹ : ℝ) • v, ?_, ?_⟩
  · simp [norm_smul, hvnorm]
  · change A *ᵥ v = 0 at hv
    simp [Matrix.mulVec_smul, hv]

/-- Any noninjective bank misses the sup-norm target at some point of the
unit cube by at least `1/2`, for every downstream readout. -/
theorem pooling_half_error {H n : ℕ} (A : Matrix (Fin H) (Fin n) ℝ)
    (hi : ¬ Function.Injective A.mulVec) (g : (Fin H → ℝ) → ℝ) :
    ∃ x ∈ Metric.closedBall (0 : Fin n → ℝ) 1, 1 / 2 ≤ |‖x‖ - g (A *ᵥ x)| := by
  obtain ⟨u, hu, hzero⟩ := exists_unit_kernel A hi
  by_cases h : 1 / 2 ≤ |g 0|
  · exact ⟨0, by simp, by simpa using h⟩
  · refine ⟨u, by simpa [Metric.mem_closedBall, dist_zero_right] using hu.le, ?_⟩
    rw [hu, hzero]
    have hg := (abs_lt.mp (lt_of_not_ge h)).2
    linarith [le_abs_self (1 - g 0)]

/-- A constant ReLU readout attains the lower bound. It equals one half and
has worst-case error at most one half on the same unit cube. -/
theorem pooling_half_error_attained {H n : ℕ} (A : Matrix (Fin H) (Fin n) ℝ) :
    ∃ g ∈ fnnSpace H relu, ∀ x ∈ Metric.closedBall (0 : Fin n → ℝ) 1,
      |‖x‖ - g (A *ᵥ x)| ≤ 1 / 2 := by
  refine ⟨fun _ => 1 / 2, ?_, ?_⟩
  · simpa [relu] using mem_fnnSpace_singleUnit (d := H) relu (1 / 2) 0 1
  · intro x hx
    have hx' : ‖x‖ ≤ 1 := by simpa [Metric.mem_closedBall] using hx
    rw [abs_le]
    constructor <;> linarith [norm_nonneg x]

/-- An arbitrary content-independent scalar pooling matrix admits a universal
ReLU readout on compacts precisely when it retains every input direction. -/
theorem universalAfter_iff_injective {H n : ℕ} (A : Matrix (Fin H) (Fin n) ℝ) :
    universalAfter A ↔ Function.Injective A.mulVec := by
  refine ⟨fun hu => ?_, universalAfter_of_injective A⟩
  by_contra hi
  obtain ⟨g, _, hg⟩ := hu _ (isCompact_closedBall 0 1) (fun x => ‖x‖)
    continuous_norm.continuousOn (1 / 2) (by norm_num)
  obtain ⟨x, hx, herr⟩ := pooling_half_error A hi g
  exact (hg x hx).not_ge herr

private theorem positionalSquare_injective (n : ℕ) :
    Function.Injective (poolingBank (fun i : Fin n => (i.val : ℝ))
      (fun j : Fin n => (j.val : ℝ))).mulVec := by
  let A := poolingBank (fun i : Fin n => (i.val : ℝ)) (fun j : Fin n => (j.val : ℝ))
  have hrank : A.rank = n := scalar_softmax_rank _ fun i j hij => Fin.ext (Nat.cast_injective hij)
  have hdim := A.mulVecLin.finrank_range_add_finrank_ker
  change A.rank + Module.finrank ℝ A.mulVecLin.ker = _ at hdim
  rw [hrank, Module.finrank_fin_fun] at hdim
  have hker : A.mulVecLin.ker = ⊥ := Submodule.finrank_eq_zero.mp (by omega)
  exact LinearMap.ker_eq_bot.mp hker

/-- All targets share the same positional scalar bank with `q_i=i`, `k_j=j`.
The first `n` rows form an invertible row-scaled Vandermonde matrix. -/
theorem fixed_positional_pooling_uat {H n : ℕ} (hn : n ≤ H) :
    universalAfter (poolingBank (fun i : Fin H => (i.val : ℝ)) (fun j : Fin n => (j.val : ℝ))) := by
  apply universalAfter_of_injective
  intro x y he
  apply positionalSquare_injective n
  funext i
  exact congrFun he (i.castLE hn)

/-- The number of scalar pooling heads is sharp, even when their parameters
can be selected separately for every target and tolerance. -/
theorem positional_pooling_universal_iff (H n : ℕ) :
    (∀ (K : Set (Fin n → ℝ)), IsCompact K → ∀ f : (Fin n → ℝ) → ℝ, ContinuousOn f K →
      ∀ ε : ℝ, 0 < ε → ∃ (q : Fin H → ℝ) (k : Fin n → ℝ) (g : (Fin H → ℝ) → ℝ),
        g ∈ fnnSpace H relu ∧ ∀ x ∈ K, |f x - g (poolingBank q k *ᵥ x)| < ε) ↔ n ≤ H := by
  refine ⟨fun hU => ?_, fun hn K hK f hf ε hε => ?_⟩
  · by_contra! h
    obtain ⟨q, k, g, _, hg⟩ := hU _ (isCompact_closedBall 0 1) (fun x => ‖x‖)
      continuous_norm.continuousOn (1 / 2) (by norm_num)
    have hi : ¬ Function.Injective (poolingBank q k).mulVec := by
      intro hj
      have hdim := LinearMap.finrank_le_finrank_of_injective (f := (poolingBank q k).mulVecLin) hj
      simp only [Module.finrank_fin_fun] at hdim
      omega
    obtain ⟨x, hx, herr⟩ := pooling_half_error _ hi g
    exact (hg x hx).not_ge herr
  · obtain ⟨g, hg, hbound⟩ := fixed_positional_pooling_uat hn K hK f hf ε hε
    exact ⟨_, _, g, hg, hbound⟩

end RigorousNN.Autoregressive.Attention
