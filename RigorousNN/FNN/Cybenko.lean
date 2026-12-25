/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
import Mathlib.Analysis.Polynomial.Basic
import RigorousNN.FNN.LLPS

/-!
# Universal approximation with sigmoidal activations and ReLU

A sigmoidal function has the limits `0` at `-∞` and `1` at `+∞`, and no polynomial has both.
Hence Cybenko's (1989) theorem for continuous sigmoidal activations (`cybenko_uat`) follows from
the theorem of Leshno, Lin, Pinkus and Schocken. The ramp `ReLU(t) - ReLU(t - 1)` is sigmoidal,
which gives the theorem for `ReLU` (`relu_uat`). The same holds for `n`-qubit quantum state
vectors (`sigmoidal_quantum_state_uat`, `relu_quantum_state_uat`).
-/

open scoped BigOperators Topology

namespace RigorousNN
namespace FNN

open RigorousNN.NN

/-- A sigmoidal function is not a polynomial. -/
lemma _root_.RigorousNN.NN.IsSigmoidal.not_polynomial {σ : ℝ → ℝ} (hsig : IsSigmoidal σ) :
    ¬ ∃ p : Polynomial ℝ, ∀ t : ℝ, σ t = p.eval t := by
  rintro ⟨p, hp⟩
  obtain rfl : σ = fun t => p.eval t := funext hp
  obtain ⟨hlead, hdeg⟩ := (p.tendsto_nhds_iff).mp hsig.2
  rw [Polynomial.eq_C_of_degree_le_zero hdeg, Polynomial.leadingCoeff_C] at hlead
  have h : Filter.Tendsto (fun _ : ℝ => (1 : ℝ)) Filter.atBot (𝓝 0) := by
    have h0 := hsig.1
    rwa [Polynomial.eq_C_of_degree_le_zero hdeg, hlead, funext fun t => Polynomial.eval_C] at h0
  exact one_ne_zero (tendsto_nhds_unique tendsto_const_nhds h)

/-- One-dimensional Cybenko approximation: single-hidden-layer networks with any
continuous sigmoidal activation are uniformly dense in `C([a, b], ℝ)`. -/
theorem sigmoidal_oneDim_uat {σ : ℝ → ℝ} (hcont : Continuous σ) (hsig : IsSigmoidal σ)
    (a b : ℝ) (g : ℝ → ℝ) (hg : ContinuousOn g (Set.Icc a b)) {ε : ℝ} (hε : 0 < ε) :
    ∃ u ∈ fnnSpace 1 σ, ∀ t ∈ Set.Icc a b, |g t - u (fun _ => t)| < ε :=
  llps_oneDim_uat hcont hsig.not_polynomial a b g hg hε

/-- **Cybenko's Universal Approximation Theorem (1989)**: single-hidden-layer
feedforward networks with any continuous sigmoidal activation `σ` uniformly
approximate every continuous function on every compact subset `K ⊂ ℝ^d`. -/
theorem cybenko_uat {σ : ℝ → ℝ} (hcont : Continuous σ) (hsig : IsSigmoidal σ)
    {d : ℕ} {K : Set (Fin d → ℝ)} (hK : IsCompact K)
    (f : (Fin d → ℝ) → ℝ) (hf : ContinuousOn f K) {ε : ℝ} (hε : 0 < ε) :
    ∃ u ∈ fnnSpace d σ, ∀ x ∈ K, |f x - u x| < ε :=
  uat_of_oneDim (fun a b g hg _ hδ => sigmoidal_oneDim_uat hcont hsig a b g hg hδ) hK f hf hε

/-- **Universal Approximation Theorem for ReLU Networks**: single-hidden-layer
`ReLU` networks uniformly approximate every continuous function on every compact
subset `K ⊂ ℝ^d`. -/
theorem relu_uat {d : ℕ} {K : Set (Fin d → ℝ)} (hK : IsCompact K)
    (f : (Fin d → ℝ) → ℝ) (hf : ContinuousOn f K) {ε : ℝ} (hε : 0 < ε) :
    ∃ u ∈ fnnSpace d relu, ∀ x ∈ K, |f x - u x| < ε := by
  rcases cybenko_uat continuous_ramp isSigmoidal_ramp hK f hf hε with ⟨u, hu, hbound⟩
  exact ⟨u, mem_fnnSpace_relu_of_ramp hu, hbound⟩

/-- **Universal Approximation Theorem for the logistic sigmoid**: `Sequential(Linear,
Sigmoid, Linear)` layers uniformly approximate every continuous function on every compact
subset `K ⊂ ℝ^d`. -/
theorem logistic_uat {d : ℕ} {K : Set (Fin d → ℝ)} (hK : IsCompact K)
    (f : (Fin d → ℝ) → ℝ) (hf : ContinuousOn f K) {ε : ℝ} (hε : 0 < ε) :
    ∃ u ∈ fnnSpace d Real.sigmoid, ∀ x ∈ K, |f x - u x| < ε :=
  cybenko_uat continuous_sigmoid isSigmoidal_sigmoid hK f hf hε

/-- Universal approximation of arbitrary `n`-qubit quantum state vectors by
single-hidden-layer networks with any continuous sigmoidal activation `σ`,
in both `ℓ^∞` and `ℓ^2` norms. -/
theorem sigmoidal_quantum_state_uat {σ : ℝ → ℝ} (hcont : Continuous σ) (hsig : IsSigmoidal σ)
    {n : ℕ} (ψ : (Fin n → Fin 2) → ℂ) {ε : ℝ} (hε : 0 < ε) :
    ∃ uRe ∈ fnnSpace n σ, ∃ uIm ∈ fnnSpace n σ,
      let u : (Fin n → Fin 2) → ℂ := fun v =>
        (uRe (bitEmbed v) : ℂ) + (uIm (bitEmbed v) : ℂ) * Complex.I
      (∀ v, ‖ψ v - u v‖ < ε) ∧
      Real.sqrt (∑ v : Fin n → Fin 2, ‖ψ v - u v‖ ^ 2) < ε :=
  quantum_state_uat_of_universal (fun _ hK f hf _ hδ => cybenko_uat hcont hsig hK f hf hδ) ψ hε

/-- Universal approximation of arbitrary `n`-qubit quantum state vectors by
single-hidden-layer `ReLU` networks in both `ℓ^∞` and `ℓ^2` norms. -/
theorem relu_quantum_state_uat {n : ℕ} (ψ : (Fin n → Fin 2) → ℂ) {ε : ℝ} (hε : 0 < ε) :
    ∃ uRe ∈ fnnSpace n relu, ∃ uIm ∈ fnnSpace n relu,
      let u : (Fin n → Fin 2) → ℂ := fun v =>
        (uRe (bitEmbed v) : ℂ) + (uIm (bitEmbed v) : ℂ) * Complex.I
      (∀ v, ‖ψ v - u v‖ < ε) ∧
      Real.sqrt (∑ v : Fin n → Fin 2, ‖ψ v - u v‖ ^ 2) < ε := by
  rcases sigmoidal_quantum_state_uat continuous_ramp isSigmoidal_ramp ψ hε with
    ⟨uRe, huRe, uIm, huIm, h1, h2⟩
  exact ⟨uRe, mem_fnnSpace_relu_of_ramp huRe, uIm, mem_fnnSpace_relu_of_ramp huIm, h1, h2⟩

end FNN
end RigorousNN
