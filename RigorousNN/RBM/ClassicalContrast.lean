/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
import RigorousNN.RBM.BoundedRangeContrast

/-!
# Real RBM distributions as complex RBM amplitudes

A real restricted Boltzmann machine assigns the positive weight
`exp (a · v) * ∏ j, (1 + exp (θ j v))` to a visible configuration. Casting its
parameters to the complex numbers gives a complex RBM whose amplitude is that
weight, so the statements about log-amplitudes of complex RBMs apply to the
log-probabilities of classical RBM distributions.

## Main results

* `RealBinaryRBM.toComplex`, `RealBinaryRBM.eval_toComplex` — the embedding.
* `RealBinaryRBM.log_norm_eval_toComplex` — log-modulus equals log-weight.
* `realRBM_contrast_lower_bound` — a real RBM whose hidden angles are bounded by
  `B` and whose log-weights separate the two classes of the Walsh--Hadamard
  pattern by `Γ` needs `m` hidden units with
  `Γ / 2 * 2 ^ L ≤ (A + |τ| + m (B + 1 + exp (4 (B + 1)))) √(2 ^ L)`.
  Normalizing the weights to probabilities shifts `τ` by `log Z` only.
-/

open scoped BigOperators

namespace RigorousNN
namespace RBM

/-- Cast the parameters of a real RBM to the complex numbers. -/
def RealBinaryRBM.toComplex {n m : ℕ} (rbm : RealBinaryRBM n m) : BinaryRBM n m where
  scale := 0
  visBias := fun i => (rbm.visBias i : ℂ)
  hidBias := fun j => (rbm.hidBias j : ℂ)
  weights := fun j i => (rbm.weights j i : ℂ)

lemma bitVal_eq_ofReal_bitReal (b : Fin 2) : bitVal b = ((bitReal b : ℝ) : ℂ) := by
  simp [bitVal, bitReal]

/-- The complex hidden angle of the embedding is the real hidden angle. -/
lemma RealBinaryRBM.theta_toComplex {n m : ℕ} (rbm : RealBinaryRBM n m)
    (v : Fin n → Fin 2) (j : Fin m) :
    rbm.toComplex.theta v j = ((rbm.theta v j : ℝ) : ℂ) := by
  simp only [BinaryRBM.theta, RealBinaryRBM.theta, RealBinaryRBM.toComplex,
    bitVal_eq_ofReal_bitReal]
  push_cast
  rfl

/-- The amplitude of the embedded RBM is the Boltzmann weight. -/
theorem RealBinaryRBM.eval_toComplex {n m : ℕ} (rbm : RealBinaryRBM n m)
    (v : Fin n → Fin 2) : rbm.toComplex.eval v = ((rbm.weight v : ℝ) : ℂ) := by
  rw [BinaryRBM.eval_eq_prod, RealBinaryRBM.weight_eq_prod]
  simp only [RealBinaryRBM.theta_toComplex]
  simp only [RealBinaryRBM.toComplex, bitVal_eq_ofReal_bitReal, zero_add]
  push_cast
  rfl

/-- The log-modulus of the embedded amplitude is the log-weight. -/
theorem RealBinaryRBM.log_norm_eval_toComplex {n m : ℕ} (rbm : RealBinaryRBM n m)
    (v : Fin n → Fin 2) :
    Real.log ‖rbm.toComplex.eval v‖ = Real.log (rbm.weight v) := by
  rw [RealBinaryRBM.eval_toComplex, Complex.norm_real, Real.norm_eq_abs,
    abs_of_pos (rbm.weight_pos v)]


/-- **Classical RBMs with bounded hidden angles.** Let a real RBM on `2 L` visible
units have hidden angles `|θ j v| ≤ B` and visible biases with
`∑ i, |a i| ≤ A`. If its log-weight is at least `τ + Γ / 2` on the configurations
with `ψ_L v = -1` and at most `τ - Γ / 2` on those with `ψ_L v = 1`, where
`ψ_L v = (-1) ^ (∑ r, v r * v (L + r))`, then
`Γ / 2 * 2 ^ L ≤ (A + |τ| + m (B + 1 + exp (4 (B + 1)))) √(2 ^ L)`.

The same holds for the normalized distribution with `τ` replaced by
`τ - log Z`. For fixed `Γ, A, τ, B` the number of hidden units grows like
`2 ^ (L / 2)`. -/
theorem realRBM_contrast_lower_bound {L m : ℕ} (rbm : RealBinaryRBM (2 * L) m)
    {B A τ Γ : ℝ} (hB0 : 0 ≤ B) (hB : ∀ v j, |rbm.theta v j| ≤ B)
    (hA : ∑ i, |rbm.visBias i| ≤ A)
    (hallowed : ∀ v, (volumeLawRBM L).eval v = -1 → τ + Γ / 2 ≤ Real.log (rbm.weight v))
    (hforbidden : ∀ v, (volumeLawRBM L).eval v = 1 → Real.log (rbm.weight v) ≤ τ - Γ / 2) :
    Γ / 2 * 2 ^ L ≤
      (A + |τ| + m * (B + 1 + Real.exp (4 * (B + 1)))) * Real.sqrt (2 ^ L) := by
  have hfactor : ∀ v j, ‖1 + Complex.exp (rbm.toComplex.theta v j)‖ =
      1 + Real.exp (rbm.theta v j) := by
    intro v j
    rw [RealBinaryRBM.theta_toComplex, ← Complex.ofReal_exp, ← Complex.ofReal_one,
      ← Complex.ofReal_add, Complex.norm_real, Real.norm_eq_abs,
      abs_of_pos (by positivity)]
  have hrange : ∀ v j, Real.exp (-(B + 1)) ≤ ‖1 + Complex.exp (rbm.toComplex.theta v j)‖ ∧
      ‖1 + Complex.exp (rbm.toComplex.theta v j)‖ ≤ Real.exp (B + 1) := by
    intro v j
    rw [hfactor]
    have hθ := (abs_le.mp (hB v j)).2
    constructor
    · have h1 : Real.exp (-(B + 1)) ≤ 1 := Real.exp_le_one_iff.mpr (by linarith)
      linarith [Real.exp_pos (rbm.theta v j)]
    · have he : 2 ≤ Real.exp 1 := by linarith [Real.add_one_le_exp (1 : ℝ)]
      have heB : 1 ≤ Real.exp B := Real.one_le_exp hB0
      have hle : Real.exp (rbm.theta v j) ≤ Real.exp B := Real.exp_le_exp.mpr hθ
      rw [Real.exp_add]
      nlinarith
  have hA' : |rbm.toComplex.scale.re| + ∑ i, |(rbm.toComplex.visBias i).re| ≤ A := by
    simpa [RealBinaryRBM.toComplex] using hA
  exact rbm_boundedRange_contrast_lower_bound rbm.toComplex (by linarith) hrange hA'
    (fun v hv => by rw [RealBinaryRBM.log_norm_eval_toComplex]; exact hallowed v hv)
    (fun v hv => by rw [RealBinaryRBM.log_norm_eval_toComplex]; exact hforbidden v hv)

end RBM
end RigorousNN
