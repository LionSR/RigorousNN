/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
module

public import RigorousNN.Autoregressive.RidgeAttention
public import RigorousNN.Autoregressive.ChebyshevMinimax

/-!
# Convergence for arbitrary in-context ridge datasets

The feature matrix of the actual examples supplies a spectral interval for the
normal system even when the design is singular. Both tied inverse iteration and
scaled Chebyshev iteration converge to the unique empirical ridge minimizer.
-/

@[expose] public section

open Matrix
open scoped Matrix Matrix.Norms.L2Operator

namespace RigorousNN.Autoregressive.ParallelIteration

variable {N D : Type*} [Fintype N] [Fintype D] [DecidableEq D]

/-- An interval valid on every dataset. The norm of the design is its Euclidean
operator norm. It may be replaced by any available upper bound. -/
theorem ridge_spectral_interval (X : Matrix N D ℝ) {lam : ℝ} (hlam : 0 < lam) :
    ∀ i, lam ≤ (normalMatrix_posDef X hlam).isHermitian.eigenvalues i ∧
      (normalMatrix_posDef X hlam).isHermitian.eigenvalues i ≤ lam + ‖X‖ ^ 2 := by
  intro i
  let H := (normalMatrix_posDef X hlam).isHermitian
  let v := H.eigenvectorBasis i
  have hn : ‖v‖ = 1 := H.eigenvectorBasis.orthonormal.norm_eq_one _
  have hv0 : (WithLp.ofLp v : D → ℝ) ≠ 0 :=
    (WithLp.ofLp_eq_zero 2).ne.mpr (H.eigenvectorBasis.orthonormal.ne_zero i)
  have he : (X.transpose * X) *ᵥ WithLp.ofLp v = (H.eigenvalues i - lam) • WithLp.ofLp v := by
    have h := H.mulVec_eigenvectorBasis i
    change (X.transpose * X + lam • 1) *ᵥ WithLp.ofLp v = H.eigenvalues i • WithLp.ofLp v at h
    rw [add_mulVec, smul_mulVec, one_mulVec] at h
    rw [sub_smul]
    exact eq_sub_of_add_eq h
  have hdot : 0 < WithLp.ofLp v ⬝ᵥ WithLp.ofLp v := by
    simpa using (dotProduct_star_self_pos_iff.mpr hv0)
  have hG : (X.transpose * X).PosSemidef := by simpa using posSemidef_conjTranspose_mul_self X
  have hnon : 0 ≤ (H.eigenvalues i - lam) * (WithLp.ofLp v ⬝ᵥ WithLp.ofLp v) := by
    simpa [he, dotProduct_smul] using hG.dotProduct_mulVec_nonneg (WithLp.ofLp v)
  have hv' := (X.transpose * X).l2_opNorm_mulVec v
  change ‖WithLp.toLp 2 ((X.transpose * X) *ᵥ WithLp.ofLp v)‖ ≤ ‖X.transpose * X‖ * ‖v‖ at hv'
  have hnorm : ‖X.transpose * X‖ = ‖X‖ ^ 2 := by
    simpa [pow_two] using l2_opNorm_conjTranspose_mul_self X
  rw [he, WithLp.toLp_smul, WithLp.toLp_ofLp, norm_smul, Real.norm_eq_abs, hnorm, hn, mul_one,
    mul_one] at hv'
  have hlo := (mul_nonneg_iff_of_pos_right hdot).mp hnon
  exact ⟨sub_nonneg.mp hlo, by linarith [(abs_le.mp hv').2]⟩

/-- A single fixed inverse head produces a parameter estimate for the true
empirical minimizer at the stated rate. The same approximate inverse works for
all labels on this feature design. -/
theorem ridge_inverse_guarantee (X : Matrix N D ℝ) (y : N → ℝ) {lam : ℝ} (hlam : 0 < lam) :
    let A := normalMatrix X lam
    let L := lam + ‖X‖ ^ 2
    ∃ z, (∀ w, w ≠ z → ridgeLoss X y lam z < ridgeLoss X y lam w) ∧ ∀ t : ℕ,
      ‖WithLp.toLp 2 (z - ((inverseHead A)^[t] ((2 / (L + lam)) • 1)) *ᵥ
        (X.transpose *ᵥ y))‖ ≤
          ((L - lam) / (L + lam)) ^ (2 ^ t) * ‖WithLp.toLp 2 z‖ := by
  obtain ⟨z, hz, hopt⟩ := exists_ridge_solution X y hlam
  refine ⟨z, hopt, fun t => ?_⟩
  have h := balanced_residual_le _ (normalMatrix_posDef X hlam).isHermitian hlam
    (by linarith [sq_nonneg ‖X‖] : lam ≤ lam + ‖X‖ ^ 2) (ridge_spectral_interval X hlam)
  exact (tied_inverse_error _ _ _ _ hz t).trans (mul_le_mul_of_nonneg_right
    (pow_le_pow_left₀ (norm_nonneg _) h _) (norm_nonneg _))

/-- The two-head polynomial solver uses the square root of the same condition
bound. Its output-dependent readout divisor stays in the interval `[1,2]`. -/
theorem ridge_chebyshev_guarantee (X : Matrix N D ℝ) (y : N → ℝ) {lam : ℝ} (hlam : 0 < lam) :
    let u := Real.sqrt lam
    let v := Real.sqrt (lam + ‖X‖ ^ 2)
    let q := (v - u) / (v + u)
    let M := chebStart (normalMatrix X lam) (X.transpose *ᵥ y) q (4 / (v + u) ^ 2)
    ∃ z, (∀ w, w ≠ z → ridgeLoss X y lam z < ridgeLoss X y lam w) ∧
      ∀ (w : D → ℝ) (t : ℕ), let out := (chebState M q t).1 *ᵥ homogeneous w
        1 ≤ out (.inr ()) ∧ out (.inr ()) ≤ 2 ∧
        ‖WithLp.toLp 2 (readHomogeneous out - z)‖ ≤ chebRate q t * ‖WithLp.toLp 2 (w - z)‖ := by
  obtain ⟨z, hz, hopt⟩ := exists_ridge_solution X y hlam
  refine ⟨z, hopt, fun w t => ?_⟩
  have hL : lam ≤ lam + ‖X‖ ^ 2 := by linarith [sq_nonneg ‖X‖]
  apply tied_chebyshev_solve _ (normalMatrix_posDef X hlam).isHermitian _ _ _ hz
    (Real.sqrt_pos.mpr hlam) (Real.sqrt_le_sqrt hL) _ t
  simpa [Real.sq_sqrt hlam.le, Real.sq_sqrt (hlam.le.trans hL)] using ridge_spectral_interval X hlam

end RigorousNN.Autoregressive.ParallelIteration
