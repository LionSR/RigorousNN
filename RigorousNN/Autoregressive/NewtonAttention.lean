/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
module

public import RigorousNN.Autoregressive.AttentionSquaring
public import Mathlib.Analysis.CStarAlgebra.Matrix
public import Mathlib.Analysis.Matrix.Spectrum

/-!
# An inverse solver in one tied, signed attention head

The data summary is held in the keys. Queries and values are the current inverse
estimate. A linear skip gives a Newton–Schulz step. The residual squares exactly
even for a nonsymmetric matrix. A per-round arithmetic error leads to an explicit
perturbed scalar recurrence in the Euclidean operator norm.
-/

@[expose] public section

open Matrix
open scoped Matrix Matrix.Norms.L2Operator

namespace RigorousNN.Autoregressive.ParallelIteration

variable {D : Type*} [Fintype D] [DecidableEq D]

/-- Keep the rows of the transposed problem matrix in the keys of every round. -/
def inverseHead (A B : Matrix D D ℝ) : Matrix D D ℝ := B + B - rawHead B A.transpose B

/-- Right residual. Its action on a solution vector is its prediction error up to sign. -/
def inverseResidual (A B : Matrix D D ℝ) : Matrix D D ℝ := 1 - B * A

theorem inverseHead_residual (A B : Matrix D D ℝ) :
    inverseResidual A (inverseHead A B) = inverseResidual A B ^ 2 := by
  simp only [inverseResidual, inverseHead, rawHead, transpose_transpose]
  noncomm_ring

/-- All initial matrices are allowed. Approximate inversion results when the
initial residual has operator norm below one. -/
theorem tied_inverse_residual (A B : Matrix D D ℝ) (t : ℕ) :
    inverseResidual A ((inverseHead A)^[t] B) = inverseResidual A B ^ (2 ^ t) := by
  induction t with
  | zero => simp
  | succ t ih => rw [Function.iterate_succ_apply', inverseHead_residual, ih, ← pow_mul, pow_succ]

private theorem norm_apply (A : Matrix D D ℝ) (x : D → ℝ) :
    ‖WithLp.toLp 2 (A *ᵥ x)‖ ≤ ‖A‖ * ‖WithLp.toLp 2 x‖ :=
  A.l2_opNorm_mulVec (WithLp.toLp 2 x)

theorem inverse_prediction_error (A B : Matrix D D ℝ) (b z : D → ℝ) (hz : A *ᵥ z = b) :
    ‖WithLp.toLp 2 (z - B *ᵥ b)‖ ≤ ‖inverseResidual A B‖ * ‖WithLp.toLp 2 z‖ := by
  have he : inverseResidual A B *ᵥ z = z - B *ᵥ b := by
    rw [inverseResidual, sub_mulVec, one_mulVec, ← mulVec_mulVec, hz]
  rw [← he]
  exact norm_apply _ _

/-- The same approximation applies to all right-hand sides and all solution vectors. -/
theorem tied_inverse_error (A B : Matrix D D ℝ) (b z : D → ℝ) (hz : A *ᵥ z = b) (t : ℕ) :
    ‖WithLp.toLp 2 (z - ((inverseHead A)^[t] B) *ᵥ b)‖ ≤
      ‖inverseResidual A B‖ ^ (2 ^ t) * ‖WithLp.toLp 2 z‖ := by
  apply (inverse_prediction_error _ _ _ _ hz).trans
  rw [tied_inverse_residual]
  exact mul_le_mul_of_nonneg_right (norm_pow_le' _ (by positivity)) (norm_nonneg _)

/-- Exact operator norm of the initial residual for a real symmetric problem.
The function norm on the right takes the maximum absolute coordinate. -/
theorem scaled_identity_residual_norm (A : Matrix D D ℝ) (hA : A.IsHermitian) (η : ℝ) :
    ‖inverseResidual A (η • 1)‖ = ‖fun i => 1 - η * hA.eigenvalues i‖ := by
  let c := Unitary.conjStarAlgAut ℝ _ hA.eigenvectorUnitary
  have hc : A = c (diagonal hA.eigenvalues) := by
    simpa [c, RCLike.ofReal_real_eq_id] using hA.spectral_theorem
  have he : inverseResidual A (η • 1) = c (diagonal fun i => 1 - η * hA.eigenvalues i) := by
    rw [inverseResidual, Matrix.smul_mul, Matrix.one_mul]
    have hd : diagonal (fun i => 1 - η * hA.eigenvalues i) =
        1 - η • diagonal hA.eigenvalues := by
      ext i j
      by_cases hij : i = j <;> simp [hij]
    rw [hd, map_sub, map_one, map_smul, ← hc]
  rw [he]
  simp [c, Unitary.conjStarAlgAut_apply, ← Unitary.coe_star, CStarRing.norm_mul_coe_unitary,
    CStarRing.norm_coe_unitary_mul]

/-- A spectral interval gives the classical balanced step size and its uniform
contraction factor. It also covers a singleton interval, including its zero residual. -/
theorem balanced_residual_le (A : Matrix D D ℝ) (hA : A.IsHermitian) {μ L : ℝ}
    (hμ : 0 < μ) (hL : μ ≤ L) (hb : ∀ i, μ ≤ hA.eigenvalues i ∧ hA.eigenvalues i ≤ L) :
    ‖inverseResidual A ((2 / (L + μ)) • 1)‖ ≤ (L - μ) / (L + μ) := by
  rw [scaled_identity_residual_norm A hA]
  have hden : 0 < L + μ := by linarith
  apply (pi_norm_le_iff_of_nonneg (div_nonneg (by linarith) hden.le)).mpr
  intro i
  rw [Real.norm_eq_abs, abs_le]
  obtain ⟨hlo, hhi⟩ := hb i
  constructor <;> field_simp [hden.ne'] <;> linarith

/-- An additive error in an implemented head enters only once, after the residual squares. -/
theorem inverseHead_perturbed (A B E : Matrix D D ℝ) :
    inverseResidual A (inverseHead A B + E) = inverseResidual A B ^ 2 - E * A := by
  rw [← inverseHead_residual]
  simp [inverseResidual, Matrix.add_mul, sub_sub]

/-- Worst-case residual recurrence for approximate arithmetic in the working array. -/
theorem inverseHead_perturbed_norm (A B E : Matrix D D ℝ) :
    ‖inverseResidual A (inverseHead A B + E)‖ ≤ ‖inverseResidual A B‖ ^ 2 + ‖E‖ * ‖A‖ := by
  rw [inverseHead_perturbed]
  exact (norm_sub_le _ _).trans (add_le_add (norm_pow_le' _ (by positivity)) (norm_mul_le _ _))

end RigorousNN.Autoregressive.ParallelIteration
