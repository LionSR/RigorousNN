/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
module

public import RigorousNN.Autoregressive.AttentionSquaring
public import Mathlib.Algebra.Order.Star.Real
public import Mathlib.Analysis.Matrix.PosDef
public import Mathlib.Data.Matrix.ColumnRowPartitioned

/-!
# In-context ridge regression from signed dot-product attention

One read over labeled examples computes the parameter-dependent least-squares
gradient. A second construction reads the two sufficient statistics once and
keeps a square array of working tokens to parallelize subsequent updates.
-/

@[expose] public section

open Matrix
open scoped Matrix BigOperators

namespace RigorousNN.Autoregressive.ParallelIteration

variable {N D : Type*} [Fintype N] [Fintype D]

/-- The value/feature row stores one training pair. -/
def examples (X : Matrix N D ℝ) (y : N → ℝ) : Matrix N (D ⊕ Unit) ℝ :=
  fromCols X (Matrix.of fun i _ => y i)

/-- A variable query gives the gradient of the half squared loss through one read.
Each labeled example is a key and its unaugmented feature vector is the value. -/
theorem gradient_read (X : Matrix N D ℝ) (y : N → ℝ) (w : D → ℝ) :
    rawHead (Matrix.of fun (_ : Unit) => Sum.elim w fun _ : Unit => (-1 : ℝ))
      (examples X y) X () = X.transpose *ᵥ (X *ᵥ w - y) := by
  funext j
  simp only [rawHead, Matrix.mul_apply, Matrix.transpose_apply, Matrix.of_apply, examples,
    Fintype.sum_sum_type, Matrix.fromCols_apply_inl, Matrix.fromCols_apply_inr, Sum.elim_inl,
    Sum.elim_inr, Fintype.sum_unique, neg_one_mul, Matrix.mulVec, dotProduct, Pi.sub_apply]
  apply Finset.sum_congr rfl
  intro i _
  simp only [mul_comm (w _) (X i _), sub_eq_add_neg]
  ring

/-- Positional basis queries read the complete sufficient statistics in a single head. -/
theorem sufficient_statistics_read [DecidableEq D] (X : Matrix N D ℝ) (y : N → ℝ) :
    rawHead (1 : Matrix D D ℝ) X (examples X y) =
      examples (X.transpose * X) (X.transpose *ᵥ y) := by
  simp only [rawHead, Matrix.one_mul, examples, mul_fromCols]
  rfl

variable [DecidableEq D]

/-- The ridge normal matrix for the unaveraged loss. -/
def normalMatrix (X : Matrix N D ℝ) (lam : ℝ) : Matrix D D ℝ := X.transpose * X + lam • 1

omit [Fintype D] in
theorem normalMatrix_posDef [Finite D] (X : Matrix N D ℝ) {lam : ℝ} (hlam : 0 < lam) :
    (normalMatrix X lam).PosDef := by
  let := Fintype.ofFinite D
  apply Matrix.PosDef.posSemidef_add
  · simpa using Matrix.posSemidef_conjTranspose_mul_self X
  · exact Matrix.PosDef.one.smul hlam

/-- Squared empirical loss with squared parameter penalty. -/
def ridgeLoss (X : Matrix N D ℝ) (y : N → ℝ) (lam : ℝ) (w : D → ℝ) : ℝ :=
  (X *ᵥ w - y) ⬝ᵥ (X *ᵥ w - y) + lam * (w ⬝ᵥ w)

/-- Completing the square identifies both empirical risk and the penalty in the
excess objective. The identity also holds for an unregularized normal-equation solution. -/
theorem ridgeLoss_excess (X : Matrix N D ℝ) (y : N → ℝ) (lam : ℝ) (w z : D → ℝ)
    (hz : normalMatrix X lam *ᵥ z = X.transpose *ᵥ y) :
    ridgeLoss X y lam w - ridgeLoss X y lam z =
      (w - z) ⬝ᵥ (normalMatrix X lam *ᵥ (w - z)) := by
  have cross := congrArg (fun v => w ⬝ᵥ v) hz
  have self := congrArg (fun v => z ⬝ᵥ v) hz
  simp only [normalMatrix, add_mulVec, smul_mulVec, one_mulVec, ← mulVec_mulVec,
    dotProduct_add, dotProduct_smul, smul_eq_mul, dotProduct_transpose_mulVec] at cross self
  simp only [ridgeLoss, normalMatrix, add_mulVec, smul_mulVec, one_mulVec,
    ← mulVec_mulVec, dotProduct_add, dotProduct_smul, smul_eq_mul,
    dotProduct_transpose_mulVec, mulVec_sub, dotProduct_sub, sub_dotProduct]
  rw [dotProduct_comm (X *ᵥ w) y, dotProduct_comm (X *ᵥ z) y,
    dotProduct_comm (X *ᵥ w) (X *ᵥ z), dotProduct_comm w z]
  rw [dotProduct_comm w z] at cross
  linarith

/-- Every positive penalty and every dataset have a unique ridge minimizer, including
singular training designs and fewer observations than parameters. -/
theorem exists_ridge_solution (X : Matrix N D ℝ) (y : N → ℝ) {lam : ℝ} (hlam : 0 < lam) :
    ∃ z, normalMatrix X lam *ᵥ z = X.transpose *ᵥ y ∧
      ∀ w, w ≠ z → ridgeLoss X y lam z < ridgeLoss X y lam w := by
  have hpos := normalMatrix_posDef X hlam
  obtain ⟨z, hz⟩ := (Matrix.mulVec_surjective_iff_isUnit.mpr hpos.isUnit) (X.transpose *ᵥ y)
  refine ⟨z, hz, fun w hw => sub_pos.mp ?_⟩
  rw [ridgeLoss_excess X y lam w z hz]
  simpa using hpos.dotProduct_mulVec_pos (sub_ne_zero.mpr hw)

/-- The serial residual update uses one query and reuses the training examples. -/
def ridgeStep (X : Matrix N D ℝ) (y : N → ℝ) (lam η : ℝ) (w : D → ℝ) : D → ℝ :=
  w - η • (X.transpose *ᵥ (X *ᵥ w - y) + lam • w)

/-- The same update in sufficient-statistic coordinates. -/
theorem ridgeStep_eq (X : Matrix N D ℝ) (y : N → ℝ) (lam η : ℝ) (w : D → ℝ) :
    ridgeStep X y lam η w =
      (1 - η • normalMatrix X lam) *ᵥ w + η • (X.transpose *ᵥ y) := by
  simp only [ridgeStep, normalMatrix, sub_mulVec, one_mulVec, smul_mulVec, add_mulVec,
    ← mulVec_mulVec, mulVec_sub, smul_add, smul_sub]
  abel

/-- The parallel readout is a parameter vector after exponentially many serial updates. -/
theorem tied_ridge_power (X : Matrix N D ℝ) (y : N → ℝ) (lam η : ℝ) (w : D → ℝ) (t : ℕ) :
    (squareHead^[t] (affineMatrix (1 - η • normalMatrix X lam) (η • (X.transpose *ᵥ y)))) *ᵥ
        homogeneous w = homogeneous ((ridgeStep X y lam η)^[2 ^ t] w) := by
  rw [tied_head_affine_power]
  simp only [funext (ridgeStep_eq X y lam η)]

end RigorousNN.Autoregressive.ParallelIteration
