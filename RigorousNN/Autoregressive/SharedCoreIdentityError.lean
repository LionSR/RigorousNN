/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/

import QICLean.Spectral.Eigenvalue.CompactSVD

/-! # Squared approximation error of an identity Hankel block -/

namespace RigorousNN.Autoregressive.SharedCore

open Finset Matrix
open scoped Matrix ComplexConjugate

private theorem trace_gram_eq {m n : ℕ} (B : Matrix (Fin m) (Fin n) ℂ) :
    (Bᴴ * B).trace.re = ∑ i, ∑ j, ‖B i j‖ ^ 2 := by
  simp only [Matrix.trace, Matrix.diag, Matrix.mul_apply, Matrix.conjTranspose_apply,
    Complex.star_def, Complex.re_sum, ← Complex.normSq_eq_conj_mul_self,
    Complex.ofReal_re, Complex.normSq_eq_norm_sq]
  rw [sum_comm]

/-- Approximating the identity by a rank-`r` complex matrix costs at least
`n-r` in squared Frobenius error, without a norm assumption on the candidate. -/
theorem identity_error_of_rank {n : ℕ} (B : Matrix (Fin n) (Fin n) ℂ) :
    (n : ℝ) - B.rank ≤ ∑ i, ∑ j, ‖(1 : Matrix (Fin n) (Fin n) ℂ) i j - B i j‖ ^ 2 := by
  let S := Classical.choice B.exists_compactSVD
  let P := S.Vᴴ * S.V
  have hstar : Pᴴ = P := by simp [P]
  have hid : P * P = P := by
    dsimp [P]
    rw [Matrix.mul_assoc, ← Matrix.mul_assoc S.V, S.V_mul_conjTranspose, Matrix.one_mul]
  have hPB : P * B = B := by
    calc
      _ = P * (S.Vᴴ * S.diagonal * S.U) := congrArg (P * ·) S.factorization
      _ = S.Vᴴ * S.diagonal * S.U := by
        dsimp [P]
        simp only [Matrix.mul_assoc, ← Matrix.mul_assoc S.V S.Vᴴ, S.V_mul_conjTranspose,
          Matrix.one_mul]
      _ = B := S.factorization.symm
  have hBP : Bᴴ * P = Bᴴ := by simpa [hstar] using congrArg Matrix.conjTranspose hPB
  have hsplit : (1 - B)ᴴ * (1 - B) = (1 - P) + (P - B)ᴴ * (P - B) := by
    simp only [Matrix.conjTranspose_sub, Matrix.conjTranspose_one, hstar, Matrix.sub_mul,
      Matrix.mul_sub, Matrix.one_mul, Matrix.mul_one, hPB, hBP, hid]
    abel
  have htr : P.trace = (B.rank : ℂ) := by
    rw [show P = S.Vᴴ * S.V from rfl, Matrix.trace_mul_comm, S.V_mul_conjTranspose]
    simp
  have hn : 0 ≤ ∑ i, ∑ j, ‖(P - B) i j‖ ^ 2 :=
    sum_nonneg fun _ _ => sum_nonneg fun _ _ => sq_nonneg _
  have he := congrArg (fun X : Matrix (Fin n) (Fin n) ℂ => X.trace.re) hsplit
  simp only [trace_gram_eq, Matrix.trace_add, Matrix.trace_sub, Matrix.trace_one, htr,
    Fintype.card_fin, Complex.add_re, Complex.sub_re, Complex.natCast_re,
    Matrix.sub_apply] at he
  simp only [Matrix.sub_apply] at hn
  linarith

end RigorousNN.Autoregressive.SharedCore
