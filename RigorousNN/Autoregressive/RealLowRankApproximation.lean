/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
module

public import RigorousNN.Autoregressive.AdapterLeastSquares
public import Mathlib.Analysis.InnerProductSpace.SingularValues
public import Mathlib.Analysis.Matrix.Spectrum
public import Mathlib.Order.Interval.Finset.Fin
public import Mathlib.LinearAlgebra.Trace

/-! # Real low-rank least squares and the discarded squared singular values -/

@[expose] public section
namespace RigorousNN.Autoregressive.Attention

open Finset Matrix Module
open scoped Matrix

variable {I J : Type*} [Fintype I] [Fintype J]

/-- Squared singular values beyond `r`, with multiplicities and zero tail
when the rank budget exceeds the domain dimension. -/
noncomputable def singularTail (F : Matrix I J ℝ) (r : ℕ) : ℝ := by
  classical
  exact ∑ i : Fin (Fintype.card J),
    if r ≤ i.val then (F.toEuclideanLin.singularValues i.val) ^ 2 else 0

omit [Fintype J] in
private theorem gram_symm (F : Matrix I J ℝ) : (F.transpose * F).IsHermitian := by
  rw [Matrix.IsHermitian, Matrix.conjTranspose_eq_transpose_of_trivial]
  simp

private noncomputable def orderIndex (J : Type*) [Fintype J] : Fin (Fintype.card J) ≃ J :=
  Fintype.equivOfCardEq (Fintype.card_fin _)

private def mask {n : ℕ} (r : ℕ) (i : Fin n) : ℝ := if i.val < r then 1 else 0

private theorem sum_mask {n : ℕ} (r : ℕ) :
    ∑ i : Fin n, mask r i = (min r n : ℕ) := by
  by_cases hr : r < n
  · let p : Fin n := ⟨r, hr⟩
    have hmask (i : Fin n) : mask r i = if i ∈ Iio p then 1 else 0 := by
      simp only [mask, mem_Iio, Fin.lt_def, p]
    simp [hmask, min_eq_left hr.le, p, Finset.filter_gt_eq_Iio]
  · have hmask (i : Fin n) : mask r i = 1 := ite_eq_left (i.isLt.trans_le (le_of_not_gt hr))
    simp [hmask, min_eq_right (le_of_not_gt hr)]

/-- A fractional allocation of at most `r` units cannot retain more mass than
the first `r` entries of a nonnegative decreasing sequence. -/
private theorem weighted_tail {n r : ℕ} (μ w : Fin n → ℝ) (hanti : Antitone μ)
    (hpos : ∀ i, 0 ≤ μ i) (hw : ∀ i, 0 ≤ w i ∧ w i ≤ 1)
    (hm : ∑ i, w i ≤ r) :
    (∑ i, (1 - mask r i) * μ i) ≤ ∑ i, (1 - w i) * μ i := by
  by_cases hr : r < n
  · let p : Fin n := ⟨r, hr⟩
    have hp (i : Fin n) :
        (w i - mask r i) * μ i ≤ (w i - mask r i) * μ p := by
      by_cases hi : i.val < r
      · rw [mask, ite_eq_left hi]
        exact mul_le_mul_of_nonpos_left (hanti (by exact hi.le : i ≤ p)) (sub_nonpos.mpr (hw i).2)
      · rw [mask, ite_eq_right hi, sub_zero]
        exact mul_le_mul_of_nonneg_left (hanti (by exact le_of_not_gt hi : p ≤ i)) (hw i).1
    have hh := sum_le_sum (s := univ) (fun i _ => hp i)
    rw [← sum_mul, sum_sub_distrib, sum_mask, min_eq_left hr.le] at hh
    have hle : (∑ i, (w i - mask r i) * μ i) ≤ 0 :=
      hh.trans (mul_nonpos_of_nonpos_of_nonneg (sub_nonpos.mpr hm) (hpos p))
    have he (i : Fin n) :
        (1 - mask r i) * μ i - (1 - w i) * μ i = (w i - mask r i) * μ i := by ring
    rw [← sub_nonpos, ← sum_sub_distrib]
    simpa only [he] using hle
  · have hmask (i : Fin n) : mask r i = 1 := ite_eq_left (i.isLt.trans_le (le_of_not_gt hr))
    simp only [hmask, sub_self, zero_mul, sum_const_zero]
    exact sum_nonneg fun i _ => mul_nonneg (sub_nonneg.mpr (hw i).2) (hpos i)

private theorem projection_trace (Q : Matrix J J ℝ) (hq : Q * Q = Q) :
    Q.trace = (Q.rank : ℝ) := by
  classical
  have he : IsIdempotentElem Q.toLin' := by
    rw [IsIdempotentElem, Module.End.mul_eq_comp, ← Matrix.toLin'_mul, hq]
  have hh := ((LinearMap.isProj_range_iff_isIdempotentElem _).mpr he).trace
  rw [Matrix.trace_toLin'_eq] at hh
  exact hh

private theorem projection_weights {Q : Matrix J J ℝ} (ht : Q.transpose = Q) (hq : Q * Q = Q)
    (i : J) : 0 ≤ Q i i ∧ Q i i ≤ 1 := by
  have hsym (j) : Q j i = Q i j := congrFun (congrFun ht i) j
  have hsum : ∑ j, Q i j ^ 2 = Q i i := by
    simpa only [Matrix.mul_apply, hsym, sq] using congrFun (congrFun hq i) i
  have h0 : 0 ≤ Q i i := hsum ▸ sum_nonneg (fun j _ => sq_nonneg (Q i j))
  have h1 := single_le_sum (fun j _ => sq_nonneg (Q i j)) (mem_univ i)
  rw [hsum] at h1
  exact ⟨h0, by nlinarith⟩

private theorem gram_eigen_square (F : Matrix I J ℝ) [DecidableEq J]
    (i : Fin (Fintype.card J)) :
    (gram_symm F).eigenvalues₀ i = F.toEuclideanLin.singularValues i.val ^ 2 := by
  classical
  rw [LinearMap.sq_singularValues_fin _ finrank_euclideanSpace i]
  unfold Matrix.IsHermitian.eigenvalues₀
  congr 1
  rw [← Matrix.toEuclideanLin_conjTranspose_eq_adjoint,
    Matrix.conjTranspose_eq_transpose_of_trivial, ← Matrix.toLpLin_mul 2 2 2]

private theorem eig_factor (F : Matrix I J ℝ) [DecidableEq J] :
    F.transpose * F = ((gram_symm F).eigenvectorUnitary : Matrix J J ℝ) *
      Matrix.diagonal (gram_symm F).eigenvalues *
      ((gram_symm F).eigenvectorUnitary : Matrix J J ℝ).transpose := by
  simpa only [Unitary.conjStarAlgAut_apply, star_eq_conjTranspose,
    Matrix.conjTranspose_eq_transpose_of_trivial, RCLike.ofReal_real_eq_id, Function.id_comp] using
    (gram_symm F).spectral_theorem

private theorem projected_loss (F : Matrix I J ℝ) [DecidableEq J] (Q : Matrix J J ℝ)
    (ht : Q.transpose = Q) (hq : Q * Q = Q) :
    fitLoss F (F * Q) =
      ∑ i : J, (1 - (((gram_symm F).eigenvectorUnitary : Matrix J J ℝ).transpose * Q *
        ((gram_symm F).eigenvectorUnitary : Matrix J J ℝ)) i i) * (gram_symm F).eigenvalues i := by
  let U := ((gram_symm F).eigenvectorUnitary : Matrix J J ℝ)
  have hU : U.transpose * U = 1 := by
    simpa only [star_eq_conjTranspose, Matrix.conjTranspose_eq_transpose_of_trivial] using
      (Unitary.coe_star_mul_self (gram_symm F).eigenvectorUnitary)
  have hp : (1 - Q) * (1 - Q) = 1 - Q := by
    rw [Matrix.sub_mul, Matrix.one_mul, Matrix.mul_sub, Matrix.mul_one, hq, sub_self, sub_zero]
  have hD : F - F * Q = F * (1 - Q) := by rw [Matrix.mul_sub, Matrix.mul_one]
  have hgram : fitLoss F (F * Q) = ((1 - Q) * (F.transpose * F)).trace := by
    simp only [fitLoss, frobPair, hD, Matrix.transpose_mul, Matrix.transpose_sub,
      Matrix.transpose_one, ht]
    calc
      _ = (((1 - Q) * (F.transpose * F)) * (1 - Q)).trace := by simp only [Matrix.mul_assoc]
      _ = _ := by rw [Matrix.trace_mul_comm, ← Matrix.mul_assoc, hp]
  rw [hgram]
  conv_lhs => rw [eig_factor F]
  change ((1 - Q) * (U * _ * U.transpose)).trace = _
  rw [← Matrix.mul_assoc (1 - Q), Matrix.trace_mul_comm, ← Matrix.mul_assoc,
    ← Matrix.mul_assoc, Matrix.mul_sub, Matrix.mul_one, Matrix.sub_mul, hU]
  simp [Matrix.trace, Matrix.diag, U]

open scoped Classical in
private theorem singularTail_eq (F : Matrix I J ℝ) (r : ℕ) :
    singularTail F r =
      ∑ i : Fin (Fintype.card J), (1 - mask r i) * (gram_symm F).eigenvalues₀ i := by
  unfold singularTail
  apply sum_congr rfl
  intro i _
  rw [gram_eigen_square]
  by_cases hi : i.val < r <;> simp [mask, hi, le_of_not_gt, not_le.mpr]

private theorem projected_loss_ordered (F : Matrix I J ℝ) [DecidableEq J] (Q : Matrix J J ℝ)
    (ht : Q.transpose = Q) (hq : Q * Q = Q) :
    let U := ((gram_symm F).eigenvectorUnitary : Matrix J J ℝ)
    fitLoss F (F * Q) = ∑ i : Fin (Fintype.card J),
      (1 - (U.transpose * Q * U) (orderIndex J i) (orderIndex J i)) *
        (gram_symm F).eigenvalues₀ i := by
  dsimp only
  rw [projected_loss F Q ht hq]
  symm
  apply Fintype.sum_equiv (orderIndex J)
  intro i
  simp [orderIndex, Matrix.IsHermitian.eigenvalues]

/-- Lower bound in real Frobenius least squares by the discarded squared
singular values of the target. -/
theorem singularTail_le_fitLoss (F B : Matrix I J ℝ) (r : ℕ) (hr : B.rank ≤ r) :
    singularTail F r ≤ fitLoss F B := by
  classical
  obtain ⟨G, hG, ht⟩ := exists_orthogonal_lift B.transpose
  let P := B.transpose * G
  let h := gram_symm F
  let U := (h.eigenvectorUnitary : Matrix J J ℝ)
  let C := U.transpose * P * U
  have hP : P * P = P := by rw [show P = B.transpose * G from rfl, ← Matrix.mul_assoc, hG]
  have hBP : B * P = B := by
    have hb := congrArg Matrix.transpose hG
    rwa [Matrix.transpose_mul, Matrix.transpose_transpose, ht] at hb
  have hU : U * U.transpose = 1 := by
    simpa only [Unitary.coe_star, star_eq_conjTranspose,
      Matrix.conjTranspose_eq_transpose_of_trivial] using
      Unitary.coe_mul_star_self h.eigenvectorUnitary
  have hPt : P.transpose = P := ht
  have hCt : C.transpose = C := by
    simp only [C, Matrix.transpose_mul, hPt, Matrix.transpose_transpose, Matrix.mul_assoc]
  have hC : C * C = C := by
    simp only [C, Matrix.mul_assoc, ← Matrix.mul_assoc U U.transpose, hU,
      Matrix.one_mul, ← Matrix.mul_assoc P P, hP]
  have htrace : C.trace = P.trace := by
    rw [show C = U.transpose * P * U from rfl, Matrix.trace_mul_cycle, hU, Matrix.one_mul]
  have hbound : (∑ i, C (orderIndex J i) (orderIndex J i)) ≤ r := by
    rw [(orderIndex J).sum_comp (fun j => C j j), show (∑ j, C j j) = C.trace from rfl,
      htrace, projection_trace P hP]
    exact_mod_cast ((Matrix.rank_mul_le_left B.transpose G).trans_eq B.rank_transpose).trans hr
  have hpos (i : Fin (Fintype.card J)) : 0 ≤ h.eigenvalues₀ i := by
    rw [show h = gram_symm F from rfl, gram_eigen_square]
    exact sq_nonneg _
  have hw := weighted_tail h.eigenvalues₀ (fun i => C (orderIndex J i) (orderIndex J i))
    h.eigenvalues₀_antitone hpos (fun i => projection_weights hCt hC _) hbound
  have hfit : fitLoss F B = fitLoss F (F * P) + fitLoss (F * P) B := by
    simpa using projected_fitLoss (1 : Matrix I I ℝ) P (by simp) ht (by simp) hP F B (by simpa)
  rw [hfit, singularTail_eq, projected_loss_ordered F P ht hP]
  exact hw.trans (le_add_of_nonneg_right (fitLoss_nonneg _ _))

/-- Orthogonal truncation attains the discarded squared singular-value tail
at every rank budget, including zero and budgets above the matrix dimensions. -/
theorem exists_fitLoss_eq_singularTail (F : Matrix I J ℝ) (r : ℕ) :
    ∃ B : Matrix I J ℝ, B.rank ≤ r ∧ fitLoss F B = singularTail F r := by
  classical
  let h := gram_symm F
  let U := (h.eigenvectorUnitary : Matrix J J ℝ)
  let e := orderIndex J
  let D : Matrix J J ℝ := diagonal (fun j => mask r (e.symm j))
  let P := U * D * U.transpose
  have hU : U.transpose * U = 1 := by
    simpa only [star_eq_conjTranspose, Matrix.conjTranspose_eq_transpose_of_trivial] using
      Unitary.coe_star_mul_self h.eigenvectorUnitary
  have hD : D * D = D := by
    rw [show D = diagonal (fun j => mask r (e.symm j)) from rfl, diagonal_mul_diagonal]
    congr 1
    funext i
    unfold mask
    split <;> simp
  have hPt : P.transpose = P := by simp [P, D, Matrix.mul_assoc]
  have hP : P * P = P := by
    simp only [P, Matrix.mul_assoc, ← Matrix.mul_assoc U.transpose U, hU, Matrix.one_mul,
      ← Matrix.mul_assoc D D, hD]
  have hC : U.transpose * P * U = D := by
    simp only [P, Matrix.mul_assoc, ← Matrix.mul_assoc U.transpose U, hU, Matrix.mul_one,
      Matrix.one_mul]
  have htrace : D.trace = (min r (Fintype.card J) : ℕ) := by
    rw [show D = diagonal (fun j => mask r (e.symm j)) from rfl, Matrix.trace_diagonal,
      e.symm.sum_comp, sum_mask]
  have hDr : D.rank = min r (Fintype.card J) := by
    exact_mod_cast (projection_trace D hD).symm.trans htrace
  have hPr : P.rank ≤ r := ((Matrix.rank_mul_le_left _ _).trans
    (Matrix.rank_mul_le_right U D)).trans (hDr.le.trans (min_le_left ..))
  refine ⟨F * P, (Matrix.rank_mul_le_right F P).trans hPr, ?_⟩
  rw [projected_loss_ordered F P hPt hP, singularTail_eq]
  apply sum_congr rfl
  intro i _
  change (1 - (U.transpose * P * U) (e i) (e i)) * _ = _
  simp [hC, D]

/-- Real Eckart--Young as an exact feasibility test. -/
theorem fitLoss_rank_iff_tail (F : Matrix I J ℝ) (r : ℕ) (e : ℝ) :
    (∃ B : Matrix I J ℝ, B.rank ≤ r ∧ fitLoss F B ≤ e) ↔ singularTail F r ≤ e := by
  constructor
  · rintro ⟨B, hr, he⟩
    exact (singularTail_le_fitLoss F B r hr).trans he
  · intro he
    obtain ⟨B, hr, h⟩ := exists_fitLoss_eq_singularTail F r
    exact ⟨B, hr, h.le.trans he⟩

end RigorousNN.Autoregressive.Attention
