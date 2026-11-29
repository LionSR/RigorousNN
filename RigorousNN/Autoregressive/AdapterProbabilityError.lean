/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
module

public import RigorousNN.Autoregressive.AdapterLeastSquares
public import Mathlib.Probability.Moments.SubGaussian
public import Mathlib.Probability.ProbabilityMassFunction.Integrals
public import Mathlib.Probability.ProbabilityMassFunction.Constructions

/-!
# From log-odds approximation to cross-entropy loss

The oscillation of the row log ratio controls the conditional KL divergence by
Hoeffding's lemma. Consequently a squared Frobenius certificate in the adapter's
observable log-odds coordinates gives a cross-entropy certificate, independently
of the smallest nonzero target probability.
-/

@[expose] public section

open scoped Matrix BigOperators
open ProbabilityTheory MeasureTheory

namespace RigorousNN.Autoregressive.Attention

/-- KL divergence of two strictly positive probability rows, expressed in nats. -/
noncomputable def rowKL {J : Type*} [Fintype J] (p q : J → ℝ) : ℝ :=
  ∑ j, p j * (Real.log (p j) - Real.log (q j))

/-- The shift is arbitrary, so the endpoints can be read directly from
reference-centered log probabilities. -/
theorem rowKL_of_logRatio_interval {n : ℕ} (p q : Fin n → ℝ)
    (hp : ∀ j, 0 < p j) (hq : ∀ j, 0 < q j) (hs : ∑ j, p j = 1) (ht : ∑ j, q j = 1)
    (c a b : ℝ) (hab : ∀ j, Real.log (q j) - Real.log (p j) + c ∈ Set.Icc a b) :
    rowKL p q ≤ (b - a) ^ 2 / 8 := by
  let P := PMF.ofFintype (fun j => ENNReal.ofReal (p j)) (by
    rw [← ENNReal.ofReal_sum_of_nonneg (fun j _ => (hp j).le), hs, ENNReal.ofReal_one])
  have hInt (f : Fin n → ℝ) : ∫ j, f j ∂P.toMeasure = ∑ j, p j * f j := by
    rw [PMF.integral_eq_sum]
    simp [P, ENNReal.toReal_ofReal (hp _).le]
  let d j := Real.log (q j) - Real.log (p j) + c
  have hsub := hasSubgaussianMGF_of_mem_Icc (μ := P.toMeasure) (X := d)
    (Measurable.of_discrete.aemeasurable) (Filter.Eventually.of_forall hab)
  have h := hsub.cgf_le 1
  let avg := ∑ j, p j * d j
  have hterm (j : Fin n) : p j * Real.exp (d j - avg) = q j * Real.exp (c - avg) := by
    rw [show d j - avg = (Real.log (q j) - Real.log (p j)) + (c - avg) by dsimp [d]; ring,
      Real.exp_add, Real.exp_sub, Real.exp_log (hp j), Real.exp_log (hq j)]
    field_simp [(hp j).ne']
  have hm : ∑ j, p j * Real.exp (d j - avg) = Real.exp (c - avg) := by
    simp only [hterm, ← Finset.sum_mul, ht, one_mul]
  have havg : avg = c - rowKL p q := by
    simp only [avg, d, rowKL, mul_add, mul_sub, Finset.sum_add_distrib, Finset.sum_sub_distrib,
      ← Finset.sum_mul, hs, one_mul]
    ring
  simp only [cgf, mgf, one_mul, hInt, NNReal.coe_pow, NNReal.coe_div, NNReal.coe_ofNat,
    coe_nnnorm, Real.norm_eq_abs, one_pow, mul_one] at h
  rw [hm, Real.log_exp, havg, sub_sub_cancel] at h
  nlinarith [sq_abs (b-a)]

/-- A coordinate range is bounded by the Euclidean row error. -/
theorem difference_sq_le_sum {n : ℕ} (x : Fin n → ℝ) (a b : Fin n) :
    (x a - x b) ^ 2 ≤ 2 * ∑ j, (x j) ^ 2 := by
  by_cases he : a = b
  · subst b
    simpa using (show (0 : ℝ) ≤ 2 * ∑ j, (x j) ^ 2 by positivity)
  · have h : ∑ j ∈ ({a,b} : Finset (Fin n)), (x j) ^ 2 ≤ ∑ j, (x j) ^ 2 :=
      Finset.sum_le_sum_of_subset_of_nonneg (Finset.subset_univ _) (fun _ _ _ => sq_nonneg _)
    simp [he] at h
    nlinarith [sq_nonneg (x a + x b)]

/-- Row-summed KL is bounded by one quarter the total squared log-odds error.
The two matrices may have any finite number of query observations. -/
theorem rowKL_le_logOdds_fitLoss {m n : ℕ} (P Q : Matrix (Fin m) (Fin n) ℝ) (ref : Fin n)
    (hp : ∀ i j, 0 < P i j) (hq : ∀ i j, 0 < Q i j)
    (hs : ∀ i, ∑ j, P i j = 1) (ht : ∀ i, ∑ j, Q i j = 1) :
    ∑ i, rowKL (P i) (Q i) ≤ fitLoss (logOdds Q ref) (logOdds P ref) / 4 := by
  rw [fitLoss, frobPair_eq_sum, Finset.sum_div]
  apply Finset.sum_le_sum
  intro i _
  let d := (logOdds Q ref - logOdds P ref) i
  obtain ⟨lo, _, hlo⟩ := Finset.exists_min_image Finset.univ d ⟨ref, Finset.mem_univ _⟩
  obtain ⟨hi, _, hhi⟩ := Finset.exists_max_image Finset.univ d ⟨ref, Finset.mem_univ _⟩
  have he (j : Fin n) : Real.log (Q i j) - Real.log (P i j) +
      (Real.log (P i ref) - Real.log (Q i ref)) = d j := by simp [d, logOdds]; ring
  have h := rowKL_of_logRatio_interval (P i) (Q i) (hp i) (hq i) (hs i) (ht i)
    (Real.log (P i ref) - Real.log (Q i ref)) (d lo) (d hi)
    (fun j => he j ▸ ⟨hlo j (Finset.mem_univ _), hhi j (Finset.mem_univ _)⟩)
  have hd := difference_sq_le_sum d hi lo
  change rowKL (P i) (Q i) ≤ (∑ j, d j * d j) / 4
  simp only [← sq]
  linarith

/-- A frozen-query adapter inherits the cross-entropy certificate of its
observable residual fit. The target and predicted probabilities use the same
row reference; the size of the frozen baseline cancels. -/
theorem frozen_adapter_KL {m n p d : ℕ} (X : Matrix (Fin m) (Fin p) ℝ)
    (W B : Matrix (Fin p) (Fin d) ℝ) (K : Matrix (Fin n) (Fin d) ℝ)
    (P : Matrix (Fin m) (Fin n) ℝ) (ref : Fin n)
    (hp : ∀ i j, 0 < P i j) (hs : ∀ i, ∑ j, P i j = 1) :
    let Y := keyDifferences K ref
    let R := logOdds P ref - X * W * Y
    ∑ i, rowKL (P i) (projectedHead X (W + B) K i) ≤ fitLoss (X * B * Y) R / 4 := by
  let A := X * (W+B) * K.transpose
  have hpos (i : Fin m) : 0 < ∑ j, Real.exp (A i j) :=
    (Real.exp_pos (A i ref)).trans_le
      (Finset.single_le_sum (fun j _ => (Real.exp_pos (A i j)).le) (Finset.mem_univ ref))
  have hq : ∀ i j, 0 < projectedHead X (W + B) K i j := fun i j =>
    div_pos (Real.exp_pos _) (hpos i)
  have ht : ∀ i, ∑ j, projectedHead X (W + B) K i j = 1 := by
    intro i
    change ∑ j, softmax A i j = 1
    simp [softmax, div_eq_mul_inv, ← Finset.sum_mul, (hpos i).ne']
  have h := rowKL_le_logOdds_fitLoss _ _ ref hp hq hs ht
  rw [fitLoss, logOdds_projectedHead, Matrix.mul_add, Matrix.add_mul] at h
  dsimp only
  rw [fitLoss]
  convert h using 2
  congr 1 <;> abel

end RigorousNN.Autoregressive.Attention
