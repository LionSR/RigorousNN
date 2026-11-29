/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
import RigorousNN.Autoregressive.SparseAddressHead

/-!
# Addressing a finite subset with one standard causal softmax head

A polynomial with double roots at the selected integer positions is zero on
them and at least one everywhere else in the prefix. Its nonconstant monomial
coefficients are the query. Removing its constant term shifts every logit in
the row by the same amount and preserves the normalized attention average.
-/

namespace RigorousNN.Autoregressive

open Finset Polynomial

/-- Polynomial with a double root at each selected slot. -/
noncomputable def subsetPolynomial {m : ℕ} (S : Finset (Fin m)) : Polynomial ℝ :=
  ∏ a ∈ S, (X - C (a.val : ℝ)) ^ 2

/-- A logit that favors every selected slot equally. -/
noncomputable def sparseSubsetScore {m : ℕ} (S : Finset (Fin m)) (g : ℝ) (j : Fin m) : ℝ :=
  -g * ∏ a ∈ S, ((j.val : ℝ) - a.val) ^ 2

theorem sparseSubsetScore_hit {m : ℕ} (S : Finset (Fin m)) (g : ℝ) {j : Fin m}
    (hj : j ∈ S) : sparseSubsetScore S g j = 0 := by
  exact mul_eq_zero_of_right _ (Finset.prod_eq_zero hj (by simp))

private theorem one_le_slot_factor {m : ℕ} {j a : Fin m} (hne : j ≠ a) :
    1 ≤ ((j.val : ℝ) - a.val)^2 := by
  have hd : 1 ≤ Nat.dist j.val a.val := by
    have hval : j.val ≠ a.val := fun h => hne (Fin.ext h)
    unfold Nat.dist
    omega
  exact (show (1 : ℝ) ≤ Nat.dist j.val a.val by exact_mod_cast hd).trans
    (Attention.dist_le_square _ _)

theorem sparseSubsetScore_miss {m : ℕ} (S : Finset (Fin m)) (g : ℝ) (hg : 0 ≤ g) {j : Fin m}
    (hj : j ∉ S) : sparseSubsetScore S g j ≤ -g := by
  have hprod : 1 ≤ ∏ a ∈ S, ((j.val : ℝ) - a.val)^2 :=
    Finset.one_le_prod₀ fun a ha => one_le_slot_factor fun e => hj (e ▸ ha)
  change -g * _ ≤ -g
  simpa using mul_le_mul_of_nonpos_left hprod (neg_nonpos.mpr hg)

/-- Every rejected slot has at least a geometric logit penalty in its distance
from any selected anchor, uniformly in the number of visible slots. -/
theorem sparseSubsetScore_le_anchor {m : ℕ} (S : Finset (Fin m)) (g : ℝ) (hg : 0 ≤ g)
    {a j : Fin m} (ha : a ∈ S) (hj : j ∉ S) :
    sparseSubsetScore S g j ≤ -g * (Nat.dist j.val a.val : ℝ) := by
  apply mul_le_mul_of_nonpos_left _ (neg_nonpos.mpr hg)
  have hprod : 1 ≤ ∏ t ∈ S.erase a, ((j.val : ℝ) - t.val)^2 :=
    Finset.one_le_prod₀ fun t ht =>
      one_le_slot_factor fun e => hj (e ▸ (mem_of_mem_erase ht))
  rw [← S.mul_prod_erase (fun t => ((j.val : ℝ) - t.val)^2) ha]
  exact (Attention.dist_le_square _ _).trans
    (le_mul_of_one_le_right (sq_nonneg _) hprod)

/-- Evaluation is the product of the squared coordinate differences. -/
theorem subsetPolynomial_eval {m : ℕ} (S : Finset (Fin m)) (x : ℝ) :
    (subsetPolynomial S).eval x = ∏ a ∈ S, (x - a.val)^2 := by
  simp [subsetPolynomial, Polynomial.eval_prod]

/-- Selecting k positions needs polynomial degree at most 2k. -/
theorem subsetPolynomial_degree {m : ℕ} (S : Finset (Fin m)) :
    (subsetPolynomial S).natDegree ≤ 2 * S.card := by
  apply (Polynomial.natDegree_prod_le _ _).trans
  calc
    _ ≤ ∑ _a ∈ S, 2 := by
      apply sum_le_sum
      intro a _
      exact Polynomial.natDegree_pow_le.trans (by rw [Polynomial.natDegree_X_sub_C])
    _ = _ := by simp [Nat.mul_comm]

/-- Positive powers of a slot index are its key coordinates. The query uses
the matching coefficients of the row-dependent target polynomial. -/
noncomputable def centeredSubsetHead {n : ℕ} (k : ℕ)
    (S : (i : Fin n) → Finset (Fin (i.val + 1))) (g : ℝ) : CausalSoftmaxHead n (2 * k) where
  query i k := -g * (subsetPolynomial (S i)).coeff (k.val + 1)
  keyBOS := 0
  keyTok j _ k := ((j.val : ℝ) + 1) ^ (k.val + 1)
  valBOS := 0
  valTok _ b := (b.val : ℝ)

/-- The 2k positive-power moment coordinates realize a row polynomial up to
its constant term, for every selected set of at most k slots. -/
theorem subsetPolynomial_features_centered {m k : ℕ} (S : Finset (Fin m))
    (hsize : S.card ≤ k) (x : ℝ) :
    (∑ t : Fin (2 * k), (subsetPolynomial S).coeff (t.val + 1) * x ^ (t.val + 1)) =
      (subsetPolynomial S).eval x - (subsetPolynomial S).eval 0 := by
  let P := subsetPolynomial S
  have hd : P.natDegree < 2 * k + 1 := by
    have := subsetPolynomial_degree S
    dsimp [P]
    omega
  have he := Polynomial.eval_eq_sum_range' hd x
  rw [← Fin.sum_univ_eq_sum_range, Fin.sum_univ_succ] at he
  simp only [Fin.val_zero, Fin.val_succ, pow_zero, mul_one,
    Polynomial.coeff_zero_eq_eval_zero] at he
  change _ = P.eval x - P.eval 0
  linarith only [he]

private theorem softmaxAverage_row_shift {ι : Type*} [Fintype ι] (s v : ι → ℝ) (c : ℝ) :
    softmaxAverage (fun j => s j + c) v = softmaxAverage s v := by
  unfold softmaxAverage
  simp only [Real.exp_add, mul_right_comm _ (Real.exp c), ← Finset.sum_mul]
  exact mul_div_mul_right _ _ (Real.exp_ne_zero c)

/-- Removing the constant polynomial coordinate shifts every logit in the
row by the same amount. The normalized output is unchanged, even if the
selected set is empty or omits the beginning-of-sequence token. -/
theorem centeredSubsetHead_eval_eq {n : ℕ} (k : ℕ)
    (S : (i : Fin n) → Finset (Fin (i.val + 1))) (g : ℝ) (i : Fin n) (pref : Fin i → Fin 2)
    (hsize : (S i).card ≤ k) :
    (centeredSubsetHead k S g).eval i pref = softmaxAverage (sparseSubsetScore (S i) g)
      (fun j => ((addressedBit pref j).val : ℝ)) := by
  let c := g * (subsetPolynomial (S i)).eval 0
  let s (j : Fin (i.val + 1)) := sparseSubsetScore (S i) g j + c
  have hb : (centeredSubsetHead k S g).attnScoreBOS i = s 0 := by
    simp [CausalSoftmaxHead.attnScoreBOS, centeredSubsetHead, s, c, sparseSubsetScore,
      subsetPolynomial_eval]
  have ht (j : Fin i) (b : Fin 2) :
      (centeredSubsetHead k S g).attnScoreTok i ⟨j.val, j.isLt.trans i.isLt⟩ b = s j.succ := by
    change ∑ t : Fin (2 * k), (-g * (subsetPolynomial (S i)).coeff (t.val + 1) *
      (((j.val : ℝ) + 1) ^ (t.val + 1))) = _
    simp_rw [mul_assoc]
    rw [← mul_sum, subsetPolynomial_features_centered _ hsize]
    simp [s, c, sparseSubsetScore, subsetPolynomial_eval]
    ring
  rw [← softmaxAverage_row_shift (sparseSubsetScore (S i) g) _ c]
  change _ = softmaxAverage s _
  simp only [CausalSoftmaxHead.eval, softmaxAverage, hb, Fin.sum_univ_succ, ht,
    addressedBit_zero, addressedBit_succ, Fin.val_zero, Nat.cast_zero, mul_zero, zero_add]
  simp [centeredSubsetHead]

end RigorousNN.Autoregressive
