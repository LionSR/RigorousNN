/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
module

public import Mathlib.Analysis.Convex.Jensen
public import Mathlib.Analysis.Convex.SpecificFunctions.Basic
public import Mathlib.Analysis.SpecialFunctions.BinaryEntropy
public import RigorousNN.Autoregressive.RetrievalMemory

/-!
# Average-case memory lower bound for indexed retrieval

A binary prefix can be reconstructed from its memory state and the set of
queries it answers incorrectly. Giving error sets Bernoulli product weights
and applying Jensen's inequality yields the classical binary rate-distortion
converse at finite block length. A finite independent shared random seed is
allowed, and the read/write rules may both depend on the seed.
-/

@[expose] public section

namespace RigorousNN.Autoregressive.Retrieval

open Finset
open scoped BigOperators

variable {State : Type*} [Fintype State] {n : ℕ}

/-- Expected number of wrong index answers for a uniformly random `n`-bit prefix. -/
noncomputable def meanErrors (encode : (Fin n → Bool) → State)
    (answer : State → Fin n → Bool) : ℝ :=
  (2 ^ n : ℝ)⁻¹ * ∑ x, ((errorMask x (answer (encode x))).card : ℝ)

/-- Summing Bernoulli likelihoods of the observed error masks costs at most
one unit of mass per state. -/
theorem error_mask_likelihood_le (encode : (Fin n → Bool) → State)
    (answer : State → Fin n → Bool) (p : ℝ) (hp : 0 ≤ p) (hp' : p ≤ 1) :
    ∑ x, (let e := (errorMask x (answer (encode x))).card; p^e * (1-p)^(n-e)) ≤
      (Fintype.card State : ℝ) := by
  classical
  let pack (x : Fin n → Bool) := (encode x, errorMask x (answer (encode x)))
  let likelihood (a : State × Finset (Fin n)) := p^a.2.card * (1-p)^(n-a.2.card)
  have hinj : Function.Injective pack := by
    intro x y he
    have hs : encode x = encode y := congrArg Prod.fst he
    have hm : errorMask x (answer (encode x)) = errorMask y (answer (encode y)) :=
      congrArg Prod.snd he
    rw [hs] at hm
    exact eq_of_errorMask_eq hm
  have hsum : ∑ x, likelihood (pack x) ≤ ∑ a, likelihood a :=
    sum_le_sum_of_injOn pack hinj.injOn (subset_univ _) (fun _ _ => le_rfl)
      (fun a _ _ => mul_nonneg (pow_nonneg hp _) (pow_nonneg (sub_nonneg.mpr hp') _))
  have htotal : ∑ s : Finset (Fin n), p^s.card * (1-p)^(n-s.card) = 1 := by
    simpa using Fintype.sum_pow_mul_eq_add_pow (Fin n) p (1-p)
  simpa [Fintype.sum_prod_type, likelihood, pack, htotal] using hsum

/-- A variational bound valid at every interior Bernoulli error parameter. -/
theorem mean_errors_log_bound (encode : (Fin n → Bool) → State)
    (answer : State → Fin n → Bool) (p : ℝ) (hp : 0 < p) (hp' : p < 1) :
    n * Real.log 2 + n * Real.log (1-p) +
        meanErrors encode answer * (Real.log p - Real.log (1-p)) ≤
      Real.log (Fintype.card State) := by
  let e (x : Fin n → Bool) := (errorMask x (answer (encode x))).card
  let L (x : Fin n → Bool) := p^(e x) * (1-p)^(n-e x)
  let w := (2 ^ n : ℝ)⁻¹
  have hw : 0 < w := by dsimp [w]; positivity
  have hL (x) : 0 < L x := mul_pos (pow_pos hp _) (pow_pos (sub_pos.mpr hp') _)
  have hsize : (Fintype.card State : ℝ) ≠ 0 := by
    have h : Nonempty State := ⟨encode (fun _ => false)⟩
    exact_mod_cast (Nat.ne_of_gt (Fintype.card_pos_iff.mpr h))
  have hnorm : ∑ _x : Fin n → Bool, w = 1 := by
    simp [w]
  have hJ := strictConcaveOn_log_Ioi.concaveOn.le_map_sum (t := univ)
    (w := fun _ : Fin n → Bool => w) (p := L) (fun _ _ => hw.le) hnorm (fun x _ => hL x)
  simp only [smul_eq_mul, ← mul_sum] at hJ
  have hmass := error_mask_likelihood_le encode answer p hp.le hp'.le
  change ∑ x, L x ≤ _ at hmass
  have hpos : 0 < ∑ x, L x := sum_pos (fun x _ => hL x) univ_nonempty
  have h := hJ.trans (Real.log_le_log (mul_pos hw hpos) (mul_le_mul_of_nonneg_left hmass hw.le))
  have hlog (x) : Real.log (L x) =
        n * Real.log (1-p) + (e x : ℝ) * (Real.log p - Real.log (1-p)) := by
    have hle : e x ≤ n := (card_le_univ _).trans_eq (Fintype.card_fin n)
    rw [show L x = _ from rfl,
      Real.log_mul (pow_ne_zero _ hp.ne') (pow_ne_zero _ (sub_pos.mpr hp').ne'),
      Real.log_pow, Real.log_pow, Nat.cast_sub hle]
    ring
  have havg : w * ∑ x, Real.log (L x) = n * Real.log (1-p) +
      meanErrors encode answer * (Real.log p - Real.log (1-p)) := by
    simp_rw [hlog, sum_add_distrib, ← sum_mul]
    simp [w, meanErrors, e, mul_add, ← mul_assoc]
  rw [havg, Real.log_mul hw.ne' hsize] at h
  simp only [w, Real.log_inv, Real.log_pow] at h
  linarith

/-- Classical binary random-access encoding bound. The error averaged over
shared independent random seeds, uniform prefixes, and uniform query indices
is at most `p`. The natural-log convention agrees with `Real.binEntropy`.
The inequality is stated using an expected number of mistakes so that `n = 0`
is covered without division. -/
theorem randomized_retrieval_entropy_bound {Seed : Type*} [Fintype Seed]
    (weight : Seed → ℝ) (hw : ∀ s, 0 ≤ weight s) (hnorm : ∑ s, weight s = 1)
    (encode : Seed → (Fin n → Bool) → State) (answer : Seed → State → Fin n → Bool)
    (p : ℝ) (hp : 0 < p) (hp' : p ≤ 1 / 2)
    (accuracy : ∑ s, weight s * meanErrors (encode s) (answer s) ≤ n * p) :
    n * (Real.log 2 - Real.binEntropy p) ≤ Real.log (Fintype.card State) := by
  have hp₁ : p < 1 := by linarith
  let coefficient := Real.log p - Real.log (1-p)
  have hc : coefficient ≤ 0 := sub_nonpos.mpr (Real.log_le_log hp (by linarith))
  have bound (s : Seed) := mul_le_mul_of_nonneg_left
    (mean_errors_log_bound (encode s) (answer s) p hp hp₁) (hw s)
  have hsum := sum_le_sum (s := univ) fun s _ => bound s
  have ha : n * Real.log 2 + n * Real.log (1-p) +
      (∑ s, weight s * meanErrors (encode s) (answer s)) * coefficient ≤
        Real.log (Fintype.card State) := by
    change (∑ s, weight s * (_ + _ * coefficient)) ≤ _ at hsum
    simpa [mul_add, ← mul_assoc, sum_add_distrib, ← sum_mul, hnorm] using hsum
  have hdp := mul_le_mul_of_nonpos_right accuracy hc
  simp only [coefficient] at ha hdp
  simp only [Real.binEntropy_eq_negMulLog_add_negMulLog_one_sub, Real.negMulLog_def]
  linarith

end RigorousNN.Autoregressive.Retrieval
