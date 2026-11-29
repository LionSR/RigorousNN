/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
module

public import RigorousNN.Autoregressive.CausalBinomialSchedule
public import RigorousNN.Autoregressive.CausalDiagonalSurplus
public import RigorousNN.Autoregressive.CausalDiagonalDilution

/-!
# A scalar head for all full prefixes with an exponential precision budget

The early keys are binomial coefficients, whose prefix sum divided by the
current key is exactly i/(M+1). This controls the total spurious mass on
earlier keys without enforcing a small uniform error on each logit. Late
queries are zero. Both position maps are independent of the context length.
-/

@[expose] public section

open Finset
namespace RigorousNN.Autoregressive.CausalDiagonal

/-- The key magnitudes before the cutoff are at most 4^M. The uniform row
error is at most 2(exp A−1)/(M+1), including all positions beyond the cutoff. -/
theorem binomial_prefix_budget {A : ℝ} (hA : 0 < A) (M : ℕ) :
    ∃ q k : ℕ → ℝ, (∀ i, |q i| ≤ A) ∧ (∀ j, |k j| ≤ (4 : ℝ)^M) ∧
      ∀ (n : ℕ) (i : Fin n), ∑ j, |causalRows (scalarPositionScores q k n) i j -
        causalRows (selfBias n A) i j| ≤ 2 * (Real.exp A - 1) / (M + 1) := by
  let q (i : ℕ) := if i ≤ M then A / binomialKey M i else 0
  let k (i : ℕ) := if i ≤ M then binomialKey M i else 0
  have hB : 0 ≤ Real.exp A - 1 := sub_nonneg.mpr (Real.one_le_exp hA.le)
  refine ⟨q, k, ?_, ?_, ?_⟩
  · intro i
    by_cases hi : i ≤ M
    · simp only [q, ite_eq_left hi, abs_of_nonneg (div_nonneg hA.le (binomialKey_pos M i).le)]
      exact div_le_self hA.le (one_le_binomialKey M i)
    · simpa [q, hi] using hA.le
  · intro j
    by_cases hj : j ≤ M
    · simpa [k, hj, abs_of_pos (binomialKey_pos M j)] using binomialKey_le_pow_four M hj
    · simp [k, hj]
  · intro n i
    let S := scalarPositionScores q k n
    by_cases hi : i.val ≤ M
    · have entry (j : Fin n) (hj : j ≤ i) : S i j = A * (binomialKey M j / binomialKey M i) := by
        change q i.val * k j.val = _
        rw [show q i.val = A / binomialKey M i by simp [q, hi],
          show k j.val = binomialKey M j by simp [k, le_trans (show j.val ≤ i.val from hj) hi]]
        ring
      have hd : S i i = A := by rw [entry i le_rfl, div_self (binomialKey_pos M i).ne', mul_one]
      have hj (j : Fin i.val) : 0 ≤ S i (site i j.castSucc) ∧ S i (site i j.castSucc) ≤ A := by
        rw [entry _ (site_le ..)]
        constructor
        · exact mul_nonneg hA.le (div_nonneg (binomialKey_pos ..).le (binomialKey_pos ..).le)
        · apply mul_le_of_le_one_right hA.le
          exact (div_le_one (binomialKey_pos ..)).mpr (binomialKey_mono M j.isLt.le)
      have hs : (∑ j : Fin i.val, S i (site i j.castSucc)) = A * ((i.val : ℝ) / (M+1)) := by
        simp_rw [entry _ (site_le ..)]
        rw [← Finset.mul_sum]
        exact congrArg (A * ·) (binomialKey_sum_ratio M i.val)
      apply (causal_surplus_l1 S i hA hd hj).trans
      rw [hs]
      have heq : 2 / ((i.val : ℝ)+2) * ((Real.exp A-1)/A) * (A * ((i.val : ℝ)/(M+1))) =
          (2*(Real.exp A-1)/(M+1)) * ((i.val : ℝ)/((i.val : ℝ)+2)) := by
        field_simp
      rw [heq]
      apply mul_le_of_le_one_right (div_nonneg (by positivity) (by positivity))
      exact (div_le_one (by positivity)).mpr (by linarith)
    · have hz : visibleScores S i = fun _ => 0 := by
        funext j
        cases j with
        | none => rfl
        | some j =>
          change q i.val * k (site i j).val = 0
          simp [q, hi]
      apply visible_probability_error
      intro v hv
      change |softmaxAverage (visibleScores S i) v - _| ≤ _
      rw [hz, abs_sub_comm]
      apply (selfBias_uniform_read i hA.le v hv).trans
      apply div_le_div_of_nonneg_left (mul_nonneg (by norm_num) hB) (by positivity)
      exact_mod_cast (show M + 1 ≤ i.val + 2 by omega)

/-- At requested row accuracy ε, one pair of bounded scalar position maps
works for all lengths with query/key norm product at most A·4^⌈2(exp A−1)/ε⌉. -/
theorem binomial_precision_upper {A ε : ℝ} (hA : 0 < A) (hε : 0 < ε) :
    let M := ⌈2 * (Real.exp A-1) / ε⌉₊
    ∃ q k : ℕ → ℝ, (∀ i, |q i| ≤ A) ∧ (∀ j, |k j| ≤ (4 : ℝ)^M) ∧
      ∀ (n : ℕ) (i : Fin n), ∑ j, |causalRows (scalarPositionScores q k n) i j -
        causalRows (selfBias n A) i j| ≤ ε := by
  let M := ⌈2 * (Real.exp A-1) / ε⌉₊
  obtain ⟨q, k, hq, hk, hr⟩ := binomial_prefix_budget hA M
  refine ⟨q, k, hq, hk, fun n i => (hr n i).trans ?_⟩
  apply (div_le_iff₀ (by positivity)).mpr
  have h := (div_le_iff₀ hε).mp (Nat.le_ceil (2*(Real.exp A-1)/ε))
  change 2*(Real.exp A-1) ≤ (M : ℝ)*ε at h
  nlinarith

end RigorousNN.Autoregressive.CausalDiagonal
