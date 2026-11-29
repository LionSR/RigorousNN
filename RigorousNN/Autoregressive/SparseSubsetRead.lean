/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
module

public import RigorousNN.Autoregressive.SoftmaxMargin

/-!
# Recovering a bounded subset sum from one softmax average

Selected positions share score zero. Suppressing each other logit below `-g`
bounds the error of the scaled read by the total off-subset mass. For binary
values, two ReLU hinges per possible increment recover the exact count.
-/

@[expose] public section

namespace RigorousNN.Autoregressive

/-- The scaled read differs from the subset sum by at most the total
unnormalized mass of competitors. Selected logits are zero. -/
theorem subset_scaled_average_error_of_mass {ι : Type*} [Fintype ι] [Nonempty ι] [DecidableEq ι]
    (S : Finset ι) (score value : ι → ℝ) (hit : ∀ j ∈ S, score j = 0)
    (hv : ∀ j, 0 ≤ value j ∧ value j ≤ 1) :
    |(S.card : ℝ) * softmaxAverage score value - ∑ j ∈ S, value j| ≤
      ∑ j ∈ Sᶜ, Real.exp (score j) := by
  classical
  let c : ℝ := S.card
  let V := ∑ j ∈ S, value j
  let R := ∑ j ∈ Sᶜ, Real.exp (score j)
  let U := ∑ j ∈ Sᶜ, Real.exp (score j) * value j
  have hc : 0 ≤ c := Nat.cast_nonneg _
  have hv₀ : 0 ≤ V := Finset.sum_nonneg (fun j _ => (hv j).1)
  have hv₁ : V ≤ c := by
    calc
      _ ≤ ∑ _j ∈ S, (1 : ℝ) := Finset.sum_le_sum (fun j _ => (hv j).2)
      _ = _ := by simp [c]
  have hr : 0 ≤ R := Finset.sum_nonneg (fun j _ => (Real.exp_pos _).le)
  have hu₀ : 0 ≤ U := Finset.sum_nonneg fun j _ => mul_nonneg (Real.exp_pos _).le (hv j).1
  have hu₁ : U ≤ R := Finset.sum_le_sum fun j _ => mul_le_of_le_one_right (Real.exp_pos _).le
    (hv j).2
  have hden : ∑ j, Real.exp (score j) = c + R := by
    rw [← Finset.sum_add_sum_compl S]
    congr 1
    calc
      _ = ∑ _j ∈ S, (1 : ℝ) := Finset.sum_congr rfl (fun j hj => by simp [hit j hj])
      _ = _ := by simp [c]
  have hnum : ∑ j, Real.exp (score j) * value j = V + U := by
    rw [← Finset.sum_add_sum_compl S]
    congr 1
    exact Finset.sum_congr rfl (fun j hj => by simp [hit j hj])
  have hd : 0 < c + R := hden ▸
    Finset.sum_pos (fun j _ => Real.exp_pos (score j)) Finset.univ_nonempty
  change |c * ((∑ j, Real.exp (score j) * value j) / ∑ j, Real.exp (score j)) - V| ≤ R
  rw [hnum, hden, ← mul_div_assoc, abs_le]
  constructor
  · rw [le_sub_iff_add_le, le_div_iff₀ hd]
    nlinarith [mul_nonneg (sub_nonneg.mpr hv₁) hr, mul_nonneg hc hu₀, sq_nonneg R]
  · rw [sub_le_iff_le_add, div_le_iff₀ hd]
    nlinarith [mul_nonneg hc (sub_nonneg.mpr hu₁), mul_nonneg hr hv₀, sq_nonneg R]

/-- Multiply the normalized read by the number of selected positions. The
result approximates the unnormalized sum of their values with error at most
the number of candidates times the largest allowed off-subset weight. -/
theorem subset_scaled_average_error {ι : Type*} [Fintype ι] [Nonempty ι]
    (S : Finset ι) (g : ℝ) (score value : ι → ℝ) (hit : ∀ j ∈ S, score j = 0)
    (miss : ∀ j ∉ S, score j ≤ -g) (hv : ∀ j, 0 ≤ value j ∧ value j ≤ 1) :
    |(S.card : ℝ) * softmaxAverage score value - ∑ j ∈ S, value j| ≤
      (Fintype.card ι : ℝ) * Real.exp (-g) := by
  classical
  refine (subset_scaled_average_error_of_mass S score value hit hv).trans ?_
  calc
    _ ≤ ∑ _j ∈ Sᶜ, Real.exp (-g) := Finset.sum_le_sum (fun j hj =>
      Real.exp_le_exp.mpr (miss j (Finset.mem_compl.mp hj)))
    _ = (Sᶜ.card : ℝ) * Real.exp (-g) := by simp
    _ ≤ _ := mul_le_mul_of_nonneg_right (by exact_mod_cast Finset.card_le_univ Sᶜ)
      (Real.exp_pos _).le

theorem subset_scaled_average_eighth {ι : Type*} [Fintype ι] [Nonempty ι]
    (S : Finset ι) (g : ℝ) (score value : ι → ℝ) (hit : ∀ j ∈ S, score j = 0)
    (miss : ∀ j ∉ S, score j ≤ -g) (hv : ∀ j, 0 ≤ value j ∧ value j ≤ 1)
    (hg : (Fintype.card ι : ℝ) * Real.exp (-g) ≤ 1 / 8) :
    |(S.card : ℝ) * softmaxAverage score value - ∑ j ∈ S, value j| ≤ 1 / 8 :=
  (subset_scaled_average_error S g score value hit miss hv).trans hg

/-- Decode a nonnegative integer up to `M` using `2M` shared ReLU hinges. -/
noncomputable def subsetCountRound (M : ℕ) (z : ℝ) : ℝ :=
  ∑ k ∈ Finset.range M, bitRamp (z - k)

/-- Every point within one quarter of a valid count lies on its plateau. -/
theorem subsetCountRound_exact_quarter (M n : ℕ) (hn : n ≤ M) (z : ℝ)
    (hz : |z - (n : ℝ)| ≤ 1 / 4) : subsetCountRound M z = (n : ℝ) := by
  have hbit (k : ℕ) : bitRamp (z - k) = if k < n then 1 else 0 := by
    obtain ⟨hl, hr⟩ := abs_le.mp hz
    by_cases h : k < n
    · rw [ite_eq_left h]
      apply bitRamp_of_three_quarters_le
      have hkn : (k : ℝ) + 1 ≤ n := by exact_mod_cast h
      linarith
    · rw [ite_eq_right h]
      apply bitRamp_of_le_quarter
      have hnk : (n : ℝ) ≤ k := by exact_mod_cast (Nat.le_of_not_gt h)
      linarith
  have hfilter : (Finset.range M).filter (fun k => k < n) = Finset.range n := by
    ext k
    simp only [Finset.mem_filter, Finset.mem_range]
    omega
  simp only [subsetCountRound, hbit, ← Finset.sum_filter, hfilter, Finset.sum_const,
    Finset.card_range, nsmul_eq_mul, mul_one]

/-- The error budget of the sparse read lies within the rounding plateau. -/
theorem subsetCountRound_exact (M n : ℕ) (hn : n ≤ M) (z : ℝ)
    (hz : |z - (n : ℝ)| ≤ 1 / 8) : subsetCountRound M z = (n : ℝ) :=
  subsetCountRound_exact_quarter M n hn z (hz.trans (by norm_num))

end RigorousNN.Autoregressive
