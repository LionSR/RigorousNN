/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
module

public import RigorousNN.Autoregressive.CausalMaskedRows
public import Mathlib.Analysis.Convex.SpecificFunctions.Basic

/-!
# How added historical scores change an entire causal softmax row

Adding nonnegative mass changes a probability vector in ℓ¹ by at most twice
the added fraction of the final mass. For historical logits between zero
and the self bonus, the exponential secant bounds this surplus by their sum.
-/

@[expose] public section

open Finset

namespace RigorousNN.Autoregressive.CausalDiagonal

/-- Adding nonnegative masses to a finite measure changes its normalization
in ℓ¹ by at most twice the fraction of added mass in the final measure. -/
theorem normalized_mass_surplus_l1 {ι : Type*} [Fintype ι] (w d : ι → ℝ)
    (hw : ∀ j, 0 ≤ w j) (hd : ∀ j, 0 ≤ d j) (ht : 0 < ∑ j, w j) :
    (∑ j, |(w j + d j) / (∑ k, (w k + d k)) - w j / (∑ k, w k)|) ≤
      2 * (∑ j, d j) / (∑ k, (w k + d k)) := by
  let W := ∑ j, w j
  let D := ∑ j, d j
  have hW : 0 < W := ht
  have hD : 0 ≤ D := sum_nonneg (fun j _ => hd j)
  have hT : 0 < W + D := add_pos_of_pos_of_nonneg hW hD
  simp only [sum_add_distrib]
  change (∑ j, |(w j + d j) / (W + D) - w j / W|) ≤ 2 * D / (W + D)
  calc
    _ ≤ ∑ j, (d j + w j * (D / W)) / (W + D) := sum_le_sum fun j _ => by
      have eqn : (w j + d j) / (W + D) - w j / W = (d j - w j * (D / W)) / (W + D) := by
        field_simp
        ring
      rw [eqn, abs_div, abs_of_pos hT]
      apply div_le_div_of_nonneg_right _ hT.le
      simpa [abs_of_nonneg (hd j), abs_of_nonneg (mul_nonneg (hw j) (div_nonneg hD hW.le))]
        using abs_sub (d j) (w j * (D / W))
    _ = _ := by
      rw [← sum_div, sum_add_distrib, ← sum_mul]
      change (D + W * (D / W)) / (W + D) = _
      field_simp
      ring

/-- The secant on [0,A] bounds the surplus in unnormalized softmax mass.
When A=0 the segment consists only of the origin. -/
theorem exp_sub_one_le_secant {A z : ℝ} (hz : 0 ≤ z) (hzA : z ≤ A) :
    Real.exp z - 1 ≤ ((Real.exp A - 1) / A) * z := by
  rcases (hz.trans hzA).eq_or_lt with h | hA
  · subst A
    have hzero : z = 0 := le_antisymm hzA hz
    simp [hzero]
  · have hc := convexOn_exp.2 (Set.mem_univ (0 : ℝ)) (Set.mem_univ A)
      (sub_nonneg.mpr ((div_le_one hA).mpr hzA)) (div_nonneg hz hA.le)
      (sub_add_cancel (1 : ℝ) (z / A))
    simp only [smul_eq_mul, mul_zero, zero_add, Real.exp_zero, mul_one,
      div_mul_cancel₀ z hA.ne'] at hc
    calc
      Real.exp z - 1 ≤ 1 - z / A + z / A * Real.exp A - 1 := by linarith
      _ = _ := by ring

/-- Scores of old keys contribute in proportion to their total and inversely
to the visible row length. BOS stays at zero and the self score stays at A. -/
theorem causal_surplus_l1_of_old_sites {n : ℕ} (M : Matrix (Fin n) (Fin n) ℝ) (i : Fin n)
    {A : ℝ} (hA : 0 ≤ A) (hself : M i i = A)
    (hold : ∀ j, j < i → 0 ≤ M i j ∧ M i j ≤ A) :
    (∑ j, |causalRows M i j - causalRows (selfBias n A) i j|) ≤
      (2 / (i.val + 2 : ℝ)) * ((Real.exp A - 1) / A) *
        ∑ j : Fin i.val, M i (site i j.castSucc) := by
  classical
  let T := visibleScores (selfBias n A) i
  let z : Visible i → ℝ
    | none => 0
    | some j => if site i j = i then 0 else M i (site i j)
  let w (j : Visible i) := Real.exp (T j)
  let d (j : Visible i) := Real.exp (z j) - 1
  have htz (j : Visible i) : 0 ≤ T j ∧ 0 ≤ z j ∧ z j ≤ A := by
    cases j with
    | none => simpa [T, visibleScores, z] using hA
    | some j =>
      by_cases h : site i j = i
      · simp [T, visibleScores, selfBias, z, h, hA]
      · simpa [T, visibleScores, selfBias, z, h, Ne.symm h] using
          hold (site i j) (lt_of_le_of_ne (site_le i j) h)
  have he (j : Visible i) : Real.exp (visibleScores M i j) = w j + d j := by
    cases j with
    | none => simp [w, d, T, visibleScores, z]
    | some j =>
      by_cases h : site i j = i
      · simp [w, d, T, visibleScores, selfBias, z, h, hself]
      · simp [w, d, T, visibleScores, selfBias, z, h, Ne.symm h]
  have hw (j : Visible i) : 1 ≤ w j := Real.one_le_exp_iff.mpr (htz j).1
  have hW : 0 < ∑ j, w j := (Real.exp_pos (T none)).trans_le
    (single_le_sum (fun j _ => (Real.exp_pos (T j)).le) (mem_univ none))
  have hd (j : Visible i) : 0 ≤ d j := sub_nonneg.mpr (Real.one_le_exp_iff.mpr (htz j).2.1)
  have hden : (i.val + 2 : ℝ) ≤ ∑ j, (w j + d j) := by
    calc
      _ = ∑ _j : Visible i, (1:ℝ) := by simp [Visible]; ring
      _ ≤ _ := sum_le_sum fun j _ => (hw j).trans (le_add_of_nonneg_right (hd j))
  have hzsum : (∑ j, z j) = ∑ j : Fin i.val, M i (site i j.castSucc) := by
    rw [Fintype.sum_option, Fin.sum_univ_castSucc]
    have h (j : Fin i.val) : site i j.castSucc ≠ i := by
      intro eqn
      have hv := congrArg Fin.val eqn
      exact j.isLt.ne (show j.val = i.val from hv)
    simp [z, h, show site i (Fin.last i.val) = i from Fin.ext rfl]
  have hdelta : (∑ j, d j) ≤ ((Real.exp A - 1) / A) * ∑ j, z j := by
    rw [mul_sum]
    exact sum_le_sum fun j _ => exp_sub_one_le_secant (htz j).2.1 (htz j).2.2
  have hh := normalized_mass_surplus_l1 w d (fun j => (Real.exp_pos (T j)).le) hd hW
  simp only [causalRows, probabilities, he]
  change (∑ j, |(w j + d j) / (∑ k, (w k + d k)) - w j / (∑ k, w k)|) ≤ _
  calc
    _ ≤ _ := hh
    _ ≤ 2 * (∑ j, d j) / (i.val + 2 : ℝ) :=
      div_le_div_of_nonneg_left (mul_nonneg (by norm_num) (sum_nonneg (fun j _ => hd j)))
        (by positivity) hden
    _ = (2 / (i.val + 2 : ℝ)) * (∑ j, d j) := by ring
    _ ≤ _ := by
      rw [mul_assoc, ← hzsum]
      exact mul_le_mul_of_nonneg_left hdelta (by positivity)

/-- Prefix-indexed form for a positive self bonus. The old sites are exactly
the `Fin i.val` ordinary positions before the current one. -/
theorem causal_surplus_l1 {n : ℕ} (M : Matrix (Fin n) (Fin n) ℝ) (i : Fin n)
    {A : ℝ} (hA : 0 < A) (hself : M i i = A)
    (hprev : ∀ j : Fin i.val, 0 ≤ M i (site i j.castSucc) ∧ M i (site i j.castSucc) ≤ A) :
    (∑ j, |causalRows M i j - causalRows (selfBias n A) i j|) ≤
      (2 / (i.val + 2 : ℝ)) * ((Real.exp A - 1) / A) *
        ∑ j : Fin i.val, M i (site i j.castSucc) := by
  apply causal_surplus_l1_of_old_sites M i hA.le hself
  intro j hj
  exact hprev ⟨j.val,hj⟩

end RigorousNN.Autoregressive.CausalDiagonal
