/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
module

public import RigorousNN.Autoregressive.CausalDiagonalDilution

/-!
# Scalar conditioning at high full-prefix softmax resolution

Every probability of the target self-bias at the first m ordinary positions
is at least 1/(m+exp A). A sufficiently small absolute row error therefore
controls the relative errors of both members of every reference log-odds
pair in the *same normalized row*. The required scalar parameter magnitude
grows exponentially when the requested absolute error scales as 1/m.
-/

@[expose] public section

open Finset
namespace RigorousNN.Autoregressive.CausalDiagonal

/-- Uniform lower bound for every visible probability, including the reference. -/
theorem selfBias_mass_floor {m : ℕ} (i : Fin m) {A : ℝ} (hA : 0 ≤ A) (u : Visible i) :
    1 / ((m : ℝ) + Real.exp A) ≤ causalRows (selfBias m A) i u := by
  let t : Visible i := some (Fin.last i.val)
  let B := Real.exp A - 1
  have he (j : Visible i) : Real.exp (visibleScores (selfBias m A) i j) =
      1 + (if t = j then B else 0) := by
    cases j with
    | none => simp [visibleScores, t]
    | some j =>
      have hj : (i = site i j) ↔ (Fin.last i.val = j) := by simp [Fin.ext_iff, site]
      by_cases h : Fin.last i.val = j <;> simp [t, visibleScores, selfBias, B, hj, h]
  have hden : (∑ j, Real.exp (visibleScores (selfBias m A) i j)) =
      (i.val : ℝ) + 1 + Real.exp A := by
    simp [he, Finset.sum_add_distrib, Visible, B]
  have hB : 0 ≤ B := sub_nonneg.mpr (Real.one_le_exp_iff.mpr hA)
  have hu : 1 ≤ Real.exp (visibleScores (selfBias m A) i u) := by
    rw [he]
    split <;> linarith
  have hi : (i.val : ℝ) + 1 ≤ m := by exact_mod_cast i.isLt
  unfold causalRows probabilities
  rw [hden]
  have hdenle : (i.val : ℝ) + 1 + Real.exp A ≤ m + Real.exp A := by linarith
  exact (one_div_le_one_div_of_le (by positivity) hdenle).trans
    (div_le_div_of_nonneg_right hu (by positivity))

/-- Coordinatewise relative probability errors of magnitude τ give a
log-odds tolerance log((1+τ)/(1−τ)) for two keys in the same row. -/
theorem score_contrast_of_relative_error {J : Type*} [Fintype J] (s t : J → ℝ) (j b : J)
    {τ : ℝ} (hτ : 0 ≤ τ) (hτ' : τ < 1)
    (herr : ∀ k, |probabilities s k - probabilities t k| ≤ τ * probabilities t k) :
    |(s j - s b) - (t j - t b)| ≤ Real.log ((1 + τ) / (1 - τ)) := by
  have hden (u : J → ℝ) : 0 < ∑ k, Real.exp (u k) := (Real.exp_pos (u b)).trans_le
    (single_le_sum (fun k _ => (Real.exp_pos (u k)).le) (mem_univ b))
  have hp (u : J → ℝ) (k : J) : 0 < probabilities u k :=
    div_pos (Real.exp_pos _) (hden u)
  have hc (u : J → ℝ) (k : J) :
      Real.log (probabilities u k) - Real.log (probabilities u b) = u k - u b := by
    simp [probabilities, Real.log_div (Real.exp_pos _).ne' (hden u).ne']
  have hb (k : J) : Real.log (1 - τ) ≤ Real.log (probabilities s k) - Real.log (probabilities t k)
      ∧ Real.log (probabilities s k) - Real.log (probabilities t k) ≤ Real.log (1 + τ) := by
    have hc₀ := abs_le.mp (herr k)
    have hlo : (1 - τ) * probabilities t k ≤ probabilities s k := by linarith
    have hhi : probabilities s k ≤ (1 + τ) * probabilities t k := by linarith
    have l := Real.log_le_log (mul_pos (sub_pos.mpr hτ') (hp t k)) hlo
    have r := Real.log_le_log (hp s k) hhi
    rw [Real.log_mul (sub_pos.mpr hτ').ne' (hp t k).ne'] at l
    rw [Real.log_mul (by positivity) (hp t k).ne'] at r
    constructor <;> linarith
  rw [← hc s j, ← hc t j, Real.log_div (by positivity) (sub_pos.mpr hτ').ne']
  exact abs_le.mpr ⟨by linarith [(hb j).1, (hb b).2], by linarith [(hb j).2, (hb b).1]⟩

/-- A normalized row has zero total probability error. The error on a
single key is therefore at most half the row's total absolute error. -/
theorem twice_coordinate_error {J : Type*} [Fintype J] (s t : J → ℝ) (b : J) :
    2 * |probabilities s b - probabilities t b| ≤ ∑ j, |probabilities s j - probabilities t j| := by
  classical
  let d j := probabilities s j - probabilities t j
  have hrow (u : J → ℝ) : ∑ j, probabilities u j = 1 := by
    have hden : 0 < ∑ j, Real.exp (u j) := (Real.exp_pos (u b)).trans_le
      (single_le_sum (fun j _ => (Real.exp_pos (u j)).le) (mem_univ b))
    simp [probabilities, ← Finset.sum_div, hden.ne']
  have hsum : ∑ j, d j = 0 := by simp [d, Finset.sum_sub_distrib, hrow]
  have he := sum_erase_add univ d (mem_univ b)
  have hm : ∑ j ∈ univ.erase b, d j = -(d b) := by linarith
  have hab := abs_sum_le_sum_abs d (univ.erase b)
  rw [hm, abs_neg] at hab
  change 2 * |d b| ≤ ∑ j, |d j|
  linarith [sum_erase_add univ (fun j => |d j|) (mem_univ b)]

/-- Full prefix row error, uniform in the row index, implies accuracy of
every observed reference-centered scalar score. -/
theorem full_row_score_fit {n : ℕ} {A ε τ : ℝ} (hA : 0 ≤ A) (hτ : 0 ≤ τ) (hτ' : τ < 1)
    (hres : ε * ((n : ℝ) + 1 + Real.exp A) ≤ 2 * τ) (q k : ℕ → ℝ)
    (herr : ∀ i : Fin (n + 1), ∑ j, |causalRows (scalarPositionScores q k (n + 1)) i j -
      causalRows (selfBias (n + 1) A) i j| ≤ ε) :
    Fits n A (Real.log ((1 + τ) / (1 - τ))) (fun i => q i.val) (fun j => k j.val) := by
  intro i j hji
  let u : Fin (i.val + 1) := ⟨j.val, Nat.lt_succ_of_le hji⟩
  let s := visibleScores (scalarPositionScores q k (n + 1)) i
  let t := visibleScores (selfBias (n + 1) A) i
  have hD : (0 : ℝ) < n + 1 + Real.exp A := by positivity
  have he (b : Visible i) : |probabilities s b - probabilities t b| ≤ τ * probabilities t b := by
    have hrow : |probabilities s b - probabilities t b| ≤ ε / 2 := by
      linarith [(twice_coordinate_error s t b).trans (herr i)]
    have hp : 1 / ((n : ℝ) + 1 + Real.exp A) ≤ probabilities t b := by
      simpa only [Nat.cast_add, Nat.cast_one, t, causalRows] using selfBias_mass_floor i hA b
    have hscale : ε / 2 * ((n : ℝ) + 1 + Real.exp A) ≤ τ := by linarith
    exact hrow.trans (((le_div_iff₀ hD).mpr hscale).trans
      (by simpa only [div_eq_mul_inv, one_mul] using mul_le_mul_of_nonneg_left hp hτ))
  have h := score_contrast_of_relative_error s t (some u) none hτ hτ' he
  have hj : site i u = j := Fin.ext rfl
  simpa [s, t, visibleScores, selfBias, scalarPositionScores, hj] using h

/-- For n+1 ordinary positions and a positive self bias A, full-row accuracy
proportional to 1/(n+1+exp A) forces a product of query and centered key
bounds at least (3A/4)3^n. The reference remains in every full prefix. -/
theorem full_row_precision {n : ℕ} {A ε Q R : ℝ} (hA : 0 < A) (hQ : 0 < Q)
    (q k : ℕ → ℝ) (hq : ∀ i, |q i| ≤ Q) (hk : ∀ i, |k i| ≤ R)
    (hres : ε * ((n : ℝ) + 1 + Real.exp A) ≤
      2 * ((Real.exp (A / 4) - 1) / (Real.exp (A / 4) + 1)))
    (herr : ∀ i : Fin (n + 1), ∑ j, |causalRows (scalarPositionScores q k (n + 1)) i j -
      causalRows (selfBias (n + 1) A) i j| ≤ ε) :
    (3 * A / 4) * (3 : ℝ) ^ n ≤ Q * R := by
  let E := Real.exp (A / 4)
  let τ := (E - 1) / (E + 1)
  have hE : 1 < E := Real.one_lt_exp_iff.mpr (by positivity)
  have hp : 0 < E + 1 := by linarith
  have ht : 0 ≤ τ := div_nonneg (by linarith) hp.le
  have ht' : τ < 1 := (div_lt_one hp).mpr (by linarith)
  have hlog : Real.log ((1 + τ) / (1 - τ)) = A / 4 := by
    have h : (1 + τ) / (1 - τ) = E := by
      apply (div_eq_iff (sub_pos.mpr ht').ne').mpr
      dsimp [τ]
      field_simp
      ring
    rw [h, Real.log_exp]
  have hfit := full_row_score_fit hA.le ht ht' hres q k herr
  rw [hlog] at hfit
  have bound := (feasible_iff (A := A) (δ := A / 4) (n := n)
    (by positivity) (by linarith) hQ).mp ⟨_, _, hfit, fun i => hq i.val, fun i => hk i.val⟩
  rwa [show (A - A / 4) / (A / 4) = 3 by field_simp; ring,
    show A - A / 4 = 3 * A / 4 by ring] at bound

/-- Inverse-accuracy exponent for one scalar bank serving every length.
For fixed A>0 the base-three exponent grows linearly with 1/ε. -/
theorem uniform_full_row_precision {A ε Q R : ℝ} (hA : 0 < A) (hε : 0 < ε) (hQ : 0 < Q)
    (q k : ℕ → ℝ) (hq : ∀ i, |q i| ≤ Q) (hk : ∀ i, |k i| ≤ R)
    (herr : ∀ (m : ℕ) (i : Fin m), ∑ j, |causalRows (scalarPositionScores q k m) i j -
      causalRows (selfBias m A) i j| ≤ ε) :
    let c := 2 * ((Real.exp (A / 4) - 1) / (Real.exp (A / 4) + 1))
    ε * (1 + Real.exp A) ≤ c →
      (3 * A / 4) * (3 : ℝ) ^ ⌊c / ε - (1 + Real.exp A)⌋₊ ≤ Q * R := by
  intro c hsmall
  let u := c / ε - (1 + Real.exp A)
  have hu : 0 ≤ u := sub_nonneg.mpr ((le_div_iff₀ hε).mpr (mul_comm ε _ ▸ hsmall))
  have hf : (⌊u⌋₊ : ℝ) ≤ u := Nat.floor_le hu
  have hcut : ε * ((⌊u⌋₊ : ℝ) + 1 + Real.exp A) ≤ c := by
    rw [mul_comm, ← le_div_iff₀ hε]
    dsimp [u] at hf
    linarith
  exact full_row_precision hA hQ q k hq hk hcut (herr (⌊u⌋₊ + 1))

end RigorousNN.Autoregressive.CausalDiagonal
