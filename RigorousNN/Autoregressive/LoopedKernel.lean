/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
module

public import RigorousNN.Autoregressive.UniformRetrieval
import Mathlib.Analysis.Complex.ExponentialBounds

/-!
# A shared one-dimensional softmax kernel for parallel local updates

The query and key have two integer coordinates. After stabilization at the
center, the unnormalized weight of a site at distance `k` is `exp(-2 k²)`.
A near entry carrying a one and a channel empty throughout the neighborhood
can be distinguished at every width by the same two affine ReLU hinges.
-/

@[expose] public section

namespace RigorousNN.Autoregressive.LoopedTape

open Finset

/-- Two integer query coordinates. -/
def queryInt {w : ℕ} (i : Fin w) : Fin 2 → ℤ := ![4 * (i.val : ℤ), -2]

/-- Two integer key coordinates. -/
def keyInt {w : ℕ} (j : Fin w) : Fin 2 → ℤ := ![(j.val : ℤ), (j.val : ℤ) ^ 2]

/-- The positional dot product is independent of the input and iteration. -/
def score {w : ℕ} (i j : Fin w) : ℤ := ∑ k, queryInt i k * keyInt j k

theorem score_eq {w : ℕ} (i j : Fin w) :
    score i j = 4 * (i.val : ℤ) * j.val - 2 * (j.val : ℤ) ^ 2 := by
  simp [score, queryInt, keyInt, Fin.sum_univ_two]
  ring

/-- One output coordinate of the ordinary bidirectional, vector-value head. -/
noncomputable def read {w : ℕ} (i : Fin w) (value : Fin w → ℝ) : ℝ :=
  softmaxAverage (fun j => (score i j : ℝ)) value

/-- Stabilized Gaussian weight at integer distance. -/
noncomputable def weight (d : ℕ) : ℝ := Real.exp (-2 * (d : ℝ) ^ 2)

private theorem dist_sq {a b : ℕ} : ((Nat.dist a b : ℕ) : ℝ) ^ 2 = ((a : ℝ) - b) ^ 2 := by
  rcases le_total a b with h | h
  · rw [Nat.dist_eq_sub_of_le h, Nat.cast_sub h]
    ring
  · rw [Nat.dist_eq_sub_of_le_right h, Nat.cast_sub h]

/-- Subtracting the largest positional score yields an exact squared-distance logit. -/
theorem score_sub_self {w : ℕ} (i j : Fin w) :
    score i j - score i i = -2 * ((Nat.dist i.val j.val : ℕ) : ℤ) ^ 2 := by
  have he := dist_sq (a := i.val) (b := j.val)
  have hi : ((Nat.dist i.val j.val : ℕ) : ℤ) ^ 2 = ((i.val : ℤ) - j.val) ^ 2 := by
    exact_mod_cast he
  rw [score_eq, score_eq, hi]
  ring

/-- The centered Gaussian ratio equals the original unshifted softmax dot product. -/
theorem read_eq {w : ℕ} (i : Fin w) (value : Fin w → ℝ) :
    read i value = (∑ j, weight (Nat.dist i.val j.val) * value j) /
      ∑ j : Fin w, weight (Nat.dist i.val j.val) := by
  have he (j : Fin w) : Real.exp (score i j : ℝ) =
      Real.exp (score i i : ℝ) * weight (Nat.dist i.val j.val) := by
    rw [weight, ← Real.exp_add]
    apply congrArg Real.exp
    have h : (score i j : ℝ) - (score i i : ℝ) = -2 * ((Nat.dist i.val j.val : ℕ) : ℝ) ^ 2 := by
      exact_mod_cast score_sub_self i j
    linarith
  have hd : ∑ j, Real.exp (score i j : ℝ) = Real.exp (score i i : ℝ) *
      ∑ j : Fin w, weight (Nat.dist i.val j.val) := by
    rw [Finset.mul_sum]
    exact Finset.sum_congr rfl fun j _ => he j
  have hn : (∑ j, Real.exp (score i j : ℝ) * value j) = Real.exp (score i i : ℝ) *
      ∑ j, weight (Nat.dist i.val j.val) * value j := by
    rw [Finset.mul_sum]
    exact Finset.sum_congr rfl fun j _ => by rw [he j, mul_assoc]
  rw [read, softmaxAverage, hn, hd]
  exact mul_div_mul_left _ _ (Real.exp_ne_zero _)

private theorem exp_two_bounds : (7 : ℝ) ≤ Real.exp 2 ∧ Real.exp 2 ≤ 8 := by
  rw [show (2 : ℝ) = 1 + 1 by norm_num, Real.exp_add]
  have hl : (27 / 10 : ℝ) ≤ Real.exp 1 := by linarith [Real.exp_one_gt_d9]
  have hu : Real.exp 1 ≤ (14 / 5 : ℝ) := by linarith [Real.exp_one_lt_d9]
  constructor
  · nlinarith [mul_self_le_mul_self (by norm_num : (0 : ℝ) ≤ 27/10) hl]
  · nlinarith [mul_self_le_mul_self (Real.exp_pos 1).le hu]

theorem near_weight_bounds : (1 / 8 : ℝ) ≤ weight 1 ∧ weight 1 ≤ 1 / 7 := by
  simp only [weight, Nat.cast_one, one_pow, mul_one, Real.exp_neg, ← one_div]
  exact ⟨one_div_le_one_div_of_le (Real.exp_pos _) exp_two_bounds.2,
    one_div_le_one_div_of_le (by norm_num) exp_two_bounds.1⟩

@[simp] theorem weight_zero : weight 0 = 1 := by norm_num [weight]

theorem weight_pos (d : ℕ) : 0 < weight d := Real.exp_pos _

private lemma weight_pow (d : ℕ) : weight d = weight 1 ^ (d ^ 2) := by
  simp only [weight, Nat.cast_one, one_pow, mul_one, ← Real.exp_nat_mul, Nat.cast_pow]
  congr 1
  ring

private theorem geometric_upper (d : ℕ) : weight d ≤ (1 / 7 : ℝ) ^ d := by
  rw [weight_pow]
  apply (pow_le_pow_left₀ (weight_pos _).le near_weight_bounds.2 _).trans
  apply pow_le_pow_of_le_one (by norm_num) (by norm_num)
  simpa [pow_two] using Nat.le_mul_self d

theorem weight_far_upper {d : ℕ} (hd : 2 ≤ d) :
    weight d ≤ (1 / 49 : ℝ) * (1 / 7 : ℝ) ^ d := by
  rw [weight_pow]
  have hd' : d + 2 ≤ d ^ 2 := by nlinarith [Nat.mul_le_mul_left d hd]
  calc
    _ ≤ (1 / 7 : ℝ) ^ (d ^ 2) := pow_le_pow_left₀ (weight_pos _).le near_weight_bounds.2 _
    _ ≤ (1 / 7 : ℝ) ^ (d + 2) := pow_le_pow_of_le_one (by norm_num) (by norm_num) hd'
    _ = _ := by rw [pow_add]; ring

theorem geometric_mass {w : ℕ} (i : Fin w) :
    ∑ j : Fin w, (1 / 7 : ℝ) ^ Nat.dist i.val j.val ≤ 4 / 3 := by
  have h := Attention.radial_mass_le (1 / 7 : ℝ) (by norm_num) (by norm_num) i
  norm_num at h ⊢
  exact h

theorem denominator_bounds {w : ℕ} (i : Fin w) :
    1 ≤ ∑ j : Fin w, weight (Nat.dist i.val j.val) ∧
    (∑ j : Fin w, weight (Nat.dist i.val j.val)) ≤ 4 / 3 := by
  constructor
  · simpa using Finset.single_le_sum (fun j _ => (weight_pos (Nat.dist i.val j.val)).le)
      (Finset.mem_univ i)
  · exact (Finset.sum_le_sum (fun j _ => geometric_upper _)).trans (geometric_mass i)

/-- A one in the center or either immediate neighbor yields a read of at least 3/32. -/
theorem read_near_lower {w : ℕ} (i j : Fin w) (value : Fin w → ℝ) (hnn : ∀ k, 0 ≤ value k)
    (hj : Nat.dist i.val j.val ≤ 1) (hv : value j = 1) : 3 / 32 ≤ read i value := by
  have h₁ : (1 / 8 : ℝ) ≤ weight (Nat.dist i.val j.val) := by
    have hd : Nat.dist i.val j.val = 0 ∨ Nat.dist i.val j.val = 1 := by omega
    rcases hd with he | he
    · norm_num [he]
    · exact he ▸ near_weight_bounds.1
  have hnum := Finset.single_le_sum (fun k _ => mul_nonneg
    (weight_pos (Nat.dist i.val k.val)).le (hnn k)) (Finset.mem_univ j)
  rw [hv, mul_one] at hnum
  obtain ⟨hl, hu⟩ := denominator_bounds i
  rw [read_eq, le_div_iff₀ (by linarith)]
  linarith

/-- A bounded channel empty at all three near sites contributes at most 1/147. -/
theorem read_far_upper {w : ℕ} (i : Fin w) (value : Fin w → ℝ) (hu : ∀ k, value k ≤ 1)
    (hmiss : ∀ j : Fin w, Nat.dist i.val j.val ≤ 1 → value j = 0) :
    read i value ≤ 1 / 147 := by
  let r (j : Fin w) := (1 / 7 : ℝ) ^ Nat.dist i.val j.val
  let v (j : Fin w) := weight (Nat.dist i.val j.val) * value j
  have hgeom := geometric_mass i
  have hr : (∑ j ∈ Finset.univ.erase i, r j) ≤ 1 / 3 := by
    have he := Finset.add_sum_erase Finset.univ r (Finset.mem_univ i)
    have hi : r i = 1 := by simp [r]
    change (∑ j, r j) ≤ 4 / 3 at hgeom
    linarith
  have hpt (j : Fin w) : v j ≤ (1 / 49) * r j := by
    by_cases h : Nat.dist i.val j.val ≤ 1
    · simp [v, hmiss j h, r]
    · exact (mul_le_of_le_one_right (weight_pos _).le (hu j)).trans (weight_far_upper (by omega))
  have htail : ∑ j ∈ Finset.univ.erase i, v j ≤ 1 / 147 := by
    calc
      _ ≤ ∑ j ∈ Finset.univ.erase i, (1 / 49) * r j := Finset.sum_le_sum (fun j _ => hpt j)
      _ = (1 / 49) * ∑ j ∈ Finset.univ.erase i, r j := (Finset.mul_sum ..).symm
      _ ≤ _ := by linarith
  have hv := Finset.add_sum_erase Finset.univ v (Finset.mem_univ i)
  have hi : v i = 0 := by simp [v, hmiss i (by simp)]
  obtain ⟨hl, _⟩ := denominator_bounds i
  rw [read_eq, div_le_iff₀ (by linarith)]
  change (∑ j, v j) ≤ _
  linarith

/-- Shared affine rescaling and two ReLUs. Inputs up to 1/32 decode to zero;
inputs of at least 1/16 decode to one. -/
noncomputable def restore (u : ℝ) : ℝ := bitRamp (16 * u - 1 / 4)

theorem restore_zero {u e : ℝ} (hu : u ≤ 1 / 147) (he : |e| ≤ 1 / 64) :
    restore (u + e) = 0 := bitRamp_of_le_quarter (by linarith [(abs_le.mp he).2])

theorem restore_one {u e : ℝ} (hu : 3 / 32 ≤ u) (he : |e| ≤ 1 / 64) :
    restore (u + e) = 1 := bitRamp_of_three_quarters_le (by linarith [(abs_le.mp he).1])

end RigorousNN.Autoregressive.LoopedTape
