/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
module

public import Mathlib.Algebra.BigOperators.Intervals
public import Mathlib.Data.Nat.Dist
public import RigorousNN.Autoregressive.LinearAttention
public import RigorousNN.Autoregressive.RetrievalMemory
public import RigorousNN.Autoregressive.SoftmaxMargin

/-!
# Uniform indexed retrieval with a fixed-gain positional softmax head

On integer addresses a parabolic positional score has a quadratic margin in
the distance to the requested position. Summing its tails gives a bound independent of the context
length. Thus one fixed gain works simultaneously at every finite length. The
positions and their squares are unbounded and the whole key-value table is
visible at read time.
-/

@[expose] public section

namespace RigorousNN.Autoregressive.Attention

open Finset
open scoped BigOperators Matrix

private lemma geometric_tail_le (a : ℝ) (ha : 0 ≤ a) (hlt : a < 1) (l : ℕ) :
    ∑ k ∈ range l, a^(k+1) ≤ a / (1-a) := by
  have telescopes (m : ℕ) : (∑ k ∈ range m, a^(k+1)) * (1-a) = a - a^(m+1) := by
    induction m with
    | zero => simp
    | succ m ih => rw [sum_range_succ, add_mul, ih, pow_succ _ (m+1)]; ring
  rw [le_div_iff₀ (sub_pos.mpr hlt), telescopes]
  linarith [pow_nonneg ha (l+1)]

/-- Total mass of a geometric kernel on a finite interval of integer addresses. -/
lemma radial_mass_le (a : ℝ) (ha : 0 ≤ a) (hlt : a < 1) {n : ℕ} (i : Fin n) :
    (∑ j : Fin n, a ^ Nat.dist i.val j.val) ≤ 1 + 2 * (a / (1-a)) := by
  let f (j : ℕ) := a ^ Nat.dist i.val j
  have hleft : (∑ j ∈ range i.val, f j) = ∑ k ∈ range i.val, a ^ (k+1) := by
    rw [← sum_range_reflect (fun k => a ^ (k+1))]
    refine sum_congr rfl fun j hj => ?_
    have hj' := mem_range.mp hj
    have he : i.val - j = i.val - 1 - j + 1 := by omega
    simp [f, Nat.dist_eq_sub_of_le_right hj'.le, he]
  have hright (k : ℕ) : f (i.val+1+k) = a ^ (k+1) := by
    change a ^ Nat.dist i.val (i.val + 1 + k) = _
    rw [Nat.dist_eq_sub_of_le (by omega)]
    congr 1
    omega
  have hlen : i.val+1+(n-(i.val+1)) = n := by omega
  change (∑ j : Fin n, f j.val) ≤ _
  rw [Fin.sum_univ_eq_sum_range, ← hlen, sum_range_add, sum_range_succ, hleft]
  simp only [hright]
  have hcenter : f i.val = 1 := by simp [f]
  rw [hcenter]
  linarith [geometric_tail_le a ha hlt i.val, geometric_tail_le a ha hlt (n-(i.val+1))]

/-- The squared gap between integer slots bounds their absolute distance. -/
lemma dist_le_square (i j : ℕ) : (Nat.dist i j : ℝ) ≤ ((i : ℝ) - j)^2 := by
  have hnat : Nat.dist i j ≤ (Nat.dist i j)^2 := by
    simpa [sq] using Nat.le_mul_self (Nat.dist i j)
  have hreal : (Nat.dist i j : ℝ) ≤ ((Nat.dist i j : ℝ))^2 := by exact_mod_cast hnat
  rcases le_total i j with h | h
  · rw [Nat.dist_eq_sub_of_le h, Nat.cast_sub h] at hreal ⊢
    nlinarith
  · rw [Nat.dist_eq_sub_of_le_right h, Nat.cast_sub h] at hreal ⊢
    exact hreal

/-- The requested position keeps a nonvanishing softmax weight at every
sequence length, with the same gain `g` in the two positional features. -/
theorem positional_diagonal_uniform {n : ℕ} (g : ℝ) (hg : 0 < g) (i : Fin n) :
    1 / (1 + 2 * (Real.exp (-g) / (1 - Real.exp (-g)))) ≤
      softmax (positionalScores n g) i i := by
  let a := Real.exp (-g)
  have ha : 0 < a := Real.exp_pos _
  have hlt : a < 1 := Real.exp_lt_one_iff.mpr (neg_lt_zero.mpr hg)
  let s := positionalScores n g
  have hpt (j : Fin n) : Real.exp (s i j) ≤ Real.exp (s i i) * a ^ Nat.dist i.val j.val := by
    rw [← Real.exp_nat_mul, ← Real.exp_add]
    apply Real.exp_le_exp.mpr
    simp [s, positionalScores, Matrix.mul_apply, Fin.sum_univ_two]
    nlinarith [mul_nonneg hg.le (sub_nonneg.mpr (dist_le_square i.val j.val))]
  have hdenom : 0 < ∑ j, Real.exp (s i j) :=
    (Real.exp_pos _).trans_le (single_le_sum (fun j _ => (Real.exp_pos (s i j)).le)
             (mem_univ i))
  have hsum : (∑ j, Real.exp (s i j)) ≤ Real.exp (s i i) * (1+2*(a/(1-a))) := by
    calc _ ≤ ∑ j, Real.exp (s i i) * a ^ Nat.dist i.val j.val := sum_le_sum fun j _ => hpt j
         _ = _ := (mul_sum ..).symm
         _ ≤ _ := mul_le_mul_of_nonneg_left (radial_mass_le a ha.le hlt i) (Real.exp_pos _).le
  change 1 / (1+2*(a/(1-a))) ≤ Real.exp (s i i) / ∑ j, Real.exp (s i j)
  rw [div_le_div_iff₀ (by positivity) hdenom, one_mul]
  exact hsum

/-- At gain `log 7` at least three quarters of the row's mass falls on the
requested position, uniformly over every finite context length. -/
theorem positional_diagonal_three_quarters {n : ℕ} (i : Fin n) :
    (3 / 4 : ℝ) ≤ softmax (positionalScores n (Real.log 7)) i i := by
  have h := positional_diagonal_uniform (Real.log 7) (Real.log_pos (by norm_num)) i
  rw [Real.exp_neg, Real.exp_log (by norm_num)] at h
  norm_num at h ⊢
  exact h

/-- Scalar output of the single positional softmax head on binary values. -/
noncomputable def bitRead {n : ℕ} (x : Fin n → Bool) (i : Fin n) : ℝ :=
  (softmax (positionalScores n (Real.log 7)) *ᵥ fun j => if x j then 1 else 0) i

private lemma bitRead_as_sum {n : ℕ} (x : Fin n → Bool) (i : Fin n) :
    bitRead x i = ∑ j, if x j then softmax (positionalScores n (Real.log 7)) i j else 0 := by
  simp [bitRead, Matrix.mulVec, dotProduct, mul_ite]

private lemma three_quarters_le_bitRead {n : ℕ} (x : Fin n → Bool) (i : Fin n) (hx : x i = true) :
    (3 / 4 : ℝ) ≤ bitRead x i := by
  rw [bitRead_as_sum]
  let w := softmax (positionalScores n (Real.log 7)) i
  have hpos (j : Fin n) : 0 ≤ w j := by
    change 0 ≤ Real.exp _ / ∑ k, Real.exp ((positionalScores n (Real.log 7)) i k)
    exact div_nonneg (Real.exp_pos _).le (sum_nonneg fun k _ => (Real.exp_pos _).le)
  have hterm (j : Fin n) (_ : j ∈ univ) : 0 ≤ (if x j then w j else 0) := by
    split <;> simp [hpos]
  have hdiag := single_le_sum hterm (mem_univ i)
  simp only [hx, ite_true] at hdiag
  exact (positional_diagonal_three_quarters i).trans hdiag

private lemma bitRead_complement {n : ℕ} (x : Fin n → Bool) (i : Fin n) :
    bitRead x i + bitRead (fun j => !(x j)) i = 1 := by
  let s := positionalScores n (Real.log 7)
  rw [bitRead_as_sum, bitRead_as_sum, ← sum_add_distrib]
  calc _ = ∑ j, softmax s i j := by
         apply sum_congr rfl
         intro j _
         cases x j <;> simp [s]
       _ = 1 := by
         have hpos : 0 < ∑ j, Real.exp (s i j) :=
           (Real.exp_pos _).trans_le (single_le_sum (fun j _ => (Real.exp_pos (s i j)).le)
             (mem_univ i))
         simp [softmax, div_eq_mul_inv, ← sum_mul, hpos.ne']

/-- The head output is a convex average of zeros and ones. -/
theorem bitRead_mem_unit_interval {n : ℕ} (x : Fin n → Bool) (i : Fin n) :
    bitRead x i ∈ Set.Icc (0 : ℝ) 1 := by
  have hnonneg (y : Fin n → Bool) : 0 ≤ bitRead y i := by
    rw [bitRead_as_sum]
    apply sum_nonneg
    intro j _
    split
    · exact div_nonneg (Real.exp_pos _).le (sum_nonneg fun k _ => (Real.exp_pos _).le)
    · exact le_rfl
  exact ⟨hnonneg x, by linarith [bitRead_complement x i, hnonneg (fun j => !(x j))]⟩

/-- Every bit is recovered with margin at least `1 / 4` around the threshold
`1 / 2`. This includes boundary positions and singleton inputs. -/
theorem bitRead_margin {n : ℕ} (x : Fin n → Bool) (i : Fin n) :
    (x i = true → (3 / 4 : ℝ) ≤ bitRead x i) ∧ (x i = false → bitRead x i ≤ 1 / 4) := by
  refine ⟨three_quarters_le_bitRead x i, fun hx => ?_⟩
  have hc := three_quarters_le_bitRead (fun j => !(x j)) i (by simp [hx])
  linarith [bitRead_complement x i]

/-- Exact classification by thresholding the output of this single fixed-gain head. -/
theorem bitRead_threshold {n : ℕ} (x : Fin n → Bool) (i : Fin n) :
    decide ((1 / 2 : ℝ) < bitRead x i) = x i := by
  obtain ⟨h₁, h₀⟩ := bitRead_margin x i
  cases hx : x i with
  | false => simpa using (by linarith [h₀ hx] : bitRead x i ≤ 1 / 2)
  | true => simpa using (by linarith [h₁ hx] : (1 / 2 : ℝ) < bitRead x i)

/-- Two fixed ReLU units after the scalar readout recover the bit as an exact
real output. All weights and the positional feature formulas are shared across lengths. -/
theorem bitRead_relu_exact {n : ℕ} (x : Fin n → Bool) (i : Fin n) :
    bitRamp (bitRead x i) = if x i then 1 else 0 := by
  obtain ⟨h₁, h₀⟩ := bitRead_margin x i
  cases hx : x i with
  | false => exact bitRamp_of_le_quarter (h₀ hx)
  | true => exact bitRamp_of_three_quarters_le (h₁ hx)

/-- Conversely, if every competitor's score lies at most `B` below the target,
its weight is bounded above, even when it is the unique winner. -/
theorem target_mass_le_of_score_range {m n : ℕ} (s : Matrix (Fin m) (Fin n) ℝ)
    (i : Fin m) (j : Fin n) (B : ℝ) (hrange : ∀ k, k ≠ j → s i j - B ≤ s i k) :
    softmax s i j ≤ 1 / (1 + ((n - 1 : ℕ) : ℝ) * Real.exp (-B)) := by
  have hcmp : ∑ _ ∈ (univ.erase j), Real.exp (s i j - B) ≤
      ∑ k ∈ (univ.erase j), Real.exp (s i k) :=
    sum_le_sum fun k hk => Real.exp_le_exp.mpr (hrange k (mem_erase.mp hk).1)
  have hden : 0 < ∑ k, Real.exp (s i k) :=
    (Real.exp_pos _).trans_le (single_le_sum (fun k _ => (Real.exp_pos (s i k)).le) (mem_univ j))
  change Real.exp (s i j) / (∑ k, Real.exp (s i k)) ≤ _
  rw [div_le_div_iff₀ hden (by positivity), one_mul]
  calc _ = Real.exp (s i j) + ((n - 1 : ℕ) : ℝ) * Real.exp (s i j - B) := by
           rw [sub_eq_add_neg, Real.exp_add]; ring
       _ ≤ Real.exp (s i j) + ∑ k ∈ (univ.erase j), Real.exp (s i k) := by
           apply add_le_add_right
           simpa using hcmp
       _ = _ := add_sum_erase univ (fun k => Real.exp (s i k)) (mem_univ j)

/-- Three-quarters mass with `n` visible keys requires dynamic score range
at least `log (3*(n-1))` when `n ≥ 2`, expressed without logarithm at `n=1`. -/
theorem score_range_required_for_three_quarters {m n : ℕ} (s : Matrix (Fin m) (Fin n) ℝ)
    (i : Fin m) (j : Fin n) (B : ℝ) (hrange : ∀ k, k ≠ j → s i j - B ≤ s i k)
    (hmass : (3 / 4 : ℝ) ≤ softmax s i j) : 3 * ((n - 1 : ℕ) : ℝ) ≤ Real.exp B := by
  have h := hmass.trans (target_mass_le_of_score_range s i j B hrange)
  rw [le_div_iff₀ (by positivity), Real.exp_neg] at h
  field_simp [(Real.exp_pos B).ne'] at h
  linarith

/-- A finite persistent state emulating the decisions of this head on every
prefix/query pair needs at least `2^n` states, even with arbitrary processing. -/
theorem finite_state_simulation_lower_bound {State : Type*} [Fintype State] {n : ℕ}
    (encode : (Fin n → Bool) → State) (answer : State → Fin n → Bool)
    (emulates : ∀ x i, answer (encode x) i = decide ((1 / 2 : ℝ) < bitRead x i)) :
    2 ^ n ≤ Fintype.card State := by
  simpa using Retrieval.exact_states encode answer fun x i =>
    (emulates x i).trans (bitRead_threshold x i)

end RigorousNN.Autoregressive.Attention
