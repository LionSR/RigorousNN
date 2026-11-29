/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
module

public import RigorousNN.Autoregressive.TwoKeyAttention
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith

/-!
# A fixed absolute output-error obstruction for grouped-query attention

A nonblank key carries one bit for each head and query position. An independent
head uses its own coordinates to extract the selected bit with output 1/4 or
3/4 against a blank key. Singleton and two-key tests suffice to force any
grouped bank attaining absolute scalar error below 1/8 to use at least as
many total key coordinates per token. Candidate value maps are arbitrary
query-independent scalar maps, separately for each observed head.
-/

@[expose] public section

namespace RigorousNN.Autoregressive.Attention

open Matrix Finset

/-- A common set of query vectors that can read every strict sign pattern has
linearly independent rows. This is the homogeneous halfspace shattering bound. -/
theorem sign_reads_require_dimension {I J : Type*} [Fintype I] [Fintype J]
    (q : I → J → ℝ) (reads : ∀ x : I → Bool, ∃ k : J → ℝ, ∀ i,
      if x i then 0 < q i ⬝ᵥ k else q i ⬝ᵥ k < 0) : Fintype.card I ≤ Fintype.card J := by
  classical
  have li : LinearIndependent ℝ q := Fintype.linearIndependent_iff.mpr (by
    intro c hc i
    by_contra hci
    let x (i : I) := decide (0 ≤ c i)
    obtain ⟨k,hk⟩ := reads x
    have positive (a : I) (ha : c a ≠ 0) : 0 < c a * (q a ⬝ᵥ k) := by
      rcases lt_or_gt_of_ne ha with h | h
      · have hk' : q a ⬝ᵥ k < 0 := by simpa [x,not_le.mpr h] using hk a
        exact mul_pos_of_neg_of_neg h hk'
      · have hk' : 0 < q a ⬝ᵥ k := by simpa [x,h.le] using hk a
        exact mul_pos h hk'
    have nonnegative (a : I) : 0 ≤ c a * (q a ⬝ᵥ k) := by
      by_cases he : c a = 0
      · simp [he]
      · exact (positive a he).le
    have hp := sum_pos' (fun a (_ : a ∈ univ) => nonnegative a)
      ⟨i,mem_univ _,positive i hci⟩
    have coord (j : J) : (∑ a, c a * q a j) = 0 := by
      simpa [Finset.sum_apply] using congrFun hc j
    have hz : ∑ a, c a * (q a ⬝ᵥ k) = 0 := by
      simp only [dotProduct, mul_sum]
      rw [sum_comm]
      simp only [← mul_assoc, ← sum_mul, coord, zero_mul, sum_const_zero]
    linarith)
  simpa using li.fintype_card_le_finrank

/-- The nonblank token names a sign for every pair of head and query row.
Only one such token is used in any individual test prompt. -/
abbrev SignWord (H d : ℕ) := Fin H × Fin d → Bool

noncomputable def bitOutput (b : Bool) : ℝ := if b then 3/4 else 1/4

/-- Calibrating the two singleton responses within δ controls the weighted
read relative to its probability by δ for every score. -/
theorem calibrated_pair_error (z v₀ v₁ : ℝ) {δ : ℝ}
    (h₀ : |v₀| ≤ δ) (h₁ : |v₁ - 1| ≤ δ) :
    |twoKeyRead z v₀ v₁ - secondKeyProb z| ≤ δ := by
  let p := secondKeyProb z
  obtain ⟨hp,hp'⟩ := secondKeyProb_mem z
  have hform : twoKeyRead z v₀ v₁ - p = (1-p) * v₀ + p * (v₁-1) := by
    dsimp [p,twoKeyRead]; ring
  rw [hform]
  calc
    _ ≤ |(1-p) * v₀| + |p * (v₁-1)| := abs_add_le ..
    _ = (1-p) * |v₀| + p * |v₁-1| := by
      rw [abs_mul, abs_mul, abs_of_nonneg (sub_nonneg.mpr hp'.le), abs_of_pos hp]
    _ ≤ (1-p) * δ + p * δ := add_le_add
      (mul_le_mul_of_nonneg_left h₀ (sub_nonneg.mpr hp'.le))
      (mul_le_mul_of_nonneg_left h₁ hp.le)
    _ = δ := by ring

/-- The single-token response gives a query-independent calibration of both
candidate endpoint values. A binary output within 1/8 then determines the
strict sign of its score difference. -/
theorem accurate_pair_sign (z v₀ v₁ : ℝ) (b : Bool) {δ : ℝ} (hδ : δ < 1 / 8)
    (h₀ : |v₀| ≤ δ) (h₁ : |v₁ - 1| ≤ δ) (hpair : |twoKeyRead z v₀ v₁ - bitOutput b| ≤ δ) :
    if b then 0 < z else z < 0 := by
  let p := secondKeyProb z
  have hnear := calibrated_pair_error z v₀ v₁ h₀ h₁
  have hdist := (abs_sub_le p (twoKeyRead z v₀ v₁) (bitOutput b)).trans
    (add_le_add (by simpa only [abs_sub_comm p] using hnear : |p - twoKeyRead z v₀ v₁| ≤ δ) hpair)
  have hd : 0 < 1 + Real.exp z := by positivity
  cases b
  · simp only [Bool.false_eq_true, ↓reduceIte,bitOutput] at hdist ⊢
    have hhalf : p < 1 / 2 := by linarith [(abs_le.mp hdist).2]
    exact Real.exp_lt_one_iff.mp (by linarith [(div_lt_iff₀ hd).mp hhalf])
  · simp only [↓reduceIte,bitOutput] at hdist ⊢
    have hhalf : 1 / 2 < p := by linarith [(abs_le.mp hdist).1]
    exact Real.one_lt_exp_iff.mp (by linarith [(lt_div_iff₀ hd).mp hhalf])

/-- Each independent head is an actual width-`d` dot-product head. Its blank
value is zero and its value on a data key is one. Target logits are bounded by
`log 3`, uniformly in both dimension and head count. -/
theorem independent_sign_heads (H d : ℕ) :
    ∃ (Q : Fin H → Fin d → Fin d → ℝ)
      (K : Fin H → Option (SignWord H d) → Fin d → ℝ),
      (∀ h i j, |K h j i| ≤ Real.log 3) ∧
      ∀ h i x, twoKeyRead (Q h i ⬝ᵥ (K h (some x) - K h none)) 0 1 = bitOutput (x (h, i)) := by
  let K (h : Fin H) (key : Option (SignWord H d)) (i : Fin d) :=
    match key with
    | none => 0
    | some x => if x (h, i) then Real.log 3 else -Real.log 3
  have hlog : 0 ≤ Real.log 3 := Real.log_nonneg (by norm_num)
  refine ⟨fun _ i => Pi.single i 1,K,?_,?_⟩
  · intro h i j
    cases j with
    | none => simpa [K] using hlog
    | some x => cases hbit : x (h, i) <;> simp [K,hbit,abs_of_nonneg hlog]
  · intro h i x
    simp only [single_dotProduct,one_mul,Pi.sub_apply,K,sub_zero]
    cases hbit : x (h, i) <;>
      norm_num [twoKeyRead, secondKeyProb, bitOutput, Real.exp_neg, Real.exp_log]

/-- A constant absolute, *post-value* accuracy requirement on at most two keys
forces total key width `G * r ≥ H * d` for every assignment of `H` heads to `G`
banks. There are `2^(H * d)` possible data-key words. Keys and values can be
arbitrary functions of a token; they are shared across the test prompts. -/
theorem grouped_query_value_lower {H d G r : ℕ} (group : Fin H → Fin G)
    (Q : Fin H → Fin d → Fin r → ℝ)
    (K : Fin G → Option (SignWord H d) → Fin r → ℝ)
    (v : Fin H → Option (SignWord H d) → ℝ) {δ : ℝ} (hδ : δ < 1 / 8)
    (blank : ∀ h, |v h none| ≤ δ) (single : ∀ h x, |v h (some x) - 1| ≤ δ)
    (two : ∀ h i x, |twoKeyRead (Q h i ⬝ᵥ (K (group h) (some x) - K (group h) none))
      (v h none) (v h (some x)) - bitOutput (x (h, i))| ≤ δ) : H * d ≤ G * r := by
  let rows (a : Fin H × Fin d) (gc : Fin G × Fin r) :=
    if gc.1 = group a.1 then Q a.1 a.2 gc.2 else 0
  have allSigns (x : SignWord H d) :
      ∃ k : Fin G × Fin r → ℝ, ∀ a, if x a then 0 < rows a ⬝ᵥ k else rows a ⬝ᵥ k < 0 := by
    let k (gc : Fin G × Fin r) := K gc.1 (some x) gc.2 - K gc.1 none gc.2
    refine ⟨k,?_⟩
    rintro ⟨h,i⟩
    have hd : rows (h,i) ⬝ᵥ k = Q h i ⬝ᵥ (K (group h) (some x) - K (group h) none) := by
      simp [rows,k,dotProduct,Fintype.sum_prod_type,ite_mul,Finset.sum_ite_irrel]
    rw [hd]
    exact accurate_pair_sign _ _ _ _ hδ (blank h) (single h x) (two h i x)
  simpa using sign_reads_require_dimension rows allSigns

end RigorousNN.Autoregressive.Attention
