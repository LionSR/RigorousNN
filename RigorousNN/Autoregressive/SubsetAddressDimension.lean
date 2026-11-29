/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
import RigorousNN.Autoregressive.RadonAddressBound
import RigorousNN.Autoregressive.SparseSubsetHead

/-! # Exact dimension for arbitrary small sets of positional addresses -/

namespace RigorousNN.Autoregressive.Attention

open scoped Matrix

/-- Moment-curve keys separate all `s`-element target sets simultaneously.
For each set the selected positions even tie at the same largest score. -/
theorem moment_curve_separates (n s : ℕ) :
    SeparatesSmallSets (fun (i : Fin n) (k : Fin (2 * s)) => (i.val : ℝ) ^ (k.val + 1)) s := by
  intro S hS
  let P := subsetPolynomial S
  let q : Fin (2 * s) → ℝ := fun k => -(P.coeff (k.val + 1))
  have score (i : Fin n) :
      (q ⬝ᵥ fun k => (i.val : ℝ) ^ (k.val + 1)) =
        P.eval 0 + sparseSubsetScore S 1 i := by
    change (∑ k : Fin (2 * s), -(P.coeff (k.val + 1)) * (i.val : ℝ) ^ (k.val + 1)) = _
    simp only [neg_mul, Finset.sum_neg_distrib, P, subsetPolynomial_features_centered S hS,
      subsetPolynomial_eval, sparseSubsetScore]
    ring
  refine ⟨q, P.eval 0, ?_, ?_⟩
  · intro i hi
    rw [score, sparseSubsetScore_hit S 1 hi, add_zero]
  · intro i hi
    rw [score]
    linarith [sparseSubsetScore_miss S 1 (by norm_num) hi]

/-- The sharp minimum key dimension for this full family of direct address
selections is `2s` when there are at least `2s+1` possible addresses. -/
theorem sparse_subset_dimension (n s : ℕ) (hn : 2 * s + 1 ≤ n) :
    (∃ keys : Fin n → Fin (2 * s) → ℝ, SeparatesSmallSets keys s) ∧
    ∀ {d : ℕ} (keys : Fin n → Fin d → ℝ), SeparatesSmallSets keys s → 2 * s ≤ d :=
  ⟨⟨_, moment_curve_separates n s⟩, fun _ h => small_sets_require_dimension hn h⟩

/-- Keys at the vertices of a simplex allow every subset of the table
to be selected, irrespective of the target cardinality. -/
theorem simplex_separates (n s : ℕ) :
    ∃ keys : Fin n → Fin (n - 1) → ℝ, SeparatesSmallSets keys s := by
  classical
  cases n with
  | zero =>
    refine ⟨fun i => Fin.elim0 i, fun _ _ => ⟨0, 0, ?_, ?_⟩⟩
    all_goals exact fun i => Fin.elim0 i
  | succ n =>
    let keys (i : Fin (n + 1)) (k : Fin n) : ℝ := if k.succ = i then 1 else 0
    refine ⟨keys, ?_⟩
    intro S _
    let b (i : Fin (n + 1)) : ℝ := if i ∈ S then 1 else 0
    let q (k : Fin n) := b k.succ - b 0
    have score (i : Fin (n + 1)) : q ⬝ᵥ keys i = b i - b 0 := by
      refine Fin.cases ?_ (fun j => ?_) i
      · simp [dotProduct, keys]
      · simp [dotProduct, keys, q, mul_ite]
    refine ⟨q, 1 - b 0, ?_, ?_⟩
    · intro i hi
      simp [score, b, hi]
    · intro i hi
      simp [score, b, hi]

/-- For every table length and target budget the minimum dot-product
dimension for all small address selections is exactly `min (n−1) (2s)`. -/
theorem sparse_subset_dimension_all_lengths (n s : ℕ) :
    (∃ keys : Fin n → Fin (min (n - 1) (2 * s)) → ℝ, SeparatesSmallSets keys s) ∧
    ∀ {d : ℕ} (keys : Fin n → Fin d → ℝ), SeparatesSmallSets keys s → min (n - 1) (2 * s) ≤ d := by
  constructor
  · by_cases h : n - 1 ≤ 2 * s
    · rw [min_eq_left h]
      exact simplex_separates n s
    · rw [min_eq_right (le_of_not_ge h)]
      exact ⟨_, moment_curve_separates n s⟩
  · exact fun _ h => small_sets_min_dimension h

end RigorousNN.Autoregressive.Attention
