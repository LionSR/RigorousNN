/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
module

public import Mathlib.Algebra.Order.BigOperators.Group.Finset
public import Mathlib.Data.Fintype.Card

/-!
# Measuring the response to a single evidence edit

Each trial consists of two prompts with opposite binary answers. When an edit is
invisible, a deterministic reader receives the same observation twice. The exact
score decomposition applies to a fixed finite evaluation set with no assumptions
about independence across prompts, label frequencies, or how the reader was trained.
-/

@[expose] public section

namespace RigorousNN.Autoregressive.CounterfactualPairs

open scoped BigOperators

/-- Both predictions are scored; the second target is the opposite of the first. -/
def correctCount (truth before after : Bool) : ℕ :=
  (if before = truth then 1 else 0) + (if after = !truth then 1 else 0)

/-- A correct change contributes one and a change in the wrong direction contributes minus one. -/
def orientation (truth before after : Bool) : ℤ :=
  if before = after then 0 else if before = truth then 1 else -1

theorem signed_score (truth before after : Bool) :
    (correctCount truth before after : ℤ) = 1 + orientation truth before after := by
  cases truth <;> cases before <;> cases after <;> decide

/-- Accuracy in excess of one correct answer per pair comes entirely from the
signed responses to visible edits. The observations may be arbitrary learned states. -/
theorem total_signed_score {J O : Type*} [Fintype J] (truth visible : J → Bool)
    (before after : J → O) (read : O → Bool)
    (hidden : ∀ j, visible j = false → before j = after j) :
    (∑ j, (correctCount (truth j) (read (before j)) (read (after j)) : ℤ)) =
      Fintype.card J + ∑ j ∈ Finset.univ.filter (fun j => visible j = true),
        orientation (truth j) (read (before j)) (read (after j)) := by
  classical
  calc
    _ = ∑ j, (1 + if visible j = true then
          orientation (truth j) (read (before j)) (read (after j)) else 0) := by
        apply Finset.sum_congr rfl
        intro j _
        rw [signed_score]
        cases hv : visible j with
        | false => simp [hidden j hv, orientation]
        | true => simp
    _ = _ := by simp [Finset.sum_add_distrib, Finset.sum_filter]

/-- The two observations can both receive correct answers only when the binary reader
changes its answer. Counting changes bounds accuracy even for visible edits that the
reader ignores. -/
theorem total_le_response {J : Type*} [Fintype J] (truth before after : J → Bool) :
    (∑ j, correctCount (truth j) (before j) (after j)) ≤
      Fintype.card J + (Finset.univ.filter (fun j => before j ≠ after j)).card := by
  classical
  calc
    _ ≤ ∑ j, ((1 : ℕ) + if before j ≠ after j then 1 else 0) := by
      apply Finset.sum_le_sum
      intro j _
      cases truth j <;> cases before j <;> cases after j <;> decide
    _ = _ := by
      rw [Finset.sum_add_distrib, ← Finset.sum_filter]
      simp

end RigorousNN.Autoregressive.CounterfactualPairs
