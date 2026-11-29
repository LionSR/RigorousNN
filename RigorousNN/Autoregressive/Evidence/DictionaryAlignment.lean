/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
module

public import Mathlib.Algebra.Order.BigOperators.Ring.Finset
public import Mathlib.Basic.Real.Basic
public import Mathlib.Tactic.Linarith

/-!
# Sign recovery for a public dictionary address

Absorb the known signed permutation of the address coordinates into each
column of the learned alignment matrix. A positive diagonal that dominates
the sum of the absolute off-diagonal entries fixes the sign of the readout
on every bipolar address. A bounded numerical perturbation can be charged
against the same margin.
-/

@[expose] public section

namespace RigorousNN.Autoregressive.DictionaryAlignment

open Finset

/-- Aligned output sign for all binary addresses, including corrupted ones.
The diagonal's surplus can pay for a bounded additive rounding error. -/
theorem sign_recovery {ι : Type*} [Fintype ι] [DecidableEq ι]
    (w x : ι → ℝ) (i : ι) (e : ℝ) (hx : ∀ j, x j = 1 ∨ x j = -1)
    (hmargin : (∑ j ∈ univ.erase i, |w j|) + |e| < w i) :
    (0 < (∑ j, w j * x j) + e ↔ x i = 1) := by
  have off : |∑ j ∈ univ.erase i, w j * x j| ≤ ∑ j ∈ univ.erase i, |w j| := by
    calc
      _ ≤ ∑ j ∈ univ.erase i, |w j * x j| := Finset.abs_sum_le_sum_abs _ _
      _ = _ := by
        apply Finset.sum_congr rfl
        intro j _
        rcases hx j with h | h <;> simp [h]
  have split := Finset.sum_erase_add (s := (univ : Finset ι))
    (fun j => w j * x j) (mem_univ i)
  have bounds := abs_le.mp off
  have ee := abs_le.mp (le_refl |e|)
  rcases hx i with h | h
  · rw [h, mul_one] at split
    exact ⟨fun _ => h, fun _ => by linarith [bounds.1, ee.1]⟩
  · rw [h, mul_neg_one] at split
    constructor
    · intro pos
      linarith [bounds.2, ee.2]
    · intro pos
      linarith

end RigorousNN.Autoregressive.DictionaryAlignment
