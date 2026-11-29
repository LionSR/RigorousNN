/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
module

public import Mathlib.Data.Fintype.Card
public import Mathlib.Data.Finset.Card
public import Mathlib.Order.Monotone.Basic

/-!
# A confidence interval for copy bandwidth from nested requests

Whole-copy success under cumulative read caps is monotone in the requested
prefix width. If the true maximum admissible width is `b`, an erroneous lower
endpoint requires a false positive at `b+1`. An erroneous upper endpoint
requires a false negative at `b`. Finite counting makes the two tail events
explicit, regardless of dependence between the different widths.
-/

@[expose] public section

namespace RigorousNN.Autoregressive.BandwidthFrontier

/-- Complete success for an ordered prefix under two nondecreasing resource costs. -/
def succeeds (correct : ℕ → Prop) (rows scores : ℕ → ℕ) (rowCap scoreCap k : ℕ) : Prop :=
  (∀ i < k, correct i) ∧ rows k ≤ rowCap ∧ scores k ≤ scoreCap

theorem success_nested {correct : ℕ → Prop} {rows scores : ℕ → ℕ}
    (hr : Monotone rows) (hs : Monotone scores) {rowCap scoreCap k l : ℕ}
    (hkl : k ≤ l) (h : succeeds correct rows scores rowCap scoreCap l) :
    succeeds correct rows scores rowCap scoreCap k :=
  ⟨fun i hi => h.1 i (hi.trans_le hkl), (hr hkl).trans h.2.1, (hs hkl).trans h.2.2⟩

/-- For a true frontier `b`, count all sample outcomes giving a spurious width
above it or excluding a width below it. Only the two tests adjacent to the
frontier can cause noncoverage. This result supplies the monotonicity step of
threshold inversion; local tail probabilities come from the sampling model. -/
theorem failure_count_le_two_tails {Ω A : Type*} [Fintype Ω] [LinearOrder A]
    (lower upper : Ω → ℕ → A) (hl : ∀ ω, Antitone (lower ω))
    (hu : ∀ ω, Antitone (upper ω)) (target : A) (b : ℕ) :
    open scoped Classical in
      (Finset.univ.filter (fun ω => (∃ k, b < k ∧ target ≤ lower ω k) ∨
        (∃ k, k ≤ b ∧ upper ω k < target))).card ≤
      (Finset.univ.filter (fun ω => target ≤ lower ω (b + 1))).card +
      (Finset.univ.filter (fun ω => upper ω b < target)).card := by
  classical
  let a := Finset.univ.filter (fun ω => target ≤ lower ω (b + 1))
  let c := Finset.univ.filter (fun ω => upper ω b < target)
  apply le_trans (Finset.card_le_card (t := a ∪ c) ?_) (Finset.card_union_le a c)
  intro ω h
  apply Finset.mem_union.mpr
  rcases (Finset.mem_filter.mp h).2 with ⟨k, hk, pass⟩ | ⟨k, hk, fail⟩
  · exact Or.inl (Finset.mem_filter.mpr ⟨Finset.mem_univ _, pass.trans (hl ω hk)⟩)
  · exact Or.inr (Finset.mem_filter.mpr ⟨Finset.mem_univ _, (hu ω hk).trans_lt fail⟩)

end RigorousNN.Autoregressive.BandwidthFrontier
