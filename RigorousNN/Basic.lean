/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
import Mathlib.Analysis.Complex.Exponential
import Mathlib.Analysis.SpecialFunctions.Complex.Log
import Mathlib.Data.Nat.Choose.Sum
import QICLean.Circuit.Core.Qudit
import TNLean.MPS.Tensor.Defs
import TNLean.PEPS.Tensor.Network.Defs

/-!
# RigorousNN shared foundations

Verifies that Mathlib, QICLean, and TNLean resolve together cleanly, and
provides small complex-algebraic solvers (`exists_sq_eq`, `exists_add_inv_eq`)
reused across the RBM, Jastrow, and DBM gadget constructions.
-/

namespace RigorousNN

/-- Every complex number has a complex square root. -/
lemma exists_sq_eq (z : ℂ) : ∃ w : ℂ, w ^ 2 = z := by
  by_cases hz : z = 0
  · exact ⟨0, by simp [hz]⟩
  · refine ⟨Complex.exp (Complex.log z / 2), ?_⟩
    rw [← Complex.exp_nat_mul]
    have h2 : ((2 : ℕ) : ℂ) * (Complex.log z / 2) = Complex.log z := by push_cast; ring
    rw [h2, Complex.exp_log hz]

/-- Every nonzero complex number has a nonzero complex square root. -/
lemma exists_sq_eq_of_ne_zero {z : ℂ} (hz : z ≠ 0) : ∃ w : ℂ, w ≠ 0 ∧ w ^ 2 = z := by
  rcases exists_sq_eq z with ⟨w, hw⟩
  refine ⟨w, ?_, hw⟩
  intro h0
  rw [h0, zero_pow (by norm_num)] at hw
  exact hz hw.symm

/-- For every `s : ℂ`, the reciprocal quadratic `x + x⁻¹ = s` admits a nonzero
complex root `x : ℂ` (used for Jastrow RBM factors and DBM edge-splitting gadgets). -/
lemma exists_add_inv_eq (s : ℂ) : ∃ x : ℂ, x ≠ 0 ∧ x + x⁻¹ = s := by
  rcases exists_sq_eq (s ^ 2 - 4) with ⟨d, hd⟩
  let x : ℂ := (s + d) / 2
  let y : ℂ := (s - d) / 2
  have hxy : x * y = 1 := by
    dsimp [x, y]
    calc
      (s + d) / 2 * ((s - d) / 2) = (s ^ 2 - d ^ 2) / 4 := by ring
      _ = (s ^ 2 - (s ^ 2 - 4)) / 4 := by rw [hd]
      _ = 1 := by ring
  have hx : x ≠ 0 := by
    intro h0
    rw [h0, zero_mul] at hxy
    exact zero_ne_one hxy
  have hinv : x⁻¹ = y := inv_eq_of_mul_eq_one_right hxy
  refine ⟨x, hx, ?_⟩
  rw [hinv]
  dsimp [x, y]
  ring

/-- A product over the pairs `i < j` as an iterated product. -/
lemma prod_orderedPairs {M : Type*} [CommMonoid M] {n : ℕ} (f : Fin n → Fin n → M) :
    ∏ p ∈ (Finset.univ ×ˢ Finset.univ).filter (fun p : Fin n × Fin n => p.1 < p.2), f p.1 p.2 =
      ∏ i, ∏ j with i < j, f i j := by
  simp only [Finset.prod_filter, Finset.prod_product]

/-- The number of strictly ordered pairs `(i, j) : Fin n × Fin n` with `i < j`
equals `n.choose 2` (reused in stabilizer normal-form and Jastrow RBM bounds). -/
lemma orderedPairs_card (n : ℕ) :
    ((Finset.univ ×ˢ Finset.univ).filter fun p : Fin n × Fin n => p.1 < p.2).card =
      n.choose 2 := by
  classical
  have hbij :
      ((Finset.univ ×ˢ Finset.univ).filter fun p : Fin n × Fin n => p.1 < p.2).card =
      (Finset.powersetCard 2 (Finset.univ : Finset (Fin n))).card := by
    refine Finset.card_bij (fun p _ => ({p.1, p.2} : Finset (Fin n))) ?_ ?_ ?_
    · intro p hp
      have hlt : p.1 < p.2 := (Finset.mem_filter.mp hp).2
      rw [Finset.mem_powersetCard]
      exact ⟨Finset.subset_univ _, Finset.card_pair (ne_of_lt hlt)⟩
    · intro p₁ hp₁ p₂ hp₂ heq
      have h1 : p₁.1 < p₁.2 := (Finset.mem_filter.mp hp₁).2
      have h2 : p₂.1 < p₂.2 := (Finset.mem_filter.mp hp₂).2
      have hm1 : p₁.1 ∈ ({p₂.1, p₂.2} : Finset (Fin n)) := by
        rw [← heq]; exact Finset.mem_insert_self _ _
      have hm2 : p₂.1 ∈ ({p₁.1, p₁.2} : Finset (Fin n)) := by
        rw [heq]; exact Finset.mem_insert_self _ _
      have hm3 : p₁.2 ∈ ({p₂.1, p₂.2} : Finset (Fin n)) := by
        rw [← heq]; exact Finset.mem_insert_of_mem (Finset.mem_singleton_self _)
      have hm4 : p₂.2 ∈ ({p₁.1, p₁.2} : Finset (Fin n)) := by
        rw [heq]; exact Finset.mem_insert_of_mem (Finset.mem_singleton_self _)
      simp only [Finset.mem_insert, Finset.mem_singleton] at hm1 hm2 hm3 hm4
      ext <;> omega
    · intro s hs
      rw [Finset.mem_powersetCard] at hs
      rcases Finset.card_eq_two.mp hs.2 with ⟨a, b, hab, rfl⟩
      rcases lt_or_gt_of_ne hab with hlt | hgt
      · exact ⟨(a, b),
          Finset.mem_filter.mpr
            ⟨Finset.mem_product.mpr ⟨Finset.mem_univ _, Finset.mem_univ _⟩, hlt⟩, rfl⟩
      · exact ⟨(b, a),
          Finset.mem_filter.mpr
            ⟨Finset.mem_product.mpr ⟨Finset.mem_univ _, Finset.mem_univ _⟩, hgt⟩,
          Finset.pair_comm b a⟩
  rw [hbij, Finset.card_powersetCard, Finset.card_univ, Fintype.card_fin]

end RigorousNN
