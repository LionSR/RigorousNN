/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
module

public import Mathlib.Data.Fintype.BigOperators
public import Mathlib.Data.Fintype.Powerset
import Mathlib.Algebra.BigOperators.Group.Finset.Piecewise
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring

/-!
# A constant-degree bipartite graph meeting every large rectangle

Choose ten left endpoints independently at each right vertex. A union bound
over pairs of subsets gives a graph of right degree at most ten in which every
half of the right side meets every quarter of the left side.
-/

@[expose] public section

namespace RigorousNN.Autoregressive

open Finset
open scoped BigOperators

private lemma rectangle_count_lt {k : ℕ} (hk : 0 < k) :
    2 ^ (8 * k) * ((3 * k) ^ (20 * k) * (4 * k) ^ (20 * k)) < ((4 * k) ^ 10) ^ (4 * k) := by
  have h := Nat.pow_lt_pow_left (by decide : 2 ^ 8 * 3 ^ 20 < 4 ^ 20) hk.ne'
  have h' := Nat.mul_lt_mul_of_pos_right h
    (show 0 < k ^ (20 * k) * (4 * k) ^ (20 * k) by positivity)
  calc
    _ = (2 ^ 8 * 3 ^ 20) ^ k * (k ^ (20 * k) * (4 * k) ^ (20 * k)) := by
      simp only [mul_pow, pow_mul]
      ring
    _ < (4 ^ 20) ^ k * (k ^ (20 * k) * (4 * k) ^ (20 * k)) := h'
    _ = _ := by
      rw [← pow_mul, ← pow_mul, show 10 * (4 * k) = 20 * k + 20 * k by ring, pow_add,
        mul_pow (4 : ℕ) k]
      ring

/-- If the number of endpoint assignments avoiding a fixed rectangle, times an
upper bound on the number of rectangles, is below the total number of choices,
one degree-`d` assignment meets every rectangle of the given cardinalities. -/
theorem exists_rectangle_hitter_of_count {n d a b : ℕ}
    (hcountBound : 2 ^ (n + n) * ((n - b) ^ (d * a) * n ^ (d * (n - a))) < (n ^ d) ^ n) :
    ∃ f : Fin n → Fin d → Fin n,
      ∀ R L : Finset (Fin n), R.card = a → L.card = b →
        ∃ r ∈ R, ∃ j, f r j ∈ L := by
  classical
  let V := Fin n
  let rectangles := (univ : Finset (Finset V × Finset V)).filter
    fun p => p.1.card = a ∧ p.2.card = b
  let avoiding (p : Finset V × Finset V) := Fintype.piFinset fun r : V =>
    Fintype.piFinset fun _ : Fin d => if r ∈ p.1 then p.2ᶜ else univ
  have hbad (p : Finset V × Finset V) (hp : p ∈ rectangles) :
      (avoiding p).card = (n - b) ^ (d * a) * n ^ (d * (n - a)) := by
    obtain ⟨hR, hL⟩ := (mem_filter.mp hp).2
    have hLc : p.2ᶜ.card = n - b := by
      rw [card_compl, hL, show Fintype.card V = n from Fintype.card_fin _]
    have hRc : p.1ᶜ.card = n - a := by
      rw [card_compl, hR, show Fintype.card V = n from Fintype.card_fin _]
    have hchoices (r : V) :
        (Fintype.piFinset fun _ : Fin d => if r ∈ p.1 then p.2ᶜ else univ).card =
          p.1.piecewise (fun _ => (n - b) ^ d) (fun _ => n ^ d) r := by
      by_cases hr : r ∈ p.1 <;> simp [hr, hLc, V, piecewise]
    rw [show (avoiding p).card = _ from Fintype.card_piFinset _]
    simp_rw [hchoices]
    rw [prod_piecewise]
    simp [← compl_eq_univ_sdiff, hR, hRc, ← pow_mul, Nat.mul_comm]
  have hrect : rectangles.card ≤ 2 ^ (n + n) := by
    calc
      _ ≤ Fintype.card (Finset V × Finset V) := card_le_univ _
      _ = _ := by
        simp [V, Fintype.card_finset, ← pow_add]
  have hcount : (rectangles.biUnion avoiding).card <
      (univ : Finset (V → Fin d → V)).card := by
    calc
      _ ≤ _ := card_biUnion_le
      _ = rectangles.card * ((n - b) ^ (d * a) * n ^ (d * (n - a))) := sum_const_nat hbad
      _ ≤ 2 ^ (n + n) * ((n - b) ^ (d * a) * n ^ (d * (n - a))) := Nat.mul_le_mul_right _ hrect
      _ < _ := by simpa [V] using hcountBound
  obtain ⟨f, _, hf⟩ := exists_mem_notMem_of_card_lt_card hcount
  refine ⟨f, fun R L hR hL => ?_⟩
  by_contra! hmiss
  apply hf
  refine mem_biUnion.mpr ⟨(R,L), mem_filter.mpr ⟨mem_univ _, hR, hL⟩, ?_⟩
  refine Fintype.mem_piFinset.mpr fun r => Fintype.mem_piFinset.mpr fun j => ?_
  by_cases hr : r ∈ R <;> simp [hr, hmiss]

/-- Ten left endpoint choices per right vertex suffice to hit every rectangle
with half the right vertices and one quarter of the left vertices. Endpoints
may repeat, so the associated simple graph has right degree at most ten. -/
theorem exists_sparse_rectangle_hitter {k : ℕ} (hk : 0 < k) :
    ∃ f : Fin (4 * k) → Fin 10 → Fin (4 * k),
      ∀ R L : Finset (Fin (4 * k)), R.card = 2 * k → L.card = k →
        ∃ r ∈ R, ∃ j, f r j ∈ L := by
  apply exists_rectangle_hitter_of_count
  rw [show 4 * k + 4 * k = 8 * k by omega, show 4 * k - k = 3 * k by omega,
    show 10 * (2 * k) = 20 * k by omega, show 4 * k - 2 * k = 2 * k by omega,
    show 10 * (2 * k) = 20 * k by omega]
  exact rectangle_count_lt hk

end RigorousNN.Autoregressive
