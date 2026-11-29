/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
module

public import Mathlib.Data.Fintype.CardEmbedding
public import Mathlib.Algebra.BigOperators.Ring.Finset
public import Mathlib.GroupTheory.Perm.Basic
public import Mathlib.Tactic.Positivity
public import Mathlib.Tactic.Ring

/-!
# Collision counting in a uniformly sampled ordered dictionary of distinct keys

Conditioning one row of a uniform injection leaves each other row uniform on
the remaining keys. A union bound over the requests and competing rows gives
the workload failure bound even when the failure events overlap.
-/

@[expose] public section

namespace RigorousNN.Autoregressive.DictionaryCounting

open scoped BigOperators

variable {I U : Type*} [Fintype I] [Fintype U] [DecidableEq U]

/-- Ordered injective databases whose specified row has value `t`. -/
noncomputable def rowFiber (i : I) (t : U) :=
  Finset.univ.filter (fun e : I ↪ U => e i = t)

private noncomputable def pairSlice (i j : I) (t u : U) :=
  (rowFiber i t).filter (fun e : I ↪ U => e j = u)

private theorem slice_equal (i j : I) (t a b : U) (ha : a ≠ t) (hb : b ≠ t) :
    (pairSlice i j t a).card = (pairSlice i j t b).card := by
  classical
  let sw := Equiv.swap a b
  let f (e : I ↪ U) := e.trans sw.toEmbedding
  have fix : sw t = t := Equiv.swap_apply_of_ne_of_ne ha.symm hb.symm
  have invol (e : I ↪ U) : f (f e) = e := by
    ext l
    exact Equiv.swap_apply_self _ _ _
  apply Finset.card_bij' (fun e _ => f e) (fun e _ => f e)
  · intro e he
    have ht := (Finset.mem_filter.mp (Finset.mem_filter.mp he).1).2
    have hval := (Finset.mem_filter.mp he).2
    apply Finset.mem_filter.mpr
    refine ⟨Finset.mem_filter.mpr ⟨Finset.mem_univ _, ?_⟩, ?_⟩
    · change sw (e i) = t
      rw [ht, fix]
    · change sw (e j) = b
      rw [hval, Equiv.swap_apply_left]
  · intro e he
    have ht := (Finset.mem_filter.mp (Finset.mem_filter.mp he).1).2
    have hval := (Finset.mem_filter.mp he).2
    apply Finset.mem_filter.mpr
    refine ⟨Finset.mem_filter.mpr ⟨Finset.mem_univ _, ?_⟩, ?_⟩
    · change sw (e i) = t
      rw [ht, fix]
    · change sw (e j) = a
      rw [hval, Equiv.swap_apply_right]
  · exact fun e _ => invol e
  · exact fun e _ => invol e

/-- Conditional on one specified row taking value `t`, each other row is
uniform on keys different from `t`. This cross-multiplied equality includes
empty dictionaries and empty candidate sets. -/
theorem conditional_count (i j : I) (hne : j ≠ i) (t : U) (B : Finset U) (ht : t ∉ B) :
    ((rowFiber i t).filter (fun e : I ↪ U => e j ∈ B)).card * (Fintype.card U - 1) =
      (rowFiber i t).card * B.card := by
  classical
  by_cases existsOther : ∃ u : U, u ≠ t
  · obtain ⟨u, hu⟩ := existsOther
    let c := (pairSlice i j t u).card
    have count (A : Finset U) (no : t ∉ A) :
        ((rowFiber i t).filter (fun e : I ↪ U => e j ∈ A)).card = A.card * c := by
      rw [← Finset.sum_card_fiberwise_eq_card_filter]
      calc
        _ = ∑ _v ∈ A, c := by
          apply Finset.sum_congr rfl
          intro v hv
          exact slice_equal i j t v u (fun eq => no (eq ▸ hv)) hu
        _ = _ := by simp
    let others := Finset.univ.erase t
    have all : (rowFiber i t).filter (fun e : I ↪ U => e j ∈ others) = rowFiber i t := by
      apply Finset.filter_true_of_mem
      intro e he
      have hv := (Finset.mem_filter.mp he).2
      simp only [others, Finset.mem_erase, Finset.mem_univ, and_true]
      exact fun eq => hne (e.injective (eq.trans hv.symm))
    have hfull := count others (Finset.notMem_erase _ _)
    rw [all] at hfull
    have hcard : others.card = Fintype.card U - 1 := by simp [others]
    rw [hcard] at hfull
    rw [count B ht, hfull]
    ring
  · have emp : B = ∅ := Finset.eq_empty_iff_forall_notMem.mpr fun v hv =>
      existsOther ⟨v, fun e => ht (e ▸ hv)⟩
    simp [emp]

/-- A bad candidate set may vary with the true key. If it has size at most
`d` and excludes that true key, one other row hits it with probability at
most `d/(|U|-1)` under the uniform ordered-injection model. -/
theorem one_competitor (i j : I) (hne : j ≠ i) (B : U → Finset U) (d : ℕ)
    (clear : ∀ t, t ∉ B t) (small : ∀ t, (B t).card ≤ d) :
    (Finset.univ.filter (fun e : I ↪ U => e j ∈ B (e i))).card * (Fintype.card U - 1) ≤
      Fintype.card (I ↪ U) * d := by
  classical
  let event := Finset.univ.filter (fun e : I ↪ U => e j ∈ B (e i))
  have slice (t : U) : event.filter (fun e => e i = t) =
      (rowFiber i t).filter (fun e => e j ∈ B t) := by
    ext e
    by_cases eq : e i = t <;> simp [event, rowFiber, eq]
  have total : ∑ t : U, (rowFiber i t).card = Fintype.card (I ↪ U) :=
    (Finset.card_eq_sum_card_fiberwise (fun _ _ => Finset.mem_univ _)).symm
  have split : event.card = ∑ t : U, (event.filter (fun e => e i = t)).card :=
    Finset.card_eq_sum_card_fiberwise (fun _ _ => Finset.mem_univ _)
  change event.card * _ ≤ _
  rw [split, Finset.sum_mul, ← total, Finset.sum_mul]
  apply Finset.sum_le_sum
  intro t _
  rw [slice, conditional_count i j hne t (B t) (clear t)]
  exact Nat.mul_le_mul_left _ (small t)

/-- A whole workload can fail only if some nontarget row lies in the
candidate set of a requested key. The requests may repeat, and their
failure events need not be independent. -/
theorem workload_collision_count {T : Type*} [Fintype T] [DecidableEq I]
    (target : T → I) (B : T → U → Finset U) (d : ℕ)
    (clear : ∀ t u, u ∉ B t u) (small : ∀ t u, (B t u).card ≤ d) :
    (Finset.univ.filter (fun e : I ↪ U => ∃ t j, j ≠ target t ∧
      e j ∈ B t (e (target t)))).card * (Fintype.card U - 1) ≤
      Fintype.card (I ↪ U) * Fintype.card T * (Fintype.card I - 1) * d := by
  classical
  let rows (t : T) := Finset.univ.erase (target t)
  let hit (t : T) (j : I) := Finset.univ.filter (fun e : I ↪ U => e j ∈ B t (e (target t)))
  have sub : (Finset.univ.filter (fun e : I ↪ U => ∃ t j, j ≠ target t ∧
      e j ∈ B t (e (target t)))) ⊆ Finset.univ.biUnion (fun t => (rows t).biUnion (hit t)) := by
    intro e he
    obtain ⟨t, j, ne, bad⟩ := (Finset.mem_filter.mp he).2
    exact Finset.mem_biUnion.mpr ⟨t, Finset.mem_univ _, Finset.mem_biUnion.mpr
      ⟨j, by simp [rows, ne], Finset.mem_filter.mpr ⟨Finset.mem_univ _, bad⟩⟩⟩
  have unionBound := (Finset.card_le_card sub).trans Finset.card_biUnion_le
  have bound : _ ≤ ∑ t : T, ∑ j ∈ rows t, (hit t j).card :=
    unionBound.trans (Finset.sum_le_sum (fun _ _ => Finset.card_biUnion_le))
  apply (Nat.mul_le_mul_right (Fintype.card U - 1) bound).trans
  rw [Finset.sum_mul]
  calc
    _ ≤ ∑ t : T, ∑ _j ∈ rows t, Fintype.card (I ↪ U) * d := by
      apply Finset.sum_le_sum
      intro t _
      rw [Finset.sum_mul]
      apply Finset.sum_le_sum
      intro j hj
      exact one_competitor _ _ (Finset.mem_erase.mp hj).1 (B t) d (clear t) (small t)
    _ = _ := by simp [rows]; ring

end RigorousNN.Autoregressive.DictionaryCounting
