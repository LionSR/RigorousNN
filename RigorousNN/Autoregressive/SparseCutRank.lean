/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
module

public import Mathlib.LinearAlgebra.Matrix.Rank

/-! # Rank certificates from sparse rows and nonzero columns -/

@[expose] public section

namespace RigorousNN.Autoregressive

/-- The columns touched by at least one row. -/
noncomputable def nonzeroColumns {R C K : Type*} [Fintype C] [Zero K]
    (A : Matrix R C K) : Finset C := by
  classical
  exact Finset.univ.filter fun j => ∃ i, A i j ≠ 0

/-- Columns touched by a particular row. -/
noncomputable def rowSupport {R C K : Type*} [Fintype C] [Zero K]
    (A : Matrix R C K) (i : R) : Finset C := by
  classical
  exact Finset.univ.filter fun j => A i j ≠ 0

@[simp] theorem mem_nonzeroColumns {R C K : Type*} [Fintype C] [Zero K]
    (A : Matrix R C K) (j : C) : j ∈ nonzeroColumns A ↔ ∃ i, A i j ≠ 0 := by
  classical
  simp [nonzeroColumns]

@[simp] theorem mem_rowSupport {R C K : Type*} [Fintype C] [Zero K]
    (A : Matrix R C K) (i : R) (j : C) : j ∈ rowSupport A i ↔ A i j ≠ 0 := by
  classical
  simp [rowSupport]

/-- A row basis covers every active column. If each row has at most d nonzero
entries, rank r can cover at most rd columns, over any field. -/
theorem nonzeroColumns_card_le_rank_mul {R C K : Type*} [Finite R] [Fintype C] [Field K]
    (A : Matrix R C K) {d : ℕ} (hs : ∀ i, (rowSupport A i).card ≤ d) :
    (nonzeroColumns A).card ≤ A.rank * d := by
  classical
  let _ := Fintype.ofFinite R
  obtain ⟨b, hb, hspan, _⟩ := Submodule.exists_fun_fin_finrank_span_eq K (Set.range A.row)
  choose ix hix using hb
  let S := Finset.univ.biUnion fun t => rowSupport A (ix t)
  have hsub : nonzeroColumns A ⊆ S := by
    intro j hj
    obtain ⟨i, hij⟩ := (mem_nonzeroColumns A j).mp hj
    by_contra hn
    let ev := LinearMap.proj (R := K) (φ := fun _ : C => K) j
    have hker : Submodule.span K (Set.range b) ≤ ev.ker := by
      apply Submodule.span_le.mpr
      rintro _ ⟨t, rfl⟩
      change b t j = 0
      rw [← hix t]
      by_contra ht
      exact hn (Finset.mem_biUnion.mpr ⟨t, Finset.mem_univ _, (mem_rowSupport A (ix t) j).mpr ht⟩)
    rw [hspan] at hker
    exact hij (hker (Submodule.subset_span (Set.mem_range_self i)))
  calc
    (nonzeroColumns A).card ≤ S.card := Finset.card_le_card hsub
    _ ≤ ∑ t, (rowSupport A (ix t)).card := Finset.card_biUnion_le
    _ ≤ ∑ _ : Fin (Module.finrank K (Submodule.span K (Set.range A.row))), d :=
      Finset.sum_le_sum fun t _ => hs (ix t)
    _ = A.rank * d := by simp [A.rank_eq_finrank_span_row]

/-- If both row and column supports are bounded, rank also controls the
total number of nonzero entries. -/
theorem nonzeroCount_le_rank_mul {R C K : Type*} [Fintype R] [Fintype C] [Field K]
    (A : Matrix R C K) {d e : ℕ} (hs : ∀ i, (rowSupport A i).card ≤ d)
    (ht : ∀ j, (rowSupport A.transpose j).card ≤ e) :
    (∑ j, (rowSupport A.transpose j).card) ≤ A.rank * d * e := by
  classical
  calc
    _ = ∑ j ∈ nonzeroColumns A, (rowSupport A.transpose j).card := by
      symm
      apply Finset.sum_subset (Finset.subset_univ _)
      intro j _ hj
      have h0 : rowSupport A.transpose j = ∅ := by
        apply Finset.eq_empty_iff_forall_notMem.mpr
        intro i hi
        exact hj ((mem_nonzeroColumns A j).mpr ⟨i, (mem_rowSupport A.transpose j i).mp hi⟩)
      simp [h0]
    _ ≤ ∑ _j ∈ nonzeroColumns A, e := Finset.sum_le_sum fun j _ => ht j
    _ = (nonzeroColumns A).card * e := by simp
    _ ≤ _ := Nat.mul_le_mul_right _ (nonzeroColumns_card_le_rank_mul A hs)

end RigorousNN.Autoregressive
