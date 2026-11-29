/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
import RigorousNN.Autoregressive.TreeRankWidth

/-! # Universal tensor-tree bond bound on qubits -/

namespace RigorousNN.Autoregressive

open RBM

private theorem exists_layout_small_side {n k : ℕ} (hn : 0 < n) (hnk : n ≤ 3 * k) :
    ∃ t : TreeTensor n 1 Finset.univ,
      ∀ U : Finset (Fin n), t.HasCluster U → U.card ≤ k ∨ Uᶜ.card ≤ k := by
  have huv : (Finset.univ : Finset (Fin n)).Nonempty := Finset.card_pos.mp (by simpa using hn)
  by_cases hsmall : n ≤ 2 * k + 1
  · obtain ⟨t⟩ := TreeTensor.exists_template _ huv
    refine ⟨t, fun U _ => ?_⟩
    simp only [Finset.card_compl, Fintype.card_fin]
    omega
  have hk : 0 < k := by omega
  obtain ⟨A, _, hA⟩ := Finset.exists_subset_card_eq
    (s := (Finset.univ : Finset (Fin n))) (n := k) (by simp; omega)
  have hac : Aᶜ.card = n - k := by simp [Finset.card_compl, hA]
  obtain ⟨B, hBac, hB⟩ := Finset.exists_subset_card_eq (s := Aᶜ) (n := k) (by omega)
  let C := Aᶜ \ B
  have hBC : B ∪ C = Aᶜ := Finset.union_sdiff_of_subset hBac
  have hC : C.card = n - k - k := by
    dsimp only [C]
    rw [Finset.card_sdiff_of_subset hBac, hac, hB]
  have hdis : Disjoint B C := by
    apply Finset.disjoint_left.mpr
    exact fun i hi hic => (Finset.mem_sdiff.mp hic).2 hi
  have hdisA : Disjoint A (B ∪ C) := hBC ▸ disjoint_compl_right
  have htotal : A ∪ (B ∪ C) = Finset.univ := by rw [hBC]; exact Finset.union_compl A
  obtain ⟨ta⟩ := TreeTensor.exists_template A (Finset.card_pos.mp (by omega))
  obtain ⟨tb⟩ := TreeTensor.exists_template B (Finset.card_pos.mp (by omega))
  obtain ⟨tc⟩ := TreeTensor.exists_template C (Finset.card_pos.mp (by omega))
  let tbc := TreeTensor.branch hdis tb tc 0
  let t := TreeTensor.branch hdisA ta tbc 0
  have hs (U : Finset (Fin n)) (hc : t.HasCluster U) : U.card ≤ k ∨ Uᶜ.card ≤ k := by
    have hh := hc.mem_clusterSet
    simp only [t, tbc, TreeTensor.clusterSet, Finset.mem_insert, Finset.mem_union] at hh
    rcases hh with rfl | hm | rfl | hm | hm
    · right
      simp [htotal]
    · exact Or.inl ((Finset.card_le_card (ta.hasCluster_of_mem_clusterSet hm).subset).trans hA.le)
    · right
      simp [hBC, hA]
    · exact Or.inl ((Finset.card_le_card (tb.hasCluster_of_mem_clusterSet hm).subset).trans hB.le)
    · exact Or.inl ((Finset.card_le_card (tc.hasCluster_of_mem_clusterSet hm).subset).trans
        (by omega))
  have hex : ∃ t : TreeTensor n 1 (A ∪ (B ∪ C)),
      ∀ U : Finset (Fin n), t.HasCluster U → U.card ≤ k ∨ Uᶜ.card ≤ k := ⟨t, hs⟩
  rwa [htotal] at hex

/-- A single physical layout, independent of the wavefunction, realizes every
complex n-qubit wavefunction with bond at most 2^ceil(n/3). -/
theorem universal_tree_width {n : ℕ} (hn : 0 < n) :
    ∃ t : TreeTensor n 1 Finset.univ, ∀ ψ : (Fin n → Fin 2) → ℂ,
      ∃ (t' : TreeTensor n (2 ^ ((n + 2) / 3)) Finset.univ) (b : Fin (2 ^ ((n + 2) / 3)) → ℂ),
        t.SameLayout t' ∧ t'.eval b = ψ := by
  obtain ⟨t, ht⟩ := exists_layout_small_side (k := (n + 2) / 3) hn (by omega)
  refine ⟨t, fun ψ => (t.sameLayout_iff_cluster_ranks ψ).mpr fun U hU => ?_⟩
  rcases ht U hU with h | h
  · have hh := (bipartitionMatrix U ψ).rank_le_card_height
    simp only [Fintype.card_fun, Fintype.card_fin, Fintype.card_coe] at hh
    exact hh.trans (Nat.pow_le_pow_right (by decide : 0 < 2) h)
  · have hh := (bipartitionMatrix U ψ).rank_le_card_width
    simp only [Fintype.card_fun, Fintype.card_fin, Fintype.card_coe] at hh
    exact hh.trans (Nat.pow_le_pow_right (by decide : 0 < 2) h)

end RigorousNN.Autoregressive
