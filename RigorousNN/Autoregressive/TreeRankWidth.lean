/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
import RigorousNN.Autoregressive.TreeRankCharacterization

/-! # Graph rank-width as the exact cost of the best tensor tree -/

namespace RigorousNN.Autoregressive

open RBM

namespace TreeTensor

/-- A unit-bond template of the same shape, used to range over layouts. -/
def template {n D : ℕ} {S : Finset (Fin n)} (t : TreeTensor n D S) : TreeTensor n 1 S :=
  match t with
  | .leaf i _ => .leaf i 0
  | .branch h l r _ => .branch h l.template r.template 0

theorem template_sameLayout {n D : ℕ} {S : Finset (Fin n)} (t : TreeTensor n D S) :
    t.template.SameLayout t := by
  induction t with
  | leaf i A => exact .leaf i _ A
  | branch h l r A ihl ihr => exact .branch h _ A ihl ihr

/-- Any nonempty finite set of physical sites can be the leaf set of a labeled tree. -/
theorem exists_template {n : ℕ} (S : Finset (Fin n)) (hne : S.Nonempty) :
    Nonempty (TreeTensor n 1 S) := by
  induction S using Finset.induction_on with
  | empty => simp at hne
  | insert i s hi ih =>
    by_cases hs : s.Nonempty
    · obtain ⟨t⟩ := ih hs
      rw [← Finset.singleton_union]
      exact ⟨.branch (Finset.disjoint_singleton_left.mpr hi) (.leaf i 0) t 0⟩
    · have h0 := Finset.not_nonempty_iff_eq_empty.mp hs
      subst s
      simpa using (show Nonempty (TreeTensor n 1 {i}) from ⟨.leaf i 0⟩)

theorem HasCluster.subset {n D : ℕ} {S U : Finset (Fin n)} {t : TreeTensor n D S}
    (h : t.HasCluster U) : U ⊆ S := by
  induction h with
  | root => exact Finset.Subset.rfl
  | left _ _ _ _ _ ih => exact ih.trans Finset.subset_union_left
  | right _ _ _ _ _ ih => exact ih.trans Finset.subset_union_right

end TreeTensor

/-- Largest binary crossing rank among the edges of this labeled binary tree. -/
noncomputable def graphTreeLayoutWidth {n d : ℕ} (Q : Fin n → Fin n → ZMod 2)
    (t : TreeTensor n d Finset.univ) : ℕ :=
  t.clusterSet.sup fun U => (crossingAdjacency Q U).rank

/-- Rank-width, minimizing the maximum crossing rank over binary tree topologies and leaf labels. -/
noncomputable def graphRankWidth {n : ℕ} (Q : Fin n → Fin n → ZMod 2) : ℕ :=
  sInf (Set.range (graphTreeLayoutWidth (d := 1) Q))

private theorem tree_layout_rank_bound_iff {n d D : ℕ} (Q : Fin n → Fin n → ZMod 2)
    (t : TreeTensor n d Finset.univ) :
    (∀ U, t.HasCluster U → 2 ^ (crossingAdjacency Q U).rank ≤ D) ↔
      2 ^ graphTreeLayoutWidth Q t ≤ D := by
  constructor
  · intro h
    have hn : t.clusterSet.Nonempty := ⟨_, (TreeTensor.HasCluster.root t).mem_clusterSet⟩
    obtain ⟨U, hU, he⟩ := Finset.exists_mem_eq_sup t.clusterSet hn
      (fun U => (crossingAdjacency Q U).rank)
    unfold graphTreeLayoutWidth
    rw [he]
    exact h U (t.hasCluster_of_mem_clusterSet hU)
  · intro h U hU
    exact (Nat.pow_le_pow_right (by decide : 0 < 2) (Finset.le_sup hU.mem_clusterSet)).trans h

/-- The least tree bond for a graph state is precisely two to its graph rank-width.
Existence quantifies over every topology and physical labeling. -/
theorem graphTransformer_best_tree_width {n D : ℕ} (hn : 0 < n) (Q : Fin n → Fin n → ZMod 2) :
    (∃ (t : TreeTensor n D Finset.univ) (b : Fin D → ℂ),
      t.eval b = (quadraticPhaseTransformer Q).eval) ↔ 2 ^ graphRankWidth Q ≤ D := by
  constructor
  · rintro ⟨t, b, he⟩
    have hh := (t.template.graph_sameLayout_iff_cutRanks Q).mp ⟨t, b, t.template_sameLayout, he⟩
    have hm : graphRankWidth Q ≤ graphTreeLayoutWidth Q t.template :=
      Nat.sInf_le (Set.mem_range_self t.template)
    exact (Nat.pow_le_pow_right (by decide : 0 < 2) hm).trans
      ((tree_layout_rank_bound_iff Q t.template).mp hh)
  · intro h
    have hsite : (Finset.univ : Finset (Fin n)).Nonempty := Finset.card_pos.mp (by simpa using hn)
    obtain ⟨t₀⟩ := TreeTensor.exists_template _ hsite
    obtain ⟨t, ht⟩ := Nat.sInf_mem (s := Set.range (graphTreeLayoutWidth (d := 1) Q))
      ⟨_, Set.mem_range_self t₀⟩
    change graphTreeLayoutWidth Q t = graphRankWidth Q at ht
    obtain ⟨u, b, _, he⟩ := (t.graph_sameLayout_iff_cutRanks Q).mpr
      ((tree_layout_rank_bound_iff Q t).mpr (ht ▸ h))
    exact ⟨u, b, he⟩

/-- The standard softmax and unnormalized linear-attention constructions attain
the same graph amplitudes and therefore have the same optimal tensor-tree width. -/
theorem graphLinearTransformer_best_tree_width {n D : ℕ} (hn : 0 < n) (Q : Fin n → Fin n → ZMod 2) :
    (∃ (t : TreeTensor n D Finset.univ) (b : Fin D → ℂ),
      t.eval b = (quadraticPhaseLinearTransformer Q).eval) ↔ 2 ^ graphRankWidth Q ≤ D := by
  have he : (quadraticPhaseLinearTransformer Q).eval = (quadraticPhaseTransformer Q).eval := by
    funext v
    rw [quadraticPhaseLinearTransformer_eval, quadraticPhaseTransformer_eval]
  rw [he, graphTransformer_best_tree_width hn]

end RigorousNN.Autoregressive
