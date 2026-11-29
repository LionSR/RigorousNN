/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
import RigorousNN.Autoregressive.GraphCutRank
import RigorousNN.Autoregressive.SparseCutRank
import RigorousNN.Autoregressive.ReLUGraphState

/-! # Boundary size, degree, and cut rank for explicitly labeled graph states -/

namespace RigorousNN.Autoregressive.GraphBoundary

open Finset

variable {V : Type*} [Fintype V] {n Δ : ℕ}

/-- Encode a decidable vertex relation as binary phase coefficients. -/
def phase (e : V ≃ Fin n) (adj : V → V → Prop) [DecidableRel adj]
    (i j : Fin n) : ZMod 2 := if adj (e.symm i) (e.symm j) then 1 else 0

/-- In a graph of maximum degree Δ, each boundary vertex gives a nonzero
column of the crossing matrix. A row-space basis covers all such columns. -/
theorem boundary_le_rank_mul [DecidableEq V] (e : V ≃ Fin n) (adj : V → V → Prop) [DecidableRel adj]
    (hsymm : ∀ x y, adj x y ↔ adj y x)
    (hdegree : ∀ x, (univ.filter (adj x)).card ≤ Δ) (S : Finset (Fin n)) :
    let T := S.map e.symm.toEmbedding
    (T.filter (fun j => ∃ v ∉ T, adj j v)).card ≤ (crossingAdjacency (phase e adj) S).rank * Δ := by
  classical
  dsimp only
  let T := S.map e.symm.toEmbedding
  let A := crossingAdjacency (phase e adj) S
  have hs (i j : Fin n) : phase e adj i j = phase e adj j i := by simp only [phase, hsymm]
  have hentry (i : ↥Sᶜ) (j : S) : A i j ≠ 0 ↔ adj (e.symm i.val) (e.symm j.val) := by
    simp [A, crossingAdjacency_apply_of_symmetric _ hs, phase]
  have hrow (i : ↥Sᶜ) : (rowSupport A i).card ≤ Δ := by
    apply le_trans _ (hdegree (e.symm i.val))
    apply card_le_card_of_injOn (fun j : S => e.symm j.val) _ (e.symm.injective.comp
      Subtype.val_injective).injOn
    exact fun j hj => mem_filter.mpr ⟨mem_univ _, (hentry i j).mp ((mem_rowSupport A i j).mp hj)⟩
  have hactive : (T.filter (fun j => ∃ v ∉ T, adj j v)).card ≤ (nonzeroColumns A).card := by
    let incidence := (nonzeroColumns A).map (Function.Embedding.subtype (· ∈ S))
    apply (card_le_card_of_injOn e (t := incidence) _ e.injective.injOn).trans_eq (card_map _)
    intro j hj
    obtain ⟨hj, v, hv, hadj⟩ := mem_filter.mp hj
    have hjS : e j ∈ S := by simpa [T] using hj
    have hvS : e v ∈ Sᶜ := mem_compl.mpr (by simpa [T] using hv)
    apply mem_map_of_mem _ (a := (⟨e j, hjS⟩ : S))
    apply (mem_nonzeroColumns _ _).mpr
    refine ⟨⟨e v, hvS⟩, (hentry _ _).mpr ?_⟩
    simpa only [Equiv.symm_apply_apply] using (hsymm j v).mp hadj
  exact hactive.trans (nonzeroColumns_card_le_rank_mul A hrow)

/-- Counting oriented incidences gives twice the number of ordinary edges
at most the vertex count times the maximum degree. -/
theorem twice_edges_le (e : V ≃ Fin n) (adj : V → V → Prop) [DecidableRel adj]
    (hsymm : ∀ x y, adj x y ↔ adj y x) (hdegree : ∀ x, (univ.filter (adj x)).card ≤ Δ) :
    2 * (phaseEdges (phase e adj)).card ≤ n * Δ := by
  classical
  let E := phaseEdges (phase e adj)
  let rev := E.map (Equiv.prodComm _ _).toEmbedding
  have hedge (p : Fin n × Fin n) (hp : p ∈ E) : p.1 < p.2 ∧ adj (e.symm p.1) (e.symm p.2) := by
    obtain ⟨hlt, hp⟩ := (mem_filter.mp hp).2
    refine ⟨hlt, ?_⟩
    by_contra hn
    simp [phase, hn] at hp
  have hdis : Disjoint E rev := by
    apply disjoint_left.mpr
    intro p hp hr
    obtain ⟨q, hq, rfl⟩ := mem_map.mp hr
    exact (hedge q hq).1.asymm (hedge _ hp).1
  let out (p : Fin n) := {p} ×ˢ ((univ.filter (adj (e.symm p))).map e.toEmbedding)
  have hcover : E ∪ rev ⊆ univ.biUnion out := by
    rintro ⟨p,q⟩ hp
    have hadj : adj (e.symm p) (e.symm q) := by
      rcases mem_union.mp hp with h | h
      · exact (hedge _ h).2
      · obtain ⟨⟨x,y⟩, hxy, he⟩ := mem_map.mp h
        obtain ⟨rfl,rfl⟩ := Prod.mk.inj he
        exact (hsymm _ _).mp (hedge _ hxy).2
    exact mem_biUnion.mpr ⟨p, mem_univ _, mem_product.mpr ⟨mem_singleton_self _,
      mem_map.mpr ⟨e.symm q, mem_filter.mpr ⟨mem_univ _, hadj⟩, e.apply_symm_apply _⟩⟩⟩
  have hdeg (i : Fin n) : (out i).card ≤ Δ := by simpa [out] using hdegree (e.symm i)
  have hh := (card_le_card hcover).trans card_biUnion_le
  have ht := hh.trans (sum_le_sum (fun i _ => hdeg i))
  rw [card_union_of_disjoint hdis, show rev.card = E.card from card_map _] at ht
  simpa [two_mul, E] using ht

end RigorousNN.Autoregressive.GraphBoundary
