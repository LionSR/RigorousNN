/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
import RigorousNN.Autoregressive.GraphPEPS
import RigorousNN.Autoregressive.SquareGridBoundary
import RigorousNN.Autoregressive.GraphBoundaryRank
import RigorousNN.Autoregressive.TreeGraphSeparation

/-! # An explicit two-dimensional cluster state versus every binary tensor tree -/

namespace RigorousNN.Autoregressive.SquareGrid

open Finset
open RigorousNN.Autoregressive

/-- Row-major labeling of the nearest-neighbor graph of the open square lattice. -/
def phase (L : ℕ) (i j : Fin (L * L)) : ZMod 2 :=
  if Adj (finProdFinEquiv.symm i) (finProdFinEquiv.symm j) then 1 else 0

theorem phase_symmetric (L : ℕ) (i j : Fin (L * L)) : phase L i j = phase L j i := by
  simp only [phase, adj_comm]

private def offset {L : ℕ} (p q : Fin L × Fin L) : ℤ × ℤ :=
  ((q.1.val : ℤ) - p.1.val, (q.2.val : ℤ) - p.2.val)

private theorem offset_injective {L : ℕ} (p : Fin L × Fin L) : Function.Injective (offset p) := by
  intro a b he
  have h₁ : (a.1.val : ℤ) - p.1.val = (b.1.val : ℤ) - p.1.val := congrArg Prod.fst he
  have h₂ : (a.2.val : ℤ) - p.2.val = (b.2.val : ℤ) - p.2.val := congrArg Prod.snd he
  apply Prod.ext <;> apply Fin.ext <;> omega

private def unitOffsets : Finset (ℤ × ℤ) := {(0, 1), (0, -1), (1, 0), (-1, 0)}

private theorem offset_mem {L : ℕ} {p q : Fin L × Fin L} (h : Adj p q) :
    offset p q ∈ unitOffsets := by
  simp only [unitOffsets, mem_insert, mem_singleton, Prod.ext_iff, offset]
  rcases h with ⟨h, h' | h'⟩ | ⟨h, h' | h'⟩ <;> simp only [Fin.ext_iff] at h <;> omega

theorem degree_le_four {L : ℕ} (p : Fin L × Fin L) :
    (univ.filter (Adj p)).card ≤ 4 := by
  have h := card_le_card_of_injOn (offset p) (s := univ.filter (Adj p)) (t := unitOffsets)
    (fun _ hj => offset_mem (mem_filter.mp hj).2) (offset_injective p).injOn
  exact h.trans_eq (by decide)

/-- The four-neighbor geometry bounds the number of distinct boundary sites
by four times the rank of the crossing adjacency matrix. -/
theorem boundary_le_rank {L : ℕ} (S : Finset (Fin (L * L))) :
    (boundary (S.map finProdFinEquiv.symm.toEmbedding)).card ≤
      (crossingAdjacency (phase L) S).rank * 4 :=
  GraphBoundary.boundary_le_rank_mul finProdFinEquiv Adj (fun _ _ => adj_comm) degree_le_four S

/-- If both sides of a cut contain at least k² sites, the rank is at least
k/4. The statement uses integer multiplication to keep the rounding exact. -/
theorem cut_rank_of_square {L k : ℕ} (hk : k ≤ L) (S : Finset (Fin (L * L)))
    (hin : k ^ 2 ≤ S.card) (hout : k ^ 2 ≤ Sᶜ.card) :
    k ≤ (crossingAdjacency (phase L) S).rank * 4 := by
  let T := S.map finProdFinEquiv.symm.toEmbedding
  have hs : T.card = S.card := card_map _
  have hcomp : Tᶜ.card = Sᶜ.card := by simp [card_compl, hs]
  exact (boundary_card_ge_of_square hk T (hs.symm ▸ hin) (hcomp.symm ▸ hout)).trans
    (boundary_le_rank S)

/-- Each grid edge receives one of four signed displacements from either end.
Counting both orientations bounds the number of undirected edges by 2L². -/
theorem edge_count_le (L : ℕ) : (phaseEdges (phase L)).card ≤ 2 * (L * L) := by
  have h := GraphBoundary.twice_edges_le (finProdFinEquiv (m := L) (n := L)) Adj
    (fun _ _ => adj_comm) degree_le_four
  change 2 * (phaseEdges (phase L)).card ≤ (L * L) * 4 at h
  omega

/-- Explicit nearest-neighbor amplitudes on the named square lattice. The
three-layer ReLU circuit has linear coefficient count. Every binary tensor
tree, with any topology or leaf order, incurs the displayed squared error. -/
theorem grid_relu_tree_separation (u : ℕ) (hu : 0 < u) :
    let L := 7 * u
    let n := L * L
    let net := sparseGraphReLUNet (phase L)
    net.hiddenUnits ≤ 6 * n + 1 ∧ net.nonzeroParameters ≤ 20 * n + 1 ∧
    ∀ (D : ℕ) (tree : TreeTensor n D Finset.univ) (b : Fin D → ℂ),
      1 - (D : ℝ) / 2 ^ u ≤
        ∑ v, ‖(net.eval FNN.relu (FNN.bitEmbed v) 0 : ℂ) - tree.eval b v‖ ^ 2 := by
  dsimp only
  have he := edge_count_le (7 * u)
  refine ⟨?_, ?_, fun D tree b => ?_⟩
  · rw [sparseGraphReLUNet_hiddenUnits]
    omega
  · exact (sparseGraphReLUNet_parameters _).trans (by omega)
  simp only [sparseGraphReLUNet_eval]
  apply tree_error_of_balanced_rank (k := (4 * u) ^ 2) (by positivity) (by ring_nf; omega)
    (phase (7 * u)) _ D tree b
  intro S hin hout
  have h := cut_rank_of_square (k := 4 * u) (by omega : 4 * u ≤ 7 * u) S hin hout
  omega

/-- The open square lattice as a simple graph in the PEPS library's convention. -/
def graph (L : ℕ) : SimpleGraph (Fin (L * L)) where
  Adj i j := Adj (finProdFinEquiv.symm i) (finProdFinEquiv.symm j)
  symm := ⟨fun _ _ h => adj_comm.mp h⟩
  loopless := ⟨fun i => by simp [Adj]⟩

instance (L : ℕ) : DecidableRel (graph L).Adj := fun i j => by
  change Decidable (Adj _ _)
  infer_instance

private theorem supported (L : ℕ) (i j : Fin (L * L)) (_ : i < j) (h : ¬ (graph L).Adj i j) :
    phase L i j = 0 := by
  exact ite_eq_right h

/-- The same explicit amplitudes have virtual bond dimension two on the
original square lattice, with one physical tensor at each site. -/
theorem grid_peps_exact (L : ℕ) :
    ∃ A : TNLean.PEPS.Tensor (graph L) 2, (∀ e, A.bondDim e = 2) ∧
      ∀ v, TNLean.PEPS.stateCoeff A v = (quadraticPhaseTransformer (phase L)).eval v :=
  GraphPEPS.exact_on_graph _ _ (supported L)

private theorem lattice_degree (L : ℕ) (v : Fin (L * L)) :
    Fintype.card (TNLean.PEPS.IncidentEdge (graph L) v) ≤ 4 := by
  classical
  let nbr (i : TNLean.PEPS.IncidentEdge (graph L) v) : Fin (L * L) :=
    if i.val.val.1 = v then i.val.val.2 else i.val.val.1
  have hn (i : TNLean.PEPS.IncidentEdge (graph L) v) : (graph L).Adj v (nbr i) := by
    obtain h₁ | h₂ := i.property
    · simpa [nbr, h₁] using i.val.property.2
    · have hl := i.val.property.1
      have ne : i.val.val.1 ≠ v := by omega
      simpa [nbr, ne, h₂] using (graph L).adj_symm i.val.property.2
  have hi : Function.Injective nbr := by
    intro i j he
    apply Subtype.ext
    apply Subtype.ext
    apply Prod.ext
    all_goals
      have hl := i.val.property.1
      have hr := j.val.property.1
      rcases i.property with h | h <;> rcases j.property with g | g <;>
        simp only [nbr, h, g] at he <;> split_ifs at he <;> omega
  let os (i : TNLean.PEPS.IncidentEdge (graph L) v) :=
    offset (finProdFinEquiv.symm v) (finProdFinEquiv.symm (nbr i))
  have hinj : Function.Injective os :=
    (offset_injective _).comp (finProdFinEquiv.symm.injective.comp hi)
  have h := card_le_card_of_injOn os (s := univ) (t := unitOffsets)
    (fun i _ => offset_mem (hn i)) hinj.injOn
  simpa only [card_univ, show unitOffsets.card = 4 by decide] using h

/-- A two-hidden-layer deep Boltzmann machine on the square lattice with an
explicit linear number of hidden and deep units. -/
theorem grid_dbm_exact (L : ℕ) :
    let n := L * L
    ∃ m d : ℕ, ∃ model : DBM.DeepBM n m d, m ≤ 128 * n ∧ d ≤ 3 * n ∧
      ∀ v, model.eval v = (quadraticPhaseTransformer (phase L)).eval v := by
  obtain ⟨m, model, hm, hmodel⟩ := GraphPEPS.dbm_on_graph (graph L) (phase L)
    (supported L) (lattice_degree L)
  let e : ManyBody.Edge (graph L) ≃ ↥(phaseEdges (phase L)) :=
    Equiv.subtypeEquivRight fun p => by
      by_cases h : (graph L).Adj p.1 p.2 <;>
        simp_all [phaseEdges, phase, graph, show (1 : ZMod 2).val = 1 by decide]
  have he := Fintype.card_congr e
  simp only [Fintype.card_coe] at he
  refine ⟨m, _, model, ?_, ?_, hmodel⟩
  · norm_num at hm
    omega
  · rw [he]
    have := edge_count_le L
    omega

end RigorousNN.Autoregressive.SquareGrid
