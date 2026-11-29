/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
import RigorousNN.Autoregressive.GraphCutRank
import RigorousNN.Autoregressive.MinimalBond

/-!
# Linear rank-width is the log of exact recurrent memory for graph states

An ordering of the vertices has width equal to the largest binary adjacency
rank across its prefix cuts. Minimizing this number over all orders gives the
graph's linear rank-width. The graph state produced by each of the two
attention models requires exactly two to this power many recurrent coordinates.
-/

namespace RigorousNN.Autoregressive

/-- Linear layout width of a graph over the binary field, computed along the
permutation listing the physical sites in input order. -/
noncomputable def graphLayoutWidth {n : ℕ} (Q : Fin n → Fin n → ZMod 2)
    (π : Equiv.Perm (Fin n)) : ℕ :=
  Finset.univ.sup fun k : Fin (n + 1) =>
    (crossingAdjacency Q ((prefixCut n k).map π.toEmbedding)).rank

/-- Minimum binary cut-rank layout width over all permutations of the sites.
The strictly upper-triangular part of `Q` specifies the undirected interactions. -/
noncomputable def linearRankWidth {n : ℕ} (Q : Fin n → Fin n → ZMod 2) : ℕ :=
  Finset.univ.inf' Finset.univ_nonempty (graphLayoutWidth Q)

/-- Softmax and linear-attention graph states have the same optimal memory,
in every prescribed vertex order. -/
theorem graphTransformer_orderWidth {n : ℕ} (Q : Fin n → Fin n → ZMod 2)
    (π : Equiv.Perm (Fin n)) :
    orderWidth π (quadraticPhaseTransformer Q).eval = 2 ^ graphLayoutWidth Q π ∧
    orderWidth π (quadraticPhaseLinearTransformer Q).eval = 2 ^ graphLayoutWidth Q π := by
  have h (f : Fin (n + 1) → ℕ) :
      Finset.univ.sup (fun k => 2 ^ f k) = 2 ^ Finset.univ.sup f := by
    obtain ⟨i, hi, hm⟩ := Finset.exists_mem_eq_sup Finset.univ
      (Finset.univ_nonempty (α := Fin (n+1))) f
    apply le_antisymm
    · exact Finset.sup_le fun k hk => Nat.pow_le_pow_right (by decide) (Finset.le_sup hk)
    · rw [hm]
      exact Finset.le_sup (s := Finset.univ) (f := fun k => 2 ^ f k) hi
  unfold orderWidth graphLayoutWidth
  simp_rw [quadraticPhaseTransformer_cutRank, quadraticPhaseLinearTransformer_cutRank]
  exact ⟨h _, h _⟩

/-- The least hidden dimension for the exact graph state, optimized over all
site orders of a linear tensorial RNN, is `2 ^ linearRankWidth Q`. -/
theorem graphTransformer_best_linearRNN_width {n D : ℕ} (Q : Fin n → Fin n → ZMod 2) :
    (∃ (π : Equiv.Perm (Fin n)) (R : LinearTensorialRNN n D),
      R.eval = inSiteOrder π (quadraticPhaseTransformer Q).eval) ↔ 2 ^ linearRankWidth Q ≤ D := by
  simp only [linearTensorialRNN_iff_orderWidth_le]
  constructor
  · rintro ⟨π, hπ⟩
    rw [(graphTransformer_orderWidth Q π).1] at hπ
    exact (Nat.pow_le_pow_right (by decide) (Finset.inf'_le _ (Finset.mem_univ π))).trans hπ
  · intro hD
    obtain ⟨π, _, heq⟩ := Finset.exists_mem_eq_inf' Finset.univ_nonempty (graphLayoutWidth Q)
    refine ⟨π, ?_⟩
    rw [(graphTransformer_orderWidth Q π).1, ← heq]
    exact hD

/-- Replacing the softmax model by its one-head unnormalized linear-attention
realization preserves the optimal recurrent width exactly. -/
theorem graphLinearTransformer_best_linearRNN_width {n D : ℕ} (Q : Fin n → Fin n → ZMod 2) :
    (∃ (π : Equiv.Perm (Fin n)) (R : LinearTensorialRNN n D),
      R.eval = inSiteOrder π (quadraticPhaseLinearTransformer Q).eval) ↔
      2 ^ linearRankWidth Q ≤ D := by
  have heq : (quadraticPhaseLinearTransformer Q).eval = (quadraticPhaseTransformer Q).eval := by
    funext v
    rw [quadraticPhaseLinearTransformer_eval, quadraticPhaseTransformer_eval]
  rw [heq, graphTransformer_best_linearRNN_width]

end RigorousNN.Autoregressive
