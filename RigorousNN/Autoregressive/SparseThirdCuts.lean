/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
import RigorousNN.Autoregressive.SparseBalancedCuts
import RigorousNN.Autoregressive.ThirdSparseRectangle

/-! # Sparse graph states with high cut rank for every tree separator -/

namespace RigorousNN.Autoregressive

/-- On 288u vertices, a simple graph with 24 choices of neighbor per right
vertex has binary rank greater than u across every cut with at least one
third of all vertices on each side. -/
theorem exists_sparse_third_cuts (u : ℕ) (hu : 0 < u) :
    ∃ f : Fin (6 * (24 * u)) → Fin 24 → Fin (6 * (24 * u)),
      ∀ S : Finset (Fin (6 * (24 * u) + 6 * (24 * u))),
        4 * (24 * u) ≤ S.card → 4 * (24 * u) ≤ Sᶜ.card →
        u < (crossingAdjacency (bipartitePhase f) S).rank := by
  obtain ⟨f, hf⟩ := exists_third_rectangle_hitter (k := 24 * u) (by omega)
  refine ⟨f, fun S h₁ h₂ => ?_⟩
  apply bipartite_rank_of_rectangles (s := 2 * (24 * u)) (by omega) f _ S (by omega) (by omega)
  intro R C hr hc
  have h := rank_of_rectangle_hitter f hf R C hr hc
  omega

end RigorousNN.Autoregressive
