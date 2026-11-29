/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
import RigorousNN.Autoregressive.BipartitePhase
import RigorousNN.Autoregressive.GraphCutRank

/-!
# Large bipartite rectangles embedded in balanced cuts

At a balanced cut, the number of right vertices inside equals the number of
left vertices outside. The two possible orientations of crossing bipartite
edges therefore include a rectangle with at least half of each class.
-/

namespace RigorousNN.Autoregressive

open Finset
open scoped Matrix

/-- Cutting both sides into at least 2s sites supplies a crossing rectangle
of at least s by s whenever each vertex class has at least 2s sites. -/
theorem bipartite_rank_of_rectangles {N s d u : ℕ} (hs : 2 * s ≤ N)
    (f : Fin N → Fin d → Fin N)
    (h : ∀ R C : Finset (Fin N), s ≤ R.card → s ≤ C.card →
      u < ((neighborMatrix f).submatrix (fun i : R => i.val) (fun j : C => j.val)).rank)
    (S : Finset (Fin (N + N))) (hin : 2 * s ≤ S.card) (hout : 2 * s ≤ Sᶜ.card) :
    u < (crossingAdjacency (bipartitePhase f) S).rank := by
  classical
  let e : Fin N ⊕ Fin N ≃ Fin (N + N) := finSumFinEquiv
  let T := S.map e.symm.toEmbedding
  let L := T.toLeft
  let R := T.toRight
  have hsum : L.card + R.card = S.card := by
    simpa [L, R, T] using (card_toLeft_add_card_toRight (u := T)).trans (S.card_map _)
  rw [card_compl, Fintype.card_fin] at hout
  have hleft (l : Fin N) : l ∈ L ↔ e (.inl l) ∈ S := by simp [L, T]
  have hright (r : Fin N) : r ∈ R ↔ e (.inr r) ∈ S := by simp [R, T]
  let A := crossingAdjacency (bipartitePhase f) S
  by_cases hp : s ≤ R.card ∧ s ≤ Lᶜ.card
  · obtain ⟨hR, hL⟩ := hp
    let rows (r : R) : S := ⟨e (.inr r.val), (hright _).mp r.property⟩
    let cols (l : ↥Lᶜ) : ↥Sᶜ := ⟨e (.inl l.val),
      mem_compl.mpr fun hl => mem_compl.mp l.property ((hleft _).mpr hl)⟩
    have hblock : (neighborMatrix f).submatrix (fun r : R => r.val) (fun l : ↥Lᶜ => l.val) =
        A.transpose.submatrix rows cols := by
      ext r l
      change neighborMatrix f r.val l.val = crossingAdjacency _ S (cols l) (rows r)
      rw [crossingAdjacency_apply_of_symmetric _ (bipartitePhase_symmetric f)]
      simp only [cols, rows, e, bipartitePhase, Equiv.symm_apply_apply]
    have hrank := h R Lᶜ hR hL
    rw [hblock] at hrank
    exact (hrank.trans_le (Matrix.rank_submatrix_le _ _ _)).trans_eq (Matrix.rank_transpose _)
  · simp only [card_compl, Fintype.card_fin] at hp
    have hRc : s ≤ Rᶜ.card := by simp only [card_compl, Fintype.card_fin]; omega
    have hL : s ≤ L.card := by omega
    let rows (r : ↥Rᶜ) : ↥Sᶜ := ⟨e (.inr r.val),
      mem_compl.mpr fun hr => mem_compl.mp r.property ((hright _).mpr hr)⟩
    let cols (l : L) : S := ⟨e (.inl l.val), (hleft _).mp l.property⟩
    have hblock : (neighborMatrix f).submatrix (fun r : ↥Rᶜ => r.val) (fun l : L => l.val) =
        A.submatrix rows cols := by
      ext r l
      change neighborMatrix f r.val l.val = crossingAdjacency _ S (rows r) (cols l)
      rw [crossingAdjacency_apply_of_symmetric _ (bipartitePhase_symmetric f)]
      simp only [rows, cols, e, bipartitePhase, Equiv.symm_apply_apply]
    have hrank := h Rᶜ L hRc hL
    rw [hblock] at hrank
    exact hrank.trans_le (Matrix.rank_submatrix_le _ _ _)

/-- A rank lower bound for all large right-by-left submatrices implies the
same bound across every balanced cut, in either orientation. -/
theorem bipartite_balanced_rank_of_rectangles {k d u : ℕ}
    (f : Fin (4 * k) → Fin d → Fin (4 * k))
    (h : ∀ R C : Finset (Fin (4 * k)), 2 * k ≤ R.card → 2 * k ≤ C.card →
      u < ((neighborMatrix f).submatrix (fun i : R => i.val) (fun j : C => j.val)).rank)
    (S : Finset (Fin (4 * k + 4 * k))) (hS : S.card = 4 * k) :
    u < (crossingAdjacency (bipartitePhase f) S).rank := by
  apply bipartite_rank_of_rectangles (s := 2 * k) (by omega) f h
  · omega
  · rw [card_compl, Fintype.card_fin, hS]
    omega

end RigorousNN.Autoregressive
