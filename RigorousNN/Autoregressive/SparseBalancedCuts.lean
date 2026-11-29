/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/

import RigorousNN.Autoregressive.SparseCutRank
import RigorousNN.Autoregressive.SparseRectangle
import RigorousNN.Autoregressive.SparseCutEmbedding

/-! # A sparse bipartite graph with large rank on every large rectangle -/


namespace RigorousNN.Autoregressive

/-- A rectangle hitter with d endpoints per row has rank greater than k/d
on every submatrix with at least 2k rows and 2k columns. -/
theorem rank_of_rectangle_hitter {N k d : ℕ} (f : Fin N → Fin d → Fin N)
    (hhit : ∀ R C : Finset (Fin N), R.card = 2 * k → C.card = k →
      ∃ r ∈ R, ∃ j, f r j ∈ C) (R C : Finset (Fin N))
    (hR : 2 * k ≤ R.card) (hC : 2 * k ≤ C.card) :
    k < ((neighborMatrix f).submatrix (fun i : R => i.val) (fun j : C => j.val)).rank * d := by
  classical
  let A := (neighborMatrix f).submatrix (fun i : R => i.val) (fun j : C => j.val)
  let incl := Function.Embedding.subtype (fun j => j ∈ C)
  have hs (i : R) : (rowSupport A i).card ≤ d := by
    have hsub : (rowSupport A i).map incl ⊆ Finset.univ.image (f i.val) := by
      intro j hj
      obtain ⟨c, hc, rfl⟩ := Finset.mem_map.mp hj
      have hne := (mem_rowSupport A i c).mp hc
      have hex : ∃ p, f i.val p = c.val := by
        by_contra h
        exact hne (by simp [A, neighborMatrix, h])
      obtain ⟨p, hp⟩ := hex
      exact Finset.mem_image.mpr ⟨p, Finset.mem_univ _, hp⟩
    simpa using (Finset.card_le_card hsub).trans Finset.card_image_le
  have hactive : k < (nonzeroColumns A).card := by
    by_contra! hsmall
    have hbad : k ≤ ((nonzeroColumns A)ᶜ).card := by
      rw [Finset.card_compl, Fintype.card_coe]
      omega
    obtain ⟨T, hT, hTcard⟩ := Finset.exists_subset_card_eq hbad
    obtain ⟨U, hU, hUcard⟩ := Finset.exists_subset_card_eq hR
    obtain ⟨r, hr, p, hp⟩ := hhit U (T.map incl) hUcard (by simpa using hTcard)
    obtain ⟨c, hc, eq⟩ := Finset.mem_map.mp hp
    have hne : A ⟨r, hU hr⟩ c ≠ 0 := by
      have he : ∃ q, f r q = c.val := ⟨p, eq.symm⟩
      simp [A, neighborMatrix, he]
    exact (Finset.mem_compl.mp (hT hc)) ((mem_nonzeroColumns A c).mpr ⟨_, hne⟩)
  exact hactive.trans_le (nonzeroColumns_card_le_rank_mul A hs)

/-- On 80u vertices there is a graph with at most ten neighbors per right vertex
and binary cut rank at least u + 1 on every bisection, simultaneously. -/
theorem exists_sparse_hard_cuts (u : ℕ) (hu : 0 < u) :
    ∃ f : Fin (4 * (10 * u)) → Fin 10 → Fin (4 * (10 * u)),
      ∀ S : Finset (Fin (4 * (10 * u) + 4 * (10 * u))), S.card = 4 * (10 * u) →
        u < (crossingAdjacency (bipartitePhase f) S).rank := by
  obtain ⟨f, hf⟩ := exists_sparse_rectangle_hitter (k := 10 * u) (by omega)
  refine ⟨f, bipartite_balanced_rank_of_rectangles f (fun R C hr hc => ?_)⟩
  have h := rank_of_rectangle_hitter f hf R C hr hc
  omega

end RigorousNN.Autoregressive
