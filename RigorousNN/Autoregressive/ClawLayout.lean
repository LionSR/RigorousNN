/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/

import RigorousNN.Autoregressive.GraphCutRank
import RigorousNN.Autoregressive.MinimalBond

/-!
# A best balanced cut need not extend to a best site ordering

The eight-site tree is a three-armed claw with arm lengths 2, 2 and 3.
One balanced cut has graph-state Schmidt rank two, yet every vertex ordering
has a prefix of Schmidt rank at least four. The ranks come from binary
crossing-adjacency minors. Only the finite searches over eight vertices
are discharged by kernel reduction.
-/


namespace RigorousNN.Autoregressive.ClawLayout

open RBM

/-- Row bit masks for the tree with edges 01, 12, 03, 34, 05, 56 and 67. -/
def adjacency (a b : Fin 8) : ZMod 2 :=
  if (![42, 5, 2, 17, 8, 65, 160, 64] : Fin 8 → ℕ) a |>.testBit b.val then 1 else 0

private theorem symmetric : ∀ a b, adjacency a b = adjacency b a := by decide

/-- The four vertices of the two shorter arms. -/
def shortArms : Finset (Fin 8) := {1,2,3,4}

private def Minor (s : Finset (Fin 8)) : Prop := ∃ a ∉ s, ∃ b ∉ s, ∃ c ∈ s, ∃ d ∈ s,
  adjacency a c * adjacency b d ≠ adjacency a d * adjacency b c

private instance (s : Finset (Fin 8)) : Decidable (Minor s) := by unfold Minor; infer_instance

set_option maxRecDepth 100000 in
private theorem all_bisections :
    ∀ s : Finset (Fin 8), s.card = 4 → s = shortArms ∨ s = shortArmsᶜ ∨ Minor s := by decide

private theorem dropped_short_arm : ∀ j ∈ shortArms, Minor (shortArms.erase j) := by decide

private theorem added_short_arm : ∀ j ∈ shortArms, Minor (insert j shortArmsᶜ) := by decide

private theorem minor_rank {s : Finset (Fin 8)} (h : Minor s) :
    2 ≤ (crossingAdjacency adjacency s).rank := by
  obtain ⟨a, ha, b, hb, c, hc, d, hd, hdet⟩ := h
  let rows : Fin 2 → ↥sᶜ := ![⟨a, Finset.mem_compl.mpr ha⟩, ⟨b, Finset.mem_compl.mpr hb⟩]
  let cols : Fin 2 → ↥s := ![⟨c,hc⟩, ⟨d,hd⟩]
  let A := crossingAdjacency adjacency s
  have hd : (A.submatrix rows cols).det ≠ 0 := by
    rw [Matrix.det_fin_two]
    simp only [A, Matrix.submatrix_apply, crossingAdjacency_apply_of_symmetric adjacency symmetric]
    exact sub_ne_zero.mpr hdet
  have hdim := Matrix.rank_of_det_ne_zero hd
  simpa [hdim] using Matrix.rank_submatrix_le A rows cols

/-- For an arbitrary ordering, one of the prefix cuts at 3, 4, or 5 sites
has crossing-adjacency rank at least two. -/
theorem every_order (e : Fin 8 ≃ Fin 8) :
    ∃ k ∈ ({3,4,5} : Finset ℕ),
      2 ≤ (crossingAdjacency adjacency ((prefixCut 8 k).map e.toEmbedding)).rank := by
  let mid := (prefixCut 8 4).map e.toEmbedding
  have hm : mid.card = 4 := (Finset.card_map _).trans (by decide)
  rcases all_bisections mid hm with hs | hs | hminor
  · have hj : e 3 ∈ mid := Finset.mem_map.mpr ⟨3, by decide, rfl⟩
    have heq : (prefixCut 8 3).map e.toEmbedding = mid.erase (e 3) := by
      change _ = ((prefixCut 8 4).map e.toEmbedding).erase (e.toEmbedding 3)
      rw [← Finset.map_erase]
      exact congrArg (Finset.map e.toEmbedding) (by decide)
    exact ⟨3, by decide, heq ▸ minor_rank (hs ▸ dropped_short_arm (e 3) (hs ▸ hj))⟩
  · have hj : e 4 ∉ mid := by
      intro h
      obtain ⟨j,hj,he⟩ := Finset.mem_map.mp h
      have : j = 4 := e.injective he
      subst j
      exact (by decide : (4 : Fin 8) ∉ prefixCut 8 4) hj
    have heq : (prefixCut 8 5).map e.toEmbedding = insert (e 4) mid := by
      rw [show prefixCut 8 5 = insert (4 : Fin 8) (prefixCut 8 4) by decide, Finset.map_insert]
      rfl
    have hj' : e 4 ∈ shortArms := by simpa [hs] using hj
    exact ⟨5, by decide, heq ▸ minor_rank (hs ▸ added_short_arm (e 4) hj')⟩
  · exact ⟨4, by decide, minor_rank hminor⟩

/-- The wavefunction of the fixed eight-site graph-state transformer forces a
bond of dimension at least four at some prefix of every site ordering. -/
theorem every_order_schmidt (e : Fin 8 ≃ Fin 8) :
    ∃ k ∈ ({3,4,5} : Finset ℕ),
      4 ≤ (bipartitionMatrix ((prefixCut 8 k).map e.toEmbedding)
        (quadraticPhaseTransformer adjacency).eval).rank := by
  obtain ⟨k,hk,h⟩ := every_order e
  refine ⟨k,hk,?_⟩
  rw [quadraticPhaseTransformer_cutRank]
  exact Nat.pow_le_pow_right (by decide : 0 < 2) h

/-- At the bisection separating the shorter arms, only the center contributes
a nonzero row. The edge 0–1 certifies that the binary rank is exactly one. -/
theorem shortArms_rank : (crossingAdjacency adjacency shortArms).rank = 1 := by
  let A := crossingAdjacency adjacency shortArms
  let row : ↥shortArmsᶜ → ZMod 2 := fun j => if j.val = 0 then 1 else 0
  let col : ↥shortArms → ZMod 2 := fun i => if i.val = 1 ∨ i.val = 3 then 1 else 0
  have hf : ∀ (i : ↥shortArmsᶜ) (j : ↥shortArms), adjacency i j = row i * col j := by decide
  have hA : A = Matrix.vecMulVec row col := by
    ext i j
    rw [show A i j = adjacency i j from crossingAdjacency_apply_of_symmetric _ symmetric _ _ _]
    exact hf i j
  have hupper : A.rank ≤ 1 := hA ▸ Matrix.rank_vecMulVec_le row col
  let rows : Fin 1 → ↥shortArmsᶜ := fun _ => ⟨0, by decide⟩
  let cols : Fin 1 → ↥shortArms := fun _ => ⟨1, by decide⟩
  have hd : (A.submatrix rows cols).det ≠ 0 := by
    rw [Matrix.det_fin_one]
    change crossingAdjacency adjacency shortArms (rows 0) (cols 0) ≠ 0
    rw [crossingAdjacency_apply_of_symmetric _ symmetric]
    change adjacency 0 1 ≠ 0
    decide
  have hdim := Matrix.rank_of_det_ne_zero hd
  exact le_antisymm hupper (by simpa [hdim] using Matrix.rank_submatrix_le A rows cols)

/-- A balanced cut whose true Schmidt rank is two. -/
theorem shortArms_schmidt :
    shortArms.card = 4 ∧
      (bipartitionMatrix shortArms (quadraticPhaseTransformer adjacency).eval).rank = 2 := by
  exact ⟨by decide, by rw [quadraticPhaseTransformer_cutRank, shortArms_rank, pow_one]⟩

private def activeRows (s : Finset (Fin 8)) : Finset ↥sᶜ :=
  Finset.univ.filter fun j => ∃ i : s, adjacency j.val i.val ≠ 0

private theorem active_bound (s : Finset (Fin 8)) :
    (crossingAdjacency adjacency s).rank ≤ (activeRows s).card := by
  apply Matrix.rank_le_card_of_support_subset
  rw [Function.support_subset_iff']
  intro j hj
  funext i
  have h0 : adjacency j.val i.val = 0 := by
    by_contra h
    exact hj (Finset.mem_filter.mpr ⟨Finset.mem_univ _, ⟨i,h⟩⟩)
  exact (crossingAdjacency_apply_of_symmetric adjacency symmetric _ _ _).trans h0

/-- In the displayed vertex order the maximum binary cut rank is two. -/
theorem natural_order_upper (k : Fin 9) :
    (crossingAdjacency adjacency (prefixCut 8 k.val)).rank ≤ 2 := by
  have cert : ∀ j : Fin 9, (prefixCut 8 j.val).card ≤ 2 ∨
      (activeRows (prefixCut 8 j.val)).card ≤ 2 := by decide
  rcases cert k with h | h
  · exact (Matrix.rank_le_card_width _).trans (by simpa using h)
  · exact (active_bound _).trans h

/-- Optimizing over every site ordering, the least linear tensorial RNN hidden
dimension for this graph state is exactly four. -/
theorem optimal_memory (D : ℕ) :
    (∃ (e : Equiv.Perm (Fin 8)) (R : LinearTensorialRNN 8 D),
        R.eval = inSiteOrder e (quadraticPhaseTransformer adjacency).eval) ↔ 4 ≤ D := by
  let ψ := (quadraticPhaseTransformer adjacency).eval
  constructor
  · rintro ⟨e,R,h⟩
    have hwidth := (linearTensorialRNN_iff_orderWidth_le e ψ).mp ⟨R,h⟩
    obtain ⟨k,hk,hcut⟩ := every_order_schmidt e
    have hlt : k < 9 := by simp at hk; omega
    have hu := Finset.le_sup (s := Finset.univ) (f := fun j : Fin 9 =>
      (bipartitionMatrix ((prefixCut 8 j.val).map e.toEmbedding) ψ).rank)
      (Finset.mem_univ (⟨k,hlt⟩ : Fin 9))
    exact hcut.trans (hu.trans hwidth)
  · intro h
    refine ⟨Equiv.refl _, (linearTensorialRNN_iff_orderWidth_le _ ψ).mpr ?_⟩
    apply le_trans _ h
    apply Finset.sup_le
    intro k _
    change (bipartitionMatrix ((prefixCut 8 k.val).map (Equiv.refl _).toEmbedding)
      (quadraticPhaseTransformer adjacency).eval).rank ≤ 4
    rw [show ((prefixCut 8 k.val).map (Equiv.refl _).toEmbedding) = prefixCut 8 k.val by
      ext i; simp, quadraticPhaseTransformer_cutRank]
    exact Nat.pow_le_pow_right (by decide : 0 < 2) (natural_order_upper k)

end RigorousNN.Autoregressive.ClawLayout
