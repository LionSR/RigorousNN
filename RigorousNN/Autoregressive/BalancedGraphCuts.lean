/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
import RigorousNN.Autoregressive.GraphCutRank
import RigorousNN.Autoregressive.BinaryRankTail

/-! # Independent edge coordinates across every balanced cut of a graph state -/

namespace RigorousNN.Autoregressive

open RigorousNN.RBM

/-- A canonical ordered pair for an undirected edge. -/
def edgeSlot {n : ℕ} (i j : Fin n) : Fin n × Fin n :=
  if i ≤ j then (i,j) else (j,i)

theorem edgeSlot_comm {n : ℕ} (i j : Fin n) : edgeSlot i j = edgeSlot j i := by
  unfold edgeSlot
  split_ifs <;> first | rfl | (congr 1 <;> omega)

/-- Equal undirected edge slots identify the endpoints up to exchange. -/
theorem edgeSlot_eq {n : ℕ} {a b c d : Fin n} (h : edgeSlot a b = edgeSlot c d) :
    (a = c ∧ b = d) ∨ (a = d ∧ b = c) := by
  unfold edgeSlot at h
  split_ifs at h <;> simp_all [Prod.mk.injEq, and_comm]

/-- The set carrying a half-chain cut may be any subset of half the sites. -/
abbrev BalancedCut (m : ℕ) := {S : Finset (Fin (2 * m)) // S.card = m}

private noncomputable def colSite {m : ℕ} (S : BalancedCut m) : Fin m ≃ S.val :=
  (Fintype.equivFinOfCardEq (by simp [S.property])).symm

private noncomputable def rowSite {m : ℕ} (S : BalancedCut m) : Fin m ≃ ↥S.valᶜ :=
  (Fintype.equivFinOfCardEq (by simp [S.property]; omega)).symm

/-- The m² cross-edges occupy independently specifiable coordinates. -/
noncomputable def balancedEdgeSlots {m : ℕ} (S : BalancedCut m) :
    (Fin m × Fin m) ↪ (Fin (2 * m) × Fin (2 * m)) where
  toFun ij := edgeSlot (rowSite S ij.1) (colSite S ij.2)
  inj' := by
    rintro ⟨i,j⟩ ⟨k,l⟩ h
    rcases edgeSlot_eq h with ⟨hi,hj⟩ | ⟨hi,_⟩
    · exact Prod.ext ((rowSite S).injective (Subtype.ext hi))
        ((colSite S).injective (Subtype.ext hj))
    · exact False.elim ((Finset.mem_compl.mp (rowSite S i).property)
        (hi ▸ (colSite S l).property))

/-- Lift a binary edge assignment to a symmetric phase matrix. Diagonal entries
are ignored by the strictly upper triangular phase convention. -/
def edgePhase {n : ℕ} (f : Fin n × Fin n → ZMod 2) (i j : Fin n) : ZMod 2 :=
  f (edgeSlot i j)

theorem balancedEdgeSlots_rank {m : ℕ} (f : Fin (2 * m) × Fin (2 * m) → ZMod 2)
    (S : BalancedCut m) :
    (crossingAdjacency (edgePhase f) S.val).rank =
      (Matrix.of (fun i j => f (balancedEdgeSlots S (i,j)))).rank := by
  rw [← Matrix.rank_submatrix (crossingAdjacency (edgePhase f) S.val) (rowSite S) (colSite S)]
  congr 1
  ext i j
  apply crossingAdjacency_apply_of_symmetric
  intro a b
  exact congrArg f (edgeSlot_comm a b)

theorem card_balancedCuts_le (m : ℕ) : Fintype.card (BalancedCut m) ≤ 2 ^ (2 * m) := by
  simpa using Fintype.card_subtype_le (fun S : Finset (Fin (2 * m)) => S.card = m)

/-- A single graph works at *every* bisection simultaneously. This gives a
width obstruction even when the tensor network may choose the site ordering. -/
theorem exists_graph_all_balanced_cuts {m r : ℕ} (hr : r ≤ m) (h : 2 * m + 2 < (m - r) ^ 2) :
    ∃ Q : Fin (2 * m) → Fin (2 * m) → ZMod 2, ∀ S : BalancedCut m,
      2 ^ (r + 1) ≤ (bipartitionMatrix S.val (quadraticPhaseTransformer Q).eval).rank ∧
      2 ^ (r + 1) ≤ (bipartitionMatrix S.val (quadraticPhaseLinearTransformer Q).eval).rank := by
  have hcount : 4 * Fintype.card (BalancedCut m) < 2 ^ ((m - r) ^ 2) := by
    calc
      _ ≤ 4 * 2 ^ (2 * m) := Nat.mul_le_mul_left _ (card_balancedCuts_le m)
      _ = 2 ^ (2 * m + 2) := by rw [pow_add]; ring
      _ < _ := Nat.pow_lt_pow_right (by decide) h
  obtain ⟨f, hf⟩ := exists_binary_robust_blocks_of_frame (Nat.sub_le m r) balancedEdgeSlots hcount
  rw [Nat.sub_sub_self hr] at hf
  refine ⟨edgePhase f, fun S => ?_⟩
  rw [quadraticPhaseTransformer_cutRank, quadraticPhaseLinearTransformer_cutRank,
    balancedEdgeSlots_rank]
  have hpow := Nat.pow_le_pow_right (by decide : 0 < 2) (hf S)
  exact ⟨hpow, hpow⟩

end RigorousNN.Autoregressive
