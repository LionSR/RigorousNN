/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
import RigorousNN.Autoregressive.TensorialRNN
import TNLean.MPS.Tensor.VaryingBond.MinimalCutRepresentation

/-!
# Exact memory of an ordered linear tensorial RNN

The maximum Schmidt rank over the prefix cuts is the least hidden dimension
of a site-dependent linear tensorial RNN realizing a given state. We transport
TNLean's cut-basis construction to the square transition matrices and
boundary vectors of `OpenMPS`. Endpoint cuts include the empty chain, and the
zero tensor can have dimension zero.
-/

namespace RigorousNN.Autoregressive

open RigorousNN.RBM Matrix
open scoped BigOperators Matrix

/-- Relating complement configurations indexed by finset membership and by a
negated membership predicate. -/
private def complBits {n : ℕ} (S : Finset (Fin n)) :
    (↥Sᶜ → Fin 2) ≃ ManyBody.ComplConfig (fun _ => Fin 2) S where
  toFun b i := b ⟨i, Finset.mem_compl.mpr i.2⟩
  invFun b i := b ⟨i, Finset.mem_compl.mp i.2⟩
  left_inv _ := rfl
  right_inv _ := rfl

/-- The repository's bipartition matrix and QICLean's many-body cut matrix
compute the same rank, including at empty and full cuts. -/
theorem rank_bipartitionMatrix_eq_cutRank {n : ℕ} (S : Finset (Fin n)) (ψ : (Fin n → Fin 2) → ℂ) :
    (bipartitionMatrix S ψ).rank = ManyBody.cutRank S ψ := by
  classical
  have heq : bipartitionMatrix S ψ =
      (ManyBody.cutMatrix S ψ).submatrix (Equiv.refl _) (complBits S) := by
    ext a b
    rfl
  rw [heq, Matrix.rank_submatrix, ManyBody.cutRank]

private theorem prefixCut_eq_interval (n k : ℕ) :
    prefixCut n k = ManyBody.interval n 0 k := by ext; simp [prefixCut, ManyBody.interval]

/-- The sequential row-vector evaluator contracts the same ordered product as
TNLean's matrix-chain evaluator. -/
theorem OpenMPS.prefixVec_eq_product {n D : ℕ} (M : OpenMPS n D) (v : Fin n → Fin 2)
    (k : ℕ) (hk : k ≤ n) :
    M.prefixVec v k hk =
      M.leftVec ᵥ* Fin.prod (fun j : Fin k =>
        M.tensors (Fin.castLE hk j) (v (Fin.castLE hk j))) := by
  induction k with
  | zero => simp [OpenMPS.prefixVec]
  | succ k ih =>
    rw [OpenMPS.prefixVec, ih, Fin.prod_succ', Matrix.vecMul_vecMul]
    rfl

private theorem eval_entryMPS {n D : ℕ} (T : MPSChainTensor 2 D n) (i j : Fin D)
    (v : Fin n → Fin 2) :
    (OpenMPS.mk (Pi.single i 1) T (Pi.single j 1)).eval v = MPSChainTensor.eval T v i j := by
  simp [OpenMPS.eval, OpenMPS.prefixVec_eq_product, MPSChainTensor.eval,
    Matrix.single_vecMul, dotProduct_single]

/-- The maximum includes the endpoint cuts, so every nonzero state requires
at least one hidden coordinate. -/
noncomputable def prefixRank {n : ℕ} (ψ : (Fin n → Fin 2) → ℂ) : ℕ :=
  Finset.univ.sup fun k : Fin (n + 1) => (bipartitionMatrix (prefixCut n k) ψ).rank

/-- Exact criterion for square site-dependent transition matrices, without
exceptions for zero states, zero width, or the chain of length zero. -/
theorem openMPS_iff_prefixRank_le {n D : ℕ} (ψ : (Fin n → Fin 2) → ℂ) :
    (∃ M : OpenMPS n D, M.eval = ψ) ↔ prefixRank ψ ≤ D := by
  classical
  constructor
  · rintro ⟨M, rfl⟩
    exact Finset.sup_le (fun k _ => openMPS_schmidtRank_le M k)
  · intro hbound
    by_cases hψ : ψ = 0
    · subst ψ
      let M : OpenMPS n D := ⟨0, fun _ _ => 0, 0⟩
      exact ⟨M, funext fun v => by simp [M, OpenMPS.eval]⟩
    have hcut (k : ℕ) (hk : k ≤ n) : ManyBody.cutRank (ManyBody.interval n 0 k) ψ ≤ D := by
      have h := Finset.le_sup (s := Finset.univ) (f := fun k : Fin (n + 1) =>
        (bipartitionMatrix (prefixCut n k) ψ).rank) (Finset.mem_univ (⟨k, by omega⟩ : Fin (n+1)))
      simpa only [rank_bipartitionMatrix_eq_cutRank, prefixCut_eq_interval]
        using h.trans hbound
    have hD : 0 < D := (ManyBody.cutRank_pos (D := ManyBody.interval n 0 0) hψ).trans_le
      (hcut 0 (Nat.zero_le _))
    by_cases hn : 0 < n
    · obtain ⟨B, hB0, hBn⟩ := MPSPreparation.exists_cutBasisFamily_with_endpoints ψ hψ hn
      let T := MPSPreparation.cutPrefixChain ψ B D n
      let i : Fin D := ⟨0, hD⟩
      refine ⟨⟨Pi.single i 1, T, Pi.single i 1⟩, funext fun v => ?_⟩
      rw [eval_entryMPS]
      exact MPSPreparation.cutPrefixChain_eval_entry ψ hψ B hB0 hBn hcut v hD
    · obtain rfl : n = 0 := by omega
      let i : Fin D := ⟨0, hD⟩
      refine ⟨⟨Pi.single i 1, Fin.elim0, fun _ => ψ Fin.elim0⟩, funext fun v => ?_⟩
      simp [OpenMPS.eval, OpenMPS.prefixVec, single_dotProduct, Subsingleton.elim v Fin.elim0]

/-- The minimum hidden dimension for an exact linear tensorial RNN equals
the maximum prefix Schmidt rank. -/
theorem linearTensorialRNN_iff_prefixRank_le {n D : ℕ} (ψ : (Fin n → Fin 2) → ℂ) :
    (∃ R : LinearTensorialRNN n D, R.eval = ψ) ↔ prefixRank ψ ≤ D := by
  simpa only [funext_iff] using
    (openMPS_iff_linearTensorialRNN (D := D) ψ).symm.trans
      (by simpa only [funext_iff] using openMPS_iff_prefixRank_le (D := D) ψ)

/-- The site at position `j` in the input stream carries physical label `π j`. -/
def inSiteOrder {n : ℕ} (π : Equiv.Perm (Fin n)) (ψ : (Fin n → Fin 2) → ℂ)
    (v : Fin n → Fin 2) : ℂ := ψ (fun i => v (π.symm i))

/-- Reordering sites reindexes the rows and columns of the physical cut. -/
theorem rank_bipartitionMatrix_inSiteOrder {n : ℕ} (π : Equiv.Perm (Fin n))
    (S : Finset (Fin n)) (ψ : (Fin n → Fin 2) → ℂ) :
    (bipartitionMatrix S (inSiteOrder π ψ)).rank =
      (bipartitionMatrix (S.map π.toEmbedding) ψ).rank := by
  classical
  let T := S.map π.toEmbedding
  have hS (i : Fin n) : i ∈ S ↔ π i ∈ T := by simp [T]
  let ei : ↥S ≃ ↥T := π.subtypeEquiv hS
  let ej : ↥Sᶜ ≃ ↥Tᶜ := π.subtypeEquiv fun i => by simp only [Finset.mem_compl, hS]
  let el := ei.arrowCongr (Equiv.refl (Fin 2))
  let er := ej.arrowCongr (Equiv.refl (Fin 2))
  have heq : bipartitionMatrix S (inSiteOrder π ψ) =
      (bipartitionMatrix T ψ).submatrix el er := by
    ext a b
    change ψ (fun i => joinConfig S a b (π.symm i)) = ψ (joinConfig T (el a) (er b))
    congr 1
    ext i
    by_cases hi : i ∈ T
    · have hpre : π.symm i ∈ S := Finset.mem_map_equiv.mp hi
      simp only [joinConfig, hpre, hi, ↓reduceDIte]
      rfl
    · have hpre : π.symm i ∉ S := fun h => hi (Finset.mem_map_equiv.mpr h)
      simp only [joinConfig, hpre, hi, ↓reduceDIte]
      rfl
  rw [heq, Matrix.rank_submatrix]

/-- Maximum cut rank along a specified permutation of the physical labels. -/
noncomputable def orderWidth {n : ℕ} (π : Equiv.Perm (Fin n)) (ψ : (Fin n → Fin 2) → ℂ) : ℕ :=
  Finset.univ.sup fun k : Fin (n + 1) =>
    (bipartitionMatrix ((prefixCut n k).map π.toEmbedding) ψ).rank

theorem prefixRank_inSiteOrder {n : ℕ} (π : Equiv.Perm (Fin n)) (ψ : (Fin n → Fin 2) → ℂ) :
    prefixRank (inSiteOrder π ψ) = orderWidth π ψ := by
  unfold prefixRank orderWidth
  simp_rw [rank_bipartitionMatrix_inSiteOrder]

/-- The physical Schmidt ranks of reordered prefixes determine the minimum
memory for that prescribed input order. -/
theorem linearTensorialRNN_iff_orderWidth_le {n D : ℕ} (π : Equiv.Perm (Fin n))
    (ψ : (Fin n → Fin 2) → ℂ) :
    (∃ R : LinearTensorialRNN n D, R.eval = inSiteOrder π ψ) ↔ orderWidth π ψ ≤ D := by
  rw [linearTensorialRNN_iff_prefixRank_le, prefixRank_inSiteOrder]

/-- Optimizing the site order gives the minimum, over permutations, of the
maximum prefix cut rank. Both minima are attained. -/
theorem exists_order_linearTensorialRNN_iff {n D : ℕ} (ψ : (Fin n → Fin 2) → ℂ) :
    (∃ (π : Equiv.Perm (Fin n)) (R : LinearTensorialRNN n D), R.eval = inSiteOrder π ψ) ↔
      Finset.univ.inf' Finset.univ_nonempty (fun π => orderWidth π ψ) ≤ D := by
  simp only [Finset.inf'_le_iff, Finset.mem_univ, true_and]
  exact exists_congr fun π => linearTensorialRNN_iff_orderWidth_le π ψ

end RigorousNN.Autoregressive
