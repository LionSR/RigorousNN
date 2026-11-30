/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
import Mathlib.LinearAlgebra.Matrix.Notation
import Mathlib.Tactic.FinCases
import RigorousNN.Autoregressive.TensorialRNN
import RigorousNN.RBM.NodalStructure

/-!
# A bond-dimension-three matrix product state outside small RBMs

`rbm_volumeLaw_exceeds_mps` exhibits a linear-size RBM that no matrix product
state of subexponential bond dimension represents. This file proves the
converse direction. Pair the sites of a chain of `2 L` qubits as
`(0, 1), (2, 3), …` and consider

`pairCat L v = 1 - (-1)^(∑ r, v_{2r} v_{2r+1})`,

the superposition of `|+⟩^{2L}` and a product of `L` nearest-neighbour
controlled-`Z` pairs. A three-dimensional recurrent state carries the constant
branch, the accumulated sign, and the sign conditioned on the previous bit, so
`pairCat L` is an open-boundary matrix product state of bond dimension three
(equivalently a linear tensorial RNN with three hidden units).

Restricted Boltzmann machines are invariant under permutations of the visible
units. Reordering the sites turns `pairCat L` into the half-chain superposition
of `RigorousNN.RBM.rbm_superposition_not_rbm`, whose node set forces
`2 ^ L ≤ 4 * m ^ 2` hidden units. The two classes are therefore incomparable
for exact representation.

## Main results

* `BinaryRBM.eval_reindex` — permuting visible units.
* `pairCat_openMPS` — the bond-dimension-three matrix product state.
* `pairCat_not_rbm` — the hidden-unit lower bound.
* `openMPS_exceeds_rbm`, `linearTensorialRNN_exceeds_rbm` — the separations.
-/

open scoped BigOperators Matrix

namespace RigorousNN
namespace RBM

open RigorousNN.Autoregressive

/-! ### Permuting the visible units of an RBM -/

/-- Relabel the visible units of an RBM by a permutation. -/
def BinaryRBM.reindex {n m : ℕ} (rbm : BinaryRBM n m) (π : Equiv.Perm (Fin n)) :
    BinaryRBM n m where
  scale := rbm.scale
  visBias := fun i => rbm.visBias (π i)
  hidBias := rbm.hidBias
  weights := fun j i => rbm.weights j (π i)

/-- Relabelling the visible units relabels the configuration. -/
theorem BinaryRBM.eval_reindex {n m : ℕ} (rbm : BinaryRBM n m) (π : Equiv.Perm (Fin n))
    (v : Fin n → Fin 2) :
    (rbm.reindex π).eval v = rbm.eval (fun i => v (π.symm i)) := by
  rw [BinaryRBM.eval_eq_prod, BinaryRBM.eval_eq_prod]
  have hvis : ∑ i, (rbm.reindex π).visBias i * bitVal (v i) =
      ∑ i, rbm.visBias i * bitVal (v (π.symm i)) := by
    rw [← Equiv.sum_comp π (fun i => rbm.visBias i * bitVal (v (π.symm i)))]
    simp [BinaryRBM.reindex]
  have htheta : ∀ j, (rbm.reindex π).theta v j = rbm.theta (fun i => v (π.symm i)) j := by
    intro j
    unfold BinaryRBM.theta
    rw [← Equiv.sum_comp π (fun i => rbm.weights j i * bitVal (v (π.symm i)))]
    simp [BinaryRBM.reindex]
  simp only [hvis, htheta]
  rfl

/-! ### The interleaved superposition -/

/-- The site permutation sending `r ↦ 2 r` and `L + r ↦ 2 r + 1`. -/
def interleave (L : ℕ) : Equiv.Perm (Fin (2 * L)) where
  toFun i := if h : i.val < L then ⟨2 * i.val, by omega⟩ else ⟨2 * (i.val - L) + 1, by omega⟩
  invFun j := if j.val % 2 = 0 then ⟨j.val / 2, by omega⟩ else ⟨L + j.val / 2, by omega⟩
  left_inv i := by
    by_cases h : i.val < L
    · ext
      simp [h]
    · ext
      simp only [h, ↓reduceDIte]
      have : (2 * (i.val - L) + 1) % 2 ≠ 0 := by omega
      simp only [this, ↓reduceIte]
      omega
  right_inv j := by
    by_cases h : j.val % 2 = 0
    · ext
      have hlt : j.val / 2 < L := by omega
      simp only [h, ↓reduceIte, hlt, ↓reduceDIte]
      omega
    · ext
      have hlt : ¬ L + j.val / 2 < L := by omega
      simp only [h, ↓reduceIte, hlt, ↓reduceDIte]
      omega

/-- The superposition `|+⟩^{2L} - ∏_r CZ_{2r, 2r+1} |+⟩^{2L}` in the computational
basis, up to normalization. -/
noncomputable def pairCat (L : ℕ) (v : Fin (2 * L) → Fin 2) : ℂ :=
  1 - (-1 : ℂ) ^ (∑ r : Fin L, (v ⟨2 * r.val, by omega⟩ : ℕ) * (v ⟨2 * r.val + 1, by omega⟩ : ℕ))

/-- Reordering sites turns `pairCat L` into the half-chain superposition. -/
theorem pairCat_eq (L : ℕ) (v : Fin (2 * L) → Fin 2) :
    pairCat L v = 1 - (volumeLawRBM L).eval (fun i => v (interleave L i)) := by
  rw [volumeLawRBM_eval, pairCat]
  congr 2
  refine Finset.sum_congr rfl fun r _ => ?_
  have h1 : interleave L ⟨r.val, by omega⟩ = ⟨2 * r.val, by omega⟩ := by
    ext
    simp [interleave, r.isLt]
  have h2 : interleave L ⟨L + r.val, by omega⟩ = ⟨2 * r.val + 1, by omega⟩ := by
    ext
    simp [interleave]
  rw [h1, h2]

/-- **Hidden-unit lower bound.** No RBM with `4 * m ^ 2 < 2 ^ L` hidden units is
proportional to `pairCat L`. -/
theorem pairCat_not_rbm {L m : ℕ} (hm : 4 * m ^ 2 < 2 ^ L) (rbm : BinaryRBM (2 * L) m)
    (c : ℂ) (hc : c ≠ 0) :
    ∃ v : Fin (2 * L) → Fin 2, rbm.eval v ≠ c * pairCat L v := by
  obtain ⟨w, hw⟩ := rbm_superposition_not_rbm hm (rbm.reindex (interleave L)) c hc
  refine ⟨fun i => w ((interleave L).symm i), fun h => hw ?_⟩
  rw [BinaryRBM.eval_reindex, h, pairCat_eq, BinaryRBM.eval_one]
  simp

/-! ### A matrix product state of bond dimension three -/

/-- Transfer matrices of the bond-dimension-three matrix product state. -/
noncomputable def pairCatTensor (k : ℕ) (b : Fin 2) : Matrix (Fin 3) (Fin 3) ℂ :=
  if k % 2 = 0 then
    if b = 0 then !![1, 0, 0; 0, 1, 0; 0, 0, 0] else !![1, 0, 0; 0, 0, 1; 0, 0, 0]
  else !![1, 0, 0; 0, 1, 0; 0, (-1 : ℂ) ^ (b : ℕ), 0]

/-- The bond-dimension-three open-boundary matrix product state of `pairCat L`. -/
noncomputable def pairCatMPS (L : ℕ) : OpenMPS (2 * L) 3 where
  leftVec := ![1, 1, 0]
  tensors := fun k b => pairCatTensor k.val b
  rightVec := ![1, -1, 0]

/-- Total extension of a configuration to natural-number site labels. -/
private def bitAt {n : ℕ} (v : Fin n → Fin 2) (i : ℕ) : ℕ :=
  if h : i < n then (v ⟨i, h⟩ : ℕ) else 0

private lemma bitAt_of_lt {n : ℕ} (v : Fin n → Fin 2) {i : ℕ} (h : i < n) :
    bitAt v i = (v ⟨i, h⟩ : ℕ) := by
  simp [bitAt, h]

private lemma pairCatMPS_prefixVec (L : ℕ) (v : Fin (2 * L) → Fin 2) :
    ∀ (r k : ℕ) (hk : k ≤ 2 * L), k = 2 * r →
      (pairCatMPS L).prefixVec v k hk =
        ![1, (-1 : ℂ) ^ (∑ q ∈ Finset.range r, bitAt v (2 * q) * bitAt v (2 * q + 1)), 0] := by
  intro r
  induction r with
  | zero =>
    intro k hk hk0
    subst hk0
    simp [OpenMPS.prefixVec, pairCatMPS]
  | succ r ih =>
    intro k hk hkr
    obtain rfl : k = 2 * r + 1 + 1 := by omega
    have h0 : 2 * r < 2 * L := by omega
    have h1 : 2 * r + 1 < 2 * L := by omega
    rw [OpenMPS.prefixVec, OpenMPS.prefixVec, ih (2 * r) (by omega) rfl, Finset.sum_range_succ,
      bitAt_of_lt v h0, bitAt_of_lt v h1]
    have he : (2 * r) % 2 = 0 := by omega
    have ho : (2 * r + 1) % 2 ≠ 0 := by omega
    simp only [pairCatMPS, pairCatTensor, he, ho, ↓reduceIte, pow_add]
    generalize (-1 : ℂ) ^ (∑ q ∈ Finset.range r, bitAt v (2 * q) * bitAt v (2 * q + 1)) = s
    generalize v ⟨2 * r, h0⟩ = a
    generalize v ⟨2 * r + 1, h1⟩ = b
    fin_cases a <;> fin_cases b <;> ext i <;> fin_cases i <;>
      simp [Matrix.vecMul, dotProduct, Fin.sum_univ_three]

/-- **`pairCat L` is a matrix product state of bond dimension three.** -/
theorem pairCatMPS_eval (L : ℕ) : (pairCatMPS L).eval = pairCat L := by
  funext v
  rw [OpenMPS.eval, pairCatMPS_prefixVec L v L (2 * L) le_rfl rfl, pairCat]
  have hsum : ∑ q ∈ Finset.range L, bitAt v (2 * q) * bitAt v (2 * q + 1) =
      ∑ r : Fin L, (v ⟨2 * r.val, by omega⟩ : ℕ) * (v ⟨2 * r.val + 1, by omega⟩ : ℕ) := by
    rw [← Fin.sum_univ_eq_sum_range (fun q => bitAt v (2 * q) * bitAt v (2 * q + 1)) L]
    refine Finset.sum_congr rfl fun r _ => ?_
    rw [bitAt_of_lt v (by omega : 2 * r.val < 2 * L),
      bitAt_of_lt v (by omega : 2 * r.val + 1 < 2 * L)]
  rw [hsum]
  simp [pairCatMPS, dotProduct, Fin.sum_univ_three]
  ring

/-- `pairCat L` is an open-boundary matrix product state of bond dimension three. -/
theorem pairCat_openMPS (L : ℕ) : ∃ M : OpenMPS (2 * L) 3, M.eval = pairCat L :=
  ⟨pairCatMPS L, pairCatMPS_eval L⟩

/-- **A bond-dimension-three MPS outside every small RBM.** For every `L` there
is an open-boundary matrix product state on `2 L` qubits of bond dimension
three to which no RBM with `4 * m ^ 2 < 2 ^ L` hidden units is proportional.
Together with `rbm_volumeLaw_exceeds_mps` this makes restricted Boltzmann
machines and matrix product states incomparable for exact representation. -/
theorem openMPS_exceeds_rbm (L : ℕ) :
    ∃ M : OpenMPS (2 * L) 3, ∀ m : ℕ, 4 * m ^ 2 < 2 ^ L →
      ∀ (rbm : BinaryRBM (2 * L) m) (c : ℂ), c ≠ 0 →
        ∃ v : Fin (2 * L) → Fin 2, rbm.eval v ≠ c * M.eval v := by
  refine ⟨pairCatMPS L, fun m hm rbm c hc => ?_⟩
  rw [pairCatMPS_eval]
  exact pairCat_not_rbm hm rbm c hc

/-- The same separation for linear tensorial recurrent networks with three
hidden units. -/
theorem linearTensorialRNN_exceeds_rbm (L : ℕ) :
    ∃ R : LinearTensorialRNN (2 * L) 3, ∀ m : ℕ, 4 * m ^ 2 < 2 ^ L →
      ∀ (rbm : BinaryRBM (2 * L) m) (c : ℂ), c ≠ 0 →
        ∃ v : Fin (2 * L) → Fin 2, rbm.eval v ≠ c * R.eval v := by
  obtain ⟨M, hM⟩ := openMPS_exceeds_rbm L
  refine ⟨openMPSLinearRNNEquiv (2 * L) 3 M, fun m hm rbm c hc => ?_⟩
  obtain ⟨v, hv⟩ := hM m hm rbm c hc
  exact ⟨v, by rwa [openMPSLinearRNNEquiv_eval]⟩

end RBM
end RigorousNN
