/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
import RigorousNN.NTC.TensorContraction

/-!
# Volume-Law States and Projected Entangled Pair States

Corollary 4 of Sharir, Shashua, and Carleo (2022, `arXiv:2103.10293`) states that some states with
an efficient neural network are not represented efficiently by matrix product states nor by PEPS.
`softplus_nqs_volumeLaw_beats_mps` in `TensorContraction` contains the network and the bound for
matrix product states. This file contains the bound for PEPS. The state of
`RigorousNN.RBM.volumeLawRBM` is placed on a `2a × b` lattice such that the two halves of the
lattice are maximally entangled. The Schmidt rank `2 ^ (a b)` is at most `D ^ b` for a PEPS of bond
dimension `D`, so `D ≥ 2 ^ a` (`volumeLaw_beats_peps`).
-/

open RigorousNN.RBM RigorousNN.Autoregressive

namespace RigorousNN
namespace NTC

/-- The numbering of the sites of a `2a × b` lattice column by column. -/
def columnOrder (a b : ℕ) : Fin (2 * (a * b)) ≃ Fin (2 * a) × Fin b :=
  (finCongr (mul_assoc 2 a b).symm).trans finProdFinEquiv.symm

lemma columnOrder_symm_val {a b : ℕ} (p : Fin (2 * a) × Fin b) :
    ((columnOrder a b).symm p : ℕ) = p.2 + b * p.1 := rfl

/-- The first half of the sites is the left half of the lattice. -/
lemma mem_leftHalf_iff {a b : ℕ} (i : Fin (2 * (a * b))) :
    i ∈ leftHalf (a * b) ↔ columnOrder a b i ∈ verticalCut2D (2 * a) b a := by
  obtain ⟨p, rfl⟩ := (columnOrder a b).symm.surjective i
  have h2 := p.2.2
  simp only [leftHalf, verticalCut2D, Finset.mem_filter, Finset.mem_univ, true_and,
    Equiv.apply_symm_apply, columnOrder_symm_val]
  constructor
  · intro h
    by_contra! h'
    have := Nat.mul_le_mul_left b h'
    rw [mul_comm a b] at h
    omega
  · intro h
    have := Nat.mul_le_mul_left b (Nat.succ_le_of_lt h)
    rw [Nat.mul_succ] at this
    rw [mul_comm a b]
    omega

/-- **Volume-law states need PEPS of exponential bond dimension** (Sharir, Shashua, and Carleo 2022,
Corollary 4). On the `2a × b` lattice no PEPS of bond dimension `D < 2 ^ a` represents the state of
`volumeLawRBM (a * b)`, even up to a scalar. That state has the network of
`softplus_nqs_volumeLaw_beats_mps` with `a b` neurons. -/
theorem volumeLaw_beats_peps {a b D : ℕ} (hb : 0 < b) (hD : D < 2 ^ a)
    (net : TensorialRNN2D (2 * a) b D) (c : ℂ) : ∃ v : Fin (2 * a) × Fin b → Fin 2,
      (volumeLawRBM (a * b)).eval (v ∘ columnOrder a b) ≠ c * net.eval v := by
  by_contra! h
  let f : leftHalf (a * b) ≃ verticalCut2D (2 * a) b a :=
    (columnOrder a b).subtypeEquiv mem_leftHalf_iff
  let g : ↥(leftHalf (a * b))ᶜ ≃ ↥(verticalCut2D (2 * a) b a)ᶜ :=
    (columnOrder a b).subtypeEquiv fun i => by
      rw [Finset.mem_compl, Finset.mem_compl, mem_leftHalf_iff]
  have hmat : bipartitionMatrix (leftHalf (a * b)) (volumeLawRBM (a * b)).eval =
      c • (bipartitionMatrix2D a net.eval).submatrix (f.arrowCongr (Equiv.refl _))
        (g.arrowCongr (Equiv.refl _)) := by
    ext vA vB
    simp only [Matrix.smul_apply, Matrix.submatrix_apply, bipartitionMatrix, bipartitionMatrix2D,
      smul_eq_mul]
    rw [← h]
    congr 1
    funext i
    by_cases hi : i ∈ leftHalf (a * b)
    · have hi' := (mem_leftHalf_iff i).1 hi
      simp only [joinConfig, joinConfig2D, Function.comp_apply, dite_eq_left hi, dite_eq_left hi']
      exact congrArg vA (f.symm_apply_apply ⟨i, hi⟩).symm
    · have hi' := mt (mem_leftHalf_iff i).2 hi
      simp only [joinConfig, joinConfig2D, Function.comp_apply, dite_eq_right hi, dite_eq_right hi']
      exact congrArg vB (g.symm_apply_apply ⟨i, Finset.mem_compl.2 hi⟩).symm
  have h1 : 2 ^ (a * b) ≤ D ^ b := by
    rw [← rbm_volumeLaw_schmidtRank, hmat]
    refine le_trans ?_ (tensorialRNN2D_areaLaw_schmidtRank_le net a (by omega))
    rcases eq_or_ne c 0 with rfl | hc
    · simp
    · rw [Matrix.rank_smul_of_mem_nonZeroDivisors _ (mem_nonZeroDivisors_of_ne_zero hc),
        Matrix.rank_submatrix]
  rw [pow_mul] at h1
  exact (Nat.pow_lt_pow_left hD hb.ne').not_ge h1

end NTC
end RigorousNN
