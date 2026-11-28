/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
import RigorousNN.RBM.Defs

/-!
# Entangled Plaquette States and short-range RBMs

Following Glasser, Pancotti, August, Rodríguez, and Cirac (PRX 2018,
`arXiv:1710.04045`), this file defines Entangled Plaquette States (EPS) and
proves that every short-range spin RBM is realized identically as an EPS on its
coupling plaquettes (both for zero visible bias and for general visible biases
and global scale).
-/

open scoped BigOperators

namespace RigorousNN
namespace SBS

open RigorousNN.RBM

/-- An Entangled Plaquette State (EPS) on `n` qubits with `P` plaquettes:
each plaquette `p` covers a subset `plaquette p ⊆ Fin n` and assigns a complex
amplitude to every local spin configuration on `plaquette p`. -/
structure EntangledPlaquetteState (n P : ℕ) where
  plaquette : Fin P → Finset (Fin n)
  coeff : (p : Fin P) → ({i : Fin n // i ∈ plaquette p} → Fin 2) → ℂ

/-- Evaluate an Entangled Plaquette State by multiplying its plaquette tensors. -/
def EntangledPlaquetteState.eval {n P : ℕ} (eps : EntangledPlaquetteState n P)
    (v : Fin n → Fin 2) : ℂ :=
  ∏ p : Fin P, eps.coeff p (fun i => v i.1)

/-- **Short-range RBMs are Entangled Plaquette States** (Glasser et al. 2018):
every spin RBM with zero global scale and zero visible bias whose `j`-th hidden
unit couples only to spins in `S j` is realized identically as an EPS with
plaquettes `S`. -/
theorem shortRangeRBM_is_eps {n m : ℕ} (rbm : SpinRBM n m) (S : Fin m → Finset (Fin n))
    (hsupp : ∀ j i, i ∉ S j → rbm.weights j i = 0)
    (hscale : rbm.scale = 0) (hvis : rbm.visBias = 0) :
    ∃ eps : EntangledPlaquetteState n m,
      eps.plaquette = S ∧ ∀ v : Fin n → Fin 2, eps.eval v = rbm.eval v := by
  let eps : EntangledPlaquetteState n m :=
    { plaquette := S
      coeff := fun j f =>
        2 * Complex.cosh
          (rbm.hidBias j + ∑ i : {i : Fin n // i ∈ S j}, rbm.weights j i.1 * spinVal (f i)) }
  refine ⟨eps, rfl, fun v => ?_⟩
  rw [SpinRBM.eval_eq_prod]
  simp only [hscale, hvis, Pi.zero_apply, zero_mul, Finset.sum_const_zero, add_zero,
    Complex.exp_zero, one_mul, EntangledPlaquetteState.eval, eps]
  refine Finset.prod_congr rfl fun j _ => ?_
  congr 2
  unfold SpinRBM.theta
  congr 1
  have hsub : ∑ i : Fin n, rbm.weights j i * spinVal (v i) =
      ∑ i ∈ S j, rbm.weights j i * spinVal (v i) := by
    symm
    refine Finset.sum_subset (Finset.subset_univ (S j)) fun i _ hi => ?_
    rw [hsupp j i hi, zero_mul]
  rw [hsub, ← Finset.sum_coe_sort (S j) (fun i => rbm.weights j i * spinVal (v i))]

/-- General short-range RBM with arbitrary global scale and visible biases:
realized identically as an EPS with `m` coupling plaquettes `S`, `n` single-site
plaquettes `{i}`, and `1` empty plaquette carrying the global scale. -/
theorem shortRangeRBM_withBias_is_eps {n m : ℕ} (rbm : SpinRBM n m)
    (S : Fin m → Finset (Fin n))
    (hsupp : ∀ j i, i ∉ S j → rbm.weights j i = 0) :
    ∃ eps : EntangledPlaquetteState n (m + n + 1),
      (∀ j : Fin m, eps.plaquette (Fin.castAdd n j).castSucc = S j) ∧
      (∀ i : Fin n, eps.plaquette (Fin.natAdd m i).castSucc = {i}) ∧
      eps.plaquette (Fin.last (m + n)) = ∅ ∧
      ∀ v : Fin n → Fin 2, eps.eval v = rbm.eval v := by
  let plaq : Fin (m + n + 1) → Finset (Fin n) :=
    Fin.lastCases ∅ (Fin.addCases S (fun i => {i}))
  have hplaq_left : ∀ j : Fin m, plaq (Fin.castAdd n j).castSucc = S j := fun j => by
    simp only [plaq, Fin.lastCases_castSucc, Fin.addCases_left]
  have hplaq_right : ∀ i : Fin n, plaq (Fin.natAdd m i).castSucc = {i} := fun i => by
    simp only [plaq, Fin.lastCases_castSucc, Fin.addCases_right]
  let coeffFn : (p : Fin (m + n + 1)) → ({i : Fin n // i ∈ plaq p} → Fin 2) → ℂ :=
    Fin.lastCases
      (fun _ => Complex.exp rbm.scale)
      (Fin.addCases
        (fun j f =>
          2 * Complex.cosh
            (rbm.hidBias j +
              ∑ i : {i : Fin n // i ∈ plaq (Fin.castAdd n j).castSucc},
                rbm.weights j i.1 * spinVal (f i)))
        (fun i f =>
          Complex.exp
            (rbm.visBias i *
              spinVal (f ⟨i, by rw [hplaq_right i]; exact Finset.mem_singleton_self i⟩))))
  let eps : EntangledPlaquetteState n (m + n + 1) :=
    { plaquette := plaq
      coeff := coeffFn }
  refine ⟨eps, hplaq_left, hplaq_right, by simp [eps, plaq], fun v => ?_⟩
  rw [SpinRBM.eval_eq_prod]
  unfold EntangledPlaquetteState.eval
  rw [Fin.prod_univ_castSucc, Fin.prod_univ_add]
  have hlast : eps.coeff (Fin.last (m + n)) (fun i => v i.1) = Complex.exp rbm.scale := by
    simp [eps, coeffFn]
  have hmid : (∏ j : Fin m, eps.coeff (Fin.castAdd n j).castSucc (fun i => v i.1)) =
      ∏ j : Fin m, (2 * Complex.cosh (rbm.theta v j)) := by
    refine Finset.prod_congr rfl fun j _ => ?_
    simp only [eps, coeffFn, Fin.lastCases_castSucc, Fin.addCases_left]
    congr 2
    unfold SpinRBM.theta
    congr 1
    have hsub : ∑ i : Fin n, rbm.weights j i * spinVal (v i) =
        ∑ i ∈ S j, rbm.weights j i * spinVal (v i) := by
      symm
      refine Finset.sum_subset (Finset.subset_univ (S j)) fun i _ hi => ?_
      rw [hsupp j i hi, zero_mul]
    rw [hsub, ← hplaq_left j, ← Finset.sum_coe_sort (plaq (Fin.castAdd n j).castSucc)
      (fun i => rbm.weights j i * spinVal (v i))]
  have hvisProd : (∏ i : Fin n, eps.coeff (Fin.natAdd m i).castSucc (fun k => v k.1)) =
      Complex.exp (∑ i : Fin n, rbm.visBias i * spinVal (v i)) := by
    rw [Complex.exp_sum]
    refine Finset.prod_congr rfl fun i _ => ?_
    simp only [eps, coeffFn, Fin.lastCases_castSucc, Fin.addCases_right]
  rw [hlast, hmid, hvisProd, Complex.exp_add]
  ring

end SBS
end RigorousNN
