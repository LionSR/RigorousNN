/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
import Mathlib.Algebra.BigOperators.Fin
import Mathlib.Logic.Equiv.Fin.Basic
import RigorousNN.DBM.TensorNetworks
import RigorousNN.RBM.NodalStructure

/-!
# An unconditional exponential separation between one and two hidden layers

The superposition `|+⟩^{2L} - |ψ_L⟩`, where `ψ_L = volumeLawRBM L` is the product
of `L` controlled-`Z` pairs, has amplitude `1 - (-1)^(∑ r, v_r v_{L+r})`. A single
deep bit `d` selects one of the two branches, so the state is a factor graph
with one latent bit and `L + 1` three-port tensors. The factor-graph-to-DBM
theorem turns it into a two-hidden-layer Boltzmann machine with `32 (L + 1)`
hidden and `L + 2` deep units.

By `rbm_superposition_not_rbm`, a restricted Boltzmann machine with one hidden
layer needs `m` hidden units with `2 ^ L ≤ 4 m ^ 2` to represent the same state
up to a nonzero scalar. Both statements are exact and place no restriction on
the complex weights. Gao and Duan (Nat. Commun. 2017) separate the two models
under the assumption that the polynomial hierarchy does not collapse.

## Main results

* `superposition_dbm` — the linear-size deep Boltzmann machine.
* `rbm_dbm_exact_separation` — the combined separation statement.
-/

open scoped BigOperators

namespace RigorousNN
namespace DBM

open RigorousNN.RBM

/-- Ports of the factor graph: tensor `r < L` reads sites `r`, `L + r` and the
latent bit; the last tensor reads only the latent bit. -/
private def catPort (L : ℕ) (u : Fin (L + 1)) : Fin 3 → Fin (2 * L) ⊕ Fin 1 :=
  if h : u.val < L then
    ![Sum.inl ⟨u.val, by omega⟩, Sum.inl ⟨L + u.val, by omega⟩, Sum.inr 0]
  else fun _ => Sum.inr 0

/-- Local tensors: a controlled sign on the branch `d = 1`, and the relative
sign `(-1)^d` of the two branches. -/
private def catTensor (L : ℕ) (u : Fin (L + 1)) (x : Fin 3 → Fin 2) : ℂ :=
  if u.val < L then
    if x 2 = 0 then 1 else (-1 : ℂ) ^ ((x 0 : ℕ) * (x 1 : ℕ))
  else (-1 : ℂ) ^ (x 0 : ℕ)

/-- Transport a DBM realization along equalities of the layer sizes. -/
private lemma exists_dbm_cast {n a a' b b' : ℕ} (ha : a = a') (hb : b = b')
    {ψ : (Fin n → Fin 2) → ℂ} (h : ∃ dbm : DeepBM n a b, ∀ v, dbm.eval v = ψ v) :
    ∃ dbm : DeepBM n a' b', ∀ v, dbm.eval v = ψ v := by
  subst ha hb
  exact h

/-- **A linear-size deep Boltzmann machine for the superposition.** The state
`|+⟩^{2L} - |ψ_L⟩` is realized identically by a two-hidden-layer DBM with
`32 (L + 1)` hidden units and `L + 2` deep units. -/
theorem superposition_dbm (L : ℕ) :
    ∃ dbm : DeepBM (2 * L) (32 * (L + 1)) (L + 2),
      ∀ v : Fin (2 * L) → Fin 2, dbm.eval v = 1 - (volumeLawRBM L).eval v := by
  have hm : (∑ _u : Fin (L + 1), 4 * 2 ^ 3) = 32 * (L + 1) := by
    simp
    ring
  have hd : 1 + (L + 1) = L + 2 := by omega
  refine exists_dbm_cast hm hd ?_
  obtain ⟨dbm, hdbm⟩ := factorGraph_to_dbm (n := 2 * L) (dLat := 1) (K := L + 1)
    (fun _ => 3) (catPort L) (catTensor L)
  refine ⟨dbm, fun v => ?_⟩
  rw [hdbm, volumeLawRBM_eval]
  have hbranch : ∀ d : Fin 1 → Fin 2,
      ∏ u : Fin (L + 1), catTensor L u (fun p => Sum.elim v d (catPort L u p)) =
        if d 0 = 0 then 1
        else -(-1 : ℂ) ^ (∑ r : Fin L,
          (v ⟨r.val, by omega⟩ : ℕ) * (v ⟨L + r.val, by omega⟩ : ℕ)) := by
    intro d
    rw [Fin.prod_univ_castSucc]
    have hlast : catTensor L (Fin.last L)
        (fun p => Sum.elim v d (catPort L (Fin.last L) p)) = (-1 : ℂ) ^ (d 0 : ℕ) := by
      simp [catTensor, catPort]
    have hbody : ∀ r : Fin L, catTensor L r.castSucc
        (fun p => Sum.elim v d (catPort L r.castSucc p)) =
        if d 0 = 0 then 1
        else (-1 : ℂ) ^ ((v ⟨r.val, by omega⟩ : ℕ) * (v ⟨L + r.val, by omega⟩ : ℕ)) := by
      intro r
      simp [catTensor, catPort, r.isLt]
    rw [hlast, Finset.prod_congr rfl fun r _ => hbody r]
    by_cases h0 : d 0 = 0
    · simp [h0]
    · have h1 : d 0 = 1 := by
        have := (d 0).isLt
        ext
        have hne : (d 0).val ≠ 0 := fun h => h0 (Fin.ext h)
        simp
        omega
      simp [h1, Finset.prod_pow_eq_pow_sum]
  simp_rw [hbranch]
  rw [← (Equiv.funUnique (Fin 1) (Fin 2)).symm.sum_comp, Fin.sum_univ_two]
  simp
  ring

/-- **Unconditional exponential separation between RBM and DBM.** For every `L`
there is a state on `2 L` qubits that a two-hidden-layer Boltzmann machine with
`32 (L + 1)` hidden and `L + 2` deep units realizes identically, while no
restricted Boltzmann machine with `4 m ^ 2 < 2 ^ L` hidden units is proportional
to it. -/
theorem rbm_dbm_exact_separation (L : ℕ) :
    ∃ ψ : (Fin (2 * L) → Fin 2) → ℂ,
      (∃ dbm : DeepBM (2 * L) (32 * (L + 1)) (L + 2), ∀ v, dbm.eval v = ψ v) ∧
      ∀ (m : ℕ), 4 * m ^ 2 < 2 ^ L → ∀ (rbm : BinaryRBM (2 * L) m) (c : ℂ), c ≠ 0 →
        ∃ v, rbm.eval v ≠ c * ψ v := by
  refine ⟨fun v => 1 - (volumeLawRBM L).eval v, superposition_dbm L, ?_⟩
  intro m hm rbm c hc
  obtain ⟨v, hv⟩ := rbm_superposition_not_rbm hm rbm c hc
  exact ⟨v, by simpa using hv⟩

end DBM
end RigorousNN
