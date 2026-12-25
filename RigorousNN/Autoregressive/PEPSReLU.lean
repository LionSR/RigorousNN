/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
import RigorousNN.Autoregressive.MinimalBond
import RigorousNN.Autoregressive.MPSReLU
import QICLean.ManyBody.Sites.Lattice.Square
import TNLean.PEPS.Tensor.Network.IsoTransport
import TNLean.PEPS.Tensor.Region.RegionGroundSpace

/-!
# Projected entangled pair states as deep ReLU networks

The Schmidt rank of a PEPS across a cut is at most the product of the bond dimensions of the edges
that cross it (`peps_schmidtRank_le`). If this product is at most `χ` for all prefixes of an order
of the sites, then the PEPS is a matrix product state of bond dimension `χ` in this order, and so
the real and the imaginary part of its amplitudes are ReLU networks of width `n + 4 χ`
(`peps_exact_relu`). On an `ℓ × W` square lattice a prefix of the sites, numbered along the side of
length `W`, is crossed by at most `W + 1` edges, which gives `χ = D ^ (W + 1)`
(`strip_peps_exact_relu`).
-/

open RigorousNN.NN RigorousNN.RBM TNLean.PEPS
open ManyBody (Edge IsRegionBoundaryEdge squareLatticeGraph)
open scoped BigOperators

namespace RigorousNN.Autoregressive

/-- The Schmidt rank of a PEPS across a cut is at most the product of the bond dimensions of the
crossing edges. -/
theorem peps_schmidtRank_le {n : ℕ} {G : SimpleGraph (Fin n)} [DecidableRel G.Adj]
    (A : Tensor G 2) (S : Finset (Fin n)) : (bipartitionMatrix S (stateCoeff A)).rank ≤
      ∏ e : {e : Edge G // IsRegionBoundaryEdge S e}, A.bondDim e.1 := by
  refine le_trans ?_ (finrank_regionGroundSpace_le A S)
  rw [Matrix.rank_eq_finrank_span_cols]
  refine Submodule.finrank_mono (Submodule.span_le.2 ?_)
  rintro _ ⟨vB, rfl⟩
  exact stateCoeff_slice_mem_regionGroundSpace A S fun i => vB ⟨i, by simp⟩

/-- **PEPS as deep ReLU networks.** Let the product of the bond dimensions of the edges between the
first `k` sites and the others be at most `χ` for every `k`. Then there are ReLU networks with `n`
hidden layers of width at most `n + 4 χ` that are equal to the real and the imaginary part of the
amplitudes on every computational basis state. -/
theorem peps_exact_relu {n χ : ℕ} (hn : 0 < n) {G : SimpleGraph (Fin n)} [DecidableRel G.Adj]
    (A : Tensor G 2)
    (hχ : ∀ k, ∏ e : {e : Edge G // IsRegionBoundaryEdge (prefixCut n k) e}, A.bondDim e.1 ≤ χ) :
    ∃ netRe netIm : Layer n 1,
      (netRe.IsReLUMLP ∧ netRe.depth = n ∧ netRe.width ≤ n + 4 * χ) ∧
      (netIm.IsReLUMLP ∧ netIm.depth = n ∧ netIm.width ≤ n + 4 * χ) ∧
      ∀ v : Fin n → Fin 2,
        netRe.eval (fun i => ((v i : ℕ) : ℝ)) 0 = (stateCoeff A v).re ∧
        netIm.eval (fun i => ((v i : ℕ) : ℝ)) 0 = (stateCoeff A v).im := by
  obtain ⟨r, rfl⟩ := Nat.exists_eq_succ_of_ne_zero hn.ne'
  obtain ⟨M, hM⟩ := (openMPS_iff_prefixRank_le (D := χ) (stateCoeff A)).2
    (Finset.sup_le fun k _ => (peps_schmidtRank_le A _).trans (hχ k))
  rw [← hM, show 4 * χ = χ + χ + (χ + χ) by ring]
  exact openMPS_exact_relu M

/-- In the row-major order of the `ℓ × W` lattice at most `W + 1` edges lead from the first `k`
sites to the others. -/
private lemma card_crossing_le (ℓ W k : ℕ) :
    Fintype.card {e : Edge ((squareLatticeGraph ℓ W).comap (finProdFinEquiv (m := ℓ)).symm) //
      IsRegionBoundaryEdge (prefixCut (ℓ * W) k) e} ≤ W + 1 := by
  classical
  -- An edge along `W` is crossing at one position only, the others are given by their row.
  let f : {e : Edge ((squareLatticeGraph ℓ W).comap (finProdFinEquiv (m := ℓ)).symm) //
      IsRegionBoundaryEdge (prefixCut (ℓ * W) k) e} → Option (Fin W) := fun e =>
    if (e.1.1.1 : ℕ) + 1 = e.1.1.2 ∧
        (finProdFinEquiv.symm e.1.1.1).1 = (finProdFinEquiv.symm e.1.1.2).1 then none
    else some (finProdFinEquiv.symm e.1.1.1).2
  have key : ∀ e : {e : Edge ((squareLatticeGraph ℓ W).comap (finProdFinEquiv (m := ℓ)).symm) //
      IsRegionBoundaryEdge (prefixCut (ℓ * W) k) e}, ∃ p : Fin ℓ × Fin W,
      (e.1.1.1 : ℕ) = p.2 + W * p.1 ∧ (e.1.1.1 : ℕ) < k ∧ k ≤ e.1.1.2 ∧
      ((f e = none ∧ (e.1.1.2 : ℕ) = e.1.1.1 + 1) ∨
        (f e = some p.2 ∧ (e.1.1.2 : ℕ) = e.1.1.1 + W)) := by
    rintro ⟨⟨⟨a, b⟩, hab, hadj⟩, hcut⟩
    obtain ⟨p, rfl⟩ := finProdFinEquiv.surjective a
    obtain ⟨q, rfl⟩ := finProdFinEquiv.surjective b
    have hab : (p.2 : ℕ) + W * p.1 < q.2 + W * q.1 := hab
    have hk : (p.2 : ℕ) + W * p.1 < k ∧ k ≤ q.2 + W * q.1 := by
      simp only [IsRegionBoundaryEdge, prefixCut, Finset.mem_filter, Finset.mem_univ, true_and,
        finProdFinEquiv_apply_val] at hcut
      omega
    refine ⟨p, rfl, hk.1, hk.2, ?_⟩
    simp only [SimpleGraph.comap_adj, Equiv.symm_apply_apply] at hadj
    simp only [f, Equiv.symm_apply_apply, finProdFinEquiv_apply_val]
    rcases hadj with ⟨h2, h1 | h1⟩ | ⟨h1, h2 | h2⟩
    · right
      have hne : p.1 ≠ q.1 := fun h => by rw [h] at h1; omega
      rw [ite_eq_right fun h => hne h.2, ← h2, ← h1]
      exact ⟨rfl, by ring⟩
    · rw [← h1, h2, Nat.mul_succ] at hab; omega
    · left
      rw [← h1, ← h2]
      exact ⟨ite_eq_left ⟨by ring, rfl⟩, by ring⟩
    · rw [h1] at hab; omega
  have hf : Function.Injective f := by
    intro e e' h
    obtain ⟨p, hp, h1, h2, h3⟩ := key e
    obtain ⟨p', hp', h1', h2', h3'⟩ := key e'
    have : (e.1.1.1 : ℕ) = e'.1.1.1 ∧ (e.1.1.2 : ℕ) = e'.1.1.2 := by
      rcases h3 with ⟨h3, h4⟩ | ⟨h3, h4⟩ <;> rcases h3' with ⟨h3', h4'⟩ | ⟨h3', h4'⟩
      · omega
      · simp [h3, h3'] at h
      · simp [h3, h3'] at h
      · rw [h3, h3', Option.some_inj] at h
        rw [h] at hp
        have hx : (p.1 : ℕ) = p'.1 := by
          rcases lt_trichotomy (p.1 : ℕ) p'.1 with hx | hx | hx
          · have := Nat.mul_le_mul_left W (Nat.succ_le_of_lt hx)
            rw [Nat.mul_succ] at this; omega
          · exact hx
          · have := Nat.mul_le_mul_left W (Nat.succ_le_of_lt hx)
            rw [Nat.mul_succ] at this; omega
        rw [hx] at hp
        omega
    exact Subtype.ext (Subtype.ext (Prod.ext (Fin.ext this.1) (Fin.ext this.2)))
  simpa using Fintype.card_le_of_injective f hf

/-- **PEPS on a strip.** A PEPS of bond dimension `D` on the `ℓ × W` square lattice with
`n = ℓ W` sites is given exactly by two ReLU networks, for the real and the imaginary part of the
amplitudes, with `n` hidden layers of width at most `n + 4 D ^ (W + 1)`. -/
theorem strip_peps_exact_relu {ℓ W D : ℕ} (hn : 0 < ℓ * W) (hD : 1 ≤ D)
    (A : Tensor (squareLatticeGraph ℓ W) 2) (hA : ∀ e, A.bondDim e ≤ D) :
    ∃ netRe netIm : Layer (ℓ * W) 1,
      (netRe.IsReLUMLP ∧ netRe.depth = ℓ * W ∧ netRe.width ≤ ℓ * W + 4 * D ^ (W + 1)) ∧
      (netIm.IsReLUMLP ∧ netIm.depth = ℓ * W ∧ netIm.width ≤ ℓ * W + 4 * D ^ (W + 1)) ∧
      ∀ v : Fin (ℓ * W) → Fin 2,
        netRe.eval (fun i => ((v i : ℕ) : ℝ)) 0 = (stateCoeff A (v ∘ finProdFinEquiv)).re ∧
        netIm.eval (fun i => ((v i : ℕ) : ℝ)) 0 = (stateCoeff A (v ∘ finProdFinEquiv)).im := by
  let φ : squareLatticeGraph ℓ W ≃g
      (squareLatticeGraph ℓ W).comap (finProdFinEquiv (m := ℓ)).symm :=
    (SimpleGraph.Iso.comap finProdFinEquiv.symm _).symm
  have h := peps_exact_relu (χ := D ^ (W + 1)) hn (A.transport φ) fun k =>
    (Finset.prod_le_pow_card _ _ D fun e _ => hA _).trans
      (Nat.pow_le_pow_right hD (card_crossing_le ℓ W k))
  simp only [stateCoeff_transport] at h
  exact h

end RigorousNN.Autoregressive
