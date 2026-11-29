/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
import RigorousNN.Autoregressive.BalancedGraphCuts
import RigorousNN.Autoregressive.GraphApproximation
import RigorousNN.Autoregressive.MinimalBond

/-! # Graph-state compression lower bounds uniform over the tensor-network ordering -/

namespace RigorousNN.Autoregressive

open RigorousNN.RBM

private theorem prefixCut_half_card (m : ℕ) : (prefixCut (m + m) m).card = m := by
  let e : Fin m ≃ ↥(prefixCut (m + m) m) :=
    { toFun := fun i => ⟨⟨i.val, by omega⟩, by simp [prefixCut, i.isLt]⟩
      invFun := fun i => ⟨i.val.val, by simpa [prefixCut] using i.property⟩
      left_inv := fun _ => rfl
      right_inv := fun _ => rfl }
  simpa using (Fintype.card_congr e).symm

/-- A cut-rank lower bound at every bisection controls approximation by arbitrary
open MPS, uniformly over the ordering of their physical sites. -/
theorem order_error_of_balanced_rank {N r : ℕ}
    (Q : Fin (N + N) → Fin (N + N) → ZMod 2)
    (hQ : ∀ S : Finset (Fin (N + N)), S.card = N → r ≤ (crossingAdjacency Q S).rank)
    (π : Equiv.Perm (Fin (N + N))) (D : ℕ) (A : OpenMPS (N + N) D) :
    1 - (D : ℝ) / 2 ^ r ≤ ∑ v,
      ‖inSiteOrder π (quadraticPhaseTransformer Q).eval v - A.eval v‖ ^ 2 := by
  let P := prefixCut (N + N) N
  let S := P.map π.toEmbedding
  have hS : S.card = N := by simpa [S, P] using prefixCut_half_card N
  let ψ := inSiteOrder π.symm A.eval
  have hψ : inSiteOrder π ψ = A.eval := by
    funext v
    simp [ψ, inSiteOrder]
  have hψrank : (bipartitionMatrix S ψ).rank ≤ D := by
    rw [← rank_bipartitionMatrix_inSiteOrder π P, hψ]
    exact openMPS_schmidtRank_le A N
  have hden : (2 : ℝ) ^ r ≤ 2 ^ (crossingAdjacency Q S).rank :=
    pow_le_pow_right₀ (by norm_num) (hQ S hS)
  have herror := quadraticPhaseTransformer_cut_error_ge Q S ψ hψrank
  have hdiv := div_le_div_of_nonneg_left (show (0 : ℝ) ≤ D by positivity) (by positivity) hden
  refine (sub_le_sub_left hdiv 1).trans ?_
  let e := π.arrowCongr (Equiv.refl (Fin 2))
  have hchange : (∑ v, ‖(quadraticPhaseTransformer Q).eval v - ψ v‖ ^ 2) =
      ∑ v, ‖inSiteOrder π (quadraticPhaseTransformer Q).eval v - A.eval v‖ ^ 2 := by
    apply Fintype.sum_equiv e.symm
    intro v
    simp [inSiteOrder, ψ, e, Equiv.arrowCongr]
    rfl
  rwa [← hchange]

/-- Uniform squared-error obstruction against every order and every open-boundary
bond-D MPS. There are 2m qubits; a two-head graph-state transformer supplies the
target. Choosing r near m minus the square root of 2m+2 yields an exponential
width obstruction for any fixed squared error below one. -/
theorem exists_graph_order_robust_error {m r : ℕ} (hr : r ≤ m) (h : 2 * m + 2 < (m - r) ^ 2) :
    ∃ Q : Fin (2 * m) → Fin (2 * m) → ZMod 2,
      ∀ (π : Equiv.Perm (Fin (2 * m))) (D : ℕ) (A : OpenMPS (2 * m) D),
      1 - (D : ℝ) / 2 ^ (r + 1) ≤ ∑ v,
        ‖inSiteOrder π (quadraticPhaseTransformer Q).eval v - A.eval v‖ ^ 2 := by
  obtain ⟨Q,hQ⟩ := exists_graph_all_balanced_cuts hr h
  refine ⟨Q, ?_⟩
  have hbal (S : Finset (Fin (2 * m))) (hS : S.card = m) :
      r + 1 ≤ (crossingAdjacency Q S).rank := by
    have hc := (hQ ⟨S, hS⟩).1
    rw [quadraticPhaseTransformer_cutRank] at hc
    exact (Nat.pow_le_pow_iff_right (by decide : 1 < 2)).mp hc
  have bridge := @order_error_of_balanced_rank m (r + 1)
  rw [← two_mul] at bridge
  exact bridge Q hbal

end RigorousNN.Autoregressive
