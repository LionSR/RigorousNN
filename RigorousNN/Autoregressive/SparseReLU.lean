/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
import RigorousNN.Autoregressive.BipartitePhase
import RigorousNN.Autoregressive.ReLUGraphState
import RigorousNN.Autoregressive.SparseBalancedCuts

/-! # Linear-size graph-state ReLU networks -/

namespace RigorousNN.Autoregressive

/-- Repeated neighbors give one edge. Each edge in the upper triangle is
covered by one of the Nd neighbor slots of the bipartite graph. -/
theorem phaseEdges_bipartite_card_le {N d : ℕ} (f : Fin N → Fin d → Fin N) :
    (phaseEdges (bipartitePhase f)).card ≤ N * d := by
  classical
  let edge (slot : Fin N × Fin d) : Fin (N + N) × Fin (N + N) :=
    ((f slot.1 slot.2).castAdd N, Fin.natAdd N slot.1)
  apply le_trans (Finset.card_le_card (s := phaseEdges (bipartitePhase f))
    (t := Finset.univ.image edge) ?_)
  · exact Finset.card_image_le.trans_eq (by simp)
  rintro ⟨i, j⟩ hij
  obtain ⟨hij, hval⟩ := (Finset.mem_filter.mp hij).2
  induction i using Fin.addCases with
  | left l =>
    induction j using Fin.addCases with
    | left l' => simp [bipartitePhase] at hval
    | right r =>
      simp only [bipartitePhase, finSumFinEquiv_symm_apply_castAdd,
        finSumFinEquiv_symm_apply_natAdd, neighborMatrix] at hval
      split_ifs at hval with h
      · obtain ⟨k, hk⟩ := h
        exact Finset.mem_image.mpr ⟨(r,k), Finset.mem_univ _, by simp [edge, hk]⟩
      · norm_num at hval
  | right r =>
    induction j using Fin.addCases with
    | left l =>
      change N + r.val < l.val at hij
      omega
    | right r' =>
      change (bipartitePhase f (Fin.natAdd N r) (Fin.natAdd N r')).val = 1 at hval
      simp only [bipartitePhase, finSumFinEquiv_symm_apply_natAdd] at hval
      norm_num at hval

/-- Two hidden layers with at most three hidden units per neighbor slot. -/
theorem bipartite_graphReLUNet_hiddenUnits_le {N d : ℕ} (f : Fin N → Fin d → Fin N) :
    (graphReLUNet (bipartitePhase f)).hiddenUnits ≤ 3 * (N * d) := by
  rw [graphReLUNet_hiddenUnits]
  exact Nat.mul_le_mul_left _ (phaseEdges_bipartite_card_le f)

/-- Linear hidden units and linear nonzero parameters versus exponential bond
dimension, with a squared-error obstruction valid for every MPS ordering. -/
theorem exists_sparse_relu_order_robust_error (u : ℕ) (hu : 0 < u) :
    ∃ net : FNN.IndexedMLP (80 * u) 1 3,
      net.hiddenUnits ≤ 1200 * u + 1 ∧ net.nonzeroParameters ≤ 4000 * u + 1 ∧
      (∑ v : Fin (80 * u) → Fin 2, ‖net.eval FNN.relu (FNN.bitEmbed v) 0‖ ^ 2 = 1) ∧
      ∀ (π : Equiv.Perm (Fin (80 * u))) (D : ℕ) (A : OpenMPS (80 * u) D),
        1 - (D : ℝ) / 2 ^ (u + 1) ≤ ∑ v,
          ‖inSiteOrder π (fun x => (net.eval FNN.relu (FNN.bitEmbed x) 0 : ℂ)) v -
            A.eval v‖ ^ 2 := by
  obtain ⟨f, hf⟩ := exists_sparse_hard_cuts u hu
  have heq : 80 * u = 4 * (10 * u) + 4 * (10 * u) := by omega
  rw [heq]
  let Q := bipartitePhase f
  have hE := phaseEdges_bipartite_card_le f
  refine ⟨sparseGraphReLUNet Q, ?_, ?_, ?_, ?_⟩
  · rw [sparseGraphReLUNet_hiddenUnits]
    dsimp only [Q]
    omega
  · exact (sparseGraphReLUNet_parameters Q).trans (by dsimp only [Q]; omega)
  · simpa only [← sparseGraphReLUNet_eval Q, Complex.norm_real] using
      (quadraticPhaseTransformer Q).norm_sq_eq_one
  · intro π D A
    simp only [sparseGraphReLUNet_eval]
    exact order_error_of_balanced_rank Q (fun S hs => Nat.succ_le_of_lt (hf S hs)) π D A

end RigorousNN.Autoregressive
