/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
import RigorousNN.Autoregressive.ThirdGraphCuts
import RigorousNN.Autoregressive.TreeTensorNetwork
import RigorousNN.Autoregressive.SparseReLU
import RigorousNN.Autoregressive.SparseThirdCuts

/-! # Exponential bond lower bounds across all binary tree tensor network layouts -/

namespace RigorousNN.Autoregressive

open RBM

/-- Crossing rank on every sufficiently balanced partition obstructs all
rooted binary tensor trees, with arbitrary complex cores and arbitrary site labels. -/
theorem tree_error_of_balanced_rank {n k r : ℕ} (hk : 0 < k) (hn : 3 * k ≤ n)
    (Q : Fin n → Fin n → ZMod 2)
    (hQ : ∀ S : Finset (Fin n), k ≤ S.card → k ≤ Sᶜ.card → r ≤ (crossingAdjacency Q S).rank)
    (D : ℕ) (t : TreeTensor n D Finset.univ) (b : Fin D → ℂ) :
    1 - (D : ℝ) / 2 ^ r ≤ ∑ v, ‖(quadraticPhaseTransformer Q).eval v - t.eval b v‖ ^ 2 := by
  obtain ⟨S, _, hl, hr, ht⟩ := t.balanced_cut hk hn b
  have hden : (2 : ℝ) ^ r ≤ 2 ^ (crossingAdjacency Q S).rank :=
    pow_le_pow_right₀ (by norm_num) (hQ S hl hr)
  exact (sub_le_sub_left (div_le_div_of_nonneg_left (by positivity) (by positivity) hden) 1).trans
    (quadraticPhaseTransformer_cut_error_ge Q S _ ht)

/-- Dense near-maximal balanced cut rank separates a two-layer ordinary ReLU network
from all binary tree tensor networks of the specified bond dimension. -/
theorem exists_relu_all_tree_error {m r : ℕ} (hr : r ≤ 2 * m) (h : 6 * m + 2 < (2 * m - r) ^ 2) :
    ∃ net : FNN.IndexedMLP (6 * m) 1 2, net.hiddenUnits ≤ 3 * (6 * m).choose 2 ∧
      (∑ v : Fin (6 * m) → Fin 2, ‖net.eval FNN.relu (FNN.bitEmbed v) 0‖ ^ 2 = 1) ∧
      ∀ (D : ℕ) (t : TreeTensor (6 * m) D Finset.univ) (b : Fin D → ℂ),
        1 - (D : ℝ) / 2 ^ (r + 1) ≤ ∑ v,
          ‖(net.eval FNN.relu (FNN.bitEmbed v) 0 : ℂ) - t.eval b v‖ ^ 2 := by
  obtain ⟨Q, hQ⟩ := exists_graph_third_cuts hr h
  have hm : 0 < m := by
    by_contra! hm
    have : m = 0 := by omega
    simp [this] at h
  refine ⟨graphReLUNet Q, graphReLUNet_hiddenUnits_le Q, ?_, ?_⟩
  · simpa only [← graphReLUNet_eval Q, Complex.norm_real] using
      (quadraticPhaseTransformer Q).norm_sq_eq_one
  · intro D t b
    simp only [graphReLUNet_eval]
    exact tree_error_of_balanced_rank (k := 2 * m) (by omega) (by omega) Q
      (fun S hS hSc => hQ S hS hSc) D t b

/-- On 6m sites a quadratic-size ReLU network enforces a nearly maximal
balanced-cut obstruction uniformly over tree topology and leaf labeling. -/
theorem exists_relu_all_tree_near_maximal {m : ℕ} (hm : 2 ≤ m) :
    ∃ net : FNN.IndexedMLP (6 * m) 1 2, net.hiddenUnits ≤ 3 * (6 * m).choose 2 ∧
      (∑ v : Fin (6 * m) → Fin 2, ‖net.eval FNN.relu (FNN.bitEmbed v) 0‖ ^ 2 = 1) ∧
      ∀ (D : ℕ) (t : TreeTensor (6 * m) D Finset.univ) (b : Fin D → ℂ),
        1 - (D : ℝ) / 2 ^ (2 * m - 2) ≤ ∑ v,
          ‖(net.eval FNN.relu (FNN.bitEmbed v) 0 : ℂ) - t.eval b v‖ ^ 2 := by
  obtain ⟨Q, hQ⟩ := exists_graph_third_cuts_near_maximal hm
  refine ⟨graphReLUNet Q, graphReLUNet_hiddenUnits_le Q, ?_, ?_⟩
  · simpa only [← graphReLUNet_eval Q, Complex.norm_real] using
      (quadraticPhaseTransformer Q).norm_sq_eq_one
  · intro D t b
    simp only [graphReLUNet_eval]
    exact tree_error_of_balanced_rank (k := 2 * m) (by omega) (by omega) Q hQ D t b

/-- With n = 288u, at most 36n+1 hidden neurons and 120n+1 nonzero coefficients
suffice for a real ReLU network whose normalized amplitudes incur squared error
at least 1/2 against every binary tree tensor network of bond at most 2^u. -/
theorem exists_sparse_relu_all_tree_error (u : ℕ) (hu : 0 < u) :
    ∃ net : FNN.IndexedMLP (288 * u) 1 3,
      net.hiddenUnits ≤ 10368 * u + 1 ∧ net.nonzeroParameters ≤ 34560 * u + 1 ∧
      (∑ v : Fin (288 * u) → Fin 2, ‖net.eval FNN.relu (FNN.bitEmbed v) 0‖ ^ 2 = 1) ∧
      ∀ (D : ℕ) (t : TreeTensor (288 * u) D Finset.univ) (b : Fin D → ℂ),
        1 - (D : ℝ) / 2 ^ (u + 1) ≤ ∑ v,
          ‖(net.eval FNN.relu (FNN.bitEmbed v) 0 : ℂ) - t.eval b v‖ ^ 2 := by
  obtain ⟨f, hf⟩ := exists_sparse_third_cuts u hu
  have heq : 288 * u = 6 * (24 * u) + 6 * (24 * u) := by omega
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
  · intro D t b
    simp only [sparseGraphReLUNet_eval]
    exact tree_error_of_balanced_rank (k := 4 * (24 * u)) (by omega) (by omega) Q
      (fun S hS hSc => hf S hS hSc) D t b

end RigorousNN.Autoregressive
