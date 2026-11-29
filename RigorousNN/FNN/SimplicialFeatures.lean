/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
import RigorousNN.FNN.SimplicialGrid
import RigorousNN.FNN.ProductApproximation

/-!
# A fixed ReLU feature extractor for all nodal values

Each basis function is an affine minimum minus an affine maximum followed by
one ReLU. The feature extractor is independent of the labels, and its depth is
independent of all mesh resolutions.
-/

namespace RigorousNN.FNN.SimplicialGrid
noncomputable section
open scoped BigOperators

/-- Convert feature locations in the unit box to mesh coordinates. -/
def meshCoordinates {k : ℕ} (m : Fin k → ℕ) (x : Fin k → ℝ) (i : Fin k) : ℝ := m i * x i

/-- Positions of the grid nodes in the physical unit box. -/
def node {k : ℕ} {m : Fin k → ℕ} (z : Nodes k m) (i : Fin k) : ℝ := (z i).val / (m i : ℝ)

private theorem affine_coord {k : ℕ} (i : Fin k) (a b : ℝ) :
    ReLUWithBudget k 0 0 (fun x => a*x i + b) := by
  let A : AffineParams k 1 := ⟨fun _ j => if j = i then a else 0, fun _ => b⟩
  exact ⟨.affine A, le_rfl, fun x => by
    simp [IndexedMLP.eval_affine, A, AffineParams.eval_eq, ite_mul]⟩

private theorem affine_const {k : ℕ} (b : ℝ) : ReLUWithBudget k 0 0 (fun _ => b) := by
  let A : AffineParams k 1 := ⟨0, fun _ => b⟩
  exact ⟨.affine A, le_rfl, fun x => by simp [IndexedMLP.eval_affine, A, AffineParams.eval_eq]⟩

private theorem positive_part {k L B : ℕ} {f : (Fin k → ℝ) → ℝ} (hf : ReLUWithBudget k L B f) :
    ReLUWithBudget k (L+1) (B+1) (fun x => max (f x) 0) := by
  obtain ⟨p, hp, heval⟩ := hf
  let one : AffineParams 1 1 := .fromLinear LinearMap.id
  let hinge : IndexedMLP 1 1 1 := .cons one (.affine one)
  suffices ReLUWithBudget k (1+L) (B+1) (fun x => max (f x) 0) by
    simpa [Nat.add_comm 1 L] using this
  refine ⟨hinge.comp p, ?_, fun x => ?_⟩
  · simp only [IndexedMLP.hiddenUnits_comp, hinge, IndexedMLP.hiddenUnits, add_zero]
    omega
  · simp [IndexedMLP.eval_comp, hinge, one, IndexedMLP.eval_affine, IndexedMLP.eval_cons,
      AffineParams.eval_fromLinear, heval, relu]

private theorem tree_bound (k : ℕ) :
    ReLUWithBudget.treeUnits 0 (Nat.clog 2 (k+1)) +
      ReLUWithBudget.treeUnits 0 (Nat.clog 2 (k+1)) + 1
      ≤ 12*(k+1) := by
  have ht := ReLUWithBudget.treeUnits_add_three 0 (Nat.clog 2 (k+1))
  have hp : 2 ^ Nat.clog 2 (k+1) ≤ 2 * (k+1) := by
    cases k with
    | zero => decide
    | succ k =>
      have hc : 0 < Nat.clog 2 (k+2) := Nat.clog_pos (by decide) (by omega)
      have h' := Nat.pow_pred_clog_lt_self (b := 2) (x := k+2) (by decide) (by omega)
      change 2 ^ Nat.clog 2 (k+2) ≤ 2 * (k+2)
      rw [← Nat.succ_pred_eq_of_pos hc, pow_succ]
      exact (Nat.mul_le_mul_right 2 h'.le).trans_eq (Nat.mul_comm _ _)
  omega

private theorem realize_hat {k : ℕ} (m : Fin k → ℕ) (z : Nodes k m) :
    ReLUWithBudget k (Nat.clog 2 (k+1)+1) (12*(k+1)) (fun x => hat z (meshCoordinates m x)) := by
  have hl (j : Fin (k+1)) :
      ReLUWithBudget k 0 0 (fun x => lowerForms z (meshCoordinates m x) j) := by
    refine Fin.cases (affine_const 0) (fun i => ?_) j
    simpa [lowerForms, meshCoordinates, sub_eq_add_neg, add_comm] using
      affine_coord i (-(m i:ℝ)) ((z i).val:ℝ)
  have hr (j : Fin (k+1)) :
      ReLUWithBudget k 0 0 (fun x => upperForms z (meshCoordinates m x) j) := by
    refine Fin.cases (affine_const 1) (fun i => ?_) j
    simpa [upperForms, meshCoordinates, sub_eq_add_neg, add_comm] using
      affine_coord i (-(m i:ℝ)) ((z i).val+1:ℝ)
  have ha := ReLUWithBudget.finiteSup Finset.univ_nonempty
    (fun (j : Fin (k+1)) x => lowerForms z (meshCoordinates m x) j) (fun j _ => hl j)
  have hb := ReLUWithBudget.finiteInf Finset.univ_nonempty
    (fun (j : Fin (k+1)) x => upperForms z (meshCoordinates m x) j) (fun j _ => hr j)
  have h := positive_part (hb.affine₂ ha 1 (-1) 0)
  simp only [Finset.card_univ, Fintype.card_fin, Nat.zero_add, one_mul, neg_one_mul, add_zero,
    ← sub_eq_add_neg] at h
  obtain ⟨p, hp, heval⟩ := h
  exact ⟨p, hp.trans (tree_bound k), heval⟩

private theorem assemble {d L B : ℕ} (n : ℕ) (p : Fin (n + 1) → IndexedMLP d 1 L)
    (hp : ∀ i, (p i).hiddenUnits ≤ B) :
    ∃ Q : IndexedMLP d (n+1) L, Q.hiddenUnits ≤ B*(n+1) ∧
      ∀ x i, Q.eval relu x i = (p i).eval relu x 0 := by
  induction n with
  | zero =>
    exact ⟨p 0, by simpa using hp 0, fun x i => by fin_cases i; rfl⟩
  | succ n ih =>
    obtain ⟨q, hq, heq⟩ := ih (fun i => p i.castSucc) (fun i => hp i.castSucc)
    refine ⟨q.fork (p (Fin.last (n+1))), ?_, fun x i => ?_⟩
    · rw [IndexedMLP.hiddenUnits_fork, Nat.mul_succ]
      exact Nat.add_le_add hq (hp _)
    · rw [IndexedMLP.eval_fork]
      refine Fin.lastCases ?_ (fun j => ?_) i
      · exact Fin.append_right _ _ 0
      · exact (Fin.append_left _ _ j).trans (heq x j)

private theorem assemble_positive {d L B N : ℕ} (hN : 0 < N) (p : Fin N → IndexedMLP d 1 L)
    (hp : ∀ i, (p i).hiddenUnits ≤ B) :
    ∃ Q : IndexedMLP d N L, Q.hiddenUnits ≤ B*N ∧
      ∀ x i, Q.eval relu x i = (p i).eval relu x 0 := by
  cases N with
  | zero => omega
  | succ n => exact assemble n p hp

/-- All nodal functions are outputs of one fixed ReLU feature extractor.
The input encoder is absorbed into the first affine layer, and all mesh
resolutions influence the number of outputs but leave the depth unchanged. -/
theorem fixed_simplicial_features {d k : ℕ} (m : Fin k → ℕ) (E : AffineParams d k) :
    ∃ (idx : Nodes k m ≃ Fin (∏ i, (m i + 1)))
      (P : IndexedMLP d (∏ i, (m i+1)) (Nat.clog 2 (k+1)+1)),
      P.hiddenUnits ≤ 12*(k+1)*(∏ i, (m i+1)) ∧ ∀ x z,
        P.eval relu x (idx z) = hat z (meshCoordinates m (E.eval x)) := by
  classical
  let N := ∏ i, (m i+1)
  let idx : Nodes k m ≃ Fin N := Fintype.equivFinOfCardEq (by simp [Nodes, N, Fintype.card_pi])
  choose p hp heval using realize_hat m
  have hN : 0 < N := Finset.prod_pos (fun i _ => Nat.succ_pos _)
  obtain ⟨Q, hQ, hs⟩ := assemble_positive hN (fun i => p (idx.symm i)) (fun i => hp _)
  refine ⟨idx, Q.comp (.affine E), ?_, fun x z => ?_⟩
  · simpa [IndexedMLP.hiddenUnits_comp, IndexedMLP.hiddenUnits] using hQ
  · simp [IndexedMLP.eval_comp, IndexedMLP.eval_affine, hs, heval]

end
end RigorousNN.FNN.SimplicialGrid
