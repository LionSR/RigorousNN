/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
import RigorousNN.NN.Layer

/-!
# Number of edges of a layer

`Layer.numEdges` counts the connections of a network, which is the time one evaluation takes when
the weights are sparse. A dense layer contributes its nonzero weights, except in rows that only
copy one coordinate: such a row is a wire between two layers and not a computation. Every
nonlinear unit contributes the values it reads.
-/

namespace RigorousNN
namespace NN
namespace Layer

open Classical in
/-- Edges entering one output of a dense layer with weights `w` and bias `β`: none if the output
is a copy of an input, and otherwise the number of nonzero weights. -/
noncomputable def rowEdges {a : ℕ} (w : Fin a → ℝ) (β : ℝ) : ℕ :=
  if β = 0 ∧ ∃ i, w = Pi.single i 1 then 0 else (Finset.univ.filter fun i => w i ≠ 0).card

/-- Number of edges of a layer: nonzero weights of dense layers, copies excluded, and the inputs
read by the nonlinear units. -/
noncomputable def numEdges : {a b : ℕ} → Layer a b → ℕ
  | _, _, .dense W bias => ∑ j, rowEdges (W j) (bias j)
  | a, _, .act _ => a
  | a, _, .softmax => a
  | a, _, .layerNorm _ _ _ => a
  | a, _, .rmsNorm _ _ => a
  | _, b, .glu _ => b + b
  | _, _, @maxPool a k => a * (k + 1)
  | _, _, .identity => 0
  | _, _, .seq l₁ l₂ => l₁.numEdges + l₂.numEdges
  | _, _, .par l₁ l₂ => l₁.numEdges + l₂.numEdges
  | _, _, .concat l₁ l₂ => l₁.numEdges + l₂.numEdges
  | _, _, .residual l => l.numEdges

lemma numEdges_dense {a b : ℕ} (W : Fin b → Fin a → ℝ) (bias : Fin b → ℝ) :
    (dense W bias).numEdges = ∑ j, rowEdges (W j) (bias j) := rfl

@[simp] lemma numEdges_act {a : ℕ} (σ : ℝ → ℝ) : (act σ : Layer a a).numEdges = a := rfl

@[simp] lemma numEdges_relu {a : ℕ} : (Layer.relu : Layer a a).numEdges = a := rfl

@[simp] lemma numEdges_identity {a : ℕ} : (identity : Layer a a).numEdges = 0 := rfl

@[simp] lemma numEdges_seq {a b c : ℕ} (l₁ : Layer a b) (l₂ : Layer b c) :
    (seq l₁ l₂).numEdges = l₁.numEdges + l₂.numEdges := rfl

@[simp] lemma numEdges_par {a b c d : ℕ} (l₁ : Layer a b) (l₂ : Layer c d) :
    (par l₁ l₂).numEdges = l₁.numEdges + l₂.numEdges := rfl

@[simp] lemma numEdges_concat {a b c : ℕ} (l₁ : Layer a b) (l₂ : Layer a c) :
    (concat l₁ l₂).numEdges = l₁.numEdges + l₂.numEdges := rfl

lemma rowEdges_le {a : ℕ} (w : Fin a → ℝ) (β : ℝ) : rowEdges w β ≤ a := by
  unfold rowEdges
  split_ifs
  · exact Nat.zero_le _
  · exact (Finset.card_le_univ _).trans_eq (Fintype.card_fin a)

lemma rowEdges_single {a : ℕ} (i : Fin a) : rowEdges (Pi.single i 1) 0 = 0 :=
  ite_eq_left ⟨rfl, i, rfl⟩

lemma rowEdges_le_card {a : ℕ} {w : Fin a → ℝ} {S : Finset (Fin a)} (β : ℝ)
    (h : ∀ i, w i ≠ 0 → i ∈ S) : rowEdges w β ≤ S.card := by
  classical
  unfold rowEdges
  split_ifs
  · exact Nat.zero_le _
  · exact Finset.card_le_card fun i hi => h i (Finset.mem_filter.mp hi).2

/-- A dense layer has at most as many edges as its weight matrix has entries. -/
lemma numEdges_dense_le {a b : ℕ} (W : Fin b → Fin a → ℝ) (bias : Fin b → ℝ) :
    (dense W bias).numEdges ≤ b * a :=
  (Finset.sum_le_card_nsmul Finset.univ (fun j => rowEdges (W j) (bias j)) a
    fun _ _ => rowEdges_le _ _).trans (by simp)

/-- A diagonal dense layer has at most one edge per coordinate. -/
lemma numEdges_diag_le {a : ℕ} (c : ℝ) (bias : Fin a → ℝ) :
    (dense (fun j i : Fin a => if j = i then c else 0) bias).numEdges ≤ a := by
  refine (Finset.sum_le_card_nsmul Finset.univ (fun j : Fin a =>
    rowEdges (fun i => if j = i then c else 0) (bias j)) 1 fun j _ => ?_).trans (by simp)
  exact rowEdges_le_card (S := {j}) _ fun i hi => by
    by_contra h
    exact hi (ite_eq_right fun e => h (Finset.mem_singleton.mpr e.symm))

/-- Every activation, gating, or pooling unit reads at least one value. -/
lemma numNeurons_le_numEdges {a b : ℕ} (l : Layer a b) : l.numNeurons ≤ l.numEdges := by
  induction l with
  | dense | softmax | layerNorm | rmsNorm => exact Nat.zero_le _
  | act σ => exact Nat.le_refl _
  | identity => exact Nat.le_refl 0
  | @glu a σ => exact Nat.le_add_left a a
  | @maxPool a k => exact Nat.le_mul_of_pos_right a (Nat.succ_pos k)
  | seq l₁ l₂ h₁ h₂ => exact Nat.add_le_add h₁ h₂
  | par l₁ l₂ h₁ h₂ => exact Nat.add_le_add h₁ h₂
  | concat l₁ l₂ h₁ h₂ => exact Nat.add_le_add h₁ h₂
  | residual l h => exact h

end Layer
end NN
end RigorousNN
