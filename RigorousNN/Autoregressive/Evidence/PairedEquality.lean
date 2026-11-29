/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
import RigorousNN.Autoregressive.Evidence.HistogramRepresentation
import RigorousNN.Autoregressive.Evidence.BornCopy
import RigorousNN.Autoregressive.MinimalBond

/-!
# A native attention and tensor-train separation for equality

The input consists of two k-bit strings in succession. Position i and position
k+i carry the same public class tag, and each embedding sees only its local
bit. One full-mask score head forms k pair counts. An explicit native ReLU
readout compares the strings with 2k hidden coordinates and one output ReLU.
Both raw-score linear attention and ordinary softmax attention compute exactly
the same scalar label.

A site-dependent open tensor train computing this label as a complex scalar
needs bond exactly 2^k in this site ordering. If a Born tensor train instead
assigns the matching suffix average conditional probability at least 1-ε,
its middle bond is at least (1-ε)2^k. The scalar and conditional statements
use distinct readouts.
-/

namespace RigorousNN.Autoregressive.Evidence.PairedEquality

open scoped BigOperators Matrix
open CollisionStack HistogramRepresentation

variable {k : ℕ}

/-- A class contains the two occurrences that the query has to compare. -/
def pairDoc (a b : Fin k → Bool) : Document (fun _ : Fin k => 2) :=
  fun g i => if i = 0 then a g else b g

private lemma pair_count (a b : Fin k → Bool) (g : Fin k) :
    (counts _ (pairDoc a b) g).val =
      (if a g then 1 else 0) + (if b g then 1 else 0) := by
  simp only [counts]
  cases ha : a g <;> cases hb : b g <;>
    simp [pairDoc, Finset.univ_fin2, Finset.filter_insert, Finset.filter_singleton, ha, hb]

/-- The scalar readout is implementable as two native ReLU stages with a total
of 2k hidden coordinates and one output. -/
def pairReadout (k : ℕ) : NN.Layer (k + 1) 1 :=
  let up : NN.Layer (k + 1) k := .dense (fun g i => if i = g.succ then 1 else 0) (fun _ => -1)
  let down : NN.Layer (k + 1) k := .dense (fun g i => if i = g.succ then -1 else 0) (fun _ => 1)
  .seq (.concat up down) (.seq .relu
    (.seq (.dense (fun _ _ => 1) (fun _ => 1 - (k : ℝ))) .relu))

private lemma readout_value (u : Fin (k + 1) → ℝ) :
    (pairReadout k).eval u 0 =
      NN.relu ((∑ g : Fin k, (NN.relu (u g.succ - 1) + NN.relu (1 - u g.succ))) + (1 - k)) := by
  have hidx (j : Fin k) : j.addNat k = Fin.natAdd k j := Fin.ext (Nat.add_comm ..)
  simp only [pairReadout, NN.Layer.relu, sub_eq_add_neg, Fin.isValue, NN.Layer.eval_seq,
    NN.Layer.eval, ite_mul, one_mul, zero_mul, Finset.sum_ite_eq', Finset.mem_univ, ite_true,
    neg_mul, Fin.sum_univ_add, Fin.append_left, Fin.natAdd_eq_addNat, Finset.sum_add_distrib]
  simp only [hidx, Fin.append_right]
  congr 2
  apply congrArg (_ + ·)
  apply Finset.sum_congr rfl
  intro i _
  rw [add_comm]

/-- The pair-count readout accepts exactly equal inputs. -/
theorem pairReadout_eq (a b : Fin k → Bool) :
    (pairReadout k).eval (countVector _ (counts _ (pairDoc a b))) 0 =
      if a = b then 1 else 0 := by
  rw [readout_value]
  have h (g : Fin k) : NN.relu ((countVector _ (counts _ (pairDoc a b))) g.succ - 1) +
      NN.relu (1 - (countVector _ (counts _ (pairDoc a b))) g.succ) =
      (if a g = b g then 1 else 0 : ℝ) := by
    change NN.relu (((counts _ (pairDoc a b) g).val : ℝ) - 1) +
      NN.relu (1 - ((counts _ (pairDoc a b) g).val : ℝ)) = _
    rw [pair_count]
    cases ha : a g <;> cases hb : b g <;> norm_num [NN.relu]
  simp_rw [h]
  by_cases hab : a = b
  · simp [hab, NN.relu]
  · have hlt : (Finset.univ.filter fun g => a g = b g).card < k := by
      apply lt_of_lt_of_le (Finset.card_lt_card ?_) (le_of_eq (Fintype.card_fin k))
      apply (Finset.filter_subset ..).ssubset_of_ne
      intro he
      apply hab
      funext g
      have hh : g ∈ Finset.univ.filter (fun g => a g = b g) := by rw [he]; simp
      exact (Finset.mem_filter.mp hh).2
    simp only [hab, ite_false, Finset.sum_boole, NN.relu, max_eq_right_iff]
    have hle : ((Finset.univ.filter fun g => a g = b g).card : ℝ) + 1 ≤ k := by
      exact_mod_cast hlt
    linarith

private def leftBits (v : Fin (2 * k) → Fin 2) (g : Fin k) : Bool :=
  decide (v (RBM.leftHalfEquiv k g) = 1)

private def rightBits (v : Fin (2 * k) → Fin 2) (g : Fin k) : Bool :=
  decide (v (RBM.rightHalfEquiv k g) = 1)

/-- Return one exactly for two identical halves of the binary context. -/
def label (v : Fin (2 * k) → Fin 2) : ℝ := if leftBits v = rightBits v then 1 else 0

private theorem one_head_compares (e : ((_ : Fin k) × Fin 2) ≃ Fin (2 * k))
    (v : Fin (2 * k) → Fin 2) :
    ((countLayer k (2 * k)).seq (.pointwise (pairReadout k))).eval
      (encode (fun _ => 2) e (query k) record (pairDoc (leftBits v) (rightBits v))) 0 0 =
      label v := by
  simp only [NN.SeqLayer.eval_seq, NN.SeqLayer.eval_pointwise, countLayer_state,
    pairReadout_eq, label]

/-- Position i and position k+i share their public class tag. -/
def layout (k : ℕ) : ((_ : Fin k) × Fin 2) ≃ Fin (2 * k) :=
  (Equiv.sigmaEquivProd _ _).trans ((Equiv.prodComm _ _).trans finProdFinEquiv)

private theorem layout_left (i : Fin k) :
    layout k ⟨i, 0⟩ = (RBM.leftHalfEquiv k i).val := by
  apply Fin.ext
  simp [layout, Equiv.sigmaEquivProd, finProdFinEquiv, RBM.leftHalfEquiv]

private theorem layout_right (i : Fin k) :
    layout k ⟨i, 1⟩ = (RBM.rightHalfEquiv k i).val := by
  apply Fin.ext
  simp [layout, Equiv.sigmaEquivProd, finProdFinEquiv, RBM.rightHalfEquiv, add_comm]

/-- The query is followed by the original sequence in its physical order.
Each record reads only its own bit and its public tag i modulo k. -/
def localTokens (v : Fin (2 * k) → Fin 2) : Fin (2 * k + 1) → Fin (k + 1) → ℝ :=
  Fin.cases (query k) (fun i => record ((layout k).symm i).1 (decide (v i = 1)))

private theorem localTokens_eq (v : Fin (2 * k) → Fin 2) :
    localTokens v = encode (fun _ => 2) (layout k) (query k) record
      (pairDoc (leftBits v) (rightBits v)) := by
  funext t
  refine Fin.cases rfl (fun i => ?_) t
  change record _ (decide (v i = 1)) = record _ _
  apply congrArg (record _)
  let a := (layout k).symm i
  have hi : i = layout k a := ((layout k).apply_symm_apply i).symm
  change decide (v i = 1) = pairDoc (leftBits v) (rightBits v) a.1 a.2
  rw [hi]
  obtain ⟨g, j⟩ := a
  fin_cases j <;> simp [pairDoc, layout_left, layout_right, leftBits, rightBits]

/-- An explicit local token embedding followed by one native linear-attention
layer and the 2k-unit ReLU readout exactly compares the two halves. -/
theorem local_one_head_compares (v : Fin (2 * k) → Fin 2) :
    ((countLayer k (2 * k)).seq (.pointwise (pairReadout k))).eval (localTokens v) 0 0 =
      label v := by
  rw [localTokens_eq]
  exact one_head_compares (layout k) v

/-- The same local token embeddings and ReLU readout work for native uniform softmax. -/
theorem local_softmax_compares (v : Fin (2 * k) → Fin 2) :
    ((softCountLayer k (2 * k)).seq (.pointwise (pairReadout k))).eval (localTokens v) 0 0 =
      label v := by
  simp only [localTokens_eq, NN.SeqLayer.eval_seq, NN.SeqLayer.eval_pointwise,
    softCountLayer_state, pairReadout_eq, label]

/-- Across the physical middle cut, the label amplitude matrix contains the
identity on 2^k strings. A tensor train for this exact scalar observable
therefore requires bond dimension at least 2^k in this ordering. -/
theorem openMPS_bond_ge {D : ℕ} (mps : OpenMPS (2 * k) D)
    (h : ∀ v, mps.eval v = (label v : ℂ)) : 2 ^ k ≤ D := by
  classical
  let row (x : Fin k → Bool) (i : ↥(RBM.leftHalf k)) : Fin 2 :=
    if x ((RBM.leftHalfEquiv k).symm i) then 1 else 0
  let col (x : Fin k → Bool) (i : ↥(RBM.leftHalf k)ᶜ) : Fin 2 :=
    if x ((RBM.rightHalfEquiv k).symm i) then 1 else 0
  let A := RBM.bipartitionMatrix (RBM.leftHalf k) mps.eval
  have hl (x y : Fin k → Bool) :
      leftBits (RBM.joinConfig (RBM.leftHalf k) (row x) (col y)) = x := by
    funext i
    simp only [leftBits, RBM.joinConfig, (RBM.leftHalfEquiv k i).property, dite_true, row]
    change decide ((if x ((RBM.leftHalfEquiv k).symm (RBM.leftHalfEquiv k i))
      then (1 : Fin 2) else 0) = 1) = x i
    rw [Equiv.symm_apply_apply]
    cases x i <;> decide
  have hr (x y : Fin k → Bool) :
      rightBits (RBM.joinConfig (RBM.leftHalf k) (row x) (col y)) = y := by
    funext i
    simp only [rightBits, RBM.joinConfig, Finset.mem_compl.mp (RBM.rightHalfEquiv k i).property,
      dite_false, col]
    change decide ((if y ((RBM.rightHalfEquiv k).symm (RBM.rightHalfEquiv k i))
      then (1 : Fin 2) else 0) = 1) = y i
    rw [Equiv.symm_apply_apply]
    cases y i <;> decide
  have hid : A.submatrix row col = 1 := by
    ext x y
    simp [A, Matrix.submatrix, RBM.bipartitionMatrix, h, label, hl, hr, Matrix.one_apply]
    split <;> simp_all
  have hdim := A.rank_submatrix_le row col
  rw [hid, Matrix.rank_one] at hdim
  exact (show 2 ^ k ≤ A.rank by simpa using hdim).trans (openMPS_schmidtRank_le mps k)

/-- The exact minimum bond is 2^k. Every cut of a binary chain of length 2k
has at most 2^k assignments on its smaller side. -/
theorem openMPS_iff {D : ℕ} :
    (∃ mps : OpenMPS (2 * k) D, ∀ v, mps.eval v = (label v : ℂ)) ↔ 2 ^ k ≤ D := by
  constructor
  · rintro ⟨mps, h⟩
    exact openMPS_bond_ge mps h
  · intro h
    have hcap : prefixRank (fun v : Fin (2 * k) → Fin 2 => (label v : ℂ)) ≤ 2 ^ k := by
      apply Finset.sup_le
      intro j _
      let S := prefixCut (2 * k) j
      let A := RBM.bipartitionMatrix S (fun v => (label v : ℂ))
      have hsum : S.card + Sᶜ.card = 2 * k := by simp
      have bound (a : ℕ) (ha : a ≤ k) : 2 ^ a ≤ 2 ^ k := Nat.pow_le_pow_right (by decide) ha
      by_cases hS : S.card ≤ k
      · exact A.rank_le_card_height.trans (by simpa using bound _ hS)
      · exact A.rank_le_card_width.trans (by
          simpa only [Fintype.card_fun, Fintype.card_coe, Fintype.card_fin] using
            bound Sᶜ.card (by omega))
    obtain ⟨mps, hm⟩ := (openMPS_iff_prefixRank_le _).mpr (hcap.trans h)
    exact ⟨mps, congrFun hm⟩

/-- The prefix which spells the same k-bit word as the suffix. -/
def matchingPrefix (y : ↥(RBM.leftHalf k)ᶜ → Fin 2) : ↥(RBM.leftHalf k) → Fin 2 :=
  fun j => y (RBM.rightHalfEquiv k ((RBM.leftHalfEquiv k).symm j))

/-- Under the uniform distribution on target words, expected deficit of
conditional probability at the exact copy is at least 1-D/2^k. With
positive-mass prefixes, this deficit is TV distance to the target point mass. -/
theorem openMPS_copy_deficit {D : ℕ} (mps : OpenMPS (2 * k) D) (ε : ℝ)
    (h : (∑ y : ↥(RBM.leftHalf k)ᶜ → Fin 2, (1 - BornCopy.conditionalProb
      (RBM.bipartitionMatrix (RBM.leftHalf k) mps.eval)ᵀ y (matchingPrefix y))) ≤ 2 ^ k * ε) :
    (2 : ℝ) ^ k * (1 - ε) ≤ D := by
  have hcard : Fintype.card (↥(RBM.leftHalf k)ᶜ → Fin 2) = 2 ^ k := by
    rw [Fintype.card_fun, Fintype.card_fin, ← Fintype.card_congr (RBM.rightHalfEquiv k),
      Fintype.card_fin]
  have hmass := BornCopy.openMPS_conditional_mass_le mps k matchingPrefix
  change (∑ y : ↥(RBM.leftHalf k)ᶜ → Fin 2, BornCopy.conditionalProb
    (RBM.bipartitionMatrix (RBM.leftHalf k) mps.eval)ᵀ y (matchingPrefix y)) ≤ (D : ℝ) at hmass
  rw [Finset.sum_sub_distrib] at h
  simp only [Finset.sum_const, Finset.card_univ, hcard, nsmul_eq_mul, Nat.cast_pow, Nat.cast_ofNat,
    mul_one] at h
  linarith

end RigorousNN.Autoregressive.Evidence.PairedEquality
