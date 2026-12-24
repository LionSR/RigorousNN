/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Data.Nat.Log
import RigorousNN.NN.EdgeCount
import RigorousNN.NN.Lipschitz

/-!
# Native Softplus Architectures and Log-Sum-Exp Layer Combinators

Reusable native `RigorousNN.NN.Layer` infrastructure for `softplus` networks:

1. **Softplus architectures and uniform ReLU → softplus replacement**:
   * `Layer.IsSoftplus`, `Layer.IsReLUOrSoftplus` — pure softplus and mixed ReLU/softplus
     architectures over `Layer`.
   * `abs_scaledSoftplus_sub_relu_le`, `Layer.toSoftplus`, `Layer.toSoftplusErrConst` —
     structural replacement of ReLU activations by `t ↦ softplus (δ * t) / δ` preserving
     depth and neuron count identically.
   * `Layer.toSoftplus_uniform_approx_of_isReLUOrSoftplus`,
     `Layer.exists_softplus_approx_of_isReLUOrSoftplus`,
     `Layer.exists_softplus_approx_of_isReLU` — global uniform approximation by pure softplus
     layers of identical depth and neuron count.
2. **Exact log-space `softplus` sum-tree gadgets**:
   * `reindexLayer`, `stackOutputs` — coordinate reindexing and vertical output stacking.
   * `logAddLayer` — `1`-neuron softplus layer computing
     `x₀ + softplus (x₁ - x₀) = log (e^{x₀} + e^{x₁})`.
   * `logSumTree` — balanced binary tree of `k` softplus units and depth `≤ ⌈log₂(k + 1)⌉`
     computing `log (∑ exp x_i)` identically.
   * `logWeightedSumRow` — sparse log-space weighted sum row.
-/

open scoped BigOperators

namespace RigorousNN

/-! ## Part 1: Native Softplus Layer Predicate & ReLU → Softplus Smooth Replacement -/

namespace NN

/-- Uniform scaled softplus approximation of ReLU: for `δ > 0`,
`|softplus (δ * t) / δ - relu t| ≤ log 2 / δ` for all `t : ℝ`. -/
lemma abs_scaledSoftplus_sub_relu_le {δ : ℝ} (hδ : 0 < δ) (t : ℝ) :
    |softplus (δ * t) / δ - relu t| ≤ Real.log 2 / δ := by
  have hrelu : relu (δ * t) = δ * relu t := by
    unfold relu
    rw [← mul_zero δ, ← mul_max_of_nonneg t 0 hδ.le, mul_zero]
  have hdiff : softplus (δ * t) / δ - relu t = (softplus (δ * t) - relu (δ * t)) / δ := by
    rw [hrelu]
    field_simp [hδ.ne']
  rw [hdiff, abs_div, abs_of_pos hδ]
  exact div_le_div_of_nonneg_right (abs_softplus_sub_relu_le (δ * t)) hδ.le

namespace Layer

open scoped RigorousNN.NN.Layer

/-- A softplus architecture: built from dense layers, softplus activations, identities,
sequential and parallel composition, concatenation, and skip connections. -/
def IsSoftplus : {a b : ℕ} → Layer a b → Prop
  | _, _, .dense _ _ => True
  | _, _, .act σ => σ = NN.softplus
  | _, _, .softmax => False
  | _, _, .layerNorm _ _ _ => False
  | _, _, .rmsNorm _ _ => False
  | _, _, .glu _ => False
  | _, _, .maxPool => False
  | _, _, .identity => True
  | _, _, .seq l₁ l₂ => l₁.IsSoftplus ∧ l₂.IsSoftplus
  | _, _, .par l₁ l₂ => l₁.IsSoftplus ∧ l₂.IsSoftplus
  | _, _, .concat l₁ l₂ => l₁.IsSoftplus ∧ l₂.IsSoftplus
  | _, _, .residual l => l.IsSoftplus

/-- Every dense layer is a softplus architecture. -/
lemma isSoftplus_dense {a b : ℕ} (W : Fin b → Fin a → ℝ) (bias : Fin b → ℝ) :
    (dense W bias).IsSoftplus := trivial

/-- The softplus activation layer is a softplus architecture. -/
lemma isSoftplus_softplus {a : ℕ} : (softplus : Layer a a).IsSoftplus := rfl

/-- The identity layer is a softplus architecture. -/
lemma isSoftplus_identity {a : ℕ} : (identity : Layer a a).IsSoftplus := trivial

/-- Sequential composition preserves `IsSoftplus`. -/
lemma IsSoftplus.seq {a b c : ℕ} {l₁ : Layer a b} {l₂ : Layer b c}
    (h₁ : l₁.IsSoftplus) (h₂ : l₂.IsSoftplus) : (l₁ ⨟ l₂).IsSoftplus := ⟨h₁, h₂⟩

/-- Parallel composition preserves `IsSoftplus`. -/
lemma IsSoftplus.par {a b c d : ℕ} {l₁ : Layer a b} {l₂ : Layer c d}
    (h₁ : l₁.IsSoftplus) (h₂ : l₂.IsSoftplus) : (Layer.par l₁ l₂).IsSoftplus := ⟨h₁, h₂⟩

/-- Concatenation preserves `IsSoftplus`. -/
lemma IsSoftplus.concat {a b c : ℕ} {l₁ : Layer a b} {l₂ : Layer a c}
    (h₁ : l₁.IsSoftplus) (h₂ : l₂.IsSoftplus) : (Layer.concat l₁ l₂).IsSoftplus := ⟨h₁, h₂⟩

/-- Skip connections preserve `IsSoftplus`. -/
lemma IsSoftplus.residual {a : ℕ} {l : Layer a a} (h : l.IsSoftplus) :
    (Layer.residual l).IsSoftplus := h

/-- Every softplus architecture computes a continuous function (`IsContinuous`). -/
lemma IsSoftplus.isContinuous {a b : ℕ} {l : Layer a b} (h : l.IsSoftplus) : l.IsContinuous := by
  induction l with
  | dense _ _ => trivial
  | act σ =>
    have hσ : σ = NN.softplus := h
    rw [hσ]
    exact NN.continuous_softplus
  | softmax => exact False.elim h
  | layerNorm _ _ _ => exact False.elim h
  | rmsNorm _ _ => exact False.elim h
  | glu _ => exact False.elim h
  | maxPool => exact False.elim h
  | identity => trivial
  | seq _ _ ih₁ ih₂ => exact ⟨ih₁ h.1, ih₂ h.2⟩
  | par _ _ ih₁ ih₂ => exact ⟨ih₁ h.1, ih₂ h.2⟩
  | concat _ _ ih₁ ih₂ => exact ⟨ih₁ h.1, ih₂ h.2⟩
  | residual _ ih => exact ih h

/-- A mixed ReLU/softplus architecture: built from dense layers, ReLU or softplus activations,
identities, sequential and parallel composition, concatenation, and skip connections. -/
def IsReLUOrSoftplus : {a b : ℕ} → Layer a b → Prop
  | _, _, .dense _ _ => True
  | _, _, .act σ => σ = NN.relu ∨ σ = NN.softplus
  | _, _, .softmax => False
  | _, _, .layerNorm _ _ _ => False
  | _, _, .rmsNorm _ _ => False
  | _, _, .glu _ => False
  | _, _, .maxPool => False
  | _, _, .identity => True
  | _, _, .seq l₁ l₂ => l₁.IsReLUOrSoftplus ∧ l₂.IsReLUOrSoftplus
  | _, _, .par l₁ l₂ => l₁.IsReLUOrSoftplus ∧ l₂.IsReLUOrSoftplus
  | _, _, .concat l₁ l₂ => l₁.IsReLUOrSoftplus ∧ l₂.IsReLUOrSoftplus
  | _, _, .residual l => l.IsReLUOrSoftplus

lemma IsReLU.isReLUOrSoftplus {a b : ℕ} {l : Layer a b} (h : l.IsReLU) :
    l.IsReLUOrSoftplus := by
  induction l with
  | dense _ _ => trivial
  | act _ => exact Or.inl h
  | softmax => exact False.elim h
  | layerNorm _ _ _ => exact False.elim h
  | rmsNorm _ _ => exact False.elim h
  | glu _ => exact False.elim h
  | maxPool => exact False.elim h
  | identity => trivial
  | seq _ _ ih₁ ih₂ => exact ⟨ih₁ h.1, ih₂ h.2⟩
  | par _ _ ih₁ ih₂ => exact ⟨ih₁ h.1, ih₂ h.2⟩
  | concat _ _ ih₁ ih₂ => exact ⟨ih₁ h.1, ih₂ h.2⟩
  | residual _ ih => exact ih h

lemma IsSoftplus.isReLUOrSoftplus {a b : ℕ} {l : Layer a b} (h : l.IsSoftplus) :
    l.IsReLUOrSoftplus := by
  induction l with
  | dense _ _ => trivial
  | act _ => exact Or.inr h
  | softmax => exact False.elim h
  | layerNorm _ _ _ => exact False.elim h
  | rmsNorm _ _ => exact False.elim h
  | glu _ => exact False.elim h
  | maxPool => exact False.elim h
  | identity => trivial
  | seq _ _ ih₁ ih₂ => exact ⟨ih₁ h.1, ih₂ h.2⟩
  | par _ _ ih₁ ih₂ => exact ⟨ih₁ h.1, ih₂ h.2⟩
  | concat _ _ ih₁ ih₂ => exact ⟨ih₁ h.1, ih₂ h.2⟩
  | residual _ ih => exact ih h

lemma hasLip_of_isReLUOrSoftplus {a b : ℕ} {l : Layer a b} (h : l.IsReLUOrSoftplus) :
    l.HasLip l.reluLipConst := by
  induction l with
  | dense W bias => exact HasLip.dense W bias
  | act σ =>
    rcases h with rfl | rfl
    · exact HasLip.act lipschitzWith_relu
    · exact HasLip.act lipschitzWith_softplus
  | softmax => exact False.elim h
  | layerNorm _ _ _ => exact False.elim h
  | rmsNorm _ _ => exact False.elim h
  | glu _ => exact False.elim h
  | maxPool => exact False.elim h
  | identity => exact HasLip.identity
  | seq _ _ ih₁ ih₂ => exact HasLip.seq (ih₁ h.1) (ih₂ h.2)
  | par _ _ ih₁ ih₂ => exact HasLip.par (ih₁ h.1) (ih₂ h.2)
  | concat _ _ ih₁ ih₂ => exact HasLip.concat (ih₁ h.1) (ih₂ h.2)
  | residual _ ih => exact HasLip.residual (ih h)

/-- Smoothly replace every non-softplus pointwise activation in a layer by the scaled softplus
`t ↦ softplus (δ * t) / δ` via diagonal pre- and post-scaling dense layers, leaving existing
`Layer.softplus` activations untouched. -/
noncomputable def toSoftplus (δ : ℝ) : {a b : ℕ} → Layer a b → Layer a b
  | _, _, .dense W bias => .dense W bias
  | _, _, .act σ =>
      open Classical in
      if σ = NN.softplus then .act NN.softplus
      else
        .dense (fun j i => if j = i then δ else 0) 0 ⨟
          Layer.softplus ⨟
          .dense (fun j i => if j = i then 1 / δ else 0) 0
  | _, _, .softmax => .softmax
  | _, _, .layerNorm γ β ε => .layerNorm γ β ε
  | _, _, .rmsNorm γ ε => .rmsNorm γ ε
  | _, _, .glu σ => .glu σ
  | _, _, .maxPool => .maxPool
  | _, _, .identity => .identity
  | _, _, .seq l₁ l₂ => (l₁.toSoftplus δ) ⨟ (l₂.toSoftplus δ)
  | _, _, .par l₁ l₂ => .par (l₁.toSoftplus δ) (l₂.toSoftplus δ)
  | _, _, .concat l₁ l₂ => .concat (l₁.toSoftplus δ) (l₂.toSoftplus δ)
  | _, _, .residual l => .residual (l.toSoftplus δ)

/-- Replacing ReLU activations by scaled softplus in a mixed ReLU/softplus architecture
produces a pure softplus architecture. -/
lemma toSoftplus_isSoftplus_of_isReLUOrSoftplus {a b : ℕ} {l : Layer a b}
    (h : l.IsReLUOrSoftplus) (δ : ℝ) : (l.toSoftplus δ).IsSoftplus := by
  induction l with
  | dense _ _ => trivial
  | act σ =>
    classical
    unfold toSoftplus
    split_ifs
    · exact rfl
    · exact ⟨⟨trivial, rfl⟩, trivial⟩
  | softmax => exact False.elim h
  | layerNorm _ _ _ => exact False.elim h
  | rmsNorm _ _ => exact False.elim h
  | glu _ => exact False.elim h
  | maxPool => exact False.elim h
  | identity => trivial
  | seq _ _ ih₁ ih₂ => exact ⟨ih₁ h.1, ih₂ h.2⟩
  | par _ _ ih₁ ih₂ => exact ⟨ih₁ h.1, ih₂ h.2⟩
  | concat _ _ ih₁ ih₂ => exact ⟨ih₁ h.1, ih₂ h.2⟩
  | residual _ ih => exact ih h

/-- Replacing ReLU activations by scaled softplus produces a softplus architecture. -/
lemma toSoftplus_isSoftplus {a b : ℕ} {l : Layer a b} (h : l.IsReLU) (δ : ℝ) :
    (l.toSoftplus δ).IsSoftplus :=
  toSoftplus_isSoftplus_of_isReLUOrSoftplus h.isReLUOrSoftplus δ

/-- `toSoftplus` preserves nonlinear depth exactly. -/
lemma toSoftplus_depth {a b : ℕ} (l : Layer a b) (δ : ℝ) :
    (l.toSoftplus δ).depth = l.depth := by
  induction l with
  | dense _ _ => rfl
  | act σ =>
    classical
    unfold toSoftplus
    split_ifs <;> rfl
  | softmax => rfl
  | layerNorm _ _ _ => rfl
  | rmsNorm _ _ => rfl
  | glu _ => rfl
  | maxPool => rfl
  | identity => rfl
  | seq l₁ l₂ ih₁ ih₂ =>
    change (l₁.toSoftplus δ).depth + (l₂.toSoftplus δ).depth = l₁.depth + l₂.depth
    rw [ih₁, ih₂]
  | par l₁ l₂ ih₁ ih₂ =>
    change max (l₁.toSoftplus δ).depth (l₂.toSoftplus δ).depth = max l₁.depth l₂.depth
    rw [ih₁, ih₂]
  | concat l₁ l₂ ih₁ ih₂ =>
    change max (l₁.toSoftplus δ).depth (l₂.toSoftplus δ).depth = max l₁.depth l₂.depth
    rw [ih₁, ih₂]
  | residual _ ih => exact ih

/-- `toSoftplus` preserves the total number of nonlinear neurons exactly. -/
lemma toSoftplus_numNeurons {a b : ℕ} (l : Layer a b) (δ : ℝ) :
    (l.toSoftplus δ).numNeurons = l.numNeurons := by
  induction l with
  | dense _ _ => rfl
  | act σ =>
    classical
    unfold toSoftplus
    split_ifs <;> simp [numNeurons, softplus]
  | softmax => rfl
  | layerNorm _ _ _ => rfl
  | rmsNorm _ _ => rfl
  | glu _ => rfl
  | maxPool => rfl
  | identity => rfl
  | seq l₁ l₂ ih₁ ih₂ =>
    change (l₁.toSoftplus δ).numNeurons + (l₂.toSoftplus δ).numNeurons =
      l₁.numNeurons + l₂.numNeurons
    rw [ih₁, ih₂]
  | par l₁ l₂ ih₁ ih₂ =>
    change (l₁.toSoftplus δ).numNeurons + (l₂.toSoftplus δ).numNeurons =
      l₁.numNeurons + l₂.numNeurons
    rw [ih₁, ih₂]
  | concat l₁ l₂ ih₁ ih₂ =>
    change (l₁.toSoftplus δ).numNeurons + (l₂.toSoftplus δ).numNeurons =
      l₁.numNeurons + l₂.numNeurons
    rw [ih₁, ih₂]
  | residual _ ih => exact ih

/-- Structural amplification constant for the uniform `ℓ∞` approximation error incurred by
`Layer.toSoftplus`, computed recursively via `Layer.reluLipConst`. -/
noncomputable def toSoftplusErrConst : {a b : ℕ} → Layer a b → ℝ
  | _, _, .dense _ _ => 0
  | _, _, .act _ => 1
  | _, _, .softmax => 0
  | _, _, .layerNorm _ _ _ => 0
  | _, _, .rmsNorm _ _ => 0
  | _, _, .glu _ => 0
  | _, _, .maxPool => 0
  | _, _, .identity => 0
  | _, _, .seq l₁ l₂ => l₂.toSoftplusErrConst + (l₂.reluLipConst : ℝ) * l₁.toSoftplusErrConst
  | _, _, .par l₁ l₂ => max l₁.toSoftplusErrConst l₂.toSoftplusErrConst
  | _, _, .concat l₁ l₂ => max l₁.toSoftplusErrConst l₂.toSoftplusErrConst
  | _, _, .residual l => l.toSoftplusErrConst

/-- The structural softplus error constant is always nonnegative. -/
lemma toSoftplusErrConst_nonneg {a b : ℕ} (l : Layer a b) : 0 ≤ l.toSoftplusErrConst := by
  induction l with
  | dense _ _ => exact le_rfl
  | act _ => exact zero_le_one
  | softmax => exact le_rfl
  | layerNorm _ _ _ => exact le_rfl
  | rmsNorm _ _ => exact le_rfl
  | glu _ => exact le_rfl
  | maxPool => exact le_rfl
  | identity => exact le_rfl
  | seq l₁ l₂ ih₁ ih₂ =>
    exact add_nonneg ih₂ (mul_nonneg l₂.reluLipConst.coe_nonneg ih₁)
  | par _ _ ih₁ _ => exact le_trans ih₁ (le_max_left _ _)
  | concat _ _ ih₁ _ => exact le_trans ih₁ (le_max_left _ _)
  | residual _ ih => exact ih

private lemma norm_append_sub_append_le {b d : ℕ}
    (u₁ v₁ : Fin b → ℝ) (u₂ v₂ : Fin d → ℝ) :
    ‖Fin.append u₁ u₂ - Fin.append v₁ v₂‖ ≤ max ‖u₁ - v₁‖ ‖u₂ - v₂‖ := by
  rw [pi_norm_le_iff_of_nonneg (le_trans (norm_nonneg _) (le_max_left _ _))]
  intro j
  refine Fin.addCases (fun i => ?_) (fun i => ?_) j
  · simp only [Pi.sub_apply, Fin.append_left]
    exact (norm_le_pi_norm (u₁ - v₁) i).trans (le_max_left _ _)
  · simp only [Pi.sub_apply, Fin.append_right]
    exact (norm_le_pi_norm (u₂ - v₂) i).trans (le_max_right _ _)

/-- **Uniform mixed ReLU/softplus → softplus approximation bound.** For every layer `l` using
only ReLU and softplus activations, scale `δ > 0`, and input `x`,
`‖(l.toSoftplus δ).eval x - l.eval x‖ ≤ l.toSoftplusErrConst * (log 2 / δ)`. -/
theorem toSoftplus_uniform_approx_of_isReLUOrSoftplus {a b : ℕ} {l : Layer a b}
    (h : l.IsReLUOrSoftplus) {δ : ℝ} (hδ : 0 < δ) (x : Fin a → ℝ) :
    ‖(l.toSoftplus δ).eval x - l.eval x‖ ≤ l.toSoftplusErrConst * (Real.log 2 / δ) := by
  have hη : 0 ≤ Real.log 2 / δ := div_nonneg (Real.log_nonneg (by norm_num)) hδ.le
  induction l with
  | dense _ _ =>
    simp [toSoftplus, toSoftplusErrConst]
  | act σ =>
    classical
    rcases h with rfl | rfl
    · have hne : NN.relu ≠ NN.softplus := by
        intro heq
        have h0 : NN.relu 0 = NN.softplus 0 := congrArg (fun f => f 0) heq
        have hpos : (0 : ℝ) < Real.log 2 := Real.log_pos (by norm_num)
        simp [NN.relu, NN.softplus] at h0
        norm_num at h0
        linarith
      rw [toSoftplusErrConst, one_mul, pi_norm_le_iff_of_nonneg hη]
      intro j
      have heval : ((act NN.relu).toSoftplus δ).eval x j = NN.softplus (δ * x j) / δ := by
        simp only [toSoftplus, hne, ↓reduceIte, eval_seq, eval_dense, eval_act, softplus,
          Pi.zero_apply, add_zero, ite_mul, zero_mul, Finset.sum_ite_eq, Finset.mem_univ, one_div]
        rw [inv_mul_eq_div]
      rw [Pi.sub_apply, Real.norm_eq_abs, heval, eval_act]
      exact abs_scaledSoftplus_sub_relu_le hδ (x j)
    · simp only [toSoftplus, ↓reduceIte, sub_self, norm_zero, toSoftplusErrConst, one_mul]
      exact hη
  | softmax => exact False.elim h
  | layerNorm _ _ _ => exact False.elim h
  | rmsNorm _ _ => exact False.elim h
  | glu _ => exact False.elim h
  | maxPool => exact False.elim h
  | identity =>
    simp [toSoftplus, toSoftplusErrConst]
  | seq l₁ l₂ ih₁ ih₂ =>
    simp only [toSoftplus, eval_seq, toSoftplusErrConst]
    calc ‖(l₂.toSoftplus δ).eval ((l₁.toSoftplus δ).eval x) - l₂.eval (l₁.eval x)‖
        ≤ ‖(l₂.toSoftplus δ).eval ((l₁.toSoftplus δ).eval x) -
            l₂.eval ((l₁.toSoftplus δ).eval x)‖ +
          ‖l₂.eval ((l₁.toSoftplus δ).eval x) - l₂.eval (l₁.eval x)‖ :=
            norm_sub_le_norm_sub_add_norm_sub _ _ _
      _ ≤ l₂.toSoftplusErrConst * (Real.log 2 / δ) +
          (l₂.reluLipConst : ℝ) * ‖(l₁.toSoftplus δ).eval x - l₁.eval x‖ :=
            add_le_add (ih₂ h.2 _) (norm_eval_sub_le (hasLip_of_isReLUOrSoftplus h.2) _ _)
      _ ≤ l₂.toSoftplusErrConst * (Real.log 2 / δ) +
          (l₂.reluLipConst : ℝ) * (l₁.toSoftplusErrConst * (Real.log 2 / δ)) :=
            add_le_add le_rfl (mul_le_mul_of_nonneg_left (ih₁ h.1 x) l₂.reluLipConst.coe_nonneg)
      _ = (l₂.toSoftplusErrConst + (l₂.reluLipConst : ℝ) * l₁.toSoftplusErrConst) *
            (Real.log 2 / δ) := by ring
  | par l₁ l₂ ih₁ ih₂ =>
    simp only [toSoftplus, eval_par, toSoftplusErrConst]
    calc ‖Fin.append ((l₁.toSoftplus δ).eval fun i => x (Fin.castAdd _ i))
            ((l₂.toSoftplus δ).eval fun i => x (Fin.natAdd _ i)) -
          Fin.append (l₁.eval fun i => x (Fin.castAdd _ i))
            (l₂.eval fun i => x (Fin.natAdd _ i))‖
        ≤ max ‖(l₁.toSoftplus δ).eval (fun i => x (Fin.castAdd _ i)) -
                l₁.eval (fun i => x (Fin.castAdd _ i))‖
              ‖(l₂.toSoftplus δ).eval (fun i => x (Fin.natAdd _ i)) -
                l₂.eval (fun i => x (Fin.natAdd _ i))‖ :=
            norm_append_sub_append_le _ _ _ _
      _ ≤ max (l₁.toSoftplusErrConst * (Real.log 2 / δ))
              (l₂.toSoftplusErrConst * (Real.log 2 / δ)) :=
            max_le_max (ih₁ h.1 _) (ih₂ h.2 _)
      _ = max l₁.toSoftplusErrConst l₂.toSoftplusErrConst * (Real.log 2 / δ) :=
            (max_mul_of_nonneg _ _ hη).symm
  | concat l₁ l₂ ih₁ ih₂ =>
    simp only [toSoftplus, eval_concat, toSoftplusErrConst]
    calc ‖Fin.append ((l₁.toSoftplus δ).eval x) ((l₂.toSoftplus δ).eval x) -
          Fin.append (l₁.eval x) (l₂.eval x)‖
        ≤ max ‖(l₁.toSoftplus δ).eval x - l₁.eval x‖
              ‖(l₂.toSoftplus δ).eval x - l₂.eval x‖ :=
            norm_append_sub_append_le _ _ _ _
      _ ≤ max (l₁.toSoftplusErrConst * (Real.log 2 / δ))
              (l₂.toSoftplusErrConst * (Real.log 2 / δ)) :=
            max_le_max (ih₁ h.1 x) (ih₂ h.2 x)
      _ = max l₁.toSoftplusErrConst l₂.toSoftplusErrConst * (Real.log 2 / δ) :=
            (max_mul_of_nonneg _ _ hη).symm
  | residual l ih =>
    have hsub : (residual (l.toSoftplus δ)).eval x - (residual l).eval x =
        (l.toSoftplus δ).eval x - l.eval x := by
      ext j
      simp only [Pi.sub_apply, eval_residual]
      ring
    simp only [toSoftplus, toSoftplusErrConst, hsub]
    exact ih h x

/-- **Uniform ReLU → softplus approximation bound.** For every ReLU layer `l`, scale `δ > 0`,
and input `x`, `‖(l.toSoftplus δ).eval x - l.eval x‖ ≤ l.toSoftplusErrConst * (log 2 / δ)`. -/
theorem toSoftplus_uniform_approx {a b : ℕ} {l : Layer a b} (h : l.IsReLU)
    {δ : ℝ} (hδ : 0 < δ) (x : Fin a → ℝ) :
    ‖(l.toSoftplus δ).eval x - l.eval x‖ ≤ l.toSoftplusErrConst * (Real.log 2 / δ) :=
  toSoftplus_uniform_approx_of_isReLUOrSoftplus h.isReLUOrSoftplus hδ x

/-- A mixed ReLU/softplus network has at most as many edges as parameters and units together. -/
lemma IsReLUOrSoftplus.numEdges_le {a b : ℕ} {l : Layer a b} (h : l.IsReLUOrSoftplus) :
    l.numEdges ≤ l.numParams + l.numNeurons := by
  induction l with
  | dense W β => exact (numEdges_dense_le W β).trans (Nat.le_add_right _ _)
  | act σ => exact (Nat.zero_add _).ge
  | identity => exact Nat.zero_le _
  | softmax | layerNorm | rmsNorm | glu | maxPool => exact h.elim
  | seq l₁ l₂ h₁ h₂ | par l₁ l₂ h₁ h₂ | concat l₁ l₂ h₁ h₂ =>
    exact (Nat.add_le_add (h₁ h.1) (h₂ h.2)).trans_eq (Nat.add_add_add_comm _ _ _ _)
  | residual l ih => exact ih h

/-- Replacing each ReLU unit by a rescaled softplus unit triples its edge count at most. -/
lemma toSoftplus_numEdges_le {a b : ℕ} (l : Layer a b) (δ : ℝ) :
    (l.toSoftplus δ).numEdges ≤ 3 * l.numEdges := by
  induction l with
  | dense | softmax | layerNorm | rmsNorm | glu | maxPool | identity =>
    exact Nat.le_mul_of_pos_left _ (by norm_num)
  | @act a σ =>
    unfold toSoftplus
    split_ifs
    · exact Nat.le_mul_of_pos_left _ (by norm_num)
    · have h₁ := numEdges_diag_le (a := a) δ 0
      have h₂ := numEdges_diag_le (a := a) (1 / δ) 0
      simp only [Layer.softplus, numEdges_seq, numEdges_act]
      omega
  | seq l₁ l₂ h₁ h₂ | par l₁ l₂ h₁ h₂ | concat l₁ l₂ h₁ h₂ =>
    exact (Nat.add_le_add h₁ h₂).trans_eq (Nat.mul_add 3 _ _).symm
  | residual l h => exact h

/-- **Global uniform mixed ReLU/softplus → softplus replacement.** Every mixed ReLU/softplus
`Layer` can be approximated uniformly on all of `ℝ^a` to any precision `ε > 0` by a pure
softplus `Layer` of the exact same depth and neuron count, with at most three times the edges. -/
theorem exists_softplus_approx_of_isReLUOrSoftplus {a b : ℕ} {l : Layer a b}
    (h : l.IsReLUOrSoftplus) {ε : ℝ} (hε : 0 < ε) :
    ∃ l' : Layer a b, l'.IsSoftplus ∧ l'.depth = l.depth ∧
      l'.numNeurons = l.numNeurons ∧ l'.numEdges ≤ 3 * l.numEdges ∧ ∀ x : Fin a → ℝ, ‖l'.eval x - l.eval x‖ ≤ ε := by
  have hC : 0 ≤ l.toSoftplusErrConst := toSoftplusErrConst_nonneg l
  have hC1 : 0 < l.toSoftplusErrConst + 1 := by linarith
  have hlog2 : 0 < Real.log 2 := Real.log_pos (by norm_num)
  let δ : ℝ := (l.toSoftplusErrConst + 1) * Real.log 2 / ε
  have hδ : 0 < δ := div_pos (mul_pos hC1 hlog2) hε
  refine ⟨l.toSoftplus δ, toSoftplus_isSoftplus_of_isReLUOrSoftplus h δ, toSoftplus_depth l δ,
    toSoftplus_numNeurons l δ, toSoftplus_numEdges_le l δ, fun x => ?_⟩
  have happrox := toSoftplus_uniform_approx_of_isReLUOrSoftplus h hδ x
  have hle : l.toSoftplusErrConst * (Real.log 2 / δ) ≤ ε := by
    have hsimp : l.toSoftplusErrConst * (Real.log 2 / δ) =
        (l.toSoftplusErrConst / (l.toSoftplusErrConst + 1)) * ε := by
      simp only [δ]
      field_simp [hC1.ne', hlog2.ne', hε.ne']
    rw [hsimp]
    have hfrac : l.toSoftplusErrConst / (l.toSoftplusErrConst + 1) ≤ 1 := by
      rw [div_le_one hC1]
      linarith
    nlinarith
  exact happrox.trans hle

/-- **Global uniform ReLU → softplus replacement.** Every ReLU `Layer` can be approximated
uniformly on all of `ℝ^a` to any precision `ε > 0` by a softplus `Layer` of the exact same
depth and neuron count. -/
theorem exists_softplus_approx_of_isReLU {a b : ℕ} {l : Layer a b} (h : l.IsReLU)
    {ε : ℝ} (hε : 0 < ε) :
    ∃ l' : Layer a b, l'.IsSoftplus ∧ l'.depth = l.depth ∧
      l'.numNeurons = l.numNeurons ∧ l'.numEdges ≤ 3 * l.numEdges ∧ ∀ x : Fin a → ℝ, ‖l'.eval x - l.eval x‖ ≤ ε :=
  exists_softplus_approx_of_isReLUOrSoftplus h.isReLUOrSoftplus hε

end Layer
end NN

/-! ## Part 2: Exact Log-Space `softplus` Sum-Tree Gadget -/

namespace NN

open scoped RigorousNN.NN.Layer

/-- Linear coordinate reindexing layer `x ↦ x ∘ f`. -/
def reindexLayer {a b : ℕ} (f : Fin b → Fin a) : Layer a b :=
  Layer.dense (fun j i => if f j = i then 1 else 0) 0

@[simp] lemma reindexLayer_eval {a b : ℕ} (f : Fin b → Fin a) (x : Fin a → ℝ) (j : Fin b) :
    (reindexLayer f).eval x j = x (f j) := by
  simp [reindexLayer]

lemma reindexLayer_isSoftplus {a b : ℕ} (f : Fin b → Fin a) :
    (reindexLayer f).IsSoftplus := trivial

lemma reindexLayer_depth {a b : ℕ} (f : Fin b → Fin a) : (reindexLayer f).depth = 0 := rfl

/-- Reindexing copies coordinates and has no edges. -/
lemma reindexLayer_numEdges {a b : ℕ} (f : Fin b → Fin a) : (reindexLayer f).numEdges = 0 := by
  have hw (j : Fin b) : (fun i => if f j = i then (1 : ℝ) else 0) = Pi.single (f j) 1 := by
    funext i
    simp [Pi.single_apply, eq_comm]
  simp [reindexLayer, Layer.numEdges_dense, hw, Layer.rowEdges_single]

lemma reindexLayer_numNeurons {a b : ℕ} (f : Fin b → Fin a) :
    (reindexLayer f).numNeurons = 0 := rfl

/-- Stack `b` scalar-output layers `Fin b → Layer a 1` into a single `Layer a b` via
`Layer.concat`. -/
def stackOutputs {a : ℕ} : {b : ℕ} → (Fin b → Layer a 1) → Layer a b
  | 0, _ => Layer.dense Fin.elim0 Fin.elim0
  | b + 1, f => Layer.concat (stackOutputs fun j : Fin b => f j.castSucc) (f (Fin.last b))

lemma stackOutputs_eval {a : ℕ} :
    {b : ℕ} → (f : Fin b → Layer a 1) → (x : Fin a → ℝ) → (j : Fin b) →
      (stackOutputs f).eval x j = (f j).eval x 0
  | 0, _, _, j => j.elim0
  | b + 1, f, x, j => by
    refine Fin.lastCases ?_ (fun i => ?_) j
    · change Fin.append _ ((f (Fin.last b)).eval x) (Fin.natAdd b 0) = _
      rw [Fin.append_right]
    · change Fin.append ((stackOutputs fun k : Fin b => f k.castSucc).eval x) _
        (Fin.castAdd 1 i) = _
      rw [Fin.append_left]
      exact stackOutputs_eval (fun k : Fin b => f k.castSucc) x i

lemma stackOutputs_isSoftplus {a : ℕ} :
    {b : ℕ} → {f : Fin b → Layer a 1} → (∀ j, (f j).IsSoftplus) → (stackOutputs f).IsSoftplus
  | 0, _, _ => trivial
  | b + 1, _, hf => ⟨stackOutputs_isSoftplus fun j => hf j.castSucc, hf (Fin.last b)⟩

lemma stackOutputs_depth_le {a : ℕ} :
    {b : ℕ} → {f : Fin b → Layer a 1} → {d : ℕ} → (∀ j, (f j).depth ≤ d) →
      (stackOutputs f).depth ≤ d
  | 0, _, _, _ => Nat.zero_le _
  | b + 1, _, _, hd =>
    max_le (stackOutputs_depth_le fun j => hd j.castSucc) (hd (Fin.last b))

lemma stackOutputs_numNeurons {a : ℕ} :
    {b : ℕ} → (f : Fin b → Layer a 1) →
      (stackOutputs f).numNeurons = ∑ j : Fin b, (f j).numNeurons
  | 0, _ => rfl
  | b + 1, f => by
    change (stackOutputs fun j : Fin b => f j.castSucc).numNeurons +
      (f (Fin.last b)).numNeurons = _
    rw [stackOutputs_numNeurons, Fin.sum_univ_castSucc]

lemma stackOutputs_numEdges {a : ℕ} :
    {b : ℕ} → (f : Fin b → Layer a 1) → (stackOutputs f).numEdges = ∑ j, (f j).numEdges
  | 0, _ => rfl
  | b + 1, f => by
    rw [stackOutputs, Layer.numEdges_concat, stackOutputs_numEdges, Fin.sum_univ_castSucc]

/-- Exact log-space addition layer (Eq. 1 of Sharir–Shashua–Carleo 2022):
`(x₀, x₁) ↦ x₀ + softplus (x₁ - x₀) = log (exp x₀ + exp x₁)`. -/
noncomputable def logAddLayer : Layer 2 1 :=
  Layer.concat
    (Layer.dense (fun (_ : Fin 1) (i : Fin 2) => if i = 0 then 1 else 0) 0)
    (Layer.dense (fun (_ : Fin 1) (i : Fin 2) => if i = 0 then -1 else 1) 0 ⨟ Layer.softplus) ⨟
  Layer.dense (fun (_ : Fin 1) (_ : Fin (1 + 1)) => 1) 0

lemma logAddLayer_isSoftplus : logAddLayer.IsSoftplus :=
  ⟨⟨trivial, ⟨trivial, rfl⟩⟩, trivial⟩

lemma logAddLayer_depth : logAddLayer.depth = 1 := rfl

lemma logAddLayer_numNeurons : logAddLayer.numNeurons = 1 := rfl

lemma logAddLayer_numEdges_le : logAddLayer.numEdges ≤ 5 := by
  have h₀ : (Layer.dense (fun (_ : Fin 1) (i : Fin 2) => if i = 0 then (1 : ℝ) else 0) 0).numEdges
      = 0 := by
    have hw : (fun i : Fin 2 => if i = 0 then (1 : ℝ) else 0) = Pi.single 0 1 := by
      funext i
      simp [Pi.single_apply]
    simp [Layer.numEdges_dense, hw, Layer.rowEdges_single]
  have h₁ := Layer.numEdges_dense_le (fun (_ : Fin 1) (i : Fin 2) => if i = 0 then (-1 : ℝ) else 1) 0
  have h₂ := Layer.numEdges_dense_le (fun (_ : Fin 1) (_ : Fin (1 + 1)) => (1 : ℝ)) 0
  simp only [logAddLayer, Layer.softplus, Layer.numEdges_seq, Layer.numEdges_concat,
    Layer.numEdges_act, h₀]
  omega

/-- Exact evaluation formula for `logAddLayer`. -/
lemma logAddLayer_eval (x : Fin 2 → ℝ) :
    logAddLayer.eval x 0 = x 0 + NN.softplus (x 1 - x 0) := by
  unfold logAddLayer
  rw [Layer.eval_seq, Layer.eval_dense, Fin.sum_univ_add (a := 1) (b := 1)]
  simp only [Layer.eval_concat, Fin.append_left, Fin.append_right, Fin.sum_univ_one,
    Layer.eval_seq, Layer.eval_dense, Layer.eval_act, Layer.softplus, Fin.sum_univ_two,
    Pi.zero_apply, add_zero, one_mul, ↓reduceIte, Fin.one_eq_zero_iff,
    Nat.reduceEqDiff, zero_mul, neg_mul]
  congr 1
  congr 1
  ring

/-- `exp (logAddLayer x) = exp (x 0) + exp (x 1)`. -/
theorem logAddLayer_exp_eq (x : Fin 2 → ℝ) :
    Real.exp (logAddLayer.eval x 0) = Real.exp (x 0) + Real.exp (x 1) := by
  rw [logAddLayer_eval, NN.softplus, Real.exp_add,
    Real.exp_log (add_pos one_pos (Real.exp_pos _)), mul_add, mul_one, ← Real.exp_add]
  congr 2
  ring

/-- On positive inputs `(u, v)` in log space, `logAddLayer` computes `log (u + v)` exactly. -/
theorem logAddLayer_log_eq {u v : ℝ} (hu : 0 < u) (hv : 0 < v) :
    logAddLayer.eval ![Real.log u, Real.log v] 0 = Real.log (u + v) := by
  rw [← Real.log_exp (logAddLayer.eval ![Real.log u, Real.log v] 0), logAddLayer_exp_eq]
  simp only [Matrix.cons_val_zero, Matrix.cons_val_one, Real.exp_log hu, Real.exp_log hv]

/-- Balanced binary softplus sum-tree `Layer (k + 1) 1` computing
`x ↦ log (∑ i : Fin (k + 1), exp (x i))` with exactly `k` softplus units and depth
`≤ Nat.clog 2 (k + 1)`. -/
noncomputable def logSumTree : (k : ℕ) → Layer (k + 1) 1
  | 0 => Layer.identity
  | m + 1 =>
      let l := (m + 2) / 2 - 1
      let r := (m + 2) - (m + 2) / 2 - 1
      reindexLayer (Fin.cast (by omega : (l + 1) + (r + 1) = m + 2)) ⨟
        Layer.par (logSumTree l) (logSumTree r) ⨟
        logAddLayer
termination_by k => k
decreasing_by all_goals omega

lemma logSumTree_isSoftplus (k : ℕ) : (logSumTree k).IsSoftplus := by
  induction k using Nat.strong_induction_on with
  | h k ih =>
    cases k with
    | zero =>
      rw [logSumTree]
      exact Layer.isSoftplus_identity
    | succ m =>
      rw [logSumTree]
      exact ⟨⟨reindexLayer_isSoftplus _, ⟨ih _ (by omega), ih _ (by omega)⟩⟩,
        logAddLayer_isSoftplus⟩

/-- A balanced sum-tree over `k + 1` inputs uses exactly `k` softplus neurons. -/
theorem logSumTree_numNeurons (k : ℕ) : (logSumTree k).numNeurons = k := by
  induction k using Nat.strong_induction_on with
  | h k ih =>
    cases k with
    | zero =>
      rw [logSumTree]
      rfl
    | succ m =>
      rw [logSumTree]
      change 0 + ((logSumTree ((m + 2) / 2 - 1)).numNeurons +
        (logSumTree (m + 2 - (m + 2) / 2 - 1)).numNeurons) + 1 = m + 1
      rw [ih _ (by omega), ih _ (by omega)]
      omega

/-- A balanced sum-tree over `k + 1` inputs has at most `5 k` edges. -/
theorem logSumTree_numEdges_le (k : ℕ) : (logSumTree k).numEdges ≤ 5 * k := by
  induction k using Nat.strong_induction_on with
  | h k ih =>
    cases k with
    | zero =>
      rw [logSumTree]
      exact Nat.zero_le _
    | succ m =>
      rw [logSumTree]
      simp only [Layer.numEdges_seq, Layer.numEdges_par, reindexLayer_numEdges]
      have hl := ih ((m + 2) / 2 - 1) (by omega)
      have hr := ih (m + 2 - (m + 2) / 2 - 1) (by omega)
      have h := logAddLayer_numEdges_le
      omega

/-- A balanced sum-tree over `k + 1` inputs has logarithmic depth `≤ Nat.clog 2 (k + 1)`. -/
theorem logSumTree_depth_le (k : ℕ) : (logSumTree k).depth ≤ Nat.clog 2 (k + 1) := by
  induction k using Nat.strong_induction_on with
  | h k ih =>
    cases k with
    | zero =>
      rw [logSumTree]
      exact Nat.zero_le _
    | succ m =>
      rw [logSumTree]
      set l := (m + 2) / 2 - 1
      set r := (m + 2) - (m + 2) / 2 - 1
      set d := Nat.clog 2 (m + 2)
      have hd_pos : 0 < d := by
        by_contra h0
        have hd0 : d = 0 := by omega
        have hle := Nat.le_pow_clog (by norm_num : 1 < 2) (m + 2)
        rw [show Nat.clog 2 (m + 2) = 0 from hd0, pow_zero] at hle
        omega
      have hpow : m + 2 ≤ 2 * 2 ^ (d - 1) := by
        have hle := Nat.le_pow_clog (by norm_num : 1 < 2) (m + 2)
        have hdeq : d = (d - 1) + 1 := by omega
        rw [show Nat.clog 2 (m + 2) = d from rfl, hdeq, pow_succ'] at hle
        exact hle
      have hl_clog : Nat.clog 2 (l + 1) ≤ d - 1 :=
        (Nat.clog_le_iff_le_pow (by norm_num : 1 < 2)).mpr (by omega)
      have hr_clog : Nat.clog 2 (r + 1) ≤ d - 1 :=
        (Nat.clog_le_iff_le_pow (by norm_num : 1 < 2)).mpr (by omega)
      have h1 : (logSumTree l).depth ≤ d - 1 := (ih l (by omega)).trans hl_clog
      have h2 : (logSumTree r).depth ≤ d - 1 := (ih r (by omega)).trans hr_clog
      change 0 + max (logSumTree l).depth (logSumTree r).depth + 1 ≤ d
      omega

/-- Exact exponential evaluation of `logSumTree`:
`exp ((logSumTree k).eval x 0) = ∑ i : Fin (k + 1), exp (x i)`. -/
theorem logSumTree_eval_exp (k : ℕ) (x : Fin (k + 1) → ℝ) :
    Real.exp ((logSumTree k).eval x 0) = ∑ i : Fin (k + 1), Real.exp (x i) := by
  induction k using Nat.strong_induction_on with
  | h k ih =>
    cases k with
    | zero =>
      rw [logSumTree]
      simp
    | succ m =>
      rw [logSumTree]
      set l := (m + 2) / 2 - 1
      set r := (m + 2) - (m + 2) / 2 - 1
      have hlr : (l + 1) + (r + 1) = m + 2 := by omega
      simp only [Layer.eval_seq, Layer.eval_par, reindexLayer_eval]
      rw [logAddLayer_exp_eq]
      have h0 : Fin.append ((logSumTree l).eval fun i => x (Fin.cast hlr (Fin.castAdd (r + 1) i)))
          ((logSumTree r).eval fun i => x (Fin.cast hlr (Fin.natAdd (l + 1) i))) 0 =
          (logSumTree l).eval (fun i => x (Fin.cast hlr (Fin.castAdd (r + 1) i))) 0 := by
        change Fin.append _ _ (Fin.castAdd 1 (0 : Fin 1)) = _
        exact Fin.append_left _ _ _
      have h1 : Fin.append ((logSumTree l).eval fun i => x (Fin.cast hlr (Fin.castAdd (r + 1) i)))
          ((logSumTree r).eval fun i => x (Fin.cast hlr (Fin.natAdd (l + 1) i))) 1 =
          (logSumTree r).eval (fun i => x (Fin.cast hlr (Fin.natAdd (l + 1) i))) 0 := by
        change Fin.append _ _ (Fin.natAdd 1 (0 : Fin 1)) = _
        exact Fin.append_right _ _ _
      rw [h0, h1, ih l (by omega), ih r (by omega),
        ← Fin.sum_univ_add (f := fun p => Real.exp (x (Fin.cast hlr p)))]
      exact Equiv.sum_comp (finCongr hlr) fun i => Real.exp (x i)

/-- Exact log-space evaluation of `logSumTree` on positive inputs `u`. -/
theorem logSumTree_eval_log (k : ℕ) {u : Fin (k + 1) → ℝ} (hu : ∀ i, 0 < u i) :
    (logSumTree k).eval (fun i => Real.log (u i)) 0 = Real.log (∑ i : Fin (k + 1), u i) := by
  rw [← Real.log_exp ((logSumTree k).eval (fun i => Real.log (u i)) 0), logSumTree_eval_exp]
  congr 1
  exact Finset.sum_congr rfl fun i _ => Real.exp_log (hu i)

/-- Active positive-weight support of a weight vector `w : Fin a → ℝ`. -/
noncomputable def posSupport {a : ℕ} (w : Fin a → ℝ) : Finset (Fin a) := by
  classical exact Finset.univ.filter fun i => 0 < w i

/-- Sparse log-space weighted sum row `Layer a 1` for a nonnegative weight vector `w` with at
least one strictly positive entry `hw`. Shifts active wires by `log (w i)` and sums them with
a balanced `logSumTree`. -/
noncomputable def logWeightedSumRow {a : ℕ} (w : Fin a → ℝ) (hw : ∃ i, 0 < w i) : Layer a 1 :=
  let S := posSupport w
  have hS : 0 < S.card := by
    classical
    obtain ⟨i, hi⟩ := hw
    exact Finset.card_pos.mpr ⟨i, Finset.mem_filter.mpr ⟨Finset.mem_univ i, hi⟩⟩
  let e : Fin (S.card - 1 + 1) ≃ S := (finCongr (Nat.sub_add_cancel hS)).trans S.equivFin.symm
  Layer.dense (fun p i => if (e p).1 = i then 1 else 0) (fun p => Real.log (w (e p).1)) ⨟
    logSumTree (S.card - 1)

lemma logWeightedSumRow_isSoftplus {a : ℕ} (w : Fin a → ℝ) (hw : ∃ i, 0 < w i) :
    (logWeightedSumRow w hw).IsSoftplus :=
  ⟨trivial, logSumTree_isSoftplus _⟩

lemma logWeightedSumRow_depth_le_card {a : ℕ} (w : Fin a → ℝ) (hw : ∃ i, 0 < w i) :
    (logWeightedSumRow w hw).depth ≤ Nat.clog 2 (posSupport w).card := by
  have hS : 0 < (posSupport w).card := by
    classical
    obtain ⟨i, hi⟩ := hw
    exact Finset.card_pos.mpr ⟨i, Finset.mem_filter.mpr ⟨Finset.mem_univ i, hi⟩⟩
  unfold logWeightedSumRow
  change 0 + (logSumTree ((posSupport w).card - 1)).depth ≤ Nat.clog 2 (posSupport w).card
  rw [zero_add]
  simpa only [Nat.sub_add_cancel hS] using logSumTree_depth_le ((posSupport w).card - 1)

lemma logWeightedSumRow_depth_le {a : ℕ} (w : Fin a → ℝ) (hw : ∃ i, 0 < w i) :
    (logWeightedSumRow w hw).depth ≤ Nat.clog 2 a := by
  refine (logWeightedSumRow_depth_le_card w hw).trans (Nat.clog_mono_right 2 ?_)
  simpa only [Fintype.card_fin] using Finset.card_le_univ (posSupport w)

lemma logWeightedSumRow_numNeurons {a : ℕ} (w : Fin a → ℝ) (hw : ∃ i, 0 < w i) :
    (logWeightedSumRow w hw).numNeurons = (posSupport w).card - 1 := by
  unfold logWeightedSumRow
  change 0 + (logSumTree ((posSupport w).card - 1)).numNeurons = _
  rw [zero_add, logSumTree_numNeurons]

/-- A log-space weighted sum over `s` active inputs has at most `6 s` edges. -/
lemma logWeightedSumRow_numEdges_le {a : ℕ} (w : Fin a → ℝ) (hw : ∃ i, 0 < w i) :
    (logWeightedSumRow w hw).numEdges ≤ 6 * (posSupport w).card := by
  have hS : 0 < (posSupport w).card := by
    classical
    obtain ⟨i, hi⟩ := hw
    exact Finset.card_pos.mpr ⟨i, Finset.mem_filter.mpr ⟨Finset.mem_univ i, hi⟩⟩
  have hrow (f : Fin ((posSupport w).card - 1 + 1) → Fin a) (β) :
      (Layer.dense (fun p i => if f p = i then (1 : ℝ) else 0) β).numEdges ≤
        (posSupport w).card - 1 + 1 := by
    refine (Finset.sum_le_card_nsmul Finset.univ (fun p =>
      Layer.rowEdges (fun i => if f p = i then (1 : ℝ) else 0) (β p)) 1
        fun p _ => ?_).trans_eq (by simp)
    exact Layer.rowEdges_le_card (S := {f p}) _ fun i hi => by
      by_contra h
      exact hi (ite_eq_right fun e => h (Finset.mem_singleton.mpr e.symm))
  have htree := logSumTree_numEdges_le ((posSupport w).card - 1)
  unfold logWeightedSumRow
  rw [Layer.numEdges_seq]
  refine (Nat.add_le_add (hrow _ _) htree).trans ?_
  omega

/-- Exact exponential evaluation of `logWeightedSumRow` on log-encoded positive inputs `u`. -/
theorem logWeightedSumRow_eval_exp {a : ℕ} {w : Fin a → ℝ} (hw_nn : ∀ i, 0 ≤ w i)
    (hw : ∃ i, 0 < w i) {u : Fin a → ℝ} (hu : ∀ i, 0 < u i) :
    Real.exp ((logWeightedSumRow w hw).eval (fun i => Real.log (u i)) 0) =
      ∑ i : Fin a, w i * u i := by
  classical
  have hS : 0 < (posSupport w).card := by
    obtain ⟨i, hi⟩ := hw
    exact Finset.card_pos.mpr ⟨i, Finset.mem_filter.mpr ⟨Finset.mem_univ i, hi⟩⟩
  let e : Fin ((posSupport w).card - 1 + 1) ≃ posSupport w :=
    (finCongr (Nat.sub_add_cancel hS)).trans (posSupport w).equivFin.symm
  unfold logWeightedSumRow
  rw [Layer.eval_seq, logSumTree_eval_exp]
  have hterm : ∀ p : Fin ((posSupport w).card - 1 + 1),
      Real.exp ((Layer.dense (fun p i => if (e p).1 = i then 1 else 0)
        (fun p => Real.log (w (e p).1))).eval (fun i => Real.log (u i)) p) =
      w (e p).1 * u (e p).1 := by
    intro p
    simp only [Layer.eval_dense, ite_mul, one_mul, zero_mul, Finset.sum_ite_eq,
      Finset.mem_univ, ↓reduceIte]
    have hwp : 0 < w (e p).1 := by
      have hm := (e p).2
      simp only [posSupport, Finset.mem_filter, Finset.mem_univ, true_and] at hm
      exact hm
    rw [Real.exp_add, Real.exp_log (hu _), Real.exp_log hwp, mul_comm]
  calc ∑ p : Fin ((posSupport w).card - 1 + 1),
        Real.exp ((Layer.dense (fun p i => if (e p).1 = i then 1 else 0)
          (fun p => Real.log (w (e p).1))).eval (fun i => Real.log (u i)) p)
      = ∑ p : Fin ((posSupport w).card - 1 + 1), w (e p).1 * u (e p).1 :=
          Finset.sum_congr rfl fun p _ => hterm p
    _ = ∑ s : posSupport w, w s.1 * u s.1 :=
          Equiv.sum_comp e fun s : posSupport w => w s.1 * u s.1
    _ = ∑ i ∈ posSupport w, w i * u i :=
          Finset.sum_coe_sort (posSupport w) fun i => w i * u i
    _ = ∑ i : Fin a, w i * u i := by
          refine Finset.sum_subset (Finset.subset_univ _) fun i _ hi => ?_
          simp only [posSupport, Finset.mem_filter, Finset.mem_univ, true_and, not_lt] at hi
          have hwi : w i = 0 := le_antisymm hi (hw_nn i)
          rw [hwi, zero_mul]

/-- Exact log-space evaluation of `logWeightedSumRow` on positive inputs `u`. -/
theorem logWeightedSumRow_eval_log {a : ℕ} {w : Fin a → ℝ} (hw_nn : ∀ i, 0 ≤ w i)
    (hw : ∃ i, 0 < w i) {u : Fin a → ℝ} (hu : ∀ i, 0 < u i) :
    (logWeightedSumRow w hw).eval (fun i => Real.log (u i)) 0 =
      Real.log (∑ i : Fin a, w i * u i) := by
  rw [← Real.log_exp ((logWeightedSumRow w hw).eval (fun i => Real.log (u i)) 0),
    logWeightedSumRow_eval_exp hw_nn hw hu]


end NN
end RigorousNN
