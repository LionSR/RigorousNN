/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
import Mathlib.Logic.Equiv.Fin.Basic
import RigorousNN.NN.Activation

/-!
# Composable neural-network layers

A native layer library in the style of `torch.nn`, `flax.nnx`, and `flax.linen`: a network
is a term of the inductive type `Layer a b` (with `a` real inputs and `b` real outputs), its
meaning is the function `Layer.eval`, and structural quantities such as the parameter count
are defined by recursion on the term.

| constructor | library analogue | meaning |
|---|---|---|
| `Layer.dense W b` | `nn.Linear`, `nn.Dense` | `x ↦ W x + b` |
| `Layer.act σ` | `nn.ReLU`, `nn.SiLU`, `nn.GELU`, … | `σ` applied to every coordinate |
| `Layer.softmax` | `nn.Softmax` | `softmax` |
| `Layer.layerNorm γ β ε` | `nn.LayerNorm` | `layerNorm` |
| `Layer.rmsNorm γ ε` | `nn.RMSNorm` | `rmsNorm` |
| `Layer.glu σ` | `nn.GLU`, SwiGLU, GeGLU, ReGLU | `(u, v) ↦ u ⊙ σ(v)` |
| `Layer.maxPool` | `nn.MaxPool1d`, Maxout | groupwise coordinate maximum |
| `Layer.identity` | `nn.Identity` (and `nn.Dropout` at inference) | `x ↦ x` |
| `Layer.seq l₁ l₂` | `nn.Sequential` | `l₂ ∘ l₁` |
| `Layer.par l₁ l₂` | two towers on a split input | `(x, y) ↦ (l₁ x, l₂ y)` |
| `Layer.concat l₁ l₂` | DenseNet-style concatenation | `x ↦ (l₁ x, l₂ x)` |
| `Layer.residual l` | skip connection | `x ↦ x + l x` |

## Main definitions and results

* `Layer.eval` — the function computed by a layer; `l₁ ⨟ l₂` is notation for `Layer.seq`.
* `Layer.numParams`, `Layer.depth`, `Layer.width`, `Layer.numNeurons` — parameter count,
  nonlinear depth, width and neuron count.
* `Layer.IsReLU`, `Layer.IsReLUMLP` — ReLU architectures, with or without skip connections.
* `Layer.shallow`, `Layer.gatedFFN`, `Layer.avgPool`, `Layer.batchNormEval`, `Layer.chain`
  — native composite layers (no wrapper structs or bridge layers).
* `Layer.IsContinuous`, `Layer.continuous_eval` — a layer whose activations are continuous
  and whose normalization stabilizers are positive computes a continuous function.
* `Layer.eval_dense_seq_dense`, `Layer.eval_dense_seq_batchNormEval` — collapse of linear
  stacks and exact Linear + BatchNorm inference folding.
-/

open scoped BigOperators

namespace RigorousNN
namespace NN

/-- A feedforward module with `a` real inputs and `b` real outputs. -/
inductive Layer : ℕ → ℕ → Type
  /-- Fully connected layer `x ↦ W x + b` (`nn.Linear`, `nn.Dense`). -/
  | dense {a b : ℕ} (W : Fin b → Fin a → ℝ) (bias : Fin b → ℝ) : Layer a b
  /-- Pointwise activation. -/
  | act {a : ℕ} (σ : ℝ → ℝ) : Layer a a
  /-- Softmax over all coordinates. -/
  | softmax {a : ℕ} : Layer a a
  /-- Layer normalization with gain `γ`, bias `β` and stabilizer `ε`. -/
  | layerNorm {a : ℕ} (γ β : Fin a → ℝ) (ε : ℝ) : Layer a a
  /-- Root-mean-square normalization with gain `γ` and stabilizer `ε` (`nn.RMSNorm`). -/
  | rmsNorm {a : ℕ} (γ : Fin a → ℝ) (ε : ℝ) : Layer a a
  /-- Gated linear unit `(u, v) ↦ u ⊙ σ(v)` (`nn.GLU`, SwiGLU, GeGLU, ReGLU). -/
  | glu {a : ℕ} (σ : ℝ → ℝ) : Layer (a + a) a
  /-- Groupwise max-pooling / Maxout with window size `k + 1` (`nn.MaxPool1d`, Maxout). -/
  | maxPool {a k : ℕ} : Layer (a * (k + 1)) a
  /-- The identity map. -/
  | identity {a : ℕ} : Layer a a
  /-- Sequential composition: first `l₁`, then `l₂`. -/
  | seq {a b c : ℕ} (l₁ : Layer a b) (l₂ : Layer b c) : Layer a c
  /-- Two layers side by side on a split input. -/
  | par {a b c d : ℕ} (l₁ : Layer a b) (l₂ : Layer c d) : Layer (a + c) (b + d)
  /-- Two layers on the same input with concatenated outputs. -/
  | concat {a b c : ℕ} (l₁ : Layer a b) (l₂ : Layer a c) : Layer a (b + c)
  /-- Skip connection `x ↦ x + l x`. -/
  | residual {a : ℕ} (l : Layer a a) : Layer a a

namespace Layer

@[inherit_doc] scoped infixl:65 " ⨟ " => Layer.seq

/-- The function computed by a layer. -/
noncomputable def eval : {a b : ℕ} → Layer a b → (Fin a → ℝ) → (Fin b → ℝ)
  | _, _, .dense W bias, x => fun j => (∑ i, W j i * x i) + bias j
  | _, _, .act σ, x => fun j => σ (x j)
  | _, _, .softmax, x => NN.softmax x
  | _, _, .layerNorm γ β ε, x => NN.layerNorm γ β ε x
  | _, _, .rmsNorm γ ε, x => NN.rmsNorm γ ε x
  | _, _, .glu σ, x => NN.glu σ x
  | _, _, @Layer.maxPool _ k, x =>
      fun i => Finset.univ.sup' Finset.univ_nonempty fun r : Fin (k + 1) =>
        x (finProdFinEquiv (i, r))
  | _, _, .identity, x => x
  | _, _, .seq l₁ l₂, x => l₂.eval (l₁.eval x)
  | _, _, .par l₁ l₂, x =>
      Fin.append (l₁.eval fun i => x (Fin.castAdd _ i)) (l₂.eval fun i => x (Fin.natAdd _ i))
  | _, _, .concat l₁ l₂, x => Fin.append (l₁.eval x) (l₂.eval x)
  | _, _, .residual l, x => fun j => x j + l.eval x j

@[simp] lemma eval_dense {a b : ℕ} (W : Fin b → Fin a → ℝ) (bias : Fin b → ℝ)
    (x : Fin a → ℝ) (j : Fin b) :
    (dense W bias).eval x j = (∑ i, W j i * x i) + bias j := rfl

@[simp] lemma eval_act {a : ℕ} (σ : ℝ → ℝ) (x : Fin a → ℝ) (j : Fin a) :
    (act σ : Layer a a).eval x j = σ (x j) := rfl

@[simp] lemma eval_softmax {a : ℕ} (x : Fin a → ℝ) :
    (softmax : Layer a a).eval x = NN.softmax x := rfl

@[simp] lemma eval_layerNorm {a : ℕ} (γ β : Fin a → ℝ) (ε : ℝ) (x : Fin a → ℝ) :
    (layerNorm γ β ε).eval x = NN.layerNorm γ β ε x := rfl

@[simp] lemma eval_rmsNorm {a : ℕ} (γ : Fin a → ℝ) (ε : ℝ) (x : Fin a → ℝ) :
    (rmsNorm γ ε).eval x = NN.rmsNorm γ ε x := rfl

@[simp] lemma eval_glu {a : ℕ} (σ : ℝ → ℝ) (x : Fin (a + a) → ℝ) :
    (glu σ : Layer (a + a) a).eval x = NN.glu σ x := rfl

@[simp] lemma eval_maxPool {a k : ℕ} (x : Fin (a * (k + 1)) → ℝ) (i : Fin a) :
    (maxPool : Layer (a * (k + 1)) a).eval x i =
      Finset.univ.sup' Finset.univ_nonempty fun r : Fin (k + 1) =>
        x (finProdFinEquiv (i, r)) := rfl

@[simp] lemma eval_identity {a : ℕ} (x : Fin a → ℝ) :
    (identity : Layer a a).eval x = x := rfl

@[simp] lemma eval_seq {a b c : ℕ} (l₁ : Layer a b) (l₂ : Layer b c) (x : Fin a → ℝ) :
    (l₁ ⨟ l₂).eval x = l₂.eval (l₁.eval x) := rfl

lemma eval_par {a b c d : ℕ} (l₁ : Layer a b) (l₂ : Layer c d) (x : Fin (a + c) → ℝ) :
    (par l₁ l₂).eval x =
      Fin.append (l₁.eval fun i => x (Fin.castAdd _ i))
        (l₂.eval fun i => x (Fin.natAdd _ i)) := rfl

/-- Side-by-side layers act independently on the two blocks of the input. -/
@[simp] lemma eval_par_append {a b c d : ℕ} (l₁ : Layer a b) (l₂ : Layer c d)
    (x : Fin a → ℝ) (y : Fin c → ℝ) :
    (par l₁ l₂).eval (Fin.append x y) = Fin.append (l₁.eval x) (l₂.eval y) := by
  rw [eval_par]
  simp only [Fin.append_left, Fin.append_right]

@[simp] lemma eval_concat {a b c : ℕ} (l₁ : Layer a b) (l₂ : Layer a c) (x : Fin a → ℝ) :
    (concat l₁ l₂).eval x = Fin.append (l₁.eval x) (l₂.eval x) := rfl

@[simp] lemma eval_residual {a : ℕ} (l : Layer a a) (x : Fin a → ℝ) (j : Fin a) :
    (residual l).eval x j = x j + l.eval x j := rfl

/-! ## Named layers -/

/-- Rectified linear unit (`nn.ReLU`). -/
def relu {a : ℕ} : Layer a a := act NN.relu

/-- Leaky ReLU with negative slope `α` (`nn.LeakyReLU`). -/
def leakyRelu {a : ℕ} (α : ℝ) : Layer a a := act (NN.leakyRelu α)

/-- Logistic sigmoid (`nn.Sigmoid`). -/
noncomputable def sigmoid {a : ℕ} : Layer a a := act Real.sigmoid

/-- Hyperbolic tangent (`nn.Tanh`). -/
noncomputable def tanh {a : ℕ} : Layer a a := act Real.tanh

/-- Softplus (`nn.Softplus`). -/
noncomputable def softplus {a : ℕ} : Layer a a := act NN.softplus

/-- SiLU / Swish (`nn.SiLU`, `flax.linen.silu`). -/
noncomputable def silu {a : ℕ} : Layer a a := act NN.silu

/-- Exponential linear unit (`nn.ELU`). -/
noncomputable def elu {a : ℕ} (α : ℝ) : Layer a a := act (NN.elu α)

/-- Hard sigmoid (`nn.Hardsigmoid`). -/
noncomputable def hardSigmoid {a : ℕ} : Layer a a := act NN.hardSigmoid

/-- Hard swish (`nn.Hardswish`). -/
noncomputable def hardSwish {a : ℕ} : Layer a a := act NN.hardSwish

/-- Tanh-approximated GELU (`nn.GELU`). -/
noncomputable def geluTanh {a : ℕ} : Layer a a := act NN.geluTanh

/-- Bilinear / Hadamard product gate `(u, v) ↦ u ⊙ v`. -/
def bilinear {a : ℕ} : Layer (a + a) a := glu id

/-- SwiGLU gated layer `(u, v) ↦ u ⊙ silu(v)`. -/
noncomputable def swiglu {a : ℕ} : Layer (a + a) a := glu NN.silu

/-- GeGLU gated layer `(u, v) ↦ u ⊙ geluTanh(v)`. -/
noncomputable def geglu {a : ℕ} : Layer (a + a) a := glu NN.geluTanh

/-- ReGLU gated layer `(u, v) ↦ u ⊙ relu(v)`. -/
def reglu {a : ℕ} : Layer (a + a) a := glu NN.relu

/-- Dropout at inference time is the identity. -/
def dropout {a : ℕ} : Layer a a := identity

/-- A dense layer without bias. -/
def linear {a b : ℕ} (W : Fin b → Fin a → ℝ) : Layer a b := dense W 0

/-- Gated feedforward block `x ↦ W_down (W_up x ⊙ σ(W_gate x))` (SwiGLU / GeGLU / ReGLU
FFN as used in PaLM, LLaMA, Gemma, and DeepSeek), natively a `Layer d d`. -/
def gatedFFN {d h : ℕ} (σ : ℝ → ℝ) (Wgate Wup : Fin h → Fin d → ℝ)
    (Wdown : Fin d → Fin h → ℝ) : Layer d d :=
  concat (linear Wup) (linear Wgate) ⨟ glu σ ⨟ linear Wdown

lemma eval_gatedFFN {d h : ℕ} (σ : ℝ → ℝ) (Wgate Wup : Fin h → Fin d → ℝ)
    (Wdown : Fin d → Fin h → ℝ) (x : Fin d → ℝ) (r : Fin d) :
    (gatedFFN σ Wgate Wup Wdown).eval x r =
      ∑ j : Fin h, Wdown r j * ((∑ i, Wup j i * x i) * σ (∑ i, Wgate j i * x i)) := by
  simp only [gatedFFN, linear, eval_seq, eval_dense, eval_glu, eval_concat, NN.glu,
    Fin.append_left, Fin.append_right, Pi.zero_apply, add_zero]

/-- Groupwise average-pooling with window size `k + 1` (`nn.AvgPool1d`), natively a
linear `Layer.dense`. -/
noncomputable def avgPool (a k : ℕ) : Layer (a * (k + 1)) a :=
  dense (fun i idx =>
    if (finProdFinEquiv.symm idx).1 = i then (1 : ℝ) / ((k + 1 : ℕ) : ℝ) else 0) 0

lemma eval_avgPool {a k : ℕ} (x : Fin (a * (k + 1)) → ℝ) (i : Fin a) :
    (avgPool a k).eval x i =
      (∑ r : Fin (k + 1), x (finProdFinEquiv (i, r))) / ((k + 1 : ℕ) : ℝ) := by
  simp only [avgPool, eval_dense, Pi.zero_apply, add_zero]
  rw [← finProdFinEquiv.sum_comp, Fintype.sum_prod_type]
  simp only [Equiv.symm_apply_apply]
  rw [Finset.sum_eq_single i]
  · simp only [↓reduceIte, one_div]
    rw [← Finset.mul_sum, inv_mul_eq_div]
  · intro j _ hji
    simp [hji]
  · intro h
    exact absurd (Finset.mem_univ i) h

/-- Inference-mode batch normalization (`torch.nn.BatchNorm1d`, `flax.nnx.BatchNorm` in
eval mode), natively a diagonal `Layer.dense`. -/
noncomputable def batchNormEval {d : ℕ} (runningMean runningVar γ β : Fin d → ℝ) (ε : ℝ) :
    Layer d d :=
  dense
    (fun j i => if j = i then γ j / Real.sqrt (runningVar j + ε) else 0)
    (fun j => β j - (γ j / Real.sqrt (runningVar j + ε)) * runningMean j)

lemma eval_batchNormEval {d : ℕ} (runningMean runningVar γ β : Fin d → ℝ) (ε : ℝ)
    (x : Fin d → ℝ) (j : Fin d) :
    (batchNormEval runningMean runningVar γ β ε).eval x j =
      γ j * ((x j - runningMean j) / Real.sqrt (runningVar j + ε)) + β j := by
  simp only [batchNormEval, eval_dense, ite_mul, zero_mul, Finset.sum_ite_eq, Finset.mem_univ,
    ↓reduceIte]
  ring

/-- Sequential chain of endo-layers (`nn.Sequential`, `flax.linen.Sequential`). -/
def chain {d : ℕ} : List (Layer d d) → Layer d d
  | [] => identity
  | l :: ls => l ⨟ chain ls

@[simp] lemma eval_chain_nil {d : ℕ} (x : Fin d → ℝ) :
    (chain ([] : List (Layer d d))).eval x = x := rfl

@[simp] lemma eval_chain_cons {d : ℕ} (l : Layer d d) (ls : List (Layer d d)) (x : Fin d → ℝ) :
    (chain (l :: ls)).eval x = (chain ls).eval (l.eval x) := rfl

/-! ## Size -/

/-- Number of real parameters of a layer. -/
def numParams : {a b : ℕ} → Layer a b → ℕ
  | a, b, .dense _ _ => b * a + b
  | _, _, .act _ => 0
  | _, _, .softmax => 0
  | a, _, .layerNorm _ _ _ => 2 * a
  | a, _, .rmsNorm _ _ => a
  | _, _, .glu _ => 0
  | _, _, .maxPool => 0
  | _, _, .identity => 0
  | _, _, .seq l₁ l₂ => l₁.numParams + l₂.numParams
  | _, _, .par l₁ l₂ => l₁.numParams + l₂.numParams
  | _, _, .concat l₁ l₂ => l₁.numParams + l₂.numParams
  | _, _, .residual l => l.numParams

/-- Nonlinear depth: the largest number of nonlinear layers on a path from input to
output. -/
def depth : {a b : ℕ} → Layer a b → ℕ
  | _, _, .dense _ _ => 0
  | _, _, .act _ => 1
  | _, _, .softmax => 1
  | _, _, .layerNorm _ _ _ => 1
  | _, _, .rmsNorm _ _ => 1
  | _, _, .glu _ => 1
  | _, _, .maxPool => 1
  | _, _, .identity => 0
  | _, _, .seq l₁ l₂ => l₁.depth + l₂.depth
  | _, _, .par l₁ l₂ => max l₁.depth l₂.depth
  | _, _, .concat l₁ l₂ => max l₁.depth l₂.depth
  | _, _, .residual l => l.depth

/-- Width: the largest number of units in a pointwise, gated, or pooled nonlinear layer,
where parallel towers and concatenated branches add up. -/
def width : {a b : ℕ} → Layer a b → ℕ
  | _, _, .dense _ _ => 0
  | a, _, .act _ => a
  | _, _, .softmax => 0
  | _, _, .layerNorm _ _ _ => 0
  | _, _, .rmsNorm _ _ => 0
  | _, b, .glu _ => b
  | _, b, .maxPool => b
  | _, _, .identity => 0
  | _, _, .seq l₁ l₂ => max l₁.width l₂.width
  | _, _, .par l₁ l₂ => l₁.width + l₂.width
  | _, _, .concat l₁ l₂ => l₁.width + l₂.width
  | _, _, .residual l => l.width

/-- Total number of nonlinear activation, gating, and pooling units. -/
def numNeurons : {a b : ℕ} → Layer a b → ℕ
  | _, _, .dense _ _ => 0
  | a, _, .act _ => a
  | _, _, .softmax => 0
  | _, _, .layerNorm _ _ _ => 0
  | _, _, .rmsNorm _ _ => 0
  | _, b, .glu _ => b
  | _, b, .maxPool => b
  | _, _, .identity => 0
  | _, _, .seq l₁ l₂ => l₁.numNeurons + l₂.numNeurons
  | _, _, .par l₁ l₂ => l₁.numNeurons + l₂.numNeurons
  | _, _, .concat l₁ l₂ => l₁.numNeurons + l₂.numNeurons
  | _, _, .residual l => l.numNeurons

/-- The width of a layer is at most its number of activation units. -/
lemma width_le_numNeurons {a b : ℕ} (l : Layer a b) : l.width ≤ l.numNeurons := by
  induction l with
  | dense W bias => exact le_rfl
  | act σ => exact le_rfl
  | softmax => exact le_rfl
  | layerNorm γ β ε => exact le_rfl
  | rmsNorm γ ε => exact le_rfl
  | glu σ => exact le_rfl
  | maxPool => exact le_rfl
  | identity => exact le_rfl
  | seq l₁ l₂ ih₁ ih₂ =>
    change max l₁.width l₂.width ≤ l₁.numNeurons + l₂.numNeurons
    omega
  | par l₁ l₂ ih₁ ih₂ =>
    change l₁.width + l₂.width ≤ l₁.numNeurons + l₂.numNeurons
    omega
  | concat l₁ l₂ ih₁ ih₂ =>
    change l₁.width + l₂.width ≤ l₁.numNeurons + l₂.numNeurons
    omega
  | residual l ih => exact ih

@[simp] lemma width_seq {a b c : ℕ} (l₁ : Layer a b) (l₂ : Layer b c) :
    (l₁ ⨟ l₂).width = max l₁.width l₂.width := rfl

@[simp] lemma numNeurons_seq {a b c : ℕ} (l₁ : Layer a b) (l₂ : Layer b c) :
    (l₁ ⨟ l₂).numNeurons = l₁.numNeurons + l₂.numNeurons := rfl

/-! ## ReLU architectures -/

/-- A ReLU architecture: built from dense layers, ReLUs, identities, sequential and
parallel composition, concatenation and skip connections. -/
def IsReLU : {a b : ℕ} → Layer a b → Prop
  | _, _, .dense _ _ => True
  | _, _, .act σ => σ = NN.relu
  | _, _, .softmax => False
  | _, _, .layerNorm _ _ _ => False
  | _, _, .rmsNorm _ _ => False
  | _, _, .glu _ => False
  | _, _, .maxPool => False
  | _, _, .identity => True
  | _, _, .seq l₁ l₂ => l₁.IsReLU ∧ l₂.IsReLU
  | _, _, .par l₁ l₂ => l₁.IsReLU ∧ l₂.IsReLU
  | _, _, .concat l₁ l₂ => l₁.IsReLU ∧ l₂.IsReLU
  | _, _, .residual l => l.IsReLU

/-- A ReLU multilayer perceptron: built from dense layers and ReLUs by sequential and
parallel composition only (no skip connections, concatenations or identities). -/
def IsReLUMLP : {a b : ℕ} → Layer a b → Prop
  | _, _, .dense _ _ => True
  | _, _, .act σ => σ = NN.relu
  | _, _, .softmax => False
  | _, _, .layerNorm _ _ _ => False
  | _, _, .rmsNorm _ _ => False
  | _, _, .glu _ => False
  | _, _, .maxPool => False
  | _, _, .identity => False
  | _, _, .seq l₁ l₂ => l₁.IsReLUMLP ∧ l₂.IsReLUMLP
  | _, _, .par l₁ l₂ => l₁.IsReLUMLP ∧ l₂.IsReLUMLP
  | _, _, .concat _ _ => False
  | _, _, .residual _ => False

lemma IsReLUMLP.isReLU {a b : ℕ} {l : Layer a b} (h : l.IsReLUMLP) : l.IsReLU := by
  induction l with
  | dense W bias => exact trivial
  | act σ => exact h
  | softmax => exact h
  | layerNorm γ β ε => exact h
  | rmsNorm γ ε => exact h
  | glu σ => exact h
  | maxPool => exact h
  | identity => exact trivial
  | seq l₁ l₂ ih₁ ih₂ => exact ⟨ih₁ h.1, ih₂ h.2⟩
  | par l₁ l₂ ih₁ ih₂ => exact ⟨ih₁ h.1, ih₂ h.2⟩
  | concat l₁ l₂ ih₁ ih₂ => exact absurd h id
  | residual l ih => exact absurd h id

lemma isReLUMLP_dense {a b : ℕ} (W : Fin b → Fin a → ℝ) (bias : Fin b → ℝ) :
    (dense W bias).IsReLUMLP := trivial

lemma isReLUMLP_relu {a : ℕ} : (relu : Layer a a).IsReLUMLP := rfl

lemma IsReLUMLP.seq {a b c : ℕ} {l₁ : Layer a b} {l₂ : Layer b c} (h₁ : l₁.IsReLUMLP)
    (h₂ : l₂.IsReLUMLP) : (l₁ ⨟ l₂).IsReLUMLP := ⟨h₁, h₂⟩

lemma IsReLUMLP.par {a b c d : ℕ} {l₁ : Layer a b} {l₂ : Layer c d} (h₁ : l₁.IsReLUMLP)
    (h₂ : l₂.IsReLUMLP) : (Layer.par l₁ l₂).IsReLUMLP := ⟨h₁, h₂⟩

/-! ## Single-hidden-layer networks -/

/-- The single-hidden-layer network `Sequential(Linear, σ, Linear)` with hidden weights
`W`, hidden biases `b` and output weights `C`. -/
def shallow {d m k : ℕ} (σ : ℝ → ℝ) (W : Fin m → Fin d → ℝ) (b : Fin m → ℝ)
    (C : Fin k → Fin m → ℝ) : Layer d k :=
  dense W b ⨟ act σ ⨟ linear C

@[simp] lemma shallow_eval {d m k : ℕ} (σ : ℝ → ℝ) (W : Fin m → Fin d → ℝ) (b : Fin m → ℝ)
    (C : Fin k → Fin m → ℝ) (x : Fin d → ℝ) (r : Fin k) :
    (shallow σ W b C).eval x r = ∑ j, C r j * σ ((∑ i, W j i * x i) + b j) := by
  simp [shallow, linear]

lemma shallow_depth {d m k : ℕ} (σ : ℝ → ℝ) (W : Fin m → Fin d → ℝ) (b : Fin m → ℝ)
    (C : Fin k → Fin m → ℝ) : (shallow σ W b C).depth = 1 := rfl

lemma shallow_width {d m k : ℕ} (σ : ℝ → ℝ) (W : Fin m → Fin d → ℝ) (b : Fin m → ℝ)
    (C : Fin k → Fin m → ℝ) : (shallow σ W b C).width = m := by
  simp [shallow, linear, width]

lemma shallow_isReLUMLP {d m k : ℕ} (W : Fin m → Fin d → ℝ) (b : Fin m → ℝ)
    (C : Fin k → Fin m → ℝ) : (shallow NN.relu W b C).IsReLUMLP :=
  ⟨⟨trivial, rfl⟩, trivial⟩

/-! ## Continuity -/

/-- All activations are continuous and all normalization stabilizers are positive. -/
def IsContinuous : {a b : ℕ} → Layer a b → Prop
  | _, _, .dense _ _ => True
  | _, _, .act σ => Continuous σ
  | _, _, .softmax => True
  | _, _, .layerNorm _ _ ε => 0 < ε
  | _, _, .rmsNorm _ ε => 0 < ε
  | _, _, .glu σ => Continuous σ
  | _, _, .maxPool => True
  | _, _, .identity => True
  | _, _, .seq l₁ l₂ => l₁.IsContinuous ∧ l₂.IsContinuous
  | _, _, .par l₁ l₂ => l₁.IsContinuous ∧ l₂.IsContinuous
  | _, _, .concat l₁ l₂ => l₁.IsContinuous ∧ l₂.IsContinuous
  | _, _, .residual l => l.IsContinuous

/-- Concatenation of continuous vector-valued functions is continuous. -/
lemma continuous_append {X : Type*} [TopologicalSpace X] {b c : ℕ}
    {f : X → Fin b → ℝ} {g : X → Fin c → ℝ} (hf : Continuous f) (hg : Continuous g) :
    Continuous fun x => Fin.append (f x) (g x) := by
  refine continuous_pi fun j => ?_
  induction j using Fin.addCases with
  | left i =>
    simp only [Fin.append_left]
    exact (continuous_apply i).comp hf
  | right i =>
    simp only [Fin.append_right]
    exact (continuous_apply i).comp hg

private lemma continuous_finset_sup' {X ι : Type*} [TopologicalSpace X]
    (s : Finset ι) (hs : s.Nonempty) (f : ι → X → ℝ) (hf : ∀ i ∈ s, Continuous (f i)) :
    Continuous fun x => s.sup' hs fun i => f i x := by
  classical
  induction s using Finset.induction_on with
  | empty => exact absurd hs Finset.not_nonempty_empty
  | @insert a s ha ih =>
    rcases s.eq_empty_or_nonempty with rfl | hne
    · simpa using hf a (Finset.mem_singleton_self a)
    · have hEq : (fun x => (insert a s).sup' hs fun i => f i x) =
          fun x => max (f a x) (s.sup' hne fun i => f i x) := by
        funext x
        exact Finset.sup'_insert hne _
      rw [hEq]
      exact (hf a (Finset.mem_insert_self a s)).max
        (ih hne fun i hi => hf i (Finset.mem_insert_of_mem hi))

/-- A layer with continuous components computes a continuous function. -/
theorem continuous_eval {a b : ℕ} (l : Layer a b) (h : l.IsContinuous) :
    Continuous l.eval := by
  induction l with
  | dense W bias =>
    exact continuous_pi fun j =>
      (continuous_finsetSum _ fun i _ => continuous_const.mul (continuous_apply i)).add
        continuous_const
  | act σ =>
    have hσ : Continuous σ := h
    exact continuous_pi fun j => hσ.comp (continuous_apply j)
  | softmax => exact continuous_softmax
  | layerNorm γ β ε => exact continuous_layerNorm γ β h
  | rmsNorm γ ε => exact continuous_rmsNorm γ h
  | glu σ => exact continuous_glu h
  | @maxPool a k =>
    exact continuous_pi fun i =>
      continuous_finset_sup' Finset.univ Finset.univ_nonempty
        (fun (r : Fin (k + 1)) (x : Fin (a * (k + 1)) → ℝ) => x (finProdFinEquiv (i, r)))
        fun _ _ => continuous_apply _
  | identity => exact continuous_id
  | seq l₁ l₂ ih₁ ih₂ => exact (ih₂ h.2).comp (ih₁ h.1)
  | par l₁ l₂ ih₁ ih₂ =>
    exact continuous_append
      ((ih₁ h.1).comp (continuous_pi fun i => continuous_apply _))
      ((ih₂ h.2).comp (continuous_pi fun i => continuous_apply _))
  | concat l₁ l₂ ih₁ ih₂ => exact continuous_append (ih₁ h.1) (ih₂ h.2)
  | residual l ih =>
    exact continuous_pi fun j => (continuous_apply j).add ((continuous_apply j).comp (ih h))

/-! ## Algebra of layers -/

/-- Sequential composition is associative on the level of functions. -/
lemma eval_seq_assoc {a b c d : ℕ} (l₁ : Layer a b) (l₂ : Layer b c) (l₃ : Layer c d) :
    ((l₁ ⨟ l₂) ⨟ l₃).eval = (l₁ ⨟ (l₂ ⨟ l₃)).eval := rfl

@[simp] lemma eval_identity_seq {a b : ℕ} (l : Layer a b) : (identity ⨟ l).eval = l.eval := rfl

@[simp] lemma eval_seq_identity {a b : ℕ} (l : Layer a b) : (l ⨟ identity).eval = l.eval := rfl

/-- **Two dense layers with no activation in between collapse to one.** -/
theorem eval_dense_seq_dense {a b c : ℕ} (W₁ : Fin b → Fin a → ℝ) (b₁ : Fin b → ℝ)
    (W₂ : Fin c → Fin b → ℝ) (b₂ : Fin c → ℝ) :
    (dense W₁ b₁ ⨟ dense W₂ b₂).eval =
      (dense (fun r i => ∑ j, W₂ r j * W₁ j i)
        (fun r => (∑ j, W₂ r j * b₁ j) + b₂ r)).eval := by
  funext x r
  simp only [eval_seq, eval_dense]
  have h : ∑ j, W₂ r j * ((∑ i, W₁ j i * x i) + b₁ j) =
      (∑ i, (∑ j, W₂ r j * W₁ j i) * x i) + ∑ j, W₂ r j * b₁ j := by
    simp only [mul_add, Finset.sum_add_distrib, Finset.mul_sum, Finset.sum_mul]
    rw [Finset.sum_comm]
    congr 1
    exact Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => by ring
  rw [h]
  ring

/-- **Linear + BatchNorm inference folding.** A dense layer followed by inference-mode
batch normalization collapses identically to a single dense layer. -/
theorem eval_dense_seq_batchNormEval {a b : ℕ} (W : Fin b → Fin a → ℝ) (bias : Fin b → ℝ)
    (runningMean runningVar γ β : Fin b → ℝ) (ε : ℝ) :
    (dense W bias ⨟ batchNormEval runningMean runningVar γ β ε).eval =
      (dense
        (fun j i => (γ j / Real.sqrt (runningVar j + ε)) * W j i)
        (fun j => (γ j / Real.sqrt (runningVar j + ε)) * (bias j - runningMean j) + β j)).eval := by
  funext x j
  rw [eval_seq, eval_batchNormEval, eval_dense, eval_dense]
  simp_rw [mul_assoc]
  rw [← Finset.mul_sum]
  ring

/-- A residual block around the zero map is the identity. -/
lemma eval_residual_zero {a : ℕ} :
    (residual (dense (0 : Fin a → Fin a → ℝ) 0)).eval = (identity : Layer a a).eval := by
  funext x j
  simp

/-- The parameter count of a sequential stack is additive. -/
@[simp] lemma numParams_seq {a b c : ℕ} (l₁ : Layer a b) (l₂ : Layer b c) :
    (l₁ ⨟ l₂).numParams = l₁.numParams + l₂.numParams := rfl

/-- The depth of a sequential stack is additive. -/
@[simp] lemma depth_seq {a b c : ℕ} (l₁ : Layer a b) (l₂ : Layer b c) :
    (l₁ ⨟ l₂).depth = l₁.depth + l₂.depth := rfl

lemma numParams_chain {d : ℕ} (ls : List (Layer d d)) :
    (chain ls).numParams = (ls.map Layer.numParams).sum := by
  induction ls with
  | nil => rfl
  | cons l ls ih => simp [chain, ih]

lemma depth_chain {d : ℕ} (ls : List (Layer d d)) :
    (chain ls).depth = (ls.map Layer.depth).sum := by
  induction ls with
  | nil => rfl
  | cons l ls ih => simp [chain, ih]

lemma isContinuous_chain {d : ℕ} {ls : List (Layer d d)} (h : ∀ l ∈ ls, l.IsContinuous) :
    (chain ls).IsContinuous := by
  induction ls with
  | nil => trivial
  | cons l ls ih =>
    exact ⟨h l List.mem_cons_self, ih fun l' hl' => h l' (List.mem_cons_of_mem _ hl')⟩

lemma isReLU_chain {d : ℕ} {ls : List (Layer d d)} (h : ∀ l ∈ ls, l.IsReLU) :
    (chain ls).IsReLU := by
  induction ls with
  | nil => trivial
  | cons l ls ih =>
    exact ⟨h l List.mem_cons_self, ih fun l' hl' => h l' (List.mem_cons_of_mem _ hl')⟩

end Layer

end NN
end RigorousNN
