/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
import RigorousNN.FNN.UATVariants

/-!
# Depth-indexed certificates for sequential dense networks

An affine parameter bundle names a native dense layer. The indexed spine
records the input size of every activation and the exact number of hidden
layers. Its evaluator is the evaluator of the compiled `NN.Layer`. Native
nonlinear depth and activation count coincide with the certificate indices
and counts, and ReLU compilation yields an ordinary native ReLU MLP.
-/

namespace RigorousNN.FNN
noncomputable section
open scoped BigOperators

export NN (relu)

/-- An affine transformation `x ↦ W x + b` from `ℝ^{dIn}` to `ℝ^{dOut}`. -/
structure AffineParams (dIn dOut : ℕ) where
  /-- Weight matrix (`dOut × dIn`). -/
  weights : Fin dOut → Fin dIn → ℝ
  /-- Bias vector (`dOut`). -/
  biases : Fin dOut → ℝ

/-- The native dense layer for this affine parameter bundle. -/
def AffineParams.toLayer {a b : ℕ} (A : AffineParams a b) : NN.Layer a b :=
  .dense A.weights A.biases

/-- Evaluate the associated native dense layer. -/
def AffineParams.eval {a b : ℕ} (A : AffineParams a b) (x : Fin a → ℝ) := A.toLayer.eval x

theorem AffineParams.eval_eq {a b : ℕ} (A : AffineParams a b) (x : Fin a → ℝ) :
    A.eval x = fun j => (∑ i, A.weights j i * x i) + A.biases j := rfl

/-- Compose two affine layers (`l₂ ∘ l₁`). -/
def AffineParams.comp {d₁ d₂ d₃ : ℕ} (l₂ : AffineParams d₂ d₃) (l₁ : AffineParams d₁ d₂) :
    AffineParams d₁ d₃ where
  weights := fun r i => ∑ j : Fin d₂, l₂.weights r j * l₁.weights j i
  biases := fun r => (∑ j : Fin d₂, l₂.weights r j * l₁.biases j) + l₂.biases r

lemma AffineParams.eval_comp {d₁ d₂ d₃ : ℕ} (l₂ : AffineParams d₂ d₃) (l₁ : AffineParams d₁ d₂)
    (x : Fin d₁ → ℝ) :
    (l₂.comp l₁).eval x = l₂.eval (l₁.eval x) :=
  congrFun (NN.Layer.eval_dense_seq_dense l₁.weights l₁.biases l₂.weights l₂.biases).symm x

/-- A pointwise activation acts on each part of a concatenated vector. -/
lemma map_append {a b : ℕ} (f : ℝ → ℝ) (x : Fin a → ℝ) (y : Fin b → ℝ) :
    (fun j => f (Fin.append x y j)) = Fin.append (fun i => f (x i)) (fun j => f (y j)) := by
  ext i
  refine Fin.addCases (fun _ => ?_) (fun _ => ?_) i <;> simp

/-- A certificate for a sequential dense network with exactly `L` hidden activations. -/
inductive IndexedMLP : ℕ → ℕ → ℕ → Type
  | affine {dIn dOut : ℕ} (layer : AffineParams dIn dOut) : IndexedMLP dIn dOut 0
  | cons {dIn dMid dOut L : ℕ} (layer : AffineParams dIn dMid)
      (rest : IndexedMLP dMid dOut L) : IndexedMLP dIn dOut (L + 1)

/-- Interpret every hidden stage as a native dense layer followed by a native activation. -/
def IndexedMLP.toLayer {a b L : ℕ} (σ : ℝ → ℝ) : IndexedMLP a b L → NN.Layer a b
  | .affine A => A.toLayer
  | .cons A rest => .seq (.seq A.toLayer (.act σ)) (rest.toLayer σ)

/-- Evaluation is definitionally the native layer evaluator. -/
def IndexedMLP.eval {a b L : ℕ} (σ : ℝ → ℝ) (p : IndexedMLP a b L) (x : Fin a → ℝ) :=
  (p.toLayer σ).eval x

theorem IndexedMLP.toLayer_eval {a b L : ℕ} (σ : ℝ → ℝ) (p : IndexedMLP a b L) :
    (p.toLayer σ).eval = p.eval σ := rfl

theorem IndexedMLP.eval_affine {a b : ℕ} (σ : ℝ → ℝ) (A : AffineParams a b) (x : Fin a → ℝ) :
    (IndexedMLP.affine A).eval σ x = A.eval x := rfl

theorem IndexedMLP.eval_cons {a b c L : ℕ} (σ : ℝ → ℝ) (A : AffineParams a b)
    (r : IndexedMLP b c L) (x : Fin a → ℝ) :
    (IndexedMLP.cons A r).eval σ x = r.eval σ (fun j => σ (A.eval x j)) := rfl

/-- Compose two multi-layer feedforward networks (`net₂ ∘ net₁`), adding their
hidden-layer depths. -/
def IndexedMLP.comp {d₁ d₂ d₃ L₁ L₂ : ℕ} :
    IndexedMLP d₂ d₃ L₂ → IndexedMLP d₁ d₂ L₁ → IndexedMLP d₁ d₃ (L₂ + L₁)
  | .affine l₂, .affine l₁ => .affine (l₂.comp l₁)
  | .cons l₂ rest₂, .affine l₁ => .cons (l₂.comp l₁) rest₂
  | net₂, .cons l₁ rest₁ => .cons l₁ (net₂.comp rest₁)

/-- Composition of `IndexedMLP` networks evaluates to function composition. -/
theorem IndexedMLP.eval_comp {d₁ d₂ d₃ L₁ L₂ : ℕ} (σ : ℝ → ℝ)
    (net₂ : IndexedMLP d₂ d₃ L₂) (net₁ : IndexedMLP d₁ d₂ L₁) (x : Fin d₁ → ℝ) :
    (net₂.comp net₁).eval σ x = net₂.eval σ (net₁.eval σ x) := by
  cases net₁ with
  | affine l₁ =>
    cases net₂ with
    | affine l₂ =>
      simp [IndexedMLP.comp, IndexedMLP.eval_affine, AffineParams.eval_comp]
    | cons l₂ rest₂ =>
      simp [IndexedMLP.comp, IndexedMLP.eval_affine, IndexedMLP.eval_cons, AffineParams.eval_comp]
  | cons l₁ rest₁ =>
    simp only [IndexedMLP.comp, IndexedMLP.eval_cons]
    exact IndexedMLP.eval_comp σ net₂ rest₁ _

/-- Number of hidden neurons, including units with zero outgoing weights. -/
def IndexedMLP.hiddenUnits {a b L : ℕ} : IndexedMLP a b L → ℕ
  | .affine _ => 0
  | .cons (dMid := m) _ rest => m + rest.hiddenUnits

/-- The largest number of units in a hidden layer. -/
def IndexedMLP.maxHiddenWidth {a b L : ℕ} : IndexedMLP a b L → ℕ
  | .affine _ => 0
  | .cons (dMid := m) _ rest => max m rest.maxHiddenWidth

theorem IndexedMLP.maxHiddenWidth_comp {a b c L M : ℕ} (p : IndexedMLP b c M)
    (q : IndexedMLP a b L) : (p.comp q).maxHiddenWidth = max p.maxHiddenWidth q.maxHiddenWidth := by
  induction q with
  | affine v => cases p <;> simp [comp, maxHiddenWidth]
  | cons v q ih => simp [comp, maxHiddenWidth, ih, max_left_comm]

/-- Count the nonzero weights and biases of an affine layer in sparse storage. -/
def AffineParams.nonzeroParameters {a b : ℕ} (L : AffineParams a b) : ℕ := by
  classical
  exact (∑ j, (Finset.univ.filter fun i => L.weights j i ≠ 0).card) +
    (Finset.univ.filter fun j => L.biases j ≠ 0).card

/-- Total number of nonzero trainable coefficients, including all affine biases. -/
def IndexedMLP.nonzeroParameters {a b h : ℕ} : IndexedMLP a b h → ℕ
  | .affine L => L.nonzeroParameters
  | .cons L rest => L.nonzeroParameters + rest.nonzeroParameters

theorem AffineParams.nonzeroParameters_le {a b : ℕ} (L : AffineParams a b) :
    L.nonzeroParameters ≤ b * a + b := by
  classical
  unfold AffineParams.nonzeroParameters
  apply Nat.add_le_add
  · calc
      _ ≤ ∑ _j : Fin b, a := Finset.sum_le_sum fun _ _ =>
        (Finset.card_filter_le _ _).trans_eq (by simp)
      _ = _ := by simp
  · exact (Finset.card_filter_le _ _).trans_eq (by simp)

theorem IndexedMLP.toLayer_depth {a b L : ℕ} (σ : ℝ → ℝ) (p : IndexedMLP a b L) :
    (p.toLayer σ).depth = L := by
  induction p with
  | affine A => rfl
  | cons A r ih => simp [toLayer, NN.Layer.depth, AffineParams.toLayer, ih, Nat.add_comm]

theorem IndexedMLP.toLayer_numNeurons {a b L : ℕ} (σ : ℝ → ℝ) (p : IndexedMLP a b L) :
    (p.toLayer σ).numNeurons = p.hiddenUnits := by
  induction p with
  | affine A => rfl
  | cons A r ih => simp [toLayer, NN.Layer.numNeurons, AffineParams.toLayer, hiddenUnits, ih]

theorem IndexedMLP.toLayer_width {a b L : ℕ} (σ : ℝ → ℝ) (p : IndexedMLP a b L) :
    (p.toLayer σ).width = p.maxHiddenWidth := by
  induction p with
  | affine A => rfl
  | cons A r ih => simp [toLayer, NN.Layer.width, AffineParams.toLayer, maxHiddenWidth, ih]

theorem IndexedMLP.toLayer_isReLUMLP {a b L : ℕ} (p : IndexedMLP a b L) :
    (p.toLayer NN.relu).IsReLUMLP := by
  induction p with
  | affine A => exact trivial
  | cons A r ih => exact ⟨⟨trivial, rfl⟩, ih⟩

/-- A depth-`1` ReLU pass-through network on `ℝ^d` implementing the identity map via
`t = ReLU(t) - ReLU(-t)`. -/
def IndexedMLP.reluId (d : ℕ) : IndexedMLP d d 1 :=
  .cons
    ⟨Fin.append (fun i k => if i = k then (1 : ℝ) else 0)
      (fun i k => if i = k then (-1 : ℝ) else 0),
     fun _ => 0⟩
    (.affine
      ⟨fun r => Fin.append (fun i => if r = i then (1 : ℝ) else 0)
        (fun i => if r = i then (-1 : ℝ) else 0),
       fun _ => 0⟩)

theorem IndexedMLP.eval_reluId {d : ℕ} (x : Fin d → ℝ) : (IndexedMLP.reluId d).eval NN.relu x = x :=
  FNN.eval_reluId x

end
end RigorousNN.FNN
