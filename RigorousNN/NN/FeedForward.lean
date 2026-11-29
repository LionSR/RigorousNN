/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
import RigorousNN.FNN.UAT
import RigorousNN.FNN.DepthSeparation
import RigorousNN.FNN.PiecewiseAffine
import RigorousNN.NN.Layer

/-!
# Feedforward networks as layers

This file connects the layer library `RigorousNN.NN.Layer` to the feedforward networks of
Chapter 1 and transfers their theorems.

* `DeepFNN.toLayer`, `SingleHiddenLayer.toLayer` — multilayer perceptrons as
  `Sequential(Linear, σ, …, Linear)`, with `toLayer_eval`.
* `Layer.relu_uat`, `Layer.sigmoid_uat` — `Sequential(Linear, ReLU, Linear)` and
  `Sequential(Linear, Sigmoid, Linear)` are universal approximators.
* `Layer.IsReLU`, `Layer.regionFactor`, `Layer.isCPWA_eval_relu`, `Layer.isCPWA_scalar` —
  the linear-region bound for **arbitrary ReLU architectures**, including skip connections
  and concatenations: a scalar ReLU layer has at most `regionFactor` affine pieces.
  Residual connections do not increase the bound.
* `Layer.relu_sawtooth_error` — depth separation against every such architecture.
-/

open scoped BigOperators

namespace RigorousNN
namespace NN

open RigorousNN.FNN
open scoped RigorousNN.NN.Layer

/-! ## Multilayer perceptrons -/

/-- An affine layer as a dense layer. -/
def _root_.RigorousNN.FNN.AffineLayer.toLayer {a b : ℕ} (l : AffineLayer a b) : Layer a b :=
  .dense l.weights l.biases

@[simp] lemma _root_.RigorousNN.FNN.AffineLayer.toLayer_eval {a b : ℕ} (l : AffineLayer a b)
    (x : Fin a → ℝ) : l.toLayer.eval x = l.eval x := rfl

/-- A multilayer perceptron as `Sequential(Linear, σ, Linear, σ, …, Linear)`. -/
def _root_.RigorousNN.FNN.DeepFNN.toLayer (σ : ℝ → ℝ) :
    {a b L : ℕ} → DeepFNN a b L → Layer a b
  | _, _, _, .affine l => l.toLayer
  | _, _, _, .cons l rest => (l.toLayer ⨟ .act σ) ⨟ rest.toLayer σ

/-- The layer of a multilayer perceptron computes the same function. -/
@[simp] theorem _root_.RigorousNN.FNN.DeepFNN.toLayer_eval (σ : ℝ → ℝ) {a b L : ℕ}
    (net : DeepFNN a b L) (x : Fin a → ℝ) : (net.toLayer σ).eval x = net.eval σ x := by
  induction net with
  | affine l => rfl
  | cons l rest ih => exact ih _

/-- The nonlinear depth of the layer of a multilayer perceptron is its number of hidden
layers. -/
theorem _root_.RigorousNN.FNN.DeepFNN.toLayer_depth (σ : ℝ → ℝ) {a b L : ℕ}
    (net : DeepFNN a b L) : (net.toLayer σ).depth = L := by
  induction net with
  | affine l => rfl
  | cons l rest ih =>
    change (0 + 1) + (rest.toLayer σ).depth = _
    rw [ih]
    omega

/-- A single-hidden-layer network as `Sequential(Linear, σ, Linear)`. -/
def _root_.RigorousNN.FNN.SingleHiddenLayer.toLayer (σ : ℝ → ℝ) {d m : ℕ}
    (net : SingleHiddenLayer d m) : Layer d 1 :=
  (.dense net.weights net.biases ⨟ .act σ) ⨟ .linear fun _ => net.outWeights

@[simp] lemma _root_.RigorousNN.FNN.SingleHiddenLayer.toLayer_eval (σ : ℝ → ℝ) {d m : ℕ}
    (net : SingleHiddenLayer d m) (x : Fin d → ℝ) :
    (net.toLayer σ).eval x 0 = net.eval σ x := by
  simp [SingleHiddenLayer.toLayer, Layer.linear, SingleHiddenLayer.eval]

namespace Layer

/-! ## Universal approximation -/

/-- **`Sequential(Linear, ReLU, Linear)` is a universal approximator.** -/
theorem relu_uat {d : ℕ} {K : Set (Fin d → ℝ)} (hK : IsCompact K)
    (f : (Fin d → ℝ) → ℝ) (hf : ContinuousOn f K) {ε : ℝ} (hε : 0 < ε) :
    ∃ (m : ℕ) (W : Fin m → Fin d → ℝ) (b c : Fin m → ℝ),
      ∀ x ∈ K, |f x - ((dense W b ⨟ relu) ⨟ (linear (fun _ => c) : Layer m 1)).eval x 0| < ε := by
  obtain ⟨u, ⟨m, net, hnet⟩, hu⟩ := FNN.relu_uat hK f hf hε
  refine ⟨m, net.weights, net.biases, net.outWeights, fun x hx => ?_⟩
  have h := net.toLayer_eval FNN.relu x
  change |f x - (net.toLayer FNN.relu).eval x 0| < ε
  rw [h, hnet x]
  exact hu x hx

/-- **`Sequential(Linear, Sigmoid, Linear)` is a universal approximator** (Cybenko). -/
theorem sigmoid_uat {d : ℕ} {K : Set (Fin d → ℝ)} (hK : IsCompact K)
    (f : (Fin d → ℝ) → ℝ) (hf : ContinuousOn f K) {ε : ℝ} (hε : 0 < ε) :
    ∃ (m : ℕ) (W : Fin m → Fin d → ℝ) (b c : Fin m → ℝ),
      ∀ x ∈ K,
        |f x - ((dense W b ⨟ sigmoid) ⨟ (linear (fun _ => c) : Layer m 1)).eval x 0| < ε := by
  obtain ⟨u, ⟨m, net, hnet⟩, hu⟩ :=
    FNN.cybenko_uat continuous_sigmoid isSigmoidal_sigmoid hK f hf hε
  refine ⟨m, net.weights, net.biases, net.outWeights, fun x hx => ?_⟩
  have h := net.toLayer_eval Real.sigmoid x
  change |f x - (net.toLayer Real.sigmoid).eval x 0| < ε
  rw [h, hnet x]
  exact hu x hx

/-! ## Linear regions of arbitrary ReLU architectures -/

/-- The layer is built from dense layers, ReLUs, identities, sequential and parallel
composition, concatenation and skip connections. -/
def IsReLU : {a b : ℕ} → Layer a b → Prop
  | _, _, .dense _ _ => True
  | _, _, .act σ => σ = FNN.relu
  | _, _, .softmax => False
  | _, _, .layerNorm _ _ _ => False
  | _, _, .identity => True
  | _, _, .seq l₁ l₂ => l₁.IsReLU ∧ l₂.IsReLU
  | _, _, .par l₁ l₂ => l₁.IsReLU ∧ l₂.IsReLU
  | _, _, .concat l₁ l₂ => l₁.IsReLU ∧ l₂.IsReLU
  | _, _, .residual l => l.IsReLU

/-- The factor by which a layer can multiply the number of affine pieces: `a + 1` for a
ReLU layer of width `a`, multiplicative under sequential composition, additive under
parallel composition and concatenation, and unchanged by skip connections. -/
def regionFactor : {a b : ℕ} → Layer a b → ℕ
  | _, _, .dense _ _ => 1
  | a, _, .act _ => a + 1
  | _, _, .softmax => 1
  | _, _, .layerNorm _ _ _ => 1
  | _, _, .identity => 1
  | _, _, .seq l₁ l₂ => l₁.regionFactor * l₂.regionFactor
  | _, _, .par l₁ l₂ => l₁.regionFactor + l₂.regionFactor
  | _, _, .concat l₁ l₂ => l₁.regionFactor + l₂.regionFactor
  | _, _, .residual l => l.regionFactor

/-- **Breakpoint bound for arbitrary ReLU architectures.** Feeding continuous
piecewise-affine functions with breakpoint set `S` into a ReLU layer produces continuous
piecewise-affine outputs with a common breakpoint set `T ⊇ S` satisfying
`|T| + 1 ≤ regionFactor · (|S| + 1)`. -/
theorem isCPWA_eval_relu {a b : ℕ} (l : Layer a b) (h : l.IsReLU) :
    ∀ (g : Fin a → ℝ → ℝ) (S : Finset ℝ), (∀ i, IsCPWA (g i) S) →
      ∃ T : Finset ℝ, S ⊆ T ∧ T.card + 1 ≤ l.regionFactor * (S.card + 1) ∧
        ∀ j, IsCPWA (fun x => l.eval (fun i => g i x) j) T := by
  induction l with
  | dense W bias =>
    intro g S hg
    exact ⟨S, Finset.Subset.refl S, by simp [regionFactor],
      fun j => IsCPWA.linearCombination hg (W j) (bias j)⟩
  | @act a σ =>
    intro g S hg
    have hσ : σ = FNN.relu := h
    subst hσ
    choose Z hZcard hZ using fun j => (hg j).relu_comp
    refine ⟨S ∪ Finset.univ.biUnion Z, Finset.subset_union_left, ?_, fun j => ?_⟩
    · have h1 : (Finset.univ.biUnion Z).card ≤ a * (S.card + 1) := by
        calc (Finset.univ.biUnion Z).card
            ≤ ∑ j : Fin a, (Z j).card := Finset.card_biUnion_le
          _ ≤ ∑ _j : Fin a, (S.card + 1) := Finset.sum_le_sum (fun j _ => hZcard j)
          _ = a * (S.card + 1) := by simp
      have h3 := Finset.card_union_le S (Finset.univ.biUnion Z)
      change (S ∪ Finset.univ.biUnion Z).card + 1 ≤ (a + 1) * (S.card + 1)
      nlinarith [h1, h3]
    · exact (hZ j).mono (Finset.union_subset_union_right
        (Finset.subset_biUnion_of_mem Z (Finset.mem_univ j)))
  | softmax => exact absurd h id
  | layerNorm γ β ε => exact absurd h id
  | identity =>
    intro g S hg
    exact ⟨S, Finset.Subset.refl S, by simp [regionFactor], hg⟩
  | seq l₁ l₂ ih₁ ih₂ =>
    intro g S hg
    obtain ⟨T₁, hST₁, hcard₁, hT₁⟩ := ih₁ h.1 g S hg
    obtain ⟨T₂, hT₁T₂, hcard₂, hT₂⟩ := ih₂ h.2 (fun j x => l₁.eval (fun i => g i x) j) T₁ hT₁
    refine ⟨T₂, hST₁.trans hT₁T₂, ?_, hT₂⟩
    calc T₂.card + 1 ≤ l₂.regionFactor * (T₁.card + 1) := hcard₂
      _ ≤ l₂.regionFactor * (l₁.regionFactor * (S.card + 1)) := Nat.mul_le_mul_left _ hcard₁
      _ = (l₁ ⨟ l₂).regionFactor * (S.card + 1) := by
          change _ = l₁.regionFactor * l₂.regionFactor * (S.card + 1)
          ring
  | @par a b c d l₁ l₂ ih₁ ih₂ =>
    intro g S hg
    obtain ⟨T₁, hST₁, hcard₁, hT₁⟩ :=
      ih₁ h.1 (fun i => g (Fin.castAdd c i)) S (fun i => hg _)
    obtain ⟨T₂, _, hcard₂, hT₂⟩ :=
      ih₂ h.2 (fun i => g (Fin.natAdd a i)) S (fun i => hg _)
    refine ⟨T₁ ∪ T₂, hST₁.trans Finset.subset_union_left, ?_, fun j => ?_⟩
    · have h3 := Finset.card_union_le T₁ T₂
      change (T₁ ∪ T₂).card + 1 ≤ (l₁.regionFactor + l₂.regionFactor) * (S.card + 1)
      rw [Nat.add_mul]
      omega
    · induction j using Fin.addCases with
      | left i =>
        have hi : (fun x => (par l₁ l₂).eval (fun i => g i x) (Fin.castAdd d i)) =
            fun x => l₁.eval (fun i => g (Fin.castAdd c i) x) i := by
          funext x
          rw [eval_par, Fin.append_left]
        rw [hi]
        exact (hT₁ i).mono Finset.subset_union_left
      | right i =>
        have hi : (fun x => (par l₁ l₂).eval (fun i => g i x) (Fin.natAdd b i)) =
            fun x => l₂.eval (fun i => g (Fin.natAdd a i) x) i := by
          funext x
          rw [eval_par, Fin.append_right]
        rw [hi]
        exact (hT₂ i).mono Finset.subset_union_right
  | @concat a b c l₁ l₂ ih₁ ih₂ =>
    intro g S hg
    obtain ⟨T₁, hST₁, hcard₁, hT₁⟩ := ih₁ h.1 g S hg
    obtain ⟨T₂, _, hcard₂, hT₂⟩ := ih₂ h.2 g S hg
    refine ⟨T₁ ∪ T₂, hST₁.trans Finset.subset_union_left, ?_, fun j => ?_⟩
    · have h3 := Finset.card_union_le T₁ T₂
      change (T₁ ∪ T₂).card + 1 ≤ (l₁.regionFactor + l₂.regionFactor) * (S.card + 1)
      rw [Nat.add_mul]
      omega
    · induction j using Fin.addCases with
      | left i =>
        have hi : (fun x => (concat l₁ l₂).eval (fun i => g i x) (Fin.castAdd c i)) =
            fun x => l₁.eval (fun i => g i x) i := by
          funext x
          rw [eval_concat, Fin.append_left]
        rw [hi]
        exact (hT₁ i).mono Finset.subset_union_left
      | right i =>
        have hi : (fun x => (concat l₁ l₂).eval (fun i => g i x) (Fin.natAdd b i)) =
            fun x => l₂.eval (fun i => g i x) i := by
          funext x
          rw [eval_concat, Fin.append_right]
        rw [hi]
        exact (hT₂ i).mono Finset.subset_union_right
  | residual l ih =>
    intro g S hg
    obtain ⟨T, hST, hcard, hT⟩ := ih h g S hg
    exact ⟨T, hST, hcard, fun j => ((hg j).mono hST).add (hT j)⟩

/-- **Linear-region bound for arbitrary ReLU architectures.** A scalar ReLU layer is
continuous piecewise affine with at most `regionFactor - 1` breakpoints, i.e. at most
`regionFactor` affine pieces. -/
theorem isCPWA_scalar (l : Layer 1 1) (h : l.IsReLU) :
    ∃ T : Finset ℝ, T.card + 1 ≤ l.regionFactor ∧
      IsCPWA (fun x => l.eval (fun _ => x) 0) T := by
  obtain ⟨T, _, hcard, hT⟩ := l.isCPWA_eval_relu h (fun _ x => x) ∅ (fun _ => isCPWA_id ∅)
  exact ⟨T, by simpa using hcard, hT 0⟩

/-- **Depth separation against arbitrary ReLU architectures.** A scalar ReLU layer whose
region factor is at most `2 ^ k` — whatever its skip connections and concatenations —
misses the sawtooth `tent^[k + 1]` by at least `1 / 2` somewhere on `[0, 1]`. -/
theorem relu_sawtooth_error (k : ℕ) (l : Layer 1 1) (h : l.IsReLU)
    (hsize : l.regionFactor ≤ 2 ^ k) :
    ∃ x : ℝ, 0 ≤ x ∧ x ≤ 1 ∧ 1 / 2 ≤ |tent^[k + 1] x - l.eval (fun _ => x) 0| := by
  obtain ⟨T, hcard, hT⟩ := l.isCPWA_scalar h
  exact hT.sawtooth_error k (by omega)

end Layer

/-! ## Multilayer perceptrons are ReLU layers -/

/-- The layer of a ReLU multilayer perceptron is a ReLU layer. -/
theorem _root_.RigorousNN.FNN.DeepFNN.toLayer_isReLU {a b L : ℕ} (net : DeepFNN a b L) :
    (net.toLayer FNN.relu).IsReLU := by
  induction net with
  | affine l => exact trivial
  | cons l rest ih => exact ⟨⟨trivial, rfl⟩, ih⟩

/-- The region factor of a multilayer perceptron with `L` hidden layers of width at most
`m` is at most `(m + 1) ^ L`, so `Layer.isCPWA_scalar` recovers the classical bound. -/
theorem _root_.RigorousNN.FNN.DeepFNN.toLayer_regionFactor_le (σ : ℝ → ℝ) {a b L : ℕ}
    (net : DeepFNN a b L) {m : ℕ} (hw : net.maxWidth ≤ m) :
    (net.toLayer σ).regionFactor ≤ (m + 1) ^ L := by
  induction net with
  | affine l => exact le_of_eq rfl
  | @cons dIn dMid dOut L l rest ih =>
    have hw' : max dMid rest.maxWidth ≤ m := hw
    have h1 : dMid ≤ m := le_trans (le_max_left _ _) hw'
    have h2 := ih (le_trans (le_max_right _ _) hw')
    change 1 * (dMid + 1) * (rest.toLayer σ).regionFactor ≤ (m + 1) ^ (L + 1)
    calc 1 * (dMid + 1) * (rest.toLayer σ).regionFactor
        ≤ 1 * (m + 1) * (m + 1) ^ L :=
          Nat.mul_le_mul (Nat.mul_le_mul_left _ (by omega)) h2
      _ = (m + 1) ^ (L + 1) := by ring

end NN
end RigorousNN
