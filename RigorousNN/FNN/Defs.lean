/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
import Mathlib.Algebra.BigOperators.Fin
import Mathlib.Order.Filter.AtTopBot.Basic
import Mathlib.Topology.Order.Basic
import Mathlib.Topology.Instances.Real.Lemmas

/-!
# Single-hidden-layer feedforward neural networks

This file defines single-hidden-layer real feedforward neural networks, their
realization subspace `fnnSpace`, sigmoidal activation functions, and the
rectified linear unit (`relu`) together with its sigmoidal ramp reduction.

## Main definitions

* `RigorousNN.FNN.SingleHiddenLayer` — weights, biases, and output weights of a
  single-hidden-layer network of input dimension `d` and width `m`.
* `RigorousNN.FNN.SingleHiddenLayer.eval` — realization on `Fin d → ℝ`.
* `RigorousNN.FNN.fnnSpace` — the set of all functions realized by finite-width
  single-hidden-layer networks with activation `σ`.
* `RigorousNN.FNN.IsSigmoidal` — sigmoidal limit conditions at `-∞` and `+∞`.
* `RigorousNN.FNN.relu` — the rectified linear unit `t ↦ max t 0`.
-/

open scoped BigOperators

namespace RigorousNN
namespace FNN

/-- A single-hidden-layer feedforward neural network with `d` real inputs and `m`
hidden units. -/
structure SingleHiddenLayer (d m : ℕ) where
  /-- Input-to-hidden weight matrix (`m × d`). -/
  weights : Fin m → Fin d → ℝ
  /-- Hidden-layer biases. -/
  biases : Fin m → ℝ
  /-- Hidden-to-output linear weights. -/
  outWeights : Fin m → ℝ

/-- Evaluate a single-hidden-layer network with activation function `σ` at `x`. -/
def SingleHiddenLayer.eval {d m : ℕ} (σ : ℝ → ℝ) (net : SingleHiddenLayer d m)
    (x : Fin d → ℝ) : ℝ :=
  ∑ j : Fin m, net.outWeights j * σ ((∑ i : Fin d, net.weights j i * x i) + net.biases j)

/-- The set of real-valued functions on `Fin d → ℝ` realized by a finite-width
single-hidden-layer network with activation `σ`. -/
def fnnSpace (d : ℕ) (σ : ℝ → ℝ) : Set ((Fin d → ℝ) → ℝ) :=
  { f | ∃ (m : ℕ) (net : SingleHiddenLayer d m), ∀ x, net.eval σ x = f x }

/-- A single hidden neuron with output weight `c`, weight vector `w`, and bias `b`. -/
def singleUnit {d : ℕ} (c : ℝ) (w : Fin d → ℝ) (b : ℝ) : SingleHiddenLayer d 1 where
  weights := fun _ => w
  biases := fun _ => b
  outWeights := fun _ => c

lemma singleUnit_eval {d : ℕ} (σ : ℝ → ℝ) (c : ℝ) (w : Fin d → ℝ) (b : ℝ) (x : Fin d → ℝ) :
    (singleUnit c w b).eval σ x = c * σ ((∑ i : Fin d, w i * x i) + b) := by
  simp [singleUnit, SingleHiddenLayer.eval]

lemma mem_fnnSpace_singleUnit {d : ℕ} (σ : ℝ → ℝ) (c : ℝ) (w : Fin d → ℝ) (b : ℝ) :
    (fun x : Fin d → ℝ => c * σ ((∑ i : Fin d, w i * x i) + b)) ∈ fnnSpace d σ :=
  ⟨1, singleUnit c w b, fun x => singleUnit_eval σ c w b x⟩

/-- The zero function is realized by the width-zero network. -/
theorem mem_fnnSpace_zero (d : ℕ) (σ : ℝ → ℝ) :
    (0 : (Fin d → ℝ) → ℝ) ∈ fnnSpace d σ := by
  refine ⟨0, ⟨Fin.elim0, Fin.elim0, Fin.elim0⟩, fun x => ?_⟩
  simp [SingleHiddenLayer.eval]

/-- Concatenating two networks adds their widths and realizes the pointwise sum. -/
def SingleHiddenLayer.append {d m₁ m₂ : ℕ}
    (net₁ : SingleHiddenLayer d m₁) (net₂ : SingleHiddenLayer d m₂) :
    SingleHiddenLayer d (m₁ + m₂) where
  weights := Fin.append net₁.weights net₂.weights
  biases := Fin.append net₁.biases net₂.biases
  outWeights := Fin.append net₁.outWeights net₂.outWeights

lemma SingleHiddenLayer.eval_append {d m₁ m₂ : ℕ} (σ : ℝ → ℝ)
    (net₁ : SingleHiddenLayer d m₁) (net₂ : SingleHiddenLayer d m₂) (x : Fin d → ℝ) :
    (net₁.append net₂).eval σ x = net₁.eval σ x + net₂.eval σ x := by
  simp [SingleHiddenLayer.eval, SingleHiddenLayer.append, Fin.sum_univ_add]

/-- The realization class `fnnSpace d σ` is closed under pointwise addition. -/
theorem mem_fnnSpace_add {d : ℕ} {σ : ℝ → ℝ} {f g : (Fin d → ℝ) → ℝ}
    (hf : f ∈ fnnSpace d σ) (hg : g ∈ fnnSpace d σ) :
    (f + g) ∈ fnnSpace d σ := by
  rcases hf with ⟨m₁, net₁, h₁⟩
  rcases hg with ⟨m₂, net₂, h₂⟩
  refine ⟨m₁ + m₂, net₁.append net₂, fun x => ?_⟩
  rw [SingleHiddenLayer.eval_append, h₁ x, h₂ x]
  rfl

/-- Scaling the output weights scales the realized function. -/
def SingleHiddenLayer.smul {d m : ℕ} (a : ℝ) (net : SingleHiddenLayer d m) :
    SingleHiddenLayer d m where
  weights := net.weights
  biases := net.biases
  outWeights := fun j => a * net.outWeights j

lemma SingleHiddenLayer.eval_smul {d m : ℕ} (σ : ℝ → ℝ) (a : ℝ)
    (net : SingleHiddenLayer d m) (x : Fin d → ℝ) :
    (net.smul a).eval σ x = a * net.eval σ x := by
  simp [SingleHiddenLayer.eval, SingleHiddenLayer.smul, Finset.mul_sum, mul_assoc]

/-- The realization class `fnnSpace d σ` is closed under scalar multiplication. -/
theorem mem_fnnSpace_smul {d : ℕ} {σ : ℝ → ℝ} (a : ℝ) {f : (Fin d → ℝ) → ℝ}
    (hf : f ∈ fnnSpace d σ) : (a • f) ∈ fnnSpace d σ := by
  rcases hf with ⟨m, net, h⟩
  refine ⟨m, net.smul a, fun x => ?_⟩
  rw [SingleHiddenLayer.eval_smul, h x]
  rfl

/-- The realization class `fnnSpace d σ` is closed under finite sums. -/
theorem mem_fnnSpace_finset_sum {d : ℕ} {σ : ℝ → ℝ} {ι : Type*}
    (s : Finset ι) (f : ι → (Fin d → ℝ) → ℝ)
    (hf : ∀ i ∈ s, f i ∈ fnnSpace d σ) :
    (fun x => ∑ i ∈ s, f i x) ∈ fnnSpace d σ := by
  classical
  induction s using Finset.induction_on with
  | empty =>
    simp only [Finset.sum_empty]
    exact mem_fnnSpace_zero d σ
  | @insert a s ha ih =>
    have h1 : f a ∈ fnnSpace d σ := hf a (Finset.mem_insert_self a s)
    have h2 : (fun x => ∑ i ∈ s, f i x) ∈ fnnSpace d σ :=
      ih (fun i hi => hf i (Finset.mem_insert_of_mem hi))
    have hadd := mem_fnnSpace_add h1 h2
    convert hadd using 1
    ext x
    simp [Finset.sum_insert ha]

/-- Composing a 1D network with a linear functional `x ↦ ∑ i, w i * x i` yields
a `d`-dimensional network with the same width. -/
theorem mem_fnnSpace_comp_dot {d : ℕ} {σ : ℝ → ℝ} {h : (Fin 1 → ℝ) → ℝ}
    (hh : h ∈ fnnSpace 1 σ) (w : Fin d → ℝ) :
    (fun x : Fin d → ℝ => h (fun _ => ∑ i : Fin d, w i * x i)) ∈ fnnSpace d σ := by
  rcases hh with ⟨m, net, hnet⟩
  refine ⟨m, ⟨fun j i => net.weights j 0 * w i, net.biases, net.outWeights⟩, fun x => ?_⟩
  dsimp only
  rw [← hnet (fun _ => ∑ i : Fin d, w i * x i)]
  simp only [SingleHiddenLayer.eval, Fin.sum_univ_one]
  congr 1
  ext j
  congr 2
  rw [Finset.mul_sum]
  congr 1
  exact Finset.sum_congr rfl fun i _ => by ring

/-- Precomposing a 1D network with an affine map `t ↦ w * t + b` preserves
`fnnSpace 1 σ` with the same width. -/
theorem mem_fnnSpace_one_comp_affine {σ : ℝ → ℝ} {u : (Fin 1 → ℝ) → ℝ}
    (hu : u ∈ fnnSpace 1 σ) (w b : ℝ) :
    (fun x : Fin 1 → ℝ => u (fun _ => w * x 0 + b)) ∈ fnnSpace 1 σ := by
  rcases hu with ⟨m, net, hnet⟩
  refine ⟨m,
    ⟨fun j _ => net.weights j 0 * w,
     fun j => net.weights j 0 * b + net.biases j,
     net.outWeights⟩, fun x => ?_⟩
  dsimp only
  rw [← hnet (fun _ => w * x 0 + b)]
  simp only [SingleHiddenLayer.eval, Fin.sum_univ_one]
  refine Finset.sum_congr rfl fun j _ => ?_
  congr 2
  ring

/-- An activation function `σ : ℝ → ℝ` is sigmoidal if it tends to `0` at `-∞`
and to `1` at `+∞`. -/
def IsSigmoidal (σ : ℝ → ℝ) : Prop :=
  Filter.Tendsto σ Filter.atBot (nhds 0) ∧ Filter.Tendsto σ Filter.atTop (nhds 1)

/-- The rectified linear unit `ReLU(t) = max(t, 0)`. -/
def relu (t : ℝ) : ℝ := max t 0

/-- The piecewise-linear sigmoidal ramp `ramp(t) = ReLU(t) - ReLU(t - 1)`. -/
def ramp (t : ℝ) : ℝ := relu t - relu (t - 1)

lemma continuous_relu : Continuous relu :=
  continuous_id.max continuous_const

lemma continuous_ramp : Continuous ramp :=
  continuous_relu.sub (continuous_relu.comp (continuous_id.sub continuous_const))

lemma ramp_eq_zero_of_le_zero {t : ℝ} (ht : t ≤ 0) : ramp t = 0 := by
  have ht1 : t - 1 ≤ 0 := by linarith
  simp [ramp, relu, max_eq_right ht, max_eq_right ht1]

lemma ramp_eq_one_of_one_le {t : ℝ} (ht : 1 ≤ t) : ramp t = 1 := by
  have ht0 : 0 ≤ t := by linarith
  have ht1 : 0 ≤ t - 1 := by linarith
  simp [ramp, relu, max_eq_left ht0, max_eq_left ht1]

/-- The ramp activation `ReLU(t) - ReLU(t - 1)` is sigmoidal. -/
theorem isSigmoidal_ramp : IsSigmoidal ramp := by
  constructor
  · refine tendsto_const_nhds.congr' ?_
    filter_upwards [Filter.eventually_le_atBot (0 : ℝ)] with t ht
    exact (ramp_eq_zero_of_le_zero ht).symm
  · refine tendsto_const_nhds.congr' ?_
    filter_upwards [Filter.eventually_ge_atTop (1 : ℝ)] with t ht
    exact (ramp_eq_one_of_one_le ht).symm

/-- Every single-hidden-layer ramp network expands into a ReLU network of twice
the width. -/
theorem mem_fnnSpace_relu_of_ramp {d : ℕ} {f : (Fin d → ℝ) → ℝ}
    (hf : f ∈ fnnSpace d ramp) : f ∈ fnnSpace d relu := by
  rcases hf with ⟨m, net, hnet⟩
  have hterm : ∀ j : Fin m,
      (fun x : Fin d → ℝ =>
        net.outWeights j * ramp ((∑ i : Fin d, net.weights j i * x i) + net.biases j)) ∈
      fnnSpace d relu := by
    intro j
    have h1 := mem_fnnSpace_singleUnit relu (net.outWeights j) (net.weights j) (net.biases j)
    have h2 := mem_fnnSpace_singleUnit relu (-net.outWeights j) (net.weights j) (net.biases j - 1)
    have hadd := mem_fnnSpace_add h1 h2
    convert hadd using 1
    ext x
    simp only [Pi.add_apply, ramp]
    have harg : (∑ i : Fin d, net.weights j i * x i) + (net.biases j - 1) =
        (∑ i : Fin d, net.weights j i * x i) + net.biases j - 1 := by ring
    rw [harg]
    ring
  have hsum := mem_fnnSpace_finset_sum Finset.univ _ (fun j _ => hterm j)
  convert hsum using 1
  ext x
  exact (hnet x).symm

end FNN
end RigorousNN
