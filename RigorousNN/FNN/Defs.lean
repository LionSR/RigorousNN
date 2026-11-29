/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
import RigorousNN.NN.Layer

/-!
# Single-hidden-layer feedforward neural networks

A single-hidden-layer network is the layer `Sequential(Linear, σ, Linear)` of
`RigorousNN.NN.Layer`. This file defines its scalar form and the realization class
`fnnSpace`, and proves the closure properties used by the universal approximation theorems.

## Main definitions

* `RigorousNN.NN.Layer.shallowScalar` — the layer `Sequential(Linear, σ, Linear)` with one
  output, given by hidden weights `W`, hidden biases `b` and output weights `c`.
* `RigorousNN.FNN.fnnSpace` — the set of all functions realized by such layers of finite
  width with activation `σ`.

The activation functions `relu`, `ramp` and the predicate `IsSigmoidal` live in
`RigorousNN.NN.Activation`.
-/

open scoped BigOperators

namespace RigorousNN

namespace NN
namespace Layer

/-- The scalar single-hidden-layer network `Sequential(Linear, σ, Linear)` with hidden
weights `W` (`m × d`), hidden biases `b` and output weights `c`. -/
def shallowScalar {d m : ℕ} (σ : ℝ → ℝ) (W : Fin m → Fin d → ℝ) (b c : Fin m → ℝ) :
    Layer d 1 :=
  shallow σ W b fun _ => c

@[simp] lemma shallowScalar_eval {d m : ℕ} (σ : ℝ → ℝ) (W : Fin m → Fin d → ℝ)
    (b c : Fin m → ℝ) (x : Fin d → ℝ) (r : Fin 1) :
    (shallowScalar σ W b c).eval x r = ∑ j, c j * σ ((∑ i, W j i * x i) + b j) :=
  shallow_eval σ W b _ x r

lemma shallowScalar_depth {d m : ℕ} (σ : ℝ → ℝ) (W : Fin m → Fin d → ℝ) (b c : Fin m → ℝ) :
    (shallowScalar σ W b c).depth = 1 := rfl

lemma shallowScalar_width {d m : ℕ} (σ : ℝ → ℝ) (W : Fin m → Fin d → ℝ) (b c : Fin m → ℝ) :
    (shallowScalar σ W b c).width = m :=
  shallow_width σ W b _

lemma shallowScalar_isReLUMLP {d m : ℕ} (W : Fin m → Fin d → ℝ) (b c : Fin m → ℝ) :
    (shallowScalar NN.relu W b c).IsReLUMLP :=
  shallow_isReLUMLP W b _

end Layer
end NN

namespace FNN

open RigorousNN.NN

/-- The set of real-valued functions on `Fin d → ℝ` realized by a finite-width
single-hidden-layer network `Sequential(Linear, σ, Linear)`. -/
def fnnSpace (d : ℕ) (σ : ℝ → ℝ) : Set ((Fin d → ℝ) → ℝ) :=
  { f | ∃ (m : ℕ) (W : Fin m → Fin d → ℝ) (b c : Fin m → ℝ),
      ∀ x, (Layer.shallowScalar σ W b c).eval x 0 = f x }

/-- Membership in `fnnSpace` in terms of the explicit sum computed by the layer. -/
lemma mem_fnnSpace_iff {d : ℕ} {σ : ℝ → ℝ} {f : (Fin d → ℝ) → ℝ} :
    f ∈ fnnSpace d σ ↔
      ∃ (m : ℕ) (W : Fin m → Fin d → ℝ) (b c : Fin m → ℝ),
        ∀ x, ∑ j, c j * σ ((∑ i, W j i * x i) + b j) = f x := by
  simp only [fnnSpace, Set.mem_ofPred_eq, Layer.shallowScalar_eval]

/-- A single hidden neuron with output weight `c`, weight vector `w`, and bias `b`. -/
lemma mem_fnnSpace_singleUnit {d : ℕ} (σ : ℝ → ℝ) (c : ℝ) (w : Fin d → ℝ) (b : ℝ) :
    (fun x : Fin d → ℝ => c * σ ((∑ i : Fin d, w i * x i) + b)) ∈ fnnSpace d σ :=
  mem_fnnSpace_iff.mpr ⟨1, fun _ => w, fun _ => b, fun _ => c, fun x => by simp⟩

/-- The zero function is realized by the width-zero network. -/
theorem mem_fnnSpace_zero (d : ℕ) (σ : ℝ → ℝ) :
    (0 : (Fin d → ℝ) → ℝ) ∈ fnnSpace d σ :=
  mem_fnnSpace_iff.mpr ⟨0, Fin.elim0, Fin.elim0, Fin.elim0, fun x => by simp⟩

/-- The realization class `fnnSpace d σ` is closed under pointwise addition: concatenating
the hidden layers adds the widths and realizes the pointwise sum. -/
theorem mem_fnnSpace_add {d : ℕ} {σ : ℝ → ℝ} {f g : (Fin d → ℝ) → ℝ}
    (hf : f ∈ fnnSpace d σ) (hg : g ∈ fnnSpace d σ) :
    (f + g) ∈ fnnSpace d σ := by
  obtain ⟨m₁, W₁, b₁, c₁, h₁⟩ := mem_fnnSpace_iff.mp hf
  obtain ⟨m₂, W₂, b₂, c₂, h₂⟩ := mem_fnnSpace_iff.mp hg
  refine mem_fnnSpace_iff.mpr
    ⟨m₁ + m₂, Fin.append W₁ W₂, Fin.append b₁ b₂, Fin.append c₁ c₂, fun x => ?_⟩
  simp only [Fin.sum_univ_add, Fin.append_left, Fin.append_right, h₁ x, h₂ x]
  rfl

/-- The realization class `fnnSpace d σ` is closed under scalar multiplication. -/
theorem mem_fnnSpace_smul {d : ℕ} {σ : ℝ → ℝ} (a : ℝ) {f : (Fin d → ℝ) → ℝ}
    (hf : f ∈ fnnSpace d σ) : (a • f) ∈ fnnSpace d σ := by
  obtain ⟨m, W, b, c, h⟩ := mem_fnnSpace_iff.mp hf
  refine mem_fnnSpace_iff.mpr ⟨m, W, b, fun j => a * c j, fun x => ?_⟩
  simp only [mul_assoc, ← Finset.mul_sum, h x]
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
  obtain ⟨m, W, b, c, hnet⟩ := mem_fnnSpace_iff.mp hh
  refine mem_fnnSpace_iff.mpr ⟨m, fun j i => W j 0 * w i, b, c, fun x => ?_⟩
  dsimp only
  rw [← hnet (fun _ => ∑ i : Fin d, w i * x i)]
  simp only [Fin.sum_univ_one]
  refine Finset.sum_congr rfl fun j _ => ?_
  congr 2
  rw [Finset.mul_sum]
  congr 1
  exact Finset.sum_congr rfl fun i _ => by ring

/-- Precomposing a 1D network with an affine map `t ↦ w * t + b` preserves
`fnnSpace 1 σ` with the same width. -/
theorem mem_fnnSpace_one_comp_affine {σ : ℝ → ℝ} {u : (Fin 1 → ℝ) → ℝ}
    (hu : u ∈ fnnSpace 1 σ) (w b : ℝ) :
    (fun x : Fin 1 → ℝ => u (fun _ => w * x 0 + b)) ∈ fnnSpace 1 σ := by
  obtain ⟨m, W, β, c, hnet⟩ := mem_fnnSpace_iff.mp hu
  refine mem_fnnSpace_iff.mpr
    ⟨m, fun j _ => W j 0 * w, fun j => W j 0 * b + β j, c, fun x => ?_⟩
  dsimp only
  rw [← hnet (fun _ => w * x 0 + b)]
  simp only [Fin.sum_univ_one]
  refine Finset.sum_congr rfl fun j _ => ?_
  congr 2
  ring

/-- Every single-hidden-layer ramp network expands into a ReLU network of twice
the width. -/
theorem mem_fnnSpace_relu_of_ramp {d : ℕ} {f : (Fin d → ℝ) → ℝ}
    (hf : f ∈ fnnSpace d ramp) : f ∈ fnnSpace d relu := by
  obtain ⟨m, W, b, c, hnet⟩ := mem_fnnSpace_iff.mp hf
  have hterm : ∀ j : Fin m,
      (fun x : Fin d → ℝ => c j * ramp ((∑ i : Fin d, W j i * x i) + b j)) ∈
      fnnSpace d relu := by
    intro j
    have h1 := mem_fnnSpace_singleUnit relu (c j) (W j) (b j)
    have h2 := mem_fnnSpace_singleUnit relu (-c j) (W j) (b j - 1)
    have hadd := mem_fnnSpace_add h1 h2
    convert hadd using 1
    ext x
    simp only [Pi.add_apply, ramp]
    have harg : (∑ i : Fin d, W j i * x i) + (b j - 1) =
        (∑ i : Fin d, W j i * x i) + b j - 1 := by ring
    rw [harg]
    ring
  have hsum := mem_fnnSpace_finset_sum Finset.univ _ (fun j _ => hterm j)
  convert hsum using 1
  ext x
  exact (hnet x).symm

end FNN
end RigorousNN
