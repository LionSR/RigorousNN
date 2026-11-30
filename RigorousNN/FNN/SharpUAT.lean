/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
import Mathlib.Analysis.Calculus.LocalExtr.Rolle
import RigorousNN.FNN.DeepNarrow
import RigorousNN.FNN.UATVariants

/-!
# Sharp Quantitative Universal Approximation Theorems

Four strictly tightened quantitative universal approximation theorems, formulated natively
over `RigorousNN.NN.Layer`:

1. **Optimal width `d + 2` deep narrow ReLU MLP UAT in every dimension `d`**
   (`multiNarrowNet`, `relu_deep_narrow_multiDim_of_shallow`,
   `relu_deep_narrow_multiDim_uat`, `relu_deep_narrow_width_three_uat`): by replacing the
   separate positive/negative accumulator channels of `RigorousNN.FNN.DeepNarrow` with a
   single shifted nonnegative accumulator, every width-`m` shallow ReLU network on a compact
   box in `ℝ^d` is realized exactly by a depth-`m`, width-`(d + 2)` ReLU MLP. In 1D this
   gives universality at width `3`, strictly improving width `4`.
2. **Sharp 1D Lipschitz ReLU rate** (`pwLinearNet`, `relu_oneDim_lipschitz_sharp`):
   using only `N` hidden ReLU units (depth `1`, width `N`, improving `N + 2`), piecewise-linear
   interpolation on `[a, b]` achieves uniform error at most `L (b - a) / (2 N)`, twice as sharp
   as `L (b - a) / N`.
3. **Sharp 1D `C^{1,1}` quadratic `O(1 / N²)` ReLU rate with exact constant `1 / 8`**
   (`abs_sub_linear_interp_le_of_hasDerivAt_lipschitz`, `relu_oneDim_c1_lip_quadratic`): the
   same depth-`1`, width-`N` network `pwLinearNet` achieves uniform error at most
   `L₁ (b - a)² / (8 N²)` for functions with `L₁`-Lipschitz derivative, proved elementarily
   via Rolle's theorem.
4. **Variance-reduced and centered bounded-range Barron `L²` rates**
   (`barron_l2_rate_variance_reduced`, `barron_l2_rate_bounded_range`,
   `barron_l2_rate_sigmoid_sharp`, `barron_l2_rate_ramp_sharp`): preserving the exact
   `- ‖f‖²_{L²}` variance reduction from `maurey_empirical_bound`, and centering activations
   valued in `[α, β]` via an output bias to halve the Barron error (4× fewer neurons) for
   `Real.sigmoid` and `NN.ramp`.
-/

open scoped BigOperators

namespace RigorousNN
namespace FNN

open RigorousNN.NN
open scoped RigorousNN.NN.Layer

/-! ## 1. Optimal width `d + 2` deep narrow ReLU MLP UAT -/

section DeepNarrowMultiDim

private lemma sum_fin_add_two {d : ℕ} (f : Fin (d + 2) → ℝ) :
    ∑ r : Fin (d + 2), f r =
      (∑ i : Fin d, f i.castSucc.castSucc) + f (Fin.last d).castSucc + f (Fin.last (d + 1)) := by
  rw [Fin.sum_univ_castSucc, Fin.sum_univ_castSucc]

/-- The first `j` terms of a single-hidden-layer ReLU network on `ℝ^d` with input weights `w`,
biases `β`, and output weights `c`. -/
noncomputable def multiShallowSum {d : ℕ} (w : ℕ → Fin d → ℝ) (β c : ℕ → ℝ) (j : ℕ)
    (x : Fin d → ℝ) : ℝ :=
  ∑ r ∈ Finset.range j, c r * relu ((∑ i : Fin d, w r i * x i) + β r)

/-- The empty partial sum of a shallow network is zero. -/
lemma multiShallowSum_zero {d : ℕ} (w : ℕ → Fin d → ℝ) (β c : ℕ → ℝ) (x : Fin d → ℝ) :
    multiShallowSum w β c 0 x = 0 := by
  simp [multiShallowSum]

/-- Appending the `j`-th neuron to a partial sum of a shallow network. -/
lemma multiShallowSum_succ {d : ℕ} (w : ℕ → Fin d → ℝ) (β c : ℕ → ℝ) (j : ℕ) (x : Fin d → ℝ) :
    multiShallowSum w β c (j + 1) x =
      multiShallowSum w β c j x + c j * relu ((∑ i : Fin d, w j i * x i) + β j) :=
  Finset.sum_range_succ _ _

/-- Input layer of width `d + 2`: maps `x ↦ (x - a, ⟨w₀, x⟩ + β₀, M)`. -/
noncomputable def multiNarrowInLayer {d : ℕ} (a w0 : Fin d → ℝ) (β0 M : ℝ) : Layer d (d + 2) :=
  .dense
    (fun r i =>
      if r.val < d then (if r.val = i.val then 1 else 0)
      else if r.val = d then w0 i else 0)
    (fun r =>
      if h : r.val < d then -a ⟨r.val, h⟩
      else if r.val = d then β0 else M)

/-- Hidden layer of width `d + 2`: from `(u, K, S)` it computes
`(u, ⟨w', u + a⟩ + β', S + c * K)`. -/
noncomputable def multiNarrowHiddenLayer {d : ℕ} (a w' : Fin d → ℝ) (β' c : ℝ) :
    Layer (d + 2) (d + 2) :=
  .dense
    (fun r s =>
      if r.val < d then (if r = s then 1 else 0)
      else if r.val = d then (if hs : s.val < d then w' ⟨s.val, hs⟩ else 0)
      else (if s.val = d then c else if s.val = d + 1 then 1 else 0))
    (fun r =>
      if r.val < d then 0
      else if r.val = d then (∑ i : Fin d, w' i * a i) + β' else 0)

/-- Output layer of width `d + 2`: maps `(u, K, S) ↦ c * K + S - M`. -/
noncomputable def multiNarrowOutLayer (d : ℕ) (c M : ℝ) : Layer (d + 2) 1 :=
  .dense
    (fun _ s => if s.val = d then c else if s.val = d + 1 then 1 else 0)
    (fun _ => -M)

private lemma multiNarrowInLayer_eval_coord {d : ℕ} (a w0 : Fin d → ℝ) (β0 M : ℝ)
    (x : Fin d → ℝ) (i : Fin d) :
    (multiNarrowInLayer a w0 β0 M).eval x i.castSucc.castSucc = x i - a i := by
  simp only [multiNarrowInLayer, Layer.eval_dense, Fin.val_castSucc, i.isLt, ↓reduceIte,
    ↓reduceDIte, Fin.eta]
  rw [Finset.sum_eq_single i]
  · simp [sub_eq_add_neg]
  · intro k _ hki
    have hval : i.val ≠ k.val := fun h => hki (Fin.ext h.symm)
    simp [hval]
  · intro h
    exact absurd (Finset.mem_univ i) h

private lemma multiNarrowInLayer_eval_neuron {d : ℕ} (a w0 : Fin d → ℝ) (β0 M : ℝ)
    (x : Fin d → ℝ) :
    (multiNarrowInLayer a w0 β0 M).eval x (Fin.last d).castSucc =
      (∑ i : Fin d, w0 i * x i) + β0 := by
  simp [multiNarrowInLayer]

private lemma multiNarrowInLayer_eval_acc {d : ℕ} (a w0 : Fin d → ℝ) (β0 M : ℝ)
    (x : Fin d → ℝ) :
    (multiNarrowInLayer a w0 β0 M).eval x (Fin.last (d + 1)) = M := by
  simp [multiNarrowInLayer]

private lemma multiNarrowHiddenLayer_eval_coord {d : ℕ} (a w' : Fin d → ℝ) (β' c : ℝ)
    (h : Fin (d + 2) → ℝ) (i : Fin d) :
    (multiNarrowHiddenLayer a w' β' c).eval h i.castSucc.castSucc = h i.castSucc.castSucc := by
  simp only [multiNarrowHiddenLayer, Layer.eval_dense, Fin.val_castSucc, i.isLt, ↓reduceIte,
    add_zero]
  rw [Finset.sum_eq_single i.castSucc.castSucc]
  · simp
  · intro s _ hs
    simp [Ne.symm hs]
  · intro hm
    exact absurd (Finset.mem_univ _) hm

private lemma multiNarrowHiddenLayer_eval_neuron {d : ℕ} (a w' : Fin d → ℝ) (β' c : ℝ)
    (h : Fin (d + 2) → ℝ) :
    (multiNarrowHiddenLayer a w' β' c).eval h (Fin.last d).castSucc =
      (∑ i : Fin d, w' i * (h i.castSucc.castSucc + a i)) + β' := by
  simp only [multiNarrowHiddenLayer, Layer.eval_dense, Fin.val_castSucc, Fin.val_last,
    lt_self_iff_false, ↓reduceIte]
  rw [sum_fin_add_two]
  simp only [Fin.val_castSucc, Fin.val_last, Fin.is_lt, ↓reduceDIte, Fin.eta, lt_self_iff_false,
    zero_mul, add_zero, show ¬(d + 1 < d) by omega]
  have hsum : (∑ i : Fin d, w' i * (h i.castSucc.castSucc + a i)) =
      (∑ i : Fin d, w' i * h i.castSucc.castSucc) + ∑ i : Fin d, w' i * a i := by
    rw [← Finset.sum_add_distrib]
    refine Finset.sum_congr rfl fun i _ => by ring
  rw [hsum]
  ring

private lemma multiNarrowHiddenLayer_eval_acc {d : ℕ} (a w' : Fin d → ℝ) (β' c : ℝ)
    (h : Fin (d + 2) → ℝ) :
    (multiNarrowHiddenLayer a w' β' c).eval h (Fin.last (d + 1)) =
      h (Fin.last (d + 1)) + c * h (Fin.last d).castSucc := by
  simp only [multiNarrowHiddenLayer, Layer.eval_dense, Fin.val_last,
    show ¬(d + 1 < d) by omega, show ¬(d + 1 = d) by omega, ↓reduceIte, add_zero]
  rw [sum_fin_add_two]
  have hzero : ∑ i : Fin d,
      (if (i.castSucc.castSucc : Fin (d + 2)).val = d then c
        else if (i.castSucc.castSucc : Fin (d + 2)).val = d + 1 then (1 : ℝ) else 0) *
        h i.castSucc.castSucc = 0 := by
    refine Finset.sum_eq_zero fun i _ => ?_
    simp [show i.val ≠ d by omega, show i.val ≠ d + 1 by omega]
  rw [hzero]
  simp [add_comm]

private lemma multiNarrowOutLayer_eval (d : ℕ) (c M : ℝ) (h : Fin (d + 2) → ℝ) :
    (multiNarrowOutLayer d c M).eval h 0 =
      c * h (Fin.last d).castSucc + h (Fin.last (d + 1)) - M := by
  simp only [multiNarrowOutLayer, Layer.eval_dense]
  rw [sum_fin_add_two]
  have hzero : ∑ i : Fin d,
      (if (i.castSucc.castSucc : Fin (d + 2)).val = d then c
        else if (i.castSucc.castSucc : Fin (d + 2)).val = d + 1 then (1 : ℝ) else 0) *
        h i.castSucc.castSucc = 0 := by
    refine Finset.sum_eq_zero fun i _ => ?_
    simp [show i.val ≠ d by omega, show i.val ≠ d + 1 by omega]
  rw [hzero]
  simp [sub_eq_add_neg]

/-- Tail of the width-`(d + 2)` deep narrow network after the hidden layer holding neuron `j`. -/
noncomputable def multiNarrowTail {d : ℕ} (a : Fin d → ℝ) (w : ℕ → Fin d → ℝ) (β c : ℕ → ℝ)
    (M : ℝ) : ℕ → ℕ → Layer (d + 2) 1
  | j, 0 => multiNarrowOutLayer d (c j) M
  | j, k + 1 =>
      multiNarrowHiddenLayer a (w (j + 1)) (β (j + 1)) (c j) ⨟ Layer.relu ⨟
        multiNarrowTail a w β c M (j + 1) k

/-- The tail of the multidimensional narrow network has width at most `d + 2`. -/
lemma multiNarrowTail_width {d : ℕ} (a : Fin d → ℝ) (w : ℕ → Fin d → ℝ) (β c : ℕ → ℝ)
    (M : ℝ) (k : ℕ) :
    ∀ j : ℕ, (multiNarrowTail a w β c M j k).width ≤ d + 2 := by
  induction k with
  | zero => exact fun _ => Nat.zero_le (d + 2)
  | succ k ih =>
    intro j
    have h := ih (j + 1)
    change max (max 0 (d + 2)) (multiNarrowTail a w β c M (j + 1) k).width ≤ d + 2
    omega

/-- The tail of length `k` has nonlinear depth `k`. -/
lemma multiNarrowTail_depth {d : ℕ} (a : Fin d → ℝ) (w : ℕ → Fin d → ℝ) (β c : ℕ → ℝ)
    (M : ℝ) (k : ℕ) :
    ∀ j : ℕ, (multiNarrowTail a w β c M j k).depth = k := by
  induction k with
  | zero => exact fun _ => rfl
  | succ k ih =>
    intro j
    change (0 + 1) + (multiNarrowTail a w β c M (j + 1) k).depth = k + 1
    rw [ih (j + 1)]
    omega

/-- Every multidimensional narrow tail is a ReLU MLP. -/
lemma multiNarrowTail_isReLUMLP {d : ℕ} (a : Fin d → ℝ) (w : ℕ → Fin d → ℝ) (β c : ℕ → ℝ)
    (M : ℝ) (k : ℕ) :
    ∀ j : ℕ, (multiNarrowTail a w β c M j k).IsReLUMLP := by
  induction k with
  | zero => exact fun _ => trivial
  | succ k ih => exact fun j => ⟨⟨trivial, rfl⟩, ih (j + 1)⟩

/-- Invariant of the width-`(d + 2)` tail: if the state holds `(x - a, neuron_j, M + S_j)` and
all subsequent shifted partial sums stay nonnegative, the tail outputs `S_{j + k + 1}`. -/
lemma multiNarrowTail_eval {d : ℕ} (a : Fin d → ℝ) (w : ℕ → Fin d → ℝ) (β c : ℕ → ℝ)
    (M : ℝ) (k : ℕ) :
    ∀ (j : ℕ) (h : Fin (d + 2) → ℝ) (x : Fin d → ℝ),
      (∀ i : Fin d, a i ≤ x i) →
      (∀ r : ℕ, j < r → r ≤ j + k → 0 ≤ M + multiShallowSum w β c r x) →
      (∀ i : Fin d, h i.castSucc.castSucc = x i - a i) →
      h (Fin.last d).castSucc = relu ((∑ i : Fin d, w j i * x i) + β j) →
      h (Fin.last (d + 1)) = M + multiShallowSum w β c j x →
        (multiNarrowTail a w β c M j k).eval h 0 = multiShallowSum w β c (j + k + 1) x := by
  induction k with
  | zero =>
    intro j h x _ _ _ hneuron hacc
    change (multiNarrowOutLayer d (c j) M).eval h 0 = multiShallowSum w β c (j + 1) x
    rw [multiNarrowOutLayer_eval, hneuron, hacc, multiShallowSum_succ]
    ring
  | succ k ih =>
    intro j h x hax hM hcoord hneuron hacc
    let L := multiNarrowHiddenLayer a (w (j + 1)) (β (j + 1)) (c j)
    let h' : Fin (d + 2) → ℝ := fun r => relu (L.eval h r)
    have hcoord' : ∀ i : Fin d, h' i.castSucc.castSucc = x i - a i := by
      intro i
      dsimp [h', L]
      rw [multiNarrowHiddenLayer_eval_coord, hcoord i, relu_of_nonneg (sub_nonneg.mpr (hax i))]
    have hneuron' : h' (Fin.last d).castSucc =
        relu ((∑ i : Fin d, w (j + 1) i * x i) + β (j + 1)) := by
      dsimp [h', L]
      rw [multiNarrowHiddenLayer_eval_neuron]
      congr 1
      have harg : (∑ i : Fin d, w (j + 1) i * (h i.castSucc.castSucc + a i)) =
          ∑ i : Fin d, w (j + 1) i * x i := by
        refine Finset.sum_congr rfl fun i _ => ?_
        rw [hcoord i]
        ring
      rw [harg]
    have hacc' : h' (Fin.last (d + 1)) = M + multiShallowSum w β c (j + 1) x := by
      dsimp [h', L]
      rw [multiNarrowHiddenLayer_eval_acc, hacc, hneuron]
      have heq : M + multiShallowSum w β c j x +
          c j * relu ((∑ i : Fin d, w j i * x i) + β j) =
          M + multiShallowSum w β c (j + 1) x := by
        rw [multiShallowSum_succ]
        ring
      rw [heq, relu_of_nonneg (hM (j + 1) (by omega) (by omega))]
    have hM' : ∀ r : ℕ, j + 1 < r → r ≤ j + 1 + k → 0 ≤ M + multiShallowSum w β c r x :=
      fun r hr1 hr2 => hM r (by omega) (by omega)
    have key := ih (j + 1) h' x hax hM' hcoord' hneuron' hacc'
    have hidx : j + 1 + k + 1 = j + (k + 1) + 1 := by omega
    rw [hidx] at key
    exact key

/-- Deep narrow ReLU MLP on `ℝ^d` with `k + 1` hidden layers of width `d + 2`. -/
noncomputable def multiNarrowNet {d : ℕ} (a : Fin d → ℝ) (w : ℕ → Fin d → ℝ) (β c : ℕ → ℝ)
    (M : ℝ) (k : ℕ) : Layer d 1 :=
  multiNarrowInLayer a (w 0) (β 0) M ⨟ Layer.relu ⨟ multiNarrowTail a w β c M 0 k

/-- The multidimensional narrow network has width at most `d + 2`. -/
theorem multiNarrowNet_width {d : ℕ} (a : Fin d → ℝ) (w : ℕ → Fin d → ℝ) (β c : ℕ → ℝ)
    (M : ℝ) (k : ℕ) :
    (multiNarrowNet a w β c M k).width ≤ d + 2 := by
  have h := multiNarrowTail_width a w β c M k 0
  change max (max 0 (d + 2)) (multiNarrowTail a w β c M 0 k).width ≤ d + 2
  omega

/-- The multidimensional narrow network has nonlinear depth `k + 1`. -/
theorem multiNarrowNet_depth {d : ℕ} (a : Fin d → ℝ) (w : ℕ → Fin d → ℝ) (β c : ℕ → ℝ)
    (M : ℝ) (k : ℕ) :
    (multiNarrowNet a w β c M k).depth = k + 1 := by
  change (0 + 1) + (multiNarrowTail a w β c M 0 k).depth = k + 1
  rw [multiNarrowTail_depth]
  omega

/-- The multidimensional narrow network is a ReLU MLP. -/
theorem multiNarrowNet_isReLUMLP {d : ℕ} (a : Fin d → ℝ) (w : ℕ → Fin d → ℝ) (β c : ℕ → ℝ)
    (M : ℝ) (k : ℕ) :
    (multiNarrowNet a w β c M k).IsReLUMLP :=
  ⟨⟨trivial, rfl⟩, multiNarrowTail_isReLUMLP a w β c M k 0⟩

/-- On `{x | ∀ i, a i ≤ x i}` where all shifted partial sums of order `≤ k` are nonnegative,
`multiNarrowNet` computes the first `k + 1` terms of the shallow ReLU network. -/
theorem multiNarrowNet_eval {d : ℕ} (a : Fin d → ℝ) (w : ℕ → Fin d → ℝ) (β c : ℕ → ℝ)
    (M : ℝ) (k : ℕ) {x : Fin d → ℝ}
    (hax : ∀ i : Fin d, a i ≤ x i)
    (hM : ∀ r : ℕ, r ≤ k → 0 ≤ M + multiShallowSum w β c r x) :
    (multiNarrowNet a w β c M k).eval x 0 = multiShallowSum w β c (k + 1) x := by
  let h0 : Fin (d + 2) → ℝ := fun r => relu ((multiNarrowInLayer a (w 0) (β 0) M).eval x r)
  have hcoord : ∀ i : Fin d, h0 i.castSucc.castSucc = x i - a i := by
    intro i
    dsimp [h0]
    rw [multiNarrowInLayer_eval_coord, relu_of_nonneg (sub_nonneg.mpr (hax i))]
  have hneuron : h0 (Fin.last d).castSucc = relu ((∑ i : Fin d, w 0 i * x i) + β 0) := by
    dsimp [h0]
    rw [multiNarrowInLayer_eval_neuron]
  have hM0 : 0 ≤ M := by
    simpa [multiShallowSum_zero] using hM 0 (Nat.zero_le k)
  have hacc : h0 (Fin.last (d + 1)) = M + multiShallowSum w β c 0 x := by
    dsimp [h0]
    rw [multiNarrowInLayer_eval_acc, relu_of_nonneg hM0, multiShallowSum_zero, add_zero]
  have key := multiNarrowTail_eval a w β c M k 0 h0 x hax
    (fun r _ hr => hM r (by omega)) hcoord hneuron hacc
  have hidx : 0 + k + 1 = k + 1 := by omega
  rw [hidx] at key
  exact key

/-- **Optimal-width `d + 2` width-for-depth conversion in `ℝ^d`.** Every single-hidden-layer
ReLU network of width `m` on `ℝ^d` agrees on any box `∏ i, [a i, b i]` with a ReLU MLP of
depth `m` and width at most `d + 2`. -/
theorem relu_deep_narrow_multiDim_of_shallow {d m : ℕ}
    (W : Fin m → Fin d → ℝ) (B C : Fin m → ℝ) (a b : Fin d → ℝ) :
    ∃ deep : Layer d 1, deep.IsReLUMLP ∧ deep.depth = m ∧ deep.width ≤ d + 2 ∧
      ∀ x : Fin d → ℝ, (∀ i : Fin d, a i ≤ x i ∧ x i ≤ b i) →
        deep.eval x 0 = (Layer.shallowScalar relu W B C).eval x 0 := by
  cases m with
  | zero =>
    refine ⟨Layer.dense (0 : Fin 1 → Fin d → ℝ) 0, trivial, rfl, Nat.zero_le _, ?_⟩
    intro x _
    simp
  | succ k =>
    let R : Fin (k + 1) → ℝ := fun j => (∑ i : Fin d, |W j i| * max |a i| |b i|) + |B j|
    let M : ℝ := ∑ j : Fin (k + 1), |C j| * R j
    let extW : ℕ → Fin d → ℝ := fun r i => if h : r < k + 1 then W ⟨r, h⟩ i else 0
    let extB : ℕ → ℝ := fun r => if h : r < k + 1 then B ⟨r, h⟩ else 0
    let extC : ℕ → ℝ := fun r => if h : r < k + 1 then C ⟨r, h⟩ else 0
    refine ⟨multiNarrowNet a extW extB extC M k,
      multiNarrowNet_isReLUMLP _ _ _ _ _ _,
      multiNarrowNet_depth _ _ _ _ _ _,
      multiNarrowNet_width _ _ _ _ _ _,
      fun x hx => ?_⟩
    have hR_nonneg : ∀ j : Fin (k + 1), 0 ≤ R j := fun j =>
      add_nonneg
        (Finset.sum_nonneg fun i _ =>
          mul_nonneg (abs_nonneg _) (le_trans (abs_nonneg _) (le_max_left _ _)))
        (abs_nonneg _)
    have hx_abs : ∀ i : Fin d, |x i| ≤ max |a i| |b i| := by
      intro i
      rw [abs_le]
      have h1 : -(max |a i| |b i|) ≤ a i := by
        have ha : -|a i| ≤ a i := neg_abs_le (a i)
        linarith [le_max_left |a i| |b i|]
      have h2 : b i ≤ max |a i| |b i| := le_trans (le_abs_self (b i)) (le_max_right _ _)
      exact ⟨le_trans h1 (hx i).1, le_trans (hx i).2 h2⟩
    have hterm_le : ∀ j : Fin (k + 1),
        |C j * relu ((∑ i : Fin d, W j i * x i) + B j)| ≤ |C j| * R j := by
      intro j
      rw [abs_mul, abs_of_nonneg (relu_nonneg _)]
      refine mul_le_mul_of_nonneg_left ?_ (abs_nonneg _)
      refine max_le ?_ (hR_nonneg j)
      calc
        (∑ i : Fin d, W j i * x i) + B j
            ≤ |(∑ i : Fin d, W j i * x i) + B j| := le_abs_self _
        _ ≤ |∑ i : Fin d, W j i * x i| + |B j| := abs_add_le _ _
        _ ≤ (∑ i : Fin d, |W j i * x i|) + |B j| :=
              add_le_add_left (Finset.abs_sum_le_sum_abs _ _) _
        _ = (∑ i : Fin d, |W j i| * |x i|) + |B j| := by
              congr 1
              exact Finset.sum_congr rfl fun i _ => abs_mul _ _
        _ ≤ (∑ i : Fin d, |W j i| * max |a i| |b i|) + |B j| :=
              add_le_add_left
                (Finset.sum_le_sum fun i _ => mul_le_mul_of_nonneg_left (hx_abs i) (abs_nonneg _))
                _
    have hM_inv : ∀ r : ℕ, r ≤ k → 0 ≤ M + multiShallowSum extW extB extC r x := by
      intro r hr
      have habs_le : |multiShallowSum extW extB extC r x| ≤ M := by
        calc
          |multiShallowSum extW extB extC r x|
              ≤ ∑ t ∈ Finset.range r,
                  |extC t * relu ((∑ i : Fin d, extW t i * x i) + extB t)| :=
                Finset.abs_sum_le_sum_abs _ _
          _ ≤ ∑ t ∈ Finset.range (k + 1),
                |extC t * relu ((∑ i : Fin d, extW t i * x i) + extB t)| :=
                Finset.sum_le_sum_of_subset_of_nonneg (Finset.range_mono (by omega))
                  fun _ _ _ => abs_nonneg _
          _ = ∑ j : Fin (k + 1), |C j * relu ((∑ i : Fin d, W j i * x i) + B j)| := by
                rw [Finset.sum_range]
                refine Finset.sum_congr rfl fun j _ => ?_
                simp only [extW, extB, extC, j.isLt, ↓reduceDIte, Fin.eta]
          _ ≤ M := Finset.sum_le_sum fun j _ => hterm_le j
      linarith [neg_abs_le (multiShallowSum extW extB extC r x)]
    rw [multiNarrowNet_eval a extW extB extC M k (fun i => (hx i).1) hM_inv,
      Layer.shallowScalar_eval]
    unfold multiShallowSum
    rw [Finset.sum_range]
    refine Finset.sum_congr rfl fun j _ => ?_
    simp only [extW, extB, extC, j.isLt, ↓reduceDIte, Fin.eta]

/-- **Optimal-width `d + 2` multidimensional deep narrow ReLU UAT.** For every dimension `d`,
compact `K ⊂ ℝ^d`, continuous `f` on `K`, and `ε > 0`, there is a ReLU MLP of width at most
`d + 2` uniformly approximating `f` within `ε` on `K`. -/
theorem relu_deep_narrow_multiDim_uat {d : ℕ} {K : Set (Fin d → ℝ)} (hK : IsCompact K)
    (f : (Fin d → ℝ) → ℝ) (hf : ContinuousOn f K) {ε : ℝ} (hε : 0 < ε) :
    ∃ deep : Layer d 1, deep.IsReLUMLP ∧ deep.width ≤ d + 2 ∧
      ∀ x ∈ K, |f x - deep.eval x 0| < ε := by
  obtain ⟨R, hR⟩ := hK.isBounded.subset_closedBall (0 : Fin d → ℝ)
  obtain ⟨u, ⟨m, W, B, C, hnet⟩, hbd⟩ := relu_uat hK f hf hε
  obtain ⟨deep, hrelu, _, hw, hdeep⟩ :=
    relu_deep_narrow_multiDim_of_shallow W B C (fun _ => -R) (fun _ => R)
  refine ⟨deep, hrelu, hw, fun x hx => ?_⟩
  have hbox : ∀ i : Fin d, -R ≤ x i ∧ x i ≤ R := by
    intro i
    have hnorm : ‖x‖ ≤ R := mem_closedBall_zero_iff.mp (hR hx)
    have hi : |x i| ≤ R := le_trans (norm_le_pi_norm x i) hnorm
    exact abs_le.mp hi
  rw [hdeep x hbox, hnet x]
  exact hbd x hx

/-- **Width-`3` 1D deep narrow ReLU UAT** (strictly improving width `4` in
`RigorousNN.FNN.relu_deep_narrow_uat`): every continuous function on `[a, b]` is uniformly
approximated by ReLU MLPs of width at most `3`. -/
theorem relu_deep_narrow_width_three_uat (a b : ℝ) (g : ℝ → ℝ)
    (hg : ContinuousOn g (Set.Icc a b)) {ε : ℝ} (hε : 0 < ε) :
    ∃ deep : Layer 1 1, deep.IsReLUMLP ∧ deep.width ≤ 3 ∧
      ∀ t ∈ Set.Icc a b, |g t - deep.eval (fun _ => t) 0| < ε := by
  let φ : ℝ → (Fin 1 → ℝ) := fun t _ => t
  have hφ : Continuous φ := continuous_pi fun _ => continuous_id
  have hK : IsCompact (φ '' Set.Icc a b) := isCompact_Icc.image hφ
  have hf : ContinuousOn (fun x : Fin 1 → ℝ => g (x 0)) (φ '' Set.Icc a b) :=
    hg.comp (continuous_apply 0).continuousOn (by rintro _ ⟨t, ht, rfl⟩; exact ht)
  obtain ⟨deep, hrelu, hw, hbd⟩ := relu_deep_narrow_multiDim_uat hK _ hf hε
  exact ⟨deep, hrelu, hw, fun t ht => hbd (φ t) ⟨t, ht, rfl⟩⟩

end DeepNarrowMultiDim

/-! ## 2 & 3. Sharp 1D Lipschitz and `C^{1,1}` Quadratic ReLU Rates -/

section SharpOneDimReLU

/-- The `k`-th uniform knot on `[a, b]` with `N` subintervals. -/
noncomputable def pwLinearKnot (a b : ℝ) (N k : ℕ) : ℝ :=
  a + (k : ℝ) * ((b - a) / (N : ℝ))

/-- The secant slope of `g` on the `k`-th uniform subinterval of `[a, b]`. -/
noncomputable def pwLinearSlope (a b : ℝ) (g : ℝ → ℝ) (N k : ℕ) : ℝ :=
  (g (pwLinearKnot a b N (k + 1)) - g (pwLinearKnot a b N k)) / ((b - a) / (N : ℝ))

/-- Explicit depth-`1`, width-`N` native ReLU MLP computing the piecewise-linear interpolant
of `g` on the `N + 1` uniform knots of `[a, b]`. Placing `g a` in the output bias and dropping
the vanishing endpoint knot `relu (x - b)` uses only `N` hidden ReLU units. -/
noncomputable def pwLinearNet (a b : ℝ) (g : ℝ → ℝ) (N : ℕ) : Layer 1 1 :=
  Layer.dense (fun (_ : Fin N) (_ : Fin 1) => (1 : ℝ)) (fun k => -pwLinearKnot a b N k.val) ⨟
    Layer.relu ⨟
    Layer.dense
      (fun _ k =>
        if k.val = 0 then pwLinearSlope a b g N 0
        else pwLinearSlope a b g N k.val - pwLinearSlope a b g N (k.val - 1))
      (fun _ => g a)

/-- `pwLinearNet` is a ReLU MLP. -/
lemma pwLinearNet_isReLUMLP (a b : ℝ) (g : ℝ → ℝ) (N : ℕ) :
    (pwLinearNet a b g N).IsReLUMLP :=
  ⟨⟨trivial, rfl⟩, trivial⟩

/-- `pwLinearNet` has nonlinear depth `1`. -/
lemma pwLinearNet_depth (a b : ℝ) (g : ℝ → ℝ) (N : ℕ) :
    (pwLinearNet a b g N).depth = 1 :=
  rfl

/-- `pwLinearNet` has width `N`. -/
lemma pwLinearNet_width (a b : ℝ) (g : ℝ → ℝ) (N : ℕ) :
    (pwLinearNet a b g N).width = N := by
  simp [pwLinearNet, Layer.width, Layer.relu]

/-- `pwLinearNet` has `N` hidden ReLU neurons. -/
lemma pwLinearNet_numNeurons (a b : ℝ) (g : ℝ → ℝ) (N : ℕ) :
    (pwLinearNet a b g N).numNeurons = N := by
  simp [pwLinearNet, Layer.numNeurons, Layer.relu]

private lemma pwLinearKnot_step (a b : ℝ) (N k : ℕ) :
    pwLinearKnot a b N (k + 1) - pwLinearKnot a b N k = (b - a) / (N : ℝ) := by
  unfold pwLinearKnot
  push_cast
  ring

private lemma pwLinearKnot_last {a b : ℝ} {N : ℕ} (hN : 1 ≤ N) :
    pwLinearKnot a b N N = b := by
  unfold pwLinearKnot
  have hN_ne : (N : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr (by omega)
  rw [mul_div_cancel₀ _ hN_ne]
  ring

private lemma pwLinearKnot_mem {a b : ℝ} (hab : a < b) {N k : ℕ} (hN : 1 ≤ N) (hk : k ≤ N) :
    pwLinearKnot a b N k ∈ Set.Icc a b := by
  have hN_pos : (0 : ℝ) < (N : ℝ) := Nat.cast_pos.mpr (by omega)
  have hh_pos : 0 < (b - a) / (N : ℝ) := div_pos (sub_pos.mpr hab) hN_pos
  unfold pwLinearKnot
  constructor
  · have : 0 ≤ (k : ℝ) * ((b - a) / (N : ℝ)) := mul_nonneg (Nat.cast_nonneg k) (le_of_lt hh_pos)
    linarith
  · have hk' : (k : ℝ) ≤ (N : ℝ) := Nat.cast_le.mpr hk
    have hmul : (k : ℝ) * ((b - a) / (N : ℝ)) ≤ (N : ℝ) * ((b - a) / (N : ℝ)) :=
      mul_le_mul_of_nonneg_right hk' (le_of_lt hh_pos)
    have hNh : (N : ℝ) * ((b - a) / (N : ℝ)) = b - a := mul_div_cancel₀ _ (ne_of_gt hN_pos)
    linarith

/-- On `[a, b]`, every `x` lies in some uniform subinterval `[x_j, x_{j+1}]` on which
`pwLinearNet a b g N` coincides with the exact linear interpolant between `g(x_j)` and
`g(x_{j+1})`. -/
lemma pwLinearNet_eval_subinterval {a b : ℝ} (hab : a < b) (g : ℝ → ℝ)
    {N : ℕ} (hN : 1 ≤ N) {x : ℝ} (hx : x ∈ Set.Icc a b) :
    ∃ j : ℕ, j < N ∧
      pwLinearKnot a b N j ≤ x ∧ x ≤ pwLinearKnot a b N (j + 1) ∧
      pwLinearKnot a b N j ∈ Set.Icc a b ∧ pwLinearKnot a b N (j + 1) ∈ Set.Icc a b ∧
      (pwLinearNet a b g N).eval (fun _ => x) 0 =
        g (pwLinearKnot a b N j) + pwLinearSlope a b g N j * (x - pwLinearKnot a b N j) := by
  have hN_pos : 0 < N := by omega
  have hN_real : (0 : ℝ) < (N : ℝ) := Nat.cast_pos.mpr hN_pos
  set h : ℝ := (b - a) / (N : ℝ)
  have hh_pos : 0 < h := div_pos (sub_pos.mpr hab) hN_real
  have hh_ne : h ≠ 0 := ne_of_gt hh_pos
  let coeff : Fin N → ℝ := fun k =>
    if k.val = 0 then pwLinearSlope a b g N 0
    else pwLinearSlope a b g N k.val - pwLinearSlope a b g N (k.val - 1)
  have htele : ∀ j : ℕ, j < N → ∀ y : ℝ,
      (∑ k : Fin N with k.val ≤ j, coeff k * (y - pwLinearKnot a b N k.val)) + g a =
        g (pwLinearKnot a b N j) + pwLinearSlope a b g N j * (y - pwLinearKnot a b N j) := by
    intro j hj y
    induction j with
    | zero =>
      have hfilt : (Finset.univ.filter fun k : Fin N => k.val ≤ 0) = {⟨0, hN_pos⟩} := by
        ext k
        simp only [Finset.mem_filter, Finset.mem_univ, true_and, Finset.mem_singleton, Fin.ext_iff]
        omega
      rw [hfilt, Finset.sum_singleton]
      simp [coeff, pwLinearKnot, add_comm]
    | succ j ih =>
      have hj_lt : j < N := Nat.lt_of_succ_lt hj
      have hfilt : (Finset.univ.filter fun k : Fin N => k.val ≤ j + 1) =
          insert ⟨j + 1, hj⟩ (Finset.univ.filter fun k : Fin N => k.val ≤ j) := by
        ext k
        simp only [Finset.mem_filter, Finset.mem_univ, true_and, Finset.mem_insert, Fin.ext_iff]
        omega
      have hnotmem : (⟨j + 1, hj⟩ : Fin N) ∉
          (Finset.univ.filter fun k : Fin N => k.val ≤ j) := by
        simp
      rw [hfilt, Finset.sum_insert hnotmem]
      have hih := ih hj_lt
      have hcoeff : coeff ⟨j + 1, hj⟩ =
          pwLinearSlope a b g N (j + 1) - pwLinearSlope a b g N j := by
        simp [coeff]
      rw [hcoeff]
      have hstep_mul :
          pwLinearSlope a b g N j * (pwLinearKnot a b N (j + 1) - pwLinearKnot a b N j) =
            g (pwLinearKnot a b N (j + 1)) - g (pwLinearKnot a b N j) := by
        rw [pwLinearKnot_step]
        unfold pwLinearSlope
        exact div_mul_cancel₀ _ hh_ne
      linarith
  let q : ℕ := Nat.floor ((x - a) / h)
  let j : ℕ := min (N - 1) q
  have hj_lt : j < N := lt_of_le_of_lt (min_le_left _ _) (Nat.sub_lt hN_pos zero_lt_one)
  have hq_nonneg : 0 ≤ (x - a) / h := div_nonneg (sub_nonneg.mpr hx.1) (le_of_lt hh_pos)
  have hx_ge : pwLinearKnot a b N j ≤ x := by
    have h1 : (j : ℝ) ≤ (q : ℝ) := Nat.cast_le.mpr (min_le_right _ _)
    have h2 : (q : ℝ) ≤ (x - a) / h := Nat.floor_le hq_nonneg
    have h3 : (j : ℝ) * h ≤ x - a := (le_div_iff₀ hh_pos).mp (le_trans h1 h2)
    unfold pwLinearKnot
    linarith
  have hx_le : x ≤ pwLinearKnot a b N (j + 1) := by
    by_cases hmin : q ≤ N - 1
    · have hjq : j = q := min_eq_right hmin
      rw [hjq]
      have hlt : (x - a) / h < (q : ℝ) + 1 := Nat.lt_floor_add_one _
      have hmul : x - a < ((q : ℝ) + 1) * h := (div_lt_iff₀ hh_pos).mp hlt
      unfold pwLinearKnot
      push_cast
      linarith
    · push Not at hmin
      have hjN : j = N - 1 := min_eq_left (le_of_lt hmin)
      have hj1 : j + 1 = N := by omega
      rw [hj1, pwLinearKnot_last hN]
      exact hx.2
  refine ⟨j, hj_lt, hx_ge, hx_le, pwLinearKnot_mem hab hN (le_of_lt hj_lt),
    pwLinearKnot_mem hab hN hj_lt, ?_⟩
  rw [← htele j hj_lt x]
  simp only [pwLinearNet, Layer.relu, Layer.eval_seq, Layer.eval_dense, Layer.eval_act,
    Fin.sum_univ_one, one_mul, ← sub_eq_add_neg]
  congr 1
  rw [Finset.sum_filter]
  refine Finset.sum_congr rfl fun k _ => ?_
  by_cases hkj : k.val ≤ j
  · simp only [hkj, ↓reduceIte]
    have hk_le_x : pwLinearKnot a b N k.val ≤ x := by
      have h1 : (k.val : ℝ) ≤ (j : ℝ) := Nat.cast_le.mpr hkj
      have h2 : pwLinearKnot a b N k.val ≤ pwLinearKnot a b N j := by
        unfold pwLinearKnot
        nlinarith
      linarith
    rw [relu_of_nonneg (sub_nonneg.mpr hk_le_x)]
  · simp only [hkj, ↓reduceIte]
    have hge : j + 1 ≤ k.val := by omega
    have hx_le_k : x ≤ pwLinearKnot a b N k.val := by
      have h1 : ((j + 1 : ℕ) : ℝ) ≤ (k.val : ℝ) := Nat.cast_le.mpr hge
      have h2 : pwLinearKnot a b N (j + 1) ≤ pwLinearKnot a b N k.val := by
        unfold pwLinearKnot
        nlinarith
      linarith
    rw [relu_of_nonpos (sub_nonpos.mpr hx_le_k), mul_zero]

/-- **Sharp 1D Lipschitz ReLU Rate**: the explicit depth-`1`, width-`N` network
`pwLinearNet a b g N` approximates any `L`-Lipschitz function on `[a, b]` uniformly within
`L (b - a) / (2 N)` (half the constant and two fewer neurons than
`relu_oneDim_quantitative_rate`). -/
theorem relu_oneDim_lipschitz_sharp {a b : ℝ} (hab : a < b) (g : ℝ → ℝ)
    {L : ℝ} (hL : 0 ≤ L)
    (hg : ∀ x ∈ Set.Icc a b, ∀ y ∈ Set.Icc a b, |g x - g y| ≤ L * |x - y|)
    {N : ℕ} (hN : 1 ≤ N) :
    (pwLinearNet a b g N).IsReLUMLP ∧ (pwLinearNet a b g N).depth = 1 ∧
      (pwLinearNet a b g N).width = N ∧
      ∀ x ∈ Set.Icc a b,
        |g x - (pwLinearNet a b g N).eval (fun _ => x) 0| ≤
          L * (b - a) / (2 * (N : ℝ)) := by
  refine ⟨pwLinearNet_isReLUMLP a b g N, pwLinearNet_depth a b g N,
    pwLinearNet_width a b g N, fun x hx => ?_⟩
  have hN_real : (0 : ℝ) < (N : ℝ) := Nat.cast_pos.mpr (by omega)
  set h : ℝ := (b - a) / (N : ℝ)
  have hh_pos : 0 < h := div_pos (sub_pos.mpr hab) hN_real
  have hh_ne : h ≠ 0 := ne_of_gt hh_pos
  obtain ⟨j, _, hx_ge, hx_le, hj_mem, hj1_mem, heval⟩ :=
    pwLinearNet_eval_subinterval hab g hN hx
  rw [heval]
  set u : ℝ := pwLinearKnot a b N j
  set v : ℝ := pwLinearKnot a b N (j + 1)
  have huv : v - u = h := pwLinearKnot_step a b N j
  set lam : ℝ := (x - u) / h
  have hlam_nonneg : 0 ≤ lam := div_nonneg (sub_nonneg.mpr hx_ge) (le_of_lt hh_pos)
  have hlam_le_one : lam ≤ 1 := by
    rw [div_le_one hh_pos]
    linarith
  have h1m_nonneg : 0 ≤ 1 - lam := by linarith
  have hconv : g x - (g u + pwLinearSlope a b g N j * (x - u)) =
      (1 - lam) * (g x - g u) + lam * (g x - g v) := by
    dsimp [lam]
    unfold pwLinearSlope
    change g x - (g u + (g v - g u) / h * (x - u)) =
      (1 - (x - u) / h) * (g x - g u) + (x - u) / h * (g x - g v)
    field_simp [hh_ne]
    ring
  have hdx1 : |x - u| = lam * h := by
    rw [abs_of_nonneg (sub_nonneg.mpr hx_ge)]
    dsimp [lam]
    exact (div_mul_cancel₀ _ hh_ne).symm
  have hdx2 : |x - v| = (1 - lam) * h := by
    rw [abs_of_nonpos (sub_nonpos.mpr hx_le)]
    dsimp [lam]
    have hmul : (1 - (x - u) / h) * h = h - (x - u) := by
      rw [sub_mul, one_mul, div_mul_cancel₀ _ hh_ne]
    linarith
  have hbd1 : |g x - g u| ≤ L * (lam * h) := by
    rw [← hdx1]
    exact hg x hx u hj_mem
  have hbd2 : |g x - g v| ≤ L * ((1 - lam) * h) := by
    rw [← hdx2]
    exact hg x hx v hj1_mem
  have hquad : lam * (1 - lam) ≤ 1 / 4 := by
    nlinarith [sq_nonneg (lam - 1 / 2)]
  rw [hconv]
  calc
    |(1 - lam) * (g x - g u) + lam * (g x - g v)|
        ≤ |(1 - lam) * (g x - g u)| + |lam * (g x - g v)| := abs_add_le _ _
    _ = (1 - lam) * |g x - g u| + lam * |g x - g v| := by
          rw [abs_mul, abs_mul, abs_of_nonneg h1m_nonneg, abs_of_nonneg hlam_nonneg]
    _ ≤ (1 - lam) * (L * (lam * h)) + lam * (L * ((1 - lam) * h)) :=
          add_le_add (mul_le_mul_of_nonneg_left hbd1 h1m_nonneg)
            (mul_le_mul_of_nonneg_left hbd2 hlam_nonneg)
    _ = 2 * (lam * (1 - lam)) * (L * h) := by ring
    _ ≤ 2 * (1 / 4) * (L * h) := by
          have hLh : 0 ≤ L * h := mul_nonneg hL (le_of_lt hh_pos)
          nlinarith
    _ = L * (b - a) / (2 * (N : ℝ)) := by
          dsimp [h]
          ring

/-- **Sharp `1 / 8` linear interpolation error on a single interval** via Rolle's theorem:
if `g` has an `L₁`-Lipschitz derivative `g'` on `[u, v]`, then the linear interpolant of `g`
between `u` and `v` has error at most `L₁ (v - u)² / 8`. -/
theorem abs_sub_linear_interp_le_of_hasDerivAt_lipschitz {u v : ℝ} (huv : u < v)
    (g g' : ℝ → ℝ) (hg : ∀ t ∈ Set.Icc u v, HasDerivAt g (g' t) t)
    {L₁ : ℝ} (hL₁ : 0 ≤ L₁)
    (hg' : ∀ x ∈ Set.Icc u v, ∀ y ∈ Set.Icc u v, |g' x - g' y| ≤ L₁ * |x - y|)
    {x : ℝ} (hx : x ∈ Set.Icc u v) :
    |g x - (g u + ((g v - g u) / (v - u)) * (x - u))| ≤ L₁ * (v - u) ^ 2 / 8 := by
  have hvu_pos : 0 < v - u := sub_pos.mpr huv
  have hvu_ne : v - u ≠ 0 := ne_of_gt hvu_pos
  set s : ℝ := (g v - g u) / (v - u)
  by_cases hxu : x = u
  · rw [hxu]
    simp only [sub_self, mul_zero, add_zero, abs_zero]
    positivity
  · by_cases hxv : x = v
    · rw [hxv]
      have hs : s * (v - u) = g v - g u := div_mul_cancel₀ _ hvu_ne
      have hzero : g v - (g u + s * (v - u)) = 0 := by linarith
      rw [hzero, abs_zero]
      positivity
    · have hux : u < x := lt_of_le_of_ne hx.1 (Ne.symm hxu)
      have hxv' : x < v := lt_of_le_of_ne hx.2 hxv
      have hprod_pos : 0 < (x - u) * (v - x) :=
        mul_pos (sub_pos.mpr hux) (sub_pos.mpr hxv')
      set c : ℝ := (g x - (g u + s * (x - u))) / ((x - u) * (v - x))
      let ψ : ℝ → ℝ := fun t => g t - (g u + s * (t - u)) - c * ((t - u) * (v - t))
      let ψ' : ℝ → ℝ := fun t => g' t - s - c * (u + v - 2 * t)
      have hψ_deriv : ∀ t ∈ Set.Icc u v, HasDerivAt ψ (ψ' t) t := by
        intro t ht
        have hlin : HasDerivAt (fun t => g u + s * (t - u)) s t := by
          have h1 : HasDerivAt (fun t => t - u) 1 t := (hasDerivAt_id t).sub_const u
          have h2 : HasDerivAt (fun t => s * (t - u)) (s * 1) t := h1.const_mul s
          simpa using h2.const_add (g u)
        have hquad : HasDerivAt (fun t => (t - u) * (v - t)) (u + v - 2 * t) t := by
          have h1 : HasDerivAt (fun t => t - u) 1 t := (hasDerivAt_id t).sub_const u
          have h2 : HasDerivAt (fun t => v - t) (-1) t := (hasDerivAt_id t).const_sub v
          have h3 := h1.mul h2
          convert h3 using 1
          ring
        exact ((hg t ht).sub hlin).sub (hquad.const_mul c)
      have hψu : ψ u = 0 := by
        dsimp [ψ]
        ring
      have hψx : ψ x = 0 := by
        dsimp [ψ, c]
        rw [div_mul_cancel₀ _ (ne_of_gt hprod_pos)]
        ring
      have hψv : ψ v = 0 := by
        dsimp [ψ]
        have hs : s * (v - u) = g v - g u := div_mul_cancel₀ _ hvu_ne
        linarith
      have hcont1 : ContinuousOn ψ (Set.Icc u x) := fun t ht =>
        (hψ_deriv t ⟨ht.1, le_trans ht.2 (le_of_lt hxv')⟩).continuousAt.continuousWithinAt
      have hcont2 : ContinuousOn ψ (Set.Icc x v) := fun t ht =>
        (hψ_deriv t ⟨le_trans (le_of_lt hux) ht.1, ht.2⟩).continuousAt.continuousWithinAt
      obtain ⟨ξ₁, hξ₁_mem, hξ₁_zero⟩ := exists_hasDerivAt_eq_zero hux hcont1
        (hψu.trans hψx.symm)
        (fun t ht => hψ_deriv t ⟨le_of_lt ht.1, le_trans (le_of_lt ht.2) (le_of_lt hxv')⟩)
      obtain ⟨ξ₂, hξ₂_mem, hξ₂_zero⟩ := exists_hasDerivAt_eq_zero hxv' hcont2
        (hψx.trans hψv.symm)
        (fun t ht => hψ_deriv t ⟨le_trans (le_of_lt hux) (le_of_lt ht.1), le_of_lt ht.2⟩)
      have hξ_lt : ξ₁ < ξ₂ := lt_trans hξ₁_mem.2 hξ₂_mem.1
      have hξ_pos : 0 < ξ₂ - ξ₁ := sub_pos.mpr hξ_lt
      have hξ₁_icc : ξ₁ ∈ Set.Icc u v :=
        ⟨le_of_lt hξ₁_mem.1, le_of_lt (lt_trans hξ₁_mem.2 hxv')⟩
      have hξ₂_icc : ξ₂ ∈ Set.Icc u v :=
        ⟨le_of_lt (lt_trans hux hξ₂_mem.1), le_of_lt hξ₂_mem.2⟩
      have hdiff : 2 * c * (ξ₂ - ξ₁) = g' ξ₁ - g' ξ₂ := by
        dsimp [ψ'] at hξ₁_zero hξ₂_zero
        linarith
      have hc_mul : 2 * |c| * (ξ₂ - ξ₁) ≤ L₁ * (ξ₂ - ξ₁) := by
        have h1 : 2 * |c| * (ξ₂ - ξ₁) = |2 * c * (ξ₂ - ξ₁)| := by
          rw [abs_mul, abs_mul, abs_of_pos (by norm_num : (0 : ℝ) < 2), abs_of_pos hξ_pos]
        rw [h1, hdiff]
        have h2 := hg' ξ₁ hξ₁_icc ξ₂ hξ₂_icc
        have h3 : |ξ₁ - ξ₂| = ξ₂ - ξ₁ := by
          rw [abs_of_neg (sub_neg.mpr hξ_lt)]
          ring
        rwa [h3] at h2
      have hc_le : |c| ≤ L₁ / 2 := by
        have h2c : 2 * |c| ≤ L₁ := le_of_mul_le_mul_right hc_mul hξ_pos
        linarith
      have hprod_le : (x - u) * (v - x) ≤ (v - u) ^ 2 / 4 := by
        nlinarith [sq_nonneg ((x - u) - (v - x))]
      have herr_eq : g x - (g u + s * (x - u)) = c * ((x - u) * (v - x)) := by
        dsimp [c]
        exact (div_mul_cancel₀ _ (ne_of_gt hprod_pos)).symm
      rw [herr_eq, abs_mul, abs_of_pos hprod_pos]
      calc
        |c| * ((x - u) * (v - x))
            ≤ (L₁ / 2) * ((v - u) ^ 2 / 4) :=
              mul_le_mul hc_le hprod_le (le_of_lt hprod_pos) (by linarith)
        _ = L₁ * (v - u) ^ 2 / 8 := by ring

/-- **Sharp 1D `C^{1,1}` Quadratic ReLU Rate**: the same depth-`1`, width-`N` network
`pwLinearNet a b g N` approximates any function `g` with `L₁`-Lipschitz derivative `g'` on
`[a, b]` uniformly within `L₁ (b - a)² / (8 N²)`, achieving the exact optimal constant
`1 / 8`. -/
theorem relu_oneDim_c1_lip_quadratic {a b : ℝ} (hab : a < b) (g g' : ℝ → ℝ)
    (hg : ∀ x ∈ Set.Icc a b, HasDerivAt g (g' x) x)
    {L₁ : ℝ} (hL₁ : 0 ≤ L₁)
    (hg' : ∀ x ∈ Set.Icc a b, ∀ y ∈ Set.Icc a b, |g' x - g' y| ≤ L₁ * |x - y|)
    {N : ℕ} (hN : 1 ≤ N) :
    (pwLinearNet a b g N).IsReLUMLP ∧ (pwLinearNet a b g N).depth = 1 ∧
      (pwLinearNet a b g N).width = N ∧
      ∀ x ∈ Set.Icc a b,
        |g x - (pwLinearNet a b g N).eval (fun _ => x) 0| ≤
          L₁ * (b - a) ^ 2 / (8 * (N : ℝ) ^ 2) := by
  refine ⟨pwLinearNet_isReLUMLP a b g N, pwLinearNet_depth a b g N,
    pwLinearNet_width a b g N, fun x hx => ?_⟩
  have hN_real : (0 : ℝ) < (N : ℝ) := Nat.cast_pos.mpr (by omega)
  set h : ℝ := (b - a) / (N : ℝ)
  have hh_pos : 0 < h := div_pos (sub_pos.mpr hab) hN_real
  obtain ⟨j, _, hx_ge, hx_le, hj_mem, hj1_mem, heval⟩ :=
    pwLinearNet_eval_subinterval hab g hN hx
  rw [heval]
  set u : ℝ := pwLinearKnot a b N j
  set v : ℝ := pwLinearKnot a b N (j + 1)
  have hstep : v - u = h := pwLinearKnot_step a b N j
  have huv : u < v := by linarith
  have hsub : Set.Icc u v ⊆ Set.Icc a b := fun t ht =>
    ⟨le_trans hj_mem.1 ht.1, le_trans ht.2 hj1_mem.2⟩
  have hslope : pwLinearSlope a b g N j = (g v - g u) / (v - u) := by
    unfold pwLinearSlope
    rw [hstep]
  rw [hslope]
  calc
    |g x - (g u + ((g v - g u) / (v - u)) * (x - u))|
        ≤ L₁ * (v - u) ^ 2 / 8 :=
          abs_sub_linear_interp_le_of_hasDerivAt_lipschitz huv g g'
            (fun t ht => hg t (hsub ht)) hL₁
            (fun y hy z hz => hg' y (hsub hy) z (hsub hz)) ⟨hx_ge, hx_le⟩
    _ = L₁ * (b - a) ^ 2 / (8 * (N : ℝ) ^ 2) := by
          rw [hstep]
          dsimp [h]
          ring

end SharpOneDimReLU

/-! ## 4. Variance-Reduced and Centered Bounded-Range Barron `L²` Rates -/

section SharpBarron

/-- **Variance-Reduced Barron `L²` Rate**: retains the exact `- ‖f‖²_{L²}` variance reduction
from `maurey_empirical_bound`. -/
theorem barron_l2_rate_variance_reduced {d N K m : ℕ} (hm : 1 ≤ m) (σ : ℝ → ℝ)
    (c : Fin N → ℝ) (w : Fin N → Fin d → ℝ) (b : Fin N → ℝ)
    (pts : Fin K → Fin d → ℝ)
    (μ : Fin K → ℝ) (hμ_nonneg : ∀ k : Fin K, 0 ≤ μ k) (hμ_sum : ∑ k : Fin K, μ k = 1)
    {M : ℝ} (hM_nonneg : 0 ≤ M)
    (hM : ∀ (j : Fin N) (k : Fin K), |σ ((∑ i : Fin d, w j i * pts k i) + b j)| ≤ M) :
    let f : (Fin d → ℝ) → ℝ := fun x =>
      ∑ j : Fin N, c j * σ ((∑ i : Fin d, w j i * x i) + b j)
    ∃ (netW : Fin m → Fin d → ℝ) (netB netC : Fin m → ℝ),
      ∑ k : Fin K, μ k *
        (f (pts k) - (Layer.shallowScalar σ netW netB netC).eval (pts k) 0) ^ 2 ≤
      ((M * ∑ j : Fin N, |c j|) ^ 2 - ∑ k : Fin K, μ k * (f (pts k)) ^ 2) / (m : ℝ) := by
  intro f
  set C : ℝ := ∑ j : Fin N, |c j|
  have hC_nonneg : 0 ≤ C := Finset.sum_nonneg fun j _ => abs_nonneg (c j)
  by_cases hC0 : C = 0
  · have hc0 : ∀ j : Fin N, c j = 0 := by
      intro j
      have hle : |c j| ≤ C :=
        Finset.single_le_sum (fun i _ => abs_nonneg (c i)) (Finset.mem_univ j)
      exact abs_eq_zero.mp (le_antisymm (hC0 ▸ hle) (abs_nonneg (c j)))
    refine ⟨fun _ _ => 0, fun _ => 0, fun _ => 0, ?_⟩
    have hf0 : ∀ x, f x = 0 := fun x => Finset.sum_eq_zero fun j _ => by simp [hc0 j]
    have hnet0 : ∀ x : Fin d → ℝ,
        (Layer.shallowScalar σ (fun (_ : Fin m) (_ : Fin d) => (0 : ℝ)) (fun _ => 0)
          (fun _ => 0)).eval x 0 = 0 := fun x => by simp
    simp [hf0, hnet0, hC0]
  · have hC_pos : 0 < C := lt_of_le_of_ne hC_nonneg (Ne.symm hC0)
    let Φ : (Fin K → ℝ) → EuclideanSpace ℝ (Fin K) :=
      fun g => WithLp.toLp 2 (fun k : Fin K => Real.sqrt (μ k) * g k)
    have hΦ_norm_sq : ∀ g : Fin K → ℝ,
        ‖Φ g‖ ^ 2 = ∑ k : Fin K, μ k * (g k) ^ 2 := by
      intro g
      rw [EuclideanSpace.real_norm_sq_eq]
      refine Finset.sum_congr rfl fun k _ => ?_
      change (Real.sqrt (μ k) * g k) ^ 2 = μ k * (g k) ^ 2
      rw [mul_pow, Real.sq_sqrt (hμ_nonneg k)]
    let sgn : Fin N → ℝ := fun j => if 0 ≤ c j then 1 else -1
    have hsgn_mul : ∀ j : Fin N, sgn j * |c j| = c j := by
      intro j
      by_cases h : 0 ≤ c j
      · simp [sgn, h, abs_of_nonneg h]
      · simp [sgn, h, abs_of_neg (lt_of_not_ge h)]
    have hsgn_abs : ∀ j : Fin N, |sgn j| = 1 := by
      intro j
      by_cases h : 0 ≤ c j <;> simp [sgn, h]
    let p : Fin N → ℝ := fun j => |c j| / C
    have hp_nonneg : ∀ j : Fin N, 0 ≤ p j :=
      fun j => div_nonneg (abs_nonneg _) (le_of_lt hC_pos)
    have hp_sum : ∑ j : Fin N, p j = 1 := by
      dsimp [p]
      rw [← Finset.sum_div, div_self (ne_of_gt hC_pos)]
    let G : Fin N → EuclideanSpace ℝ (Fin K) := fun j =>
      Φ (fun k => (sgn j * C) * σ ((∑ i : Fin d, w j i * pts k i) + b j))
    have hG_bd : ∀ j : Fin N, ‖G j‖ ≤ M * C := by
      intro j
      have hsq : ‖G j‖ ^ 2 ≤ (M * C) ^ 2 := by
        rw [hΦ_norm_sq]
        calc
          ∑ k : Fin K, μ k * ((sgn j * C) * σ ((∑ i : Fin d, w j i * pts k i) + b j)) ^ 2
              ≤ ∑ k : Fin K, μ k * (M * C) ^ 2 := by
                refine Finset.sum_le_sum fun k _ =>
                  mul_le_mul_of_nonneg_left ?_ (hμ_nonneg k)
                have habs :
                    |(sgn j * C) * σ ((∑ i : Fin d, w j i * pts k i) + b j)| ≤ M * C := by
                  rw [abs_mul, abs_mul, hsgn_abs j, one_mul, abs_of_pos hC_pos, mul_comm C]
                  exact mul_le_mul_of_nonneg_right (hM j k) (le_of_lt hC_pos)
                have h1 := sq_le_sq₀ (abs_nonneg _) (mul_nonneg hM_nonneg hC_nonneg) |>.mpr habs
                rwa [sq_abs] at h1
          _ = (∑ k : Fin K, μ k) * (M * C) ^ 2 := (Finset.sum_mul _ _ _).symm
          _ = (M * C) ^ 2 := by rw [hμ_sum, one_mul]
      exact (sq_le_sq₀ (norm_nonneg (G j)) (mul_nonneg hM_nonneg hC_nonneg)).mp hsq
    have hf_eq : ∑ j : Fin N, p j • G j = Φ (fun k => f (pts k)) := by
      ext k
      simp only [Φ, G, p, f, WithLp.ofLp_sum, WithLp.ofLp_smul, Finset.sum_apply, Pi.smul_apply,
        smul_eq_mul]
      rw [Finset.mul_sum]
      refine Finset.sum_congr rfl fun j _ => ?_
      have hcoeff : (|c j| / C) * (sgn j * C) = c j := by
        calc
          (|c j| / C) * (sgn j * C) = sgn j * |c j| * (C / C) := by ring
          _ = c j := by rw [hsgn_mul j, div_self (ne_of_gt hC_pos), mul_one]
      calc
        (|c j| / C) * (Real.sqrt (μ k) * ((sgn j * C) *
            σ ((∑ i : Fin d, w j i * pts k i) + b j)))
            = Real.sqrt (μ k) * (((|c j| / C) * (sgn j * C)) *
                σ ((∑ i : Fin d, w j i * pts k i) + b j)) := by ring
        _ = Real.sqrt (μ k) * (c j * σ ((∑ i : Fin d, w j i * pts k i) + b j)) := by
              rw [hcoeff]
    rcases maurey_empirical_bound hm G (mul_nonneg hM_nonneg hC_nonneg) hG_bd p hp_nonneg hp_sum
      with ⟨idx, hvar, _⟩
    rw [hf_eq] at hvar
    let netW : Fin m → Fin d → ℝ := fun r => w (idx r)
    let netB : Fin m → ℝ := fun r => b (idx r)
    let netC : Fin m → ℝ := fun r => (sgn (idx r) * C) / (m : ℝ)
    have hnet_eq : (1 / (m : ℝ)) • ∑ r : Fin m, G (idx r) =
        Φ (fun k => (Layer.shallowScalar σ netW netB netC).eval (pts k) 0) := by
      ext k
      simp only [Φ, G, netW, netB, netC, Layer.shallowScalar_eval, WithLp.ofLp_smul,
        WithLp.ofLp_sum, Pi.smul_apply, Finset.sum_apply, smul_eq_mul]
      rw [Finset.mul_sum, Finset.mul_sum]
      refine Finset.sum_congr rfl fun r _ => by ring
    have hdiff_eq : Φ (fun k => f (pts k)) - (1 / (m : ℝ)) • ∑ r : Fin m, G (idx r) =
        Φ (fun k => f (pts k) - (Layer.shallowScalar σ netW netB netC).eval (pts k) 0) := by
      rw [hnet_eq]
      ext k
      simp only [Φ, WithLp.ofLp_sub, Pi.sub_apply]
      ring
    rw [hdiff_eq, hΦ_norm_sq, hΦ_norm_sq] at hvar
    exact ⟨netW, netB, netC, hvar⟩

/-- **Centered Bounded-Range Barron `L²` Rate**: if the activation values lie in `[α, β]`,
centering `σ` around `(α + β) / 2` and absorbing the shift into a single output bias yields
a native depth-`1`, width-`m` layer with half-width constant `(β - α) / 2`. -/
theorem barron_l2_rate_bounded_range {d N K m : ℕ} (hm : 1 ≤ m) (σ : ℝ → ℝ)
    (c : Fin N → ℝ) (w : Fin N → Fin d → ℝ) (b : Fin N → ℝ)
    (pts : Fin K → Fin d → ℝ)
    (μ : Fin K → ℝ) (hμ_nonneg : ∀ k : Fin K, 0 ≤ μ k) (hμ_sum : ∑ k : Fin K, μ k = 1)
    {α β : ℝ} (hαβ : α ≤ β)
    (hσ : ∀ (j : Fin N) (k : Fin K),
      α ≤ σ ((∑ i : Fin d, w j i * pts k i) + b j) ∧
      σ ((∑ i : Fin d, w j i * pts k i) + b j) ≤ β) :
    let f : (Fin d → ℝ) → ℝ := fun x =>
      ∑ j : Fin N, c j * σ ((∑ i : Fin d, w j i * x i) + b j)
    ∃ (netW : Fin m → Fin d → ℝ) (netB netC : Fin m → ℝ) (bOut : ℝ),
      let net : Layer d 1 :=
        Layer.dense netW netB ⨟ Layer.act σ ⨟
          Layer.dense (fun _ => netC) (fun _ => bOut)
      net.depth = 1 ∧ net.width = m ∧
      Real.sqrt (∑ k : Fin K, μ k * (f (pts k) - net.eval (pts k) 0) ^ 2) ≤
        ((β - α) / 2) * (∑ j : Fin N, |c j|) / Real.sqrt m := by
  intro f
  set γ : ℝ := (α + β) / 2
  set R : ℝ := (β - α) / 2
  have hR_nonneg : 0 ≤ R := by dsimp [R]; linarith
  let σc : ℝ → ℝ := fun t => σ t - γ
  have hM : ∀ (j : Fin N) (k : Fin K), |σc ((∑ i : Fin d, w j i * pts k i) + b j)| ≤ R := by
    intro j k
    rw [abs_le]
    have hjk := hσ j k
    dsimp [σc, γ, R]
    constructor <;> linarith
  obtain ⟨netW, netB, netC, hbd⟩ :=
    barron_l2_rate hm σc c w b pts μ hμ_nonneg hμ_sum hR_nonneg hM
  let bOut : ℝ := γ * ((∑ j : Fin N, c j) - ∑ r : Fin m, netC r)
  let net : Layer d 1 :=
    Layer.dense netW netB ⨟ Layer.act σ ⨟ Layer.dense (fun _ => netC) (fun _ => bOut)
  refine ⟨netW, netB, netC, bOut, rfl, by simp [Layer.width], ?_⟩
  have hdiff : ∀ x : Fin d → ℝ,
      f x - net.eval x 0 =
        (∑ j : Fin N, c j * σc ((∑ i : Fin d, w j i * x i) + b j)) -
          (Layer.shallowScalar σc netW netB netC).eval x 0 := by
    intro x
    simp only [f, net, bOut, σc, Layer.eval_seq, Layer.eval_dense, Layer.eval_act,
      Layer.shallowScalar_eval, mul_sub, Finset.sum_sub_distrib, ← Finset.sum_mul]
    ring
  have hsum_eq :
      (∑ k : Fin K, μ k * (f (pts k) - net.eval (pts k) 0) ^ 2) =
        ∑ k : Fin K, μ k *
          ((∑ j : Fin N, c j * σc ((∑ i : Fin d, w j i * pts k i) + b j)) -
            (Layer.shallowScalar σc netW netB netC).eval (pts k) 0) ^ 2 :=
    Finset.sum_congr rfl fun k _ => by rw [hdiff (pts k)]
  change Real.sqrt (∑ k : Fin K, μ k * (f (pts k) - net.eval (pts k) 0) ^ 2) ≤
    R * (∑ j : Fin N, |c j|) / Real.sqrt m
  rw [hsum_eq]
  exact hbd

/-- `NN.ramp` is nonnegative everywhere. -/
lemma ramp_nonneg (t : ℝ) : 0 ≤ ramp t := by
  unfold ramp
  rcases le_total t 1 with ht1 | ht1
  · rw [relu_of_nonpos (sub_nonpos.mpr ht1), sub_zero]
    exact relu_nonneg t
  · rw [relu_of_nonneg (by linarith : 0 ≤ t), relu_of_nonneg (sub_nonneg.mpr ht1)]
    linarith

/-- `NN.ramp` is bounded above by `1` everywhere. -/
lemma ramp_le_one (t : ℝ) : ramp t ≤ 1 := by
  unfold ramp
  rcases le_total t 0 with ht0 | ht0
  · rw [relu_of_nonpos ht0, relu_of_nonpos (by linarith : t - 1 ≤ 0)]
    norm_num
  · rcases le_total t 1 with ht1 | ht1
    · rw [relu_of_nonneg ht0, relu_of_nonpos (sub_nonpos.mpr ht1)]
      linarith
    · rw [relu_of_nonneg ht0, relu_of_nonneg (sub_nonneg.mpr ht1)]
      linarith

/-- **Sharp Barron `L²` Rate for `Real.sigmoid`**: achieves `(∑ |c_j|) / (2 √m)`, halving
the error (4× fewer neurons) compared to `barron_l2_rate`. -/
theorem barron_l2_rate_sigmoid_sharp {d N K m : ℕ} (hm : 1 ≤ m)
    (c : Fin N → ℝ) (w : Fin N → Fin d → ℝ) (b : Fin N → ℝ)
    (pts : Fin K → Fin d → ℝ)
    (μ : Fin K → ℝ) (hμ_nonneg : ∀ k : Fin K, 0 ≤ μ k) (hμ_sum : ∑ k : Fin K, μ k = 1) :
    let f : (Fin d → ℝ) → ℝ := fun x =>
      ∑ j : Fin N, c j * Real.sigmoid ((∑ i : Fin d, w j i * x i) + b j)
    ∃ (netW : Fin m → Fin d → ℝ) (netB netC : Fin m → ℝ) (bOut : ℝ),
      let net : Layer d 1 :=
        Layer.dense netW netB ⨟ Layer.sigmoid ⨟
          Layer.dense (fun _ => netC) (fun _ => bOut)
      net.depth = 1 ∧ net.width = m ∧
      Real.sqrt (∑ k : Fin K, μ k * (f (pts k) - net.eval (pts k) 0) ^ 2) ≤
        (∑ j : Fin N, |c j|) / (2 * Real.sqrt m) := by
  intro f
  obtain ⟨netW, netB, netC, bOut, hd, hw, hbd⟩ :=
    barron_l2_rate_bounded_range hm Real.sigmoid c w b pts μ hμ_nonneg hμ_sum
      (zero_le_one : (0 : ℝ) ≤ 1)
      (fun j k => ⟨le_of_lt (Real.sigmoid_pos _), le_of_lt (Real.sigmoid_lt_one _)⟩)
  refine ⟨netW, netB, netC, bOut, hd, hw, ?_⟩
  have hring : ((1 - 0 : ℝ) / 2) * (∑ j : Fin N, |c j|) / Real.sqrt m =
      (∑ j : Fin N, |c j|) / (2 * Real.sqrt m) := by
    ring
  rwa [hring] at hbd

/-- **Sharp Barron `L²` Rate for `NN.ramp`**: achieves `(∑ |c_j|) / (2 √m)`, halving the
error (4× fewer neurons) compared to `barron_l2_rate`. -/
theorem barron_l2_rate_ramp_sharp {d N K m : ℕ} (hm : 1 ≤ m)
    (c : Fin N → ℝ) (w : Fin N → Fin d → ℝ) (b : Fin N → ℝ)
    (pts : Fin K → Fin d → ℝ)
    (μ : Fin K → ℝ) (hμ_nonneg : ∀ k : Fin K, 0 ≤ μ k) (hμ_sum : ∑ k : Fin K, μ k = 1) :
    let f : (Fin d → ℝ) → ℝ := fun x =>
      ∑ j : Fin N, c j * ramp ((∑ i : Fin d, w j i * x i) + b j)
    ∃ (netW : Fin m → Fin d → ℝ) (netB netC : Fin m → ℝ) (bOut : ℝ),
      let net : Layer d 1 :=
        Layer.dense netW netB ⨟ Layer.act ramp ⨟
          Layer.dense (fun _ => netC) (fun _ => bOut)
      net.depth = 1 ∧ net.width = m ∧
      Real.sqrt (∑ k : Fin K, μ k * (f (pts k) - net.eval (pts k) 0) ^ 2) ≤
        (∑ j : Fin N, |c j|) / (2 * Real.sqrt m) := by
  intro f
  obtain ⟨netW, netB, netC, bOut, hd, hw, hbd⟩ :=
    barron_l2_rate_bounded_range hm ramp c w b pts μ hμ_nonneg hμ_sum
      (zero_le_one : (0 : ℝ) ≤ 1)
      (fun j k => ⟨ramp_nonneg _, ramp_le_one _⟩)
  refine ⟨netW, netB, netC, bOut, hd, hw, ?_⟩
  have hring : ((1 - 0 : ℝ) / 2) * (∑ j : Fin N, |c j|) / Real.sqrt m =
      (∑ j : Fin N, |c j|) / (2 * Real.sqrt m) := by
    ring
  rwa [hring] at hbd

end SharpBarron

end FNN
end RigorousNN
