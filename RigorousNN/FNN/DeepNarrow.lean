/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
import RigorousNN.FNN.DepthSeparation

/-!
# Deep Narrow ReLU Networks are Universal

Width can be traded for depth: every single-hidden-layer ReLU network on `ℝ` of any width
is reproduced on a half-line `[a, ∞)` by a deep ReLU network of width `4`.

1. **Sequential evaluation** (`shallowSum`, `posSum`, `negSum`, `narrowNet`,
   `narrowNet_eval`): a deep network whose layers each hold the shifted input `x - a`, one
   neuron of the shallow network, and the running sums of the positively and negatively
   weighted neurons processed so far.
2. **Width-for-depth conversion** (`relu_deep_narrow_of_shallow`): a single-hidden-layer
   ReLU network of width `m` on `ℝ` agrees on `[a, ∞)` with a ReLU network with `m + 1`
   hidden layers of width at most `4`.
3. **Deep narrow universal approximation** (`relu_deep_narrow_uat`): every continuous
   function on `[a, b]` is uniformly approximated by ReLU networks of width at most `4`.
   By `relu_width_one_not_universal`, width `1` does not suffice at any depth.
-/

open scoped BigOperators

namespace RigorousNN
namespace FNN

open RigorousNN.NN
open scoped RigorousNN.NN.Layer

/-! ## Sequential evaluation of a shallow network -/

/-- `relu` is nonnegative. -/
lemma relu_nonneg (t : ℝ) : 0 ≤ relu t :=
  le_max_right t 0

/-- The first `j` terms of a single-hidden-layer network on `ℝ` with weights `w`, biases
`β`, and output weights `c`. -/
noncomputable def shallowSum (w β c : ℕ → ℝ) (j : ℕ) (x : ℝ) : ℝ :=
  ∑ i ∈ Finset.range j, c i * relu (w i * x + β i)

/-- The positively weighted part of `shallowSum`. -/
noncomputable def posSum (w β c : ℕ → ℝ) (j : ℕ) (x : ℝ) : ℝ :=
  ∑ i ∈ Finset.range j, max (c i) 0 * relu (w i * x + β i)

/-- The negatively weighted part of `shallowSum`, with the sign removed. -/
noncomputable def negSum (w β c : ℕ → ℝ) (j : ℕ) (x : ℝ) : ℝ :=
  ∑ i ∈ Finset.range j, max (-c i) 0 * relu (w i * x + β i)

lemma shallowSum_succ (w β c : ℕ → ℝ) (j : ℕ) (x : ℝ) :
    shallowSum w β c (j + 1) x = shallowSum w β c j x + c j * relu (w j * x + β j) :=
  Finset.sum_range_succ _ _

lemma posSum_succ (w β c : ℕ → ℝ) (j : ℕ) (x : ℝ) :
    posSum w β c (j + 1) x = posSum w β c j x + max (c j) 0 * relu (w j * x + β j) :=
  Finset.sum_range_succ _ _

lemma negSum_succ (w β c : ℕ → ℝ) (j : ℕ) (x : ℝ) :
    negSum w β c (j + 1) x = negSum w β c j x + max (-c j) 0 * relu (w j * x + β j) :=
  Finset.sum_range_succ _ _

lemma posSum_nonneg (w β c : ℕ → ℝ) (j : ℕ) (x : ℝ) : 0 ≤ posSum w β c j x :=
  Finset.sum_nonneg fun _ _ => mul_nonneg (le_max_right _ _) (relu_nonneg _)

lemma negSum_nonneg (w β c : ℕ → ℝ) (j : ℕ) (x : ℝ) : 0 ≤ negSum w β c j x :=
  Finset.sum_nonneg fun _ _ => mul_nonneg (le_max_right _ _) (relu_nonneg _)

lemma shallowSum_eq_pos_sub_neg (w β c : ℕ → ℝ) (j : ℕ) (x : ℝ) :
    shallowSum w β c j x = posSum w β c j x - negSum w β c j x := by
  unfold shallowSum posSum negSum
  rw [← Finset.sum_sub_distrib]
  refine Finset.sum_congr rfl fun i _ => ?_
  have h := max_zero_sub_max_neg_zero_eq_self (c i)
  rw [← sub_mul, h]

/-! ## The deep narrow network -/

/-- Input layer: `x ↦ (x - a, w₀ x + β₀, 0, 0)`. -/
noncomputable def narrowInLayer (a w0 β0 : ℝ) : Layer 1 4 :=
  .dense (fun r _ => ![1, w0, 0, 0] r) ![-a, β0, 0, 0]

/-- Hidden layer: from `(X, K, P, N)` it computes
`(X, w' (X + a) + β', P + c⁺ K, N + c⁻ K)`. -/
noncomputable def narrowHiddenLayer (a w' β' cp cn : ℝ) : Layer 4 4 :=
  .dense ![![1, 0, 0, 0], ![w', 0, 0, 0], ![0, cp, 1, 0], ![0, cn, 0, 1]]
    ![0, w' * a + β', 0, 0]

/-- Output layer: `(X, K, P, N) ↦ c K + P - N`. -/
noncomputable def narrowOutLayer (c : ℝ) : Layer 4 1 :=
  .dense (fun _ => ![0, c, 1, -1]) (fun _ => 0)

lemma narrowInLayer_eval_zero (a w0 β0 x : ℝ) :
    (narrowInLayer a w0 β0).eval (fun _ => x) 0 = x - a := by
  simp [narrowInLayer]
  ring

lemma narrowInLayer_eval_one (a w0 β0 x : ℝ) :
    (narrowInLayer a w0 β0).eval (fun _ => x) 1 = w0 * x + β0 := by
  simp [narrowInLayer]

lemma narrowInLayer_eval_two (a w0 β0 x : ℝ) :
    (narrowInLayer a w0 β0).eval (fun _ => x) 2 = 0 := by
  simp [narrowInLayer]

lemma narrowInLayer_eval_three (a w0 β0 x : ℝ) :
    (narrowInLayer a w0 β0).eval (fun _ => x) 3 = 0 := by
  simp [narrowInLayer]

lemma narrowHiddenLayer_eval_zero (a w' β' cp cn : ℝ) (h : Fin 4 → ℝ) :
    (narrowHiddenLayer a w' β' cp cn).eval h 0 = h 0 := by
  simp [narrowHiddenLayer, Fin.sum_univ_four]

lemma narrowHiddenLayer_eval_one (a w' β' cp cn : ℝ) (h : Fin 4 → ℝ) :
    (narrowHiddenLayer a w' β' cp cn).eval h 1 = w' * (h 0 + a) + β' := by
  simp [narrowHiddenLayer, Fin.sum_univ_four]
  ring

lemma narrowHiddenLayer_eval_two (a w' β' cp cn : ℝ) (h : Fin 4 → ℝ) :
    (narrowHiddenLayer a w' β' cp cn).eval h 2 = h 2 + cp * h 1 := by
  simp [narrowHiddenLayer, Fin.sum_univ_four]
  ring

lemma narrowHiddenLayer_eval_three (a w' β' cp cn : ℝ) (h : Fin 4 → ℝ) :
    (narrowHiddenLayer a w' β' cp cn).eval h 3 = h 3 + cn * h 1 := by
  simp [narrowHiddenLayer, Fin.sum_univ_four]
  ring

lemma narrowOutLayer_eval (c : ℝ) (h : Fin 4 → ℝ) :
    (narrowOutLayer c).eval h 0 = c * h 1 + h 2 - h 3 := by
  simp [narrowOutLayer, Fin.sum_univ_four]
  ring

/-- The part of the narrow network after the hidden layer holding neuron `j`. -/
noncomputable def narrowTail (a : ℝ) (w β c : ℕ → ℝ) : ℕ → ℕ → Layer 4 1
  | j, 0 => narrowOutLayer (c j)
  | j, k + 1 =>
      narrowHiddenLayer a (w (j + 1)) (β (j + 1)) (max (c j) 0) (max (-c j) 0) ⨟ Layer.relu ⨟
        narrowTail a w β c (j + 1) k

/-- Invariant of the narrow network: if the hidden state holds `x - a`, neuron `j`, and
the two running sums of order `j`, the tail outputs the shallow sum of order `j + k + 1`. -/
lemma narrowTail_eval (a : ℝ) (w β c : ℕ → ℝ) (k : ℕ) :
    ∀ (j : ℕ) (h : Fin 4 → ℝ) (x : ℝ), a ≤ x → h 0 = x - a →
      h 1 = relu (w j * x + β j) → h 2 = posSum w β c j x → h 3 = negSum w β c j x →
        (narrowTail a w β c j k).eval h 0 = shallowSum w β c (j + k + 1) x := by
  induction k with
  | zero =>
    intro j h x _ _ h1 h2 h3
    change (narrowOutLayer (c j)).eval h 0 = shallowSum w β c (j + 1) x
    rw [narrowOutLayer_eval, h1, h2, h3, shallowSum_succ, shallowSum_eq_pos_sub_neg]
    ring
  | succ k ih =>
    intro j h x hax h0 h1 h2 h3
    have hX : 0 ≤ x - a := by linarith
    have e0 := narrowHiddenLayer_eval_zero a (w (j + 1)) (β (j + 1)) (max (c j) 0)
      (max (-c j) 0) h
    have e1 := narrowHiddenLayer_eval_one a (w (j + 1)) (β (j + 1)) (max (c j) 0)
      (max (-c j) 0) h
    have e2 := narrowHiddenLayer_eval_two a (w (j + 1)) (β (j + 1)) (max (c j) 0)
      (max (-c j) 0) h
    have e3 := narrowHiddenLayer_eval_three a (w (j + 1)) (β (j + 1)) (max (c j) 0)
      (max (-c j) 0) h
    have hA0 : relu ((narrowHiddenLayer a (w (j + 1)) (β (j + 1)) (max (c j) 0)
        (max (-c j) 0)).eval h 0) = x - a := by
      rw [e0, h0, relu_of_nonneg hX]
    have hA1 : relu ((narrowHiddenLayer a (w (j + 1)) (β (j + 1)) (max (c j) 0)
        (max (-c j) 0)).eval h 1) = relu (w (j + 1) * x + β (j + 1)) := by
      have harg : w (j + 1) * (h 0 + a) + β (j + 1) = w (j + 1) * x + β (j + 1) := by
        rw [h0]
        ring
      rw [e1, harg]
    have hA2 : relu ((narrowHiddenLayer a (w (j + 1)) (β (j + 1)) (max (c j) 0)
        (max (-c j) 0)).eval h 2) = posSum w β c (j + 1) x := by
      rw [e2, h2, h1, ← posSum_succ, relu_of_nonneg (posSum_nonneg w β c (j + 1) x)]
    have hA3 : relu ((narrowHiddenLayer a (w (j + 1)) (β (j + 1)) (max (c j) 0)
        (max (-c j) 0)).eval h 3) = negSum w β c (j + 1) x := by
      rw [e3, h3, h1, ← negSum_succ, relu_of_nonneg (negSum_nonneg w β c (j + 1) x)]
    have key := ih (j + 1)
      (fun r => relu ((narrowHiddenLayer a (w (j + 1)) (β (j + 1)) (max (c j) 0)
        (max (-c j) 0)).eval h r)) x hax hA0 hA1 hA2 hA3
    have hidx : j + 1 + k + 1 = j + (k + 1) + 1 := by omega
    rw [hidx] at key
    exact key

lemma narrowTail_width (a : ℝ) (w β c : ℕ → ℝ) (k : ℕ) :
    ∀ j : ℕ, (narrowTail a w β c j k).width ≤ 4 := by
  induction k with
  | zero => exact fun _ => Nat.zero_le 4
  | succ k ih =>
    intro j
    have h := ih (j + 1)
    change max (max 0 4) (narrowTail a w β c (j + 1) k).width ≤ 4
    omega

lemma narrowTail_depth (a : ℝ) (w β c : ℕ → ℝ) (k : ℕ) :
    ∀ j : ℕ, (narrowTail a w β c j k).depth = k := by
  induction k with
  | zero => exact fun _ => rfl
  | succ k ih =>
    intro j
    change (0 + 1) + (narrowTail a w β c (j + 1) k).depth = k + 1
    rw [ih (j + 1)]
    omega

lemma narrowTail_isReLUMLP (a : ℝ) (w β c : ℕ → ℝ) (k : ℕ) :
    ∀ j : ℕ, (narrowTail a w β c j k).IsReLUMLP := by
  induction k with
  | zero => exact fun _ => trivial
  | succ k ih => exact fun j => ⟨⟨trivial, rfl⟩, ih (j + 1)⟩

/-- The narrow network: `k + 1` hidden ReLU layers of width `4`. -/
noncomputable def narrowNet (a : ℝ) (w β c : ℕ → ℝ) (k : ℕ) : Layer 1 1 :=
  narrowInLayer a (w 0) (β 0) ⨟ Layer.relu ⨟ narrowTail a w β c 0 k

theorem narrowNet_width (a : ℝ) (w β c : ℕ → ℝ) (k : ℕ) :
    (narrowNet a w β c k).width ≤ 4 := by
  have h := narrowTail_width a w β c k 0
  change max (max 0 4) (narrowTail a w β c 0 k).width ≤ 4
  omega

theorem narrowNet_depth (a : ℝ) (w β c : ℕ → ℝ) (k : ℕ) :
    (narrowNet a w β c k).depth = k + 1 := by
  change (0 + 1) + (narrowTail a w β c 0 k).depth = k + 1
  rw [narrowTail_depth]
  omega

theorem narrowNet_isReLUMLP (a : ℝ) (w β c : ℕ → ℝ) (k : ℕ) :
    (narrowNet a w β c k).IsReLUMLP :=
  ⟨⟨trivial, rfl⟩, narrowTail_isReLUMLP a w β c k 0⟩

/-- On `[a, ∞)` the narrow network computes the first `k + 1` terms of the shallow
network. -/
theorem narrowNet_eval (a : ℝ) (w β c : ℕ → ℝ) (k : ℕ) {x : ℝ} (hax : a ≤ x) :
    (narrowNet a w β c k).eval (fun _ => x) 0 = shallowSum w β c (k + 1) x := by
  have hX : 0 ≤ x - a := by linarith
  have hA0 : relu ((narrowInLayer a (w 0) (β 0)).eval (fun _ => x) 0) = x - a := by
    rw [narrowInLayer_eval_zero, relu_of_nonneg hX]
  have hA1 : relu ((narrowInLayer a (w 0) (β 0)).eval (fun _ => x) 1) =
      relu (w 0 * x + β 0) := by
    rw [narrowInLayer_eval_one]
  have hA2 : relu ((narrowInLayer a (w 0) (β 0)).eval (fun _ => x) 2) =
      posSum w β c 0 x := by
    rw [narrowInLayer_eval_two, relu_of_nonneg le_rfl]
    simp [posSum]
  have hA3 : relu ((narrowInLayer a (w 0) (β 0)).eval (fun _ => x) 3) =
      negSum w β c 0 x := by
    rw [narrowInLayer_eval_three, relu_of_nonneg le_rfl]
    simp [negSum]
  have key := narrowTail_eval a w β c k 0
    (fun r => relu ((narrowInLayer a (w 0) (β 0)).eval (fun _ => x) r)) x hax hA0 hA1 hA2 hA3
  have hidx : 0 + k + 1 = k + 1 := by omega
  rw [hidx] at key
  exact key

/-! ## Width-for-depth conversion and universality -/

/-- Input weights of a single-hidden-layer network on `ℝ`, extended by zero to `ℕ`. -/
noncomputable def extWeights {m : ℕ} (W : Fin m → Fin 1 → ℝ) : ℕ → ℝ :=
  fun i => if h : i < m then W ⟨i, h⟩ 0 else 0

/-- Biases (or output weights) of a single-hidden-layer network, extended by zero to `ℕ`. -/
noncomputable def extBiases {m : ℕ} (B : Fin m → ℝ) : ℕ → ℝ :=
  fun i => if h : i < m then B ⟨i, h⟩ else 0

/-- **Width for depth.** A single-hidden-layer ReLU network on `ℝ` of width `m` agrees on
the half-line `[a, ∞)` with a ReLU multilayer perceptron with `m + 1` hidden layers of
width at most `4`. -/
theorem relu_deep_narrow_of_shallow {m : ℕ} (W : Fin m → Fin 1 → ℝ) (B C : Fin m → ℝ)
    (a : ℝ) :
    ∃ deep : Layer 1 1, deep.IsReLUMLP ∧ deep.depth = m + 1 ∧ deep.width ≤ 4 ∧
      ∀ x : ℝ, a ≤ x →
        deep.eval (fun _ => x) 0 = (Layer.shallowScalar relu W B C).eval (fun _ => x) 0 := by
  refine ⟨narrowNet a (extWeights W) (extBiases B) (extBiases C) m,
    narrowNet_isReLUMLP _ _ _ _ _, narrowNet_depth _ _ _ _ _, narrowNet_width _ _ _ _ _,
    fun x hax => ?_⟩
  have hc : extBiases C m = 0 := by simp [extBiases]
  rw [narrowNet_eval _ _ _ _ _ hax, shallowSum_succ, hc, zero_mul, add_zero,
    Layer.shallowScalar_eval]
  unfold shallowSum
  rw [Finset.sum_range]
  refine Finset.sum_congr rfl fun i _ => ?_
  simp [extWeights, extBiases]

/-- **Deep narrow universal approximation.** Every continuous function on a compact
interval `[a, b]` is uniformly approximated by ReLU multilayer perceptrons of width at
most `4` (and unbounded depth). -/
theorem relu_deep_narrow_uat (a b : ℝ) (g : ℝ → ℝ) (hg : ContinuousOn g (Set.Icc a b))
    {ε : ℝ} (hε : 0 < ε) :
    ∃ deep : Layer 1 1, deep.IsReLUMLP ∧ deep.width ≤ 4 ∧
      ∀ t ∈ Set.Icc a b, |g t - deep.eval (fun _ => t) 0| < ε := by
  obtain ⟨u, hu, hbound⟩ := sigmoidal_oneDim_uat continuous_ramp isSigmoidal_ramp a b g hg hε
  obtain ⟨m, W, B, C, hnet⟩ := mem_fnnSpace_relu_of_ramp hu
  obtain ⟨deep, hrelu, _, hw, hdeep⟩ := relu_deep_narrow_of_shallow W B C a
  refine ⟨deep, hrelu, hw, fun t ht => ?_⟩
  rw [hdeep t ht.1, hnet]
  exact hbound t ht

end FNN
end RigorousNN
