/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
import RigorousNN.Autoregressive.OrderRobustCompression
import RigorousNN.FNN.OptimalRecovery

/-!
# Two-hidden-layer ReLU representations of graph-state amplitudes

One neuron computes each active edge conjunction. Their sum is the number of
occupied edges. Two translated hinges per edge interpolate the alternating sign
of this integer. All maps are affine layers or ordinary ReLUs.
-/

namespace RigorousNN.FNN

/-- Count the nonzero weights and biases of an affine layer in sparse storage. -/
noncomputable def AffineParams.nonzeroParameters {a b : ℕ} (L : AffineParams a b) : ℕ := by
  classical
  exact (∑ j, (Finset.univ.filter fun i => L.weights j i ≠ 0).card) +
    (Finset.univ.filter fun j => L.biases j ≠ 0).card

/-- Total number of nonzero trainable coefficients, including all affine biases. -/
noncomputable def IndexedMLP.nonzeroParameters {a b h : ℕ} : IndexedMLP a b h → ℕ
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

end RigorousNN.FNN

namespace RigorousNN.Autoregressive

open FNN
open NN (ramp ramp_eq_one_of_one_le ramp_eq_zero_of_le_zero)

/-- Edges in the strictly upper triangle used by the quadratic phase. -/
def phaseEdges {n : ℕ} (Q : Fin n → Fin n → ZMod 2) : Finset (Fin n × Fin n) :=
  Finset.univ.filter fun p => p.1 < p.2 ∧ (Q p.1 p.2).val = 1

private noncomputable def edgePair {n : ℕ} (Q : Fin n → Fin n → ZMod 2)
    (k : Fin (phaseEdges Q).card) : Fin n × Fin n :=
  ((phaseEdges Q).equivFin.symm k).val

private noncomputable def occupiedEdges {n : ℕ} (Q : Fin n → Fin n → ZMod 2)
    (v : Fin n → Fin 2) : ℕ :=
  ∑ k : Fin (phaseEdges Q).card, (v (edgePair Q k).1).val * (v (edgePair Q k).2).val

private theorem occupiedEdges_le {n : ℕ} (Q : Fin n → Fin n → ZMod 2)
    (v : Fin n → Fin 2) : occupiedEdges Q v ≤ (phaseEdges Q).card := by
  calc
    _ ≤ ∑ _ : Fin (phaseEdges Q).card, 1 := by
      apply Finset.sum_le_sum
      intro k _
      exact Nat.mul_le_mul (n₂ := 1) (m₂ := 1) (Nat.le_of_lt_succ (v (edgePair Q k).1).isLt)
        (Nat.le_of_lt_succ (v (edgePair Q k).2).isLt)
    _ = _ := by simp

private theorem phase_eq_pow_occupied {n : ℕ} (Q : Fin n → Fin n → ZMod 2)
    (v : Fin n → Fin 2) :
    (quadraticPhaseTransformer Q).eval v =
      Complex.invSqrtTwo ^ n * (-1 : ℂ) ^ occupiedEdges Q v := by
  rw [quadraticPhaseTransformer_eval]
  congr 1
  simp_rw [Finset.prod_pow_eq_pow_sum]
  congr 1
  unfold occupiedEdges edgePair
  rw [Equiv.sum_comp (phaseEdges Q).equivFin.symm
    (fun p : ↥(phaseEdges Q) => (v p.val.1).val * (v p.val.2).val),
    Finset.sum_coe_sort (phaseEdges Q) (fun p => (v p.1).val * (v p.2).val),
    phaseEdges, Finset.sum_filter, Fintype.sum_prod_type]
  apply Finset.sum_congr rfl
  intro i _
  rw [Finset.sum_filter]
  apply Finset.sum_congr rfl
  intro j _
  by_cases hij : i < j
  · have h := (Q i j).val_lt
    rcases show (Q i j).val = 0 ∨ (Q i j).val = 1 by omega with hQ | hQ <;> simp [hQ, hij]
  · simp [hij]

private noncomputable def edgeLayer {n : ℕ} (Q : Fin n → Fin n → ZMod 2) :
    AffineParams n (phaseEdges Q).card where
  weights k i := (if i = (edgePair Q k).1 then 1 else 0) +
    (if i = (edgePair Q k).2 then 1 else 0)
  biases _ := -1

private theorem edgeLayer_sum {n : ℕ} (Q : Fin n → Fin n → ZMod 2) (v : Fin n → Fin 2) :
    ∑ k, relu ((edgeLayer Q).eval (bitEmbed v) k) = (occupiedEdges Q v : ℝ) := by
  unfold occupiedEdges
  push_cast
  apply Finset.sum_congr rfl
  intro k _
  simp only [AffineParams.eval_eq, edgeLayer, add_mul, Finset.sum_add_distrib, ite_mul,
    one_mul, zero_mul, Finset.sum_ite_eq', Finset.mem_univ, ite_true, bitEmbed]
  generalize v (edgePair Q k).1 = a
  generalize v (edgePair Q k).2 = b
  fin_cases a <;> fin_cases b <;> norm_num [relu]

private noncomputable def jump (k : ℕ) : ℝ := -2 * (-1) ^ k

private theorem sum_jumps (j : ℕ) :
    1 + ∑ k ∈ Finset.range j, jump k = (-1 : ℝ) ^ j := by
  induction j with
  | zero => simp
  | succ j ih =>
    rw [Finset.sum_range_succ, ← add_assoc, ih, pow_succ]
    simp only [jump]
    ring

private theorem integer_ramp (j k : ℕ) :
    ramp ((j : ℝ) - k) = if k < j then 1 else 0 := by
  split_ifs with h
  · apply ramp_eq_one_of_one_le
    have : (k : ℝ) + 1 ≤ j := by exact_mod_cast h
    linarith
  · exact ramp_eq_zero_of_le_zero (sub_nonpos.mpr (by exact_mod_cast Nat.le_of_not_gt h))

private theorem parity_spline {e j : ℕ} (hj : j ≤ e) :
    1 + ∑ k : Fin e, jump k.val * ramp ((j : ℝ) - k.val) = (-1 : ℝ) ^ j := by
  rw [Fin.sum_univ_eq_sum_range (fun k => jump k * ramp ((j : ℝ) - k)) e]
  simp_rw [integer_ramp, mul_ite, mul_one, mul_zero]
  rw [← Finset.sum_filter]
  have hf : (Finset.range e).filter (fun k => k < j) = Finset.range j := by
    ext k
    simp only [Finset.mem_filter, Finset.mem_range]
    omega
  rw [hf, sum_jumps]

private noncomputable def thresholdLayer (e : ℕ) : AffineParams e (e + e) where
  weights _ _ := 1
  biases := Fin.append (fun k : Fin e => -(k.val : ℝ)) (fun k : Fin e => -(k.val : ℝ) - 1)

private noncomputable def parityLayer (e : ℕ) (c : ℝ) : AffineParams (e + e) 1 where
  weights _ := Fin.append (fun k : Fin e => c * jump k.val) (fun k : Fin e => -(c * jump k.val))
  biases _ := c

private theorem eval_parity_layers {e : ℕ} (c : ℝ) (x : Fin e → ℝ) :
    (parityLayer e c).eval (fun k => relu ((thresholdLayer e).eval x k)) 0 =
      c * (1 + ∑ k : Fin e, jump k.val * ramp ((∑ i, x i) - k.val)) := by
  simp only [AffineParams.eval_eq, parityLayer, thresholdLayer, Fin.sum_univ_add, Fin.append_left,
    Fin.append_right, one_mul, ramp, mul_add, mul_one, Finset.mul_sum, mul_sub,
    Finset.sum_sub_distrib,
    neg_mul, Finset.sum_neg_distrib, ← mul_assoc, ← sub_eq_add_neg]
  ring_nf

/-- Two ordinary ReLU hidden layers, of widths E and 2E for E active edges.
The final affine map includes the graph-state normalization. -/
noncomputable def graphReLUNet {n : ℕ} (Q : Fin n → Fin n → ZMod 2) : IndexedMLP n 1 2 :=
  .cons (edgeLayer Q) (.cons (thresholdLayer (phaseEdges Q).card)
    (.affine (parityLayer (phaseEdges Q).card ((Real.sqrt 2)⁻¹ ^ n))))

/-- Exact hidden unit count, including the zero-width case of an edgeless graph. -/
theorem graphReLUNet_hiddenUnits {n : ℕ} (Q : Fin n → Fin n → ZMod 2) :
    (graphReLUNet Q).hiddenUnits = 3 * (phaseEdges Q).card := by
  simp only [graphReLUNet, IndexedMLP.hiddenUnits]
  omega

/-- Every graph-state amplitude agrees on Boolean inputs with this scalar real network. -/
theorem graphReLUNet_eval {n : ℕ} (Q : Fin n → Fin n → ZMod 2) (v : Fin n → Fin 2) :
    ((graphReLUNet Q).eval relu (bitEmbed v) 0 : ℂ) = (quadraticPhaseTransformer Q).eval v := by
  simp only [graphReLUNet, IndexedMLP.eval_cons, IndexedMLP.eval_affine, eval_parity_layers,
    edgeLayer_sum Q v, parity_spline (occupiedEdges_le Q v), phase_eq_pow_occupied Q v]
  simp [Complex.invSqrt]

/-- The graph compiler uses at most three hidden units per possible edge. -/
theorem graphReLUNet_hiddenUnits_le {n : ℕ} (Q : Fin n → Fin n → ZMod 2) :
    (graphReLUNet Q).hiddenUnits ≤ 3 * n.choose 2 := by
  rw [graphReLUNet_hiddenUnits]
  apply Nat.mul_le_mul_left
  have h : phaseEdges Q ⊆ Finset.univ.filter (fun p : Fin n × Fin n => p.1 < p.2) := by
    intro p hp
    simp only [phaseEdges, Finset.mem_filter, Finset.mem_univ, true_and] at hp ⊢
    exact hp.1
  simpa [Fintype.card_product_filter_lt] using Finset.card_le_card h

private noncomputable def sumEdgeLayer (e : ℕ) : AffineParams e 1 where
  weights _ _ := 1
  biases _ := 0

private noncomputable def sharedThresholdLayer (e : ℕ) : AffineParams 1 (e + e) where
  weights _ _ := 1
  biases := (thresholdLayer e).biases

private theorem edgeLayer_parameter_bound {n : ℕ} (Q : Fin n → Fin n → ZMod 2) :
    (edgeLayer Q).nonzeroParameters ≤ 3 * (phaseEdges Q).card := by
  classical
  let e := (phaseEdges Q).card
  have hrow (k : Fin e) :
      (Finset.univ.filter fun i => (edgeLayer Q).weights k i ≠ 0).card ≤ 2 := by
    let t := edgePair Q k
    apply le_trans (Finset.card_le_card (t := {t.1, t.2}) ?_)
    · have h := Finset.card_insert_le t.1 ({t.2} : Finset (Fin n))
      simpa using h
    intro i hi
    by_contra hn
    simp only [Finset.mem_insert, Finset.mem_singleton] at hn
    have h' := (Finset.mem_filter.mp hi).2
    exact h' (by simp [edgeLayer, show i ≠ (edgePair Q k).1 from fun h => hn (.inl h),
      show i ≠ (edgePair Q k).2 from fun h => hn (.inr h)])
  have hs := Finset.sum_le_sum (s := (Finset.univ : Finset (Fin e))) fun k _ => hrow k
  have hb := Finset.card_filter_le Finset.univ (fun k => (edgeLayer Q).biases k ≠ 0)
  have hs' : (∑ k, (Finset.univ.filter fun i => (edgeLayer Q).weights k i ≠ 0).card) ≤
      (phaseEdges Q).card * 2 := by simpa [e] using hs
  have hb' : (Finset.univ.filter fun k => (edgeLayer Q).biases k ≠ 0).card ≤
      (phaseEdges Q).card := by simpa using hb
  unfold AffineParams.nonzeroParameters
  exact (Nat.add_le_add hs' hb').trans (by omega)

/-- Share the occupied-edge sum across all parity hinges. The hidden widths
are E, 1, and 2E. Sparse storage now uses a linear number of coefficients. -/
noncomputable def sparseGraphReLUNet {n : ℕ} (Q : Fin n → Fin n → ZMod 2) : IndexedMLP n 1 3 :=
  .cons (edgeLayer Q) (.cons (sumEdgeLayer (phaseEdges Q).card)
    (.cons (sharedThresholdLayer (phaseEdges Q).card)
      (.affine (parityLayer (phaseEdges Q).card ((Real.sqrt 2)⁻¹ ^ n)))))

theorem sparseGraphReLUNet_eval {n : ℕ} (Q : Fin n → Fin n → ZMod 2) (v : Fin n → Fin 2) :
    ((sparseGraphReLUNet Q).eval relu (bitEmbed v) 0 : ℂ) =
      (quadraticPhaseTransformer Q).eval v := by
  rw [← graphReLUNet_eval]
  apply congrArg Complex.ofReal
  unfold sparseGraphReLUNet graphReLUNet
  simp only [IndexedMLP.eval_cons, IndexedMLP.eval_affine]
  congr 1
  funext k
  let x := fun i => relu ((edgeLayer Q).eval (bitEmbed v) i)
  change relu ((sharedThresholdLayer _).eval (fun t => relu ((sumEdgeLayer _).eval x t)) k) =
    relu ((thresholdLayer _).eval x k)
  have hx : 0 ≤ ∑ i, x i := Finset.sum_nonneg fun i _ => le_max_right _ _
  simp only [AffineParams.eval_eq, sharedThresholdLayer, sumEdgeLayer, thresholdLayer, one_mul,
    add_zero,
    Finset.univ_unique, Finset.sum_singleton]
  rw [show relu (∑ i, x i) = ∑ i, x i from max_eq_left hx]

theorem sparseGraphReLUNet_hiddenUnits {n : ℕ} (Q : Fin n → Fin n → ZMod 2) :
    (sparseGraphReLUNet Q).hiddenUnits = 3 * (phaseEdges Q).card + 1 := by
  simp only [sparseGraphReLUNet, IndexedMLP.hiddenUnits]
  omega

/-- The graph-state compiler realizes the entire amplitude in a native sequential
ReLU layer with one shared edge-count neuron. -/
theorem sparseGraphReLUNet_layer {n : ℕ} (Q : Fin n → Fin n → ZMod 2) :
    ∃ P : NN.Layer n 1, P.IsReLUMLP ∧ P.depth = 3 ∧
      P.numNeurons = 3 * (phaseEdges Q).card + 1 ∧
      ∀ v, (P.eval (bitEmbed v) 0 : ℂ) = (quadraticPhaseTransformer Q).eval v := by
  let P := sparseGraphReLUNet Q
  refine ⟨P.toLayer NN.relu, P.toLayer_isReLUMLP, ?_, ?_, ?_⟩
  · simp only [IndexedMLP.toLayer_depth]
  · simpa only [IndexedMLP.toLayer_numNeurons] using sparseGraphReLUNet_hiddenUnits Q
  · simpa only [IndexedMLP.toLayer_eval] using sparseGraphReLUNet_eval Q

/-- Sparse coefficient count for the complete scalar-output network, including normalization. -/
theorem sparseGraphReLUNet_parameters {n : ℕ} (Q : Fin n → Fin n → ZMod 2) :
    (sparseGraphReLUNet Q).nonzeroParameters ≤ 10 * (phaseEdges Q).card + 1 := by
  let e := (phaseEdges Q).card
  have hsum : (sumEdgeLayer e).nonzeroParameters = e := by
    simp [AffineParams.nonzeroParameters, sumEdgeLayer]
  have h₁ := edgeLayer_parameter_bound Q
  have h₂ := (sharedThresholdLayer e).nonzeroParameters_le
  have h₃ := (parityLayer e ((Real.sqrt 2)⁻¹ ^ n)).nonzeroParameters_le
  change (edgeLayer Q).nonzeroParameters + ((sumEdgeLayer e).nonzeroParameters +
    ((sharedThresholdLayer e).nonzeroParameters +
      (parityLayer e ((Real.sqrt 2)⁻¹ ^ n)).nonzeroParameters)) ≤ 10 * e + 1
  change (edgeLayer Q).nonzeroParameters ≤ 3 * e at h₁
  omega

/-- A polynomial-size ordinary real ReLU network whose normalized amplitudes
have large squared error against every order of every bond-D open MPS. -/
theorem exists_relu_order_robust_error {m r : ℕ} (hr : r ≤ m) (h : 2 * m + 2 < (m - r) ^ 2) :
    ∃ net : IndexedMLP (2 * m) 1 2,
      net.hiddenUnits ≤ 3 * (2 * m).choose 2 ∧
      (∑ v : Fin (2 * m) → Fin 2, ‖net.eval relu (bitEmbed v) 0‖ ^ 2 = 1) ∧
      ∀ (π : Equiv.Perm (Fin (2 * m))) (D : ℕ) (A : OpenMPS (2 * m) D),
        1 - (D : ℝ) / 2 ^ (r + 1) ≤ ∑ v,
          ‖inSiteOrder π (fun u => (net.eval relu (bitEmbed u) 0 : ℂ)) v - A.eval v‖ ^ 2 := by
  obtain ⟨Q, hQ⟩ := exists_graph_order_robust_error hr h
  refine ⟨graphReLUNet Q, graphReLUNet_hiddenUnits_le Q, ?_, ?_⟩
  · simpa only [← graphReLUNet_eval Q, Complex.norm_real] using
      (quadraticPhaseTransformer Q).norm_sq_eq_one
  · simpa only [graphReLUNet_eval Q] using hQ

/-- On 128 sites, every ordering of every MPS of bond at most 2^52 incurs
squared error at least one half for one network of at most 24,384 hidden units. -/
theorem exists_relu_128_half_error :
    ∃ net : IndexedMLP 128 1 2,
      net.hiddenUnits ≤ 24384 ∧
      (∑ v : Fin 128 → Fin 2, ‖net.eval relu (bitEmbed v) 0‖ ^ 2 = 1) ∧
      ∀ (π : Equiv.Perm (Fin 128)) (D : ℕ) (A : OpenMPS 128 D), D ≤ 2 ^ 52 →
        1 / 2 ≤ ∑ v,
          ‖inSiteOrder π (fun u => (net.eval relu (bitEmbed u) 0 : ℂ)) v - A.eval v‖ ^ 2 := by
  obtain ⟨net, hs, hn, h⟩ :=
    exists_relu_order_robust_error (m := 64) (r := 52) (by decide) (by decide)
  refine ⟨net, ?_, hn, fun π D A hD => ?_⟩
  · exact hs.trans (by norm_num [Nat.choose_two_right])
  · refine le_trans ?_ (h π D A)
    have hd : (D : ℝ) ≤ 2 ^ 52 := by exact_mod_cast hD
    calc
      1 / 2 = 1 - (2 : ℝ) ^ 52 / 2 ^ (52 + 1) := by norm_num
      _ ≤ _ := sub_le_sub_left (div_le_div_of_nonneg_right hd (by positivity)) 1

end RigorousNN.Autoregressive
