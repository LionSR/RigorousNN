/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
import RigorousNN.Autoregressive.CausalHeadTables
import RigorousNN.FNN.Defs

/-!
# Exact finite-length universality of scalar attention

Uniform softmax averages positional binary digits. Unnormalized linear attention
sums the same digits. A finite table of unit vectors is interpolated in polar
coordinates, so the readout stays normalized even between the attained codes.
The table can have exponentially many entries.
-/

namespace RigorousNN.Autoregressive

open NN FNN

/-- One scalar softmax head with zero logits and positional binary place values. -/
noncomputable def uniformPrefixHead (n : ℕ) : SoftmaxHeadTable n 1 where
  query := 0
  keyBOS := 0
  keyTok := 0
  valBOS := 0
  valTok j b := (b.val : ℝ) * 2 ^ j.val

/-- One scalar linear head with the same positional values. -/
noncomputable def linearPrefixHead (n : ℕ) : LinearHeadTable n 1 where
  query := fun _ _ => 1
  keyTok := fun _ _ _ => 1
  valTok j b := (b.val : ℝ) * 2 ^ j.val

theorem uniformPrefixHead_eval {n : ℕ} (i : Fin n) (p : Fin i → Fin 2) :
    (uniformPrefixHead n).eval i p =
      ((finFunctionFinEquiv p).val : ℝ) / (i.val + 1) := by
  simp [uniformPrefixHead, SoftmaxHeadTable.eval_eq, SoftmaxHeadTable.attnScoreBOS,
    SoftmaxHeadTable.attnScoreTok, add_comm]

theorem linearPrefixHead_eval {n : ℕ} (i : Fin n) (p : Fin i → Fin 2) :
    (linearPrefixHead n).eval i p = ((finFunctionFinEquiv p).val : ℝ) := by
  simp [linearPrefixHead, LinearHeadTable.eval_eq]

/-- Three translated ReLU hinges giving a tent centered at the integer `k`. -/
noncomputable def cardinalTent (k : ℕ) (t : ℝ) : ℝ :=
  relu (t - k + 1) - 2 * relu (t - k) + relu (t - k - 1)

theorem cardinalTent_nat (k j : ℕ) :
    cardinalTent k j = if j = k then 1 else 0 := by
  rcases lt_trichotomy j k with hj | rfl | hj
  · have h : (j : ℝ) + 1 ≤ k := by exact_mod_cast hj
    simp [cardinalTent, relu, hj.ne, max_eq_right (show (j : ℝ) - k + 1 ≤ 0 by linarith),
      max_eq_right (show (j : ℝ) - k ≤ 0 by linarith),
      max_eq_right (show (j : ℝ) - k - 1 ≤ 0 by linarith)]
  · norm_num [cardinalTent, relu]
  · have h : (k : ℝ) + 1 ≤ j := by exact_mod_cast hj
    simp only [cardinalTent, relu, ite_eq_right hj.ne',
      max_eq_left (show 0 ≤ (j : ℝ) - k + 1 by linarith),
      max_eq_left (show 0 ≤ (j : ℝ) - k by linarith),
      max_eq_left (show 0 ≤ (j : ℝ) - k - 1 by linarith)]
    ring

/-- A scalar lookup table interpolated by finitely many ReLU hinges. -/
noncomputable def tentTable {m : ℕ} (f : Fin m → ℝ) (t : ℝ) : ℝ :=
  ∑ k, f k * cardinalTent k.val t

theorem tentTable_at {m : ℕ} (f : Fin m → ℝ) (j : Fin m) : tentTable f j.val = f j := by
  simp [tentTable, cardinalTent_nat, Fin.val_eq_val, mul_ite]

/-- The full table is a single hidden layer of width 3m. Its input weights
and biases are independent of the labels being interpolated. -/
noncomputable def tableNetwork {m : ℕ} (f : Fin m → ℝ) (σ : ℝ → ℝ) : Layer 1 1 :=
  Layer.shallowScalar σ (fun _ : Fin (m + (m + m)) => fun _ => 1)
    (Fin.append (fun j : Fin m => -(j.val : ℝ) + 1)
      (Fin.append (fun j : Fin m => -(j.val : ℝ)) (fun j : Fin m => -(j.val : ℝ) - 1)))
    (Fin.append f (Fin.append (fun j => -2 * f j) f))

theorem tableNetwork_eval {m : ℕ} (f : Fin m → ℝ) (t : ℝ) :
    (tableNetwork f NN.relu).eval (fun _ => t) 0 = tentTable f t := by
  simp only [tableNetwork, Layer.shallowScalar_eval, Fin.sum_univ_add, Fin.sum_univ_one,
    Fin.append_left, Fin.append_right, one_mul, tentTable, cardinalTent]
  rw [← Finset.sum_add_distrib, ← Finset.sum_add_distrib]
  refine Finset.sum_congr rfl fun j _ => ?_
  simp only [sub_eq_add_neg, add_assoc]
  ring

@[fun_prop] theorem continuous_tentTable {m : ℕ} (f : Fin m → ℝ) : Continuous (tentTable f) := by
  unfold tentTable cardinalTent relu
  fun_prop

/-- Polar coordinates on the complex unit sphere in two dimensions. -/
noncomputable def polarPair (angle : ℝ) (phase : Fin 2 → ℝ) (s : Fin 2) : ℂ :=
  ((if s = 0 then Real.cos angle else Real.sin angle : ℝ) : ℂ) *
    Complex.exp ((phase s : ℂ) * Complex.I)

theorem polarPair_unit (angle : ℝ) (phase : Fin 2 → ℝ) :
    ∑ s, ‖polarPair angle phase s‖ ^ 2 = 1 := by
  simp [Fin.sum_univ_two, polarPair, Complex.norm_exp,
    Complex.norm_real, Real.norm_eq_abs, Real.cos_sq_add_sin_sq]

theorem polarPair_of_unit (v : Fin 2 → ℂ) (hv : ∑ s, ‖v s‖ ^ 2 = 1) :
    polarPair (Real.arccos ‖v 0‖) (fun s => (v s).arg) = v := by
  rw [Fin.sum_univ_two] at hv
  have hbound : ‖v 0‖ ≤ 1 := by nlinarith [sq_nonneg ‖v 1‖]
  have hcos := Real.cos_arccos (by linarith [norm_nonneg (v 0)] : -1 ≤ ‖v 0‖) hbound
  have hsin : Real.sin (Real.arccos ‖v 0‖) = ‖v 1‖ := by
    rw [Real.sin_arccos, show 1 - ‖v 0‖ ^ 2 = ‖v 1‖ ^ 2 by linarith,
      Real.sqrt_sq (norm_nonneg _)]
  funext s
  fin_cases s <;> simp [polarPair, hcos, hsin, Complex.norm_mul_exp_arg_mul_I]

/-- Interpolate phases and the mixing angle before projecting onto the unit sphere. -/
noncomputable def unitTable {m : ℕ} (v : Fin m → Fin 2 → ℂ) (t : ℝ) : Fin 2 → ℂ :=
  polarPair (tentTable (fun j => Real.arccos ‖v j 0‖) t)
    (fun s => tentTable (fun j => (v j s).arg) t)

theorem continuous_unitTable {m : ℕ} (v : Fin m → Fin 2 → ℂ) (s : Fin 2) :
    Continuous (fun t => unitTable v t s) := by
  unfold unitTable polarPair
  split <;> fun_prop

theorem unitTable_at {m : ℕ} (v : Fin m → Fin 2 → ℂ) (hv : ∀ j, ∑ s, ‖v j s‖ ^ 2 = 1)
    (j : Fin m) : unitTable v j.val = v j := by
  simp only [unitTable, tentTable_at]
  exact polarPair_of_unit _ (hv j)

/-- Conditional amplitudes indexed by the binary place-value code. -/
private def conditionalTable {n : ℕ} (ar : ARState n) (i : Fin n) (j : Fin (2 ^ i.val)) :
    Fin 2 → ℂ := ar.cond i (finFunctionFinEquiv.symm j)

/-- Exact compilation of an AR state with a scalar uniform softmax head. -/
noncomputable def ARState.toUniformTransformer {n : ℕ} (ar : ARState n) :
    CausalTransformerQS n 1 1 1 where
  heads _ := (uniformPrefixHead n).toHead
  outWeight _ _ := 1
  readout i y := unitTable (conditionalTable ar i) ((i.val + 1) * y 0)
  readout_norm_sq _ _ := polarPair_unit _ _

/-- Exact compilation with a scalar unnormalized linear head. -/
noncomputable def ARState.toScalarLinearTransformer {n : ℕ} (ar : ARState n) :
    CausalLinearTransformerQS n 1 1 1 where
  heads _ := (linearPrefixHead n).toHead
  outWeight _ _ := 1
  readout i y := unitTable (conditionalTable ar i) (y 0)
  readout_norm_sq _ _ := polarPair_unit _ _

theorem ARState.toUniformTransformer_condAmp {n : ℕ} (ar : ARState n) (i : Fin n)
    (p : Fin i → Fin 2) :
    ar.toUniformTransformer.condAmp i p = ar.cond i p := by
  funext s
  have h : (i.val : ℝ) + 1 ≠ 0 := by positivity
  unfold CausalTransformerQS.condAmp
  change unitTable (conditionalTable ar i)
    (((i.val : ℝ) + 1) * ar.toUniformTransformer.context (padPrefix i p) i 0) s = _
  rw [CausalTransformerQS.context_apply, Fin.sum_univ_one]
  change unitTable (conditionalTable ar i)
    (((i.val : ℝ) + 1) * (1 * (uniformPrefixHead n).toHead.attend
      (causalMask (n + 1)) (embedSeq (padPrefix i p)) i.castSucc 0)) s = _
  rw [one_mul, SoftmaxHeadTable.toHead_attend, prefixOf_padPrefix, uniformPrefixHead_eval,
    mul_comm ((i.val : ℝ) + 1), div_mul_cancel₀ _ h]
  rw [unitTable_at (conditionalTable ar i) (fun j => ar.cond_norm_sq i (finFunctionFinEquiv.symm j))
    (finFunctionFinEquiv p)]
  simp [conditionalTable]

theorem ARState.toScalarLinearTransformer_condAmp {n : ℕ} (ar : ARState n) (i : Fin n)
    (p : Fin i → Fin 2) :
    ar.toScalarLinearTransformer.condAmp i p = ar.cond i p := by
  funext s
  unfold CausalLinearTransformerQS.condAmp
  change unitTable (conditionalTable ar i)
    (ar.toScalarLinearTransformer.context (padPrefix i p) i 0) s = _
  rw [CausalLinearTransformerQS.context_apply, Fin.sum_univ_one]
  change unitTable (conditionalTable ar i) (1 * (linearPrefixHead n).toHead.attendLinear
    (causalMask (n + 1)) (embedSeq (padPrefix i p)) i.castSucc 0) s = _
  rw [one_mul, LinearHeadTable.toHead_attendLinear, prefixOf_padPrefix, linearPrefixHead_eval,
    unitTable_at (conditionalTable ar i) (fun j => ar.cond_norm_sq i (finFunctionFinEquiv.symm j))
    (finFunctionFinEquiv p)]
  simp [conditionalTable]

/-- Every normalized finite wavefunction on a positive number of qubits has exact
single-head softmax and linear realizations using the explicit polar ReLU tables. -/
theorem normalized_exact_scalar_transformers {n : ℕ} (hn : 0 < n)
    (ψ : (Fin n → Fin 2) → ℂ) (hψ : ∑ v, ‖ψ v‖ ^ 2 = 1) :
    ∃ ar : ARState n, ar.toUniformTransformer.eval = ψ ∧ ar.toScalarLinearTransformer.eval = ψ := by
  obtain ⟨ar, har⟩ := exists_exact_ar_representation hn ψ hψ
  refine ⟨ar, ?_, ?_⟩
  · funext v
    rw [← har v]
    rw [CausalTransformerQS.eval_eq_prod_condAmp]
    unfold ARState.eval
    exact Finset.prod_congr rfl fun i _ => congrFun (ar.toUniformTransformer_condAmp i _) _
  · funext v
    rw [← har v]
    rw [CausalLinearTransformerQS.eval_eq_prod_condAmp]
    unfold ARState.eval
    exact Finset.prod_congr rfl fun i _ => congrFun (ar.toScalarLinearTransformer_condAmp i _) _

end RigorousNN.Autoregressive
