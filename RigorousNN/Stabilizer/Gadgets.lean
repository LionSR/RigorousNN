/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
import Mathlib.Analysis.SpecialFunctions.Trigonometric.Basic
import Mathlib.Analysis.SpecialFunctions.Complex.Log
import Mathlib.Combinatorics.SimpleGraph.Basic
import Mathlib.Data.ZMod.Basic
import QICLean.Circuit.Core.Qudit
import RigorousNN.RBM.Defs

/-!
# Elementary RBM gadgets for stabilizer, graph, hypergraph, and topological states

Following Gao & Duan (2017, `arXiv:1701.05039`) and Lu, Gao & Duan (2019,
`arXiv:1810.02352`), this file constructs exact, explicit binary RBM gadgets:

* `parityConstraintRBM` — 1 hidden unit realizing `δ((c + ∑_i s_i v_i) % 2 = 0)`.
* `hadamardWeight` & `czGadgetRBM` — 1 hidden unit realizing `(-1)^(v_a v_b)`
  (and exact equality with `QuantumCircuit.Qubit.hadamard` from QICLean).
* `graphState_rbm` — exact RBM for any graph state with `|E|` hidden units.
* `cczGadgetRBM` — 2 hidden units realizing `(-1)^(v_a v_b v_c)` (with the
  corrected Lu--Gao--Duan Eq. 2 parameters; see `lgd19_hypergraph_lagrange_formula`).
* `hypergraph3State_rbm` — exact RBM for any 3-uniform hypergraph state with `2|E|` hidden units.
* `toricCodeVertex_rbm` — 1 hidden unit for the 4-spin toric code vertex constraint.
* `wStateUnary_rbm` — 2 hidden units for the 3-qubit unary spin-1 W-state projector.
-/

open scoped BigOperators

namespace RigorousNN
namespace Stabilizer

open RigorousNN.RBM

/-- Helper: `Complex.exp (↑k * (π * I)) = (-1) ^ k` for natural numbers `k`. -/
lemma exp_nat_mul_pi_I (k : ℕ) :
    Complex.exp ((k : ℂ) * (Real.pi * Complex.I)) = (-1 : ℂ) ^ k := by
  rw [Complex.exp_nat_mul, Complex.exp_pi_mul_I]

/-- Parity indicator `δ(x % 2 = 0)` valued in `ℂ`: `1` if `x` is even, `0` if odd. -/
def parityIndicator (k : ℕ) : ℂ :=
  if k % 2 = 0 then 1 else 0

lemma parityIndicator_eq_half_add (k : ℕ) :
    parityIndicator k = (1 + Complex.exp ((k : ℂ) * (Real.pi * Complex.I))) / 2 := by
  rw [exp_nat_mul_pi_I, parityIndicator]
  rcases Nat.even_or_odd k with ⟨m, rfl⟩ | ⟨m, rfl⟩
  · have hmod : (m + m) % 2 = 0 := by omega
    have hpow : (-1 : ℂ) ^ (m + m) = 1 := by
      rw [← two_mul, pow_mul]
      norm_num
    rw [ite_eq_left hmod, hpow]
    norm_num
  · have hmod : (2 * m + 1) % 2 ≠ 0 := by omega
    have hpow : (-1 : ℂ) ^ (2 * m + 1) = -1 := by
      rw [pow_add, pow_mul]
      norm_num
    rw [ite_eq_right hmod, hpow]
    norm_num

/-- A single-hidden-unit binary RBM realizing the affine parity constraint
`δ((c + ∑_i s_i v_i) % 2 = 0)`. -/
noncomputable def parityConstraintRBM {n : ℕ} (c : Fin 2) (s : Fin n → Fin 2) : BinaryRBM n 1 where
  scale := -Complex.log 2
  visBias := 0
  hidBias := fun _ => ((c : ℕ) : ℂ) * (Real.pi * Complex.I)
  weights := fun _ i => ((s i : ℕ) : ℂ) * (Real.pi * Complex.I)

/-- Exact evaluation of `parityConstraintRBM`. -/
theorem parityConstraintRBM_eval {n : ℕ} (c : Fin 2) (s : Fin n → Fin 2)
    (v : Fin n → Fin 2) :
    (parityConstraintRBM c s).eval v =
      parityIndicator ((c : ℕ) + ∑ i : Fin n, (s i : ℕ) * (v i : ℕ)) := by
  rw [BinaryRBM.eval_eq_prod, parityIndicator_eq_half_add]
  have hexp_neg : Complex.exp (-Complex.log 2) = (2 : ℂ)⁻¹ := by
    rw [Complex.exp_neg, Complex.exp_log (by norm_num : (2 : ℂ) ≠ 0)]
  have htheta : (parityConstraintRBM c s).theta v 0 =
      (((c : ℕ) + ∑ i : Fin n, (s i : ℕ) * (v i : ℕ) : ℕ) : ℂ) * (Real.pi * Complex.I) := by
    simp only [BinaryRBM.theta, parityConstraintRBM, bitVal]
    push_cast
    rw [add_mul, Finset.sum_mul]
    congr 1
    congr 1
    ext i
    ring
  rw [Fin.prod_univ_one, htheta]
  simp only [parityConstraintRBM, Pi.zero_apply, zero_mul, Finset.sum_const_zero, add_zero]
  rw [hexp_neg, div_eq_inv_mul]

/-- Gao--Duan Hadamard weight function
`W_H(x, h) = (iπ/8 - log 2 / 2) - (iπ/2) x - (iπ/4) h + iπ x h`. -/
noncomputable def hadamardWeight (x h : Fin 2) : ℂ :=
  Real.pi * Complex.I / 8 - Complex.log 2 / 2
    - (Real.pi * Complex.I / 2) * bitVal x
    - (Real.pi * Complex.I / 4) * bitVal h
    + (Real.pi * Complex.I) * bitVal x * bitVal h

/-- Exact verification of Gao--Duan Eq. (1):
`∑_{h ∈ {0,1}} exp(W_H(x₁, h) + W_H(x₂, h)) = (-1)^(x₁ x₂) / √2`, matching
`QuantumCircuit.Qubit.hadamard x₁ x₂`. -/
theorem hadamardWeight_sum (x₁ x₂ : Fin 2) :
    (∑ h : Fin 2, Complex.exp (hadamardWeight x₁ h + hadamardWeight x₂ h)) =
      QuantumCircuit.Qubit.hadamard x₁ x₂ := by
  rw [Fin.sum_univ_two, QuantumCircuit.Qubit.hadamard_apply]
  have hinv : Complex.invSqrtTwo = ((Real.sqrt 2 : ℂ))⁻¹ := by
    simp [Complex.invSqrtTwo, Complex.invSqrt]
  have hlog2 : Complex.exp (-Complex.log 2) = (2 : ℂ)⁻¹ := by
    rw [Complex.exp_neg, Complex.exp_log (by norm_num : (2 : ℂ) ≠ 0)]
  have hcos_pi4 : Complex.exp (Real.pi * Complex.I / 4) + Complex.exp (-(Real.pi * Complex.I / 4)) =
      (Real.sqrt 2 : ℂ) := by
    have h1 : Complex.exp (Real.pi * Complex.I / 4) =
        Complex.cos (Real.pi / 4) + Complex.sin (Real.pi / 4) * Complex.I := by
      have : Real.pi * Complex.I / 4 = (Real.pi / 4 : ℂ) * Complex.I := by ring
      rw [this, Complex.exp_mul_I]
    have h2 : Complex.exp (-(Real.pi * Complex.I / 4)) =
        Complex.cos (Real.pi / 4) - Complex.sin (Real.pi / 4) * Complex.I := by
      have : -(Real.pi * Complex.I / 4) = (-(Real.pi / 4 : ℂ)) * Complex.I := by ring
      rw [this, Complex.exp_mul_I, Complex.cos_neg, Complex.sin_neg]
      ring
    rw [h1, h2]
    have hcos : Complex.cos (Real.pi / 4) = (Real.sqrt 2 : ℂ) / 2 := by
      rw [show (Real.pi : ℂ) / 4 = ((Real.pi / 4 : ℝ) : ℂ) by push_cast; ring,
        ← Complex.ofReal_cos, Real.cos_pi_div_four]
      push_cast; ring
    rw [hcos]
    ring
  have hsq2 : (Real.sqrt 2 : ℂ) * (Real.sqrt 2 : ℂ) = 2 := by
    rw [← Complex.ofReal_mul, Real.mul_self_sqrt (by norm_num)]
    norm_num
  have hsqrt_div : (2 : ℂ)⁻¹ * (Real.sqrt 2 : ℂ) = ((Real.sqrt 2 : ℂ))⁻¹ := by
    have hne : (Real.sqrt 2 : ℂ) ≠ 0 :=
      Complex.ofReal_ne_zero.mpr (ne_of_gt (Real.sqrt_pos.mpr (by norm_num)))
    apply mul_left_cancel₀ hne
    calc
      (Real.sqrt 2 : ℂ) * ((2 : ℂ)⁻¹ * (Real.sqrt 2 : ℂ))
          = (2 : ℂ)⁻¹ * ((Real.sqrt 2 : ℂ) * (Real.sqrt 2 : ℂ)) := by ring
      _ = (2 : ℂ)⁻¹ * 2 := by rw [hsq2]
      _ = 1 := by norm_num
      _ = (Real.sqrt 2 : ℂ) * ((Real.sqrt 2 : ℂ))⁻¹ := (mul_inv_cancel₀ hne).symm
  rw [hinv]
  fin_cases x₁ <;> fin_cases x₂ <;> simp only [Fin.mk_zero, Fin.mk_one]
  · -- (0, 0): exp(iπ/4 - log 2) + exp(-iπ/4 - log 2) = 1/√2
    have ha : hadamardWeight 0 0 + hadamardWeight 0 0 =
        -Complex.log 2 + Real.pi * Complex.I / 4 := by
      simp [hadamardWeight]; ring
    have hb : hadamardWeight 0 1 + hadamardWeight 0 1 =
        -Complex.log 2 + -(Real.pi * Complex.I / 4) := by
      simp [hadamardWeight]; ring
    rw [ha, hb, Complex.exp_add, Complex.exp_add, ← mul_add, hlog2, hcos_pi4, hsqrt_div]
    norm_num
  · -- (0, 1): exp(-iπ/4 - log 2) + exp(iπ/4 - log 2) = 1/√2
    have ha : hadamardWeight 0 0 + hadamardWeight 1 0 =
        -Complex.log 2 + -(Real.pi * Complex.I / 4) := by
      simp [hadamardWeight]; ring
    have hb : hadamardWeight 0 1 + hadamardWeight 1 1 =
        -Complex.log 2 + Real.pi * Complex.I / 4 := by
      simp [hadamardWeight]; ring
    rw [ha, hb, Complex.exp_add, Complex.exp_add, ← mul_add, add_comm, hlog2, hcos_pi4, hsqrt_div]
    norm_num
  · -- (1, 0): same as (0, 1)
    have ha : hadamardWeight 1 0 + hadamardWeight 0 0 =
        -Complex.log 2 + -(Real.pi * Complex.I / 4) := by
      simp [hadamardWeight]; ring
    have hb : hadamardWeight 1 1 + hadamardWeight 0 1 =
        -Complex.log 2 + Real.pi * Complex.I / 4 := by
      simp [hadamardWeight]; ring
    rw [ha, hb, Complex.exp_add, Complex.exp_add, ← mul_add, add_comm, hlog2, hcos_pi4, hsqrt_div]
    norm_num
  · -- (1, 1): exp(-3iπ/4 - log 2) + exp(3iπ/4 - log 2) = -1/√2
    have ha : hadamardWeight 1 0 + hadamardWeight 1 0 =
        -Complex.log 2 + (Real.pi * Complex.I / 4 - Real.pi * Complex.I) := by
      simp [hadamardWeight]; ring
    have hb : hadamardWeight 1 1 + hadamardWeight 1 1 =
        -Complex.log 2 + (-(Real.pi * Complex.I / 4) + Real.pi * Complex.I) := by
      simp [hadamardWeight]; ring
    have hexp_neg_pi : Complex.exp (-Real.pi * Complex.I) = -1 := by
      rw [show (-Real.pi * Complex.I : ℂ) = -(Real.pi * Complex.I) by ring,
        Complex.exp_neg, Complex.exp_pi_mul_I]
      norm_num
    rw [ha, hb, Complex.exp_add, Complex.exp_add, ← mul_add, hlog2]
    have h1 : Complex.exp (Real.pi * Complex.I / 4 - Real.pi * Complex.I) =
        -Complex.exp (Real.pi * Complex.I / 4) := by
      rw [sub_eq_add_neg, Complex.exp_add,
        show -(Real.pi * Complex.I) = -Real.pi * Complex.I by ring, hexp_neg_pi]
      ring
    have h2 : Complex.exp (-(Real.pi * Complex.I / 4) + Real.pi * Complex.I) =
        -Complex.exp (-(Real.pi * Complex.I / 4)) := by
      rw [Complex.exp_add, Complex.exp_pi_mul_I]
      ring
    rw [h1, h2]
    calc
      (2 : ℂ)⁻¹ * (-Complex.exp (Real.pi * Complex.I / 4) +
            -Complex.exp (-(Real.pi * Complex.I / 4)))
          = -((2 : ℂ)⁻¹ * (Complex.exp (Real.pi * Complex.I / 4) +
              Complex.exp (-(Real.pi * Complex.I / 4)))) := by ring
      _ = -((Real.sqrt 2 : ℂ))⁻¹ := by rw [hcos_pi4, hsqrt_div]
      _ = ((Real.sqrt 2 : ℂ))⁻¹ * (-1) ^ (1 * 1) := by norm_num

/-- A single-hidden-unit binary RBM realizing the two-qubit controlled-`Z` phase
`(-1)^(v_a * v_b)` exactly on `{0, 1}^n` (works even when `a = b`, where it
realizes `(-1)^(v_a)`). -/
noncomputable def czGadgetRBM {n : ℕ} (a b : Fin n) : BinaryRBM n 1 where
  scale := Complex.log (Real.sqrt 2 : ℂ) + Real.pi * Complex.I / 4 - Complex.log 2
  visBias := fun i =>
    (if i = a then -(Real.pi * Complex.I / 2) else 0) +
    (if i = b then -(Real.pi * Complex.I / 2) else 0)
  hidBias := fun _ => -(Real.pi * Complex.I / 2)
  weights := fun _ i =>
    (if i = a then Real.pi * Complex.I else 0) +
    (if i = b then Real.pi * Complex.I else 0)

/-- Exact evaluation of `czGadgetRBM`: `(-1)^(v_a * v_b)` with `1` hidden unit. -/
theorem czGadgetRBM_eval {n : ℕ} (a b : Fin n) (v : Fin n → Fin 2) :
    (czGadgetRBM a b).eval v = (-1 : ℂ) ^ ((v a : ℕ) * (v b : ℕ)) := by
  have hsqrt_ne : (Real.sqrt 2 : ℂ) ≠ 0 :=
    Complex.ofReal_ne_zero.mpr (ne_of_gt (Real.sqrt_pos.mpr (by norm_num)))
  have hsum : (czGadgetRBM a b).eval v =
      (Real.sqrt 2 : ℂ) *
        ∑ h : Fin 2, Complex.exp (hadamardWeight (v a) h + hadamardWeight (v b) h) := by
    unfold BinaryRBM.eval
    rw [Finset.mul_sum, Finset.mul_sum]
    have hcard : ∀ f : (Fin 1 → Fin 2) → ℂ,
        (∑ h : Fin 1 → Fin 2, f h) = ∑ b : Fin 2, f (fun _ => b) := by
      intro f
      refine Fintype.sum_equiv (Equiv.funUnique (Fin 1) (Fin 2)) _ _ fun h => ?_
      congr 1; ext i; fin_cases i; rfl
    rw [hcard]
    congr 1; ext h
    have hsc : Complex.exp (czGadgetRBM a b).scale =
        (Real.sqrt 2 : ℂ) * Complex.exp (Real.pi * Complex.I / 4 - Complex.log 2) := by
      simp only [czGadgetRBM]
      rw [show Complex.log (Real.sqrt 2 : ℂ) + Real.pi * Complex.I / 4 - Complex.log 2 =
          Complex.log (Real.sqrt 2 : ℂ) + (Real.pi * Complex.I / 4 - Complex.log 2) by ring,
        Complex.exp_add, Complex.exp_log hsqrt_ne]
    rw [hsc, mul_assoc, ← Complex.exp_add]
    congr 2
    simp only [czGadgetRBM, Fin.sum_univ_one]
    have hv : ∑ i : Fin n,
        ((if i = a then -(Real.pi * Complex.I / 2) else 0) +
         (if i = b then -(Real.pi * Complex.I / 2) else 0)) * bitVal (v i) =
        -(Real.pi * Complex.I / 2) * bitVal (v a) - (Real.pi * Complex.I / 2) * bitVal (v b) := by
      simp only [add_mul, Finset.sum_add_distrib, ite_mul, zero_mul, Finset.sum_ite_eq',
        Finset.mem_univ, ↓reduceIte]
      ring
    have hw : ∑ i : Fin n,
        ((if i = a then Real.pi * Complex.I else 0) +
         (if i = b then Real.pi * Complex.I else 0)) * bitVal h * bitVal (v i) =
        (Real.pi * Complex.I) * bitVal (v a) * bitVal h +
        (Real.pi * Complex.I) * bitVal (v b) * bitVal h := by
      simp only [add_mul, Finset.sum_add_distrib, ite_mul, zero_mul, Finset.sum_ite_eq',
        Finset.mem_univ, ↓reduceIte]
      ring
    rw [hv, hw]
    simp only [hadamardWeight]
    ring
  rw [hsum, hadamardWeight_sum, QuantumCircuit.Qubit.hadamard_apply]
  have hinv : Complex.invSqrtTwo = ((Real.sqrt 2 : ℂ))⁻¹ := by
    simp [Complex.invSqrtTwo, Complex.invSqrt]
  rw [hinv, ← mul_assoc, mul_inv_cancel₀ hsqrt_ne, one_mul]

/-- The unnormalized graph state associated to a list of edges `E` on `n` qubits:
`Ψ_E(v) = ∏_{(a, b) ∈ E} (-1)^(v_a v_b)`. -/
def graphState {n : ℕ} (edges : List (Fin n × Fin n)) (v : Fin n → Fin 2) : ℂ :=
  (edges.map fun e => (-1 : ℂ) ^ ((v e.1 : ℕ) * (v e.2 : ℕ))).prod

/-- Exact RBM representation of any graph state with `edges.length` hidden units. -/
theorem graphState_rbm {n : ℕ} (edges : List (Fin n × Fin n)) :
    ∃ rbm : BinaryRBM n edges.length, ∀ v : Fin n → Fin 2, rbm.eval v = graphState edges v := by
  induction edges with
  | nil =>
    exact ⟨BinaryRBM.one n, fun v => by simp [graphState]⟩
  | cons e rest ih =>
    rcases ih with ⟨rbmRest, hRest⟩
    refine ⟨rbmRest.mul (czGadgetRBM e.1 e.2), fun v => ?_⟩
    rw [BinaryRBM.eval_mul, hRest v, czGadgetRBM_eval]
    simp only [graphState, List.map_cons, List.prod_cons]
    ring

/-- Auxiliary two-hidden-unit cosine gadget realizing
`A (e^{i θ(v)} + e^{-i θ(v)}) + B` when `z ∈ ℂ` satisfies `z ≠ 0` and
`z + z⁻¹ = B / A` (for `A ≠ 0`), where `θ(v) = θ₀ + ∑_i α_i v_i`. -/
noncomputable def twoUnitCosRBM {n : ℕ} (A z θ₀ : ℂ) (α : Fin n → ℂ) : BinaryRBM n 2 where
  scale := Complex.log (A / z)
  visBias := 0
  hidBias := ![Complex.log z + Complex.I * θ₀, Complex.log z - Complex.I * θ₀]
  weights := ![fun i => Complex.I * α i, fun i => -(Complex.I * α i)]

lemma twoUnitCosRBM_eval {n : ℕ} {A z : ℂ} (hA : A ≠ 0) (hz : z ≠ 0)
    (θ₀ : ℂ) (α : Fin n → ℂ) (v : Fin n → Fin 2) :
    (twoUnitCosRBM A z θ₀ α).eval v =
      A * (z⁻¹ + z) + A * (Complex.exp (Complex.I * (θ₀ + ∑ i : Fin n, α i * bitVal (v i))) +
        Complex.exp (-(Complex.I * (θ₀ + ∑ i : Fin n, α i * bitVal (v i))))) := by
  rw [BinaryRBM.eval_eq_prod]
  have hAz : A / z ≠ 0 := div_ne_zero hA hz
  have hθ0 : (twoUnitCosRBM A z θ₀ α).theta v 0 =
      Complex.log z + Complex.I * (θ₀ + ∑ i : Fin n, α i * bitVal (v i)) := by
    simp only [BinaryRBM.theta, twoUnitCosRBM, Matrix.cons_val_zero, mul_add, Finset.mul_sum,
      mul_assoc]
    ring
  have hθ1 : (twoUnitCosRBM A z θ₀ α).theta v 1 =
      Complex.log z + -(Complex.I * (θ₀ + ∑ i : Fin n, α i * bitVal (v i))) := by
    simp only [BinaryRBM.theta, twoUnitCosRBM, Matrix.cons_val_one, Matrix.cons_val_zero,
      mul_add, Finset.mul_sum, neg_mul, Finset.sum_neg_distrib, mul_assoc]
    ring
  rw [Fin.prod_univ_two, hθ0, hθ1]
  simp only [twoUnitCosRBM, Pi.zero_apply, zero_mul, Finset.sum_const_zero, add_zero,
    Complex.exp_log hAz]
  rw [Complex.exp_add, Complex.exp_add, Complex.exp_log hz]
  set E : ℂ := Complex.exp (Complex.I * (θ₀ + ∑ i : Fin n, α i * bitVal (v i)))
  have hEinv : Complex.exp (-(Complex.I * (θ₀ + ∑ i : Fin n, α i * bitVal (v i)))) = E⁻¹ :=
    Complex.exp_neg _
  have hEne : E ≠ 0 := Complex.exp_ne_zero _
  rw [hEinv]
  field_simp [hz, hEne]
  ring

private lemma exp_I_add_neg (t : ℝ) :
    Complex.exp (Complex.I * (t : ℂ)) + Complex.exp (-(Complex.I * (t : ℂ))) =
      2 * (Real.cos t : ℂ) := by
  rw [show Complex.I * (t : ℂ) = (t : ℂ) * Complex.I by ring,
    show -((t : ℂ) * Complex.I) = (-(t : ℂ)) * Complex.I by ring,
    Complex.exp_mul_I, Complex.exp_mul_I, Complex.cos_neg, Complex.sin_neg, Complex.ofReal_cos]
  ring

private lemma cos_third_nat (k : ℕ) (hk : k ≤ 3) :
    Real.cos (-(Real.pi / 3) + 4 * Real.pi / 3 * (k : ℝ)) = if k = 1 then -1 else 1 / 2 := by
  interval_cases k
  · simp [Real.cos_pi_div_three]
  · rw [Nat.cast_one, show -(Real.pi / 3) + 4 * Real.pi / 3 * 1 = Real.pi by ring, Real.cos_pi]
    simp
  · simp only [OfNat.ofNat_ne_one, ↓reduceIte]
    rw [show -(Real.pi / 3) + 4 * Real.pi / 3 * (2 : ℕ) = Real.pi / 3 + 2 * Real.pi by
      push_cast; ring, Real.cos_add_two_pi, Real.cos_pi_div_three]
  · simp only [Nat.reduceEqDiff, ↓reduceIte]
    rw [show -(Real.pi / 3) + 4 * Real.pi / 3 * (3 : ℕ) =
      (-(Real.pi / 3) + 2 * Real.pi) + 2 * Real.pi by push_cast; ring,
      Real.cos_add_two_pi, Real.cos_add_two_pi, Real.cos_neg, Real.cos_pi_div_three]

/-- The Lu--Gao--Duan (2019) two-hidden-unit binary RBM realizing the 3-body
hyperedge phase `(-1)^(v_a v_b v_c)` (with corrected parameters matching
`docs/paper-gaps/lgd19_hypergraph_lagrange_formula.tex`). -/
noncomputable def cczGadgetRBM {n : ℕ} (a b c : Fin n) : BinaryRBM n 2 :=
  let z : ℂ := (1 + (Real.sqrt 15 : ℂ) * Complex.I) / 4
  let phaseRBM : BinaryRBM n 0 :=
    ⟨0,
      fun i =>
        (if i = a then Real.pi * Complex.I else 0) +
        (if i = b then Real.pi * Complex.I else 0) +
        (if i = c then Real.pi * Complex.I else 0),
      Fin.elim0, Fin.elim0⟩
  let cosPart : BinaryRBM n 2 :=
    twoUnitCosRBM (2 / 3 : ℂ) z (-(Real.pi : ℂ) / 3)
      (fun i =>
        (if i = a then 4 * (Real.pi : ℂ) / 3 else 0) +
        (if i = b then 4 * (Real.pi : ℂ) / 3 else 0) +
        (if i = c then 4 * (Real.pi : ℂ) / 3 else 0))
  { scale := phaseRBM.scale + cosPart.scale
    visBias := fun i => phaseRBM.visBias i + cosPart.visBias i
    hidBias := cosPart.hidBias
    weights := cosPart.weights }

/-- Exact evaluation of `cczGadgetRBM`: `(-1)^(v_a v_b v_c)` with `2` hidden units. -/
theorem cczGadgetRBM_eval {n : ℕ} (a b c : Fin n) (v : Fin n → Fin 2) :
    (cczGadgetRBM a b c).eval v =
      (-1 : ℂ) ^ ((v a : ℕ) * (v b : ℕ) * (v c : ℕ)) := by
  let z : ℂ := (1 + (Real.sqrt 15 : ℂ) * Complex.I) / 4
  have hsq15 : (Real.sqrt 15 : ℂ) * (Real.sqrt 15 : ℂ) = 15 := by
    rw [← Complex.ofReal_mul, Real.mul_self_sqrt (by norm_num)]
    norm_num
  have hz_ne : z ≠ 0 := by
    intro h0
    have hre := congrArg Complex.re h0
    simp [z] at hre
  have hz_sum : z⁻¹ + z = (1 / 2 : ℂ) := by
    have hmul : z * ((1 - (Real.sqrt 15 : ℂ) * Complex.I) / 4) = 1 := by
      dsimp [z]
      calc
        ((1 + (Real.sqrt 15 : ℂ) * Complex.I) / 4) * ((1 - (Real.sqrt 15 : ℂ) * Complex.I) / 4)
            = (1 - ((Real.sqrt 15 : ℂ) * (Real.sqrt 15 : ℂ)) * Complex.I ^ 2) / 16 := by ring
        _ = (1 - 15 * (-1)) / 16 := by rw [hsq15, Complex.I_sq]
        _ = 1 := by norm_num
    have hzinv : z⁻¹ = (1 - (Real.sqrt 15 : ℂ) * Complex.I) / 4 :=
      inv_eq_of_mul_eq_one_right hmul
    rw [hzinv]
    dsimp [z]
    ring
  have hA_ne : (2 / 3 : ℂ) ≠ 0 := by norm_num
  -- Factor out the visible phase `exp(iπ(v_a + v_b + v_c))` from `cczGadgetRBM`.
  let α : Fin n → ℂ := fun i =>
    (if i = a then 4 * (Real.pi : ℂ) / 3 else 0) +
    (if i = b then 4 * (Real.pi : ℂ) / 3 else 0) +
    (if i = c then 4 * (Real.pi : ℂ) / 3 else 0)
  let S : ℕ := (v a : ℕ) + (v b : ℕ) + (v c : ℕ)
  have hfactor : (cczGadgetRBM a b c).eval v =
      Complex.exp ((S : ℂ) * (Real.pi * Complex.I)) *
      (twoUnitCosRBM (2 / 3 : ℂ) z (-(Real.pi : ℂ) / 3) α).eval v := by
    rw [BinaryRBM.eval_eq_prod, BinaryRBM.eval_eq_prod]
    have hvis : ∑ i : Fin n,
        ((if i = a then Real.pi * Complex.I else 0) +
         (if i = b then Real.pi * Complex.I else 0) +
         (if i = c then Real.pi * Complex.I else 0)) * bitVal (v i) =
        (S : ℂ) * (Real.pi * Complex.I) := by
      simp only [S, add_mul, Finset.sum_add_distrib, ite_mul, zero_mul, Finset.sum_ite_eq',
        Finset.mem_univ, ↓reduceIte, bitVal]
      push_cast; ring
    have htheta_eq : ∀ j : Fin 2,
        (cczGadgetRBM a b c).theta v j =
          (twoUnitCosRBM (2 / 3 : ℂ) z (-(Real.pi : ℂ) / 3) α).theta v j := fun _ => rfl
    simp_rw [htheta_eq]
    have hsc : (cczGadgetRBM a b c).scale +
          ∑ i : Fin n, (cczGadgetRBM a b c).visBias i * bitVal (v i) =
        (S : ℂ) * (Real.pi * Complex.I) +
        ((twoUnitCosRBM (2 / 3 : ℂ) z (-(Real.pi : ℂ) / 3) α).scale +
          ∑ i : Fin n,
            (twoUnitCosRBM (2 / 3 : ℂ) z (-(Real.pi : ℂ) / 3) α).visBias i * bitVal (v i)) := by
      simp only [cczGadgetRBM, twoUnitCosRBM, Pi.zero_apply, add_zero, zero_add, zero_mul,
        Finset.sum_const_zero]
      rw [hvis, add_comm]
    rw [hsc, Complex.exp_add, mul_assoc]
  rw [hfactor, exp_nat_mul_pi_I, twoUnitCosRBM_eval hA_ne hz_ne, hz_sum]
  have hsumα : ∑ i : Fin n, α i * bitVal (v i) = (4 * (Real.pi : ℂ) / 3) * (S : ℂ) := by
    simp only [S, α, add_mul, Finset.sum_add_distrib, ite_mul, zero_mul, Finset.sum_ite_eq',
      Finset.mem_univ, ↓reduceIte, bitVal]
    push_cast; ring
  rw [hsumα]
  have hθ_real : (-(Real.pi : ℂ) / 3 + 4 * (Real.pi : ℂ) / 3 * (S : ℂ)) =
      ((-(Real.pi / 3) + 4 * Real.pi / 3 * (S : ℝ) : ℝ) : ℂ) := by
    push_cast; ring
  have hS_le : S ≤ 3 := by dsimp [S]; omega
  rw [hθ_real, exp_I_add_neg, cos_third_nat S hS_le]
  have hcheck : ∀ x y z : Fin 2,
      (-1 : ℂ) ^ ((x : ℕ) + (y : ℕ) + (z : ℕ)) *
        (2 / 3 * (1 / 2) + 2 / 3 * (2 * ((if (x : ℕ) + (y : ℕ) + (z : ℕ) = 1
          then (-1 : ℝ) else 1 / 2 : ℝ) : ℂ))) =
      (-1 : ℂ) ^ ((x : ℕ) * (y : ℕ) * (z : ℕ)) := by
    intro x y z; fin_cases x <;> fin_cases y <;> fin_cases z <;> norm_num
  exact hcheck (v a) (v b) (v c)

/-- The 3-uniform hypergraph state associated to a list of 3-hyperedges. -/
def hypergraph3State {n : ℕ} (edges : List (Fin n × Fin n × Fin n)) (v : Fin n → Fin 2) : ℂ :=
  (edges.map fun e => (-1 : ℂ) ^ ((v e.1 : ℕ) * (v e.2.1 : ℕ) * (v e.2.2 : ℕ))).prod

/-- Exact RBM representation of any 3-uniform hypergraph state with `2 * edges.length`
hidden units (Lu, Gao & Duan 2019, Theorem 1). -/
theorem hypergraph3State_rbm {n : ℕ} (edges : List (Fin n × Fin n × Fin n)) :
    ∃ rbm : BinaryRBM n (2 * edges.length),
      ∀ v : Fin n → Fin 2, rbm.eval v = hypergraph3State edges v := by
  induction edges with
  | nil =>
    exact ⟨BinaryRBM.one n, fun v => by simp [hypergraph3State]⟩
  | cons e rest ih =>
    rcases ih with ⟨rbmRest, hRest⟩
    have hm : 2 * rest.length + 2 = 2 * (e :: rest).length := by
      simp [List.length_cons]; omega
    refine ⟨hm ▸ rbmRest.mul (cczGadgetRBM e.1 e.2.1 e.2.2), fun v => ?_⟩
    cases hm
    rw [BinaryRBM.eval_mul, hRest v, cczGadgetRBM_eval]
    simp only [hypergraph3State, List.map_cons, List.prod_cons]
    ring

/-- Toric code 4-spin vertex parity constraint realized by `1` hidden unit. -/
theorem toricCodeVertex_rbm {n : ℕ} (i₁ i₂ i₃ i₄ : Fin n)
    (h12 : i₁ ≠ i₂) (h13 : i₁ ≠ i₃) (h14 : i₁ ≠ i₄)
    (h23 : i₂ ≠ i₃) (h24 : i₂ ≠ i₄) (h34 : i₃ ≠ i₄) :
    ∃ rbm : BinaryRBM n 1, ∀ v : Fin n → Fin 2,
      rbm.eval v = parityIndicator ((v i₁ : ℕ) + (v i₂ : ℕ) + (v i₃ : ℕ) + (v i₄ : ℕ)) := by
  let s : Fin n → Fin 2 := fun i =>
    if i = i₁ ∨ i = i₂ ∨ i = i₃ ∨ i = i₄ then 1 else 0
  refine ⟨parityConstraintRBM 0 s, fun v => ?_⟩
  rw [parityConstraintRBM_eval]
  congr 1
  simp only [Fin.val_zero, zero_add]
  have hsum : (∑ i : Fin n, (s i : ℕ) * (v i : ℕ)) =
      (v i₁ : ℕ) + (v i₂ : ℕ) + (v i₃ : ℕ) + (v i₄ : ℕ) := by
    have hsplit : ∀ i : Fin n, (s i : ℕ) * (v i : ℕ) =
        (if i = i₁ then (v i : ℕ) else 0) +
        (if i = i₂ then (v i : ℕ) else 0) +
        (if i = i₃ then (v i : ℕ) else 0) +
        (if i = i₄ then (v i : ℕ) else 0) := by
      intro i
      by_cases e1 : i = i₁
      · subst e1; simp [s, h12, h13, h14]
      · by_cases e2 : i = i₂
        · subst e2; simp [s, Ne.symm h12, h23, h24]
        · by_cases e3 : i = i₃
          · subst e3; simp [s, Ne.symm h13, Ne.symm h23, h34]
          · by_cases e4 : i = i₄
            · subst e4; simp [s, Ne.symm h14, Ne.symm h24, Ne.symm h34]
            · simp [s, e1, e2, e3, e4]
    simp_rw [hsplit]
    simp [Finset.sum_add_distrib]
  exact hsum

/-- The 3-qubit unary spin-1 subspace projector (W-state indicator
`1_{v_0 + v_1 + v_2 = 1}`) used for the AKLT state in Lu, Gao & Duan (2019),
realized exactly by `2` hidden units. -/
theorem wStateUnary_rbm :
    ∃ rbm : BinaryRBM 3 2, ∀ v : Fin 3 → Fin 2,
      rbm.eval v = if (v 0 : ℕ) + (v 1 : ℕ) + (v 2 : ℕ) = 1 then 1 else 0 := by
  -- Use `(-1)^(v0+v1+v2) * (-1/3 + (2/3) cos(4π/3 (v0+v1+v2) - π/3))`
  -- = `(-1)^S * (-1/3 + (1/3)(e^{iθ} + e^{-iθ}))` with `A = 1/3`, `B = -1/3`,
  -- so `z + z⁻¹ = -1`, solved by `z = (-1 + i√3) / 2`!
  let z : ℂ := (-1 + (Real.sqrt 3 : ℂ) * Complex.I) / 2
  let α : Fin 3 → ℂ := fun _ => 4 * (Real.pi : ℂ) / 3
  let cosPart := twoUnitCosRBM (1 / 3 : ℂ) z (-(Real.pi : ℂ) / 3) α
  let rbm : BinaryRBM 3 2 :=
    { scale := cosPart.scale
      visBias := fun _ => Real.pi * Complex.I
      hidBias := cosPart.hidBias
      weights := cosPart.weights }
  refine ⟨rbm, fun v => ?_⟩
  have hsq3 : (Real.sqrt 3 : ℂ) * (Real.sqrt 3 : ℂ) = 3 := by
    rw [← Complex.ofReal_mul, Real.mul_self_sqrt (by norm_num)]
    norm_num
  have hz_ne : z ≠ 0 := by
    intro h0
    have hre := congrArg Complex.re h0
    simp [z] at hre
  have hz_sum : z⁻¹ + z = (-1 : ℂ) := by
    have hmul : z * ((-1 - (Real.sqrt 3 : ℂ) * Complex.I) / 2) = 1 := by
      dsimp [z]
      calc
        ((-1 + (Real.sqrt 3 : ℂ) * Complex.I) / 2) * ((-1 - (Real.sqrt 3 : ℂ) * Complex.I) / 2)
            = (1 - ((Real.sqrt 3 : ℂ) * (Real.sqrt 3 : ℂ)) * Complex.I ^ 2) / 4 := by ring
        _ = (1 - 3 * (-1)) / 4 := by rw [hsq3, Complex.I_sq]
        _ = 1 := by norm_num
    rw [inv_eq_of_mul_eq_one_right hmul]
    dsimp [z]; ring
  have hfactor : rbm.eval v =
      (-1 : ℂ) ^ ((v 0 : ℕ) + (v 1 : ℕ) + (v 2 : ℕ)) * cosPart.eval v := by
    rw [BinaryRBM.eval_eq_prod, BinaryRBM.eval_eq_prod, ← exp_nat_mul_pi_I]
    have htheta_eq : ∀ j : Fin 2, rbm.theta v j = cosPart.theta v j := fun _ => rfl
    simp_rw [htheta_eq]
    have hsc : rbm.scale + ∑ i : Fin 3, rbm.visBias i * bitVal (v i) =
        (((v 0 : ℕ) + (v 1 : ℕ) + (v 2 : ℕ) : ℕ) : ℂ) * (Real.pi * Complex.I) +
        (cosPart.scale + ∑ i : Fin 3, cosPart.visBias i * bitVal (v i)) := by
      simp only [rbm, cosPart, twoUnitCosRBM, Pi.zero_apply, zero_mul, Finset.sum_const_zero,
        add_zero, Fin.sum_univ_three, bitVal]
      push_cast; ring
    rw [hsc, Complex.exp_add, mul_assoc]
  rw [hfactor, twoUnitCosRBM_eval (by norm_num) hz_ne, hz_sum]
  let S : ℕ := (v 0 : ℕ) + (v 1 : ℕ) + (v 2 : ℕ)
  have hsumα : ∑ i : Fin 3, α i * bitVal (v i) = (4 * (Real.pi : ℂ) / 3) * (S : ℂ) := by
    simp only [S, α, Fin.sum_univ_three, bitVal]; push_cast; ring
  rw [hsumα]
  have hθ_real : (-(Real.pi : ℂ) / 3 + 4 * (Real.pi : ℂ) / 3 * (S : ℂ)) =
      ((-(Real.pi / 3) + 4 * Real.pi / 3 * (S : ℝ) : ℝ) : ℂ) := by
    push_cast; ring
  have hS_le : S ≤ 3 := by dsimp [S]; omega
  rw [hθ_real, exp_I_add_neg, cos_third_nat S hS_le]
  change (-1 : ℂ) ^ S *
      (1 / 3 * -1 + 1 / 3 * (2 * ((if S = 1 then (-1 : ℝ) else 1 / 2 : ℝ) : ℂ))) =
    if S = 1 then 1 else 0
  interval_cases S <;> norm_num

end Stabilizer
end RigorousNN
