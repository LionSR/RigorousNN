/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
import Mathlib.Analysis.Complex.Polynomial.Basic
import Mathlib.Analysis.SpecialFunctions.Trigonometric.Basic
import Mathlib.LinearAlgebra.Lagrange
import QICLean.Algebra.SpinCover.Basic
import TNLean.MPS.Tensor.Defs
import RigorousNN.Basic
import RigorousNN.Stabilizer.NormalForm

/-!
# Symmetric, General Hypergraph, CZX, and AKLT RBM States

Following Lu, Gao, and Duan (PRB 2019, `arXiv:1810.02352`, Appendix A and
Section V) with the corrected injective cosine nodes recorded in
`docs/paper-gaps/lgd19_hypergraph_lagrange_formula.tex`, this file proves:

1. `cosineLinearFactor_rbm` — every cosine factor `cos(φ ∑_{i ∈ S} v_i) - α`
   is realized identically by a `2`-hidden-unit binary RBM.
2. `symmetricFunction_rbm_of_ne_zero` & `symmetricFunction_rbm` — via Lagrange
   interpolation on the injective nodes `cos(π r / (k + 1))` and complex root
   factorization (`IsAlgClosed ℂ`), every symmetric function `f(∑_{i ∈ S} v_i)`
   on a `k`-qubit subset `S` is realized identically by a binary RBM with at
   most `2k` hidden units (when nonzero; `≤ 2k + 1` in general).
3. `hyperedgeK_rbm` & `hypergraphState_rbm` — every `k`-body hyperedge phase
   `(-1)^{∏_{i ∈ S} v_i}` uses at most `2k` hidden units, and every general
   (non-uniform) hypergraph state uses at most `2 ∑_{e ∈ E} |e|` hidden units.
4. `fixedHammingWeight_rbm` — exact Hamming-weight projector `1_{∑_{i ∈ S} v_i = w}`
   with at most `2|S|` hidden units (used both for unary encodings and the
   total-spin conservation projector of the lattice Laughlin state).
5. `czxPlaquette_rbm` — exact RBM representation of the 2D CZX plaquette GHZ
   state (`3` hidden units per 4-qubit plaquette).
6. `akltMPTensor` & `akltUnary_rbm` — exact RBM representation of the periodic
   1D spin-1 AKLT ground state (`MPTensor.mpv` over `TNLean.MPS.Tensor.Defs`
   with `SpinCover.pauli` from `QICLean`) in unary encoding on `3 * N` qubits.
-/

open scoped BigOperators Polynomial

namespace RigorousNN
namespace Stabilizer

open RigorousNN.RBM

/-! ### Basic constant and zero RBMs -/

/-- A `1`-hidden-unit binary RBM realizing the identically zero wavefunction. -/
noncomputable def zeroBinaryRBM (n : ℕ) : BinaryRBM n 1 where
  scale := 0
  visBias := 0
  hidBias := fun _ => Real.pi * Complex.I
  weights := 0

lemma zeroBinaryRBM_eval (n : ℕ) (v : Fin n → Fin 2) :
    (zeroBinaryRBM n).eval v = 0 := by
  rw [BinaryRBM.eval_eq_prod]
  simp [zeroBinaryRBM, BinaryRBM.theta, Complex.exp_pi_mul_I]

/-- A `0`-hidden-unit binary RBM realizing any nonzero constant `c : ℂ`. -/
noncomputable def constBinaryRBM (n : ℕ) (c : ℂ) : BinaryRBM n 0 where
  scale := Complex.log c
  visBias := 0
  hidBias := Fin.elim0
  weights := Fin.elim0

lemma constBinaryRBM_eval (n : ℕ) {c : ℂ} (hc : c ≠ 0) (v : Fin n → Fin 2) :
    (constBinaryRBM n c).eval v = c := by
  rw [BinaryRBM.eval_eq_prod]
  simp [constBinaryRBM, Complex.exp_log hc]

/-! ### Cosine linear factors and arbitrary symmetric binary functions -/

/-- Every cosine linear factor `cos(φ ∑_{i ∈ S} v_i) - α` (`φ, α ∈ ℂ`) is
realized identically by a `2`-hidden-unit binary RBM (Lu, Gao & Duan 2019,
Appendix A). -/
theorem cosineLinearFactor_rbm {n : ℕ} (S : Finset (Fin n)) (φ α : ℂ) :
    ∃ rbm : BinaryRBM n 2,
      ∀ v : Fin n → Fin 2,
        rbm.eval v = Complex.cos (φ * ∑ i ∈ S, bitVal (v i)) - α := by
  rcases exists_add_inv_eq (-2 * α) with ⟨z, hz, hz_sum⟩
  have h2z : (2 * z : ℂ) ≠ 0 := mul_ne_zero (by norm_num) hz
  have hscale : (1 / (2 * z) : ℂ) ≠ 0 := one_div_ne_zero h2z
  let rbm : BinaryRBM n 2 :=
    { scale := Complex.log (1 / (2 * z))
      visBias := 0
      hidBias := fun _ => Complex.log z
      weights := fun j i =>
        if i ∈ S then (if j = 0 then Complex.I * φ else -(Complex.I * φ)) else 0 }
  refine ⟨rbm, fun v => ?_⟩
  set θ : ℂ := φ * ∑ i ∈ S, bitVal (v i)
  have hth0 : rbm.theta v 0 = Complex.log z + θ * Complex.I := by
    simp only [BinaryRBM.theta, rbm, ↓reduceIte, ite_mul, zero_mul]
    rw [Finset.sum_ite_mem, Finset.univ_inter, ← Finset.mul_sum]
    dsimp [θ]
    ring
  have hth1 : rbm.theta v 1 = Complex.log z + -(θ * Complex.I) := by
    simp only [BinaryRBM.theta, rbm, Fin.one_eq_zero_iff, Nat.reduceEqDiff, ↓reduceIte,
      ite_mul, zero_mul]
    rw [Finset.sum_ite_mem, Finset.univ_inter, ← Finset.mul_sum]
    dsimp [θ]
    ring
  rw [BinaryRBM.eval_eq_prod, Fin.prod_univ_two, hth0, hth1]
  simp only [rbm, Pi.zero_apply, zero_mul, Finset.sum_const_zero, add_zero,
    Complex.exp_log hscale, Complex.exp_add, Complex.exp_log hz]
  have hinv_exp : Complex.exp (θ * Complex.I) * Complex.exp (-(θ * Complex.I)) = 1 := by
    rw [← Complex.exp_add, add_neg_cancel, Complex.exp_zero]
  have hexp_expand :
      (1 / (2 * z)) * ((1 + z * Complex.exp (θ * Complex.I)) *
        (1 + z * Complex.exp (-(θ * Complex.I)))) =
      (z + z⁻¹) / 2 + (Complex.exp (θ * Complex.I) + Complex.exp (-(θ * Complex.I))) / 2 := by
    have h1 : (1 + z * Complex.exp (θ * Complex.I)) * (1 + z * Complex.exp (-(θ * Complex.I))) =
        1 + z ^ 2 + z * (Complex.exp (θ * Complex.I) + Complex.exp (-(θ * Complex.I))) := by
      calc
        (1 + z * Complex.exp (θ * Complex.I)) * (1 + z * Complex.exp (-(θ * Complex.I)))
            = 1 + z ^ 2 * (Complex.exp (θ * Complex.I) * Complex.exp (-(θ * Complex.I))) +
              z * (Complex.exp (θ * Complex.I) + Complex.exp (-(θ * Complex.I))) := by ring
        _ = 1 + z ^ 2 + z * (Complex.exp (θ * Complex.I) + Complex.exp (-(θ * Complex.I))) := by
              rw [hinv_exp, mul_one]
    rw [h1]
    field_simp [hz]
    ring
  have hneg : -(θ * Complex.I) = (-θ) * Complex.I := by ring
  rw [hexp_expand, hz_sum, Complex.cos, hneg]
  ring

private lemma cosineRootList_rbm {n : ℕ} (S : Finset (Fin n)) (φ : ℂ) :
    ∀ L : List ℂ,
      ∃ rbm : BinaryRBM n (2 * L.length),
        ∀ v : Fin n → Fin 2,
          rbm.eval v = (L.map fun α => Complex.cos (φ * ∑ i ∈ S, bitVal (v i)) - α).prod
  | [] => ⟨BinaryRBM.one n, fun v => by simp⟩
  | α :: rest => by
    rcases cosineRootList_rbm S φ rest with ⟨rbmRest, hRest⟩
    rcases cosineLinearFactor_rbm S φ α with ⟨rbmα, hα⟩
    have hm : 2 * rest.length + 2 = 2 * (α :: rest).length := by simp; omega
    rw [← hm]
    refine ⟨rbmRest.mul rbmα, fun v => ?_⟩
    rw [BinaryRBM.eval_mul, hRest v, hα v, List.map_cons, List.prod_cons, mul_comm]

/-- Every nonzero complex polynomial evaluated at `cos(φ ∑_{i ∈ S} v_i)` is
realized identically by a binary RBM with `2 * P.roots.card` hidden units. -/
theorem cosinePoly_rbm {n : ℕ} (S : Finset (Fin n)) (φ : ℂ) (P : ℂ[X]) (hP : P ≠ 0) :
    ∃ rbm : BinaryRBM n (2 * P.roots.card),
      ∀ v : Fin n → Fin 2,
        rbm.eval v = P.eval (Complex.cos (φ * ∑ i ∈ S, bitVal (v i))) := by
  let L : List ℂ := P.roots.toList
  have hlen : L.length = P.roots.card := Multiset.length_toList P.roots
  rcases cosineRootList_rbm S φ L with ⟨rbmL, hL⟩
  have hlc : P.leadingCoeff ≠ 0 := Polynomial.leadingCoeff_ne_zero.mpr hP
  have hm : 0 + 2 * L.length = 2 * P.roots.card := by omega
  rw [← hm]
  refine ⟨(constBinaryRBM n P.leadingCoeff).mul rbmL, fun v => ?_⟩
  rw [BinaryRBM.eval_mul, constBinaryRBM_eval n hlc, hL v]
  have hsplit := (IsAlgClosed.splits P).eval_eq_prod_roots
    (Complex.cos (φ * ∑ i ∈ S, bitVal (v i)))
  rw [hsplit]
  congr 1
  have hcoe : (L : Multiset ℂ) = P.roots := Multiset.coe_toList P.roots
  rw [← hcoe, Multiset.map_coe, Multiset.prod_coe]

/-- The Hamming weight `∑_{i ∈ S} v_i` of a configuration on a subset `S ⊆ Fin n`,
valued in `Fin (S.card + 1)`. -/
def bitSumFin {n : ℕ} (S : Finset (Fin n)) (v : Fin n → Fin 2) : Fin (S.card + 1) :=
  ⟨∑ i ∈ S, (v i).val, by
    have hle : (∑ i ∈ S, (v i).val) ≤ ∑ _i ∈ S, 1 :=
      Finset.sum_le_sum fun i _ => Nat.le_of_lt_succ (v i).2
    simpa using Nat.lt_succ_of_le hle⟩

private lemma bitSum_cast {n : ℕ} (S : Finset (Fin n)) (v : Fin n → Fin 2) :
    (∑ i ∈ S, bitVal (v i)) = ((bitSumFin S v).val : ℂ) := by
  unfold bitSumFin bitVal
  simp only [Nat.cast_sum]

/-- **Master symmetric-function RBM theorem**: every nonzero symmetric function
`f(∑_{i ∈ S} v_i)` on a `k`-qubit subset `S` is realized identically by a binary
RBM with at most `2 * S.card` hidden units. -/
theorem symmetricFunction_rbm_of_ne_zero {n : ℕ} (S : Finset (Fin n))
    (f : Fin (S.card + 1) → ℂ) (hne : ∃ r : Fin (S.card + 1), f r ≠ 0) :
    ∃ (m : ℕ) (rbm : BinaryRBM n m),
      m ≤ 2 * S.card ∧ ∀ v : Fin n → Fin 2, rbm.eval v = f (bitSumFin S v) := by
  let φReal : ℝ := Real.pi / ((S.card + 1 : ℕ) : ℝ)
  let nodes : Fin (S.card + 1) → ℂ := fun r => (Real.cos (φReal * (r.val : ℝ)) : ℂ)
  have hnodes_inj : Set.InjOn nodes (Finset.univ : Finset (Fin (S.card + 1))) := by
    intro r₁ _ r₂ _ heq
    have hcos : Real.cos (φReal * (r₁.val : ℝ)) = Real.cos (φReal * (r₂.val : ℝ)) :=
      Complex.ofReal_injective heq
    have hmem : ∀ r : Fin (S.card + 1), φReal * (r.val : ℝ) ∈ Set.Icc 0 Real.pi := by
      intro r
      have hkpos : (0 : ℝ) < ((S.card + 1 : ℕ) : ℝ) := Nat.cast_pos.mpr (Nat.succ_pos S.card)
      have hφpos : 0 < φReal := div_pos Real.pi_pos hkpos
      refine ⟨mul_nonneg (le_of_lt hφpos) (Nat.cast_nonneg r.val), ?_⟩
      have hrle : (r.val : ℝ) ≤ ((S.card + 1 : ℕ) : ℝ) := Nat.cast_le.mpr (le_of_lt r.2)
      calc
        φReal * (r.val : ℝ) ≤ φReal * ((S.card + 1 : ℕ) : ℝ) :=
          mul_le_mul_of_nonneg_left hrle (le_of_lt hφpos)
        _ = Real.pi := div_mul_cancel₀ Real.pi (ne_of_gt hkpos)
    have hval_eq : φReal * (r₁.val : ℝ) = φReal * (r₂.val : ℝ) :=
      Real.strictAntiOn_cos.injOn (hmem r₁) (hmem r₂) hcos
    have hφne : φReal ≠ 0 :=
      ne_of_gt (div_pos Real.pi_pos (Nat.cast_pos.mpr (Nat.succ_pos S.card)))
    exact Fin.ext (Nat.cast_injective (mul_left_cancel₀ hφne hval_eq))
  let P : ℂ[X] := Lagrange.interpolate (Finset.univ : Finset (Fin (S.card + 1))) nodes f
  have hP_eval : ∀ r : Fin (S.card + 1), P.eval (nodes r) = f r := fun r =>
    Lagrange.eval_interpolate_at_node f hnodes_inj (Finset.mem_univ r)
  have hP_ne : P ≠ 0 := by
    rcases hne with ⟨r, hr⟩
    intro h0
    have hr0 := hP_eval r
    rw [h0, Polynomial.eval_zero] at hr0
    exact hr hr0.symm
  have hP_deg : P.natDegree ≤ S.card := by
    have hlt := Lagrange.degree_interpolate_lt f hnodes_inj
    rw [Polynomial.degree_eq_natDegree hP_ne, Finset.card_univ, Fintype.card_fin] at hlt
    exact Nat.le_of_lt_succ (WithBot.coe_lt_coe.mp hlt)
  have hroots_le : 2 * P.roots.card ≤ 2 * S.card :=
    Nat.mul_le_mul_left 2 (le_trans (Polynomial.card_roots' P) hP_deg)
  rcases cosinePoly_rbm S (φReal : ℂ) P hP_ne with ⟨rbm, hrbm⟩
  refine ⟨2 * P.roots.card, rbm, hroots_le, fun v => ?_⟩
  rw [hrbm v, bitSum_cast]
  have hcos_eq : Complex.cos ((φReal : ℂ) * ((bitSumFin S v).val : ℂ)) =
      nodes (bitSumFin S v) := by
    dsimp [nodes]
    rw [← Complex.ofReal_natCast, ← Complex.ofReal_mul, Complex.ofReal_cos]
  rw [hcos_eq, hP_eval]

/-- Arbitrary symmetric function `f(∑_{i ∈ S} v_i)` on a `k`-qubit subset `S`
(including the zero function) is realized identically by a binary RBM with at
most `2 * S.card + 1` hidden units. -/
theorem symmetricFunction_rbm {n : ℕ} (S : Finset (Fin n)) (f : Fin (S.card + 1) → ℂ) :
    ∃ (m : ℕ) (rbm : BinaryRBM n m),
      m ≤ 2 * S.card + 1 ∧ ∀ v : Fin n → Fin 2, rbm.eval v = f (bitSumFin S v) := by
  by_cases hne : ∃ r : Fin (S.card + 1), f r ≠ 0
  · rcases symmetricFunction_rbm_of_ne_zero S f hne with ⟨m, rbm, hm, heval⟩
    exact ⟨m, rbm, Nat.le_succ_of_le hm, heval⟩
  · push Not at hne
    refine ⟨1, zeroBinaryRBM n, by omega, fun v => ?_⟩
    rw [zeroBinaryRBM_eval, hne (bitSumFin S v)]

/-! ### General `k`-body hyperedges, hypergraph states, and Hamming-weight constraints -/

private lemma bitSum_eq_card_iff {n : ℕ} (S : Finset (Fin n)) (v : Fin n → Fin 2) :
    (bitSumFin S v).val = S.card ↔ ∀ i ∈ S, v i = 1 := by
  unfold bitSumFin
  dsimp only
  constructor
  · intro hsum i hi
    by_contra hne
    have hvi : (v i).val = 0 := by
      generalize h : v i = x at hne ⊢
      fin_cases x <;> simp_all
    have hlt : (∑ j ∈ S, (v j).val) < ∑ _j ∈ S, 1 := by
      refine Finset.sum_lt_sum (fun j _ => Nat.le_of_lt_succ (v j).2) ⟨i, hi, by omega⟩
    simp only [Finset.sum_const, smul_eq_mul, mul_one] at hlt
    omega
  · intro hall
    have h1 : ∀ i ∈ S, (v i).val = 1 := fun i hi => by rw [hall i hi]; rfl
    rw [Finset.sum_congr rfl h1]
    simp

/-- **General `k`-body hyperedge RBM gadget** (Lu, Gao & Duan 2019, Appendix A,
with corrected injective cosine nodes from `lgd19_hypergraph_lagrange_formula`):
for every subset `S ⊆ Fin n`, the hyperedge phase `(-1)^{∏_{i ∈ S} v_i}` is
realized identically by a binary RBM with at most `2 * S.card` hidden units. -/
theorem hyperedgeK_rbm {n : ℕ} (S : Finset (Fin n)) :
    ∃ (m : ℕ) (rbm : BinaryRBM n m),
      m ≤ 2 * S.card ∧
        ∀ v : Fin n → Fin 2, rbm.eval v = if ∀ i ∈ S, v i = 1 then (-1 : ℂ) else 1 := by
  let f : Fin (S.card + 1) → ℂ := fun r => if r.val = S.card then -1 else 1
  have hne : ∃ r : Fin (S.card + 1), f r ≠ 0 :=
    ⟨⟨S.card, Nat.lt_succ_self _⟩, by simp [f]⟩
  rcases symmetricFunction_rbm_of_ne_zero S f hne with ⟨m, rbm, hm, heval⟩
  refine ⟨m, rbm, hm, fun v => ?_⟩
  rw [heval v]
  simp only [f, bitSum_eq_card_iff]

/-- Wavefunction of a general (possibly non-uniform) hypergraph state on `n` qubits:
`Ψ_H(v) = ∏_{S ∈ E} (-1)^{∏_{i ∈ S} v_i}`. -/
def hypergraphWavefunction {n : ℕ} (edges : List (Finset (Fin n))) (v : Fin n → Fin 2) : ℂ :=
  (edges.map fun S => if ∀ i ∈ S, v i = 1 then (-1 : ℂ) else 1).prod

/-- **General hypergraph state RBM theorem** (Lu, Gao & Duan 2019): every
hypergraph state with hyperedge list `E` is realized identically by a binary RBM
with at most `2 * ∑_{S ∈ E} |S|` hidden units. -/
theorem hypergraphState_rbm {n : ℕ} :
    ∀ edges : List (Finset (Fin n)),
      ∃ (m : ℕ) (rbm : BinaryRBM n m),
        m ≤ 2 * (edges.map Finset.card).sum ∧
          ∀ v : Fin n → Fin 2, rbm.eval v = hypergraphWavefunction edges v
  | [] => ⟨0, BinaryRBM.one n, by simp, fun v => by simp [hypergraphWavefunction]⟩
  | S :: rest => by
    rcases hyperedgeK_rbm S with ⟨mS, rbmS, hmS, hS⟩
    rcases hypergraphState_rbm rest with ⟨mR, rbmR, hmR, hR⟩
    refine ⟨mS + mR, rbmS.mul rbmR, ?_, fun v => ?_⟩
    · simp only [List.map_cons, List.sum_cons]
      omega
    · rw [BinaryRBM.eval_mul, hS v, hR v]
      simp [hypergraphWavefunction]

/-- **Exact Hamming-weight projector RBM**: for any subset `S ⊆ Fin n` and any
target weight `w ≤ |S|`, the indicator `1_{∑_{i ∈ S} v_i = w}` is realized
identically by a binary RBM with at most `2 * S.card` hidden units. -/
theorem fixedHammingWeight_rbm {n : ℕ} (S : Finset (Fin n)) (w : ℕ) (hw : w ≤ S.card) :
    ∃ (m : ℕ) (rbm : BinaryRBM n m),
      m ≤ 2 * S.card ∧
        ∀ v : Fin n → Fin 2, rbm.eval v = if (∑ i ∈ S, (v i).val) = w then 1 else 0 := by
  let f : Fin (S.card + 1) → ℂ := fun r => if r.val = w then 1 else 0
  have hne : ∃ r : Fin (S.card + 1), f r ≠ 0 :=
    ⟨⟨w, Nat.lt_succ_of_le hw⟩, by simp [f]⟩
  rcases symmetricFunction_rbm_of_ne_zero S f hne with ⟨m, rbm, hm, heval⟩
  refine ⟨m, rbm, hm, fun v => ?_⟩
  rw [heval v]
  rfl

/-! ### 2D CZX plaquette state and 1D AKLT spin-1 ground state (Lu, Gao & Duan 2019, Sec. V) -/

/-- The 4-qubit GHZ plaquette wavefunction `|0000⟩ + |1111⟩` building block of
the 2D CZX symmetry-protected topological ground state. -/
def czxPlaquetteWavefunction (v : Fin 4 → Fin 2) : ℂ :=
  if v 0 = v 1 ∧ v 1 = v 2 ∧ v 2 = v 3 then 1 else 0

/-- Exact `3`-hidden-unit binary RBM realizing a single 4-qubit CZX plaquette
GHZ state `|0000⟩ + |1111⟩`. -/
theorem czxSinglePlaquette_rbm {n : ℕ} (a b c d : Fin n) (hab : a ≠ b) (hbc : b ≠ c)
    (hcd : c ≠ d) :
    ∃ rbm : BinaryRBM n 3,
      ∀ v : Fin n → Fin 2, rbm.eval v = czxPlaquetteWavefunction ![v a, v b, v c, v d] := by
  let pairParity (x y : Fin n) : BinaryRBM n 1 :=
    parityConstraintRBM 0 (fun i => if i = x ∨ i = y then 1 else 0)
  have hpair : ∀ (x y : Fin n) (_hxy : x ≠ y) (v : Fin n → Fin 2),
      (pairParity x y).eval v = if v x = v y then 1 else 0 := by
    intro x y hxy v
    rw [parityConstraintRBM_eval]
    have hsum :
        (∑ i : Fin n, ((if i = x ∨ i = y then (1 : Fin 2) else 0) : Fin 2).val * (v i).val) =
        (v x).val + (v y).val := by
      have hsplit : ∀ i : Fin n,
          ((if i = x ∨ i = y then (1 : Fin 2) else 0) : Fin 2).val * (v i).val =
            (if i = x then (v i).val else 0) + (if i = y then (v i).val else 0) := by
        intro i
        by_cases hix : i = x
        · subst hix; simp [hxy]
        · by_cases hiy : i = y
          · subst hiy; simp [hix]
          · simp [hix, hiy]
      simp_rw [hsplit, Finset.sum_add_distrib]
      simp
    simp only [Fin.val_zero, zero_add]
    rw [hsum]
    unfold parityIndicator
    generalize hx : v x = a₀; generalize hy : v y = b₀
    fin_cases a₀ <;> fin_cases b₀ <;> simp
  refine ⟨((pairParity a b).mul (pairParity b c)).mul (pairParity c d), fun v => ?_⟩
  rw [BinaryRBM.eval_mul, BinaryRBM.eval_mul, hpair a b hab v, hpair b c hbc v, hpair c d hcd v]
  unfold czxPlaquetteWavefunction
  simp only [Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.cons_val]
  by_cases h1 : v a = v b <;> by_cases h2 : v b = v c <;> by_cases h3 : v c = v d <;>
    simp [h1, h2, h3]

/-- **2D CZX ground state RBM** (Lu, Gao & Duan 2019, Section V): a tensor product
of `P` disjoint 4-qubit CZX plaquette GHZ states on `4 * P` qubits is realized
identically by a binary RBM with `3 * P` hidden units (`3` per plaquette). -/
theorem czxPlaquette_rbm (P : ℕ) :
    ∃ rbm : BinaryRBM (4 * P) (3 * P),
      ∀ v : Fin (4 * P) → Fin 2,
        rbm.eval v = ∏ p : Fin P,
          czxPlaquetteWavefunction
            ![v ⟨4 * p.val, by omega⟩, v ⟨4 * p.val + 1, by omega⟩,
              v ⟨4 * p.val + 2, by omega⟩, v ⟨4 * p.val + 3, by omega⟩] := by
  have haux : ∀ m : ℕ, (hm : m ≤ P) →
      ∃ rbm : BinaryRBM (4 * P) (3 * m),
        ∀ v : Fin (4 * P) → Fin 2,
          rbm.eval v = ∏ p : Fin m,
            czxPlaquetteWavefunction
              ![v ⟨4 * p.val, by omega⟩, v ⟨4 * p.val + 1, by omega⟩,
                v ⟨4 * p.val + 2, by omega⟩, v ⟨4 * p.val + 3, by omega⟩] := by
    intro m
    induction m with
    | zero => intro _; exact ⟨BinaryRBM.one (4 * P), fun v => by simp⟩
    | succ m ih =>
      intro hm
      rcases ih (Nat.le_of_succ_le hm) with ⟨rbmRest, hRest⟩
      let a : Fin (4 * P) := ⟨4 * m, by omega⟩
      let b : Fin (4 * P) := ⟨4 * m + 1, by omega⟩
      let c : Fin (4 * P) := ⟨4 * m + 2, by omega⟩
      let d : Fin (4 * P) := ⟨4 * m + 3, by omega⟩
      have hab : a ≠ b := fun h => by have := congrArg Fin.val h; dsimp [a, b] at this; omega
      have hbc : b ≠ c := fun h => by have := congrArg Fin.val h; dsimp [b, c] at this; omega
      have hcd : c ≠ d := fun h => by have := congrArg Fin.val h; dsimp [c, d] at this; omega
      rcases czxSinglePlaquette_rbm a b c d hab hbc hcd with ⟨rbmP, hP⟩
      have hmul_dim : 3 * m + 3 = 3 * (m + 1) := by omega
      rw [← hmul_dim]
      refine ⟨rbmRest.mul rbmP, fun v => ?_⟩
      rw [BinaryRBM.eval_mul, hRest v, hP v, Fin.prod_univ_castSucc]
      rfl
  exact haux P le_rfl

/-! ### 1D spin-1 AKLT ground state (`TNLean.MPS.Tensor.Defs` + `SpinCover.pauli`) -/

/-- The bond-dimension-2 spin-1 AKLT MPS tensor `A_{-1} = X, A_0 = Y, A_{+1} = Z`
built directly from `SpinCover.pauli` in QICLean and `MPSTensor` in TNLean. -/
noncomputable def akltMPTensor : MPSTensor 3 2 :=
  fun s => SpinCover.pauli s

private def akltXBit (s : Fin 3) : ZMod 2 := if s = 2 then 0 else 1
private def akltZBit (s : Fin 3) : ZMod 2 := if s = 0 then 0 else 1
private def akltYCount (s : Fin 3) : ZMod 4 := if s = 1 then 1 else 0

private noncomputable def pauliXZ (a b : ZMod 2) : Matrix (Fin 2) (Fin 2) ℂ :=
  (if a = 0 then (1 : Matrix (Fin 2) (Fin 2) ℂ) else SpinCover.pauli 0) *
  (if b = 0 then (1 : Matrix (Fin 2) (Fin 2) ℂ) else SpinCover.pauli 2)

private lemma aklt_pauli_step (s : Fin 3) (a b : ZMod 2) :
    akltMPTensor s * pauliXZ a b =
      powI (akltYCount s + twoMul (akltZBit s * a)) •
        pauliXZ (akltXBit s + a) (akltZBit s + b) := by
  have hv1 : (1 : ZMod 4).val = 1 := rfl
  have hv2 : (2 : ZMod 4).val = 2 := rfl
  have hv3 : (3 : ZMod 4).val = 3 := rfl
  have h12 : (1 : ZMod 4) + 2 = 3 := rfl
  fin_cases s <;> rcases zmod2_cases a with rfl | rfl <;> rcases zmod2_cases b with rfl | rfl <;>
    (ext i j; fin_cases i <;> fin_cases j <;>
      simp [akltMPTensor, pauliXZ, akltXBit, akltZBit, akltYCount, powI, twoMul,
        zmod2_add_self, hv1, hv2, hv3, h12, SpinCover.pauli, Matrix.mul_apply, Fin.sum_univ_two])

private lemma trace_pauliXZ (a b : ZMod 2) :
    Matrix.trace (pauliXZ a b) = if a = 0 ∧ b = 0 then 2 else 0 := by
  rcases zmod2_cases a with rfl | rfl <;> rcases zmod2_cases b with rfl | rfl <;>
    (simp [pauliXZ, SpinCover.pauli, Matrix.trace, Matrix.diag, Matrix.mul_apply,
      Fin.sum_univ_two]; try norm_num)

private lemma evalWord_aklt_list :
    ∀ L : List (Fin 3),
      ∃ (ph : ZMod 4),
        Kraus.evalWord akltMPTensor L =
          powI ph • pauliXZ (L.map akltXBit).sum (L.map akltZBit).sum ∧
        ph = (L.map akltYCount).sum +
          twoMul (∑ p : Fin L.length, ∑ q : Fin L.length with p < q,
            akltZBit (L.get p) * akltXBit (L.get q))
  | [] => ⟨0, by simp [Kraus.evalWord, pauliXZ, powI], by simp [twoMul]⟩
  | s :: rest => by
    rcases evalWord_aklt_list rest with ⟨phR, hwordR, hphR⟩
    let ph := akltYCount s + twoMul (akltZBit s * (rest.map akltXBit).sum) + phR
    refine ⟨ph, ?_, ?_⟩
    · simp only [Kraus.evalWord, hwordR, Matrix.mul_smul, aklt_pauli_step, smul_smul,
        List.map_cons, List.sum_cons, ph]
      rw [← powI_add, add_comm phR]
    · simp only [ph, hphR, List.map_cons, List.sum_cons]
      have hsum_x : (rest.map akltXBit).sum = ∑ q : Fin rest.length, akltXBit (rest.get q) := by
        rw [← List.sum_ofFn (f := fun q : Fin rest.length => akltXBit (rest.get q))]
        congr 1
        refine List.ext_get (by simp) fun i hi₁ hi₂ => by simp
      have hquad :
          (∑ p : Fin (s :: rest).length, ∑ q : Fin (s :: rest).length with p < q,
            akltZBit ((s :: rest).get p) * akltXBit ((s :: rest).get q)) =
          akltZBit s * (rest.map akltXBit).sum +
          ∑ p : Fin rest.length, ∑ q : Fin rest.length with p < q,
            akltZBit (rest.get p) * akltXBit (rest.get q) := by
        dsimp only [List.length_cons]
        rw [Fin.sum_univ_succ]
        congr 1
        · simp only [Finset.sum_filter]
          rw [Fin.sum_univ_succ, hsum_x, Finset.mul_sum]
          have h0 : ¬ ((0 : Fin (rest.length + 1)) < 0) := lt_irrefl _
          simp only [h0, ↓reduceIte, zero_add]
          refine Finset.sum_congr rfl fun q _ => ?_
          have hpos : (0 : Fin (rest.length + 1)) < q.succ := Fin.succ_pos q
          simp [hpos]
        · refine Finset.sum_congr rfl fun p _ => ?_
          simp only [Finset.sum_filter]
          rw [Fin.sum_univ_succ]
          have h0 : ¬ (p.succ < 0) := Fin.not_lt_zero p.succ
          simp only [h0, ↓reduceIte, zero_add]
          refine Finset.sum_congr rfl fun q _ => ?_
          simp [Fin.succ_lt_succ_iff]
      rw [hquad, twoMul_add]
      ring

/-- Closed-form Pauli-phase formula for the periodic 1D AKLT MPS amplitude
`akltMPTensor.mpv` on `N` spin-1 sites. -/
theorem akltMPTensor_mpv_formula {N : ℕ} (w : Fin N → Fin 3) :
    MPTensor.mpv akltMPTensor w =
      2 * powI ((∑ r : Fin N, akltYCount (w r)) +
        twoMul (∑ r : Fin N, ∑ s : Fin N with r < s, akltZBit (w r) * akltXBit (w s))) *
      (if (∑ r : Fin N, akltXBit (w r)) = 0 then 1 else 0) *
      (if (∑ r : Fin N, akltZBit (w r)) = 0 then 1 else 0) := by
  unfold MPTensor.mpv MPTensor.coeff
  rcases evalWord_aklt_list (List.ofFn w) with ⟨ph, hword, hph⟩
  rw [hword, Matrix.trace_smul, smul_eq_mul, trace_pauliXZ]
  have hx : ((List.ofFn w).map akltXBit).sum = ∑ r : Fin N, akltXBit (w r) := by
    rw [List.map_ofFn, List.sum_ofFn]; rfl
  have hz : ((List.ofFn w).map akltZBit).sum = ∑ r : Fin N, akltZBit (w r) := by
    rw [List.map_ofFn, List.sum_ofFn]; rfl
  have hy : ((List.ofFn w).map akltYCount).sum = ∑ r : Fin N, akltYCount (w r) := by
    rw [List.map_ofFn, List.sum_ofFn]; rfl
  have hlen : (List.ofFn w).length = N := List.length_ofFn
  have hq :
      (∑ p : Fin (List.ofFn w).length, ∑ q : Fin (List.ofFn w).length with p < q,
        akltZBit ((List.ofFn w).get p) * akltXBit ((List.ofFn w).get q)) =
      ∑ r : Fin N, ∑ s : Fin N with r < s, akltZBit (w r) * akltXBit (w s) := by
    let e : Fin (List.ofFn w).length ≃ Fin N := finCongr hlen
    rw [← Fintype.sum_equiv e _ _ (fun _ => rfl)]
    refine Finset.sum_congr rfl fun p _ => ?_
    simp only [Finset.sum_filter]
    rw [← Fintype.sum_equiv e _ _ (fun _ => rfl)]
    refine Finset.sum_congr rfl fun q _ => ?_
    have hlt : (p < q) ↔ (e p < e q) := Iff.rfl
    have hget : ∀ r : Fin (List.ofFn w).length, (List.ofFn w).get r = w (e r) := fun r => by
      simp [e]; rfl
    simp only [hlt, hget p, hget q]
  rw [hx, hz]
  rw [hph, hy, hq]
  by_cases h1 : (∑ r : Fin N, akltXBit (w r)) = 0 <;>
    by_cases h2 : (∑ r : Fin N, akltZBit (w r)) = 0 <;>
    simp [h1, h2, mul_comm]

/-- Unary decoding of a 3-qubit spin-1 block `(x, y, z)` into `Fin 3`:
`(1,0,0) ↦ 0 (X)`, `(0,1,0) ↦ 1 (Y)`, `(0,0,1) ↦ 2 (Z)`. -/
def unaryDecodeBlock (x y _z : Fin 2) : Fin 3 :=
  if x = 1 then 0 else if y = 1 then 1 else 2

/-- Unary-encoded periodic 1D AKLT ground state on `3 * N` qubits: equals
`akltMPTensor.mpv` on valid unary configurations (`x_r + y_r + z_r = 1` at every
site `r`) and `0` outside the unary spin-1 subspace (Lu, Gao & Duan 2019, Sec. V). -/
noncomputable def akltUnaryWavefunction (N : ℕ) (v : Fin (3 * N) → Fin 2) : ℂ :=
  if ∀ r : Fin N,
      (v ⟨3 * r.val, by omega⟩).val + (v ⟨3 * r.val + 1, by omega⟩).val +
        (v ⟨3 * r.val + 2, by omega⟩).val = 1 then
    MPTensor.mpv akltMPTensor (fun r : Fin N =>
      unaryDecodeBlock (v ⟨3 * r.val, by omega⟩) (v ⟨3 * r.val + 1, by omega⟩)
        (v ⟨3 * r.val + 2, by omega⟩))
  else 0

private lemma unary_block_bits (x y z : Fin 2) (h1 : x.val + y.val + z.val = 1) :
    akltYCount (unaryDecodeBlock x y z) = bit4 y ∧
    akltXBit (unaryDecodeBlock x y z) = bit2 x + bit2 y ∧
    akltZBit (unaryDecodeBlock x y z) = bit2 y + bit2 z := by
  fin_cases x <;> fin_cases y <;> fin_cases z <;>
    simp_all [unaryDecodeBlock, akltYCount, akltXBit, akltZBit, bit2, bit4]

private def embedThreeSiteBinaryRBM {n m : ℕ} (a b c : Fin n) (rbm : BinaryRBM 3 m) :
    BinaryRBM n m where
  scale := rbm.scale
  visBias := fun i =>
    if i = a then rbm.visBias 0 else if i = b then rbm.visBias 1 else
      if i = c then rbm.visBias 2 else 0
  hidBias := rbm.hidBias
  weights := fun j i =>
    if i = a then rbm.weights j 0 else if i = b then rbm.weights j 1 else
      if i = c then rbm.weights j 2 else 0

private lemma embedThreeSiteBinaryRBM_eval {n m : ℕ} {a b c : Fin n}
    (hab : a ≠ b) (hbc : b ≠ c) (hac : a ≠ c) (rbm : BinaryRBM 3 m) (v : Fin n → Fin 2) :
    (embedThreeSiteBinaryRBM a b c rbm).eval v = rbm.eval ![v a, v b, v c] := by
  have hsum : ∀ (c₀ c₁ c₂ : ℂ),
      (∑ i : Fin n,
        (if i = a then c₀ else if i = b then c₁ else if i = c then c₂ else 0) * bitVal (v i)) =
      c₀ * bitVal (v a) + c₁ * bitVal (v b) + c₂ * bitVal (v c) := by
    intro c₀ c₁ c₂
    have hsplit : ∀ i : Fin n,
        (if i = a then c₀ else if i = b then c₁ else if i = c then c₂ else 0) * bitVal (v i) =
          (if i = a then c₀ * bitVal (v i) else 0) +
          (if i = b then c₁ * bitVal (v i) else 0) +
          (if i = c then c₂ * bitVal (v i) else 0) := by
      intro i
      by_cases hia : i = a
      · subst hia; simp [hab, hac]
      · by_cases hib : i = b
        · subst hib; simp [hia, hbc]
        · by_cases hic : i = c
          · subst hic; simp [hia, hib]
          · simp [hia, hib, hic]
    simp_rw [hsplit, Finset.sum_add_distrib]
    simp
  rw [BinaryRBM.eval_eq_prod, BinaryRBM.eval_eq_prod]
  have hvis : (embedThreeSiteBinaryRBM a b c rbm).scale +
        ∑ i : Fin n, (embedThreeSiteBinaryRBM a b c rbm).visBias i * bitVal (v i) =
      rbm.scale + ∑ k : Fin 3, rbm.visBias k * bitVal (![v a, v b, v c] k) := by
    simp only [embedThreeSiteBinaryRBM, Fin.sum_univ_three, Matrix.cons_val_zero,
      Matrix.cons_val_one, Matrix.cons_val]
    rw [hsum]
  rw [hvis]
  congr 1
  refine Finset.prod_congr rfl fun j _ => ?_
  congr 2
  simp only [BinaryRBM.theta, embedThreeSiteBinaryRBM, Fin.sum_univ_three, Matrix.cons_val_zero,
    Matrix.cons_val_one, Matrix.cons_val]
  rw [hsum]

private lemma aklt_unary_projector_rbm (N : ℕ) :
    ∃ rbm : BinaryRBM (3 * N) (2 * N),
      ∀ v : Fin (3 * N) → Fin 2,
        rbm.eval v = if ∀ r : Fin N,
          (v ⟨3 * r.val, by omega⟩).val + (v ⟨3 * r.val + 1, by omega⟩).val +
            (v ⟨3 * r.val + 2, by omega⟩).val = 1 then 1 else 0 := by
  rcases wStateUnary_rbm with ⟨rbmW3, hW3⟩
  have haux : ∀ m : ℕ, (hm : m ≤ N) →
      ∃ rbm : BinaryRBM (3 * N) (2 * m),
        ∀ v : Fin (3 * N) → Fin 2,
          rbm.eval v = if ∀ r : Fin m,
            (v ⟨3 * r.val, by omega⟩).val + (v ⟨3 * r.val + 1, by omega⟩).val +
              (v ⟨3 * r.val + 2, by omega⟩).val = 1 then 1 else 0 := by
    intro m
    induction m with
    | zero =>
      intro _
      refine ⟨BinaryRBM.one (3 * N), fun v => ?_⟩
      simp
    | succ m ih =>
      intro hm
      rcases ih (Nat.le_of_succ_le hm) with ⟨rbmRest, hRest⟩
      let a : Fin (3 * N) := ⟨3 * m, by omega⟩
      let b : Fin (3 * N) := ⟨3 * m + 1, by omega⟩
      let c : Fin (3 * N) := ⟨3 * m + 2, by omega⟩
      have hab : a ≠ b := fun h => by have := congrArg Fin.val h; dsimp [a, b] at this; omega
      have hbc : b ≠ c := fun h => by have := congrArg Fin.val h; dsimp [b, c] at this; omega
      have hac : a ≠ c := fun h => by have := congrArg Fin.val h; dsimp [a, c] at this; omega
      let rbmW := embedThreeSiteBinaryRBM a b c rbmW3
      have hW : ∀ v : Fin (3 * N) → Fin 2,
          rbmW.eval v = if (v a).val + (v b).val + (v c).val = 1 then 1 else 0 := fun v => by
        rw [embedThreeSiteBinaryRBM_eval hab hbc hac, hW3]
        rfl
      have hdim : 2 * m + 2 = 2 * (m + 1) := by omega
      rw [← hdim]
      refine ⟨rbmRest.mul rbmW, fun v => ?_⟩
      rw [BinaryRBM.eval_mul, hRest v, hW v]
      by_cases hall : ∀ r : Fin m,
          (v ⟨3 * r.val, by omega⟩).val + (v ⟨3 * r.val + 1, by omega⟩).val +
            (v ⟨3 * r.val + 2, by omega⟩).val = 1
      · by_cases hlast : (v a).val + (v b).val + (v c).val = 1
        · have hall' : ∀ r : Fin (m + 1),
              (v ⟨3 * r.val, by omega⟩).val + (v ⟨3 * r.val + 1, by omega⟩).val +
                (v ⟨3 * r.val + 2, by omega⟩).val = 1 := by
            intro r
            refine Fin.lastCases ?_ (fun r₀ => hall r₀) r
            simpa [a, b, c] using hlast
          simp [hall, hlast, hall']
        · have hnot : ¬ ∀ r : Fin (m + 1),
              (v ⟨3 * r.val, by omega⟩).val + (v ⟨3 * r.val + 1, by omega⟩).val +
                (v ⟨3 * r.val + 2, by omega⟩).val = 1 := fun h =>
            hlast (by simpa [a, b, c] using h (Fin.last m))
          simp [hall, hlast, hnot]
      · have hnot : ¬ ∀ r : Fin (m + 1),
            (v ⟨3 * r.val, by omega⟩).val + (v ⟨3 * r.val + 1, by omega⟩).val +
              (v ⟨3 * r.val + 2, by omega⟩).val = 1 := fun h =>
          hall (fun r => h r.castSucc)
        simp [hall, hnot]
  exact haux N le_rfl

/-- **Exact RBM representation of the 1D spin-1 AKLT ground state** (Lu, Gao &
Duan 2019, Section V): in unary encoding on `3 * N` qubits, the periodic AKLT
MPS wavefunction `akltMPTensor.mpv` is realized identically by a binary RBM with
at most `(3 * N).choose 2 + 2 * N + 2` hidden units. -/
theorem akltUnary_rbm (N : ℕ) :
    ∃ (m : ℕ) (rbm : BinaryRBM (3 * N) m),
      m ≤ (3 * N).choose 2 + 2 * N + 2 ∧
        ∀ v : Fin (3 * N) → Fin 2, rbm.eval v = akltUnaryWavefunction N v := by
  let pcX : ParityConstraint (3 * N) :=
    { const := 0, coeff := fun i => if i.val % 3 = 0 ∨ i.val % 3 = 1 then 1 else 0 }
  let pcZ : ParityConstraint (3 * N) :=
    { const := 0, coeff := fun i => if i.val % 3 = 1 ∨ i.val % 3 = 2 then 1 else 0 }
  let qnf : QuadraticNormalForm (3 * N) :=
    { scale := 2
      scale_ne_zero := by norm_num
      lin := fun i => if i.val % 3 = 1 then 1 else 0
      quad := fun i j =>
        if i.val / 3 < j.val / 3 ∧
            (i.val % 3 = 1 ∨ i.val % 3 = 2) ∧ (j.val % 3 = 0 ∨ j.val % 3 = 1)
        then 1 else 0
      constraints := [pcX, pcZ] }
  rcases aklt_unary_projector_rbm N with ⟨rbmUnary, hUnary⟩
  refine ⟨(0 + (activePairs qnf.quad).length + qnf.constraints.length) + 2 * N,
    qnf.toRBM.mul rbmUnary, ?_, fun v => ?_⟩
  · have hlen := activePairs_length_le qnf.quad
    have hcs : qnf.constraints.length = 2 := rfl
    omega
  · rw [BinaryRBM.eval_mul, qnf.toRBM_eval, hUnary v]
    unfold akltUnaryWavefunction
    by_cases hvalid : ∀ r : Fin N,
        (v ⟨3 * r.val, by omega⟩).val + (v ⟨3 * r.val + 1, by omega⟩).val +
          (v ⟨3 * r.val + 2, by omega⟩).val = 1
    · rw [ite_eq_left hvalid, ite_eq_left hvalid, mul_one]
      set w : Fin N → Fin 3 := fun r =>
        unaryDecodeBlock (v ⟨3 * r.val, by omega⟩) (v ⟨3 * r.val + 1, by omega⟩)
          (v ⟨3 * r.val + 2, by omega⟩)
      rw [akltMPTensor_mpv_formula w]
      have hbits : ∀ r : Fin N,
          akltYCount (w r) = bit4 (v ⟨3 * r.val + 1, by omega⟩) ∧
          akltXBit (w r) = bit2 (v ⟨3 * r.val, by omega⟩) + bit2 (v ⟨3 * r.val + 1, by omega⟩) ∧
          akltZBit (w r) =
            bit2 (v ⟨3 * r.val + 1, by omega⟩) + bit2 (v ⟨3 * r.val + 2, by omega⟩) :=
        fun r => unary_block_bits _ _ _ (hvalid r)
      let e3 : Fin N × Fin 3 ≃ Fin (3 * N) :=
        { toFun := fun p => ⟨3 * p.1.val + p.2.val, by omega⟩
          invFun := fun i => (⟨i.val / 3, by omega⟩, ⟨i.val % 3, by omega⟩)
          left_inv := fun ⟨r, c⟩ => by
            ext
            · change (3 * r.val + c.val) / 3 = r.val; omega
            · change (3 * r.val + c.val) % 3 = c.val; omega
          right_inv := fun i => by ext; dsimp; omega }
      have hlin : (∑ i : Fin (3 * N), qnf.lin i * bit4 (v i)) =
          ∑ r : Fin N, akltYCount (w r) := by
        rw [← Fintype.sum_equiv e3 _ _ (fun _ => rfl), Fintype.sum_prod_type]
        refine Finset.sum_congr rfl fun r _ => ?_
        rw [Fin.sum_univ_three, (hbits r).1]
        have h1 : (3 * r.val + 1) % 3 = 1 := by omega
        have h2 : (3 * r.val + 2) % 3 = 2 := by omega
        simp [e3, qnf, h1, h2]
      have hpcX : pcX.evalMod2 v = ∑ r : Fin N, akltXBit (w r) := by
        unfold ParityConstraint.evalMod2
        simp only [pcX, zero_add]
        rw [← Fintype.sum_equiv e3 _ _ (fun _ => rfl), Fintype.sum_prod_type]
        refine Finset.sum_congr rfl fun r _ => ?_
        rw [Fin.sum_univ_three, (hbits r).2.1]
        have h1 : (3 * r.val + 1) % 3 = 1 := by omega
        have h2 : (3 * r.val + 2) % 3 = 2 := by omega
        simp [e3, h1, h2]
      have hpcZ : pcZ.evalMod2 v = ∑ r : Fin N, akltZBit (w r) := by
        unfold ParityConstraint.evalMod2
        simp only [pcZ, zero_add]
        rw [← Fintype.sum_equiv e3 _ _ (fun _ => rfl), Fintype.sum_prod_type]
        refine Finset.sum_congr rfl fun r _ => ?_
        rw [Fin.sum_univ_three, (hbits r).2.2]
        have h1 : (3 * r.val + 1) % 3 = 1 := by omega
        have h2 : (3 * r.val + 2) % 3 = 2 := by omega
        simp [e3, h1, h2]
      have hquad :
          (∑ i : Fin (3 * N), ∑ j : Fin (3 * N) with i < j,
            twoMul (qnf.quad i j) * bit4 (v i) * bit4 (v j)) =
          twoMul (∑ r : Fin N, ∑ s : Fin N with r < s, akltZBit (w r) * akltXBit (w s)) := by
        have hterm_eq : ∀ i j : Fin (3 * N),
            twoMul (qnf.quad i j) * bit4 (v i) * bit4 (v j) =
              twoMul (qnf.quad i j * bit2 (v i) * bit2 (v j)) := fun i j => by
          rw [twoMul_mul_bit4, twoMul_mul_bit4]
        simp_rw [hterm_eq]
        rw [twoMul_sum]
        simp_rw [twoMul_sum]
        rw [← Fintype.sum_equiv e3 _ _ (fun _ => rfl), Fintype.sum_prod_type]
        refine Finset.sum_congr rfl fun r _ => ?_
        have hinner : ∀ c : Fin 3,
            (∑ j : Fin (3 * N) with e3 (r, c) < j,
              twoMul (qnf.quad (e3 (r, c)) j * bit2 (v (e3 (r, c))) * bit2 (v j))) =
            ∑ s : Fin N with r < s,
              twoMul ((if c.val = 1 ∨ c.val = 2 then bit2 (v (e3 (r, c))) else 0) *
                akltXBit (w s)) := by
          intro c
          simp only [Finset.sum_filter]
          rw [← Fintype.sum_equiv e3 _ _ (fun _ => rfl), Fintype.sum_prod_type]
          refine Finset.sum_congr rfl fun s _ => ?_
          rw [Fin.sum_univ_three]
          have hdiv_r : (3 * r.val + c.val) / 3 = r.val := by omega
          have hmod_r : (3 * r.val + c.val) % 3 = c.val := by omega
          have hdiv_s1 : (3 * s.val + 1) / 3 = s.val := by omega
          have hmod_s1 : (3 * s.val + 1) % 3 = 1 := by omega
          have hmod_s2 : (3 * s.val + 2) % 3 = 2 := by omega
          by_cases hrs : r < s
          · have hlt0 : e3 (r, c) < e3 (s, 0) := by
              change 3 * r.val + c.val < 3 * s.val + 0; omega
            have hlt1 : e3 (r, c) < e3 (s, 1) := by
              change 3 * r.val + c.val < 3 * s.val + 1; omega
            have hlt2 : e3 (r, c) < e3 (s, 2) := by
              change 3 * r.val + c.val < 3 * s.val + 2; omega
            have hq0 : qnf.quad (e3 (r, c)) (e3 (s, 0)) =
                if c.val = 1 ∨ c.val = 2 then 1 else 0 := by
              have hlt : r.val < s.val := hrs
              simp [qnf, e3, hdiv_r, hmod_r, hlt]
            have hq1 : qnf.quad (e3 (r, c)) (e3 (s, 1)) =
                if c.val = 1 ∨ c.val = 2 then 1 else 0 := by
              have hlt : r.val < s.val := hrs
              simp [qnf, e3, hdiv_r, hmod_r, hdiv_s1, hmod_s1, hlt]
            have hq2 : qnf.quad (e3 (r, c)) (e3 (s, 2)) = 0 := by
              simp [qnf, e3, hmod_s2]
            rw [ite_eq_left hrs, ite_eq_left hlt0, ite_eq_left hlt1, ite_eq_left hlt2,
              hq0, hq1, hq2, (hbits s).2.1]
            fin_cases c <;> simp [e3, mul_add, twoMul_add, twoMul_zero]
          · have hq_zero : ∀ d : Fin 3, qnf.quad (e3 (r, c)) (e3 (s, d)) = 0 := by
              intro d
              have hdiv_d : (3 * s.val + d.val) / 3 = s.val := by omega
              have hnot : ¬ (r.val < s.val) := hrs
              simp [qnf, e3, hdiv_r, hdiv_d, hnot]
            rw [ite_eq_right hrs]
            simp [hq_zero, twoMul_zero]
        simp_rw [hinner]
        rw [Fin.sum_univ_three]
        have h0c : (∑ s : Fin N with r < s,
            twoMul ((if (0 : Fin 3).val = 1 ∨ (0 : Fin 3).val = 2 then
              bit2 (v (e3 (r, 0))) else 0) * akltXBit (w s))) = 0 := by simp [twoMul_zero]
        rw [h0c, zero_add, ← Finset.sum_add_distrib]
        refine Finset.sum_congr rfl fun s _ => ?_
        have h1c : (if (1 : Fin 3).val = 1 ∨ (1 : Fin 3).val = 2 then
            bit2 (v (e3 (r, 1))) else 0) = bit2 (v ⟨3 * r.val + 1, by omega⟩) := by simp [e3]
        have h2c : (if (2 : Fin 3).val = 1 ∨ (2 : Fin 3).val = 2 then
            bit2 (v (e3 (r, 2))) else 0) = bit2 (v ⟨3 * r.val + 2, by omega⟩) := by simp [e3]
        rw [h1c, h2c, ← twoMul_add, ← add_mul, (hbits r).2.2]
      unfold QuadraticNormalForm.eval
      simp only [qnf, List.map_cons, List.map_nil, List.prod_cons, List.prod_nil, mul_one,
        ParityConstraint.indicator]
      have hprod_powI :
          (∏ i : Fin (3 * N), ∏ j : Fin (3 * N) with i < j,
            powI (twoMul (qnf.quad i j) * bit4 (v i) * bit4 (v j))) =
          powI (∑ i : Fin (3 * N), ∑ j : Fin (3 * N) with i < j,
            twoMul (qnf.quad i j) * bit4 (v i) * bit4 (v j)) := by
        rw [powI_sum]
        refine Finset.prod_congr rfl fun i _ => (powI_sum _ _).symm
      rw [hlin, hprod_powI, hquad, hpcX, hpcZ, powI_add]
      ring
    · rw [ite_eq_right hvalid, ite_eq_right hvalid, mul_zero]

end Stabilizer
end RigorousNN
