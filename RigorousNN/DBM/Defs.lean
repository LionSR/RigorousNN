/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
import Mathlib.Analysis.SpecialFunctions.Complex.Log
import RigorousNN.Basic
import RigorousNN.RBM.Defs

/-!
# Deep Boltzmann Machines and Reduction from General Boltzmann Machines

Following Gao & Duan (Nat. Commun. 2017, `arXiv:1701.05039`) and Carleo,
Nomura & Imada (Nat. Commun. 2018, `arXiv:1802.09558`), this file defines:

* `DeepBM` — binary `{0, 1}` two-hidden-layer DBM (`v`, `h`, `d`) and its exact
  evaluation `DeepBM.eval`, embedding from `BinaryRBM`, and pointwise product.
* `SpinDeepBM` — spin `{-1, +1}` two-hidden-layer DBM with explicit `P1`/`P2`
  factorization for Chapter 6 imaginary-time propagators.
* `GeneralBM` — general Boltzmann machine with arbitrary intra-layer quadratic
  couplings, together with Gao--Duan's edge-splitting gadget (`edgeSplit_gadget`)
  and exact reduction to a two-hidden-layer DBM (`fbm_to_dbm`).
-/

open scoped BigOperators

namespace RigorousNN
namespace DBM

open RigorousNN.RBM

/-- A complex-valued two-hidden-layer Deep Boltzmann Machine in the binary
`{0, 1}` basis with `n` visible units, `m₁` hidden units, and `m₂` deep units. -/
structure DeepBM (n m₁ m₂ : ℕ) where
  scale : ℂ
  visBias : Fin n → ℂ
  hidBias : Fin m₁ → ℂ
  deepBias : Fin m₂ → ℂ
  visHid : Fin m₁ → Fin n → ℂ
  hidDeep : Fin m₂ → Fin m₁ → ℂ

/-- Wavefunction amplitude of a binary two-hidden-layer DBM. -/
noncomputable def DeepBM.eval {n m₁ m₂ : ℕ} (dbm : DeepBM n m₁ m₂)
    (v : Fin n → Fin 2) : ℂ :=
  Complex.exp dbm.scale *
    ∑ h : Fin m₁ → Fin 2, ∑ d : Fin m₂ → Fin 2,
      Complex.exp
        ((∑ i : Fin n, dbm.visBias i * bitVal (v i)) +
         (∑ j : Fin m₁, dbm.hidBias j * bitVal (h j)) +
         (∑ k : Fin m₂, dbm.deepBias k * bitVal (d k)) +
         (∑ j : Fin m₁, ∑ i : Fin n, dbm.visHid j i * bitVal (h j) * bitVal (v i)) +
         (∑ k : Fin m₂, ∑ j : Fin m₁, dbm.hidDeep k j * bitVal (d k) * bitVal (h j)))

/-- An RBM on `n + k` units is a DBM with `n` visible units if the last `k` units are deep. -/
def DeepBM.ofRBM {n m k : ℕ} (rbm : BinaryRBM (n + k) m) : DeepBM n m k where
  scale := rbm.scale
  visBias := fun i => rbm.visBias (Fin.castAdd k i)
  hidBias := rbm.hidBias
  deepBias := fun r => rbm.visBias (Fin.natAdd n r)
  visHid := fun j i => rbm.weights j (Fin.castAdd k i)
  hidDeep := fun r j => rbm.weights j (Fin.natAdd n r)

/-- The RBM on the visible and the deep units of a DBM. -/
def DeepBM.toRBM {n m k : ℕ} (dbm : DeepBM n m k) : BinaryRBM (n + k) m where
  scale := dbm.scale
  visBias := Fin.append dbm.visBias dbm.deepBias
  hidBias := dbm.hidBias
  weights := fun j => Fin.append (dbm.visHid j) fun r => dbm.hidDeep r j

/-- A DBM is the sum of an RBM over the deep units. -/
lemma DeepBM.eval_ofRBM {n m k : ℕ} (rbm : BinaryRBM (n + k) m) (v : Fin n → Fin 2) :
    (DeepBM.ofRBM rbm).eval v = ∑ d : Fin k → Fin 2, rbm.eval (Fin.append v d) := by
  simp only [DeepBM.eval, BinaryRBM.eval, DeepBM.ofRBM, ← Finset.mul_sum]
  rw [Finset.sum_comm]
  refine congrArg _ (Finset.sum_congr rfl fun d _ => Finset.sum_congr rfl fun h _ => ?_)
  simp only [Fin.sum_univ_add, Fin.append_left, Fin.append_right, Finset.sum_add_distrib]
  rw [Finset.sum_comm (s := (Finset.univ : Finset (Fin k)))]
  simp only [mul_right_comm _ (bitVal (d _))]
  congr 1
  ring

lemma DeepBM.eval_eq_sum {n m k : ℕ} (dbm : DeepBM n m k) (v : Fin n → Fin 2) :
    dbm.eval v = ∑ d : Fin k → Fin 2, dbm.toRBM.eval (Fin.append v d) := by
  rw [← DeepBM.eval_ofRBM]
  simp [DeepBM.ofRBM, DeepBM.toRBM]

/-- Embed any binary RBM as a DBM with `0` deep units. -/
def DeepBM.ofBinaryRBM {n m : ℕ} (rbm : BinaryRBM n m) : DeepBM n m 0 where
  scale := rbm.scale
  visBias := rbm.visBias
  hidBias := rbm.hidBias
  deepBias := Fin.elim0
  visHid := rbm.weights
  hidDeep := Fin.elim0

lemma DeepBM.eval_ofBinaryRBM {n m : ℕ} (rbm : BinaryRBM n m) (v : Fin n → Fin 2) :
    (DeepBM.ofBinaryRBM rbm).eval v = rbm.eval v := by
  unfold DeepBM.eval DeepBM.ofBinaryRBM BinaryRBM.eval
  congr 1
  refine Finset.sum_congr rfl fun h _ => ?_
  rw [Fintype.sum_unique]
  simp only [Finset.univ_eq_empty, Finset.sum_empty, add_zero]

/-- The constant-1 DBM with `0` hidden and `0` deep units. -/
def DeepBM.one (n : ℕ) : DeepBM n 0 0 where
  scale := 0
  visBias := 0
  hidBias := Fin.elim0
  deepBias := Fin.elim0
  visHid := Fin.elim0
  hidDeep := Fin.elim0

@[simp] lemma DeepBM.eval_one (n : ℕ) (v : Fin n → Fin 2) :
    (DeepBM.one n).eval v = 1 := by
  rw [show DeepBM.one n = DeepBM.ofBinaryRBM (BinaryRBM.one n) by rfl,
    DeepBM.eval_ofBinaryRBM, BinaryRBM.eval_one]

/-- Pointwise multiplication of two DBMs on the same `n` visible qubits by adding
visible biases and concatenating hidden and deep layers. -/
def DeepBM.mul {n m₁ m₂ m₁' m₂' : ℕ}
    (dbm₁ : DeepBM n m₁ m₂) (dbm₂ : DeepBM n m₁' m₂') :
    DeepBM n (m₁ + m₁') (m₂ + m₂') where
  scale := dbm₁.scale + dbm₂.scale
  visBias := fun i => dbm₁.visBias i + dbm₂.visBias i
  hidBias := Fin.append dbm₁.hidBias dbm₂.hidBias
  deepBias := Fin.append dbm₁.deepBias dbm₂.deepBias
  visHid := Fin.append dbm₁.visHid dbm₂.visHid
  hidDeep := Fin.addCases
    (fun k => Fin.addCases (fun j => dbm₁.hidDeep k j) (fun _ => 0))
    (fun k => Fin.addCases (fun _ => 0) (fun j => dbm₂.hidDeep k j))

/-- Concatenating hidden and deep layers multiplies DBM amplitudes pointwise. -/
theorem DeepBM.eval_mul {n m₁ m₂ m₁' m₂' : ℕ}
    (dbm₁ : DeepBM n m₁ m₂) (dbm₂ : DeepBM n m₁' m₂') (v : Fin n → Fin 2) :
    (dbm₁.mul dbm₂).eval v = dbm₁.eval v * dbm₂.eval v := by
  simp only [DeepBM.eval_eq_sum, Finset.sum_mul_sum]
  rw [← (Fin.appendEquiv m₂ m₂').sum_comp, Fintype.sum_prod_type]
  refine Finset.sum_congr rfl fun d₁ _ => Finset.sum_congr rfl fun d₂ _ => ?_
  simp only [BinaryRBM.eval_eq_prod, BinaryRBM.theta, DeepBM.toRBM, DeepBM.mul, Fin.appendEquiv,
    Equiv.coe_fn_mk, Fin.sum_univ_add, Fin.prod_univ_add, Fin.append_left, Fin.append_right,
    Fin.addCases_left, Fin.addCases_right, add_mul, zero_mul, Finset.sum_add_distrib,
    Finset.sum_const_zero, Complex.exp_add, Complex.exp_zero, mul_one, one_mul]
  ring

/-! ### Spin `{-1, +1}` two-hidden-layer DBM (used in Chapter 6) -/

/-- A complex-valued two-hidden-layer Deep Boltzmann Machine in the spin
`{-1, +1}` basis (Carleo, Nomura & Imada 2018, Eq. (1)). -/
structure SpinDeepBM (n m₁ m₂ : ℕ) where
  scale : ℂ
  visBias : Fin n → ℂ
  hidBias : Fin m₁ → ℂ
  deepBias : Fin m₂ → ℂ
  visHid : Fin m₁ → Fin n → ℂ
  hidDeep : Fin m₂ → Fin m₁ → ℂ

/-- Visible-hidden Boltzmann factor `P₁(σ, h)` of a `SpinDeepBM`. -/
noncomputable def SpinDeepBM.P1 {n m₁ m₂ : ℕ} (dbm : SpinDeepBM n m₁ m₂)
    (v : Fin n → Fin 2) (h : Fin m₁ → Fin 2) : ℂ :=
  Complex.exp
    ((∑ i : Fin n, dbm.visBias i * spinVal (v i)) +
     (∑ j : Fin m₁, dbm.hidBias j * spinVal (h j)) +
     (∑ j : Fin m₁, ∑ i : Fin n, dbm.visHid j i * spinVal (h j) * spinVal (v i)))

/-- Hidden-deep Boltzmann factor `P₂(h, d)` of a `SpinDeepBM`. -/
noncomputable def SpinDeepBM.P2 {n m₁ m₂ : ℕ} (dbm : SpinDeepBM n m₁ m₂)
    (h : Fin m₁ → Fin 2) (d : Fin m₂ → Fin 2) : ℂ :=
  Complex.exp
    ((∑ k : Fin m₂, dbm.deepBias k * spinVal (d k)) +
     (∑ k : Fin m₂, ∑ j : Fin m₁, dbm.hidDeep k j * spinVal (d k) * spinVal (h j)))

/-- Wavefunction amplitude of a spin two-hidden-layer DBM. -/
noncomputable def SpinDeepBM.eval {n m₁ m₂ : ℕ} (dbm : SpinDeepBM n m₁ m₂)
    (v : Fin n → Fin 2) : ℂ :=
  Complex.exp dbm.scale *
    ∑ h : Fin m₁ → Fin 2, ∑ d : Fin m₂ → Fin 2, dbm.P1 v h * dbm.P2 h d

/-! ### General Boltzmann Machines and Reduction to Two-Hidden-Layer DBMs -/

/-- A general (possibly fully connected) Boltzmann machine on `n` visible binary
spins and `k` latent binary spins, with arbitrary quadratic couplings `edges`. -/
structure GeneralBM (n k : ℕ) where
  scale : ℂ
  bias : Fin (n + k) → ℂ
  edges : List (Fin (n + k) × Fin (n + k) × ℂ)

/-- Evaluate a `GeneralBM` by summing over all `2^k` latent spin configurations. -/
noncomputable def GeneralBM.eval {n k : ℕ} (gbm : GeneralBM n k)
    (v : Fin n → Fin 2) : ℂ :=
  Complex.exp gbm.scale *
    ∑ d : Fin k → Fin 2,
      let x : Fin (n + k) → Fin 2 := Fin.append v d
      Complex.exp
        ((∑ a : Fin (n + k), gbm.bias a * bitVal (x a)) +
         (gbm.edges.map fun e => e.2.2 * bitVal (x e.1) * bitVal (x e.2.1)).sum)

/-- **Gao--Duan edge-splitting gadget** (Methods, Eq. (eq:FBM)): every complex
quadratic coupling `e^{J x₁ x₂}` on binary spins `x₁, x₂ ∈ {0, 1}` is mediated
exactly by a single auxiliary binary hidden unit `h ∈ {0, 1}` with no direct
coupling between `x₁` and `x₂`. -/
theorem edgeSplit_gadget (J : ℂ) :
    ∃ (s d c b : ℂ), ∀ x₁ x₂ : Fin 2,
      (∑ h : Fin 2,
        Complex.exp (s + d * (bitVal x₁ + bitVal x₂) +
          c * bitVal h + b * (bitVal x₁ + bitVal x₂) * bitVal h)) =
        Complex.exp (J * bitVal x₁ * bitVal x₂) := by
  rcases exists_add_inv_eq (2 * Complex.exp (J / 2)) with ⟨w, hw, hw_sum⟩
  let u : ℂ := Complex.log w
  have hexp_u : Complex.exp u = w := Complex.exp_log hw
  have hexp_nu : Complex.exp (-u) = w⁻¹ := by rw [Complex.exp_neg, hexp_u]
  have hlog2 : Complex.exp (-Complex.log 2) = (2 : ℂ)⁻¹ := by
    rw [Complex.exp_neg, Complex.exp_log (by norm_num : (2 : ℂ) ≠ 0)]
  refine ⟨-(J / 2) - Complex.log 2 + u, J / 2 - u, -(2 * u), 2 * u, fun x₁ x₂ => ?_⟩
  rw [Fin.sum_univ_two]
  fin_cases x₁ <;> fin_cases x₂ <;> simp only [Fin.mk_zero, Fin.mk_one, bitVal_zero, bitVal_one]
  · -- (0, 0): S = 0
    have h0 : -(J / 2) - Complex.log 2 + u + (J / 2 - u) * (0 + 0) +
        -(2 * u) * 0 + 2 * u * (0 + 0) * 0 = (-Complex.log 2 + -(J / 2)) + u := by ring
    have h1 : -(J / 2) - Complex.log 2 + u + (J / 2 - u) * (0 + 0) +
        -(2 * u) * 1 + 2 * u * (0 + 0) * 1 = (-Complex.log 2 + -(J / 2)) + (-u) := by ring
    rw [h0, h1]
    simp_rw [Complex.exp_add]
    rw [← mul_add, hexp_u, hexp_nu, hw_sum, hlog2]
    have hmul : Complex.exp (-(J / 2)) * Complex.exp (J / 2) = 1 := by
      rw [← Complex.exp_add]; simp
    calc
      (2 : ℂ)⁻¹ * Complex.exp (-(J / 2)) * (2 * Complex.exp (J / 2))
          = Complex.exp (-(J / 2)) * Complex.exp (J / 2) := by ring
      _ = 1 := hmul
      _ = Complex.exp (J * 0 * 0) := by simp
  · -- (0, 1): S = 1
    have h0 : -(J / 2) - Complex.log 2 + u + (J / 2 - u) * (0 + 1) +
        -(2 * u) * 0 + 2 * u * (0 + 1) * 0 = -Complex.log 2 := by ring
    have h1 : -(J / 2) - Complex.log 2 + u + (J / 2 - u) * (0 + 1) +
        -(2 * u) * 1 + 2 * u * (0 + 1) * 1 = -Complex.log 2 := by ring
    rw [h0, h1, hlog2]; norm_num
  · -- (1, 0): S = 1
    have h0 : -(J / 2) - Complex.log 2 + u + (J / 2 - u) * (1 + 0) +
        -(2 * u) * 0 + 2 * u * (1 + 0) * 0 = -Complex.log 2 := by ring
    have h1 : -(J / 2) - Complex.log 2 + u + (J / 2 - u) * (1 + 0) +
        -(2 * u) * 1 + 2 * u * (1 + 0) * 1 = -Complex.log 2 := by ring
    rw [h0, h1, hlog2]; norm_num
  · -- (1, 1): S = 2
    have h0 : -(J / 2) - Complex.log 2 + u + (J / 2 - u) * (1 + 1) +
        -(2 * u) * 0 + 2 * u * (1 + 1) * 0 = (-Complex.log 2 + J / 2) + (-u) := by ring
    have h1 : -(J / 2) - Complex.log 2 + u + (J / 2 - u) * (1 + 1) +
        -(2 * u) * 1 + 2 * u * (1 + 1) * 1 = (-Complex.log 2 + J / 2) + u := by ring
    rw [h0, h1]
    simp_rw [Complex.exp_add]
    rw [← mul_add, add_comm, hexp_u, hexp_nu, hw_sum, hlog2]
    have hmul : Complex.exp (J / 2) * Complex.exp (J / 2) = Complex.exp J := by
      rw [← Complex.exp_add]; congr 1; ring
    calc
      (2 : ℂ)⁻¹ * Complex.exp (J / 2) * (2 * Complex.exp (J / 2))
          = Complex.exp (J / 2) * Complex.exp (J / 2) := by ring
      _ = Complex.exp J := hmul
      _ = Complex.exp (J * 1 * 1) := by simp

/-- **General Boltzmann machines reduce to two-hidden-layer DBMs** (Gao & Duan 2017):
every general Boltzmann machine on `n` visible spins, `k` latent spins, and `E`
arbitrary quadratic edges is realized identically by a `DeepBM n E k`. -/
theorem fbm_to_dbm {n k : ℕ} (gbm : GeneralBM n k) :
    ∃ dbm : DeepBM n gbm.edges.length k,
      ∀ v : Fin n → Fin 2, dbm.eval v = gbm.eval v := by
  -- One hidden unit for each edge.
  have hedge : ∀ e : Fin (n + k) × Fin (n + k) × ℂ, ∃ r : BinaryRBM (n + k) 1,
      ∀ x, r.eval x = Complex.exp (e.2.2 * bitVal (x e.1) * bitVal (x e.2.1)) := fun e => by
    obtain ⟨s, d, c, b, h⟩ := edgeSplit_gadget e.2.2
    refine ⟨BinaryRBM.comap (c := 2) ⟨s, fun _ => d, fun _ => c, fun _ _ => b⟩ ![e.1, e.2.1],
      fun x => ?_⟩
    rw [BinaryRBM.eval_comap, ← h, BinaryRBM.eval_eq_prod]
    simp only [BinaryRBM.theta, Fin.sum_univ_two, Fin.prod_univ_one, Function.comp_apply,
      Matrix.cons_val_zero, Matrix.cons_val_one, bitVal_zero, bitVal_one, mul_zero, mul_one,
      Complex.exp_add, Complex.exp_zero, mul_add]
    ring
  have hedges : ∀ l : List (Fin (n + k) × Fin (n + k) × ℂ), ∃ r : BinaryRBM (n + k) l.length,
      ∀ x, r.eval x =
        Complex.exp (l.map fun e => e.2.2 * bitVal (x e.1) * bitVal (x e.2.1)).sum := fun l => by
    induction l with
    | nil => exact ⟨BinaryRBM.one _, by simp⟩
    | cons e l ih =>
      obtain ⟨r, hr⟩ := ih
      obtain ⟨r', hr'⟩ := hedge e
      exact ⟨r.mul r', fun x => by
        rw [BinaryRBM.eval_mul, hr, hr', List.map_cons, List.sum_cons, Complex.exp_add, mul_comm]⟩
  obtain ⟨r, hr⟩ := hedges gbm.edges
  refine ⟨DeepBM.ofRBM (BinaryRBM.mul r ⟨gbm.scale, gbm.bias, Fin.elim0, Fin.elim0⟩), fun v => ?_⟩
  rw [DeepBM.eval_ofRBM, GeneralBM.eval, Finset.mul_sum]
  refine Finset.sum_congr rfl fun d _ => ?_
  rw [BinaryRBM.eval_mul, hr, BinaryRBM.eval_eq_prod]
  simp only [Fin.prod_univ_zero, mul_one, Complex.exp_add]
  ring

end DBM
end RigorousNN
