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
  unfold DeepBM.eval
  let heH : (Fin m₁ → Fin 2) × (Fin m₁' → Fin 2) ≃ (Fin (m₁ + m₁') → Fin 2) :=
    { toFun := fun p => Fin.append p.1 p.2
      invFun := fun h => (fun j => h (Fin.castAdd m₁' j), fun j => h (Fin.natAdd m₁ j))
      left_inv := fun ⟨h₁, h₂⟩ =>
        Prod.ext (funext fun j => by simp) (funext fun j => by simp)
      right_inv := fun h => funext fun j =>
        Fin.addCases (fun a => by simp) (fun b => by simp) j }
  let heD : (Fin m₂ → Fin 2) × (Fin m₂' → Fin 2) ≃ (Fin (m₂ + m₂') → Fin 2) :=
    { toFun := fun p => Fin.append p.1 p.2
      invFun := fun d => (fun k => d (Fin.castAdd m₂' k), fun k => d (Fin.natAdd m₂ k))
      left_inv := fun ⟨d₁, d₂⟩ =>
        Prod.ext (funext fun k => by simp) (funext fun k => by simp)
      right_inv := fun d => funext fun k =>
        Fin.addCases (fun a => by simp) (fun b => by simp) k }
  rw [← Fintype.sum_equiv heH _ _ (fun _ => rfl), Fintype.sum_prod_type]
  simp_rw [← Fintype.sum_equiv heD _ _ (fun _ => rfl), Fintype.sum_prod_type]
  have hterm : ∀ (h₁ : Fin m₁ → Fin 2) (h₂ : Fin m₁' → Fin 2)
      (d₁ : Fin m₂ → Fin 2) (d₂ : Fin m₂' → Fin 2),
      Complex.exp
        ((∑ i : Fin n, (dbm₁.mul dbm₂).visBias i * bitVal (v i)) +
         (∑ j : Fin (m₁ + m₁'), (dbm₁.mul dbm₂).hidBias j * bitVal (heH (h₁, h₂) j)) +
         (∑ k : Fin (m₂ + m₂'), (dbm₁.mul dbm₂).deepBias k * bitVal (heD (d₁, d₂) k)) +
         (∑ j : Fin (m₁ + m₁'), ∑ i : Fin n,
            (dbm₁.mul dbm₂).visHid j i * bitVal (heH (h₁, h₂) j) * bitVal (v i)) +
         (∑ k : Fin (m₂ + m₂'), ∑ j : Fin (m₁ + m₁'),
            (dbm₁.mul dbm₂).hidDeep k j * bitVal (heD (d₁, d₂) k) * bitVal (heH (h₁, h₂) j))) =
      Complex.exp
        ((∑ i : Fin n, dbm₁.visBias i * bitVal (v i)) +
         (∑ j : Fin m₁, dbm₁.hidBias j * bitVal (h₁ j)) +
         (∑ k : Fin m₂, dbm₁.deepBias k * bitVal (d₁ k)) +
         (∑ j : Fin m₁, ∑ i : Fin n, dbm₁.visHid j i * bitVal (h₁ j) * bitVal (v i)) +
         (∑ k : Fin m₂, ∑ j : Fin m₁, dbm₁.hidDeep k j * bitVal (d₁ k) * bitVal (h₁ j))) *
      Complex.exp
        ((∑ i : Fin n, dbm₂.visBias i * bitVal (v i)) +
         (∑ j : Fin m₁', dbm₂.hidBias j * bitVal (h₂ j)) +
         (∑ k : Fin m₂', dbm₂.deepBias k * bitVal (d₂ k)) +
         (∑ j : Fin m₁', ∑ i : Fin n, dbm₂.visHid j i * bitVal (h₂ j) * bitVal (v i)) +
         (∑ k : Fin m₂', ∑ j : Fin m₁', dbm₂.hidDeep k j * bitVal (d₂ k) * bitVal (h₂ j))) := by
    intro h₁ h₂ d₁ d₂
    rw [← Complex.exp_add]
    congr 1
    dsimp only [DeepBM.mul, heH, heD]
    simp only [Equiv.coe_fn_mk, Fin.sum_univ_add, add_mul, Finset.sum_add_distrib,
      Fin.append_left, Fin.append_right, Fin.addCases_left, Fin.addCases_right, zero_mul,
      Finset.sum_const_zero, add_zero, zero_add]
    ring
  simp_rw [hterm]
  have hsum_sep :
      ∀ (A : (Fin m₁ → Fin 2) → (Fin m₂ → Fin 2) → ℂ)
        (B : (Fin m₁' → Fin 2) → (Fin m₂' → Fin 2) → ℂ),
        (∑ h₁, ∑ h₂, ∑ d₁, ∑ d₂, A h₁ d₁ * B h₂ d₂) =
        (∑ h₁, ∑ d₁, A h₁ d₁) * (∑ h₂, ∑ d₂, B h₂ d₂) := by
    intro A B
    calc
      (∑ h₁, ∑ h₂, ∑ d₁, ∑ d₂, A h₁ d₁ * B h₂ d₂)
          = ∑ h₁, ∑ h₂, (∑ d₁, A h₁ d₁) * (∑ d₂, B h₂ d₂) := by
              refine Finset.sum_congr rfl fun h₁ _ => Finset.sum_congr rfl fun h₂ _ => ?_
              rw [Finset.sum_mul]
              refine Finset.sum_congr rfl fun d₁ _ => (Finset.mul_sum _ _ _).symm
      _ = (∑ h₁, ∑ d₁, A h₁ d₁) * (∑ h₂, ∑ d₂, B h₂ d₂) := by
            rw [Finset.sum_mul]
            refine Finset.sum_congr rfl fun h₁ _ => (Finset.mul_sum _ _ _).symm
  rw [hsum_sep]
  simp only [DeepBM.mul, Complex.exp_add]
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
  let E : ℕ := gbm.edges.length
  let sE : Fin E → ℂ := fun e => (edgeSplit_gadget (gbm.edges.get e).2.2).choose
  let dE : Fin E → ℂ := fun e => (edgeSplit_gadget (gbm.edges.get e).2.2).choose_spec.choose
  let cE : Fin E → ℂ := fun e =>
    (edgeSplit_gadget (gbm.edges.get e).2.2).choose_spec.choose_spec.choose
  let bE : Fin E → ℂ := fun e =>
    (edgeSplit_gadget (gbm.edges.get e).2.2).choose_spec.choose_spec.choose_spec.choose
  have hspec : ∀ (e : Fin E) (x₁ x₂ : Fin 2),
      (∑ h : Fin 2,
        Complex.exp (sE e + dE e * (bitVal x₁ + bitVal x₂) +
          cE e * bitVal h + bE e * (bitVal x₁ + bitVal x₂) * bitVal h)) =
        Complex.exp ((gbm.edges.get e).2.2 * bitVal x₁ * bitVal x₂) :=
    fun e =>
      (edgeSplit_gadget (gbm.edges.get e).2.2).choose_spec.choose_spec.choose_spec.choose_spec
  let dbm : DeepBM n E k :=
    { scale := gbm.scale + ∑ e : Fin E, sE e
      visBias := fun i =>
        gbm.bias (Fin.castAdd k i) +
        ∑ e : Fin E,
          ((if (gbm.edges.get e).1 = Fin.castAdd k i then dE e else 0) +
           (if (gbm.edges.get e).2.1 = Fin.castAdd k i then dE e else 0))
      hidBias := cE
      deepBias := fun r =>
        gbm.bias (Fin.natAdd n r) +
        ∑ e : Fin E,
          ((if (gbm.edges.get e).1 = Fin.natAdd n r then dE e else 0) +
           (if (gbm.edges.get e).2.1 = Fin.natAdd n r then dE e else 0))
      visHid := fun e i =>
        (if (gbm.edges.get e).1 = Fin.castAdd k i then bE e else 0) +
        (if (gbm.edges.get e).2.1 = Fin.castAdd k i then bE e else 0)
      hidDeep := fun r e =>
        (if (gbm.edges.get e).1 = Fin.natAdd n r then bE e else 0) +
        (if (gbm.edges.get e).2.1 = Fin.natAdd n r then bE e else 0) }
  refine ⟨dbm, fun v => ?_⟩
  unfold DeepBM.eval GeneralBM.eval
  dsimp only [dbm]
  rw [Complex.exp_add, Finset.sum_comm, mul_assoc]
  congr 1
  rw [Finset.mul_sum]
  refine Finset.sum_congr rfl fun d _ => ?_
  let x : Fin (n + k) → Fin 2 := Fin.append v d
  have hsum_ind : ∀ (w : Fin E → ℂ),
      (∑ i : Fin n,
        (∑ e : Fin E,
          ((if (gbm.edges.get e).1 = Fin.castAdd k i then w e else 0) +
           (if (gbm.edges.get e).2.1 = Fin.castAdd k i then w e else 0))) * bitVal (v i)) +
      (∑ r : Fin k,
        (∑ e : Fin E,
          ((if (gbm.edges.get e).1 = Fin.natAdd n r then w e else 0) +
           (if (gbm.edges.get e).2.1 = Fin.natAdd n r then w e else 0))) * bitVal (d r)) =
      ∑ e : Fin E, w e * (bitVal (x (gbm.edges.get e).1) + bitVal (x (gbm.edges.get e).2.1)) := by
    intro w
    have hlhs :
        (∑ i : Fin n,
          (∑ e : Fin E,
            ((if (gbm.edges.get e).1 = Fin.castAdd k i then w e else 0) +
             (if (gbm.edges.get e).2.1 = Fin.castAdd k i then w e else 0))) * bitVal (v i)) +
        (∑ r : Fin k,
          (∑ e : Fin E,
            ((if (gbm.edges.get e).1 = Fin.natAdd n r then w e else 0) +
             (if (gbm.edges.get e).2.1 = Fin.natAdd n r then w e else 0))) * bitVal (d r)) =
        ∑ u : Fin (n + k),
          (∑ e : Fin E,
            ((if (gbm.edges.get e).1 = u then w e else 0) +
             (if (gbm.edges.get e).2.1 = u then w e else 0))) * bitVal (x u) := by
      rw [Fin.sum_univ_add]
      simp [x]
    rw [hlhs]
    simp_rw [Finset.sum_mul]
    rw [Finset.sum_comm]
    refine Finset.sum_congr rfl fun e _ => ?_
    simp only [add_mul, Finset.sum_add_distrib, ite_mul, zero_mul, Finset.sum_ite_eq,
      Finset.mem_univ, ↓reduceIte]
    ring
  have hterm : ∀ h : Fin E → Fin 2,
      Complex.exp (∑ e : Fin E, sE e) *
      Complex.exp
        ((∑ i : Fin n,
            (gbm.bias (Fin.castAdd k i) +
              ∑ e : Fin E,
                ((if (gbm.edges.get e).1 = Fin.castAdd k i then dE e else 0) +
                 (if (gbm.edges.get e).2.1 = Fin.castAdd k i then dE e else 0))) * bitVal (v i)) +
         (∑ e : Fin E, cE e * bitVal (h e)) +
         (∑ r : Fin k,
            (gbm.bias (Fin.natAdd n r) +
              ∑ e : Fin E,
                ((if (gbm.edges.get e).1 = Fin.natAdd n r then dE e else 0) +
                 (if (gbm.edges.get e).2.1 = Fin.natAdd n r then dE e else 0))) * bitVal (d r)) +
         (∑ e : Fin E, ∑ i : Fin n,
            ((if (gbm.edges.get e).1 = Fin.castAdd k i then bE e else 0) +
             (if (gbm.edges.get e).2.1 = Fin.castAdd k i then bE e else 0)) *
              bitVal (h e) * bitVal (v i)) +
         (∑ r : Fin k, ∑ e : Fin E,
            ((if (gbm.edges.get e).1 = Fin.natAdd n r then bE e else 0) +
             (if (gbm.edges.get e).2.1 = Fin.natAdd n r then bE e else 0)) *
              bitVal (d r) * bitVal (h e))) =
      Complex.exp (∑ a : Fin (n + k), gbm.bias a * bitVal (x a)) *
      ∏ e : Fin E,
        Complex.exp (sE e + dE e * (bitVal (x (gbm.edges.get e).1) +
            bitVal (x (gbm.edges.get e).2.1)) +
          cE e * bitVal (h e) +
          bE e * (bitVal (x (gbm.edges.get e).1) +
            bitVal (x (gbm.edges.get e).2.1)) * bitVal (h e)) := by
    intro h
    rw [← Complex.exp_add, ← Complex.exp_sum, ← Complex.exp_add]
    congr 1
    have hbias_split :
        (∑ a : Fin (n + k), gbm.bias a * bitVal (x a)) =
          (∑ i : Fin n, gbm.bias (Fin.castAdd k i) * bitVal (v i)) +
          (∑ r : Fin k, gbm.bias (Fin.natAdd n r) * bitVal (d r)) := by
      rw [Fin.sum_univ_add]; simp [x]
    have hvh_hd :
        (∑ e : Fin E, ∑ i : Fin n,
            ((if (gbm.edges.get e).1 = Fin.castAdd k i then bE e else 0) +
             (if (gbm.edges.get e).2.1 = Fin.castAdd k i then bE e else 0)) *
              bitVal (h e) * bitVal (v i)) +
        (∑ r : Fin k, ∑ e : Fin E,
            ((if (gbm.edges.get e).1 = Fin.natAdd n r then bE e else 0) +
             (if (gbm.edges.get e).2.1 = Fin.natAdd n r then bE e else 0)) *
              bitVal (d r) * bitVal (h e)) =
        ∑ e : Fin E,
          bE e * (bitVal (x (gbm.edges.get e).1) + bitVal (x (gbm.edges.get e).2.1)) *
            bitVal (h e) := by
      rw [Finset.sum_comm (s := Finset.univ (α := Fin k))]
      rw [← Finset.sum_add_distrib]
      refine Finset.sum_congr rfl fun e _ => ?_
      have h1 :
          (∑ i : Fin n,
            ((if (gbm.edges.get e).1 = Fin.castAdd k i then bE e else 0) +
             (if (gbm.edges.get e).2.1 = Fin.castAdd k i then bE e else 0)) *
              bitVal (h e) * bitVal (v i)) +
          (∑ r : Fin k,
            ((if (gbm.edges.get e).1 = Fin.natAdd n r then bE e else 0) +
             (if (gbm.edges.get e).2.1 = Fin.natAdd n r then bE e else 0)) *
              bitVal (d r) * bitVal (h e)) =
          ∑ u : Fin (n + k),
            ((if (gbm.edges.get e).1 = u then bE e else 0) +
             (if (gbm.edges.get e).2.1 = u then bE e else 0)) * bitVal (x u) * bitVal (h e) := by
        rw [Fin.sum_univ_add]
        congr 1
        · refine Finset.sum_congr rfl fun i _ => by simp [x]; ring
        · refine Finset.sum_congr rfl fun r _ => by simp [x]
      rw [h1]
      simp only [add_mul, Finset.sum_add_distrib, ite_mul, zero_mul, Finset.sum_ite_eq,
        Finset.mem_univ, ↓reduceIte]
      ring
    have hvis_split :
        (∑ i : Fin n,
          (gbm.bias (Fin.castAdd k i) +
            ∑ e : Fin E,
              ((if (gbm.edges.get e).1 = Fin.castAdd k i then dE e else 0) +
               (if (gbm.edges.get e).2.1 = Fin.castAdd k i then dE e else 0))) * bitVal (v i)) =
        (∑ i : Fin n, gbm.bias (Fin.castAdd k i) * bitVal (v i)) +
        ∑ i : Fin n,
          (∑ e : Fin E,
            ((if (gbm.edges.get e).1 = Fin.castAdd k i then dE e else 0) +
             (if (gbm.edges.get e).2.1 = Fin.castAdd k i then dE e else 0))) * bitVal (v i) := by
      rw [← Finset.sum_add_distrib]
      exact Finset.sum_congr rfl fun _ _ => add_mul _ _ _
    have hdeep_split :
        (∑ r : Fin k,
          (gbm.bias (Fin.natAdd n r) +
            ∑ e : Fin E,
              ((if (gbm.edges.get e).1 = Fin.natAdd n r then dE e else 0) +
               (if (gbm.edges.get e).2.1 = Fin.natAdd n r then dE e else 0))) * bitVal (d r)) =
        (∑ r : Fin k, gbm.bias (Fin.natAdd n r) * bitVal (d r)) +
        ∑ r : Fin k,
          (∑ e : Fin E,
            ((if (gbm.edges.get e).1 = Fin.natAdd n r then dE e else 0) +
             (if (gbm.edges.get e).2.1 = Fin.natAdd n r then dE e else 0))) * bitVal (d r) := by
      rw [← Finset.sum_add_distrib]
      exact Finset.sum_congr rfl fun _ _ => add_mul _ _ _
    have hD := hsum_ind dE
    rw [hvis_split, hdeep_split, hbias_split]
    calc
      (∑ e : Fin E, sE e) +
        (((∑ i : Fin n, gbm.bias (Fin.castAdd k i) * bitVal (v i)) +
          ∑ i : Fin n,
            (∑ e : Fin E,
              ((if (gbm.edges.get e).1 = Fin.castAdd k i then dE e else 0) +
               (if (gbm.edges.get e).2.1 = Fin.castAdd k i then dE e else 0))) * bitVal (v i)) +
         (∑ e : Fin E, cE e * bitVal (h e)) +
         ((∑ r : Fin k, gbm.bias (Fin.natAdd n r) * bitVal (d r)) +
          ∑ r : Fin k,
            (∑ e : Fin E,
              ((if (gbm.edges.get e).1 = Fin.natAdd n r then dE e else 0) +
               (if (gbm.edges.get e).2.1 = Fin.natAdd n r then dE e else 0))) * bitVal (d r)) +
         (∑ e : Fin E, ∑ i : Fin n,
            ((if (gbm.edges.get e).1 = Fin.castAdd k i then bE e else 0) +
             (if (gbm.edges.get e).2.1 = Fin.castAdd k i then bE e else 0)) *
              bitVal (h e) * bitVal (v i)) +
         (∑ r : Fin k, ∑ e : Fin E,
            ((if (gbm.edges.get e).1 = Fin.natAdd n r then bE e else 0) +
             (if (gbm.edges.get e).2.1 = Fin.natAdd n r then bE e else 0)) *
              bitVal (d r) * bitVal (h e)))
          = ((∑ i : Fin n, gbm.bias (Fin.castAdd k i) * bitVal (v i)) +
             (∑ r : Fin k, gbm.bias (Fin.natAdd n r) * bitVal (d r))) +
            ((∑ e : Fin E, sE e) +
             ((∑ i : Fin n,
                (∑ e : Fin E,
                  ((if (gbm.edges.get e).1 = Fin.castAdd k i then dE e else 0) +
                   (if (gbm.edges.get e).2.1 = Fin.castAdd k i then dE e else 0))) *
                  bitVal (v i)) +
              (∑ r : Fin k,
                (∑ e : Fin E,
                  ((if (gbm.edges.get e).1 = Fin.natAdd n r then dE e else 0) +
                   (if (gbm.edges.get e).2.1 = Fin.natAdd n r then dE e else 0))) *
                  bitVal (d r))) +
             (∑ e : Fin E, cE e * bitVal (h e)) +
             ((∑ e : Fin E, ∑ i : Fin n,
                ((if (gbm.edges.get e).1 = Fin.castAdd k i then bE e else 0) +
                 (if (gbm.edges.get e).2.1 = Fin.castAdd k i then bE e else 0)) *
                  bitVal (h e) * bitVal (v i)) +
              (∑ r : Fin k, ∑ e : Fin E,
                ((if (gbm.edges.get e).1 = Fin.natAdd n r then bE e else 0) +
                 (if (gbm.edges.get e).2.1 = Fin.natAdd n r then bE e else 0)) *
                  bitVal (d r) * bitVal (h e)))) := by ring
      _ = ((∑ i : Fin n, gbm.bias (Fin.castAdd k i) * bitVal (v i)) +
           (∑ r : Fin k, gbm.bias (Fin.natAdd n r) * bitVal (d r))) +
          ((∑ e : Fin E, sE e) +
           (∑ e : Fin E, dE e * (bitVal (x (gbm.edges.get e).1) +
              bitVal (x (gbm.edges.get e).2.1))) +
           (∑ e : Fin E, cE e * bitVal (h e)) +
           (∑ e : Fin E, bE e * (bitVal (x (gbm.edges.get e).1) +
              bitVal (x (gbm.edges.get e).2.1)) * bitVal (h e))) := by rw [hD, hvh_hd]
      _ = _ := by
            congr 1
            simp_rw [← Finset.sum_add_distrib]
  rw [Finset.mul_sum]
  have hsum_eq :
      (∑ h : Fin E → Fin 2,
        Complex.exp (∑ e : Fin E, sE e) *
          Complex.exp
            ((∑ i : Fin n,
                (gbm.bias (Fin.castAdd k i) +
                  ∑ e : Fin E,
                    ((if (gbm.edges.get e).1 = Fin.castAdd k i then dE e else 0) +
                     (if (gbm.edges.get e).2.1 = Fin.castAdd k i then dE e else 0))) *
                  bitVal (v i)) +
             (∑ e : Fin E, cE e * bitVal (h e)) +
             (∑ r : Fin k,
                (gbm.bias (Fin.natAdd n r) +
                  ∑ e : Fin E,
                    ((if (gbm.edges.get e).1 = Fin.natAdd n r then dE e else 0) +
                     (if (gbm.edges.get e).2.1 = Fin.natAdd n r then dE e else 0))) *
                  bitVal (d r)) +
             (∑ e : Fin E, ∑ i : Fin n,
                ((if (gbm.edges.get e).1 = Fin.castAdd k i then bE e else 0) +
                 (if (gbm.edges.get e).2.1 = Fin.castAdd k i then bE e else 0)) *
                  bitVal (h e) * bitVal (v i)) +
             (∑ r : Fin k, ∑ e : Fin E,
                ((if (gbm.edges.get e).1 = Fin.natAdd n r then bE e else 0) +
                 (if (gbm.edges.get e).2.1 = Fin.natAdd n r then bE e else 0)) *
                  bitVal (d r) * bitVal (h e)))) =
      ∑ h : Fin E → Fin 2,
        Complex.exp (∑ a : Fin (n + k), gbm.bias a * bitVal (x a)) *
          ∏ e : Fin E,
            Complex.exp (sE e + dE e * (bitVal (x (gbm.edges.get e).1) +
                bitVal (x (gbm.edges.get e).2.1)) +
              cE e * bitVal (h e) +
              bE e * (bitVal (x (gbm.edges.get e).1) +
                bitVal (x (gbm.edges.get e).2.1)) * bitVal (h e)) :=
    Finset.sum_congr rfl fun h _ => hterm h
  rw [hsum_eq, ← Finset.mul_sum]
  rw [Complex.exp_add]
  congr 1
  rw [← Fintype.prod_sum (fun (e : Fin E) (h : Fin 2) =>
    Complex.exp (sE e + dE e * (bitVal (x (gbm.edges.get e).1) +
        bitVal (x (gbm.edges.get e).2.1)) +
      cE e * bitVal h +
      bE e * (bitVal (x (gbm.edges.get e).1) +
        bitVal (x (gbm.edges.get e).2.1)) * bitVal h))]
  have hprod_eq :
      (∏ e : Fin E,
        ∑ h : Fin 2,
          Complex.exp (sE e + dE e * (bitVal (x (gbm.edges.get e).1) +
              bitVal (x (gbm.edges.get e).2.1)) +
            cE e * bitVal h +
            bE e * (bitVal (x (gbm.edges.get e).1) +
              bitVal (x (gbm.edges.get e).2.1)) * bitVal h)) =
      ∏ e : Fin E,
        Complex.exp ((gbm.edges.get e).2.2 * bitVal (x (gbm.edges.get e).1) *
          bitVal (x (gbm.edges.get e).2.1)) :=
    Finset.prod_congr rfl fun e _ => hspec e (x (gbm.edges.get e).1) (x (gbm.edges.get e).2.1)
  rw [hprod_eq, ← Complex.exp_sum]
  congr 1
  rw [← List.sum_ofFn]
  congr 1
  apply List.ext_getElem
  · simp [E]
  · intro i h1 h2
    simp [E, x]

end DBM
end RigorousNN
