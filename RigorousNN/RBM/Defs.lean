/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
import Mathlib.Algebra.BigOperators.Fin
import Mathlib.Algebra.BigOperators.Field
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Analysis.Complex.Exponential
import Mathlib.Analysis.SpecialFunctions.Trigonometric.Basic

/-!
# Restricted Boltzmann Machines (binary and spin encodings)

This file defines complex-valued and real-valued Restricted Boltzmann Machines
(RBMs) in both the binary `{0, 1}` encoding (Gao--Duan 2017; Lu--Gao--Duan 2019)
and the spin `{-1, +1}` encoding (Carleo--Troyer 2017; Glasser et al. 2018),
proves exact hidden-unit marginalization, product closure via hidden-layer
concatenation, and exact parameter equivalence between the two encodings.

## Main definitions

* `RigorousNN.RBM.BinaryRBM` — complex binary RBM on `n` visible and `m` hidden units.
* `RigorousNN.RBM.BinaryRBM.eval` — unnormalized amplitude via sum over hidden configs.
* `RigorousNN.RBM.SpinRBM` — complex spin RBM on `n` visible and `m` hidden spins.
* `RigorousNN.RBM.RealBinaryRBM` — real-parameter binary RBM for probability distributions.
-/

open scoped BigOperators

namespace RigorousNN
namespace RBM

/-- Embed a qubit basis index `b : Fin 2` into `{0, 1} ⊂ ℂ`. -/
def bitVal (b : Fin 2) : ℂ := ((b : ℕ) : ℂ)

/-- Embed a qubit basis index `b : Fin 2` into `{-1, +1} ⊂ ℂ` via `2 b - 1`. -/
def spinVal (b : Fin 2) : ℂ := 2 * ((b : ℕ) : ℂ) - 1

@[simp] lemma bitVal_zero : bitVal 0 = 0 := by simp [bitVal]
@[simp] lemma bitVal_one : bitVal 1 = 1 := by simp [bitVal]
@[simp] lemma spinVal_zero : spinVal 0 = -1 := by simp [spinVal]
@[simp] lemma spinVal_one : spinVal 1 = 1 := by norm_num [spinVal]

lemma bitVal_eq_spinVal (b : Fin 2) : bitVal b = (spinVal b + 1) / 2 := by
  fin_cases b <;> norm_num [bitVal, spinVal]

lemma spinVal_eq_bitVal (b : Fin 2) : spinVal b = 2 * bitVal b - 1 := by
  rfl

/-- Move the coefficients of a linear form along a map `f` of index sets. -/
def pushCoeff {ι κ : Type*} [Fintype ι] [DecidableEq κ] (f : ι → κ) (b : ι → ℂ) (i : κ) : ℂ :=
  ∑ p with f p = i, b p

lemma sum_pushCoeff_mul {ι κ : Type*} [Fintype ι] [Fintype κ] [DecidableEq κ] (f : ι → κ)
    (b : ι → ℂ) (x : κ → ℂ) : ∑ i, pushCoeff f b i * x i = ∑ p, b p * x (f p) := by
  simp only [pushCoeff, Finset.sum_mul, Finset.sum_filter]
  rw [Finset.sum_comm]
  simp

/-- A complex-valued Restricted Boltzmann Machine in the binary `{0, 1}` basis
with `n` visible units and `m` hidden units. -/
structure BinaryRBM (n m : ℕ) where
  /-- Global logarithmic prefactor `c` (contributing `exp c`). -/
  scale : ℂ
  /-- Visible-unit biases `a_i`. -/
  visBias : Fin n → ℂ
  /-- Hidden-unit biases `b_j`. -/
  hidBias : Fin m → ℂ
  /-- Visible-hidden couplings `W_{j, i}`. -/
  weights : Fin m → Fin n → ℂ

/-- Unnormalized wave-function amplitude of a binary RBM, defined directly by
summing Boltzmann weights over all `2^m` hidden configurations. -/
noncomputable def BinaryRBM.eval {n m : ℕ} (rbm : BinaryRBM n m)
    (v : Fin n → Fin 2) : ℂ :=
  Complex.exp rbm.scale *
    ∑ h : Fin m → Fin 2,
      Complex.exp
        ((∑ i : Fin n, rbm.visBias i * bitVal (v i)) +
         (∑ j : Fin m, rbm.hidBias j * bitVal (h j)) +
         (∑ j : Fin m, ∑ i : Fin n, rbm.weights j i * bitVal (h j) * bitVal (v i)))

/-- Effective hidden-unit angle `θ_j(v) = b_j + ∑_i W_{j,i} v_i`. -/
def BinaryRBM.theta {n m : ℕ} (rbm : BinaryRBM n m) (v : Fin n → Fin 2) (j : Fin m) : ℂ :=
  rbm.hidBias j + ∑ i : Fin n, rbm.weights j i * bitVal (v i)

/-- Exact analytical marginalization of the hidden layer of a binary RBM. -/
theorem BinaryRBM.eval_eq_prod {n m : ℕ} (rbm : BinaryRBM n m) (v : Fin n → Fin 2) :
    rbm.eval v =
      Complex.exp (rbm.scale + ∑ i : Fin n, rbm.visBias i * bitVal (v i)) *
      ∏ j : Fin m, (1 + Complex.exp (rbm.theta v j)) := by
  unfold BinaryRBM.eval
  rw [Complex.exp_add, mul_assoc]
  congr 1
  have hterm : ∀ h : Fin m → Fin 2,
      Complex.exp
        ((∑ i : Fin n, rbm.visBias i * bitVal (v i)) +
         (∑ j : Fin m, rbm.hidBias j * bitVal (h j)) +
         (∑ j : Fin m, ∑ i : Fin n, rbm.weights j i * bitVal (h j) * bitVal (v i))) =
      Complex.exp (∑ i : Fin n, rbm.visBias i * bitVal (v i)) *
      ∏ j : Fin m, Complex.exp (bitVal (h j) * rbm.theta v j) := by
    intro h
    rw [add_assoc, Complex.exp_add]
    congr 1
    rw [← Finset.sum_add_distrib, Complex.exp_sum]
    congr 1
    ext j
    congr 1
    simp only [BinaryRBM.theta, mul_add, Finset.mul_sum]
    congr 1
    · ring
    · congr 1
      ext i
      ring
  simp_rw [hterm, ← Finset.mul_sum]
  congr 1
  rw [← Fintype.prod_sum (fun j (b : Fin 2) => Complex.exp (bitVal b * rbm.theta v j))]
  congr 1
  ext j
  rw [Fin.sum_univ_two]
  simp [bitVal]

/-- The constant-1 RBM with zero hidden units. -/
def BinaryRBM.one (n : ℕ) : BinaryRBM n 0 where
  scale := 0
  visBias := 0
  hidBias := Fin.elim0
  weights := Fin.elim0

@[simp] lemma BinaryRBM.eval_one (n : ℕ) (v : Fin n → Fin 2) :
    (BinaryRBM.one n).eval v = 1 := by
  rw [BinaryRBM.eval_eq_prod]
  simp [BinaryRBM.one]

/-- Pointwise multiplication of two binary RBMs by adding biases and
concatenating hidden layers. -/
def BinaryRBM.mul {n m₁ m₂ : ℕ}
    (rbm₁ : BinaryRBM n m₁) (rbm₂ : BinaryRBM n m₂) : BinaryRBM n (m₁ + m₂) where
  scale := rbm₁.scale + rbm₂.scale
  visBias := fun i => rbm₁.visBias i + rbm₂.visBias i
  hidBias := Fin.append rbm₁.hidBias rbm₂.hidBias
  weights := Fin.append rbm₁.weights rbm₂.weights

/-- Hidden-layer concatenation multiplies the realized amplitudes pointwise. -/
theorem BinaryRBM.eval_mul {n m₁ m₂ : ℕ}
    (rbm₁ : BinaryRBM n m₁) (rbm₂ : BinaryRBM n m₂) (v : Fin n → Fin 2) :
    (rbm₁.mul rbm₂).eval v = rbm₁.eval v * rbm₂.eval v := by
  simp only [BinaryRBM.eval_eq_prod, BinaryRBM.theta, BinaryRBM.mul, add_mul,
    Finset.sum_add_distrib, Fin.prod_univ_add, Fin.append_left, Fin.append_right, Complex.exp_add]
  ring

/-- Connect the visible unit `p` of an RBM to the unit `f p` of a larger system. The map `f` need
not be injective. -/
def BinaryRBM.comap {n c m : ℕ} (rbm : BinaryRBM c m) (f : Fin c → Fin n) : BinaryRBM n m where
  scale := rbm.scale
  visBias := pushCoeff f rbm.visBias
  hidBias := rbm.hidBias
  weights := fun j => pushCoeff f (rbm.weights j)

@[simp] lemma BinaryRBM.eval_comap {n c m : ℕ} (rbm : BinaryRBM c m) (f : Fin c → Fin n)
    (v : Fin n → Fin 2) : (rbm.comap f).eval v = rbm.eval (v ∘ f) := by
  simp only [BinaryRBM.eval_eq_prod, BinaryRBM.theta, BinaryRBM.comap, Function.comp_apply,
    sum_pushCoeff_mul f _ fun i => bitVal (v i)]

/-- A finite product of RBMs is an RBM. -/
lemma BinaryRBM.exists_prod {n K : ℕ} (m : Fin K → ℕ) (rbm : (u : Fin K) → BinaryRBM n (m u)) :
    ∃ r : BinaryRBM n (∑ u, m u), ∀ v, r.eval v = ∏ u, (rbm u).eval v := by
  induction K with
  | zero => exact ⟨BinaryRBM.one n, fun v => (BinaryRBM.eval_one n v).trans (by simp)⟩
  | succ K ih =>
    obtain ⟨r, hr⟩ := ih _ fun u => rbm u.castSucc
    rw [Fin.sum_univ_castSucc]
    exact ⟨r.mul (rbm (Fin.last K)), fun v => by
      rw [BinaryRBM.eval_mul, hr, Fin.prod_univ_castSucc]⟩

/-- A product over a finite set of factors with at most `k` hidden units each. -/
lemma BinaryRBM.exists_finset_prod_le {ι : Type*} {n k : ℕ} (s : Finset ι)
    (F : ι → (Fin n → Fin 2) → ℂ)
    (h : ∀ i ∈ s, ∃ (m : ℕ) (r : BinaryRBM n m), m ≤ k ∧ ∀ v, r.eval v = F i v) :
    ∃ (m : ℕ) (r : BinaryRBM n m), m ≤ k * s.card ∧ ∀ v, r.eval v = ∏ i ∈ s, F i v := by
  classical
  induction s using Finset.induction_on with
  | empty => exact ⟨0, BinaryRBM.one n, by simp, by simp⟩
  | insert a s ha ih =>
    obtain ⟨m, r, hm, hr⟩ := ih fun i hi => h i (Finset.mem_insert_of_mem hi)
    obtain ⟨m', r', hm', hr'⟩ := h a (Finset.mem_insert_self a s)
    refine ⟨m + m', r.mul r', ?_, fun v => ?_⟩
    · rw [Finset.card_insert_of_notMem ha, mul_add_one]
      omega
    · rw [BinaryRBM.eval_mul, hr, hr', Finset.prod_insert ha, mul_comm]

/-- A product over a finite set of factors with `k` hidden units each. -/
lemma BinaryRBM.exists_finset_prod {ι : Type*} {n k : ℕ} (s : Finset ι)
    (F : ι → (Fin n → Fin 2) → ℂ)
    (h : ∀ i ∈ s, ∃ r : BinaryRBM n k, ∀ v, r.eval v = F i v) :
    ∃ r : BinaryRBM n (k * s.card), ∀ v, r.eval v = ∏ i ∈ s, F i v := by
  classical
  induction s using Finset.induction_on with
  | empty => exact ⟨BinaryRBM.one n, by simp⟩
  | insert a s ha ih =>
    obtain ⟨r, hr⟩ := ih fun i hi => h i (Finset.mem_insert_of_mem hi)
    obtain ⟨r', hr'⟩ := h a (Finset.mem_insert_self a s)
    rw [Finset.card_insert_of_notMem ha, mul_add_one]
    exact ⟨r.mul r', fun v => by
      rw [BinaryRBM.eval_mul, hr, hr', Finset.prod_insert ha, mul_comm]⟩

/-- A complex-valued Restricted Boltzmann Machine in the spin `{-1, +1}` basis. -/
structure SpinRBM (n m : ℕ) where
  /-- Global logarithmic prefactor. -/
  scale : ℂ
  /-- Visible spin biases. -/
  visBias : Fin n → ℂ
  /-- Hidden spin biases. -/
  hidBias : Fin m → ℂ
  /-- Spin-spin couplings `W_{j, i}`. -/
  weights : Fin m → Fin n → ℂ

/-- Effective hidden-spin angle `θ_j(s) = b_j + ∑_i W_{j,i} s_i`. -/
def SpinRBM.theta {n m : ℕ} (rbm : SpinRBM n m) (v : Fin n → Fin 2) (j : Fin m) : ℂ :=
  rbm.hidBias j + ∑ i : Fin n, rbm.weights j i * spinVal (v i)

/-- Unnormalized wave-function amplitude of a spin RBM, defined by summing over
hidden spin configurations `h ∈ {-1, +1}^m`. -/
noncomputable def SpinRBM.eval {n m : ℕ} (rbm : SpinRBM n m)
    (v : Fin n → Fin 2) : ℂ :=
  Complex.exp rbm.scale *
    ∑ h : Fin m → Fin 2,
      Complex.exp
        ((∑ i : Fin n, rbm.visBias i * spinVal (v i)) +
         (∑ j : Fin m, rbm.hidBias j * spinVal (h j)) +
         (∑ j : Fin m, ∑ i : Fin n, rbm.weights j i * spinVal (h j) * spinVal (v i)))

/-- Exact hidden-spin marginalization producing `∏_j 2 cosh(θ_j(s))`. -/
theorem SpinRBM.eval_eq_prod {n m : ℕ} (rbm : SpinRBM n m) (v : Fin n → Fin 2) :
    rbm.eval v =
      Complex.exp (rbm.scale + ∑ i : Fin n, rbm.visBias i * spinVal (v i)) *
      ∏ j : Fin m, (2 * Complex.cosh (rbm.theta v j)) := by
  unfold SpinRBM.eval
  rw [Complex.exp_add, mul_assoc]
  congr 1
  have hterm : ∀ h : Fin m → Fin 2,
      Complex.exp
        ((∑ i : Fin n, rbm.visBias i * spinVal (v i)) +
         (∑ j : Fin m, rbm.hidBias j * spinVal (h j)) +
         (∑ j : Fin m, ∑ i : Fin n, rbm.weights j i * spinVal (h j) * spinVal (v i))) =
      Complex.exp (∑ i : Fin n, rbm.visBias i * spinVal (v i)) *
      ∏ j : Fin m, Complex.exp (spinVal (h j) * rbm.theta v j) := by
    intro h
    rw [add_assoc, Complex.exp_add]
    congr 1
    rw [← Finset.sum_add_distrib, Complex.exp_sum]
    congr 1
    ext j
    congr 1
    simp only [SpinRBM.theta, mul_add, Finset.mul_sum]
    congr 1
    · ring
    · congr 1
      ext i
      ring
  simp_rw [hterm, ← Finset.mul_sum]
  congr 1
  rw [← Fintype.prod_sum (fun j (b : Fin 2) => Complex.exp (spinVal b * rbm.theta v j))]
  congr 1
  ext j
  rw [Fin.sum_univ_two]
  simp only [spinVal_zero, spinVal_one, neg_one_mul, one_mul, Complex.cosh]
  ring

/-- The constant-1 spin RBM with zero hidden units. -/
def SpinRBM.one (n : ℕ) : SpinRBM n 0 where
  scale := 0
  visBias := 0
  hidBias := Fin.elim0
  weights := Fin.elim0

@[simp] lemma SpinRBM.eval_one (n : ℕ) (v : Fin n → Fin 2) :
    (SpinRBM.one n).eval v = 1 := by
  rw [SpinRBM.eval_eq_prod]
  simp [SpinRBM.one]

/-- Pointwise multiplication of two spin RBMs by adding biases and
concatenating hidden layers. -/
def SpinRBM.mul {n m₁ m₂ : ℕ}
    (rbm₁ : SpinRBM n m₁) (rbm₂ : SpinRBM n m₂) : SpinRBM n (m₁ + m₂) where
  scale := rbm₁.scale + rbm₂.scale
  visBias := fun i => rbm₁.visBias i + rbm₂.visBias i
  hidBias := Fin.append rbm₁.hidBias rbm₂.hidBias
  weights := Fin.append rbm₁.weights rbm₂.weights

/-- Hidden-layer concatenation multiplies spin-RBM amplitudes pointwise. -/
theorem SpinRBM.eval_mul {n m₁ m₂ : ℕ}
    (rbm₁ : SpinRBM n m₁) (rbm₂ : SpinRBM n m₂) (v : Fin n → Fin 2) :
    (rbm₁.mul rbm₂).eval v = rbm₁.eval v * rbm₂.eval v := by
  simp only [SpinRBM.eval_eq_prod, SpinRBM.theta, SpinRBM.mul, add_mul,
    Finset.sum_add_distrib, Fin.prod_univ_add, Fin.append_left, Fin.append_right, Complex.exp_add]
  ring

/-- Connect the visible spin `p` of an RBM to the spin `f p` of a larger system. The map `f` need
not be injective. -/
def SpinRBM.comap {n c m : ℕ} (rbm : SpinRBM c m) (f : Fin c → Fin n) : SpinRBM n m where
  scale := rbm.scale
  visBias := pushCoeff f rbm.visBias
  hidBias := rbm.hidBias
  weights := fun j => pushCoeff f (rbm.weights j)

@[simp] lemma SpinRBM.eval_comap {n c m : ℕ} (rbm : SpinRBM c m) (f : Fin c → Fin n)
    (v : Fin n → Fin 2) : (rbm.comap f).eval v = rbm.eval (v ∘ f) := by
  simp only [SpinRBM.eval_eq_prod, SpinRBM.theta, SpinRBM.comap, Function.comp_apply,
    sum_pushCoeff_mul f _ fun i => spinVal (v i)]

/-- A product over a finite set of factors with at most `k` hidden units each. -/
lemma SpinRBM.exists_finset_prod_le {ι : Type*} {n k : ℕ} (s : Finset ι)
    (F : ι → (Fin n → Fin 2) → ℂ)
    (h : ∀ i ∈ s, ∃ (m : ℕ) (r : SpinRBM n m), m ≤ k ∧ ∀ v, r.eval v = F i v) :
    ∃ (m : ℕ) (r : SpinRBM n m), m ≤ k * s.card ∧ ∀ v, r.eval v = ∏ i ∈ s, F i v := by
  classical
  induction s using Finset.induction_on with
  | empty => exact ⟨0, SpinRBM.one n, by simp, by simp⟩
  | insert a s ha ih =>
    obtain ⟨m, r, hm, hr⟩ := ih fun i hi => h i (Finset.mem_insert_of_mem hi)
    obtain ⟨m', r', hm', hr'⟩ := h a (Finset.mem_insert_self a s)
    refine ⟨m + m', r.mul r', ?_, fun v => ?_⟩
    · rw [Finset.card_insert_of_notMem ha, mul_add_one]
      omega
    · rw [SpinRBM.eval_mul, hr, hr', Finset.prod_insert ha, mul_comm]

/-- A product over a finite set of factors with `k` hidden units each. -/
lemma SpinRBM.exists_finset_prod {ι : Type*} {n k : ℕ} (s : Finset ι)
    (F : ι → (Fin n → Fin 2) → ℂ)
    (h : ∀ i ∈ s, ∃ r : SpinRBM n k, ∀ v, r.eval v = F i v) :
    ∃ r : SpinRBM n (k * s.card), ∀ v, r.eval v = ∏ i ∈ s, F i v := by
  classical
  induction s using Finset.induction_on with
  | empty => exact ⟨SpinRBM.one n, by simp⟩
  | insert a s ha ih =>
    obtain ⟨r, hr⟩ := ih fun i hi => h i (Finset.mem_insert_of_mem hi)
    obtain ⟨r', hr'⟩ := h a (Finset.mem_insert_self a s)
    rw [Finset.card_insert_of_notMem ha, mul_add_one]
    exact ⟨r.mul r', fun v => by
      rw [SpinRBM.eval_mul, hr, hr', Finset.prod_insert ha, mul_comm]⟩

/-- Convert a binary `{0, 1}` RBM to an equivalent spin `{-1, +1}` RBM with the
same hidden-unit count `m`. -/
noncomputable def binaryToSpin {n m : ℕ} (rbm : BinaryRBM n m) : SpinRBM n m where
  scale :=
    rbm.scale
    + (∑ i : Fin n, rbm.visBias i) / 2
    + (∑ j : Fin m, rbm.hidBias j) / 2
    + (∑ j : Fin m, ∑ i : Fin n, rbm.weights j i) / 4
  visBias := fun i => rbm.visBias i / 2 + (∑ j : Fin m, rbm.weights j i) / 4
  hidBias := fun j => rbm.hidBias j / 2 + (∑ i : Fin n, rbm.weights j i) / 4
  weights := fun j i => rbm.weights j i / 4

/-- `binaryToSpin` preserves the RBM amplitude identically on every configuration. -/
theorem binaryToSpin_eval {n m : ℕ} (rbm : BinaryRBM n m) (v : Fin n → Fin 2) :
    (binaryToSpin rbm).eval v = rbm.eval v := by
  unfold SpinRBM.eval BinaryRBM.eval
  rw [Finset.mul_sum, Finset.mul_sum]
  congr 1
  ext h
  rw [← Complex.exp_add, ← Complex.exp_add]
  congr 1
  simp only [binaryToSpin]
  have h1 : ∑ i : Fin n, rbm.visBias i * bitVal (v i) =
      (∑ i : Fin n, rbm.visBias i) / 2 +
      ∑ i : Fin n, (rbm.visBias i / 2) * spinVal (v i) := by
    rw [Finset.sum_div, ← Finset.sum_add_distrib]
    congr 1; ext i; rw [bitVal_eq_spinVal]; ring
  have h2 : ∑ j : Fin m, rbm.hidBias j * bitVal (h j) =
      (∑ j : Fin m, rbm.hidBias j) / 2 +
      ∑ j : Fin m, (rbm.hidBias j / 2) * spinVal (h j) := by
    rw [Finset.sum_div, ← Finset.sum_add_distrib]
    congr 1; ext j; rw [bitVal_eq_spinVal]; ring
  have h3 : ∑ j : Fin m, ∑ i : Fin n, rbm.weights j i * bitVal (h j) * bitVal (v i) =
      (∑ j : Fin m, ∑ i : Fin n, rbm.weights j i) / 4 +
      (∑ i : Fin n, ((∑ j : Fin m, rbm.weights j i) / 4) * spinVal (v i)) +
      (∑ j : Fin m, ((∑ i : Fin n, rbm.weights j i) / 4) * spinVal (h j)) +
      (∑ j : Fin m, ∑ i : Fin n, (rbm.weights j i / 4) * spinVal (h j) * spinVal (v i)) := by
    have hswap :
        ∑ i : Fin n, ((∑ j : Fin m, rbm.weights j i) / 4) * spinVal (v i) =
        ∑ j : Fin m, ∑ i : Fin n, (rbm.weights j i / 4) * spinVal (v i) := by
      simp_rw [Finset.sum_div, Finset.sum_mul]
      rw [Finset.sum_comm]
    rw [hswap]
    have hpull :
        (∑ j : Fin m, ∑ i : Fin n, rbm.weights j i) / 4 +
        (∑ j : Fin m, ∑ i : Fin n, (rbm.weights j i / 4) * spinVal (v i)) +
        (∑ j : Fin m, ((∑ i : Fin n, rbm.weights j i) / 4) * spinVal (h j)) +
        (∑ j : Fin m, ∑ i : Fin n, (rbm.weights j i / 4) * spinVal (h j) * spinVal (v i)) =
        ∑ j : Fin m, ∑ i : Fin n,
          (rbm.weights j i / 4 + (rbm.weights j i / 4) * spinVal (v i) +
            (rbm.weights j i / 4) * spinVal (h j) +
            (rbm.weights j i / 4) * spinVal (h j) * spinVal (v i)) := by
      have h1 : (∑ j : Fin m, ∑ i : Fin n, rbm.weights j i) / 4 =
          ∑ j : Fin m, ∑ i : Fin n, rbm.weights j i / 4 := by
        simp_rw [Finset.sum_div]
      have h2 : ∑ j : Fin m, ((∑ i : Fin n, rbm.weights j i) / 4) * spinVal (h j) =
          ∑ j : Fin m, ∑ i : Fin n, (rbm.weights j i / 4) * spinVal (h j) := by
        congr 1; ext j
        rw [Finset.sum_div, Finset.sum_mul]
      rw [h1, h2]
      simp_rw [← Finset.sum_add_distrib]
    rw [hpull]
    refine Finset.sum_congr rfl fun j _ => Finset.sum_congr rfl fun i _ => ?_
    rw [bitVal_eq_spinVal, bitVal_eq_spinVal]
    ring
  rw [h1, h2, h3]
  simp_rw [add_mul, Finset.sum_add_distrib]
  ring

/-- Convert a spin `{-1, +1}` RBM to an equivalent binary `{0, 1}` RBM with the
same hidden-unit count `m`. -/
def spinToBinary {n m : ℕ} (rbm : SpinRBM n m) : BinaryRBM n m where
  scale :=
    rbm.scale
    - (∑ i : Fin n, rbm.visBias i)
    - (∑ j : Fin m, rbm.hidBias j)
    + (∑ j : Fin m, ∑ i : Fin n, rbm.weights j i)
  visBias := fun i => 2 * rbm.visBias i - 2 * ∑ j : Fin m, rbm.weights j i
  hidBias := fun j => 2 * rbm.hidBias j - 2 * ∑ i : Fin n, rbm.weights j i
  weights := fun j i => 4 * rbm.weights j i

/-- `spinToBinary` preserves the RBM amplitude identically on every configuration. -/
theorem spinToBinary_eval {n m : ℕ} (rbm : SpinRBM n m) (v : Fin n → Fin 2) :
    (spinToBinary rbm).eval v = rbm.eval v := by
  unfold BinaryRBM.eval SpinRBM.eval
  rw [Finset.mul_sum, Finset.mul_sum]
  congr 1
  ext h
  rw [← Complex.exp_add, ← Complex.exp_add]
  congr 1
  simp only [spinToBinary]
  have h1 : ∑ i : Fin n, rbm.visBias i * spinVal (v i) =
      (∑ i : Fin n, (2 * rbm.visBias i) * bitVal (v i)) - ∑ i : Fin n, rbm.visBias i := by
    rw [← Finset.sum_sub_distrib]
    congr 1; ext i; rw [spinVal_eq_bitVal]; ring
  have h2 : ∑ j : Fin m, rbm.hidBias j * spinVal (h j) =
      (∑ j : Fin m, (2 * rbm.hidBias j) * bitVal (h j)) - ∑ j : Fin m, rbm.hidBias j := by
    rw [← Finset.sum_sub_distrib]
    congr 1; ext j; rw [spinVal_eq_bitVal]; ring
  have h3 : ∑ j : Fin m, ∑ i : Fin n, rbm.weights j i * spinVal (h j) * spinVal (v i) =
      (∑ j : Fin m, ∑ i : Fin n, rbm.weights j i) -
      (∑ i : Fin n, (2 * ∑ j : Fin m, rbm.weights j i) * bitVal (v i)) -
      (∑ j : Fin m, (2 * ∑ i : Fin n, rbm.weights j i) * bitVal (h j)) +
      (∑ j : Fin m, ∑ i : Fin n, (4 * rbm.weights j i) * bitVal (h j) * bitVal (v i)) := by
    have hswap :
        ∑ i : Fin n, (2 * ∑ j : Fin m, rbm.weights j i) * bitVal (v i) =
        ∑ j : Fin m, ∑ i : Fin n, (2 * rbm.weights j i) * bitVal (v i) := by
      simp_rw [Finset.mul_sum, Finset.sum_mul]
      rw [Finset.sum_comm]
    rw [hswap]
    have hpull :
        (∑ j : Fin m, ∑ i : Fin n, rbm.weights j i) -
        (∑ j : Fin m, ∑ i : Fin n, (2 * rbm.weights j i) * bitVal (v i)) -
        (∑ j : Fin m, (2 * ∑ i : Fin n, rbm.weights j i) * bitVal (h j)) +
        (∑ j : Fin m, ∑ i : Fin n, (4 * rbm.weights j i) * bitVal (h j) * bitVal (v i)) =
        ∑ j : Fin m, ∑ i : Fin n,
          (rbm.weights j i - (2 * rbm.weights j i) * bitVal (v i) -
            (2 * rbm.weights j i) * bitVal (h j) +
            (4 * rbm.weights j i) * bitVal (h j) * bitVal (v i)) := by
      have hmid :
          ∑ j : Fin m, (2 * ∑ i : Fin n, rbm.weights j i) * bitVal (h j) =
          ∑ j : Fin m, ∑ i : Fin n, (2 * rbm.weights j i) * bitVal (h j) := by
        congr 1; ext j
        rw [Finset.mul_sum, Finset.sum_mul]
      rw [hmid]
      simp_rw [← Finset.sum_sub_distrib, ← Finset.sum_add_distrib]
    rw [hpull]
    congr 1; ext j
    congr 1; ext i
    rw [spinVal_eq_bitVal, spinVal_eq_bitVal]
    ring
  rw [h1, h2, h3]
  simp_rw [sub_mul, Finset.sum_sub_distrib]
  ring

/-- A real-valued binary RBM defining a strictly positive unnormalized measure
and normalized probability distribution on `{0, 1}^n`. -/
structure RealBinaryRBM (n m : ℕ) where
  /-- Visible biases. -/
  visBias : Fin n → ℝ
  /-- Hidden biases. -/
  hidBias : Fin m → ℝ
  /-- Visible-hidden couplings. -/
  weights : Fin m → Fin n → ℝ

/-- Real binary coordinate embedding `Fin 2 → ℝ`. -/
def bitReal (b : Fin 2) : ℝ := ((b : ℕ) : ℝ)

/-- Effective real hidden-unit angle. -/
def RealBinaryRBM.theta {n m : ℕ} (rbm : RealBinaryRBM n m) (v : Fin n → Fin 2) (j : Fin m) : ℝ :=
  rbm.hidBias j + ∑ i : Fin n, rbm.weights j i * bitReal (v i)

/-- Unnormalized positive Boltzmann weight of a real binary RBM. -/
noncomputable def RealBinaryRBM.weight {n m : ℕ} (rbm : RealBinaryRBM n m)
    (v : Fin n → Fin 2) : ℝ :=
  ∑ h : Fin m → Fin 2,
    Real.exp
      ((∑ i : Fin n, rbm.visBias i * bitReal (v i)) +
       (∑ j : Fin m, rbm.hidBias j * bitReal (h j)) +
       (∑ j : Fin m, ∑ i : Fin n, rbm.weights j i * bitReal (h j) * bitReal (v i)))

/-- Exact hidden-unit marginalization for a real binary RBM. -/
theorem RealBinaryRBM.weight_eq_prod {n m : ℕ} (rbm : RealBinaryRBM n m)
    (v : Fin n → Fin 2) :
    rbm.weight v =
      Real.exp (∑ i : Fin n, rbm.visBias i * bitReal (v i)) *
      ∏ j : Fin m, (1 + Real.exp (rbm.theta v j)) := by
  unfold RealBinaryRBM.weight
  have hterm : ∀ h : Fin m → Fin 2,
      Real.exp
        ((∑ i : Fin n, rbm.visBias i * bitReal (v i)) +
         (∑ j : Fin m, rbm.hidBias j * bitReal (h j)) +
         (∑ j : Fin m, ∑ i : Fin n, rbm.weights j i * bitReal (h j) * bitReal (v i))) =
      Real.exp (∑ i : Fin n, rbm.visBias i * bitReal (v i)) *
      ∏ j : Fin m, Real.exp (bitReal (h j) * rbm.theta v j) := by
    intro h
    rw [add_assoc, Real.exp_add]
    congr 1
    rw [← Finset.sum_add_distrib, Real.exp_sum]
    congr 1
    ext j
    congr 1
    simp only [RealBinaryRBM.theta, mul_add, Finset.mul_sum]
    congr 1
    · ring
    · congr 1; ext i; ring
  simp_rw [hterm, ← Finset.mul_sum]
  congr 1
  rw [← Fintype.prod_sum (fun j (b : Fin 2) => Real.exp (bitReal b * rbm.theta v j))]
  congr 1
  ext j
  rw [Fin.sum_univ_two]
  simp [bitReal]

lemma RealBinaryRBM.weight_pos {n m : ℕ} (rbm : RealBinaryRBM n m) (v : Fin n → Fin 2) :
    0 < rbm.weight v := by
  rw [rbm.weight_eq_prod]
  exact mul_pos (Real.exp_pos _)
    (Finset.prod_pos fun j _ => by linarith [Real.exp_pos (rbm.theta v j)])

/-- Partition function `Z = ∑_v weight(v)` of a real binary RBM. -/
noncomputable def RealBinaryRBM.partition {n m : ℕ} (rbm : RealBinaryRBM n m) : ℝ :=
  ∑ v : Fin n → Fin 2, rbm.weight v

lemma RealBinaryRBM.partition_pos {n m : ℕ} (rbm : RealBinaryRBM n m) :
    0 < rbm.partition := by
  unfold RealBinaryRBM.partition
  exact Finset.sum_pos (fun v _ => rbm.weight_pos v) Finset.univ_nonempty

/-- Normalized probability distribution `q(v) = weight(v) / Z` of a real binary RBM. -/
noncomputable def RealBinaryRBM.probDist {n m : ℕ} (rbm : RealBinaryRBM n m)
    (v : Fin n → Fin 2) : ℝ :=
  rbm.weight v / rbm.partition

lemma RealBinaryRBM.probDist_pos {n m : ℕ} (rbm : RealBinaryRBM n m) (v : Fin n → Fin 2) :
    0 < rbm.probDist v :=
  div_pos (rbm.weight_pos v) rbm.partition_pos

lemma RealBinaryRBM.sum_probDist {n m : ℕ} (rbm : RealBinaryRBM n m) :
    ∑ v : Fin n → Fin 2, rbm.probDist v = 1 := by
  simp only [RealBinaryRBM.probDist, ← Finset.sum_div]
  exact div_self (ne_of_gt rbm.partition_pos)

end RBM
end RigorousNN
