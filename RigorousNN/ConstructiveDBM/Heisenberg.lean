/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
import Mathlib.LinearAlgebra.Matrix.Kronecker
import QICLean.Channel.LorentzNormalForm.SpinorExponential
import QICLean.ManyBody.Sites.Lattice.Edge
import RigorousNN.ConstructiveDBM.Gadgets

/-!
# Constructive Exact DBM Bond Propagator for the Heisenberg Model (1d-3h)

Following Carleo, Nomura & Imada (Nat. Commun. 2018, `arXiv:1802.09558`,
Section "1 deep, 3 hidden (1d-3h) representation"), this file:

1. Connects the bipartite-gauge antiferromagnetic Heisenberg bond propagator
   directly to QICLean's Pauli matrices (`SpinCover.pauli`) and cubic
   matrix-exponential theorem (`Wolf.exp_smul_eq_of_cubic_smul`):
   * `bipartiteGauge_conjugation` — `(I ⊗ σ^z)(σ^x ⊗ σ^x + σ^y ⊗ σ^y)(I ⊗ σ^z)`
     negates `σ^x ⊗ σ^x + σ^y ⊗ σ^y` while preserving `σ^z ⊗ σ^z`.
   * `heisenbergBondMatrix_eq_exp` — exact matrix exponential
     `exp(δτ (Jxy (σ^x ⊗ σ^x + σ^y ⊗ σ^y) - Jz (σ^z ⊗ σ^z)))`.
2. Proves `heisenbergBond1d3h_dbm`: applying this bond propagator on any pair
   of distinct sites `l ≠ m` to an arbitrary `SpinDeepBM n M M'` (arbitrary
   biases, `Jxy > 0, δτ > 0`, any `Jz : ℝ`) is realized identically by a
   `SpinDeepBM n (M + 3) (M' + 1)`.
-/

open scoped BigOperators Matrix Kronecker

namespace RigorousNN
namespace ConstructiveDBM

open RigorousNN.RBM
open RigorousNN.DBM

/-! ### QICLean Pauli-exponential derivation of the Heisenberg bond propagator -/

/-- The 2-qubit XY exchange generator `q = (1/2) (σ^x ⊗ σ^x + σ^y ⊗ σ^y)` built
from `SpinCover.pauli` in QICLean. -/
noncomputable def xySwapGen : Matrix (Fin 2 × Fin 2) (Fin 2 × Fin 2) ℂ :=
  (1 / 2 : ℂ) • (SpinCover.pauli 0 ⊗ₖ SpinCover.pauli 0 + SpinCover.pauli 1 ⊗ₖ SpinCover.pauli 1)

/-- The 2-qubit Ising generator `σ^z ⊗ σ^z` built from `SpinCover.pauli 2`. -/
def zzGen : Matrix (Fin 2 × Fin 2) (Fin 2 × Fin 2) ℂ :=
  SpinCover.pauli 2 ⊗ₖ SpinCover.pauli 2

/-- Bipartite sublattice `π`-rotation around the `z`-axis flips the sign of the
XY interaction `σ^x ⊗ σ^x + σ^y ⊗ σ^y` while preserving `σ^z ⊗ σ^z`. -/
theorem bipartiteGauge_conjugation :
    let U : Matrix (Fin 2 × Fin 2) (Fin 2 × Fin 2) ℂ :=
      (1 : Matrix (Fin 2) (Fin 2) ℂ) ⊗ₖ SpinCover.pauli 2
    U * xySwapGen * U = -xySwapGen ∧ U * zzGen * U = zzGen := by
  constructor
  · ext ⟨i₁, i₂⟩ ⟨j₁, j₂⟩
    fin_cases i₁ <;> fin_cases i₂ <;> fin_cases j₁ <;> fin_cases j₂ <;>
      simp [xySwapGen, SpinCover.pauli, Matrix.mul_apply, Fintype.sum_prod_type,
        Fin.sum_univ_two, Matrix.kroneckerMap_apply, Matrix.one_apply]
  · ext ⟨i₁, i₂⟩ ⟨j₁, j₂⟩
    fin_cases i₁ <;> fin_cases i₂ <;> fin_cases j₁ <;> fin_cases j₂ <;>
      simp [zzGen, SpinCover.pauli, Matrix.mul_apply, Fintype.sum_prod_type,
        Fin.sum_univ_two, Matrix.kroneckerMap_apply, Matrix.one_apply]

lemma xySwapGen_cube : xySwapGen ^ 3 = xySwapGen := by
  ext ⟨i₁, i₂⟩ ⟨j₁, j₂⟩
  fin_cases i₁ <;> fin_cases i₂ <;> fin_cases j₁ <;> fin_cases j₂ <;>
    simp [xySwapGen, pow_succ, SpinCover.pauli, Matrix.mul_apply, Fintype.sum_prod_type,
      Fin.sum_univ_two, Matrix.kroneckerMap_apply] <;> ring

lemma zzGen_sq : zzGen ^ 2 = 1 := by
  ext ⟨i₁, i₂⟩ ⟨j₁, j₂⟩
  fin_cases i₁ <;> fin_cases i₂ <;> fin_cases j₁ <;> fin_cases j₂ <;>
    simp [zzGen, pow_two, SpinCover.pauli, Matrix.mul_apply, Fintype.sum_prod_type,
      Fin.sum_univ_two, Matrix.kroneckerMap_apply]

lemma xySwapGen_apply (a b c d : Fin 2) :
    xySwapGen (a, b) (c, d) = if a ≠ b ∧ c = b ∧ d = a then 1 else 0 := by
  fin_cases a <;> fin_cases b <;> fin_cases c <;> fin_cases d <;>
    simp [xySwapGen, SpinCover.pauli, Matrix.kroneckerMap_apply] <;> ring

lemma xySwapGen_sq_apply (a b c d : Fin 2) :
    (xySwapGen ^ 2) (a, b) (c, d) = if a ≠ b ∧ c = a ∧ d = b then 1 else 0 := by
  fin_cases a <;> fin_cases b <;> fin_cases c <;> fin_cases d <;>
    simp [pow_two, Matrix.mul_apply, Fintype.sum_prod_type, Fin.sum_univ_two, xySwapGen_apply]

lemma zzGen_apply (a b c d : Fin 2) :
    zzGen (a, b) (c, d) =
      if c = a ∧ d = b then (if a = b then 1 else -1) else 0 := by
  fin_cases a <;> fin_cases b <;> fin_cases c <;> fin_cases d <;>
    simp [zzGen, SpinCover.pauli, Matrix.kroneckerMap_apply]

lemma commute_xySwapGen_zzGen : Commute xySwapGen zzGen := by
  unfold Commute SemiconjBy
  ext ⟨i₁, i₂⟩ ⟨j₁, j₂⟩
  fin_cases i₁ <;> fin_cases i₂ <;> fin_cases j₁ <;> fin_cases j₂ <;>
    simp [xySwapGen, zzGen, SpinCover.pauli, Matrix.mul_apply, Fintype.sum_prod_type,
      Fin.sum_univ_two, Matrix.kroneckerMap_apply]

/-- Explicit 2-qubit bipartite-gauge Heisenberg bond propagator matrix
`exp(2 Jxy δτ xySwapGen - Jz δτ zzGen)`. -/
noncomputable def heisenbergBondMatrix (Jxy Jz δτ : ℝ) :
    Matrix (Fin 2 × Fin 2) (Fin 2 × Fin 2) ℂ :=
  let _ : NormedRing (Matrix (Fin 2 × Fin 2) (Fin 2 × Fin 2) ℂ) := Matrix.linftyOpNormedRing
  let _ : NormedAlgebra ℝ (Matrix (Fin 2 × Fin 2) (Fin 2 × Fin 2) ℂ) :=
    Matrix.linftyOpNormedAlgebra
  NormedSpace.exp ((2 * Jxy * δτ) • xySwapGen + (-(Jz * δτ)) • zzGen)

/-- Closed-form matrix entries of `heisenbergBondMatrix`, derived directly from
`Wolf.exp_smul_eq_of_cubic_smul` and `Wolf.exp_smul_eq_of_sq_smul` in QICLean. -/
theorem heisenbergBondMatrix_apply (Jxy Jz δτ : ℝ) (a b c d : Fin 2) :
    heisenbergBondMatrix Jxy Jz δτ (a, b) (c, d) =
      if a = b then
        if c = a ∧ d = b then Complex.exp (-(Jz * δτ : ℂ)) else 0
      else
        if c = a ∧ d = b then
          Complex.exp (Jz * δτ : ℂ) * Complex.cosh (2 * Jxy * δτ : ℂ)
        else if c = b ∧ d = a then
          Complex.exp (Jz * δτ : ℂ) * Complex.sinh (2 * Jxy * δτ : ℂ)
        else 0 := by
  let _ : NormedRing (Matrix (Fin 2 × Fin 2) (Fin 2 × Fin 2) ℂ) := Matrix.linftyOpNormedRing
  let _ : NormedAlgebra ℝ (Matrix (Fin 2 × Fin 2) (Fin 2 × Fin 2) ℂ) :=
    Matrix.linftyOpNormedAlgebra
  let _ : NormedAlgebra ℚ (Matrix (Fin 2 × Fin 2) (Fin 2 × Fin 2) ℂ) :=
    Matrix.linftyOpNormedAlgebra
  have hcomm : Commute ((2 * Jxy * δτ) • xySwapGen) ((-(Jz * δτ)) • zzGen) :=
    (commute_xySwapGen_zzGen.smul_left _).smul_right _
  have hexp_xy :
      NormedSpace.exp ((2 * Jxy * δτ) • xySwapGen) =
        1 + (Real.cosh (2 * Jxy * δτ) - 1) • xySwapGen ^ 2 +
          Real.sinh (2 * Jxy * δτ) • xySwapGen := by
    apply Wolf.exp_smul_eq_of_cubic_smul xySwapGen 1 (2 * Jxy * δτ)
    · simpa using xySwapGen_cube
    · simpa using Wolf.hasSum_cosh_sub_one (2 * Jxy * δτ)
    · simpa using Real.hasSum_sinh (2 * Jxy * δτ)
  have hexp_zz :
      NormedSpace.exp ((-(Jz * δτ)) • zzGen) =
        Real.cosh (-(Jz * δτ)) • (1 : Matrix (Fin 2 × Fin 2) (Fin 2 × Fin 2) ℂ) +
          Real.sinh (-(Jz * δτ)) • zzGen := by
    apply Wolf.exp_smul_eq_of_sq_smul zzGen 1 (-(Jz * δτ))
    · simpa using zzGen_sq
    · simpa using Real.hasSum_cosh (-(Jz * δτ))
    · simpa using Real.hasSum_sinh (-(Jz * δτ))
  have hmat : heisenbergBondMatrix Jxy Jz δτ =
      NormedSpace.exp ((2 * Jxy * δτ) • xySwapGen) *
        NormedSpace.exp ((-(Jz * δτ)) • zzGen) := by
    unfold heisenbergBondMatrix
    exact NormedSpace.exp_add_of_commute hcomm
  rw [hmat, hexp_xy, hexp_zz]
  have hpos : (Real.cosh (-(Jz * δτ)) : ℂ) + (Real.sinh (-(Jz * δτ)) : ℂ) =
      Complex.exp (-(Jz * δτ : ℂ)) := by
    rw [← Complex.ofReal_add, Real.cosh_add_sinh, Complex.ofReal_exp]; push_cast; rfl
  have hneg : (Real.cosh (-(Jz * δτ)) : ℂ) - (Real.sinh (-(Jz * δτ)) : ℂ) =
      Complex.exp (Jz * δτ : ℂ) := by
    rw [← Complex.ofReal_sub, Real.cosh_sub_sinh, neg_neg, Complex.ofReal_exp]; push_cast; rfl
  have hch : (Real.cosh (2 * Jxy * δτ) : ℂ) = Complex.cosh (2 * Jxy * δτ : ℂ) := by
    rw [Complex.ofReal_cosh]; push_cast; rfl
  have hsh : (Real.sinh (2 * Jxy * δτ) : ℂ) = Complex.sinh (2 * Jxy * δτ : ℂ) := by
    rw [Complex.ofReal_sinh]; push_cast; rfl
  fin_cases a <;> fin_cases b <;> fin_cases c <;> fin_cases d <;>
    simp only [Fin.mk_zero, Fin.mk_one, Fin.reduceEq, and_self, and_false, false_and, ↓reduceIte,
      Matrix.mul_apply, Matrix.add_apply, Matrix.smul_apply, Matrix.one_apply,
      xySwapGen_apply, xySwapGen_sq_apply, zzGen_apply, Fintype.sum_prod_type,
      Fin.sum_univ_two, Complex.real_smul, Complex.ofReal_sub, Complex.ofReal_one,
      Prod.mk.injEq, ne_eq, not_true_eq_false, not_false_eq_true,
      mul_zero, zero_mul, add_zero, zero_add, mul_one, one_mul] <;>
    first
    | exact hpos
    | (rw [← hneg, ← hch]; ring)
    | (rw [← hneg, ← hsh]; ring)

/-- Action of the bipartite-gauge Heisenberg bond propagator on sites `l ≠ m`
of an `n`-qubit wavefunction `ψ`, matching `arXiv:1802.09558` Eq. (17). -/
noncomputable def heisenbergBondOp {n : ℕ} (l m : Fin n) (_hlm : l ≠ m)
    (Jxy Jz δτ : ℝ) (ψ : (Fin n → Fin 2) → ℂ) (v : Fin n → Fin 2) : ℂ :=
  ∑ c : Fin 2, ∑ d : Fin 2,
    heisenbergBondMatrix Jxy Jz δτ (v l, v m) (c, d) *
      ψ (Function.update (Function.update v l c) m d)

/-- Explicit expansion of `heisenbergBondOp` matching Carleo, Nomura & Imada
Eq. (`Eq.bond_operator`). -/
lemma heisenbergBondOp_eq {n : ℕ} (l m : Fin n) (hlm : l ≠ m)
    (Jxy Jz δτ : ℝ) (ψ : (Fin n → Fin 2) → ℂ) (v : Fin n → Fin 2) :
    heisenbergBondOp l m hlm Jxy Jz δτ ψ v =
      if v l = v m then
        Complex.exp (-(Jz * δτ : ℂ)) * ψ v
      else
        Complex.exp (Jz * δτ : ℂ) *
          (Complex.cosh (2 * Jxy * δτ : ℂ) * ψ v +
           Complex.sinh (2 * Jxy * δτ : ℂ) *
             ψ (Function.update (Function.update v l (v m)) m (v l))) := by
  unfold heisenbergBondOp
  simp_rw [heisenbergBondMatrix_apply]
  have hself : Function.update (Function.update v l (v l)) m (v m) = v := by
    rw [Function.update_eq_self, Function.update_eq_self]
  by_cases hlm_val : v l = v m
  · simp_rw [ite_eq_left hlm_val]
    rw [Finset.sum_eq_single (v l)]
    · rw [Finset.sum_eq_single (v m)]
      · simp
      · intro d _ hd; simp [hd]
      · intro h; exact absurd (Finset.mem_univ _) h
    · intro c _ hc
      refine Finset.sum_eq_zero fun d _ => by simp [hc]
    · intro h; exact absurd (Finset.mem_univ _) h
  · simp_rw [ite_eq_right hlm_val]
    rw [Fin.sum_univ_two, Fin.sum_univ_two, Fin.sum_univ_two]
    generalize hvl : v l = a
    generalize hvm : v m = b
    rw [hvl, hvm] at hlm_val
    fin_cases a <;> fin_cases b
    · exact absurd rfl hlm_val
    · simp only [Fin.mk_zero, Fin.mk_one] at hvl hvm ⊢
      have hself' : Function.update (Function.update v l 0) m 1 = v := by
        rw [← hvl, ← hvm, hself]
      simp only [Fin.reduceEq, and_self, and_false, false_and, ↓reduceIte,
        zero_mul, add_zero, zero_add, hself']
      ring
    · simp only [Fin.mk_zero, Fin.mk_one] at hvl hvm ⊢
      have hself' : Function.update (Function.update v l 1) m 0 = v := by
        rw [← hvl, ← hvm, hself]
      simp only [Fin.reduceEq, and_self, and_false, false_and, ↓reduceIte,
        zero_mul, add_zero, zero_add, hself']
      ring
    · exact absurd rfl hlm_val

/-! ### Exact 1d-3h DBM realization of the Heisenberg bond propagator -/

/-- **Carleo--Nomura--Imada 1d-3h Heisenberg bond propagator** (Nat. Commun.
2018, Theorem 4): for any distinct sites `l ≠ m`, `Jxy > 0`, `δτ > 0`, and
arbitrary `Jz : ℝ`, applying `heisenbergBondOp l m hlm Jxy Jz δτ` to any
`SpinDeepBM n M M'` (with arbitrary biases) is realized identically by a
`SpinDeepBM n (M + 3) (M' + 1)`. -/
theorem heisenbergBond1d3h_dbm {n M M' : ℕ} (dbm : SpinDeepBM n M M')
    (l m : Fin n) (hlm : l ≠ m) {Jxy δτ : ℝ} (Jxy_pos : 0 < Jxy) (hδ : 0 < δτ)
    (Jz : ℝ) :
    ∃ dbm' : SpinDeepBM n (M + 3) (M' + 1),
      ∀ v : Fin n → Fin 2, dbm'.eval v = heisenbergBondOp l m hlm Jxy Jz δτ dbm.eval v := by
  have hθ : 0 < 2 * Jxy * δτ := by positivity
  have h3 : (Real.sqrt 3 : ℂ) ≠ 0 := Complex.ofReal_ne_zero.2 (by positivity)
  have hch := Real.cosh_pos (2 * Jxy * δτ)
  obtain ⟨c, W, hc, h1, h2⟩ := exists_mul_exp_eq hch (Real.sinh_pos_iff.2 hθ)
  obtain ⟨c', V, hc', h1', h2'⟩ := exists_mul_exp_eq
    (div_pos (Real.exp_pos (-(Jz * δτ))) hch) (Real.exp_pos (Jz * δτ))
  have hW : (hsConst W : ℂ) ≠ 0 := Complex.ofReal_ne_zero.2 (hsConst_pos W).ne'
  -- The new deep spin `d` replaces `s_l`, and `s_l + s_m - d` replaces `s_m`.
  let u : Fin n → ℂ := Pi.single l 1 - Pi.single m 1
  let κ : ℂ := Complex.I * (Real.pi / 6)
  obtain ⟨dbm₁, h⟩ := exists_newDeepUnit (m := 2) dbm l u
    ![Pi.single l (hsWeight₁ W : ℂ), Pi.single l κ + Pi.single m κ] ![(hsWeight₂ W : ℂ), -κ]
    (mul_ne_zero (div_ne_zero hc h3) hW)
  obtain ⟨dbm', h'⟩ := exists_mul_twoBody dbm₁ l m V hc'
  refine ⟨dbm', fun v => ?_⟩
  have hterm : ∀ d : Fin 2, c / (Real.sqrt 3 : ℂ) * (hsConst W : ℂ) *
      (∏ r : Fin 2, (2 * Complex.cosh ((∑ i, (![Pi.single l (hsWeight₁ W : ℂ),
        Pi.single l κ + Pi.single m κ] : Fin 2 → Fin n → ℂ) r i * spinVal (v i)) +
          (![(hsWeight₂ W : ℂ), -κ] : Fin 2 → ℂ) r * spinVal d))) *
      amplitude dbm (fun i => spinVal (v i) + (spinVal d - spinVal (v l)) * u i) =
      if v l = v m ∧ d ≠ v l then 0 else c * Complex.exp (spinVal (v l) * spinVal d * W) *
        dbm.eval (if d = v l then v else Function.update (Function.update v l (v m)) m (v l)) := by
    intro d
    have hprod : ∏ r : Fin 2, (2 * Complex.cosh ((∑ i, (![Pi.single l (hsWeight₁ W : ℂ),
        Pi.single l κ + Pi.single m κ] : Fin 2 → Fin n → ℂ) r i * spinVal (v i)) +
          (![(hsWeight₂ W : ℂ), -κ] : Fin 2 → ℂ) r * spinVal d)) =
        2 * Complex.cosh (spinVal (v l) * (hsWeight₁ W : ℂ) + spinVal d * (hsWeight₂ W : ℂ)) *
          if v l = v m ∧ d ≠ v l then 0 else (Real.sqrt 3 : ℂ) := by
      rw [← iPiOverSixConstraint, Fin.prod_univ_two]
      congr 1
      · simp [Pi.single_apply, mul_comm]
      · rw [← sum_spinVal_exp]
        refine Finset.sum_congr rfl fun s _ => ?_
        congr 1
        simp [Pi.single_apply, add_mul, Finset.sum_add_distrib, κ]
        ring
    rw [hprod]
    split_ifs with hd hdl
    · simp
    · subst hdl
      rw [← twoBodyDecoupling_cosh, eval_eq_amplitude]
      simp only [sub_self, zero_mul, add_zero]
      field_simp
    · have hne : v l ≠ v m := fun h => hd ⟨h, hdl⟩
      have hdm : d = v m := by omega
      subst hdm
      rw [← twoBodyDecoupling_cosh, eval_eq_amplitude]
      have : (fun i => spinVal (v i) + (spinVal (v m) - spinVal (v l)) * u i) = fun i =>
          spinVal (Function.update (Function.update v l (v m)) m (v l) i) := by
        funext i
        rcases eq_or_ne i m with rfl | him
        · simp [u, hlm.symm]
        · rcases eq_or_ne i l with rfl | hil <;> simp [u, *]
      rw [this]
      field_simp
  rw [h', h, heisenbergBondOp_eq, Finset.sum_congr rfl fun d _ => hterm d]
  have e1 : c' * Complex.exp V * (c * Complex.exp W) = Complex.exp (-(Jz * δτ : ℂ)) := by
    rw [h1, h1', ← Complex.ofReal_mul, div_mul_cancel₀ _ hch.ne']
    push_cast; rfl
  push_cast at h1 h2 h2'
  rw [← e1, ← h1, ← h2, ← h2']
  have hsq : ∀ x : Fin 2, spinVal x * spinVal x = 1 := fun x => by fin_cases x <;> simp
  by_cases hv : v l = v m
  · rw [ite_eq_left hv, Finset.sum_eq_single (v l) (fun d _ hd => ite_eq_left ⟨hv, hd⟩) (by simp)]
    simp only [hv, ne_eq, not_true_eq_false, and_false, ite_false, ite_true, hsq, one_mul]
    ring
  · have hopp : spinVal (v l) * spinVal (v m) = -1 := by
      generalize v l = a at hv ⊢
      generalize v m = b at hv ⊢
      fin_cases a <;> fin_cases b <;> simp_all
    have huniv : (Finset.univ : Finset (Fin 2)) = {v l, v m} := by
      ext x; simp; omega
    rw [ite_eq_right hv, huniv, Finset.sum_pair hv]
    simp only [hv, Ne.symm hv, false_and, ite_false, ite_true, hsq, hopp, one_mul, neg_one_mul]

/-! ### Linear neuron-count scaling for `K` Heisenberg Trotter steps -/

/-- One first-order Heisenberg Trotter step applying the bipartite-gauge bond
propagator sequentially along a list of edges of a finite interaction graph `G`. -/
noncomputable def heisenbergTrotterStep {n : ℕ} (G : SimpleGraph (Fin n))
    (Jxy Jz : ManyBody.Edge G → ℝ) (δτ : ℝ) (edges : List (ManyBody.Edge G))
    (ψ : (Fin n → Fin 2) → ℂ) : (Fin n → Fin 2) → ℂ :=
  edges.foldr
    (fun e acc => heisenbergBondOp e.1.1 e.1.2 (ne_of_lt e.2.1) (Jxy e) (Jz e) δτ acc) ψ

private lemma foldr_heisenbergBond_dbm {n M M' : ℕ} (G : SimpleGraph (Fin n))
    (Jxy Jz : ManyBody.Edge G → ℝ) (hJxy : ∀ e, 0 < Jxy e)
    {δτ : ℝ} (hδ : 0 < δτ) (dbm : SpinDeepBM n M M') :
    ∀ edges : List (ManyBody.Edge G),
      ∃ dbm' : SpinDeepBM n (M + 3 * edges.length) (M' + edges.length),
        ∀ v, dbm'.eval v = heisenbergTrotterStep G Jxy Jz δτ edges dbm.eval v
  | [] => ⟨dbm, fun _ => rfl⟩
  | e :: rest => by
    rcases foldr_heisenbergBond_dbm G Jxy Jz hJxy hδ dbm rest with ⟨dbmR, hR⟩
    have hne : e.1.1 ≠ e.1.2 := ne_of_lt e.2.1
    rcases heisenbergBond1d3h_dbm dbmR e.1.1 e.1.2 hne (hJxy e) hδ (Jz e) with ⟨dbm', h'⟩
    have hm₁ : M + 3 * rest.length + 3 = M + 3 * (e :: rest).length := by simp; omega
    have hm₂ : M' + rest.length + 1 = M' + (e :: rest).length := by simp; omega
    rw [← hm₁, ← hm₂]
    refine ⟨dbm', fun v => ?_⟩
    rw [h' v]
    unfold heisenbergTrotterStep
    rw [List.foldr_cons]
    have hfun : dbmR.eval = heisenbergTrotterStep G Jxy Jz δτ rest dbm.eval := funext hR
    rw [hfun]
    rfl

/-- **`K` Heisenberg Trotter steps scale linearly in `K |E|`** (Carleo, Nomura &
Imada 2018, 1d-3h construction): iterating `K` first-order Trotter steps of the
bipartite-gauge antiferromagnetic Heisenberg propagator on any finite interaction
graph `G` (`ManyBody.Edge G` in QICLean) with `Jxy > 0` and arbitrary `Jz : ℝ`
yields an exact `SpinDeepBM n (M + 3 * K * |E|) (M' + K * |E|)`. -/
theorem heisenbergTrotterKSteps_dbm {n M M' : ℕ} (G : SimpleGraph (Fin n)) [DecidableRel G.Adj]
    (Jxy Jz : ManyBody.Edge G → ℝ) (hJxy : ∀ e, 0 < Jxy e)
    {δτ : ℝ} (hδ : 0 < δτ) (dbm : SpinDeepBM n M M') :
    ∀ K : ℕ,
      let edges : List (ManyBody.Edge G) := (Finset.univ : Finset (ManyBody.Edge G)).toList
      ∃ dbm' : SpinDeepBM n (M + 3 * K * Fintype.card (ManyBody.Edge G))
          (M' + K * Fintype.card (ManyBody.Edge G)),
        ∀ v : Fin n → Fin 2,
          dbm'.eval v = (heisenbergTrotterStep G Jxy Jz δτ edges)^[K] dbm.eval v
  | 0 => by
    dsimp only
    have h1 : M + 3 * 0 * Fintype.card (ManyBody.Edge G) = M := by simp
    have h2 : M' + 0 * Fintype.card (ManyBody.Edge G) = M' := by simp
    rw [h1, h2]
    exact ⟨dbm, fun _ => rfl⟩
  | K + 1 => by
    dsimp only
    set edges : List (ManyBody.Edge G) := (Finset.univ : Finset (ManyBody.Edge G)).toList
    have helen : edges.length = Fintype.card (ManyBody.Edge G) := by simp [edges]
    rcases heisenbergTrotterKSteps_dbm G Jxy Jz hJxy hδ dbm K with ⟨dbmK, hK⟩
    rcases foldr_heisenbergBond_dbm G Jxy Jz hJxy hδ dbmK edges with ⟨dbm', h'⟩
    have hm₁ : M + 3 * K * Fintype.card (ManyBody.Edge G) + 3 * edges.length =
        M + 3 * (K + 1) * Fintype.card (ManyBody.Edge G) := by rw [helen]; ring
    have hm₂ : M' + K * Fintype.card (ManyBody.Edge G) + edges.length =
        M' + (K + 1) * Fintype.card (ManyBody.Edge G) := by rw [helen]; ring
    rw [← hm₁, ← hm₂]
    refine ⟨dbm', fun v => ?_⟩
    rw [h' v, Function.iterate_succ_apply']
    have hKfun : dbmK.eval = (heisenbergTrotterStep G Jxy Jz δτ edges)^[K] dbm.eval := funext hK
    rw [hKfun]

end ConstructiveDBM
end RigorousNN
