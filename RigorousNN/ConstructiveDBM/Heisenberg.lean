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
  let θ : ℝ := 2 * Jxy * δτ
  have hθ : 0 < θ := by positivity
  have hsh_pos : 0 < Real.sinh θ := Real.sinh_pos_iff.mpr hθ
  have hch_pos : 0 < Real.cosh θ := Real.cosh_pos θ
  have htanh_pos : 0 < Real.tanh θ := by
    rw [Real.tanh_eq_sinh_div_cosh]; exact div_pos hsh_pos hch_pos
  let W'' : ℝ := -(1 / 2) * Real.log (Real.tanh θ)
  let V : ℝ := -(Jz * δτ) - (1 / 2) * Real.log (Real.cosh θ)
  let cRaw : ℝ := Real.sqrt (Real.sinh θ / 3)
  have hcRaw_pos : 0 < cRaw := Real.sqrt_pos.mpr (div_pos hsh_pos (by norm_num))
  -- Verify the three exact real constant identities for the 1d-3h weights.
  have hexp_W : Real.exp W'' = (Real.sqrt (Real.tanh θ))⁻¹ := by
    have : W'' = -((1 / 2) * Real.log (Real.tanh θ)) := by dsimp [W'']; ring
    rw [this, Real.exp_neg]
    congr 1
    rw [Real.sqrt_eq_rpow, Real.rpow_def_of_pos htanh_pos]
    congr 1; ring
  have hexp_nW : Real.exp (-W'') = Real.sqrt (Real.tanh θ) := by
    rw [Real.exp_neg, hexp_W, inv_inv]
  have hexp_V : Real.exp V = Real.exp (-(Jz * δτ)) * (Real.sqrt (Real.cosh θ))⁻¹ := by
    dsimp [V]
    rw [sub_eq_add_neg, Real.exp_add]
    congr 1
    rw [Real.exp_neg]
    congr 1
    rw [Real.sqrt_eq_rpow, Real.rpow_def_of_pos hch_pos]
    congr 1; ring
  have hexp_nV : Real.exp (-V) = Real.exp (Jz * δτ) * Real.sqrt (Real.cosh θ) := by
    rw [Real.exp_neg, hexp_V, mul_inv, Real.exp_neg, inv_inv, inv_inv]
  have hcase_eq : cRaw * Real.sqrt 3 * Real.exp (W'' + V) = Real.exp (-(Jz * δτ)) := by
    rw [Real.exp_add, hexp_W, hexp_V]
    dsimp [cRaw]
    rw [← Real.sqrt_mul (le_of_lt (div_pos hsh_pos (by norm_num))),
      div_mul_cancel₀ _ (by norm_num : (3 : ℝ) ≠ 0), Real.tanh_eq_sinh_div_cosh,
      Real.sqrt_div (le_of_lt hsh_pos), inv_div]
    have hs1 : Real.sqrt (Real.sinh θ) ≠ 0 := ne_of_gt (Real.sqrt_pos.mpr hsh_pos)
    have hs2 : Real.sqrt (Real.cosh θ) ≠ 0 := ne_of_gt (Real.sqrt_pos.mpr hch_pos)
    field_simp [hs1, hs2]
  have hcase_same :
      cRaw * Real.sqrt 3 * Real.exp (W'' - V) = Real.exp (Jz * δτ) * Real.cosh θ := by
    rw [sub_eq_add_neg, Real.exp_add, hexp_W, hexp_nV]
    dsimp [cRaw]
    rw [← Real.sqrt_mul (le_of_lt (div_pos hsh_pos (by norm_num))),
      div_mul_cancel₀ _ (by norm_num : (3 : ℝ) ≠ 0), Real.tanh_eq_sinh_div_cosh,
      Real.sqrt_div (le_of_lt hsh_pos), inv_div]
    have hs1 : Real.sqrt (Real.sinh θ) ≠ 0 := ne_of_gt (Real.sqrt_pos.mpr hsh_pos)
    have hsq : Real.sqrt (Real.cosh θ) * Real.sqrt (Real.cosh θ) = Real.cosh θ :=
      Real.mul_self_sqrt (le_of_lt hch_pos)
    calc
      Real.sqrt (Real.sinh θ) * (Real.sqrt (Real.cosh θ) / Real.sqrt (Real.sinh θ) *
          (Real.exp (Jz * δτ) * Real.sqrt (Real.cosh θ)))
          = Real.exp (Jz * δτ) * (Real.sqrt (Real.cosh θ) * Real.sqrt (Real.cosh θ)) *
              (Real.sqrt (Real.sinh θ) / Real.sqrt (Real.sinh θ)) := by ring
      _ = Real.exp (Jz * δτ) * Real.cosh θ := by rw [hsq, div_self hs1, mul_one]
  have hcase_flip :
      cRaw * Real.sqrt 3 * Real.exp (-W'' - V) = Real.exp (Jz * δτ) * Real.sinh θ := by
    rw [sub_eq_add_neg, Real.exp_add, hexp_nW, hexp_nV]
    dsimp [cRaw]
    rw [← Real.sqrt_mul (le_of_lt (div_pos hsh_pos (by norm_num))),
      div_mul_cancel₀ _ (by norm_num : (3 : ℝ) ≠ 0), Real.tanh_eq_sinh_div_cosh,
      Real.sqrt_div (le_of_lt hsh_pos)]
    have hs2 : Real.sqrt (Real.cosh θ) ≠ 0 := ne_of_gt (Real.sqrt_pos.mpr hch_pos)
    have hsq : Real.sqrt (Real.sinh θ) * Real.sqrt (Real.sinh θ) = Real.sinh θ :=
      Real.mul_self_sqrt (le_of_lt hsh_pos)
    calc
      Real.sqrt (Real.sinh θ) * (Real.sqrt (Real.sinh θ) / Real.sqrt (Real.cosh θ) *
          (Real.exp (Jz * δτ) * Real.sqrt (Real.cosh θ)))
          = Real.exp (Jz * δτ) * (Real.sqrt (Real.sinh θ) * Real.sqrt (Real.sinh θ)) *
              (Real.sqrt (Real.cosh θ) / Real.sqrt (Real.cosh θ)) := by ring
      _ = Real.exp (Jz * δτ) * Real.sinh θ := by rw [hsq, div_self hs2, mul_one]
  -- Construct the exact `SpinDeepBM n (M + 3) (M' + 1)`.
  let dbm' : SpinDeepBM n (M + 3) (M' + 1) :=
    { scale := dbm.scale + Complex.log (cRaw : ℂ) +
        Complex.log (hsConst W'' : ℂ) + Complex.log (hsConst V : ℂ)
      visBias := fun i => if i = l then dbm.visBias m else dbm.visBias i
      hidBias := Fin.append dbm.hidBias (fun _ : Fin 3 => 0)
      deepBias := Fin.snoc dbm.deepBias (dbm.visBias l - dbm.visBias m)
      visHid := Fin.addCases
        (fun j i => if i = l then dbm.visHid j m else dbm.visHid j i)
        (fun r i =>
          match r with
          | ⟨0, _⟩ => if i = l then (hsWeight₁ W'' : ℂ) else 0
          | ⟨1, _⟩ => (if i = l then (hsWeight₁ V : ℂ) else 0) +
                      (if i = m then (hsWeight₂ V : ℂ) else 0)
          | ⟨2, _⟩ => (if i = l then (Real.pi / 6 : ℂ) * Complex.I else 0) +
                      (if i = m then (Real.pi / 6 : ℂ) * Complex.I else 0))
      hidDeep := Fin.lastCases
        (Fin.addCases
          (fun j => dbm.visHid j l - dbm.visHid j m)
          (fun r =>
            match r with
            | ⟨0, _⟩ => (hsWeight₂ W'' : ℂ)
            | ⟨1, _⟩ => 0
            | ⟨2, _⟩ => -((Real.pi / 6 : ℂ) * Complex.I)))
        (fun k => Fin.append (dbm.hidDeep k) (fun _ : Fin 3 => 0)) }
  refine ⟨dbm', fun v => ?_⟩
  rw [heisenbergBondOp_eq]
  unfold SpinDeepBM.eval
  have hcR_ne : (cRaw : ℂ) ≠ 0 := Complex.ofReal_ne_zero.mpr (ne_of_gt hcRaw_pos)
  have hcW_ne : (hsConst W'' : ℂ) ≠ 0 := Complex.ofReal_ne_zero.mpr (ne_of_gt (hsConst_pos W''))
  have hcV_ne : (hsConst V : ℂ) ≠ 0 := Complex.ofReal_ne_zero.mpr (ne_of_gt (hsConst_pos V))
  rw [show dbm'.scale = dbm.scale + Complex.log (cRaw : ℂ) +
        Complex.log (hsConst W'' : ℂ) + Complex.log (hsConst V : ℂ) from rfl,
    Complex.exp_add, Complex.exp_add, Complex.exp_add, Complex.exp_log hcR_ne,
    Complex.exp_log hcW_ne, Complex.exp_log hcV_ne]
  let eH : (Fin M → Fin 2) × (Fin 3 → Fin 2) ≃ (Fin (M + 3) → Fin 2) :=
    { toFun := fun p => Fin.append p.1 p.2
      invFun := fun h => (fun j => h (Fin.castAdd 3 j), fun r => h (Fin.natAdd M r))
      left_inv := fun ⟨h, r⟩ =>
        Prod.ext (funext fun j => by simp) (funext fun r => by simp)
      right_inv := fun h => funext fun j =>
        Fin.addCases (fun a => by simp) (fun b => by simp) j }
  let eD : (Fin M' → Fin 2) × Fin 2 ≃ (Fin (M' + 1) → Fin 2) :=
    { toFun := fun p => Fin.snoc p.1 p.2
      invFun := fun d => (Fin.init d, d (Fin.last M'))
      left_inv := fun ⟨d, r⟩ => Prod.ext (funext fun k => by simp [Fin.init]) (by simp)
      right_inv := fun d => Fin.snoc_init_self d }
  rw [← Fintype.sum_equiv eH _ _ (fun _ => rfl), Fintype.sum_prod_type]
  simp_rw [← Fintype.sum_equiv eD _ _ (fun _ => rfl), Fintype.sum_prod_type]
  -- Define the effective visible configuration induced by `dNew` (original if `dNew = v l`,
  -- swapped `(v l ↔ v m)` if `v l ≠ v m` and `dNew = v m`).
  let vEff : Fin 2 → (Fin n → Fin 2) := fun dNew =>
    if dNew = v l then v else Function.update (Function.update v l (v m)) m (v l)
  -- Helper: when `dNew = v l` or `v l ≠ v m`, the transferred bias and couplings match `vEff dNew`.
  have hspin_transfer : ∀ (dNew : Fin 2) (_hvalid : dNew = v l ∨ v l ≠ v m)
      (f : Fin n → ℂ),
      (∑ i : Fin n, (if i = l then f m else f i) * spinVal (v i)) +
        (f l - f m) * spinVal dNew =
      ∑ i : Fin n, f i * spinVal (vEff dNew i) := by
    intro dNew hvalid f
    have hl_mem : l ∈ (Finset.univ : Finset (Fin n)) := Finset.mem_univ l
    have hm_mem : m ∈ (Finset.univ.erase l : Finset (Fin n)) :=
      Finset.mem_erase.mpr ⟨hlm.symm, Finset.mem_univ m⟩
    have hsplit : ∀ g : Fin n → ℂ,
        (∑ i : Fin n, g i) =
          g l + g m + ∑ i ∈ (Finset.univ.erase l).erase m, g i := by
      intro g
      rw [← Finset.add_sum_erase _ _ hl_mem, ← Finset.add_sum_erase _ _ hm_mem]
      ring
    rw [hsplit, hsplit]
    have hrest :
        (∑ i ∈ (Finset.univ.erase l).erase m, (if i = l then f m else f i) * spinVal (v i)) =
        ∑ i ∈ (Finset.univ.erase l).erase m, f i * spinVal (vEff dNew i) := by
      refine Finset.sum_congr rfl fun i hi => ?_
      have him : i ≠ m := Finset.ne_of_mem_erase hi
      have hil : i ≠ l := Finset.ne_of_mem_erase (Finset.mem_of_mem_erase hi)
      simp only [hil, ↓reduceIte, vEff]
      by_cases hd : dNew = v l
      · rw [ite_eq_left hd]
      · rw [ite_eq_right hd, Function.update_of_ne him, Function.update_of_ne hil]
    rw [hrest]
    simp only [↓reduceIte, hlm.symm]
    by_cases hd : dNew = v l
    · subst hd
      simp only [vEff, ↓reduceIte]
      ring
    · have hvl_ne : v l ≠ v m := hvalid.resolve_left hd
      have hdm : dNew = v m := by
        generalize ha : v l = a at hd hvl_ne
        generalize hb : v m = b at hvl_ne
        fin_cases a <;> fin_cases b <;> fin_cases dNew <;> simp_all
      have hvEff_l : vEff dNew l = v m := by
        simp [vEff, hd, Function.update_of_ne hlm]
      have hvEff_m : vEff dNew m = v l := by
        simp [vEff, hd]
      rw [hvEff_l, hvEff_m, hdm]
      ring
  -- Factor the 3 new hidden units out of each `(h, hNew, d, dNew)` term.
  let factor3 : Fin 2 → (Fin 3 → Fin 2) → ℂ := fun dNew hNew =>
    Complex.exp (spinVal (v l) * spinVal (hNew 0) * (hsWeight₁ W'' : ℂ) +
      spinVal dNew * spinVal (hNew 0) * (hsWeight₂ W'' : ℂ)) *
    Complex.exp (spinVal (v l) * spinVal (hNew 1) * (hsWeight₁ V : ℂ) +
      spinVal (v m) * spinVal (hNew 1) * (hsWeight₂ V : ℂ)) *
    Complex.exp (((Real.pi / 6 : ℂ) * Complex.I) *
      (spinVal (v l) + spinVal (v m) - spinVal dNew) * spinVal (hNew 2))
  let body : Fin 2 → (Fin M → Fin 2) → (Fin M' → Fin 2) → ℂ := fun dNew h d =>
    Complex.exp
      ((∑ i : Fin n, (if i = l then dbm.visBias m else dbm.visBias i) * spinVal (v i)) +
       (dbm.visBias l - dbm.visBias m) * spinVal dNew +
       (∑ j : Fin M, dbm.hidBias j * spinVal (h j)) +
       (∑ j : Fin M,
          ((∑ i : Fin n, (if i = l then dbm.visHid j m else dbm.visHid j i) * spinVal (v i)) +
           (dbm.visHid j l - dbm.visHid j m) * spinVal dNew) * spinVal (h j)) +
       (∑ k : Fin M', dbm.deepBias k * spinVal (d k)) +
       (∑ k : Fin M', ∑ j : Fin M, dbm.hidDeep k j * spinVal (d k) * spinVal (h j)))
  have hterm : ∀ (h : Fin M → Fin 2) (hNew : Fin 3 → Fin 2) (d : Fin M' → Fin 2) (dNew : Fin 2),
      dbm'.P1 v (eH (h, hNew)) * dbm'.P2 (eH (h, hNew)) (eD (d, dNew)) =
      factor3 dNew hNew * body dNew h d := by
    intro h hNew d dNew
    unfold SpinDeepBM.P1 SpinDeepBM.P2
    dsimp only [dbm', eH, eD, factor3, body]
    simp_rw [← Complex.exp_add]
    congr 1
    rw [Fin.sum_univ_add (a := M), Fin.sum_univ_add (a := M),
      Fin.sum_univ_castSucc (n := M'), Fin.sum_univ_castSucc (n := M')]
    simp only [Equiv.coe_fn_mk, Fin.append_left, Fin.append_right, Fin.snoc_castSucc,
      Fin.snoc_last, Fin.addCases_left, Fin.addCases_right, Fin.lastCases_castSucc,
      Fin.lastCases_last, zero_mul, Finset.sum_const_zero, add_zero]
    have hvh_new :
        (∑ r : Fin 3, ∑ i : Fin n,
          (match r with
           | ⟨0, _⟩ => if i = l then (hsWeight₁ W'' : ℂ) else 0
           | ⟨1, _⟩ => (if i = l then (hsWeight₁ V : ℂ) else 0) +
                       (if i = m then (hsWeight₂ V : ℂ) else 0)
           | ⟨2, _⟩ => (if i = l then (Real.pi / 6 : ℂ) * Complex.I else 0) +
                       (if i = m then (Real.pi / 6 : ℂ) * Complex.I else 0)) *
            spinVal (hNew r) * spinVal (v i)) =
        spinVal (v l) * spinVal (hNew 0) * (hsWeight₁ W'' : ℂ) +
        (spinVal (v l) * spinVal (hNew 1) * (hsWeight₁ V : ℂ) +
         spinVal (v m) * spinVal (hNew 1) * (hsWeight₂ V : ℂ)) +
        ((Real.pi / 6 : ℂ) * Complex.I * spinVal (v l) * spinVal (hNew 2) +
         (Real.pi / 6 : ℂ) * Complex.I * spinVal (v m) * spinVal (hNew 2)) := by
      rw [Fin.sum_univ_three]
      simp only [add_mul, Finset.sum_add_distrib, ite_mul, zero_mul,
        Finset.sum_ite_eq', Finset.mem_univ, ↓reduceIte]
      ring
    have hhd_old : ∀ k : Fin M',
        (∑ j : Fin (M + 3),
          Fin.append (dbm.hidDeep k) (fun _ : Fin 3 => 0) j * spinVal (d k) *
            spinVal (Fin.append h hNew j)) =
        ∑ j : Fin M, dbm.hidDeep k j * spinVal (d k) * spinVal (h j) := by
      intro k
      rw [Fin.sum_univ_add (a := M)]
      simp
    have hhd_new :
        (∑ j : Fin (M + 3),
          Fin.addCases (fun j => dbm.visHid j l - dbm.visHid j m)
            (fun r =>
              match r with
              | ⟨0, _⟩ => (hsWeight₂ W'' : ℂ)
              | ⟨1, _⟩ => 0
              | ⟨2, _⟩ => -((Real.pi / 6 : ℂ) * Complex.I)) j *
            spinVal dNew * spinVal (Fin.append h hNew j)) =
        (∑ j : Fin M, (dbm.visHid j l - dbm.visHid j m) * spinVal dNew * spinVal (h j)) +
          spinVal dNew * spinVal (hNew 0) * (hsWeight₂ W'' : ℂ) -
          (Real.pi / 6 : ℂ) * Complex.I * spinVal dNew * spinVal (hNew 2) := by
      rw [Fin.sum_univ_add (a := M)]
      simp only [Fin.addCases_left, Fin.addCases_right, Fin.append_left, Fin.append_right]
      rw [Fin.sum_univ_three]
      simp only [zero_mul, add_zero]
      ring
    have hvh_old_comb :
        (∑ j : Fin M, ∑ i : Fin n,
          (if i = l then dbm.visHid j m else dbm.visHid j i) * spinVal (h j) * spinVal (v i)) +
        (∑ j : Fin M, (dbm.visHid j l - dbm.visHid j m) * spinVal dNew * spinVal (h j)) =
        ∑ j : Fin M,
          ((∑ i : Fin n, (if i = l then dbm.visHid j m else dbm.visHid j i) * spinVal (v i)) +
           (dbm.visHid j l - dbm.visHid j m) * spinVal dNew) * spinVal (h j) := by
      rw [← Finset.sum_add_distrib]
      refine Finset.sum_congr rfl fun j _ => ?_
      rw [add_mul, Finset.sum_mul]
      congr 1
      refine Finset.sum_congr rfl fun i _ => by ring
    simp_rw [hvh_new, hhd_old, hhd_new]
    rw [← hvh_old_comb]
    ring
  simp_rw [hterm]
  -- Sum over `hNew : Fin 3 → Fin 2` for each fixed `dNew`.
  have hsum_hNew : ∀ dNew : Fin 2,
      (hsConst W'' : ℂ) * (hsConst V : ℂ) * (∑ hNew : Fin 3 → Fin 2, factor3 dNew hNew) =
      Complex.exp (spinVal (v l) * spinVal dNew * (W'' : ℂ)) *
      Complex.exp (spinVal (v l) * spinVal (v m) * (V : ℂ)) *
      (if v l = v m ∧ dNew ≠ v l then 0 else (Real.sqrt 3 : ℂ)) := by
    intro dNew
    let e3 : (Fin 2 × Fin 2) × Fin 2 ≃ (Fin 3 → Fin 2) :=
      { toFun := fun p => ![p.1.1, p.1.2, p.2]
        invFun := fun r => ((r 0, r 1), r 2)
        left_inv := fun ⟨⟨a, b⟩, c⟩ => rfl
        right_inv := fun r => funext fun i => by fin_cases i <;> rfl }
    rw [← Fintype.sum_equiv e3 _ _ (fun _ => rfl), Fintype.sum_prod_type, Fintype.sum_prod_type]
    have hsplit3 :
        (∑ a : Fin 2, ∑ b : Fin 2, ∑ c : Fin 2, factor3 dNew (e3 ((a, b), c))) =
        (∑ a : Fin 2,
          Complex.exp (spinVal (v l) * spinVal a * (hsWeight₁ W'' : ℂ) +
            spinVal dNew * spinVal a * (hsWeight₂ W'' : ℂ))) *
        (∑ b : Fin 2,
          Complex.exp (spinVal (v l) * spinVal b * (hsWeight₁ V : ℂ) +
            spinVal (v m) * spinVal b * (hsWeight₂ V : ℂ))) *
        (∑ c : Fin 2,
          Complex.exp (((Real.pi / 6 : ℂ) * Complex.I) *
            (spinVal (v l) + spinVal (v m) - spinVal dNew) * spinVal c)) := by
      dsimp only [factor3, e3]
      simp only [Equiv.coe_fn_mk, Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.cons_val_two]
      set A : Fin 2 → ℂ := fun a =>
        Complex.exp (spinVal (v l) * spinVal a * (hsWeight₁ W'' : ℂ) +
          spinVal dNew * spinVal a * (hsWeight₂ W'' : ℂ))
      set B : Fin 2 → ℂ := fun b =>
        Complex.exp (spinVal (v l) * spinVal b * (hsWeight₁ V : ℂ) +
          spinVal (v m) * spinVal b * (hsWeight₂ V : ℂ))
      set C : Fin 2 → ℂ := fun c =>
        Complex.exp (((Real.pi / 6 : ℂ) * Complex.I) *
          (spinVal (v l) + spinVal (v m) - spinVal dNew) * spinVal c)
      calc
        (∑ a : Fin 2, ∑ b : Fin 2, ∑ c : Fin 2, A a * B b * C c)
            = ∑ a : Fin 2, ∑ b : Fin 2, (A a * B b) * (∑ c : Fin 2, C c) :=
              Finset.sum_congr rfl fun _ _ =>
                Finset.sum_congr rfl fun _ _ => (Finset.mul_sum _ _ _).symm
        _ = ∑ a : Fin 2, (A a * ∑ b : Fin 2, B b) * (∑ c : Fin 2, C c) :=
              Finset.sum_congr rfl fun _ _ => by rw [← Finset.sum_mul, ← Finset.mul_sum]
        _ = (∑ a : Fin 2, A a) * (∑ b : Fin 2, B b) * (∑ c : Fin 2, C c) := by
              rw [← Finset.sum_mul, ← Finset.sum_mul]
    rw [hsplit3]
    have h1 := twoBodyDecoupling W'' (v l) dNew
    have h2 := twoBodyDecoupling V (v l) (v m)
    have h3 := iPiOverSixConstraint (v l) (v m) dNew
    calc
      (hsConst W'' : ℂ) * (hsConst V : ℂ) *
          ((∑ a : Fin 2,
              Complex.exp (spinVal (v l) * spinVal a * (hsWeight₁ W'' : ℂ) +
                spinVal dNew * spinVal a * (hsWeight₂ W'' : ℂ))) *
           (∑ b : Fin 2,
              Complex.exp (spinVal (v l) * spinVal b * (hsWeight₁ V : ℂ) +
                spinVal (v m) * spinVal b * (hsWeight₂ V : ℂ))) *
           (∑ c : Fin 2,
              Complex.exp (((Real.pi / 6 : ℂ) * Complex.I) *
                (spinVal (v l) + spinVal (v m) - spinVal dNew) * spinVal c)))
          = ((hsConst W'' : ℂ) *
              ∑ a : Fin 2,
                Complex.exp (spinVal (v l) * spinVal a * (hsWeight₁ W'' : ℂ) +
                  spinVal dNew * spinVal a * (hsWeight₂ W'' : ℂ))) *
            ((hsConst V : ℂ) *
              ∑ b : Fin 2,
                Complex.exp (spinVal (v l) * spinVal b * (hsWeight₁ V : ℂ) +
                  spinVal (v m) * spinVal b * (hsWeight₂ V : ℂ))) *
            (∑ c : Fin 2,
              Complex.exp (((Real.pi / 6 : ℂ) * Complex.I) *
                (spinVal (v l) + spinVal (v m) - spinVal dNew) * spinVal c)) := by ring
      _ = _ := by rw [h1, h2, h3]
  -- Move `dNew` outermost and collapse the `hNew` sum.
  have hreord :
      (∑ h : Fin M → Fin 2, ∑ hNew : Fin 3 → Fin 2, ∑ d : Fin M' → Fin 2, ∑ dNew : Fin 2,
        factor3 dNew hNew * body dNew h d) =
      ∑ dNew : Fin 2,
        (∑ hNew : Fin 3 → Fin 2, factor3 dNew hNew) *
        (∑ h : Fin M → Fin 2, ∑ d : Fin M' → Fin 2, body dNew h d) :=
    sum_four_factor factor3 body
  rw [hreord, Finset.mul_sum]
  have hbody_eq : ∀ (dNew : Fin 2) (hvalid : dNew = v l ∨ v l ≠ v m)
      (h : Fin M → Fin 2) (d : Fin M' → Fin 2),
      body dNew h d = dbm.P1 (vEff dNew) h * dbm.P2 h d := by
    intro dNew hvalid h d
    unfold SpinDeepBM.P1 SpinDeepBM.P2
    dsimp only [body]
    rw [← Complex.exp_add]
    congr 1
    rw [hspin_transfer dNew hvalid dbm.visBias]
    have hvh : ∀ j : Fin M,
        ((∑ i : Fin n, (if i = l then dbm.visHid j m else dbm.visHid j i) * spinVal (v i)) +
          (dbm.visHid j l - dbm.visHid j m) * spinVal dNew) * spinVal (h j) =
        ∑ i : Fin n, dbm.visHid j i * spinVal (h j) * spinVal (vEff dNew i) := by
      intro j
      rw [hspin_transfer dNew hvalid (dbm.visHid j), Finset.sum_mul]
      refine Finset.sum_congr rfl fun i _ => by ring
    simp_rw [hvh]
    ring
  have hterm_d : ∀ dNew : Fin 2,
      Complex.exp dbm.scale * (cRaw : ℂ) * (hsConst W'' : ℂ) * (hsConst V : ℂ) *
        ((∑ hNew : Fin 3 → Fin 2, factor3 dNew hNew) *
          ∑ h : Fin M → Fin 2, ∑ d : Fin M' → Fin 2, body dNew h d) =
      (cRaw : ℂ) *
        (Complex.exp (spinVal (v l) * spinVal dNew * (W'' : ℂ)) *
         Complex.exp (spinVal (v l) * spinVal (v m) * (V : ℂ)) *
         (if v l = v m ∧ dNew ≠ v l then 0 else (Real.sqrt 3 : ℂ))) *
        (Complex.exp dbm.scale * ∑ h : Fin M → Fin 2, ∑ d : Fin M' → Fin 2, body dNew h d) := by
    intro dNew
    calc
      Complex.exp dbm.scale * (cRaw : ℂ) * (hsConst W'' : ℂ) * (hsConst V : ℂ) *
          ((∑ hNew, factor3 dNew hNew) * ∑ h, ∑ d, body dNew h d)
          = (cRaw : ℂ) * ((hsConst W'' : ℂ) * (hsConst V : ℂ) * ∑ hNew, factor3 dNew hNew) *
            (Complex.exp dbm.scale * ∑ h, ∑ d, body dNew h d) := by ring
      _ = _ := by rw [hsum_hNew dNew]
  simp_rw [hterm_d]
  -- Evaluate the two cases `v l = v m` and `v l ≠ v m`.
  have hc_eq : (cRaw : ℂ) * (Real.sqrt 3 : ℂ) * Complex.exp ((W'' : ℂ) + (V : ℂ)) =
      Complex.exp (-(Jz * δτ : ℂ)) := by
    have h := congrArg (fun x : ℝ => (x : ℂ)) hcase_eq
    simpa [Complex.ofReal_exp] using h
  have hc_same : (cRaw : ℂ) * (Real.sqrt 3 : ℂ) * Complex.exp ((W'' : ℂ) - (V : ℂ)) =
      Complex.exp (Jz * δτ : ℂ) * Complex.cosh (2 * Jxy * δτ : ℂ) := by
    have h := congrArg (fun x : ℝ => (x : ℂ)) hcase_same
    have hch : (Real.cosh θ : ℂ) = Complex.cosh (2 * Jxy * δτ : ℂ) := by
      rw [Complex.ofReal_cosh]; dsimp [θ]; push_cast; rfl
    simpa [Complex.ofReal_exp, hch] using h
  have hc_flip : (cRaw : ℂ) * (Real.sqrt 3 : ℂ) * Complex.exp (-(W'' : ℂ) - (V : ℂ)) =
      Complex.exp (Jz * δτ : ℂ) * Complex.sinh (2 * Jxy * δτ : ℂ) := by
    have h := congrArg (fun x : ℝ => (x : ℂ)) hcase_flip
    have hsh : (Real.sinh θ : ℂ) = Complex.sinh (2 * Jxy * δτ : ℂ) := by
      rw [Complex.ofReal_sinh]; dsimp [θ]; push_cast; rfl
    simpa [Complex.ofReal_exp, hsh] using h
  by_cases hlm_eq : v l = v m
  · rw [ite_eq_left hlm_eq, Finset.sum_eq_single (v l)]
    · have hbody := fun h d => hbody_eq (v l) (Or.inl rfl) h d
      simp_rw [hbody]
      have hv0 : vEff (v l) = v := by simp [vEff]
      rw [hv0]
      simp only [hlm_eq, ne_eq, not_true_eq_false, and_false, ↓reduceIte]
      have hsq : spinVal (v m) * spinVal (v m) = 1 := by
        generalize h : v m = x; fin_cases x <;> simp
      rw [hsq, one_mul, one_mul]
      calc
        (cRaw : ℂ) * (Complex.exp (W'' : ℂ) * Complex.exp (V : ℂ) * (Real.sqrt 3 : ℂ)) *
            (Complex.exp dbm.scale *
              ∑ h : Fin M → Fin 2, ∑ d : Fin M' → Fin 2, dbm.P1 v h * dbm.P2 h d)
            = ((cRaw : ℂ) * (Real.sqrt 3 : ℂ) * Complex.exp ((W'' : ℂ) + (V : ℂ))) *
              (Complex.exp dbm.scale *
                ∑ h : Fin M → Fin 2, ∑ d : Fin M' → Fin 2, dbm.P1 v h * dbm.P2 h d) := by
              rw [Complex.exp_add]; ring
        _ = Complex.exp (-(Jz * δτ : ℂ)) *
              (Complex.exp dbm.scale *
                ∑ h : Fin M → Fin 2, ∑ d : Fin M' → Fin 2, dbm.P1 v h * dbm.P2 h d) := by
              rw [hc_eq]
    · intro dNew _ hdne
      rw [hlm_eq] at hdne
      simp [hlm_eq, hdne]
    · intro h; exact absurd (Finset.mem_univ _) h
  · rw [ite_eq_right hlm_eq]
    have hbody : ∀ dNew h d, body dNew h d = dbm.P1 (vEff dNew) h * dbm.P2 h d :=
      fun dNew h d => hbody_eq dNew (Or.inr hlm_eq) h d
    simp only [hbody, hlm_eq, false_and, ↓reduceIte]
    have hprod_lm : spinVal (v l) * spinVal (v m) = -1 := by
      generalize ha : v l = a at hlm_eq
      generalize hb : v m = b at hlm_eq
      fin_cases a <;> fin_cases b <;> simp_all
    rw [Fin.sum_univ_two]
    have hvl_cases :
        ((v l = 0 ∧ v m = 1) ∨ (v l = 1 ∧ v m = 0)) := by
      generalize ha : v l = a at hlm_eq
      generalize hb : v m = b at hlm_eq
      fin_cases a <;> fin_cases b <;> simp_all
    rcases hvl_cases with ⟨h0, h1⟩ | ⟨h0, h1⟩
    · have hvE0 : vEff 0 = v := by simp [vEff, h0]
      have hvE1 : vEff 1 = Function.update (Function.update v l (v m)) m (v l) := by
        simp [vEff, h0]
      rw [hvE0, hvE1, hprod_lm, h0]
      simp only [spinVal_zero, spinVal_one]
      have h_same_term :
          (cRaw : ℂ) * (Complex.exp (-1 * -1 * (W'' : ℂ)) * Complex.exp (-1 * (V : ℂ)) *
              (Real.sqrt 3 : ℂ)) =
          Complex.exp (Jz * δτ : ℂ) * Complex.cosh (2 * Jxy * δτ : ℂ) := by
        rw [← hc_same, sub_eq_add_neg, Complex.exp_add]; ring_nf
      have h_flip_term :
          (cRaw : ℂ) * (Complex.exp (-1 * 1 * (W'' : ℂ)) * Complex.exp (-1 * (V : ℂ)) *
              (Real.sqrt 3 : ℂ)) =
          Complex.exp (Jz * δτ : ℂ) * Complex.sinh (2 * Jxy * δτ : ℂ) := by
        rw [← hc_flip, sub_eq_add_neg, Complex.exp_add]; ring_nf
      rw [h_same_term, h_flip_term]; ring
    · have hvE1 : vEff 1 = v := by simp [vEff, h0]
      have hvE0 : vEff 0 = Function.update (Function.update v l (v m)) m (v l) := by
        simp [vEff, h0]
      rw [hvE0, hvE1, hprod_lm, h0]
      simp only [spinVal_zero, spinVal_one]
      have h_same_term :
          (cRaw : ℂ) * (Complex.exp (1 * 1 * (W'' : ℂ)) * Complex.exp (-1 * (V : ℂ)) *
              (Real.sqrt 3 : ℂ)) =
          Complex.exp (Jz * δτ : ℂ) * Complex.cosh (2 * Jxy * δτ : ℂ) := by
        rw [← hc_same, sub_eq_add_neg, Complex.exp_add]; ring_nf
      have h_flip_term :
          (cRaw : ℂ) * (Complex.exp (1 * -1 * (W'' : ℂ)) * Complex.exp (-1 * (V : ℂ)) *
              (Real.sqrt 3 : ℂ)) =
          Complex.exp (Jz * δτ : ℂ) * Complex.sinh (2 * Jxy * δτ : ℂ) := by
        rw [← hc_flip, sub_eq_add_neg, Complex.exp_add]; ring_nf
      rw [h_same_term, h_flip_term]; ring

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
