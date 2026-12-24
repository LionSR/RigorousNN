/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
import QICLean.Channel.LorentzNormalForm.SpinorExponential
import QICLean.ManyBody.Sites.Lattice.Edge
import RigorousNN.ConstructiveDBM.Gadgets

/-!
# Constructive Exact DBM Propagators for the Transverse-Field Ising Model

Following Carleo, Nomura & Imada (Nat. Commun. 2018, `arXiv:1802.09558`),
this file formalizes exact, deterministic DBM updates for the diagonal
`e^{-δτ V_{lm} σ_l^z σ_m^z}` and off-diagonal `e^{δτ Γ_l σ_l^x}` imaginary-time
propagators of the transverse-field Ising (TFI) model, connected directly to
`SpinCover.pauli`, `Wolf.exp_smul_pauliVector`, and `ManyBody.Edge` in QICLean:

* `tfiFieldMatrix_eq` — `exp((Γ δτ) • σ^x) = cosh(Γ δτ) • 1 + sinh(Γ δτ) • σ^x`
  via `Wolf.exp_smul_pauliVector` in `QICLean`.
* `tfiDiagPropagator_dbm` — exact `M + 1` hidden, `M'` deep spin DBM update for
  `e^{-δτ V σ_l^z σ_m^z}` on an arbitrary `SpinDeepBM n M M'`.
* `tfiFieldPropagator_dbm` — exact `M + 1` hidden, `M' + 1` deep spin DBM update
  for `e^{δτ Γ σ_l^x}` (`Γ > 0, δτ > 0`) on an arbitrary `SpinDeepBM n M M'`
  (generalizing the zero-bias derivation in `arXiv:1802.09558` to arbitrary
  visible, hidden, and deep biases).
* `tfiTrotterKSteps_dbm` — `K` Trotter steps on any finite interaction graph `G`
  yield an exact `SpinDeepBM` with `M + K (|E| + n)` hidden and `M' + K n` deep
  units (linear scaling in `K (n + |E|)`).
-/

open scoped BigOperators Matrix

namespace RigorousNN
namespace ConstructiveDBM

open RigorousNN.RBM
open RigorousNN.DBM

/-! ### QICLean Pauli-exponential definitions of the TFI local propagators -/

/-- Exact 1-qubit transverse-field matrix exponential `exp((Γ δτ) σ^x)` over
`SpinCover.pauli 0` in QICLean. -/
noncomputable def tfiFieldMatrix (Γ δτ : ℝ) : Matrix (Fin 2) (Fin 2) ℂ :=
  let _ : NormedRing (Matrix (Fin 2) (Fin 2) ℂ) := Matrix.linftyOpNormedRing
  let _ : NormedAlgebra ℝ (Matrix (Fin 2) (Fin 2) ℂ) := Matrix.linftyOpNormedAlgebra
  NormedSpace.exp ((Γ * δτ) • SpinCover.pauli 0)

/-- Closed form of `exp((Γ δτ) σ^x)` obtained directly from
`Wolf.exp_smul_pauliVector` in QICLean. -/
theorem tfiFieldMatrix_eq (Γ δτ : ℝ) :
    tfiFieldMatrix Γ δτ =
      (Real.cosh (Γ * δτ) : ℂ) • (1 : Matrix (Fin 2) (Fin 2) ℂ) +
        (Real.sinh (Γ * δτ) : ℂ) • SpinCover.pauli 0 := by
  let _ : NormedRing (Matrix (Fin 2) (Fin 2) ℂ) := Matrix.linftyOpNormedRing
  let _ : NormedAlgebra ℝ (Matrix (Fin 2) (Fin 2) ℂ) := Matrix.linftyOpNormedAlgebra
  let e₀ : Fin 3 → ℝ := ![1, 0, 0]
  have he₀_norm : ∑ k : Fin 3, e₀ k ^ 2 = 1 := by
    simp [e₀, Fin.sum_univ_three]
  have hpv : Wolf.pauliVector e₀ = SpinCover.pauli 0 := by
    simp [Wolf.pauliVector, e₀, Fin.sum_univ_three]
  have hexp := Wolf.exp_smul_pauliVector e₀ he₀_norm (Γ * δτ)
  rw [hpv] at hexp
  change NormedSpace.exp ((Γ * δτ) • SpinCover.pauli 0) = _
  rw [hexp]
  ext i j
  simp [Matrix.add_apply, Matrix.smul_apply, Complex.real_smul]

/-- Action of the diagonal Ising bond propagator `e^{-δτ V σ_l^z σ_m^z}` on an
`n`-qubit wavefunction `ψ`. -/
noncomputable def tfiDiagOp {n : ℕ} (l m : Fin n) (V δτ : ℝ)
    (ψ : (Fin n → Fin 2) → ℂ) (v : Fin n → Fin 2) : ℂ :=
  Complex.exp (-(δτ * V : ℂ) * spinVal (v l) * spinVal (v m)) * ψ v

/-- Compatibility of `spinVal (v l) * spinVal (v m)` with QICLean's
`SpinCover.pauli 2` (`σ^z`). -/
lemma pauliZ_prod_eq_spinVal (x y : Fin 2) :
    SpinCover.pauli 2 x x * SpinCover.pauli 2 y y = spinVal x * spinVal y := by
  fin_cases x <;> fin_cases y <;> simp [SpinCover.pauli]

/-- Action of the single-site transverse-field propagator `e^{δτ Γ σ_l^x}` on
an `n`-qubit wavefunction `ψ`, defined directly from `tfiFieldMatrix`. -/
noncomputable def tfiFieldOp {n : ℕ} (l : Fin n) (Γ δτ : ℝ)
    (ψ : (Fin n → Fin 2) → ℂ) (v : Fin n → Fin 2) : ℂ :=
  ∑ b : Fin 2, tfiFieldMatrix Γ δτ (v l) b * ψ (Function.update v l b)

/-- Explicit expansion of `tfiFieldOp` into diagonal `cosh` and spin-flip `sinh`
terms. -/
lemma tfiFieldOp_eq {n : ℕ} (l : Fin n) (Γ δτ : ℝ)
    (ψ : (Fin n → Fin 2) → ℂ) (v : Fin n → Fin 2) :
    tfiFieldOp l Γ δτ ψ v =
      (Real.cosh (Γ * δτ) : ℂ) * ψ v +
        (Real.sinh (Γ * δτ) : ℂ) * ψ (Function.update v l (flipBit (v l))) := by
  unfold tfiFieldOp
  rw [tfiFieldMatrix_eq, Fin.sum_univ_two]
  have hupd_self : Function.update v l (v l) = v := Function.update_eq_self l v
  generalize hvl : v l = x
  fin_cases x
  · simp only [Fin.mk_zero] at hvl ⊢
    have h0 : Function.update v l 0 = v := by rw [← hvl, hupd_self]
    simp [SpinCover.pauli, h0]
  · simp only [Fin.mk_one] at hvl ⊢
    have h1 : Function.update v l 1 = v := by rw [← hvl, hupd_self]
    simp [SpinCover.pauli, h1, add_comm]

/-! ### Exact DBM updates for TFI propagators -/

/-- **Diagonal Ising propagator as an exact spin DBM** (Carleo, Nomura & Imada
2018): applying `e^{-δτ V σ_l^z σ_m^z}` to any `SpinDeepBM n M M'` adds `1`
hidden unit and `0` deep units, preserving exact equality on all basis states. -/
theorem tfiDiagPropagator_dbm {n M M' : ℕ} (dbm : SpinDeepBM n M M')
    (l m : Fin n) (V δτ : ℝ) :
    ∃ dbm' : SpinDeepBM n (M + 1) M',
      ∀ v : Fin n → Fin 2, dbm'.eval v = tfiDiagOp l m V δτ dbm.eval v := by
  let W : ℝ := -(δτ * V)
  let dbm' : SpinDeepBM n (M + 1) M' :=
    { scale := dbm.scale + Complex.log (hsConst W : ℂ)
      visBias := dbm.visBias
      hidBias := Fin.snoc dbm.hidBias 0
      deepBias := dbm.deepBias
      visHid := Fin.lastCases
        (fun i => (if i = l then (hsWeight₁ W : ℂ) else 0) +
                  (if i = m then (hsWeight₂ W : ℂ) else 0))
        dbm.visHid
      hidDeep := fun k => Fin.snoc (dbm.hidDeep k) 0 }
  refine ⟨dbm', fun v => ?_⟩
  unfold SpinDeepBM.eval tfiDiagOp
  have hc_ne : (hsConst W : ℂ) ≠ 0 :=
    Complex.ofReal_ne_zero.mpr (ne_of_gt (hsConst_pos W))
  rw [show dbm'.scale = dbm.scale + Complex.log (hsConst W : ℂ) from rfl,
    Complex.exp_add, Complex.exp_log hc_ne]
  let eH : (Fin M → Fin 2) × Fin 2 ≃ (Fin (M + 1) → Fin 2) :=
    { toFun := fun p => Fin.snoc p.1 p.2
      invFun := fun h => (Fin.init h, h (Fin.last M))
      left_inv := fun ⟨h, s⟩ => Prod.ext (funext fun j => by simp [Fin.init]) (by simp)
      right_inv := fun h => Fin.snoc_init_self h }
  rw [← Fintype.sum_equiv eH _ _ (fun _ => rfl), Fintype.sum_prod_type]
  have hterm : ∀ (h : Fin M → Fin 2) (s : Fin 2) (d : Fin M' → Fin 2),
      dbm'.P1 v (eH (h, s)) * dbm'.P2 (eH (h, s)) d =
      Complex.exp (spinVal (v l) * spinVal s * (hsWeight₁ W : ℂ) +
        spinVal (v m) * spinVal s * (hsWeight₂ W : ℂ)) * (dbm.P1 v h * dbm.P2 h d) := by
    intro h s d
    unfold SpinDeepBM.P1 SpinDeepBM.P2
    dsimp only [dbm', eH]
    rw [← Complex.exp_add, ← Complex.exp_add, ← Complex.exp_add]
    congr 1
    rw [Fin.sum_univ_castSucc (n := M), Fin.sum_univ_castSucc (n := M)]
    simp only [Equiv.coe_fn_mk, Fin.snoc_castSucc, Fin.snoc_last, Fin.lastCases_castSucc,
      Fin.lastCases_last, zero_mul, add_zero]
    have hhd : ∀ k : Fin M',
        (∑ j : Fin (M + 1),
          (Fin.snoc (dbm.hidDeep k) 0 : Fin (M + 1) → ℂ) j * spinVal (d k) *
            spinVal ((Fin.snoc h s : Fin (M + 1) → Fin 2) j)) =
        ∑ j : Fin M, dbm.hidDeep k j * spinVal (d k) * spinVal (h j) := by
      intro k
      rw [Fin.sum_univ_castSucc]
      simp
    have hlast :
        (∑ i : Fin n,
          ((if i = l then (hsWeight₁ W : ℂ) else 0) +
           (if i = m then (hsWeight₂ W : ℂ) else 0)) * spinVal s * spinVal (v i)) =
        spinVal (v l) * spinVal s * (hsWeight₁ W : ℂ) +
          spinVal (v m) * spinVal s * (hsWeight₂ W : ℂ) := by
      simp only [add_mul, Finset.sum_add_distrib, ite_mul, zero_mul, Finset.sum_ite_eq',
        Finset.mem_univ, ↓reduceIte]
      ring
    simp_rw [hhd, hlast]
    ring
  simp_rw [hterm]
  have hfactor :
      (∑ h : Fin M → Fin 2, ∑ s : Fin 2, ∑ d : Fin M' → Fin 2,
        Complex.exp (spinVal (v l) * spinVal s * (hsWeight₁ W : ℂ) +
          spinVal (v m) * spinVal s * (hsWeight₂ W : ℂ)) * (dbm.P1 v h * dbm.P2 h d)) =
      (∑ s : Fin 2,
        Complex.exp (spinVal (v l) * spinVal s * (hsWeight₁ W : ℂ) +
          spinVal (v m) * spinVal s * (hsWeight₂ W : ℂ))) *
      (∑ h : Fin M → Fin 2, ∑ d : Fin M' → Fin 2, dbm.P1 v h * dbm.P2 h d) := by
    calc
      (∑ h, ∑ s, ∑ d,
          Complex.exp (spinVal (v l) * spinVal s * (hsWeight₁ W : ℂ) +
            spinVal (v m) * spinVal s * (hsWeight₂ W : ℂ)) * (dbm.P1 v h * dbm.P2 h d))
          = ∑ h, (∑ s, Complex.exp (spinVal (v l) * spinVal s * (hsWeight₁ W : ℂ) +
              spinVal (v m) * spinVal s * (hsWeight₂ W : ℂ))) *
              (∑ d, dbm.P1 v h * dbm.P2 h d) := by
            refine Finset.sum_congr rfl fun h _ => ?_
            simp_rw [← Finset.mul_sum, ← Finset.sum_mul]
      _ = _ := by rw [← Finset.mul_sum]
  rw [hfactor]
  have hdec := twoBodyDecoupling W (v l) (v m)
  have hW : spinVal (v l) * spinVal (v m) * (W : ℂ) =
      -(δτ * V : ℂ) * spinVal (v l) * spinVal (v m) := by
    dsimp [W]; push_cast; ring
  rw [hW] at hdec
  calc
    Complex.exp dbm.scale * (hsConst W : ℂ) *
        ((∑ s : Fin 2,
          Complex.exp (spinVal (v l) * spinVal s * (hsWeight₁ W : ℂ) +
            spinVal (v m) * spinVal s * (hsWeight₂ W : ℂ))) *
          ∑ h, ∑ d, dbm.P1 v h * dbm.P2 h d)
        = ((hsConst W : ℂ) *
            ∑ s : Fin 2,
              Complex.exp (spinVal (v l) * spinVal s * (hsWeight₁ W : ℂ) +
                spinVal (v m) * spinVal s * (hsWeight₂ W : ℂ))) *
          (Complex.exp dbm.scale * ∑ h, ∑ d, dbm.P1 v h * dbm.P2 h d) := by ring
    _ = Complex.exp (-(δτ * V : ℂ) * spinVal (v l) * spinVal (v m)) *
          (Complex.exp dbm.scale * ∑ h, ∑ d, dbm.P1 v h * dbm.P2 h d) := by rw [hdec]

/-- **Transverse-field propagator as an exact spin DBM** (Carleo, Nomura & Imada
2018, generalized to arbitrary visible, hidden, and deep biases): applying
`e^{δτ Γ σ_l^x}` (`Γ > 0, δτ > 0`) to any `SpinDeepBM n M M'` yields an exact
`SpinDeepBM n (M + 1) (M' + 1)`. -/
theorem tfiFieldPropagator_dbm {n M M' : ℕ} (dbm : SpinDeepBM n M M')
    (l : Fin n) {Γ δτ : ℝ} (hΓ : 0 < Γ) (hδ : 0 < δτ) :
    ∃ dbm' : SpinDeepBM n (M + 1) (M' + 1),
      ∀ v : Fin n → Fin 2, dbm'.eval v = tfiFieldOp l Γ δτ dbm.eval v := by
  let θ : ℝ := Γ * δτ
  have hθ : 0 < θ := mul_pos hΓ hδ
  have hsh_pos : 0 < Real.sinh θ := Real.sinh_pos_iff.mpr hθ
  have hch_pos : 0 < Real.cosh θ := Real.cosh_pos θ
  have htanh_pos : 0 < Real.tanh θ := by
    rw [Real.tanh_eq_sinh_div_cosh]; exact div_pos hsh_pos hch_pos
  let W'' : ℝ := (1 / 2) * Real.log (Real.tanh θ)
  let cField : ℝ := Real.sqrt (Real.cosh θ * Real.sinh θ)
  have hcField_pos : 0 < cField := Real.sqrt_pos.mpr (mul_pos hch_pos hsh_pos)
  have hcField_exp_pos : cField * Real.exp W'' = Real.sinh θ := by
    have hexp : Real.exp W'' = Real.sqrt (Real.tanh θ) := by
      dsimp [W'']
      rw [Real.sqrt_eq_rpow, Real.rpow_def_of_pos htanh_pos]
      congr 1; ring
    rw [hexp]
    dsimp [cField]
    rw [← Real.sqrt_mul (le_of_lt (mul_pos hch_pos hsh_pos)), Real.tanh_eq_sinh_div_cosh]
    have hsimp : Real.cosh θ * Real.sinh θ * (Real.sinh θ / Real.cosh θ) = Real.sinh θ ^ 2 := by
      field_simp [ne_of_gt hch_pos]
    rw [hsimp, Real.sqrt_sq (le_of_lt hsh_pos)]
  have hcField_exp_neg : cField * Real.exp (-W'') = Real.cosh θ := by
    have hexp : Real.exp (-W'') = (Real.sqrt (Real.tanh θ))⁻¹ := by
      rw [Real.exp_neg]
      congr 1
      dsimp [W'']
      rw [Real.sqrt_eq_rpow, Real.rpow_def_of_pos htanh_pos]
      congr 1; ring
    rw [hexp]
    dsimp [cField]
    rw [← Real.sqrt_inv, ← Real.sqrt_mul (le_of_lt (mul_pos hch_pos hsh_pos)),
      Real.tanh_eq_sinh_div_cosh, inv_div]
    have hsimp : Real.cosh θ * Real.sinh θ * (Real.cosh θ / Real.sinh θ) = Real.cosh θ ^ 2 := by
      field_simp [ne_of_gt hsh_pos]
    rw [hsimp, Real.sqrt_sq (le_of_lt hch_pos)]
  let dbm' : SpinDeepBM n (M + 1) (M' + 1) :=
    { scale := dbm.scale + Complex.log (cField : ℂ) + Complex.log (hsConst W'' : ℂ)
      visBias := fun i => if i = l then 0 else dbm.visBias i
      hidBias := Fin.snoc dbm.hidBias 0
      deepBias := Fin.snoc dbm.deepBias (-dbm.visBias l)
      visHid := Fin.lastCases
        (fun i => if i = l then (hsWeight₁ W'' : ℂ) else 0)
        (fun j i => if i = l then 0 else dbm.visHid j i)
      hidDeep := Fin.lastCases
        (Fin.lastCases (hsWeight₂ W'' : ℂ) (fun j => -dbm.visHid j l))
        (fun k => Fin.snoc (dbm.hidDeep k) 0) }
  refine ⟨dbm', fun v => ?_⟩
  rw [tfiFieldOp_eq]
  unfold SpinDeepBM.eval
  have hcF_ne : (cField : ℂ) ≠ 0 := Complex.ofReal_ne_zero.mpr (ne_of_gt hcField_pos)
  have hcH_ne : (hsConst W'' : ℂ) ≠ 0 := Complex.ofReal_ne_zero.mpr (ne_of_gt (hsConst_pos W''))
  rw [show dbm'.scale = dbm.scale + Complex.log (cField : ℂ) + Complex.log (hsConst W'' : ℂ)
      from rfl,
    Complex.exp_add, Complex.exp_add, Complex.exp_log hcF_ne, Complex.exp_log hcH_ne]
  let eH : (Fin M → Fin 2) × Fin 2 ≃ (Fin (M + 1) → Fin 2) :=
    { toFun := fun p => Fin.snoc p.1 p.2
      invFun := fun h => (Fin.init h, h (Fin.last M))
      left_inv := fun ⟨h, s⟩ => Prod.ext (funext fun j => by simp [Fin.init]) (by simp)
      right_inv := fun h => Fin.snoc_init_self h }
  let eD : (Fin M' → Fin 2) × Fin 2 ≃ (Fin (M' + 1) → Fin 2) :=
    { toFun := fun p => Fin.snoc p.1 p.2
      invFun := fun d => (Fin.init d, d (Fin.last M'))
      left_inv := fun ⟨d, r⟩ => Prod.ext (funext fun k => by simp [Fin.init]) (by simp)
      right_inv := fun d => Fin.snoc_init_self d }
  rw [← Fintype.sum_equiv eH _ _ (fun _ => rfl), Fintype.sum_prod_type]
  simp_rw [← Fintype.sum_equiv eD _ _ (fun _ => rfl), Fintype.sum_prod_type]
  -- Factor out the new hidden spin `hNew` and deep spin `dNew`.
  have hterm : ∀ (h : Fin M → Fin 2) (hNew : Fin 2) (d : Fin M' → Fin 2) (dNew : Fin 2),
      dbm'.P1 v (eH (h, hNew)) * dbm'.P2 (eH (h, hNew)) (eD (d, dNew)) =
      Complex.exp (spinVal (v l) * spinVal hNew * (hsWeight₁ W'' : ℂ) +
        spinVal dNew * spinVal hNew * (hsWeight₂ W'' : ℂ)) *
        (dbm.P1 (Function.update v l (flipBit dNew)) h * dbm.P2 h d) := by
    intro h hNew d dNew
    unfold SpinDeepBM.P1 SpinDeepBM.P2
    dsimp only [dbm', eH, eD]
    rw [← Complex.exp_add, ← Complex.exp_add, ← Complex.exp_add]
    congr 1
    rw [Fin.sum_univ_castSucc (n := M), Fin.sum_univ_castSucc (n := M),
      Fin.sum_univ_castSucc (n := M'), Fin.sum_univ_castSucc (n := M')]
    simp only [Equiv.coe_fn_mk, Fin.snoc_castSucc, Fin.snoc_last, Fin.lastCases_castSucc,
      Fin.lastCases_last, zero_mul, add_zero]
    have hvis_eq :
        (∑ i : Fin n, (if i = l then 0 else dbm.visBias i) * spinVal (v i)) +
          -dbm.visBias l * spinVal dNew =
        ∑ i : Fin n, dbm.visBias i * spinVal (Function.update v l (flipBit dNew) i) := by
      conv_rhs => rw [← Finset.add_sum_erase _ _ (Finset.mem_univ l)]
      have hlhs :
          (∑ i : Fin n, (if i = l then 0 else dbm.visBias i) * spinVal (v i)) =
          ∑ i ∈ Finset.univ.erase l, dbm.visBias i * spinVal (v i) := by
        rw [← Finset.add_sum_erase _ _ (Finset.mem_univ l)]
        simp only [↓reduceIte, zero_mul, zero_add]
        refine Finset.sum_congr rfl fun i hi => by simp [Finset.ne_of_mem_erase hi]
      rw [hlhs, Function.update_self, spinVal_flipBit]
      have hrest :
          (∑ i ∈ Finset.univ.erase l,
            dbm.visBias i * spinVal (Function.update v l (flipBit dNew) i)) =
          ∑ i ∈ Finset.univ.erase l, dbm.visBias i * spinVal (v i) :=
        Finset.sum_congr rfl fun i hi => by
          rw [Function.update_of_ne (Finset.ne_of_mem_erase hi)]
      rw [hrest]; ring
    have hlast_vh :
        (∑ i : Fin n,
          (if i = l then (hsWeight₁ W'' : ℂ) else 0) * spinVal hNew * spinVal (v i)) =
        spinVal (v l) * spinVal hNew * (hsWeight₁ W'' : ℂ) := by
      simp only [ite_mul, zero_mul, Finset.sum_ite_eq', Finset.mem_univ, ↓reduceIte]
      ring
    have hhd_old : ∀ k : Fin M',
        (∑ j : Fin (M + 1),
          (Fin.snoc (dbm.hidDeep k) 0 : Fin (M + 1) → ℂ) j * spinVal (d k) *
            spinVal ((Fin.snoc h hNew : Fin (M + 1) → Fin 2) j)) =
        ∑ j : Fin M, dbm.hidDeep k j * spinVal (d k) * spinVal (h j) := by
      intro k; rw [Fin.sum_univ_castSucc]; simp
    have hhd_new :
        (∑ j : Fin (M + 1),
          Fin.lastCases (hsWeight₂ W'' : ℂ) (fun j => -dbm.visHid j l) j *
            spinVal dNew * spinVal ((Fin.snoc h hNew : Fin (M + 1) → Fin 2) j)) =
        (∑ j : Fin M, -dbm.visHid j l * spinVal dNew * spinVal (h j)) +
          spinVal dNew * spinVal hNew * (hsWeight₂ W'' : ℂ) := by
      rw [Fin.sum_univ_castSucc]
      simp only [Fin.lastCases_castSucc, Fin.lastCases_last, Fin.snoc_castSucc, Fin.snoc_last]
      ring
    have hvh_comb :
        (∑ j : Fin M, ∑ i : Fin n,
          (if i = l then 0 else dbm.visHid j i) * spinVal (h j) * spinVal (v i)) +
        (∑ j : Fin M, -dbm.visHid j l * spinVal dNew * spinVal (h j)) =
        ∑ j : Fin M, ∑ i : Fin n,
          dbm.visHid j i * spinVal (h j) * spinVal (Function.update v l (flipBit dNew) i) := by
      rw [← Finset.sum_add_distrib]
      refine Finset.sum_congr rfl fun j _ => ?_
      conv_rhs => rw [← Finset.add_sum_erase _ _ (Finset.mem_univ l)]
      have hlhs :
          (∑ i : Fin n, (if i = l then 0 else dbm.visHid j i) * spinVal (h j) * spinVal (v i)) =
          ∑ i ∈ Finset.univ.erase l, dbm.visHid j i * spinVal (h j) * spinVal (v i) := by
        rw [← Finset.add_sum_erase _ _ (Finset.mem_univ l)]
        simp only [↓reduceIte, zero_mul, zero_add]
        refine Finset.sum_congr rfl fun i hi => by simp [Finset.ne_of_mem_erase hi]
      rw [hlhs, Function.update_self, spinVal_flipBit]
      have hrest :
          (∑ i ∈ Finset.univ.erase l,
            dbm.visHid j i * spinVal (h j) * spinVal (Function.update v l (flipBit dNew) i)) =
          ∑ i ∈ Finset.univ.erase l, dbm.visHid j i * spinVal (h j) * spinVal (v i) :=
        Finset.sum_congr rfl fun i hi => by
          rw [Function.update_of_ne (Finset.ne_of_mem_erase hi)]
      rw [hrest]; ring
    simp_rw [hlast_vh, hhd_old, hhd_new]
    rw [← hvis_eq, ← hvh_comb]
    ring
  simp_rw [hterm]
  -- Move `dNew` outermost and sum over `hNew` using `twoBodyDecoupling`.
  have hreord :
      (∑ h : Fin M → Fin 2, ∑ hNew : Fin 2, ∑ d : Fin M' → Fin 2, ∑ dNew : Fin 2,
        Complex.exp (spinVal (v l) * spinVal hNew * (hsWeight₁ W'' : ℂ) +
          spinVal dNew * spinVal hNew * (hsWeight₂ W'' : ℂ)) *
        (dbm.P1 (Function.update v l (flipBit dNew)) h * dbm.P2 h d)) =
      ∑ dNew : Fin 2,
        (∑ hNew : Fin 2,
          Complex.exp (spinVal (v l) * spinVal hNew * (hsWeight₁ W'' : ℂ) +
            spinVal dNew * spinVal hNew * (hsWeight₂ W'' : ℂ))) *
        (∑ h : Fin M → Fin 2, ∑ d : Fin M' → Fin 2,
          dbm.P1 (Function.update v l (flipBit dNew)) h * dbm.P2 h d) :=
    sum_four_factor
      (fun dNew hNew =>
        Complex.exp (spinVal (v l) * spinVal hNew * (hsWeight₁ W'' : ℂ) +
          spinVal dNew * spinVal hNew * (hsWeight₂ W'' : ℂ)))
      (fun dNew h d => dbm.P1 (Function.update v l (flipBit dNew)) h * dbm.P2 h d)
  rw [hreord, Finset.mul_sum]
  have hstep : ∀ dNew : Fin 2,
      Complex.exp dbm.scale * (cField : ℂ) * (hsConst W'' : ℂ) *
        ((∑ hNew : Fin 2,
            Complex.exp (spinVal (v l) * spinVal hNew * (hsWeight₁ W'' : ℂ) +
              spinVal dNew * spinVal hNew * (hsWeight₂ W'' : ℂ))) *
          ∑ h : Fin M → Fin 2, ∑ d : Fin M' → Fin 2,
            dbm.P1 (Function.update v l (flipBit dNew)) h * dbm.P2 h d) =
      ((cField : ℂ) * Complex.exp (spinVal (v l) * spinVal dNew * (W'' : ℂ))) *
        (Complex.exp dbm.scale * ∑ h : Fin M → Fin 2, ∑ d : Fin M' → Fin 2,
          dbm.P1 (Function.update v l (flipBit dNew)) h * dbm.P2 h d) := by
    intro dNew
    have hdec := twoBodyDecoupling W'' (v l) dNew
    calc
      Complex.exp dbm.scale * (cField : ℂ) * (hsConst W'' : ℂ) *
          ((∑ hNew : Fin 2,
              Complex.exp (spinVal (v l) * spinVal hNew * (hsWeight₁ W'' : ℂ) +
                spinVal dNew * spinVal hNew * (hsWeight₂ W'' : ℂ))) *
            ∑ h, ∑ d, dbm.P1 (Function.update v l (flipBit dNew)) h * dbm.P2 h d)
          = (cField : ℂ) *
              ((hsConst W'' : ℂ) *
                ∑ hNew : Fin 2,
                  Complex.exp (spinVal (v l) * spinVal hNew * (hsWeight₁ W'' : ℂ) +
                    spinVal dNew * spinVal hNew * (hsWeight₂ W'' : ℂ))) *
              (Complex.exp dbm.scale *
                ∑ h, ∑ d, dbm.P1 (Function.update v l (flipBit dNew)) h * dbm.P2 h d) := by ring
      _ = _ := by rw [hdec]
  simp_rw [hstep]
  -- Split `∑ dNew : Fin 2` into `dNew = v l` and `dNew = flipBit (v l)`.
  have heq_pos : (cField : ℂ) * Complex.exp (W'' : ℂ) = (Real.sinh θ : ℂ) := by
    have h := congrArg (fun x : ℝ => (x : ℂ)) hcField_exp_pos
    simpa [Complex.ofReal_exp] using h
  have heq_neg : (cField : ℂ) * Complex.exp (-(W'' : ℂ)) = (Real.cosh θ : ℂ) := by
    have h := congrArg (fun x : ℝ => (x : ℂ)) hcField_exp_neg
    simpa [Complex.ofReal_exp] using h
  rw [Fin.sum_univ_two]
  have hself : Function.update v l (v l) = v := Function.update_eq_self l v
  generalize hvl : v l = x
  fin_cases x
  · simp only [Fin.mk_zero] at hvl ⊢
    have h0 : Function.update v l 0 = v := by rw [← hvl, hself]
    simp only [flipBit_zero, flipBit_one, spinVal_zero, spinVal_one, h0]
    rw [show (-1 : ℂ) * -1 * (W'' : ℂ) = (W'' : ℂ) by ring,
      show (-1 : ℂ) * 1 * (W'' : ℂ) = -(W'' : ℂ) by ring, heq_pos, heq_neg]
    ring
  · simp only [Fin.mk_one] at hvl ⊢
    have h1 : Function.update v l 1 = v := by rw [← hvl, hself]
    simp only [flipBit_zero, flipBit_one, spinVal_zero, spinVal_one, h1]
    rw [show (1 : ℂ) * -1 * (W'' : ℂ) = -(W'' : ℂ) by ring,
      show (1 : ℂ) * 1 * (W'' : ℂ) = (W'' : ℂ) by ring, heq_pos, heq_neg]

/-! ### Linear neuron-count scaling for `K` TFI Trotter steps -/

/-- One first-order TFI Trotter step on a list of weighted bonds and site fields. -/
noncomputable def tfiTrotterStep {n : ℕ} (bonds : List (Fin n × Fin n × ℝ))
    (Γ : Fin n → ℝ) (δτ : ℝ) (ψ : (Fin n → Fin 2) → ℂ) : (Fin n → Fin 2) → ℂ :=
  let ψDiag := bonds.foldr (fun e acc => tfiDiagOp e.1 e.2.1 e.2.2 δτ acc) ψ
  (List.finRange n).foldr (fun l acc => tfiFieldOp l (Γ l) δτ acc) ψDiag

private lemma foldr_tfiDiag_dbm {n M M' : ℕ} (dbm : SpinDeepBM n M M') (δτ : ℝ) :
    ∀ bonds : List (Fin n × Fin n × ℝ),
      ∃ dbm' : SpinDeepBM n (M + bonds.length) M',
        ∀ v, dbm'.eval v =
          (bonds.foldr (fun e acc => tfiDiagOp e.1 e.2.1 e.2.2 δτ acc) dbm.eval) v
  | [] => ⟨dbm, fun _ => rfl⟩
  | e :: rest => by
    rcases foldr_tfiDiag_dbm dbm δτ rest with ⟨dbmR, hR⟩
    rcases tfiDiagPropagator_dbm dbmR e.1 e.2.1 e.2.2 δτ with ⟨dbm', h'⟩
    have hm : M + rest.length + 1 = M + (e :: rest).length := by simp; omega
    rw [← hm]
    refine ⟨dbm', fun v => ?_⟩
    rw [h' v, List.foldr_cons]
    have hfun : dbmR.eval = rest.foldr (fun e acc => tfiDiagOp e.1 e.2.1 e.2.2 δτ acc) dbm.eval :=
      funext hR
    rw [hfun]

/-- Transverse-field propagators on a list of sites cost one hidden and one deep unit each. -/
lemma foldr_tfiField_dbm {n M M' : ℕ} (dbm : SpinDeepBM n M M')
    (Γ : Fin n → ℝ) (hΓ : ∀ l, 0 < Γ l) {δτ : ℝ} (hδ : 0 < δτ) :
    ∀ sites : List (Fin n),
      ∃ dbm' : SpinDeepBM n (M + sites.length) (M' + sites.length),
        ∀ v, dbm'.eval v =
          (sites.foldr (fun l acc => tfiFieldOp l (Γ l) δτ acc) dbm.eval) v
  | [] => ⟨dbm, fun _ => rfl⟩
  | l :: rest => by
    rcases foldr_tfiField_dbm dbm Γ hΓ hδ rest with ⟨dbmR, hR⟩
    rcases tfiFieldPropagator_dbm dbmR l (hΓ l) hδ with ⟨dbm', h'⟩
    have hm₁ : M + rest.length + 1 = M + (l :: rest).length := by simp; omega
    have hm₂ : M' + rest.length + 1 = M' + (l :: rest).length := by simp; omega
    rw [← hm₁, ← hm₂]
    refine ⟨dbm', fun v => ?_⟩
    rw [h' v, List.foldr_cons]
    have hfun : dbmR.eval = rest.foldr (fun l acc => tfiFieldOp l (Γ l) δτ acc) dbm.eval :=
      funext hR
    rw [hfun]

/-- **`K` TFI Trotter steps scale linearly in `K (|E| + n)`** (Carleo, Nomura &
Imada 2018): iterating `K` Trotter steps on any interaction graph `G` with edge
couplings `V : ManyBody.Edge G → ℝ` and positive fields `Γ : Fin n → ℝ` yields
an exact `SpinDeepBM n (M + K * (|E| + n)) (M' + K * n)`. -/
theorem tfiTrotterKSteps_dbm {n M M' : ℕ} (G : SimpleGraph (Fin n)) [DecidableRel G.Adj]
    (V : ManyBody.Edge G → ℝ) (Γ : Fin n → ℝ) (hΓ : ∀ l, 0 < Γ l)
    {δτ : ℝ} (hδ : 0 < δτ) (dbm : SpinDeepBM n M M') :
    ∀ K : ℕ,
      let bonds : List (Fin n × Fin n × ℝ) :=
        (Finset.univ : Finset (ManyBody.Edge G)).toList.map fun e => (e.1.1, e.1.2, V e)
      ∃ dbm' : SpinDeepBM n (M + K * (Fintype.card (ManyBody.Edge G) + n)) (M' + K * n),
        ∀ v : Fin n → Fin 2,
          dbm'.eval v = (tfiTrotterStep bonds Γ δτ)^[K] dbm.eval v
  | 0 => by
    dsimp only
    have h1 : M + 0 * (Fintype.card (ManyBody.Edge G) + n) = M := by simp
    have h2 : M' + 0 * n = M' := by simp
    rw [h1, h2]
    exact ⟨dbm, fun _ => rfl⟩
  | K + 1 => by
    dsimp only
    set bonds : List (Fin n × Fin n × ℝ) :=
      (Finset.univ : Finset (ManyBody.Edge G)).toList.map fun e => (e.1.1, e.1.2, V e)
    have hblen : bonds.length = Fintype.card (ManyBody.Edge G) := by
      simp [bonds]
    rcases tfiTrotterKSteps_dbm G V Γ hΓ hδ dbm K with ⟨dbmK, hK⟩
    rcases foldr_tfiDiag_dbm dbmK δτ bonds with ⟨dbmD, hD⟩
    rcases foldr_tfiField_dbm dbmD Γ hΓ hδ (List.finRange n) with ⟨dbmF, hF⟩
    have hm₁ : M + K * (Fintype.card (ManyBody.Edge G) + n) + bonds.length +
        (List.finRange n).length =
        M + (K + 1) * (Fintype.card (ManyBody.Edge G) + n) := by
      rw [hblen, List.length_finRange]; ring
    have hm₂ : M' + K * n + (List.finRange n).length = M' + (K + 1) * n := by
      rw [List.length_finRange]; ring
    rw [← hm₁, ← hm₂]
    refine ⟨dbmF, fun v => ?_⟩
    rw [hF v, Function.iterate_succ_apply']
    have hDfun : dbmD.eval =
        bonds.foldr (fun e acc => tfiDiagOp e.1 e.2.1 e.2.2 δτ acc) dbmK.eval := funext hD
    have hKfun : dbmK.eval = (tfiTrotterStep bonds Γ δτ)^[K] dbm.eval := funext hK
    rw [hDfun, hKfun]
    rfl

end ConstructiveDBM
end RigorousNN
