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
  obtain ⟨dbm', h⟩ := exists_mul_twoBody dbm l m (-(δτ * V)) one_ne_zero
  refine ⟨dbm', fun v => ?_⟩
  rw [h, tfiDiagOp, one_mul]
  push_cast
  ring_nf

/-- **Transverse-field propagator as an exact spin DBM** (Carleo, Nomura & Imada
2018, generalized to arbitrary visible, hidden, and deep biases): applying
`e^{δτ Γ σ_l^x}` (`Γ > 0, δτ > 0`) to any `SpinDeepBM n M M'` yields an exact
`SpinDeepBM n (M + 1) (M' + 1)`. -/
theorem tfiFieldPropagator_dbm {n M M' : ℕ} (dbm : SpinDeepBM n M M')
    (l : Fin n) {Γ δτ : ℝ} (hΓ : 0 < Γ) (hδ : 0 < δτ) :
    ∃ dbm' : SpinDeepBM n (M + 1) (M' + 1),
      ∀ v : Fin n → Fin 2, dbm'.eval v = tfiFieldOp l Γ δτ dbm.eval v := by
  obtain ⟨c, W, hc, h1, h2⟩ := exists_mul_exp_eq (Real.cosh_pos (Γ * δτ))
    (Real.sinh_pos_iff.2 (mul_pos hΓ hδ))
  have hW : (hsConst W : ℂ) ≠ 0 := Complex.ofReal_ne_zero.2 (hsConst_pos W).ne'
  obtain ⟨dbm', h⟩ := exists_newDeepUnit (m := 1) dbm l (Pi.single l 1)
    (fun _ => Pi.single l (hsWeight₁ W : ℂ)) (fun _ => (hsWeight₂ W : ℂ)) (mul_ne_zero hc hW)
  refine ⟨dbm', fun v => ?_⟩
  have hterm : ∀ d : Fin 2, c * (hsConst W : ℂ) * (∏ _r : Fin 1, (2 * Complex.cosh
      ((∑ i, (Pi.single l (hsWeight₁ W : ℂ) : Fin n → ℂ) i * spinVal (v i)) +
        (hsWeight₂ W : ℂ) * spinVal d))) *
      amplitude dbm (fun i => spinVal (v i) + (spinVal d - spinVal (v l)) *
        (Pi.single l 1 : Fin n → ℂ) i) =
      c * Complex.exp (spinVal (v l) * spinVal d * W) * dbm.eval (Function.update v l d) := by
    intro d
    rw [← twoBodyDecoupling_cosh, eval_eq_amplitude]
    congr 1
    · simp [Pi.single_apply, mul_comm, mul_assoc]
    · congr 1
      funext i
      rcases eq_or_ne i l with rfl | hi <;> simp [*]
  rw [h, tfiFieldOp_eq, Finset.sum_congr rfl fun d _ => hterm d, ← h1, ← h2, Fin.sum_univ_two]
  have hself : Function.update v l (v l) = v := Function.update_eq_self l v
  generalize v l = x at hself ⊢
  fin_cases x <;> simp only [Fin.mk_zero, Fin.mk_one] at hself ⊢ <;> simp [hself]
  ring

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
