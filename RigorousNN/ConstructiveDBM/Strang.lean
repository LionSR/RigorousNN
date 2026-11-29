/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
import QICLean.Analysis.Exponential.ProductFormula
import RigorousNN.ConstructiveDBM.TFI
import RigorousNN.DBM.GroundState

/-!
# Second-Order Trotter--Suzuki (Strang) DBM Propagators and TFI Ground-State Convergence

Following Carleo, Nomura & Imada (Nat. Commun. 2018, `arXiv:1802.09558`, Eq. (2)),
this file strengthens Chapter 6 in two directions:

1. **Second-order symmetric Trotter--Suzuki (Strang) TFI DBM** (`tfiStrangStep`,
   `tfiStrangKSteps_dbm`): merging adjacent diagonal half-steps
   `G_Z(δτ / 2) ∘ G_Z(δτ / 2) = G_Z(δτ)` realizes `K ≥ 1` symmetric second-order
   steps on any finite graph `G` identically by a spin DBM with
   `M + K * (|E| + n) + |E|` hidden units and `M' + K * n` deep units — saving
   `(K - 1) * |E|` hidden units over unmerged repetition while reducing Trotter
   error from `O(τ² / K)` to `O(τ³ / K²)`.
2. **End-to-end TFI ground-state approximation** (`tfi_strang_error_le`,
   `tfi_groundState_constructive_dbm`): lifting the TFI diagonal and transverse-field
   generators to `2^n × 2^n` Hermitian matrices, connecting directly to
   `QICLean.Analysis.Exponential.ProductFormula.norm_strang_sub_exp_le` and
   `RigorousNN.DBM.imaginaryTime_groundState_approx`, we prove that constructive
   second-order Strang spin DBMs converge to the unique gapped TFI ground state in
   `ℓ²` norm to arbitrary accuracy `ε > 0`.
-/

open scoped BigOperators Matrix Matrix.Norms.L2Operator

namespace RigorousNN
namespace ConstructiveDBM

open RigorousNN.RBM
open RigorousNN.DBM

/-! ### Merged second-order Trotter--Suzuki (Strang) TFI DBM -/

/-- Full diagonal Ising layer `G_Z(δτ) = ∏_{e ∈ bonds} e^{-δτ V_e σ_l^z σ_m^z}`. -/
noncomputable def tfiDiagLayer {n : ℕ} (bonds : List (Fin n × Fin n × ℝ)) (δτ : ℝ)
    (ψ : (Fin n → Fin 2) → ℂ) : (Fin n → Fin 2) → ℂ :=
  bonds.foldr (fun e acc => tfiDiagOp e.1 e.2.1 e.2.2 δτ acc) ψ

/-- Full transverse-field layer `G_X(δτ) = ∏_{l : Fin n} e^{δτ Γ_l σ_l^x}`. -/
noncomputable def tfiFieldLayer {n : ℕ} (Γ : Fin n → ℝ) (δτ : ℝ)
    (ψ : (Fin n → Fin 2) → ℂ) : (Fin n → Fin 2) → ℂ :=
  (List.finRange n).foldr (fun l acc => tfiFieldOp l (Γ l) δτ acc) ψ

/-- One symmetric second-order Trotter--Suzuki (Strang) TFI step:
`G_Z(δτ / 2) ∘ G_X(δτ) ∘ G_Z(δτ / 2)`. -/
noncomputable def tfiStrangStep {n : ℕ} (bonds : List (Fin n × Fin n × ℝ))
    (Γ : Fin n → ℝ) (δτ : ℝ) (ψ : (Fin n → Fin 2) → ℂ) : (Fin n → Fin 2) → ℂ :=
  tfiDiagLayer bonds (δτ / 2) (tfiFieldLayer Γ δτ (tfiDiagLayer bonds (δτ / 2) ψ))

lemma tfiDiagLayer_eval {n : ℕ} (bonds : List (Fin n × Fin n × ℝ)) (δτ : ℝ)
    (ψ : (Fin n → Fin 2) → ℂ) (v : Fin n → Fin 2) :
    tfiDiagLayer bonds δτ ψ v =
      Complex.exp (-(δτ : ℂ) *
        (bonds.map fun e => (e.2.2 : ℂ) * spinVal (v e.1) * spinVal (v e.2.1)).sum) * ψ v := by
  induction bonds with
  | nil => simp [tfiDiagLayer]
  | cons e rest ih =>
    change tfiDiagOp e.1 e.2.1 e.2.2 δτ (tfiDiagLayer rest δτ ψ) v = _
    simp only [tfiDiagOp, List.map_cons, List.sum_cons]
    rw [ih, ← mul_assoc, ← Complex.exp_add]
    congr 2
    ring

/-- Adjacent diagonal Ising layers merge into a single diagonal layer of summed
time step: `G_Z(δ₁) ∘ G_Z(δ₂) = G_Z(δ₁ + δ₂)`. -/
lemma tfiDiagLayer_comp {n : ℕ} (bonds : List (Fin n × Fin n × ℝ)) (δ₁ δ₂ : ℝ)
    (ψ : (Fin n → Fin 2) → ℂ) :
    tfiDiagLayer bonds δ₁ (tfiDiagLayer bonds δ₂ ψ) = tfiDiagLayer bonds (δ₁ + δ₂) ψ := by
  funext v
  rw [tfiDiagLayer_eval, tfiDiagLayer_eval, tfiDiagLayer_eval, ← mul_assoc, ← Complex.exp_add]
  congr 2
  push_cast; ring

/-- Exact DBM update for `tfiDiagLayer` adding `bonds.length` hidden units. -/
lemma tfiDiagLayer_dbm {n M M' : ℕ} (dbm : SpinDeepBM n M M') (δτ : ℝ) :
    ∀ bonds : List (Fin n × Fin n × ℝ),
      ∃ dbm' : SpinDeepBM n (M + bonds.length) M',
        ∀ v, dbm'.eval v = tfiDiagLayer bonds δτ dbm.eval v
  | [] => ⟨dbm, fun _ => rfl⟩
  | e :: rest => by
    rcases tfiDiagLayer_dbm dbm δτ rest with ⟨dbmR, hR⟩
    rcases tfiDiagPropagator_dbm dbmR e.1 e.2.1 e.2.2 δτ with ⟨dbm', h'⟩
    have hm : M + rest.length + 1 = M + (e :: rest).length := by simp; omega
    rw [← hm]
    refine ⟨dbm', fun v => ?_⟩
    rw [h' v]
    have hfun : dbmR.eval = tfiDiagLayer rest δτ dbm.eval := funext hR
    rw [hfun]
    rfl

/-- Exact DBM update for `tfiFieldLayer` adding `n` hidden and `n` deep units. -/
lemma tfiFieldLayer_dbm {n M M' : ℕ} (dbm : SpinDeepBM n M M')
    (Γ : Fin n → ℝ) (hΓ : ∀ l, 0 < Γ l) {δτ : ℝ} (hδ : 0 < δτ) :
    ∃ dbm' : SpinDeepBM n (M + n) (M' + n),
      ∀ v, dbm'.eval v = tfiFieldLayer Γ δτ dbm.eval v := by
  have haux : ∀ (sites : List (Fin n)),
      ∃ dbm' : SpinDeepBM n (M + sites.length) (M' + sites.length),
        ∀ v, dbm'.eval v = (sites.foldr (fun l acc => tfiFieldOp l (Γ l) δτ acc) dbm.eval) v := by
    intro sites
    induction sites with
    | nil => exact ⟨dbm, fun _ => rfl⟩
    | cons l rest ih =>
      rcases ih with ⟨dbmR, hR⟩
      rcases tfiFieldPropagator_dbm dbmR l (hΓ l) hδ with ⟨dbm', h'⟩
      have hm₁ : M + rest.length + 1 = M + (l :: rest).length := by simp; omega
      have hm₂ : M' + rest.length + 1 = M' + (l :: rest).length := by simp; omega
      rw [← hm₁, ← hm₂]
      refine ⟨dbm', fun v => ?_⟩
      rw [h' v, List.foldr_cons]
      have hfun : dbmR.eval = rest.foldr (fun l acc => tfiFieldOp l (Γ l) δτ acc) dbm.eval :=
        funext hR
      rw [hfun]
  have h := haux (List.finRange n)
  rwa [List.length_finRange] at h

/-- Merging adjacent diagonal half-steps rewrites `K + 1` second-order Strang
steps as `G_Z(δτ/2) ∘ (G_X(δτ) ∘ G_Z(δτ))^K ∘ G_X(δτ) ∘ G_Z(δτ/2)`. -/
lemma tfiStrangStep_iterate_merged {n : ℕ} (bonds : List (Fin n × Fin n × ℝ))
    (Γ : Fin n → ℝ) (δτ : ℝ) (ψ : (Fin n → Fin 2) → ℂ) :
    ∀ K : ℕ,
      (tfiStrangStep bonds Γ δτ)^[K + 1] ψ =
        tfiDiagLayer bonds (δτ / 2)
          ((tfiTrotterStep bonds Γ δτ)^[K]
            (tfiFieldLayer Γ δτ (tfiDiagLayer bonds (δτ / 2) ψ)))
  | 0 => by rfl
  | K + 1 => by
    rw [Function.iterate_succ_apply', tfiStrangStep_iterate_merged bonds Γ δτ ψ K]
    unfold tfiStrangStep
    rw [tfiDiagLayer_comp, add_halves]
    change tfiDiagLayer bonds (δτ / 2)
      (tfiTrotterStep bonds Γ δτ
        ((tfiTrotterStep bonds Γ δτ)^[K]
          (tfiFieldLayer Γ δτ (tfiDiagLayer bonds (δτ / 2) ψ)))) = _
    rw [← Function.iterate_succ_apply' (tfiTrotterStep bonds Γ δτ) K]

/-- Canonical bond list of a finite simple graph `G` with edge couplings `V`. -/
noncomputable def tfiGraphBonds {n : ℕ} (G : SimpleGraph (Fin n)) [DecidableRel G.Adj]
    (V : ManyBody.Edge G → ℝ) : List (Fin n × Fin n × ℝ) :=
  (Finset.univ : Finset (ManyBody.Edge G)).toList.map fun e => (e.1.1, e.1.2, V e)

/-- **Second-order symmetric Trotter--Suzuki (Strang) TFI DBM** (Carleo, Nomura
& Imada 2018, Eq. (2)): `K ≥ 1` symmetric Strang steps on any finite interaction
graph `G` with positive transverse fields `Γ > 0` are realized identically by a
spin DBM with `M + K * (|E| + n) + |E|` hidden units and `M' + K * n` deep units
(merging all `K - 1` interior diagonal half-steps). -/
theorem tfiStrangKSteps_dbm {n M M' : ℕ} (G : SimpleGraph (Fin n)) [DecidableRel G.Adj]
    (V : ManyBody.Edge G → ℝ) (Γ : Fin n → ℝ) (hΓ : ∀ l, 0 < Γ l)
    {δτ : ℝ} (hδ : 0 < δτ) (dbm : SpinDeepBM n M M') {K : ℕ} (hK : 1 ≤ K) :
    ∃ dbm' : SpinDeepBM n (M + K * (Fintype.card (ManyBody.Edge G) + n) +
        Fintype.card (ManyBody.Edge G)) (M' + K * n),
      ∀ v : Fin n → Fin 2,
        dbm'.eval v = (tfiStrangStep (tfiGraphBonds G V) Γ δτ)^[K] dbm.eval v := by
  obtain ⟨k, rfl⟩ : ∃ k, K = k + 1 := ⟨K - 1, by omega⟩
  have hblen : (tfiGraphBonds G V).length = Fintype.card (ManyBody.Edge G) := by
    simp [tfiGraphBonds]
  -- Initial half-step `G_Z(δτ / 2)`: adds `|E|` hidden units.
  rcases tfiDiagLayer_dbm dbm (δτ / 2) (tfiGraphBonds G V) with ⟨dbm0, h0⟩
  -- Initial transverse-field layer `G_X(δτ)`: adds `n` hidden, `n` deep.
  rcases tfiFieldLayer_dbm dbm0 Γ hΓ hδ with ⟨dbm1, h1⟩
  -- `k` interior merged first-order steps `G_X(δτ) ∘ G_Z(δτ)`.
  rcases tfiTrotterKSteps_dbm G V Γ hΓ hδ dbm1 k with ⟨dbm2, h2⟩
  -- Final half-step `G_Z(δτ / 2)`: adds `|E|` hidden units.
  rcases tfiDiagLayer_dbm dbm2 (δτ / 2) (tfiGraphBonds G V) with ⟨dbm3, h3⟩
  have hm₁ : M + (tfiGraphBonds G V).length + n + k * (Fintype.card (ManyBody.Edge G) + n) +
      (tfiGraphBonds G V).length =
      M + (k + 1) * (Fintype.card (ManyBody.Edge G) + n) + Fintype.card (ManyBody.Edge G) := by
    rw [hblen]; ring
  have hm₂ : M' + n + k * n = M' + (k + 1) * n := by ring
  rw [← hm₁, ← hm₂]
  refine ⟨dbm3, fun v => ?_⟩
  rw [h3 v, tfiStrangStep_iterate_merged]
  have hf2 : dbm2.eval = (tfiTrotterStep (tfiGraphBonds G V) Γ δτ)^[k] dbm1.eval := funext h2
  have hf1 : dbm1.eval = tfiFieldLayer Γ δτ dbm0.eval := funext h1
  have hf0 : dbm0.eval = tfiDiagLayer (tfiGraphBonds G V) (δτ / 2) dbm.eval := funext h0
  rw [hf2, hf1, hf0]

/-! ### Matrix representation of the TFI Hamiltonian and Strang error via QICLean -/

/-- Diagonal Ising Hamiltonian matrix `H_Z = ∑_{(l,m) ∈ E} V_{lm} σ_l^z σ_m^z`. -/
def tfiDiagHamiltonian {n : ℕ} (bonds : List (Fin n × Fin n × ℝ)) :
    Matrix (Fin n → Fin 2) (Fin n → Fin 2) ℂ :=
  Matrix.diagonal fun v =>
    (bonds.map fun e => (e.2.2 : ℂ) * spinVal (v e.1) * spinVal (v e.2.1)).sum

/-- Single-site transverse-field matrix `-Γ_l σ_l^x`. -/
def tfiSingleFieldMatrix {n : ℕ} (l : Fin n) (Γl : ℝ) :
    Matrix (Fin n → Fin 2) (Fin n → Fin 2) ℂ :=
  fun v u => if u = Function.update v l (flipBit (v l)) then -(Γl : ℂ) else 0

/-- Full transverse-field Hamiltonian matrix `H_X = -∑_l Γ_l σ_l^x`. -/
def tfiFieldHamiltonian {n : ℕ} (Γ : Fin n → ℝ) :
    Matrix (Fin n → Fin 2) (Fin n → Fin 2) ℂ :=
  ∑ l : Fin n, tfiSingleFieldMatrix l (Γ l)

/-- Full TFI Hamiltonian `H_TFI = H_Z + H_X`. -/
def tfiHamiltonian {n : ℕ} (bonds : List (Fin n × Fin n × ℝ)) (Γ : Fin n → ℝ) :
    Matrix (Fin n → Fin 2) (Fin n → Fin 2) ℂ :=
  tfiDiagHamiltonian bonds + tfiFieldHamiltonian Γ

lemma tfiDiagHamiltonian_isHermitian {n : ℕ} (bonds : List (Fin n × Fin n × ℝ)) :
    (tfiDiagHamiltonian bonds).IsHermitian := by
  unfold tfiDiagHamiltonian
  rw [Matrix.isHermitian_diagonal_iff]
  intro v
  induction bonds with
  | nil => simp
  | cons e rest ih =>
    simp only [List.map_cons, List.sum_cons]
    refine IsSelfAdjoint.add ?_ ih
    rw [IsSelfAdjoint]
    have hsv : ∀ b : Fin 2, star (spinVal b) = spinVal b := fun b => by fin_cases b <;> simp
    rw [star_mul, star_mul, hsv, hsv, Complex.star_def, Complex.conj_ofReal]
    ring

lemma tfiSingleFieldMatrix_isHermitian {n : ℕ} (l : Fin n) (Γl : ℝ) :
    (tfiSingleFieldMatrix l Γl).IsHermitian := by
  ext v u
  simp only [Matrix.conjTranspose_apply, tfiSingleFieldMatrix]
  have hsymm : (v = Function.update u l (flipBit (u l))) ↔
      (u = Function.update v l (flipBit (v l))) := by
    constructor <;> intro h <;> subst h <;> funext i <;> by_cases hi : i = l
    · subst hi; simp [flipBit_flipBit]
    · simp [Function.update, hi]
    · subst hi; simp [flipBit_flipBit]
    · simp [Function.update, hi]
  by_cases h : u = Function.update v l (flipBit (v l))
  · rw [ite_eq_left h, ite_eq_left (hsymm.mpr h)]; simp
  · rw [ite_eq_right h, ite_eq_right (fun h' => h (hsymm.mp h'))]; simp

lemma tfiHamiltonian_isHermitian {n : ℕ} (bonds : List (Fin n × Fin n × ℝ)) (Γ : Fin n → ℝ) :
    (tfiHamiltonian bonds Γ).IsHermitian := by
  refine (tfiDiagHamiltonian_isHermitian bonds).add ?_
  unfold tfiFieldHamiltonian
  have hsum : ∀ s : Finset (Fin n),
      (∑ l ∈ s, tfiSingleFieldMatrix l (Γ l)).IsHermitian := by
    intro s
    induction s using Finset.induction_on with
    | empty => simp [Matrix.isHermitian_zero]
    | @insert a s ha ih =>
      rw [Finset.sum_insert ha]
      exact (tfiSingleFieldMatrix_isHermitian a (Γ a)).add ih
  exact hsum Finset.univ

/-- Exact matrix-exponential identity for the diagonal TFI layer:
`exp((-δτ) • H_Z) *ᵥ ψ = tfiDiagLayer bonds δτ ψ`. -/
lemma exp_tfiDiagHamiltonian_mulVec {n : ℕ} (bonds : List (Fin n × Fin n × ℝ)) (δτ : ℝ)
    (ψ : (Fin n → Fin 2) → ℂ) :
    NormedSpace.exp ((-δτ : ℂ) • tfiDiagHamiltonian bonds) *ᵥ ψ = tfiDiagLayer bonds δτ ψ := by
  have hdiag : ((-δτ : ℂ) • tfiDiagHamiltonian bonds) =
      Matrix.diagonal (fun v => -(δτ : ℂ) *
        (bonds.map fun e => (e.2.2 : ℂ) * spinVal (v e.1) * spinVal (v e.2.1)).sum) := by
    ext v u
    simp only [Matrix.smul_apply, tfiDiagHamiltonian, Matrix.diagonal_apply, smul_eq_mul]
    split_ifs <;> ring
  rw [hdiag]
  have hexp_diag : ∀ d : (Fin n → Fin 2) → ℂ,
      NormedSpace.exp (Matrix.diagonal d) = Matrix.diagonal (fun v => Complex.exp (d v)) := by
    intro d
    ext v u
    have hpow : ∀ k : ℕ, (Matrix.diagonal d ^ k) v u =
        if v = u then d v ^ k else 0 := by
      intro k
      induction k with
      | zero => simp [Matrix.one_apply]
      | succ k ih =>
        rw [pow_succ, Matrix.mul_apply, Finset.sum_eq_single u]
        · rw [ih, Matrix.diagonal_apply_eq]
          by_cases hvu : v = u
          · subst hvu; simp [pow_succ]
          · simp [hvu]
        · intro w _ hw; simp [Matrix.diagonal_apply_ne _ hw]
        · intro h; exact absurd (Finset.mem_univ u) h
    let evalEntry : Matrix (Fin n → Fin 2) (Fin n → Fin 2) ℂ →L[ℂ] ℂ :=
      LinearMap.toContinuousLinearMap
        { toFun := fun M => M v u
          map_add' := fun _ _ => rfl
          map_smul' := fun _ _ => rfl }
    change evalEntry (NormedSpace.exp (Matrix.diagonal d)) = _
    rw [NormedSpace.exp_eq_tsum ℂ, evalEntry.map_tsum (NormedSpace.expSeries_summable' _)]
    change (∑' k : ℕ, ((k.factorial : ℂ)⁻¹) * (Matrix.diagonal d ^ k) v u) = _
    simp_rw [hpow]
    by_cases hvu : v = u
    · subst hvu
      simp only [↓reduceIte, Matrix.diagonal_apply_eq]
      rw [Complex.exp_eq_exp_ℂ, NormedSpace.exp_eq_tsum ℂ]
      simp only [smul_eq_mul]
    · simp [hvu]
  rw [hexp_diag]
  funext v
  rw [Matrix.mulVec_diagonal, tfiDiagLayer_eval]

/-- Single-site transverse-field matrices on distinct sites commute. -/
lemma tfiSingleFieldMatrix_commute {n : ℕ} (Γ : Fin n → ℝ) (l₁ l₂ : Fin n) :
    Commute (tfiSingleFieldMatrix l₁ (Γ l₁)) (tfiSingleFieldMatrix l₂ (Γ l₂)) := by
  by_cases h : l₁ = l₂
  · subst h; exact Commute.refl _
  · ext v u
    simp only [Matrix.mul_apply, tfiSingleFieldMatrix]
    rw [Finset.sum_eq_single (Function.update v l₁ (flipBit (v l₁))),
      Finset.sum_eq_single (Function.update v l₂ (flipBit (v l₂)))]
    · have hcomm :
          Function.update (Function.update v l₁ (flipBit (v l₁))) l₂
            (flipBit (Function.update v l₁ (flipBit (v l₁)) l₂)) =
          Function.update (Function.update v l₂ (flipBit (v l₂))) l₁
            (flipBit (Function.update v l₂ (flipBit (v l₂)) l₁)) := by
        funext i
        by_cases h1 : i = l₁
        · subst h1; simp [Function.update, h]
        · by_cases h2 : i = l₂
          · subst h2; simp [Function.update, Ne.symm h]
          · simp [Function.update, h1, h2]
      simp only [↓reduceIte, hcomm]; split_ifs <;> ring
    · intro w _ hw; simp [hw]
    · intro hmem; exact absurd (Finset.mem_univ _) hmem
    · intro w _ hw; simp [hw]
    · intro hmem; exact absurd (Finset.mem_univ _) hmem

/-- Single-site `exp((-δτ) • (-Γ_l σ_l^x)) *ᵥ ψ = tfiFieldOp l (Γ l) δτ ψ`. -/
lemma exp_tfiSingleFieldMatrix_mulVec {n : ℕ} (l : Fin n) (Γl δτ : ℝ)
    (ψ : (Fin n → Fin 2) → ℂ) :
    NormedSpace.exp ((-δτ : ℂ) • tfiSingleFieldMatrix l Γl) *ᵥ ψ = tfiFieldOp l Γl δτ ψ := by
  -- Use `M^2 = (Γl * δτ)^2 • 1` so `exp M = cosh(Γl δτ) • 1 + sinh(Γl δτ) • X_l`.
  let Xl : Matrix (Fin n → Fin 2) (Fin n → Fin 2) ℂ :=
    fun v u => if u = Function.update v l (flipBit (v l)) then 1 else 0
  have hM_eq : (-δτ : ℂ) • tfiSingleFieldMatrix l Γl = ((Γl * δτ : ℝ) : ℂ) • Xl := by
    ext v u
    rw [Matrix.smul_apply, Matrix.smul_apply]
    simp only [tfiSingleFieldMatrix, Xl, smul_eq_mul]
    split_ifs <;> (push_cast; ring)
  have hXl_sq : Xl * Xl = 1 := by
    ext v u
    rw [Matrix.mul_apply, Matrix.one_apply]
    simp only [Xl]
    rw [Finset.sum_eq_single (Function.update v l (flipBit (v l)))]
    · have hfl : Function.update (Function.update v l (flipBit (v l))) l
          (flipBit (Function.update v l (flipBit (v l)) l)) = v := by
        funext i; by_cases hi : i = l
        · subst hi; simp [flipBit_flipBit]
        · simp [Function.update, hi]
      rw [hfl]
      by_cases hvu : v = u
      · subst hvu; simp
      · simp [hvu, Ne.symm hvu]
    · intro w _ hw; simp [hw]
    · intro hmem; exact absurd (Finset.mem_univ _) hmem
  have hexp_Xl : ∀ t : ℝ,
      NormedSpace.exp ((t : ℂ) • Xl) =
        (Real.cosh t : ℂ) • (1 : Matrix _ _ ℂ) + (Real.sinh t : ℂ) • Xl := by
    intro t
    -- Use `exp(t Xl) = (1/2)(1 + Xl) e^t + (1/2)(1 - Xl) e^{-t}` via orthogonal projectors.
    let Pplus : Matrix (Fin n → Fin 2) (Fin n → Fin 2) ℂ := ((1 / 2 : ℝ) : ℂ) • (1 + Xl)
    let Pminus : Matrix (Fin n → Fin 2) (Fin n → Fin 2) ℂ := ((1 / 2 : ℝ) : ℂ) • (1 - Xl)
    have hsumP : Pplus + Pminus = 1 := by
      dsimp [Pplus, Pminus]; rw [← smul_add]; ext v u; simp; ring
    have hXp : Xl * Pplus = Pplus := by
      dsimp [Pplus]; rw [Matrix.mul_smul, mul_add, mul_one, hXl_sq, add_comm]
    have hXm : Xl * Pminus = -Pminus := by
      dsimp [Pminus]; rw [Matrix.mul_smul, mul_sub, mul_one, hXl_sq, ← smul_neg]
      congr 1; simp
    have hpow_sum : ∀ k : ℕ, ((t : ℂ) • Xl) ^ k =
        ((t : ℂ) ^ k) • Pplus + ((-(t : ℂ)) ^ k) • Pminus := by
      intro k
      induction k with
      | zero => simp [hsumP]
      | succ k ih =>
        have h1 : ((t : ℂ) • Xl) * (((t : ℂ) ^ k) • Pplus) = ((t : ℂ) ^ (k + 1)) • Pplus := by
          rw [Matrix.smul_mul, Matrix.mul_smul, hXp, smul_smul, pow_succ']
        have h2 : ((t : ℂ) • Xl) * (((-(t : ℂ)) ^ k) • Pminus) =
            ((-(t : ℂ)) ^ (k + 1)) • Pminus := by
          rw [Matrix.smul_mul, Matrix.mul_smul, hXm, smul_neg, smul_neg, smul_smul, ← neg_smul,
            pow_succ']
          congr 1; ring
        rw [pow_succ', ih, mul_add, h1, h2]
    rw [NormedSpace.exp_eq_tsum ℂ]
    simp_rw [hpow_sum, smul_add, smul_smul]
    have hsum1 : Summable fun k : ℕ => (k.factorial : ℂ)⁻¹ * (t : ℂ) ^ k := by
      simpa [smul_eq_mul] using NormedSpace.expSeries_summable' (𝕂 := ℂ) (t : ℂ)
    have hsum2 : Summable fun k : ℕ => (k.factorial : ℂ)⁻¹ * (-(t : ℂ)) ^ k := by
      simpa [smul_eq_mul] using NormedSpace.expSeries_summable' (𝕂 := ℂ) (-(t : ℂ))
    have hs1 : Summable fun k : ℕ => ((k.factorial : ℂ)⁻¹ * (t : ℂ) ^ k) • Pplus :=
      hsum1.smul_const Pplus
    have hs2 : Summable fun k : ℕ => ((k.factorial : ℂ)⁻¹ * (-(t : ℂ)) ^ k) • Pminus :=
      hsum2.smul_const Pminus
    rw [hs1.tsum_add hs2, hsum1.tsum_smul_const Pplus, hsum2.tsum_smul_const Pminus]
    have he1 : (∑' k : ℕ, (k.factorial : ℂ)⁻¹ * (t : ℂ) ^ k) = Complex.exp (t : ℂ) := by
      rw [Complex.exp_eq_exp_ℂ, NormedSpace.exp_eq_tsum ℂ]; simp [smul_eq_mul]
    have he2 : (∑' k : ℕ, (k.factorial : ℂ)⁻¹ * (-(t : ℂ)) ^ k) = Complex.exp (-(t : ℂ)) := by
      rw [Complex.exp_eq_exp_ℂ, NormedSpace.exp_eq_tsum ℂ]; simp [smul_eq_mul]
    rw [he1, he2]
    ext v u
    simp only [Pplus, Pminus, Matrix.add_apply, Matrix.sub_apply, Matrix.smul_apply, smul_eq_mul,
      ← Complex.ofReal_exp, ← Complex.ofReal_neg, Complex.ofReal_cosh, Complex.ofReal_sinh,
      Complex.cosh, Complex.sinh]
    push_cast; ring
  rw [hM_eq, hexp_Xl (Γl * δτ)]
  funext v
  rw [tfiFieldOp_eq, Matrix.add_mulVec, Matrix.smul_mulVec, Matrix.smul_mulVec,
    Matrix.one_mulVec]
  simp only [Pi.add_apply, Pi.smul_apply, smul_eq_mul]
  congr 1
  congr 1
  unfold Matrix.mulVec dotProduct Xl
  rw [Finset.sum_eq_single (Function.update v l (flipBit (v l)))]
  · simp
  · intro u _ hu; simp [hu]
  · intro hmem; exact absurd (Finset.mem_univ _) hmem

/-- Exact matrix-exponential identity for the full transverse-field layer:
`exp((-δτ) • H_X) *ᵥ ψ = tfiFieldLayer Γ δτ ψ`. -/
lemma exp_tfiFieldHamiltonian_mulVec {n : ℕ} (Γ : Fin n → ℝ) (δτ : ℝ)
    (ψ : (Fin n → Fin 2) → ℂ) :
    NormedSpace.exp ((-δτ : ℂ) • tfiFieldHamiltonian Γ) *ᵥ ψ = tfiFieldLayer Γ δτ ψ := by
  have haux : ∀ (sites : List (Fin n)) (φ : (Fin n → Fin 2) → ℂ),
      NormedSpace.exp ((-δτ : ℂ) • (sites.map fun l => tfiSingleFieldMatrix l (Γ l)).sum) *ᵥ φ =
        sites.foldr (fun l acc => tfiFieldOp l (Γ l) δτ acc) φ := by
    intro sites
    induction sites with
    | nil =>
      intro φ
      simp [NormedSpace.exp_zero]
    | cons l rest ih =>
      intro φ
      simp only [List.map_cons, List.sum_cons, smul_add, List.foldr_cons]
      have hcomm_list : ∀ l' : List (Fin n),
          Commute (tfiSingleFieldMatrix l (Γ l))
            (l'.map fun j => tfiSingleFieldMatrix j (Γ j)).sum := by
        intro l'
        induction l' with
        | nil => simp [Commute, SemiconjBy]
        | cons j rest' ih' =>
          simp only [List.map_cons, List.sum_cons]
          exact (tfiSingleFieldMatrix_commute Γ l j).add_right ih'
      have hcomm : Commute ((-δτ : ℂ) • tfiSingleFieldMatrix l (Γ l))
          ((-δτ : ℂ) • (rest.map fun j => tfiSingleFieldMatrix j (Γ j)).sum) :=
        Commute.smul_left (Commute.smul_right (hcomm_list rest) _) _
      let _ : NormedAlgebra ℚ (Matrix (Fin n → Fin 2) (Fin n → Fin 2) ℂ) :=
        NormedAlgebra.restrictScalars ℚ ℂ _
      rw [NormedSpace.exp_add_of_commute hcomm, ← Matrix.mulVec_mulVec, ih φ,
        exp_tfiSingleFieldMatrix_mulVec]
  have hsum_eq : tfiFieldHamiltonian Γ =
      ((List.finRange n).map fun l => tfiSingleFieldMatrix l (Γ l)).sum := by
    unfold tfiFieldHamiltonian
    rw [← List.sum_toFinset _ (List.nodup_finRange n)]
    · refine Finset.sum_congr ?_ fun _ _ => rfl
      ext l; simp
  rw [hsum_eq]
  exact haux (List.finRange n) ψ

/-- **Second-order Strang operator-norm error for the TFI Hamiltonian** via
`QICLean.Analysis.Exponential.ProductFormula.norm_strang_sub_exp_le`:
for `τ ≥ 0` and `K ≥ 1`, letting `A = ![H_Z, H_X]`, the `K`-step Strang
propagator approximates `exp((-τ) • H_TFI)` at rate `O(τ³ / K²)`. -/
theorem tfi_strang_error_le {n : ℕ} (bonds : List (Fin n × Fin n × ℝ)) (Γ : Fin n → ℝ)
    {τ : ℝ} (hτ : 0 ≤ τ) {K : ℕ} (hK : 1 ≤ K) :
    let A : Fin 2 → Matrix (Fin n → Fin 2) (Fin n → Fin 2) ℂ :=
      ![tfiDiagHamiltonian bonds, tfiFieldHamiltonian Γ]
    let order : List (Fin 2) := [0, 1]
    let Htot := tfiHamiltonian bonds Γ
    let M : ℝ := Real.exp ((τ / K) * ProductFormula.normSum A order)
    ‖ProductFormula.strang A order ((-τ : ℝ) : ℂ) K -
        NormedSpace.exp ((-τ : ℂ) • Htot)‖ ≤
      M ^ (4 * K + 3) / (2 * (K : ℝ) ^ 2) * τ ^ 3 *
        ProductFormula.commSum A order * ProductFormula.normSum A order := by
  intro A order Htot M
  have hKpos : 0 < K := Nat.lt_of_lt_of_le Nat.zero_lt_one hK
  have hgen : ProductFormula.gen A order = Htot := by
    simp [ProductFormula.gen, order, A, Htot, tfiHamiltonian]
  have hz_norm : ‖((-τ : ℝ) : ℂ)‖ = τ := by
    rw [Complex.norm_real, Real.norm_eq_abs, abs_neg, abs_of_nonneg hτ]
  have hzdiv : ‖((-τ : ℝ) : ℂ) / (K : ℂ)‖ = τ / K := by
    rw [norm_div, hz_norm, Complex.norm_natCast]
  have hM : ProductFormula.ExpBound A order (((-τ : ℝ) : ℂ) / K) M := by
    have h1 := ProductFormula.expBound_exp_normSum A order (((-τ : ℝ) : ℂ) / K)
    simpa only [M, hzdiv] using h1
  have hM1 : 1 ≤ M := by
    dsimp [M]
    exact Real.one_le_exp (mul_nonneg (div_nonneg hτ (Nat.cast_nonneg K))
      (ProductFormula.normSum_nonneg A order))
  have hbound := ProductFormula.norm_strang_sub_exp_le A hKpos hM hM1
  rw [hgen, hz_norm] at hbound
  have hlen : 2 * order.length * K + 3 = 4 * K + 3 := by simp [order]
  rw [hlen] at hbound
  simpa using hbound

/-- The `K`-step Strang operator `ProductFormula.strang ![H_Z, H_X] [0, 1] (-τ) K`
acts on any wavefunction identically to `(tfiStrangStep bonds Γ (τ / K))^[K]`. -/
lemma tfi_strang_mulVec_eq {n : ℕ} (bonds : List (Fin n × Fin n × ℝ)) (Γ : Fin n → ℝ)
    (τ : ℝ) (K : ℕ) (ψ : (Fin n → Fin 2) → ℂ) :
    (ProductFormula.strang ![tfiDiagHamiltonian bonds, tfiFieldHamiltonian Γ] [0, 1]
        ((-τ : ℝ) : ℂ) K) *ᵥ ψ =
      (tfiStrangStep bonds Γ (τ / K))^[K] ψ := by
  let A : Fin 2 → Matrix (Fin n → Fin 2) (Fin n → Fin 2) ℂ :=
    ![tfiDiagHamiltonian bonds, tfiFieldHamiltonian Γ]
  have hstep : ∀ (δ : ℝ) (φ : (Fin n → Fin 2) → ℂ),
      ProductFormula.symmStep A [0, 1] ((-δ : ℝ) : ℂ) *ᵥ φ = tfiStrangStep bonds Γ δ φ := by
    intro δ φ
    unfold ProductFormula.symmStep ProductFormula.step tfiStrangStep
    simp only [List.reverse_cons, List.reverse_nil, List.nil_append, List.cons_append,
      List.map_cons, List.map_nil, List.prod_cons, List.prod_nil, mul_one, A,
      Matrix.cons_val_zero, Matrix.cons_val_one]
    have hhalf : ((-δ : ℝ) : ℂ) / 2 = ((-(δ / 2) : ℝ) : ℂ) := by push_cast; ring
    rw [hhalf]
    have hX2 : NormedSpace.exp (((-(δ / 2) : ℝ) : ℂ) • tfiFieldHamiltonian Γ) *
        NormedSpace.exp (((-(δ / 2) : ℝ) : ℂ) • tfiFieldHamiltonian Γ) =
        NormedSpace.exp ((-δ : ℂ) • tfiFieldHamiltonian Γ) := by
      let _ : NormedAlgebra ℚ (Matrix (Fin n → Fin 2) (Fin n → Fin 2) ℂ) :=
        NormedAlgebra.restrictScalars ℚ ℂ _
      rw [← NormedSpace.exp_add_of_commute (Commute.refl _), ← add_smul]
      congr 1
      exact congrArg (· • tfiFieldHamiltonian Γ) (by push_cast; ring)
    rw [mul_assoc (NormedSpace.exp (((-(δ / 2) : ℝ) : ℂ) • tfiDiagHamiltonian bonds)),
      ← mul_assoc (NormedSpace.exp (((-(δ / 2) : ℝ) : ℂ) • tfiFieldHamiltonian Γ)), hX2,
      ← Matrix.mulVec_mulVec, ← Matrix.mulVec_mulVec]
    have hneg : ((-(δ / 2) : ℝ) : ℂ) = -((δ / 2 : ℝ) : ℂ) := by push_cast; ring
    rw [hneg, exp_tfiDiagHamiltonian_mulVec, exp_tfiFieldHamiltonian_mulVec,
      exp_tfiDiagHamiltonian_mulVec]
  unfold ProductFormula.strang
  have hdiv : ((-τ : ℝ) : ℂ) / (K : ℂ) = ((-(τ / K) : ℝ) : ℂ) := by push_cast; ring
  rw [hdiv]
  have hpow_iter : ∀ (M : Matrix (Fin n → Fin 2) (Fin n → Fin 2) ℂ) (m : ℕ)
      (φ : (Fin n → Fin 2) → ℂ), (M ^ m) *ᵥ φ = (fun f => M *ᵥ f)^[m] φ := by
    intro M m
    induction m with
    | zero => intro φ; simp
    | succ m ihm =>
      intro φ
      rw [pow_succ', ← Matrix.mulVec_mulVec, ihm φ, Function.iterate_succ_apply']
  rw [hpow_iter]
  have hfun : (fun f => ProductFormula.symmStep A [0, 1] ((-(τ / K) : ℝ) : ℂ) *ᵥ f) =
      tfiStrangStep bonds Γ (τ / K) := funext fun f => hstep (τ / K) f
  rw [hfun]

/-- **End-to-end constructive TFI ground-state convergence**: for any finite
interaction graph `G`, couplings `V`, positive transverse fields `Γ > 0` whose
TFI Hamiltonian `H_TFI` has unique ground state `ψ₀ = hH.eigenvectorBasis i₀`
with spectral gap `Δ > 0`, and any initial `SpinDeepBM n M M'` whose
wavefunction `φ` has nonzero overlap `γ > 0` with `ψ₀`, for every `ε > 0` there
exist `τ > 0` and `K ≥ 1` such that the constructive `K`-step merged second-order
Strang DBM (`M + K(|E| + n) + |E|` hidden, `M' + Kn` deep units) approximates
`ψ₀` (up to global phase) within `ε` in `ℓ²` norm! -/
theorem tfi_groundState_constructive_dbm {n M M' : ℕ}
    (G : SimpleGraph (Fin n)) [DecidableRel G.Adj]
    (V : ManyBody.Edge G → ℝ) (Γ : Fin n → ℝ) (hΓ : ∀ l, 0 < Γ l)
    (dbm₀ : SpinDeepBM n M M') (i₀ : Fin n → Fin 2) {Δ ε : ℝ} (hΔ : 0 < Δ) (hε : 0 < ε)
    (hH : (tfiHamiltonian (tfiGraphBonds G V) Γ).IsHermitian :=
      tfiHamiltonian_isHermitian (tfiGraphBonds G V) Γ)
    (hgap : ∀ i, i ≠ i₀ → hH.eigenvalues i₀ + Δ ≤ hH.eigenvalues i)
    (hγ : 0 < ‖inner ℂ (hH.eigenvectorBasis i₀)
      ((EuclideanSpace.equiv _ ℂ).symm dbm₀.eval)‖) :
    ∃ (K : ℕ) (dbm' : SpinDeepBM n
        (M + K * (Fintype.card (ManyBody.Edge G) + n) + Fintype.card (ManyBody.Edge G))
        (M' + K * n)) (phase : ℂ),
      1 ≤ K ∧ ‖phase‖ = 1 ∧
      let ψ : EuclideanSpace ℂ (Fin n → Fin 2) := (EuclideanSpace.equiv _ ℂ).symm dbm'.eval
      0 < ‖ψ‖ ∧
      ‖((‖ψ‖⁻¹ : ℝ) : ℂ) • ψ - phase • hH.eigenvectorBasis i₀‖ < ε := by
  let bonds : List (Fin n × Fin n × ℝ) := tfiGraphBonds G V
  let b := hH.eigenvectorBasis
  let φ : EuclideanSpace ℂ (Fin n → Fin 2) := (EuclideanSpace.equiv _ ℂ).symm dbm₀.eval
  let γ : ℝ := ‖inner ℂ (b i₀) φ‖
  have hγ_pos : 0 < γ := hγ
  have hφ_pos : 0 < ‖φ‖ := by
    have hle : γ ≤ ‖b i₀‖ * ‖φ‖ := norm_inner_le_norm (b i₀) φ
    rw [b.orthonormal.1 i₀, one_mul] at hle
    exact lt_of_lt_of_le hγ_pos hle
  -- Choose `τ > 0` large enough that exact imaginary-time cooling error is `< ε / 2`.
  let τ : ℝ := max 1 ((1 / Δ) * Real.log (2 * (‖φ‖ / γ) / ε) + 1)
  have hτ_pos : 0 < τ := lt_of_lt_of_le zero_lt_one (le_max_left _ _)
  have hτ_nonneg : 0 ≤ τ := le_of_lt hτ_pos
  have hcool := imaginaryTime_groundState_approx hH i₀ hgap φ hγ_pos hτ_nonneg
  let ψExact : EuclideanSpace ℂ (Fin n → Fin 2) :=
    (EuclideanSpace.equiv _ ℂ).symm (NormedSpace.exp ((-τ : ℂ) • tfiHamiltonian bonds Γ) *ᵥ φ.ofLp)
  let phase : ℂ := inner ℂ (b i₀) φ / (γ : ℂ)
  have hphase_norm : ‖phase‖ = 1 := by
    dsimp [phase]
    rw [norm_div, Complex.norm_real, Real.norm_of_nonneg (le_of_lt hγ_pos)]
    exact div_self (ne_of_gt hγ_pos)
  have hψE_pos : 0 < ‖ψExact‖ :=
    lt_of_lt_of_le (mul_pos (Real.exp_pos _) hγ_pos) hcool.1
  have hcool_lt : ‖((‖ψExact‖⁻¹ : ℝ) : ℂ) • ψExact - phase • b i₀‖ < ε / 2 := by
    have hlog : Real.log (2 * (‖φ‖ / γ) / ε) < τ * Δ := by
      have h1 : (1 / Δ) * Real.log (2 * (‖φ‖ / γ) / ε) + 1 ≤ τ := le_max_right _ _
      have h2 := mul_le_mul_of_nonneg_right h1 (le_of_lt hΔ)
      have h3 : ((1 / Δ) * Real.log (2 * (‖φ‖ / γ) / ε) + 1) * Δ =
          Real.log (2 * (‖φ‖ / γ) / ε) + Δ := by field_simp [ne_of_gt hΔ]
      linarith
    have hexp : Real.exp (-τ * Δ) * (‖φ‖ / γ) < ε / 2 := by
      have hr : 0 < 2 * (‖φ‖ / γ) / ε := by positivity
      have hlt : Real.exp (Real.log (2 * (‖φ‖ / γ) / ε)) < Real.exp (τ * Δ) :=
        Real.exp_lt_exp.mpr hlog
      rw [Real.exp_log hr] at hlt
      have hmul : Real.exp (-τ * Δ) * (2 * (‖φ‖ / γ) / ε) < 1 := by
        have hposE : 0 < Real.exp (τ * Δ) := Real.exp_pos _
        have hinv : Real.exp (-τ * Δ) = (Real.exp (τ * Δ))⁻¹ := by
          rw [← Real.exp_neg]; congr 1; ring
        rw [hinv]
        exact (inv_mul_lt_one₀ hposE).mpr hlt
      have h2 : Real.exp (-τ * Δ) * (‖φ‖ / γ) * (2 / ε) < 1 := by
        linarith [show Real.exp (-τ * Δ) * (‖φ‖ / γ) * (2 / ε) =
          Real.exp (-τ * Δ) * (2 * (‖φ‖ / γ) / ε) by ring]
      have h3 := mul_lt_mul_of_pos_right h2 (div_pos hε zero_lt_two)
      have hl : Real.exp (-τ * Δ) * (‖φ‖ / γ) * (2 / ε) * (ε / 2) =
          Real.exp (-τ * Δ) * (‖φ‖ / γ) := by field_simp [ne_of_gt hε]
      linarith
    exact lt_of_le_of_lt hcool.2.2 hexp
  -- Choose `K ≥ 1` large enough that the Strang error satisfies `‖ψK - ψExact‖ < η`,
  -- where `η = min (‖ψExact‖ / 2) (ε * ‖ψExact‖ / 8)` guarantees `‖ψ̂K - ψ̂Exact‖ < ε / 2`.
  let A : Fin 2 → Matrix (Fin n → Fin 2) (Fin n → Fin 2) ℂ :=
    ![tfiDiagHamiltonian bonds, tfiFieldHamiltonian Γ]
  let order : List (Fin 2) := [0, 1]
  let S : ℝ := ProductFormula.normSum A order
  let Ccomm : ℝ := ProductFormula.commSum A order
  have hS_nonneg : 0 ≤ S := ProductFormula.normSum_nonneg A order
  have hC_nonneg : 0 ≤ Ccomm := ProductFormula.commSum_nonneg A order
  let η : ℝ := min (‖ψExact‖ / 2) (ε * ‖ψExact‖ / 8)
  have hη_pos : 0 < η := lt_min (by positivity) (by positivity)
  -- For `K ≥ 1`, `M^(4K + 3) = exp((4 + 3/K) τ S) ≤ exp(7 τ S)`.
  let Ctot : ℝ := Real.exp (7 * τ * S) / 2 * τ ^ 3 * Ccomm * S * ‖φ‖
  have hCtot_nonneg : 0 ≤ Ctot := by positivity
  let K : ℕ := max 1 (Nat.ceil (Real.sqrt (Ctot / η)) + 1)
  have hK1 : 1 ≤ K := le_max_left _ _
  have hK_pos : (0 : ℝ) < (K : ℝ) := Nat.cast_pos.mpr (Nat.lt_of_lt_of_le Nat.zero_lt_one hK1)
  have hδ_pos : 0 < τ / K := div_pos hτ_pos hK_pos
  rcases tfiStrangKSteps_dbm G V Γ hΓ hδ_pos dbm₀ hK1 with ⟨dbm', hdbm'⟩
  let ψK : EuclideanSpace ℂ (Fin n → Fin 2) := (EuclideanSpace.equiv _ ℂ).symm dbm'.eval
  have hψK_eq : ψK = (EuclideanSpace.equiv _ ℂ).symm
      (ProductFormula.strang A order ((-τ : ℝ) : ℂ) K *ᵥ φ.ofLp) := by
    ext v
    change dbm'.eval v = (ProductFormula.strang A order ((-τ : ℝ) : ℂ) K *ᵥ φ.ofLp) v
    rw [hdbm' v, tfi_strang_mulVec_eq]
    rfl
  have hdiff_lt : ‖ψK - ψExact‖ < η := by
    have hsub_eq : ψK - ψExact = (EuclideanSpace.equiv _ ℂ).symm
        ((ProductFormula.strang A order ((-τ : ℝ) : ℂ) K -
          NormedSpace.exp ((-τ : ℂ) • tfiHamiltonian bonds Γ)) *ᵥ φ.ofLp) := by
      rw [hψK_eq]
      ext v
      change (ProductFormula.strang A order ((-τ : ℝ) : ℂ) K *ᵥ φ.ofLp) v -
          (NormedSpace.exp ((-τ : ℂ) • tfiHamiltonian bonds Γ) *ᵥ φ.ofLp) v =
        ((ProductFormula.strang A order ((-τ : ℝ) : ℂ) K -
          NormedSpace.exp ((-τ : ℂ) • tfiHamiltonian bonds Γ)) *ᵥ φ.ofLp) v
      rw [Matrix.sub_mulVec, Pi.sub_apply]
    rw [hsub_eq]
    have hop := Matrix.l2_opNorm_mulVec
      (ProductFormula.strang A order ((-τ : ℝ) : ℂ) K -
        NormedSpace.exp ((-τ : ℂ) • tfiHamiltonian bonds Γ)) φ
    have hstr := tfi_strang_error_le bonds Γ hτ_nonneg hK1
    have hMpow_le : (Real.exp ((τ / K) * S)) ^ (4 * K + 3) ≤ Real.exp (7 * τ * S) := by
      rw [← Real.exp_nat_mul]
      refine Real.exp_le_exp.mpr ?_
      have hK_ge1 : (1 : ℝ) ≤ (K : ℝ) := by exact_mod_cast hK1
      have hdiv_le : (4 * (K : ℝ) + 3) / (K : ℝ) ≤ 7 := by
        rw [div_le_iff₀ hK_pos]; linarith
      have heq : ((4 * K + 3 : ℕ) : ℝ) * (τ / K * S) =
          ((4 * (K : ℝ) + 3) / (K : ℝ)) * (τ * S) := by push_cast; ring
      rw [heq]
      have hτS : 0 ≤ τ * S := mul_nonneg hτ_nonneg hS_nonneg
      calc
        ((4 * (K : ℝ) + 3) / (K : ℝ)) * (τ * S) ≤ 7 * (τ * S) :=
          mul_le_mul_of_nonneg_right hdiv_le hτS
        _ = 7 * τ * S := by ring
    have hle1 : ‖(EuclideanSpace.equiv _ ℂ).symm
        ((ProductFormula.strang A order ((-τ : ℝ) : ℂ) K -
          NormedSpace.exp ((-τ : ℂ) • tfiHamiltonian bonds Γ)) *ᵥ φ.ofLp)‖ ≤
        Ctot / (K : ℝ) ^ 2 := by
      calc
        _ ≤ ‖ProductFormula.strang A order ((-τ : ℝ) : ℂ) K -
              NormedSpace.exp ((-τ : ℂ) • tfiHamiltonian bonds Γ)‖ * ‖φ‖ := hop
        _ ≤ (Real.exp ((τ / K) * S) ^ (4 * K + 3) / (2 * (K : ℝ) ^ 2) *
              τ ^ 3 * Ccomm * S) * ‖φ‖ :=
              mul_le_mul_of_nonneg_right hstr (norm_nonneg φ)
        _ ≤ (Real.exp (7 * τ * S) / (2 * (K : ℝ) ^ 2) * τ ^ 3 * Ccomm * S) * ‖φ‖ := by
              gcongr
        _ = Ctot / (K : ℝ) ^ 2 := by dsimp [Ctot]; ring
    have hK_gt : Real.sqrt (Ctot / η) < (K : ℝ) := by
      have h1 : (Nat.ceil (Real.sqrt (Ctot / η)) + 1 : ℕ) ≤ K := le_max_right _ _
      have h2 : (Nat.ceil (Real.sqrt (Ctot / η)) : ℝ) + 1 ≤ (K : ℝ) := by exact_mod_cast h1
      linarith [Nat.le_ceil (Real.sqrt (Ctot / η))]
    have hKsq_gt : Ctot / η < (K : ℝ) ^ 2 := by
      have hsq : (Real.sqrt (Ctot / η)) ^ 2 < (K : ℝ) ^ 2 :=
        sq_lt_sq' (by linarith [Real.sqrt_nonneg (Ctot / η)]) hK_gt
      rwa [Real.sq_sqrt (div_nonneg hCtot_nonneg (le_of_lt hη_pos))] at hsq
    have hdiv_lt : Ctot / (K : ℝ) ^ 2 < η := by
      rw [div_lt_iff₀ (sq_pos_of_pos hK_pos)]
      have hmul := mul_lt_mul_of_pos_right hKsq_gt hη_pos
      rw [div_mul_cancel₀ _ (ne_of_gt hη_pos)] at hmul
      linarith
    exact lt_of_le_of_lt hle1 hdiv_lt
  have hη_le1 : η ≤ ‖ψExact‖ / 2 := min_le_left _ _
  have hη_le2 : η ≤ ε * ‖ψExact‖ / 8 := min_le_right _ _
  have hψK_ge : ‖ψExact‖ / 2 < ‖ψK‖ := by
    have htri : ‖ψExact‖ - ‖ψK‖ ≤ ‖ψK - ψExact‖ := by
      have := norm_sub_norm_le ψExact ψK
      rwa [norm_sub_rev] at this
    linarith
  have hψK_pos : 0 < ‖ψK‖ := lt_trans (by positivity) hψK_ge
  -- Standard normalization perturbation: `‖u/‖u‖ - v/‖v‖‖ ≤ 2 ‖u - v‖ / ‖v‖`.
  have hnorm_pert :
      ‖((‖ψK‖⁻¹ : ℝ) : ℂ) • ψK - ((‖ψExact‖⁻¹ : ℝ) : ℂ) • ψExact‖ < ε / 2 := by
    have hsplit : ((‖ψK‖⁻¹ : ℝ) : ℂ) • ψK - ((‖ψExact‖⁻¹ : ℝ) : ℂ) • ψExact =
        ((‖ψExact‖⁻¹ : ℝ) : ℂ) • (ψK - ψExact) +
        (((‖ψK‖⁻¹ - ‖ψExact‖⁻¹ : ℝ) : ℂ)) • ψK := by
      rw [smul_sub, Complex.ofReal_sub, sub_smul]
      abel
    rw [hsplit]
    have h1 : ‖((‖ψExact‖⁻¹ : ℝ) : ℂ) • (ψK - ψExact)‖ = ‖ψK - ψExact‖ / ‖ψExact‖ := by
      rw [norm_smul, Complex.norm_real, Real.norm_eq_abs, abs_inv, abs_of_pos hψE_pos,
        inv_mul_eq_div]
    have h2 : ‖(((‖ψK‖⁻¹ - ‖ψExact‖⁻¹ : ℝ) : ℂ)) • ψK‖ = |‖ψExact‖ - ‖ψK‖| / ‖ψExact‖ := by
      rw [norm_smul, Complex.norm_real, Real.norm_eq_abs]
      have hd : ‖ψK‖⁻¹ - ‖ψExact‖⁻¹ = (‖ψExact‖ - ‖ψK‖) / (‖ψK‖ * ‖ψExact‖) := by
        field_simp [ne_of_gt hψK_pos, ne_of_gt hψE_pos]
      rw [hd, abs_div, abs_of_pos (mul_pos hψK_pos hψE_pos)]
      field_simp [ne_of_gt hψK_pos, ne_of_gt hψE_pos]
    have h3 : |‖ψExact‖ - ‖ψK‖| ≤ ‖ψK - ψExact‖ := by
      rw [abs_sub_comm]
      exact abs_norm_sub_norm_le ψK ψExact
    have hle : ‖((‖ψExact‖⁻¹ : ℝ) : ℂ) • (ψK - ψExact) +
        (((‖ψK‖⁻¹ - ‖ψExact‖⁻¹ : ℝ) : ℂ)) • ψK‖ ≤ 2 * ‖ψK - ψExact‖ / ‖ψExact‖ := by
      calc
        _ ≤ ‖((‖ψExact‖⁻¹ : ℝ) : ℂ) • (ψK - ψExact)‖ +
            ‖(((‖ψK‖⁻¹ - ‖ψExact‖⁻¹ : ℝ) : ℂ)) • ψK‖ := norm_add_le _ _
        _ = ‖ψK - ψExact‖ / ‖ψExact‖ + |‖ψExact‖ - ‖ψK‖| / ‖ψExact‖ := by rw [h1, h2]
        _ ≤ ‖ψK - ψExact‖ / ‖ψExact‖ + ‖ψK - ψExact‖ / ‖ψExact‖ := by
              gcongr
        _ = 2 * ‖ψK - ψExact‖ / ‖ψExact‖ := by ring
    have hlt2 : 2 * ‖ψK - ψExact‖ / ‖ψExact‖ < ε / 2 := by
      have hnum : 2 * ‖ψK - ψExact‖ < 2 * η := by linarith
      have hle_num : 2 * η ≤ ε * ‖ψExact‖ / 4 := by linarith
      rw [div_lt_iff₀ hψE_pos]
      linarith
    exact lt_of_le_of_lt hle hlt2
  refine ⟨K, dbm', phase, hK1, hphase_norm, hψK_pos, ?_⟩
  have htri : ((‖ψK‖⁻¹ : ℝ) : ℂ) • ψK - phase • b i₀ =
      (((‖ψK‖⁻¹ : ℝ) : ℂ) • ψK - ((‖ψExact‖⁻¹ : ℝ) : ℂ) • ψExact) +
      (((‖ψExact‖⁻¹ : ℝ) : ℂ) • ψExact - phase • b i₀) := by abel
  calc
    ‖((‖ψK‖⁻¹ : ℝ) : ℂ) • ψK - phase • b i₀‖
        ≤ ‖((‖ψK‖⁻¹ : ℝ) : ℂ) • ψK - ((‖ψExact‖⁻¹ : ℝ) : ℂ) • ψExact‖ +
          ‖((‖ψExact‖⁻¹ : ℝ) : ℂ) • ψExact - phase • b i₀‖ := by
            rw [htri]; exact norm_add_le _ _
    _ < ε / 2 + ε / 2 := add_lt_add hnorm_pert hcool_lt
    _ = ε := by ring

end ConstructiveDBM
end RigorousNN
