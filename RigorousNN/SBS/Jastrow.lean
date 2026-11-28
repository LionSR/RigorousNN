/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
import Mathlib.Data.Nat.Choose.Sum
import RigorousNN.Basic
import RigorousNN.RBM.Defs
import RigorousNN.Stabilizer.Hypergraph

/-!
# Exact RBM representations of Jastrow wavefunctions and the Majumdar--Ghosh state

Following Glasser, Pancotti, August, Rodríguez, and Cirac (PRX 2018,
`arXiv:1710.04045`, Appendix A and Section V) with the corrected quadratic
equations recorded in `docs/paper-gaps/gparc18_jastrow_quadratic_equation.tex`,
this file proves:

* `twoSpin_nonvanishing_rbm` — every nonvanishing two-spin factor
  `F : Fin 2 → Fin 2 → ℂ` is realized exactly by a `SpinRBM 2 1` (1 hidden unit).
* `jastrow_nonvanishing_rbm` — every nonvanishing Jastrow wavefunction
  `Ψ(v) = ∏_{i < j} F_{ij}(v_i, v_j)` on `n` spins is realized exactly by a
  `SpinRBM n (n.choose 2)`.
* `majumdarGhosh_rbm` — the Majumdar--Ghosh dimer singlet state on `2 * k` spins
  is realized exactly by a `SpinRBM (2 * k) k` (`1` hidden unit per singlet dimer).
-/

open scoped BigOperators

namespace RigorousNN
namespace SBS

open RigorousNN.RBM

/-- Every nonvanishing two-spin factor `F : Fin 2 → Fin 2 → ℂ` is realized
exactly by a spin RBM with `1` hidden unit (Glasser et al. 2018, Appendix A,
with corrected quadratic equations from `gparc18_jastrow_quadratic_equation`). -/
theorem twoSpin_nonvanishing_rbm (F : Fin 2 → Fin 2 → ℂ)
    (hF : ∀ a b : Fin 2, F a b ≠ 0) :
    ∃ rbm : SpinRBM 2 1, ∀ v : Fin 2 → Fin 2, rbm.eval v = F (v 0) (v 1) := by
  have h11 : F 1 1 ≠ 0 := hF 1 1
  have h00 : F 0 0 ≠ 0 := hF 0 0
  have h10 : F 1 0 ≠ 0 := hF 1 0
  have h01 : F 0 1 ≠ 0 := hF 0 1
  rcases exists_sq_eq_of_ne_zero (div_ne_zero h11 h00) with ⟨A, hA, hAsq⟩
  rcases exists_sq_eq_of_ne_zero (div_ne_zero h10 h01) with ⟨B, hB, hBsq⟩
  rcases exists_add_inv_eq (F 1 1 / A) with ⟨X, hX, hXsum⟩
  rcases exists_add_inv_eq (F 1 0 / B) with ⟨Y, hY, hYsum⟩
  rcases exists_sq_eq_of_ne_zero (mul_ne_zero hA hB) with ⟨A₁, hA₁, hA₁sq⟩
  rcases exists_sq_eq_of_ne_zero (mul_ne_zero hX hY) with ⟨W₁, hW₁, hW₁sq⟩
  let A₂ : ℂ := A / A₁
  let W₂ : ℂ := X / W₁
  have hA₂ : A₂ ≠ 0 := div_ne_zero hA hA₁
  have hW₂ : W₂ ≠ 0 := div_ne_zero hX hW₁
  have hA_mul : A₁ * A₂ = A := mul_div_cancel₀ A hA₁
  have hA_div : A₁ / A₂ = B := by
    dsimp [A₂]
    rw [div_div_eq_mul_div, ← sq, hA₁sq, mul_div_cancel_left₀ B hA]
  have hW_mul : W₁ * W₂ = X := mul_div_cancel₀ X hW₁
  have hW_div : W₁ / W₂ = Y := by
    dsimp [W₂]
    rw [div_div_eq_mul_div, ← sq, hW₁sq, mul_div_cancel_left₀ Y hX]
  let rbm : SpinRBM 2 1 :=
    { scale := 0
      visBias := ![Complex.log A₁, Complex.log A₂]
      hidBias := fun _ => 0
      weights := fun _ => ![Complex.log W₁, Complex.log W₂] }
  refine ⟨rbm, fun v => ?_⟩
  rw [SpinRBM.eval_eq_prod]
  simp only [rbm, zero_add, Fin.prod_univ_one, SpinRBM.theta, Fin.sum_univ_two,
    Matrix.cons_val_zero, Matrix.cons_val_one]
  have h2cosh : ∀ z : ℂ, 2 * Complex.cosh z = Complex.exp z + Complex.exp (-z) := fun z => by
    rw [Complex.cosh]; ring
  rw [h2cosh]
  have hexp_pos : ∀ z : ℂ, z ≠ 0 → Complex.exp (Complex.log z) = z := fun _ hz =>
    Complex.exp_log hz
  have hexp_neg : ∀ z : ℂ, z ≠ 0 → Complex.exp (-Complex.log z) = z⁻¹ := fun _ hz => by
    rw [Complex.exp_neg, Complex.exp_log hz]
  generalize hv0 : v 0 = v0; generalize hv1 : v 1 = v1
  fin_cases v0 <;> fin_cases v1
  · -- (0, 0) ↔ spins (-1, -1)
    simp only [Fin.mk_zero, spinVal_zero, mul_neg_one, Complex.exp_add, neg_add, neg_neg,
      hexp_pos _ hW₁, hexp_pos _ hW₂, hexp_neg _ hA₁, hexp_neg _ hA₂,
      hexp_neg _ hW₁, hexp_neg _ hW₂]
    have hmulA : A₁⁻¹ * A₂⁻¹ = A⁻¹ := by rw [← mul_inv, hA_mul]
    have hmulW : W₁⁻¹ * W₂⁻¹ = X⁻¹ := by rw [← mul_inv, hW_mul]
    rw [hmulA, hmulW, hW_mul, add_comm X⁻¹ X, hXsum]
    have hdiv : A⁻¹ * (F 1 1 / A) = F 1 1 / A ^ 2 := by field_simp [hA]
    rw [hdiv, hAsq, div_div_eq_mul_div, mul_div_cancel_left₀ _ h11]
  · -- (0, 1) ↔ spins (-1, +1)
    simp only [Fin.mk_zero, Fin.mk_one, spinVal_zero, spinVal_one, mul_neg_one, mul_one,
      Complex.exp_add, neg_add, neg_neg,
      hexp_pos _ hA₂, hexp_neg _ hA₁, hexp_pos _ hW₁, hexp_pos _ hW₂,
      hexp_neg _ hW₁, hexp_neg _ hW₂]
    have hdivA : A₁⁻¹ * A₂ = B⁻¹ := by
      rw [← hA_div, div_eq_mul_inv, mul_inv, inv_inv, mul_comm]
    have hdivW1 : W₁⁻¹ * W₂ = Y⁻¹ := by
      rw [← hW_div, div_eq_mul_inv, mul_inv, inv_inv, mul_comm]
    have hdivW2 : W₁ * W₂⁻¹ = Y := by rw [← hW_div, div_eq_mul_inv]
    rw [hdivA, hdivW1, hdivW2, add_comm Y⁻¹ Y, hYsum]
    have hdiv : B⁻¹ * (F 1 0 / B) = F 1 0 / B ^ 2 := by field_simp [hB]
    rw [hdiv, hBsq, div_div_eq_mul_div, mul_div_cancel_left₀ _ h10]
  · -- (1, 0) ↔ spins (+1, -1)
    simp only [Fin.mk_zero, Fin.mk_one, spinVal_zero, spinVal_one, mul_neg_one, mul_one,
      Complex.exp_add, neg_add, neg_neg,
      hexp_pos _ hA₁, hexp_neg _ hA₂, hexp_pos _ hW₁, hexp_pos _ hW₂,
      hexp_neg _ hW₁, hexp_neg _ hW₂]
    have hdivA : A₁ * A₂⁻¹ = B := by rw [← hA_div, div_eq_mul_inv]
    have hdivW1 : W₁ * W₂⁻¹ = Y := by rw [← hW_div, div_eq_mul_inv]
    have hdivW2 : W₁⁻¹ * W₂ = Y⁻¹ := by
      rw [← hW_div, div_eq_mul_inv, mul_inv, inv_inv, mul_comm]
    rw [hdivA, hdivW1, hdivW2, hYsum, mul_div_cancel₀ _ hB]
  · -- (1, 1) ↔ spins (+1, +1)
    simp only [Fin.mk_one, spinVal_one, mul_one, Complex.exp_add, neg_add,
      hexp_pos _ hA₁, hexp_pos _ hA₂, hexp_neg _ hW₁, hexp_neg _ hW₂,
      hexp_pos _ hW₁, hexp_pos _ hW₂]
    have hmulW : W₁⁻¹ * W₂⁻¹ = X⁻¹ := by rw [← mul_inv, hW_mul]
    rw [hA_mul, hW_mul, hmulW, hXsum, mul_div_cancel₀ _ hA]

/-- Embed a `SpinRBM 2 m` onto two distinct sites `a ≠ b` of an `n`-qubit system. -/
def embedTwoSiteSpinRBM {n m : ℕ} (a b : Fin n) (rbm : SpinRBM 2 m) : SpinRBM n m where
  scale := rbm.scale
  visBias := fun i => if i = a then rbm.visBias 0 else if i = b then rbm.visBias 1 else 0
  hidBias := rbm.hidBias
  weights := fun j i => if i = a then rbm.weights j 0 else if i = b then rbm.weights j 1 else 0

lemma embedTwoSiteSpinRBM_eval {n m : ℕ} {a b : Fin n} (hab : a ≠ b)
    (rbm : SpinRBM 2 m) (v : Fin n → Fin 2) :
    (embedTwoSiteSpinRBM a b rbm).eval v = rbm.eval ![v a, v b] := by
  rw [SpinRBM.eval_eq_prod, SpinRBM.eval_eq_prod]
  have hsum : ∀ (c₀ c₁ : ℂ),
      (∑ i : Fin n, (if i = a then c₀ else if i = b then c₁ else 0) * spinVal (v i)) =
        c₀ * spinVal (v a) + c₁ * spinVal (v b) := by
    intro c₀ c₁
    have hsplit : ∀ i : Fin n,
        (if i = a then c₀ else if i = b then c₁ else 0) * spinVal (v i) =
          (if i = a then c₀ * spinVal (v i) else 0) +
          (if i = b then c₁ * spinVal (v i) else 0) := by
      intro i
      by_cases hia : i = a
      · subst hia; simp [hab]
      · by_cases hib : i = b
        · subst hib; simp [hia]
        · simp [hia, hib]
    simp_rw [hsplit, Finset.sum_add_distrib]
    simp
  have hvis : (embedTwoSiteSpinRBM a b rbm).scale +
        ∑ i : Fin n, (embedTwoSiteSpinRBM a b rbm).visBias i * spinVal (v i) =
      rbm.scale + ∑ k : Fin 2, rbm.visBias k * spinVal (![v a, v b] k) := by
    simp only [embedTwoSiteSpinRBM, Fin.sum_univ_two, Matrix.cons_val_zero, Matrix.cons_val_one]
    rw [hsum]
  rw [hvis]
  congr 1
  refine Finset.prod_congr rfl fun j _ => ?_
  congr 2
  simp only [SpinRBM.theta, embedTwoSiteSpinRBM, Fin.sum_univ_two,
    Matrix.cons_val_zero, Matrix.cons_val_one]
  rw [hsum]

/-- Two-site nonvanishing Jastrow factor on distinct qubits `a ≠ b`, realized by `1` hidden unit. -/
theorem twoSpinSite_nonvanishing_rbm {n : ℕ} (a b : Fin n) (hab : a ≠ b)
    (F : Fin 2 → Fin 2 → ℂ) (hF : ∀ x y : Fin 2, F x y ≠ 0) :
    ∃ rbm : SpinRBM n 1, ∀ v : Fin n → Fin 2, rbm.eval v = F (v a) (v b) := by
  rcases twoSpin_nonvanishing_rbm F hF with ⟨rbm2, hrbm2⟩
  refine ⟨embedTwoSiteSpinRBM a b rbm2, fun v => ?_⟩
  rw [embedTwoSiteSpinRBM_eval hab, hrbm2]
  rfl

/-- General Jastrow wavefunction `Ψ(v) = ∏_{i < j} F_{ij}(v_i, v_j)` on `n` qubits. -/
def jastrowWavefunction {n : ℕ} (F : Fin n → Fin n → Fin 2 → Fin 2 → ℂ)
    (v : Fin n → Fin 2) : ℂ :=
  ∏ i : Fin n, ∏ j : Fin n with i < j, F i j (v i) (v j)

private lemma list_jastrow_rbm {n : ℕ} (F : Fin n → Fin n → Fin 2 → Fin 2 → ℂ) :
    ∀ (pairs : List (Fin n × Fin n)),
      (∀ p ∈ pairs, p.1 < p.2) →
      (∀ p ∈ pairs, ∀ x y : Fin 2, F p.1 p.2 x y ≠ 0) →
      ∃ rbm : SpinRBM n pairs.length,
        ∀ v : Fin n → Fin 2,
          rbm.eval v = (pairs.map fun p => F p.1 p.2 (v p.1) (v p.2)).prod
  | [], _, _ => ⟨SpinRBM.one n, fun v => by simp⟩
  | p :: rest, hlt, hnz => by
    have hrest := list_jastrow_rbm F rest
      (fun q hq => hlt q (List.mem_cons_of_mem p hq))
      (fun q hq => hnz q (List.mem_cons_of_mem p hq))
    rcases hrest with ⟨rbmRest, hRest⟩
    have hp_ne : p.1 ≠ p.2 := ne_of_lt (hlt p (List.mem_cons_self ..))
    rcases twoSpinSite_nonvanishing_rbm p.1 p.2 hp_ne (F p.1 p.2)
        (hnz p (List.mem_cons_self ..)) with ⟨rbmP, hP⟩
    refine ⟨rbmRest.mul rbmP, fun v => ?_⟩
    rw [SpinRBM.eval_mul, hRest v, hP v, List.map_cons, List.prod_cons, mul_comm]

/-- **Exact RBM representation of nonvanishing Jastrow wavefunctions**
(Glasser et al. 2018, Appendix A): every nonvanishing Jastrow wavefunction on
`n` qubits is realized identically by a spin RBM with `n.choose 2` hidden units. -/
theorem jastrow_nonvanishing_rbm {n : ℕ} (F : Fin n → Fin n → Fin 2 → Fin 2 → ℂ)
    (hF : ∀ i j : Fin n, i < j → ∀ a b : Fin 2, F i j a b ≠ 0) :
    ∃ rbm : SpinRBM n (n.choose 2),
      ∀ v : Fin n → Fin 2, rbm.eval v = jastrowWavefunction F v := by
  classical
  let allPairs : Finset (Fin n × Fin n) :=
    (Finset.univ ×ˢ Finset.univ).filter fun p : Fin n × Fin n => p.1 < p.2
  have hcard : allPairs.card = n.choose 2 := orderedPairs_card n
  let pairs := allPairs.toList
  have hlen : pairs.length = n.choose 2 := by
    rw [Finset.length_toList, hcard]
  have hlt : ∀ p ∈ pairs, p.1 < p.2 := fun p hp =>
    (Finset.mem_filter.mp (Finset.mem_toList.mp hp)).2
  rcases list_jastrow_rbm F pairs hlt (fun p hp => hF p.1 p.2 (hlt p hp)) with ⟨rbm, hrbm⟩
  have hlist : ∀ v : Fin n → Fin 2,
      (pairs.map fun p => F p.1 p.2 (v p.1) (v p.2)).prod = jastrowWavefunction F v := by
    intro v
    have h1 : (pairs.map fun p => F p.1 p.2 (v p.1) (v p.2)).prod =
        ∏ p ∈ allPairs, F p.1 p.2 (v p.1) (v p.2) := by
      rw [Finset.prod_eq_multiset_prod, ← Finset.coe_toList allPairs, Multiset.map_coe,
        Multiset.prod_coe]
    rw [h1]
    unfold jastrowWavefunction allPairs
    rw [Finset.prod_filter, Finset.prod_product]
    refine Finset.prod_congr rfl fun i _ => ?_
    rw [Finset.prod_filter]
  have hrbm' : ∀ v : Fin n → Fin 2, rbm.eval v = jastrowWavefunction F v := fun v =>
    (hrbm v).trans (hlist v)
  generalize hk : pairs.length = k at rbm hrbm' hlen
  subst hlen
  exact ⟨rbm, hrbm'⟩

/-- Single two-qubit spin singlet `|01⟩ - |10⟩` (antisymmetric dimer wavefunction). -/
def singletWavefunction (v : Fin 2 → Fin 2) : ℂ :=
  if v 0 = v 1 then 0 else if v 0 = 0 then 1 else -1

/-- Exact `1`-hidden-unit spin RBM realizing the two-qubit singlet `|01⟩ - |10⟩`. -/
noncomputable def singletSpinRBM : SpinRBM 2 1 where
  scale := Complex.log (Complex.I / 2)
  visBias := ![Real.pi * Complex.I / 2, 0]
  hidBias := fun _ => 0
  weights := fun _ => ![Real.pi * Complex.I / 4, Real.pi * Complex.I / 4]

lemma singletSpinRBM_eval (v : Fin 2 → Fin 2) :
    singletSpinRBM.eval v = singletWavefunction v := by
  rw [SpinRBM.eval_eq_prod]
  simp only [singletSpinRBM, SpinRBM.theta, Fin.prod_univ_one, Fin.sum_univ_two,
    Matrix.cons_val_zero, Matrix.cons_val_one, zero_mul, add_zero, zero_add]
  have hI2 : (Complex.I / 2 : ℂ) ≠ 0 := div_ne_zero Complex.I_ne_zero (by norm_num)
  have hexp_pos : Complex.exp (Real.pi * Complex.I / 2) = Complex.I := by
    rw [show Real.pi * Complex.I / 2 = (Real.pi / 2 : ℂ) * Complex.I by ring,
      Complex.exp_mul_I]
    simp [Complex.cos_pi_div_two, Complex.sin_pi_div_two]
  have hexp_neg : Complex.exp (-(Real.pi * Complex.I / 2)) = -Complex.I := by
    rw [Complex.exp_neg, hexp_pos, Complex.inv_I]
  have hcosh_pi2 : Complex.cosh (Real.pi * Complex.I / 2) = 0 := by
    rw [Complex.cosh, hexp_pos, hexp_neg]; ring
  rw [Complex.exp_add, Complex.exp_log hI2]
  unfold singletWavefunction
  generalize hv0 : v 0 = v0; generalize hv1 : v 1 = v1
  fin_cases v0 <;> fin_cases v1
  · -- (0, 0): cosh(-iπ/2) = 0
    simp only [Fin.mk_zero, spinVal_zero, mul_neg_one, ↓reduceIte]
    have harg : -(Real.pi * Complex.I / 4) + -(Real.pi * Complex.I / 4) =
        -(Real.pi * Complex.I / 2) := by ring
    rw [harg, Complex.cosh_neg, hcosh_pi2]; ring
  · -- (0, 1): (I/2) * (-I) * 2 = 1
    simp only [Fin.mk_zero, Fin.mk_one, spinVal_zero, spinVal_one, mul_neg_one, mul_one,
      Fin.reduceEq, ↓reduceIte]
    have harg : -(Real.pi * Complex.I / 4) + Real.pi * Complex.I / 4 = 0 := by ring
    rw [harg, Complex.cosh_zero, hexp_neg]
    calc
      Complex.I / 2 * -Complex.I * (2 * 1) = -(Complex.I ^ 2) := by ring
      _ = 1 := by rw [Complex.I_sq]; ring
  · -- (1, 0): (I/2) * I * 2 = -1
    simp only [Fin.mk_zero, Fin.mk_one, spinVal_zero, spinVal_one, mul_neg_one, mul_one,
      Fin.reduceEq, ↓reduceIte]
    have harg : Real.pi * Complex.I / 4 + -(Real.pi * Complex.I / 4) = 0 := by ring
    rw [harg, Complex.cosh_zero, hexp_pos]
    calc
      Complex.I / 2 * Complex.I * (2 * 1) = Complex.I ^ 2 := by ring
      _ = -1 := Complex.I_sq
  · -- (1, 1): cosh(iπ/2) = 0
    simp only [Fin.mk_one, spinVal_one, mul_one, ↓reduceIte]
    have harg : Real.pi * Complex.I / 4 + Real.pi * Complex.I / 4 =
        Real.pi * Complex.I / 2 := by ring
    rw [harg, hcosh_pi2]; ring

/-- The Majumdar--Ghosh valence-bond dimer state on `2 * k` spins: product of
`k` nearest-neighbor spin singlets on disjoint pairs `(2r, 2r + 1)`. -/
def majumdarGhoshWavefunction {k : ℕ} (v : Fin (2 * k) → Fin 2) : ℂ :=
  ∏ r : Fin k, singletWavefunction ![v ⟨2 * r.val, by omega⟩, v ⟨2 * r.val + 1, by omega⟩]

/-- **Exact RBM representation of the Majumdar--Ghosh dimer state**
(Glasser et al. 2018, Section V): the dimer ground state on `2 * k` spins is
realized identically by a spin RBM with `k` hidden units (`1` per singlet dimer). -/
theorem majumdarGhosh_rbm (k : ℕ) :
    ∃ rbm : SpinRBM (2 * k) k,
      ∀ v : Fin (2 * k) → Fin 2, rbm.eval v = majumdarGhoshWavefunction v := by
  have haux : ∀ m : ℕ, (hm : m ≤ k) →
      ∃ rbm : SpinRBM (2 * k) m,
        ∀ v : Fin (2 * k) → Fin 2,
          rbm.eval v =
            ∏ r : Fin m,
              singletWavefunction ![v ⟨2 * r.val, by omega⟩, v ⟨2 * r.val + 1, by omega⟩] := by
    intro m
    induction m with
    | zero =>
      intro _
      exact ⟨SpinRBM.one (2 * k), fun v => by simp⟩
    | succ m ih =>
      intro hm
      rcases ih (Nat.le_of_succ_le hm) with ⟨rbmRest, hRest⟩
      let a : Fin (2 * k) := ⟨2 * m, by omega⟩
      let b : Fin (2 * k) := ⟨2 * m + 1, by omega⟩
      have hab : a ≠ b := by
        intro h; have := congrArg Fin.val h; dsimp [a, b] at this; omega
      refine ⟨rbmRest.mul (embedTwoSiteSpinRBM a b singletSpinRBM), fun v => ?_⟩
      rw [SpinRBM.eval_mul, hRest v, embedTwoSiteSpinRBM_eval hab, singletSpinRBM_eval,
        Fin.prod_univ_castSucc]
      rfl
  exact haux k le_rfl

/-! ### Exact RBM representation of the lattice Laughlin chiral state (Glasser et al. Sec. IV.A) -/

/-- The lattice Kalmeyer--Laughlin chiral topological wavefunction at filling
factor `1/2` on `2 * k` spins with distinct complex lattice coordinates `z`
(Glasser et al. PRX 2018, Eq. (17)):
`ψ_Laughlin(s) = δ_{∑ s_i = 0} (∏_i exp(iπ i (s_i + 1)/2)) ∏_{i<j} (z_i - z_j)^{s_i s_j / 2}`. -/
noncomputable def laughlinWavefunction {k : ℕ} (z : Fin (2 * k) → ℂ)
    (v : Fin (2 * k) → Fin 2) : ℂ :=
  (if (∑ i : Fin (2 * k), spinVal (v i)) = 0 then (1 : ℂ) else 0) *
  (∏ i : Fin (2 * k), Complex.exp ((Real.pi * Complex.I * (i.val : ℂ) / 2) * (spinVal (v i) + 1))) *
  (∏ i : Fin (2 * k), ∏ j : Fin (2 * k) with i < j,
    Complex.exp ((1 / 2 : ℂ) * spinVal (v i) * spinVal (v j) * Complex.log (z i - z j)))

private lemma sum_spinVal_eq_zero_iff {k : ℕ} (v : Fin (2 * k) → Fin 2) :
    (∑ i : Fin (2 * k), spinVal (v i)) = 0 ↔ (∑ i : Fin (2 * k), (v i).val) = k := by
  have hspin : ∀ i : Fin (2 * k), spinVal (v i) = 2 * ((v i).val : ℂ) - 1 := by
    intro i; generalize h : v i = x; fin_cases x <;> simp [spinVal]
  simp_rw [hspin, Finset.sum_sub_distrib, ← Finset.mul_sum, Finset.sum_const,
    Finset.card_univ, Fintype.card_fin, nsmul_eq_mul, mul_one]
  rw [sub_eq_zero, ← Nat.cast_sum]
  constructor
  · intro h
    have hnat : ((2 * ∑ i : Fin (2 * k), (v i).val : ℕ) : ℂ) = ((2 * k : ℕ) : ℂ) := by
      simpa [Nat.cast_mul] using h
    have := Nat.cast_injective hnat
    omega
  · intro h
    rw [h]
    push_cast
    ring

/-- **Exact RBM representation of the lattice Kalmeyer--Laughlin chiral state**
(Glasser et al. PRX 2018, Section IV.A): for any `2 * k` distinct complex
lattice coordinates `z`, the half-filled chiral Laughlin wavefunction is
realized identically by a spin RBM with at most `(2 * k).choose 2 + 4 * k`
hidden units (`(2 * k).choose 2` Jastrow units plus at most `4 * k` units for
the exact `S^z = 0` total-spin conservation projector). -/
theorem laughlin_rbm {k : ℕ} (z : Fin (2 * k) → ℂ) :
    ∃ (m : ℕ) (rbm : SpinRBM (2 * k) m),
      m ≤ (2 * k).choose 2 + 4 * k ∧
        ∀ v : Fin (2 * k) → Fin 2, rbm.eval v = laughlinWavefunction z v := by
  -- 1. Jastrow factor `∏_{i < j} exp((1/2) s_i s_j log(z_i - z_j))` (always nonvanishing).
  let F : Fin (2 * k) → Fin (2 * k) → Fin 2 → Fin 2 → ℂ := fun i j a b =>
    Complex.exp ((1 / 2 : ℂ) * spinVal a * spinVal b * Complex.log (z i - z j))
  have hF : ∀ i j : Fin (2 * k), i < j → ∀ a b : Fin 2, F i j a b ≠ 0 :=
    fun _ _ _ _ _ => Complex.exp_ne_zero _
  rcases jastrow_nonvanishing_rbm F hF with ⟨rbmJ, hJ⟩
  -- 2. Single-site chiral gauge phase `∏_i exp(i π i (s_i + 1) / 2)` (`0` hidden units).
  let rbmPhase : SpinRBM (2 * k) 0 :=
    { scale := ∑ i : Fin (2 * k), Real.pi * Complex.I * (i.val : ℂ) / 2
      visBias := fun i => Real.pi * Complex.I * (i.val : ℂ) / 2
      hidBias := Fin.elim0
      weights := Fin.elim0 }
  have hPhase : ∀ v : Fin (2 * k) → Fin 2,
      rbmPhase.eval v = ∏ i : Fin (2 * k),
        Complex.exp ((Real.pi * Complex.I * (i.val : ℂ) / 2) * (spinVal (v i) + 1)) := by
    intro v
    rw [SpinRBM.eval_eq_prod]
    simp only [rbmPhase, Finset.univ_eq_empty, Finset.prod_empty, mul_one,
      ← Complex.exp_sum, ← Finset.sum_add_distrib]
    congr 1
    refine Finset.sum_congr rfl fun i _ => by ring
  -- 3. Exact `S^z = 0` total-spin projector (`≤ 4 * k` hidden units).
  have hcard : k ≤ (Finset.univ : Finset (Fin (2 * k))).card := by
    simp only [Finset.card_univ, Fintype.card_fin]; omega
  rcases RigorousNN.Stabilizer.fixedHammingWeight_rbm (Finset.univ : Finset (Fin (2 * k)))
      k hcard with ⟨m0, rbmBin0, hm0, hBin0⟩
  have hm0' : m0 ≤ 4 * k := by
    simp only [Finset.card_univ, Fintype.card_fin] at hm0; omega
  let rbmSpin0 : SpinRBM (2 * k) m0 := binaryToSpin rbmBin0
  have hSpin0 : ∀ v : Fin (2 * k) → Fin 2,
      rbmSpin0.eval v = if (∑ i : Fin (2 * k), spinVal (v i)) = 0 then 1 else 0 := by
    intro v
    rw [binaryToSpin_eval, hBin0 v]
    simp only [sum_spinVal_eq_zero_iff]
  refine ⟨m0 + 0 + (2 * k).choose 2, (rbmSpin0.mul rbmPhase).mul rbmJ, by omega, fun v => ?_⟩
  rw [SpinRBM.eval_mul, SpinRBM.eval_mul, hSpin0 v, hPhase v, hJ v]
  rfl

end SBS
end RigorousNN
