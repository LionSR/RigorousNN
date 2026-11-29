/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
import RigorousNN.SBS.EPS
import RigorousNN.SBS.SBS
import RigorousNN.SBS.Jastrow
import RigorousNN.DBM.TensorNetworks
import RigorousNN.Stabilizer.Hypergraph

/-!
# Arbitrary Jastrow RBMs and Unified EPS / SBS-to-DBM Ansatz Hierarchy

Building on Glasser, Pancotti, August, Rodríguez, and Cirac (PRX 2018,
`arXiv:1710.04045`) and Gao & Duan (Nat. Commun. 2017, `arXiv:1701.05039`),
this file establishes:

1. **Arbitrary Jastrow wavefunctions (dropping nonvanishing)**:
   * `twoSpin_exact_rbm` — every two-spin factor `F : Fin 2 → Fin 2 → ℂ`
     (with arbitrary zeros) is realized identically by a `SpinRBM 2 m` with
     `m ≤ 2` hidden units.
   * `jastrow_exact_rbm` — every Jastrow wavefunction on `n` qubits (with
     arbitrary zeros) is realized identically by a `SpinRBM n m` with
     `m ≤ 2 * n.choose 2` hidden units.
   * `jastrow_approx_rbm` — every Jastrow wavefunction on `n` qubits (with
     arbitrary zeros) is approximated arbitrarily closely in both `ℓ^∞` and
     `ℓ^2` norms by a `SpinRBM n (n.choose 2)` using only `n.choose 2` hidden
     units.
2. **Unified Ansatz Hierarchy into Deep Boltzmann Machines**:
   * `eps_to_dbm` — every Entangled Plaquette State `eps` on `n` qubits with
     `P` plaquettes is realized identically by a two-hidden-layer DBM with
     `∑ p, 4 * 2 ^ (eps.plaquette p).card` hidden units and `P` deep units.
   * `bondString_to_dbm` & `sbs_to_dbm` — every multi-string String-Bond State
     on `n` qubits (with nonempty strings of bond dimension `D r ≤ 2 ^ k r`) is
     realized identically by a two-hidden-layer DBM with
     `∑ r, 8 * (sbs.strings r).len * (2 ^ k r) ^ 2` hidden units and
     `∑ r, (sbs.strings r).len * (k r + 1)` deep units.
-/

open scoped BigOperators

namespace RigorousNN
namespace SBS

open RigorousNN.RBM
open RigorousNN.DBM

/-! ### Exact and approximate RBMs for arbitrary Jastrow wavefunctions -/

private lemma exp_pi_I_div_two : Complex.exp (Real.pi * Complex.I / 2) = Complex.I := by
  rw [show Real.pi * Complex.I / 2 = (Real.pi / 2 : ℂ) * Complex.I by ring,
    Complex.exp_mul_I]
  simp [Complex.cos_pi_div_two, Complex.sin_pi_div_two]

private lemma exp_neg_pi_I_div_two :
    Complex.exp (-(Real.pi * Complex.I / 2)) = -Complex.I := by
  rw [Complex.exp_neg, exp_pi_I_div_two, Complex.inv_I]

private lemma cosh_pi_I_div_two : Complex.cosh (Real.pi * Complex.I / 2) = 0 := by
  rw [Complex.cosh, exp_pi_I_div_two, exp_neg_pi_I_div_two]
  ring

private lemma cosh_neg_pi_I_div_two : Complex.cosh (-(Real.pi * Complex.I / 2)) = 0 := by
  rw [Complex.cosh_neg, cosh_pi_I_div_two]

/-- A `1`-hidden-unit spin RBM realizing the identically zero wavefunction. -/
noncomputable def zeroSpinRBM (n : ℕ) : SpinRBM n 1 where
  scale := 0
  visBias := 0
  hidBias := fun _ => Real.pi * Complex.I / 2
  weights := 0

lemma zeroSpinRBM_eval (n : ℕ) (v : Fin n → Fin 2) :
    (zeroSpinRBM n).eval v = 0 := by
  rw [SpinRBM.eval_eq_prod]
  simp [zeroSpinRBM, SpinRBM.theta, cosh_pi_I_div_two]

private noncomputable def singlePointZeroSpinRBM (u₀ u₁ : Fin 2) : SpinRBM 2 1 where
  scale := 0
  visBias := 0
  hidBias := fun _ => Real.pi * Complex.I / 2 - 2
  weights := fun _ => ![spinVal u₀, spinVal u₁]

private lemma cosh_pi_I_div_two_add_real_ne_zero {x : ℝ} (hx : x ≠ 0) :
    2 * Complex.cosh (Real.pi * Complex.I / 2 + (x : ℂ)) ≠ 0 := by
  have hval : 2 * Complex.cosh (Real.pi * Complex.I / 2 + (x : ℂ)) =
      Complex.I * (((Real.exp x - Real.exp (-x) : ℝ) : ℂ)) := by
    rw [Complex.cosh, neg_add, Complex.exp_add, Complex.exp_add,
      exp_pi_I_div_two, exp_neg_pi_I_div_two]
    push_cast
    ring
  rw [hval]
  refine mul_ne_zero Complex.I_ne_zero (Complex.ofReal_ne_zero.mpr ?_)
  intro hsub
  have heq : Real.exp x = Real.exp (-x) := sub_eq_zero.mp hsub
  have hxneg : x = -x := Real.exp_injective heq
  exact hx (by linarith)

private lemma singlePointZeroSpinRBM_eval_zero (u₀ u₁ : Fin 2) :
    (singlePointZeroSpinRBM u₀ u₁).eval ![u₀, u₁] = 0 := by
  rw [SpinRBM.eval_eq_prod]
  simp only [singlePointZeroSpinRBM, SpinRBM.theta, Fin.prod_univ_one, Fin.sum_univ_two,
    Pi.zero_apply, zero_mul, Finset.sum_const_zero, add_zero, Complex.exp_zero, one_mul,
    Matrix.cons_val_zero, Matrix.cons_val_one]
  have hsq : ∀ u : Fin 2, spinVal u * spinVal u = 1 := fun u => by
    fin_cases u <;> norm_num [spinVal]
  rw [hsq u₀, hsq u₁]
  have harg : Real.pi * Complex.I / 2 - 2 + (1 + 1) = Real.pi * Complex.I / 2 := by ring
  rw [harg, cosh_pi_I_div_two, mul_zero]

private lemma singlePointZeroSpinRBM_eval_ne_zero (u₀ u₁ a b : Fin 2)
    (hne : ¬ (a = u₀ ∧ b = u₁)) :
    (singlePointZeroSpinRBM u₀ u₁).eval ![a, b] ≠ 0 := by
  rw [SpinRBM.eval_eq_prod]
  simp only [singlePointZeroSpinRBM, SpinRBM.theta, Fin.prod_univ_one, Fin.sum_univ_two,
    Pi.zero_apply, zero_mul, Finset.sum_const_zero, add_zero, Complex.exp_zero, one_mul,
    Matrix.cons_val_zero, Matrix.cons_val_one]
  fin_cases u₀ <;> fin_cases u₁ <;> fin_cases a <;> fin_cases b <;>
    simp_all only [Fin.mk_zero, Fin.mk_one, Fin.reduceEq, and_self, and_false, false_and,
      not_true_eq_false, not_false_eq_true, spinVal_zero, spinVal_one]
  all_goals
    first
    | (rw [show Real.pi * Complex.I / 2 - 2 + (1 * 1 + 1 * -1) =
          Real.pi * Complex.I / 2 + ((-2 : ℝ) : ℂ) by push_cast; ring];
        exact cosh_pi_I_div_two_add_real_ne_zero (by norm_num))
    | (rw [show Real.pi * Complex.I / 2 - 2 + (1 * -1 + 1 * 1) =
          Real.pi * Complex.I / 2 + ((-2 : ℝ) : ℂ) by push_cast; ring];
        exact cosh_pi_I_div_two_add_real_ne_zero (by norm_num))
    | (rw [show Real.pi * Complex.I / 2 - 2 + (-1 * -1 + -1 * 1) =
          Real.pi * Complex.I / 2 + ((-2 : ℝ) : ℂ) by push_cast; ring];
        exact cosh_pi_I_div_two_add_real_ne_zero (by norm_num))
    | (rw [show Real.pi * Complex.I / 2 - 2 + (-1 * 1 + -1 * -1) =
          Real.pi * Complex.I / 2 + ((-2 : ℝ) : ℂ) by push_cast; ring];
        exact cosh_pi_I_div_two_add_real_ne_zero (by norm_num))
    | (rw [show Real.pi * Complex.I / 2 - 2 + (-1 * -1 + 1 * -1) =
          Real.pi * Complex.I / 2 + ((-2 : ℝ) : ℂ) by push_cast; ring];
        exact cosh_pi_I_div_two_add_real_ne_zero (by norm_num))
    | (rw [show Real.pi * Complex.I / 2 - 2 + (-1 * 1 + 1 * 1) =
          Real.pi * Complex.I / 2 + ((-2 : ℝ) : ℂ) by push_cast; ring];
        exact cosh_pi_I_div_two_add_real_ne_zero (by norm_num))
    | (rw [show Real.pi * Complex.I / 2 - 2 + (1 * -1 + -1 * -1) =
          Real.pi * Complex.I / 2 + ((-2 : ℝ) : ℂ) by push_cast; ring];
        exact cosh_pi_I_div_two_add_real_ne_zero (by norm_num))
    | (rw [show Real.pi * Complex.I / 2 - 2 + (1 * 1 + -1 * 1) =
          Real.pi * Complex.I / 2 + ((-2 : ℝ) : ℂ) by push_cast; ring];
        exact cosh_pi_I_div_two_add_real_ne_zero (by norm_num))
    | (rw [show Real.pi * Complex.I / 2 - 2 + (-1 * 1 + -1 * 1) =
          Real.pi * Complex.I / 2 + ((-4 : ℝ) : ℂ) by push_cast; ring];
        exact cosh_pi_I_div_two_add_real_ne_zero (by norm_num))
    | (rw [show Real.pi * Complex.I / 2 - 2 + (-1 * 1 + 1 * -1) =
          Real.pi * Complex.I / 2 + ((-4 : ℝ) : ℂ) by push_cast; ring];
        exact cosh_pi_I_div_two_add_real_ne_zero (by norm_num))
    | (rw [show Real.pi * Complex.I / 2 - 2 + (1 * -1 + -1 * 1) =
          Real.pi * Complex.I / 2 + ((-4 : ℝ) : ℂ) by push_cast; ring];
        exact cosh_pi_I_div_two_add_real_ne_zero (by norm_num))
    | (rw [show Real.pi * Complex.I / 2 - 2 + (1 * -1 + 1 * -1) =
          Real.pi * Complex.I / 2 + ((-4 : ℝ) : ℂ) by push_cast; ring];
        exact cosh_pi_I_div_two_add_real_ne_zero (by norm_num))

private lemma oneZero_spinRBM (F : Fin 2 → Fin 2 → ℂ) (u₀ u₁ : Fin 2)
    (h0 : F u₀ u₁ = 0) (hne : ∀ a b : Fin 2, ¬ (a = u₀ ∧ b = u₁) → F a b ≠ 0) :
    ∃ rbm : SpinRBM 2 2, ∀ a b : Fin 2, rbm.eval ![a, b] = F a b := by
  let g := singlePointZeroSpinRBM u₀ u₁
  let G : Fin 2 → Fin 2 → ℂ := fun a b =>
    if a = u₀ ∧ b = u₁ then 1 else F a b / g.eval ![a, b]
  have hG : ∀ a b : Fin 2, G a b ≠ 0 := by
    intro a b
    by_cases h : a = u₀ ∧ b = u₁
    · simp [G, h]
    · simp only [G, h, ↓reduceIte]
      exact div_ne_zero (hne a b h) (singlePointZeroSpinRBM_eval_ne_zero u₀ u₁ a b h)
  rcases twoSpin_nonvanishing_rbm G hG with ⟨rbmG, hrbmG⟩
  refine ⟨g.mul rbmG, fun a b => ?_⟩
  rw [SpinRBM.eval_mul, hrbmG ![a, b]]
  simp only [Matrix.cons_val_zero, Matrix.cons_val_one]
  by_cases h : a = u₀ ∧ b = u₁
  · rcases h with ⟨rfl, rfl⟩
    rw [singlePointZeroSpinRBM_eval_zero, zero_mul, h0]
  · simp only [G, h, ↓reduceIte]
    exact mul_div_cancel₀ (F a b) (singlePointZeroSpinRBM_eval_ne_zero u₀ u₁ a b h)

private noncomputable def singlePointNonzeroSpinRBM (u₀ u₁ : Fin 2) (c : ℂ) : SpinRBM 2 2 where
  scale := Complex.log (c / 4)
  visBias := 0
  hidBias := ![-(Real.pi * Complex.I / 4) * spinVal u₀, -(Real.pi * Complex.I / 4) * spinVal u₁]
  weights := ![![Real.pi * Complex.I / 4, 0], ![0, Real.pi * Complex.I / 4]]

private lemma threeZeros_spinRBM (F : Fin 2 → Fin 2 → ℂ) (u₀ u₁ : Fin 2)
    (hc : F u₀ u₁ ≠ 0) (h0 : ∀ a b : Fin 2, ¬ (a = u₀ ∧ b = u₁) → F a b = 0) :
    ∃ rbm : SpinRBM 2 2, ∀ a b : Fin 2, rbm.eval ![a, b] = F a b := by
  refine ⟨singlePointNonzeroSpinRBM u₀ u₁ (F u₀ u₁), fun a b => ?_⟩
  rw [SpinRBM.eval_eq_prod]
  simp only [singlePointNonzeroSpinRBM, SpinRBM.theta, Fin.prod_univ_two, Fin.sum_univ_two,
    Pi.zero_apply, zero_mul, Finset.sum_const_zero, add_zero, zero_add,
    Matrix.cons_val_zero, Matrix.cons_val_one]
  have h4 : F u₀ u₁ / 4 ≠ 0 := div_ne_zero hc (by norm_num)
  rw [Complex.exp_log h4]
  have hfac : ∀ u x : Fin 2,
      2 * Complex.cosh (-(Real.pi * Complex.I / 4) * spinVal u +
        Real.pi * Complex.I / 4 * spinVal x) =
      if x = u then 2 else 0 := by
    intro u x
    fin_cases u <;> fin_cases x <;> simp only [Fin.mk_zero, Fin.mk_one, Fin.reduceEq, ↓reduceIte,
      spinVal_zero, spinVal_one]
    · rw [show -(Real.pi * Complex.I / 4) * -1 + Real.pi * Complex.I / 4 * -1 = 0 by ring,
        Complex.cosh_zero]; ring
    · rw [show -(Real.pi * Complex.I / 4) * -1 + Real.pi * Complex.I / 4 * 1 =
        Real.pi * Complex.I / 2 by ring, cosh_pi_I_div_two]; ring
    · rw [show -(Real.pi * Complex.I / 4) * 1 + Real.pi * Complex.I / 4 * -1 =
        -(Real.pi * Complex.I / 2) by ring, cosh_neg_pi_I_div_two]; ring
    · rw [show -(Real.pi * Complex.I / 4) * 1 + Real.pi * Complex.I / 4 * 1 = 0 by ring,
        Complex.cosh_zero]; ring
  rw [hfac u₀ a, hfac u₁ b]
  by_cases h : a = u₀ ∧ b = u₁
  · rcases h with ⟨rfl, rfl⟩
    simp only [↓reduceIte]
    ring
  · rw [h0 a b h]
    by_cases ha : a = u₀
    · have hb : b ≠ u₁ := fun hb => h ⟨ha, hb⟩
      simp [ha, hb]
    · simp [ha]

private noncomputable def lineProjectorSpinRBM (h w₀ w₁ : ℂ) (useFirst : Bool)
    (cNeg cPos : ℂ) : SpinRBM 2 1 :=
  let sc : ℂ := (Complex.log (cNeg / 2) + Complex.log (cPos / 2)) / 2
  let vb : ℂ := (Complex.log (cPos / 2) - Complex.log (cNeg / 2)) / 2
  { scale := sc
    visBias := if useFirst then ![vb, 0] else ![0, vb]
    hidBias := fun _ => h
    weights := fun _ => ![w₀, w₁] }

private lemma lineProjectorSpinRBM_eval (h w₀ w₁ : ℂ) (useFirst : Bool)
    {cNeg cPos : ℂ} (hNeg : cNeg ≠ 0) (hPos : cPos ≠ 0) (a b : Fin 2) :
    (lineProjectorSpinRBM h w₀ w₁ useFirst cNeg cPos).eval ![a, b] =
      (if (if useFirst then a else b) = 0 then cNeg else cPos) *
        Complex.cosh (h + (w₀ * spinVal a + w₁ * spinVal b)) := by
  have hNeg2 : cNeg / 2 ≠ 0 := div_ne_zero hNeg (by norm_num)
  have hPos2 : cPos / 2 ≠ 0 := div_ne_zero hPos (by norm_num)
  rw [SpinRBM.eval_eq_prod]
  simp only [lineProjectorSpinRBM, SpinRBM.theta, Fin.prod_univ_one, Fin.sum_univ_two,
    Matrix.cons_val_zero, Matrix.cons_val_one]
  cases useFirst
  · simp only [Bool.false_eq_true, ↓reduceIte, Matrix.cons_val_zero, Matrix.cons_val_one,
      zero_mul, zero_add]
    fin_cases b
    · simp only [Fin.mk_zero, spinVal_zero, ↓reduceIte]
      have harg : (Complex.log (cNeg / 2) + Complex.log (cPos / 2)) / 2 +
          (Complex.log (cPos / 2) - Complex.log (cNeg / 2)) / 2 * -1 =
          Complex.log (cNeg / 2) := by ring
      rw [harg, Complex.exp_log hNeg2]; ring
    · simp only [Fin.mk_one, spinVal_one, Fin.reduceEq, ↓reduceIte]
      have harg : (Complex.log (cNeg / 2) + Complex.log (cPos / 2)) / 2 +
          (Complex.log (cPos / 2) - Complex.log (cNeg / 2)) / 2 * 1 =
          Complex.log (cPos / 2) := by ring
      rw [harg, Complex.exp_log hPos2]; ring
  · simp only [↓reduceIte, Matrix.cons_val_zero, Matrix.cons_val_one, zero_mul, add_zero]
    fin_cases a
    · simp only [Fin.mk_zero, spinVal_zero, ↓reduceIte]
      have harg : (Complex.log (cNeg / 2) + Complex.log (cPos / 2)) / 2 +
          (Complex.log (cPos / 2) - Complex.log (cNeg / 2)) / 2 * -1 =
          Complex.log (cNeg / 2) := by ring
      rw [harg, Complex.exp_log hNeg2]; ring
    · simp only [Fin.mk_one, spinVal_one, Fin.reduceEq, ↓reduceIte]
      have harg : (Complex.log (cNeg / 2) + Complex.log (cPos / 2)) / 2 +
          (Complex.log (cPos / 2) - Complex.log (cNeg / 2)) / 2 * 1 =
          Complex.log (cPos / 2) := by ring
      rw [harg, Complex.exp_log hPos2]; ring

/-- **Exact two-spin RBM theorem (dropping nonvanishing)**: every complex two-spin
factor `F : Fin 2 → Fin 2 → ℂ` (even with arbitrary zeros) is realized identically
by a spin RBM with at most `2` hidden units. -/
theorem twoSpin_exact_rbm (F : Fin 2 → Fin 2 → ℂ) :
    ∃ (m : ℕ) (rbm : SpinRBM 2 m), m ≤ 2 ∧ ∀ a b : Fin 2, rbm.eval ![a, b] = F a b := by
  by_cases h00 : F 0 0 = 0 <;> by_cases h01 : F 0 1 = 0 <;>
    by_cases h10 : F 1 0 = 0 <;> by_cases h11 : F 1 1 = 0
  · -- 4 zeros
    refine ⟨1, zeroSpinRBM 2, by omega, fun a b => ?_⟩
    rw [zeroSpinRBM_eval]
    fin_cases a <;> fin_cases b <;> simp [h00, h01, h10, h11]
  · -- 3 zeros: only (1, 1) nonzero
    rcases threeZeros_spinRBM F 1 1 h11
        (fun a b h => by fin_cases a <;> fin_cases b <;> simp_all) with ⟨rbm, hrbm⟩
    exact ⟨2, rbm, le_rfl, hrbm⟩
  · -- 3 zeros: only (1, 0) nonzero
    rcases threeZeros_spinRBM F 1 0 h10
        (fun a b h => by fin_cases a <;> fin_cases b <;> simp_all) with ⟨rbm, hrbm⟩
    exact ⟨2, rbm, le_rfl, hrbm⟩
  · -- 2 zeros: (1, 0) and (1, 1) nonzero (a = 1)
    refine ⟨1, lineProjectorSpinRBM (-(Real.pi * Complex.I / 4)) (Real.pi * Complex.I / 4) 0
      false (F 1 0) (F 1 1), by omega, fun a b => ?_⟩
    rw [lineProjectorSpinRBM_eval _ _ _ _ h10 h11]
    fin_cases a <;> fin_cases b <;>
      simp only [Fin.mk_zero, Fin.mk_one, Fin.reduceEq, Bool.false_eq_true, ↓reduceIte,
        spinVal_zero, spinVal_one, zero_mul, add_zero]
    · rw [show -(Real.pi * Complex.I / 4) + Real.pi * Complex.I / 4 * -1 =
        -(Real.pi * Complex.I / 2) by ring, cosh_neg_pi_I_div_two, mul_zero, h00]
    · rw [show -(Real.pi * Complex.I / 4) + Real.pi * Complex.I / 4 * -1 =
        -(Real.pi * Complex.I / 2) by ring, cosh_neg_pi_I_div_two, mul_zero, h01]
    · rw [show -(Real.pi * Complex.I / 4) + Real.pi * Complex.I / 4 * 1 = 0 by ring,
        Complex.cosh_zero, mul_one]
    · rw [show -(Real.pi * Complex.I / 4) + Real.pi * Complex.I / 4 * 1 = 0 by ring,
        Complex.cosh_zero, mul_one]
  · -- 3 zeros: only (0, 1) nonzero
    rcases threeZeros_spinRBM F 0 1 h01
        (fun a b h => by fin_cases a <;> fin_cases b <;> simp_all) with ⟨rbm, hrbm⟩
    exact ⟨2, rbm, le_rfl, hrbm⟩
  · -- 2 zeros: (0, 1) and (1, 1) nonzero (b = 1)
    refine ⟨1, lineProjectorSpinRBM (-(Real.pi * Complex.I / 4)) 0 (Real.pi * Complex.I / 4)
      true (F 0 1) (F 1 1), by omega, fun a b => ?_⟩
    rw [lineProjectorSpinRBM_eval _ _ _ _ h01 h11]
    fin_cases a <;> fin_cases b <;>
      simp only [Fin.mk_zero, Fin.mk_one, Fin.reduceEq, ↓reduceIte,
        spinVal_zero, spinVal_one, zero_mul, zero_add]
    · rw [show -(Real.pi * Complex.I / 4) + Real.pi * Complex.I / 4 * -1 =
        -(Real.pi * Complex.I / 2) by ring, cosh_neg_pi_I_div_two, mul_zero, h00]
    · rw [show -(Real.pi * Complex.I / 4) + Real.pi * Complex.I / 4 * 1 = 0 by ring,
        Complex.cosh_zero, mul_one]
    · rw [show -(Real.pi * Complex.I / 4) + Real.pi * Complex.I / 4 * -1 =
        -(Real.pi * Complex.I / 2) by ring, cosh_neg_pi_I_div_two, mul_zero, h10]
    · rw [show -(Real.pi * Complex.I / 4) + Real.pi * Complex.I / 4 * 1 = 0 by ring,
        Complex.cosh_zero, mul_one]
  · -- 2 zeros: (0, 1) and (1, 0) nonzero (a ≠ b)
    refine ⟨1, lineProjectorSpinRBM 0 (Real.pi * Complex.I / 4) (Real.pi * Complex.I / 4)
      true (F 0 1) (F 1 0), by omega, fun a b => ?_⟩
    rw [lineProjectorSpinRBM_eval _ _ _ _ h01 h10]
    fin_cases a <;> fin_cases b <;>
      simp only [Fin.mk_zero, Fin.mk_one, Fin.reduceEq, ↓reduceIte,
        spinVal_zero, spinVal_one, zero_add]
    · rw [show Real.pi * Complex.I / 4 * -1 + Real.pi * Complex.I / 4 * -1 =
        -(Real.pi * Complex.I / 2) by ring, cosh_neg_pi_I_div_two, mul_zero, h00]
    · rw [show Real.pi * Complex.I / 4 * -1 + Real.pi * Complex.I / 4 * 1 = 0 by ring,
        Complex.cosh_zero, mul_one]
    · rw [show Real.pi * Complex.I / 4 * 1 + Real.pi * Complex.I / 4 * -1 = 0 by ring,
        Complex.cosh_zero, mul_one]
    · rw [show Real.pi * Complex.I / 4 * 1 + Real.pi * Complex.I / 4 * 1 =
        Real.pi * Complex.I / 2 by ring, cosh_pi_I_div_two, mul_zero, h11]
  · -- 1 zero at (0, 0)
    rcases oneZero_spinRBM F 0 0 h00
        (fun a b h => by fin_cases a <;> fin_cases b <;> simp_all) with ⟨rbm, hrbm⟩
    exact ⟨2, rbm, le_rfl, hrbm⟩
  · -- 3 zeros: only (0, 0) nonzero
    rcases threeZeros_spinRBM F 0 0 h00
        (fun a b h => by fin_cases a <;> fin_cases b <;> simp_all) with ⟨rbm, hrbm⟩
    exact ⟨2, rbm, le_rfl, hrbm⟩
  · -- 2 zeros: (0, 0) and (1, 1) nonzero (a = b)
    refine ⟨1, lineProjectorSpinRBM 0 (Real.pi * Complex.I / 4) (-(Real.pi * Complex.I / 4))
      true (F 0 0) (F 1 1), by omega, fun a b => ?_⟩
    rw [lineProjectorSpinRBM_eval _ _ _ _ h00 h11]
    fin_cases a <;> fin_cases b <;>
      simp only [Fin.mk_zero, Fin.mk_one, Fin.reduceEq, ↓reduceIte,
        spinVal_zero, spinVal_one, zero_add]
    · rw [show Real.pi * Complex.I / 4 * -1 + -(Real.pi * Complex.I / 4) * -1 = 0 by ring,
        Complex.cosh_zero, mul_one]
    · rw [show Real.pi * Complex.I / 4 * -1 + -(Real.pi * Complex.I / 4) * 1 =
        -(Real.pi * Complex.I / 2) by ring, cosh_neg_pi_I_div_two, mul_zero, h01]
    · rw [show Real.pi * Complex.I / 4 * 1 + -(Real.pi * Complex.I / 4) * -1 =
        Real.pi * Complex.I / 2 by ring, cosh_pi_I_div_two, mul_zero, h10]
    · rw [show Real.pi * Complex.I / 4 * 1 + -(Real.pi * Complex.I / 4) * 1 = 0 by ring,
        Complex.cosh_zero, mul_one]
  · -- 2 zeros: (0, 0) and (1, 0) nonzero (b = 0)
    refine ⟨1, lineProjectorSpinRBM (Real.pi * Complex.I / 4) 0 (Real.pi * Complex.I / 4)
      true (F 0 0) (F 1 0), by omega, fun a b => ?_⟩
    rw [lineProjectorSpinRBM_eval _ _ _ _ h00 h10]
    fin_cases a <;> fin_cases b <;>
      simp only [Fin.mk_zero, Fin.mk_one, Fin.reduceEq, ↓reduceIte,
        spinVal_zero, spinVal_one, zero_mul, zero_add]
    · rw [show Real.pi * Complex.I / 4 + Real.pi * Complex.I / 4 * -1 = 0 by ring,
        Complex.cosh_zero, mul_one]
    · rw [show Real.pi * Complex.I / 4 + Real.pi * Complex.I / 4 * 1 =
        Real.pi * Complex.I / 2 by ring, cosh_pi_I_div_two, mul_zero, h01]
    · rw [show Real.pi * Complex.I / 4 + Real.pi * Complex.I / 4 * -1 = 0 by ring,
        Complex.cosh_zero, mul_one]
    · rw [show Real.pi * Complex.I / 4 + Real.pi * Complex.I / 4 * 1 =
        Real.pi * Complex.I / 2 by ring, cosh_pi_I_div_two, mul_zero, h11]
  · -- 1 zero at (0, 1)
    rcases oneZero_spinRBM F 0 1 h01
        (fun a b h => by fin_cases a <;> fin_cases b <;> simp_all) with ⟨rbm, hrbm⟩
    exact ⟨2, rbm, le_rfl, hrbm⟩
  · -- 2 zeros: (0, 0) and (0, 1) nonzero (a = 0)
    refine ⟨1, lineProjectorSpinRBM (Real.pi * Complex.I / 4) (Real.pi * Complex.I / 4) 0
      false (F 0 0) (F 0 1), by omega, fun a b => ?_⟩
    rw [lineProjectorSpinRBM_eval _ _ _ _ h00 h01]
    fin_cases a <;> fin_cases b <;>
      simp only [Fin.mk_zero, Fin.mk_one, Fin.reduceEq, Bool.false_eq_true, ↓reduceIte,
        spinVal_zero, spinVal_one, zero_mul, add_zero]
    · rw [show Real.pi * Complex.I / 4 + Real.pi * Complex.I / 4 * -1 = 0 by ring,
        Complex.cosh_zero, mul_one]
    · rw [show Real.pi * Complex.I / 4 + Real.pi * Complex.I / 4 * -1 = 0 by ring,
        Complex.cosh_zero, mul_one]
    · rw [show Real.pi * Complex.I / 4 + Real.pi * Complex.I / 4 * 1 =
        Real.pi * Complex.I / 2 by ring, cosh_pi_I_div_two, mul_zero, h10]
    · rw [show Real.pi * Complex.I / 4 + Real.pi * Complex.I / 4 * 1 =
        Real.pi * Complex.I / 2 by ring, cosh_pi_I_div_two, mul_zero, h11]
  · -- 1 zero at (1, 0)
    rcases oneZero_spinRBM F 1 0 h10
        (fun a b h => by fin_cases a <;> fin_cases b <;> simp_all) with ⟨rbm, hrbm⟩
    exact ⟨2, rbm, le_rfl, hrbm⟩
  · -- 1 zero at (1, 1)
    rcases oneZero_spinRBM F 1 1 h11
        (fun a b h => by fin_cases a <;> fin_cases b <;> simp_all) with ⟨rbm, hrbm⟩
    exact ⟨2, rbm, le_rfl, hrbm⟩
  · -- 0 zeros
    have hnz : ∀ a b : Fin 2, F a b ≠ 0 := fun a b => by
      fin_cases a <;> fin_cases b <;> simp [h00, h01, h10, h11]
    rcases twoSpin_nonvanishing_rbm F hnz with ⟨rbm, hrbm⟩
    exact ⟨1, rbm, by omega, fun a b => by simpa using hrbm ![a, b]⟩

private lemma list_jastrow_exact_rbm {n : ℕ} (F : Fin n → Fin n → Fin 2 → Fin 2 → ℂ) :
    ∀ (pairs : List (Fin n × Fin n)),
      (∀ p ∈ pairs, p.1 < p.2) →
      ∃ (m : ℕ) (rbm : SpinRBM n m),
        m ≤ 2 * pairs.length ∧
          ∀ v : Fin n → Fin 2,
            rbm.eval v = (pairs.map fun p => F p.1 p.2 (v p.1) (v p.2)).prod
  | [], _ => ⟨0, SpinRBM.one n, by simp, fun v => by simp⟩
  | p :: rest, hlt => by
    rcases list_jastrow_exact_rbm F rest (fun q hq => hlt q (List.mem_cons_of_mem p hq)) with
      ⟨mRest, rbmRest, hmRest, hRest⟩
    have hp_ne : p.1 ≠ p.2 := ne_of_lt (hlt p (List.mem_cons_self ..))
    rcases twoSpin_exact_rbm (F p.1 p.2) with ⟨mP, rbmP, hmP, hP⟩
    refine ⟨mRest + mP, rbmRest.mul (embedTwoSiteSpinRBM p.1 p.2 rbmP), ?_, fun v => ?_⟩
    · simp only [List.length_cons]; omega
    · rw [SpinRBM.eval_mul, hRest v, embedTwoSiteSpinRBM_eval hp_ne, hP (v p.1) (v p.2),
        List.map_cons, List.prod_cons, mul_comm]

/-- **Exact RBM representation of arbitrary Jastrow wavefunctions (dropping
nonvanishing)**: every Jastrow wavefunction `∏_{i < j} F i j (v i) (v j)` on
`n` qubits (with arbitrary vanishing entries) is realized identically by a spin
RBM with at most `2 * n.choose 2` hidden units. -/
theorem jastrow_exact_rbm {n : ℕ} (F : Fin n → Fin n → Fin 2 → Fin 2 → ℂ) :
    ∃ (m : ℕ) (rbm : SpinRBM n m),
      m ≤ 2 * n.choose 2 ∧
        ∀ v : Fin n → Fin 2,
          rbm.eval v =
            ∏ i : Fin n, ∏ j ∈ Finset.univ.filter (fun j => i < j), F i j (v i) (v j) := by
  classical
  let allPairs : Finset (Fin n × Fin n) :=
    (Finset.univ ×ˢ Finset.univ).filter fun p : Fin n × Fin n => p.1 < p.2
  have hcard : allPairs.toList.length = n.choose 2 := by
    rw [Finset.length_toList, orderedPairs_card]
  have hlt : ∀ p ∈ allPairs.toList, p.1 < p.2 := fun p hp =>
    (Finset.mem_filter.mp (Finset.mem_toList.mp hp)).2
  rcases list_jastrow_exact_rbm F allPairs.toList hlt with ⟨m, rbm, hm, hrbm⟩
  refine ⟨m, rbm, by omega, fun v => ?_⟩
  rw [hrbm v]
  have hlist : (allPairs.toList.map fun p => F p.1 p.2 (v p.1) (v p.2)).prod =
      ∏ p ∈ allPairs, F p.1 p.2 (v p.1) (v p.2) := by
    rw [Finset.prod_eq_multiset_prod, ← Finset.coe_toList allPairs, Multiset.map_coe,
      Multiset.prod_coe]
  rw [hlist]
  unfold allPairs
  rw [Finset.prod_filter, Finset.prod_product]
  refine Finset.prod_congr rfl fun i _ => ?_
  rw [Finset.prod_filter]

private lemma continuous_finset_prod_complex {ι : Type*} (s : Finset ι)
    (f : ι → ℝ → ℂ) (hf : ∀ i ∈ s, Continuous (f i)) :
    Continuous (fun x : ℝ => ∏ i ∈ s, f i x) := by
  classical
  induction s using Finset.induction_on with
  | empty => simpa using continuous_const
  | @insert a s ha ih =>
    have hcont : (fun x : ℝ => ∏ i ∈ insert a s, f i x) =
        fun x : ℝ => f a x * ∏ i ∈ s, f i x := by
      funext x; exact Finset.prod_insert ha
    rw [hcont]
    exact (hf a (Finset.mem_insert_self a s)).mul
      (ih fun i hi => hf i (Finset.mem_insert_of_mem hi))

/-- **Approximate RBM representation of arbitrary Jastrow wavefunctions**:
every Jastrow wavefunction on `n` qubits (with arbitrary vanishing entries) is
approximated to within any `ε > 0` in both `ℓ^∞` and `ℓ^2` norms by a spin RBM
with only `n.choose 2` hidden units. -/
theorem jastrow_approx_rbm {n : ℕ} (F : Fin n → Fin n → Fin 2 → Fin 2 → ℂ)
    {ε : ℝ} (hε : 0 < ε) :
    ∃ rbm : SpinRBM n (n.choose 2),
      (∀ v : Fin n → Fin 2, ‖rbm.eval v - jastrowWavefunction F v‖ < ε) ∧
      Real.sqrt (∑ v : Fin n → Fin 2, ‖rbm.eval v - jastrowWavefunction F v‖ ^ 2) < ε := by
  let Fδ : ℝ → Fin n → Fin n → Fin 2 → Fin 2 → ℂ := fun δ i j a b =>
    if F i j a b = 0 then (δ : ℂ) else F i j a b
  have hF0 : Fδ 0 = F := by
    funext i j a b
    by_cases h : F i j a b = 0 <;> simp [Fδ, h]
  have hcont : Continuous (fun (δ : ℝ) (v : Fin n → Fin 2) => jastrowWavefunction (Fδ δ) v) := by
    refine continuous_pi fun v =>
      continuous_finset_prod_complex _ _ fun i _ =>
        continuous_finset_prod_complex _ _ fun j _ => ?_
    by_cases h : F i j (v i) (v j) = 0
    · simpa [Fδ, h] using Complex.continuous_ofReal
    · simpa [Fδ, h] using continuous_const
  have h2pos : (0 : ℝ) < (2 : ℝ) ^ n := by positivity
  let r : ℝ := ε / (2 : ℝ) ^ n
  have hr : 0 < r := div_pos hε h2pos
  rcases Metric.continuousAt_iff.mp (hcont.continuousAt (x := (0 : ℝ))) r hr with
    ⟨δ₀, hδ₀, hball⟩
  let δ : ℝ := δ₀ / 2
  have hδ_pos : 0 < δ := half_pos hδ₀
  have hδ_lt : dist δ 0 < δ₀ := by
    rw [Real.dist_eq, sub_zero, abs_of_pos hδ_pos]
    dsimp [δ]; linarith
  have hdist : dist (fun v => jastrowWavefunction (Fδ δ) v)
      (fun v => jastrowWavefunction F v) < r := by
    simpa [hF0] using hball hδ_lt
  have hpt : ∀ v : Fin n → Fin 2,
      ‖jastrowWavefunction (Fδ δ) v - jastrowWavefunction F v‖ < r := by
    intro v
    have hv := (dist_pi_lt_iff hr).mp hdist v
    simpa [dist_eq_norm] using hv
  have hFδ_nz : ∀ i j : Fin n, i < j → ∀ a b : Fin 2, Fδ δ i j a b ≠ 0 := by
    intro i j _ a b
    by_cases h : F i j a b = 0
    · simp [Fδ, h, ne_of_gt hδ_pos]
    · simp [Fδ, h]
  rcases jastrow_nonvanishing_rbm (Fδ δ) hFδ_nz with ⟨rbm, hrbm⟩
  refine ⟨rbm, ?_, ?_⟩
  · intro v
    rw [hrbm v]
    have h1 : (1 : ℝ) ≤ (2 : ℝ) ^ n := one_le_pow₀ (by norm_num)
    have hr_le : r ≤ ε := div_le_self (le_of_lt hε) h1
    exact lt_of_lt_of_le (hpt v) hr_le
  · have hsum_lt :
        (∑ v : Fin n → Fin 2, ‖rbm.eval v - jastrowWavefunction F v‖ ^ 2) <
          ∑ _v : Fin n → Fin 2, r ^ 2 := by
      refine Finset.sum_lt_sum_of_nonempty Finset.univ_nonempty fun v _ => ?_
      rw [hrbm v]
      have hnn : 0 ≤ ‖jastrowWavefunction (Fδ δ) v - jastrowWavefunction F v‖ := norm_nonneg _
      nlinarith [hpt v]
    have hcard : (∑ _v : Fin n → Fin 2, r ^ 2) = (2 : ℝ) ^ n * r ^ 2 := by
      simp [Finset.sum_const, Fintype.card_fin]
    have hr_sq_le : (2 : ℝ) ^ n * r ^ 2 ≤ ε ^ 2 := by
      have h1 : (1 : ℝ) ≤ (2 : ℝ) ^ n := one_le_pow₀ (by norm_num)
      have h2ne : (2 : ℝ) ^ n ≠ 0 := ne_of_gt h2pos
      have heq : (2 : ℝ) ^ n * r ^ 2 = ε ^ 2 / (2 : ℝ) ^ n := by
        dsimp [r]; field_simp [h2ne]
      rw [heq]
      exact div_le_self (sq_nonneg ε) h1
    have hlt_eps_sq : (∑ v : Fin n → Fin 2, ‖rbm.eval v - jastrowWavefunction F v‖ ^ 2) < ε ^ 2 :=
      lt_of_lt_of_le (hcard ▸ hsum_lt) hr_sq_le
    calc
      Real.sqrt (∑ v : Fin n → Fin 2, ‖rbm.eval v - jastrowWavefunction F v‖ ^ 2)
          < Real.sqrt (ε ^ 2) := Real.sqrt_lt_sqrt (Finset.sum_nonneg fun _ _ => sq_nonneg _)
            hlt_eps_sq
      _ = ε := Real.sqrt_sq (le_of_lt hε)

/-! ### Unified Ansatz Hierarchy: Exact EPS-to-DBM and SBS-to-DBM Embeddings -/

private def deepBM_castDeep {n m₁ m₂ m₂' : ℕ} (h : m₂ = m₂')
    (dbm : DeepBM n m₁ m₂) : DeepBM n m₁ m₂' :=
  h ▸ dbm

private lemma deepBM_castDeep_eval {n m₁ m₂ m₂' : ℕ} (h : m₂ = m₂')
    (dbm : DeepBM n m₁ m₂) (v : Fin n → Fin 2) :
    (deepBM_castDeep h dbm).eval v = dbm.eval v := by
  subst h; rfl

/-- **Exact EPS-to-DBM Theorem**: every Entangled Plaquette State `eps` on `n`
qubits with `P` plaquettes is realized identically by a two-hidden-layer DBM
with `∑ p, 4 * 2 ^ (eps.plaquette p).card` hidden units and `P` deep units. -/
theorem eps_to_dbm {n P : ℕ} (eps : EntangledPlaquetteState n P) :
    ∃ dbm : DeepBM n (∑ p : Fin P, 4 * 2 ^ (eps.plaquette p).card) P,
      ∀ v : Fin n → Fin 2, dbm.eval v = eps.eval v := by
  classical
  let c : Fin P → ℕ := fun p => (eps.plaquette p).card
  let eP : (p : Fin P) → {i : Fin n // i ∈ eps.plaquette p} ≃ Fin (c p) := fun p =>
    (Fintype.equivFin _).trans (finCongr (Fintype.card_coe (eps.plaquette p)))
  let port : (p : Fin P) → Fin (c p) → Fin n ⊕ Fin 0 := fun p q =>
    Sum.inl ((eP p).symm q).1
  let T : (p : Fin P) → (Fin (c p) → Fin 2) → ℂ := fun p x =>
    eps.coeff p (fun i => x (eP p i))
  rcases factorGraph_to_dbm c port T with ⟨dbm, hdbm⟩
  have hP : 0 + P = P := zero_add P
  refine ⟨deepBM_castDeep hP dbm, fun v => ?_⟩
  rw [deepBM_castDeep_eval hP, hdbm v, Fintype.sum_unique]
  unfold EntangledPlaquetteState.eval
  refine Finset.prod_congr rfl fun p _ => ?_
  simp only [T, port, Sum.elim_inl, Equiv.symm_apply_apply]

private lemma evalWord_map {α β : Type*} {D : ℕ} (f : β → Matrix (Fin D) (Fin D) ℂ)
    (g : α → β) :
    ∀ w : List α, Kraus.evalWord f (w.map g) = Kraus.evalWord (fun a => f (g a)) w
  | [] => rfl
  | a :: w => by simp [Kraus.evalWord, evalWord_map f g w]

private lemma bondString_eval_eq_sum {n : ℕ} (str : BondString n 2)
    (hlen : 1 ≤ str.len) (v : Fin n → Fin 2) :
    str.eval v =
      ∑ α : Fin str.len → Fin str.bondDim,
        ∏ i : Fin str.len,
          str.tensor i (v (str.sites i)) (α i)
            (α ⟨(i.val + 1) % str.len, Nat.mod_lt _ (by omega)⟩) := by
  have hword : ∀ (L : ℕ) (M : Fin L → Matrix (Fin str.bondDim) (Fin str.bondDim) ℂ)
      (a b : Fin str.bondDim),
      Kraus.evalWord M (List.ofFn id) a b =
        ∑ β : Fin L → Fin str.bondDim,
          (if hL : L = 0 then (if a = b then 1 else 0)
           else (if β ⟨0, Nat.pos_of_ne_zero hL⟩ = a then 1 else 0) *
             ∏ i : Fin L,
               M i (β i) (if h : i.val + 1 < L then β ⟨i.val + 1, h⟩ else b)) := by
    intro L
    induction L with
    | zero =>
      intro M a b
      rw [Fintype.sum_unique]
      simp [Matrix.one_apply]
    | succ L ih =>
      intro M a b
      rw [List.ofFn_succ, Kraus.evalWord, Matrix.mul_apply]
      let eCons : Fin str.bondDim × (Fin L → Fin str.bondDim) ≃
          (Fin (L + 1) → Fin str.bondDim) :=
        { toFun := fun p => Fin.cons p.1 p.2
          invFun := fun β => (β 0, fun i => β i.succ)
          left_inv := fun ⟨x, β⟩ => Prod.ext (by simp) (funext fun i => by simp)
          right_inv := fun β => Fin.cons_self_tail β }
      rw [← Fintype.sum_equiv eCons _ _ (fun _ => rfl), Fintype.sum_prod_type]
      simp only [Nat.succ_ne_zero, ↓reduceDIte]
      have hsingle : ∀ f : Fin str.bondDim → ℂ,
          (∑ x : Fin str.bondDim, (if x = a then (1 : ℂ) else 0) * f x) = f a := by
        intro f
        rw [Finset.sum_eq_single a]
        · simp
        · intro x _ hx; simp [hx]
        · intro h; exact absurd (Finset.mem_univ a) h
      have hrew : ∀ x : Fin str.bondDim,
          (∑ β : Fin L → Fin str.bondDim,
            (if eCons (x, β) ⟨0, Nat.zero_lt_succ L⟩ = a then (1 : ℂ) else 0) *
              ∏ i : Fin (L + 1),
                M i (eCons (x, β) i)
                  (if h : i.val + 1 < L + 1 then eCons (x, β) ⟨i.val + 1, h⟩ else b)) =
          (if x = a then (1 : ℂ) else 0) *
            ∑ β : Fin L → Fin str.bondDim,
              ∏ i : Fin (L + 1),
                M i ((Fin.cons x β : Fin (L + 1) → Fin str.bondDim) i)
                  (if h : i.val + 1 < L + 1 then
                    (Fin.cons x β : Fin (L + 1) → Fin str.bondDim) ⟨i.val + 1, h⟩ else b) := by
        intro x
        rw [Finset.mul_sum]
        refine Finset.sum_congr rfl fun β _ => by
          change (if (Fin.cons x β : Fin (L + 1) → Fin str.bondDim) ⟨0, Nat.zero_lt_succ L⟩ = a
              then (1 : ℂ) else 0) *
            ∏ i : Fin (L + 1),
              M i ((Fin.cons x β : Fin (L + 1) → Fin str.bondDim) i)
                (if h : i.val + 1 < L + 1 then
                  (Fin.cons x β : Fin (L + 1) → Fin str.bondDim) ⟨i.val + 1, h⟩ else b) = _
          simp only [Fin.mk_zero, Fin.cons_zero]
      simp_rw [hrew]
      rw [hsingle]
      have htail : List.ofFn (fun i : Fin L => id i.succ) =
          (List.ofFn (id : Fin L → Fin L)).map Fin.succ := by
        rw [List.map_ofFn]; rfl
      rw [htail, evalWord_map]
      cases L with
      | zero =>
        conv_rhs => rw [Fintype.sum_unique]
        simp only [List.ofFn_zero, Kraus.evalWord, Matrix.one_apply, mul_ite, mul_one, mul_zero,
          Finset.sum_ite_eq', Finset.mem_univ, ↓reduceIte]
        simp
      | succ L' =>
        simp_rw [ih (fun i => M i.succ)]
        simp only [Nat.succ_ne_zero, ↓reduceDIte, Finset.mul_sum]
        rw [Finset.sum_comm]
        refine Finset.sum_congr rfl fun β _ => ?_
        have hstep : ∀ c : Fin str.bondDim,
            M 0 a c * ((if β 0 = c then (1 : ℂ) else 0) *
              ∏ i : Fin (L' + 1),
                M i.succ (β i)
                  (if h : i.val + 1 < L' + 1 then β ⟨i.val + 1, h⟩ else b)) =
            (if c = β 0 then
              M 0 a (β 0) *
                ∏ i : Fin (L' + 1),
                  M i.succ (β i)
                    (if h : i.val + 1 < L' + 1 then β ⟨i.val + 1, h⟩ else b)
             else 0) := by
          intro c
          by_cases hc : c = β 0
          · subst hc; simp
          · simp [hc, Ne.symm hc]
        have hsum_c :
            (∑ c : Fin str.bondDim,
              M 0 a c * ((if β ⟨0, Nat.zero_lt_succ L'⟩ = c then (1 : ℂ) else 0) *
                ∏ i : Fin (L' + 1),
                  M i.succ (β i)
                    (if h : i.val + 1 < L' + 1 then β ⟨i.val + 1, h⟩ else b))) =
            M 0 a (β 0) *
              ∏ i : Fin (L' + 1),
                M i.succ (β i)
                  (if h : i.val + 1 < L' + 1 then β ⟨i.val + 1, h⟩ else b) := by
          have h0 : (⟨0, Nat.zero_lt_succ L'⟩ : Fin (L' + 1)) = 0 := rfl
          simp_rw [h0, hstep]
          simp only [Finset.sum_ite_eq', Finset.mem_univ, ↓reduceIte]
        simp only [id_eq]
        rw [hsum_c]
        conv_rhs => rw [Fin.prod_univ_succ]
        have h0lt : (0 : ℕ) + 1 < L' + 1 + 1 := by omega
        simp only [Fin.cons_zero, Fin.val_zero, h0lt, ↓reduceDIte]
        have h0eq : (⟨0 + 1, h0lt⟩ : Fin (L' + 1 + 1)) = (0 : Fin (L' + 1)).succ := by ext; simp
        rw [h0eq, Fin.cons_succ]
        congr 1
        refine Finset.prod_congr rfl fun i _ => ?_
        by_cases hi : i.val + 1 < L' + 1
        · simp only [hi, ↓reduceDIte, Fin.val_succ, add_lt_add_iff_right]
          have hidx : (⟨i.val + 1 + 1, by omega⟩ : Fin (L' + 1 + 1)) =
              (⟨i.val + 1, hi⟩ : Fin (L' + 1)).succ := by ext; simp
          rw [hidx, Fin.cons_succ, Fin.cons_succ]
        · have hi0 : ¬ (i.val < L') := by omega
          simp [hi, hi0]
  unfold BondString.eval Matrix.trace Matrix.diag
  have hof : (List.ofFn fun k : Fin str.len => (k, v (str.sites k))) =
      (List.ofFn (id : Fin str.len → Fin str.len)).map fun k => (k, v (str.sites k)) := by
    rw [List.map_ofFn]; rfl
  rw [hof, evalWord_map]
  simp_rw [hword str.len (fun k => str.tensor k (v (str.sites k)))]
  have hL0 : str.len ≠ 0 := by omega
  simp only [hL0, ↓reduceDIte]
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun α _ => ?_
  rw [Finset.sum_eq_single (α ⟨0, by omega⟩)]
  · simp only [↓reduceIte, one_mul]
    refine Finset.prod_congr rfl fun i _ => ?_
    by_cases hi : i.val + 1 < str.len
    · rw [dite_eq_left hi]
      congr 2; ext; exact (Nat.mod_eq_of_lt hi).symm
    · rw [dite_eq_right hi]
      have hlast : i.val + 1 = str.len := by omega
      congr 2; ext; simp [hlast]
  · intro a _ ha
    simp [Ne.symm ha]
  · intro h; exact absurd (Finset.mem_univ _) h

/-- **Single-String-to-DBM Theorem**: every nonempty `BondString` on `n` qubits
with bond dimension `D ≤ 2 ^ k` is realized identically by a two-hidden-layer
DBM with `8 * str.len * (2 ^ k) ^ 2` hidden units and `str.len * (k + 1)` deep
units. -/
theorem bondString_to_dbm {n k : ℕ} (str : BondString n 2)
    (hlen : 1 ≤ str.len) (hD : str.bondDim ≤ 2 ^ k) :
    ∃ dbm : DeepBM n (8 * str.len * (2 ^ k) ^ 2) (str.len * (k + 1)),
      ∀ v : Fin n → Fin 2, dbm.eval v = str.eval v := by
  let eBits : (Fin k → Fin 2) ≃ Fin (2 ^ k) := finFunctionFinEquiv
  let eLat : Fin str.len × Fin k ≃ Fin (str.len * k) := finProdFinEquiv
  let c : Fin str.len → ℕ := fun _ => (k + k) + 1
  let port : (i : Fin str.len) → Fin ((k + k) + 1) → Fin n ⊕ Fin (str.len * k) := fun i =>
    Fin.cons (Sum.inl (str.sites i))
      (Fin.addCases (motive := fun _ => Fin n ⊕ Fin (str.len * k))
        (fun r => Sum.inr (eLat (i, r)))
        (fun r => Sum.inr (eLat (⟨(i.val + 1) % str.len, Nat.mod_lt _ (by omega)⟩, r))))
  let T : (i : Fin str.len) → (Fin ((k + k) + 1) → Fin 2) → ℂ := fun i x =>
    let s := x 0
    let a := (eBits (fun r => x (Fin.castAdd k r).succ)).val
    let b := (eBits (fun r => x (Fin.natAdd k r).succ)).val
    if ha : a < str.bondDim then
      if hb : b < str.bondDim then str.tensor i s ⟨a, ha⟩ ⟨b, hb⟩ else 0
    else 0
  rcases factorGraph_to_dbm c port T with ⟨dbm, hdbm⟩
  have hH : (∑ u : Fin str.len, 4 * 2 ^ (c u)) = 8 * str.len * (2 ^ k) ^ 2 := by
    simp only [c, Finset.sum_const, Finset.card_univ, Fintype.card_fin, smul_eq_mul]
    rw [pow_succ, pow_add]
    ring
  have hD_cnt : str.len * k + str.len = str.len * (k + 1) := by ring
  rw [← hH, ← hD_cnt]
  refine ⟨dbm, fun v => ?_⟩
  rw [hdbm v, bondString_eval_eq_sum str hlen v]
  let eAll : (Fin str.len → Fin (2 ^ k)) ≃ (Fin (str.len * k) → Fin 2) :=
    (Equiv.piCongrRight fun _ => eBits.symm).trans
      (((Equiv.curry (Fin str.len) (Fin k) (Fin 2)).symm).trans
        (Equiv.arrowCongr eLat (Equiv.refl (Fin 2))))
  rw [← Fintype.sum_equiv eAll _ _ (fun _ => rfl)]
  have hprod_eq : ∀ α : Fin str.len → Fin (2 ^ k),
      (∏ i : Fin str.len, T i (fun p => Sum.elim v (eAll α) (port i p))) =
      if h : ∀ i : Fin str.len, (α i).val < str.bondDim then
        ∏ i : Fin str.len,
          str.tensor i (v (str.sites i)) ⟨(α i).val, h i⟩
            ⟨(α ⟨(i.val + 1) % str.len, Nat.mod_lt _ (by omega)⟩).val,
              h ⟨(i.val + 1) % str.len, Nat.mod_lt _ (by omega)⟩⟩
      else 0 := by
    intro α
    have hterm : ∀ i : Fin str.len,
        T i (fun p => Sum.elim v (eAll α) (port i p)) =
          if ha : (α i).val < str.bondDim then
            if hb : (α ⟨(i.val + 1) % str.len, Nat.mod_lt _ (by omega)⟩).val < str.bondDim then
              str.tensor i (v (str.sites i)) ⟨(α i).val, ha⟩
                ⟨(α ⟨(i.val + 1) % str.len, Nat.mod_lt _ (by omega)⟩).val, hb⟩
            else 0
          else 0 := by
      intro i
      dsimp only [T]
      have h0 : Sum.elim v (eAll α) (port i 0) = v (str.sites i) := by simp [port]
      have h1 : (fun r : Fin k => Sum.elim v (eAll α) (port i (Fin.castAdd k r).succ)) =
          eBits.symm (α i) := by
        funext r; simp [port, eAll]
      have h2 : (fun r : Fin k => Sum.elim v (eAll α) (port i (Fin.natAdd k r).succ)) =
          eBits.symm (α ⟨(i.val + 1) % str.len, Nat.mod_lt _ (by omega)⟩) := by
        funext r
        simp only [port, Fin.cons_succ, Fin.addCases_right, Sum.elim_inr, eAll,
          Equiv.trans_apply, Equiv.arrowCongr_apply, Function.comp_apply, Equiv.refl_apply,
          Equiv.symm_apply_apply, Equiv.curry_symm_apply, Function.uncurry_apply_pair,
          Equiv.piCongrRight_apply, Pi.map_apply]
      simp only [h0, h1, h2, Equiv.apply_symm_apply]
    simp_rw [hterm]
    by_cases hall : ∀ i : Fin str.len, (α i).val < str.bondDim
    · rw [dite_eq_left hall]
      refine Finset.prod_congr rfl fun i _ => ?_
      rw [dite_eq_left (hall i), dite_eq_left (hall _)]
    · rw [dite_eq_right hall]
      push Not at hall
      rcases hall with ⟨i, hi⟩
      refine Finset.prod_eq_zero (Finset.mem_univ i) ?_
      rw [dite_eq_right (not_lt.mpr hi)]
  rw [Finset.sum_congr rfl fun α _ => hprod_eq α]
  let S : Finset (Fin str.len → Fin (2 ^ k)) :=
    Finset.univ.filter fun α => ∀ i : Fin str.len, (α i).val < str.bondDim
  have hsum_filt :
      (∑ α : Fin str.len → Fin (2 ^ k),
        if h : ∀ i : Fin str.len, (α i).val < str.bondDim then
          ∏ i : Fin str.len,
            str.tensor i (v (str.sites i)) ⟨(α i).val, h i⟩
              ⟨(α ⟨(i.val + 1) % str.len, Nat.mod_lt _ (by omega)⟩).val,
                h ⟨(i.val + 1) % str.len, Nat.mod_lt _ (by omega)⟩⟩
        else 0) =
      ∑ α ∈ S,
        if h : ∀ i : Fin str.len, (α i).val < str.bondDim then
          ∏ i : Fin str.len,
            str.tensor i (v (str.sites i)) ⟨(α i).val, h i⟩
              ⟨(α ⟨(i.val + 1) % str.len, Nat.mod_lt _ (by omega)⟩).val,
                h ⟨(i.val + 1) % str.len, Nat.mod_lt _ (by omega)⟩⟩
        else 0 := by
    symm
    refine Finset.sum_subset (Finset.subset_univ S) fun α _ hnot => ?_
    have hnf : ¬ ∀ i : Fin str.len, (α i).val < str.bondDim := fun h =>
      hnot (Finset.mem_filter.mpr ⟨Finset.mem_univ α, h⟩)
    exact dite_eq_right hnf
  rw [hsum_filt]
  refine Finset.sum_bij (fun α hα i => ⟨(α i).val, (Finset.mem_filter.mp hα).2 i⟩) ?_ ?_ ?_ ?_
  · intro _ _; exact Finset.mem_univ _
  · intro α₁ _ α₂ _ heq
    funext i
    exact Fin.ext (congrArg (fun f : Fin str.len → Fin str.bondDim => (f i).val) heq)
  · intro β _
    refine ⟨fun i => ⟨(β i).val, lt_of_lt_of_le (β i).isLt hD⟩,
      Finset.mem_filter.mpr ⟨Finset.mem_univ _, fun i => (β i).isLt⟩, ?_⟩
    funext i; ext; rfl
  · intro α hα
    rw [dite_eq_left (Finset.mem_filter.mp hα).2]

/-- **Exact Multi-String SBS-to-DBM Theorem**: every String-Bond State on `n`
qubits with `M` nonempty strings (`len r ≥ 1`) of bond dimensions
`D r ≤ 2 ^ k r` is realized identically by a two-hidden-layer DBM with
`∑ r, 8 * (sbs.strings r).len * (2 ^ k r) ^ 2` hidden units and
`∑ r, (sbs.strings r).len * (k r + 1)` deep units. -/
theorem sbs_to_dbm {n M : ℕ} (sbs : StringBondState n 2 M) (k : Fin M → ℕ)
    (hlen : ∀ r : Fin M, 1 ≤ (sbs.strings r).len)
    (hD : ∀ r : Fin M, (sbs.strings r).bondDim ≤ 2 ^ k r) :
    ∃ dbm : DeepBM n
        (∑ r : Fin M, 8 * (sbs.strings r).len * (2 ^ k r) ^ 2)
        (∑ r : Fin M, (sbs.strings r).len * (k r + 1)),
      ∀ v : Fin n → Fin 2, dbm.eval v = sbs.eval v := by
  induction M with
  | zero =>
    refine ⟨DeepBM.one n, fun v => ?_⟩
    simp only [StringBondState.eval, Finset.univ_eq_empty, Finset.prod_empty]
    exact DeepBM.eval_one n v
  | succ M ih =>
    let sbsRest : StringBondState n 2 M :=
      { strings := fun r => sbs.strings r.castSucc }
    rcases ih sbsRest (fun r => k r.castSucc) (fun r => hlen r.castSucc)
        (fun r => hD r.castSucc) with ⟨dbmRest, hRest⟩
    rcases bondString_to_dbm (sbs.strings (Fin.last M)) (hlen (Fin.last M))
        (hD (Fin.last M)) with ⟨dbmLast, hLast⟩
    rw [Fin.sum_univ_castSucc, Fin.sum_univ_castSucc]
    refine ⟨dbmRest.mul dbmLast, fun v => ?_⟩
    rw [DeepBM.eval_mul, hRest v, hLast v]
    unfold StringBondState.eval
    rw [Fin.prod_univ_castSucc]

end SBS
end RigorousNN
