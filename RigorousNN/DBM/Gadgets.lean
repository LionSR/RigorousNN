/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
import Mathlib.Analysis.SpecialFunctions.Trigonometric.Basic
import RigorousNN.DBM.Defs
import RigorousNN.RBM.Entanglement

/-!
# DBM Gadgets, Fusion Rules I & II, and Exact Arbitrary-Function Representations

This file formalizes:

1. Gao & Duan's (2017) phase gadget `phaseWeight` (`phaseGadget_eval`) and
   Fusion Rules I and II (`fusionRuleI`, `fusionRuleII`) directly on `DeepBM`.
2. From the Walsh--Hadamard expansion and the `k`-body interaction gadget of
   `RigorousNN.RBM.Entanglement`:
   * `exactNonvanishing_rbm` — any everywhere-nonzero function on `{0, 1}^c` is
     realized identically by a `BinaryRBM c (2 * 2^c)`.
   * `exactFunction_to_dbm` — any arbitrary complex function on `{0, 1}^c`
     (including zeros) is realized identically by a `DeepBM c (4 * 2^c) 1`.
-/

open scoped BigOperators

namespace RigorousNN
namespace DBM

open RigorousNN.RBM

/-! ### Phase Gadget and Fusion Rules I & II (Gao & Duan 2017) -/

/-- Gao--Duan phase gadget weight `W_θ(x, h) = -(log 2)/2 + (iθ/2) x + iπ x h`. -/
noncomputable def phaseWeight (θ : ℝ) (x h : Fin 2) : ℂ :=
  -(Complex.log 2 / 2) + ((θ : ℂ) * Complex.I / 2) * bitVal x +
    (Real.pi * Complex.I) * bitVal x * bitVal h

/-- Exact verification of Gao--Duan Eq. (3):
`∑_{h ∈ {0,1}} exp(W_θ(x₁, h) + W_θ(x₂, h)) = δ_{x₁ x₂} e^{iθ x₁}`. -/
theorem phaseGadget_eval (θ : ℝ) (x₁ x₂ : Fin 2) :
    (∑ h : Fin 2, Complex.exp (phaseWeight θ x₁ h + phaseWeight θ x₂ h)) =
      if x₁ = x₂ then Complex.exp ((θ : ℂ) * Complex.I * bitVal x₁) else 0 := by
  rw [Fin.sum_univ_two]
  have hlog2 : Complex.exp (-Complex.log 2) = (2 : ℂ)⁻¹ := by
    rw [Complex.exp_neg, Complex.exp_log (by norm_num : (2 : ℂ) ≠ 0)]
  have hexp_2pi : Complex.exp (2 * (Real.pi * Complex.I)) = 1 := by
    rw [show 2 * (Real.pi * Complex.I) = 2 * Real.pi * Complex.I by ring,
      Complex.exp_two_pi_mul_I]
  fin_cases x₁ <;> fin_cases x₂ <;>
    simp only [Fin.mk_zero, Fin.mk_one, Fin.reduceEq, ↓reduceIte, bitVal_zero, bitVal_one]
  · -- (0, 0)
    have h0 : phaseWeight θ 0 0 + phaseWeight θ 0 0 = -Complex.log 2 := by
      simp [phaseWeight]; ring
    have h1 : phaseWeight θ 0 1 + phaseWeight θ 0 1 = -Complex.log 2 := by
      simp [phaseWeight]; ring
    rw [h0, h1, hlog2]; norm_num
  · -- (0, 1)
    have h0 : phaseWeight θ 0 0 + phaseWeight θ 1 0 =
        (-Complex.log 2 + (θ : ℂ) * Complex.I / 2) := by
      simp [phaseWeight]; ring
    have h1 : phaseWeight θ 0 1 + phaseWeight θ 1 1 =
        (-Complex.log 2 + (θ : ℂ) * Complex.I / 2) + Real.pi * Complex.I := by
      simp [phaseWeight]; ring
    rw [h0, h1]
    simp_rw [Complex.exp_add]
    rw [Complex.exp_pi_mul_I]; ring
  · -- (1, 0)
    have h0 : phaseWeight θ 1 0 + phaseWeight θ 0 0 =
        (-Complex.log 2 + (θ : ℂ) * Complex.I / 2) := by
      simp [phaseWeight]; ring
    have h1 : phaseWeight θ 1 1 + phaseWeight θ 0 1 =
        (-Complex.log 2 + (θ : ℂ) * Complex.I / 2) + Real.pi * Complex.I := by
      simp [phaseWeight]; ring
    rw [h0, h1]
    simp_rw [Complex.exp_add]
    rw [Complex.exp_pi_mul_I]; ring
  · -- (1, 1)
    have h0 : phaseWeight θ 1 0 + phaseWeight θ 1 0 =
        -Complex.log 2 + (θ : ℂ) * Complex.I := by
      simp [phaseWeight]; ring
    have h1 : phaseWeight θ 1 1 + phaseWeight θ 1 1 =
        (-Complex.log 2 + (θ : ℂ) * Complex.I) + 2 * (Real.pi * Complex.I) := by
      simp [phaseWeight]; ring
    rw [h0, h1]
    simp_rw [Complex.exp_add]
    simp only [hexp_2pi, hlog2, mul_one]
    ring

/-- **Gao--Duan Fusion Rule I**: contracting the last visible port of
`dbm₁ : DeepBM (n₁ + 1) m₁ d₁` with the first visible port of
`dbm₂ : DeepBM (n₂ + 1) m₂ d₂` promotes the contracted port to one new deep unit,
producing a `DeepBM (n₁ + n₂) (m₁ + m₂) (d₁ + d₂ + 1)`. -/
def fusionRuleI {n₁ n₂ m₁ m₂ d₁ d₂ : ℕ}
    (dbm₁ : DeepBM (n₁ + 1) m₁ d₁) (dbm₂ : DeepBM (n₂ + 1) m₂ d₂) :
    DeepBM (n₁ + n₂) (m₁ + m₂) (d₁ + d₂ + 1) where
  scale := dbm₁.scale + dbm₂.scale
  visBias := Fin.append (fun i => dbm₁.visBias i.castSucc) (fun i => dbm₂.visBias i.succ)
  hidBias := Fin.append dbm₁.hidBias dbm₂.hidBias
  deepBias := Fin.snoc (Fin.append dbm₁.deepBias dbm₂.deepBias)
    (dbm₁.visBias (Fin.last n₁) + dbm₂.visBias 0)
  visHid := Fin.addCases
    (fun j => Fin.addCases (fun i => dbm₁.visHid j i.castSucc) (fun _ => 0))
    (fun j => Fin.addCases (fun _ => 0) (fun i => dbm₂.visHid j i.succ))
  hidDeep := Fin.lastCases
    (Fin.addCases (fun j => dbm₁.visHid j (Fin.last n₁)) (fun j => dbm₂.visHid j 0))
    (Fin.addCases
      (fun k => Fin.addCases (fun j => dbm₁.hidDeep k j) (fun _ => 0))
      (fun k => Fin.addCases (fun _ => 0) (fun j => dbm₂.hidDeep k j)))

/-- Exact evaluation of `fusionRuleI`: matrix contraction over the shared port. -/
theorem fusionRuleI_eval {n₁ n₂ m₁ m₂ d₁ d₂ : ℕ}
    (dbm₁ : DeepBM (n₁ + 1) m₁ d₁) (dbm₂ : DeepBM (n₂ + 1) m₂ d₂)
    (v₁ : Fin n₁ → Fin 2) (v₂ : Fin n₂ → Fin 2) :
    (fusionRuleI dbm₁ dbm₂).eval (Fin.append v₁ v₂) =
      ∑ x : Fin 2, dbm₁.eval (Fin.snoc v₁ x) * dbm₂.eval (Fin.cons x v₂) := by
  simp only [DeepBM.eval_eq_sum, Finset.sum_mul_sum]
  rw [← (Fin.snocEquiv fun _ : Fin (d₁ + d₂ + 1) => Fin 2).sum_comp, Fintype.sum_prod_type]
  refine Finset.sum_congr rfl fun x _ => ?_
  rw [← (Fin.appendEquiv d₁ d₂).sum_comp, Fintype.sum_prod_type]
  refine Finset.sum_congr rfl fun u₁ _ => Finset.sum_congr rfl fun u₂ _ => ?_
  simp only [BinaryRBM.eval_eq_prod, BinaryRBM.theta, DeepBM.toRBM, fusionRuleI, Fin.appendEquiv,
    Fin.snocEquiv_apply, Equiv.coe_fn_mk, Fin.sum_univ_add (a := n₁) (b := n₂),
    Fin.sum_univ_add (a := n₁ + n₂), Fin.sum_univ_add (a := n₁ + 1),
    Fin.sum_univ_add (a := n₂ + 1), Fin.sum_univ_castSucc (n := d₁ + d₂),
    Fin.sum_univ_add (a := d₁), Fin.sum_univ_castSucc (n := n₁), Fin.sum_univ_succ (n := n₂),
    Fin.prod_univ_add, Fin.append_left, Fin.append_right, Fin.snoc_castSucc, Fin.snoc_last,
    Fin.cons_zero, Fin.cons_succ, Fin.addCases_left, Fin.addCases_right, Fin.lastCases_last,
    Fin.lastCases_castSucc, add_mul, zero_mul, Finset.sum_const_zero, Complex.exp_add,
    Complex.exp_zero, mul_one, one_mul]
  ring_nf
  exact congrArg₂ _ (congrArg _ (Finset.prod_congr rfl fun _ _ => by ring))
    (Finset.prod_congr rfl fun _ _ => by ring)

/-- **Gao--Duan Fusion Rule II**: multiplying two DBMs along a shared visible port
`x` (`v₁` of length `n₁`, shared `x`, `v₂` of length `n₂`) yields a
`DeepBM (n₁ + 1 + n₂) (m₁ + m₂) (d₁ + d₂)`. -/
def fusionRuleII {n₁ n₂ m₁ m₂ d₁ d₂ : ℕ}
    (dbm₁ : DeepBM (n₁ + 1) m₁ d₁) (dbm₂ : DeepBM (n₂ + 1) m₂ d₂) :
    DeepBM (n₁ + 1 + n₂) (m₁ + m₂) (d₁ + d₂) :=
  let ext₁ : DeepBM (n₁ + 1 + n₂) m₁ d₁ :=
    { scale := dbm₁.scale
      visBias := Fin.addCases dbm₁.visBias (fun _ => 0)
      hidBias := dbm₁.hidBias
      deepBias := dbm₁.deepBias
      visHid := fun j => Fin.addCases (dbm₁.visHid j) (fun _ => 0)
      hidDeep := dbm₁.hidDeep }
  let ext₂ : DeepBM (n₁ + 1 + n₂) m₂ d₂ :=
    { scale := dbm₂.scale
      visBias := Fin.addCases
        (Fin.lastCases (dbm₂.visBias 0) (fun _ => 0))
        (fun i => dbm₂.visBias i.succ)
      hidBias := dbm₂.hidBias
      deepBias := dbm₂.deepBias
      visHid := fun j => Fin.addCases
        (Fin.lastCases (dbm₂.visHid j 0) (fun _ => 0))
        (fun i => dbm₂.visHid j i.succ)
      hidDeep := dbm₂.hidDeep }
  ext₁.mul ext₂

/-- Exact evaluation of `fusionRuleII`. -/
theorem fusionRuleII_eval {n₁ n₂ m₁ m₂ d₁ d₂ : ℕ}
    (dbm₁ : DeepBM (n₁ + 1) m₁ d₁) (dbm₂ : DeepBM (n₂ + 1) m₂ d₂)
    (v₁ : Fin n₁ → Fin 2) (x : Fin 2) (v₂ : Fin n₂ → Fin 2) :
    (fusionRuleII dbm₁ dbm₂).eval (Fin.append (Fin.snoc v₁ x) v₂) =
      dbm₁.eval (Fin.snoc v₁ x) * dbm₂.eval (Fin.cons x v₂) := by
  rw [fusionRuleII, DeepBM.eval_mul]
  simp only [DeepBM.eval, Fin.sum_univ_add (a := n₁ + 1), Fin.sum_univ_castSucc (n := n₁),
    Fin.sum_univ_succ (n := n₂), Fin.addCases_left, Fin.addCases_right, Fin.lastCases_last,
    Fin.lastCases_castSucc, Fin.append_left, Fin.append_right, Fin.snoc_castSucc, Fin.snoc_last,
    Fin.cons_zero, Fin.cons_succ, zero_mul, Finset.sum_const_zero, add_zero, zero_add]

/-! ### Exact Representations of Arbitrary Functions -/

/-- Every everywhere-nonzero function `F : (Fin c → Fin 2) → ℂ` is realized
identically by a complex binary RBM with `2 * 2^c` hidden units. -/
theorem exactNonvanishing_rbm {c : ℕ} (F : (Fin c → Fin 2) → ℂ)
    (hF : ∀ v : Fin c → Fin 2, F v ≠ 0) :
    ∃ rbm : BinaryRBM c (2 * 2 ^ c), ∀ v : Fin c → Fin 2, rbm.eval v = F v := by
  let g : (Fin c → Fin 2) → ℂ := fun v => Complex.log (F v)
  obtain ⟨r, hr⟩ := SpinRBM.exists_finset_prod Finset.univ _ fun S _ =>
    spinInteractionRBM S (spinWalshCoeff g S)
  rw [show 2 * 2 ^ c = 2 * (Finset.univ : Finset (Finset (Fin c))).card by simp]
  exact ⟨spinToBinary r, fun v => by
    rw [spinToBinary_eval, hr, ← Complex.exp_sum, spinWalsh_inversion g v, Complex.exp_log (hF v)]⟩

/-- Nonvanishing lift of an arbitrary function `T : (Fin c → Fin 2) → ℂ` onto
`Fin (c + 1) → Fin 2` by adding a strictly positive shift `R = 1 + ∑ x, ‖T x‖`
on selector bit `0` and `-R` on selector bit `1`. -/
noncomputable def nonvanishingShift {c : ℕ} (T : (Fin c → Fin 2) → ℂ)
    (x : Fin (c + 1) → Fin 2) : ℂ :=
  let R : ℝ := 1 + ∑ v : Fin c → Fin 2, ‖T v‖
  if x (Fin.last c) = 0 then T (Fin.init x) + (R : ℂ) else -(R : ℂ)

lemma nonvanishingShift_ne_zero {c : ℕ} (T : (Fin c → Fin 2) → ℂ)
    (x : Fin (c + 1) → Fin 2) : nonvanishingShift T x ≠ 0 := by
  dsimp only [nonvanishingShift]
  set R : ℝ := 1 + ∑ v : Fin c → Fin 2, ‖T v‖
  have hR_pos : 0 < R := by
    have : 0 ≤ ∑ v : Fin c → Fin 2, ‖T v‖ := Finset.sum_nonneg fun _ _ => norm_nonneg _
    linarith
  by_cases hx : x (Fin.last c) = 0
  · rw [ite_eq_left hx]
    intro h0
    have heq : T (Fin.init x) = -(R : ℂ) := eq_neg_of_add_eq_zero_left h0
    have hnorm : ‖T (Fin.init x)‖ = R := by
      rw [heq, norm_neg, Complex.norm_real, Real.norm_of_nonneg (le_of_lt hR_pos)]
    have hle : ‖T (Fin.init x)‖ ≤ ∑ v : Fin c → Fin 2, ‖T v‖ :=
      Finset.single_le_sum (f := fun v => ‖T v‖) (fun _ _ => norm_nonneg _) (Finset.mem_univ _)
    linarith
  · rw [ite_eq_right hx]
    exact neg_ne_zero.mpr (Complex.ofReal_ne_zero.mpr (ne_of_gt hR_pos))

lemma nonvanishingShift_sum {c : ℕ} (T : (Fin c → Fin 2) → ℂ) (v : Fin c → Fin 2) :
    (∑ s : Fin 2, nonvanishingShift T (Fin.snoc v s)) = T v := by
  rw [Fin.sum_univ_two]
  simp only [nonvanishingShift, Fin.snoc_last, ↓reduceIte, Fin.reduceEq, Fin.init_snoc]
  ring

/-- Every arbitrary complex function `T : (Fin c → Fin 2) → ℂ` (even with zeros)
is realized identically by a two-hidden-layer DBM with `4 * 2^c` hidden units
and `1` deep unit. -/
theorem exactFunction_to_dbm {c : ℕ} (T : (Fin c → Fin 2) → ℂ) :
    ∃ dbm : DeepBM c (4 * 2 ^ c) 1, ∀ v : Fin c → Fin 2, dbm.eval v = T v := by
  rcases exactNonvanishing_rbm (nonvanishingShift T) (nonvanishingShift_ne_zero T) with
    ⟨rbm, hrbm⟩
  rw [show 4 * 2 ^ c = 2 * 2 ^ (c + 1) by ring]
  refine ⟨DeepBM.ofRBM rbm, fun v => ?_⟩
  rw [DeepBM.eval_ofRBM, ← nonvanishingShift_sum T v, ← (Equiv.funUnique (Fin 1) (Fin 2)).sum_comp]
  exact Finset.sum_congr rfl fun d _ => by rw [hrbm, Fin.append_right_eq_snoc]; rfl

end DBM
end RigorousNN
