/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
import Mathlib.Analysis.SpecialFunctions.Trigonometric.Basic
import RigorousNN.DBM.Defs

/-!
# DBM Gadgets, Fusion Rules I & II, and Exact Arbitrary-Function Representations

This file formalizes:

1. Gao & Duan's (2017) phase gadget `phaseWeight` (`phaseGadget_eval`) and
   Fusion Rules I and II (`fusionRuleI`, `fusionRuleII`) directly on `DeepBM`.
2. Exact 2-hidden-unit spin RBM realization of any complex `k`-body Ising
   interaction `exp (α * ∏ i ∈ S, s_i)` (`nBodySpinRBM`, reused in Chapter 6).
3. Exact Walsh--Hadamard inversion (`walsh_inversion`), yielding:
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
  unfold DeepBM.eval
  let eH : (Fin m₁ → Fin 2) × (Fin m₂ → Fin 2) ≃ (Fin (m₁ + m₂) → Fin 2) :=
    { toFun := fun p => Fin.append p.1 p.2
      invFun := fun h => (fun j => h (Fin.castAdd m₂ j), fun j => h (Fin.natAdd m₁ j))
      left_inv := fun ⟨h₁, h₂⟩ =>
        Prod.ext (funext fun j => by simp) (funext fun j => by simp)
      right_inv := fun h => funext fun j =>
        Fin.addCases (fun a => by simp) (fun b => by simp) j }
  let eD : ((Fin d₁ → Fin 2) × (Fin d₂ → Fin 2)) × Fin 2 ≃ (Fin (d₁ + d₂ + 1) → Fin 2) :=
    { toFun := fun p => Fin.snoc (Fin.append p.1.1 p.1.2) p.2
      invFun := fun d =>
        ((fun k => d (Fin.castAdd d₂ k).castSucc, fun k => d (Fin.natAdd d₁ k).castSucc),
          d (Fin.last (d₁ + d₂)))
      left_inv := fun ⟨⟨u₁, u₂⟩, x⟩ => by
        refine Prod.ext (Prod.ext (funext fun k => ?_) (funext fun k => ?_)) ?_
        · simp only [Fin.snoc_castSucc, Fin.append_left]
        · simp only [Fin.snoc_castSucc, Fin.append_right]
        · simp only [Fin.snoc_last]
      right_inv := fun d => funext fun k =>
        Fin.lastCases (by simp only [Fin.snoc_last])
          (fun k' => by
            simp only [Fin.snoc_castSucc]
            exact Fin.addCases (fun a => by simp only [Fin.append_left])
              (fun b => by simp only [Fin.append_right]) k') k }
  rw [← Fintype.sum_equiv eH _ _ (fun _ => rfl), Fintype.sum_prod_type]
  simp_rw [← Fintype.sum_equiv eD _ _ (fun _ => rfl), Fintype.sum_prod_type]
  have hterm : ∀ (h₁ : Fin m₁ → Fin 2) (h₂ : Fin m₂ → Fin 2)
      (u₁ : Fin d₁ → Fin 2) (u₂ : Fin d₂ → Fin 2) (x : Fin 2),
      Complex.exp
        ((∑ i : Fin (n₁ + n₂), (fusionRuleI dbm₁ dbm₂).visBias i * bitVal (Fin.append v₁ v₂ i)) +
         (∑ j : Fin (m₁ + m₂), (fusionRuleI dbm₁ dbm₂).hidBias j * bitVal (eH (h₁, h₂) j)) +
         (∑ k : Fin (d₁ + d₂ + 1),
            (fusionRuleI dbm₁ dbm₂).deepBias k * bitVal (eD ((u₁, u₂), x) k)) +
         (∑ j : Fin (m₁ + m₂), ∑ i : Fin (n₁ + n₂),
            (fusionRuleI dbm₁ dbm₂).visHid j i * bitVal (eH (h₁, h₂) j) *
              bitVal (Fin.append v₁ v₂ i)) +
         (∑ k : Fin (d₁ + d₂ + 1), ∑ j : Fin (m₁ + m₂),
            (fusionRuleI dbm₁ dbm₂).hidDeep k j * bitVal (eD ((u₁, u₂), x) k) *
              bitVal (eH (h₁, h₂) j))) =
      Complex.exp
        ((∑ i : Fin (n₁ + 1),
            dbm₁.visBias i * bitVal ((Fin.snoc v₁ x : Fin (n₁ + 1) → Fin 2) i)) +
         (∑ j : Fin m₁, dbm₁.hidBias j * bitVal (h₁ j)) +
         (∑ k : Fin d₁, dbm₁.deepBias k * bitVal (u₁ k)) +
         (∑ j : Fin m₁, ∑ i : Fin (n₁ + 1),
            dbm₁.visHid j i * bitVal (h₁ j) *
              bitVal ((Fin.snoc v₁ x : Fin (n₁ + 1) → Fin 2) i)) +
         (∑ k : Fin d₁, ∑ j : Fin m₁, dbm₁.hidDeep k j * bitVal (u₁ k) * bitVal (h₁ j))) *
      Complex.exp
        ((∑ i : Fin (n₂ + 1),
            dbm₂.visBias i * bitVal ((Fin.cons x v₂ : Fin (n₂ + 1) → Fin 2) i)) +
         (∑ j : Fin m₂, dbm₂.hidBias j * bitVal (h₂ j)) +
         (∑ k : Fin d₂, dbm₂.deepBias k * bitVal (u₂ k)) +
         (∑ j : Fin m₂, ∑ i : Fin (n₂ + 1),
            dbm₂.visHid j i * bitVal (h₂ j) *
              bitVal ((Fin.cons x v₂ : Fin (n₂ + 1) → Fin 2) i)) +
         (∑ k : Fin d₂, ∑ j : Fin m₂, dbm₂.hidDeep k j * bitVal (u₂ k) * bitVal (h₂ j))) := by
    intro h₁ h₂ u₁ u₂ x
    rw [← Complex.exp_add]
    congr 1
    dsimp only [fusionRuleI, eH, eD]
    rw [Fin.sum_univ_castSucc (n := d₁ + d₂), Fin.sum_univ_castSucc (n := d₁ + d₂)]
    rw [Fin.sum_univ_add (a := n₁), Fin.sum_univ_add (a := m₁), Fin.sum_univ_add (a := d₁),
      Fin.sum_univ_add (a := m₁), Fin.sum_univ_add (a := d₁), Fin.sum_univ_add (a := m₁)]
    rw [Fin.sum_univ_castSucc (n := n₁), Fin.sum_univ_succ (n := n₂)]
    simp only [Equiv.coe_fn_mk, Fin.append_left, Fin.append_right, Fin.snoc_castSucc, Fin.snoc_last,
      Fin.cons_zero, Fin.cons_succ, Fin.addCases_left, Fin.addCases_right,
      Fin.lastCases_last, Fin.lastCases_castSucc]
    have hvh1 : ∀ j : Fin m₁,
        (∑ i : Fin (n₁ + n₂),
          Fin.addCases (fun i => dbm₁.visHid j i.castSucc) (fun _ => 0) i *
            bitVal (h₁ j) * bitVal (Fin.append v₁ v₂ i)) =
        ∑ i : Fin n₁, dbm₁.visHid j i.castSucc * bitVal (h₁ j) * bitVal (v₁ i) := by
      intro j; rw [Fin.sum_univ_add]; simp
    have hvh2 : ∀ j : Fin m₂,
        (∑ i : Fin (n₁ + n₂),
          Fin.addCases (fun _ => 0) (fun i => dbm₂.visHid j i.succ) i *
            bitVal (h₂ j) * bitVal (Fin.append v₁ v₂ i)) =
        ∑ i : Fin n₂, dbm₂.visHid j i.succ * bitVal (h₂ j) * bitVal (v₂ i) := by
      intro j; rw [Fin.sum_univ_add]; simp
    have hhd1 : ∀ k : Fin d₁,
        (∑ j : Fin (m₁ + m₂),
          Fin.addCases (fun j => dbm₁.hidDeep k j) (fun _ => 0) j *
            bitVal (u₁ k) * bitVal (Fin.append h₁ h₂ j)) =
        ∑ j : Fin m₁, dbm₁.hidDeep k j * bitVal (u₁ k) * bitVal (h₁ j) := by
      intro k; rw [Fin.sum_univ_add]; simp
    have hhd2 : ∀ k : Fin d₂,
        (∑ j : Fin (m₁ + m₂),
          Fin.addCases (fun _ => 0) (fun j => dbm₂.hidDeep k j) j *
            bitVal (u₂ k) * bitVal (Fin.append h₁ h₂ j)) =
        ∑ j : Fin m₂, dbm₂.hidDeep k j * bitVal (u₂ k) * bitVal (h₂ j) := by
      intro k; rw [Fin.sum_univ_add]; simp
    have hr1 : ∀ j : Fin m₁,
        (∑ i : Fin (n₁ + 1),
          dbm₁.visHid j i * bitVal (h₁ j) * bitVal ((Fin.snoc v₁ x : Fin (n₁ + 1) → Fin 2) i)) =
        (∑ i : Fin n₁, dbm₁.visHid j i.castSucc * bitVal (h₁ j) * bitVal (v₁ i)) +
        dbm₁.visHid j (Fin.last n₁) * bitVal (h₁ j) * bitVal x := by
      intro j; rw [Fin.sum_univ_castSucc]; simp
    have hr2 : ∀ j : Fin m₂,
        (∑ i : Fin (n₂ + 1),
          dbm₂.visHid j i * bitVal (h₂ j) * bitVal ((Fin.cons x v₂ : Fin (n₂ + 1) → Fin 2) i)) =
        dbm₂.visHid j 0 * bitVal (h₂ j) * bitVal x +
        (∑ i : Fin n₂, dbm₂.visHid j i.succ * bitVal (h₂ j) * bitVal (v₂ i)) := by
      intro j; rw [Fin.sum_univ_succ]; simp
    simp_rw [hvh1, hvh2, hhd1, hhd2, hr1, hr2, Finset.sum_add_distrib]
    have hc1 : (∑ j : Fin m₁, dbm₁.visHid j (Fin.last n₁) * bitVal x * bitVal (h₁ j)) =
        ∑ j : Fin m₁, dbm₁.visHid j (Fin.last n₁) * bitVal (h₁ j) * bitVal x :=
      Finset.sum_congr rfl fun j _ => by ring
    have hc2 : (∑ j : Fin m₂, dbm₂.visHid j 0 * bitVal x * bitVal (h₂ j)) =
        ∑ j : Fin m₂, dbm₂.visHid j 0 * bitVal (h₂ j) * bitVal x :=
      Finset.sum_congr rfl fun j _ => by ring
    rw [hc1, hc2]
    ring
  simp_rw [hterm]
  -- Swap `x : Fin 2` to the outermost sum and factor the remaining sums.
  have hswap :
      ∀ (A : Fin 2 → (Fin m₁ → Fin 2) → (Fin d₁ → Fin 2) → ℂ)
        (B : Fin 2 → (Fin m₂ → Fin 2) → (Fin d₂ → Fin 2) → ℂ),
        (∑ h₁, ∑ h₂, ∑ u₁, ∑ u₂, ∑ x, A x h₁ u₁ * B x h₂ u₂) =
        ∑ x : Fin 2, (∑ h₁, ∑ u₁, A x h₁ u₁) * (∑ h₂, ∑ u₂, B x h₂ u₂) := by
    intro A B
    trans (∑ h₁, ∑ h₂, ∑ x, ∑ u₁, ∑ u₂, A x h₁ u₁ * B x h₂ u₂)
    · refine Finset.sum_congr rfl fun h₁ _ => Finset.sum_congr rfl fun h₂ _ => ?_
      trans (∑ u₁, ∑ x, ∑ u₂, A x h₁ u₁ * B x h₂ u₂)
      · refine Finset.sum_congr rfl fun u₁ _ => Finset.sum_comm
      · exact Finset.sum_comm
    · trans (∑ x, ∑ h₁, ∑ h₂, ∑ u₁, ∑ u₂, A x h₁ u₁ * B x h₂ u₂)
      · trans (∑ h₁, ∑ x, ∑ h₂, ∑ u₁, ∑ u₂, A x h₁ u₁ * B x h₂ u₂)
        · refine Finset.sum_congr rfl fun h₁ _ => Finset.sum_comm
        · exact Finset.sum_comm
      · refine Finset.sum_congr rfl fun x _ => ?_
        calc
          (∑ h₁, ∑ h₂, ∑ u₁, ∑ u₂, A x h₁ u₁ * B x h₂ u₂)
              = ∑ h₁, ∑ h₂, (∑ u₁, A x h₁ u₁) * (∑ u₂, B x h₂ u₂) := by
                  refine Finset.sum_congr rfl fun h₁ _ => Finset.sum_congr rfl fun h₂ _ => ?_
                  rw [Finset.sum_mul]
                  refine Finset.sum_congr rfl fun u₁ _ => (Finset.mul_sum _ _ _).symm
          _ = (∑ h₁, ∑ u₁, A x h₁ u₁) * (∑ h₂, ∑ u₂, B x h₂ u₂) := by
                rw [Finset.sum_mul]
                refine Finset.sum_congr rfl fun h₁ _ => (Finset.mul_sum _ _ _).symm
  rw [hswap]
  dsimp only [fusionRuleI]
  rw [Complex.exp_add, Finset.mul_sum]
  refine Finset.sum_congr rfl fun x _ => by ring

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
  unfold fusionRuleII
  rw [DeepBM.eval_mul]
  congr 1
  · unfold DeepBM.eval
    congr 1; refine Finset.sum_congr rfl fun h _ => Finset.sum_congr rfl fun d _ => ?_
    congr 1
    rw [Fin.sum_univ_add (a := n₁ + 1)]
    have hvh : ∀ j : Fin m₁,
        (∑ i : Fin (n₁ + 1 + n₂),
          Fin.addCases (dbm₁.visHid j) (fun _ => 0) i * bitVal (h j) *
            bitVal (Fin.append (Fin.snoc v₁ x) v₂ i)) =
        ∑ i : Fin (n₁ + 1),
          dbm₁.visHid j i * bitVal (h j) * bitVal ((Fin.snoc v₁ x : Fin (n₁ + 1) → Fin 2) i) := by
      intro j; rw [Fin.sum_univ_add]; simp
    simp_rw [hvh]
    simp
  · unfold DeepBM.eval
    congr 1; refine Finset.sum_congr rfl fun h _ => Finset.sum_congr rfl fun d _ => ?_
    congr 1
    rw [Fin.sum_univ_add (a := n₁ + 1), Fin.sum_univ_castSucc (n := n₁),
      Fin.sum_univ_succ (n := n₂)]
    have hvh : ∀ j : Fin m₂,
        (∑ i : Fin (n₁ + 1 + n₂),
          Fin.addCases (Fin.lastCases (dbm₂.visHid j 0) (fun _ => 0))
            (fun i => dbm₂.visHid j i.succ) i * bitVal (h j) *
            bitVal (Fin.append (Fin.snoc v₁ x) v₂ i)) =
        ∑ i : Fin (n₂ + 1),
          dbm₂.visHid j i * bitVal (h j) * bitVal ((Fin.cons x v₂ : Fin (n₂ + 1) → Fin 2) i) := by
      intro j
      rw [Fin.sum_univ_add (a := n₁ + 1), Fin.sum_univ_castSucc (n := n₁),
        Fin.sum_univ_succ (n := n₂)]
      simp
    simp_rw [hvh]
    simp

/-! ### Exact `k`-Body Spin Interaction RBM and Walsh--Hadamard Inversion -/

/-- Exact cosine identity for the spin product `∏_{i ∈ S} s_i`:
`cos((π/2) * (∑_{i ∈ S} s_i - |S|)) = ∏_{i ∈ S} s_i` for Ising spins `s_i ∈ {-1, +1}`. -/
lemma cos_spinSum_eq_prod {c : ℕ} (S : Finset (Fin c)) (v : Fin c → Fin 2) :
    Complex.cos ((Real.pi / 2 : ℂ) * ((∑ i ∈ S, spinVal (v i)) - (S.card : ℂ))) =
      ∏ i ∈ S, spinVal (v i) := by
  classical
  induction S using Finset.induction_on with
  | empty => simp
  | @insert a S ha ih =>
    rw [Finset.sum_insert ha, Finset.card_insert_of_notMem ha, Finset.prod_insert ha,
      Nat.cast_add, Nat.cast_one]
    generalize hva : v a = va
    fin_cases va
    · simp only [Fin.mk_zero, spinVal_zero, neg_one_mul]
      have harg : (Real.pi / 2 : ℂ) * (-1 + ∑ i ∈ S, spinVal (v i) - ((S.card : ℂ) + 1)) =
          (Real.pi / 2 : ℂ) * ((∑ i ∈ S, spinVal (v i)) - (S.card : ℂ)) - Real.pi := by ring
      rw [harg, Complex.cos_sub_pi, ih]
    · simp only [Fin.mk_one, spinVal_one, one_mul]
      have harg : (Real.pi / 2 : ℂ) * (1 + ∑ i ∈ S, spinVal (v i) - ((S.card : ℂ) + 1)) =
          (Real.pi / 2 : ℂ) * ((∑ i ∈ S, spinVal (v i)) - (S.card : ℂ)) := by ring
      rw [harg, ih]

/-- Auxiliary two-hidden-unit spin cosine RBM realizing
`A * (z + z⁻¹ + 2 * cos (θ₀ + ∑ i, β i * s_i))` for `A ≠ 0`, `z ≠ 0`. -/
noncomputable def twoUnitCosSpinRBM {c : ℕ} (A z θ₀ : ℂ) (β : Fin c → ℂ) : SpinRBM c 2 where
  scale := Complex.log A
  visBias := 0
  hidBias := ![(Complex.log z + Complex.I * θ₀) / 2, (Complex.log z - Complex.I * θ₀) / 2]
  weights := ![fun i => Complex.I * β i / 2, fun i => -(Complex.I * β i / 2)]

lemma twoUnitCosSpinRBM_eval {c : ℕ} {A z : ℂ} (hA : A ≠ 0) (hz : z ≠ 0)
    (θ₀ : ℂ) (β : Fin c → ℂ) (v : Fin c → Fin 2) :
    (twoUnitCosSpinRBM A z θ₀ β).eval v =
      A * (z + z⁻¹ + 2 * Complex.cos (θ₀ + ∑ i : Fin c, β i * spinVal (v i))) := by
  set θ : ℂ := θ₀ + ∑ i : Fin c, β i * spinVal (v i)
  have h0 : (twoUnitCosSpinRBM A z θ₀ β).theta v 0 = (Complex.log z + Complex.I * θ) / 2 := by
    simp only [SpinRBM.theta, twoUnitCosSpinRBM, Matrix.cons_val_zero, θ]
    have hsum : (∑ i : Fin c, Complex.I * β i / 2 * spinVal (v i)) =
        Complex.I * (∑ i : Fin c, β i * spinVal (v i)) / 2 := by
      rw [Finset.mul_sum, Finset.sum_div]
      refine Finset.sum_congr rfl fun i _ => by ring
    rw [hsum]; ring
  have h1 : (twoUnitCosSpinRBM A z θ₀ β).theta v 1 = (Complex.log z - Complex.I * θ) / 2 := by
    simp only [SpinRBM.theta, twoUnitCosSpinRBM, Matrix.cons_val_one, Matrix.cons_val_zero, θ]
    have hsum : (∑ i : Fin c, -(Complex.I * β i / 2) * spinVal (v i)) =
        -(Complex.I * (∑ i : Fin c, β i * spinVal (v i)) / 2) := by
      rw [Finset.mul_sum, Finset.sum_div, ← Finset.sum_neg_distrib]
      refine Finset.sum_congr rfl fun i _ => by ring
    rw [hsum]; ring
  rw [SpinRBM.eval_eq_prod, Fin.prod_univ_two, h0, h1]
  simp only [twoUnitCosSpinRBM, Pi.zero_apply, zero_mul, Finset.sum_const_zero, add_zero,
    Complex.exp_log hA]
  congr 1
  rw [Complex.cosh, Complex.cosh, Complex.cos]
  have he1 : Complex.exp ((Complex.log z + Complex.I * θ) / 2) *
      Complex.exp ((Complex.log z - Complex.I * θ) / 2) = z := by
    rw [← Complex.exp_add]
    have : (Complex.log z + Complex.I * θ) / 2 + (Complex.log z - Complex.I * θ) / 2 =
        Complex.log z := by ring
    rw [this, Complex.exp_log hz]
  have he2 : Complex.exp (-((Complex.log z + Complex.I * θ) / 2)) *
      Complex.exp (-((Complex.log z - Complex.I * θ) / 2)) = z⁻¹ := by
    rw [← Complex.exp_add]
    have : -((Complex.log z + Complex.I * θ) / 2) + -((Complex.log z - Complex.I * θ) / 2) =
        -Complex.log z := by ring
    rw [this, Complex.exp_neg, Complex.exp_log hz]
  have he3 : Complex.exp ((Complex.log z + Complex.I * θ) / 2) *
      Complex.exp (-((Complex.log z - Complex.I * θ) / 2)) = Complex.exp (θ * Complex.I) := by
    rw [← Complex.exp_add]; congr 1; ring
  have he4 : Complex.exp (-((Complex.log z + Complex.I * θ) / 2)) *
      Complex.exp ((Complex.log z - Complex.I * θ) / 2) = Complex.exp (-θ * Complex.I) := by
    rw [← Complex.exp_add]; congr 1; ring
  have hexpand :
      (2 * ((Complex.exp ((Complex.log z + Complex.I * θ) / 2) +
          Complex.exp (-((Complex.log z + Complex.I * θ) / 2))) / 2)) *
      (2 * ((Complex.exp ((Complex.log z - Complex.I * θ) / 2) +
          Complex.exp (-((Complex.log z - Complex.I * θ) / 2))) / 2)) =
      Complex.exp ((Complex.log z + Complex.I * θ) / 2) *
        Complex.exp ((Complex.log z - Complex.I * θ) / 2) +
      Complex.exp (-((Complex.log z + Complex.I * θ) / 2)) *
        Complex.exp (-((Complex.log z - Complex.I * θ) / 2)) +
      (Complex.exp ((Complex.log z + Complex.I * θ) / 2) *
        Complex.exp (-((Complex.log z - Complex.I * θ) / 2)) +
       Complex.exp (-((Complex.log z + Complex.I * θ) / 2)) *
        Complex.exp ((Complex.log z - Complex.I * θ) / 2)) := by ring
  rw [hexpand, he1, he2, he3, he4]
  ring

/-- **Exact `k`-body Ising interaction RBM** (valid for arbitrary complex `α : ℂ`
and arbitrary subset `S ⊆ Fin c`): `exp (α * ∏_{i ∈ S} s_i)` is realized
identically by a `SpinRBM c 2` (`2` hidden units). -/
theorem nBodySpinRBM {c : ℕ} (S : Finset (Fin c)) (α : ℂ) :
    ∃ rbm : SpinRBM c 2,
      ∀ v : Fin c → Fin 2, rbm.eval v = Complex.exp (α * ∏ i ∈ S, spinVal (v i)) := by
  have hexp_split : ∀ v : Fin c → Fin 2,
      Complex.exp (α * ∏ i ∈ S, spinVal (v i)) =
        Complex.cosh α + Complex.sinh α * ∏ i ∈ S, spinVal (v i) := by
    intro v
    have hpm : (∏ i ∈ S, spinVal (v i)) = 1 ∨ (∏ i ∈ S, spinVal (v i)) = -1 := by
      classical
      induction S using Finset.induction_on with
      | empty => exact Or.inl (by simp)
      | @insert a S ha ih =>
        rw [Finset.prod_insert ha]
        have hva : spinVal (v a) = -1 ∨ spinVal (v a) = 1 := by
          generalize h : v a = x; fin_cases x <;> simp
        rcases hva with ha' | ha' <;> rcases ih with hs | hs <;> simp [ha', hs]
    rcases hpm with h1 | h1 <;> rw [h1]
    · rw [mul_one, mul_one, Complex.cosh, Complex.sinh]; ring
    · rw [mul_neg_one, mul_neg_one, Complex.cosh, Complex.sinh]; ring
  by_cases hsh : Complex.sinh α = 0
  · have hch_ne : Complex.cosh α ≠ 0 := by
      intro h0
      have hid := Complex.cosh_sq_sub_sinh_sq α
      rw [h0, hsh] at hid
      norm_num at hid
    let rbm : SpinRBM c 2 :=
      { scale := Complex.log (Complex.cosh α / 4)
        visBias := 0
        hidBias := 0
        weights := 0 }
    refine ⟨rbm, fun v => ?_⟩
    rw [hexp_split v, hsh, zero_mul, add_zero, SpinRBM.eval_eq_prod]
    simp only [rbm, Pi.zero_apply, zero_mul, Finset.sum_const_zero, add_zero,
      Complex.exp_log (div_ne_zero hch_ne (by norm_num : (4 : ℂ) ≠ 0)),
      SpinRBM.theta, Complex.cosh_zero, mul_one, Fin.prod_univ_two]
    ring
  · let A : ℂ := Complex.sinh α / 2
    have hA : A ≠ 0 := div_ne_zero hsh (by norm_num)
    rcases exists_add_inv_eq (Complex.cosh α / A) with ⟨z, hz, hz_sum⟩
    let β : Fin c → ℂ := fun i => if i ∈ S then Real.pi / 2 else 0
    refine ⟨twoUnitCosSpinRBM A z (-(Real.pi / 2 : ℂ) * (S.card : ℂ)) β, fun v => ?_⟩
    rw [twoUnitCosSpinRBM_eval hA hz, hz_sum, hexp_split v, ← cos_spinSum_eq_prod S v]
    have hsumβ : -(Real.pi / 2 : ℂ) * (S.card : ℂ) + ∑ i : Fin c, β i * spinVal (v i) =
        (Real.pi / 2 : ℂ) * ((∑ i ∈ S, spinVal (v i)) - (S.card : ℂ)) := by
      have h1 : (∑ i : Fin c, β i * spinVal (v i)) =
          ∑ i ∈ S, (Real.pi / 2 : ℂ) * spinVal (v i) := by
        simp only [β, ite_mul, zero_mul, Finset.sum_ite_mem, Finset.univ_inter]
      rw [h1, ← Finset.mul_sum]; ring
    rw [hsumβ, mul_add, mul_div_cancel₀ _ hA]
    dsimp [A]; ring

/-- Walsh--Hadamard coefficient of `g : (Fin c → Fin 2) → ℂ` on subset `S`. -/
noncomputable def walshCoeff {c : ℕ} (g : (Fin c → Fin 2) → ℂ) (S : Finset (Fin c)) : ℂ :=
  (1 / ((2 : ℂ) ^ c)) * ∑ u : Fin c → Fin 2, g u * ∏ i ∈ S, spinVal (u i)

/-- Exact Walsh--Hadamard inversion on `{0, 1}^c`. -/
theorem walsh_inversion {c : ℕ} (g : (Fin c → Fin 2) → ℂ) (v : Fin c → Fin 2) :
    (∑ S : Finset (Fin c), walshCoeff g S * ∏ i ∈ S, spinVal (v i)) = g v := by
  unfold walshCoeff
  simp_rw [mul_assoc, ← Finset.mul_sum, Finset.sum_mul]
  rw [Finset.sum_comm]
  have hinner : ∀ u : Fin c → Fin 2,
      (∑ S : Finset (Fin c), g u * (∏ i ∈ S, spinVal (u i)) * (∏ i ∈ S, spinVal (v i))) =
        g u * if u = v then (2 : ℂ) ^ c else 0 := by
    intro u
    simp_rw [mul_assoc]
    rw [← Finset.mul_sum]
    congr 1
    have hprod_mul : ∀ S : Finset (Fin c),
        (∏ i ∈ S, spinVal (u i)) * (∏ i ∈ S, spinVal (v i)) =
          ∏ i ∈ S, (spinVal (u i) * spinVal (v i)) := fun S => (Finset.prod_mul_distrib).symm
    simp_rw [hprod_mul]
    have hpow : (∑ S : Finset (Fin c), ∏ i ∈ S, (spinVal (u i) * spinVal (v i))) =
        ∏ i : Fin c, (1 + spinVal (u i) * spinVal (v i)) := by
      rw [Finset.prod_one_add]
      refine Finset.sum_congr ?_ fun _ _ => rfl
      ext S; simp
    rw [hpow]
    by_cases huv : u = v
    · subst huv
      rw [ite_eq_left rfl]
      have h2 : ∀ i : Fin c, (1 : ℂ) + spinVal (u i) * spinVal (u i) = 2 := by
        intro i; generalize h : u i = x; fin_cases x <;> norm_num
      simp_rw [h2]
      simp
    · rw [ite_eq_right huv]
      have hex : ∃ i : Fin c, u i ≠ v i := by
        by_contra h; push Not at h; exact huv (funext h)
      rcases hex with ⟨i, hi⟩
      refine Finset.prod_eq_zero (Finset.mem_univ i) ?_
      generalize hu : u i = ui; generalize hv : v i = vi
      rw [hu, hv] at hi
      fin_cases ui <;> fin_cases vi <;> simp_all
  simp_rw [hinner]
  rw [Finset.sum_eq_single v]
  · simp only [↓reduceIte]
    have h2 : (2 : ℂ) ^ c ≠ 0 := pow_ne_zero c (by norm_num)
    field_simp [h2]
  · intro u _ hne; simp [hne]
  · intro h; exact absurd (Finset.mem_univ v) h

private lemma finset_list_nBody_rbm {c : ℕ} (α : Finset (Fin c) → ℂ) :
    ∀ l : List (Finset (Fin c)),
      ∃ rbm : SpinRBM c (2 * l.length),
        ∀ v : Fin c → Fin 2,
          rbm.eval v = (l.map fun S => Complex.exp (α S * ∏ i ∈ S, spinVal (v i))).prod
  | [] => ⟨SpinRBM.one c, fun v => by simp⟩
  | S :: rest => by
    rcases finset_list_nBody_rbm α rest with ⟨rbmRest, hRest⟩
    rcases nBodySpinRBM S (α S) with ⟨rbmS, hS⟩
    have hm : 2 * rest.length + 2 = 2 * (S :: rest).length := by simp; omega
    rw [← hm]
    refine ⟨rbmRest.mul rbmS, fun v => ?_⟩
    rw [SpinRBM.eval_mul, hRest v, hS v, List.map_cons, List.prod_cons, mul_comm]

/-- Every everywhere-nonzero function `F : (Fin c → Fin 2) → ℂ` is realized
identically by a complex binary RBM with `2 * 2^c` hidden units. -/
theorem exactNonvanishing_rbm {c : ℕ} (F : (Fin c → Fin 2) → ℂ)
    (hF : ∀ v : Fin c → Fin 2, F v ≠ 0) :
    ∃ rbm : BinaryRBM c (2 * 2 ^ c), ∀ v : Fin c → Fin 2, rbm.eval v = F v := by
  let g : (Fin c → Fin 2) → ℂ := fun v => Complex.log (F v)
  let l : List (Finset (Fin c)) := (Finset.univ : Finset (Finset (Fin c))).toList
  have hlen : 2 * l.length = 2 * 2 ^ c := by
    simp [l, Fintype.card_finset]
  rcases finset_list_nBody_rbm (walshCoeff g) l with ⟨srbm, hsrbm⟩
  rw [← hlen]
  refine ⟨spinToBinary srbm, fun v => ?_⟩
  rw [spinToBinary_eval, hsrbm v]
  have hprod :
      (l.map fun S => Complex.exp (walshCoeff g S * ∏ i ∈ S, spinVal (v i))).prod =
      ∏ S : Finset (Fin c), Complex.exp (walshCoeff g S * ∏ i ∈ S, spinVal (v i)) := by
    rw [Finset.prod_eq_multiset_prod, ← Finset.coe_toList Finset.univ, Multiset.map_coe,
      Multiset.prod_coe]
  rw [hprod, ← Complex.exp_sum, walsh_inversion g v, Complex.exp_log (hF v)]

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
  have hm : 2 * 2 ^ (c + 1) = 4 * 2 ^ c := by ring
  rw [← hm]
  let dbm : DeepBM c (2 * 2 ^ (c + 1)) 1 :=
    { scale := rbm.scale
      visBias := fun i => rbm.visBias i.castSucc
      hidBias := rbm.hidBias
      deepBias := fun _ => rbm.visBias (Fin.last c)
      visHid := fun j i => rbm.weights j i.castSucc
      hidDeep := fun _ j => rbm.weights j (Fin.last c) }
  refine ⟨dbm, fun v => ?_⟩
  have hsum : dbm.eval v = ∑ s : Fin 2, rbm.eval (Fin.snoc v s) := by
    unfold DeepBM.eval BinaryRBM.eval
    dsimp only [dbm]
    rw [Finset.sum_comm, Finset.mul_sum]
    have hd : ∀ f : (Fin 1 → Fin 2) → ℂ,
        (∑ d : Fin 1 → Fin 2, f d) = ∑ s : Fin 2, f (fun _ => s) := fun f =>
      Fintype.sum_equiv (Equiv.funUnique (Fin 1) (Fin 2)) _ _ fun d => by
        congr 1; ext i; fin_cases i; rfl
    rw [hd]
    refine Finset.sum_congr rfl fun s _ => ?_
    congr 1
    refine Finset.sum_congr rfl fun h _ => ?_
    congr 1
    rw [Fin.sum_univ_castSucc (n := c)]
    simp only [Fin.snoc_castSucc, Fin.snoc_last, Fin.sum_univ_one]
    have hw : ∀ j : Fin (2 * 2 ^ (c + 1)),
        (∑ i : Fin (c + 1),
          rbm.weights j i * bitVal (h j) * bitVal ((Fin.snoc v s : Fin (c + 1) → Fin 2) i)) =
        (∑ i : Fin c, rbm.weights j i.castSucc * bitVal (h j) * bitVal (v i)) +
        rbm.weights j (Fin.last c) * bitVal s * bitVal (h j) := by
      intro j
      rw [Fin.sum_univ_castSucc]
      simp only [Fin.snoc_castSucc, Fin.snoc_last]
      ring
    simp_rw [hw, Finset.sum_add_distrib]
    ring
  rw [hsum]
  simp_rw [hrbm]
  exact nonvanishingShift_sum T v

end DBM
end RigorousNN
