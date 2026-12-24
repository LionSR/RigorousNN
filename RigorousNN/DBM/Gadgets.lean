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

/-! ### Exact Representations of Arbitrary Functions -/

/-- Every everywhere-nonzero function `F : (Fin c → Fin 2) → ℂ` is realized
identically by a complex binary RBM with `2 * 2^c` hidden units. -/
theorem exactNonvanishing_rbm {c : ℕ} (F : (Fin c → Fin 2) → ℂ)
    (hF : ∀ v : Fin c → Fin 2, F v ≠ 0) :
    ∃ rbm : BinaryRBM c (2 * 2 ^ c), ∀ v : Fin c → Fin 2, rbm.eval v = F v := by
  let g : (Fin c → Fin 2) → ℂ := fun v => Complex.log (F v)
  let l : List (Finset (Fin c)) := (Finset.univ : Finset (Finset (Fin c))).toList
  have hlen : 2 * l.length = 2 * 2 ^ c := by
    simp [l, Fintype.card_finset]
  rcases spinInteraction_list_rbm (spinWalshCoeff g) l with ⟨srbm, hsrbm⟩
  rw [← hlen]
  refine ⟨spinToBinary srbm, fun v => ?_⟩
  rw [spinToBinary_eval, hsrbm v]
  have hprod :
      (l.map fun S => Complex.exp (spinWalshCoeff g S * ∏ i ∈ S, spinVal (v i))).prod =
      ∏ S : Finset (Fin c), Complex.exp (spinWalshCoeff g S * ∏ i ∈ S, spinVal (v i)) := by
    rw [Finset.prod_eq_multiset_prod, ← Finset.coe_toList Finset.univ, Multiset.map_coe,
      Multiset.prod_coe]
  rw [hprod, ← Complex.exp_sum, spinWalsh_inversion g v, Complex.exp_log (hF v)]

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
