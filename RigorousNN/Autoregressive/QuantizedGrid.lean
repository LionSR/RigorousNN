/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
module

public import RigorousNN.Autoregressive.UniversalGrid
import Mathlib.Algebra.Order.Floor.Ring

/-! # Fixed fractional precision for the discrete grid decoder

After subtracting the maximum logit, round each exponential to the nearest
multiple of 1/16 before summing and dividing. On the integer score lattice
of this decoder, each such weight has an exact, executable integer formula.
The positional integer part still expands with sequence length.
-/

@[expose] public section

namespace RigorousNN.Autoregressive.GridRetrieval

/-- Exponentiation followed by rounding to nearest, in units of 1/16. The
argument is the difference of two unscaled integral position scores. -/
noncomputable def roundedUnits (z : ℤ) : ℤ :=
  ⌊16 * Real.exp (36 * (z : ℝ)) + 1 / 2⌋

/-- Computational form of the stabilized rounded exponential on the grid. -/
def weightUnits (z : ℤ) : ℤ := if z = 0 then 16 else 0

theorem roundedUnits_eq (z : ℤ) (hz : z ≤ 0) : roundedUnits z = weightUnits z := by
  by_cases he : z = 0
  · subst z
    norm_num [roundedUnits, weightUnits]
  · have hz' : (z : ℝ) ≤ -1 := by exact_mod_cast (show z ≤ -1 by omega)
    have he₁ : Real.exp (36 * (z : ℝ)) ≤ (Real.exp 36)⁻¹ := by
      rw [← Real.exp_neg]
      exact Real.exp_le_exp.mpr (by linarith)
    have he₂ : (Real.exp 36)⁻¹ ≤ (1 / 37 : ℝ) := by
      rw [← one_div]
      exact one_div_le_one_div_of_le (by norm_num) (by linarith [Real.add_one_le_exp (36 : ℝ)])
    simp only [weightUnits, ite_eq_right he, roundedUnits]
    apply Int.floor_eq_iff.mpr
    push_cast
    constructor
    · positivity
    · linarith [he₁.trans he₂]

/-- Stable softmax with integer numerators, one rounding per exponential, and
a final exact rational division. The sentinel guarantees a nonempty domain. -/
def roundedAverage {n : ℕ} (score : Fin (n + 1) → ℤ) (value : Fin (n + 1) → ℚ) : ℚ :=
  let s := Finset.univ.sup' Finset.univ_nonempty score
  let units j := (weightUnits (score j - s) : ℚ)
  (∑ j, units j * value j) / ∑ j, units j

/-- The integer evaluation is exactly the normalized average obtained by
rounding every shifted exponential to four fractional bits. -/
theorem roundedAverage_spec {n : ℕ} (score : Fin (n + 1) → ℤ) (value : Fin (n + 1) → ℚ) :
    let s := Finset.univ.sup' Finset.univ_nonempty score
    let units j := (roundedUnits (score j - s) : ℚ)
    roundedAverage score value = (∑ j, units j * value j) / ∑ j, units j := by
  have h (j : Fin (n + 1)) := roundedUnits_eq (score j - _)
    (sub_nonpos.mpr (Finset.le_sup' score (Finset.mem_univ j)))
  simp only [roundedAverage, h]

theorem roundedAverage_winner {n : ℕ} (score : Fin (n + 1) → ℤ)
    (value : Fin (n + 1) → ℚ) (w : Fin (n + 1))
    (hw : ∀ j, j ≠ w → score j < score w) : roundedAverage score value = value w := by
  have hm : Finset.univ.sup' Finset.univ_nonempty score = score w := by
    refine le_antisymm (Finset.sup'_le Finset.univ_nonempty score fun j _ => ?_)
      (Finset.le_sup' _ (Finset.mem_univ w))
    by_cases h : j = w
    · simp [h]
    · exact (hw j h).le
  have wt (j : Fin (n + 1)) : weightUnits (score j - score w) = if j = w then 16 else 0 := by
    by_cases h : j = w
    · simp [h, weightUnits]
    · simp [weightUnits, h, sub_ne_zero.mpr (hw j h).ne]
  simp [roundedAverage, hm, wt, ite_mul]

private theorem rawScore_lt_zero_of_ne {n : ℕ} (p : ℤ × ℤ) (pos : Fin n → ℤ × ℤ)
    (j : Fin n) (hj : pos j ≠ p) : rawScore p pos j.succ < 0 := by
  have hd : 0 < (p.1 - (pos j).1)^2 + (p.2 - (pos j).2)^2 := by
    by_cases he : p.1 = (pos j).1
    · have hf : p.2 ≠ (pos j).2 := fun e => hj (Prod.ext he.symm e.symm)
      exact add_pos_of_nonneg_of_pos (sq_nonneg _) (sq_pos_of_ne_zero (sub_ne_zero.mpr hf))
    · exact add_pos_of_pos_of_nonneg (sq_pos_of_ne_zero (sub_ne_zero.mpr he)) (sq_nonneg _)
  simp only [rawScore, Fin.cases_succ]
  omega

/-- The ordinary softmax/ReLU and stabilized four-fractional-bit softmax return
the same symbol bits, even on arbitrarily long injective grid histories. -/
theorem roundedAverage_eq_bit {α : Type*} [DecidableEq α] {n : ℕ} (p : ℤ × ℤ)
    (pos : Fin n → ℤ × ℤ) (value : Fin n → α) (blank a : α) (hinj : Function.Injective pos) :
    (roundedAverage (rawScore p pos) (fun j => if Fin.cases blank value j = a then 1 else 0) : ℝ)
      = fixedSymbolBit p pos value blank a := by
  by_cases hex : ∃ j, pos j = p
  · obtain ⟨w, hw⟩ := hex
    rw [fixedSymbolBit_hit p pos value blank a hinj w hw, roundedAverage_winner _ _ w.succ]
    · by_cases h : value w = a <;> simp [h]
    · intro j
      refine Fin.cases (by simp [rawScore, hw]) (fun i hi => ?_) j
      have hne : pos i ≠ p := fun he => hi (congrArg Fin.succ (hinj (he.trans hw.symm)))
      have hneg := rawScore_lt_zero_of_ne p pos i hne
      simpa [rawScore, hw] using hneg.trans_le (by norm_num : (0 : ℤ) ≤ 1)
  · have hmiss (j : Fin n) := fun he => hex ⟨j, he⟩
    rw [fixedSymbolBit_miss p pos value blank a hinj hmiss, roundedAverage_winner _ _ 0]
    · by_cases h : blank = a <;> simp [h]
    · intro j
      refine Fin.cases (by simp) (fun i _ => ?_) j
      exact rawScore_lt_zero_of_ne p pos i (hmiss i)

end RigorousNN.Autoregressive.GridRetrieval

namespace RigorousNN.Autoregressive.GridTransformer

open GridSchedule GridRetrieval

variable {A : Type*} [DecidableEq A] [Inhabited A]

/-- Rational gate for the current step. All finite choices of symbols are
supplied explicitly, so the numerical step executes with natural, integer and
rational arithmetic. -/
def roundedNext {w k : ℕ} (hw : 0 < w) (alphabet : List A) (rule : A → A → A → A)
    (blank : A) (letters : Fin k → A) (t : ℕ) (x : ℤ) : A :=
  let read (y : ℤ) (a : A) := roundedAverage
    (rawScore ((t : ℤ), y) (fun j => (atSlot hw j.val).point))
    (fun j => if Fin.cases blank letters j = a then 1 else 0)
  let logit (a : A) := (alphabet.map fun u => (alphabet.map fun v => (alphabet.map fun z =>
    if rule u v z = a then max (read (x - 1) u + read x v + read (x + 1) z - 2) 0
    else 0).sum).sum).sum
  (alphabet.find? (fun a => decide ((1 / 2 : ℚ) < logit a))).getD default

/-- For the fixed enumeration used by the ordinary model, the replicated
rational ReLU table selects exactly the same token on every finite history. -/
theorem roundedNext_eq [Fintype A] {w k : ℕ} (hw : 0 < w) (rule : A → A → A → A)
    (blank : A) (letters : Fin k → A) (t : ℕ) (x : ℤ) :
    roundedNext hw Finset.univ.toList rule blank letters t x =
      nextLetter hw rule blank letters t x := by
  let read (y : ℤ) (a : A) := roundedAverage
    (rawScore ((t : ℤ), y) (fun j => (atSlot hw j.val).point))
    (fun j => if Fin.cases blank letters j = a then 1 else 0)
  have hr (y : ℤ) (a : A) : (read y a : ℝ) = readBits hw letters blank t y a :=
    roundedAverage_eq_bit _ _ _ _ _ ((position_injective hw).comp Fin.val_injective)
  unfold roundedNext nextLetter AttentionMachine.decodeSymbol
  dsimp only
  apply congrArg (fun p : A → Bool => (Finset.univ.toList.find? p).getD default)
  funext a
  let F (u v z : A) : ℚ := if rule u v z = a then
    max (read (x - 1) u + read x v + read (x + 1) z - 2) 0 else 0
  change decide ((1 / 2 : ℚ) < (Finset.univ.toList.map fun u =>
    (Finset.univ.toList.map fun v => (Finset.univ.toList.map fun z => F u v z).sum).sum).sum)
    = decide _
  simp only [Finset.sum_map_toList]
  congr 1
  rw [← Rat.cast_lt (K := ℝ)]
  push_cast
  simp [ruleLogit, F, apply_ite (fun z : ℚ => (z : ℝ)), hr]

/-- Roll out the rounded decoder over an ordinary list of finite token symbols. -/
def roundedGenerate {w : ℕ} (hw : 0 < w) (alphabet : List A) (rule : A → A → A → A)
    (blank : A) (lastRow : ℕ) (prompt : Site w → A) (k : ℕ) : A :=
  let s := atSlot hw k
  if s.row ≤ lastRow then prompt s
  else roundedNext hw alphabet rule blank
      (fun j : Fin k => roundedGenerate hw alphabet rule blank lastRow prompt j.val)
      (s.row - 1) s.point.2
termination_by k

/-- Every generated token agrees at every length, so the rounded decoder has
the same halting domain and output tape under the same readout convention. -/
theorem roundedGenerate_eq [Fintype A] {w : ℕ} (hw : 0 < w) (rule : A → A → A → A)
    (blank : A) (lastRow : ℕ) (prompt : Site w → A) (k : ℕ) :
    roundedGenerate hw Finset.univ.toList rule blank lastRow prompt k =
      generate hw rule blank lastRow prompt k := by
  induction k using Nat.strong_induction_on with
  | h k ih =>
    rw [roundedGenerate, generate]
    split
    · rfl
    · rw [roundedNext_eq]
      congr 1
      funext j
      exact ih j.val j.isLt

end RigorousNN.Autoregressive.GridTransformer
