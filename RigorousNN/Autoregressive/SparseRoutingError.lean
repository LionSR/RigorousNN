/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
module

public import Mathlib.Algebra.BigOperators.Field
public import Mathlib.Analysis.SpecialFunctions.Exp
public import Mathlib.Data.Finset.Card
public import Mathlib.Data.Fintype.BigOperators
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Positivity

/-!
# Sharp error of a sparse attention or expert router

One router row supplies probabilities on a finite bank of values. Conditioning on
a retained subset discards exactly its complementary probability mass in total
variation. A value-coordinate of diameter `D` has sharp error `D` times this mass.
-/

@[expose] public section

namespace RigorousNN.Autoregressive.SparseRouting

open Finset

variable {ι : Type*} [Fintype ι] [DecidableEq ι]

/-- Probability mass of a set of routes. -/
def mass (p : ι → ℝ) (s : Finset ι) : ℝ := ∑ i ∈ s, p i

/-- Router row output for real-valued experts, or one value coordinate. -/
def read (p v : ι → ℝ) : ℝ := ∑ i, p i * v i

/-- Total variation between rows on the same finite index set. -/
noncomputable def variation (p q : ι → ℝ) : ℝ := (∑ i, |p i - q i|) / 2

/-- Renormalize the retained routes; the positive retained mass hypothesis is
supplied in the results below. -/
noncomputable def restrict (p : ι → ℝ) (s : Finset ι) (i : ι) : ℝ :=
  if i ∈ s then p i / mass p s else 0

theorem mass_add_compl (p : ι → ℝ) (s : Finset ι) :
    mass p s + mass p sᶜ = ∑ i, p i := sum_add_sum_compl s p

omit [Fintype ι] [DecidableEq ι] in
private theorem mass_nonneg {p : ι → ℝ} (hp : ∀ i, 0 ≤ p i) (s : Finset ι) :
    0 ≤ mass p s := sum_nonneg (fun i _ => hp i)

theorem restrict_sum (p : ι → ℝ) (s : Finset ι) (hs : 0 < mass p s) :
    ∑ i, restrict p s i = 1 := by
  rw [← sum_add_sum_compl s]
  simp only [restrict, sum_congr rfl (fun i (hi : i ∈ s) => ite_eq_left hi)]
  have hzero : (∑ i ∈ sᶜ, if i ∈ s then p i / mass p s else 0) = 0 :=
    sum_eq_zero fun i hi => ite_eq_right (mem_compl.mp hi)
  rw [hzero, add_zero, ← Finset.sum_div, ← mass, div_self hs.ne']

/-- On any retained set, not just the largest entries, total variation is
exactly the probability mass that was removed. -/
theorem variation_restrict (p : ι → ℝ) (hp : ∀ i, 0 ≤ p i) (hm : ∑ i, p i = 1)
    (s : Finset ι) (hs : 0 < mass p s) :
    variation p (restrict p s) = mass p sᶜ := by
  have ht := mass_add_compl p s
  rw [hm] at ht
  have hsle : mass p s ≤ 1 := by linarith [mass_nonneg hp sᶜ]
  have hret (i) (hi : i ∈ s) :
      |p i - restrict p s i| = p i / mass p s - p i := by
    rw [restrict, ite_eq_left hi, abs_sub_comm, abs_of_nonneg]
    exact sub_nonneg.mpr (le_div_self (hp i) hs hsle)
  have hdrop (i) (hi : i ∈ sᶜ) : |p i - restrict p s i| = p i := by
    rw [restrict, ite_eq_right (mem_compl.mp hi), sub_zero, abs_of_nonneg (hp i)]
  rw [variation, ← sum_add_sum_compl s, sum_congr rfl hret, sum_congr rfl hdrop,
    sum_sub_distrib, ← Finset.sum_div, ← mass, ← mass, div_self hs.ne']
  linarith

omit [DecidableEq ι] in
private theorem twice_read_sub (p q v : ι → ℝ) (hm : ∑ i, p i = ∑ i, q i) (a b : ℝ) :
    2 * (read p v - read q v) = ∑ i, (p i - q i) * (2 * v i - (a + b)) := by
  have point (i : ι) : (p i - q i) * (2 * v i - (a+b)) =
      2 * (p i * v i) - 2 * (q i * v i) - (a+b) * (p i - q i) := by ring
  simp_rw [point]
  simp [read, sum_sub_distrib, ← mul_sum, hm, mul_sub]

omit [DecidableEq ι] in
/-- Total variation gives the *exact* worst-case discrepancy on one
value coordinate in a prescribed interval, including the attaining values. -/
theorem variation_value_error (p q : ι → ℝ) (hm : ∑ i, p i = ∑ i, q i)
    (a b : ℝ) (hab : a ≤ b) :
    (∀ v : ι → ℝ, (∀ i, a ≤ v i ∧ v i ≤ b) →
      |read p v - read q v| ≤ (b - a) * variation p q) ∧
    ∃ v : ι → ℝ, (∀ i, a ≤ v i ∧ v i ≤ b) ∧
      |read p v - read q v| = (b - a) * variation p q := by
  have he := twice_read_sub p q
  constructor
  · intro v hv
    have h := calc
      |2 * (read p v - read q v)| =
          |∑ i, (p i - q i) * (2 * v i - (a + b))| := congrArg abs (he v hm a b)
      _ ≤ ∑ i, |(p i - q i) * (2 * v i - (a + b))| := abs_sum_le_sum_abs _ _
      _ ≤ ∑ i, |p i - q i| * (b - a) := by
        apply sum_le_sum
        intro i _
        rw [abs_mul]
        exact mul_le_mul_of_nonneg_left (abs_le.mpr ⟨by linarith [(hv i).1],
          by linarith [(hv i).2]⟩) (abs_nonneg _)
      _ = (∑ i, |p i - q i|) * (b - a) := (sum_mul ..).symm
    rw [abs_mul, abs_of_pos (by norm_num : (0 : ℝ) < 2)] at h
    unfold variation
    linarith
  · let v (i : ι) := if q i ≤ p i then b else a
    refine ⟨v,fun i => ?_,?_⟩
    · by_cases h : q i ≤ p i <;> simp [v,h,hab]
    · have hterm (i : ι) :
          (p i - q i) * (2 * v i - (a+b)) = |p i - q i| * (b-a) := by
        by_cases h : q i ≤ p i
        · rw [show v i = b from ite_eq_left h, abs_of_nonneg (sub_nonneg.mpr h)]
          ring
        · rw [show v i = a from ite_eq_right h, abs_of_neg (sub_neg.mpr (lt_of_not_ge h))]
          ring
      have hh := he v hm a b
      simp_rw [hterm, ← sum_mul] at hh
      have hn : 0 ≤ (∑ i, |p i - q i|) * (b - a) :=
        mul_nonneg (sum_nonneg fun _ _ => abs_nonneg _) (sub_nonneg.mpr hab)
      rw [abs_of_nonneg (by linarith : 0 ≤ read p v - read q v), variation]
      linarith

/-- A normalized sparse read has sharp scalar error equal to the diameter
times the omitted probability mass. -/
theorem restrict_value_error (p : ι → ℝ) (hp : ∀ i, 0 ≤ p i) (hm : ∑ i, p i = 1)
    (s : Finset ι) (hs : 0 < mass p s) (a b : ℝ) (hab : a ≤ b) :
    (∀ v : ι → ℝ, (∀ i, a ≤ v i ∧ v i ≤ b) →
      |read p v - read (restrict p s) v| ≤ (b - a) * mass p sᶜ) ∧
    ∃ v : ι → ℝ, (∀ i, a ≤ v i ∧ v i ≤ b) ∧
      |read p v - read (restrict p s) v| = (b - a) * mass p sᶜ := by
  simpa only [variation_restrict p hp hm s hs] using
    variation_value_error p (restrict p s) (hm.trans (restrict_sum p s hs).symm) a b hab

/-- Row probabilities obtained by exponentiating logits and normalizing. -/
noncomputable def softRow (z : ι → ℝ) (i : ι) : ℝ :=
  Real.exp (z i) / ∑ j, Real.exp (z j)

omit [DecidableEq ι] in
theorem softRow_sum [Nonempty ι] (z : ι → ℝ) : ∑ i, softRow z i = 1 := by
  have h : 0 < ∑ i, Real.exp (z i) := sum_pos (fun i _ => Real.exp_pos _) univ_nonempty
  simp [softRow, ← Finset.sum_div, h.ne']

omit [DecidableEq ι] in
theorem mass_softRow [Nonempty ι] (z : ι → ℝ) (s : Finset ι) :
    mass (softRow z) s =
      mass (fun i => Real.exp (z i)) s / ∑ i, Real.exp (z i) := by
  simp [mass, softRow, Finset.sum_div]

/-- The ratio bound needs only a certified lower bound on kept exponential
mass and an upper bound on omitted exponential mass. It applies to cached block
bounds as well as to logits that have already been sorted. -/
theorem softmax_mass_certificate [Nonempty ι] (z : ι → ℝ) (s : Finset ι) {A B : ℝ}
    (hA : 0 < A) (hkeep : A ≤ mass (fun i => Real.exp (z i)) s)
    (hdrop : mass (fun i => Real.exp (z i)) sᶜ ≤ B) :
    mass (softRow z) sᶜ ≤ B / (A+B) := by
  let w (i : ι) := Real.exp (z i)
  have hw (i : ι) : 0 ≤ w i := (Real.exp_pos _).le
  have hB : 0 ≤ B := (mass_nonneg hw sᶜ).trans hdrop
  rw [mass_softRow, ← mass_add_compl (fun i => Real.exp (z i)) s]
  apply (div_le_div_iff₀ (add_pos_of_pos_of_nonneg (hA.trans_le hkeep) (mass_nonneg hw sᶜ))
    (add_pos_of_pos_of_nonneg hA hB)).mpr
  have h := mul_le_mul hdrop hkeep hA.le hB
  change mass w sᶜ * (A + B) ≤ B * (mass w s + mass w sᶜ)
  linarith

/-- A score gap across the retained boundary bounds the omitted mass. The
fraction is attained when logits are constant on each of the two blocks. -/
theorem softmax_gap [Nonempty ι] (z : ι → ℝ) (s : Finset ι) (hs : s.Nonempty) (u v : ℝ)
    (hkeep : ∀ i ∈ s, u ≤ z i) (hdrop : ∀ i ∈ sᶜ, z i ≤ v) :
    mass (softRow z) sᶜ ≤
      (sᶜ.card : ℝ) * Real.exp v / (s.card * Real.exp u + sᶜ.card * Real.exp v) := by
  apply softmax_mass_certificate
  · exact mul_pos (by exact_mod_cast hs.card_pos) (Real.exp_pos _)
  · calc
      _ = ∑ _i ∈ s, Real.exp u := by simp
      _ ≤ _ := sum_le_sum fun i hi => Real.exp_le_exp.mpr (hkeep i hi)
  · calc
      _ ≤ ∑ _i ∈ sᶜ, Real.exp v := sum_le_sum fun i hi => Real.exp_le_exp.mpr (hdrop i hi)
      _ = _ := by simp

/-- Two flat blocks attain the gap certificate at every nonempty route count. -/
theorem softmax_gap_attained [Nonempty ι] (s : Finset ι) (u v : ℝ) :
    mass (softRow fun i => if i ∈ s then u else v) sᶜ =
      (sᶜ.card : ℝ) * Real.exp v / (s.card * Real.exp u + sᶜ.card * Real.exp v) := by
  let w (i : ι) := Real.exp (if i ∈ s then u else v)
  have ha : mass w s = (s.card : ℝ) * Real.exp u := by
    unfold mass
    rw [sum_congr rfl (fun i (hi : i ∈ s) => show w i = Real.exp u by simp [w,hi])]
    simp
  have hb : mass w sᶜ = (sᶜ.card : ℝ) * Real.exp v := by
    unfold mass
    rw [sum_congr rfl (fun i (hi : i ∈ sᶜ) =>
      show w i = Real.exp v by simp [w,mem_compl.mp hi])]
    simp
  rw [mass_softRow]
  change mass w sᶜ / (∑ i, w i) = _
  rw [← mass_add_compl w s, ha, hb]

end RigorousNN.Autoregressive.SparseRouting
