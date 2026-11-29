/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
module

public import RigorousNN.Autoregressive.QuantizedGrid
public import RigorousNN.Autoregressive.RobustGrid

/-!
# Stabilized softmax with arbitrary fractional precision

In a rounded read, each exponential is shifted by the maximum logit, scaled by
a positive integer and rounded to the nearest integer before normalization.
The scale may vary between reads. Even the coarsest scale, nearest-integer
rounding, preserves the finite-alphabet grid computation.
-/

@[expose] public section

namespace RigorousNN.Autoregressive.GridRetrieval

/-- Integer units in the numerator at grid spacing `1/s`. -/
noncomputable def nearestExpUnits (s : ℕ) (z : ℝ) : ℤ :=
  ⌊(s : ℝ) * Real.exp z + 1 / 2⌋

/-- Rounding any nonnegative mass to nearest may at most double its weight. -/
theorem floor_add_half_le_twice {x : ℝ} (hx : 0 ≤ x) : (⌊x + 1 / 2⌋ : ℝ) ≤ 2 * x := by
  by_cases h : x < 1 / 2
  · have hfloor : ⌊x + 1 / 2⌋ = 0 := Int.floor_eq_iff.mpr (by push_cast; constructor <;> linarith)
    rw [hfloor]
    push_cast
    linarith
  · linarith [Int.floor_le (x + 1 / 2)]

theorem nearestExpUnits_zero (s : ℕ) : nearestExpUnits s 0 = s := by
  simp only [nearestExpUnits, Real.exp_zero, mul_one]
  exact Int.floor_eq_iff.mpr (by push_cast; constructor <;> linarith)

/-- A sufficiently coarse grid yields an exact zero-one mask even before the
two-ReLU readout. In particular, scales one and sixteen both have this property. -/
theorem nearestExpUnits_of_coarse {s : ℕ} (hs : 2 * (s : ℝ) < Real.exp 36)
    (z : ℤ) (hz : z ≤ 0) :
    nearestExpUnits s (36 * (z : ℝ)) = if z = 0 then (s : ℤ) else 0 := by
  by_cases h : z = 0
  · simp [h, nearestExpUnits_zero]
  · rw [ite_eq_right h]
    have hz' : (z : ℝ) ≤ -1 := by exact_mod_cast (show z ≤ -1 by omega)
    have hsmall : Real.exp (36 * (z : ℝ)) ≤ (Real.exp 36)⁻¹ := by
      rw [← Real.exp_neg]
      exact Real.exp_le_exp.mpr (by linarith)
    have hu : (s : ℝ) * Real.exp (36 * (z : ℝ)) < 1 / 2 := by
      refine (mul_le_mul_of_nonneg_left hsmall (Nat.cast_nonneg s)).trans_lt ?_
      rw [← div_eq_mul_inv, div_lt_iff₀ (Real.exp_pos _)]
      linarith
    apply Int.floor_eq_iff.mpr
    push_cast
    constructor
    · positivity
    · linarith

/-- No fractional bits are needed for the stabilized exponential numerators. -/
theorem nearestIntegerExpUnits (z : ℤ) (hz : z ≤ 0) :
    nearestExpUnits 1 (36 * (z : ℝ)) = if z = 0 then 1 else 0 := by
  apply nearestExpUnits_of_coarse (s := 1) _ z hz
  push_cast
  linarith [Real.add_one_le_exp (36 : ℝ)]

theorem nearestExpUnits_sixteen (z : ℤ) :
    nearestExpUnits 16 (36 * (z : ℝ)) = roundedUnits z := rfl

theorem nearestExpUnits_nonneg (s : ℕ) (z : ℝ) : 0 ≤ nearestExpUnits s z := by
  apply Int.floor_nonneg.mpr
  positivity

/-- Each candidate's exponential uses the max-shifted score. The shared grid
spacing cancels in the normalized average. -/
noncomputable def scaleRoundedAverage {n : ℕ} (s : ℕ) (score value : Fin (n + 1) → ℝ) : ℝ :=
  let m := Finset.univ.sup' Finset.univ_nonempty score
  let wt j := (nearestExpUnits s (score j - m) : ℝ)
  (∑ j, wt j * value j) / ∑ j, wt j

private theorem bit_error_of_mass {n : ℕ} (w : Fin (n + 1)) (wt : Fin (n + 1) → ℝ)
    (bit : Fin (n + 1) → Prop) [DecidablePred bit]
    (hpos : 0 < wt w) (hnn : ∀ j, 0 ≤ wt j)
    (hm : 15 * ∑ j ∈ Finset.univ.erase w, wt j ≤ wt w) :
    |(∑ j, wt j * (if bit j then 1 else 0)) / ∑ j, wt j - (if bit w then 1 else 0)| ≤ 1 / 16 := by
  let term j := wt j * (if bit j then 1 else 0)
  have hterm (j) : 0 ≤ term j ∧ term j ≤ wt j := by
    by_cases h : bit j <;> simp [term, h, hnn]
  have hnum := Finset.add_sum_erase Finset.univ term (Finset.mem_univ w)
  have hden := Finset.add_sum_erase Finset.univ wt (Finset.mem_univ w)
  have ht₁ := Finset.sum_nonneg (s := Finset.univ.erase w) fun j _ => (hterm j).1
  have ht₂ := Finset.sum_le_sum (s := Finset.univ.erase w) fun j _ => (hterm j).2
  have hoff := Finset.sum_nonneg (s := Finset.univ.erase w) fun j _ => hnn j
  have hd : 0 < ∑ j, wt j := by linarith
  change |(∑ j, term j) / ∑ j, wt j - (if bit w then 1 else 0)| ≤ 1 / 16
  by_cases h : bit w
  · have hw : term w = wt w := by simp [term, h]
    rw [ite_eq_left h, abs_le]
    constructor
    · rw [le_sub_iff_add_le, le_div_iff₀ hd]
      linarith
    · rw [sub_le_iff_le_add, div_le_iff₀ hd]
      linarith
  · have hw : term w = 0 := by simp [term, h]
    rw [ite_eq_right h, sub_zero, abs_le]
    constructor
    · rw [le_div_iff₀ hd]
      linarith
    · rw [div_le_iff₀ hd]
      linarith

/-- On a row where the winner outweighs the total competing exponential mass
by a factor of 52, rounding the stabilized weights at any positive integer scale
changes the normalized read of a binary payload by at most one eighth. -/
theorem scaleRoundedAverage_close {n : ℕ} {s : ℕ} (hs : 0 < s) (w : Fin (n + 1))
    (score : Fin (n + 1) → ℝ) (bit : Fin (n + 1) → Prop) [DecidablePred bit]
    (hm : 52 * ∑ j ∈ Finset.univ.erase w, Real.exp (score j) ≤ Real.exp (score w)) :
    |scaleRoundedAverage s score (fun j => if bit j then 1 else 0) -
      softmaxAverage score (fun j => if bit j then 1 else 0)| ≤ 1 / 8 := by
  let e j := Real.exp (score j)
  change 52 * ∑ j ∈ Finset.univ.erase w, e j ≤ e w at hm
  have he (j) : 0 < e j := Real.exp_pos _
  have h0 : 0 ≤ ∑ j ∈ Finset.univ.erase w, e j :=
    Finset.sum_nonneg (fun j _ => (he j).le)
  have hmax : Finset.univ.sup' Finset.univ_nonempty score = score w := by
    refine le_antisymm (Finset.sup'_le _ _ fun j _ => ?_) (Finset.le_sup' _ (Finset.mem_univ w))
    by_cases h : j = w
    · simp [h]
    · have hj : e j ≤ ∑ l ∈ Finset.univ.erase w, e l :=
        Finset.single_le_sum (fun l _ => (he l).le) (Finset.mem_erase_of_ne_of_mem h (by simp))
      exact Real.exp_le_exp.mp (show e j ≤ e w by linarith)
  let wt j := (nearestExpUnits s (score j - score w) : ℝ)
  have hw : wt w = s := by simp [wt, nearestExpUnits_zero]
  have hnn (j) : 0 ≤ wt j := by
    dsimp [wt]
    exact_mod_cast nearestExpUnits_nonneg s (score j - score w)
  have hround (j) : wt j ≤ (2 * (s : ℝ) / e w) * e j := by
    have hu := floor_add_half_le_twice (show 0 ≤ (s : ℝ) * Real.exp (score j - score w) by
      positivity)
    change (⌊(s : ℝ) * Real.exp (score j - score w) + 1 / 2⌋ : ℝ) ≤ _
    apply hu.trans_eq
    rw [Real.exp_sub]
    dsimp [e]
    ring
  have hsum : ∑ j ∈ Finset.univ.erase w, wt j ≤
      (2 * (s : ℝ) / e w) * (∑ j ∈ Finset.univ.erase w, e j) := by
    rw [Finset.mul_sum]
    exact Finset.sum_le_sum (fun j _ => hround j)
  have htail : 26 * ∑ j ∈ Finset.univ.erase w, wt j ≤ s := by
    have hm' := mul_le_mul_of_nonneg_left hm (show 0 ≤ (s : ℝ) by positivity)
    have he' := (div_le_iff₀ (he w)).mpr hm'
    calc
      _ ≤ 26 * ((2 * (s : ℝ) / e w) * ∑ j ∈ Finset.univ.erase w, e j) := by gcongr
      _ = ((s : ℝ) * (52 * ∑ j ∈ Finset.univ.erase w, e j)) / e w := by ring
      _ ≤ _ := he'
  have hr := bit_error_of_mass w wt bit (hw ▸ by exact_mod_cast hs) hnn (by
    rw [hw]
    linarith [Finset.sum_nonneg (s := Finset.univ.erase w) (fun j _ => hnn j)])
  have he' := bit_error_of_mass w e bit (he w) (fun j => (he j).le) (by linarith)
  unfold scaleRoundedAverage softmaxAverage
  rw [hmax]
  change |(∑ j, wt j * _) / ∑ j, wt j - (∑ j, e j * _) / ∑ j, e j| ≤ _
  rw [abs_le] at hr he' ⊢
  constructor <;> linarith [hr.1, hr.2, he'.1, he'.2]

end RigorousNN.Autoregressive.GridRetrieval

namespace RigorousNN.Autoregressive.GridTransformer

open GridSchedule GridRetrieval

/-- A positive scale can be chosen independently for every history and queried
coordinate. All candidates for that read use the same scale. -/
noncomputable def scaleRoundedReads {A : Type*} [DecidableEq A] {w : ℕ} (hw : 0 < w)
    (blank : A) (scale : {k : ℕ} → (Fin k → A) → ℤ × ℤ → ℕ+) :
    ApproximateReads A w hw blank where
  logit := fun {k} _ p j => 36 * (rawScore p (fun i : Fin k => (atSlot hw i.val).point) j : ℝ)
  read := fun {k} letters p a =>
    scaleRoundedAverage (scale letters p).val
      (fun j => 36 * (rawScore p (fun i : Fin k => (atSlot hw i.val).point) j : ℝ))
      (fun j => if Fin.cases blank letters j = a then 1 else 0)
  logit_error := by
    intros
    simp [fixed_dot_score]
  read_error := by
    intro k letters p a
    let pos := fun i : Fin k => (atSlot hw i.val).point
    have hinj : Function.Injective pos := (position_injective hw).comp Fin.val_injective
    let symbol j := Fin.cases blank letters j = a
    by_cases hex : ∃ j, pos j = p
    · obtain ⟨j, hj⟩ := hex
      exact scaleRoundedAverage_close (scale letters p).property j.succ _ symbol
        (fixed_mass_hit p pos hinj j hj)
    · have hmiss j : pos j ≠ p := fun hj => hex ⟨j, hj⟩
      exact scaleRoundedAverage_close (scale letters p).property 0 _ symbol
        (fixed_mass_miss p pos hinj hmiss)

/-- Any sequence of positive rounding scales, including nearest-integer
rounding throughout, generates exactly the ordinary three-head stream. -/
theorem scaleRoundedGenerate_eq {A : Type*} [Fintype A] [Inhabited A] [DecidableEq A]
    {w : ℕ} (hw : 0 < w) (rule : A → A → A → A) (blank : A)
    (scale : {k : ℕ} → (Fin k → A) → ℤ × ℤ → ℕ+) (lastRow : ℕ) (prompt : Site w → A) :
    approximateGenerate (scaleRoundedReads hw blank scale) rule lastRow prompt =
      generate hw rule blank lastRow prompt :=
  approximateGenerate_eq _ _ _ _

/-- The rounded decoder and the Turing machine agree as partial word functions.
Only the exponential numerators are rounded. Score precision and the number of
past tokens may grow without bound. -/
theorem scaleRounded_grid_eval_eq {Γ Λ : Type*} [Inhabited Γ] [Inhabited Λ]
    [Fintype Γ] [Fintype Λ] [DecidableEq Γ] [DecidableEq Λ]
    (scale : {k : ℕ} → (Fin k → CellularMachine.Cell Γ Λ) → ℤ × ℤ → ℕ+)
    (M : Turing.TM0.Machine Γ Λ) (word : List Γ) :
    approximateGridEval
      (scaleRoundedReads (w := 1) (by decide) CellularMachine.blank scale) M word =
      Turing.TM0.eval M word :=
  approximate_grid_eval_eq _ M word

end RigorousNN.Autoregressive.GridTransformer
