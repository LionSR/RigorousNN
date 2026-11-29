/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
module

public import RigorousNN.Autoregressive.SoftmaxMargin
public import Mathlib.Data.Fin.VecNotation
public import Mathlib.Algebra.BigOperators.Fin

/-!
# Softmax retrieval with a default symbol on an integer grid

A past context supplies a finite set of distinct space-time positions, together
with a sentinel for missing cells. A single four-coordinate dot-product softmax
head reads all coordinates of a one-hot symbol simultaneously. The query contains
the context length and polynomial functions of the requested position. Keys use
only their own coordinates. A fixed two-ReLU map recovers the exact one-hot output.
-/

@[expose] public section

open scoped BigOperators

namespace RigorousNN.Autoregressive.GridRetrieval

/-- Width-four positional query, scaled using the number of past cells. -/
noncomputable def query (n : ℕ) (p : ℤ × ℤ) : Fin 4 → ℝ :=
  let g : ℝ := 3 * (n + 1 : ℕ) + 1
  let t : ℝ := p.1
  let x : ℝ := p.2
  ![g * (1 - 2 * (t^2 + x^2)), g * (4 * t), g * (4 * x), -(2 * g)]

/-- The sentinel at position zero has a zero key. Each subsequent key encodes
the coordinates and squared distance to the origin of one history entry. -/
noncomputable def key {n : ℕ} (pos : Fin n → ℤ × ℤ) (j : Fin (n + 1)) : Fin 4 → ℝ :=
  Fin.cases 0 (fun k =>
    let t : ℝ := (pos k).1
    let x : ℝ := (pos k).2
    ![1, t, x, t^2 + x^2]) j

/-- The unscaled score is one at a match, at most minus one at every other
integer grid point, and zero at the sentinel. -/
def rawScore {n : ℕ} (p : ℤ × ℤ) (pos : Fin n → ℤ × ℤ) : Fin (n + 1) → ℤ :=
  Fin.cases 0 (fun j => 1 - 2 * ((p.1 - (pos j).1)^2 + (p.2 - (pos j).2)^2))

theorem dot_score {n : ℕ} (p : ℤ × ℤ) (pos : Fin n → ℤ × ℤ) (j : Fin (n + 1)) :
    (∑ k, query n p k * key pos j k) =
      (3 * ((n + 1 : ℕ) : ℝ) + 1) * (rawScore p pos j : ℝ) := by
  refine Fin.cases ?_ (fun i => ?_) j
  · simp [key, rawScore]
  · simp [query, key, rawScore, Fin.sum_univ_four]
    ring

private lemma nonmatch_score {n : ℕ} (p : ℤ × ℤ) (pos : Fin n → ℤ × ℤ) {j : Fin n}
    (h : pos j ≠ p) : rawScore p pos j.succ ≤ -1 := by
  have hs : 0 < (p.1 - (pos j).1)^2 + (p.2 - (pos j).2)^2 := by
    by_cases ht : p.1 = (pos j).1
    · have hx : p.2 ≠ (pos j).2 := fun hx => h (Prod.ext ht.symm hx.symm)
      exact add_pos_of_nonneg_of_pos (sq_nonneg _) (sq_pos_of_ne_zero (sub_ne_zero.mpr hx))
    · exact add_pos_of_pos_of_nonneg (sq_pos_of_ne_zero (sub_ne_zero.mpr ht)) (sq_nonneg _)
  simp only [rawScore, Fin.cases_succ]
  omega

/-- A symbol indicator computed solely from dot-product softmax and the two-ReLU
ramp. The sentinel carries the specified default symbol. -/
noncomputable def symbolBit {α : Type*} [DecidableEq α] {n : ℕ} (p : ℤ × ℤ)
    (pos : Fin n → ℤ × ℤ) (value : Fin n → α) (blank a : α) : ℝ :=
  bitRamp (softmaxAverage (fun j => ∑ k, query n p k * key pos j k)
    (fun j => if Fin.cases blank value j = a then 1 else 0))

private lemma symbolBit_winner {α : Type*} [DecidableEq α] {n : ℕ} (p : ℤ × ℤ)
    (pos : Fin n → ℤ × ℤ) (value : Fin n → α) (blank a : α) (w : Fin (n + 1))
    (hgap : ∀ j, j ≠ w → rawScore p pos j + 1 ≤ rawScore p pos w) :
    symbolBit p pos value blank a = if Fin.cases blank value w = a then 1 else 0 := by
  have h := softmax_retrieve_bit w (fun j => (rawScore p pos j : ℝ))
    (fun j => if Fin.cases blank value j = a then (1 : Fin 2) else 0)
    (fun j hj => by exact_mod_cast hgap j hj)
  simpa only [symbolBit, dot_score, apply_ite Fin.val, Nat.cast_ite, Fin.val_one, Fin.val_zero,
    Nat.cast_one, Nat.cast_zero] using h

/-- The softmax read on a present point returns its stored one-hot symbol. -/
theorem symbolBit_hit {α : Type*} [DecidableEq α] {n : ℕ} (p : ℤ × ℤ)
    (pos : Fin n → ℤ × ℤ) (value : Fin n → α) (blank a : α)
    (hinj : Function.Injective pos) (j : Fin n) (hj : pos j = p) :
    symbolBit p pos value blank a = if value j = a then 1 else 0 := by
  have hgap (l : Fin (n + 1)) (hl : l ≠ j.succ) :
      rawScore p pos l + 1 ≤ rawScore p pos j.succ := by
    have hw : rawScore p pos j.succ = 1 := by simp [rawScore, hj]
    rw [hw]
    refine Fin.cases ?_ (fun k h => ?_) l hl
    · simp [rawScore]
    · have hk : pos k ≠ p := fun he => h (congrArg Fin.succ (hinj (he.trans hj.symm)))
      linarith [nonmatch_score p pos hk]
  rw [symbolBit_winner p pos value blank a j.succ hgap]
  by_cases hv : value j = a <;> simp [hv]

/-- The same head returns the sentinel's symbol when a point is missing, including
an empty history. -/
theorem symbolBit_miss {α : Type*} [DecidableEq α] {n : ℕ} (p : ℤ × ℤ)
    (pos : Fin n → ℤ × ℤ) (value : Fin n → α) (blank a : α)
    (hmiss : ∀ j, pos j ≠ p) :
    symbolBit p pos value blank a = if blank = a then 1 else 0 := by
  have hgap (l : Fin (n + 1)) (hl : l ≠ 0) :
      rawScore p pos l + 1 ≤ rawScore p pos 0 := by
    refine Fin.cases ?_ (fun k _ => ?_) l hl
    · simp
    · change rawScore p pos k.succ + 1 ≤ 0
      linarith [nonmatch_score p pos (hmiss k)]
  rw [symbolBit_winner p pos value blank a 0 hgap]
  by_cases hv : blank = a <;> simp [hv]

end RigorousNN.Autoregressive.GridRetrieval
