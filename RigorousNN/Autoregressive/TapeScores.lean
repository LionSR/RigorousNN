/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
module

public import Mathlib.Data.Fin.VecNotation
public import Mathlib.Algebra.BigOperators.Fin
public import Mathlib.Tactic.Linarith
public import Mathlib.Tactic.Ring

/-!
# A dot-product score for last-write-wins addressing

A list of writes is ordered newest first. Write number `j` has timestamp
`n-j` (the oldest token has timestamp one), which stays unchanged when
a new token is prepended. A permanent zero key is used for the blank.
-/
@[expose] public section

namespace RigorousNN.Autoregressive.AttentionMachine

variable {Γ : Type*}

/-- Four integer query coordinates for address `p` after `n` writes. -/
def tapeQuery (p : ℤ) (n : ℕ) : Fin 4 → ℤ :=
  ![1, 2 * (n + 1 : ℤ) * p, -(n + 1 : ℤ), -(n + 1 : ℤ) * p ^ 2]

/-- A token stores its timestamp, address, squared address and a constant. -/
def tapeKey (time : ℕ) (address : ℤ) : Fin 4 → ℤ := ![(time : ℤ), address, address ^ 2, 1]

/-- Position `h.length` is the blank sentinel. -/
def historyKey (h : List (ℤ × Γ)) (j : Fin (h.length + 1)) : Fin 4 → ℤ :=
  if hj : j.val < h.length then tapeKey (h.length - j.val) h[j.val].1 else 0

/-- Unscaled logit before softmax. -/
def historyScore (p : ℤ) (h : List (ℤ × Γ)) (j : Fin (h.length + 1)) : ℤ :=
  ∑ d, tapeQuery p h.length d * historyKey h j d

theorem historyScore_formula (p : ℤ) (h : List (ℤ × Γ)) (j : Fin (h.length + 1)) :
    historyScore p h j = if hj : j.val < h.length then
      (h.length : ℤ) - j.val - (h.length + 1 : ℤ) * (p - h[j.val].1) ^ 2 else 0 := by
  unfold historyScore historyKey
  split_ifs with hj
  · simp [Fin.sum_univ_succ, tapeQuery, tapeKey, Nat.cast_sub hj.le]
    ring
  · simp

/-- Index of the newest matching write, defaulting to the sentinel. Used only in proofs. -/
def latestIndex (p : ℤ) (h : List (ℤ × Γ)) : Fin (h.length + 1) :=
  ⟨h.findIdx (fun w => p == w.1), Nat.lt_succ_of_le List.findIdx_le_length⟩

theorem historyScore_latest (p : ℤ) (h : List (ℤ × Γ)) :
    historyScore p h (latestIndex p h) = (h.length : ℤ) - (latestIndex p h).val := by
  rw [historyScore_formula]
  split_ifs with hj
  · have hx := List.findIdx_getElem (xs := h) (p := fun w : ℤ × Γ => p == w.1) (w := hj)
    have he : p = h[(latestIndex p h).val].1 := beq_iff_eq.mp hx
    rw [sub_eq_zero.mpr he]
    ring
  · have he : (latestIndex p h).val = h.length := by have := (latestIndex p h).isLt; omega
    simp [he]

/-- A uniform unit gap separates the requested value even when every address misses. -/
theorem historyScore_gap (p : ℤ) (h : List (ℤ × Γ)) (j : Fin (h.length + 1))
    (hne : j ≠ latestIndex p h) :
    historyScore p h j + 1 ≤ historyScore p h (latestIndex p h) := by
  rw [historyScore_latest, historyScore_formula]
  have hw := (latestIndex p h).isLt
  have hval : j.val ≠ (latestIndex p h).val := fun he => hne (Fin.ext he)
  have hj' := j.isLt
  split_ifs with hj
  · by_cases he : p = h[j.val].1
    · have hle : (latestIndex p h).val ≤ j.val := by
        by_contra! hb
        have hf := List.not_of_lt_findIdx (xs := h) (p := fun w => p == w.1) hb
        simp [he] at hf
      rw [sub_eq_zero.mpr he]
      simp only [zero_pow (by decide : 2 ≠ 0), mul_zero, sub_zero]
      omega
    · have hpos : 1 ≤ (p - h[j.val].1) ^ 2 := by
        have := sq_pos_of_ne_zero (sub_ne_zero.mpr he)
        omega
      have hm := mul_le_mul_of_nonneg_left hpos (by positivity : 0 ≤ (h.length + 1 : ℤ))
      omega
  · omega

/-- Every score retains its timestamp modulo the number of candidates. -/
theorem historyScore_residue (p : ℤ) (h : List (ℤ × Γ)) (j : Fin (h.length + 1)) :
    historyScore p h j % (h.length + 1 : ℤ) = (h.length : ℤ) - j.val := by
  rw [historyScore_formula]
  have hlt := j.isLt
  split_ifs with hj
  · rw [sub_eq_add_neg ((h.length : ℤ) - j.val), Int.add_neg_mul_emod_self_left]
    apply Int.emod_eq_of_lt <;> omega
  · have he : j.val = h.length := by omega
    simp [he]

/-- Distinct timestamps give distinct integer logits, even at different addresses. -/
theorem historyScore_injective (p : ℤ) (h : List (ℤ × Γ)) :
    Function.Injective (historyScore p h) := by
  intro i j he
  have hres := congrArg (fun z : ℤ => z % (h.length + 1 : ℤ)) he
  change historyScore p h i % _ = historyScore p h j % _ at hres
  rw [historyScore_residue, historyScore_residue] at hres
  apply Fin.ext
  omega

/-- The value at a candidate index; the sentinel always carries the blank symbol. -/
def historyValue [Inhabited Γ] (h : List (ℤ × Γ)) (j : Fin (h.length + 1)) : Γ :=
  if hj : j.val < h.length then h[j.val].2 else default

end RigorousNN.Autoregressive.AttentionMachine
