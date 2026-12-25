/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
module

public import RigorousNN.Autoregressive.FinitePromptFeedback
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Positivity

/-!
# Precision of a bounded stack register

An exact denominator for a length-`m` register is `3 * 4^m`. For Boolean
words sharing a length-`n` prefix, the last-bit alternatives differ by exactly
`1/(2*4^n)` in the informative register channels. Their midpoint defeats every
decoder required to tolerate coordinate errors as large as `1/(4*4^n)`.
-/

@[expose] public section

namespace RigorousNN.Autoregressive.RationalStacks

variable {Γ : Type*} [Inhabited Γ] [DecidableEq Γ]

/-- Every scalar register for a finite word lies on an explicit rational grid.
This also applies to a half-tape with this finite representative. -/
theorem listCode_grid (u : Γ) (w : List Γ) :
    ∃ k : ℕ, listCode u w = (k : ℚ) / (3 * 4 ^ w.length) ∧ k ≤ 3 * 4 ^ w.length := by
  suffices h : ∃ k : ℕ, listCode u w = (k : ℚ) / (3 * 4 ^ w.length) by
    obtain ⟨k, hk⟩ := h
    refine ⟨k,hk,?_⟩
    have hb := (stackCode_bounds (Turing.ListBlank.mk w) u).2
    change listCode u w ≤ 1 at hb
    rw [hk, div_le_one (by positivity)] at hb
    exact_mod_cast hb
  induction w with
  | nil => by_cases hu : default = u
           · exact ⟨2, by simp [listCode, bit, hu]⟩
           · exact ⟨0, by simp [listCode, bit, hu]⟩
  | cons a w ih =>
    obtain ⟨k,hk⟩ := ih
    by_cases ha : a = u
    · refine ⟨6 * 4 ^ w.length + k, ?_⟩
      simp [listCode, bit, ha, hk, pow_succ]
      field_simp
      ring
    · refine ⟨k, ?_⟩
      simp [listCode, bit, ha, hk, pow_succ, div_div, mul_assoc]

/-- Prefixing a common word attenuates every stack-coordinate difference by
exactly four per symbol. -/
theorem listCode_append_sub (u : Γ) (p a b : List Γ) :
    listCode u (p ++ a) - listCode u (p ++ b) =
      (listCode u a - listCode u b) / 4 ^ p.length := by
  induction p with
  | nil => simp
  | cons z p ih =>
    simp only [List.cons_append, listCode, List.length_cons, pow_succ]
    rw [show (2 * bit z u + listCode u (p ++ a)) / 4 -
      (2 * bit z u + listCode u (p ++ b)) / 4 =
      (listCode u (p ++ a) - listCode u (p ++ b)) / 4 by ring, ih, div_div]

/-- On both Boolean channels, the last-bit difference has this magnitude. -/
theorem last_bit_gap (u : Bool) (p : List Bool) :
    |listCode u (p ++ [true]) - listCode u (p ++ [false])| =
      1 / (2 * 4 ^ p.length) := by
  rw [listCode_append_sub, abs_div, abs_of_pos (by positivity : (0 : ℚ) < 4 ^ p.length)]
  have hc : |listCode u [true] - listCode u [false]| = (1 / 2 : ℚ) := by
    have hblank : (default : Bool) = false := rfl
    cases u <;> norm_num [listCode, bit, hblank]
  rw [hc, div_div]

end RigorousNN.Autoregressive.RationalStacks

namespace RigorousNN.Autoregressive.GeometricFeedback

open RationalStacks

variable {Λ : Type*} [DecidableEq Λ]

/-- The two actual geometric-softmax prompt reads differ by exactly the last-bit gap
in both right-stack coordinates and agree in the others. -/
theorem finitePrompt_last_gap (p : List Bool) (i : Register Bool (Option Λ)) :
    |(finitePrompt (p ++ [true])).context i - (finitePrompt (p ++ [false])).context i| =
      if ∃ a, i = .right a then 1 / (2 * 4 ^ p.length) else 0 := by
  rw [finitePrompt_context, finitePrompt_context]
  cases i with
  | state q | head a | left a =>
    simp [encode, inputConfig]
  | right a =>
    rw [ite_eq_left ⟨a, rfl⟩]
    change |(listCode a (p ++ [true]) : ℝ) - (listCode a (p ++ [false]) : ℝ)| = _
    rw [← Rat.cast_sub, ← Rat.cast_abs, last_bit_gap]
    push_cast
    rfl

/-- For arbitrary deterministic decoding of the prompt context, a closed
coordinate-noise ball with this radius already confuses the final bit. -/
theorem finitePrompt_last_bit_noise (p : List Bool)
    (D : (Register Bool (Option Λ) → ℝ) → Bool) :
    ¬ ∀ (b : Bool) (y : Register Bool (Option Λ) → ℝ),
      (∀ i, |y i - (finitePrompt (p ++ [b])).context i| ≤ 1 / (4 * 4 ^ p.length)) →
      D y = b := by
  intro h
  let v (b : Bool) := (finitePrompt (Λ := Λ) (p ++ [b])).context
  let mid (i : Register Bool (Option Λ)) := (v true i + v false i) / 2
  have near (b : Bool) (i : Register Bool (Option Λ)) :
      |mid i - v b i| ≤ 1 / (4 * 4 ^ p.length) := by
    have hg := abs_le.mp ((finitePrompt_last_gap (Λ := Λ) p i).trans_le
      (show _ ≤ (1 : ℝ) / (2 * 4 ^ p.length) by
        split_ifs
        · exact le_rfl
        · positivity))
    change -(1 / (2 * 4 ^ p.length)) ≤ v true i - v false i ∧
      v true i - v false i ≤ 1 / (2 * 4 ^ p.length) at hg
    have hd : (1 : ℝ) / (2 * 4 ^ p.length) = 2 * (1 / (4 * 4 ^ p.length)) := by
      field_simp
      ring
    rw [hd] at hg
    unfold mid
    cases b <;> apply abs_le.mpr <;> constructor <;> linarith [hg.1,hg.2]
  have hf := h false mid (near false)
  have ht := h true mid (near true)
  simp [hf] at ht

end RigorousNN.Autoregressive.GeometricFeedback
