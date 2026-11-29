/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
module

public import RigorousNN.Autoregressive.MotionHistory
import Mathlib.Tactic.FinCases
import Mathlib.Tactic.Linarith

/-!
# Integer dynamic range in the finite-token simulation

The largest query coordinates and scaled logits grow at most cubically in the
number of previous tokens. This gives a logarithmic integer word size. The
simulation evaluates the exponential and normalization over the reals.
-/

@[expose] public section

namespace RigorousNN.Autoregressive.AttentionMachine

open Turing

variable {Γ : Type*}

/-- Each token moves at most one tape cell. -/
theorem abs_cursor_le_length (h : List (MotionToken Γ)) : |cursor h| ≤ h.length := by
  induction h with
  | nil => rfl
  | cons t h ih =>
    have hδ : |displacement t.motion| ≤ 1 := by
      cases t.motion with
      | none => decide
      | some d => cases d <;> decide
    rw [cursor_cons]
    exact (abs_add_le ..).trans (by simp only [List.length_cons, Nat.cast_add_one]; omega)

private lemma abs_le_square_of_small {p n : ℤ} (h : |p| ≤ n) : 0 ≤ n ∧ p^2 ≤ n^2 := by
  refine ⟨(abs_nonneg p).trans h, ?_⟩
  simpa [sq_abs] using pow_le_pow_left₀ (abs_nonneg p) h 2

/-- All four integer query coordinates fit a cubic bound. -/
theorem hybridQuery_abs_le (h : List (MotionToken Γ)) (k : Fin 4) :
    |hybridQuery (motions h) k| ≤ 2 * ((h.length : ℤ) + 1)^3 := by
  let n := (h.length : ℤ)
  have hn : 0 ≤ n := by dsimp [n]; positivity
  have hp := abs_cursor_le_length h
  change |cursor h| ≤ n at hp
  have hp₂ := (abs_le_square_of_small hp).2
  have hcn : 0 ≤ n + 1 := by omega
  have hc : n * (n+1) ≤ (n+1)^3 := by nlinarith [mul_nonneg hn (sq_nonneg n), sq_nonneg n]
  have hc₂ : (n+1)*n^2 ≤ (n+1)^3 := by nlinarith [sq_nonneg n]
  have hcp := mul_le_mul_of_nonneg_left hp hcn
  have hcp₂ := mul_le_mul_of_nonneg_left hp₂ hcn
  rw [hybridQuery_eq]
  have hl : (motions h).length = h.length := by simp [motions]
  rw [hl]
  change |tapeQuery (cursor h) h.length k| ≤ 2 * (n + 1)^3
  have hsmall : n + 1 ≤ (n + 1)^3 := by nlinarith [mul_nonneg hn (sq_nonneg n), sq_nonneg n]
  fin_cases k
  · change |(1 : ℤ)| ≤ _
    rw [abs_one]; omega
  · change |2 * (n + 1) * cursor h| ≤ _
    rw [abs_mul, abs_mul, abs_of_nonneg hcn, abs_of_nonneg (by decide : (0 : ℤ) ≤ 2)]
    nlinarith
  · change |-(n + 1)| ≤ _
    rw [abs_neg, abs_of_nonneg hcn]; omega
  · change |-(n + 1) * (cursor h)^2| ≤ _
    rw [abs_mul, abs_neg, abs_of_nonneg hcn, abs_of_nonneg (sq_nonneg _)]
    omega

/-- The four coordinates in each key, including the blank sentinel, fit a quadratic bound. -/
theorem motionKey_abs_le (h : List (MotionToken Γ)) (j : Fin (h.length + 1)) (k : Fin 4) :
    |motionKey h j k| ≤ ((h.length : ℤ) + 1)^2 := by
  let t := h.drop (j.val + 1)
  have hlen : (motions t).length + 1 ≤ h.length + 1 := by simp [t, motions]
  have hp : |cursor t| ≤ h.length :=
    (abs_cursor_le_length t).trans (by exact_mod_cast (show t.length ≤ h.length by simp [t]))
  have hp₂ := (abs_le_square_of_small hp).2
  by_cases hj : j.val < h.length
  · rw [motionKey, ite_eq_left hj, hybridKey_eq]
    change |tapeKey ((motions t).length + 1) (cursor t) k| ≤ _
    have ht : ((motions t).length : ℤ) + 1 ≤ h.length + 1 := by exact_mod_cast hlen
    have hn : (0 : ℤ) ≤ h.length := by positivity
    have ht₀ : (0 : ℤ) ≤ (motions t).length + 1 := by positivity
    fin_cases k
    · change |(((motions t).length + 1 : ℕ) : ℤ)| ≤ _
      rw [Nat.cast_add_one, abs_of_nonneg ht₀]
      nlinarith [sq_nonneg (h.length : ℤ)]
    · change |cursor t| ≤ _
      nlinarith [sq_nonneg (h.length : ℤ)]
    · change |(cursor t)^2| ≤ _
      rw [abs_of_nonneg (sq_nonneg _)]
      nlinarith
    · change |(1 : ℤ)| ≤ _
      rw [abs_one]
      nlinarith [sq_nonneg (h.length : ℤ)]
  · simp [motionKey, hj, sq_nonneg]

/-- The integer scalar score, including the fixed gain of three, fits a cubic
bound at every position. -/
theorem hybrid_scaled_score_abs_le (h : List (MotionToken Γ)) (j : Fin (h.length + 1)) :
    |3 * ∑ d, hybridQuery (motions h) d * motionKey h j d| ≤ 15 * ((h.length : ℤ)+1)^3 := by
  let n := (h.length : ℤ)
  let t := h.drop (j.val+1)
  have hn : 0 ≤ n := by dsimp [n]; positivity
  have hl : (motions h).length = h.length := by simp [motions]
  have hc : 0 ≤ n+1 := by omega
  have ht : ((motions t).length : ℤ) + 1 ≤ n+1 := by simp [n, t, motions]
  have hp : |cursor h| ≤ n := abs_cursor_le_length h
  have hs : |cursor t| ≤ n := (abs_cursor_le_length t).trans (by
    dsimp [n]
    exact_mod_cast (show t.length ≤ h.length by simp [t]))
  have hd : |cursor h - cursor t| ≤ 2*n := (abs_sub ..).trans (by omega)
  have hd₂ := (abs_le_square_of_small hd).2
  by_cases hj : j.val < h.length
  · rw [hybridQuery_eq, hl, motionKey, ite_eq_left hj, hybridKey_eq]
    have form : (∑ d, tapeQuery (cursor h) h.length d * tapeKey ((motions t).length+1) (cursor t) d)
        = ((motions t).length : ℤ) + 1 - (n+1) * (cursor h - cursor t)^2 := by
      simp [tapeQuery, tapeKey, Fin.sum_univ_succ, n]
      ring
    change |3 * (∑ d, tapeQuery (cursor h) h.length d *
      tapeKey ((motions t).length + 1) (cursor t) d)| ≤ _
    rw [form, abs_mul, abs_of_nonneg (by decide : (0 : ℤ) ≤ 3)]
    have hbig := mul_le_mul_of_nonneg_left hd₂ hc
    have ht₀ : (0 : ℤ) ≤ (motions t).length + 1 := by positivity
    have hbound := abs_sub (((motions t).length : ℤ)+1) ((n+1)*(cursor h - cursor t)^2)
    rw [abs_of_nonneg ht₀, abs_of_nonneg (mul_nonneg hc (sq_nonneg _))] at hbound
    change _ ≤ 15 * (n+1)^3
    nlinarith [sq_nonneg n, mul_nonneg hn (sq_nonneg n)]
  · simp [motionKey, hj, pow_nonneg (show (0 : ℤ) ≤ h.length + 1 by positivity)]

/-- For at most `2 ^ b-1` prior tokens, `3 * b + 4` magnitude bits plus a sign
suffice for the scaled scores. -/
theorem hybrid_scaled_score_bits (h : List (MotionToken Γ)) (j : Fin (h.length + 1)) (b : ℕ)
    (ht : h.length + 1 ≤ 2 ^ b) :
    |3 * ∑ d, hybridQuery (motions h) d * motionKey h j d| < 2 ^ (3 * b + 4) := by
  have ht' : (h.length : ℤ) + 1 ≤ 2 ^ b := by exact_mod_cast ht
  have hpow := pow_le_pow_left₀ (by positivity) ht' 3
  apply lt_of_le_of_lt (hybrid_scaled_score_abs_le h j)
  rw [pow_add, Nat.mul_comm 3 b, pow_mul]
  norm_num
  nlinarith [(show (0 : ℤ) < (2 ^ b : ℤ)^3 by positivity)]

end RigorousNN.Autoregressive.AttentionMachine
