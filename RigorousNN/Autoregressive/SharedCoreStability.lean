/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
module

public import RigorousNN.Autoregressive.SharedCoreSharpness
public import Mathlib.Analysis.Normed.Module.Basic
public import Mathlib.Algebra.Order.Archimedean.Basic
public import Mathlib.Algebra.Order.Ring.Pow
public import Mathlib.Tactic

/-! # Uniform prediction from perturbed recurrent cores and the limits of finite data -/

@[expose] public section
namespace RigorousNN.Autoregressive.SharedCore

variable {K A E : Type*} [NormedField K] [NormedAddCommGroup E] [NormedSpace K E]

/-- A parameter perturbation in a common state space gives a uniform,
length-independent hidden-state error under a strict contraction gap. -/
theorem advance_stability (M N : SharedCore K A E) {ρ δ B H : ℝ}
    (hρ : 0 ≤ ρ) (hδ : 0 ≤ δ)
    (hM : ∀ a x, ‖M.transition a x‖ ≤ ρ * ‖x‖)
    (hN : ∀ a x, ‖N.transition a x‖ ≤ ‖x‖)
    (hΔ : ∀ a x, ‖M.transition a x - N.transition a x‖ ≤ δ * ‖x‖)
    (hH : ρ * H + δ * B ≤ H) (w : List A) (x y : E)
    (hxy : ‖x - y‖ ≤ H) (hy : ‖y‖ ≤ B) :
    ‖M.advance w x - N.advance w y‖ ≤ H := by
  induction w generalizing x y with
  | nil => exact hxy
  | cons a w ih =>
    apply ih _ _ ?_ ((hN a y).trans hy)
    calc
      _ ≤ ‖M.transition a x - M.transition a y‖ + ‖M.transition a y - N.transition a y‖ :=
        norm_sub_le_norm_sub_add_norm_sub _ _ _
      _ ≤ ρ * ‖x - y‖ + δ * ‖y‖ := by
        rw [← map_sub]
        exact add_le_add (hM _ _) (hΔ _ _)
      _ ≤ ρ * H + δ * B := add_le_add (mul_le_mul_of_nonneg_left hxy hρ)
        (mul_le_mul_of_nonneg_left hy hδ)
      _ ≤ H := hH

private theorem advance_norm (N : SharedCore K A E)
    (hN : ∀ a x, ‖N.transition a x‖ ≤ ‖x‖) (w : List A) (x : E) :
    ‖N.advance w x‖ ≤ ‖x‖ := by
  induction w generalizing x with
  | nil => rfl
  | cons a w ih => exact (ih (N.transition a x)).trans (hN a x)

/-- Initial-state, update, and readout perturbations in a fixed gauge. The bound
holds simultaneously over every word length and alphabet. -/
theorem score_stability (M N : SharedCore K A E) {ρ δ L η : ℝ}
    (hρ : 0 ≤ ρ) (hρ₁ : ρ < 1) (hδ : 0 ≤ δ) (hL : 0 ≤ L) (hη : 0 ≤ η)
    (hM : ∀ a x, ‖M.transition a x‖ ≤ ρ * ‖x‖)
    (hN : ∀ a x, ‖N.transition a x‖ ≤ ‖x‖)
    (hΔ : ∀ a x, ‖M.transition a x - N.transition a x‖ ≤ δ * ‖x‖)
    (hr : ∀ x, ‖M.readout x‖ ≤ L * ‖x‖)
    (hrΔ : ∀ x, ‖M.readout x - N.readout x‖ ≤ η * ‖x‖) (w : List A) :
    ‖M.score w - N.score w‖ ≤
      L * max ‖M.initial - N.initial‖ (δ * ‖N.initial‖ / (1 - ρ)) + η * ‖N.initial‖ := by
  let H := max ‖M.initial - N.initial‖ (δ * ‖N.initial‖ / (1 - ρ))
  have hbound : δ * ‖N.initial‖ ≤ H * (1 - ρ) :=
    (div_le_iff₀ (by linarith)).mp (le_max_right _ _)
  have hhidden := advance_stability M N hρ hδ hM hN hΔ (H := H)
    (by nlinarith [hbound]) w M.initial N.initial (le_max_left _ _) le_rfl
  calc
    _ ≤ ‖M.readout (M.advance w M.initial) - M.readout (N.advance w N.initial)‖ +
        ‖M.readout (N.advance w N.initial) - N.readout (N.advance w N.initial)‖ :=
      norm_sub_le_norm_sub_add_norm_sub _ _ _
    _ ≤ _ := by
      rw [← map_sub]
      exact add_le_add ((hr _).trans (mul_le_mul_of_nonneg_left hhidden hL))
        ((hrΔ _).trans (mul_le_mul_of_nonneg_left (advance_norm N hN w _) hη))

private theorem slow_rate (n : ℕ) {ε : ℝ} (hε : 0 < ε) :
    ∃ a : ℝ, 0 < a ∧ a < 1 ∧ 1 - ε < a ^ n := by
  let s : ℝ := min (1 / 2) (ε / (n + 1))
  have hs : 0 < s := lt_min (by norm_num) (by positivity)
  have hs₁ : s ≤ 1 / 2 := min_le_left _ _
  have hs₂ : s * (n + 1) ≤ ε := (le_div_iff₀ (by positivity)).mp (min_le_right _ _)
  refine ⟨1 - s, by linarith, by linarith, ?_⟩
  have h := one_add_mul_sub_le_pow (a := 1 - s) (by linarith) n
  nlinarith

/-- No finite observation tolerance or observation horizon guarantees small
all-length prediction error, even for rational unary one-state contractions
with unit initial state and unit readout. -/
theorem noisy_unary_extrapolation (L : ℕ) {δ η : ℝ} (hδ : 0 < δ) (hη : 0 < η) :
    ∃ a b : ℚ, 0 < a ∧ a < b ∧ b < 1 ∧
      (∀ w : List Unit, w.length ≤ L →
        |(diagonalModes (d := 1) (fun _ => (b : ℝ)) (fun _ => 1)).score w -
          (diagonalModes (d := 1) (fun _ => (a : ℝ)) (fun _ => 1)).score w| < δ) ∧
      ∃ w : List Unit, L < w.length ∧ 1 - η <
        (diagonalModes (d := 1) (fun _ => (b : ℝ)) (fun _ => 1)).score w -
          (diagonalModes (d := 1) (fun _ => (a : ℝ)) (fun _ => 1)).score w := by
  obtain ⟨x, hx, hx₁, hxL⟩ := slow_rate L hδ
  obtain ⟨a, hxa, ha₁⟩ := exists_rat_btwn hx₁
  have ha : (0 : ℝ) < a := hx.trans hxa
  obtain ⟨t, ht⟩ := exists_pow_lt_of_lt_one (show 0 < η / 2 by linarith) ha₁
  let k := t + L + 1
  obtain ⟨y, hy, hy₁, hyk⟩ := slow_rate k (show 0 < η / 2 by linarith)
  obtain ⟨b, hb, hb₁⟩ := exists_rat_btwn (max_lt ha₁ hy₁)
  have hab : (a : ℝ) < b := (le_max_left _ _).trans_lt hb
  have hyb : y < (b : ℝ) := (le_max_right _ _).trans_lt hb
  refine ⟨a, b, by exact_mod_cast ha, by exact_mod_cast hab, by exact_mod_cast hb₁, ?_, ?_⟩
  · intro w hw
    simp only [diagonalModes_score, Fin.sum_univ_one, mul_one]
    rw [abs_of_nonneg (sub_nonneg.mpr (pow_le_pow_left₀ ha.le hab.le _))]
    have h₁ := pow_le_one₀ (ha.trans hab).le hb₁.le (n := w.length)
    have h₂ := pow_le_pow_of_le_one ha.le ha₁.le hw
    have h₃ := pow_le_pow_left₀ hx.le hxa.le L
    linarith
  · refine ⟨List.replicate k (), by simp [k], ?_⟩
    simp only [diagonalModes_score, Fin.sum_univ_one, mul_one, List.length_replicate]
    have h₁ := pow_le_pow_of_le_one ha.le ha₁.le (show t ≤ k by dsimp [k]; omega)
    have h₂ := pow_le_pow_left₀ hy.le hyb.le k
    linarith

end RigorousNN.Autoregressive.SharedCore
