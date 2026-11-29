/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
module

public import Mathlib.Analysis.SpecialFunctions.Trigonometric.Bounds
public import Mathlib.Algebra.BigOperators.Fin
public import Mathlib.Data.List.OfFn
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-!
# Global error for binary autoregressive conditional angles

A binary probability is represented by the amplitudes (cos θ, sin θ).
Pointwise first-quadrant angle error ε gives squared wavefunction error
at most nε² over every word of length n.
-/

@[expose] public section

namespace RigorousNN.Autoregressive.Streaming

abbrev Bit := Fin 2
abbrev Prefix := List Bit

/-- Angular parameterization of a normalized binary conditional. -/
noncomputable def angleEntry (θ : ℝ) (b : Bit) : ℝ :=
  if b = 0 then Real.cos θ else Real.sin θ

theorem angleEntry_nonneg {θ : ℝ} (hθ : 0 ≤ θ ∧ θ ≤ Real.pi / 2) (b : Bit) :
    0 ≤ angleEntry θ b := by
  unfold angleEntry
  split
  · exact Real.cos_nonneg_of_mem_Icc ⟨by linarith [Real.pi_pos, hθ.1], hθ.2⟩
  · exact Real.sin_nonneg_of_nonneg_of_le_pi hθ.1 (hθ.2.trans (by linarith [Real.pi_pos]))

theorem angleEntry_inner (α β : ℝ) :
    ∑ b : Bit, angleEntry α b * angleEntry β b = Real.cos (α - β) := by
  simp [Fin.sum_univ_two, angleEntry, Real.cos_sub]

/-- The prefix is newest first, and the remaining output word is in generation order. -/
noncomputable def anglePath (θ : Prefix → ℝ) (p : Prefix) : List Bit → ℝ
  | [] => 1
  | b :: w => angleEntry (θ p) b * anglePath θ (b :: p) w

noncomputable def angleState (θ : Prefix → ℝ) (n : ℕ) (v : Fin n → Bit) : ℂ :=
  anglePath θ [] (List.ofFn v)

private theorem sum_head_tail {n : ℕ} (f : (Fin (n + 1) → Bit) → ℝ) :
    ∑ v, f v = ∑ b, ∑ w, f (Fin.cons b w) := by
  calc
    _ = ∑ z : Bit × (Fin n → Bit), f (Fin.cons z.1 z.2) :=
      ((Fin.consEquiv (fun _ : Fin (n + 1) => Bit)).sum_comp f).symm
    _ = _ := Fintype.sum_prod_type _

/-- Direct squared normalization at every node of the autoregressive tree. -/
theorem anglePath_normalized (θ : Prefix → ℝ) (p : Prefix) (n : ℕ) :
    ∑ v : Fin n → Bit, anglePath θ p (List.ofFn v) ^ 2 = 1 := by
  induction n generalizing p with
  | zero => simp [anglePath]
  | succ n ih =>
    rw [sum_head_tail]
    simp only [List.ofFn_cons, anglePath, mul_pow, ← Finset.mul_sum, ih, mul_one]
    simpa only [pow_two, sub_self, Real.cos_zero] using angleEntry_inner (θ p) (θ p)

/-- Hellinger affinity from a common lower bound on conditional affinities.
Only prefixes that can be reached before the specified horizon need a bound. -/
theorem anglePath_affinity (θ φ : Prefix → ℝ) (p : Prefix) (n : ℕ) (ρ : ℝ) (hρ : 0 ≤ ρ)
    (hlocal : ∀ t : Prefix, p.length ≤ t.length → t.length < p.length + n →
      (∀ b, 0 ≤ angleEntry (θ t) b * angleEntry (φ t) b) ∧ ρ ≤ Real.cos (θ t - φ t)) :
    ρ ^ n ≤ ∑ v : Fin n → Bit, anglePath θ p (List.ofFn v) * anglePath φ p (List.ofFn v) := by
  induction n generalizing p with
  | zero => simp [anglePath]
  | succ n ih =>
    have hp := hlocal p le_rfl (by omega)
    rw [sum_head_tail]
    simp only [List.ofFn_cons, anglePath]
    calc
      _ ≤ (∑ b : Bit, angleEntry (θ p) b * angleEntry (φ p) b) * ρ ^ n := by
        rw [angleEntry_inner, pow_succ, mul_comm (ρ ^ n)]
        exact mul_le_mul_of_nonneg_right hp.2 (pow_nonneg hρ n)
      _ ≤ _ := by
        rw [Finset.sum_mul]
        refine Finset.sum_le_sum fun b _ => ?_
        have hi := ih (b :: p) (fun t hl hu => hlocal t
          (by simp only [List.length_cons] at hl; omega)
          (by simp only [List.length_cons] at hu; omega))
        apply (mul_le_mul_of_nonneg_left hi (hp.1 b)).trans_eq
        rw [Finset.mul_sum]
        exact Finset.sum_congr rfl (fun _ _ => by ring)

/-- Summed squared wavefunction error is at most nε², without a triangle
inequality loss of a further factor n. The first-quadrant condition is imposed
on the two conditional readouts, including every possible history. -/
theorem angleState_error (θ φ : Prefix → ℝ) (n : ℕ) (ε : ℝ)
    (hA : ∀ p : Prefix, p.length < n → 0 ≤ θ p ∧ θ p ≤ Real.pi / 2)
    (hB : ∀ p : Prefix, p.length < n → 0 ≤ φ p ∧ φ p ≤ Real.pi / 2)
    (hε : ∀ p : Prefix, p.length < n → |θ p - φ p| ≤ ε) :
    ∑ v : Fin n → Bit, ‖angleState θ n v - angleState φ n v‖^2 ≤ n * ε ^ 2 := by
  let ρ := max 0 (1 - ε ^ 2 / 2)
  have hρ : 0 ≤ ρ := le_max_left ..
  have hlocal (p : Prefix) (hp : p.length < n) :
      (∀ b, 0 ≤ angleEntry (θ p) b * angleEntry (φ p) b) ∧ ρ ≤ Real.cos (θ p - φ p) := by
    have hprod (b : Bit) := mul_nonneg (angleEntry_nonneg (hA p hp) b)
      (angleEntry_nonneg (hB p hp) b)
    refine ⟨hprod, max_le ?_ ?_⟩
    · rw [← angleEntry_inner]; exact Finset.sum_nonneg (fun b _ => hprod b)
    · have hsq := sq_le_sq₀ (abs_nonneg _) ((abs_nonneg _).trans (hε p hp)) |>.2 (hε p hp)
      rw [sq_abs] at hsq
      linarith [Real.one_sub_sq_div_two_le_cos (x := θ p - φ p)]
  have haf := anglePath_affinity θ φ [] n ρ hρ (fun p _ hp => hlocal p (by simpa using hp))
  have hbern : 1 - (n : ℝ) * (1 - ρ) ≤ ρ ^ n := by
    have h := one_add_mul_le_pow (show - (2 : ℝ) ≤ ρ - 1 by linarith) n
    rw [show 1 + (ρ - 1) = ρ by ring] at h
    linarith
  have hnorm₁ := anglePath_normalized θ [] n
  have hnorm₂ := anglePath_normalized φ [] n
  have hexpand : (∑ v : Fin n → Bit, ‖angleState θ n v - angleState φ n v‖^2) =
      (∑ v : Fin n → Bit, anglePath θ [] (List.ofFn v) ^ 2) +
      (∑ v : Fin n → Bit, anglePath φ [] (List.ofFn v) ^ 2) -
      2 * ∑ v : Fin n → Bit, anglePath θ [] (List.ofFn v) * anglePath φ [] (List.ofFn v) := by
    rw [Finset.mul_sum, ← Finset.sum_add_distrib, ← Finset.sum_sub_distrib]
    refine Finset.sum_congr rfl fun v _ => ?_
    rw [angleState, angleState, ← Complex.ofReal_sub, Complex.norm_real, Real.norm_eq_abs, sq_abs]
    ring
  rw [hexpand, hnorm₁, hnorm₂]
  have hmax : 1 - ε ^ 2 / 2 ≤ ρ := le_max_right ..
  nlinarith [mul_le_mul_of_nonneg_left hmax (Nat.cast_nonneg n : (0 : ℝ) ≤ n)]

end RigorousNN.Autoregressive.Streaming
