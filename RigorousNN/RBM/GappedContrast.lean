/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
import Mathlib.Analysis.SpecialFunctions.Complex.LogBounds
import Mathlib.Analysis.SpecificLimits.Basic
import RigorousNN.RBM.NodalStructure

/-!
# Constant contrast without nodes: gapped hidden units

`RigorousNN.RBM.rbm_superposition_hidden_lower_bound` uses exact zeros. This
file treats the opposite regime, in which no hidden unit comes near a zero.

Suppose every hidden angle satisfies `Re (θ j v) ≤ -γ` for a fixed `γ > 0`.
Then `|exp (θ j v)| ≤ exp (-γ) < 1`, the logarithm of each hidden factor has the
absolutely convergent expansion

`log |1 + α(x) β(y)| = Re ∑ n ≥ 1, (-1)^(n+1) (α(x) β(y))^n / n`,

and every term is a matrix of rank one across the cut. A rank-one matrix with
entries bounded by `U V` has inner product at most `U V √(κ |X| |Y|)` with a
sign matrix `H` whose rows are orthogonal of squared norm `κ`. Summing the
geometric series, the log-amplitude of the whole RBM has correlation at most
`(A + 2 m / (exp γ - 1)) √(κ |X| |Y|)` with `H`, where `A` bounds the real part
of the visible prefactor.

Consequently an RBM with gapped hidden units that separates the two classes
of the Walsh--Hadamard pattern by a fixed factor `exp Γ` in modulus needs
exponentially many hidden units. No exact zero is involved and the weights
are otherwise unrestricted.

## Main results

* `bilinear_sum_sq_le`, `abs_bilinear_sum_le` — the operator-norm form of
  Lindsey's lemma.
* `abs_sum_log_norm_one_add_le` — one gapped rank-one factor.
* `rbm_gapped_logAmplitude_correlation_le` — the log-amplitude of a gapped RBM.
* `rbm_gapped_contrast_lower_bound` — the hidden-unit bound at fixed contrast.
* `BinaryRBM.eval_flipHidden`, `rbm_uncrossed_contrast_lower_bound` — the same
  bound when each hidden unit is always off or always on.
-/

open scoped BigOperators
open Finset

namespace RigorousNN
namespace RBM

section Abstract

variable {X Y : Type*} [Fintype X] [Fintype Y]

/-- **Lindsey's lemma for vectors.** If the rows of `H` are pairwise orthogonal
with common squared norm `κ`, the bilinear form of `H` is bounded by `√κ` times
the Euclidean norms. -/
theorem bilinear_sum_sq_le {H : X → Y → ℝ} {κ : ℝ}
    (hdiag : ∀ x, ∑ y, H x y * H x y = κ)
    (hoff : ∀ x x', x ≠ x' → ∑ y, H x y * H x' y = 0)
    (p : X → ℝ) (q : Y → ℝ) :
    (∑ x, ∑ y, H x y * p x * q y) ^ 2 ≤ κ * (∑ x, p x ^ 2) * ∑ y, q y ^ 2 := by
  classical
  have h1 : ∑ y, (∑ x, H x y * p x) ^ 2 = κ * ∑ x, p x ^ 2 := by
    calc ∑ y, (∑ x, H x y * p x) ^ 2
        = ∑ y, ∑ x, ∑ x', H x y * p x * (H x' y * p x') := by
          refine Finset.sum_congr rfl fun y _ => ?_
          rw [sq, Finset.sum_mul_sum]
      _ = ∑ x, ∑ x', p x * p x' * ∑ y, H x y * H x' y := by
          rw [Finset.sum_comm]
          refine Finset.sum_congr rfl fun x _ => ?_
          rw [Finset.sum_comm]
          refine Finset.sum_congr rfl fun x' _ => ?_
          rw [Finset.mul_sum]
          exact Finset.sum_congr rfl fun y _ => by ring
      _ = ∑ x, ∑ x', if x = x' then κ * p x ^ 2 else 0 := by
          refine Finset.sum_congr rfl fun x _ => Finset.sum_congr rfl fun x' _ => ?_
          by_cases h : x = x'
          · subst h
            rw [hdiag, ite_eq_left rfl]
            ring
          · rw [hoff x x' h, ite_eq_right h, mul_zero]
      _ = κ * ∑ x, p x ^ 2 := by
          simp [Finset.mul_sum]
  calc (∑ x, ∑ y, H x y * p x * q y) ^ 2
      = (∑ y, (∑ x, H x y * p x) * q y) ^ 2 := by
        rw [Finset.sum_comm]
        congr 1
        exact Finset.sum_congr rfl fun y _ => by rw [Finset.sum_mul]
    _ ≤ (∑ y, (∑ x, H x y * p x) ^ 2) * ∑ y, q y ^ 2 :=
        Finset.sum_mul_sq_le_sq_mul_sq _ _ _
    _ = κ * (∑ x, p x ^ 2) * ∑ y, q y ^ 2 := by rw [h1]

/-- Lindsey's lemma for vectors with entrywise bounds. -/
theorem abs_bilinear_sum_le {H : X → Y → ℝ} {κ : ℝ}
    (hdiag : ∀ x, ∑ y, H x y * H x y = κ)
    (hoff : ∀ x x', x ≠ x' → ∑ y, H x y * H x' y = 0)
    {p : X → ℝ} {q : Y → ℝ} {P Q : ℝ} (hP0 : 0 ≤ P) (hQ0 : 0 ≤ Q)
    (hP : ∀ x, |p x| ≤ P) (hQ : ∀ y, |q y| ≤ Q) :
    |∑ x, ∑ y, H x y * p x * q y| ≤
      P * Q * Real.sqrt (κ * Fintype.card X * Fintype.card Y) := by
  by_cases hX : IsEmpty X
  · simp
  have hκ : 0 ≤ κ := by
    obtain ⟨x⟩ := not_isEmpty_iff.mp hX
    rw [← hdiag x]
    exact Finset.sum_nonneg fun y _ => mul_self_nonneg _
  have hp : ∑ x, p x ^ 2 ≤ Fintype.card X * P ^ 2 := by
    calc ∑ x, p x ^ 2 ≤ ∑ _x : X, P ^ 2 :=
          Finset.sum_le_sum fun x _ => by
            rw [← sq_abs]
            exact pow_le_pow_left₀ (abs_nonneg _) (hP x) 2
      _ = Fintype.card X * P ^ 2 := by simp
  have hq : ∑ y, q y ^ 2 ≤ Fintype.card Y * Q ^ 2 := by
    calc ∑ y, q y ^ 2 ≤ ∑ _y : Y, Q ^ 2 :=
          Finset.sum_le_sum fun y _ => by
            rw [← sq_abs]
            exact pow_le_pow_left₀ (abs_nonneg _) (hQ y) 2
      _ = Fintype.card Y * Q ^ 2 := by simp
  have hsq : (∑ x, ∑ y, H x y * p x * q y) ^ 2 ≤
      (P * Q) ^ 2 * (κ * Fintype.card X * Fintype.card Y) := by
    calc (∑ x, ∑ y, H x y * p x * q y) ^ 2
        ≤ κ * (∑ x, p x ^ 2) * ∑ y, q y ^ 2 := bilinear_sum_sq_le hdiag hoff p q
      _ ≤ κ * (Fintype.card X * P ^ 2) * (Fintype.card Y * Q ^ 2) := by
          gcongr
      _ = (P * Q) ^ 2 * (κ * Fintype.card X * Fintype.card Y) := by ring
  have h := Real.abs_le_sqrt hsq
  rwa [Real.sqrt_mul (sq_nonneg _), Real.sqrt_sq (mul_nonneg hP0 hQ0)] at h

/-- A complex rank-one matrix with entries bounded by `U V` has real part of
correlation at most `2 U V √(κ |X| |Y|)` with `H`. -/
theorem abs_re_rankOne_sum_le {H : X → Y → ℝ} {κ : ℝ}
    (hdiag : ∀ x, ∑ y, H x y * H x y = κ)
    (hoff : ∀ x x', x ≠ x' → ∑ y, H x y * H x' y = 0)
    {u : X → ℂ} {v : Y → ℂ} {U V : ℝ} (hU0 : 0 ≤ U) (hV0 : 0 ≤ V)
    (hU : ∀ x, ‖u x‖ ≤ U) (hV : ∀ y, ‖v y‖ ≤ V) :
    |∑ x, ∑ y, H x y * (u x * v y).re| ≤
      2 * (U * V * Real.sqrt (κ * Fintype.card X * Fintype.card Y)) := by
  have hsplit : ∑ x, ∑ y, H x y * (u x * v y).re =
      (∑ x, ∑ y, H x y * (u x).re * (v y).re) - ∑ x, ∑ y, H x y * (u x).im * (v y).im := by
    rw [← Finset.sum_sub_distrib]
    refine Finset.sum_congr rfl fun x _ => ?_
    rw [← Finset.sum_sub_distrib]
    refine Finset.sum_congr rfl fun y _ => ?_
    rw [Complex.mul_re]
    ring
  have h1 := abs_bilinear_sum_le hdiag hoff hU0 hV0
    (fun x => (Complex.abs_re_le_norm (u x)).trans (hU x))
    (fun y => (Complex.abs_re_le_norm (v y)).trans (hV y))
  have h2 := abs_bilinear_sum_le hdiag hoff hU0 hV0
    (fun x => (Complex.abs_im_le_norm (u x)).trans (hU x))
    (fun y => (Complex.abs_im_le_norm (v y)).trans (hV y))
  rw [hsplit]
  calc |(∑ x, ∑ y, H x y * (u x).re * (v y).re) - ∑ x, ∑ y, H x y * (u x).im * (v y).im|
      ≤ |∑ x, ∑ y, H x y * (u x).re * (v y).re| +
          |∑ x, ∑ y, H x y * (u x).im * (v y).im| := abs_sub _ _
    _ ≤ 2 * (U * V * Real.sqrt (κ * Fintype.card X * Fintype.card Y)) := by linarith

/-- **One gapped factor.** If `‖α x‖ ≤ U`, `‖β y‖ ≤ V` and `U V ≤ ρ < 1`, then the
matrix `log ‖1 + α x * β y‖` has correlation at most
`2 ρ / (1 - ρ) √(κ |X| |Y|)` with `H`. -/
theorem abs_sum_log_norm_one_add_le {H : X → Y → ℝ} {κ : ℝ}
    (hdiag : ∀ x, ∑ y, H x y * H x y = κ)
    (hoff : ∀ x x', x ≠ x' → ∑ y, H x y * H x' y = 0)
    {α : X → ℂ} {β : Y → ℂ} {U V ρ : ℝ} (hU0 : 0 ≤ U) (hV0 : 0 ≤ V)
    (hU : ∀ x, ‖α x‖ ≤ U) (hV : ∀ y, ‖β y‖ ≤ V) (hUV : U * V ≤ ρ) (hρ : ρ < 1) :
    |∑ x, ∑ y, H x y * Real.log ‖1 + α x * β y‖| ≤
      2 * ρ / (1 - ρ) * Real.sqrt (κ * Fintype.card X * Fintype.card Y) := by
  set C : ℝ := Real.sqrt (κ * Fintype.card X * Fintype.card Y) with hC
  have hC0 : 0 ≤ C := Real.sqrt_nonneg _
  have hρ0 : 0 ≤ ρ := (mul_nonneg hU0 hV0).trans hUV
  have hz : ∀ x y, ‖α x * β y‖ < 1 := fun x y => by
    rw [norm_mul]
    exact ((mul_le_mul (hU x) (hV y) (norm_nonneg _) hU0).trans hUV).trans_lt hρ
  -- the real Taylor coefficients
  set t : ℕ → X → Y → ℝ := fun n x y => ((-1 : ℂ) ^ (n + 1) * (α x * β y) ^ n / n).re with ht
  have hterm : ∀ x y, HasSum (fun n => t n x y) (Real.log ‖1 + α x * β y‖) := by
    intro x y
    have h := ((Complex.hasSum_iff _ _).mp (Complex.hasSum_taylorSeries_log (hz x y))).1
    rwa [Complex.log_re] at h
  have hsum : HasSum (fun n => ∑ x, ∑ y, H x y * t n x y)
      (∑ x, ∑ y, H x y * Real.log ‖1 + α x * β y‖) :=
    hasSum_sum fun x _ => hasSum_sum fun y _ => (hterm x y).mul_left (H x y)
  have hzero : (∑ x, ∑ y, H x y * t 0 x y) = 0 := by
    simp [ht]
  have hshift : HasSum (fun n => ∑ x, ∑ y, H x y * t (n + 1) x y)
      (∑ x, ∑ y, H x y * Real.log ‖1 + α x * β y‖) := by
    have h := (hasSum_nat_add_iff' 1).mpr hsum
    simpa [hzero] using h
  have hbound : ∀ n : ℕ, ‖∑ x, ∑ y, H x y * t (n + 1) x y‖ ≤ 2 * C * ρ * ρ ^ n := by
    intro n
    have hcoef : ∀ x y, t (n + 1) x y =
        ((-1 : ℝ) ^ (n + 2) / ((n + 1 : ℕ) : ℝ)) *
          ((α x) ^ (n + 1) * (β y) ^ (n + 1)).re := by
      intro x y
      simp only [ht]
      rw [mul_pow, show ((-1 : ℂ) ^ (n + 1 + 1) * ((α x) ^ (n + 1) * (β y) ^ (n + 1)) /
          ((n + 1 : ℕ) : ℂ)) = (((-1 : ℝ) ^ (n + 2) / ((n + 1 : ℕ) : ℝ) : ℝ) : ℂ) *
          ((α x) ^ (n + 1) * (β y) ^ (n + 1)) by push_cast; ring, Complex.re_ofReal_mul]
    have hrank := abs_re_rankOne_sum_le hdiag hoff (u := fun x => (α x) ^ (n + 1))
      (v := fun y => (β y) ^ (n + 1)) (pow_nonneg hU0 (n + 1)) (pow_nonneg hV0 (n + 1))
      (fun x => by rw [norm_pow]; exact pow_le_pow_left₀ (norm_nonneg _) (hU x) _)
      (fun y => by rw [norm_pow]; exact pow_le_pow_left₀ (norm_nonneg _) (hV y) _)
    have hfactor : (∑ x, ∑ y, H x y * t (n + 1) x y) =
        ((-1 : ℝ) ^ (n + 2) / ((n + 1 : ℕ) : ℝ)) *
          ∑ x, ∑ y, H x y * ((α x) ^ (n + 1) * (β y) ^ (n + 1)).re := by
      rw [Finset.mul_sum]
      refine Finset.sum_congr rfl fun x _ => ?_
      rw [Finset.mul_sum]
      refine Finset.sum_congr rfl fun y _ => ?_
      rw [hcoef]
      ring
    have hcabs : |(-1 : ℝ) ^ (n + 2) / ((n + 1 : ℕ) : ℝ)| ≤ 1 := by
      rw [abs_div, abs_pow, abs_neg, abs_one, one_pow, Nat.abs_cast]
      rw [div_le_one (by positivity)]
      exact_mod_cast Nat.succ_le_succ (Nat.zero_le n)
    have hpow : U ^ (n + 1) * V ^ (n + 1) ≤ ρ * ρ ^ n := by
      rw [← mul_pow, ← pow_succ']
      exact pow_le_pow_left₀ (mul_nonneg hU0 hV0) hUV _
    rw [Real.norm_eq_abs, hfactor, abs_mul]
    calc |(-1 : ℝ) ^ (n + 2) / ((n + 1 : ℕ) : ℝ)| *
          |∑ x, ∑ y, H x y * ((α x) ^ (n + 1) * (β y) ^ (n + 1)).re|
        ≤ 1 * (2 * (U ^ (n + 1) * V ^ (n + 1) * C)) :=
          mul_le_mul hcabs hrank (abs_nonneg _) zero_le_one
      _ ≤ 2 * C * ρ * ρ ^ n := by
          have := mul_le_mul_of_nonneg_right hpow hC0
          nlinarith [this]
  have hgeom : HasSum (fun n : ℕ => 2 * C * ρ * ρ ^ n) (2 * C * ρ * (1 - ρ)⁻¹) :=
    (hasSum_geometric_of_lt_one hρ0 hρ).mul_left _
  have h := hshift.norm_le_of_bounded hgeom hbound
  rw [Real.norm_eq_abs] at h
  calc |∑ x, ∑ y, H x y * Real.log ‖1 + α x * β y‖| ≤ 2 * C * ρ * (1 - ρ)⁻¹ := h
    _ = 2 * ρ / (1 - ρ) * C := by
        rw [div_eq_mul_inv]
        ring

/-- If one row of `H` is constantly `1`, orthogonality of the rows gives the
total sum `κ`. -/
theorem sum_eq_of_const_row {H : X → Y → ℝ} {κ : ℝ}
    (hdiag : ∀ x, ∑ y, H x y * H x y = κ)
    (hoff : ∀ x x', x ≠ x' → ∑ y, H x y * H x' y = 0)
    (x₀ : X) (hx₀ : ∀ y, H x₀ y = 1) : ∑ x, ∑ y, H x y = κ := by
  classical
  rw [Finset.sum_eq_single x₀]
  · rw [← hdiag x₀]
    exact Finset.sum_congr rfl fun y _ => by rw [hx₀ y, mul_one]
  · intro x _ hx
    rw [← hoff x x₀ hx]
    exact Finset.sum_congr rfl fun y _ => by rw [hx₀ y, mul_one]
  · intro h
    exact absurd (Finset.mem_univ x₀) h

end Abstract

/-! ### Restricted Boltzmann machines with gapped hidden units -/

/-- For a nonvanishing product the logarithm of the modulus is additive. -/
private lemma log_norm_eval {n m : ℕ} (rbm : BinaryRBM n m) (v : Fin n → Fin 2)
    (hne : ∀ j, 1 + Complex.exp (rbm.theta v j) ≠ 0) :
    Real.log ‖rbm.eval v‖ =
      (rbm.scale + ∑ i, rbm.visBias i * bitVal (v i)).re +
        ∑ j, Real.log ‖1 + Complex.exp (rbm.theta v j)‖ := by
  rw [BinaryRBM.eval_eq_prod, norm_mul, norm_prod, Complex.norm_exp,
    Real.log_mul (Real.exp_pos _).ne'
      (Finset.prod_ne_zero_iff.mpr fun j _ => norm_ne_zero_iff.mpr (hne j)),
    Real.log_exp, Real.log_prod fun j _ => norm_ne_zero_iff.mpr (hne j)]

/-- **From hidden units to the whole RBM.** If no hidden factor vanishes and the
log-modulus of every hidden factor has correlation at most `c √(κ |X| |Y|)` with
`H`, then the log-amplitude of the RBM has correlation at most
`(A + m c) √(κ |X| |Y|)`, where `A` bounds the real part of the scale plus the
absolute real parts of the visible biases. -/
theorem rbm_logAmplitude_correlation_le_of_units {n m : ℕ} (rbm : BinaryRBM n m)
    (S : Finset (Fin n)) {H : (↥S → Fin 2) → (↥Sᶜ → Fin 2) → ℝ} {κ : ℝ}
    (hdiag : ∀ x, ∑ y, H x y * H x y = κ)
    (hoff : ∀ x x', x ≠ x' → ∑ y, H x y * H x' y = 0)
    {A c : ℝ} (hne : ∀ v j, 1 + Complex.exp (rbm.theta v j) ≠ 0)
    (hA : |rbm.scale.re| + ∑ i, |(rbm.visBias i).re| ≤ A)
    (hunit : ∀ j : Fin m,
      |∑ x, ∑ y, H x y * Real.log ‖1 + Complex.exp (rbm.theta (joinConfig S x y) j)‖| ≤
        c * Real.sqrt (κ * Fintype.card (↥S → Fin 2) * Fintype.card (↥Sᶜ → Fin 2))) :
    |∑ x, ∑ y, H x y * Real.log ‖rbm.eval (joinConfig S x y)‖| ≤
      (A + m * c) *
        Real.sqrt (κ * Fintype.card (↥S → Fin 2) * Fintype.card (↥Sᶜ → Fin 2)) := by
  classical
  set C : ℝ := Real.sqrt (κ * Fintype.card (↥S → Fin 2) * Fintype.card (↥Sᶜ → Fin 2)) with hC
  have hC0 : 0 ≤ C := Real.sqrt_nonneg _
  -- the prefactor splits into a constant, a function of `x` and a function of `y`
  set px : (↥S → Fin 2) → ℝ := fun x => ∑ i : ↥S, (rbm.visBias i * bitVal (x i)).re
  set qy : (↥Sᶜ → Fin 2) → ℝ := fun y => ∑ i : ↥Sᶜ, (rbm.visBias i * bitVal (y i)).re
  have hpre : ∀ x y, (rbm.scale + ∑ i, rbm.visBias i * bitVal (joinConfig S x y i)).re =
      rbm.scale.re + px x + qy y := by
    intro x y
    rw [Complex.add_re, Complex.re_sum, add_assoc]
    congr 1
    rw [← Finset.sum_add_sum_compl S, ← Finset.sum_coe_sort S, ← Finset.sum_coe_sort Sᶜ]
    congr 1
    · refine Finset.sum_congr rfl fun i _ => ?_
      simp [joinConfig, i.2]
    · refine Finset.sum_congr rfl fun i _ => ?_
      have hi : (i : Fin n) ∉ S := Finset.mem_compl.mp i.2
      simp [joinConfig, hi]
  have hbit : ∀ (a : ℂ) (b : Fin 2), |(a * bitVal b).re| ≤ |a.re| := by
    intro a b
    fin_cases b <;> simp [bitVal]
  set PS : ℝ := ∑ i : ↥S, |(rbm.visBias i).re| with hPS
  set QS : ℝ := ∑ i : ↥Sᶜ, |(rbm.visBias i).re| with hQS
  have hPQ : PS + QS = ∑ i, |(rbm.visBias i).re| := by
    rw [hPS, hQS, Finset.sum_coe_sort S (fun i => |(rbm.visBias i).re|),
      Finset.sum_coe_sort Sᶜ (fun i => |(rbm.visBias i).re|), Finset.sum_add_sum_compl]
  have hPS0 : 0 ≤ PS := Finset.sum_nonneg fun i _ => abs_nonneg _
  have hQS0 : 0 ≤ QS := Finset.sum_nonneg fun i _ => abs_nonneg _
  have hpx_le : ∀ x, |px x| ≤ PS := fun x =>
    (Finset.abs_sum_le_sum_abs _ _).trans (Finset.sum_le_sum fun i _ => hbit _ _)
  have hqy_le : ∀ y, |qy y| ≤ QS := fun y =>
    (Finset.abs_sum_le_sum_abs _ _).trans (Finset.sum_le_sum fun i _ => hbit _ _)
  clear_value px qy
  have hconst := abs_bilinear_sum_le hdiag hoff (p := fun _ => rbm.scale.re) (q := fun _ => 1)
    (abs_nonneg rbm.scale.re) zero_le_one (fun _ => le_rfl) (fun _ => by simp)
  have hx := abs_bilinear_sum_le hdiag hoff (p := px) (q := fun _ => 1) hPS0 zero_le_one
    hpx_le (fun _ => by simp)
  have hy := abs_bilinear_sum_le hdiag hoff (p := fun _ => 1) (q := qy) zero_le_one hQS0
    (fun _ => by simp) hqy_le
  have hdecomp : ∑ x, ∑ y, H x y * Real.log ‖rbm.eval (joinConfig S x y)‖ =
      (∑ x, ∑ y, H x y * rbm.scale.re * 1) + (∑ x, ∑ y, H x y * px x * 1) +
        (∑ x, ∑ y, H x y * 1 * qy y) +
        ∑ j, ∑ x, ∑ y, H x y * Real.log ‖1 + Complex.exp (rbm.theta (joinConfig S x y) j)‖ := by
    have hswap : (∑ x, ∑ y, ∑ j,
        H x y * Real.log ‖1 + Complex.exp (rbm.theta (joinConfig S x y) j)‖) =
        ∑ j, ∑ x, ∑ y, H x y *
          Real.log ‖1 + Complex.exp (rbm.theta (joinConfig S x y) j)‖ :=
      (Finset.sum_congr rfl fun x _ => Finset.sum_comm).trans Finset.sum_comm
    rw [← hswap]
    simp only [← Finset.sum_add_distrib]
    refine Finset.sum_congr rfl fun x _ => Finset.sum_congr rfl fun y _ => ?_
    rw [log_norm_eval rbm _ (hne _), hpre, mul_add, Finset.mul_sum]
    ring
  have hunits : |∑ j, ∑ x, ∑ y, H x y *
      Real.log ‖1 + Complex.exp (rbm.theta (joinConfig S x y) j)‖| ≤ m * (c * C) := by
    calc _ ≤ ∑ j : Fin m, |∑ x, ∑ y, H x y *
            Real.log ‖1 + Complex.exp (rbm.theta (joinConfig S x y) j)‖| :=
          Finset.abs_sum_le_sum_abs _ _
      _ ≤ ∑ _j : Fin m, c * C := Finset.sum_le_sum fun j _ => hunit j
      _ = m * (c * C) := by simp
  rw [hdecomp]
  have hA' : |rbm.scale.re| + PS + QS ≤ A := by linarith
  calc _ ≤ |∑ x, ∑ y, H x y * rbm.scale.re * 1| + |∑ x, ∑ y, H x y * px x * 1| +
          |∑ x, ∑ y, H x y * 1 * qy y| +
          |∑ j, ∑ x, ∑ y, H x y *
            Real.log ‖1 + Complex.exp (rbm.theta (joinConfig S x y) j)‖| := by
        refine (abs_add_le _ _).trans (add_le_add_left ?_ _)
        refine (abs_add_le _ _).trans (add_le_add_left ?_ _)
        exact abs_add_le _ _
    _ ≤ |rbm.scale.re| * 1 * C + PS * 1 * C + 1 * QS * C + m * (c * C) := by
        linarith
    _ = (|rbm.scale.re| + PS + QS) * C + m * c * C := by ring
    _ ≤ A * C + m * c * C := by
        have := mul_le_mul_of_nonneg_right hA' hC0
        linarith
    _ = (A + m * c) * C := by ring

/-- **Log-amplitude correlation of a gapped RBM.** Let `H` have orthogonal rows
of squared norm `κ` on the configurations of a bipartition `(S, Sᶜ)`. If every
hidden angle has `Re (θ j v) ≤ -γ` with `γ > 0`, and `A` bounds the real part of
the scale plus the absolute real parts of the visible biases, then
`log ‖Ψ‖` has correlation at most `(A + 2 m / (exp γ - 1)) √(κ |X| |Y|)` with `H`. -/
theorem rbm_gapped_logAmplitude_correlation_le {n m : ℕ} (rbm : BinaryRBM n m)
    (S : Finset (Fin n)) {H : (↥S → Fin 2) → (↥Sᶜ → Fin 2) → ℝ} {κ : ℝ}
    (hdiag : ∀ x, ∑ y, H x y * H x y = κ)
    (hoff : ∀ x x', x ≠ x' → ∑ y, H x y * H x' y = 0)
    {γ A : ℝ} (hγ : 0 < γ) (hgap : ∀ v j, (rbm.theta v j).re ≤ -γ)
    (hA : |rbm.scale.re| + ∑ i, |(rbm.visBias i).re| ≤ A) :
    |∑ x, ∑ y, H x y * Real.log ‖rbm.eval (joinConfig S x y)‖| ≤
      (A + 2 * m / (Real.exp γ - 1)) *
        Real.sqrt (κ * Fintype.card (↥S → Fin 2) * Fintype.card (↥Sᶜ → Fin 2)) := by
  classical
  set ρ : ℝ := Real.exp (-γ) with hρdef
  have hρ1 : ρ < 1 := by
    rw [hρdef, ← Real.exp_zero]
    exact Real.exp_lt_exp.mpr (by linarith)
  have hnorm : ∀ v j, ‖Complex.exp (rbm.theta v j)‖ ≤ ρ := fun v j => by
    rw [Complex.norm_exp]
    exact Real.exp_le_exp.mpr (hgap v j)
  have hne : ∀ v j, 1 + Complex.exp (rbm.theta v j) ≠ 0 := by
    intro v j h0
    have h1 : Complex.exp (rbm.theta v j) = -1 := eq_neg_of_add_eq_zero_right h0
    have h2 := hnorm v j
    rw [h1, norm_neg, norm_one] at h2
    linarith
  have hratio : 2 * ρ / (1 - ρ) = 2 / (Real.exp γ - 1) := by
    have he : Real.exp γ * ρ = 1 := by
      rw [hρdef, ← Real.exp_add, add_neg_cancel, Real.exp_zero]
    have h1 : (1 : ℝ) - ρ ≠ 0 := by linarith
    have h2 : Real.exp γ - 1 ≠ 0 := by
      have := Real.add_one_lt_exp hγ.ne'
      linarith
    rw [div_eq_div_iff h1 h2]
    linear_combination (2 : ℝ) * he
  have hunit : ∀ j : Fin m,
      |∑ x, ∑ y, H x y * Real.log ‖1 + Complex.exp (rbm.theta (joinConfig S x y) j)‖| ≤
        2 / (Real.exp γ - 1) *
          Real.sqrt (κ * Fintype.card (↥S → Fin 2) * Fintype.card (↥Sᶜ → Fin 2)) := by
    intro j
    set α : (↥S → Fin 2) → ℂ := fun x =>
      Complex.exp (rbm.hidBias j + ∑ i : ↥S, rbm.weights j i * bitVal (x i)) with hα
    set β : (↥Sᶜ → Fin 2) → ℂ := fun y =>
      Complex.exp (∑ i : ↥Sᶜ, rbm.weights j i * bitVal (y i)) with hβ
    have hprod : ∀ x y, Complex.exp (rbm.theta (joinConfig S x y) j) = α x * β y :=
      fun x y => rbm.exp_theta_joinConfig S j x y
    obtain ⟨x₀, -, hx₀⟩ := Finset.exists_max_image Finset.univ (fun x => ‖α x‖)
      Finset.univ_nonempty
    obtain ⟨y₀, -, hy₀⟩ := Finset.exists_max_image Finset.univ (fun y => ‖β y‖)
      Finset.univ_nonempty
    have hUV : ‖α x₀‖ * ‖β y₀‖ ≤ ρ := by
      rw [← norm_mul, ← hprod]
      exact hnorm _ j
    have h := abs_sum_log_norm_one_add_le hdiag hoff (α := α) (β := β) (norm_nonneg _)
      (norm_nonneg _) (fun x => hx₀ x (Finset.mem_univ x)) (fun y => hy₀ y (Finset.mem_univ y))
      hUV hρ1
    rw [hratio] at h
    simpa only [hprod] using h
  have h := rbm_logAmplitude_correlation_le_of_units rbm S hdiag hoff hne hA hunit
  have hrw : A + (m : ℝ) * (2 / (Real.exp γ - 1)) = A + 2 * m / (Real.exp γ - 1) := by ring
  rwa [hrw] at h

/-- **From correlation to hidden units.** If the log-amplitude of an RBM on `2 L`
qubits has correlation at most `K √(8 ^ L)` with the Walsh--Hadamard pattern
`pairSign L`, and its log-modulus is at least `τ + Γ / 2` where `ψ_L v = -1` and
at most `τ - Γ / 2` where `ψ_L v = 1`, then `Γ / 2 * 2 ^ L ≤ (K + |τ|) √(2 ^ L)`. -/
theorem contrast_lower_bound_of_correlation {L m : ℕ} (rbm : BinaryRBM (2 * L) m)
    {K τ Γ : ℝ}
    (hcorr : |∑ x, ∑ y, pairSign L x y *
      Real.log ‖rbm.eval (joinConfig (leftHalf L) x y)‖| ≤
        K * Real.sqrt ((2 : ℝ) ^ L * (2 : ℝ) ^ L * (2 : ℝ) ^ L))
    (hallowed : ∀ v, (volumeLawRBM L).eval v = -1 → τ + Γ / 2 ≤ Real.log ‖rbm.eval v‖)
    (hforbidden : ∀ v, (volumeLawRBM L).eval v = 1 → Real.log ‖rbm.eval v‖ ≤ τ - Γ / 2) :
    Γ / 2 * 2 ^ L ≤ (K + |τ|) * Real.sqrt (2 ^ L) := by
  classical
  have hdiag : ∀ x, ∑ y, pairSign L x y * pairSign L x y = (2 : ℝ) ^ L := fun x => by
    rw [pairSign_row_inner, ite_eq_left rfl]
  have hoff : ∀ x x', x ≠ x' → ∑ y, pairSign L x y * pairSign L x' y = 0 := fun x x' h => by
    rw [pairSign_row_inner, ite_eq_right h]
  set G : (↥(leftHalf L) → Fin 2) → (↥(leftHalf L)ᶜ → Fin 2) → ℝ := fun x y =>
    Real.log ‖rbm.eval (joinConfig (leftHalf L) x y)‖ with hG
  have hpoint : ∀ x y, pairSign L x y * (G x y - τ) ≤ -(Γ / 2) := by
    intro x y
    have hev := volumeLawRBM_eval_joinConfig L x y
    rcases pairSign_eq_or L x y with h | h
    · have h1 : (volumeLawRBM L).eval (joinConfig (leftHalf L) x y) = 1 := by
        rw [hev, h]
        simp
      have := hforbidden _ h1
      rw [h]
      simp only [hG]
      linarith
    · have h1 : (volumeLawRBM L).eval (joinConfig (leftHalf L) x y) = -1 := by
        rw [hev, h]
        simp
      have := hallowed _ h1
      rw [h]
      simp only [hG]
      linarith
  have htotal : ∑ x, ∑ y, pairSign L x y = (2 : ℝ) ^ L :=
    sum_eq_of_const_row hdiag hoff (fun _ => 0) (fun y => by simp [pairSign])
  set t : ℝ := (2 : ℝ) ^ L with ht
  have ht1 : 1 ≤ t := one_le_pow₀ (by norm_num)
  have htpos : 0 < t := by positivity
  have hsum_le : ∑ x, ∑ y, pairSign L x y * (G x y - τ) ≤ -(Γ / 2) * (t * t) := by
    calc ∑ x, ∑ y, pairSign L x y * (G x y - τ)
        ≤ ∑ _x : ↥(leftHalf L) → Fin 2, ∑ _y : ↥(leftHalf L)ᶜ → Fin 2, -(Γ / 2) :=
          Finset.sum_le_sum fun x _ => Finset.sum_le_sum fun y _ => hpoint x y
      _ = -(Γ / 2) * (t * t) := by
          simp only [Finset.sum_const, Finset.card_univ, card_leftHalf_config,
            card_rightHalf_config, nsmul_eq_mul]
          push_cast
          ring
  have hsplit : ∑ x, ∑ y, pairSign L x y * (G x y - τ) =
      (∑ x, ∑ y, pairSign L x y * G x y) - τ * t := by
    rw [← htotal, Finset.mul_sum, ← Finset.sum_sub_distrib]
    refine Finset.sum_congr rfl fun x _ => ?_
    rw [Finset.mul_sum, ← Finset.sum_sub_distrib]
    exact Finset.sum_congr rfl fun y _ => by ring
  have hsqrt : Real.sqrt (t * t * t) = t * Real.sqrt t := by
    rw [Real.sqrt_mul (mul_self_nonneg t), Real.sqrt_mul_self htpos.le]
  rw [hsqrt] at hcorr
  have hs1 : 1 ≤ Real.sqrt t := by
    rw [← Real.sqrt_one]
    exact Real.sqrt_le_sqrt ht1
  have habs := abs_le.mp hcorr
  have hmain : Γ / 2 * (t * t) ≤ (K + |τ|) * Real.sqrt t * t := by
    have h1 : Γ / 2 * (t * t) ≤ -(∑ x, ∑ y, pairSign L x y * G x y) + τ * t := by
      linarith [hsum_le, hsplit]
    have h2 : -(∑ x, ∑ y, pairSign L x y * G x y) ≤ K * (t * Real.sqrt t) := by
      linarith [habs.1]
    have h3 : τ * t ≤ |τ| * (t * Real.sqrt t) := by
      have h4 : |τ| * t ≤ |τ| * (t * Real.sqrt t) := by
        apply mul_le_mul_of_nonneg_left _ (abs_nonneg τ)
        nlinarith
      nlinarith [le_abs_self τ]
    nlinarith
  exact le_of_mul_le_mul_right (by linarith [hmain]) htpos

/-- **Hidden-unit lower bound at fixed contrast for gapped RBMs.** Let every
hidden angle of an RBM on `2 L` qubits satisfy `Re (θ j v) ≤ -γ` with `γ > 0`,
and let `A` bound the real parts of the scale and the visible biases. Suppose
the log-modulus of the amplitude is at least `τ + Γ / 2` on the configurations
with `ψ_L v = -1` and at most `τ - Γ / 2` on those with `ψ_L v = 1`, where
`ψ_L = volumeLawRBM L`. Then
`Γ / 2 * 2 ^ L ≤ (A + |τ| + 2 m / (exp γ - 1)) * √(2 ^ L)`.
For fixed `Γ > 0`, `γ`, `A` and `τ` the number of hidden units grows like
`2 ^ (L / 2)`. -/
theorem rbm_gapped_contrast_lower_bound {L m : ℕ} (rbm : BinaryRBM (2 * L) m)
    {γ A τ Γ : ℝ} (hγ : 0 < γ) (hgap : ∀ v j, (rbm.theta v j).re ≤ -γ)
    (hA : |rbm.scale.re| + ∑ i, |(rbm.visBias i).re| ≤ A)
    (hallowed : ∀ v, (volumeLawRBM L).eval v = -1 → τ + Γ / 2 ≤ Real.log ‖rbm.eval v‖)
    (hforbidden : ∀ v, (volumeLawRBM L).eval v = 1 → Real.log ‖rbm.eval v‖ ≤ τ - Γ / 2) :
    Γ / 2 * 2 ^ L ≤ (A + |τ| + 2 * m / (Real.exp γ - 1)) * Real.sqrt (2 ^ L) := by
  have hdiag : ∀ x, ∑ y, pairSign L x y * pairSign L x y = (2 : ℝ) ^ L := fun x => by
    rw [pairSign_row_inner, ite_eq_left rfl]
  have hoff : ∀ x x', x ≠ x' → ∑ y, pairSign L x y * pairSign L x' y = 0 := fun x x' h => by
    rw [pairSign_row_inner, ite_eq_right h]
  have hcorr := rbm_gapped_logAmplitude_correlation_le rbm (leftHalf L) hdiag hoff hγ hgap hA
  rw [card_leftHalf_config, card_rightHalf_config] at hcorr
  push_cast at hcorr
  have h := contrast_lower_bound_of_correlation rbm hcorr hallowed hforbidden
  have hrw : A + 2 * (m : ℝ) / (Real.exp γ - 1) + |τ| = A + |τ| + 2 * m / (Real.exp γ - 1) := by
    ring
  rwa [hrw] at h

/-! ### Hidden units that are always on -/

/-- Flip the hidden units in `F`: by `1 + exp θ = exp θ * (1 + exp (-θ))` the
angle changes sign and its affine part moves to the scale and visible biases. -/
def BinaryRBM.flipHidden {n m : ℕ} (rbm : BinaryRBM n m) (F : Finset (Fin m)) :
    BinaryRBM n m where
  scale := rbm.scale + ∑ j ∈ F, rbm.hidBias j
  visBias := fun i => rbm.visBias i + ∑ j ∈ F, rbm.weights j i
  hidBias := fun j => if j ∈ F then -rbm.hidBias j else rbm.hidBias j
  weights := fun j i => if j ∈ F then -rbm.weights j i else rbm.weights j i

lemma BinaryRBM.theta_flipHidden {n m : ℕ} (rbm : BinaryRBM n m) (F : Finset (Fin m))
    (v : Fin n → Fin 2) (j : Fin m) :
    (rbm.flipHidden F).theta v j = if j ∈ F then -rbm.theta v j else rbm.theta v j := by
  unfold BinaryRBM.theta BinaryRBM.flipHidden
  by_cases hj : j ∈ F
  · simp only [hj, ↓reduceIte, neg_mul, Finset.sum_neg_distrib]
    ring
  · simp only [hj, ↓reduceIte]

/-- Flipping hidden units does not change the amplitude. -/
theorem BinaryRBM.eval_flipHidden {n m : ℕ} (rbm : BinaryRBM n m) (F : Finset (Fin m))
    (v : Fin n → Fin 2) : (rbm.flipHidden F).eval v = rbm.eval v := by
  rw [BinaryRBM.eval_eq_prod, BinaryRBM.eval_eq_prod]
  simp only [BinaryRBM.theta_flipHidden]
  have hexp : (rbm.flipHidden F).scale + ∑ i, (rbm.flipHidden F).visBias i * bitVal (v i) =
      (rbm.scale + ∑ i, rbm.visBias i * bitVal (v i)) + ∑ j ∈ F, rbm.theta v j := by
    simp only [BinaryRBM.flipHidden, BinaryRBM.theta, add_mul, Finset.sum_add_distrib,
      Finset.sum_mul]
    rw [Finset.sum_comm]
    ring
  rw [hexp, Complex.exp_add, Complex.exp_sum, mul_assoc]
  congr 1
  have hF : ∏ j ∈ F, Complex.exp (rbm.theta v j) =
      ∏ j, (if j ∈ F then Complex.exp (rbm.theta v j) else 1) := by
    rw [Finset.prod_ite_mem, Finset.univ_inter]
  rw [hF, ← Finset.prod_mul_distrib]
  refine Finset.prod_congr rfl fun j _ => ?_
  by_cases hj : j ∈ F
  · simp only [hj, ↓reduceIte]
    rw [mul_add, mul_one, ← Complex.exp_add, add_neg_cancel, Complex.exp_zero, add_comm]
  · simp only [hj, ↓reduceIte, one_mul]

/-- **Fixed contrast when no hidden unit crosses the unit circle.** The bound of
`rbm_gapped_contrast_lower_bound` holds when each hidden unit is either always
off, `Re (θ j v) ≤ -γ` for all `v`, or always on, `γ ≤ Re (θ j v)` for all `v`.
Here `A` bounds the absolute real parts of all parameters. -/
theorem rbm_uncrossed_contrast_lower_bound {L m : ℕ} (rbm : BinaryRBM (2 * L) m)
    {γ A τ Γ : ℝ} (hγ : 0 < γ)
    (hgap : ∀ j, (∀ v, (rbm.theta v j).re ≤ -γ) ∨ (∀ v, γ ≤ (rbm.theta v j).re))
    (hA : |rbm.scale.re| + ∑ i, |(rbm.visBias i).re| +
      ∑ j, (|(rbm.hidBias j).re| + ∑ i, |(rbm.weights j i).re|) ≤ A)
    (hallowed : ∀ v, (volumeLawRBM L).eval v = -1 → τ + Γ / 2 ≤ Real.log ‖rbm.eval v‖)
    (hforbidden : ∀ v, (volumeLawRBM L).eval v = 1 → Real.log ‖rbm.eval v‖ ≤ τ - Γ / 2) :
    Γ / 2 * 2 ^ L ≤ (A + |τ| + 2 * m / (Real.exp γ - 1)) * Real.sqrt (2 ^ L) := by
  classical
  set F : Finset (Fin m) := Finset.univ.filter fun j => ∀ v, γ ≤ (rbm.theta v j).re with hF
  have hgap' : ∀ v j, ((rbm.flipHidden F).theta v j).re ≤ -γ := by
    intro v j
    rw [BinaryRBM.theta_flipHidden]
    by_cases hj : j ∈ F
    · have h := (Finset.mem_filter.mp hj).2 v
      simp only [hj, ↓reduceIte, Complex.neg_re]
      linarith
    · simp only [hj, ↓reduceIte]
      rcases hgap j with h | h
      · exact h v
      · exact absurd (Finset.mem_filter.mpr ⟨Finset.mem_univ j, h⟩) hj
  have hscale : |(rbm.flipHidden F).scale.re| ≤
      |rbm.scale.re| + ∑ j, |(rbm.hidBias j).re| := by
    simp only [BinaryRBM.flipHidden, Complex.add_re, Complex.re_sum]
    refine (abs_add_le _ _).trans (add_le_add le_rfl ?_)
    exact (Finset.abs_sum_le_sum_abs _ _).trans
      (Finset.sum_le_sum_of_subset_of_nonneg (Finset.subset_univ F) fun j _ _ => abs_nonneg _)
  have hvis : ∑ i, |((rbm.flipHidden F).visBias i).re| ≤
      ∑ i, |(rbm.visBias i).re| + ∑ j, ∑ i, |(rbm.weights j i).re| := by
    rw [Finset.sum_comm (f := fun j i => |(rbm.weights j i).re|), ← Finset.sum_add_distrib]
    refine Finset.sum_le_sum fun i _ => ?_
    simp only [BinaryRBM.flipHidden, Complex.add_re, Complex.re_sum]
    refine (abs_add_le _ _).trans (add_le_add le_rfl ?_)
    exact (Finset.abs_sum_le_sum_abs _ _).trans
      (Finset.sum_le_sum_of_subset_of_nonneg (Finset.subset_univ F) fun j _ _ => abs_nonneg _)
  have hA' : |(rbm.flipHidden F).scale.re| + ∑ i, |((rbm.flipHidden F).visBias i).re| ≤ A := by
    rw [Finset.sum_add_distrib] at hA
    linarith
  exact rbm_gapped_contrast_lower_bound (rbm.flipHidden F) hγ hgap' hA'
    (fun v hv => by rw [BinaryRBM.eval_flipHidden]; exact hallowed v hv)
    (fun v hv => by rw [BinaryRBM.eval_flipHidden]; exact hforbidden v hv)

end RBM
end RigorousNN
