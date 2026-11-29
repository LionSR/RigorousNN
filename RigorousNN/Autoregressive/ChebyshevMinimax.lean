/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
module

public import RigorousNN.Autoregressive.ChebyshevSolve
public import Mathlib.Analysis.SpecialFunctions.Trigonometric.Chebyshev.Extremal

/-!
# Minimax residual of the two-head Chebyshev solve

On a positive interval, inverse approximation by a polynomial is equivalent to
approximating zero with a residual polynomial that takes value one at zero.
The worst-case factor of the tied construction is optimal at its polynomial degree.
-/

@[expose] public section

open Polynomial Polynomial.Chebyshev

namespace RigorousNN.Autoregressive.ParallelIteration

/-- The worst-case error multiplier after the specified number of tied rounds. -/
noncomputable def chebRate (q : ℝ) (t : ℕ) : ℝ :=
  2 * q ^ (2 ^ t) / (1 + (q ^ (2 ^ t)) ^ 2)

private theorem rate_pos {q : ℝ} (hq : 0 < q) (t : ℕ) : 0 < chebRate q t := by
  unfold chebRate
  positivity

/-- At the point corresponding to a zero eigenvalue the unscaled Chebyshev
polynomial is the reciprocal of the guaranteed error multiplier. -/
theorem cheb_exterior_eval {q : ℝ} (hq : 0 < q) (t : ℕ) :
    (T ℝ (2 ^ t : ℕ)).eval ((1 + q ^ 2) / (2 * q)) = (chebRate q t)⁻¹ := by
  have h := chebMode_polynomial q ((1 + q ^ 2) / (2 * q)) t
  rw [show 2 * q * ((1 + q ^ 2) / (2 * q)) = 1 + q ^ 2 by field_simp, chebMode_normalizer] at h
  rw [chebRate, inv_div, eq_div_iff (by positivity : 2 * q ^ (2 ^ t) ≠ 0)]
  linarith

private theorem normalized_lower (q : ℝ) (hq : 0 < q) (t : ℕ) (P : ℝ[X]) (e : ℝ)
    (hd : P.natDegree ≤ 2 ^ t) (hz : P.eval ((1 + q ^ 2) / (2 * q)) = 1)
    (hb : ∀ x ∈ Set.Icc (-1 : ℝ) 1, |P.eval x| ≤ e) : chebRate q t ≤ e := by
  by_contra! he
  have he0 : 0 ≤ e := (abs_nonneg _).trans (hb 0 (by constructor <;> norm_num))
  let c := (e + chebRate q t) / 2
  have hc : 0 < c := by dsimp [c]; linarith [rate_pos hq t]
  have hx : 1 ≤ (1 + q ^ 2) / (2 * q) :=
    (le_div_iff₀ (by positivity)).mpr (by nlinarith [sq_nonneg (q-1)])
  let Q := C c⁻¹ * P
  have hd' : Q.degree ≤ (2 ^ t : ℕ) := degree_le_of_natDegree_le ((natDegree_C_mul_le _ _).trans hd)
  have hb' (x : ℝ) (hx : x ∈ Set.Icc (-1 : ℝ) 1) : |Q.eval x| ≤ 1 := by
    simp only [Q, eval_mul, eval_C, ← div_eq_inv_mul, abs_div, abs_of_pos hc]
    exact (div_le_one hc).mpr ((hb x hx).trans (by dsimp [c]; linarith))
  have h := eval_iterate_derivative_le_of_forall_abs_le_one (k := 0) hx hd' hb'
  simp only [Function.iterate_zero_apply, Q, eval_mul, eval_C, hz, mul_one,
    cheb_exterior_eval hq] at h
  have hh : chebRate q t ≤ c := (inv_le_inv₀ hc (rate_pos hq t)).mp h
  dsimp [c] at hh
  linarith

/-- No polynomial residual of degree at most `2^t` and value one at the origin
has a smaller uniform bound on `[u²,v²]`. The hypothesis `u<v` selects nontrivial
intervals. In particular this applies to `1 - x p(x)` for a polynomial inverse. -/
theorem cheb_residual_minimax {u v : ℝ} (hu : 0 < u) (huv : u < v) (t : ℕ)
    (P : ℝ[X]) (e : ℝ) (hd : P.natDegree ≤ 2 ^ t) (hz : P.eval 0 = 1)
    (hb : ∀ x ∈ Set.Icc (u ^ 2) (v ^ 2), |P.eval x| ≤ e) :
    chebRate ((v - u) / (v + u)) t ≤ e := by
  let q := (v - u) / (v + u)
  have hpos : 0 < v + u := by linarith
  have hq : 0 < q := div_pos (sub_pos.mpr huv) hpos
  let a := (v ^ 2 + u ^ 2) / 2
  let b := (v ^ 2 - u ^ 2) / 2
  let F : ℝ[X] := C a - C b * X
  have hF : F.natDegree ≤ 1 := natDegree_sub_le_of_le (show (C a).natDegree ≤ 1 by simp)
    ((natDegree_C_mul_le ..).trans natDegree_X_le)
  have hdeg : (P.comp F).natDegree ≤ 2 ^ t := (natDegree_comp_le.trans
    (Nat.mul_le_mul hd hF)).trans (by simp)
  have hzero : a - b * ((1 + q ^ 2) / (2 * q)) = 0 := by
    dsimp [a, b, q]
    field_simp [sub_ne_zero.mpr huv.ne', hpos.ne']
    ring
  apply normalized_lower q hq t (P.comp F) e hdeg
  · simpa [F, hzero] using hz
  · intro x ⟨hx0, hx1⟩
    have hb0 : 0 ≤ b := by dsimp [b]; nlinarith [sq_nonneg (v - u)]
    simp only [F, eval_comp, eval_sub, eval_mul, eval_C, eval_X]
    apply hb
    constructor
    · have := mul_le_mul_of_nonneg_left hx1 hb0
      dsimp [a, b] at *
      linarith
    · have := mul_le_mul_of_nonneg_left hx0 hb0
      dsimp [a, b] at *
      linarith


/-- Attainment as well as necessity. This is the precise minimax problem over
all scalar residual polynomials of the given degree on the spectral interval. -/
theorem exists_residual_iff {u v : ℝ} (hu : 0 < u) (huv : u < v) (t : ℕ) (e : ℝ) :
    (∃ P : ℝ[X], P.natDegree ≤ 2^t ∧ P.eval 0 = 1 ∧
      ∀ x ∈ Set.Icc (u^2) (v^2), |P.eval x| ≤ e) ↔ chebRate ((v-u)/(v+u)) t ≤ e := by
  constructor
  · rintro ⟨P, hd, hz, hb⟩
    exact cheb_residual_minimax hu huv t P e hd hz hb
  · intro he
    let a := (v^2+u^2)/2
    let b := (v^2-u^2)/2
    let q := (v-u)/(v+u)
    let w := chebRate q t
    have hv : 0 < v := hu.trans huv
    have hb : 0 < b := by dsimp [b]; nlinarith [mul_pos (sub_pos.mpr huv) (add_pos hv hu)]
    have hq : 0 < q := div_pos (sub_pos.mpr huv) (add_pos hv hu)
    have hw : 0 < w := rate_pos hq t
    let F : ℝ[X] := C (a/b) - C b⁻¹ * X
    let P : ℝ[X] := C w * (T ℝ (2^t : ℕ)).comp F
    have hd : F.natDegree ≤ 1 := natDegree_sub_le_of_le (show (C (a/b)).natDegree ≤ 1 by simp)
      ((natDegree_C_mul_le ..).trans natDegree_X_le)
    have hF (x : ℝ) : F.eval x = (a-x)/b := by
      simp only [F, eval_sub, eval_C, eval_mul, eval_X]
      ring
    have hz : a/b = (1+q^2)/(2*q) := by
      dsimp [a, b, q]
      field_simp [sub_ne_zero.mpr huv.ne', (add_pos hv hu).ne',
        show v^2-u^2 ≠ 0 by nlinarith [mul_pos (sub_pos.mpr huv) (add_pos hv hu)]]
      ring
    refine ⟨P, ?_, ?_, ?_⟩
    · apply (natDegree_C_mul_le ..).trans
      apply natDegree_comp_le.trans
      simpa [natDegree_T] using Nat.mul_le_mul_left (2^t) hd
    · simp only [P, eval_mul, eval_C, eval_comp, hF, sub_zero, hz, cheb_exterior_eval hq]
      exact mul_inv_cancel₀ hw.ne'
    · intro x hx
      have hlo : -1 ≤ (a-x)/b := (le_div_iff₀ hb).mpr (by dsimp [a,b]; linarith [hx.2])
      have hhi : (a-x)/b ≤ 1 := (div_le_iff₀ hb).mpr (by dsimp [a,b]; linarith [hx.1])
      have hT : |(T ℝ (2^t : ℕ)).eval ((a-x)/b)| ≤ 1 := by
        rw [← Real.cos_arccos hlo hhi, T_real_cos]
        exact Real.abs_cos_le_one _
      simp only [P, eval_mul, eval_C, eval_comp, hF, abs_mul, abs_of_pos hw]
      exact (mul_le_mul_of_nonneg_left hT hw.le).trans ((mul_one w).le.trans he)

end RigorousNN.Autoregressive.ParallelIteration
