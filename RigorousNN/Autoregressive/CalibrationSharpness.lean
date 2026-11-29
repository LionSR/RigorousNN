/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
module

public import RigorousNN.Autoregressive.AdapterCrossEntropy
public import Mathlib.Analysis.SpecialFunctions.Trigonometric.DerivHyp

/-!
# Sharpness of softmax cross-entropy calibration

On two keys, the uniform target and opposite logits have centered squared
error 2t² and KL equal to log(cosh t). This witnesses the exact upper
constant and explains the linear large-error regime of a global lower bound.
-/

@[expose] public section

open Matrix

namespace RigorousNN.Autoregressive.Attention

/-- A single scalar query reading two opposite logits. -/
noncomputable def oppositeRow (t : ℝ) : Fin 2 → ℝ :=
  softmax (fun (_ : Unit) (j : Fin 2) => if j = 0 then t else -t) ()

/-- Squared centered-logit error of two positive rows. -/
noncomputable def rowScoreError {n : ℕ} (p q : Fin n → ℝ) : ℝ :=
  ∑ j, (centerScores (fun l => Real.log (q l) - Real.log (p l)) j)^2

/-- Exact centered squared error and KL, for every real logit magnitude. -/
theorem opposite_calibration (t : ℝ) :
    rowScoreError (fun _ => 1/2) (oppositeRow t) = 2*t^2 ∧
      rowKL (fun _ => 1/2) (oppositeRow t) = Real.log (Real.cosh t) := by
  let Z := Real.exp t + Real.exp (-t)
  have hZ : 0 < Z := by dsimp [Z]; positivity
  have h0 : Real.log (oppositeRow t 0) = t - Real.log Z := by
    simp [oppositeRow, softmax, Fin.sum_univ_two, Z, Real.log_div, hZ.ne']
  have h1 : Real.log (oppositeRow t 1) = -t - Real.log Z := by
    simp [oppositeRow, softmax, Fin.sum_univ_two, Z, Real.log_div, hZ.ne']
  have hlog : Real.log (Real.cosh t) = Real.log Z - Real.log 2 := by
    rw [Real.cosh_eq]
    exact Real.log_div hZ.ne' (by norm_num)
  constructor
  · simp only [rowScoreError, centerScores, scoreMean, Fin.sum_univ_two, h0, h1, Nat.cast_ofNat]
    ring
  · rw [rowKL, Fin.sum_univ_two, h0, h1, hlog, Real.log_div (by norm_num) (by norm_num),
      Real.log_one]
    ring

private theorem log_cosh_bounds {t : ℝ} (ht : 0 ≤ t) :
    t^2 / (2+t^2) ≤ Real.log (Real.cosh t) ∧ Real.log (Real.cosh t) ≤ t := by
  have hs := Real.self_le_sinh_iff.mpr (by linarith : 0 ≤ t/2)
  have h := Real.cosh_two_mul (t/2)
  rw [show 2*(t/2) = t by ring, Real.cosh_sq] at h
  have hs2 := pow_le_pow_left₀ (by linarith : 0 ≤ t/2) hs 2
  have hlo : 1+t^2/2 ≤ Real.cosh t := by nlinarith only [h, hs2]
  have hp : 0 < 1+t^2/2 := by positivity
  have hl := Real.one_sub_inv_le_log_of_pos hp
  have hfrac : t^2/(2+t^2) = 1-(1+t^2/2)⁻¹ := by
    field_simp
    ring
  have he : Real.cosh t ≤ Real.exp t := by
    rw [Real.cosh_eq]
    linarith [Real.exp_le_exp.mpr (show -t ≤ t by linarith)]
  exact ⟨hfrac ▸ hl.trans (Real.log_le_log hp hlo), (Real.log_le_log (Real.cosh_pos _) he).trans_eq
    (Real.log_exp t)⟩

/-- Every constant strictly below 1/4 fails as a uniform upper bound for KL
divided by squared centered logit error, already on binary rows. -/
theorem sharp_KL_upper {c : ℝ} (hc : c < 1 / 4) :
    ∃ t : ℝ, 0 < t ∧ c * rowScoreError (fun _ => 1/2) (oppositeRow t) <
      rowKL (fun _ => 1/2) (oppositeRow t) := by
  let t := min 1 (1-4*c)
  have ht : 0 < t := lt_min (by norm_num) (by linarith)
  have ht1 : t ≤ 1 := min_le_left ..
  have ht2 : t ≤ 1-4*c := min_le_right ..
  refine ⟨t, ht, ?_⟩
  rw [(opposite_calibration t).1, (opposite_calibration t).2]
  apply lt_of_lt_of_le _ (log_cosh_bounds ht.le).1
  apply (lt_div_iff₀ (by positivity)).mpr
  have ht3 : 2*c*t^2 < t := by
    have hprod := mul_lt_mul_of_pos_right hc (sq_pos_of_pos ht)
    nlinarith only [hprod, mul_nonneg ht.le (sub_nonneg.mpr ht1), ht]
  have hz : 2*c*(2+t^2) < 1 := by linarith
  nlinarith only [mul_lt_mul_of_pos_right hz (sq_pos_of_pos ht)]

/-- Even the uniform target admits no strictly positive quadratic lower
constant for all logits. A lower guarantee must account for large errors. -/
theorem no_global_quadratic_KL_lower {c : ℝ} (hc : 0 < c) :
    ∃ t : ℝ, rowKL (fun _ => 1/2) (oppositeRow t) <
      c * rowScoreError (fun _ => 1/2) (oppositeRow t) := by
  let t := 1/c
  have ht : 0 < t := by dsimp [t]; positivity
  refine ⟨t, ?_⟩
  rw [(opposite_calibration t).1, (opposite_calibration t).2]
  apply lt_of_le_of_lt (log_cosh_bounds ht.le).2
  dsimp only [t]
  field_simp
  linarith

end RigorousNN.Autoregressive.Attention
