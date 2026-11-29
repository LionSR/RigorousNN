/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
module

public import RigorousNN.Autoregressive.AdapterProbabilityError
public import RigorousNN.Autoregressive.AdapterSpectralError
public import Mathlib.Analysis.Calculus.Deriv.MeanValue

/-!
# Reference-free calibration error for low-rank attention updates

Centering each row minimizes squared logit error over all invisible shifts.
The resulting spectral training objective upper-bounds excess cross-entropy.
Conversely, a probability floor gives a lower bound in the same geometry.
-/

@[expose] public section

open Matrix
open scoped BigOperators Matrix

namespace RigorousNN.Autoregressive.Attention

private theorem exp_reverse_quadratic {t : ℝ} (ht : 0 ≤ t) :
    t^2 / 2 ≤ 1 + (t-1) * Real.exp t := by
  let f (x : ℝ) := 1 + (x-1) * Real.exp x - x^2/2
  have hd (x : ℝ) : HasDerivAt f (x * (Real.exp x - 1)) x := by
    dsimp only [f]
    have hh := (((hasDerivAt_id x).sub_const 1 |>.mul (Real.hasDerivAt_exp x)).const_add 1 |>.sub
      (((hasDerivAt_id x).pow 2).div_const 2))
    convert hh using 1
    · rfl
    · simp
      ring
  have hm := monotone_of_hasDerivAt_nonneg hd (fun x => by
    rcases le_total 0 x with hx | hx
    · exact mul_nonneg hx (sub_nonneg.mpr (Real.one_le_exp_iff.mpr hx))
    · exact mul_nonneg_of_nonpos_of_nonpos hx (sub_nonpos.mpr (Real.exp_le_one_iff.mpr hx)))
  have h := hm ht
  dsimp [f] at h
  simp only [sub_zero, zero_sub, zero_pow (by decide : 2 ≠ 0),
    Real.exp_zero, mul_one, zero_div] at h
  linarith

/-- A lower quadratic bound on the positive scalar relative entropy, in log
coordinates. It uses the smaller endpoint probability. -/
theorem scalar_log_error_lower {p q : ℝ} (hp : 0 < p) (hq : 0 < q) :
    min p q / 2 * (Real.log p - Real.log q)^2 ≤
      p * (Real.log p - Real.log q) - p + q := by
  rcases le_total p q with he | he
  · let t := Real.log q - Real.log p
    have ht : 0 ≤ t := sub_nonneg.mpr (Real.log_le_log hp he)
    have hex : p * Real.exp t = q := by
      rw [show Real.exp t = _ from Real.exp_sub _ _, Real.exp_log hq, Real.exp_log hp]
      field_simp
    have hh := mul_le_mul_of_nonneg_left (Real.quadratic_le_exp_of_nonneg ht) hp.le
    rw [hex] at hh
    rw [min_eq_left he]
    dsimp [t] at hh
    nlinarith only [hh]
  · let t := Real.log p - Real.log q
    have ht : 0 ≤ t := sub_nonneg.mpr (Real.log_le_log hq he)
    have hex : q * Real.exp t = p := by
      rw [show Real.exp t = _ from Real.exp_sub _ _, Real.exp_log hp, Real.exp_log hq]
      field_simp
    have hh := mul_le_mul_of_nonneg_left (exp_reverse_quadratic ht) hq.le
    rw [min_eq_right he]
    change q/2*t^2 ≤ p*t-p+q
    nlinarith only [hh, hex, congrArg (t * ·) hex]

/-- Row mean in score space. -/
noncomputable def scoreMean {n : ℕ} (s : Fin n → ℝ) : ℝ := (∑ j, s j) / n

/-- Centering removes exactly the constant score direction invisible to a row. -/
noncomputable def centerScores {n : ℕ} (s : Fin n → ℝ) : Fin n → ℝ := fun j => s j - scoreMean s

/-- Squared logit loss after an arbitrary row shift equals its centered value
plus the exact penalty for that shift. -/
theorem centered_pythagoras {n : ℕ} (hn : 0 < n) (s : Fin n → ℝ) (c : ℝ) :
    ∑ j, (s j - c)^2 = (∑ j, (centerScores s j)^2) + n * (scoreMean s - c)^2 := by
  let m := scoreMean s
  have hm : (n : ℝ)*m = ∑ j, s j := by
    dsimp [m, scoreMean]
    field_simp
  have sumsq (a : ℝ) : ∑ j, (s j - a)^2 = (∑ j, (s j)^2) -
      (∑ j, s j) * (2*a) + n*a^2 := by
    simp_rw [show ∀ j, (s j-a)^2 = (s j)^2 - s j*(2*a) + a^2 from fun j => by ring]
    rw [Finset.sum_add_distrib, Finset.sum_sub_distrib, Finset.sum_mul]
    simp
  change _ = (∑ j, (s j - m)^2) + n * (m-c)^2
  rw [sumsq c, sumsq m, ← hm]
  ring

/-- The squared centered log ratio is equivalent to KL on rows bounded away
from zero. The upper bound also holds when the supplied lower bound is zero. -/
theorem centered_KL_bounds {n : ℕ} (ref : Fin n) (p q : Fin n → ℝ)
    (hp : ∀ j, 0 < p j) (hq : ∀ j, 0 < q j) (hs : ∑ j, p j = 1) (ht : ∑ j, q j = 1)
    {a : ℝ} (ha : 0 ≤ a) (hf : ∀ j, a ≤ min (p j) (q j)) :
    let d j := Real.log (q j) - Real.log (p j)
    let e := ∑ j, (centerScores d j)^2
    a/2 * e ≤ rowKL p q ∧ rowKL p q ≤ e/4 := by
  let d j := Real.log (q j) - Real.log (p j)
  let v := centerScores d
  have hn : 0 < n := by have := ref.isLt; omega
  constructor
  · have h0 : (∑ j, (v j)^2) ≤ ∑ j, (d j)^2 := by
      have h := centered_pythagoras hn d 0
      simp only [sub_zero] at h
      exact h ▸ le_add_of_nonneg_right (by positivity)
    have h1 : ∑ j, (a/2*(d j)^2) ≤ ∑ j, (p j*(Real.log (p j)-Real.log (q j))-p j+q j) := by
      apply Finset.sum_le_sum
      intro j _
      have hj := scalar_log_error_lower (hp j) (hq j)
      rw [show (Real.log (p j) - Real.log (q j))^2 = (d j)^2 by dsimp [d]; ring] at hj
      apply le_trans _ hj
      exact mul_le_mul_of_nonneg_right (by linarith [hf j]) (sq_nonneg _)
    rw [← Finset.mul_sum, Finset.sum_add_distrib, Finset.sum_sub_distrib, hs, ht] at h1
    change a/2 * (∑ j, (v j)^2) ≤ rowKL p q
    exact (mul_le_mul_of_nonneg_left h0 (by positivity)).trans (by simpa [rowKL] using h1)
  · obtain ⟨lo, _, hlo⟩ := Finset.exists_min_image Finset.univ v ⟨ref, Finset.mem_univ _⟩
    obtain ⟨hi, _, hhi⟩ := Finset.exists_max_image Finset.univ v ⟨ref, Finset.mem_univ _⟩
    have h := rowKL_of_logRatio_interval p q hp hq hs ht (-(scoreMean d)) (v lo) (v hi)
      (fun j => ⟨hlo j (Finset.mem_univ _), hhi j (Finset.mem_univ _)⟩)
    have hdiff := difference_sq_le_sum v hi lo
    change rowKL p q ≤ (∑ j, (v j)^2)/4
    linarith

end RigorousNN.Autoregressive.Attention
