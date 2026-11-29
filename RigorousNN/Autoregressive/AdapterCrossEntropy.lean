/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
module

public import RigorousNN.Autoregressive.CenteredAdapter

/-!
# A rank obstruction in cross-entropy with no predicted probability floor

Squaring a logit residual overpenalizes extreme errors compared with
cross-entropy. A quadratic-over-linear penalty supplies a global lower bound
and retains the local quadratic rate near an exact fit.
-/

@[expose] public section

open Matrix
open scoped BigOperators Matrix

namespace RigorousNN.Autoregressive.Attention

private theorem exp_quadratic_over_linear {t : ℝ} (ht : 0 ≤ t) :
    t ^ 2 ≤ 2 * (1+t) * (t - 1 + Real.exp (-t)) := by
  let f (x : ℝ) := x^2 - 2 + 2*(1+x)*Real.exp (-x)
  have hd (x : ℝ) : HasDerivAt f (2*x*(1-Real.exp (-x))) x := by
    have he := (Real.hasDerivAt_exp (-x)).comp x (hasDerivAt_id x).neg
    have hh := ((((hasDerivAt_id x).pow 2).sub_const 2).add
      ((((hasDerivAt_id x).const_add 1).const_mul 2).mul he))
    convert hh using 1
    · rfl
    · simp
      ring
  have hmon := monotone_of_hasDerivAt_nonneg hd (fun x => by
    rcases le_total 0 x with hx | hx
    · exact mul_nonneg (by linarith) (sub_nonneg.mpr (Real.exp_le_one_iff.mpr (by linarith)))
    · exact mul_nonneg_of_nonpos_of_nonpos (by linarith)
        (sub_nonpos.mpr (Real.one_le_exp_iff.mpr (by linarith))))
  have h := hmon ht
  dsimp [f] at h
  rw [neg_zero, Real.exp_zero] at h
  nlinarith only [h]

private noncomputable def scalarEntropy (p q : ℝ) : ℝ := p * (Real.log p - Real.log q) - p + q

private theorem scalarEntropy_nonneg {p q : ℝ} (hp : 0 < p) (hq : 0 < q) :
    0 ≤ scalarEntropy p q :=
  (mul_nonneg (by positivity) (sq_nonneg _)).trans (scalar_log_error_lower hp hq)

private theorem target_log_error {p q : ℝ} (hp : 0 < p) (hq : 0 < q) :
    p * (Real.log p - Real.log q)^2 ≤
      2*(1 + |Real.log p - Real.log q|)*scalarEntropy p q := by
  rcases le_total p q with he | he
  · have h := scalar_log_error_lower hp hq
    rw [min_eq_left he] at h
    have hn := mul_nonneg (abs_nonneg (Real.log p - Real.log q)) (scalarEntropy_nonneg hp hq)
    unfold scalarEntropy at *
    nlinarith only [h, hn]
  · let t := Real.log p - Real.log q
    have ht : 0 ≤ t := sub_nonneg.mpr (Real.log_le_log hq he)
    have hex : p * Real.exp (-t) = q := by
      rw [show -t = Real.log q - Real.log p by dsimp [t]; ring, Real.exp_sub, Real.exp_log hq,
        Real.exp_log hp]
      field_simp
    have h := mul_le_mul_of_nonneg_left (exp_quadratic_over_linear ht) hp.le
    change p*t^2 ≤ 2*(1+|t|)*(p*t-p+q)
    rw [abs_of_nonneg ht]
    nlinarith only [h, hex, congrArg (t * ·) hex]

/-- A quadratic penalty near zero and a linear penalty in the norm at large error. -/
noncomputable def scorePenalty (e : ℝ) : ℝ := e / (1 + Real.sqrt e)

theorem scorePenalty_mono {a b : ℝ} (ha : 0 ≤ a) (hab : a ≤ b) :
    scorePenalty a ≤ scorePenalty b := by
  let u := Real.sqrt a
  let v := Real.sqrt b
  have h0 : 0 ≤ u := Real.sqrt_nonneg _
  have h1 : 0 ≤ v := Real.sqrt_nonneg _
  have huv : u ≤ v := Real.sqrt_le_sqrt hab
  have hua : u^2 = a := Real.sq_sqrt ha
  have hvb : v^2 = b := Real.sq_sqrt (ha.trans hab)
  change a/(1+u) ≤ b/(1+v)
  apply (div_le_div_iff₀ (by linarith) (by linarith)).mpr
  rw [← hua, ← hvb]
  nlinarith only [mul_nonneg (sub_nonneg.mpr huv) (mul_nonneg h0 h1), hua, hvb, hab]

/-- A prediction with arbitrarily small positive entries still pays for its
centered score error, as long as the *target* probabilities exceed the stated
floor. The penalty is applied to the full squared error across observations. -/
theorem centered_target_KL_lower {m n : ℕ} (ref : Fin n) (P Q : Matrix (Fin m) (Fin n) ℝ)
    (hp : ∀ i j, 0 < P i j) (hq : ∀ i j, 0 < Q i j)
    (hs : ∀ i, ∑ j, P i j = 1) (ht : ∀ i, ∑ j, Q i j = 1)
    {a : ℝ} (ha : 0 ≤ a) (hf : ∀ i j, a ≤ P i j) :
    let d i j := Real.log (Q i j) - Real.log (P i j)
    a/2 * scorePenalty (∑ i, ∑ j, (centerScores (d i) j)^2) ≤ ∑ i, rowKL (P i) (Q i) := by
  let d i j := Real.log (Q i j) - Real.log (P i j)
  let e := ∑ i, ∑ j, (d i j)^2
  have he : 0 ≤ e := by dsimp only [e]; positivity
  have hE (i j) : (d i j)^2 ≤ e :=
    (Finset.single_le_sum (fun k _ => sq_nonneg (d i k)) (Finset.mem_univ j)).trans
      (Finset.single_le_sum (fun k _ => Finset.sum_nonneg fun l _ => sq_nonneg (d k l))
        (Finset.mem_univ i))
  have hpt (i j) : a * (d i j)^2 ≤
      2*(1+Real.sqrt e)*scalarEntropy (P i j) (Q i j) := by
    have h1 := target_log_error (hp i j) (hq i j)
    have h2 : |d i j| ≤ Real.sqrt e := by
      rw [← Real.sqrt_sq_eq_abs]
      exact Real.sqrt_le_sqrt (hE i j)
    have hsym : Real.log (P i j) - Real.log (Q i j) = -d i j := by dsimp [d]; ring
    rw [hsym, neg_sq, abs_neg] at h1
    exact (mul_le_mul_of_nonneg_right (hf i j) (sq_nonneg _)).trans
      (h1.trans (mul_le_mul_of_nonneg_right (by linarith) (scalarEntropy_nonneg (hp i j) (hq i j))))
  have hsum := Finset.sum_le_sum (s := Finset.univ) (fun i _ =>
    Finset.sum_le_sum (s := Finset.univ) (fun j _ => hpt i j))
  simp only [← Finset.mul_sum] at hsum
  have hKL (i : Fin m) : ∑ j, scalarEntropy (P i j) (Q i j) = rowKL (P i) (Q i) := by
    simp [scalarEntropy, rowKL, Finset.sum_add_distrib, Finset.sum_sub_distrib, hs, ht]
  simp only [hKL] at hsum
  have hn : 0 < n := by have := ref.isLt; omega
  have hcent : (∑ i, ∑ j, (centerScores (d i) j)^2) ≤ e := by
    apply Finset.sum_le_sum
    intro i _
    have h := centered_pythagoras hn (d i) 0
    simp only [sub_zero] at h
    exact h ▸ le_add_of_nonneg_right (by positivity)
  apply (mul_le_mul_of_nonneg_left (scorePenalty_mono (by positivity) hcent) (by positivity)).trans
  change a/2 * (e/(1+Real.sqrt e)) ≤ _
  rw [← mul_div_assoc, div_le_iff₀ (by positivity)]
  change a*e ≤ 2*(1+Real.sqrt e)*_ at hsum
  linarith only [hsum]

/-- One spectral computation gives two-sided rank certificates in actual
cross-entropy. The lower bound covers every rank-limited update, including
ones that drive a predicted probability arbitrarily close to zero. -/
theorem frozen_rank_crossEntropy {m n p d : ℕ} (X : Matrix (Fin m) (Fin p) ℝ)
    (W : Matrix (Fin p) (Fin d) ℝ) (K : Matrix (Fin n) (Fin d) ℝ) (ref : Fin n) :
    let Y := K.transpose * scoreProjection n
    ∃ (G : Matrix (Fin p) (Fin m) ℝ) (H : Matrix (Fin n) (Fin d) ℝ),
      ∀ (P : Matrix (Fin m) (Fin n) ℝ), (∀ i j, 0 < P i j) → (∀ i, ∑ j, P i j = 1) →
      ∀ r : ℕ, let R := (logScores P - X * W * K.transpose) * scoreProjection n
        let C := (X * G) * R * (H * Y)
        let e := fitLoss R C + singularTail C r
        (∃ B, B.rank ≤ r ∧ fitLoss R (X * B * Y) = e ∧
          (∑ i, rowKL (P i) (projectedHead X (W + B) K i)) ≤ e/4) ∧
        (∀ (B : Matrix (Fin p) (Fin d) ℝ), B.rank ≤ r → ∀ a : ℝ, 0 ≤ a →
          (∀ i j, a ≤ P i j) → a/2 * scorePenalty e ≤
            ∑ i, rowKL (P i) (projectedHead X (W + B) K i)) := by
  let Y := K.transpose * scoreProjection n
  obtain ⟨G, H, h⟩ := exists_optimal_spectral_adapter X Y
  refine ⟨G, H, fun P hp hs r => ?_⟩
  let R := (logScores P - X * W * K.transpose) * scoreProjection n
  obtain ⟨B, hb, he, hmin⟩ := h R r
  constructor
  · refine ⟨B, hb, he, ?_⟩
    have hf (i j) : 0 ≤ min (P i j) (projectedHead X (W + B) K i j) :=
      le_min (hp i j).le ((projectedHead_row X (W + B) K ref i).1 j).le
    exact (centered_adapter_KL X W B K P ref hp hs le_rfl hf).2.trans_eq (congrArg (· / 4) he)
  · intro Z hz a ha hf
    have hP := projectedHead_row X (W + Z) K ref
    have lo := centered_target_KL_lower ref P _ hp (fun i => (hP i).1) hs (fun i => (hP i).2) ha hf
    dsimp only at lo
    rw [← centered_adapter_loss X W Z K P ref] at lo
    apply le_trans _ lo
    apply mul_le_mul_of_nonneg_left _ (by positivity)
    rw [← he]
    exact scorePenalty_mono (fitLoss_nonneg _ _) (hmin Z hz)

end RigorousNN.Autoregressive.Attention
