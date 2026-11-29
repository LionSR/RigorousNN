/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
module

public import RigorousNN.Autoregressive.SoftmaxPerturbation
public import Mathlib.Analysis.InnerProductSpace.Basic
public import Mathlib.Analysis.SpecialFunctions.Log.Basic

/-!
# Sharp diameter contraction of pure softmax attention

Compare two full attention rows on the same keys and values. The relevant
quantity is the oscillation of their score difference, which eliminates both
rowwise shifts and shared key biases. In a content-only dot-product head it
is bounded by the product of the query and key diameters. This gives the
cubic small-diameter contraction behind rank collapse in pure attention.
-/

@[expose] public section

open Finset

namespace RigorousNN.Autoregressive.Collapse

/-- The output-diameter factor from a bound on the range of the row logit difference.
It is equal to the hyperbolic tangent of one quarter that bound. -/
noncomputable def contrastGain (D : ℝ) : ℝ :=
  (Real.exp (D/2) - 1) / (Real.exp (D/2) + 1)

theorem gain_nonneg {D : ℝ} (hD : 0 ≤ D) : 0 ≤ contrastGain D :=
  div_nonneg (sub_nonneg.mpr (Real.one_le_exp_iff.mpr (by linarith))) (by positivity)

theorem gain_le_quarter {D : ℝ} (hD : 0 ≤ D) : contrastGain D ≤ D/4 := by
  let x := Real.exp (D/2)-1
  have hx : 0 ≤ x := sub_nonneg.mpr (Real.one_le_exp_iff.mpr (by linarith))
  have h := Real.le_log_one_add_of_nonneg hx
  rw [show 1+x = Real.exp (D/2) by dsimp [x]; ring, Real.log_exp] at h
  rw [div_le_iff₀ (by linarith)] at h
  rw [contrastGain, div_le_iff₀ (by positivity)]
  dsimp [x] at h
  linarith only [h]

variable {I : Type*} [Fintype I] [Nonempty I]

private theorem read_affine (s x : I → ℝ) (w b : ℝ) :
    softmaxAverage s (fun j => w*x j+b) = w * softmaxAverage s x + b := by
  have hden : 0 < ∑ j, Real.exp (s j) := sum_pos (fun i _ => Real.exp_pos _) univ_nonempty
  simp only [softmaxAverage, mul_add, sum_add_distrib, ← sum_mul]
  rw [show (∑ j, Real.exp (s j) * (w*x j)) = (∑ j, Real.exp (s j)*x j)*w by
    rw [sum_mul]; apply sum_congr rfl; intro i _; ring]
  field_simp

/-- Uniform row-comparison bound for completely arbitrary real scores and
values. Both input assumptions are invariant under adding a common shift. -/
theorem row_contrast (s t v : I → ℝ) {D V : ℝ} (hD : 0 ≤ D) (hV : 0 ≤ V)
    (hs : ∀ a b, |(t a - s a) - (t b - s b)| ≤ D)
    (hv : ∀ a b, |v a - v b| ≤ V) :
    |softmaxAverage t v - softmaxAverage s v| ≤ V * contrastGain D := by
  let diff i := t i - s i
  obtain ⟨lo, _, hlo⟩ := exists_min_image univ diff univ_nonempty
  obtain ⟨u, _, hu⟩ := exists_min_image univ v univ_nonempty
  let b := diff lo + D/2
  have hshift (i : I) : |t i-(s i+b)| ≤ D/2 := by
    obtain ⟨_, hh⟩ := abs_le.mp (hs i lo)
    have he : diff lo ≤ diff i := hlo i (mem_univ _)
    dsimp [b, diff] at *
    exact abs_le.mpr ⟨by linarith, by linarith⟩
  by_cases hz : V = 0
  · subst V
    have he : v = fun _ => v u := funext fun i => sub_eq_zero.mp
      (abs_nonpos_iff.mp (hv i u))
    have hc (a : I → ℝ) : softmaxAverage a v = v u := by
      simpa only [zero_mul, zero_add, ← he] using read_affine a v 0 (v u)
    rw [hc, hc, sub_self, abs_zero, zero_mul]
  · have hpos : 0 < V := lt_of_le_of_ne hV (Ne.symm hz)
    let x i := 2*(v i - v u)/V-1
    have hx (i : I) : |x i| ≤ 1 := by
      have h1 := hu i (mem_univ _)
      have h2 := (abs_le.mp (hv i u)).2
      apply abs_le.mpr
      constructor
      · dsimp [x]; linarith [div_nonneg (by linarith : 0 ≤ 2*(v i - v u)) hV]
      · dsimp [x]; linarith [(div_le_iff₀ hpos).mpr (by linarith : 2*(v i - v u) ≤ 2*V)]
    have h := Streaming.softmax_perturbation s t x x b (D/2) 0 (by linarith) hshift hx (by simp)
    simp only [zero_add] at h
    change |softmaxAverage t x - softmaxAverage s x| ≤ 2 * contrastGain D at h
    have hv' : v = fun i => V/2*x i+(v u+V/2) := by
      funext i
      dsimp [x]
      field_simp
      ring
    conv_lhs => rw [hv', read_affine, read_affine]
    rw [show V/2 * softmaxAverage t x + (v u+V/2) - (V/2 * softmaxAverage s x + (v u+V/2)) =
      V/2 * (softmaxAverage t x-softmaxAverage s x) by ring, abs_mul, abs_of_nonneg (by positivity)]
    exact (mul_le_mul_of_nonneg_left h (by positivity : 0 ≤ V/2)).trans_eq (by ring)

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-- Ordinary, unmasked real dot-product attention reading a scalar value coordinate. -/
noncomputable def contentHead (q k : I → E) (v : I → ℝ) : I → ℝ :=
  fun i => softmaxAverage (fun j => inner ℝ (q i) (k j)) v

/-- A single formula covers all context lengths and all Hilbert query/key spaces.
Bound each output coordinate separately for vector-valued values. -/
theorem content_head_contrast (q k : I → E) (v : I → ℝ) {Q K V : ℝ}
    (hQ : 0 ≤ Q) (hK : 0 ≤ K) (hV : 0 ≤ V)
    (hq : ∀ i j, ‖q i - q j‖ ≤ Q) (hk : ∀ i j, ‖k i - k j‖ ≤ K)
    (hv : ∀ i j, |v i - v j| ≤ V) (a b : I) :
    |contentHead q k v a - contentHead q k v b| ≤ V * contrastGain (Q*K) := by
  apply row_contrast _ _ _ (mul_nonneg hQ hK) hV _ hv
  intro i j
  rw [← inner_sub_left, ← inner_sub_left, ← inner_sub_right]
  exact (abs_real_inner_le_norm _ _).trans (mul_le_mul (hq _ _) (hk _ _) (norm_nonneg _) hQ)

/-- Free of additive terms: if the query/key/value diameters are proportional
to the current token diameter, then output diameter is at most cubic in it. -/
theorem content_head_cubic (q k : I → E) (v : I → ℝ) {Q K V : ℝ}
    (hQ : 0 ≤ Q) (hK : 0 ≤ K) (hV : 0 ≤ V)
    (hq : ∀ i j, ‖q i - q j‖ ≤ Q) (hk : ∀ i j, ‖k i - k j‖ ≤ K)
    (hv : ∀ i j, |v i - v j| ≤ V) (a b : I) :
    |contentHead q k v a - contentHead q k v b| ≤ V * Q * K / 4 := by
  exact (content_head_contrast q k v hQ hK hV hq hk hv a b).trans
    ((mul_le_mul_of_nonneg_left (gain_le_quarter (mul_nonneg hQ hK)) hV).trans_eq (by ring))

end RigorousNN.Autoregressive.Collapse
