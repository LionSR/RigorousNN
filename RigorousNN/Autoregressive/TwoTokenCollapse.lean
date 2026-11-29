/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
module

public import RigorousNN.Autoregressive.SoftmaxCollapse

/-!
# Exact finite-depth contraction of a two-token content-only head

The identity query, key and value projections produce scores `xᵢxⱼ`. Two
opposite scalar tokens remain opposite under a tied block and any convex
own-token skip. Their diameter follows the sharp softmax contrast recurrence
with equality at every finite depth.
-/

@[expose] public section

namespace RigorousNN.Autoregressive.Collapse

/-- Two opposite scalar values. -/
def antipodal (a : ℝ) : Fin 2 → ℝ := ![a, -a]

/-- A single bidirectional content-only head, including a convex scalar skip
when `0 ≤ γ ≤ 1`. Query, key and value are all the input identity. -/
noncomputable def twoTokenStep (γ : ℝ) (x : Fin 2 → ℝ) (i : Fin 2) : ℝ :=
  (1 - γ)*x i + γ*softmaxAverage (fun j => x i*x j) x

theorem twoTokenStep_eq_contentHead (γ : ℝ) (x : Fin 2 → ℝ) (i : Fin 2) :
    twoTokenStep γ x i = (1 - γ)*x i + γ*contentHead x x x i := by
  simp [twoTokenStep, contentHead, mul_comm]

/-- The exact amplitude map of the tied head on an antipodal pair. -/
noncomputable def twoTokenAmplitude (γ a : ℝ) : ℝ :=
  a * (1 - γ + γ * contrastGain (4*a^2))

private theorem pair_algebra (E a : ℝ) (hE : 0 < E) :
    (E * a + E⁻¹ * (-a)) / (E + E⁻¹) = a * ((E^2-1)/(E^2+1)) := by
  have hsum : 0 < E + E⁻¹ := by positivity
  have hs : 0 < E^2 + 1 := by positivity
  field_simp
  ring

private theorem pair_read (a : ℝ) (i : Fin 2) :
    softmaxAverage (fun j => antipodal a i * antipodal a j) (antipodal a) =
      antipodal a i * contrastGain (4*a^2) := by
  let E := Real.exp (a^2)
  have hE : 0 < E := Real.exp_pos _
  have hg : contrastGain (4*a^2) = (E^2-1)/(E^2+1) := by
    rw [contrastGain, show 4*a^2/2 = a^2+a^2 by ring, Real.exp_add]
    simp only [E, sq]
  have hp := pair_algebra E a hE
  have hn := pair_algebra E (-a) hE
  fin_cases i
  · simpa [softmaxAverage, antipodal, Fin.sum_univ_two, hg, E, ← sq, Real.exp_neg] using hp
  · simp only [neg_neg] at hn
    simpa [softmaxAverage, antipodal, Fin.sum_univ_two, hg, E, ← sq, Real.exp_neg, add_comm]
      using hn

/-- One ordinary scalar self-attention block attains the sharp contraction
coefficient on the two-token pair. -/
theorem twoTokenStep_antipodal (γ a : ℝ) :
    twoTokenStep γ (antipodal a) = antipodal (twoTokenAmplitude γ a) := by
  funext i
  rw [twoTokenStep, pair_read]
  fin_cases i <;> simp [antipodal, twoTokenAmplitude] <;> ring

/-- The tied pair attains the scalar recurrence at every finite depth. -/
theorem twoToken_iterate_antipodal (γ a : ℝ) (t : ℕ) :
    (twoTokenStep γ)^[t] (antipodal a) = antipodal ((twoTokenAmplitude γ)^[t] a) := by
  induction t with
  | zero => rfl
  | succ t ih =>
    rw [Function.iterate_succ_apply', ih, twoTokenStep_antipodal, Function.iterate_succ_apply']

/-- The actual distance between the tokens of a finite-depth tied run. -/
noncomputable def twoTokenDiameter (γ a : ℝ) (t : ℕ) : ℝ :=
  let x := (twoTokenStep γ)^[t] (antipodal a)
  |x 0 - x 1|

theorem twoTokenDiameter_eq (γ a : ℝ) (t : ℕ) :
    twoTokenDiameter γ a t = 2 * |(twoTokenAmplitude γ)^[t] a| := by
  unfold twoTokenDiameter
  rw [twoToken_iterate_antipodal]
  let b := (twoTokenAmplitude γ)^[t] a
  change |b - (-b)| = 2 * |b|
  rw [sub_neg_eq_add, ← two_mul, abs_mul, abs_of_pos (by norm_num : (0:ℝ)<2)]

private theorem pair_gain_positive {a : ℝ} (ha : a ≠ 0) : 0 < contrastGain (4*a^2) := by
  apply div_pos _ (by positivity)
  apply sub_pos.mpr
  exact Real.one_lt_exp_iff.mpr (by positivity)

/-- The sharp diameter envelope is attained at every repeat, simultaneously
for one fixed block; the logit contrast is the current diameter squared. -/
theorem twoTokenDiameter_succ {γ : ℝ} (hγ : γ ∈ Set.Icc 0 1) (a : ℝ) (t : ℕ) :
    twoTokenDiameter γ a (t+1) = twoTokenDiameter γ a t *
      (1 - γ + γ * contrastGain ((twoTokenDiameter γ a t)^2)) := by
  let b := (twoTokenAmplitude γ)^[t] a
  have hn : 0 ≤ 1-γ+γ*contrastGain (4*b^2) := add_nonneg (sub_nonneg.mpr hγ.2)
    (mul_nonneg hγ.1 (gain_nonneg (by positivity)))
  rw [twoTokenDiameter_eq, twoTokenDiameter_eq, Function.iterate_succ_apply']
  change 2*|b*(1-γ+γ*contrastGain (4*b^2))| = _
  rw [abs_mul, abs_of_nonneg hn]
  change _ = 2 * |b| * (1-γ+γ*contrastGain ((2*|b|)^2))
  have hs : (2*|b|)^2 = 4*b^2 := by rw [mul_pow, sq_abs]; norm_num
  rw [hs]
  ring

/-- A convex skip and a finite number of iterations cannot merge two
nonidentical antipodal tokens exactly, including at full attention weight. -/
theorem twoTokenDiameter_pos {γ a : ℝ} (hγ : γ ∈ Set.Icc 0 1) (ha : a ≠ 0) (t : ℕ) :
    0 < twoTokenDiameter γ a t := by
  rw [twoTokenDiameter_eq]
  refine mul_pos (by norm_num) (abs_pos.mpr ?_)
  induction t with
  | zero => exact ha
  | succ t ih =>
    rw [Function.iterate_succ_apply', twoTokenAmplitude]
    apply mul_ne_zero ih
    apply ne_of_gt
    by_cases hz : γ = 0
    · simp [hz]
    · exact add_pos_of_nonneg_of_pos (sub_nonneg.mpr hγ.2)
        (mul_pos (lt_of_le_of_ne hγ.1 (Ne.symm hz)) (pair_gain_positive ih))

/-- The leading cubic coefficient of the pure-head diameter is sharp:
the lower and upper factors both tend to `1/4` as the input diameter tends
to zero. -/
theorem twoToken_pure_cubic_bounds (a : ℝ) (t : ℕ) :
    let d := twoTokenDiameter 1 a t
    d^3 / (4 + d^2) ≤ twoTokenDiameter 1 a (t+1) ∧ twoTokenDiameter 1 a (t+1) ≤ d^3 / 4 := by
  let d := twoTokenDiameter 1 a t
  have hd : 0 ≤ d := by dsimp [d]; rw [twoTokenDiameter_eq]; positivity
  have hlow : d^2 / (4+d^2) ≤ contrastGain (d^2) := by
    rw [contrastGain, div_le_div_iff₀ (by positivity) (by positivity)]
    nlinarith only [Real.add_one_le_exp (d^2/2)]
  have hhi := gain_le_quarter (sq_nonneg d)
  dsimp only
  rw [twoTokenDiameter_succ (by norm_num : (1:ℝ) ∈ Set.Icc 0 1)]
  change d^3 / (4+d^2) ≤ d*(1-1+1*contrastGain (d^2)) ∧
    d*(1-1+1*contrastGain (d^2)) ≤ d^3/4
  simp only [sub_self, zero_add, one_mul]
  constructor
  · calc
      _ = d * (d^2 / (4+d^2)) := by ring
      _ ≤ _ := mul_le_mul_of_nonneg_left hlow hd
  · exact (mul_le_mul_of_nonneg_left hhi hd).trans_eq (by ring)

/-- The unskipped pair contracts at least cubically at each step. The
resulting power `3^t` quantifies its small-diameter finite-depth convergence. -/
theorem twoToken_pure_power (a : ℝ) (t : ℕ) :
    twoTokenDiameter 1 a t ≤ 2 * |a| ^ (3 ^ t) := by
  have amp (u : ℝ) : |twoTokenAmplitude 1 u| ≤ |u|^3 := by
    have hn := gain_nonneg (by positivity : 0 ≤ 4*u^2)
    have hu := gain_le_quarter (by positivity : 0 ≤ 4*u^2)
    rw [twoTokenAmplitude, sub_self, one_mul, zero_add, abs_mul, abs_of_nonneg hn]
    calc
      _ ≤ |u| * u^2 := mul_le_mul_of_nonneg_left (by linarith) (abs_nonneg _)
      _ = _ := by rw [← sq_abs u]; ring
  rw [twoTokenDiameter_eq]
  apply mul_le_mul_of_nonneg_left _ (by norm_num)
  induction t with
  | zero => simp
  | succ t ih =>
    rw [Function.iterate_succ_apply', pow_succ 3 t, pow_mul]
    exact (amp _).trans (pow_le_pow_left₀ (abs_nonneg _) ih 3)

/-- A fixed own-token skip contributes a geometric lower bound, independently
of the attention logits. -/
theorem twoToken_skip_lower {γ : ℝ} (hγ : γ ∈ Set.Icc 0 1) (a : ℝ) (t : ℕ) :
    (1 - γ)^t * (2 * |a|) ≤ twoTokenDiameter γ a t := by
  induction t with
  | zero => simp [twoTokenDiameter_eq]
  | succ t ih =>
    rw [twoTokenDiameter_succ hγ, pow_succ]
    have hd : 0 ≤ twoTokenDiameter γ a t := by rw [twoTokenDiameter_eq]; positivity
    have hg : 0 ≤ contrastGain ((twoTokenDiameter γ a t)^2) := gain_nonneg (sq_nonneg _)
    have hskip := mul_le_mul_of_nonneg_right ih (sub_nonneg.mpr hγ.2)
    nlinarith only [hskip, mul_nonneg hd (mul_nonneg hγ.1 hg)]

end RigorousNN.Autoregressive.Collapse
