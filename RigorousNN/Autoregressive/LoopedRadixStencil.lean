/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
module

public import RigorousNN.Autoregressive.LoopedScalarPrecision

/-!
# The exact scalar noise threshold for rounded positional softmax

For radix equal to alphabet size `m ≥ 2`, rounding each max-shifted
exponential to the nearest multiple of `1/m²` leaves integer weights
`1,m²,m` for left, center, right. A scalar unit-interval alphabet digit at
each value coordinate gives all `m³` equally spaced neighborhood codes
between zero and one. Every strictly subcritical radius
`1/(2(m³−1))` therefore permits exact arbitrary ternary rules.
-/

@[expose] public section

namespace RigorousNN.Autoregressive.LoopedTape.Scalar

/-- Integer units of a stabilized, rounded exponential. -/
def radixUnits (m i j : ℕ) : ℕ :=
  (if j = i then m^2 else 0) + (if j = i+1 then m else 0) + (if j+1 = i then 1 else 0)

private theorem near_left (j : ℕ) : exponent (j+1) j = 2 := by
  simp [exponent, Nat.dist_eq_sub_of_le_right]
private theorem near_right (i : ℕ) : exponent i (i+1) = 1 := by
  simp [exponent, Nat.dist_eq_sub_of_le]
private theorem near_self (i : ℕ) : exponent i i = 0 := by simp [exponent]

/-- The integer stencil is exactly nearest-grid rounding of every unnormalized
exponential of the actual positional dot product after its central score shift. -/
theorem radix_exp_round {w m : ℕ} (hm : 2 ≤ m) (i j : Fin w) :
    ⌊(m : ℝ)^2 * Real.exp (dot m i j - dot m i i) + 1 / 2⌋ = (radixUnits m i.val j.val : ℤ) := by
  have hmpos : (0:ℝ) < m := by exact_mod_cast (show 0 < m by omega)
  rw [exp_dot_shift (by omega)]
  unfold weight radixUnits
  by_cases h0 : j.val = i.val
  · simp only [h0, near_self, pow_zero, mul_one, ↓reduceIte, Nat.left_eq_add, Nat.add_eq_left,
      Nat.one_ne_zero, add_zero]
    apply Int.floor_eq_iff.mpr
    push_cast
    constructor <;> linarith
  by_cases hr : j.val = i.val + 1
  · rw [ite_eq_right h0, ite_eq_left hr, ite_eq_right (by omega : ¬ j.val+1 = i.val)]
    rw [hr, near_right, pow_one, zero_add, add_zero]
    have he : (m:ℝ)^2*(1/m) = m := by field_simp
    rw [he]
    apply Int.floor_eq_iff.mpr
    push_cast
    constructor <;> linarith
  by_cases hl : j.val+1 = i.val
  · rw [ite_eq_right h0, ite_eq_right hr, ite_eq_left hl, zero_add, zero_add, ← hl, near_left]
    have he : (m:ℝ)^2*(1/m)^2 = 1 := by field_simp
    rw [he]
    norm_num
  have hd : 2 ≤ Nat.dist i.val j.val := by
    rcases le_total i.val j.val with h | h
    · rw [Nat.dist_eq_sub_of_le h]
      omega
    · rw [Nat.dist_eq_sub_of_le_right h]
      omega
  have hr0 : (0:ℝ) ≤ 1/m := by positivity
  have hr1 : (1/(m:ℝ)) ≤ 1 := by rw [div_le_one hmpos]; exact_mod_cast (show 1 ≤ m by omega)
  have he := pow_le_pow_of_le_one hr0 hr1 (show 4 ≤ exponent i.val j.val by
    have := far_exponent hd
    omega)
  have hdist : (m:ℝ)^2*(1/m)^exponent i.val j.val ≤ 1/(m:ℝ)^2 := by
    calc
      _ ≤ (m:ℝ)^2*(1/m)^4 := mul_le_mul_of_nonneg_left he (sq_nonneg _)
      _ = _ := by field_simp
  have hs : (4:ℝ) ≤ (m:ℝ)^2 := by exact_mod_cast Nat.pow_le_pow_left hm 2
  have hquad : 1/(m:ℝ)^2 ≤ 1/4 := one_div_le_one_div_of_le (by norm_num) hs
  rw [ite_eq_right h0, ite_eq_right hr, ite_eq_right hl]
  norm_num only [zero_add, Nat.cast_zero]
  apply Int.floor_eq_iff.mpr
  push_cast
  constructor
  · positivity
  · linarith

/-- Scalar average obtained by rounding the centered exponentials at scale `m²`. -/
noncomputable def stencilRead {w : ℕ} (m : ℕ) (i : Fin w) (v : Fin w → ℝ) : ℝ :=
  (∑ j : Fin w, (radixUnits m i.val j.val : ℝ) * v j) /
    ∑ j : Fin w, (radixUnits m i.val j.val : ℝ)

theorem stencil_interior {w m : ℕ} (l i r : Fin w) (hl : l.val + 1 = i.val)
    (hr : i.val + 1 = r.val) (v : Fin w → ℝ) :
    stencilRead m i v = ((m:ℝ)^2*v i + m*v r + v l) / scale m := by
  have hu (j : Fin w) : (radixUnits m i.val j.val : ℝ) =
      (if j=i then (m:ℝ)^2 else 0) + (if j=r then (m:ℝ) else 0) + (if j=l then 1 else 0) := by
    have h₁ : j.val = i.val + 1 ↔ j=r := by rw [hr, Fin.ext_iff]
    have h₂ : j.val+1 = i.val ↔ j=l := by rw [← hl, Fin.ext_iff]; omega
    have castIf (P : Prop) [Decidable P] (a : ℕ) :
        ((if P then a else 0 : ℕ) : ℝ) = if P then (a : ℝ) else 0 := by
      by_cases h : P <;> simp [h]
    simp only [radixUnits, Nat.cast_add, castIf, h₁, h₂, ← Fin.ext_iff, Nat.cast_pow, Nat.cast_one]
  simp_rw [stencilRead, hu, add_mul, Finset.sum_add_distrib, ite_mul]
  simp [scale]

/-- Number of intervals between the `m³` possible equally spaced codes. -/
def intervals (m : ℕ) : ℕ := m^3 - 1

theorem intervals_eq {m : ℕ} (hm : 0 < m) : intervals m = (m-1)*scale m := by
  match m with
  | 0 => omega
  | n+1 =>
    have hh : (n+1)^3 = n*((n+1)^2+(n+1)+1)+1 := by ring
    simp [intervals, scale, hh]

/-- In the exact rounded head, the complete local code is recovered by multiplying
the unit-interval output by `m³−1`. -/
theorem stencil_code {w m : ℕ} (hm : 2 ≤ m) (l i r : Fin w) (hl : l.val + 1 = i.val)
    (hr : i.val + 1 = r.val) (v : Fin w → ℕ) :
    (intervals m : ℝ) * stencilRead m i (fun j => (v j : ℝ) / (m-1 : ℕ)) =
      (code m (v l) (v i) (v r) : ℝ) := by
  rw [stencil_interior l i r hl hr, intervals_eq (by omega)]
  have hs : (0:ℝ) < scale m := by unfold scale; positivity
  have hM : (0:ℝ) < (m-1 : ℕ) := by exact_mod_cast (show 0 < m-1 by omega)
  simp only [Nat.cast_mul, code, Nat.cast_add, Nat.cast_pow]
  field_simp

/-- A linear ramp over the gap between two closed noise intervals. -/
noncomputable def tunedRamp (s x : ℝ) : ℝ :=
  (max (x-s) 0 - max (x-(1 - s)) 0)/(1-2*s)

/-- Four ReLU hinges recognize a radius-`s` neighborhood of an integer code. -/
noncomputable def tunedPulse (s x : ℝ) : ℝ := tunedRamp s (x+1) - tunedRamp s x

private theorem tuned_low {s x : ℝ} (hs : s < 1 / 2) (hx : x ≤ s) : tunedRamp s x = 0 := by
  simp [tunedRamp, max_eq_right (by linarith : x-s ≤ 0),
    max_eq_right (by linarith : x-(1 - s) ≤ 0)]

private theorem tuned_high {s x : ℝ} (hs : s < 1 / 2) (hx : 1 - s ≤ x) : tunedRamp s x = 1 := by
  rw [tunedRamp, max_eq_left (by linarith), max_eq_left (by linarith)]
  apply (div_eq_iff (by linarith : 1-2*s ≠ 0)).mpr
  ring

theorem tuned_one {s x : ℝ} (hs : s < 1 / 2) (hx : |x| ≤ s) : tunedPulse s x = 1 := by
  obtain ⟨hl,hr⟩ := abs_le.mp hx
  simp [tunedPulse, tuned_high hs (by linarith : 1 - s ≤ x+1), tuned_low hs hr]

theorem tuned_zero {s x : ℝ} (hs : s < 1 / 2) (hx : x ≤ s - 1 ∨ 1 - s ≤ x) :
    tunedPulse s x = 0 := by
  rcases hx with h | h
  · simp [tunedPulse, tuned_low hs (by linarith : x+1 ≤ s), tuned_low hs (by linarith : x ≤ s)]
  · simp [tunedPulse, tuned_high hs (by linarith : 1 - s ≤ x+1), tuned_high hs h]

variable {A : Type*} {m : ℕ}

/-- Every digit lies in a distinct place when the radix equals the alphabet size. -/
def packed (e : A ↪ Fin m) (t : A × A × A) := code m (e t.1).val (e t.2.1).val (e t.2.2).val

theorem packed_injective (e : A ↪ Fin m) (hm : 0 < m) : Function.Injective (packed e) := by
  rintro ⟨l,c,r⟩ ⟨l',c',r'⟩ h
  obtain ⟨hl,hc,hr⟩ := code_injective hm (e l).isLt (e l').isLt (e r).isLt (e r').isLt h
  obtain rfl := e.injective (Fin.ext hl)
  obtain rfl := e.injective (Fin.ext hc)
  obtain rfl := e.injective (Fin.ext hr)
  rfl

/-- A common softmax representation for all Boolean rules on three neighbors. -/
noncomputable def stencilEncoder (e : A ↪ Fin m) (t : A × A × A) : ℝ :=
  stencilRead m (1 : Fin 3) (fun j => ((![e t.1, e t.2.1, e t.2.2] j).val : ℝ) / (m-1 : ℕ))

theorem stencilEncoder_eq (e : A ↪ Fin m) (hm : 2 ≤ m) (t : A × A × A) :
    (intervals m : ℝ) * stencilEncoder e t = (packed e t : ℝ) := by
  simpa [stencilEncoder, packed] using stencil_code hm (0 : Fin 3) 1 2 (by decide) (by decide)
    (fun j => (![e t.1, e t.2.1, e t.2.2] j).val)

private theorem intervals_pos (hm : 2 ≤ m) : (0:ℝ) < intervals m := by
  have hh := Nat.pow_le_pow_left hm 3
  exact_mod_cast (show 0 < intervals m by unfold intervals; omega)

theorem packed_le (e : A ↪ Fin m) (t : A × A × A) (hm : 2 ≤ m) : packed e t ≤ intervals m := by
  rw [intervals_eq (by omega)]
  have h (a : A) : (e a).val ≤ m-1 := by have := (e a).isLt; omega
  have h₁ := Nat.mul_le_mul_left (m^2) (h t.2.1)
  have h₂ := Nat.mul_le_mul_left m (h t.2.2)
  unfold packed code scale
  nlinarith [h t.1]

theorem stencilEncoder_range (e : A ↪ Fin m) (hm : 2 ≤ m) (t : A × A × A) :
    stencilEncoder e t ∈ Set.Icc 0 1 := by
  have h := stencilEncoder_eq e hm t
  have hp := intervals_pos hm
  have hb : (packed e t : ℝ) ≤ intervals m := by exact_mod_cast packed_le e t hm
  constructor
  · by_contra! hn
    linarith [mul_neg_of_pos_of_neg hp hn, Nat.cast_nonneg (packed e t) (α := ℝ)]
  · by_contra! hn
    linarith [mul_lt_mul_of_pos_left hn hp]

/-- The one-hidden-layer Boolean readout for the exact rounded scalar representation. -/
noncomputable def stencilLogit [Fintype A] (e : A ↪ Fin m) (rule : A × A × A → Bool)
    (δ u : ℝ) : ℝ :=
  ∑ t, (if rule t then (1:ℝ) else 0) * tunedPulse (δ * intervals m) (intervals m * u - packed e t)

/-- Every radius strictly below the scalar packing threshold is achieved, with
the same encoder for every rule and a rule-specific single ReLU layer. -/
theorem stencil_all_rules (e : A ↪ Fin m) (hm : 2 ≤ m) {δ : ℝ}
    (hδ : δ < 1 / (2 * intervals m)) : SupportsAllRules (stencilEncoder e) δ := by
  classical
  let := Fintype.ofInjective e e.injective
  intro rule
  refine ⟨fun u => decide ((1 / 2:ℝ) < stencilLogit e rule δ u), fun t u hu => ?_⟩
  have hp := intervals_pos hm
  have hs : δ * intervals m < 1 / 2 := by
    rw [lt_div_iff₀ (by positivity)] at hδ
    linarith
  have he := stencilEncoder_eq e hm t
  have hb : |(intervals m : ℝ)*u - packed e t| ≤ δ * intervals m := by
    rw [← he, ← mul_sub, abs_mul, abs_of_pos hp, mul_comm δ]
    exact mul_le_mul_of_nonneg_left hu hp.le
  have hlog : stencilLogit e rule δ u = if rule t then (1:ℝ) else 0 :=
    sum_pulses_exact (packed e) (packed_injective e (by omega)) _ _ _
      (fun _ => tuned_one hs) (fun _ => tuned_zero hs) t _ hb
  change decide ((1 / 2:ℝ) < stencilLogit e rule δ u) = rule t
  rw [hlog]
  cases rule t <;> norm_num

/-- Exact equivalence for the ordinary dot-product head evaluated with rounded
exponentials. At the critical radius the closed neighborhoods first meet. -/
theorem stencil_radius_iff (e : A ≃ Fin m) (hm : 2 ≤ m) (δ : ℝ) :
    SupportsAllRules (stencilEncoder e.toEmbedding) δ ↔ δ < 1 / (2 * intervals m) := by
  classical
  let := Fintype.ofEquiv (Fin m) e.symm
  constructor
  · intro h
    have hcard : Fintype.card A = m := by simpa using Fintype.card_congr e
    have hh := triple_radius_bound (by omega : 2 ≤ Fintype.card A)
      _ (stencilEncoder_range e.toEmbedding hm) h
    simpa [hcard, intervals] using hh
  · exact stencil_all_rules e.toEmbedding hm

end RigorousNN.Autoregressive.LoopedTape.Scalar
