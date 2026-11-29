/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
module

public import RigorousNN.Autoregressive.RotaryReadout
public import Mathlib.Algebra.Order.Round
public import Mathlib.Data.Nat.ModEq

/-!
# A robust finite dictionary for rotary position scores

Use two unit dot-product probes per frequency, reading its cosine and sine.
For radix frequencies the resulting coordinate dictionary recovers the offset
modulo `K^d` despite independent additive score errors below `sin(π/K)/√2`.
This threshold is exact for even radices and at least three frequency pairs.
A separate bound determines how accurately the frequencies must be calibrated
to guarantee that noiseless positions remain distinguishable.
-/

@[expose] public section

namespace RigorousNN.Autoregressive.Rotary

/-- Frequencies in full turns per token. -/
noncomputable def radixFrequency {d : ℕ} (K : ℕ) (i : Fin d) : ℝ :=
  1 / (K : ℝ) ^ (i.val + 1)

/-- Select a single rotary pair and one of its two real components. -/
noncomputable def coordinateQuery {d : ℕ} (h : Fin d × Bool) : Fin d → ℂ :=
  Pi.single h.1 (if h.2 then Complex.I else 1)

/-- The two probes of a pair share one base key. -/
noncomputable def coordinateKey {d : ℕ} (h : Fin d × Bool) : Fin d → ℂ :=
  Pi.single h.1 1

theorem coordinate_norms {d : ℕ} (h : Fin d × Bool) :
    ‖WithLp.toLp 2 (coordinateQuery h)‖ = 1 ∧ ‖WithLp.toLp 2 (coordinateKey h)‖ = 1 := by
  rcases h with ⟨i, b⟩
  cases b <;> simp [coordinateQuery, coordinateKey, PiLp.toLp_single]

/-- Values of the actual score probes in Cartesian coordinates. -/
theorem coordinate_probe {d : ℕ} (f : Fin d → ℝ) (j : ℤ) (h : Fin d × Bool) :
    probes f coordinateQuery coordinateKey j h =
      if h.2 then (rotate ((j : ℝ) * f h.1)).im else (rotate ((j : ℝ) * f h.1)).re := by
  rcases h with ⟨i, b⟩
  unfold probes score
  rw [Finset.sum_eq_single i]
  · cases b <;> simp [coordinateQuery, coordinateKey, Complex.mul_re]
  · intro k _ hki
    simp [coordinateKey, Pi.single_eq_of_ne hki]
  · simp

/-- A rotary chord measures the sine of the reduced angle. -/
theorem reduced_chord (x y : ℝ) :
    ‖rotate x - rotate y‖ = 2 * Real.sin (Real.pi * |(x - y) - (round (x - y) : ℝ)|) := by
  let u : ℝ := (x - y) - (round (x - y) : ℝ)
  have hxy : rotate (x - y) = rotate u := by
    calc
      rotate (x - y) = rotate (u + (round (x - y) : ℝ)) :=
        congrArg rotate (sub_add_cancel (x - y) (round (x - y) : ℝ)).symm
      _ = rotate u := by rw [rotate_add, rotate_int, mul_one]
  have he : rotate x - rotate y = (rotate u - 1) * rotate y := by
    rw [sub_mul, one_mul, ← hxy, ← rotate_add, sub_add_cancel]
  rw [he, norm_mul, norm_rotate, mul_one, rotate, Complex.norm_exp_I_mul_ofReal_sub_one,
    Real.norm_eq_abs, show 2 * Real.pi * u / 2 = Real.pi * u by ring, abs_mul]
  have hu : |u| ≤ 1 / 2 := abs_sub_round _
  have harg : |Real.pi * u| ≤ Real.pi := by
    rw [abs_mul, abs_of_pos Real.pi_pos]
    nlinarith [mul_le_mul_of_nonneg_left hu Real.pi_pos.le, Real.pi_pos]
  rw [Real.abs_sin_eq_sin_abs_of_abs_le_pi harg, abs_mul, abs_of_pos Real.pi_pos]
  norm_num [u]

/-- The fixed bank of `2d` ordinary, one-sparse rotary score probes. -/
noncomputable def radixScores (K d a : ℕ) : Fin d × Bool → ℝ :=
  probes (radixFrequency K) coordinateQuery coordinateKey a

/-- A pair of distinct residues has a frequency with chord distance at least
`2 sin(π/K)`. -/
theorem radix_chord_separation {K d a b : ℕ} (hK : 0 < K)
    (hne : a % K ^ d ≠ b % K ^ d) :
    ∃ i : Fin d, 2 * Real.sin (Real.pi / K) ≤
      ‖rotate (a * radixFrequency K i) - rotate (b * radixFrequency K i)‖ := by
  wlog hab : a ≤ b generalizing a b
  · obtain ⟨i, hc⟩ := this hne.symm (by omega)
    exact ⟨i, by rwa [norm_sub_rev]⟩
  have hfar : ∃ i : Fin d, 1 / (K : ℝ) ≤
      |((b - a : ℕ) : ℝ) / (K : ℝ) ^ (i.val + 1) -
        round (((b - a : ℕ) : ℝ) / (K : ℝ) ^ (i.val + 1))| := by
    by_contra! close
    exact hne ((Nat.modEq_iff_dvd' hab).mpr ((radix_return_iff hK).mp (fun i => ⟨_, close i⟩)))
  obtain ⟨i, hi⟩ := hfar
  let u := (b : ℝ) * radixFrequency K i - (a : ℝ) * radixFrequency K i
  have hu : ((b - a : ℕ) : ℝ) / (K : ℝ) ^ (i.val + 1) = u := by
    dsimp [u, radixFrequency]
    rw [Nat.cast_sub hab]
    ring
  rw [hu] at hi
  refine ⟨i, ?_⟩
  rw [norm_sub_rev, reduced_chord]
  apply mul_le_mul_of_nonneg_left _ (by norm_num)
  apply Real.sin_le_sin_of_le_of_le_pi_div_two
  · have : 0 ≤ Real.pi / K := by positivity
    linarith [Real.pi_pos]
  · have hround := abs_sub_round u
    change Real.pi * |u - (round u : ℝ)| ≤ Real.pi / 2
    linarith [mul_le_mul_of_nonneg_left hround Real.pi_pos.le]
  · convert mul_le_mul_of_nonneg_left hi Real.pi_pos.le using 1
    ring

/-- Distinct residues differ by at least `√2 sin(π/K)` in one real score. -/
theorem radix_score_separation {K d a b : ℕ} (hK : 0 < K)
    (hne : a % K ^ d ≠ b % K ^ d) :
    ∃ h, Real.sqrt 2 * Real.sin (Real.pi / K) ≤ |radixScores K d a h - radixScores K d b h| := by
  obtain ⟨i, hi⟩ := radix_chord_separation hK hne
  let x := rotate (a * radixFrequency K i)
  let y := rotate (b * radixFrequency K i)
  have hc := Complex.norm_le_sqrt_two_mul_max (x - y)
  rw [Complex.sub_re, Complex.sub_im] at hc
  have hm : Real.sqrt 2 * Real.sin (Real.pi / K) ≤ max |x.re - y.re| |x.im - y.im| := by
    by_contra! small
    have hs := mul_lt_mul_of_pos_left small (by positivity : 0 < Real.sqrt 2)
    rw [← mul_assoc, Real.mul_self_sqrt (by norm_num)] at hs
    exact (hi.trans hc).not_gt hs
  rcases le_total |x.re - y.re| |x.im - y.im| with h | h
  · refine ⟨(i, true), ?_⟩
    simpa [radixScores, coordinate_probe, x, y] using hm.trans_eq (max_eq_right h)
  · refine ⟨(i, false), ?_⟩
    simpa [radixScores, coordinate_probe, x, y] using hm.trans_eq (max_eq_left h)

/-- The sharper trigonometric margin allows coordinate noise below
`sin(π/K)/√2`. -/
theorem radix_modular_decoder_trig {K d : ℕ} (hK : 0 < K) (η : ℝ)
    (hη : η < Real.sin (Real.pi / K) / Real.sqrt 2) :
    ∃ decode, robustDecoder (radixScores K d) (fun a => a % K ^ d) η decode := by
  apply (robust_decoder_iff ..).mpr
  intro a b hab
  obtain ⟨h, hh⟩ := radix_score_separation hK hab
  have hs : 0 < Real.sqrt 2 := by positivity
  have he : 2 * (Real.sin (Real.pi / K) / Real.sqrt 2) = Real.sqrt 2 * Real.sin (Real.pi / K) := by
    field_simp
    linear_combination - Real.sin (Real.pi / K) * Real.sq_sqrt (by norm_num : (0 : ℝ) ≤ 2)
  exact ⟨h, lt_of_lt_of_le ((mul_lt_mul_of_pos_left hη (by norm_num : (0 : ℝ) < 2)).trans_eq he) hh⟩

/-- An unrestricted readout of the `2d` scores recovers any natural offset
modulo the radix period, uniformly under independent coordinate noise. -/
theorem radix_modular_decoder {K d : ℕ} (hK : 0 < K) (η : ℝ) (hη : η < Real.sqrt 2 / K) :
    ∃ decode, robustDecoder (radixScores K d) (fun a => a % K ^ d) η decode := by
  by_cases hk : K = 1
  · subst K
    exact ⟨fun _ => 0, fun a z hz => by simp [Nat.mod_one]⟩
  have hk' : (2 : ℝ) ≤ K := by exact_mod_cast (show 2 ≤ K by omega)
  apply radix_modular_decoder_trig hK η
  apply hη.trans_le
  rw [le_div_iff₀ (by positivity : 0 < Real.sqrt 2)]
  have hx : 2 / (K : ℝ) ≤ 1 := (div_le_one (by positivity)).mpr hk'
  have hs := Real.le_sin_mul (x := 2 / (K : ℝ)) (by positivity) hx
  rw [show Real.pi / 2 * (2 / (K : ℝ)) = Real.pi / K by ring] at hs
  convert hs using 1
  linear_combination (1 / (K : ℝ)) * Real.sq_sqrt (by norm_num : (0 : ℝ) ≤ 2)

/-- The first `K^d` offsets have distinct, robustly decodable identities. -/
theorem radix_finite_dictionary {K d : ℕ} (hK : 0 < K) (η : ℝ) (hη : η < Real.sqrt 2 / K) :
    ∃ decode, robustDecoder (fun a : Fin (K ^ d) => radixScores K d a.val) Fin.val η decode := by
  obtain ⟨decode, hd⟩ := radix_modular_decoder (d := d) hK η hη
  exact ⟨decode, fun a z hz => (hd a.val z hz).trans (Nat.mod_eq_of_lt a.isLt)⟩

private theorem radix_period_component {K d : ℕ} (hk : 0 < K) (i : Fin (d + 1))
    (hi : i.val < d) :
    rotate ((K ^ d : ℕ) * radixFrequency K i) = 1 := by
  obtain ⟨c, hc⟩ := pow_dvd_pow K (show i.val + 1 ≤ d by omega)
  have hkc : (K : ℝ) ≠ 0 := by exact_mod_cast hk.ne'
  have he : ((K ^ d : ℕ) : ℝ) * radixFrequency K i = (c : ℤ) := by
    rw [hc, Nat.cast_mul, Nat.cast_pow, radixFrequency]
    push_cast
    field_simp
  rw [he, rotate_int]

private theorem sin_radix_nonneg {K : ℕ} (hK : 2 ≤ K) : 0 ≤ Real.sin (Real.pi / K) := by
  have hk' : (2 : ℝ) ≤ K := by exact_mod_cast hK
  apply Real.sin_nonneg_of_nonneg_of_le_pi (by positivity)
  apply (div_le_iff₀ (by positivity)).mpr
  nlinarith [mul_le_mul_of_nonneg_left hk' Real.pi_pos.le, Real.pi_pos]

/-- Positions `0` and `K^d` agree in the first `d` pairs of a `d+1`
frequency bank. Their last pair is a single regular-polygon edge. -/
theorem radix_adjacent_collision {K d : ℕ} (hK : 2 ≤ K) (h : Fin (d + 1) × Bool) :
    |radixScores K (d + 1) 0 h - radixScores K (d + 1) (K ^ d) h| ≤
      2 * Real.sin (Real.pi / K) := by
  have hk : 0 < K := by omega
  have hπ := sin_radix_nonneg hK
  obtain ⟨i, b⟩ := h
  let z := rotate (((K ^ d : ℕ) : ℝ) * radixFrequency K i)
  have hc : ‖z - 1‖ ≤ 2 * Real.sin (Real.pi / K) := by
    by_cases he : i.val < d
    · simp [z, radix_period_component hk i he, hπ]
    · have hi : i.val = d := by have := i.isLt; omega
      have hp : ((K ^ d : ℕ) : ℝ) * radixFrequency K i = 1 / (K : ℝ) := by
        rw [Nat.cast_pow, radixFrequency, hi, pow_succ]
        field_simp
      dsimp [z]
      rw [hp, rotate, Complex.norm_exp_I_mul_ofReal_sub_one, Real.norm_eq_abs,
        show 2 * Real.pi * (1 / (K : ℝ)) / 2 = Real.pi / K by ring,
        abs_of_nonneg (by positivity)]
  have hz : rotate 0 = 1 := by simp [rotate]
  cases b
  · simpa [radixScores, coordinate_probe, hz, z, abs_sub_comm]
      using (Complex.abs_re_le_norm (z - 1)).trans hc
  · simpa [radixScores, coordinate_probe, hz, z] using (Complex.abs_im_le_norm (z - 1)).trans hc

/-- At coordinate noise `sin(π/K)` two different offsets already have
overlapping score boxes, so even an unrestricted classifier fails. -/
theorem radix_finite_noise_necessary {K d : ℕ} (hK : 2 ≤ K) (η : ℝ)
    (hη : ∃ decode, robustDecoder (fun a : Fin (K ^ (d + 1)) => radixScores K (d + 1) a.val)
      Fin.val η decode) : η < Real.sin (Real.pi / K) := by
  have hk : 0 < K := by omega
  have hp : 0 < K ^ d := pow_pos hk _
  let a : Fin (K ^ (d + 1)) := ⟨0, pow_pos hk _⟩
  let b : Fin (K ^ (d + 1)) := ⟨K ^ d, by rw [pow_succ]; nlinarith⟩
  have hne : a.val ≠ b.val := hp.ne
  obtain ⟨h, hh⟩ := (robust_decoder_iff ..).mp hη a b hne
  exact (mul_lt_mul_iff_right₀ (by norm_num : (0 : ℝ) < 2)).mp
    (hh.trans_le (radix_adjacent_collision hK h))

private theorem diagonal_components (t : ℝ) (ht : 0 ≤ Real.sin t) :
    |Real.cos (3 * Real.pi / 4 - t) - Real.cos (3 * Real.pi / 4 + t)| =
      Real.sqrt 2 * Real.sin t ∧
    |Real.sin (3 * Real.pi / 4 - t) - Real.sin (3 * Real.pi / 4 + t)| =
      Real.sqrt 2 * Real.sin t := by
  have ha : 3 * Real.pi / 4 = Real.pi - Real.pi / 4 := by ring
  have hc : Real.cos (3 * Real.pi / 4) = -(Real.sqrt 2 / 2) := by
    rw [ha, Real.cos_pi_sub, Real.cos_pi_div_four]
  have hs : Real.sin (3 * Real.pi / 4) = Real.sqrt 2 / 2 := by
    rw [ha, Real.sin_pi_sub, Real.sin_pi_div_four]
  rw [Real.cos_sub, Real.cos_add, Real.sin_sub, Real.sin_add, hc, hs]
  constructor <;> convert abs_of_nonneg (mul_nonneg (Real.sqrt_nonneg 2) ht) using 2 <;> ring

/-- The two endpoints of an appropriately oriented last-pair edge agree at
all preceding frequencies and differ equally in their cosine and sine. -/
private theorem diagonal_edge {K d a : ℕ} (hk : 2 ≤ K)
    (ha : (a : ℝ) / (K : ℝ) ^ (d + 1) = 3 / 8 - 1 / (2 * K)) (h : Fin (d + 1) × Bool) :
    |radixScores K (d + 1) a h - radixScores K (d + 1) (a + K ^ d) h| ≤
      Real.sqrt 2 * Real.sin (Real.pi / K) := by
  have hK : 0 < K := by omega
  obtain ⟨i, b⟩ := h
  let f := radixFrequency K i
  have hsin := sin_radix_nonneg hk
  have hp : rotate (((a + K ^ d : ℕ) : ℝ) * f) =
      rotate (a * f) * rotate (((K ^ d : ℕ) : ℝ) * f) := by
    rw [Nat.cast_add, add_mul, rotate_add]
  by_cases hi : i.val < d
  · have he := radix_period_component hK i hi
    change rotate (((K ^ d : ℕ) : ℝ) * f) = 1 at he
    rw [he, mul_one] at hp
    simp only [radixScores, coordinate_probe]
    simp only [Int.cast_natCast]
    change |(if b then (rotate (a * f)).im else (rotate (a * f)).re) -
      (if b then (rotate (((a + K ^ d : ℕ) : ℝ) * f)).im
       else (rotate (((a + K ^ d : ℕ) : ℝ) * f)).re)| ≤ _
    rw [hp, sub_self, abs_zero]
    positivity
  · have hi' : i.val = d := by have := i.isLt; omega
    have hc : 2 * Real.pi * ((a : ℝ) * f) = 3 * Real.pi / 4 - Real.pi / K := by
      dsimp [f, radixFrequency]
      rw [hi', show (a : ℝ) * (1 / (K : ℝ) ^ (d + 1)) = (a : ℝ) / (K : ℝ) ^ (d + 1) by ring, ha]
      ring
    have hs : 2 * Real.pi * (((a + K ^ d : ℕ) : ℝ) * f) = 3 * Real.pi / 4 + Real.pi / K := by
      have hpow : ((K ^ d : ℕ) : ℝ) * f = 1 / (K : ℝ) := by
        dsimp [f, radixFrequency]
        rw [hi', Nat.cast_pow, pow_succ]
        field_simp
      rw [Nat.cast_add, add_mul, hpow, mul_add, hc]
      ring
    have him (y : ℝ) : (rotate y).im = Real.sin (2 * Real.pi * y) := by
      rw [rotate, mul_comm, Complex.exp_ofReal_mul_I_im]
    have hre (y : ℝ) : (rotate y).re = Real.cos (2 * Real.pi * y) := by
      rw [rotate, mul_comm, Complex.exp_ofReal_mul_I_re]
    dsimp [f] at hc hs
    have he := diagonal_components (Real.pi / K) hsin
    cases b
    · simp only [radixScores, coordinate_probe, Bool.false_eq_true, ↓reduceIte, Int.cast_natCast]
      simpa only [hre, hc, hs] using! he.1.le
    · simp only [radixScores, coordinate_probe, ↓reduceIte, Int.cast_natCast]
      simpa only [him, hc, hs] using! he.2.le

/-- For even radix and at least three frequency pairs, the strict noise radius
`sin(π/K)/√2` is exact for these `2d` fixed standard score probes under
coordinatewise error. The two boxes meet at their midpoint at equality. -/
theorem even_radix_dictionary_iff {K d : ℕ} (hK : 2 ≤ K) (hEven : Even K) (η : ℝ) :
    (∃ decode, robustDecoder (fun a : Fin (K ^ (d + 3)) => radixScores K (d + 3) a.val)
      Fin.val η decode) ↔ η < Real.sin (Real.pi / K) / Real.sqrt 2 := by
  have hk : 0 < K := by omega
  constructor
  · intro hd
    obtain ⟨m, hm⟩ := hEven
    have hm' : K = 2 * m := by omega
    let scale := m ^ 2 * K ^ d
    let a := (3 * m - 2) * scale
    have hp : K ^ (d + 2) = 4 * scale := by dsimp [scale]; rw [hm']; ring
    have hN : K ^ (d + 3) = 8 * m * scale := by dsimp [scale]; rw [hm']; ring
    have hmPos : 0 < m := by omega
    have hscale : 0 < scale := mul_pos (pow_pos hmPos _) (pow_pos hk _)
    have hb : a + K ^ (d + 2) < K ^ (d + 3) := by
      rw [hp, hN]
      dsimp [a]
      rw [← Nat.add_mul]
      exact Nat.mul_lt_mul_of_pos_right (by omega) hscale
    let s : Fin (K ^ (d + 3)) := ⟨a, by omega⟩
    let t : Fin (K ^ (d + 3)) := ⟨a + K ^ (d + 2), hb⟩
    have hst : s.val ≠ t.val := by dsimp [s, t]; have := pow_pos hk (d + 2); omega
    obtain ⟨h, sep⟩ := (robust_decoder_iff ..).mp hd s t hst
    have ha : (a : ℝ) / (K : ℝ) ^ ((d + 2) + 1) = 3 / 8 - 1 / (2 * K) := by
      have hmr : (K : ℝ) = 2 * (m : ℝ) := by exact_mod_cast hm'
      have hr : (K : ℝ) ^ (d + 3) = 8 * (m : ℝ) * (scale : ℝ) := by exact_mod_cast hN
      have hm2 : 2 ≤ 3 * m := by omega
      change ((_ : ℕ) : ℝ) / (K : ℝ) ^ (d + 3) = _
      rw [hr]
      dsimp [a]
      push_cast [Nat.cast_sub hm2]
      rw [hmr]
      have hm0 : (m : ℝ) ≠ 0 := by exact_mod_cast (show m ≠ 0 by omega)
      have hs0 : (scale : ℝ) ≠ 0 := by exact_mod_cast hscale.ne'
      field_simp
      ring
    have he := diagonal_edge (d := d + 2) hK ha h
    have hlt : 2 * η < Real.sqrt 2 * Real.sin (Real.pi / K) := sep.trans_le he
    rw [lt_div_iff₀ (by positivity : 0 < Real.sqrt 2)]
    have hl := mul_lt_mul_of_pos_left hlt (by positivity : 0 < Real.sqrt 2)
    rw [← mul_assoc _ (Real.sqrt 2), Real.mul_self_sqrt (by norm_num)] at hl
    linarith
  · intro hη
    obtain ⟨decode, hd⟩ := radix_modular_decoder_trig (d := d + 3) hk η hη
    exact ⟨decode, fun a z hz => (hd a.val z hz).trans (Nat.mod_eq_of_lt a.isLt)⟩

/-- Equal pair rotations correspond to an integer number of full turns. -/
private theorem rotate_eq_integer {x y : ℝ} (h : rotate x = rotate y) :
    ∃ z : ℤ, x - y = z := by
  obtain ⟨z, hz⟩ := Complex.exp_eq_exp_iff_exists_int.mp h
  have hi : 2 * Real.pi * x = 2 * Real.pi * y + (z : ℝ) * (2 * Real.pi) := by
    simpa [Complex.mul_im, Complex.mul_re] using congrArg Complex.im hz
  refine ⟨z, ?_⟩
  apply (mul_left_cancel₀ (show 2 * Real.pi ≠ 0 by positivity))
  linear_combination hi

private theorem score_equality_turn {d : ℕ} (f : Fin d → ℝ) {a b : ℕ}
    (h : probes f coordinateQuery coordinateKey a = probes f coordinateQuery coordinateKey b)
    (i : Fin d) : ∃ z : ℤ, (b : ℝ) * f i - (a : ℝ) * f i = z := by
  apply rotate_eq_integer
  apply Complex.ext
  · simpa [coordinate_probe] using (congrFun h (i, false)).symm
  · simpa [coordinate_probe] using (congrFun h (i, true)).symm

/-- Sharp coordinatewise frequency precision for injectivity of the exact
scores. The readout can use the actual, calibrated frequencies. -/
theorem calibrated_frequency_radius {K d : ℕ} (hK : 2 ≤ K) (δ : ℝ) :
    (∀ f : Fin (d + 1) → ℝ, (∀ i, |f i - radixFrequency K i| ≤ δ) →
      Function.Injective (fun a : Fin (K ^ (d + 1)) =>
        probes f coordinateQuery coordinateKey a.val)) ↔
    δ < 1 / ((K : ℝ) * ((K : ℝ) ^ (d + 1) - 1)) := by
  have hk : 0 < K := by omega
  let N := K ^ (d + 1)
  have hN : 1 < N := by dsimp [N]; exact Nat.one_lt_pow (by omega) hK
  let P := N - 1
  have hp : 0 < P := by dsimp [P]; omega
  have hPN : (P : ℝ) = (K : ℝ) ^ (d + 1) - 1 := by
    dsimp [P]
    rw [Nat.cast_sub (by omega), Nat.cast_one]
    simp only [N, Nat.cast_pow]
  rw [← hPN]
  have hPr : (0 : ℝ) < P := by exact_mod_cast hp
  constructor
  · intro hall
    by_contra! hδ
    let f (i : Fin (d + 1)) := (N : ℝ) / (P : ℝ) * radixFrequency K i
    have hNr : (N : ℝ) = (P : ℝ) + 1 := by exact_mod_cast (show N = P + 1 by dsimp [P]; omega)
    have herr (i : Fin (d + 1)) : |f i - radixFrequency K i| ≤ δ := by
      have hfreq : radixFrequency K i ≤ 1 / (K : ℝ) := by
        apply one_div_le_one_div_of_le (by positivity)
        rw [pow_succ]
        have hk₁ : (1 : ℝ) ≤ K := by exact_mod_cast (show 1 ≤ K by omega)
        nlinarith [one_le_pow₀ hk₁ (n := i.val)]
      have hnonneg : 0 ≤ radixFrequency K i := by dsimp [radixFrequency]; positivity
      have he : f i - radixFrequency K i = radixFrequency K i / P := by
        dsimp [f]
        rw [hNr]
        field_simp
        ring
      rw [he, abs_of_nonneg (by positivity)]
      exact (div_le_div_of_nonneg_right hfreq hPr.le).trans (by
        convert hδ using 1
        ring)
    have heq : probes f coordinateQuery coordinateKey 0 =
        probes f coordinateQuery coordinateKey P := by
      funext h
      have hr : rotate 0 = 1 := by simp [rotate]
      have hc (i : Fin (d + 1)) : rotate ((P : ℝ) * f i) = 1 := by
        have he : (P : ℝ) * f i = (N : ℝ) * radixFrequency K i := by dsimp [f]; field_simp
        rw [he]
        exact radix_period_component (d := d + 1) hk i.castSucc i.isLt
      simp [coordinate_probe, hc, hr]
    let a : Fin N := ⟨0, by omega⟩
    let b : Fin N := ⟨P, by dsimp [P]; omega⟩
    have hbad : a = b := hall f herr heq
    exact hp.ne (congrArg Fin.val hbad)
  · intro hδ f hf a b he
    wlog hab : a.val ≤ b.val generalizing a b
    · exact (this he.symm (by omega)).symm
    apply Fin.ext
    have hp' : b.val - a.val ≤ P := by have := b.isLt; change b.val < N at this; dsimp [P]; omega
    have hdiv : K ^ (d + 1) ∣ b.val - a.val := by
      apply (radix_return_iff hk).mp
      intro i
      obtain ⟨z, hz⟩ := score_equality_turn f he i
      have heq : ((b.val - a.val : ℕ) : ℝ) / (K : ℝ) ^ (i.val + 1) - z =
          ((b.val - a.val : ℕ) : ℝ) * (radixFrequency K i - f i) := by
        rw [← hz, Nat.cast_sub hab, radixFrequency]
        ring
      refine ⟨z, ?_⟩
      rw [heq, abs_mul, abs_of_nonneg (by positivity), abs_sub_comm (radixFrequency K i)]
      have hpR : ((b.val - a.val:ℕ) : ℝ) ≤ P := by exact_mod_cast hp'
      have hstep : (P : ℝ) * δ < 1 / (K : ℝ) := by
        have hlt := mul_lt_mul_of_pos_left hδ hPr
        convert hlt using 1
        field_simp
      exact (mul_le_mul (by exact hpR) (hf i) (abs_nonneg _) hPr.le).trans_lt hstep
    have hlo : b.val - a.val < K ^ (d + 1) := by have := b.isLt; omega
    have := Nat.eq_zero_of_dvd_of_lt hdiv hlo
    omega

end RigorousNN.Autoregressive.Rotary
