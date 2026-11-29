/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
module

public import Mathlib.Algebra.Order.Floor.Ring
public import Mathlib.Data.Fintype.Pigeonhole
public import Mathlib.Analysis.SpecialFunctions.Trigonometric.Bounds

/-!
# Simultaneous recurrence of rotary position features

Measure frequencies in turns per token. A single offset returns every one of
the rotary pairs close to its starting phase, independently of the content.
The exponent in the length bound is sharp over frequency choices. These are
statements about fixed rotary features and positional discrimination.
-/

@[expose] public section

namespace RigorousNN.Autoregressive.Rotary

/-- Equal-width bins for the fractional part of a phase in turns. -/
private noncomputable def cell (K : ℕ) (hK : 0 < K) (x : ℝ) : Fin K :=
  ⟨⌊(K : ℝ) * Int.fract x⌋₊, by
    have h : 0 < (K : ℝ) := by exact_mod_cast hK
    apply (Nat.floor_lt (mul_nonneg h.le (Int.fract_nonneg _))).mpr
    simpa using mul_lt_mul_of_pos_left (Int.fract_lt_one x) h⟩

private theorem same_cell {K : ℕ} (hK : 0 < K) (x y : ℝ) (h : cell K hK x = cell K hK y) :
    |Int.fract x - Int.fract y| < 1 / (K : ℝ) := by
  have hk : 0 < (K : ℝ) := by exact_mod_cast hK
  have he := congrArg Fin.val h
  change ⌊(K : ℝ) * Int.fract x⌋₊ = ⌊(K : ℝ) * Int.fract y⌋₊ at he
  have hx := Nat.floor_le (mul_nonneg hk.le (Int.fract_nonneg x))
  have hy := Nat.floor_le (mul_nonneg hk.le (Int.fract_nonneg y))
  have hx' := Nat.lt_floor_add_one ((K : ℝ) * Int.fract x)
  have hy' := Nat.lt_floor_add_one ((K : ℝ) * Int.fract y)
  rw [he] at hx hx'
  apply (lt_div_iff₀ hk).mpr
  rw [← abs_of_pos hk, ← abs_mul]
  apply abs_lt.mpr
  constructor <;> nlinarith

/-- At most `K^d` steps suffice to return within `1/K` turns in every rotary
pair, with strict inequalities and no arithmetic hypotheses on the frequencies. -/
theorem simultaneous_turn_return {K d : ℕ} (hK : 0 < K) (f : Fin d → ℝ) :
    ∃ p : ℕ, 0 < p ∧ p ≤ K ^ d ∧
      ∀ i, ∃ z : ℤ, |(p : ℝ) * f i - z| < 1 / (K : ℝ) := by
  let bins (n : Fin (K ^ d + 1)) (i : Fin d) := cell K hK ((n.val : ℝ) * f i)
  obtain ⟨x, y, hne, he⟩ := Fintype.exists_ne_map_eq_of_card_lt bins (by simp)
  obtain ⟨a, b, hab, he⟩ : ∃ a b : Fin (K^d+1), a < b ∧ bins a = bins b := by
    rcases lt_or_gt_of_ne hne with h | h
    · exact ⟨x, y, h, he⟩
    · exact ⟨y, x, h, he.symm⟩
  have hlt : a.val < b.val := hab
  refine ⟨b.val - a.val, Nat.sub_pos_of_lt hlt, by have := b.isLt; omega, fun i => ?_⟩
  refine ⟨⌊(b.val : ℝ) * f i⌋ - ⌊(a.val : ℝ) * f i⌋, ?_⟩
  have h := same_cell hK ((b.val : ℝ) * f i) ((a.val : ℝ) * f i) (congrFun he.symm i)
  rw [Nat.cast_sub hlt.le, Int.cast_sub]
  convert h using 2
  unfold Int.fract
  ring

/-- The offset can be required to be at least any prescribed distance. -/
theorem separated_turn_return {K d : ℕ} (hK : 0 < K) (f : Fin d → ℝ) (L : ℕ) :
    ∃ p : ℕ, L ≤ p ∧ p ≤ L * K ^ d ∧
      ∀ i, ∃ z : ℤ, |(p : ℝ) * f i - z| < 1 / (K : ℝ) := by
  obtain ⟨p, hp, hmax, h⟩ := simultaneous_turn_return hK (fun i => (L : ℝ) * f i)
  refine ⟨L * p, by nlinarith, Nat.mul_le_mul_left L hmax, fun i => ?_⟩
  obtain ⟨z, hz⟩ := h i
  exact ⟨z, by simpa [Nat.cast_mul, mul_left_comm, mul_assoc] using hz⟩

/-- For the radix frequencies `1/K, ..., 1/K^d`, a strict simultaneous return
requires divisibility by `K^d`. Thus the first positive return is exactly
`K^d` at this phase resolution. -/
theorem radix_return_iff {K d p : ℕ} (hK : 0 < K) :
    (∀ i : Fin d, ∃ z : ℤ, |(p : ℝ) / (K : ℝ) ^ (i.val+1) - z| < 1 / (K : ℝ)) ↔
      K ^ d ∣ p := by
  have hk : 0 < (K : ℝ) := by exact_mod_cast hK
  constructor
  · intro hf
    have step (i : ℕ) (hi : i < d) (hdiv : K^i ∣ p) : K^(i+1) ∣ p := by
      obtain ⟨z, hz⟩ := hf ⟨i, hi⟩
      obtain ⟨m, hm⟩ := hdiv
      have he : (p : ℝ) / (K : ℝ)^(i+1) = (m : ℝ) / K := by
        rw [hm, Nat.cast_mul, Nat.cast_pow, pow_succ]
        field_simp
      change |(p : ℝ) / (K : ℝ)^(i+1) - z| < _ at hz
      rw [he] at hz
      have hsmall : |(m : ℝ) - (K : ℝ) * z| < 1 := by
        have e : (m : ℝ) / K - z = (m - (K : ℝ) * z) / K := by field_simp
        rw [e, abs_div, abs_of_pos hk] at hz
        exact (div_lt_div_iff_of_pos_right hk).mp hz
      have hZ : |(m : ℤ) - (K : ℤ) * z| < 1 := by exact_mod_cast hsmall
      have hh : (K : ℤ) ∣ (m : ℤ) := ⟨z, by obtain ⟨_, _⟩ := abs_lt.mp hZ; omega⟩
      obtain ⟨j, hj⟩ := Int.natCast_dvd_natCast.mp hh
      exact ⟨j, by rw [hm, hj, pow_succ, Nat.mul_assoc]⟩
    have all_i : ∀ i ≤ d, K^i ∣ p := by
      intro i
      induction i with
      | zero => simp
      | succ i ih => intro hi; exact step i (by omega) (ih (by omega))
    exact all_i d le_rfl
  · intro hp i
    have hd : K^(i.val+1) ∣ p := (pow_dvd_pow K i.isLt).trans hp
    obtain ⟨m, hm⟩ := hd
    refine ⟨m, ?_⟩
    rw [hm, Nat.cast_mul, Nat.cast_pow]
    simp [hk.ne', hk]

end RigorousNN.Autoregressive.Rotary
