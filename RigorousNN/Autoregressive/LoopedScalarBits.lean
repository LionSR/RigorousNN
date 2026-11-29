/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
module

public import RigorousNN.Autoregressive.LoopedRadixStencil

/-!
# Exact fixed-point resolution of the normalized scalar attention code

Unlike arbitrary additive perturbations, deterministic uniform rounding can
preserve an exactly aligned grid at equality. At `b` fractional bits all
ordered `m`-symbol ternary neighborhoods remain distinguishable if and only
if `m³−1 ≤ 2 ^ b`. Absolute positional scores are integer multiples of one
controller-dependent constant and require logarithmically growing magnitude.
-/

@[expose] public section

namespace RigorousNN.Autoregressive.LoopedTape.Scalar

/-- Nearest integer numerator for a scalar rounded to the grid `1/s`. -/
noncomputable def level (s : ℕ) (u : ℝ) : ℤ := ⌊(s : ℝ)*u + 1/2⌋

theorem level_range (s : ℕ) (u : ℝ) (hu : u ∈ Set.Icc 0 1) :
    0 ≤ level s u ∧ level s u ≤ s := by
  have hl := Int.lt_floor_add_one ((s : ℝ)*u + 1/2)
  have hh := Int.floor_le ((s : ℝ)*u + 1/2)
  change 0 ≤ ⌊(s:ℝ)*u + 1/2⌋ ∧ ⌊(s:ℝ)*u + 1/2⌋ ≤ s
  constructor
  · apply Int.floor_nonneg.mpr
    linarith [mul_nonneg (Nat.cast_nonneg s) hu.1]
  · by_contra! h
    have he : (s:ℝ)+1 ≤ ⌊(s:ℝ)*u + 1/2⌋ := by exact_mod_cast Int.add_one_le_of_lt h
    linarith [mul_le_of_le_one_right (Nat.cast_nonneg s) hu.2]

/-- Unit-interval rounding at scale `s` retains all neighborhoods of the
optimal rounded head precisely when at least `m³` quantizer levels are available. -/
theorem quantized_code_injective_iff {A : Type*} {m : ℕ} (e : A ≃ Fin m) (hm : 2 ≤ m) (s : ℕ) :
    Function.Injective (fun t => level s (stencilEncoder e.toEmbedding t)) ↔ intervals m ≤ s := by
  classical
  let := Fintype.ofEquiv (Fin m) e.symm
  let F := stencilEncoder e.toEmbedding
  have hsize : Fintype.card A = m := by simpa using Fintype.card_congr e
  have hpos : (0 : ℝ) < intervals m := by
    have hh := Nat.pow_le_pow_left hm 3
    exact_mod_cast (show 0 < intervals m by unfold intervals; omega)
  constructor
  · intro inj
    let f (t : A × A × A) : Fin (s+1) := ⟨(level s (F t)).toNat, by
      have h := level_range s (F t) (stencilEncoder_range e.toEmbedding hm t)
      omega⟩
    have hf : Function.Injective f := by
      intro t u he
      apply inj
      have h := congrArg Fin.val he
      change (level s (F t)).toNat = (level s (F u)).toNat at h
      have ht := (level_range s _ (stencilEncoder_range e.toEmbedding hm t)).1
      have hu := (level_range s _ (stencilEncoder_range e.toEmbedding hm u)).1
      change 0 ≤ level s (F t) at ht
      change 0 ≤ level s (F u) at hu
      change level s (F t) = level s (F u)
      omega
    have h := Fintype.card_le_of_injective f hf
    simp only [Fintype.card_prod, hsize, Fintype.card_fin] at h
    unfold intervals
    have hh : m * (m*m) = m^3 := by ring
    omega
  · intro hslots
    have hs : (intervals m : ℝ) ≤ s := by exact_mod_cast hslots
    have strictly (t u : A × A × A) (htu : packed e.toEmbedding t < packed e.toEmbedding u) :
        level s (F t) < level s (F u) := by
      have hu : (intervals m : ℝ) * F u = packed e.toEmbedding u := stencilEncoder_eq _ hm u
      have ht : (intervals m : ℝ) * F t = packed e.toEmbedding t := stencilEncoder_eq _ hm t
      have ord : (packed e.toEmbedding t : ℝ) + 1 ≤ packed e.toEmbedding u := by exact_mod_cast htu
      have gap : 1 ≤ (intervals m : ℝ) * (F u - F t) := by rw [mul_sub, hu, ht]; linarith
      have nonneg : 0 ≤ F u - F t := by
        by_contra! hn
        linarith [mul_neg_of_pos_of_neg hpos hn]
      have he := mul_le_mul_of_nonneg_right hs nonneg
      have harg : (s:ℝ)*F t + 1/2 + 1 ≤ (s:ℝ)*F u + 1/2 := by linarith
      have hfloor := Int.floor_le_floor harg
      rw [Int.floor_add_one] at hfloor
      change ⌊(s:ℝ)*F t + 1/2⌋ < ⌊(s:ℝ)*F u + 1/2⌋
      omega
    intro t u he
    by_contra hn
    have hne : packed e.toEmbedding t ≠ packed e.toEmbedding u :=
      fun h => hn (packed_injective _ (by omega) h)
    change level s (F t) = level s (F u) at he
    rcases Nat.lt_or_gt_of_ne hne with h | h
    · exact (strictly t u h).ne he
    · exact (strictly u t h).ne he.symm

/-- Exact binary fractional-bit criterion for the unit scalar output. -/
theorem fractional_bits_iff {A : Type*} {m : ℕ} (e : A ≃ Fin m) (hm : 2 ≤ m) (b : ℕ) :
    Function.Injective (fun t => level (2 ^ b) (stencilEncoder e.toEmbedding t)) ↔
      m^3 - 1 ≤ 2 ^ b :=
  quantized_code_injective_iff e hm (2 ^ b)

/-- A positional score in units of `log(B)/2`. -/
def dotUnits {w : ℕ} (i j : Fin w) : ℤ := (6*(i.val : ℤ)+1)*j.val-3*(j.val : ℤ)^2

theorem dot_eq_integer_units {w : ℕ} (B : ℕ) (i j : Fin w) :
    dot B i j = (dotUnits i j : ℝ) * (Real.log B / 2) := by
  simp [dot, query, keyInt, dotUnits, Fin.sum_univ_two]
  ring

/-- Raw and shifted integer score magnitudes use at most `2b+4` bits over
widths at most `2 ^ b`, besides a sign bit and the fixed real unit `log(B)/2`. -/
theorem dot_units_bits {w b : ℕ} (hw : w ≤ 2 ^ b) (i j : Fin w) :
    |dotUnits i j| < (2:ℤ)^(2*b+4) ∧ |dotUnits i j - dotUnits i i| < (2:ℤ)^(2*b+4) := by
  have bounds (k : Fin w) : -3*(w:ℤ)^2 ≤ dotUnits i k ∧ dotUnits i k ≤ 7*(w:ℤ)^2 := by
    have hi : (i.val:ℤ) ≤ w := by exact_mod_cast i.isLt.le
    have hk : (k.val:ℤ) ≤ w := by exact_mod_cast k.isLt.le
    have hp := mul_le_mul hi hk (by positivity) (by positivity)
    have hs := pow_le_pow_left₀ (by positivity) hk 2
    have hw' : (w:ℤ) ≤ (w:ℤ)^2 := by exact_mod_cast Nat.le_self_pow (by decide) w
    have hnn : 0 ≤ (i.val:ℤ)*k.val := by positivity
    unfold dotUnits
    constructor <;> nlinarith [sq_nonneg (k.val:ℤ), Nat.cast_nonneg k.val (α := ℤ)]
  obtain ⟨hl,hu⟩ := bounds j
  obtain ⟨hil,hiu⟩ := bounds i
  have hwidth : (w:ℤ) ≤ 2 ^ b := by exact_mod_cast hw
  have hsq := pow_le_pow_left₀ (by positivity : 0 ≤ (w:ℤ)) hwidth 2
  have he : (2:ℤ)^(2*b+4) = ((2:ℤ)^b)^2*16 := by
    rw [pow_add, Nat.mul_comm, pow_mul]
    norm_num
  have hp : 0 < ((2:ℤ)^b)^2 := by positivity
  rw [he, abs_lt, abs_lt]
  omega

end RigorousNN.Autoregressive.LoopedTape.Scalar
