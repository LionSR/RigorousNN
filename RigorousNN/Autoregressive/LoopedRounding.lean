/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
module

public import RigorousNN.Autoregressive.LoopedTuring

/-!
# Exact fixed-point stencil for a tied full-attention tape block

Centered exponentials rounded to the nearest eighth have integer units
`8,1,0,0,...` at distances `0,1,2,3,...`. The normalized numerator of a
binary channel and its denominator are in `[0,10]`. Rounding the normalized
read to the nearest thirty-second falls inside the robustness margin. Thus the
same recurrent ReLU map has a bounded-arithmetic implementation at every
width, even as absolute positions and their unshifted scores grow.
-/

@[expose] public section

namespace RigorousNN.Autoregressive.LoopedTape

/-- Integer numerator of a rounded exponential, with denominator eight. -/
def units : ℕ → ℕ
  | 0 => 8
  | 1 => 1
  | _ + 2 => 0

/-- Nearest-eighth rounding of the original centered exponential gives exactly
the stated three-point (center plus its two neighbors) integer stencil. -/
theorem floor_weight_eq (d : ℕ) : ⌊8 * weight d + 1 / 2⌋ = (units d : ℤ) := by
  apply Int.floor_eq_iff.mpr
  match d with
  | 0 => norm_num [units]
  | 1 =>
    simp only [units, Nat.cast_one, Int.cast_one]
    constructor <;> linarith [near_weight_bounds.1, near_weight_bounds.2]
  | d + 2 =>
    have hle : (1 / 7 : ℝ) ^ (d + 2) ≤ 1 := pow_le_one₀ (by norm_num) (by norm_num)
    have hu := weight_far_upper (Nat.le_add_left 2 d)
    simp only [units, Nat.cast_zero, Int.cast_zero]
    constructor <;> linarith [weight_pos (d + 2)]

/-- Integer denominator; the common factor of eight cancels in normalization. -/
def denominator {w : ℕ} (i : Fin w) : ℕ := ∑ j : Fin w, units (Nat.dist i.val j.val)

private theorem units_le (d : ℕ) : (units d : ℝ) ≤ 8 * (1 / 7 : ℝ) ^ d := by
  match d with
  | 0 | 1 => norm_num [units]
  | d + 2 => simp [units]

/-- The denominator always lies between eight and ten, including at endpoints
and on one-site tapes. -/
theorem rounded_denominator_bounds {w : ℕ} (i : Fin w) :
    8 ≤ denominator i ∧ denominator i ≤ 10 := by
  constructor
  · simpa [denominator, units] using Finset.single_le_sum (fun (j : Fin w) _ =>
      Nat.zero_le (units (Nat.dist i.val j.val))) (Finset.mem_univ i)
  · have h : (denominator i : ℝ) ≤ 8 * (4/3) := calc
      _ = ∑ j : Fin w, (units (Nat.dist i.val j.val) : ℝ) := by simp [denominator]
      _ ≤ ∑ j : Fin w, 8 * (1 / 7 : ℝ) ^ Nat.dist i.val j.val :=
        Finset.sum_le_sum (fun _ _ => units_le _)
      _ ≤ _ := by rw [← Finset.mul_sum]; linarith [geometric_mass i]
    by_contra hn
    have hh : (11 : ℝ) ≤ denominator i := by exact_mod_cast Nat.lt_of_not_ge hn
    linarith

/-- One output coordinate of the rounded full-attention head. -/
noncomputable def roundedRead {w : ℕ} (i : Fin w) (v : Fin w → ℝ) : ℝ :=
  (∑ j : Fin w, (units (Nat.dist i.val j.val) : ℝ) * v j) / denominator i

/-- The rounded kernel meets the same hit/miss contract as ordinary softmax. -/
noncomputable def rounded (w : ℕ) : NeighborReader w where
  avg := roundedRead
  hit i j v hnn hj hv := by
    have hs := Finset.single_le_sum (fun (k : Fin w) _ =>
      mul_nonneg (Nat.cast_nonneg (units (Nat.dist i.val k.val)) : (0 : ℝ) ≤ _) (hnn k))
      (Finset.mem_univ j)
    rw [hv, mul_one] at hs
    have hj' : (1 : ℝ) ≤ units (Nat.dist i.val j.val) := by
      obtain h | h : Nat.dist i.val j.val = 0 ∨ Nat.dist i.val j.val = 1 := by omega
      all_goals norm_num [h, units]
    obtain ⟨hl, hu⟩ := rounded_denominator_bounds i
    have hl' : (8 : ℝ) ≤ denominator i := by exact_mod_cast hl
    have hu' : (denominator i : ℝ) ≤ 10 := by exact_mod_cast hu
    rw [roundedRead, le_div_iff₀ (by linarith)]
    linarith
  miss i v _ hmiss := by
    have h : ∀ j : Fin w, (units (Nat.dist i.val j.val) : ℝ) * v j = 0 := by
      intro j
      match hd : Nat.dist i.val j.val with
      | 0 | 1 => simp [hmiss j (by omega)]
      | d + 2 => simp [units]
    simp [roundedRead, h]

/-- Round any real number to a grid with five fractional bits. -/
noncomputable def snapRead (u : ℝ) : ℝ := (⌊32*u + 1/2⌋ : ℤ) / 32

theorem snapRead_error (u : ℝ) : |snapRead u - u| ≤ 1 / 64 := by
  unfold snapRead
  obtain ⟨hl, hu⟩ := Int.floor_eq_iff.mp (rfl : ⌊32*u + 1/2⌋ = _)
  rw [abs_le]
  constructor <;> linarith

/-- Recurrent update with both attention rounding operations actually applied. -/
noncomputable def quantizedBlock {A : Type*} [Fintype A] [DecidableEq A] {w : ℕ}
    (rule : A → A → A → A) (blank : A) (X : Registers w A) : Registers w A :=
  fun i => pointwise rule blank (fun c => if color i.val = c then 1 else 0)
    (fun c a => snapRead (roundedRead i (fun j => X j c a)))

theorem quantizedBlock_encode {A : Type*} [Fintype A] [DecidableEq A] {w : ℕ}
    (rule : A → A → A → A) (blank : A) (s : Fin w → A) :
    quantizedBlock rule blank (encode blank s) = encode blank (localStep rule blank s) := by
  let u (i : Fin w) (c : Fin 3) (a : A) := roundedRead i (fun j => encode blank s j c a)
  let e : Registers w A := fun i c a => snapRead (u i c a) - u i c a
  have he : ∀ i c a, |e i c a| ≤ 1/64 := fun _ _ _ => snapRead_error _
  rw [← block_encode (rounded w) rule blank s e he]
  funext i c a
  have hs (z : ℝ) : z + (snapRead z - z) = snapRead z := by ring
  simp only [block, rounded, e, u, hs, quantizedBlock]

/-- The state fed back is the real output of the explicitly rounded block. -/
theorem quantized_iterate_eq {A : Type*} [Fintype A] [DecidableEq A] {w : ℕ}
    (rule : A → A → A → A) (blank : A) (s : Fin w → A) (t : ℕ) :
    (quantizedBlock rule blank)^[t] (encode blank s) =
      encode blank ((localStep rule blank)^[t] s) := by
  induction t with
  | zero => rfl
  | succ t ih =>
    rw [Function.iterate_succ_apply', ih, quantizedBlock_encode, Function.iterate_succ_apply']

end RigorousNN.Autoregressive.LoopedTape
