/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
module

public import RigorousNN.Autoregressive.LoopedKernel
import Mathlib.Data.Nat.Choose.Cast

/-!
# Addressing three ordered neighbors through one scalar softmax output

An asymmetric parabolic positional score has relative weights
`1,1/B,1/B²` at the center, right and left. At any interior point one
ordinary scalar-valued head recovers their ordered finite digits to a
uniform additive margin after one affine rescaling.
-/

@[expose] public section

namespace RigorousNN.Autoregressive.LoopedTape.Scalar

open Finset

/-- Integer gaps of the biased positional scores. -/
def exponent (i j : ℕ) : ℕ :=
  let d := Nat.dist i j
  3 * d.choose 2 + if i ≤ j then d else 2*d

/-- Two-dimensional query for an alphabet-dependent radix, independent of tape length. -/
noncomputable def query {w : ℕ} (B : ℕ) (i : Fin w) : Fin 2 → ℝ :=
  ![(3 * (i.val : ℝ) + 1/2) * Real.log B, -(3/2) * Real.log B]

noncomputable def dot {w : ℕ} (B : ℕ) (i j : Fin w) : ℝ :=
  ∑ a, query B i a * (keyInt j a : ℝ)

private theorem centered_dot {w : ℕ} (B : ℕ) (i j : Fin w) :
    dot B i j - dot B i i = -(exponent i.val j.val : ℝ) * Real.log B := by
  let d := Nat.dist i.val j.val
  have hscore (k : Fin w) : dot B i k = Real.log B *
      ((3 * (i.val : ℝ) + 1/2) * k.val - (3/2)*(k.val : ℝ)^2) := by
    simp [dot, query, keyInt, Fin.sum_univ_two]
    ring
  rw [hscore, hscore]
  by_cases h : i.val ≤ j.val
  · have hd : (d : ℝ) = (j.val : ℝ) - i.val := by
      dsimp [d]
      rw [Nat.dist_eq_sub_of_le h, Nat.cast_sub h]
    change _ = -((3*d.choose 2 + if i.val ≤ j.val then d else 2*d : ℕ) : ℝ) * _
    rw [ite_eq_left h]
    push_cast
    rw [Nat.cast_choose_two, hd]
    ring
  · have hd : (d : ℝ) = (i.val : ℝ) - j.val := by
      dsimp [d]
      rw [Nat.dist_eq_sub_of_le_right (by omega), Nat.cast_sub (by omega)]
    change _ = -((3*d.choose 2 + if i.val ≤ j.val then d else 2*d : ℕ) : ℝ) * _
    rw [ite_eq_right h]
    push_cast
    rw [Nat.cast_choose_two, hd]
    ring

/-- The central positional score is a global maximum at every width. -/
theorem dot_le_diagonal {w B : ℕ} (hB : 1 ≤ B) (i j : Fin w) : dot B i j ≤ dot B i i := by
  rw [← sub_nonpos, centered_dot]
  exact mul_nonpos_of_nonpos_of_nonneg (neg_nonpos.mpr (Nat.cast_nonneg _))
    (Real.log_nonneg (by exact_mod_cast hB))

/-- Each relative weight is a power of the reciprocal radix. -/
noncomputable def weight (B i j : ℕ) : ℝ := (1 / (B : ℝ)) ^ exponent i j

theorem exp_dot_shift {w : ℕ} {B : ℕ} (hB : 0 < B) (i j : Fin w) :
    Real.exp (dot B i j - dot B i i) = weight B i.val j.val := by
  rw [centered_dot, neg_mul, Real.exp_neg, Real.exp_nat_mul,
    Real.exp_log (by exact_mod_cast hB)]
  simp [weight]

/-- A scalar dot-product softmax with no value transformation. -/
noncomputable def read {w : ℕ} (B : ℕ) (i : Fin w) (v : Fin w → ℝ) : ℝ :=
  softmaxAverage (dot B i) v

theorem read_eq {w : ℕ} {B : ℕ} (hB : 0 < B) (i : Fin w) (v : Fin w → ℝ) :
    read B i v = (∑ j : Fin w, weight B i.val j.val * v j) /
    (∑ j : Fin w, weight B i.val j.val) := by
  have h (j : Fin w) : Real.exp (dot B i j) =
      Real.exp (dot B i i) * weight B i.val j.val := by
    rw [← exp_dot_shift hB, ← Real.exp_add]
    ring_nf
  have num : (∑ j, Real.exp (dot B i j)*v j) = Real.exp (dot B i i) *
      ∑ j, weight B i.val j.val * v j := by
    rw [Finset.mul_sum]
    exact Finset.sum_congr rfl (fun j _ => by rw [h, mul_assoc])
  have den : (∑ j, Real.exp (dot B i j)) = Real.exp (dot B i i) *
      ∑ j : Fin w, weight B i.val j.val := by
    rw [Finset.mul_sum]
    exact Finset.sum_congr rfl (fun j _ => h j)
  rw [read, softmaxAverage, num, den, mul_div_mul_left _ _ (Real.exp_ne_zero _)]

private theorem near_exponents {w : ℕ} (l i r : Fin w) (hl : l.val + 1 = i.val)
    (hr : i.val + 1 = r.val) :
    exponent i.val l.val = 2 ∧ exponent i.val i.val = 0 ∧ exponent i.val r.val = 1 := by
  have dl : Nat.dist i.val l.val = 1 := by rw [Nat.dist_eq_sub_of_le_right (by omega)]; omega
  have dr : Nat.dist i.val r.val = 1 := by rw [Nat.dist_eq_sub_of_le (by omega)]; omega
  simp [exponent, dl, dr, show ¬ i.val ≤ l.val by omega, show i.val ≤ r.val by omega]

theorem far_exponent {i j : ℕ} (h : 2 ≤ Nat.dist i j) :
    Nat.dist i j + 3 ≤ exponent i j := by
  let d := Nat.dist i j
  have hd : 2 ≤ d := h
  have hh : 0 < d.choose 2 := Nat.choose_pos hd
  change d + 3 ≤ 3 * d.choose 2 + if i ≤ j then d else 2*d
  split <;> omega

private theorem far_mass {w B : ℕ} (hB : 4 ≤ B) (l i r : Fin w)
    (hl : l.val + 1 = i.val) (hr : i.val + 1 = r.val) :
    (∑ j ∈ ({l,i,r} : Finset (Fin w))ᶜ, weight B i.val j.val) ≤ 2*(1/(B:ℝ))^3 := by
  let ρ := (1 / (B : ℝ))
  have hpos : (0 : ℝ) < B := by exact_mod_cast (by omega : 0 < B)
  have hρ : 0 ≤ ρ := by dsimp [ρ]; positivity
  have hρ' : ρ ≤ 1 / 4 := by
    dsimp [ρ]
    apply one_div_le_one_div_of_le (by norm_num)
    exact_mod_cast hB
  have hrad := Attention.radial_mass_le ρ hρ (by linarith) i
  have hdiv : ρ / (1 - ρ) ≤ 1 / 2 := (div_le_iff₀ (by linarith)).mpr (by linarith)
  have hrad' : ∑ j : Fin w, ρ ^ Nat.dist i.val j.val ≤ 2 := by linarith
  let U := ({l,i,r} : Finset (Fin w))ᶜ
  have hsub : ∑ j ∈ U, ρ ^ Nat.dist i.val j.val ≤ ∑ j : Fin w, ρ ^ Nat.dist i.val j.val :=
    Finset.sum_le_univ_sum_of_nonneg (fun j => pow_nonneg hρ _)
  have hdec (j : Fin w) (hj : j ∈ U) : weight B i.val j.val ≤ ρ^3 * ρ^Nat.dist i.val j.val := by
    have hn : j ≠ l ∧ j ≠ i ∧ j ≠ r := by simpa [U] using hj
    have hd : 2 ≤ Nat.dist i.val j.val := by
      rcases le_total i.val j.val with h | h
      · rw [Nat.dist_eq_sub_of_le h]
        by_contra hh
        have he : j = i ∨ j = r := by
          rcases (show j.val = i.val ∨ j.val = r.val by omega) with e | e
          · exact Or.inl (Fin.ext e)
          · exact Or.inr (Fin.ext e)
        tauto
      · rw [Nat.dist_eq_sub_of_le_right h]
        by_contra hh
        have he : j = l ∨ j = i := by
          rcases (show j.val = l.val ∨ j.val = i.val by omega) with e | e
          · exact Or.inl (Fin.ext e)
          · exact Or.inr (Fin.ext e)
        tauto
    rw [← pow_add]
    exact pow_le_pow_of_le_one hρ (by linarith) (by simpa [Nat.add_comm] using far_exponent hd)
  calc
    _ ≤ ∑ j ∈ U, ρ^3 * ρ^Nat.dist i.val j.val := Finset.sum_le_sum hdec
    _ = ρ^3 * ∑ j ∈ U, ρ^Nat.dist i.val j.val := (Finset.mul_sum ..).symm
    _ ≤ _ := by
      change _ ≤ 2*ρ^3
      rw [mul_comm 2]
      exact mul_le_mul_of_nonneg_left (hsub.trans hrad') (pow_nonneg hρ _)

/-- All three ordered digits occupy separate radix places. -/
def code (B l c r : ℕ) : ℕ := B^2*c + B*r + l

/-- Affine scale used on the normalized head, independent of tape length. -/
def scale (B : ℕ) : ℕ := B^2+B+1

/-- For alphabet digits in `[0,M]`, one scalar ordinary-softmax average encodes
the entire ordered neighborhood to within one sixteenth of an integer. -/
theorem ordered_read_error {w B M : ℕ} (hB : 64 * (M + 1) ≤ B) (l i r : Fin w)
    (hl : l.val + 1 = i.val) (hr : i.val + 1 = r.val) (v : Fin w → ℕ) (hv : ∀ j, v j ≤ M) :
    |(scale B : ℝ) * read B i (fun j => (v j : ℝ)) -
      (code B (v l) (v i) (v r) : ℝ)| ≤ 1/16 := by
  let U := ({l,i,r} : Finset (Fin w))ᶜ
  let D := ∑ j ∈ U, weight B i.val j.val
  let E := ∑ j ∈ U, weight B i.val j.val * (v j : ℝ)
  let B' : ℝ := B
  have hb : (4 : ℝ) ≤ B' := by dsimp [B']; exact_mod_cast (show 4 ≤ B by omega)
  have hbpos : 0 < B' := by linarith
  have hscale : (scale B : ℝ) = B'^2+B'+1 := by simp [scale, B']
  have hcode : (code B (v l) (v i) (v r) : ℝ) = B'^2*(v i)+B'*(v r)+(v l) := by
    simp [code, B']
  have hD : 0 ≤ D := Finset.sum_nonneg (fun _ _ => by unfold weight; positivity)
  have hE : 0 ≤ E := Finset.sum_nonneg (fun _ _ => by unfold weight; positivity)
  have hEM : E ≤ M * D := by
    rw [mul_comm (M : ℝ)]
    dsimp [E,D]
    rw [Finset.sum_mul]
    exact Finset.sum_le_sum (fun j _ => mul_le_mul_of_nonneg_left
      (by exact_mod_cast hv j) (by unfold weight; positivity))
  have hDtail : D ≤ 2*(1/B')^3 := far_mass (by omega) l i r hl hr
  have hs : (scale B : ℝ) ≤ 2*B'^2 := by
    rw [hscale]
    nlinarith [mul_nonneg hbpos.le (show 0 ≤ B' - 2 by linarith)]
  have hsm : (scale B : ℝ) * M * D ≤ 1/16 := by
    calc
      _ ≤ (2*B'^2) * M * (2*(1/B')^3) :=
        mul_le_mul (mul_le_mul_of_nonneg_right hs (Nat.cast_nonneg _))
          hDtail hD (by positivity)
      _ = 4*M/B' := by field_simp; ring
      _ ≤ _ := (div_le_iff₀ hbpos).mpr (by
        have hbound : (64 : ℝ)*(M+1) ≤ B' := by dsimp [B']; exact_mod_cast hB
        linarith)
  have hcm : (code B (v l) (v i) (v r) : ℝ) ≤ (scale B : ℝ)*M := by
    rw [hcode, hscale]
    have h₁ := mul_le_mul_of_nonneg_left (by exact_mod_cast hv i : (v i : ℝ) ≤ M)
      (pow_nonneg hbpos.le 2)
    have h₂ := mul_le_mul_of_nonneg_left (by exact_mod_cast hv r : (v r : ℝ) ≤ M) hbpos.le
    have h₃ : (v l : ℝ) ≤ M := by exact_mod_cast hv l
    linarith
  have hli : l ≠ i := fun e => by have h := congrArg Fin.val e; omega
  have hir : i ≠ r := fun e => by have h := congrArg Fin.val e; omega
  have hlr : l ≠ r := fun e => by have h := congrArg Fin.val e; omega
  obtain ⟨el, ec, er⟩ := near_exponents l i r hl hr
  let N := (v l : ℝ) / B'^2 + v i + v r / B'
  let Z := 1/B'^2 + 1 + 1/B'
  have hnum : (∑ j : Fin w, weight B i.val j.val * v j) = N + E := by
    rw [← Finset.sum_add_sum_compl ({l,i,r} : Finset (Fin w))]
    congr 1
    simp [N, weight, hli, hir, hlr, el, ec, er, B', div_eq_mul_inv]
    ring
  have hden : (∑ j : Fin w, weight B i.val j.val) = Z + D := by
    rw [← Finset.sum_add_sum_compl ({l,i,r} : Finset (Fin w))]
    congr 1
    simp [Z, weight, hli, hir, hlr, el, ec, er, B']
    ring
  have hcross : (scale B : ℝ) * N = (code B (v l) (v i) (v r) : ℝ) * Z := by
    rw [hcode,hscale]
    dsimp [N,Z]
    field_simp
    ring
  have hZ : 1 ≤ Z := by
    dsimp [Z]
    linarith [one_div_pos.mpr (pow_pos hbpos 2), one_div_pos.mpr hbpos]
  have hzpos : 0 < Z+D := by linarith
  have hsE := mul_le_mul_of_nonneg_left hEM (Nat.cast_nonneg (scale B) : (0:ℝ) ≤ _)
  have hcD := mul_le_mul_of_nonneg_right hcm hD
  have hcp : 0 ≤ (code B (v l) (v i) (v r) : ℝ) * D := by positivity
  have hsp : 0 ≤ (scale B : ℝ) * E := by positivity
  rw [read_eq (by omega), hnum, hden, ← mul_div_assoc, abs_le]
  constructor
  · rw [le_sub_iff_add_le, le_div_iff₀ hzpos]
    nlinarith only [hsm, hcross, hcD, hZ, hD, hsp]
  · rw [sub_le_iff_le_add, div_le_iff₀ hzpos]
    nlinarith only [hsm, hcross, hsE, hZ, hD, hcp]

end RigorousNN.Autoregressive.LoopedTape.Scalar
