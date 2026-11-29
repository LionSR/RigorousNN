/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
module

public import RigorousNN.Autoregressive.PointerJump
public import Mathlib.Algebra.BigOperators.Field

/-!
# An integer implementation of the bit-valued pointer read

The dense positional softmax with gain log 7 has normalized integer-distance
weights proportional to 7^(-distance²). Keeping the target and its immediate
neighbors incurs at most 1/24 absolute error in each value coordinate in [0,1].
For bits the retained numerator and denominator are integers between 0 and 9.
-/

@[expose] public section

namespace RigorousNN.Autoregressive.PointerStencil

open Finset

/-- Gaussian weights after removal of the row's common exponential. -/
noncomputable def kernel {n : ℕ} (a j : Fin n) : ℝ := (1/7 : ℝ) ^ (Nat.dist a.val j.val)^2

/-- Weight seven at the target, one at either existing nearest neighbor. -/
def integerWeight {n : ℕ} (a j : Fin n) : ℕ :=
  if Nat.dist a.val j.val ≤ 1 then (if j = a then 7 else 1) else 0

noncomputable def tail {n : ℕ} (a j : Fin n) : ℝ :=
  if Nat.dist a.val j.val ≤ 1 then 0 else kernel a j

private theorem dist_square (x y : ℕ) : ((Nat.dist x y : ℝ))^2 = ((x : ℝ) - y)^2 := by
  rcases le_total x y with h | h
  · rw [Nat.dist_eq_sub_of_le h, Nat.cast_sub h]
    ring
  · rw [Nat.dist_eq_sub_of_le_right h, Nat.cast_sub h]

/-- Exact factorization of the dense normalized weight into an integer-grid
kernel divided by the total kernel mass. -/
theorem dense_weight {n : ℕ} (a j : Fin n) :
    Attention.softmax (Attention.positionalScores n (Real.log 7)) a j =
      kernel a j / ∑ k, kernel a k := by
  let g := Real.log 7
  have he : Real.exp (-g) = (1/7 : ℝ) := by
    dsimp [g]
    rw [Real.exp_neg, Real.exp_log (by norm_num : (0 : ℝ) < 7), one_div]
  have hscore (k : Fin n) :
      Attention.positionalScores n g a k =
        g*(a.val : ℝ)^2 + ((Nat.dist a.val k.val)^2 : ℕ)*(-g) := by
    simp [Attention.positionalScores, Matrix.mul_apply, Fin.sum_univ_two, dist_square]
    ring
  have hw (k : Fin n) : Real.exp (Attention.positionalScores n g a k) =
      Real.exp (g*(a.val : ℝ)^2) * kernel a k := by
    rw [hscore, Real.exp_add, Real.exp_nat_mul, he]
    rfl
  change Real.exp (Attention.positionalScores n g a j) /
    (∑ k, Real.exp (Attention.positionalScores n g a k)) = _
  simp_rw [hw]
  rw [← mul_sum]
  exact mul_div_mul_left _ _ (Real.exp_ne_zero _)

theorem kernel_split {n : ℕ} (a j : Fin n) :
    kernel a j = (integerWeight a j : ℝ)/7 + tail a j := by
  by_cases h : Nat.dist a.val j.val ≤ 1
  · by_cases he : j = a
    · subst j
      norm_num [kernel,integerWeight,tail]
    · have hd : Nat.dist a.val j.val = 1 := by
        have hn : j.val ≠ a.val := fun e => he (Fin.ext e)
        unfold Nat.dist at *
        omega
      simp [kernel,integerWeight,tail,hd,he]
  · simp [kernel,integerWeight,tail,h]

/-- The total omitted Gaussian mass is uniformly bounded, at any endpoint or
interior position of any finite prefix. -/
theorem tail_mass {n : ℕ} (a : Fin n) : ∑ j, tail a j ≤ (1/24 : ℝ) := by
  let r : ℝ := 1/49
  have ht (j : Fin n) : tail a j ≤ r ^ Nat.dist a.val j.val := by
    let d := Nat.dist a.val j.val
    by_cases hd : d ≤ 1
    · rw [tail, ite_eq_left (show Nat.dist a.val j.val ≤ 1 from hd)]
      positivity
    · change (if d ≤ 1 then 0 else (1/7 : ℝ)^(d^2)) ≤ _
      rw [ite_eq_right hd]
      have hsq : 2*d ≤ d^2 := by simpa [sq] using Nat.mul_le_mul_right d (show 2 ≤ d by omega)
      have he : r = (1/7 : ℝ)^2 := by norm_num [r]
      rw [he, ← pow_mul]
      exact pow_le_pow_of_le_one (by norm_num) (by norm_num) hsq
  have hr := Attention.radial_mass_le r (by norm_num [r]) (by norm_num [r]) a
  have he := sum_erase_add univ (fun j : Fin n => r^Nat.dist a.val j.val) (mem_univ a)
  have hf := sum_erase_add univ (tail a) (mem_univ a)
  have hc : tail a a = 0 := by simp [tail]
  have hsum := sum_le_sum (s := univ.erase a) fun j _ => ht j
  simp only [Nat.dist_self, pow_zero] at he
  rw [hc, add_zero] at hf
  norm_num [r] at hr
  linarith

/-- Clearing denominators of the three retained weights gives a total
between seven and nine; this bound is independent of the positional range. -/
theorem integer_denominator {n : ℕ} (a : Fin n) :
    7 ≤ ∑ j, integerWeight a j ∧ ∑ j, integerWeight a j ≤ 9 := by
  have hw : integerWeight a a = 7 := by simp [integerWeight]
  constructor
  · simpa [hw] using single_le_sum (f := integerWeight a) (fun _ _ => Nat.zero_le _) (mem_univ a)
  · have hbound (j : Fin n) :
        (integerWeight a j : ℝ) ≤ 7*(1/7 : ℝ)^Nat.dist a.val j.val := by
      by_cases hd : Nat.dist a.val j.val ≤ 1
      · by_cases he : j = a
        · subst j
          norm_num [integerWeight]
        · have h1 : Nat.dist a.val j.val = 1 := by
            have hn : j.val ≠ a.val := fun e => he (Fin.ext e)
            unfold Nat.dist at *
            omega
          norm_num [integerWeight,h1,he]
      · simp [integerWeight,hd]
    have hu := sum_le_sum (s := univ) (fun j _ => hbound j)
    rw [← mul_sum] at hu
    have hrad := Attention.radial_mass_le (1/7 : ℝ) (by norm_num) (by norm_num) a
    norm_num at hrad
    by_contra! hbig
    have hten : 10 ≤ (∑ j, integerWeight a j : ℕ) := by omega
    have hreal : (10 : ℝ) ≤ ∑ j, (integerWeight a j : ℝ) := by exact_mod_cast hten
    linarith

/-- Perturbation of an average of [0,1]-valued numbers when adding a tail of
weight B to a retained denominator A≥1. -/
private theorem normalized_tail {A B u v : ℝ} (hA : 1 ≤ A) (hB : 0 ≤ B)
    (hu : 0 ≤ u ∧ u ≤ A) (hv : 0 ≤ v ∧ v ≤ B) :
    |(u+v)/(A+B)-u/A| ≤ B := by
  have hAp : 0 < A := by linarith
  have hD : 0 < A+B := by linarith
  have hmean : 0 ≤ u/A ∧ u/A ≤ 1 := ⟨div_nonneg hu.1 hAp.le, (div_le_one hAp).mpr hu.2⟩
  have hid : (u+v)/(A+B)-u/A = (v-B*(u/A))/(A+B) := by
    field_simp
    ring
  rw [hid,abs_div,abs_of_pos hD,div_le_iff₀ hD]
  have hprod : 0 ≤ B*(u/A) ∧ B*(u/A) ≤ B := ⟨mul_nonneg hB hmean.1,
    (mul_le_mul_of_nonneg_left hmean.2 hB).trans_eq (mul_one _)⟩
  have hdiff : |v-B*(u/A)| ≤ B :=
    abs_le.mpr ⟨by linarith [hv.1,hprod.2], by linarith [hv.2,hprod.1]⟩
  exact hdiff.trans (le_mul_of_one_le_right hB (by linarith))

/-- Read using only the three integer weights. -/
noncomputable def read {n : ℕ} (a : Fin n) (x : Fin n → ℝ) : ℝ :=
  (∑ j, (integerWeight a j : ℝ)*x j) / ∑ j, (integerWeight a j : ℝ)

/-- Numerical error between the ordinary dense softmax and the retained
integer kernel, for every value coordinate in the unit interval. -/
theorem read_error {n : ℕ} (a : Fin n) (x : Fin n → ℝ) (hx : ∀ j, 0 ≤ x j ∧ x j ≤ 1) :
    |(∑ j, Attention.softmax (Attention.positionalScores n (Real.log 7)) a j*x j) -
      read a x| ≤ 1 / 24 := by
  let near (j : Fin n) : ℝ := (integerWeight a j : ℝ)/7
  have hn (j : Fin n) : 0 ≤ near j := by dsimp [near]; positivity
  have ht (j : Fin n) : 0 ≤ tail a j := by unfold tail kernel; split <;> positivity
  have hA : 1 ≤ ∑ j, near j := by
    have hw : near a = 1 := by norm_num [near,integerWeight]
    simpa [hw] using single_le_sum (s := univ) (fun j _ => hn j) (mem_univ a)
  have hnum (w : Fin n → ℝ) (hw : ∀ j, 0 ≤ w j) :
      0 ≤ ∑ j, w j*x j ∧ ∑ j, w j*x j ≤ ∑ j, w j :=
    ⟨sum_nonneg (fun j _ => mul_nonneg (hw j) (hx j).1),
      sum_le_sum (fun j _ => (mul_le_mul_of_nonneg_left (hx j).2 (hw j)).trans_eq (mul_one _))⟩
  have hnrm := normalized_tail hA (sum_nonneg fun j _ => ht j) (hnum near hn) (hnum _ ht)
  have hnear : (∑ j, near j*x j)/(∑ j, near j) = read a x := by
    dsimp [near,read]
    simp_rw [div_mul_eq_mul_div]
    rw [← Finset.sum_div, ← Finset.sum_div]
    exact div_div_div_cancel_right₀ (by norm_num : (7 : ℝ) ≠ 0) _ _
  have hdense : (∑ j, Attention.softmax (Attention.positionalScores n (Real.log 7)) a j*x j) =
      ((∑ j, near j*x j)+(∑ j, tail a j*x j))/((∑ j, near j)+(∑ j, tail a j)) := by
    simp_rw [dense_weight, div_mul_eq_mul_div]
    rw [←Finset.sum_div]
    simp_rw [kernel_split, add_mul]
    simp only [sum_add_distrib,near]
  rw [hdense, ←hnear]
  exact hnrm.trans (tail_mass a)

/-- For stored bits the numerator fits the same small integer range. -/
theorem integer_numerator {n : ℕ} (a : Fin n) (bits : Fin n → Fin 2) :
    (∑ j, integerWeight a j * (bits j).val) ≤ 9 :=
  (sum_le_sum (s := univ) (g := integerWeight a) fun j _ => by
    simpa using (Nat.mul_le_mul_left (integerWeight a j) (Nat.le_of_lt_succ (bits j).isLt))).trans
      (integer_denominator a).2

private theorem weight_eq_offsets {n : ℕ} (a j : Fin n) :
    integerWeight a j = (if j = a then 7 else 0) +
      (if j.val + 1 = a.val then 1 else 0) + (if a.val + 1 = j.val then 1 else 0) := by
  by_cases he : j = a
  · subst j
    simp [integerWeight]
  · have hne : j.val ≠ a.val := fun h => he (Fin.ext h)
    unfold integerWeight Nat.dist
    split_ifs <;> omega

/-- Actual indexed implementation with at most three memory reads. -/
def localSum {n : ℕ} (a : Fin n) (v : Fin n → ℕ) : ℕ :=
  7 * v a +
    (if h : 0 < a.val then v ⟨a.val-1, by omega⟩ else 0) +
    (if h : a.val + 1 < n then v ⟨a.val+1,h⟩ else 0)

theorem localSum_eq {n : ℕ} (a : Fin n) (v : Fin n → ℕ) :
    localSum a v = ∑ j, integerWeight a j * v j := by
  have hm (j : Fin n) : integerWeight a j * v j = (if j = a then 7 * v j else 0) +
      (if j.val + 1 = a.val then v j else 0) + (if a.val + 1 = j.val then v j else 0) := by
    rw [weight_eq_offsets, add_mul, add_mul]
    simp [ite_mul]
  simp_rw [hm]
  rw [sum_add_distrib, sum_add_distrib]
  simp only [localSum, sum_ite_eq', mem_univ, ite_true]
  congr 1
  · congr 1
    split
    · rename_i hp
      let l : Fin n := ⟨a.val-1, by omega⟩
      have h (j : Fin n) : j.val + 1 = a.val ↔ j = l := by
        rw [Fin.ext_iff]
        dsimp [l]
        omega
      simp_rw [h]
      simp [l]
    · have hn (j : Fin n) : j.val + 1 ≠ a.val := by omega
      simp [hn]
  · split
    · rename_i hp
      let r : Fin n := ⟨a.val+1,hp⟩
      have h (j : Fin n) : a.val+1 = j.val ↔ j = r := by
        rw [Fin.ext_iff]
        exact eq_comm
      simp_rw [h]
      simp [r]
    · have hn (j : Fin n) : a.val+1 ≠ j.val := by omega
      simp [hn]

/-- Nearest multiple of 1/16, returned as its integer numerator. -/
def quantize16 (u d : ℕ) : ℕ := (32*u+d)/(2*d)

theorem quantize16_error (u d : ℕ) (hd : 0 < d) :
    |(quantize16 u d : ℝ)/16 - (u : ℝ)/d| ≤ 1/32 := by
  let z := quantize16 u d
  have hlow : z * (2*d) ≤ 32*u+d := Nat.div_mul_le_self _ _
  have hhigh : 32*u+d < (2*d)*(z+1) := Nat.lt_mul_div_succ _ (by omega)
  have hpos : (0 : ℝ) < d := by exact_mod_cast hd
  have hl : (z : ℝ) * (2*d) ≤ 32*u+d := by exact_mod_cast hlow
  have hh : (32:ℝ)*u+d < 2*d*(z+1) := by exact_mod_cast hhigh
  change |(z : ℝ)/16 - (u : ℝ)/d| ≤ _
  rw [abs_le]
  constructor <;> field_simp <;> nlinarith

theorem quantize16_le {u d : ℕ} (hd : 0 < d) (hu : u ≤ d) : quantize16 u d ≤ 16 := by
  apply Nat.le_of_lt_succ
  apply (Nat.div_lt_iff_lt_mul (by omega : 0 < 2*d)).mpr
  omega

/-- No exponentials or real-valued sums in the implementation. -/
def localCode {n : ℕ} (a : Fin n) (v : Fin n → Fin 2) : ℕ :=
  quantize16 (localSum a (fun j => (v j).val)) (localSum a (fun _ => 1))

/-- The integer code has 17 possible levels. -/
theorem localCode_le {n : ℕ} (a : Fin n) (v : Fin n → Fin 2) : localCode a v ≤ 16 := by
  unfold localCode
  simp only [localSum_eq, mul_one]
  apply quantize16_le (by have := (integer_denominator a).1; omega)
  exact sum_le_sum fun j _ => by
    simpa using (Nat.mul_le_mul_left (integerWeight a j) (Nat.le_of_lt_succ (v j).isLt))

/-- One clipped value coordinate produced using a three-read kernel and four
fractional bits agrees with the dense softmax result. The numerical difference
before clipping is at most 1/24 + 1/32 = 7/96. -/
theorem localCode_dense_error {n : ℕ} (a : Fin n) (v : Fin n → Fin 2) :
    |(localCode a v : ℝ)/16 - Attention.bitRead (fun j => decide (v j = 1)) a| ≤ 7/96 := by
  let U := ∑ j, integerWeight a j * (v j).val
  let D := ∑ j, integerWeight a j
  have hD : 0 < D := by have := (integer_denominator a).1; dsimp [D]; omega
  have hn (j : Fin n) : 0 ≤ ((v j).val : ℝ) ∧ ((v j).val : ℝ) ≤ 1 :=
    ⟨Nat.cast_nonneg _, by exact_mod_cast Nat.le_of_lt_succ (v j).isLt⟩
  have hr := read_error a (fun j => ((v j).val : ℝ)) hn
  have hreal : read a (fun j => ((v j).val : ℝ)) = (U : ℝ)/D := by
    simp [read, U, D, Nat.cast_sum, Nat.cast_mul]
  have hbit (j : Fin n) : (if decide (v j = 1) then (1 : ℝ) else 0) = (v j).val := by
    have h : v j = 0 ∨ v j = 1 := by omega
    rcases h with h | h <;> simp [h]
  simp only [localCode, localSum_eq, mul_one]
  change |(quantize16 U D : ℝ)/16 - _| ≤ _
  have hs : |(U : ℝ)/D - Attention.bitRead (fun j => decide (v j = 1)) a| ≤ 1/24 := by
    rw [hreal, abs_sub_comm] at hr
    simpa only [Attention.bitRead, Matrix.mulVec, dotProduct, hbit] using hr
  linarith only [abs_sub_le ((quantize16 U D : ℝ)/16) ((U : ℝ)/D)
    (Attention.bitRead (fun j => decide (v j = 1)) a), quantize16_error U D hD, hs]

/-- A further residual error of at most 1/96 on the quantized coordinate
still leaves enough room to recover the exact requested bit. -/
theorem localCode_recovers {n : ℕ} (a : Fin n) (v : Fin n → Fin 2) (e : ℝ) (he : |e| ≤ 1 / 96) :
    PointerJump.clip ((localCode a v : ℝ)/16 + e) = (v a).val := by
  let y := Attention.bitRead (fun j => decide (v j = 1)) a
  let z := (localCode a v : ℝ)/16
  have h : |z-y+e| ≤ 1/12 := by
    calc
      _ ≤ |z-y| + |e| := abs_add_le _ _
      _ ≤ _ := by linarith only [localCode_dense_error a v, he]
  have hc := PointerJump.clip_corrects_noise v a (z-y+e) h
  change PointerJump.clip (y+(z-y+e)) = _ at hc
  rwa [show y+(z-y+e)=z+e by ring] at hc

/-- The executable bit decision on the quantized integer code. -/
def readBit {n : ℕ} (a : Fin n) (v : Fin n → Fin 2) : Fin 2 :=
  if 8 ≤ localCode a v then 1 else 0

theorem readBit_exact {n : ℕ} (a : Fin n) (v : Fin n → Fin 2) : readBit a v = v a := by
  let bits (j : Fin n) := decide (v j = 1)
  have hm := Attention.bitRead_margin bits a
  have h := localCode_dense_error a v
  change |(localCode a v : ℝ)/16 - Attention.bitRead bits a| ≤ 7/96 at h
  have hb : v a = 0 ∨ v a = 1 := by omega
  rcases hb with hb | hb
  · have hraw := hm.2 (by simp [bits,hb])
    have hlim : (localCode a v : ℝ) < 8 := by linarith [(abs_le.mp h).2]
    have hnat : localCode a v < 8 := by exact_mod_cast hlim
    simp [readBit,hb,hnat.not_ge]
  · have hraw := hm.1 (by simp [bits,hb])
    have hlim : (8 : ℝ) ≤ localCode a v := by linarith [(abs_le.mp h).1]
    have hnat : 8 ≤ localCode a v := by exact_mod_cast hlim
    simp [readBit,hb,hnat]

end RigorousNN.Autoregressive.PointerStencil
