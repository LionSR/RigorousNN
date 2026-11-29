/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
module

public import RigorousNN.Autoregressive.UniversalGrid
public import Mathlib.Data.Nat.Sqrt

/-!
# Integer positional resources for the fixed-gain three-head grid

The width-one schedule places row `r` at slots `r²,…,(r+1)²−1`. Every
query, key and score in the three predecessor heads has an integer realization.
Their magnitudes grow at most linearly in the number of tokens.
-/

@[expose] public section

namespace RigorousNN.Autoregressive.GridTransformer

open GridSchedule GridRetrieval

private abbrev siteAt (k : ℕ) := atSlot (w := 1) (by decide) k

private theorem slot_bounds (k : ℕ) :
    (siteAt k).row ^ 2 ≤ k ∧ k < ((siteAt k).row + 1) ^ 2 := by
  have hs := slot_atSlot (w := 1) (by decide) k
  change start 1 (siteAt k).row + (siteAt k).col.val = k at hs
  rw [start_grid_eq_sq] at hs
  have hc := (siteAt k).col.isLt
  change (siteAt k).col.val < 1 + 2 * (siteAt k).row at hc
  constructor <;> nlinarith

/-- Token position determines row, column and signed tape coordinate explicitly. -/
theorem slot_position_sqrt (k : ℕ) :
    (atSlot (w := 1) (by decide) k).row = k.sqrt ∧
    (atSlot (w := 1) (by decide) k).col.val = k - k.sqrt ^ 2 ∧
    (atSlot (w := 1) (by decide) k).point.2 = ((k - k.sqrt ^ 2 : ℕ) : ℤ) - k.sqrt := by
  have ht := Nat.eq_sqrt'.mpr (slot_bounds k)
  have hs := slot_atSlot (w := 1) (by decide) k
  change start 1 (siteAt k).row + (siteAt k).col.val = k at hs
  rw [start_grid_eq_sq] at hs
  have ht2 := congrArg (· ^ 2) ht
  change (siteAt k).row ^ 2 = k.sqrt ^ 2 at ht2
  have hc : (siteAt k).col.val = k - k.sqrt ^ 2 := by omega
  exact ⟨ht, hc, congrArg₂ (fun (a b : ℕ) => (a : ℤ) - b) hc ht⟩

/-- Integer coordinates at an ordinary historical token (the blank uses a separate zero key). -/
def gridHistoryPoint {k : ℕ} (j : Fin k) : ℤ × ℤ :=
  (atSlot (w := 1) (by decide) j.val).point

/-- The three predecessor queries have offsets -1, 0 and 1. Natural predecessor
sets the row component to zero at the initial slot. -/
def gridQueryPoint (k : ℕ) (offset : ℤ) : ℤ × ℤ :=
  let s := atSlot (w := 1) (by decide) k
  (((s.row - 1 : ℕ) : ℤ), s.point.2 + offset)

/-- Integer coordinates whose casts give the fixed-gain positional query. -/
def gridQueryInt (k : ℕ) (offset : ℤ) : Fin 4 → ℤ :=
  let p := gridQueryPoint k offset
  ![36 * (1 - 2 * (p.1 ^ 2 + p.2 ^ 2)), 144 * p.1, 144 * p.2, -72]

/-- Integer coordinates for a past key, including its squared norm and the sentinel. -/
def gridKeyInt {k : ℕ} (j : Fin (k + 1)) : Fin 4 → ℤ :=
  Fin.cases 0 (fun i =>
    let p := gridHistoryPoint i
    ![1, p.1, p.2, p.1 ^ 2 + p.2 ^ 2]) j

/-- The integer logit at one candidate including the gain 36. -/
def gridLogit (k : ℕ) (offset : ℤ) (j : Fin (k + 1)) : ℤ :=
  36 * rawScore (gridQueryPoint k offset) gridHistoryPoint j

/-- All three real dot-product heads use exactly these integer features and logits. -/
theorem grid_integer_features (k : ℕ) (o : ℤ) (j : Fin (k + 1)) :
    (∀ d, fixedQuery (gridQueryPoint k o) d = (gridQueryInt k o d : ℝ)) ∧
    (∀ d, key gridHistoryPoint j d = (gridKeyInt j d : ℝ)) ∧
    (∑ d, fixedQuery (gridQueryPoint k o) d * key gridHistoryPoint j d) =
      (gridLogit k o j : ℝ) := by
  refine ⟨fun d => ?_, fun d => ?_, ?_⟩
  · fin_cases d <;> simp [fixedQuery, gridQueryInt]
  · refine Fin.cases ?_ (fun i => ?_) j
    · simp [key, gridKeyInt]
    · fin_cases d <;> simp [key, gridKeyInt]
  · rw [fixed_dot_score]
    simp [gridLogit]

/-- Substituting the integer scores into any of the decoder's three reads preserves
the actual real-valued readout. -/
theorem readBits_eq_integer_logits {A : Type*} [DecidableEq A] (k : ℕ) (o : ℤ)
    (letters : Fin k → A) (blank a : A) :
    readBits (w := 1) (by decide) letters blank ((atSlot (w := 1) (by decide) k).row - 1)
      ((atSlot (w := 1) (by decide) k).point.2 + o) a =
    bitRamp (softmaxAverage (fun j => (gridLogit k o j : ℝ))
      (fun j => if Fin.cases blank letters j = a then 1 else 0)) := by
  unfold readBits fixedSymbolBit
  congr 2
  exact funext (fun j => (grid_integer_features k o j).2.2)

private theorem square_le {z r : ℤ} (lo : -r ≤ z) (hi : z ≤ r) : z ^ 2 ≤ r ^ 2 := by
  nlinarith [mul_nonneg (sub_nonneg.mpr hi) (show 0 ≤ r + z by omega)]

private theorem point_bounds (k : ℕ) :
    let r : ℤ := (siteAt k).row
    (-r ≤ (siteAt k).point.2 ∧ (siteAt k).point.2 ≤ r ∧ r ^ 2 ≤ (k : ℤ) ∧ r ≤ (k : ℤ)) := by
  have hp := point_in_range (siteAt k)
  have ht := slot_bounds k
  have hsq : ((siteAt k).row : ℤ) ^ 2 ≤ (k : ℤ) := by exact_mod_cast ht.1
  have hr : (siteAt k).row ≤ k := (slot_position_sqrt k).1 ▸ Nat.sqrt_le_self k
  exact ⟨hp.1, by omega, hsq, by exact_mod_cast hr⟩

private theorem query_bounds (k : ℕ) {o : ℤ} (ho : |o| ≤ 1) :
    let p := gridQueryPoint k o
    0 ≤ p.1 ∧ p.1 ≤ ((siteAt k).row : ℤ) ∧
      -((siteAt k).row : ℤ) - 1 ≤ p.2 ∧ p.2 ≤ ((siteAt k).row : ℤ) + 1 ∧
      p.1 ^ 2 + p.2 ^ 2 ≤ 2 * ((k : ℤ) + 1) := by
  obtain ⟨hl, hu, hsq, _⟩ := point_bounds k
  obtain ⟨hol, hou⟩ := abs_le.mp ho
  set r := (siteAt k).row
  set x := (siteAt k).point.2
  change 0 ≤ ((r - 1 : ℕ) : ℤ) ∧ ((r - 1 : ℕ) : ℤ) ≤ (r : ℤ) ∧
    -(r : ℤ) - 1 ≤ x + o ∧ x + o ≤ (r : ℤ) + 1 ∧
    ((r - 1 : ℕ) : ℤ) ^ 2 + (x + o) ^ 2 ≤ 2 * ((k : ℤ) + 1)
  have hlow : -((r : ℤ) + 1) ≤ x + o := by omega
  have hup : x + o ≤ (r : ℤ) + 1 := by omega
  have hz := square_le hlow hup
  refine ⟨by positivity, by omega, by omega, hup, ?_⟩
  by_cases hr : r = 0
  · rw [hr] at hz ⊢
    push_cast at hz ⊢
    nlinarith
  · have he : ((r - 1 : ℕ) : ℤ) = (r : ℤ) - 1 := by omega
    rw [he]
    nlinarith

private theorem past_bounds {k : ℕ} (j : Fin k) :
    let q := gridHistoryPoint j
    let r := ((siteAt k).row : ℤ)
    0 ≤ q.1 ∧ q.1 ≤ r ∧ -r ≤ q.2 ∧ q.2 ≤ r := by
  have hrow : (siteAt j.val).row ≤ (siteAt k).row := by
    rw [(slot_position_sqrt j.val).1, (slot_position_sqrt k).1]
    exact Nat.sqrt_le_sqrt j.isLt.le
  obtain ⟨hl, hu, _, _⟩ := point_bounds j.val
  change 0 ≤ ((siteAt j.val).row : ℤ) ∧ ((siteAt j.val).row : ℤ) ≤ (siteAt k).row ∧
    -((siteAt k).row : ℤ) ≤ (siteAt j.val).point.2 ∧ (siteAt j.val).point.2 ≤ ((siteAt k).row : ℤ)
  omega

/-- A key, including the zero key, needs magnitude at most `2(k+1)` at slot `k`. -/
theorem gridKey_abs_le {k : ℕ} (j : Fin (k + 1)) (d : Fin 4) :
    |gridKeyInt j d| ≤ 2 * ((k : ℤ) + 1) := by
  refine Fin.cases ?_ (fun i => ?_) j
  · simp [gridKeyInt]
    omega
  · obtain ⟨h0, ht, hl, hu⟩ := past_bounds i
    obtain ⟨_, _, hs, hr⟩ := point_bounds k
    have ht2 := square_le (show -((siteAt k).row : ℤ) ≤ (gridHistoryPoint i).1 by omega) ht
    have hx2 := square_le hl hu
    fin_cases d <;>
      simp only [gridKeyInt, Fin.cases_succ, Matrix.cons_val_zero', Matrix.cons_val_succ'] <;>
      apply abs_le.mpr <;> constructor <;>
      nlinarith [sq_nonneg (gridHistoryPoint i).1, sq_nonneg (gridHistoryPoint i).2]

/-- Every integer query coordinate has magnitude at most `144(k+1)`. -/
theorem gridQuery_abs_le (k : ℕ) {o : ℤ} (ho : |o| ≤ 1) (d : Fin 4) :
    |gridQueryInt k o d| ≤ 144 * ((k : ℤ) + 1) := by
  obtain ⟨h0, ht, hl, hu, hsq⟩ := query_bounds k ho
  obtain ⟨_, _, _, hr⟩ := point_bounds k
  fin_cases d <;> simp only [gridQueryInt, Matrix.cons_val_zero', Matrix.cons_val_succ'] <;>
    apply abs_le.mpr <;> constructor <;>
    nlinarith [sq_nonneg (gridQueryPoint k o).1, sq_nonneg (gridQueryPoint k o).2]

private theorem gridLogit_range (k : ℕ) {o : ℤ} (ho : |o| ≤ 1) (j : Fin (k + 1)) :
    36 - 504 * ((k : ℤ) + 1) ≤ gridLogit k o j ∧ gridLogit k o j ≤ 36 := by
  refine Fin.cases ?_ (fun i => ?_) j
  · simp [gridLogit, rawScore]
    omega
  · obtain ⟨h0, ht, hl, hu, _⟩ := query_bounds k ho
    obtain ⟨h0', ht', hl', hu'⟩ := past_bounds i
    obtain ⟨_, _, hs, _⟩ := point_bounds k
    set r : ℤ := ((siteAt k).row : ℤ)
    set t := (gridQueryPoint k o).1
    set x := (gridQueryPoint k o).2
    set u := (gridHistoryPoint i).1
    set y := (gridHistoryPoint i).2
    have htime := square_le (show -r ≤ t - u by omega) (show t - u ≤ r by omega)
    have hspace := square_le (show -(2 * r + 1) ≤ x - y by omega) (show x - y ≤ 2 * r + 1 by omega)
    change 36 - 504 * ((k : ℤ) + 1) ≤ 36 * (1 - 2 * ((t - u) ^ 2 + (x - y) ^ 2)) ∧
      36 * (1 - 2 * ((t - u) ^ 2 + (x - y) ^ 2)) ≤ 36
    constructor <;> nlinarith [sq_nonneg (r - 1), sq_nonneg (t - u), sq_nonneg (x - y)]

theorem gridLogit_abs_le (k : ℕ) {o : ℤ} (ho : |o| ≤ 1) (j : Fin (k + 1)) :
    |gridLogit k o j| ≤ 504 * ((k : ℤ) + 1) := by
  have h := gridLogit_range k ho j
  exact abs_le.mpr (by omega)

/-- Pairwise bounds also cover subtracting the largest logit before evaluation. -/
theorem gridLogit_diff_abs_le (k : ℕ) {o : ℤ} (ho : |o| ≤ 1) (i j : Fin (k + 1)) :
    |gridLogit k o i - gridLogit k o j| ≤ 504 * ((k : ℤ) + 1) := by
  have hi := gridLogit_range k ho i
  have hj := gridLogit_range k ho j
  exact abs_le.mpr (by omega)

/-- If `k+1 ≤ 2^b`, queries, keys, logits and max-shifted logits have magnitude
strictly below `2^(b+9)`. One additional bit suffices for a sign. -/
theorem grid_integer_magnitude_bits {k b : ℕ} (hk : k + 1 ≤ 2 ^ b) {o : ℤ} (ho : |o| ≤ 1)
    (i j : Fin (k + 1)) (d : Fin 4) :
    |gridQueryInt k o d| < (2 : ℤ) ^ (b + 9) ∧ |gridKeyInt j d| < (2 : ℤ) ^ (b + 9) ∧
    |gridLogit k o j| < (2 : ℤ) ^ (b + 9) ∧
    |gridLogit k o i - gridLogit k o j| < (2 : ℤ) ^ (b + 9) := by
  have h : (k : ℤ) + 1 ≤ 2 ^ b := by exact_mod_cast hk
  have hp : (0 : ℤ) < 2 ^ b := by positivity
  rw [pow_add]
  norm_num
  have hq := gridQuery_abs_le k ho d
  have hkey := gridKey_abs_le j d
  have hscore := gridLogit_abs_le k ho j
  have hdiff := gridLogit_diff_abs_le k ho i j
  omega

/-- At the right edge of every positive row, the center query scores its
leftmost earlier cell at exactly `−36−288r²`. Thus the linear growth with
the slot index in the score bound occurs on actual causal inputs. -/
theorem grid_row_end_logit (r : ℕ) (hr : 0 < r) :
    ∃ j : Fin (r ^ 2 + 2 * r + 1),
      gridLogit (r ^ 2 + 2 * r) 0 j = -36 - 288 * (r : ℤ) ^ 2 := by
  let l : Site 1 := ⟨r, ⟨0, by unfold width; omega⟩⟩
  let u : Site 1 := ⟨r, ⟨2 * r, by unfold width; omega⟩⟩
  have hls : l.slot = r ^ 2 := by simp [l, Site.slot, start_grid_eq_sq]
  have hus : u.slot = r ^ 2 + 2 * r := by simp [u, Site.slot, start_grid_eq_sq]
  let i : Fin (r ^ 2 + 2 * r) := ⟨r ^ 2, by omega⟩
  have hl : siteAt i.val = l := (congrArg siteAt hls.symm).trans (atSlot_slot _ _)
  have hu : siteAt (r ^ 2 + 2 * r) = u := (congrArg siteAt hus.symm).trans (atSlot_slot _ _)
  have hp : gridHistoryPoint i = ((r : ℤ), -(r : ℤ)) := by
    change (siteAt i.val).point = _
    rw [hl]
    simp [l, Site.point]
  have hq : gridQueryPoint (r ^ 2 + 2 * r) 0 = ((r : ℤ) - 1, (r : ℤ)) := by
    change (((((siteAt _).row - 1 : ℕ)) : ℤ), (siteAt _).point.2 + 0) = _
    rw [hu]
    simp [u, Site.point, Nat.cast_sub (Nat.one_le_iff_ne_zero.mpr hr.ne')]
    ring
  refine ⟨i.succ, ?_⟩
  simp [gridLogit, rawScore, hp, hq]
  ring

private theorem twice_abs_mul_le (a b : ℤ) : 2 * |a * b| ≤ a ^ 2 + b ^ 2 := by
  rw [abs_mul]
  nlinarith [sq_abs a, sq_abs b, sq_nonneg (|a| - |b|)]

private theorem total_product_abs_le (k : ℕ) {o : ℤ} (ho : |o| ≤ 1) (j : Fin (k + 1)) :
    (∑ d, |gridQueryInt k o d * gridKeyInt j d|) ≤ 576 * ((k : ℤ) + 1) := by
  refine Fin.cases ?_ (fun i => ?_) j
  · simp [gridKeyInt]
    omega
  · obtain ⟨_, _, _, _, hq⟩ := query_bounds k ho
    obtain ⟨h0, ht, hl, hu⟩ := past_bounds i
    obtain ⟨_, _, hs, _⟩ := point_bounds k
    have ht2 := square_le (show -((siteAt k).row : ℤ) ≤ (gridHistoryPoint i).1 by omega) ht
    have hx2 := square_le hl hu
    let t := (gridQueryPoint k o).1
    let x := (gridQueryPoint k o).2
    let u := (gridHistoryPoint i).1
    let y := (gridHistoryPoint i).2
    have h1 : |36 * (1 - 2 * (t ^ 2 + x ^ 2))| ≤ 144 * ((k : ℤ) + 1) := by
      change t ^ 2 + x ^ 2 ≤ _ at hq
      apply abs_le.mpr
      constructor <;> nlinarith [sq_nonneg t, sq_nonneg x]
    have h2 : |144 * t * u| + |144 * x * y| ≤ 288 * ((k : ℤ) + 1) := by
      rw [mul_assoc, mul_assoc, abs_mul (144 : ℤ), abs_mul (144 : ℤ)]
      change t ^ 2 + x ^ 2 ≤ _ at hq
      change u ^ 2 ≤ _ at ht2
      change y ^ 2 ≤ _ at hx2
      norm_num
      have htu := twice_abs_mul_le t u
      have hxy := twice_abs_mul_le x y
      rw [abs_mul] at htu hxy
      linarith
    have h4 : |(-72) * (u ^ 2 + y ^ 2)| ≤ 144 * ((k : ℤ) + 1) := by
      change u ^ 2 ≤ _ at ht2
      change y ^ 2 ≤ _ at hx2
      apply abs_le.mpr
      constructor <;> nlinarith [sq_nonneg u, sq_nonneg y]
    have hsum : |36 * (1 - 2 * (t ^ 2 + x ^ 2))| + |144 * t * u| +
        |144 * x * y| + |(-72) * (u ^ 2 + y ^ 2)| ≤ 576 * ((k : ℤ) + 1) := by linarith
    simpa [Fin.sum_univ_four, gridKeyInt, gridQueryInt, t, x, u, y, add_assoc] using hsum

/-- Every intermediate dot-product sum in any coordinate order is bounded.
A singleton gives the bound for an individual multiplication. -/
theorem grid_partial_dot_abs_le (k : ℕ) {o : ℤ} (ho : |o| ≤ 1) (j : Fin (k + 1))
    (s : Finset (Fin 4)) :
    |∑ d ∈ s, gridQueryInt k o d * gridKeyInt j d| ≤ 576 * ((k : ℤ) + 1) := by
  refine (Finset.abs_sum_le_sum_abs _ _).trans (le_trans ?_ (total_product_abs_le k ho j))
  exact Finset.sum_le_sum_of_subset_of_nonneg (Finset.subset_univ _) (fun _ _ _ => abs_nonneg _)

/-- All intermediate multiply-accumulate magnitudes at a prefix of length at most
`2^b` are representable using `b+10` magnitude bits. -/
theorem grid_partial_dot_bits {k b : ℕ} (hk : k + 1 ≤ 2 ^ b) {o : ℤ} (ho : |o| ≤ 1)
    (j : Fin (k + 1)) (s : Finset (Fin 4)) :
    |∑ d ∈ s, gridQueryInt k o d * gridKeyInt j d| < (2 : ℤ) ^ (b + 10) := by
  have h : (k : ℤ) + 1 ≤ 2 ^ b := by exact_mod_cast hk
  have hp : (0 : ℤ) < 2 ^ b := by positivity
  rw [pow_add]
  norm_num
  linarith [grid_partial_dot_abs_le k ho j s]

end RigorousNN.Autoregressive.GridTransformer
