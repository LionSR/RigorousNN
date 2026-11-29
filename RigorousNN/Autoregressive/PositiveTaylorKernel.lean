/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
module

public import RigorousNN.Autoregressive.AttentionApproximation
public import RigorousNN.Autoregressive.RationalStreamingAttention
import Mathlib.Analysis.SpecialFunctions.Exponential
import Mathlib.Data.Nat.Choose.Basic
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-!
# Positive Taylor features for signed dot-product softmax

A sign split represents the score plus a query-only shift as a dot product of
nonnegative vectors. All key features lie in the unit interval. Rounding them
up to an integer grid preserves nonnegativity and a constant denominator
feature. Truncation of the positive exponential series and upward rounding have
opposite signs. Each contributes its own one-sided relative error.
-/

@[expose] public section

namespace RigorousNN.Autoregressive.Streaming

open Attention (TaylorMonomial)

/-- Nonnegative, signed parts of a query. The factor of two compensates for
the rescaling that confines both halves of each key to [0,1]. -/
def splitQuery {d : ℕ} (q : Fin d → ℚ) : Fin (d + d) → ℚ :=
  Fin.addCases (fun i => 2 * max (q i) 0) (fun i => 2 * max (-q i) 0)

def splitKey {d : ℕ} (k : Fin d → ℚ) : Fin (d + d) → ℚ :=
  Fin.addCases (fun i => (1 + k i) / 2) (fun i => (1 - k i) / 2)

theorem splitQuery_nonneg {d : ℕ} (q : Fin d → ℚ) (i : Fin (d + d)) : 0 ≤ splitQuery q i := by
  refine Fin.addCases (fun a => ?_) (fun a => ?_) i
  · simpa only [splitQuery, Fin.addCases_left] using
      mul_nonneg (by decide : (0 : ℚ) ≤ 2) (le_max_right (q a) 0)
  · simpa only [splitQuery, Fin.addCases_right] using
      mul_nonneg (by decide : (0 : ℚ) ≤ 2) (le_max_right (-q a) 0)

theorem splitKey_range {d : ℕ} (k : Fin d → ℚ) (hk : ∀ i, |k i| ≤ 1) (i : Fin (d + d)) :
    0 ≤ splitKey k i ∧ splitKey k i ≤ 1 := by
  refine Fin.addCases (fun a => ?_) (fun a => ?_) i
  · simp only [splitKey, Fin.addCases_left]
    obtain ⟨hl, hh⟩ := abs_le.mp (hk a)
    constructor <;> linarith
  · simp only [splitKey, Fin.addCases_right]
    obtain ⟨hl, hh⟩ := abs_le.mp (hk a)
    constructor <;> linarith

theorem split_dot {d : ℕ} (q k : Fin d → ℚ) :
    (∑ i, splitQuery q i * splitKey k i) = (∑ i, q i * k i) + ∑ i, |q i| := by
  rw [Fin.sum_univ_add, ← Finset.sum_add_distrib, ← Finset.sum_add_distrib]
  refine Finset.sum_congr rfl fun i _ => ?_
  simp only [splitQuery, splitKey, Fin.addCases_left, Fin.addCases_right]
  by_cases h : 0 ≤ q i
  · simp [max_eq_left h, max_eq_right (neg_nonpos.mpr h), abs_of_nonneg h]
    ring
  · have h' := le_of_lt (lt_of_not_ge h)
    simp [max_eq_right h', max_eq_left (neg_nonneg.mpr h'), abs_of_nonpos h']
    ring

theorem sum_splitQuery {d : ℕ} (q : Fin d → ℚ) : ∑ i, splitQuery q i = 2 * ∑ i, |q i| := by
  rw [Fin.sum_univ_add, Finset.mul_sum, ← Finset.sum_add_distrib]
  refine Finset.sum_congr rfl fun i _ => ?_
  simp only [splitQuery, Fin.addCases_left, Fin.addCases_right]
  by_cases h : 0 ≤ q i
  · simp [max_eq_left h, max_eq_right (neg_nonpos.mpr h), abs_of_nonneg h]
  · have h' := le_of_lt (lt_of_not_ge h)
    simp [max_eq_right h', max_eq_left (neg_nonneg.mpr h'), abs_of_nonpos h']

/-- Positive exponential Taylor remainder, relative to exp(z), for any z≥0. -/
theorem positive_exp_tail (z : ℝ) (hz : 0 ≤ z) (r : ℕ) :
    0 ≤ Real.exp z - ∑ l ∈ Finset.range r, z ^ l / l.factorial ∧
    Real.exp z - ∑ l ∈ Finset.range r, z ^ l / l.factorial ≤
      (z ^ r / r.factorial) * Real.exp z := by
  refine ⟨sub_nonneg.mpr (Real.sum_le_exp_of_nonneg hz r), ?_⟩
  let f (n : ℕ) := z ^ n / (n.factorial : ℝ)
  have hf : HasSum f (Real.exp z) := by
    rw [Real.exp_eq_exp_ℝ]; exact NormedSpace.expSeries_div_hasSum_exp z
  have he := hf.summable.sum_add_tsum_nat_add r
  rw [hf.tsum_eq] at he
  change Real.exp z - ∑ l ∈ Finset.range r, f l ≤ f r * Real.exp z
  rw [← show (∑' l : ℕ, f (l + r)) = Real.exp z - ∑ l ∈ Finset.range r, f l by linarith,
    ← (hf.mul_left (f r)).tsum_eq]
  apply Summable.tsum_le_tsum _ ((summable_nat_add_iff r).2 hf.summable) (hf.mul_left _).summable
  intro l
  have hd : (r.factorial : ℝ) * l.factorial ≤ (l + r).factorial := by
    exact_mod_cast (show r.factorial * l.factorial ≤ (l + r).factorial from
      Nat.le_of_dvd (Nat.factorial_pos _) (by simpa [Nat.mul_comm] using
        Nat.factorial_mul_factorial_dvd_factorial_add l r))
  dsimp [f]
  rw [pow_add, div_mul_div_comm, mul_comm (z ^ r)]
  exact div_le_div_of_nonneg_left (by positivity) (by positivity) hd

/-- Rational symmetric key monomial. The index set is shared with the real
Taylor feature construction in AttentionApproximation. -/
def positiveKey {s r : ℕ} (x : Fin s → ℚ) (u : TaylorMonomial s r) : ℚ :=
  (u.2.val.map x).prod

/-- Executable multinomial coefficient for a finite coordinate set. -/
def multiplicityCount {s : ℕ} (m : Multiset (Fin s)) : ℕ :=
  Nat.multinomial Finset.univ (fun i => m.count i)

theorem multiplicityCount_eq {s : ℕ} (m : Multiset (Fin s)) :
    multiplicityCount m = m.countPerms := by
  rw [Multiset.countPerms, Finsupp.multinomial_eq_of_support_subset (Finset.subset_univ _)]
  rfl

/-- Rational query coefficient includes the multinomial multiplicity. -/
def positiveQuery {s r : ℕ} (x : Fin s → ℚ) (u : TaylorMonomial s r) : ℚ :=
  ((multiplicityCount u.2.val : ℚ) / u.1.val.factorial) * positiveKey x u

theorem positive_dot_kernel {s r : ℕ} (x y : Fin s → ℚ) :
    (∑ u : TaylorMonomial s r, positiveQuery x u * positiveKey y u) =
      ∑ l ∈ Finset.range r, (∑ i, x i * y i) ^ l / l.factorial := by
  rw [Fintype.sum_sigma, ← Fin.sum_univ_eq_sum_range]
  refine Finset.sum_congr rfl fun l _ => ?_
  rw [Finset.sum_pow, Finset.sym_univ]
  simp only [positiveQuery, multiplicityCount_eq, positiveKey, Multiset.prod_map_mul,
    div_eq_mul_inv, Finset.sum_mul]
  exact Finset.sum_congr rfl (fun _ _ => by ring)

private theorem bounded_product {s : ℕ} (x : Fin s → ℚ) (hx : ∀ i, 0 ≤ x i ∧ x i ≤ 1)
    (m : Multiset (Fin s)) : 0 ≤ (m.map x).prod ∧ (m.map x).prod ≤ 1 := by
  induction m using Multiset.induction_on with
  | empty => simp
  | cons a m ih =>
    simp only [Multiset.map_cons, Multiset.prod_cons]
    exact ⟨mul_nonneg (hx a).1 ih.1, (mul_le_mul_of_nonneg_right (hx a).2 ih.1).trans
      (by simpa using ih.2)⟩

theorem positiveKey_bounded {s r : ℕ} (x : Fin s → ℚ) (hx : ∀ i, 0 ≤ x i ∧ x i ≤ 1)
    (u : TaylorMonomial s r) : 0 ≤ positiveKey x u ∧ positiveKey x u ≤ 1 :=
  bounded_product x hx u.2.val

theorem positiveQuery_nonneg {s r : ℕ} (x : Fin s → ℚ) (hx : ∀ i, 0 ≤ x i)
    (u : TaylorMonomial s r) : 0 ≤ positiveQuery x u := by
  apply mul_nonneg (by positivity)
  apply Multiset.prod_nonneg
  intro a ha
  obtain ⟨i, _, rfl⟩ := Multiset.mem_map.mp ha
  exact hx i

theorem queryMass_le {d r : ℕ} (q : Fin d → ℚ) (R : ℝ) (hq : ∑ i, |(q i : ℝ)| ≤ R) :
    (∑ u : TaylorMonomial (d + d) r, (positiveQuery (splitQuery q) u : ℝ)) ≤ Real.exp (2 * R) := by
  have h := positive_dot_kernel (r := r) (splitQuery q) (fun _ => 1)
  simp only [positiveKey, Multiset.prod_map_one, mul_one, sum_splitQuery] at h
  have he := congrArg (fun z : ℚ => (z : ℝ)) h
  push_cast at he
  rw [he]
  have h₀ : 0 ≤ 2 * ∑ i, |(q i : ℝ)| := by positivity
  exact (Real.sum_le_exp_of_nonneg h₀ _).trans (Real.exp_le_exp.mpr (by linarith))

/-- Upward-rounded integer key monomial. -/
def keyUnits {d r : ℕ} (M : ℕ) (k : Fin d → ℚ) (u : TaylorMonomial (d + d) r) : ℕ :=
  ⌈(M : ℚ) * positiveKey (splitKey k) u⌉₊

theorem keyUnits_bounds {d r : ℕ} (M : ℕ) (k : Fin d → ℚ) (hk : ∀ i, |k i| ≤ 1)
    (u : TaylorMonomial (d + d) r) : keyUnits M k u ≤ M := by
  have hb := (positiveKey_bounded _ (splitKey_range k hk) u).2
  exact Nat.ceil_le.mpr (by
    simpa using mul_le_mul_of_nonneg_left hb (Nat.cast_nonneg M : (0 : ℚ) ≤ M))

theorem keyUnits_accuracy {d r : ℕ} (M : ℕ) (hM : 0 < M) (k : Fin d → ℚ)
    (hk : ∀ i, |k i| ≤ 1) (u : TaylorMonomial (d + d) r) :
    0 ≤ (keyUnits M k u : ℚ) / M - positiveKey (splitKey k) u ∧
      (keyUnits M k u : ℚ) / M - positiveKey (splitKey k) u ≤ 1 / (M : ℚ) := by
  have hm : (0 : ℚ) < M := by exact_mod_cast hM
  have hb := (positiveKey_bounded _ (splitKey_range k hk) u).1
  have hl := Nat.le_ceil ((M : ℚ) * positiveKey (splitKey k) u)
  have hh := (Nat.ceil_lt_add_one (mul_nonneg hm.le hb)).le
  change _ ≤ (keyUnits M k u : ℚ) at hl
  change (keyUnits M k u : ℚ) ≤ _ at hh
  constructor <;> field_simp [hm, hm.ne'] <;> linarith

/-- Normalized finite feature precision. -/
def integerKernel {d : ℕ} (r M : ℕ) (q k : Fin d → ℚ) : ℚ :=
  ∑ u : TaylorMonomial (d + d) r, positiveQuery (splitQuery q) u * ((keyUnits M k u : ℚ) / M)

/-- Absolute upward perturbation of the truncated positive polynomial due to
integer rounding, bounded by the query feature mass divided by M. -/
theorem rounded_kernel_gap {d : ℕ} (r M : ℕ) (hM : 0 < M) (q k : Fin d → ℚ)
    (hk : ∀ i, |k i| ≤ 1) (R : ℝ) (hq : ∑ i, |(q i : ℝ)| ≤ R) :
    let z := (∑ i, (q i : ℝ) * k i) + ∑ i, |(q i : ℝ)|
    let gap := (integerKernel r M q k : ℝ) - ∑ l ∈ Finset.range r, z ^ l / l.factorial
    0 ≤ gap ∧ gap ≤ Real.exp (2 * R) / M := by
  let Q := splitQuery q
  let K := splitKey k
  have hp := positive_dot_kernel (r := r) Q K
  change _ = ∑ l ∈ Finset.range r, (∑ i, splitQuery q i * splitKey k i) ^ l / l.factorial at hp
  rw [split_dot] at hp
  have pc := congrArg (fun x : ℚ => (x : ℝ)) hp
  push_cast at pc
  dsimp only
  rw [← pc]
  unfold integerKernel
  push_cast
  rw [← Finset.sum_sub_distrib]
  have per (u : TaylorMonomial (d + d) r) :
      0 ≤ ((keyUnits M k u : ℕ) : ℝ) / M - (positiveKey K u : ℝ) ∧
      ((keyUnits M k u : ℕ) : ℝ) / M - (positiveKey K u : ℝ) ≤ 1 / M := by
    dsimp only [K]
    constructor
    · simpa using (Rat.cast_le (K := ℝ)).2 (keyUnits_accuracy M hM k hk u).1
    · simpa using (Rat.cast_le (K := ℝ)).2 (keyUnits_accuracy M hM k hk u).2
  have hQ (u : TaylorMonomial (d + d) r) : (0 : ℝ) ≤ positiveQuery Q u := by
    exact_mod_cast positiveQuery_nonneg Q (splitQuery_nonneg q) u
  change (0 ≤ ∑ u, ((positiveQuery Q u : ℝ) * ((keyUnits M k u : ℝ) / M) -
    (positiveQuery Q u : ℝ) * (positiveKey K u : ℝ))) ∧
    (∑ u, ((positiveQuery Q u : ℝ) * ((keyUnits M k u : ℝ) / M) -
      (positiveQuery Q u : ℝ) * (positiveKey K u : ℝ))) ≤ _
  simp only [← mul_sub]
  constructor
  · exact Finset.sum_nonneg (fun u _ => mul_nonneg (hQ u) (per u).1)
  · calc
      _ ≤ ∑ u : TaylorMonomial (d + d) r, (positiveQuery Q u : ℝ) * (1 / (M : ℝ)) :=
        Finset.sum_le_sum (fun u _ => mul_le_mul_of_nonneg_left (per u).2 (hQ u))
      _ ≤ _ := by
        rw [← Finset.sum_mul, ← div_eq_mul_one_div]
        exact div_le_div_of_nonneg_right (queryMass_le q R hq) (Nat.cast_nonneg _)

/-- Worst possible loss of the positive Taylor truncation relative to exp(z). -/
noncomputable def taylorLoss (R : ℝ) (r : ℕ) : ℝ := (2 * R) ^ r / r.factorial

/-- Worst possible gain from rounding all key features up to units of 1/M. -/
noncomputable def taylorGain (R : ℝ) (M : ℕ) : ℝ := Real.exp (2 * R) / M

/-- One-sided multiplicative comparison with the ordinary exponential kernel
after the harmless row shift. The constant polynomial term also guarantees
that the integer kernel is at least one for every positive cutoff. -/
theorem positive_kernel_relative {d : ℕ} (r M : ℕ) (hr : 0 < r) (hM : 0 < M)
    (q k : Fin d → ℚ) (hk : ∀ i, |k i| ≤ 1) (R : ℝ) (hq : ∑ i, |(q i : ℝ)| ≤ R) :
    let z := (∑ i, (q i : ℝ) * k i) + ∑ i, |(q i : ℝ)|
    let w := (integerKernel r M q k : ℝ)
    1 ≤ w ∧ (1 - taylorLoss R r) * Real.exp z ≤ w ∧
      w ≤ (1 + taylorGain R M) * Real.exp z := by
  let z := (∑ i, (q i : ℝ) * k i) + ∑ i, |(q i : ℝ)|
  have hid := congrArg (fun a : ℚ => (a : ℝ)) (split_dot q k)
  push_cast at hid
  have hz : 0 ≤ z := by
    unfold z; rw [← hid]
    apply Finset.sum_nonneg
    intro i _
    exact_mod_cast mul_nonneg (splitQuery_nonneg q i) (splitKey_range k hk i).1
  have hsum := congrArg (fun a : ℚ => (a : ℝ)) (sum_splitQuery q)
  push_cast at hsum
  have hzR : z ≤ 2 * R := by
    unfold z; rw [← hid]
    calc
      _ ≤ ∑ i, (splitQuery q i : ℝ) := Finset.sum_le_sum (fun i _ => by
        exact_mod_cast mul_le_of_le_one_right (splitQuery_nonneg q i) (splitKey_range k hk i).2)
      _ ≤ _ := by rw [hsum]; linarith
  let T := ∑ l ∈ Finset.range r, z ^ l / l.factorial
  let w := (integerKernel r M q k : ℝ)
  have h₀ : 1 ≤ T := by
    have h := Finset.single_le_sum (s := Finset.range r) (f := fun l => z ^ l / (l.factorial : ℝ))
      (fun i _ => by positivity) (Finset.mem_range.mpr hr)
    simpa [T] using h
  have hgap := rounded_kernel_gap r M hM q k hk R hq
  change 0 ≤ w - T ∧ w - T ≤ taylorGain R M at hgap
  have ht := positive_exp_tail z hz r
  change 0 ≤ Real.exp z - T ∧ Real.exp z - T ≤ _ at ht
  have hloss : z ^ r / (r.factorial : ℝ) ≤ taylorLoss R r :=
    div_le_div_of_nonneg_right (pow_le_pow_left₀ hz hzR _) (by positivity)
  have he := mul_le_mul_of_nonneg_right hloss (Real.exp_pos z).le
  have hGain : 0 ≤ taylorGain R M := by unfold taylorGain; positivity
  have hsup := mul_le_mul_of_nonneg_left (Real.one_le_exp hz) hGain
  change 1 ≤ w ∧ (1 - taylorLoss R r) * Real.exp z ≤ w ∧ w ≤ (1 + taylorGain R M) * Real.exp z
  constructor
  · linarith [hgap.1]
  constructor <;> nlinarith [hgap.1, hgap.2, ht.1, ht.2]

end RigorousNN.Autoregressive.Streaming
