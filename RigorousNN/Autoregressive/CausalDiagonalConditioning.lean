/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
module

public import Mathlib.Data.Fin.Basic
public import Mathlib.Basic.Real.Basic
public import Mathlib.Tactic.FieldSimp
public import Mathlib.Tactic.Linarith
public import Mathlib.Tactic.Positivity
public import Mathlib.Tactic.Ring

/-!
# Sharp magnitude cost of a scalar causal diagonal fit

The reference key is subtracted before imposing the key bound. There are
`n + 1` additional positions, including both ends of the diagonal. Only
scores on and below the diagonal are prescribed.
-/

@[expose] public section

namespace RigorousNN.Autoregressive.CausalDiagonal

/-- A uniform rank-one score fit on the observed causal triangle. -/
def Fits (n : ℕ) (A δ : ℝ) (q k : Fin (n + 1) → ℝ) : Prop :=
  ∀ i j, j ≤ i → |q i * k j - (if i = j then A else 0)| ≤ δ

/-- Magnitudes are bounded after subtracting the reference key. -/
def Feasible (n : ℕ) (A δ Q R : ℝ) : Prop :=
  ∃ q k : Fin (n + 1) → ℝ, Fits n A δ q k ∧ (∀ i, |q i| ≤ Q) ∧ (∀ j, |k j| ≤ R)

/-- Every consecutive pair of keys costs a factor of at least `(A-δ)/δ`.
A unit query bound fixes the initial scale. -/
theorem key_growth {n : ℕ} {A δ : ℝ} (hδ : 0 < δ) (hhalf : δ ≤ A / 2)
    {q k : Fin (n + 1) → ℝ} (hfit : Fits n A δ q k) (hq : ∀ i, |q i| ≤ 1)
    (i : Fin (n + 1)) : (A - δ) * ((A - δ) / δ) ^ i.val ≤ |k i| := by
  have ha : 0 < A - δ := by linarith
  have hd (j : Fin (n + 1)) : A - δ ≤ |q j| * |k j| := by
    have hh := hfit j j le_rfl
    simp only [ite_true] at hh
    have hlo := (abs_le.mp hh).1
    rw [← abs_mul]
    exact (show A - δ ≤ q j * k j by linarith).trans (le_abs_self _)
  have grow (t : ℕ) (ht : t < n + 1) :
      (A - δ) * ((A - δ) / δ) ^ t ≤ |k ⟨t, ht⟩| := by
    induction t with
    | zero =>
      simp only [pow_zero, mul_one]
      exact (hd 0).trans ((mul_le_mul_of_nonneg_right (hq 0) (abs_nonneg _)).trans_eq (one_mul _))
    | succ t ih =>
      let u : Fin (n + 1) := ⟨t, by omega⟩
      let v : Fin (n + 1) := ⟨t + 1, ht⟩
      have huv : u < v := by change t < t + 1; omega
      have hs := hfit v u huv.le
      rw [ite_eq_right huv.ne', sub_zero, abs_mul] at hs
      have hstep : |k u| * ((A - δ) / δ) ≤ |k v| := by
        rw [← mul_div_assoc, div_le_iff₀ hδ]
        calc
          |k u| * (A - δ) ≤ |k u| * (|q v| * |k v|) :=
            mul_le_mul_of_nonneg_left (hd v) (abs_nonneg _)
          _ = (|q v| * |k u|) * |k v| := by ring
          _ ≤ |k v| * δ := by
            simpa [mul_comm] using mul_le_mul_of_nonneg_right hs (abs_nonneg (k v))
      rw [pow_succ, ← mul_assoc]
      exact (mul_le_mul_of_nonneg_right (ih u.isLt) (div_nonneg ha.le hδ.le)).trans hstep
  exact grow i.val i.isLt

/-- A geometric score factorization realizes the limiting diagonal and the
allowed error on its first subdiagonal. -/
theorem geometric_fit {n : ℕ} {A δ : ℝ} (hδ : 0 < δ) (hhalf : δ ≤ A / 2) :
    let t := (A - δ) / δ
    let q (i : Fin (n + 1)) := (t ^ i.val)⁻¹
    let k (i : Fin (n + 1)) := (A - δ) * t ^ i.val
    Fits n A δ q k ∧ (∀ i, |q i| ≤ 1) ∧ (∀ i, |k i| ≤ (A - δ) * t ^ n) := by
  let t := (A - δ) / δ
  have ha : 0 < A - δ := by linarith
  have ht : 1 ≤ t := (le_div_iff₀ hδ).mpr (by linarith)
  have ht0 : 0 < t := lt_of_lt_of_le zero_lt_one ht
  have htk : (A - δ) / t = δ := by dsimp [t]; field_simp
  refine ⟨?_, ?_, ?_⟩
  · intro i j hji
    have he : t ^ i.val = t ^ j.val * t ^ (i.val - j.val) := by
      rw [← pow_add, Nat.add_sub_of_le hji]
    have hp : (t ^ i.val)⁻¹ * ((A - δ) * t ^ j.val) = (A - δ) / t ^ (i.val - j.val) := by
      rw [he]
      field_simp
    change |(t ^ i.val)⁻¹ * ((A - δ) * t ^ j.val) - (if i = j then A else 0)| ≤ δ
    rw [hp]
    by_cases hij : i = j
    · subst j
      simp [abs_of_pos hδ]
    · rw [ite_eq_right hij, sub_zero, abs_of_nonneg (by positivity)]
      have hlt : j < i := lt_of_le_of_ne hji (Ne.symm hij)
      have hlt' : j.val < i.val := hlt
      have hpow : t ≤ t ^ (i.val - j.val) := by
        simpa only [pow_one] using (pow_le_pow_right₀ ht (show 1 ≤ i.val - j.val by omega))
      exact (div_le_div_of_nonneg_left ha.le ht0 hpow).trans_eq htk
  · intro i
    change |(t ^ i.val)⁻¹| ≤ 1
    rw [abs_of_nonneg (by positivity)]
    exact inv_le_one_of_one_le₀ (one_le_pow₀ ht)
  · intro i
    change |(A - δ) * t ^ i.val| ≤ (A - δ) * t ^ n
    rw [abs_of_nonneg (by positivity)]
    exact mul_le_mul_of_nonneg_left (pow_le_pow_right₀ ht (by have := i.isLt; omega)) ha.le

/-- Exact scalar key budget under normalized queries. -/
theorem unit_feasible_iff {n : ℕ} {A δ R : ℝ} (hδ : 0 < δ) (hhalf : δ ≤ A / 2) :
    Feasible n A δ 1 R ↔ (A - δ) * ((A - δ) / δ) ^ n ≤ R := by
  constructor
  · rintro ⟨q, k, hfit, hq, hk⟩
    exact (key_growth hδ hhalf hfit hq (Fin.last n)).trans (hk (Fin.last n))
  · intro hR
    obtain ⟨hf, hq, hk⟩ := geometric_fit (n := n) hδ hhalf
    exact ⟨_, _, hf, hq, fun i => (hk i).trans hR⟩

/-- With arbitrary positive query budget the controlling quantity is the
product of query magnitude and reference-centered key magnitude. -/
theorem feasible_iff {n : ℕ} {A δ Q R : ℝ} (hδ : 0 < δ) (hhalf : δ ≤ A / 2)
    (hQ : 0 < Q) :
    Feasible n A δ Q R ↔ (A - δ) * ((A - δ) / δ) ^ n ≤ Q * R := by
  rw [← unit_feasible_iff hδ hhalf]
  constructor
  · rintro ⟨q, k, hf, hq, hk⟩
    refine ⟨fun i => q i / Q, fun j => Q * k j, ?_, ?_, ?_⟩
    · intro i j hji
      simpa only [div_mul_eq_mul_div, div_eq_mul_inv, mul_assoc, inv_mul_cancel_left₀ hQ.ne']
        using hf i j hji
    · intro i
      rw [abs_div, abs_of_pos hQ]
      exact (div_le_one hQ).mpr (hq i)
    · intro j
      rw [abs_mul, abs_of_pos hQ]
      exact mul_le_mul_of_nonneg_left (hk j) hQ.le
  · rintro ⟨q, k, hf, hq, hk⟩
    refine ⟨fun i => Q * q i, fun j => k j / Q, ?_, ?_, ?_⟩
    · intro i j hji
      have he : Q * q i * (k j / Q) = q i * k j := by field_simp
      simpa only [he] using hf i j hji
    · intro i
      rw [abs_mul, abs_of_pos hQ]
      simpa only [mul_one] using mul_le_mul_of_nonneg_left (hq i) hQ.le
    · intro j
      rw [abs_div, abs_of_pos hQ, div_le_iff₀ hQ]
      simpa [mul_comm] using hk j

end RigorousNN.Autoregressive.CausalDiagonal
