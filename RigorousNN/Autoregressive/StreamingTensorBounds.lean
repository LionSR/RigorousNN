/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
module

public import RigorousNN.Autoregressive.PositiveTaylorCache
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-!
# Explicit integer budgets for a positive streaming Taylor cache

The degree bound becomes exponential accuracy after a fixed radius-dependent
threshold. Feature count and counter cardinalities then give explicit
quasi-polynomial bond bounds for fixed key dimension.
-/

@[expose] public section

namespace RigorousNN.Autoregressive.Streaming

private def exponentVector {d r : ℕ} (u : PositiveFeature d r) : Fin (d + d) → Fin r :=
  fun i => ⟨u.2.val.count i, lt_of_le_of_lt (Multiset.count_le_card ..)
    (by rw [u.2.2]; exact u.1.isLt)⟩

theorem positiveFeature_card_le (d r : ℕ) :
    Fintype.card (PositiveFeature d r) ≤ r ^ (d + d) := by
  have hi : Function.Injective (exponentVector (d := d) (r := r)) := by
    rintro ⟨⟨a, ha⟩, ⟨u, hu⟩⟩ ⟨⟨b, hb⟩, ⟨v, hv⟩⟩ h
    have hm : u = v := Multiset.ext.mpr (fun i => congrArg Fin.val (congrFun h i))
    have hab : a = b := by subst v; exact hu.symm.trans hv
    subst b
    subst v
    rfl
  simpa using Fintype.card_le_of_injective _ hi

theorem taylorLoss_dyadic (R : ℝ) (m : ℕ)
    (hscale : 8 * R ^ 2 ≤ m) : taylorLoss R (2 * m) ≤ 1 / (2 : ℝ) ^ m := by
  have hden : m ^ m ≤ (2 * m).factorial := by
    calc
      _ ≤ (m + 1) ^ m := Nat.pow_le_pow_left (Nat.le_succ _) _
      _ ≤ m.factorial * (m + 1) ^ m := Nat.le_mul_of_pos_left _ m.factorial_pos
      _ ≤ _ := by simpa only [two_mul] using (@Nat.factorial_mul_pow_le_factorial m m)
  have hd : (m : ℝ) ^ m ≤ ((2 * m).factorial : ℝ) := by exact_mod_cast hden
  have he : (2 * R) ^ (2 * m) * (2 : ℝ) ^ m ≤ (m : ℝ) ^ m := by
    rw [pow_mul, ← mul_pow]
    apply pow_le_pow_left₀ (by positivity) (by nlinarith) _
  unfold taylorLoss
  apply (div_le_div_iff₀ (by positivity) (by positivity)).2
  simpa only [one_mul] using he.trans hd

/-- At dyadic kernel precision θ≤1/2 the square-root relative interval bound
is at most 2θ. This also applies when the two one-sided perturbations differ. -/
theorem featureOutputError_dyadic (R : ℝ) (r F M : ℕ) (η : ℝ)
    (hη' : η < 1) (hl : 0 ≤ taylorLoss R r) (hl' : taylorLoss R r ≤ η)
    (hg : 0 ≤ taylorGain R F) (hg' : taylorGain R F ≤ η) :
    featureOutputError R r F M ≤ 1 / (2 * (M : ℝ)) + 2 * η := by
  have hη : 0 ≤ η := hl.trans hl'
  let L := Real.sqrt (1 - taylorLoss R r)
  let H := Real.sqrt (1 + taylorGain R F)
  have hL : 0 < L := Real.sqrt_pos.2 (by linarith)
  have hH : 1 ≤ H := by
    change 1 ≤ Real.sqrt _
    calc
      1 = Real.sqrt 1 := Real.sqrt_one.symm
      _ ≤ _ := Real.sqrt_le_sqrt (by linarith)
  have hl2 : L ^ 2 = 1 - taylorLoss R r := Real.sq_sqrt (by linarith)
  have hh2 : H ^ 2 = 1 + taylorGain R F := Real.sq_sqrt (by linarith)
  have hLle : 1 - η ≤ L := by
    have hLu : L ≤ 1 := by
      change Real.sqrt _ ≤ 1
      calc
        _ ≤ Real.sqrt 1 := Real.sqrt_le_sqrt (by linarith)
        _ = 1 := Real.sqrt_one
    nlinarith [mul_nonneg (sub_nonneg.mpr hLu) hL.le]
  have hHle : H ≤ 1 + η := by nlinarith [mul_nonneg (sub_nonneg.mpr hH) (by linarith : 0 ≤ H)]
  have hmain : (H - L) / (H + L) ≤ η := by
    apply (div_le_iff₀ (by linarith)).2
    have lelo := mul_le_mul_of_nonneg_left hLle (show 0 ≤ 1 + η by linarith)
    have lehi := mul_le_mul_of_nonneg_left hHle (show 0 ≤ 1 - η by linarith)
    nlinarith
  unfold featureOutputError
  exact add_le_add le_rfl (mul_le_mul_of_nonneg_left hmain (by norm_num : (0 : ℝ) ≤ 2))

/-- Rounding up an explicit precision for the feature units. -/
noncomputable def featureScale (R : ℝ) (m : ℕ) : ℕ := ⌈Real.exp (2 * R) * (2 : ℝ) ^ m⌉₊

theorem featureScale_pos (R : ℝ) (m : ℕ) : 0 < featureScale R m :=
  Nat.ceil_pos.mpr (by positivity)

theorem featureScale_gain (R : ℝ) (m : ℕ) :
    taylorGain R (featureScale R m) ≤ 1 / (2 : ℝ) ^ m := by
  have hp : (0 : ℝ) < featureScale R m := by exact_mod_cast featureScale_pos R m
  apply (div_le_div_iff₀ hp (by positivity)).2
  simpa only [one_mul, featureScale] using Nat.le_ceil (Real.exp (2 * R) * (2 : ℝ) ^ m)

theorem dyadic_feature_error (R : ℝ) (hR : 0 ≤ R) (m : ℕ) (hm : 0 < m)
    (hscale : 8 * R ^ 2 ≤ m) :
    featureOutputError R (2 * m) (featureScale R m) (2 ^ m) ≤ 5 / (2 * (2 : ℝ) ^ m) := by
  have hlt : 1 / (2 : ℝ) ^ m < 1 :=
    (div_lt_one (by positivity)).2 (one_lt_pow₀ (by norm_num) hm.ne')
  have he := featureOutputError_dyadic R (2 * m) (featureScale R m) (2 ^ m) (1 / (2 : ℝ) ^ m)
    hlt (by unfold taylorLoss; positivity) (taylorLoss_dyadic R m hscale)
    (by unfold taylorGain; positivity) (featureScale_gain R m)
  push_cast at he
  apply he.trans_eq
  ring

end RigorousNN.Autoregressive.Streaming
