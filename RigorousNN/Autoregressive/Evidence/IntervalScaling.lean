/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
module

public import RigorousNN.Autoregressive.Evidence.IntervalSharp
public import Mathlib.Analysis.Real.Sqrt
public import Mathlib.Analysis.SpecificLimits.Basic

/-!
# Asymptotic cache separation for interval parity

The cache is chosen before the endpoints and the decoder may choose arbitrary
addresses adaptively. The minimum one-read cache occupies asymptotically the
whole input. Each fixed even read budget admits an exact smaller leading
coefficient; in particular the second read saves two thirds of the input
length in cache bits to leading order.
-/

@[expose] public section

namespace RigorousNN.Autoregressive.IntervalOneRead

open LocalReread LinearReread IntervalLayout Filter
open scoped Topology

/-- Exact interval parity after arbitrary preprocessing into `m` bits, with
query-dependent decision trees of depth at most `r`. -/
def ServesIntervals (n r m : ℕ) : Prop :=
  ∃ (encode : (Fin n → ZMod 2) → (Fin m → ZMod 2))
    (tree : (Fin m → ZMod 2) → Fin (n + 1) → Fin (n + 1) →
      Tree (Fin n) (ZMod 2) (ZMod 2) r),
    ∀ x a b, (tree (encode x) a b).eval x = intervalMask a.val b.val ⬝ᵥ x

/-- Storing the input supplies an exact protocol at every read budget. -/
theorem servesIntervals_full_cache (n r : ℕ) : ServesIntervals n r n :=
  ⟨id, fun x a b => .done (intervalMask a.val b.val ⬝ᵥ x), fun _ _ _ => rfl⟩

/-- Least cache length among all exact protocols of the given read budget. -/
noncomputable def minimumIntervalBits (n r : ℕ) : ℕ := by
  classical
  exact Nat.find (show ∃ m, ServesIntervals n r m from ⟨n, servesIntervals_full_cache n r⟩)

private theorem minimum_spec (n r : ℕ) : ServesIntervals n r (minimumIntervalBits n r) := by
  classical
  exact Nat.find_spec (show ∃ m, ServesIntervals n r m from ⟨n, servesIntervals_full_cache n r⟩)

private theorem minimum_le {n r m : ℕ} (h : ServesIntervals n r m) :
    minimumIntervalBits n r ≤ m := by
  classical
  exact Nat.find_min' (show ∃ m, ServesIntervals n r m from ⟨n, servesIntervals_full_cache n r⟩) h

private theorem even_minimum (n d : ℕ) : minimumIntervalBits n (2 * d) = n / (2 * d + 1) := by
  apply Nat.le_antisymm
  · obtain ⟨enc, tree, correct⟩ := exists_optimal_even_interval_protocol n d
    exact minimum_le ⟨enc, tree, correct⟩
  · obtain ⟨enc, tree, correct⟩ := minimum_spec n (2 * d)
    have lower := interval_state_lower_bound n (2 * d) enc tree correct
    simp only [Fintype.card_fun, Fintype.card_fin, ZMod.card] at lower
    exact (Nat.pow_le_pow_iff_right (by decide : 1 < 2)).mp lower

private theorem one_read_savings_sq_le (n : ℕ) : (n - minimumIntervalBits n 1) ^ 2 ≤ 2 * n := by
  obtain ⟨enc, tree, correct⟩ := minimum_spec n 1
  let s := n - minimumIntervalBits n 1
  have card : s + s.choose 2 ≤ n := interval_one_read_bits enc tree correct
  have tri : (s + 1) * s = (s + s.choose 2) * 2 := by
    simpa only [Nat.choose_succ_succ, Nat.choose_one_right] using Nat.add_one_mul_choose_eq s 1
  change s ^ 2 ≤ 2 * n
  nlinarith

private theorem savings_fraction_tendsto :
    Tendsto (fun n : ℕ => ((n - minimumIntervalBits n 1 : ℕ) : ℝ) / n) atTop (𝓝 0) := by
  have hlim : Tendsto (fun n : ℕ => Real.sqrt (2 / (n : ℝ))) atTop (𝓝 0) := by
    simpa using (tendsto_const_div_atTop_nhds_zero_nat (2 : ℝ)).sqrt
  refine squeeze_zero (fun n => div_nonneg (Nat.cast_nonneg _) (Nat.cast_nonneg _))
    (fun n => ?_) hlim
  apply Real.le_sqrt_of_sq_le
  rcases n.eq_zero_or_pos with rfl | hn
  · simp
  have hn' : (0 : ℝ) < n := by exact_mod_cast hn
  have bound : (((n - minimumIntervalBits n 1 : ℕ) : ℝ)) ^ 2 ≤ 2 * n := by
    exact_mod_cast one_read_savings_sq_le n
  rw [div_pow, div_le_div_iff₀ (sq_pos_of_pos hn') hn']
  nlinarith [mul_le_mul_of_nonneg_right bound hn'.le]

private theorem remainder_fraction_tendsto (k : ℕ) (hk : 0 < k) :
    Tendsto (fun n : ℕ => ((n % k : ℕ) : ℝ) / n) atTop (𝓝 0) := by
  refine squeeze_zero (fun _ => div_nonneg (Nat.cast_nonneg _) (Nat.cast_nonneg _)) (fun n => ?_)
    (tendsto_const_div_atTop_nhds_zero_nat (k : ℝ))
  exact div_le_div_of_nonneg_right (by exact_mod_cast (Nat.mod_lt n hk).le) (Nat.cast_nonneg _)

/-- Over all exact encoders and adaptive decoders, replacing one raw read by
`2*d` raw reads saves a fraction converging to `2*d/(2*d+1)` of the original
context length. In particular, the second read alone saves asymptotically
two cache bits per three input bits. -/
theorem extra_reads_cache_fraction (d : ℕ) :
    Tendsto (fun n : ℕ => ((minimumIntervalBits n 1 : ℝ) - minimumIntervalBits n (2 * d)) / n)
      atTop (𝓝 (((2 * d : ℕ) : ℝ) / (2 * d + 1 : ℕ))) := by
  let k := 2 * d + 1
  have hk : 0 < k := Nat.succ_pos _
  let gain : ℝ := ((2 * d : ℕ) : ℝ) / k
  have hlim := (tendsto_const_nhds (x := gain)).sub savings_fraction_tendsto
  have all := hlim.add ((remainder_fraction_tendsto k hk).div_const (k : ℝ))
  simp only [sub_zero, zero_div, add_zero] at all
  apply all.congr'
  filter_upwards [eventually_gt_atTop (0 : ℕ)] with n hn
  have hn' : (n : ℝ) ≠ 0 := by exact_mod_cast hn.ne'
  have hk' : (k : ℝ) ≠ 0 := by exact_mod_cast hk.ne'
  have saved : ((n - minimumIntervalBits n 1 : ℕ) : ℝ) = n - minimumIntervalBits n 1 :=
    Nat.cast_sub (minimum_le (servesIntervals_full_cache n 1))
  have parts : ((n % k : ℕ) : ℝ) + k * ((n / k : ℕ) : ℝ) = n := by
    exact_mod_cast Nat.mod_add_div n k
  change gain - ((n - minimumIntervalBits n 1 : ℕ) : ℝ) / n + ((n % k : ℕ) : ℝ) / n / k = _
  rw [saved, even_minimum]
  change ((2 * d : ℕ) : ℝ) / k - ((n : ℝ) - minimumIntervalBits n 1) / n +
    ((n % k : ℕ) : ℝ) / n / k = ((minimumIntervalBits n 1 : ℝ) - ((n / k : ℕ) : ℝ)) / n
  have next : ((2 * d : ℕ) : ℝ) + 1 = k := by simp [k]
  field_simp [hn', hk']
  nlinarith

end RigorousNN.Autoregressive.IntervalOneRead
