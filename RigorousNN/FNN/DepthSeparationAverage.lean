/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
import RigorousNN.FNN.DepthSeparation

/-!
# Depth Separation in Mean Absolute Error

The uniform-norm depth separation of `RigorousNN.FNN.DepthSeparation` is complemented by
an averaged (`ℓ¹`) statement on the dyadic sample points, in the spirit of the integral
bound of Telgarsky.

1. **Affine triples** (`affine_triple_error`): an affine function evaluated at three
   equally spaced points has weighted distance at least `1` from the pattern `0, 1, 0`.
2. **Oscillation in mean** (`IsCPWA.alternating_sum_ge`): a continuous piecewise-affine
   function with breakpoint set `S` has total absolute error at least `N - |S|` against
   the labels `0, 1, 0, 1, …, 0` on `2 N + 1` equally spaced points.
3. **Depth separation in mean** (`relu_depth_separation_average`): a ReLU network with
   `L` hidden layers of width at most `m` has total absolute error at least
   `2 ^ k + 1 - (m + 1) ^ L` against the sawtooth `tent^[k + 1]` on the `2 ^ (k + 1) + 1`
   dyadic points of `[0, 1]`; if `2 (m + 1) ^ L ≤ 2 ^ k` the total is at least
   `2 ^ k / 2 + 1`, more than a quarter of the number of points
   (`relu_depth_separation_mean`).
-/

open scoped BigOperators

namespace RigorousNN
namespace FNN

open RigorousNN.NN

/-- An affine function at three equally spaced points is far from the pattern `0, 1, 0`. -/
lemma affine_triple_error {c d p q r : ℝ} (hq : 2 * q = p + r) :
    1 ≤ |c * p + d| / 2 + |c * q + d - 1| + |c * r + d| / 2 := by
  have h1 := le_abs_self (-(c * q + d - 1))
  rw [abs_neg] at h1
  have h2 := le_abs_self (c * p + d)
  have h3 := le_abs_self (c * r + d)
  have hcq : 2 * (c * q) = c * p + c * r := by linear_combination c * hq
  linarith

/-- Each triple of consecutive terms is charged to the full sum at most once. -/
lemma sum_triples_le (F : ℕ → ℝ) (hF : ∀ j, 0 ≤ F j) (N : ℕ) :
    (∑ i ∈ Finset.range N, (F (2 * i) / 2 + F (2 * i + 1) + F (2 * i + 2) / 2)) +
      F (2 * N) / 2 ≤ ∑ j ∈ Finset.range (2 * N + 1), F j := by
  induction N with
  | zero =>
    simp only [Finset.sum_range_zero, Nat.mul_zero, zero_add, Finset.sum_range_one]
    linarith [hF 0]
  | succ N ih =>
    have e1 : 2 * (N + 1) + 1 = 2 * N + 1 + 1 + 1 := by ring
    have hL := Finset.sum_range_succ
      (fun i => F (2 * i) / 2 + F (2 * i + 1) + F (2 * i + 2) / 2) N
    have hR1 := Finset.sum_range_succ F (2 * N + 1 + 1)
    have hR2 := Finset.sum_range_succ F (2 * N + 1)
    have a1 : F (2 * (N + 1)) = F (2 * N + 1 + 1) := by
      rw [show 2 * (N + 1) = 2 * N + 1 + 1 by ring]
    have a2 : F (2 * N + 2) = F (2 * N + 1 + 1) := rfl
    rw [e1, hL, hR1, hR2]
    linarith [ih, hF (2 * N + 1 + 1), a1, a2]

/-- If each index of a finite set `H` labels a gap of a monotone sequence containing a
point of `S`, then `H` has at most `|S|` elements. -/
lemma card_le_of_gaps_hit_on (S : Finset ℝ) (y : ℕ → ℝ) (hy : Monotone y) (H : Finset ℕ)
    (hhit : ∀ i : ℕ, i ∈ H → ∃ s : ℝ, s ∈ S ∧ y i < s ∧ s < y (i + 1)) :
    H.card ≤ S.card := by
  choose! σ hσ using hhit
  have hmono : ∀ i j : ℕ, i ∈ H → j ∈ H → i < j → σ i < σ j := by
    intro i j hi hj hij
    have h1 := (hσ i hi).2.2
    have h2 := (hσ j hj).2.1
    have h3 : y (i + 1) ≤ y j := hy (by omega)
    linarith
  have hinj : Set.InjOn σ (H : Set ℕ) := by
    intro i hi j hj hij
    have hi' : i ∈ H := by simpa using hi
    have hj' : j ∈ H := by simpa using hj
    rcases lt_trichotomy i j with h | h | h
    · exact absurd hij (hmono i j hi' hj' h).ne
    · exact h
    · exact absurd hij (hmono j i hj' hi' h).ne'
  exact Finset.card_le_card_of_injOn σ
    (fun i hi => Finset.mem_coe.mpr (hσ i (by simpa using hi)).1) hinj

/-- **Oscillation in mean.** A continuous piecewise-affine function with breakpoint set
`S` has total absolute error at least `N - |S|` against the alternating labels
`0, 1, 0, …, 0` on `2 N + 1` equally spaced points. -/
theorem IsCPWA.alternating_sum_ge {g : ℝ → ℝ} {S : Finset ℝ} (hg : IsCPWA g S)
    (x : ℕ → ℝ) (hx : StrictMono x)
    (hmid : ∀ i : ℕ, 2 * x (2 * i + 1) = x (2 * i) + x (2 * i + 2)) (N : ℕ) :
    (N : ℝ) - S.card ≤
      ∑ j ∈ Finset.range (2 * N + 1), |g (x j) - ((j % 2 : ℕ) : ℝ)| := by
  classical
  have hF : ∀ j : ℕ, 0 ≤ |g (x j) - ((j % 2 : ℕ) : ℝ)| := fun j => abs_nonneg _
  have hA := sum_triples_le (fun j => |g (x j) - ((j % 2 : ℕ) : ℝ)|) hF N
  -- Gaps containing a breakpoint.
  have hHcard : ((Finset.range N).filter
      fun i => ∃ s : ℝ, s ∈ S ∧ x (2 * i) < s ∧ s < x (2 * (i + 1))).card ≤ S.card :=
    card_le_of_gaps_hit_on S (fun i => x (2 * i)) (fun i j hij => hx.monotone (by omega)) _
      (fun i hi => (Finset.mem_filter.mp hi).2)
  -- Each triple contributes at least `1` unless its gap contains a breakpoint.
  have hpt : ∀ i ∈ Finset.range N,
      (1 : ℝ) - (if ∃ s : ℝ, s ∈ S ∧ x (2 * i) < s ∧ s < x (2 * (i + 1)) then 1 else 0) ≤
        |g (x (2 * i)) - ((2 * i % 2 : ℕ) : ℝ)| / 2 +
          |g (x (2 * i + 1)) - (((2 * i + 1) % 2 : ℕ) : ℝ)| +
            |g (x (2 * i + 2)) - (((2 * i + 2) % 2 : ℕ) : ℝ)| / 2 := by
    intro i _
    have m0 : 2 * i % 2 = 0 := by omega
    have m1 : (2 * i + 1) % 2 = 1 := by omega
    have m2 : (2 * i + 2) % 2 = 0 := by omega
    rw [m0, m1, m2, Nat.cast_zero, Nat.cast_one, sub_zero, sub_zero]
    split_ifs with hhit
    · have t0 := abs_nonneg (g (x (2 * i)))
      have t1 := abs_nonneg (g (x (2 * i + 1)) - 1)
      have t2 := abs_nonneg (g (x (2 * i + 2)))
      linarith
    · have e2 : 2 * (i + 1) = 2 * i + 2 := by ring
      rw [e2] at hhit
      have hfree : ∀ s ∈ S, s ≤ x (2 * i) ∨ x (2 * i + 2) ≤ s := by
        intro s hs
        by_cases h : x (2 * i) < s
        · by_cases h' : s < x (2 * i + 2)
          · exact absurd ⟨s, hs, h, h'⟩ hhit
          · exact Or.inr (not_lt.mp h')
        · exact Or.inl (not_lt.mp h)
      have p01 : x (2 * i) < x (2 * i + 1) := hx (by omega)
      have p12 : x (2 * i + 1) < x (2 * i + 2) := hx (by omega)
      obtain ⟨c, d, hcd⟩ := hg _ _ (p01.trans p12) hfree
      rw [hcd (x (2 * i)) le_rfl (p01.trans p12).le, hcd (x (2 * i + 1)) p01.le p12.le,
        hcd (x (2 * i + 2)) (p01.trans p12).le le_rfl]
      have h := affine_triple_error (c := c) (d := d) (hmid i)
      linarith
  have hB := Finset.sum_le_sum hpt
  rw [Finset.sum_sub_distrib, Finset.sum_boole] at hB
  have hone : ∑ _i ∈ Finset.range N, (1 : ℝ) = N := by simp
  rw [hone] at hB
  have hcast : (((Finset.range N).filter
      fun i => ∃ s : ℝ, s ∈ S ∧ x (2 * i) < s ∧ s < x (2 * (i + 1))).card : ℝ) ≤ S.card := by
    exact_mod_cast hHcard
  have hlast := hF (2 * N)
  linarith

/-- **Depth separation in mean absolute error.** A ReLU network with `L` hidden layers of
width at most `m` has total absolute error at least `2 ^ k + 1 - (m + 1) ^ L` against the
`(k + 1)`-fold tent map on the `2 ^ (k + 1) + 1` dyadic points `j / 2 ^ (k + 1)` of
`[0, 1]`. -/
theorem relu_depth_separation_average (k : ℕ) {L m : ℕ} (net : Layer 1 1)
    (hrelu : net.IsReLU) (hd : net.depth ≤ L) (hw : net.width ≤ m) :
    (2 : ℝ) ^ k + 1 - ((m : ℝ) + 1) ^ L ≤
      ∑ j ∈ Finset.range (2 * 2 ^ k + 1),
        |net.eval (fun _ => (j : ℝ) * (1 / 2) ^ (k + 1)) 0 -
          tent^[k + 1] ((j : ℝ) * (1 / 2) ^ (k + 1))| := by
  obtain ⟨T, hTcard, hT⟩ := net.isCPWA_scalar hrelu hd hw
  have hmono : StrictMono fun j : ℕ => (j : ℝ) * (1 / 2) ^ (k + 1) := by
    intro a b hab
    have hpos : (0 : ℝ) < (1 / 2) ^ (k + 1) := by positivity
    exact mul_lt_mul_of_pos_right (Nat.cast_lt.mpr hab) hpos
  have hmid : ∀ i : ℕ, 2 * (((2 * i + 1 : ℕ) : ℝ) * (1 / 2) ^ (k + 1)) =
      ((2 * i : ℕ) : ℝ) * (1 / 2) ^ (k + 1) + ((2 * i + 2 : ℕ) : ℝ) * (1 / 2) ^ (k + 1) := by
    intro i
    push_cast
    ring
  have hsum : (((2 ^ k : ℕ) : ℝ)) - T.card ≤
      ∑ j ∈ Finset.range (2 * 2 ^ k + 1),
        |net.eval (fun _ => (j : ℝ) * (1 / 2) ^ (k + 1)) 0 - ((j % 2 : ℕ) : ℝ)| :=
    hT.alternating_sum_ge (fun j : ℕ => (j : ℝ) * (1 / 2) ^ (k + 1)) hmono hmid (2 ^ k)
  have hpow : (2 : ℕ) ^ (k + 1) = 2 * 2 ^ k := by ring
  have hcongr : ∑ j ∈ Finset.range (2 * 2 ^ k + 1),
      |net.eval (fun _ => (j : ℝ) * (1 / 2) ^ (k + 1)) 0 -
        tent^[k + 1] ((j : ℝ) * (1 / 2) ^ (k + 1))| =
      ∑ j ∈ Finset.range (2 * 2 ^ k + 1),
        |net.eval (fun _ => (j : ℝ) * (1 / 2) ^ (k + 1)) 0 - ((j % 2 : ℕ) : ℝ)| := by
    refine Finset.sum_congr rfl fun j hj => ?_
    have hj' : j ≤ 2 ^ (k + 1) := by
      have := Finset.mem_range.mp hj
      omega
    rw [tent_iterate_dyadic (k + 1) j hj']
  rw [hcongr]
  have hTc : ((T.card : ℝ) + 1) ≤ ((m : ℝ) + 1) ^ L := by exact_mod_cast hTcard
  have hN : (((2 ^ k : ℕ) : ℝ)) = (2 : ℝ) ^ k := by norm_num
  rw [hN] at hsum
  linarith

/-- **Mean absolute error exceeds `1 / 4`.** If `2 (m + 1) ^ L ≤ 2 ^ k`, the total absolute
error on the `2 ^ (k + 1) + 1` dyadic points is at least `2 ^ k / 2 + 1`, which is more
than a quarter of the number of points. -/
theorem relu_depth_separation_mean (k : ℕ) {L m : ℕ} (net : Layer 1 1)
    (hrelu : net.IsReLU) (hd : net.depth ≤ L) (hw : net.width ≤ m)
    (hsize : 2 * (m + 1) ^ L ≤ 2 ^ k) :
    (2 : ℝ) ^ k / 2 + 1 ≤
      ∑ j ∈ Finset.range (2 * 2 ^ k + 1),
        |net.eval (fun _ => (j : ℝ) * (1 / 2) ^ (k + 1)) 0 -
          tent^[k + 1] ((j : ℝ) * (1 / 2) ^ (k + 1))| := by
  have h := relu_depth_separation_average k net hrelu hd hw
  have hc : (2 : ℝ) * ((m : ℝ) + 1) ^ L ≤ 2 ^ k := by exact_mod_cast hsize
  linarith

end FNN
end RigorousNN
