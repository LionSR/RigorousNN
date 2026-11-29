/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
module

public import Mathlib.Algebra.Group.ForwardDiff
public import Mathlib.Basic.Real.Basic
import Mathlib.Tactic.Ring

/-! # Orthogonality of binomially weighted alternating samples -/

@[expose] public section

namespace RigorousNN.FNN

open scoped Polynomial

/-- The binomially weighted alternating label is orthogonal on the consecutive
sites to every polynomial of degree less than the number of sign changes. -/
theorem polynomial_binomial_orthogonal {N : ℕ} {q : ℝ[X]} (hq : q.natDegree < N) :
    ∑ k ∈ Finset.range (N + 1), (N.choose k : ℝ) * (-1 : ℝ) ^ k * q.eval (k : ℝ) = 0 := by
  have hz := congrFun (Polynomial.fwdDiff_iter_eq_zero_of_degree_lt hq) (0 : ℝ)
  rw [fwdDiff_iter_eq_sum_shift] at hz
  simp only [zsmul_eq_mul, Int.cast_mul, Int.cast_pow, Int.cast_neg, Int.cast_one, Int.cast_natCast,
    nsmul_eq_mul, mul_one, zero_add, Pi.zero_apply] at hz
  calc
    _ = (-1 : ℝ) ^ N * ∑ k ∈ Finset.range (N + 1),
        ((-1 : ℝ) ^ (N - k) * (N.choose k : ℝ)) * q.eval (k : ℝ) := by
      rw [Finset.mul_sum]
      refine Finset.sum_congr rfl fun k hk => ?_
      have hle : k ≤ N := Nat.lt_succ_iff.mp (Finset.mem_range.mp hk)
      have he := pow_sub_mul_pow (-1 : ℝ) hle
      rcases neg_one_pow_eq_or ℝ (N - k) with hh | hh <;> rw [hh] at he ⊢ <;> rw [← he] <;> ring
    _ = 0 := by rw [hz, mul_zero]

end RigorousNN.FNN
