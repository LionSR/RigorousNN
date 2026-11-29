/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
module

public import Mathlib.Algebra.Polynomial.Taylor
public import Mathlib.LinearAlgebra.Vandermonde
public import Mathlib.Basic.Real.Basic
public import Mathlib.Algebra.Polynomial.Roots
import Mathlib.Tactic.Ring

/-!
# Finite-sample independence of affine polynomial ridges

Every nonzero real polynomial of degree at least N−1 separates the dual
of the function space on any N distinct points of the real line by affine
rescaling and translation.
-/

@[expose] public section

namespace RigorousNN.FNN

open Polynomial

private theorem coefficient_of_some_translate (p : Polynomial ℝ) (hp : p ≠ 0)
    (k : ℕ) (hk : k ≤ p.natDegree) : ∃ b : ℝ, (taylor b p).coeff k ≠ 0 := by
  by_contra! h
  have hzero : hasseDeriv k p = 0 := by
    apply Polynomial.funext
    intro b
    simpa only [taylor_coeff, eval_zero] using h b
  have hc := congrArg (fun q : Polynomial ℝ => q.coeff (p.natDegree - k)) hzero
  rw [hasseDeriv_coeff, Nat.sub_add_cancel hk, coeff_natDegree, coeff_zero] at hc
  have hchoose : (p.natDegree.choose k : ℝ) ≠ 0 := by exact_mod_cast (Nat.choose_pos hk).ne'
  exact (mul_ne_zero hchoose (leadingCoeff_ne_zero.mpr hp)) hc

/-- No nonzero linear combination of evaluations at N distinct points can
annihilate every affine rescaling and translation of a nonzero polynomial
whose degree is at least N−1. -/
theorem polynomial_ridge_annihilator {N : ℕ} (p : Polynomial ℝ) (hp : p ≠ 0)
    (t : Fin N → ℝ) (ht : Function.Injective t) (hN : N ≤ p.natDegree + 1)
    (c : Fin N → ℝ) (hc : ∀ a b : ℝ, ∑ i, c i * p.eval (a * t i + b) = 0) : c = 0 := by
  apply Matrix.eq_zero_of_forall_pow_sum_mul_pow_eq_zero ht
  intro k
  obtain ⟨b, hb⟩ := coefficient_of_some_translate p hp k.val (by omega)
  let F : Polynomial ℝ := ∑ i, C (c i) * (taylor b p).comp (C (t i) * X)
  have hf : F = 0 := by
    apply Polynomial.funext
    intro a
    simpa [F, eval_finsetSum, taylor_apply, eval_comp, mul_comm a] using hc a b
  have hcoeff := congrArg (fun q : Polynomial ℝ => q.coeff k.val) hf
  simp only [F, finsetSum_coeff, coeff_C_mul, comp_C_mul_X_coeff, coeff_zero] at hcoeff
  have he : (taylor b p).coeff k.val * (∑ j, c j * t j ^ k.val) = 0 := by
    rw [Finset.mul_sum]
    convert hcoeff using 1
    exact Finset.sum_congr rfl fun _ _ => by ring
  exact (mul_eq_zero.mp he).resolve_left hb

end RigorousNN.FNN
