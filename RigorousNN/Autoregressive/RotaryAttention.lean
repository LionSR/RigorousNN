/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
module

public import RigorousNN.Autoregressive.RotaryRecurrence
public import RigorousNN.Autoregressive.LinearAttention
public import Mathlib.Analysis.InnerProductSpace.PiL2

/-!
# Uniform near-collisions in rotary dot-product attention

Represent each real pair as a complex coordinate. Identical base keys at
sufficiently separated positions can have arbitrarily close rotary scores
for every bounded query. The quantification fixes the key contents: further
context-dependent changes in hidden states have their own contribution.
-/

@[expose] public section

open scoped BigOperators Matrix

namespace RigorousNN.Autoregressive.Rotary

/-- Complex rotation by a phase measured in full turns. -/
noncomputable def rotate (x : ℝ) : ℂ := Complex.exp (Complex.I * ((2 * Real.pi * x : ℝ) : ℂ))

theorem rotate_add (x y : ℝ) : rotate (x+y) = rotate x * rotate y := by
  simp only [rotate, mul_add, Complex.ofReal_add, Complex.exp_add]

theorem rotate_int (z : ℤ) : rotate z = 1 := by
  rw [rotate]
  convert Complex.exp_int_mul_two_pi_mul_I z using 2
  push_cast
  ring

theorem norm_rotate (x : ℝ) : ‖rotate x‖ = 1 :=
  Complex.norm_exp_I_mul_ofReal _

private theorem near_phase (x : ℝ) (z : ℤ) :
    ‖rotate x - 1‖ ≤ 2 * Real.pi * |x-z| := by
  have e : rotate x = rotate (x-z) := by
    rw [← sub_add_cancel x (z : ℝ), rotate_add, rotate_int, mul_one, add_sub_cancel_right]
  rw [e, rotate]
  exact Real.norm_exp_I_mul_ofReal_sub_one_le.trans_eq
    (by rw [Real.norm_eq_abs, abs_mul, abs_of_pos (by positivity : 0 < 2 * Real.pi)])

/-- Ordinary real rotary dot product in complex-pair coordinates. The offset
is key position minus query position. -/
noncomputable def score {d : ℕ} (f : Fin d → ℝ) (q k : Fin d → ℂ) (offset : ℤ) : ℝ :=
  (∑ i, star (q i) * k i * rotate ((offset : ℝ) * f i)).re

/-- One common distant offset works for all base queries and keys, and all
starting positions, including negative relative positions in causal attention. -/
theorem score_return {K d : ℕ} (hK : 0 < K) (f : Fin d → ℝ) (L : ℕ) :
    ∃ p : ℕ, L ≤ p ∧ p ≤ L * K^d ∧ ∀ (q k : Fin d → ℂ) (j : ℤ),
      |score f q k (j+p) - score f q k j| ≤
        (2 * Real.pi / K) * ‖WithLp.toLp 2 q‖ * ‖WithLp.toLp 2 k‖ := by
  obtain ⟨p, hlo, hhi, hp⟩ := separated_turn_return hK f L
  refine ⟨p, hlo, hhi, fun q k j => ?_⟩
  let c := 2 * Real.pi / K
  have hc : 0 ≤ c := by dsimp [c]; positivity
  have hphase (i : Fin d) : ‖rotate ((p : ℝ) * f i) - 1‖ ≤ c := by
    obtain ⟨z, hz⟩ := hp i
    apply (near_phase _ z).trans
    calc
      _ ≤ 2 * Real.pi * (1 / (K : ℝ)) :=
        mul_le_mul_of_nonneg_left hz.le (by positivity)
      _ = _ := by dsimp [c]; ring
  let term (i : Fin d) := star (q i) * k i * rotate ((j : ℝ) * f i) *
    (rotate ((p : ℝ) * f i) - 1)
  have hz : score f q k (j+p) - score f q k j = (∑ i, term i).re := by
    rw [score, score, ← Complex.sub_re, ← Finset.sum_sub_distrib]
    congr 1
    apply Finset.sum_congr rfl
    intro i _
    simp only [Int.cast_add, Int.cast_natCast, add_mul, rotate_add, term]
    ring
  rw [hz]
  apply (Complex.abs_re_le_norm _).trans
  apply (norm_sum_le _ _).trans
  calc
    _ ≤ ∑ i, (‖q i‖ * ‖k i‖) * c := by
      apply Finset.sum_le_sum
      intro i _
      simpa [term, norm_mul, norm_rotate] using
        mul_le_mul_of_nonneg_left (hphase i) (mul_nonneg (norm_nonneg (q i)) (norm_nonneg (k i)))
    _ = (∑ i, ‖q i‖ * ‖k i‖) * c := by rw [Finset.sum_mul]
    _ ≤ (‖WithLp.toLp 2 q‖ * ‖WithLp.toLp 2 k‖) * c := by
      apply mul_le_mul_of_nonneg_right _ hc
      simpa only [EuclideanSpace.norm_eq] using
        Real.sum_mul_le_sqrt_mul_sqrt Finset.univ (fun i => ‖q i‖) (fun i => ‖k i‖)
    _ = _ := by dsimp [c]; ring

/-- Two-key attention on independent scalar values. The preferred key carries
`+1` and the repeated base key at the other position carries `-1`. -/
noncomputable def twoKeyValue (a b : ℝ) : ℝ :=
  (Real.exp a - Real.exp b) / (Real.exp a + Real.exp b)

theorem twoKeyValue_error {a b δ : ℝ} (hab : a - b ≤ δ) :
    2 / (1 + Real.exp δ) ≤ 1 - twoKeyValue a b := by
  have he := Real.exp_le_exp.mpr hab
  rw [Real.exp_sub, div_le_iff₀ (Real.exp_pos b)] at he
  rw [twoKeyValue]
  have ha := Real.exp_pos a
  have hb := Real.exp_pos b
  have hd := Real.exp_pos δ
  field_simp
  nlinarith

/-- Duplicated base keys alone impose a retrieval loss on a two-key subproblem.
Arbitrarily remote offsets exist even if the mask admits only these two keys. -/
theorem two_key_retrieval_obstruction {K d : ℕ} (hK : 0 < K) (f : Fin d → ℝ) (L : ℕ) :
    ∃ p : ℕ, L ≤ p ∧ p ≤ L * K^d ∧ ∀ (q k : Fin d → ℂ) (j : ℤ),
      2 / (1 + Real.exp ((2 * Real.pi / K) * ‖WithLp.toLp 2 q‖ * ‖WithLp.toLp 2 k‖)) ≤
        1 - twoKeyValue (score f q k j) (score f q k (j+p)) := by
  obtain ⟨p, hp, hm, h⟩ := score_return hK f L
  refine ⟨p, hp, hm, fun q k j => twoKeyValue_error ?_⟩
  linarith [(abs_le.mp (h q k j)).1]

end RigorousNN.Autoregressive.Rotary
