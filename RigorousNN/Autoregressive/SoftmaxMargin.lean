/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
module

public import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Analysis.SpecificLimits.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Positivity

/-!
# Finite-temperature retrieval by softmax attention

A designated logit that exceeds every distractor by `gap` has softmax weight
at least `1 / (1 + (N - 1) * exp (-gap))`. The bound is tight when all
distractors attain the same gap. Once the distractors together carry at most
one third of the winner's unnormalized mass, a two-ReLU readout recovers each
bit of its payload exactly. The last theorem supplies an explicit scale for
scores separated by one on a growing context. Distinct integer scores improve the bound to a fixed
inverse temperature. The final robustness theorem allows errors in both logits and values.
-/

@[expose] public section

namespace RigorousNN.Autoregressive

/-- A scalar softmax attention readout over a finite set of positions. -/
noncomputable def softmaxAverage {ι : Type*} [Fintype ι] (score value : ι → ℝ) : ℝ :=
  (∑ j, Real.exp (score j) * value j) / ∑ j, Real.exp (score j)

/-- The two-ReLU decoder that is zero below 1/4 and one above 3/4. -/
noncomputable def bitRamp (x : ℝ) : ℝ := 2 * (max (x - 1 / 4) 0 - max (x - 3 / 4) 0)

theorem bitRamp_of_le_quarter {x : ℝ} (hx : x ≤ 1 / 4) : bitRamp x = 0 := by
  rw [bitRamp, max_eq_right (show x - 1 / 4 ≤ 0 by linarith),
    max_eq_right (show x - 3 / 4 ≤ 0 by linarith)]
  ring

theorem bitRamp_of_three_quarters_le {x : ℝ} (hx : 3 / 4 ≤ x) : bitRamp x = 1 := by
  rw [bitRamp, max_eq_left (show 0 ≤ x - 1 / 4 by linarith),
    max_eq_left (show 0 ≤ x - 3 / 4 by linarith)]
  ring

section FiniteContext

variable {ι : Type*} [Fintype ι]

private theorem distractor_mass_le [DecidableEq ι] (winner : ι) (score : ι → ℝ) (gap : ℝ)
    (hgap : ∀ j, j ≠ winner → score j + gap ≤ score winner) :
    ∑ j ∈ Finset.univ.erase winner, Real.exp (score j) ≤
      ((Fintype.card ι - 1 : ℕ) : ℝ) * Real.exp (-gap) * Real.exp (score winner) := by
  calc
    _ ≤ ∑ _j ∈ Finset.univ.erase winner, Real.exp (-gap) * Real.exp (score winner) := by
      apply Finset.sum_le_sum
      intro j hj
      rw [← Real.exp_add]
      apply Real.exp_le_exp.mpr
      linarith [hgap j (Finset.ne_of_mem_erase hj)]
    _ = _ := by simp [Finset.card_erase_of_mem, mul_assoc]

private theorem partition_pos (winner : ι) (score : ι → ℝ) :
    0 < ∑ j, Real.exp (score j) :=
  lt_of_lt_of_le (Real.exp_pos _) (Finset.single_le_sum (fun j _ => (Real.exp_pos (score j)).le)
    (Finset.mem_univ winner))

/-- A sharp lower bound on the normalized attention weight of a gapped winner. -/
theorem softmax_winner_weight_ge (winner : ι) (score : ι → ℝ) (gap : ℝ)
    (hgap : ∀ j, j ≠ winner → score j + gap ≤ score winner) :
    1 / (1 + ((Fintype.card ι - 1 : ℕ) : ℝ) * Real.exp (-gap)) ≤
      Real.exp (score winner) / ∑ j, Real.exp (score j) := by
  classical
  have hm := distractor_mass_le winner score gap hgap
  have hsum := Finset.add_sum_erase Finset.univ (fun j => Real.exp (score j))
    (Finset.mem_univ winner)
  rw [div_le_div_iff₀ (by positivity) (partition_pos winner score)]
  linarith only [hm, hsum]

/-- Constant score gaps attain the winner-weight lower bound. -/
theorem softmax_winner_weight_eq (winner : ι) (score : ι → ℝ) (gap : ℝ)
    (hgap : ∀ j, j ≠ winner → score j = score winner - gap) :
    Real.exp (score winner) / (∑ j, Real.exp (score j)) =
      1 / (1 + ((Fintype.card ι - 1 : ℕ) : ℝ) * Real.exp (-gap)) := by
  classical
  have hsum := Finset.add_sum_erase Finset.univ (fun j => Real.exp (score j))
    (Finset.mem_univ winner)
  have heq : ∑ j ∈ Finset.univ.erase winner, Real.exp (score j) =
      ∑ _j ∈ Finset.univ.erase winner, Real.exp (-gap) * Real.exp (score winner) := by
    refine Finset.sum_congr rfl fun j hj => ?_
    rw [hgap j (Finset.ne_of_mem_erase hj), ← Real.exp_add]
    congr 1
    ring
  rw [heq] at hsum
  simp only [Finset.sum_const, nsmul_eq_mul, Finset.card_erase_of_mem (Finset.mem_univ winner),
    Finset.card_univ] at hsum
  rw [div_eq_div_iff (partition_pos winner score).ne' (by positivity)]
  linarith only [hsum]

/-- All coordinates of a binary payload can be recovered with the same head weights. -/
theorem softmax_retrieve_bit_of_mass [DecidableEq ι] (winner : ι) (score : ι → ℝ)
    (value : ι → Fin 2)
    (hmass : 3 * ∑ j ∈ Finset.univ.erase winner, Real.exp (score j) ≤ Real.exp (score winner)) :
    bitRamp (softmaxAverage score (fun j => ((value j : ℕ) : ℝ))) =
      ((value winner : ℕ) : ℝ) := by
  let wt := fun j => Real.exp (score j)
  let term := fun j => wt j * ((value j : ℕ) : ℝ)
  have hnum := Finset.add_sum_erase Finset.univ term (Finset.mem_univ winner)
  have hden := Finset.add_sum_erase Finset.univ wt (Finset.mem_univ winner)
  have hlow : 0 ≤ ∑ j ∈ Finset.univ.erase winner, term j := by
    exact Finset.sum_nonneg fun j _ => mul_nonneg (Real.exp_pos _).le (Nat.cast_nonneg _)
  have hupp : ∑ j ∈ Finset.univ.erase winner, term j ≤ ∑ j ∈ Finset.univ.erase winner, wt j := by
    refine Finset.sum_le_sum fun j _ => ?_
    apply mul_le_of_le_one_right (Real.exp_pos _).le
    exact_mod_cast Nat.le_of_lt_succ (value j).isLt
  change 3 * ∑ j ∈ Finset.univ.erase winner, wt j ≤ wt winner at hmass
  have hb := (value winner).isLt
  have hbit : (value winner).val = 0 ∨ (value winner).val = 1 := by omega
  change bitRamp ((∑ j, term j) / ∑ j, wt j) = ((value winner : ℕ) : ℝ)
  rcases hbit with hb | hb
  · have ht : term winner = 0 := by simp [term, hb]
    rw [hb, Nat.cast_zero]
    apply bitRamp_of_le_quarter
    rw [div_le_iff₀ (partition_pos winner score)]
    linarith only [hnum, hden, hupp, ht, hmass]
  · have ht : term winner = wt winner := by simp [term, hb]
    rw [hb, Nat.cast_one]
    apply bitRamp_of_three_quarters_le
    rw [le_div_iff₀ (partition_pos winner score)]
    linarith only [hnum, hden, ht, hlow, hmass]

/-- A score gap of one suffices at the explicit length-dependent inverse temperature
`3N + 1` to recover a discrete bit by two ReLUs. -/
theorem softmax_retrieve_bit {N : ℕ} (winner : Fin N) (score : Fin N → ℝ)
    (value : Fin N → Fin 2) (hgap : ∀ j, j ≠ winner → score j + 1 ≤ score winner) :
    bitRamp (softmaxAverage (fun j => (3 * (N : ℝ) + 1) * score j)
      (fun j => ((value j : ℕ) : ℝ))) = ((value winner : ℕ) : ℝ) := by
  let β : ℝ := 3 * (N : ℝ) + 1
  have hβ : 0 ≤ β := by dsimp [β]; positivity
  have hm := distractor_mass_le winner (fun j => β * score j) β (by
    intro j hj
    simpa [mul_add] using mul_le_mul_of_nonneg_left (hgap j hj) hβ)
  have hcard : (((Fintype.card (Fin N) - 1 : ℕ) : ℝ)) ≤ (N : ℝ) := by
    simp
  have hcoef : 3 * ((Fintype.card (Fin N) - 1 : ℕ) : ℝ) * Real.exp (-β) ≤ 1 := by
    rw [Real.exp_neg, ← div_eq_mul_inv, div_le_iff₀ (Real.exp_pos _)]
    have he := Real.add_one_le_exp β
    dsimp [β] at he
    linarith
  apply softmax_retrieve_bit_of_mass
  change 3 * ∑ j ∈ Finset.univ.erase winner, Real.exp (β * score j) ≤ Real.exp (β * score winner)
  linarith only [mul_le_mul_of_nonneg_left hm (show (0 : ℝ) ≤ 3 by norm_num),
    mul_le_mul_of_nonneg_right hcoef (Real.exp_pos (β * score winner)).le]

/-- Distinct integral scores have at most one distractor at each positive
integer distance from the maximum. Their total relative exponential mass is
bounded by a geometric series, independently of the number of positions. -/
theorem softmax_integer_distractor_mass_le [DecidableEq ι] (winner : ι) (score : ι → ℤ)
    (hinj : Function.Injective score) (hmax : ∀ j, score j ≤ score winner)
    (β : ℝ) (hβ : 0 < β) :
    ∑ j ∈ Finset.univ.erase winner, Real.exp (β * (score j : ℝ)) ≤
      Real.exp (β * (score winner : ℝ)) * (Real.exp (-β) / (1 - Real.exp (-β))) := by
  let others := Finset.univ.erase winner
  let gap := fun j => (score winner - score j - 1).toNat
  let r := Real.exp (-β)
  have hr : 0 < r := Real.exp_pos _
  have hr₁ : r < 1 := Real.exp_lt_one_iff.mpr (neg_lt_zero.mpr hβ)
  have hdist (j : ι) (hj : j ∈ others) : ((gap j : ℕ) : ℤ) = score winner - score j - 1 := by
    apply Int.toNat_of_nonneg
    have hne := hinj.ne (Finset.ne_of_mem_erase hj)
    have := hmax j
    omega
  have hg : Set.InjOn gap (↑others : Set ι) := by
    intro j hj k hk heq
    apply hinj
    have hj' := hdist j hj
    have hk' := hdist k hk
    rw [heq] at hj'
    omega
  have hgeometric : ∑ j ∈ others, r ^ gap j ≤ (1 - r)⁻¹ := by
    rw [← Finset.sum_image hg, ← tsum_geometric_of_lt_one hr.le hr₁]
    exact Summable.sum_le_tsum _ (fun j _ => pow_nonneg hr.le j)
      (summable_geometric_of_lt_one hr.le hr₁)
  let top := Real.exp (β * (score winner : ℝ))
  have heach (j : ι) (hj : j ∈ others) : Real.exp (β * (score j : ℝ)) =
      top * r * r ^ gap j := by
    have hgap : ((gap j : ℕ) : ℝ) = (score winner : ℝ) - (score j : ℝ) - 1 := by
      exact_mod_cast hdist j hj
    simp only [top, r, ← Real.exp_nat_mul, ← Real.exp_add]
    congr 1
    rw [hgap]
    ring
  change (∑ j ∈ others, _) ≤ _
  calc
    _ = ∑ j ∈ others, top * r * r ^ gap j := Finset.sum_congr rfl heach
    _ = top * r * ∑ j ∈ others, r ^ gap j := (Finset.mul_sum ..).symm
    _ ≤ top * r * (1 - r)⁻¹ :=
      mul_le_mul_of_nonneg_left hgeometric (mul_nonneg (Real.exp_pos _).le hr.le)
    _ = _ := by simp [top, r, div_eq_mul_inv, mul_assoc]

/-- In an integer score table with distinct entries the winner's weight is at least
`1 - exp (-β)` for every context length at the same inverse temperature `β > 0`. -/
theorem softmax_winner_weight_ge_of_injective_score (winner : ι) (score : ι → ℤ)
    (hinj : Function.Injective score) (hmax : ∀ j, score j ≤ score winner)
    (β : ℝ) (hβ : 0 < β) :
    1 - Real.exp (-β) ≤ Real.exp (β * (score winner : ℝ)) /
      ∑ j, Real.exp (β * (score j : ℝ)) := by
  classical
  have hm := softmax_integer_distractor_mass_le winner score hinj hmax β hβ
  have hr : 0 < 1 - Real.exp (-β) := sub_pos.mpr (Real.exp_lt_one_iff.mpr (neg_lt_zero.mpr hβ))
  rw [← mul_div_assoc, le_div_iff₀ hr] at hm
  rw [le_div_iff₀ (partition_pos winner (fun j => β * (score j : ℝ))),
    ← Finset.add_sum_erase Finset.univ (fun j => Real.exp (β * (score j : ℝ)))
      (Finset.mem_univ winner)]
  linarith only [hm]

/-- At any fixed inverse temperature satisfying `exp β ≥ 4`, unbounded history
lengths allow exact two-ReLU bit recovery if the integer logits are injective. -/
theorem softmax_retrieve_bit_of_injective_score (winner : ι) (score : ι → ℤ)
    (value : ι → Fin 2) (hinj : Function.Injective score) (hmax : ∀ j, score j ≤ score winner)
    (β : ℝ) (hβ : 4 ≤ Real.exp β) :
    bitRamp (softmaxAverage (fun j => β * (score j : ℝ))
      (fun j => ((value j : ℕ) : ℝ))) = ((value winner : ℕ) : ℝ) := by
  classical
  have hβ' : 0 < β := Real.one_lt_exp_iff.mp (by linarith)
  have hr : Real.exp (-β) ≤ 1 / 4 := by
    rw [Real.exp_neg, ← one_div]
    exact one_div_le_one_div_of_le (by norm_num) hβ
  have hfrac : Real.exp (-β) / (1 - Real.exp (-β)) ≤ 1 / 3 := by
    rw [div_le_iff₀ (by linarith)]
    linarith
  apply softmax_retrieve_bit_of_mass
  have hm := softmax_integer_distractor_mass_le winner score hinj hmax β hβ'
  have bound := hm.trans (mul_le_mul_of_nonneg_left hfrac (Real.exp_pos _).le)
  linarith only [bound]

/-- A per-position perturbation of at most `δ` in the computed logits raises
the bound on the competitor-to-winner mass ratio by at most `exp (2 * δ)`. -/
theorem softmax_perturbed_integer_mass_le [DecidableEq ι] (winner : ι) (score : ι → ℤ)
    (hinj : Function.Injective score) (hmax : ∀ j, score j ≤ score winner)
    (β δ : ℝ) (hβ : 0 < β) (logit : ι → ℝ)
    (herror : ∀ j, |logit j - β * (score j : ℝ)| ≤ δ) :
    ∑ j ∈ Finset.univ.erase winner, Real.exp (logit j) ≤
      Real.exp (logit winner) * Real.exp (2 * δ) / (Real.exp β - 1) := by
  let scale := Real.exp (logit winner + 2 * δ - β * (score winner : ℝ))
  have hscale : scale * Real.exp (β * (score winner : ℝ)) =
      Real.exp (logit winner) * Real.exp (2 * δ) := by
    simp only [scale, ← Real.exp_add]
    congr 1
    ring
  have hden : 0 < Real.exp β - 1 := sub_pos.mpr (Real.one_lt_exp_iff.mpr hβ)
  have hratio : Real.exp (-β) / (1 - Real.exp (-β)) = 1 / (Real.exp β - 1) := by
    rw [Real.exp_neg]
    field_simp [(Real.exp_pos β).ne', hden.ne']
  calc
    _ ≤ ∑ j ∈ Finset.univ.erase winner, scale * Real.exp (β * (score j : ℝ)) := by
      refine Finset.sum_le_sum fun j _ => ?_
      rw [show scale = _ from rfl, ← Real.exp_add]
      apply Real.exp_le_exp.mpr
      linarith [(abs_le.mp (herror j)).2, (abs_le.mp (herror winner)).1]
    _ = scale * ∑ j ∈ Finset.univ.erase winner, Real.exp (β * (score j : ℝ)) :=
      (Finset.mul_sum ..).symm
    _ ≤ scale * (Real.exp (β * (score winner : ℝ)) *
        (Real.exp (-β) / (1 - Real.exp (-β)))) :=
      mul_le_mul_of_nonneg_left
        (softmax_integer_distractor_mass_le winner score hinj hmax β hβ) (Real.exp_pos _).le
    _ = _ := by rw [← mul_assoc, hscale, hratio]; ring

/-- Exact decoding tolerates `1/8` error at every value and an arbitrary shared
logit error budget `δ` when the inverse temperature provides the stated margin. -/
theorem softmax_retrieve_bit_robust (winner : ι) (score : ι → ℤ) (bit : ι → Fin 2)
    (hinj : Function.Injective score) (hmax : ∀ j, score j ≤ score winner)
    (β δ : ℝ) (logit value : ι → ℝ)
    (hβ : 1 + 7 * Real.exp (2 * δ) ≤ Real.exp β)
    (hlogit : ∀ j, |logit j - β * (score j : ℝ)| ≤ δ)
    (hvalue : ∀ j, |value j - ((bit j : ℕ) : ℝ)| ≤ 1 / 8) :
    bitRamp (softmaxAverage logit value) = ((bit winner : ℕ) : ℝ) := by
  classical
  let wt := fun j => Real.exp (logit j)
  let term := fun j => wt j * value j
  have hp := Real.exp_pos (2 * δ)
  have hβpos : 0 < β := Real.one_lt_exp_iff.mp (by linarith)
  have hdenpos : 0 < Real.exp β - 1 := by linarith
  have hm := softmax_perturbed_integer_mass_le winner score hinj hmax β δ hβpos logit hlogit
  have hratio : Real.exp (2 * δ) / (Real.exp β - 1) ≤ 1 / 7 := by
    rw [div_le_iff₀ hdenpos]
    linarith
  rw [mul_div_assoc] at hm
  have hmass : 7 * ∑ j ∈ Finset.univ.erase winner, wt j ≤ wt winner := by
    have h := hm.trans (mul_le_mul_of_nonneg_left hratio (Real.exp_pos _).le)
    change 7 * ∑ j ∈ Finset.univ.erase winner, Real.exp (logit j) ≤ Real.exp (logit winner)
    linarith only [h]
  have hnum := Finset.add_sum_erase Finset.univ term (Finset.mem_univ winner)
  have hden := Finset.add_sum_erase Finset.univ wt (Finset.mem_univ winner)
  have hlow : (∑ j ∈ Finset.univ.erase winner, wt j) * (-1 / 8) ≤
      ∑ j ∈ Finset.univ.erase winner, term j := by
    rw [Finset.sum_mul]
    refine Finset.sum_le_sum fun j _ => mul_le_mul_of_nonneg_left ?_ (Real.exp_pos _).le
    linarith [(abs_le.mp (hvalue j)).1, Nat.cast_nonneg (α := ℝ) (bit j).val]
  have hupp : ∑ j ∈ Finset.univ.erase winner, term j ≤
      (∑ j ∈ Finset.univ.erase winner, wt j) * (9 / 8) := by
    rw [Finset.sum_mul]
    refine Finset.sum_le_sum fun j _ => mul_le_mul_of_nonneg_left ?_ (Real.exp_pos _).le
    have hbit : ((bit j : ℕ) : ℝ) ≤ 1 := by exact_mod_cast Nat.le_of_lt_succ (bit j).isLt
    linarith [(abs_le.mp (hvalue j)).2]
  have hb := (bit winner).isLt
  have hbit : (bit winner).val = 0 ∨ (bit winner).val = 1 := by omega
  change bitRamp ((∑ j, term j) / ∑ j, wt j) = ((bit winner : ℕ) : ℝ)
  have hw := abs_le.mp (hvalue winner)
  rcases hbit with hb | hb
  · rw [hb, Nat.cast_zero] at hw ⊢
    have ht : term winner ≤ wt winner * (1 / 8) :=
      mul_le_mul_of_nonneg_left (by linarith [hw.2]) (Real.exp_pos _).le
    apply bitRamp_of_le_quarter
    rw [div_le_iff₀ (partition_pos winner logit)]
    linarith only [hnum, hden, hupp, ht, hmass]
  · rw [hb, Nat.cast_one] at hw ⊢
    have ht : wt winner * (7 / 8) ≤ term winner :=
      mul_le_mul_of_nonneg_left (by linarith [hw.1]) (Real.exp_pos _).le
    apply bitRamp_of_three_quarters_le
    rw [le_div_iff₀ (partition_pos winner logit)]
    linarith only [hnum, hden, hlow, ht, hmass]

end FiniteContext

end RigorousNN.Autoregressive
