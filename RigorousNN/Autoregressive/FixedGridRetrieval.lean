/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
module

public import RigorousNN.Autoregressive.GridRetrieval
public import Mathlib.Data.Nat.Pairing
import Mathlib.Analysis.Complex.ExponentialBounds
import Mathlib.Analysis.SpecificLimits.Basic
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Linarith

/-!
# Fixed-gain ordinary softmax retrieval on an unbounded two-dimensional grid

A unique present coordinate has score 36, the sentinel zero, and all other
integer points receive a score of `36 (1-2 ||p-u||²)`. An injective numbering
of the lattice bounds the exponential tail over every finite set by the
same convergent geometric series. The polynomial query and key coordinates
are independent of the number of history tokens.
-/

@[expose] public section

namespace RigorousNN.Autoregressive.GridRetrieval

private def zigzag : ℤ → ℕ
  | .ofNat n => 2 * n
  | .negSucc n => 2 * n + 1

private lemma zigzag_injective : Function.Injective zigzag := by
  intro a b h
  cases a <;> cases b <;> simp [zigzag] at * <;> omega

private lemma zigzag_bound (x : ℤ) :
    (zigzag x : ℤ)^2 ≤ 4 * x^2 ∧ (zigzag x : ℤ) ≤ 2 * x^2 := by
  cases x with
  | ofNat n =>
    cases n with
    | zero => norm_num [zigzag]
    | succ n =>
      change (((2 * (n + 1) : ℕ) : ℤ))^2 ≤ 4 * ((n + 1 : ℕ) : ℤ)^2 ∧
        ((2 * (n + 1) : ℕ) : ℤ) ≤ 2 * ((n + 1 : ℕ) : ℤ)^2
      push_cast
      constructor <;> nlinarith
  | negSucc n =>
    simp only [zigzag, Nat.cast_add, Nat.cast_mul, Nat.cast_ofNat, Nat.cast_one,
      Int.negSucc_eq, neg_add_rev]
    constructor <;> nlinarith [Int.natCast_nonneg n]

private def offsetIndex (p u : ℤ × ℤ) : ℕ :=
  Nat.pair (zigzag (p.1 - u.1)) (zigzag (p.2 - u.2))

private lemma offsetIndex_injective (p : ℤ × ℤ) : Function.Injective (offsetIndex p) := by
  intro a b h
  obtain ⟨h₁, h₂⟩ := Nat.pair_eq_pair.mp h
  exact Prod.ext (sub_right_injective (zigzag_injective h₁))
    (sub_right_injective (zigzag_injective h₂))

private lemma offsetIndex_pos (p u : ℤ × ℤ) (h : u ≠ p) : 0 < offsetIndex p u := by
  have he : offsetIndex p p = 0 := by simp [offsetIndex, zigzag, Nat.pair]
  exact Nat.pos_of_ne_zero fun hz => h (offsetIndex_injective p (hz.trans he.symm))

private lemma offsetIndex_bound (p u : ℤ × ℤ) :
    (offsetIndex p u : ℤ) ≤ 6 * ((p.1 - u.1)^2 + (p.2 - u.2)^2) := by
  have h₁ := zigzag_bound (p.1 - u.1)
  have h₂ := zigzag_bound (p.2 - u.2)
  simp only [offsetIndex, Nat.pair]
  split_ifs <;> push_cast <;> nlinarith [sq_nonneg (p.1 - u.1), sq_nonneg (p.2 - u.2)]

private lemma exp_four_lower : 53 ≤ Real.exp 4 := by
  rw [show (4 : ℝ) = ((4 : ℕ) : ℝ) * 1 by norm_num, Real.exp_nat_mul]
  calc
    (53 : ℝ) ≤ (27 / 10 : ℝ) ^ 4 := by norm_num
    _ ≤ _ := by gcongr; linarith [Real.exp_one_gt_d9]

/-- A sparse, injectively indexed history has uniformly bounded wrong-address
mass, even when an unbounded number of previous tokens are retained. -/
theorem off_grid_mass_bound {n : ℕ} (p : ℤ × ℤ) (pos : Fin n → ℤ × ℤ)
    (hinj : Function.Injective pos) (S : Finset (Fin n)) (hno : ∀ j ∈ S, pos j ≠ p) :
    (∑ j ∈ S, Real.exp (36 * (rawScore p pos j.succ : ℝ))) ≤ 1 / 52 := by
  let index (j : Fin n) := offsetIndex p (pos j) - 1
  have hindex (j : Fin n) (hj : j ∈ S) : index j + 1 = offsetIndex p (pos j) := by
    have := offsetIndex_pos p (pos j) (hno j hj)
    dsimp [index]; omega
  have hInj : Set.InjOn index (↑S : Set (Fin n)) := by
    intro j hj k hk he
    exact hinj (offsetIndex_injective p ((hindex j hj).symm.trans ((congrArg (· + 1) he).trans
      (hindex k hk))))
  let r := Real.exp (-4)
  have hr : 0 < r := Real.exp_pos _
  have hr₁ : r < 1 := Real.exp_lt_one_iff.mpr (by norm_num)
  have hsmall : r ≤ 1 / 53 := by
    rw [show r = (Real.exp 4)⁻¹ by simp [r, Real.exp_neg], ← one_div]
    exact one_div_le_one_div_of_le (by norm_num) exp_four_lower
  have hgeom : (∑ j ∈ S, r ^ index j) ≤ (1 - r)⁻¹ := by
    rw [← Finset.sum_image hInj, ← tsum_geometric_of_lt_one hr.le hr₁]
    exact Summable.sum_le_tsum _ (fun _ _ => pow_nonneg hr.le _)
      (summable_geometric_of_lt_one hr.le hr₁)
  calc
    _ ≤ ∑ j ∈ S, r * r ^ index j := by
      refine Finset.sum_le_sum fun j hj => ?_
      have heq : r * r ^ index j = Real.exp ((-4) * ((index j + 1 : ℕ) : ℝ)) := by
        rw [show r = Real.exp (-4) by rfl, ← Real.exp_nat_mul, ← Real.exp_add]
        congr 1
        push_cast
        ring
      rw [heq, hindex j hj]
      apply Real.exp_le_exp.mpr
      have hb := offsetIndex_bound p (pos j)
      have hp : (0 : ℤ) < offsetIndex p (pos j) := by exact_mod_cast offsetIndex_pos p _ (hno j hj)
      have hd : (1 : ℤ) ≤ (p.1 - (pos j).1)^2 + (p.2 - (pos j).2)^2 := by omega
      have hz : (36 : ℤ) * rawScore p pos j.succ ≤ -4 * offsetIndex p (pos j) := by
        simp only [rawScore, Fin.cases_succ]
        omega
      exact_mod_cast hz
    _ = r * ∑ j ∈ S, r ^ index j := (Finset.mul_sum ..).symm
    _ ≤ r * (1 - r)⁻¹ := mul_le_mul_of_nonneg_left hgeom hr.le
    _ ≤ 1 / 52 := by rw [← div_eq_mul_inv, div_le_iff₀ (sub_pos.mpr hr₁)]; linarith

/-- A convenient weaker form for exact decoding without perturbations. -/
theorem off_grid_mass {n : ℕ} (p : ℤ × ℤ) (pos : Fin n → ℤ × ℤ)
    (hinj : Function.Injective pos) (S : Finset (Fin n)) (hno : ∀ j ∈ S, pos j ≠ p) :
    (∑ j ∈ S, Real.exp (36 * (rawScore p pos j.succ : ℝ))) ≤ 1 / 3 :=
  (off_grid_mass_bound p pos hinj S hno).trans (by norm_num)

/-- Positional dot-product query at fixed gain, with no context-length feature. -/
noncomputable def fixedQuery (p : ℤ × ℤ) : Fin 4 → ℝ :=
  let t : ℝ := p.1
  let x : ℝ := p.2
  ![36 * (1 - 2 * (t^2 + x^2)), 144 * t, 144 * x, -72]

theorem fixed_dot_score {n : ℕ} (p : ℤ × ℤ) (pos : Fin n → ℤ × ℤ) (j : Fin (n + 1)) :
    (∑ k, fixedQuery p k * key pos j k) = 36 * (rawScore p pos j : ℝ) := by
  refine Fin.cases ?_ (fun i => ?_) j
  · simp [key, rawScore]
  · simp [fixedQuery, key, rawScore, Fin.sum_univ_four]
    ring

/-- One-hot output coordinate using a fixed positional encoding and a fixed gain. -/
noncomputable def fixedSymbolBit {α : Type*} [DecidableEq α] {n : ℕ} (p : ℤ × ℤ)
    (pos : Fin n → ℤ × ℤ) (value : Fin n → α) (blank a : α) : ℝ :=
  bitRamp (softmaxAverage (fun j => ∑ k, fixedQuery p k * key pos j k)
    (fun j => if Fin.cases blank value j = a then 1 else 0))

/-- For an address hit, all competitors combined have at most a fifty-second
of the target's unnormalized mass, including the sentinel. -/
theorem fixed_mass_hit {n : ℕ} (p : ℤ × ℤ) (pos : Fin n → ℤ × ℤ)
    (hinj : Function.Injective pos) (j : Fin n) (hj : pos j = p) :
    52 * ∑ k ∈ Finset.univ.erase j.succ, Real.exp (36 * (rawScore p pos k : ℝ)) ≤
      Real.exp (36 * (rawScore p pos j.succ : ℝ)) := by
  have hoff := off_grid_mass_bound p pos hinj (Finset.univ.erase j) (fun k hk he =>
    (Finset.ne_of_mem_erase hk) (hinj (he.trans hj.symm)))
  set f := fun k : Fin (n + 1) => Real.exp (36 * (rawScore p pos k : ℝ))
  have he : (∑ k ∈ Finset.univ.erase j.succ, f k) =
      f 0 + ∑ k ∈ Finset.univ.erase j, f k.succ := by
    rw [Finset.sum_erase_eq_sub (Finset.mem_univ _), Fin.sum_univ_succ,
      Finset.sum_erase_eq_sub (Finset.mem_univ _)]
    ring
  change 52 * ∑ k ∈ Finset.univ.erase j.succ, f k ≤ f j.succ
  change (∑ k ∈ Finset.univ.erase j, f k.succ) ≤ 1 / 52 at hoff
  rw [he, show f 0 = 1 by simp [f, rawScore],
    show f j.succ = Real.exp 36 by simp [f, rawScore, hj]]
  linarith only [hoff, exp_four_lower,
    Real.exp_le_exp.mpr (show (4 : ℝ) ≤ 36 by norm_num)]

/-- The same competitor bound holds at the sentinel when an address is missing. -/
theorem fixed_mass_miss {n : ℕ} (p : ℤ × ℤ) (pos : Fin n → ℤ × ℤ)
    (hinj : Function.Injective pos) (hmiss : ∀ j, pos j ≠ p) :
    52 * ∑ k ∈ Finset.univ.erase 0, Real.exp (36 * (rawScore p pos k : ℝ)) ≤
      Real.exp (36 * (rawScore p pos 0 : ℝ)) := by
  have hoff := off_grid_mass_bound p pos hinj Finset.univ (fun j _ => hmiss j)
  set f := fun k : Fin (n + 1) => Real.exp (36 * (rawScore p pos k : ℝ))
  change 52 * ∑ k ∈ Finset.univ.erase 0, f k ≤ f 0
  rw [Finset.sum_erase_eq_sub (Finset.mem_univ _), Fin.sum_univ_succ,
    show f 0 = 1 by simp [f, rawScore]]
  have hoff' : (∑ k : Fin n, f k.succ) ≤ (1 : ℝ) / 52 := hoff
  linarith only [hoff']

private lemma fixed_winner {α : Type*} [DecidableEq α] {n : ℕ} (p : ℤ × ℤ)
    (pos : Fin n → ℤ × ℤ) (value : Fin n → α) (blank a : α) (w : Fin (n + 1))
    (hm : 3 * ∑ j ∈ Finset.univ.erase w, Real.exp (36 * (rawScore p pos j : ℝ)) ≤
      Real.exp (36 * (rawScore p pos w : ℝ))) :
    fixedSymbolBit p pos value blank a = if Fin.cases blank value w = a then 1 else 0 := by
  have h := softmax_retrieve_bit_of_mass w (fun j => 36 * (rawScore p pos j : ℝ))
    (fun j => if Fin.cases blank value j = a then (1 : Fin 2) else 0) hm
  simpa only [fixedSymbolBit, fixed_dot_score, apply_ite Fin.val, Nat.cast_ite, Fin.val_one,
    Fin.val_zero, Nat.cast_one, Nat.cast_zero] using h

/-- Fixed-gain softmax recovers the symbol at a present grid point. -/
theorem fixedSymbolBit_hit {α : Type*} [DecidableEq α] {n : ℕ} (p : ℤ × ℤ)
    (pos : Fin n → ℤ × ℤ) (value : Fin n → α) (blank a : α)
    (hinj : Function.Injective pos) (j : Fin n) (hj : pos j = p) :
    fixedSymbolBit p pos value blank a = if value j = a then 1 else 0 := by
  have hmass := fixed_mass_hit p pos hinj j hj
  have hwin := (mul_le_mul_of_nonneg_right (by norm_num : (3 : ℝ) ≤ 52)
    (Finset.sum_nonneg fun k _ => (Real.exp_pos (36 * (rawScore p pos k : ℝ))).le)).trans hmass
  rw [fixed_winner p pos value blank a j.succ hwin]
  by_cases hv : value j = a <;> simp [hv]

/-- Fixed-gain softmax returns the default symbol when an injective history omits
the requested grid point. -/
theorem fixedSymbolBit_miss {α : Type*} [DecidableEq α] {n : ℕ} (p : ℤ × ℤ)
    (pos : Fin n → ℤ × ℤ) (value : Fin n → α) (blank a : α) (hinj : Function.Injective pos)
    (hmiss : ∀ j, pos j ≠ p) : fixedSymbolBit p pos value blank a = if blank = a then 1 else 0 := by
  have hmass := fixed_mass_miss p pos hinj hmiss
  have hwin := (mul_le_mul_of_nonneg_right (by norm_num : (3 : ℝ) ≤ 52)
    (Finset.sum_nonneg fun k _ => (Real.exp_pos (36 * (rawScore p pos k : ℝ))).le)).trans hmass
  rw [fixed_winner p pos value blank a 0 hwin]
  by_cases hv : blank = a <;> simp [hv]

end RigorousNN.Autoregressive.GridRetrieval
