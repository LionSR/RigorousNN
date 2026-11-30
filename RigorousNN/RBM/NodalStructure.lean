/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
import Mathlib.Algebra.Order.Chebyshev
import Mathlib.Analysis.Real.Sqrt
import Mathlib.Data.Fintype.BigOperators
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Positivity
import RigorousNN.RBM.Entanglement

/-!
# Nodal structure of restricted Boltzmann machine states

The amplitude of a complex restricted Boltzmann machine factorizes as
`exp (a · v) * ∏ j, (1 + exp (θ j v))`. It vanishes at `v` exactly when one
hidden unit satisfies `exp (θ j v) = -1`. Split the visible units into two
groups, `v = (x, y)`. Because `θ j` is affine, `exp (θ j (x, y)) = α j x * β j y`,
so the zero set of hidden unit `j` is

`{(x, y) | α j x = -(β j y)⁻¹}`,

a set defined by *equality of two labels*: a disjoint union of rectangles
whose row sets are pairwise disjoint and whose column sets are pairwise
disjoint. The node set of an RBM with `m` hidden units is a union of `m` such
equality sets.

Equality sets correlate weakly with every sign matrix whose rows are
orthogonal (Lindsey's lemma followed by the Cauchy--Schwarz inequality over
the labels). Consequently a wavefunction whose nodes are exactly the `+1`
entries of a Hadamard-type sign matrix needs exponentially many hidden units,
regardless of the magnitude or precision of the complex weights.

## Main results

* `rectangle_sum_sq_le` — Lindsey's lemma for a real matrix with orthogonal rows.
* `abs_equalitySet_sum_le` — an equality set has signed mass at most
  `√(κ |X| |Y|)`.
* `card_pos_le_of_equalityCover` — covering the `+1` entries by `m` equality sets.
* `BinaryRBM.eval_eq_zero_iff`, `BinaryRBM.exp_theta_joinConfig` — the nodal
  structure of an RBM across an arbitrary bipartition.
* `rbm_nodes_card_le` — the resulting bound on the nodes of any RBM.
* `rankTwo_eq_zero_iff`, `rankTwoProduct_nodes_card_le` — the same structure and
  bound for every product of factors of matrix rank at most two.
* `rbm_superposition_hidden_lower_bound` — the superposition
  `|+⟩^{2L} - |ψ_L⟩`, where `ψ_L = volumeLawRBM L` uses `L` hidden units and
  `|+⟩^{2L}` uses none, forces `2 ^ L ≤ 4 * m ^ 2` in every RBM with the same
  node set; `rbm_superposition_not_rbm` states it for proportional amplitudes.
-/

open scoped BigOperators
open Finset

namespace RigorousNN
namespace RBM

/-! ### Equality sets and sign matrices with orthogonal rows -/

section Abstract

variable {X Y : Type*} [Fintype X] [Fintype Y]

omit [Fintype X] in
/-- **Lindsey's lemma.** If the rows of `H` are pairwise orthogonal with common
squared norm `κ`, the sum of `H` over a rectangle `A × B` is at most
`√(κ |A| |B|)` in absolute value. -/
theorem rectangle_sum_sq_le {H : X → Y → ℝ} {κ : ℝ}
    (hdiag : ∀ x, ∑ y, H x y * H x y = κ)
    (hoff : ∀ x x', x ≠ x' → ∑ y, H x y * H x' y = 0)
    (A : Finset X) (B : Finset Y) :
    (∑ x ∈ A, ∑ y ∈ B, H x y) ^ 2 ≤ κ * A.card * B.card := by
  classical
  have h1 : ∑ y, (∑ x ∈ A, H x y) ^ 2 = κ * A.card := by
    calc ∑ y, (∑ x ∈ A, H x y) ^ 2
        = ∑ y, ∑ x ∈ A, ∑ x' ∈ A, H x y * H x' y := by
          refine Finset.sum_congr rfl fun y _ => ?_
          rw [sq, Finset.sum_mul_sum]
      _ = ∑ x ∈ A, ∑ x' ∈ A, ∑ y, H x y * H x' y := by
          rw [Finset.sum_comm]
          exact Finset.sum_congr rfl fun x _ => Finset.sum_comm
      _ = ∑ x ∈ A, ∑ x' ∈ A, if x = x' then κ else 0 := by
          refine Finset.sum_congr rfl fun x _ => Finset.sum_congr rfl fun x' _ => ?_
          by_cases h : x = x'
          · subst h
            simp [hdiag]
          · simp [h, hoff x x' h]
      _ = κ * A.card := by
          rw [Finset.sum_congr rfl fun x hx => Finset.sum_ite_eq A x fun _ => κ]
          simp [mul_comm]
  calc (∑ x ∈ A, ∑ y ∈ B, H x y) ^ 2
      = (∑ y ∈ B, ∑ x ∈ A, H x y) ^ 2 := by rw [Finset.sum_comm]
    _ ≤ B.card * ∑ y ∈ B, (∑ x ∈ A, H x y) ^ 2 := sq_sum_le_card_mul_sum_sq
    _ ≤ B.card * ∑ y, (∑ x ∈ A, H x y) ^ 2 :=
        mul_le_mul_of_nonneg_left
          (Finset.sum_le_sum_of_subset_of_nonneg (Finset.subset_univ B)
            fun y _ _ => sq_nonneg (∑ x ∈ A, H x y)) (Nat.cast_nonneg _)
    _ = κ * A.card * B.card := by rw [h1]; ring

/-- **Equality sets have small signed mass.** For label maps `f : X → Λ` and
`g : Y → Λ`, the sum of a row-orthogonal matrix over `{(x, y) | f x = g y}` is
at most `√(κ |X| |Y|)` in absolute value. -/
theorem abs_equalitySet_sum_le {Λ : Type*} {H : X → Y → ℝ} {κ : ℝ}
    (hdiag : ∀ x, ∑ y, H x y * H x y = κ)
    (hoff : ∀ x x', x ≠ x' → ∑ y, H x y * H x' y = 0)
    (f : X → Λ) (g : Y → Λ) :
    |∑ x, ∑ y, (open Classical in if f x = g y then H x y else 0)| ≤
      Real.sqrt (κ * Fintype.card X * Fintype.card Y) := by
  classical
  by_cases hX : IsEmpty X
  · simp
  have hκ : 0 ≤ κ := by
    obtain ⟨x⟩ := not_isEmpty_iff.mp hX
    rw [← hdiag x]
    exact Finset.sum_nonneg fun y _ => mul_self_nonneg _
  set T : Finset Λ := Finset.univ.image f ∪ Finset.univ.image g with hT
  set a : Λ → ℝ := fun l => ((Finset.univ.filter fun x => f x = l).card : ℝ) with ha
  set b : Λ → ℝ := fun l => ((Finset.univ.filter fun y => g y = l).card : ℝ) with hb
  have hfT : ∀ x ∈ (Finset.univ : Finset X), f x ∈ T := fun x _ =>
    Finset.mem_union_left _ (Finset.mem_image_of_mem f (Finset.mem_univ x))
  have hgT : ∀ y ∈ (Finset.univ : Finset Y), g y ∈ T := fun y _ =>
    Finset.mem_union_right _ (Finset.mem_image_of_mem g (Finset.mem_univ y))
  have hsplit : ∑ x, ∑ y, (if f x = g y then H x y else 0) =
      ∑ l ∈ T, ∑ x ∈ Finset.univ.filter (fun x => f x = l),
        ∑ y ∈ Finset.univ.filter (fun y => g y = l), H x y := by
    rw [← Finset.sum_fiberwise_of_maps_to hfT]
    refine Finset.sum_congr rfl fun l _ => Finset.sum_congr rfl fun x hx => ?_
    have hxl : f x = l := (Finset.mem_filter.mp hx).2
    rw [Finset.sum_filter]
    refine Finset.sum_congr rfl fun y _ => ?_
    simp [hxl, eq_comm]
  have hterm : ∀ l ∈ T,
      |∑ x ∈ Finset.univ.filter (fun x => f x = l),
        ∑ y ∈ Finset.univ.filter (fun y => g y = l), H x y| ≤
      Real.sqrt κ * (Real.sqrt (a l) * Real.sqrt (b l)) := by
    intro l _
    have h := rectangle_sum_sq_le hdiag hoff (Finset.univ.filter fun x => f x = l)
      (Finset.univ.filter fun y => g y = l)
    have h' := Real.abs_le_sqrt h
    rwa [mul_assoc, Real.sqrt_mul hκ, Real.sqrt_mul (Nat.cast_nonneg _)] at h'
  have hsa : ∑ l ∈ T, a l = Fintype.card X := by
    rw [ha, ← Nat.cast_sum, ← Finset.card_eq_sum_card_fiberwise hfT, Finset.card_univ]
  have hsb : ∑ l ∈ T, b l = Fintype.card Y := by
    rw [hb, ← Nat.cast_sum, ← Finset.card_eq_sum_card_fiberwise hgT, Finset.card_univ]
  calc |∑ x, ∑ y, (if f x = g y then H x y else 0)|
      ≤ ∑ l ∈ T, |∑ x ∈ Finset.univ.filter (fun x => f x = l),
          ∑ y ∈ Finset.univ.filter (fun y => g y = l), H x y| := by
        rw [hsplit]
        exact Finset.abs_sum_le_sum_abs _ _
    _ ≤ ∑ l ∈ T, Real.sqrt κ * (Real.sqrt (a l) * Real.sqrt (b l)) :=
        Finset.sum_le_sum hterm
    _ = Real.sqrt κ * ∑ l ∈ T, Real.sqrt (a l) * Real.sqrt (b l) := by
        rw [Finset.mul_sum]
    _ ≤ Real.sqrt κ * (Real.sqrt (∑ l ∈ T, a l) * Real.sqrt (∑ l ∈ T, b l)) := by
        gcongr
        exact Real.sum_sqrt_mul_sqrt_le T (fun l => Nat.cast_nonneg _)
          (fun l => Nat.cast_nonneg _)
    _ = Real.sqrt (κ * Fintype.card X * Fintype.card Y) := by
        rw [hsa, hsb, mul_assoc, Real.sqrt_mul hκ, Real.sqrt_mul (Nat.cast_nonneg _)]

/-- **Covering the `+1` entries of a sign matrix by equality sets.** Let `H` be
a `±1` matrix with orthogonal rows of squared norm `κ`. If every `+1` entry
lies in one of finitely many equality sets `{(x, y) | f j x = g j y}`, `j : ι`,
then the number of `+1` entries is at most `|ι|` times `√(κ |X| |Y|)` plus the
number of `-1` entries met by the cover. -/
theorem card_pos_le_of_equalityCover {Λ ι : Type*} [Fintype ι] {H : X → Y → ℝ} {κ : ℝ}
    (hdiag : ∀ x, ∑ y, H x y * H x y = κ)
    (hoff : ∀ x x', x ≠ x' → ∑ y, H x y * H x' y = 0)
    (hsign : ∀ x y, H x y = 1 ∨ H x y = -1)
    (f : ι → X → Λ) (g : ι → Y → Λ)
    (hcover : ∀ x y, H x y = 1 → ∃ j, f j x = g j y) :
    (open Classical in
      (((Finset.univ : Finset (X × Y)).filter fun p => H p.1 p.2 = 1).card : ℝ)) ≤
      Fintype.card ι * (Real.sqrt (κ * Fintype.card X * Fintype.card Y) +
        (open Classical in
          (((Finset.univ : Finset (X × Y)).filter
            fun p => H p.1 p.2 = -1 ∧ ∃ j, f j p.1 = g j p.2).card : ℝ))) := by
  classical
  set P : Finset (X × Y) := Finset.univ.filter fun p => H p.1 p.2 = 1 with hP
  set N : Finset (X × Y) :=
    Finset.univ.filter fun p => H p.1 p.2 = -1 ∧ ∃ j, f j p.1 = g j p.2 with hN
  set Ep : ι → Finset (X × Y) := fun j =>
    Finset.univ.filter fun p => H p.1 p.2 = 1 ∧ f j p.1 = g j p.2 with hEp
  set En : ι → Finset (X × Y) := fun j =>
    Finset.univ.filter fun p => H p.1 p.2 = -1 ∧ f j p.1 = g j p.2 with hEn
  have hsub : P ⊆ Finset.univ.biUnion Ep := by
    intro p hp
    have hp1 : H p.1 p.2 = 1 := (Finset.mem_filter.mp hp).2
    obtain ⟨j, hj⟩ := hcover p.1 p.2 hp1
    exact Finset.mem_biUnion.mpr ⟨j, Finset.mem_univ j,
      Finset.mem_filter.mpr ⟨Finset.mem_univ p, hp1, hj⟩⟩
  have hcardP : (P.card : ℝ) ≤ ∑ j, ((Ep j).card : ℝ) := by
    have h := (Finset.card_le_card hsub).trans Finset.card_biUnion_le
    exact_mod_cast h
  have hEnN : ∀ j, ((En j).card : ℝ) ≤ N.card := by
    intro j
    have : En j ⊆ N := by
      intro p hp
      obtain ⟨_, h1, h2⟩ := Finset.mem_filter.mp hp
      exact Finset.mem_filter.mpr ⟨Finset.mem_univ p, h1, j, h2⟩
    exact_mod_cast Finset.card_le_card this
  have hdiff : ∀ j, ((Ep j).card : ℝ) - (En j).card =
      ∑ x, ∑ y, (if f j x = g j y then H x y else 0) := by
    intro j
    rw [← Fintype.sum_prod_type' (f := fun x y => if f j x = g j y then H x y else 0)]
    simp only [hEp, hEn, Finset.card_filter, Nat.cast_sum]
    rw [← Finset.sum_sub_distrib]
    refine Finset.sum_congr rfl fun p _ => ?_
    by_cases hfg : f j p.1 = g j p.2
    · rcases hsign p.1 p.2 with h | h <;> simp [hfg, h] <;> norm_num
    · simp [hfg]
  have hEpj : ∀ j, ((Ep j).card : ℝ) ≤
      Real.sqrt (κ * Fintype.card X * Fintype.card Y) + N.card := by
    intro j
    have h1 := (le_abs_self _).trans (abs_equalitySet_sum_le hdiag hoff (f j) (g j))
    rw [← hdiff j] at h1
    linarith [hEnN j]
  calc (P.card : ℝ) ≤ ∑ j, ((Ep j).card : ℝ) := hcardP
    _ ≤ ∑ _j : ι, (Real.sqrt (κ * Fintype.card X * Fintype.card Y) + N.card) :=
        Finset.sum_le_sum fun j _ => hEpj j
    _ = Fintype.card ι * (Real.sqrt (κ * Fintype.card X * Fintype.card Y) + N.card) := by
        rw [Finset.sum_const, Finset.card_univ, nsmul_eq_mul]

/-- If one row of a `±1` matrix with orthogonal rows is constantly `+1`, at
least half of all entries equal `+1`. -/
theorem half_card_le_card_pos {H : X → Y → ℝ} {κ : ℝ}
    (hdiag : ∀ x, ∑ y, H x y * H x y = κ)
    (hoff : ∀ x x', x ≠ x' → ∑ y, H x y * H x' y = 0)
    (hsign : ∀ x y, H x y = 1 ∨ H x y = -1)
    (x₀ : X) (hx₀ : ∀ y, H x₀ y = 1) :
    (Fintype.card X * Fintype.card Y : ℝ) ≤
      2 * (open Classical in
        (((Finset.univ : Finset (X × Y)).filter fun p => H p.1 p.2 = 1).card : ℝ)) := by
  classical
  have hκ : 0 ≤ κ := by
    rw [← hdiag x₀]
    exact Finset.sum_nonneg fun y _ => mul_self_nonneg _
  have hsum : ∑ x, ∑ y, H x y = κ := by
    rw [Finset.sum_eq_single x₀]
    · rw [← hdiag x₀]
      exact Finset.sum_congr rfl fun y _ => by rw [hx₀ y, mul_one]
    · intro x _ hx
      rw [← hoff x x₀ hx]
      exact Finset.sum_congr rfl fun y _ => by rw [hx₀ y, mul_one]
    · intro h
      exact absurd (Finset.mem_univ x₀) h
  have hcount : ∑ x, ∑ y, H x y =
      2 * (((Finset.univ : Finset (X × Y)).filter fun p => H p.1 p.2 = 1).card : ℝ) -
        Fintype.card X * Fintype.card Y := by
    rw [← Fintype.sum_prod_type' (f := fun x y => H x y)]
    have hcard : (Fintype.card X * Fintype.card Y : ℝ) = ∑ _p : X × Y, (1 : ℝ) := by
      simp [Fintype.card_prod]
    rw [hcard, Finset.card_filter, Nat.cast_sum, Finset.mul_sum, ← Finset.sum_sub_distrib]
    refine Finset.sum_congr rfl fun p _ => ?_
    rcases hsign p.1 p.2 with h | h <;> simp [h] <;> norm_num
  linarith

/-! ### Products of rank-two factors -/

/-- Row labels of the three equality sets covering the zeros of a rank-two
matrix `a x * b y + c x * d y`: vanishing rows, vanishing columns, and
projective orthogonality. -/
noncomputable def rankTwoLeft (a c : X → ℂ) (t : Fin 3) (x : X) : Option ℂ :=
  open Classical in
  if t = 0 then (if a x = 0 ∧ c x = 0 then none else some 0)
  else if t = 1 then none
  else (if c x = 0 then none else some (a x / c x))

/-- Column labels of the three equality sets covering the zeros of a rank-two
matrix `a x * b y + c x * d y`. -/
noncomputable def rankTwoRight (b d : Y → ℂ) (t : Fin 3) (y : Y) : Option ℂ :=
  open Classical in
  if t = 0 then none
  else if t = 1 then (if b y = 0 ∧ d y = 0 then none else some 0)
  else (if b y = 0 then none else some (-(d y) / b y))

omit [Fintype X] [Fintype Y] in
/-- **Zeros of a rank-two matrix.** The entry `a x * b y + c x * d y` vanishes
exactly when the labels of one of three equality sets coincide. On the
projective line orthogonality is equality, which fails from rank three on. -/
theorem rankTwo_eq_zero_iff (a c : X → ℂ) (b d : Y → ℂ) (x : X) (y : Y) :
    a x * b y + c x * d y = 0 ↔ ∃ t : Fin 3, rankTwoLeft a c t x = rankTwoRight b d t y := by
  classical
  constructor
  · intro h
    by_cases hx : a x = 0 ∧ c x = 0
    · exact ⟨0, by simp [rankTwoLeft, rankTwoRight, hx]⟩
    by_cases hy : b y = 0 ∧ d y = 0
    · exact ⟨1, by simp [rankTwoLeft, rankTwoRight, hy]⟩
    refine ⟨2, ?_⟩
    by_cases hc : c x = 0
    · have ha : a x ≠ 0 := fun ha => hx ⟨ha, hc⟩
      have hb : b y = 0 := by
        rw [hc, zero_mul, add_zero] at h
        exact (mul_eq_zero.mp h).resolve_left ha
      simp [rankTwoLeft, rankTwoRight, hc, hb]
    · by_cases hb : b y = 0
      · have hd : d y = 0 := by
          rw [hb, mul_zero, zero_add] at h
          exact (mul_eq_zero.mp h).resolve_left hc
        exact absurd ⟨hb, hd⟩ hy
      · have hq : a x / c x = -(d y) / b y := by
          rw [div_eq_div_iff hc hb]
          linear_combination h
        simp [rankTwoLeft, rankTwoRight, hc, hb, hq]
  · rintro ⟨t, ht⟩
    fin_cases t
    · have hx : a x = 0 ∧ c x = 0 := by
        by_contra hx
        simp [rankTwoLeft, rankTwoRight, hx] at ht
      rw [hx.1, hx.2]
      ring
    · have hy : b y = 0 ∧ d y = 0 := by
        by_contra hy
        simp [rankTwoLeft, rankTwoRight, hy] at ht
      rw [hy.1, hy.2]
      ring
    · by_cases hc : c x = 0 <;> by_cases hb : b y = 0
      · rw [hc, hb]
        ring
      · simp [rankTwoLeft, rankTwoRight, hc, hb] at ht
      · simp [rankTwoLeft, rankTwoRight, hc, hb] at ht
      · have hq : a x / c x = -(d y) / b y := by
          simpa [rankTwoLeft, rankTwoRight, hc, hb] using ht
        rw [div_eq_div_iff hc hb] at hq
        linear_combination hq

/-- **Node count for products of rank-two factors.** Let `ψ` vanish exactly
where one of `M` factors of matrix rank at most two vanishes, as for restricted
Boltzmann machines, Jastrow and pair-correlator factors crossing the cut, and
bond-dimension-two strings. If `ψ` vanishes on every `+1` entry of a `±1`
matrix `H` with orthogonal rows of squared norm `κ`, the number of `+1` entries
is at most `3 M` times `√(κ |X| |Y|)` plus the number of `-1` entries where `ψ`
vanishes. -/
theorem rankTwoProduct_nodes_card_le {M : ℕ} {H : X → Y → ℝ} {κ : ℝ}
    (hdiag : ∀ x, ∑ y, H x y * H x y = κ)
    (hoff : ∀ x x', x ≠ x' → ∑ y, H x y * H x' y = 0)
    (hsign : ∀ x y, H x y = 1 ∨ H x y = -1)
    (a c : Fin M → X → ℂ) (b d : Fin M → Y → ℂ) (ψ : X → Y → ℂ)
    (hψ : ∀ x y, ψ x y = 0 ↔ ∃ j, a j x * b j y + c j x * d j y = 0)
    (hzero : ∀ x y, H x y = 1 → ψ x y = 0) :
    (open Classical in
      (((Finset.univ : Finset (X × Y)).filter fun p => H p.1 p.2 = 1).card : ℝ)) ≤
      3 * M * (Real.sqrt (κ * Fintype.card X * Fintype.card Y) +
        (open Classical in
          (((Finset.univ : Finset (X × Y)).filter
            fun p => H p.1 p.2 = -1 ∧ ψ p.1 p.2 = 0).card : ℝ))) := by
  classical
  have hiff : ∀ x y, ψ x y = 0 ↔ ∃ jt : Fin M × Fin 3,
      rankTwoLeft (a jt.1) (c jt.1) jt.2 x = rankTwoRight (b jt.1) (d jt.1) jt.2 y := by
    intro x y
    rw [hψ]
    constructor
    · rintro ⟨j, hj⟩
      obtain ⟨t, ht⟩ := (rankTwo_eq_zero_iff (a j) (c j) (b j) (d j) x y).mp hj
      exact ⟨(j, t), ht⟩
    · rintro ⟨⟨j, t⟩, ht⟩
      exact ⟨j, (rankTwo_eq_zero_iff (a j) (c j) (b j) (d j) x y).mpr ⟨t, ht⟩⟩
  have h := card_pos_le_of_equalityCover hdiag hoff hsign
    (fun jt : Fin M × Fin 3 => rankTwoLeft (a jt.1) (c jt.1) jt.2)
    (fun jt : Fin M × Fin 3 => rankTwoRight (b jt.1) (d jt.1) jt.2)
    (fun x y hxy => (hiff x y).mp (hzero x y hxy))
  have hcard : (Fintype.card (Fin M × Fin 3) : ℝ) = 3 * M := by
    simp [Fintype.card_prod, mul_comm]
  simpa only [← hiff, hcard] using h

end Abstract

/-! ### Nodes of a restricted Boltzmann machine -/

/-- An RBM amplitude vanishes exactly when one hidden unit has
`exp (θ j v) = -1`. -/
theorem BinaryRBM.eval_eq_zero_iff {n m : ℕ} (rbm : BinaryRBM n m) (v : Fin n → Fin 2) :
    rbm.eval v = 0 ↔ ∃ j, Complex.exp (rbm.theta v j) = -1 := by
  rw [BinaryRBM.eval_eq_prod, mul_eq_zero, Finset.prod_eq_zero_iff]
  constructor
  · rintro (h | ⟨j, _, hj⟩)
    · exact absurd h (Complex.exp_ne_zero _)
    · exact ⟨j, eq_neg_of_add_eq_zero_right hj⟩
  · rintro ⟨j, hj⟩
    exact Or.inr ⟨j, Finset.mem_univ j, by rw [hj]; ring⟩

/-- Row label of hidden unit `j` across the cut `(S, Sᶜ)`. -/
noncomputable def BinaryRBM.leftLabel {n m : ℕ} (rbm : BinaryRBM n m) (S : Finset (Fin n))
    (j : Fin m) (vA : ↥S → Fin 2) : ℂ :=
  Complex.exp (rbm.hidBias j + ∑ i : ↥S, rbm.weights j i * bitVal (vA i))

/-- Column label of hidden unit `j` across the cut `(S, Sᶜ)`. -/
noncomputable def BinaryRBM.rightLabel {n m : ℕ} (rbm : BinaryRBM n m) (S : Finset (Fin n))
    (j : Fin m) (vB : ↥Sᶜ → Fin 2) : ℂ :=
  -(Complex.exp (∑ i : ↥Sᶜ, rbm.weights j i * bitVal (vB i)))⁻¹

/-- Across any bipartition the exponential of a hidden-unit angle is a product
of a function of the left configuration and a function of the right one. -/
theorem BinaryRBM.exp_theta_joinConfig {n m : ℕ} (rbm : BinaryRBM n m) (S : Finset (Fin n))
    (j : Fin m) (vA : ↥S → Fin 2) (vB : ↥Sᶜ → Fin 2) :
    Complex.exp (rbm.theta (joinConfig S vA vB) j) =
      Complex.exp (rbm.hidBias j + ∑ i : ↥S, rbm.weights j i * bitVal (vA i)) *
        Complex.exp (∑ i : ↥Sᶜ, rbm.weights j i * bitVal (vB i)) := by
  rw [← Complex.exp_add]
  congr 1
  unfold BinaryRBM.theta
  rw [add_assoc]
  congr 1
  rw [← Finset.sum_add_sum_compl S, ← Finset.sum_coe_sort S, ← Finset.sum_coe_sort Sᶜ]
  congr 1
  · refine Finset.sum_congr rfl fun i _ => ?_
    simp [joinConfig, i.2]
  · refine Finset.sum_congr rfl fun i _ => ?_
    have hi : (i : Fin n) ∉ S := Finset.mem_compl.mp i.2
    simp [joinConfig, hi]

/-- **Nodal structure of an RBM across a cut.** The amplitude at `(vA, vB)`
vanishes exactly when the row label and the column label of some hidden unit
coincide. -/
theorem BinaryRBM.eval_joinConfig_eq_zero_iff {n m : ℕ} (rbm : BinaryRBM n m)
    (S : Finset (Fin n)) (vA : ↥S → Fin 2) (vB : ↥Sᶜ → Fin 2) :
    rbm.eval (joinConfig S vA vB) = 0 ↔
      ∃ j, rbm.leftLabel S j vA = rbm.rightLabel S j vB := by
  rw [BinaryRBM.eval_eq_zero_iff]
  refine exists_congr fun j => ?_
  rw [BinaryRBM.exp_theta_joinConfig, BinaryRBM.leftLabel, BinaryRBM.rightLabel]
  have hβ : Complex.exp (∑ i : ↥Sᶜ, rbm.weights j i * bitVal (vB i)) ≠ 0 :=
    Complex.exp_ne_zero _
  constructor
  · intro h
    rw [← mul_one (Complex.exp (rbm.hidBias j + _)), ← mul_inv_cancel₀ hβ, ← mul_assoc, h]
    ring
  · intro h
    rw [h, neg_mul, inv_mul_cancel₀ hβ]

/-- **Node count of an RBM against a Hadamard-type sign pattern.** Let `H` be a
`±1` matrix on the configurations of a bipartition `(S, Sᶜ)` with orthogonal
rows of squared norm `κ`. If an RBM with `m` hidden units vanishes on every
`+1` entry, then the number of `+1` entries is at most `m` times
`√(κ 2^|S| 2^|Sᶜ|)` plus the number of `-1` entries where it also vanishes. -/
theorem rbm_nodes_card_le {n m : ℕ} (rbm : BinaryRBM n m) (S : Finset (Fin n))
    {H : (↥S → Fin 2) → (↥Sᶜ → Fin 2) → ℝ} {κ : ℝ}
    (hdiag : ∀ x, ∑ y, H x y * H x y = κ)
    (hoff : ∀ x x', x ≠ x' → ∑ y, H x y * H x' y = 0)
    (hsign : ∀ x y, H x y = 1 ∨ H x y = -1)
    (hzero : ∀ x y, H x y = 1 → rbm.eval (joinConfig S x y) = 0) :
    (open Classical in
      (((Finset.univ : Finset ((↥S → Fin 2) × (↥Sᶜ → Fin 2))).filter
        fun p => H p.1 p.2 = 1).card : ℝ)) ≤
      m * (Real.sqrt (κ * Fintype.card (↥S → Fin 2) * Fintype.card (↥Sᶜ → Fin 2)) +
        (open Classical in
          (((Finset.univ : Finset ((↥S → Fin 2) × (↥Sᶜ → Fin 2))).filter
            fun p => H p.1 p.2 = -1 ∧ rbm.eval (joinConfig S p.1 p.2) = 0).card : ℝ))) := by
  classical
  have h := card_pos_le_of_equalityCover hdiag hoff hsign
    (fun j => rbm.leftLabel S j) (fun j => rbm.rightLabel S j)
    (fun x y hxy => (rbm.eval_joinConfig_eq_zero_iff S x y).mp (hzero x y hxy))
  simpa only [← BinaryRBM.eval_joinConfig_eq_zero_iff, Fintype.card_fin] using h

/-! ### A superposition of two small RBM states with exponential hidden-unit cost -/

/-- The real sign `(-1)^(∑ r, x_r y_r)` of the paired controlled-`Z` state across
the half-chain cut. -/
noncomputable def pairSign (L : ℕ) (x : ↥(leftHalf L) → Fin 2)
    (y : ↥(leftHalf L)ᶜ → Fin 2) : ℝ :=
  (-1 : ℝ) ^ (∑ r : Fin L, (x (leftHalfEquiv L r) : ℕ) * (y (rightHalfEquiv L r) : ℕ))

lemma pairSign_eq_or (L : ℕ) (x : ↥(leftHalf L) → Fin 2) (y : ↥(leftHalf L)ᶜ → Fin 2) :
    pairSign L x y = 1 ∨ pairSign L x y = -1 :=
  neg_one_pow_eq_or ℝ _

/-- The amplitudes of `volumeLawRBM L` across the half-chain cut are the real
signs `pairSign L`. -/
lemma volumeLawRBM_eval_joinConfig (L : ℕ) (x : ↥(leftHalf L) → Fin 2)
    (y : ↥(leftHalf L)ᶜ → Fin 2) :
    (volumeLawRBM L).eval (joinConfig (leftHalf L) x y) = ((pairSign L x y : ℝ) : ℂ) := by
  rw [volumeLawRBM_eval, pairSign]
  push_cast
  congr 1
  refine Finset.sum_congr rfl fun r _ => ?_
  have hL : (⟨r.val, by omega⟩ : Fin (2 * L)) ∈ leftHalf L :=
    Finset.mem_filter.mpr ⟨Finset.mem_univ _, r.isLt⟩
  have hR : (⟨L + r.val, by omega⟩ : Fin (2 * L)) ∉ leftHalf L := by simp [leftHalf]
  simp only [joinConfig, hL, hR, ↓reduceDIte]
  rfl

/-- Walsh--Hadamard orthogonality of the rows of `pairSign L`. -/
lemma pairSign_row_inner (L : ℕ) (x x' : ↥(leftHalf L) → Fin 2) :
    ∑ y, pairSign L x y * pairSign L x' y = if x = x' then (2 : ℝ) ^ L else 0 := by
  have h := congrFun (congrFun (volumeLawRBM_bipartition_mul_conjTranspose L) x) x'
  simp only [Matrix.mul_apply, Matrix.conjTranspose_apply, bipartitionMatrix,
    volumeLawRBM_eval_joinConfig, Matrix.smul_apply, Matrix.one_apply, smul_eq_mul,
    Complex.star_def, Complex.conj_ofReal] at h
  have h2 : ((∑ y, pairSign L x y * pairSign L x' y : ℝ) : ℂ) =
      ((if x = x' then (2 : ℝ) ^ L else 0 : ℝ) : ℂ) := by
    push_cast
    rw [h]
    split_ifs <;> simp
  exact_mod_cast h2

/-- The left half of the chain has `2 ^ L` configurations. -/
lemma card_leftHalf_config (L : ℕ) :
    Fintype.card (↥(leftHalf L) → Fin 2) = 2 ^ L := by
  rw [Fintype.card_fun, Fintype.card_fin, ← Fintype.card_congr (leftHalfEquiv L),
    Fintype.card_fin]

/-- The right half of the chain has `2 ^ L` configurations. -/
lemma card_rightHalf_config (L : ℕ) :
    Fintype.card (↥(leftHalf L)ᶜ → Fin 2) = 2 ^ L := by
  rw [Fintype.card_fun, Fintype.card_fin, ← Fintype.card_congr (rightHalfEquiv L),
    Fintype.card_fin]

/-- Arithmetic shared by the lower bounds: a cover of size `q` forces
`2 ^ L ≤ 4 q ^ 2`. -/
private lemma two_pow_le_of_cover {L : ℕ} {q P : ℝ}
    (h1 : P ≤ q * Real.sqrt ((2 : ℝ) ^ L * (2 : ℝ) ^ L * (2 : ℝ) ^ L))
    (h2 : (2 : ℝ) ^ L * (2 : ℝ) ^ L ≤ 2 * P) : (2 : ℝ) ^ L ≤ 4 * q ^ 2 := by
  set t : ℝ := (2 : ℝ) ^ L with ht
  have htpos : 0 < t := by positivity
  have h3 : t * t ≤ 2 * (q * Real.sqrt (t * t * t)) := h2.trans (by linarith)
  have hsq : Real.sqrt (t * t * t) ^ 2 = t * t * t := Real.sq_sqrt (by positivity)
  have h4 : (t * t) ^ 2 ≤ (2 * (q * Real.sqrt (t * t * t))) ^ 2 :=
    pow_le_pow_left₀ (by positivity) h3 2
  have h5 : t * t * t * t ≤ t * t * t * (4 * q ^ 2) := by
    calc t * t * t * t = (t * t) ^ 2 := by ring
      _ ≤ (2 * (q * Real.sqrt (t * t * t))) ^ 2 := h4
      _ = 4 * q ^ 2 * Real.sqrt (t * t * t) ^ 2 := by ring
      _ = t * t * t * (4 * q ^ 2) := by rw [hsq]; ring
  exact le_of_mul_le_mul_left h5 (by positivity)

/-- Node data of a wavefunction vanishing exactly where `ψ_L = 1`: it vanishes
on the `+1` entries of `pairSign L`, on no `-1` entry, and at least half of the
entries are `+1`. -/
private lemma superposition_node_data {L : ℕ} (ψ : (Fin (2 * L) → Fin 2) → ℂ)
    (hnode : ∀ v, ψ v = 0 ↔ (volumeLawRBM L).eval v = 1) :
    (∀ x, ∑ y, pairSign L x y * pairSign L x y = (2 : ℝ) ^ L) ∧
    (∀ x x', x ≠ x' → ∑ y, pairSign L x y * pairSign L x' y = 0) ∧
    (∀ x y, pairSign L x y = 1 → ψ (joinConfig (leftHalf L) x y) = 0) ∧
    (open Classical in
      ((Finset.univ : Finset ((↥(leftHalf L) → Fin 2) × (↥(leftHalf L)ᶜ → Fin 2))).filter
        fun p => pairSign L p.1 p.2 = -1 ∧ ψ (joinConfig (leftHalf L) p.1 p.2) = 0) = ∅) ∧
    ((2 : ℝ) ^ L * (2 : ℝ) ^ L ≤ 2 * (open Classical in
      (((Finset.univ : Finset ((↥(leftHalf L) → Fin 2) × (↥(leftHalf L)ᶜ → Fin 2))).filter
        fun p => pairSign L p.1 p.2 = 1).card : ℝ))) := by
  classical
  have hdiag : ∀ x, ∑ y, pairSign L x y * pairSign L x y = (2 : ℝ) ^ L := fun x => by
    rw [pairSign_row_inner, ite_eq_left rfl]
  have hoff : ∀ x x', x ≠ x' → ∑ y, pairSign L x y * pairSign L x' y = 0 := fun x x' h => by
    rw [pairSign_row_inner, ite_eq_right h]
  have hone : ∀ x y, (volumeLawRBM L).eval (joinConfig (leftHalf L) x y) = 1 ↔
      pairSign L x y = 1 := by
    intro x y
    rw [volumeLawRBM_eval_joinConfig]
    exact_mod_cast Iff.rfl
  refine ⟨hdiag, hoff, fun x y h => (hnode _).mpr ((hone x y).mpr h), ?_, ?_⟩
  · refine Finset.filter_eq_empty_iff.mpr fun p _ hp => ?_
    have h1 : pairSign L p.1 p.2 = 1 := (hone p.1 p.2).mp ((hnode _).mp hp.2)
    rw [h1] at hp
    norm_num at hp
  · have h2 := half_card_le_card_pos hdiag hoff (pairSign_eq_or L) (fun _ => 0)
      (fun y => by simp [pairSign])
    rw [card_leftHalf_config, card_rightHalf_config] at h2
    push_cast at h2
    exact h2

/-- **Exponential hidden-unit lower bound for a superposition.** Let
`ψ_L = volumeLawRBM L` be the product of `L` controlled-`Z` pairs on `2L`
qubits, an RBM state with `L` hidden units. Any RBM whose nodes are exactly
the configurations with `ψ_L v = 1`, in particular any RBM proportional to the
superposition `|+⟩^{2L} - |ψ_L⟩`, has `m` hidden units with `2 ^ L ≤ 4 * m ^ 2`.
The complex weights are unrestricted. -/
theorem rbm_superposition_hidden_lower_bound {L m : ℕ} (rbm : BinaryRBM (2 * L) m)
    (hnode : ∀ v, rbm.eval v = 0 ↔ (volumeLawRBM L).eval v = 1) :
    2 ^ L ≤ 4 * m ^ 2 := by
  classical
  obtain ⟨hdiag, hoff, hzero, hempty, h2⟩ := superposition_node_data rbm.eval hnode
  have h1 := rbm_nodes_card_le rbm (leftHalf L) hdiag hoff (pairSign_eq_or L) hzero
  rw [hempty, Finset.card_empty, Nat.cast_zero, add_zero, card_leftHalf_config,
    card_rightHalf_config] at h1
  push_cast at h1
  have h6 := two_pow_le_of_cover h1 h2
  exact_mod_cast h6

/-- **The same bound for every product of rank-two factors.** Let `ψ` vanish
exactly where one of `M` factors `a j x * b j y + c j x * d j y` vanishes
across the half-chain cut, and let its nodes be the configurations with
`ψ_L v = 1`. Then `2 ^ L ≤ 36 * M ^ 2`. The hypothesis covers RBM hidden units,
two-site Jastrow or correlator factors, and bond-dimension-two strings crossing
the cut once. -/
theorem rankTwoProduct_superposition_lower_bound {L M : ℕ}
    (a c : Fin M → (↥(leftHalf L) → Fin 2) → ℂ) (b d : Fin M → (↥(leftHalf L)ᶜ → Fin 2) → ℂ)
    (ψ : (Fin (2 * L) → Fin 2) → ℂ)
    (hψ : ∀ x y, ψ (joinConfig (leftHalf L) x y) = 0 ↔
      ∃ j, a j x * b j y + c j x * d j y = 0)
    (hnode : ∀ v, ψ v = 0 ↔ (volumeLawRBM L).eval v = 1) :
    2 ^ L ≤ 36 * M ^ 2 := by
  classical
  obtain ⟨hdiag, hoff, hzero, hempty, h2⟩ := superposition_node_data ψ hnode
  have h1 := rankTwoProduct_nodes_card_le hdiag hoff (pairSign_eq_or L) a c b d
    (fun x y => ψ (joinConfig (leftHalf L) x y)) hψ hzero
  rw [hempty, Finset.card_empty, Nat.cast_zero, add_zero, card_leftHalf_config,
    card_rightHalf_config] at h1
  push_cast at h1
  have h6 := two_pow_le_of_cover (q := 3 * M) h1 h2
  have h7 : (2 : ℝ) ^ L ≤ 36 * (M : ℝ) ^ 2 := by nlinarith [h6]
  exact_mod_cast h7

/-- **RBM states are not closed under superposition, exponentially so.** The
state `|+⟩^{2L} - |ψ_L⟩` is a difference of an RBM with no hidden unit and an
RBM with `L` hidden units. No RBM with `4 * m ^ 2 < 2 ^ L` hidden units is
proportional to it. -/
theorem rbm_superposition_not_rbm {L m : ℕ} (hm : 4 * m ^ 2 < 2 ^ L)
    (rbm : BinaryRBM (2 * L) m) (c : ℂ) (hc : c ≠ 0) :
    ∃ v : Fin (2 * L) → Fin 2,
      rbm.eval v ≠ c * ((BinaryRBM.one (2 * L)).eval v - (volumeLawRBM L).eval v) := by
  by_contra h
  push Not at h
  refine absurd (rbm_superposition_hidden_lower_bound rbm fun v => ?_) (not_le.mpr hm)
  rw [h v, BinaryRBM.eval_one, mul_eq_zero, sub_eq_zero]
  constructor
  · rintro (h0 | h0)
    · exact absurd h0 hc
    · exact h0.symm
  · intro h0
    exact Or.inr h0.symm

/-- The same statement for RBMs in the spin encoding with `2 cosh` hidden
factors. -/
theorem spinRBM_superposition_not_rbm {L m : ℕ} (hm : 4 * m ^ 2 < 2 ^ L)
    (rbm : SpinRBM (2 * L) m) (c : ℂ) (hc : c ≠ 0) :
    ∃ v : Fin (2 * L) → Fin 2,
      rbm.eval v ≠ c * ((BinaryRBM.one (2 * L)).eval v - (volumeLawRBM L).eval v) := by
  obtain ⟨v, hv⟩ := rbm_superposition_not_rbm hm (spinToBinary rbm) c hc
  exact ⟨v, by rwa [spinToBinary_eval] at hv⟩

end RBM
end RigorousNN
