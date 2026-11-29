/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
module

public import Mathlib.Algebra.Polynomial.Roots
public import Mathlib.Algebra.Polynomial.BigOperators
public import Mathlib.Data.Fintype.EquivFin
public import Mathlib.Data.Finset.Prod
public import Mathlib.Algebra.Order.Archimedean.Real.Basic
public import Mathlib.Order.Filter.AtTopBot.Archimedean
public import Mathlib.Order.Filter.Finite

/-!
# A scalar projection separating any finite Euclidean dataset

Use the moment-curve direction with integer coordinates `1,t,t²,…`.
For every pair of different sample vectors the forbidden parameter values
are the roots of a nonzero polynomial. Thus every sufficiently large natural
parameter works, including for the empty family or in dimension zero.
-/

@[expose] public section

namespace RigorousNN.FNN

open Finset Filter Polynomial

private noncomputable def coordinatePoly {d : ℕ} (u : Fin d → ℝ) : ℝ[X] :=
  ∑ j, monomial j.val (u j)

private theorem coordinatePoly_coeff {d : ℕ} (u : Fin d → ℝ) (j : Fin d) :
    (coordinatePoly u).coeff j.val = u j := by
  simp [coordinatePoly, finsetSum_coeff, coeff_monomial, Fin.val_eq_val]

private theorem coordinatePoly_injective (d : ℕ) :
    Function.Injective (@coordinatePoly d) := by
  intro u v h
  funext j
  rw [← coordinatePoly_coeff u j, h, coordinatePoly_coeff]

private theorem coordinatePoly_eval {d : ℕ} (u : Fin d → ℝ) (t : ℕ) :
    (coordinatePoly u).eval (t : ℝ) = ∑ j, (t : ℝ) ^ j.val * u j := by
  simp [coordinatePoly, eval_finsetSum, eval_monomial, mul_comm]

/-- Every sufficiently large integer on the moment curve gives a scalar linear
functional that separates all points of a finite sample at once. -/
theorem eventually_separating_projection {ι : Type*} [Finite ι] {d : ℕ}
    (x : ι ↪ (Fin d → ℝ)) :
    ∀ᶠ t : ℕ in atTop, Function.Injective (fun i => ∑ j, (t : ℝ) ^ j.val * x i j) := by
  let P := {ij : ι × ι // ij.1 ≠ ij.2}
  have good (p : P) : ∀ᶠ t : ℕ in atTop,
      (coordinatePoly (x p.1.1)).eval (t : ℝ) ≠ (coordinatePoly (x p.1.2)).eval (t : ℝ) := by
    have hpoly : coordinatePoly (x p.1.1) - coordinatePoly (x p.1.2) ≠ 0 :=
      sub_ne_zero.mpr ((coordinatePoly_injective d).ne (x.injective.ne p.2))
    have ht := (tendsto_natCast_atTop_atTop (R := ℝ)).mono_right atTop_le_cofinite
    simpa [eval_sub, sub_ne_zero] using
      ht.eventually (eventually_eval_ne_zero_cofinite hpoly)
  filter_upwards [eventually_all.mpr good] with t ht
  intro i j h
  by_contra hn
  exact ht ⟨(i,j),hn⟩ (by simpa only [coordinatePoly_eval] using h)

/-- Among the first `1 + (d−1) * choose(N,2)` integer moment directions,
one separates all `N` samples, regardless of their values or spacings. -/
theorem exists_small_separating_parameter {ι : Type*} [Fintype ι] {d : ℕ}
    (x : ι ↪ (Fin d → ℝ)) :
    ∃ t ≤ (Fintype.card ι).choose 2 * (d - 1),
      Function.Injective (fun i => ∑ j, (t : ℝ) ^ j.val * x i j) := by
  classical
  let : LinearOrder ι := LinearOrder.lift' (Fintype.equivFin ι) (Fintype.equivFin ι).injective
  let pairs := (univ ×ˢ univ : Finset (ι × ι)).filter (fun p => p.1 < p.2)
  let p (e : ι × ι) := coordinatePoly (x e.1) - coordinatePoly (x e.2)
  let bad := pairs.biUnion fun e => (p e).roots.toFinset
  let B := (Fintype.card ι).choose 2 * (d-1)
  have hdeg (u : Fin d → ℝ) : (coordinatePoly u).natDegree ≤ d-1 :=
    natDegree_sum_le_of_forall_le _ _ (fun j _ => (natDegree_monomial_le _).trans (by omega))
  have bad_card : bad.card ≤ B := by
    calc
      _ ≤ ∑ e ∈ pairs, (p e).roots.toFinset.card := card_biUnion_le
      _ ≤ ∑ _ ∈ pairs, (d-1) := by
        refine sum_le_sum fun e _ => ?_
        exact ((p e).roots.toFinset_card_le.trans
          (card_roots' (p e))).trans ((natDegree_sub_le ..).trans (max_le (hdeg _) (hdeg _)))
      _ = _ := by
        have hpair : pairs.card = (Fintype.card ι).choose 2 :=
          (card_product_filter_lt (s := (univ : Finset ι))).trans (by simp)
        simp [hpair,B]
  let candidates := (range (B+1)).image (fun n : ℕ => (n : ℝ))
  have hcard : candidates.card = B+1 := by
    rw [show candidates = _ from rfl, card_image_of_injective _ Nat.cast_injective, card_range]
  obtain ⟨z,hz,hgood⟩ := exists_mem_notMem_of_card_lt_card (bad_card.trans_lt
    (show B < candidates.card by omega))
  obtain ⟨t,ht,rfl⟩ := mem_image.mp hz
  refine ⟨t, by simpa [B] using ht, ?_⟩
  have hsep (i j : ι) (hij : i < j) :
      (coordinatePoly (x i)).eval (t : ℝ) ≠ (coordinatePoly (x j)).eval (t : ℝ) := by
    intro he
    apply hgood
    refine mem_biUnion.mpr ⟨(i,j), by simp [pairs,hij], ?_⟩
    apply Multiset.mem_toFinset.mpr
    have hn : p (i,j) ≠ 0 :=
      sub_ne_zero.mpr ((coordinatePoly_injective d).ne (x.injective.ne hij.ne))
    exact (mem_roots hn).mpr (by simp [p, IsRoot, he])
  intro i j he
  rcases lt_trichotomy i j with hij | heq | hji
  · exact False.elim (hsep i j hij (by simpa only [coordinatePoly_eval] using he))
  · exact heq
  · exact False.elim (hsep j i hji (by simpa only [coordinatePoly_eval] using he.symm))

/-- A fixed scalar linear functional separates a finite family of real
vectors of any dimension. -/
theorem exists_separating_projection {ι : Type*} [Finite ι] {d : ℕ} (x : ι ↪ (Fin d → ℝ)) :
    ∃ w : Fin d → ℝ, Function.Injective (fun i => ∑ j, w j * x i j) := by
  obtain ⟨t,ht⟩ := (eventually_separating_projection x).exists
  exact ⟨fun j => (t : ℝ) ^ j.val, ht⟩

end RigorousNN.FNN
