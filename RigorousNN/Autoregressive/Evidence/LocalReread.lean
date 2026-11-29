/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
module

public import RigorousNN.Autoregressive.Evidence.LinearReread
public import Mathlib.Algebra.BigOperators.Ring.Finset

/-!
# Structured query families after arbitrary finite prefill

For a collection of binary parity queries, suppose the sum of every nonempty
collection of masks has more nonzero coordinates than their aggregate read
budget. Then every fixed choice of adaptive query trees has uniformly
distributed joint errors over a uniform binary input. Exact recovery from an
arbitrary cache requires one bit per independent query. In particular this
applies to disjoint intervals longer than the read budget.
-/

@[expose] public section

namespace RigorousNN.Autoregressive.LocalReread

open scoped BigOperators
open LinearReread

variable {I J : Type*} [Fintype I]

/-- Binary masks whose every nonempty sum has more nonzero sites than the
total adaptive read budget of the summands. -/
def Separated (q : J → I → ZMod 2) (r : ℕ) : Prop :=
  ∀ js : Finset J, js.Nonempty →
    js.card * r < (Finset.univ.filter (fun i => (∑ j ∈ js, q j i) ≠ 0)).card

private def phase (z : ZMod 2) : ℤ := if z = 0 then 1 else -1

private theorem phase_add (a b : ZMod 2) : phase (a + b) = phase a * phase b := by
  revert a b
  decide

private theorem phase_add_one (z : ZMod 2) : phase (z + 1) = -phase z := by
  revert z
  decide

private theorem phase_sum {α : Type*} (t : Finset α) (f : α → ZMod 2) :
    phase (∑ i ∈ t, f i) = ∏ i ∈ t, phase (f i) := by
  classical
  induction t using Finset.induction_on with
  | empty => rfl
  | insert a s ha ih => simp [ha, phase_add, ih]

private theorem joint_cancellation [DecidableEq I] (q : J → I → ZMod 2) (r : ℕ) (h : Separated q r)
    (t : J → Tree I (ZMod 2) (ZMod 2) r) (d : J → ZMod 2) (js : Finset J) (hne : js.Nonempty) :
    (∑ x : I → ZMod 2, ∏ j ∈ js, phase (q j ⬝ᵥ x - (t j).eval x - d j)) = 0 := by
  classical
  let support := Finset.univ.filter fun i => (∑ j ∈ js, q j i) ≠ 0
  let B := {u : Finset I // u.card ≤ js.card * r}
  have hw (u : B) : ∃ i ∈ support, i ∉ u.val :=
    Finset.exists_mem_notMem_of_card_lt_card (u.property.trans_lt (h js hne))
  choose pos hmem hmiss using hw
  let visited (x : I → ZMod 2) : B := ⟨js.biUnion fun j => (t j).seen x, by
    calc
      _ ≤ ∑ j ∈ js, ((t j).seen x).card := Finset.card_biUnion_le
      _ ≤ ∑ _j ∈ js, r := Finset.sum_le_sum fun j _ => (t j).card_seen_le x
      _ = _ := by simp⟩
  let flip (x : I → ZMod 2) := x + Pi.single (pos (visited x)) 1
  have branch (x : I → ZMod 2) (j : J) (hj : j ∈ js) :
      (t j).eval x = (t j).eval (flip x) ∧ (t j).seen x = (t j).seen (flip x) := by
    apply Tree.agree_on_seen
    intro i hi
    have hn : i ≠ pos (visited x) := by
      intro he
      apply hmiss (visited x)
      exact Finset.mem_biUnion.mpr ⟨j, hj, he ▸ hi⟩
    simp [flip, Pi.single_eq_of_ne hn]
  have hvisited (x) : visited (flip x) = visited x :=
    Subtype.ext (Finset.biUnion_congr rfl (fun j hj => (branch x j hj).2.symm))
  have invol (x : I → ZMod 2) : flip (flip x) = x := by
    change (x + _) + Pi.single (pos (visited (flip x))) 1 = x
    rw [hvisited, add_assoc, ZModModule.add_self, add_zero]
  have coefficient (x : I → ZMod 2) : (∑ j ∈ js, q j (pos (visited x))) = 1 := by
    have hn := (Finset.mem_filter.mp (hmem (visited x))).2
    have one_of_nonzero : ∀ z : ZMod 2, z ≠ 0 → z = 1 := by decide
    exact one_of_nonzero _ hn
  let error (x : I → ZMod 2) := ∑ j ∈ js, (q j ⬝ᵥ x - (t j).eval x - d j)
  have transform (x : I → ZMod 2) : error (flip x) = error x + 1 := by
    calc
      _ = ∑ j ∈ js, ((q j ⬝ᵥ x - (t j).eval x - d j) + q j (pos (visited x))) := by
        apply Finset.sum_congr rfl
        intro j hj
        rw [← (branch x j hj).1, show q j ⬝ᵥ flip x =
          q j ⬝ᵥ x + q j (pos (visited x)) from by simp [flip]]
        abel
      _ = _ := by rw [Finset.sum_add_distrib, coefficient]
  let e : (I → ZMod 2) ≃ (I → ZMod 2) := ⟨flip, flip, invol, invol⟩
  have alternate (x : I → ZMod 2) : phase (error (e x)) = -phase (error x) := by
    change phase (error (flip x)) = _
    rw [transform, phase_add_one]
  have zero := e.sum_comp (fun x => phase (error x))
  simp only [alternate, Finset.sum_neg_distrib] at zero
  simp_rw [← phase_sum]
  change ∑ x, phase (error x) = 0
  omega

/-- For any fixed choice of query trees and prescribed error vector, exactly a
`2^(-|J|)` fraction of inputs realizes that vector. The conclusion permits
nonlinear decoders and read addresses depending on earlier raw replies. -/
theorem fixed_state_pattern_card [DecidableEq I] [Fintype J] (q : J → I → ZMod 2) (r : ℕ)
    (h : Separated q r) (t : J → Tree I (ZMod 2) (ZMod 2) r) (d : J → ZMod 2) :
    2 ^ Fintype.card J * (Finset.univ.filter (fun x : I → ZMod 2 =>
      ∀ j, q j ⬝ᵥ x - (t j).eval x = d j)).card = Fintype.card (I → ZMod 2) := by
  classical
  let good (x : I → ZMod 2) := ∀ j, q j ⬝ᵥ x - (t j).eval x = d j
  let err (x : I → ZMod 2) (j : J) := phase (q j ⬝ᵥ x - (t j).eval x - d j)
  have indicator (x : I → ZMod 2) :
      ∏ j, (1 + err x j) = if good x then (2 : ℤ) ^ Fintype.card J else 0 := by
    by_cases hx : good x
    · have one (j : J) : err x j = 1 := by simp [err, hx j, phase]
      simp [hx, one]
    · obtain ⟨j, hj⟩ := not_forall.mp hx
      have neg : err x j = -1 := by simp [err, phase, sub_ne_zero.mpr hj]
      rw [ite_eq_right hx]
      exact Finset.prod_eq_zero (Finset.mem_univ j) (by simp [neg])
  have expand :
      (∑ x : I → ZMod 2, ∏ j, (1 + err x j)) = Fintype.card (I → ZMod 2) := by
    simp_rw [Finset.prod_one_add]
    rw [Finset.sum_comm, Finset.sum_eq_single (∅ : Finset J)]
    · simp
    · intro js _ hne
      exact joint_cancellation q r h t d js (Finset.nonempty_iff_ne_empty.mpr hne)
    · simp
  simp_rw [indicator] at expand
  have weighted :
      (∑ x : I → ZMod 2, if good x then (2 : ℤ) ^ Fintype.card J else 0) =
        (2 : ℤ) ^ Fintype.card J * (Finset.univ.filter good).card := by
    rw [← Finset.sum_filter]
    simp [mul_comm]
  rw [weighted] at expand
  exact_mod_cast expand

/-- Any deterministic prefill serving all separated queries exactly has at
least two cache states per independent bit, even with adaptive raw rereads.
No algebraic or computational hypothesis is imposed on the prefill. -/
theorem exact_state_lower_bound {S : Type*} [Fintype S] [Fintype J]
    (q : J → I → ZMod 2) (r : ℕ) (h : Separated q r)
    (encode : (I → ZMod 2) → S) (t : S → J → Tree I (ZMod 2) (ZMod 2) r)
    (hcorrect : ∀ x j, (t (encode x) j).eval x = q j ⬝ᵥ x) :
    2 ^ Fintype.card J ≤ Fintype.card S := by
  classical
  let G (s : S) := Finset.univ.filter fun x : I → ZMod 2 => ∀ j, q j ⬝ᵥ x - (t s j).eval x = 0
  have cover : (Finset.univ : Finset (I → ZMod 2)) ⊆ Finset.univ.biUnion G := by
    intro x _
    apply Finset.mem_biUnion.mpr
    exact ⟨encode x, Finset.mem_univ _, Finset.mem_filter.mpr
      ⟨Finset.mem_univ _, fun j => by rw [hcorrect, sub_self]⟩⟩
  have covered : Fintype.card (I → ZMod 2) ≤ ∑ s, (G s).card :=
    Finset.card_univ (α := I → ZMod 2) ▸
      (Finset.card_le_card cover).trans Finset.card_biUnion_le
  have each (s : S) : 2 ^ Fintype.card J * (G s).card = Fintype.card (I → ZMod 2) :=
    fixed_state_pattern_card q r h (t s) (fun _ => 0)
  have total := Nat.mul_le_mul_left (2 ^ Fintype.card J) covered
  rw [Finset.mul_sum] at total
  simp only [each, Finset.sum_const, Finset.card_univ, nsmul_eq_mul] at total
  exact Nat.le_of_mul_le_mul_right total Fintype.card_pos

/-- The mask for one block of a rectangular binary table. Under row-major
layout the block is a contiguous interval. -/
def blockMask {K : Type*} [DecidableEq J] (j : J) (p : J × K) : ZMod 2 :=
  if p.1 = j then 1 else 0

/-- Disjoint blocks longer than the read budget satisfy the separation
criterion. The proof counts a whole block for each selected query. -/
theorem separated_blockMask {K : Type*} [Fintype J] [DecidableEq J] [Fintype K]
    {r : ℕ} (hr : r < Fintype.card K) :
    Separated (blockMask (J := J) (K := K)) r := by
  classical
  intro js hjs
  have support : (Finset.univ.filter fun p : J × K =>
      (∑ j ∈ js, blockMask j p) ≠ 0) = js ×ˢ Finset.univ := by
    ext p
    by_cases hp : p.1 ∈ js <;> simp [blockMask, hp]
  rw [support, Finset.card_product, Finset.card_univ]
  exact Nat.mul_lt_mul_of_pos_left hr (Finset.card_pos.mpr hjs)

/-- Answering arbitrary queries for the parity of disjoint blocks requires
one cache bit per block whenever fewer cells than its length may be reread. -/
theorem disjoint_block_state_lower_bound {K S : Type*} [Fintype J] [DecidableEq J]
    [Fintype K] [Fintype S] {r : ℕ} (hr : r < Fintype.card K)
    (encode : (J × K → ZMod 2) → S)
    (t : S → J → Tree (J × K) (ZMod 2) (ZMod 2) r)
    (hcorrect : ∀ x j, (t (encode x) j).eval x = blockMask j ⬝ᵥ x) :
    2 ^ Fintype.card J ≤ Fintype.card S :=
  exact_state_lower_bound _ r (separated_blockMask hr) encode t hcorrect

end RigorousNN.Autoregressive.LocalReread
