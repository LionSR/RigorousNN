/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
module

public import Mathlib.Algebra.Order.BigOperators.Group.Finset
public import Mathlib.Data.Fintype.BigOperators
public import Mathlib.Data.Fintype.Powerset

/-!
# Memory required for indexed retrieval

A model reads a binary prefix, retains a state, then receives an index. Its
whole answer table for that prefix therefore factors through the retained
state. We count the prefixes on which at most `r` of its index answers are
wrong. The bound applies regardless of how the state is computed, including
position-dependent, nonlinear, or rounded updates.
-/

@[expose] public section

namespace RigorousNN.Autoregressive.Retrieval

open Finset
open scoped BigOperators

/-- Positions where two binary answer tables differ. -/
def errorMask {n : ℕ} (x y : Fin n → Bool) : Finset (Fin n) :=
  univ.filter fun i => x i ≠ y i

/-- Number of binary error patterns of weight at most `r` on `n` positions. -/
def ballVolume (n r : ℕ) : ℕ := ∑ k : Fin (r + 1), n.choose k

/-- Prefixes for which the retained state permits at most `r` wrong index answers. -/
def goodPrefixes {State : Type*} {n : ℕ} (encode : (Fin n → Bool) → State)
    (answer : State → Fin n → Bool) (r : ℕ) : Finset (Fin n → Bool) :=
  univ.filter fun x => (errorMask x (answer (encode x))).card ≤ r

/-- The prediction and its binary error mask uniquely determine the true prefix. -/
lemma eq_of_errorMask_eq {n : ℕ} {x y a : Fin n → Bool}
    (h : errorMask x a = errorMask y a) : x = y := by
  funext i
  have hm : i ∈ errorMask x a ↔ i ∈ errorMask y a := by rw [h]
  simp [errorMask] at hm
  cases hx : x i <;> cases hy : y i <;> cases ha : a i <;> simp_all

/-- A decoder with `s` states is within `r` wrong answers on at most
`s * ∑ k ≤ r, n.choose k` binary prefixes. -/
theorem goodPrefixes_card_le {State : Type*} [Fintype State] {n : ℕ}
    (encode : (Fin n → Bool) → State) (answer : State → Fin n → Bool) (r : ℕ) :
    (goodPrefixes encode answer r).card ≤ Fintype.card State * ballVolume n r := by
  classical
  let Mask := (k : Fin (r + 1)) × {s : Finset (Fin n) // s.card = k.val}
  let pack (x : goodPrefixes encode answer r) : State × Mask := by
    let s := errorMask x.val (answer (encode x.val))
    have hs : s.card ≤ r := (mem_filter.mp x.property).2
    exact ⟨encode x.val, ⟨⟨s.card, Nat.lt_succ_of_le hs⟩, ⟨s, rfl⟩⟩⟩
  have hinj : Function.Injective pack := by
    intro x y h
    have hstate : encode x.val = encode y.val := congrArg Prod.fst h
    have herr : errorMask x.val (answer (encode x.val)) =
        errorMask y.val (answer (encode y.val)) :=
      congrArg (fun p : State × Mask => (p.2.2).val) h
    rw [hstate] at herr
    exact Subtype.ext (eq_of_errorMask_eq herr)
  simpa [Mask, ballVolume, Fintype.card_sigma, Fintype.card_prod] using
    Fintype.card_le_of_injective pack hinj

/-- Worst-case covering bound. In particular, zero errors requires `2^n` states. -/
theorem covering_bound {State : Type*} [Fintype State] {n r : ℕ}
    (encode : (Fin n → Bool) → State) (answer : State → Fin n → Bool)
    (correct : ∀ x, (errorMask x (answer (encode x))).card ≤ r) :
    2 ^ n ≤ Fintype.card State * ballVolume n r := by
  have hall : goodPrefixes encode answer r = univ :=
    eq_univ_of_forall fun x => mem_filter.mpr ⟨mem_univ _, correct x⟩
  simpa [hall, Fintype.card_pi_const] using goodPrefixes_card_le encode answer r

/-- Total wrong answers on uniformly enumerated prefix/query pairs. Each radius
contributes a lower bound on the number of prefixes outside that radius. -/
theorem total_errors_lower_bound {State : Type*} [Fintype State] {n : ℕ}
    (encode : (Fin n → Bool) → State) (answer : State → Fin n → Bool) :
    ∑ r ∈ range n, (2 ^ n - Fintype.card State * ballVolume n r) ≤
      ∑ x, (errorMask x (answer (encode x))).card := by
  let errors (x : Fin n → Bool) := (errorMask x (answer (encode x))).card
  have tail (r : ℕ) : 2 ^ n - Fintype.card State * ballVolume n r ≤
      (univ.filter fun x => r < errors x).card := by
    have htot := card_filter_add_card_filter_not (s := (univ : Finset (Fin n → Bool)))
      (fun x => errors x ≤ r)
    simp only [not_le, card_univ, Fintype.card_pi_const, Fintype.card_bool] at htot
    have hbound := goodPrefixes_card_le encode answer r
    change (univ.filter fun x => errors x ≤ r).card ≤ _ at hbound
    omega
  have layers (x : Fin n → Bool) : ∑ r ∈ range n, (if r < errors x then 1 else 0) =
      errors x := by
    have hle : errors x ≤ n := (card_le_card (filter_subset _ _)).trans_eq (by simp)
    have hfilter : (range n).filter (· < errors x) = range (errors x) := by
      ext r
      simp only [mem_filter, mem_range]
      omega
    rw [← card_filter, hfilter, card_range]
  calc
    _ ≤ ∑ r ∈ range n, (univ.filter fun x => r < errors x).card :=
      sum_le_sum fun r _ => tail r
    _ = ∑ x, ∑ r ∈ range n, if r < errors x then 1 else 0 := by
      simp_rw [card_filter]
      rw [sum_comm]
    _ = _ := sum_congr rfl fun x _ => layers x

/-- If every query can be answered after reading the prefix, then the retained
state has at least as many possibilities as the prefix itself, for any finite alphabet. -/
theorem exact_states {State A : Type*} [Fintype State] [Fintype A] {n : ℕ}
    (encode : (Fin n → A) → State) (answer : State → Fin n → A)
    (correct : ∀ x i, answer (encode x) i = x i) :
    Fintype.card A ^ n ≤ Fintype.card State := by
  have hinj : Function.Injective encode := by
    intro x y h
    funext i
    rw [← correct x i, h, correct]
  simpa [Fintype.card_pi_const] using Fintype.card_le_of_injective encode hinj

/-- Cache for normalized linear attention with `d` key features, `v` value
coordinates, and `p` bits per accumulator. Each row stores the `v` entries of
the key-value product sum and one entry of the key sum used for normalization. -/
abbrev NormalizedLinearCache (d v p : ℕ) := Fin d → Fin (v + 1) → Fin (2 ^ p)

/-- A quantized normalized linear-attention cache that answers every index of
every `n`-bit prefix needs at least `n` bits. All persistent state is in `encode x`. -/
theorem normalizedLinearCache_bit_bound {n d v p : ℕ}
    (encode : (Fin n → Bool) → NormalizedLinearCache d v p)
    (answer : NormalizedLinearCache d v p → Fin n → Bool)
    (correct : ∀ x i, answer (encode x) i = x i) : n ≤ p * (v + 1) * d := by
  have h := exact_states encode answer correct
  simp only [NormalizedLinearCache, Fintype.card_pi_const, Fintype.card_fin, Fintype.card_bool,
    ← Nat.pow_mul] at h
  exact (Nat.pow_le_pow_iff_right (by decide : 1 < 2)).mp h

end RigorousNN.Autoregressive.Retrieval
