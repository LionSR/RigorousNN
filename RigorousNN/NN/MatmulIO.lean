/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
import Mathlib.Algebra.Order.BigOperators.Ring.Finset
import Mathlib.Algebra.Order.Chebyshev
import Mathlib.Data.Fintype.BigOperators
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring

/-!
# The traffic of a matrix product with a small fast memory

The product `S = Q Kᵀ` of `N × d` matrices, computed from its `N² d` elementary products
`Q i c * K j c`, with a fast memory of `M` words.

1. **Schedules** (`ProductSchedule`): which entries of `Q`, `K` and which partial sums of `S` are in
   fast memory after each access.
2. **Loomis–Whitney** (`card_triples_sq_le`): at most `√(a b s)` elementary products can be formed
   from `a` entries of `Q`, `b` entries of `K` and `s` entries of `S`.
3. **The lower bound** (`ProductSchedule.card_le`): `(N² d)² ≤ (T / M + 1)² (2 M)³` for `T`
   accesses, that is `T ≥ N² d / (2 √2 √M) - M` up to rounding.
4. **Consequence for attention** (`not_product_traffic_le`): `T = O(N d + N²)` is impossible for all
   `M ∈ [d, N d]`. Dao et al., Theorem 2, state this order for standard attention, which writes
   `S` to slow memory. It is correct for `d² ≤ M`; see `RigorousNN.NN.StandardAttentionIO`.

The method is that of Irony, Toledo and Tiskin: cut the accesses into segments of length `M`.
-/

open scoped BigOperators

namespace RigorousNN
namespace NN

/-- **Loomis–Whitney inequality** for three coordinate projections of a finite set of triples. -/
theorem card_triples_sq_le {I J C : Type*} [Fintype I] [Fintype J] [Fintype C] [DecidableEq I]
    [DecidableEq J] [DecidableEq C] (a : Finset (I × C)) (b : Finset (J × C))
    (s : Finset (I × J)) :
    (Finset.univ.filter fun t : (I × J) × C =>
      (t.1.1, t.2) ∈ a ∧ (t.1.2, t.2) ∈ b ∧ t.1 ∈ s).card ^ 2 ≤ a.card * b.card * s.card := by
  let α : I → C → ℕ := fun i c => if (i, c) ∈ a then 1 else 0
  let β : J → C → ℕ := fun j c => if (j, c) ∈ b then 1 else 0
  have hα : ∑ i, ∑ c, α i c = a.card := by
    rw [← Fintype.sum_prod_type' α, ← Finset.card_filter]; simp
  have hβ : ∑ j, ∑ c, β j c = b.card := by
    rw [← Fintype.sum_prod_type' β, ← Finset.card_filter]; simp
  have h1 : (Finset.univ.filter fun t : (I × J) × C =>
      (t.1.1, t.2) ∈ a ∧ (t.1.2, t.2) ∈ b ∧ t.1 ∈ s).card =
        ∑ x ∈ s, ∑ c, α x.1 c * β x.2 c := by
    rw [Finset.card_filter, Fintype.sum_prod_type, ← Finset.sum_subset (Finset.subset_univ s)]
    · refine Finset.sum_congr rfl fun x hx => Finset.sum_congr rfl fun c _ => ?_
      simp only [α, β, hx, and_true, mul_ite, mul_one, mul_zero, ← ite_and]
      exact ite_congr (propext and_comm) (fun _ => rfl) fun _ => rfl
    · intro x _ hx
      simp [hx]
  have h2 : ∀ i j, (∑ c, α i c * β j c) ^ 2 ≤ (∑ c, α i c) * ∑ c, β j c := fun i j => by
    refine (Finset.sum_mul_sq_le_sq_mul_sq _ _ _).trans (le_of_eq ?_)
    congr 1 <;> refine Finset.sum_congr rfl fun c _ => ?_
    · simp only [α]; split_ifs <;> rfl
    · simp only [β]; split_ifs <;> rfl
  rw [h1]
  calc (∑ x ∈ s, ∑ c, α x.1 c * β x.2 c) ^ 2
      ≤ s.card * ∑ x ∈ s, (∑ c, α x.1 c * β x.2 c) ^ 2 := sq_sum_le_card_mul_sum_sq
    _ ≤ s.card * ∑ x : I × J, (∑ c, α x.1 c) * ∑ c, β x.2 c :=
        Nat.mul_le_mul_left _ ((Finset.sum_le_sum fun x _ => h2 x.1 x.2).trans
          (Finset.sum_le_sum_of_subset (Finset.subset_univ s)))
    _ = a.card * b.card * s.card := by
        simp only [Fintype.sum_prod_type, ← Finset.mul_sum, ← Finset.sum_mul, hα, hβ]; ring

/-- A computation of `Q Kᵀ` from the elementary products with `T` accesses and a fast memory of `M`
words. The index `t` counts the accesses made. Between two accesses, entries may be deleted from
the fast memory and products formed at no cost; an entry of `Q` or `K` can enter only by an access,
and a partial sum of an entry of the product can leave only by an access, which stores it. -/
structure ProductSchedule (N d M T : ℕ) where
  /-- The entries of `Q` present between accesses `t` and `t + 1`. -/
  q : ℕ → Finset (Fin N × Fin d)
  /-- The entries of `K` present between accesses `t` and `t + 1`. -/
  k : ℕ → Finset (Fin N × Fin d)
  /-- The entries of the product with a partial sum present between accesses `t` and `t + 1`. -/
  s : ℕ → Finset (Fin N × Fin N)
  /-- The size of the fast memory. -/
  size : ∀ t, (q t).card + (k t).card + (s t).card ≤ M
  /-- One word is moved at a time. -/
  access : ∀ t, (q (t + 1) \ q t).card + (k (t + 1) \ k t).card + (s t \ s (t + 1)).card ≤ 1
  /-- Every elementary product is formed in the fast memory and added to its partial sum. -/
  formed : ∀ i j c, ∃ t ≤ T, (i, c) ∈ q t ∧ (j, c) ∈ k t ∧ (i, j) ∈ s t

namespace ProductSchedule

variable {N d M T : ℕ}

/-- The entries present at some time in `[t, t + n]`, for one of the three matrices. -/
private def seen {α : Type*} [DecidableEq α] (f : ℕ → Finset α) (t n : ℕ) : Finset α :=
  (Finset.range (n + 1)).biUnion fun j => f (t + j)

private lemma seen_succ {α : Type*} [DecidableEq α] (f : ℕ → Finset α) (t n : ℕ) :
    seen f t (n + 1) = f (t + n + 1) ∪ seen f t n := by
  rw [seen, Finset.range_add_one, Finset.biUnion_insert]; rfl

private lemma subset_seen {α : Type*} [DecidableEq α] (f : ℕ → Finset α) (t : ℕ) {j n : ℕ}
    (h : j ≤ n) : f (t + j) ⊆ seen f t n :=
  Finset.subset_biUnion_of_mem (fun j => f (t + j)) (Finset.mem_range.mpr (Nat.lt_succ_of_le h))

/-- Entries that enter one at a time. -/
private lemma card_seen_le_of_enter {α : Type*} [DecidableEq α] {f : ℕ → Finset α}
    (hf : ∀ t, (f (t + 1) \ f t).card ≤ 1) (t n : ℕ) : (seen f t n).card ≤ (f t).card + n := by
  induction n with
  | zero => simp [seen]
  | succ n ih =>
    have hsub : seen f t (n + 1) ⊆ seen f t n ∪ (f (t + n + 1) \ f (t + n)) := by
      intro x hx
      rw [seen_succ, Finset.mem_union] at hx
      by_cases h : x ∈ f (t + n)
      · exact Finset.mem_union_left _ (subset_seen f t le_rfl h)
      · exact hx.elim (fun hx => Finset.mem_union_right _ (Finset.mem_sdiff.mpr ⟨hx, h⟩))
          (Finset.mem_union_left _)
    have := (Finset.card_le_card hsub).trans (Finset.card_union_le _ _)
    have := hf (t + n)
    omega

/-- Entries that leave one at a time. -/
private lemma card_seen_le_of_leave {α : Type*} [DecidableEq α] {f : ℕ → Finset α}
    (hf : ∀ t, (f t \ f (t + 1)).card ≤ 1) (t n : ℕ) :
    (seen f t n).card ≤ (f (t + n)).card + n := by
  have key : (seen f t n \ f (t + n)).card ≤ n := by
    induction n with
    | zero => simp [seen]
    | succ n ih =>
      have hsub : seen f t (n + 1) \ f (t + (n + 1)) ⊆
          (seen f t n \ f (t + n)) ∪ (f (t + n) \ f (t + n + 1)) := by
        intro x hx
        rw [seen_succ] at hx
        simp only [Finset.mem_sdiff, Finset.mem_union, ← add_assoc] at hx ⊢
        tauto
      have := (Finset.card_le_card hsub).trans (Finset.card_union_le _ _)
      have := hf (t + n)
      omega
  have := Finset.card_sdiff_add_card (seen f t n) (f (t + n))
  have := Finset.card_le_card (Finset.subset_union_left (s₁ := seen f t n) (s₂ := f (t + n)))
  omega

/-- **The traffic of a matrix product**: `N² d ≤ (T / M + 1) (2 M)^{3/2}`. -/
theorem card_le (σ : ProductSchedule N d M T) (hM : 1 ≤ M) :
    (N ^ 2 * d) ^ 2 ≤ (T / M + 1) ^ 2 * (2 * M) ^ 3 := by
  -- The products formed in the `g`-th segment of `M` accesses.
  let seg : ℕ → Finset ((Fin N × Fin N) × Fin d) := fun g => Finset.univ.filter fun t =>
    (t.1.1, t.2) ∈ seen σ.q (g * M) (M - 1) ∧ (t.1.2, t.2) ∈ seen σ.k (g * M) (M - 1) ∧
      t.1 ∈ seen σ.s (g * M) (M - 1)
  have hseg : ∀ g, (seg g).card ≤ Nat.sqrt ((2 * M) ^ 3) := fun g => by
    rw [Nat.le_sqrt']
    refine (card_triples_sq_le _ _ _).trans ?_
    have hq := card_seen_le_of_enter (f := σ.q) (fun t => by have := σ.access t; omega) (g * M)
      (M - 1)
    have hk := card_seen_le_of_enter (f := σ.k) (fun t => by have := σ.access t; omega) (g * M)
      (M - 1)
    have hs := card_seen_le_of_leave (f := σ.s) (fun t => by have := σ.access t; omega) (g * M)
      (M - 1)
    have h1 := σ.size (g * M)
    have h2 := σ.size (g * M + (M - 1))
    calc _ ≤ (2 * M) * (2 * M) * (2 * M) := by gcongr <;> omega
      _ = (2 * M) ^ 3 := by ring
  have hcover : (Finset.univ : Finset ((Fin N × Fin N) × Fin d)) ⊆
      (Finset.range (T / M + 1)).biUnion seg := by
    rintro ⟨⟨i, j⟩, c⟩ -
    obtain ⟨t, ht, h1, h2, h3⟩ := σ.formed i j c
    refine Finset.mem_biUnion.mpr ⟨t / M, Finset.mem_range.mpr
      (Nat.lt_succ_of_le (Nat.div_le_div_right ht)), Finset.mem_filter.mpr ⟨Finset.mem_univ _, ?_⟩⟩
    have ht' : t = t / M * M + t % M := (Nat.div_add_mod' t M).symm
    have hle : t % M ≤ M - 1 := Nat.le_sub_one_of_lt (Nat.mod_lt _ hM)
    rw [ht'] at h1 h2 h3
    exact ⟨subset_seen _ _ hle h1, subset_seen _ _ hle h2, subset_seen _ _ hle h3⟩
  have hcard : N ^ 2 * d ≤ (T / M + 1) * Nat.sqrt ((2 * M) ^ 3) := by
    have := (Finset.card_le_card hcover).trans
      (Finset.card_biUnion_le_card_mul _ _ _ fun g _ => hseg g)
    simpa [sq] using this
  calc (N ^ 2 * d) ^ 2 ≤ ((T / M + 1) * Nat.sqrt ((2 * M) ^ 3)) ^ 2 := Nat.pow_le_pow_left hcard 2
    _ = (T / M + 1) ^ 2 * Nat.sqrt ((2 * M) ^ 3) ^ 2 := mul_pow _ _ _
    _ ≤ _ := Nat.mul_le_mul_left _ (Nat.sqrt_le' _)

end ProductSchedule

/-- **A matrix product stored in slow memory does not take `O(N d + N²)` accesses for all
`M ∈ [d, N d]`**, not even with a fast memory of `a M` words for a constant `a`. For `M = d` and
`N = d²` the bound `ProductSchedule.card_le` exceeds `C (N d + N²)` for large `d`. -/
theorem not_product_traffic_le (C a : ℕ) (ha : 1 ≤ a) :
    ¬ ∀ N d M : ℕ, 1 ≤ d → d ≤ M → M ≤ N * d →
      ∃ T, Nonempty (ProductSchedule N d (a * M) T) ∧ T ≤ C * (N * d + N ^ 2) := by
  intro h
  set K := (2 * C + 1) ^ 2 * (8 * a ^ 3) with hK
  set d := K + 1 with hd
  have hd1 : 1 ≤ d := Nat.le_add_left _ _
  obtain ⟨T, ⟨σ⟩, hT⟩ := h (d ^ 2) d d hd1 le_rfl (Nat.le_mul_of_pos_left d (by positivity))
  have had : 1 ≤ a * d := Nat.mul_pos ha hd1
  have hbound := σ.card_le had
  have h1 : T / (a * d) ≤ 2 * C * d ^ 3 := by
    refine (Nat.div_le_div_left (Nat.le_mul_of_pos_left d ha) hd1).trans ?_
    refine Nat.div_le_of_le_mul (hT.trans ?_)
    calc C * (d ^ 2 * d + (d ^ 2) ^ 2) ≤ C * (d ^ 2 * d * d + (d ^ 2) ^ 2) := by
          gcongr; exact Nat.le_mul_of_pos_right _ hd1
      _ = d * (2 * C * d ^ 3) := by ring
  have h2 : T / (a * d) + 1 ≤ (2 * C + 1) * d ^ 3 := by
    have : 1 ≤ d ^ 3 := Nat.one_le_pow _ _ hd1
    calc _ ≤ 2 * C * d ^ 3 + d ^ 3 := Nat.add_le_add h1 this
      _ = _ := by ring
  have h3 : d ^ 9 * d ≤ d ^ 9 * K := by
    calc d ^ 9 * d = ((d ^ 2) ^ 2 * d) ^ 2 := by ring
      _ ≤ _ := hbound
      _ ≤ ((2 * C + 1) * d ^ 3) ^ 2 * (2 * (a * d)) ^ 3 := by gcongr
      _ = d ^ 9 * K := by rw [hK]; ring
  have := Nat.le_of_mul_le_mul_left h3 (by positivity)
  omega

end NN
end RigorousNN
