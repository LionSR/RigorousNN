/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
import Mathlib.Algebra.BigOperators.Field
import Mathlib.Algebra.BigOperators.Fin
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Analysis.Real.Sqrt
import Mathlib.Data.Fintype.Powerset
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Tauto

/-!
# Born machines versus nonnegative latent-variable models across one cut

Fix a cut of a `2 n`-site binary system and write a configuration as a pair `(a, b)` of
subsets of `Fin n` (the occupied sites on the left and on the right of the cut).  The real
amplitude

`ψ(a, b) = 1 - |a ∩ b|`

has an exact factorization of length `n + 1` across the cut (`bornAmplitude_eq_sum`), so
the Born machine `P = ψ ^ 2` is a tensor-network (matrix-product) Born model of bond
dimension `n + 1` at this cut.  In contrast, every *nonnegative* factorization

`P(a, b) = ∑ k : Fin r, u k a * v k b`, `u, v ≥ 0`,

needs `r ≥ (3 / 2) ^ n` terms (`born_nonneg_factorization_bound`,
`born_nonnegative_separation`).  Such nonnegative factorizations are exactly what a
hidden Markov model, a nonnegative tensor train, or any latent-variable model whose hidden
state at the cut takes `r` values provides, so those models need exponentially many hidden
states where the Born machine needs bond dimension `n + 1`
(`bornProb_latent_bound`, `born_machine_latent_separation`).

The lower bound depends only on the support pattern of `P`: it is positive on disjoint
pairs and vanishes on pairs meeting in exactly one element.  This is the *unique
disjointness* pattern, and the bound is the nonnegative-rank bound of Fiorini, Massar,
Pokutta, Tiwary and de Wolf.  The proof formalized here is the short counting argument of
Kaibel and Weltge:

* `card_disjointPairs_le_two_pow` (rectangle lemma): if no pair of a rectangle `A × B` of
  set families over an `n`-element ground set meets in exactly one element, then the
  rectangle contains at most `2 ^ n` disjoint pairs;
* `card_disjointPairs_univ`: there are `3 ^ n` disjoint pairs in total;
* `three_pow_le_card_mul_two_pow`: the supports of the `r` nonnegative rank-one terms are
  `r` such rectangles covering all disjoint pairs, hence `3 ^ n ≤ r * 2 ^ n`.

## References

* S. Fiorini, S. Massar, S. Pokutta, H. R. Tiwary, R. de Wolf, *Linear vs. semidefinite
  extended formulations: exponential separation and strong lower bounds*, STOC 2012.
* V. Kaibel, S. Weltge, *A short proof that the extension complexity of the correlation
  polytope grows exponentially*, Discrete Comput. Geom. 53 (2015).
* I. Glasser, R. Sweke, N. Pancotti, J. Eisert, J. I. Cirac, *Expressive power of
  tensor-network factorizations for probabilistic modeling*, NeurIPS 2019.
-/

namespace RigorousNN.Autoregressive.BornNonnegative

section Rectangle

variable {α : Type*} [DecidableEq α]

/-- The disjoint pairs `(a, b)` of the rectangle `A × B` of two set families. -/
def disjointPairs (A B : Finset (Finset α)) : Finset (Finset α × Finset α) :=
  (A ×ˢ B).filter fun p => Disjoint p.1 p.2

/-- Membership in `disjointPairs`. -/
theorem mem_disjointPairs {A B : Finset (Finset α)} {p : Finset α × Finset α} :
    p ∈ disjointPairs A B ↔ p.1 ∈ A ∧ p.2 ∈ B ∧ Disjoint p.1 p.2 := by
  simp [disjointPairs, and_assoc]

/-- The members of a set family that avoid the element `e`. -/
def avoid (e : α) (A : Finset (Finset α)) : Finset (Finset α) :=
  A.filter fun a => e ∉ a

/-- The link of `e` in a set family: the members containing `e`, with `e` removed. -/
def link (e : α) (A : Finset (Finset α)) : Finset (Finset α) :=
  (A.filter fun a => e ∈ a).image fun a => a.erase e

/-- Membership in `avoid`. -/
theorem mem_avoid {e : α} {A : Finset (Finset α)} {a : Finset α} :
    a ∈ avoid e A ↔ a ∈ A ∧ e ∉ a := by
  simp [avoid]

/-- Membership in `link`: `a` avoids `e` and `a ∪ {e}` belongs to the family. -/
theorem mem_link {e : α} {A : Finset (Finset α)} {a : Finset α} :
    a ∈ link e A ↔ e ∉ a ∧ insert e a ∈ A := by
  constructor
  · intro h
    obtain ⟨c, hc, rfl⟩ := Finset.mem_image.1 h
    obtain ⟨hcA, hec⟩ := Finset.mem_filter.1 hc
    exact ⟨Finset.notMem_erase e c, by rwa [Finset.insert_erase hec]⟩
  · rintro ⟨hea, ha⟩
    exact Finset.mem_image.2
      ⟨insert e a, Finset.mem_filter.2 ⟨ha, Finset.mem_insert_self e a⟩,
        Finset.erase_insert hea⟩

/-- Disjoint pairs of a rectangle whose left side is a union. -/
theorem disjointPairs_union_left (A A' B : Finset (Finset α)) :
    disjointPairs (A ∪ A') B = disjointPairs A B ∪ disjointPairs A' B := by
  ext p
  simp only [mem_disjointPairs, Finset.mem_union]
  tauto

/-- Disjoint pairs of a rectangle whose right side is a union. -/
theorem disjointPairs_union_right (A B B' : Finset (Finset α)) :
    disjointPairs A (B ∪ B') = disjointPairs A B ∪ disjointPairs A B' := by
  ext p
  simp only [mem_disjointPairs, Finset.mem_union]
  tauto

/-- Splitting the disjoint pairs of `A × B` by membership of `e`: a disjoint pair cannot
contain `e` on both sides, which leaves three sub-rectangles over the ground set without
`e`. -/
theorem card_disjointPairs_le_split (e : α) (A B : Finset (Finset α)) :
    (disjointPairs A B).card ≤ (disjointPairs (avoid e A) (avoid e B)).card
      + (disjointPairs (link e A) (avoid e B)).card
      + (disjointPairs (avoid e A) (link e B)).card := by
  have hsub : disjointPairs A B ⊆ disjointPairs (avoid e A) (avoid e B)
      ∪ (disjointPairs (link e A) (avoid e B)).image (fun p => (insert e p.1, p.2))
      ∪ (disjointPairs (avoid e A) (link e B)).image (fun p => (p.1, insert e p.2)) := by
    rintro ⟨a, b⟩ hp
    obtain ⟨ha, hb, hd⟩ := mem_disjointPairs.1 hp
    simp only at ha hb hd
    simp only [Finset.mem_union, Finset.mem_image, mem_disjointPairs, mem_avoid, mem_link,
      Prod.mk.injEq, Prod.exists]
    by_cases hea : e ∈ a
    · have heb : e ∉ b := Finset.disjoint_left.1 hd hea
      refine Or.inl (Or.inr ⟨a.erase e, b, ⟨⟨Finset.notMem_erase e a, ?_⟩, ⟨hb, heb⟩, ?_⟩,
        Finset.insert_erase hea, rfl⟩)
      · rwa [Finset.insert_erase hea]
      · exact hd.mono_left (Finset.erase_subset e a)
    · by_cases heb : e ∈ b
      · refine Or.inr ⟨a, b.erase e, ⟨⟨ha, hea⟩, ⟨Finset.notMem_erase e b, ?_⟩, ?_⟩,
          rfl, Finset.insert_erase heb⟩
        · rwa [Finset.insert_erase heb]
        · exact hd.mono_right (Finset.erase_subset e b)
      · exact Or.inl (Or.inl ⟨⟨ha, hea⟩, ⟨hb, heb⟩, hd⟩)
  refine (Finset.card_le_card hsub).trans ?_
  refine (Finset.card_union_le _ _).trans ?_
  refine Nat.add_le_add ((Finset.card_union_le _ _).trans ?_) Finset.card_image_le
  exact Nat.add_le_add_left Finset.card_image_le _

/-- The three sub-rectangles of `card_disjointPairs_le_split` are dominated by the two
merged rectangles `(avoid ∪ link) × avoid` and `avoid × (avoid ∪ link)`.  The overlap
terms are controlled because a disjoint pair `(a, b)` with `a ∪ {e} ∈ A` and
`b ∪ {e} ∈ B` would give a pair of `A × B` meeting exactly in `{e}`. -/
theorem card_disjointPairs_split_le (e : α) (A B : Finset (Finset α))
    (h : ∀ a ∈ A, ∀ b ∈ B, (a ∩ b).card ≠ 1) :
    (disjointPairs (avoid e A) (avoid e B)).card
      + (disjointPairs (link e A) (avoid e B)).card
      + (disjointPairs (avoid e A) (link e B)).card
      ≤ (disjointPairs (avoid e A ∪ link e A) (avoid e B)).card
        + (disjointPairs (avoid e A) (avoid e B ∪ link e B)).card := by
  rw [disjointPairs_union_left, disjointPairs_union_right]
  have h1 := Finset.card_union_add_card_inter (disjointPairs (avoid e A) (avoid e B))
    (disjointPairs (link e A) (avoid e B))
  have h2 := Finset.card_union_add_card_inter (disjointPairs (avoid e A) (avoid e B))
    (disjointPairs (avoid e A) (link e B))
  have hdisj : Disjoint
      (disjointPairs (avoid e A) (avoid e B) ∩ disjointPairs (link e A) (avoid e B))
      (disjointPairs (avoid e A) (avoid e B) ∩ disjointPairs (avoid e A) (link e B)) := by
    rw [Finset.disjoint_left]
    rintro ⟨a, b⟩ h₁ h₂
    simp only [Finset.mem_inter, mem_disjointPairs, mem_link, mem_avoid] at h₁ h₂
    obtain ⟨⟨_, _, hd⟩, ⟨hea, haA⟩, _⟩ := h₁
    obtain ⟨_, _, ⟨heb, hbB⟩, _⟩ := h₂
    refine h _ haA _ hbB ?_
    rw [← Finset.insert_inter_distrib, Finset.disjoint_iff_inter_eq_empty.1 hd]
    rfl
  have h3 : ((disjointPairs (avoid e A) (avoid e B) ∩ disjointPairs (link e A) (avoid e B))
      ∪ (disjointPairs (avoid e A) (avoid e B)
        ∩ disjointPairs (avoid e A) (link e B))).card
      ≤ (disjointPairs (avoid e A) (avoid e B)).card :=
    Finset.card_le_card
      (Finset.union_subset Finset.inter_subset_left Finset.inter_subset_left)
  rw [Finset.card_union_of_disjoint hdisj] at h3
  omega

/-- **Kaibel–Weltge rectangle lemma.**  Let `A` and `B` be families of subsets of a finite
ground set `s` such that no `a ∈ A` and `b ∈ B` meet in exactly one element.  Then the
rectangle `A × B` contains at most `2 ^ |s|` disjoint pairs. -/
theorem card_disjointPairs_le_two_pow_of_subset (s : Finset α) (A B : Finset (Finset α))
    (hA : ∀ a ∈ A, a ⊆ s) (hB : ∀ b ∈ B, b ⊆ s)
    (h : ∀ a ∈ A, ∀ b ∈ B, (a ∩ b).card ≠ 1) :
    (disjointPairs A B).card ≤ 2 ^ s.card := by
  induction s using Finset.induction_on generalizing A B with
  | empty =>
    have hsub : disjointPairs A B ⊆ {(∅, ∅)} := by
      rintro ⟨a, b⟩ hp
      obtain ⟨ha, hb, -⟩ := mem_disjointPairs.1 hp
      rw [Finset.mem_singleton, Prod.mk.injEq]
      exact ⟨Finset.subset_empty.1 (hA a ha), Finset.subset_empty.1 (hB b hb)⟩
    simpa using Finset.card_le_card hsub
  | insert e s he ih =>
    have hA0 : ∀ a ∈ avoid e A, a ⊆ s := fun a ha =>
      (Finset.subset_insert_iff_of_notMem (mem_avoid.1 ha).2).1 (hA a (mem_avoid.1 ha).1)
    have hB0 : ∀ b ∈ avoid e B, b ⊆ s := fun b hb =>
      (Finset.subset_insert_iff_of_notMem (mem_avoid.1 hb).2).1 (hB b (mem_avoid.1 hb).1)
    have hA1 : ∀ a ∈ link e A, a ⊆ s := fun a ha =>
      (Finset.subset_insert_iff_of_notMem (mem_link.1 ha).1).1
        ((Finset.subset_insert e a).trans (hA _ (mem_link.1 ha).2))
    have hB1 : ∀ b ∈ link e B, b ⊆ s := fun b hb =>
      (Finset.subset_insert_iff_of_notMem (mem_link.1 hb).1).1
        ((Finset.subset_insert e b).trans (hB _ (mem_link.1 hb).2))
    have key₁ : (disjointPairs (avoid e A ∪ link e A) (avoid e B)).card ≤ 2 ^ s.card := by
      refine ih _ _ (fun a ha => ?_) hB0 (fun a ha b hb => ?_)
      · rcases Finset.mem_union.1 ha with ha | ha
        exacts [hA0 a ha, hA1 a ha]
      · obtain ⟨hbB, heb⟩ := mem_avoid.1 hb
        rcases Finset.mem_union.1 ha with ha | ha
        · exact h a (mem_avoid.1 ha).1 b hbB
        · have := h _ (mem_link.1 ha).2 b hbB
          rwa [Finset.insert_inter_of_notMem heb] at this
    have key₂ : (disjointPairs (avoid e A) (avoid e B ∪ link e B)).card ≤ 2 ^ s.card := by
      refine ih _ _ hA0 (fun b hb => ?_) (fun a ha b hb => ?_)
      · rcases Finset.mem_union.1 hb with hb | hb
        exacts [hB0 b hb, hB1 b hb]
      · obtain ⟨haA, hea⟩ := mem_avoid.1 ha
        rcases Finset.mem_union.1 hb with hb | hb
        · exact h a haA b (mem_avoid.1 hb).1
        · have := h a haA _ (mem_link.1 hb).2
          rwa [Finset.inter_insert_of_notMem hea] at this
    have h₁ := card_disjointPairs_le_split e A B
    have h₂ := card_disjointPairs_split_le e A B h
    rw [Finset.card_insert_of_notMem he, pow_succ]
    omega

/-- **Kaibel–Weltge rectangle lemma** over a finite type of sites: if no `a ∈ A` and
`b ∈ B` meet in exactly one element, the rectangle `A × B` contains at most `2 ^ n`
disjoint pairs, where `n` is the number of sites. -/
theorem card_disjointPairs_le_two_pow [Fintype α] (A B : Finset (Finset α))
    (h : ∀ a ∈ A, ∀ b ∈ B, (a ∩ b).card ≠ 1) :
    (disjointPairs A B).card ≤ 2 ^ Fintype.card α := by
  rw [← Finset.card_univ]
  exact card_disjointPairs_le_two_pow_of_subset Finset.univ A B
    (fun a _ => Finset.subset_univ a) (fun b _ => Finset.subset_univ b) h

end Rectangle

section NonnegativeRank

variable {α : Type*} [DecidableEq α] [Fintype α]

/-- There are exactly `3 ^ n` ordered pairs of disjoint subsets of an `n`-element type:
each element lies in the first set, in the second set, or in neither. -/
theorem card_disjointPairs_univ :
    (disjointPairs (Finset.univ : Finset (Finset α)) Finset.univ).card
      = 3 ^ Fintype.card α := by
  have h : ∀ a : Finset α,
      ((Finset.univ : Finset (Finset α)).filter fun b => Disjoint a b).card
        = 1 ^ a.card * 2 ^ ((Finset.univ : Finset α).card - a.card) := by
    intro a
    have hfil : ((Finset.univ : Finset (Finset α)).filter fun b => Disjoint a b)
        = aᶜ.powerset := by
      ext b
      simp [Finset.subset_compl_iff_disjoint_left]
    rw [hfil, Finset.card_powerset, Finset.card_compl, one_pow, one_mul, Finset.card_univ]
  calc (disjointPairs (Finset.univ : Finset (Finset α)) Finset.univ).card
      = ∑ a : Finset α,
          ((Finset.univ : Finset (Finset α)).filter fun b => Disjoint a b).card := by
        rw [disjointPairs, Finset.card_filter, Finset.sum_product]
        exact Finset.sum_congr rfl fun a _ => (Finset.card_filter _ _).symm
    _ = ∑ a ∈ (Finset.univ : Finset α).powerset,
          1 ^ a.card * 2 ^ ((Finset.univ : Finset α).card - a.card) := by
        rw [Finset.powerset_univ]
        exact Finset.sum_congr rfl fun a _ => h a
    _ = (1 + 2) ^ (Finset.univ : Finset α).card :=
        Finset.sum_pow_mul_eq_add_pow 1 2 Finset.univ
    _ = 3 ^ Fintype.card α := by rw [Finset.card_univ]

/-- **Nonnegative rank lower bound from the unique-disjointness support pattern.**
Let `M` be a real matrix indexed by pairs of subsets of an `n`-element type which is
positive on disjoint pairs and zero on pairs meeting in exactly one element.  Any
factorization `M a b = ∑ k, u k a * v k b` with entrywise nonnegative factors indexed by a
finite type `ι` satisfies `3 ^ n ≤ |ι| * 2 ^ n`.

Each term `k` has support inside the rectangle `supp (u k) × supp (v k)`, which contains
no pair meeting in exactly one element and hence at most `2 ^ n` disjoint pairs; these
rectangles cover all `3 ^ n` disjoint pairs. -/
theorem three_pow_le_card_mul_two_pow {ι : Type*} [Fintype ι]
    (M : Finset α → Finset α → ℝ) (u v : ι → Finset α → ℝ)
    (hu : ∀ k a, 0 ≤ u k a) (hv : ∀ k b, 0 ≤ v k b)
    (hM : ∀ a b, M a b = ∑ k, u k a * v k b)
    (hpos : ∀ a b, Disjoint a b → 0 < M a b)
    (hzero : ∀ a b, (a ∩ b).card = 1 → M a b = 0) :
    3 ^ Fintype.card α ≤ Fintype.card ι * 2 ^ Fintype.card α := by
  classical
  let S : ι → Finset (Finset α) := fun k => Finset.univ.filter fun a => 0 < u k a
  let T : ι → Finset (Finset α) := fun k => Finset.univ.filter fun b => 0 < v k b
  have hrect : ∀ k, (disjointPairs (S k) (T k)).card ≤ 2 ^ Fintype.card α := by
    intro k
    refine card_disjointPairs_le_two_pow (S k) (T k) (fun a ha b hb hab => ?_)
    have hua : 0 < u k a := (Finset.mem_filter.1 ha).2
    have hvb : 0 < v k b := (Finset.mem_filter.1 hb).2
    have hle : u k a * v k b ≤ ∑ i, u i a * v i b :=
      Finset.single_le_sum (f := fun i => u i a * v i b)
        (fun i _ => mul_nonneg (hu i a) (hv i b)) (Finset.mem_univ k)
    have hMz := hzero a b hab
    rw [hM] at hMz
    rw [hMz] at hle
    exact absurd (mul_pos hua hvb) (not_lt.2 hle)
  have hcover : disjointPairs (Finset.univ : Finset (Finset α)) Finset.univ
      ⊆ Finset.univ.biUnion fun k => disjointPairs (S k) (T k) := by
    rintro ⟨a, b⟩ hp
    have hMpos := hpos a b (mem_disjointPairs.1 hp).2.2
    rw [hM] at hMpos
    obtain ⟨k, -, hk⟩ : ∃ k ∈ Finset.univ, (0 : ℝ) < u k a * v k b :=
      Finset.exists_lt_of_sum_lt (by simpa using hMpos)
    have hua : 0 < u k a := lt_of_le_of_ne (hu k a) fun h0 => by simp [← h0] at hk
    have hvb : 0 < v k b := lt_of_le_of_ne (hv k b) fun h0 => by simp [← h0] at hk
    exact Finset.mem_biUnion.2 ⟨k, Finset.mem_univ k, mem_disjointPairs.2
      ⟨Finset.mem_filter.2 ⟨Finset.mem_univ a, hua⟩,
        Finset.mem_filter.2 ⟨Finset.mem_univ b, hvb⟩, (mem_disjointPairs.1 hp).2.2⟩⟩
  calc 3 ^ Fintype.card α
      = (disjointPairs (Finset.univ : Finset (Finset α)) Finset.univ).card :=
        card_disjointPairs_univ.symm
    _ ≤ (Finset.univ.biUnion fun k => disjointPairs (S k) (T k)).card :=
        Finset.card_le_card hcover
    _ ≤ ∑ k : ι, (disjointPairs (S k) (T k)).card := Finset.card_biUnion_le
    _ ≤ ∑ _k : ι, 2 ^ Fintype.card α := Finset.sum_le_sum fun k _ => hrect k
    _ = Fintype.card ι * 2 ^ Fintype.card α := by
        rw [Finset.sum_const, Finset.card_univ, smul_eq_mul]

end NonnegativeRank

section SupportPattern

variable {n r : ℕ}

/-- The counting bound `3 ^ n ≤ r * 2 ^ n` in the form `(3 / 2) ^ n ≤ r`. -/
theorem three_halves_pow_le (h : 3 ^ n ≤ r * 2 ^ n) : (3 / 2 : ℝ) ^ n ≤ r := by
  have h' : (3 : ℝ) ^ n ≤ r * 2 ^ n := by exact_mod_cast h
  rw [div_pow, div_le_iff₀ (by positivity)]
  exact h'

/-- **Exponential nonnegative rank of the unique-disjointness pattern.**  Let `Q` be any
real matrix on pairs of subsets of `Fin n` with `Q a b > 0` on disjoint pairs and
`Q a b = 0` on pairs meeting in exactly one element.  Every nonnegative factorization of
`Q` of length `r` satisfies `3 ^ n ≤ r * 2 ^ n`. -/
theorem three_pow_le_of_nonneg_factorization
    (Q : Finset (Fin n) → Finset (Fin n) → ℝ) (u v : Fin r → Finset (Fin n) → ℝ)
    (hu : ∀ k a, 0 ≤ u k a) (hv : ∀ k b, 0 ≤ v k b)
    (hQ : ∀ a b, Q a b = ∑ k, u k a * v k b)
    (hpos : ∀ a b, Disjoint a b → 0 < Q a b)
    (hzero : ∀ a b, (a ∩ b).card = 1 → Q a b = 0) :
    3 ^ n ≤ r * 2 ^ n := by
  simpa using three_pow_le_card_mul_two_pow Q u v hu hv hQ hpos hzero

/-- The bound of `three_pow_le_of_nonneg_factorization` in the form `(3 / 2) ^ n ≤ r`. -/
theorem three_halves_pow_le_of_nonneg_factorization
    (Q : Finset (Fin n) → Finset (Fin n) → ℝ) (u v : Fin r → Finset (Fin n) → ℝ)
    (hu : ∀ k a, 0 ≤ u k a) (hv : ∀ k b, 0 ≤ v k b)
    (hQ : ∀ a b, Q a b = ∑ k, u k a * v k b)
    (hpos : ∀ a b, Disjoint a b → 0 < Q a b)
    (hzero : ∀ a b, (a ∩ b).card = 1 → Q a b = 0) :
    (3 / 2 : ℝ) ^ n ≤ r :=
  three_halves_pow_le (three_pow_le_of_nonneg_factorization Q u v hu hv hQ hpos hzero)

end SupportPattern

section Born

variable {n r : ℕ}

/-- The Born amplitude `ψ(a, b) = 1 - |a ∩ b|` across the cut. -/
def bornAmplitude {α : Type*} [DecidableEq α] (a b : Finset α) : ℝ :=
  1 - ((a ∩ b).card : ℝ)

/-- Left factors of the amplitude: the constant `1` and the `n` site indicators. -/
def bornLeft (n : ℕ) : Fin (n + 1) → Finset (Fin n) → ℝ :=
  Fin.cons (fun _ => 1) fun i a => if i ∈ a then 1 else 0

/-- Right factors of the amplitude: the constant `1` and the `n` negated site
indicators. -/
def bornRight (n : ℕ) : Fin (n + 1) → Finset (Fin n) → ℝ :=
  Fin.cons (fun _ => 1) fun i b => if i ∈ b then -1 else 0

/-- **The Born amplitude has bond dimension at most `n + 1` across the cut**: an explicit
real factorization of `ψ(a, b) = 1 - |a ∩ b|` of length `n + 1`. -/
theorem bornAmplitude_eq_sum (a b : Finset (Fin n)) :
    bornAmplitude a b = ∑ k, bornLeft n k a * bornRight n k b := by
  have hterm : ∀ i : Fin n, (if i ∈ a then (1 : ℝ) else 0) * (if i ∈ b then -1 else 0)
      = if i ∈ a ∩ b then -1 else 0 := by
    intro i
    by_cases hia : i ∈ a <;> by_cases hib : i ∈ b <;> simp [hia, hib]
  rw [Fin.sum_univ_succ]
  simp only [bornLeft, bornRight, Fin.cons_zero, Fin.cons_succ, hterm, bornAmplitude]
  rw [Finset.sum_ite_mem, Finset.univ_inter, Finset.sum_const, nsmul_eq_mul]
  ring

/-- The Born probability weight `ψ ^ 2` is positive on disjoint pairs. -/
theorem bornAmplitude_sq_pos {α : Type*} [DecidableEq α] {a b : Finset α}
    (h : Disjoint a b) : 0 < bornAmplitude a b ^ 2 := by
  simp [bornAmplitude, Finset.disjoint_iff_inter_eq_empty.1 h]

/-- The Born probability weight `ψ ^ 2` vanishes on pairs meeting in exactly one
element. -/
theorem bornAmplitude_sq_eq_zero {α : Type*} [DecidableEq α] {a b : Finset α}
    (h : (a ∩ b).card = 1) : bornAmplitude a b ^ 2 = 0 := by
  simp [bornAmplitude, h]

/-- **Nonnegative rank of the Born machine.**  Every nonnegative factorization of
`P = ψ ^ 2` of length `r` satisfies `3 ^ n ≤ r * 2 ^ n`. -/
theorem born_nonneg_factorization_bound (u v : Fin r → Finset (Fin n) → ℝ)
    (hu : ∀ k a, 0 ≤ u k a) (hv : ∀ k b, 0 ≤ v k b)
    (h : ∀ a b, bornAmplitude a b ^ 2 = ∑ k, u k a * v k b) :
    3 ^ n ≤ r * 2 ^ n :=
  three_pow_le_of_nonneg_factorization (fun a b => bornAmplitude a b ^ 2) u v hu hv h
    (fun _ _ hab => bornAmplitude_sq_pos hab) (fun _ _ hab => bornAmplitude_sq_eq_zero hab)

/-- The bound of `born_nonneg_factorization_bound` in the form `(3 / 2) ^ n ≤ r`. -/
theorem born_nonneg_factorization_bound_real (u v : Fin r → Finset (Fin n) → ℝ)
    (hu : ∀ k a, 0 ≤ u k a) (hv : ∀ k b, 0 ≤ v k b)
    (h : ∀ a b, bornAmplitude a b ^ 2 = ∑ k, u k a * v k b) :
    (3 / 2 : ℝ) ^ n ≤ r :=
  three_halves_pow_le (born_nonneg_factorization_bound u v hu hv h)

/-- The bound holds for every positive multiple `c * ψ ^ 2` of the Born weight, in
particular for every normalization of it. -/
theorem born_scaled_nonneg_factorization_bound {c : ℝ} (hc : 0 < c)
    (u v : Fin r → Finset (Fin n) → ℝ)
    (hu : ∀ k a, 0 ≤ u k a) (hv : ∀ k b, 0 ≤ v k b)
    (h : ∀ a b, c * bornAmplitude a b ^ 2 = ∑ k, u k a * v k b) :
    3 ^ n ≤ r * 2 ^ n :=
  three_pow_le_of_nonneg_factorization (fun a b => c * bornAmplitude a b ^ 2) u v hu hv h
    (fun _ _ hab => mul_pos hc (bornAmplitude_sq_pos hab))
    (fun _ _ hab => by simp [bornAmplitude_sq_eq_zero hab])

/-- The bound holds for every matrix `Q` with the same support as the Born weight
`ψ ^ 2`: the nonnegative rank is bounded below by the support pattern alone. -/
theorem three_pow_le_of_same_support
    (Q : Finset (Fin n) → Finset (Fin n) → ℝ) (u v : Fin r → Finset (Fin n) → ℝ)
    (hu : ∀ k a, 0 ≤ u k a) (hv : ∀ k b, 0 ≤ v k b)
    (hQ : ∀ a b, Q a b = ∑ k, u k a * v k b)
    (hsupp : ∀ a b, Q a b = 0 ↔ bornAmplitude a b ^ 2 = 0) :
    3 ^ n ≤ r * 2 ^ n := by
  refine three_pow_le_of_nonneg_factorization Q u v hu hv hQ (fun a b hab => ?_)
    (fun a b hab => (hsupp a b).2 (bornAmplitude_sq_eq_zero hab))
  have hnonneg : 0 ≤ Q a b := by
    rw [hQ]
    exact Finset.sum_nonneg fun k _ => mul_nonneg (hu k a) (hv k b)
  exact lt_of_le_of_ne hnonneg fun h0 =>
    (bornAmplitude_sq_pos hab).ne' ((hsupp a b).1 h0.symm)

/-- **Exponential separation between Born machines and nonnegative factorizations.**
For every `n` there is a real amplitude `ψ` on pairs of subsets of `Fin n` (the two halves
of a `2 n`-site binary system) which factorizes across the cut with bond dimension
`n + 1`, while every nonnegative factorization of the Born weight `ψ ^ 2` of length `r`
satisfies `3 ^ n ≤ r * 2 ^ n`, that is `r ≥ (3 / 2) ^ n`. -/
theorem born_nonnegative_separation (n : ℕ) :
    ∃ ψ : Finset (Fin n) → Finset (Fin n) → ℝ,
      (∃ L R : Fin (n + 1) → Finset (Fin n) → ℝ, ∀ a b, ψ a b = ∑ k, L k a * R k b) ∧
      ∀ (r : ℕ) (u v : Fin r → Finset (Fin n) → ℝ),
        (∀ k a, 0 ≤ u k a) → (∀ k b, 0 ≤ v k b) →
        (∀ a b, ψ a b ^ 2 = ∑ k, u k a * v k b) → 3 ^ n ≤ r * 2 ^ n :=
  ⟨bornAmplitude, ⟨bornLeft n, bornRight n, bornAmplitude_eq_sum⟩,
    fun _ u v hu hv h => born_nonneg_factorization_bound u v hu hv h⟩

end Born

section Probability

variable {n r : ℕ}

/-- The partition function `Z = ∑ ψ ^ 2` of the Born machine. -/
def bornPartition (n : ℕ) : ℝ :=
  ∑ a : Finset (Fin n), ∑ b : Finset (Fin n), bornAmplitude a b ^ 2

/-- The partition function of the Born machine is positive. -/
theorem bornPartition_pos (n : ℕ) : 0 < bornPartition n :=
  calc (0 : ℝ) < bornAmplitude (∅ : Finset (Fin n)) ∅ ^ 2 :=
        bornAmplitude_sq_pos (Finset.disjoint_empty_left ∅)
    _ ≤ ∑ b : Finset (Fin n), bornAmplitude (∅ : Finset (Fin n)) b ^ 2 :=
        Finset.single_le_sum (f := fun b => bornAmplitude (∅ : Finset (Fin n)) b ^ 2)
          (fun _ _ => sq_nonneg _) (Finset.mem_univ ∅)
    _ ≤ bornPartition n :=
        Finset.single_le_sum
          (f := fun a : Finset (Fin n) => ∑ b : Finset (Fin n), bornAmplitude a b ^ 2)
          (fun _ _ => Finset.sum_nonneg fun _ _ => sq_nonneg _) (Finset.mem_univ ∅)

/-- The normalized Born distribution `p(a, b) = ψ(a, b) ^ 2 / Z`. -/
noncomputable def bornProb (a b : Finset (Fin n)) : ℝ :=
  bornAmplitude a b ^ 2 / bornPartition n

/-- Born probabilities are nonnegative. -/
theorem bornProb_nonneg (a b : Finset (Fin n)) : 0 ≤ bornProb a b :=
  div_nonneg (sq_nonneg _) (bornPartition_pos n).le

/-- Born probabilities sum to one. -/
theorem sum_bornProb (n : ℕ) :
    ∑ a : Finset (Fin n), ∑ b : Finset (Fin n), bornProb a b = 1 := by
  simp only [bornProb, ← Finset.sum_div]
  exact div_self (bornPartition_pos n).ne'

/-- **Hidden-state lower bound for the Born distribution.**  Suppose the normalized Born
distribution is produced by a latent-variable model with `r` hidden states at the cut,
`p(a, b) = ∑ k, w k * f k a * g k b` with nonnegative weights `w` and nonnegative
emission tables `f`, `g`.  This is the form of a hidden Markov model or of a nonnegative
tensor train cut at this bond.  Then `3 ^ n ≤ r * 2 ^ n`: exponentially many hidden
states are needed, whereas the Born machine has bond dimension `n + 1`. -/
theorem bornProb_latent_bound (w : Fin r → ℝ) (f g : Fin r → Finset (Fin n) → ℝ)
    (hw : ∀ k, 0 ≤ w k) (hf : ∀ k a, 0 ≤ f k a) (hg : ∀ k b, 0 ≤ g k b)
    (h : ∀ a b, bornProb a b = ∑ k, w k * f k a * g k b) :
    3 ^ n ≤ r * 2 ^ n :=
  three_pow_le_of_nonneg_factorization bornProb (fun k a => w k * f k a) g
    (fun k a => mul_nonneg (hw k) (hf k a)) hg h
    (fun _ _ hab => div_pos (bornAmplitude_sq_pos hab) (bornPartition_pos n))
    (fun _ _ hab => by simp [bornProb, bornAmplitude_sq_eq_zero hab])

/-- The hidden-state lower bound of `bornProb_latent_bound` in the form
`(3 / 2) ^ n ≤ r`. -/
theorem bornProb_latent_bound_real (w : Fin r → ℝ) (f g : Fin r → Finset (Fin n) → ℝ)
    (hw : ∀ k, 0 ≤ w k) (hf : ∀ k a, 0 ≤ f k a) (hg : ∀ k b, 0 ≤ g k b)
    (h : ∀ a b, bornProb a b = ∑ k, w k * f k a * g k b) :
    (3 / 2 : ℝ) ^ n ≤ r :=
  three_halves_pow_le (bornProb_latent_bound w f g hw hf hg h)

/-- The normalized Born amplitude `ψ / √Z`, whose square is the Born distribution. -/
noncomputable def bornState (a b : Finset (Fin n)) : ℝ :=
  bornAmplitude a b / Real.sqrt (bornPartition n)

/-- The Born distribution is the square of the normalized amplitude. -/
theorem bornState_sq (a b : Finset (Fin n)) : bornState a b ^ 2 = bornProb a b := by
  rw [bornState, bornProb, div_pow, Real.sq_sqrt (bornPartition_pos n).le]

/-- **Born machine versus latent-variable models, packaged.**  For every `n` there is a
normalized real amplitude `ψ` on the two halves of a `2 n`-site binary system such that

* `ψ` factorizes across the cut with bond dimension `n + 1`, so the probability
  distribution `p = ψ ^ 2` is a Born machine of bond dimension `n + 1` at this cut;
* every latent-variable representation `p(a, b) = ∑ k, w k * f k a * g k b` with `r`
  hidden states and nonnegative `w`, `f`, `g` (a hidden Markov model or nonnegative
  tensor train cut at this bond) has `r ≥ (3 / 2) ^ n`. -/
theorem born_machine_latent_separation (n : ℕ) :
    ∃ ψ : Finset (Fin n) → Finset (Fin n) → ℝ,
      (∃ L R : Fin (n + 1) → Finset (Fin n) → ℝ, ∀ a b, ψ a b = ∑ k, L k a * R k b) ∧
      (∑ a, ∑ b, ψ a b ^ 2 = 1) ∧
      ∀ (r : ℕ) (w : Fin r → ℝ) (f g : Fin r → Finset (Fin n) → ℝ),
        (∀ k, 0 ≤ w k) → (∀ k a, 0 ≤ f k a) → (∀ k b, 0 ≤ g k b) →
        (∀ a b, ψ a b ^ 2 = ∑ k, w k * f k a * g k b) → (3 / 2 : ℝ) ^ n ≤ r := by
  refine ⟨bornState, ⟨fun k a => bornLeft n k a / Real.sqrt (bornPartition n), bornRight n,
    fun a b => ?_⟩, ?_, fun r w f g hw hf hg h => ?_⟩
  · rw [bornState, bornAmplitude_eq_sum, Finset.sum_div]
    exact Finset.sum_congr rfl fun k _ => by ring
  · simp only [bornState_sq]
    exact sum_bornProb n
  · exact bornProb_latent_bound_real w f g hw hf hg fun a b => by rw [← bornState_sq, h]

end Probability

end RigorousNN.Autoregressive.BornNonnegative
