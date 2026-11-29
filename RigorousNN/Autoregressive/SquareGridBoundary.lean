/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
module

public import Mathlib.Data.Fintype.Prod
public import Mathlib.Data.Finset.Prod
public import Mathlib.Data.Fintype.Card

/-!
# Separator size of an explicit square grid

Every cut whose smaller side contains at least `kL` vertices in an `L × L`
grid has at least `k` different vertices on its inner boundary.
-/

@[expose] public section

namespace RigorousNN.Autoregressive.SquareGrid

/-- Vertices share a horizontal or vertical unit edge, without wraparound. -/
def Adj {L : ℕ} (p q : Fin L × Fin L) : Prop :=
  (p.1 = q.1 ∧ (p.2.val + 1 = q.2.val ∨ q.2.val + 1 = p.2.val)) ∨
  (p.2 = q.2 ∧ (p.1.val + 1 = q.1.val ∨ q.1.val + 1 = p.1.val))

instance {L : ℕ} (p q : Fin L × Fin L) : Decidable (Adj p q) := by
  unfold Adj
  infer_instance

theorem adj_comm {L : ℕ} {p q : Fin L × Fin L} : Adj p q ↔ Adj q p := by
  simp only [Adj, eq_comm, or_comm]

/-- Vertices on the specified side with at least one neighbor on its complement. -/
def boundary {L : ℕ} (S : Finset (Fin L × Fin L)) : Finset (Fin L × Fin L) :=
  S.filter fun p => ∃ q ∉ S, Adj p q

theorem mem_boundary {L : ℕ} {S : Finset (Fin L × Fin L)} {p : Fin L × Fin L} :
    p ∈ boundary S ↔ p ∈ S ∧ ∃ q ∉ S, Adj p q := Finset.mem_filter

/-- Along a finite row containing both labels, some pair of consecutive
positions has different labels. The first witness here has the positive label. -/
private theorem adjacent_change {L : ℕ} (P : Fin L → Prop)
    (h₁ : ∃ i, P i) (h₀ : ∃ j, ¬P j) :
    ∃ a b : Fin L, P a ∧ ¬P b ∧ (a.val + 1 = b.val ∨ b.val + 1 = a.val) := by
  classical
  obtain ⟨i, hi⟩ := h₁
  obtain ⟨j, hj⟩ := h₀
  by_contra hn
  have hL : 0 < L := Nat.zero_lt_of_lt i.isLt
  have hstep (a : Fin L) (ha : a.val + 1 < L) : P a ↔ P ⟨a.val + 1, ha⟩ := by
    constructor
    · intro h
      by_contra h'
      exact hn ⟨a, ⟨_, ha⟩, h, h', Or.inl rfl⟩
    · intro h
      by_contra h'
      exact hn ⟨⟨_, ha⟩, a, h, h', Or.inr rfl⟩
  have hconst (a : ℕ) : ∀ ha : a < L, P ⟨a, ha⟩ ↔ P ⟨0, hL⟩ := by
    induction a with
    | zero => exact fun _ => Iff.rfl
    | succ a ih =>
      intro ha
      have ha' : a < L := by omega
      exact (hstep ⟨a, ha'⟩ ha).symm.trans (ih ha')
  exact hj ((hconst j.val j.isLt).mpr ((hconst i.val i.isLt).mp hi))

/-- If the inner boundary misses a row and a column, the smaller side
fits inside a square whose side equals the number of boundary sites. -/
theorem min_card_le_boundary_sq_of_lt {L : ℕ} (S : Finset (Fin L × Fin L))
    (hb : (boundary S).card < L) : min S.card Sᶜ.card ≤ (boundary S).card ^ 2 := by
  classical
  let rows := (boundary S).image Prod.fst
  let cols := (boundary S).image Prod.snd
  have hrows : rows.card ≤ (boundary S).card := Finset.card_image_le
  have hcols : cols.card ≤ (boundary S).card := Finset.card_image_le
  have missing (R : Finset (Fin L)) (hR : R.card < L) : ∃ i, i ∉ R := by
    by_contra! hall
    have he : R = Finset.univ := Finset.eq_univ_of_forall hall
    simp [he] at hR
  obtain ⟨i, hi⟩ := missing rows (hrows.trans_lt hb)
  obtain ⟨j, hj⟩ := missing cols (hcols.trans_lt hb)
  have rowMixed (r : Fin L) (h₁ : ∃ a, (r, a) ∈ S) (h₀ : ∃ a, (r, a) ∉ S) : r ∈ rows := by
    obtain ⟨a, b, ha, hnot, hadj⟩ := adjacent_change (fun a => (r, a) ∈ S) h₁ h₀
    apply Finset.mem_image.mpr
    exact ⟨(r, a), mem_boundary.mpr ⟨ha, (r, b), hnot, Or.inl ⟨rfl, hadj⟩⟩, rfl⟩
  have colMixed (c : Fin L) (h₁ : ∃ a, (a, c) ∈ S) (h₀ : ∃ a, (a, c) ∉ S) : c ∈ cols := by
    obtain ⟨a, b, ha, hnot, hadj⟩ := adjacent_change (fun a => (a, c) ∈ S) h₁ h₀
    apply Finset.mem_image.mpr
    exact ⟨(a, c), mem_boundary.mpr ⟨ha, (b, c), hnot, Or.inr ⟨rfl, hadj⟩⟩, rfl⟩
  have rowConst {r : Fin L} (hr : r ∉ rows) (a b : Fin L) : (r, a) ∈ S ↔ (r, b) ∈ S := by
    constructor <;> intro ha <;> by_contra hnot
    · exact hr (rowMixed r ⟨a, ha⟩ ⟨b, hnot⟩)
    · exact hr (rowMixed r ⟨b, ha⟩ ⟨a, hnot⟩)
  have colConst {c : Fin L} (hc : c ∉ cols) (a b : Fin L) : (a, c) ∈ S ↔ (b, c) ∈ S := by
    constructor <;> intro ha <;> by_contra hnot
    · exact hc (colMixed c ⟨a, ha⟩ ⟨b, hnot⟩)
    · exact hc (colMixed c ⟨b, ha⟩ ⟨a, hnot⟩)
  have covers (r c : Fin L) (h : ¬((r, c) ∈ S ↔ (i, j) ∈ S)) : (r, c) ∈ rows ×ˢ cols := by
    apply Finset.mem_product.mpr
    constructor
    · by_contra hr
      exact h ((rowConst hr c j).trans (colConst hj r i))
    · by_contra hc
      exact h ((colConst hc r i).trans (rowConst hi c j))
  have bound : (rows ×ˢ cols).card ≤ (boundary S).card ^ 2 := by
    rw [Finset.card_product, pow_two]
    exact Nat.mul_le_mul hrows hcols
  by_cases h : (i, j) ∈ S
  · have hsub : Sᶜ ⊆ rows ×ˢ cols := by
      rintro ⟨r, c⟩ hp
      exact covers r c (fun he => (Finset.mem_compl.mp hp) (he.mpr h))
    exact (min_le_right _ _).trans ((Finset.card_le_card hsub).trans bound)
  · have hsub : S ⊆ rows ×ˢ cols := by
      rintro ⟨r, c⟩ hp
      exact covers r c (fun he => h (he.mp hp))
    exact (min_le_left _ _).trans ((Finset.card_le_card hsub).trans bound)

/-- Two sides of at least `k²` vertices force at least `k` distinct
inner boundary vertices in any square grid of side at least `k`. -/
theorem boundary_card_ge_of_square {L k : ℕ} (hk : k ≤ L) (S : Finset (Fin L × Fin L))
    (hin : k ^ 2 ≤ S.card) (hout : k ^ 2 ≤ Sᶜ.card) : k ≤ (boundary S).card := by
  by_contra! hsmall
  have hs := min_card_le_boundary_sq_of_lt S (hsmall.trans_le hk)
  have hsq := (le_min hin hout).trans hs
  exact (Nat.pow_lt_pow_left hsmall (by decide : 2 ≠ 0)).not_ge hsq

/-- A square-grid separator bound in terms of the cardinalities of the two
sides. In particular one-third/two-thirds cuts of a `3k × 3k` grid have
at least `k` inner boundary sites. -/
theorem boundary_card_ge {L k : ℕ} (hL : 0 < L) (S : Finset (Fin L × Fin L))
    (hin : k * L ≤ S.card) (hout : k * L ≤ Sᶜ.card) : k ≤ (boundary S).card := by
  have hcap : S.card ≤ L * L := by simpa using Finset.card_le_univ S
  have hk : k ≤ L := Nat.le_of_mul_le_mul_right (hin.trans hcap) hL
  have hsq : k ^ 2 ≤ k * L := by simpa [pow_two] using Nat.mul_le_mul_left k hk
  exact boundary_card_ge_of_square hk S (hsq.trans hin) (hsq.trans hout)

end RigorousNN.Autoregressive.SquareGrid
