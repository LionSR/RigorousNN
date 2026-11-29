/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
module

public import Mathlib.Analysis.Convex.Radon
public import Mathlib.Basic.Real.Basic
public import Mathlib.Data.Set.Card
public import Mathlib.LinearAlgebra.Matrix.DotProduct
public import Mathlib.LinearAlgebra.Matrix.Bilinear

/-!
# Key dimension for arbitrary small sets of addresses

Each query may choose both a direction and a threshold. All selected keys
must score at least as high as that threshold and all other keys strictly
below it. Radon's partition gives a dimension lower bound even without
requiring the selected addresses to tie.
-/

@[expose] public section

namespace RigorousNN.Autoregressive.Attention

open Set
open scoped Matrix

/-- The same keys allow a query to strictly separate each chosen address
set of size at most `s` from its complement. -/
def SeparatesSmallSets {n d : ℕ} (keys : Fin n → Fin d → ℝ) (s : ℕ) : Prop :=
  ∀ S : Finset (Fin n), S.card ≤ s → ∃ (q : Fin d → ℝ) (c : ℝ),
    (∀ i ∈ S, c ≤ q ⬝ᵥ keys i) ∧ (∀ i ∉ S, q ⬝ᵥ keys i < c)

private theorem separates_restrict {m n d s : ℕ} {keys : Fin n → Fin d → ℝ}
    (h : SeparatesSmallSets keys s) (e : Fin m ↪ Fin n) :
    SeparatesSmallSets (keys ∘ e) s := by
  intro S hS
  obtain ⟨q, c, hin, hout⟩ := h (S.map e) (by simpa using hS)
  exact ⟨q, c, fun i hi => hin _ (Finset.mem_map.mpr ⟨i, hi, rfl⟩),
    fun i hi => hout _ (by simpa using hi)⟩

private theorem hulls_disjoint {n d s : ℕ} {keys : Fin n → Fin d → ℝ}
    (h : SeparatesSmallSets keys s) (S : Set (Fin n)) (hS : S.ncard ≤ s) :
    Disjoint (convexHull ℝ (keys '' S)) (convexHull ℝ (keys '' Sᶜ)) := by
  classical
  obtain ⟨q, c, hin, hout⟩ := h S.toFinset (by rwa [← Set.ncard_eq_toFinset_card'])
  let f := dotProductBilin ℝ ℝ q
  have left : convexHull ℝ (keys '' S) ⊆ f ⁻¹' Ici c := by
    apply convexHull_min _ ((convex_Ici c).linear_preimage f)
    rintro _ ⟨i, hi, rfl⟩
    exact hin _ (by simpa using hi)
  have right : convexHull ℝ (keys '' Sᶜ) ⊆ f ⁻¹' Iio c := by
    apply convexHull_min _ ((convex_Iio c).linear_preimage f)
    rintro _ ⟨i, hi, rfl⟩
    exact hout _ (by simpa using hi)
  exact Set.disjoint_left.mpr fun x hx hy => (right hy).not_ge (left hx)

/-- A table of `n` keys exposing every set of at most `s` addresses must
use at least `min (n−1) (2s)` coordinates. -/
theorem small_sets_min_dimension {n d s : ℕ} {keys : Fin n → Fin d → ℝ}
    (h : SeparatesSmallSets keys s) : min (n - 1) (2 * s) ≤ d := by
  classical
  by_contra! hd
  obtain ⟨hsize, hsmall⟩ := lt_min_iff.mp hd
  let e : Fin (d + 2) ↪ Fin n := Fin.castLEEmb (by omega)
  let a := keys ∘ e
  have hdep : ¬ AffineIndependent ℝ a := by
    intro hI
    have dim := hI.card_le_finrank_succ
    have ambient := (vectorSpan ℝ (Set.range a)).finrank_le
    simp only [Module.finrank_fin_fun] at ambient
    simp only [Fintype.card_fin] at dim
    omega
  obtain ⟨I, x, hx, hy⟩ := Convex.radon_partition hdep
  have separated := separates_restrict h e
  have cards : I.ncard + Iᶜ.ncard = d + 2 := by
    simpa using Set.ncard_add_ncard_compl I
  by_cases hi : I.ncard ≤ s
  · exact Set.disjoint_left.mp (hulls_disjoint separated I hi) hx hy
  · have hJ : Iᶜ.ncard ≤ s := by omega
    apply Set.disjoint_left.mp (hulls_disjoint separated Iᶜ hJ) hy
    simpa only [compl_compl] using hx

/-- In the large-address regime the dimension lower bound is twice the
largest permitted target cardinality. -/
theorem small_sets_require_dimension {n d s : ℕ} {keys : Fin n → Fin d → ℝ}
    (hn : 2 * s + 1 ≤ n) (h : SeparatesSmallSets keys s) : 2 * s ≤ d := by
  simpa [min_eq_right (show 2 * s ≤ n - 1 by omega)] using small_sets_min_dimension h

end RigorousNN.Autoregressive.Attention
