/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
module

public import RigorousNN.Autoregressive.SharedCoreSpectral
public import Mathlib.LinearAlgebra.Dual.Lemmas

/-! # Prefix and suffix dictionaries of length below the Hankel rank -/

@[expose] public section
namespace RigorousNN.Autoregressive.SharedCore

open Set Submodule Module LinearMap Matrix

variable {K A : Type*} [Field K]

private def rowState (f : List A → K) (w : List A) : residualSpace f :=
  ⟨residual f w, residual_mem f _⟩

private theorem advance_row (f : List A → K) (w : List A) :
    (residualModel f).advance w (residualModel f).initial = rowState f w := by
  apply Subtype.ext
  funext s
  exact residualModel_advance f w (residualModel f).initial s

private theorem row_span (f : List A → K) :
    Submodule.span K (Set.range (rowState f)) = ⊤ := by
  let U := Submodule.span K (Set.range (rowState f))
  have ht : residualSpace f ≤ U.map (residualSpace f).subtype := by
    apply Submodule.span_le.mpr
    rintro _ ⟨p, rfl⟩
    exact ⟨rowState f p, Submodule.subset_span ⟨p, rfl⟩, rfl⟩
  apply top_unique
  intro x _
  obtain ⟨y, hy, hyx⟩ := ht x.property
  exact (Subtype.ext hyx : y = x) ▸ hy

private def shortRows (f : List A → K) (d : ℕ) : Set (residualSpace f) :=
  {x | ∃ w : List A, w.length ≤ d - 1 ∧ rowState f w = x}

private theorem short_rows_span (f : List A → K) [FiniteDimensional K (residualSpace f)] :
    Submodule.span K (shortRows f (finrank K (residualSpace f))) = ⊤ := by
  rw [← row_span f]
  apply le_antisymm
  · apply Submodule.span_mono
    rintro _ ⟨w, _, rfl⟩
    exact ⟨w, rfl⟩
  · apply Submodule.span_le.mpr
    rintro _ ⟨w, rfl⟩
    have hh := (residualModel f).advance_mem_short w
    rw [advance_row] at hh
    change rowState f w ∈ Submodule.span K (shortRows f _)
    simpa only [reachableUpTo, shortRows, advance_row] using hh

private def suffixFunctional (f : List A → K) (s : List A) : Dual K (residualSpace f) :=
  (LinearMap.proj s).comp (residualSpace f).subtype

private def shortTests (f : List A → K) (d : ℕ) : Set (Dual K (residualSpace f)) :=
  {L | ∃ s : List A, s.length ≤ d - 1 ∧ suffixFunctional f s = L}

private theorem short_tests_span (f : List A → K) [FiniteDimensional K (residualSpace f)] :
    Submodule.span K (shortTests f (finrank K (residualSpace f))) = ⊤ := by
  let V := residualSpace f
  let U := Submodule.span K (shortTests f (finrank K V))
  have hz : U.dualCoannihilator = ⊥ := by
    apply le_antisymm _ bot_le
    intro g hg
    change g = 0
    apply Subtype.ext
    funext w
    let M : SharedCore K A V := { residualModel f with initial := g }
    have hrun (p : List A) (x : V) : M.advance p x = (residualModel f).advance p x := by
      induction p generalizing x with
      | nil => rfl
      | cons a p ih => exact ih ((residualModel f).transition a x)
    have hscore (s) : M.score s = g.val s := by
      change ((M.advance s g).val []) = _
      rw [hrun, residualModel_advance, List.append_nil]
    have hs := M.score_eq_zero_of_short (fun s hlen => by
      rw [hscore]
      exact ((Submodule.mem_dualCoannihilator g).mp hg) (suffixFunctional f s)
        (Submodule.subset_span ⟨s, by omega, rfl⟩)) w
    exact (hscore w).symm.trans hs
  change U = ⊤
  rw [← Subspace.dualCoannihilator_dualAnnihilator_eq (W := U), hz]
  exact Submodule.dualAnnihilator_bot

private theorem choose_dictionary {V : Type*} [AddCommGroup V] [Module K V]
    [FiniteDimensional K V] (d : ℕ) (g : List A → V)
    (h : Submodule.span K {v | ∃ w : List A, w.length ≤ d - 1 ∧ g w = v} = ⊤)
    (hd : finrank K V = d) :
    ∃ W : Fin d → List A, (∀ i, (W i).length < d) ∧ Submodule.span K (Set.range (g ∘ W)) = ⊤ := by
  classical
  let s : Set V := {v | ∃ w : List A, w.length ≤ d - 1 ∧ g w = v}
  have hc : finrank K (Submodule.span K s) = d := by rw [show Submodule.span K s = ⊤ from h,
    finrank_top, hd]
  obtain ⟨v, hv, hspan, _⟩ := Submodule.exists_fun_fin_finrank_span_eq K s
  choose word hlen hword using hv
  let W (i : Fin d) := word (i.cast hc.symm)
  refine ⟨W, fun i => by have := hlen (i.cast hc.symm); have := i.isLt; dsimp [W]; omega, ?_⟩
  have he : Set.range (g ∘ W) = Set.range v := by
    ext x
    constructor
    · rintro ⟨i, rfl⟩
      exact ⟨i.cast hc.symm, (hword _).symm⟩
    · rintro ⟨i, rfl⟩
      exact ⟨i.cast hc, hword _⟩
  rw [he, hspan, show Submodule.span K s = ⊤ from h]

/-- At the minimal dimension `d`, full-rank prefix and suffix dictionaries
exist with all words shorter than `d`. The shifted blocks used for recovery
therefore require observations of length at most `2d-1`. -/
theorem exists_short_dictionaries (f : List A → K) [FiniteDimensional K (residualSpace f)] :
    let d := finrank K (residualSpace f)
    ∃ (P S : Fin d → List A), (∀ i, (P i).length < d) ∧ (∀ i, (S i).length < d) ∧
      IsUnit (hankelBlock f P S).det := by
  classical
  let V := residualSpace f
  let d := finrank K V
  obtain ⟨P, hp, hps⟩ := choose_dictionary d (rowState f) (short_rows_span f) rfl
  obtain ⟨S, hs, hss⟩ := choose_dictionary d (suffixFunctional f) (short_tests_span f)
    (Subspace.dual_finrank_eq (K := K) (V := V))
  let E := observeSuffixes f S
  have he : Function.Injective E := by
    apply LinearMap.ker_eq_bot.mp
    apply le_antisymm _ bot_le
    intro x hx
    change x = 0
    have hzero : ∀ L : Dual K V, L x = 0 := by
      have hz : Submodule.span K (Set.range (suffixFunctional f ∘ S)) ≤
          LinearMap.ker (Dual.eval K V x) := by
        apply Submodule.span_le.mpr
        rintro _ ⟨i, rfl⟩
        exact congrFun (LinearMap.mem_ker.mp hx) i
      exact fun L => hz (hss ▸ Submodule.mem_top)
    exact (Module.forall_dual_apply_eq_zero_iff K x).mp hzero
  have hsur : Function.Surjective E := (LinearMap.injective_iff_surjective_of_finrank_eq_finrank
    (show finrank K V = finrank K (Fin d → K) by simp [d])).mp he
  have hrow : Submodule.span K (Set.range (hankelBlock f P S).row) = ⊤ := by
    have hmap := congrArg (Submodule.map E) hps
    rw [Submodule.map_span, Submodule.map_top, LinearMap.range_eq_top.mpr hsur] at hmap
    rw [← Set.range_comp] at hmap
    exact hmap
  refine ⟨P, S, hp, hs, (Matrix.isUnit_iff_isUnit_det _).mp ?_⟩
  apply Matrix.mulVec_surjective_iff_isUnit.mp
  apply Matrix.mulVec_surjective_iff_rank_eq_card.mpr
  rw [Matrix.rank_eq_finrank_span_row, hrow, finrank_top, finrank_fintype_fun_eq_card]

end RigorousNN.Autoregressive.SharedCore
