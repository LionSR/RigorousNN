/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
module

public import RigorousNN.Autoregressive.SharedCoreHankel
public import Mathlib.LinearAlgebra.Prod
public import Mathlib.Data.List.Induction

/-! # Finite equivalence certificates for shared linear tensor cores -/

@[expose] public section
namespace RigorousNN.Autoregressive.SharedCore

open Submodule LinearMap Module

variable {K A V W : Type*} [Field K] [AddCommGroup V] [Module K V]
  [AddCommGroup W] [Module K W]

/-- Hidden states reachable by linear combinations of words of length at most `k`. -/
def reachableUpTo (M : SharedCore K A V) (k : ℕ) : Submodule K V :=
  Submodule.span K {x | ∃ w : List A, w.length ≤ k ∧ M.advance w M.initial = x}

theorem advance_mem_reachable (M : SharedCore K A V) {k : ℕ} (p : List A) (hp : p.length ≤ k) :
    M.advance p M.initial ∈ M.reachableUpTo k := Submodule.subset_span ⟨p, hp, rfl⟩

theorem reachable_mono (M : SharedCore K A V) : Monotone M.reachableUpTo := by
  intro k j hk
  apply Submodule.span_mono
  rintro x ⟨w, hw, rfl⟩
  exact ⟨w, hw.trans hk, rfl⟩

theorem transition_reachable (M : SharedCore K A V) (k : ℕ) (a : A)
    {x : V} (hx : x ∈ M.reachableUpTo k) :
    M.transition a x ∈ M.reachableUpTo (k + 1) := by
  have h : M.reachableUpTo k ≤ (M.reachableUpTo (k + 1)).comap (M.transition a) := by
    apply Submodule.span_le.mpr
    rintro _ ⟨p, hp, rfl⟩
    have hm := M.advance_mem_reachable (p ++ [a]) (k := k + 1) (by simpa using hp)
    simpa [M.advance_append] using hm
  exact h hx

/-- Once a reachable span stabilizes, later words never enlarge it. -/
theorem reachable_stabilizes (M : SharedCore K A V) {k : ℕ}
    (hk : M.reachableUpTo k = M.reachableUpTo (k + 1)) (w : List A) :
    M.advance w M.initial ∈ M.reachableUpTo k := by
  induction w using List.reverseRecOn with
  | nil => exact M.advance_mem_reachable [] (Nat.zero_le _)
  | append_singleton u a ih =>
    rw [M.advance_append, advance_cons, advance_nil, hk]
    exact M.transition_reachable k a ih

/-- In dimension `d`, reachable states are spanned by words of length at
most `d-1`. The zero state is handled separately from dimension growth. -/
theorem advance_mem_short [FiniteDimensional K V] (M : SharedCore K A V) (w : List A) :
    M.advance w M.initial ∈ M.reachableUpTo (finrank K V - 1) := by
  by_cases hz : M.initial = 0
  · simp [hz]
  let d := finrank K V
  by_cases hs : ∃ k < d - 1, M.reachableUpTo k = M.reachableUpTo (k + 1)
  · obtain ⟨k, hkd, he⟩ := hs
    exact M.reachable_mono hkd.le (M.reachable_stabilizes he w)
  have hi (k) : M.initial ∈ M.reachableUpTo k := M.advance_mem_reachable [] (Nat.zero_le _)
  have hbase : 1 ≤ finrank K (M.reachableUpTo 0) :=
    Submodule.one_le_finrank_iff.mpr (fun h => hz (by simpa [h] using hi 0))
  have hg (k) (hk : k ≤ d - 1) : k + 1 ≤ finrank K (M.reachableUpTo k) := by
    induction k with
    | zero => exact hbase
    | succ k ih =>
      have hs' : M.reachableUpTo k < M.reachableUpTo (k + 1) :=
        (M.reachable_mono (Nat.le_succ k)).lt_of_ne (fun e => hs ⟨k, by omega, e⟩)
      have := Submodule.finrank_lt_finrank_of_lt hs'
      have := ih (by omega)
      omega
  have ht : M.reachableUpTo (d - 1) = ⊤ :=
    Submodule.eq_top_of_finrank_eq (le_antisymm (Submodule.finrank_le _)
      (by have := hg (d - 1) le_rfl; dsimp [d] at *; omega))
  change M.advance w M.initial ∈ M.reachableUpTo (d - 1)
  rw [ht]
  trivial

/-- A zero-output certificate needs words shorter than the state dimension. -/
theorem score_eq_zero_of_short [FiniteDimensional K V] (M : SharedCore K A V)
    (h : ∀ w : List A, w.length < finrank K V → M.score w = 0) (w : List A) :
    M.score w = 0 := by
  by_cases hd : 0 < finrank K V
  · have hker : M.reachableUpTo (finrank K V - 1) ≤ LinearMap.ker M.readout := by
      apply Submodule.span_le.mpr
      rintro _ ⟨p, hp, rfl⟩
      exact h p (by omega)
    exact hker (M.advance_mem_short w)
  · have : Subsingleton V := Module.finrank_zero_iff.mp (Nat.eq_zero_of_not_pos hd)
    change M.readout _ = 0
    rw [Subsingleton.elim (M.advance w M.initial) 0, map_zero]

/-- Direct-sum difference, used to certify equivalence of two models. -/
def difference (M : SharedCore K A V) (N : SharedCore K A W) : SharedCore K A (V × W) where
  initial := (M.initial, N.initial)
  transition a := (M.transition a).prodMap (N.transition a)
  readout := (M.readout.comp (LinearMap.fst K V W)) - (N.readout.comp (LinearMap.snd K V W))

theorem difference_advance (M : SharedCore K A V) (N : SharedCore K A W) (w : List A)
    (x : V) (y : W) : (M.difference N).advance w (x, y) = (M.advance w x, N.advance w y) := by
  induction w generalizing x y with
  | nil => rfl
  | cons a w ih => exact ih (M.transition a x) (N.transition a y)

theorem difference_score (M : SharedCore K A V) (N : SharedCore K A W) (w : List A) :
    (M.difference N).score w = M.score w - N.score w := by
  change (M.difference N).readout ((M.difference N).advance w (M.initial, N.initial)) = _
  rw [difference_advance]
  rfl

/-- Two shared linear cores agree on all word lengths iff they agree up to
length `d+e-1`, where `d,e` are their state dimensions. For a finite alphabet
this is a finite observational certificate. -/
theorem score_eq_iff_short [FiniteDimensional K V] [FiniteDimensional K W]
    (M : SharedCore K A V) (N : SharedCore K A W) :
    M.score = N.score ↔
      ∀ w : List A, w.length < finrank K V + finrank K W → M.score w = N.score w := by
  constructor
  · intro h w _
    exact congrFun h w
  · intro h
    funext w
    have hs := (M.difference N).score_eq_zero_of_short (fun p hp => by
      rw [difference_score, sub_eq_zero]
      exact h p (by simpa using hp)) w
    exact sub_eq_zero.mp ((M.difference_score N w).symm.trans hs)

end RigorousNN.Autoregressive.SharedCore
