/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
module

public import Mathlib.LinearAlgebra.Dimension.Free
public import Mathlib.LinearAlgebra.Dimension.Constructions
public import Mathlib.LinearAlgebra.FiniteDimensional.Lemmas

/-!
# Minimum state dimension for one recurrent core across all word lengths

A linear readout is applied after using a fixed transition for each input
symbol. The residual after a prefix records the outputs on every possible
continuation. The space spanned by these functions gives an exact minimal
realization over any field.
-/

@[expose] public section
namespace RigorousNN.Autoregressive

open Submodule LinearMap Module

/-- A symbol-dependent linear recurrent update with shared parameters at every
position and word length. Finite-dimensional coordinates give a uniform
open-boundary tensor train. -/
structure SharedCore (K A V : Type*) [Field K] [AddCommGroup V] [Module K V] where
  initial : V
  transition : A → V →ₗ[K] V
  readout : V →ₗ[K] K

namespace SharedCore

variable {K A V W : Type*} [Field K] [AddCommGroup V] [Module K V]
  [AddCommGroup W] [Module K W]

/-- State transformation for a word, with the first symbol acting first. -/
def advance (M : SharedCore K A V) : List A → V →ₗ[K] V
  | [] => LinearMap.id
  | a :: w => (M.advance w).comp (M.transition a)

@[simp] theorem advance_nil (M : SharedCore K A V) (x : V) : M.advance [] x = x := rfl

@[simp] theorem advance_cons (M : SharedCore K A V) (a : A) (w : List A) (x : V) :
    M.advance (a :: w) x = M.advance w (M.transition a x) := rfl

theorem advance_append (M : SharedCore K A V) (u v : List A) (x : V) :
    M.advance (u ++ v) x = M.advance v (M.advance u x) := by
  induction u generalizing x with
  | nil => rfl
  | cons a u ih => exact ih (M.transition a x)

/-- Output on a word, including the empty word. -/
def score (M : SharedCore K A V) (w : List A) : K := M.readout (M.advance w M.initial)

/-- The row of the (possibly infinite) Hankel matrix indexed by the prefix. -/
def residual (f : List A → K) (u : List A) : List A → K := fun v => f (u ++ v)

/-- Row space of the full word Hankel matrix. -/
def residualSpace (f : List A → K) : Submodule K (List A → K) :=
  Submodule.span K (Set.range (residual f))

theorem residual_mem (f : List A → K) (p : List A) : residual f p ∈ residualSpace f :=
  Submodule.subset_span ⟨p, rfl⟩

/-- All continuation outputs as a linear function of the hidden state. -/
def observe (M : SharedCore K A V) : V →ₗ[K] (List A → K) :=
  LinearMap.pi fun s => M.readout.comp (M.advance s)

theorem residual_score (M : SharedCore K A V) (p : List A) :
    residual M.score p = M.observe (M.advance p M.initial) := by
  funext s
  exact congrArg M.readout (M.advance_append p s M.initial)

theorem residualSpace_le_range (M : SharedCore K A V) :
    residualSpace M.score ≤ LinearMap.range M.observe := by
  apply Submodule.span_le.mpr
  rintro _ ⟨u, rfl⟩
  exact ⟨_, (M.residual_score u).symm⟩

theorem finite_residualSpace (M : SharedCore K A V) [FiniteDimensional K V] :
    FiniteDimensional K (residualSpace M.score) :=
  Module.Finite.of_injective (Submodule.inclusion M.residualSpace_le_range)
    (Submodule.inclusion_injective _)

theorem finrank_residualSpace_le (M : SharedCore K A V) [FiniteDimensional K V] :
    Module.finrank K (residualSpace M.score) ≤ Module.finrank K V :=
  (Submodule.finrank_mono M.residualSpace_le_range).trans M.observe.finrank_range_le

/-- Reading one new symbol shifts the suffix argument of a residual. -/
def suffixShift (K : Type*) [Field K] (a : A) : (List A → K) →ₗ[K] (List A → K) :=
  LinearMap.pi fun v => LinearMap.proj (a :: v)

theorem suffixShift_mem (f : List A → K) (a : A) (g : residualSpace f) :
    suffixShift K a g.val ∈ residualSpace f := by
  have h : residualSpace f ≤ (residualSpace f).comap (suffixShift K a) := by
    apply Submodule.span_le.mpr
    rintro _ ⟨p, rfl⟩
    have heq : suffixShift K a (residual f p) = residual f (p ++ [a]) := by
      funext s
      simp [suffixShift, residual, List.append_assoc]
    change suffixShift K a (residual f p) ∈ residualSpace f
    rw [heq]
    exact residual_mem f _
  exact h g.property

/-- The Hankel residuals form a canonical shared linear core. -/
def residualModel (f : List A → K) : SharedCore K A (residualSpace f) where
  initial := ⟨residual f [], residual_mem f []⟩
  transition a := ((suffixShift K a).comp (residualSpace f).subtype).codRestrict _
    (suffixShift_mem f a)
  readout := (LinearMap.proj []).comp (residualSpace f).subtype

theorem residualModel_advance (f : List A → K) (p : List A) (g : residualSpace f) (s : List A) :
    ((residualModel f).advance p g).val s = g.val (p ++ s) := by
  induction p generalizing g with
  | nil => rfl
  | cons a p ih => exact ih ((residualModel f).transition a g)

@[simp] theorem residualModel_score (f : List A → K) : (residualModel f).score = f := by
  funext p
  simpa only [score, residualModel, LinearMap.comp_apply, LinearMap.proj_apply,
    Submodule.subtype_apply, residual, List.nil_append, List.append_nil] using
    residualModel_advance f p (residualModel f).initial []

/-- Change or enlarge the hidden state by a linear embedding with a left inverse. -/
def embed (M : SharedCore K A V) (e : V →ₗ[K] W) (p : W →ₗ[K] V) : SharedCore K A W where
  initial := e M.initial
  transition a := e.comp ((M.transition a).comp p)
  readout := M.readout.comp p

theorem embed_advance (M : SharedCore K A V) (e : V →ₗ[K] W) (p : W →ₗ[K] V)
    (h : Function.LeftInverse p e) (w : List A) (x : V) :
    (M.embed e p).advance w (e x) = e (M.advance w x) := by
  induction w generalizing x with
  | nil => rfl
  | cons a w ih =>
    simpa only [advance_cons, embed, LinearMap.comp_apply, h x] using ih (M.transition a x)

theorem embed_score (M : SharedCore K A V) (e : V →ₗ[K] W) (p : W →ₗ[K] V)
    (h : Function.LeftInverse p e) : (M.embed e p).score = M.score := by
  funext w
  change M.readout (p ((M.embed e p).advance w (e M.initial))) = _
  rw [M.embed_advance e p h, h]
  rfl

/-- A single dimension-`d` core represents all lengths exactly iff the Hankel
row space is finite dimensional and has dimension at most `d`. Dimensions
zero and empty alphabets are included. -/
theorem exists_iff_hankel {f : List A → K} {d : ℕ} :
    (∃ M : SharedCore K A (Fin d → K), M.score = f) ↔
      FiniteDimensional K (residualSpace f) ∧ Module.finrank K (residualSpace f) ≤ d := by
  constructor
  · rintro ⟨M, rfl⟩
    exact ⟨M.finite_residualSpace, by simpa using M.finrank_residualSpace_le⟩
  · rintro ⟨hfin, hd⟩
    let := hfin
    have hle : Module.finrank K (residualSpace f) ≤ Module.finrank K (Fin d → K) := by simpa
    obtain ⟨e, he⟩ := (finrank_le_iff_exists_linearMap.mp hle)
    have hp := LinearMap.leftInverse_apply_of_inj (LinearMap.ker_eq_bot.mpr he)
    exact ⟨(residualModel f).embed e e.leftInverse,
      ((residualModel f).embed_score e e.leftInverse hp).trans (residualModel_score f)⟩

end SharedCore
end RigorousNN.Autoregressive
