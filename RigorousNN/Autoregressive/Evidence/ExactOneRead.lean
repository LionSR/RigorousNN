/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
module

public import RigorousNN.Autoregressive.Evidence.LinearReread
public import Mathlib.FieldTheory.Finiteness
public import Mathlib.LinearAlgebra.Quotient.Card

/-!
# A nonlinear binary cache can be linearized for exact one-read queries

Fix a largest prefill fiber. A one-probe tree on that fiber computes an
affine function of a single raw bit. Every linear target agreeing on the
fiber agrees on the direction space of its affine hull after subtracting
the basepoint. Caching the quotient by that direction space uses no more
states and gives an exact one-probe decoder for the whole linear query family.
-/

@[expose] public section

namespace RigorousNN.Autoregressive.ExactOneRead

open LinearReread
open scoped BigOperators

variable {I J S : Type*}

def rawForm : Option I → Module.Dual (ZMod 2) (I → ZMod 2)
  | none => 0
  | some i => LinearMap.proj i

private theorem unary_affine (f : ZMod 2 → ZMod 2) (z : ZMod 2) :
    f z = (f 1 - f 0) * z + f 0 := by
  have cases' : ∀ y : ZMod 2, y = 0 ∨ y = 1 := by decide
  rcases cases' z with hh | hh <;> simp [hh]

private theorem depth_zero {Y : Type*} (t : Tree I (ZMod 2) Y 0) (x z : I → ZMod 2) :
    t.eval x = t.eval z := by
  cases t
  rfl

/-- A single raw binary reply allows only an affine unary function, including
the constant functions. -/
theorem tree_affine (t : Tree I (ZMod 2) (ZMod 2) 1) :
    ∃ (a : Option I) (slope intercept : ZMod 2), ∀ x,
      t.eval x = slope * rawForm a x + intercept := by
  cases t with
  | done v => exact ⟨none, 0, v, fun x => by simp [Tree.eval]⟩
  | read i next =>
    let f (z : ZMod 2) := (next z).eval 0
    refine ⟨some i, f 1 - f 0, f 0, fun x => ?_⟩
    exact (depth_zero (next (x i)) x 0).trans (unary_affine f (x i))

/-- A shared direction space on which every target restricts to zero or a
single coordinate, with a quotient no larger than the original cache. -/
theorem exists_direction [Finite I] [Fintype S]
    (encode : (I → ZMod 2) → S) (q : J → Module.Dual (ZMod 2) (I → ZMod 2))
    (p : S → J → Tree I (ZMod 2) (ZMod 2) 1)
    (h : ∀ x j, (p (encode x) j).eval x = q j x) :
    ∃ H : Submodule (ZMod 2) (I → ZMod 2), Nat.card ((I → ZMod 2) ⧸ H) ≤ Fintype.card S ∧
      ∀ j, ∃ a : Option I, ∀ v ∈ H, q j v = rawForm a v := by
  classical
  let := Fintype.ofFinite I
  let V := I → ZMod 2
  let fiber (s : S) := Finset.univ.filter (fun x : V => encode x = s)
  let : Nonempty S := ⟨encode 0⟩
  obtain ⟨s, _, hmax⟩ := Finset.exists_max_image Finset.univ (fun c => (fiber c).card)
    Finset.univ_nonempty
  have cover : Fintype.card V ≤ Fintype.card S * (fiber s).card := by
    calc
      _ = ∑ c, (fiber c).card := Finset.card_eq_sum_card_fiberwise (fun _ _ => Finset.mem_univ _)
      _ ≤ ∑ _c : S, (fiber s).card := Finset.sum_le_sum hmax
      _ = _ := by simp
  have hpos : 0 < (fiber s).card := Nat.pos_of_mul_pos_left (Fintype.card_pos.trans_le cover)
  obtain ⟨x₀, hx₀⟩ := Finset.card_pos.mp hpos
  let gens : Set V := (fun x : V => x - x₀) '' ↑(fiber s)
  let H := Submodule.span (ZMod 2) gens
  have inH (x : V) (hx : x ∈ fiber s) : x - x₀ ∈ H := Submodule.subset_span ⟨x, hx, rfl⟩
  let embed (x : fiber s) : H := ⟨x.val - x₀, inH _ x.property⟩
  have inj : Function.Injective embed := by
    intro x y he
    apply Subtype.ext
    have eqv : x.val - x₀ = y.val - x₀ := congrArg Subtype.val he
    exact sub_left_inj.mp eqv
  have hsize : (fiber s).card ≤ Nat.card H := by
    simpa [Nat.card_eq_fintype_card] using Nat.card_le_card_of_injective embed inj
  have hcap : Nat.card (V ⧸ H) ≤ Fintype.card S := by
    have hh : Nat.card (V ⧸ H) * Nat.card H ≤ Fintype.card S * Nat.card H := by
      calc
        _ = Fintype.card V := by
          rw [mul_comm, ← H.card_eq_card_quotient_mul_card, Nat.card_eq_fintype_card]
        _ ≤ Fintype.card S * (fiber s).card := cover
        _ ≤ _ := Nat.mul_le_mul_left _ hsize
    exact Nat.le_of_mul_le_mul_right hh (hpos.trans_le hsize)
  refine ⟨H, hcap, fun j => ?_⟩
  obtain ⟨a, c, b, ha⟩ := tree_affine (p s j)
  let diff : Module.Dual (ZMod 2) V := q j - c • rawForm a
  have hconst (x : V) (hx : x ∈ fiber s) : diff x = b := by
    have henc := (Finset.mem_filter.mp hx).2
    have he := h x j
    rw [henc, ha] at he
    change q j x - c * rawForm a x = b
    rw [← he]
    abel
  have vanish : H ≤ diff.ker := by
    apply Submodule.span_le.mpr
    rintro v ⟨x, hx, rfl⟩
    change diff (x - x₀) = 0
    rw [map_sub, hconst x hx, hconst x₀ hx₀, sub_self]
  have hform (v : V) (hv : v ∈ H) : q j v = c * rawForm a v := by
    exact sub_eq_zero.mp (vanish hv : diff v = 0)
  have cases' : ∀ z : ZMod 2, z = 0 ∨ z = 1 := by decide
  rcases cases' c with hc | hc
  · exact ⟨none, fun v hv => by simpa [rawForm, hc] using hform v hv⟩
  · exact ⟨a, fun v hv => by simpa [hc] using hform v hv⟩

/-- An exact linear family served by arbitrary side information and one
binary raw probe can always be served by a linear cache of no greater
cardinality, with a nonadaptive one-coordinate read for each query. -/
theorem linear_cache_suffices [Finite I] [Fintype S]
    (encode : (I → ZMod 2) → S) (q : J → Module.Dual (ZMod 2) (I → ZMod 2))
    (p : S → J → Tree I (ZMod 2) (ZMod 2) 1)
    (h : ∀ x j, (p (encode x) j).eval x = q j x) :
    ∃ H : Submodule (ZMod 2) (I → ZMod 2), Nat.card ((I → ZMod 2) ⧸ H) ≤ Fintype.card S ∧
      ∀ j, exactAfter H.mkQ (q j) 1 := by
  classical
  obtain ⟨H, card, rep⟩ := exists_direction encode q p h
  refine ⟨H, card, fun j => (exactAfter_iff_kernel _ _ 1).mpr ?_⟩
  obtain ⟨a, ha⟩ := rep j
  refine ⟨a.toFinset, by cases a <;> simp, ?_⟩
  intro v hv
  have z : (H.mkQ v, fun i : a.toFinset => v i) = 0 := hv
  have hvH := (Submodule.Quotient.mk_eq_zero H).mp (congrArg Prod.fst z)
  change q j v = 0
  rw [ha v hvH]
  cases a with
  | none => rfl
  | some i => exact congrFun (congrArg Prod.snd z) ⟨i, by simp⟩

end RigorousNN.Autoregressive.ExactOneRead
