/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
module

public import RigorousNN.Autoregressive.Evidence.IntervalReread
public import Mathlib.Data.Fintype.Card

/-!
# One - probe interval indexes from walks on a complete graph

Label the prefix endpoints along a context by vertices of a graph. Save each
prefix's parity difference from one class representative, omitting the
representatives themselves. If every pair of classes occurs at the two ends
of a raw cell, its value determines the missing difference of representatives.
This yields an exact one - probe interval index from any covering walk.
-/

@[expose] public section

namespace RigorousNN.Autoregressive.IntervalLayout

open LocalReread LinearReread
open scoped BigOperators

/-- Every pair of different symbols occurs at neighboring endpoints in
one of the two orders; i.e. the label sequence covers the complete graph. -/
def Covers {n : ℕ} {C : Type*} (color : Fin (n + 1) → C) : Prop :=
  ∀ u v, u ≠ v → ∃ i : Fin n,
    (color i.castSucc = u ∧ color i.succ = v) ∨ (color i.castSucc = v ∧ color i.succ = u)

private theorem edge_value {n : ℕ} (i : Fin n) (x : Fin n → ZMod 2) :
    prefixMask i.succ.val ⬝ᵥ x - prefixMask i.castSucc.val ⬝ᵥ x = x i := by
  have step : (prefixMask (n := n) (i.val + 1) - prefixMask i.val : Fin n → ZMod 2) =
      Pi.single i 1 := by
    ext j
    by_cases hh : j = i
    · subst j
      simp [prefixMask]
    · have ne : j.val ≠ i.val := mt Fin.ext hh
      by_cases lt : j.val < i.val
      · simp [prefixMask, lt, Nat.lt_succ_of_lt lt, Pi.single_eq_of_ne hh]
      · simp [prefixMask, lt, show ¬ j.val < i.val + 1 by omega, Pi.single_eq_of_ne hh]
  change prefixMask (i.val + 1) ⬝ᵥ x - prefixMask i.val ⬝ᵥ x = x i
  rw [← sub_dotProduct, step, single_dotProduct, one_mul]

/-- If the `n + 1` prefix endpoints trace a covering walk on `s + 1` colors,
all interval parities can be recovered from exactly `n - s` cached bits and
at most one raw bit. -/
theorem one_read_of_cover {n s : ℕ} (color : Fin (n + 1) → Fin (s + 1))
    (surj : Function.Surjective color) (cov : Covers color) :
    ∃ (encode : (Fin n → ZMod 2) → (Fin (n - s) → ZMod 2))
      (p : (Fin (n - s) → ZMod 2) → Fin (n + 1) → Fin (n + 1) →
        Tree (Fin n) (ZMod 2) (ZMod 2) 1),
      ∀ x a b, (p (encode x) a b).eval x = intervalMask a.val b.val ⬝ᵥ x := by
  classical
  let rep := Function.surjInv surj
  have inv (c) : color (rep c) = c := Function.rightInverse_surjInv surj c
  let K := {t : Fin (n + 1) // t ≠ rep (color t)}
  let R := {t : Fin (n + 1) // t = rep (color t)}
  let e : R ≃ Fin (s + 1) :=
    { toFun := fun t => color t.val
      invFun := fun c => ⟨rep c, by rw [inv]⟩
      left_inv := fun t => Subtype.ext t.property.symm
      right_inv := inv }
  have sz : Fintype.card K = n - s := by
    have hc : Fintype.card R = s + 1 := (Fintype.card_congr e).trans (Fintype.card_fin _)
    have total := Fintype.card_subtype_compl (fun t : Fin (n + 1) => t = rep (color t))
    rw [Fintype.card_fin] at total
    change Fintype.card K = (n + 1) - Fintype.card R at total
    omega
  let index : K ≃ Fin (n - s) := Fintype.equivFinOfCardEq sz
  let v (x : Fin n → ZMod 2) (t : Fin (n + 1)) := prefixMask t.val ⬝ᵥ x
  let encode (x : Fin n → ZMod 2) (i : Fin (n - s)) :=
    let t := (index.symm i).val
    v x t - v x (rep (color t))
  let load (z : Fin (n - s) → ZMod 2) (t : Fin (n + 1)) :=
    if h : t ≠ rep (color t) then z (index ⟨t,h⟩) else 0
  have hload (x t) : load (encode x) t = v x t - v x (rep (color t)) := by
    by_cases hh : t ≠ rep (color t)
    · simp [load, hh, encode]
    · have he := Classical.not_not.mp hh
      simp [load, ← he]
  have build (z : Fin (n - s) → ZMod 2) (a b : Fin (n + 1)) :
      ∃ tree : Tree (Fin n) (ZMod 2) (ZMod 2) 1, ∀ x, encode x = z →
        tree.eval x = v x b - v x a := by
    by_cases he : color a = color b
    · refine ⟨.done (load z b - load z a), ?_⟩
      rintro x rfl
      simp only [Tree.eval, hload, he]
      abel
    obtain ⟨i, hi⟩ := cov _ _ he
    let val (zraw : ZMod 2) := zraw - load z i.succ + load z i.castSucc
    have hval (x) (hx : encode x = z) :
        val (x i) = v x (rep (color i.succ)) - v x (rep (color i.castSucc)) := by
      have edge : v x i.succ - v x i.castSucc = x i := edge_value i x
      simp only [val, ← hx, hload, ← edge]
      abel
    rcases hi with hh | hh
    · refine ⟨.read i (fun raw => .done (load z b - load z a + val raw)), ?_⟩
      rintro x rfl
      simp only [Tree.eval, hval x rfl, hload, hh.1, hh.2]
      abel
    · refine ⟨.read i (fun raw => .done (load z b - load z a - val raw)), ?_⟩
      rintro x rfl
      simp only [Tree.eval, hval x rfl, hload, hh.1, hh.2]
      abel
  refine ⟨encode, fun z a b => (build z a b).choose, fun x a b => ?_⟩
  rw [(build (encode x) a b).choose_spec x rfl, intervalMask, sub_dotProduct]

end RigorousNN.Autoregressive.IntervalLayout
