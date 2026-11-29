/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
module

public import RigorousNN.Autoregressive.Evidence.ExactOneRead
public import RigorousNN.Autoregressive.Evidence.IntervalReread
public import Mathlib.LinearAlgebra.FreeModule.Finite.Matrix
public import Mathlib.LinearAlgebra.Matrix.Dual

/-!
# One raw read for all interval parities

Restrict all prefix parities to a direction space of a cache fiber. They span
its dual, and every pairwise sum must be zero or one of the raw coordinates.
Among independent prefixes, all one- and two-element subset sums are distinct.
This limits the number of bits one probe can save to order square root of the
context length, including arbitrary nonlinear prefill.
-/

@[expose] public section

namespace RigorousNN.Autoregressive.IntervalOneRead

open LinearReread ExactOneRead LocalReread
open scoped BigOperators

/-- A spanning set containing zero and all its pairwise sums needs room for
all one- and two-element subset sums of a basis chosen from that set. -/
theorem pair_sum_count {U I J : Type*} [AddCommGroup U] [Module (ZMod 2) U]
    [Fintype I] [Finite J] (p : J → U) (raw : I → U)
    (spans : Submodule.span (ZMod 2) (Set.range p) = ⊤) (hz : ∃ j, p j = 0)
    (pair : ∀ j l, p j + p l = 0 ∨ ∃ i, p j + p l = raw i) :
    Module.finrank (ZMod 2) U + (Module.finrank (ZMod 2) U).choose 2 ≤ Fintype.card I := by
  classical
  obtain ⟨K, f, hf, hspan, hind⟩ := exists_linearIndependent' (ZMod 2) p
  let : Finite K := Finite.of_injective f hf
  let := Fintype.ofFinite K
  let b : Module.Basis K (ZMod 2) U := Module.Basis.mk hind (by rw [hspan, spans])
  have basis_value (i : K) : b i = p (f i) := by simp [b]
  let value (t : Finset K) := ∑ i ∈ t, b i
  have eval (t : Finset K) (j : K) : b.repr (value t) j = if j ∈ t then 1 else 0 := by
    simp [value, Finsupp.single_apply]
  have inj : Function.Injective value := by
    intro t u he
    apply Finset.ext
    intro j
    have h := congrArg (fun v => b.repr v j) he
    rw [eval, eval] at h
    by_cases ht : j ∈ t <;> by_cases hu : j ∈ u <;> simp_all
  let outputs := insert (0 : U) (Finset.univ.image raw)
  have into (j l) : p j + p l ∈ outputs := by
    rcases pair j l with he | ⟨i, hi⟩
    · simp [outputs, he]
    · simp [outputs, hi]
  have inout (t : Finset K) (ht : t.card ≤ 2) : value t ∈ outputs := by
    by_cases h0 : t = ∅
    · simp [value, h0, outputs]
    have hpos := Finset.card_pos.mpr (Finset.nonempty_iff_ne_empty.mpr h0)
    by_cases h1 : t.card = 1
    · obtain ⟨j, rfl⟩ := Finset.card_eq_one.mp h1
      obtain ⟨a, ha⟩ := hz
      simpa [ha, value, basis_value] using into (f j) a
    · have two : t.card = 2 := by omega
      obtain ⟨j, l, hne, rfl⟩ := Finset.card_eq_two.mp two
      simpa [value, basis_value, hne] using into (f j) (f l)
  have bound : Fintype.card (Evidence.LowSupport K 2) ≤ outputs.card := by
    rw [← Finset.card_univ]
    apply Finset.card_le_card_of_injOn (fun t : Evidence.LowSupport K 2 => value t.val)
    · exact fun t _ => inout t.val t.property
    · exact (inj.comp Subtype.val_injective).injOn
  have upper : outputs.card ≤ Fintype.card I + 1 :=
    (Finset.card_insert_le _ _).trans (Nat.add_le_add_right
      (Finset.card_image_le.trans_eq Finset.card_univ) 1)
  rw [Evidence.card_lowSupport, Evidence.binaryVolume] at bound
  simp only [Finset.sum_range_succ, Finset.sum_range_zero, Nat.choose_zero_right,
    Nat.choose_one_right, zero_add] at bound
  rw [Module.finrank_eq_card_basis b]
  omega

private abbrev V (n : ℕ) := Fin n → ZMod 2

private def pref {n : ℕ} (H : Submodule (ZMod 2) (V n)) (t : Fin (n + 1)) :
    Module.Dual (ZMod 2) H :=
  (dotProductEquiv (ZMod 2) (Fin n) (prefixMask t.val)).comp H.subtype

private def coord {n : ℕ} (H : Submodule (ZMod 2) (V n)) (i : Fin n) :
    Module.Dual (ZMod 2) H :=
  (LinearMap.proj i).comp H.subtype

private theorem prefix_succ {n : ℕ} (i : Fin n) :
    (prefixMask (n := n) (i.val + 1) - prefixMask i.val : V n) = Pi.single i 1 := by
  ext j
  by_cases hi : j = i
  · subst j
    simp [prefixMask]
  · have hne : j.val ≠ i.val := (mt Fin.ext hi)
    by_cases hlt : j.val < i.val
    · simp [prefixMask, hlt, Nat.lt_succ_of_lt hlt, Pi.single_eq_of_ne hi]
    · simp [prefixMask, hlt, show ¬ j.val < i.val + 1 by omega, Pi.single_eq_of_ne hi]

private theorem prefix_spans {n : ℕ} (H : Submodule (ZMod 2) (V n)) :
    Submodule.span (ZMod 2) (Set.range (pref H)) = ⊤ := by
  classical
  let U := Submodule.span (ZMod 2) (Set.range (pref H))
  have mem (i : Fin n) : coord H i ∈ U := by
    let lo : Fin (n + 1) := ⟨i.val, by omega⟩
    let hi : Fin (n + 1) := ⟨i.val + 1, by omega⟩
    have hh : pref H hi - pref H lo = coord H i := by
      ext v
      change prefixMask (i.val + 1) ⬝ᵥ v.val - prefixMask i.val ⬝ᵥ v.val = v.val i
      rw [← sub_dotProduct, prefix_succ, single_dotProduct, one_mul]
    rw [← hh]
    exact U.sub_mem (Submodule.subset_span ⟨hi, rfl⟩) (Submodule.subset_span ⟨lo, rfl⟩)
  apply top_unique
  intro a _
  obtain ⟨g, hg⟩ := LinearMap.dualMap_surjective_of_injective H.injective_subtype a
  have rep : a = ∑ i : Fin n, coefficient g i • coord H i := by
    ext v
    rw [← hg]
    change g v.val = _
    rw [apply_eq_sum_coefficients]
    simp [coord, mul_comm, smul_eq_mul]
  rw [rep]
  exact Submodule.sum_mem U (fun i _ => U.smul_mem _ (mem i))

/-- Restricting the prefix forms to the direction space of a largest cache fiber gives
a spanning walk. Every pair difference occurs on a physical step or vanishes. -/
theorem exists_interval_direction_walk {n : ℕ} {S : Type*} [Fintype S]
    (encode : (Fin n → ZMod 2) → S)
    (p : S → Fin (n + 1) → Fin (n + 1) → Tree (Fin n) (ZMod 2) (ZMod 2) 1)
    (h : ∀ x a b, (p (encode x) a b).eval x = intervalMask a.val b.val ⬝ᵥ x) :
    ∃ (H : Submodule (ZMod 2) (Fin n → ZMod 2))
      (v : Fin (n + 1) → Module.Dual (ZMod 2) H),
      Nat.card ((Fin n → ZMod 2) ⧸ H) ≤ Fintype.card S ∧
      Submodule.span (ZMod 2) (Set.range v) = ⊤ ∧ v 0 = 0 ∧
      ∀ a b, v a + v b = 0 ∨ ∃ i : Fin n,
        v a + v b = v i.castSucc + v i.succ := by
  classical
  let q (j : Fin (n + 1) × Fin (n + 1)) :=
    dotProductEquiv (ZMod 2) (Fin n) (intervalMask j.1.val j.2.val)
  obtain ⟨H, hsize, rep⟩ := exists_direction encode q (fun s j => p s j.1 j.2)
    (fun x j => h x j.1 j.2)
  have hz : pref H (0 : Fin (n + 1)) = 0 := by
    ext v
    change prefixMask 0 ⬝ᵥ v.val = 0
    simp [prefixMask, dotProduct]
  have pair (a b : Fin (n + 1)) : pref H a + pref H b = 0 ∨
      ∃ i, pref H a + pref H b = coord H i := by
    obtain ⟨opt, ho⟩ := rep (a, b)
    have pform (v : H) : (pref H a + pref H b) v = q (a, b) v.val := by
      change prefixMask a.val ⬝ᵥ v.val + prefixMask b.val ⬝ᵥ v.val =
        intervalMask a.val b.val ⬝ᵥ v.val
      rw [intervalMask, sub_dotProduct]
      exact (by decide : ∀ x y : ZMod 2, x + y = y - x) _ _
    cases opt with
    | none =>
      left
      ext v
      exact (pform v).trans (ho v.val v.property)
    | some i =>
      right
      refine ⟨i, ?_⟩
      ext v
      exact (pform v).trans (ho v.val v.property)
  refine ⟨H, pref H, hsize, prefix_spans H, hz, fun a b => ?_⟩
  rcases pair a b with z | ⟨i, hh⟩
  · exact Or.inl z
  · refine Or.inr ⟨i, ?_⟩
    rw [hh]
    ext v
    change v.val i = prefixMask i.val ⬝ᵥ v.val + prefixMask (i.val + 1) ⬝ᵥ v.val
    rw [(by decide : ∀ x y : ZMod 2, x + y = y - x) _ _, ← sub_dotProduct,
      prefix_succ, single_dotProduct, one_mul]

/-- Every exact one-probe interval index has a hidden linear direction of dimension
`d` and can save at most a triangular number's inverse in cache bits. -/
theorem interval_one_read_card {n : ℕ} {S : Type*} [Fintype S]
    (encode : (Fin n → ZMod 2) → S)
    (p : S → Fin (n + 1) → Fin (n + 1) → Tree (Fin n) (ZMod 2) (ZMod 2) 1)
    (h : ∀ x a b, (p (encode x) a b).eval x = intervalMask a.val b.val ⬝ᵥ x) :
    ∃ d ≤ n, d + d.choose 2 ≤ n ∧ 2 ^ (n - d) ≤ Fintype.card S := by
  classical
  obtain ⟨H, v, hsize, span, hz, pair⟩ := exists_interval_direction_walk encode p h
  let d := Module.finrank (ZMod 2) H
  have dim := H.finrank_quotient_add_finrank
  rw [Module.finrank_pi, Fintype.card_fin] at dim
  have hd : d ≤ n := by dsimp [d]; omega
  have qdim : Module.finrank (ZMod 2) ((Fin n → ZMod 2) ⧸ H) = n - d := by
    dsimp [d]
    omega
  have cnt := pair_sum_count v (fun i : Fin n => v i.castSucc + v i.succ) span ⟨0, hz⟩ pair
  rw [Module.finrank_linearMap_self, Fintype.card_fin] at cnt
  refine ⟨d, hd, cnt, ?_⟩
  rw [Module.natCard_eq_pow_finrank (K := ZMod 2), qdim, Nat.card_eq_fintype_card,
    ZMod.card] at hsize
  exact hsize

/-- For an `m`-bit cache, saving `n-m` raw bits costs at least one cell for
every singleton and every unordered pair of saved directions. -/
theorem interval_one_read_bits {n m : ℕ}
    (encode : (Fin n → ZMod 2) → (Fin m → ZMod 2))
    (p : (Fin m → ZMod 2) → Fin (n + 1) → Fin (n + 1) →
      Tree (Fin n) (ZMod 2) (ZMod 2) 1)
    (h : ∀ x a b, (p (encode x) a b).eval x = intervalMask a.val b.val ⬝ᵥ x) :
    (n - m) + (n - m).choose 2 ≤ n := by
  obtain ⟨d, _, hcount, hsize⟩ := interval_one_read_card encode p h
  simp only [Fintype.card_fun, ZMod.card, Fintype.card_fin] at hsize
  have hdim := (Nat.pow_le_pow_iff_right (by decide : 1 < 2)).mp hsize
  have hle : n - m ≤ d := by omega
  exact (Nat.add_le_add hle (Nat.choose_le_choose 2 hle)).trans hcount

end RigorousNN.Autoregressive.IntervalOneRead
