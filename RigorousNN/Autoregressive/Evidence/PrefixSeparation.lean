/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
module

public import RigorousNN.Autoregressive.Evidence.IntervalReread

/-!
# The exact prefix-parity cache/read curve

With `r` raw reads per prefix, the minimum number of cached bits for all
prefixes of an `n`-bit context is `floor((n+r)/(2r+1))`. For the converse,
select a prefix endpoint at `r+1+j*(2r+1)` for every full landmark. Each
nonempty sum of such prefix masks has more than `r` ones per selected
endpoint on average. The separation criterion therefore applies to arbitrary
preprocessing and nonlinear adaptive decisions.
-/

@[expose] public section

namespace RigorousNN.Autoregressive.LocalReread

open scoped BigOperators
open LinearReread

/-- The hard prefix endpoints are the first unserved positions to the right of
a run of `r` raw cells and continue every `2r+1` cells. -/
def hardEnd (r j : ℕ) := j * (2 * r + 1) + r + 1

private theorem hardEnd_fits {k n r : ℕ} (fit : k * (2 * r + 1) ≤ n + r)
    (j : Fin k) : hardEnd r j.val ≤ n := by
  have h := Nat.mul_le_mul_right (2 * r + 1) (Nat.succ_le_of_lt j.isLt)
  rw [Nat.succ_mul] at h
  dsimp [hardEnd]
  omega

private def tailBit {k : ℕ} (js : Finset (Fin k)) (j : Fin k) : ZMod 2 :=
  ∑ l ∈ js, if j < l then 1 else 0

private theorem eval_in_window {k n r o : ℕ} (j l : Fin k) (i : Fin n)
    (hi : i.val = j.val * (2 * r + 1) + o) (ho : o < 2 * r + 1) :
    prefixMask (hardEnd r l.val) i =
      (if j < l then 1 else 0) + (if j = l then if o < r + 1 then 1 else 0 else 0) := by
  rcases lt_trichotomy j l with hlt | heq | hgt
  · have hh := Nat.mul_le_mul_right (2 * r + 1) (show j.val + 1 ≤ l.val from hlt)
    rw [Nat.add_mul, Nat.one_mul] at hh
    have hlt' : i.val < hardEnd r l.val := by dsimp [hardEnd]; omega
    simp [prefixMask, hlt', hlt, hlt.ne]
  · subst l
    simp [prefixMask, hardEnd, hi, Nat.add_assoc]
  · have hh := Nat.mul_le_mul_right (2 * r + 1) (show l.val + 1 ≤ j.val from hgt)
    rw [Nat.add_mul, Nat.one_mul] at hh
    have hgt' : ¬ i.val < hardEnd r l.val := by dsimp [hardEnd]; omega
    simp [prefixMask, hgt', hgt.not_gt, hgt.ne']

private theorem sum_in_window {k n r o : ℕ} (js : Finset (Fin k)) (j : Fin k)
    (hj : j ∈ js) (i : Fin n) (hi : i.val = j.val * (2 * r + 1) + o) (ho : o < 2 * r + 1) :
    ∑ l ∈ js, prefixMask (hardEnd r l.val) i =
      tailBit js j + if o < r + 1 then 1 else 0 := by
  simp_rw [eval_in_window j _ i hi ho, Finset.sum_add_distrib]
  simp [tailBit, hj]

private theorem tailBit_last {k : ℕ} (js : Finset (Fin k)) (hne : js.Nonempty) :
    tailBit js (js.max' hne) = 0 := by
  apply Finset.sum_eq_zero
  intro l hl
  simp [not_lt.mpr (js.le_max' _ hl)]

private theorem later_of_tailBit {k : ℕ} (js : Finset (Fin k)) (j : Fin k)
    (h : tailBit js j ≠ 0) : ∃ l ∈ js, j < l := by
  by_contra! hnone
  apply h
  apply Finset.sum_eq_zero
  exact fun l hl => by simp [not_lt.mpr (hnone _ hl)]

/-- Every nonempty combination of the regularly spaced hard prefixes has more
nonzero coordinates than the total available read budget. -/
theorem separated_prefixes {n k r : ℕ} (fit : k * (2 * r + 1) ≤ n + r) :
    Separated (fun j : Fin k => prefixMask (n := n) (hardEnd r j.val)) r := by
  classical
  intro js hne
  let last := js.max' hne
  let D := Option (js × Fin r)
  let tag : D → Fin k
    | none => last
    | some p => p.1.val
  let off : D → ℕ
    | none => r
    | some p => if tailBit js p.1.val = 0 then p.2.val else r + 1 + p.2.val
  have htag (z : D) : tag z ∈ js := by
    cases z with
    | none => exact js.max'_mem hne
    | some p => exact p.1.property
  have hoff (z : D) : off z < 2 * r + 1 := by
    cases z with
    | none => dsimp [off]; omega
    | some p =>
      have hp := p.2.isLt
      dsimp [off]
      split <;> omega
  have hfits (z : D) : (tag z).val * (2 * r + 1) + off z < n := by
    have fits := hardEnd_fits fit (tag z)
    cases z with
    | none => dsimp [tag, off, hardEnd] at *; omega
    | some p =>
      dsimp [tag, off, hardEnd] at fits ⊢
      split
      · have := p.2.isLt
        omega
      · rename_i h
        obtain ⟨l, _, hl⟩ := later_of_tailBit js p.1.val h
        have hlfit := hardEnd_fits fit l
        have sep := Nat.mul_le_mul_right (2 * r + 1) (show p.1.val.val + 1 ≤ l.val from hl)
        rw [Nat.add_mul, Nat.one_mul] at sep
        dsimp [hardEnd] at hlfit
        have := p.2.isLt
        omega
  let pos (z : D) : Fin n := ⟨(tag z).val * (2 * r + 1) + off z, hfits z⟩
  have get_tag {u v : D} (eqv : pos u = pos v) : tag u = tag v := by
    have hv : (tag u).val * (2 * r + 1) + off u = (tag v).val * (2 * r + 1) + off v :=
      congrArg Fin.val eqv
    have hu := hoff u
    have hw := hoff v
    by_contra hne'
    rcases lt_or_gt_of_ne hne' with hlt | hgt
    · have hh := Nat.mul_le_mul_right (2 * r + 1) (show (tag u).val + 1 ≤ (tag v).val from hlt)
      rw [Nat.add_mul, Nat.one_mul] at hh
      omega
    · have hh := Nat.mul_le_mul_right (2 * r + 1) (show (tag v).val + 1 ≤ (tag u).val from hgt)
      rw [Nat.add_mul, Nat.one_mul] at hh
      omega
  have inj : Function.Injective pos := by
    intro u v he
    have ht := get_tag he
    have ho : off u = off v := by
      have hv : (tag u).val * (2 * r + 1) + off u = (tag v).val * (2 * r + 1) + off v :=
        congrArg Fin.val he
      rw [ht] at hv
      exact Nat.add_left_cancel hv
    cases u with
    | none =>
      cases v with
      | none => rfl
      | some v =>
        dsimp [off] at ho
        have := v.2.isLt
        split at ho <;> omega
    | some u =>
      cases v with
      | none =>
        dsimp [off] at ho
        have := u.2.isLt
        split at ho <;> omega
      | some v =>
        have hfirst : u.1 = v.1 := Subtype.ext ht
        have hsecond : u.2 = v.2 := by
          apply Fin.ext
          dsimp [off] at ho
          rw [hfirst] at ho
          split at ho <;> omega
        exact congrArg some (Prod.ext hfirst hsecond)
  have active (z : D) : (∑ j ∈ js, prefixMask (hardEnd r j.val) (pos z)) ≠ 0 := by
    rw [sum_in_window js (tag z) (htag z) (pos z) rfl (hoff z)]
    cases z with
    | none => simp [off, tag, last, tailBit_last js hne]
    | some p =>
      have hp := p.2.isLt
      by_cases ht : tailBit js p.1.val = 0
      · simp [tag, off, ht, show p.2.val < r + 1 by omega]
      · simp [tag, off, ht, show ¬r + 1 + p.2.val ≤ r by omega]
  have bounded := Finset.card_le_card_of_injOn (s := (Finset.univ : Finset D))
    (t := Finset.univ.filter (fun i : Fin n => (∑ j ∈ js, prefixMask (hardEnd r j.val) i) ≠ 0))
    pos (fun z _ => Finset.mem_filter.mpr ⟨Finset.mem_univ _, active z⟩) inj.injOn
  simpa [D] using bounded

/-- The checkpoint upper bound for prefix parity is optimal at every input
length and budget, even against arbitrary nonlinear prefill and adaptive reads. -/
theorem prefix_state_lower_bound {S : Type*} [Fintype S] (n r : ℕ)
    (cache : (Fin n → ZMod 2) → S)
    (p : S → Fin (n + 1) → Tree (Fin n) (ZMod 2) (ZMod 2) r)
    (correct : ∀ x t, (p (cache x) t).eval x = prefixMask t.val ⬝ᵥ x) :
    2 ^ ((n + r) / (2 * r + 1)) ≤ Fintype.card S := by
  let k := (n + r) / (2 * r + 1)
  have fit : k * (2 * r + 1) ≤ n + r := Nat.div_mul_le_self _ _
  let ep (j : Fin k) : Fin (n + 1) := ⟨hardEnd r j.val, Nat.lt_succ_of_le (hardEnd_fits fit j)⟩
  have lower := exact_state_lower_bound _ r (separated_prefixes fit)
    cache (fun s j => p s (ep j)) (fun x j => correct x (ep j))
  simpa [k] using lower

end RigorousNN.Autoregressive.LocalReread
