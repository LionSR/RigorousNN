/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
module

public import RigorousNN.Autoregressive.Evidence.AdaptiveRead
public import RigorousNN.Autoregressive.Evidence.LinearReread
public import Mathlib.Logic.Equiv.Option

/-!
# Adaptive probes to finite-precision word cells

Each physical cell may be a question-independent, precomputed function of
the entire input. A read returns one alphabet symbol at the selected cell.
For `L` addressed cells with `B` possible values each, the key dictionary size
at `r` adaptive reads is the volume of a `B`-ary Hamming ball, independently
of how the cells were computed.
-/

@[expose] public section

open scoped BigOperators
open RigorousNN.Autoregressive.LinearReread (Tree)

namespace RigorousNN.Autoregressive.Evidence

/-- A degree-limited set of cells with one nondefault label assigned to every
selected cell. The full cell alphabet is `Option Label`. -/
abbrev WordFeature (I Label : Type*) (r : ℕ) := (u : LowSupport I r) × (u.val → Label)

/-- The dimension of square-free, cellwise categorical features at a read
cutoff. `alphabet` includes the reference symbol. -/
def wordVolume (cells alphabet r : ℕ) : ℕ :=
  ∑ j ∈ Finset.range (r + 1), cells.choose j * (alphabet - 1) ^ j

theorem card_wordFeature (I Label : Type*) [Fintype I] [DecidableEq I] [Fintype Label] (r : ℕ) :
    Fintype.card (WordFeature I Label r) =
      wordVolume (Fintype.card I) (Fintype.card Label + 1) r := by
  simp only [WordFeature, Fintype.card_sigma, Fintype.card_fun, Fintype.card_coe,
    wordVolume, Nat.add_sub_cancel]
  exact sum_lowSupport_by_size I r (fun k => Fintype.card Label ^ k)

/-- All selected word values agree with the labels in this categorical feature. -/
def WordFeature.Matches {I Label : Type*} {r : ℕ} (w : WordFeature I Label r)
    (data : I → Option Label) : Prop :=
  ∀ i : w.1.val, data i.val = some (w.2 i)

/-- Categorical monomials are indicators of simultaneous matching labels at
their chosen cells. -/
noncomputable def wordMonomial {I Label : Type*} {r : ℕ}
    (data : I → Option Label) (w : WordFeature I Label r) : ℂ :=
  by classical exact if WordFeature.Matches w data then 1 else 0

private def retain {I Label : Type*} {r : ℕ} (w : WordFeature I Label r) :
    WordFeature I Label (r + 1) :=
  ⟨⟨w.1, Nat.le_succ_of_le w.1.property⟩, w.2⟩

private def extendLabel {I Label : Type*} [DecidableEq I] {r : ℕ}
    (i : I) (b : Label) (w : WordFeature I Label r) : WordFeature I Label (r + 1) :=
  ⟨⟨insert i w.1.val, (Finset.card_insert_le _ _).trans (Nat.succ_le_succ w.1.property)⟩,
    fun j => if h : j.val = i then b
      else w.2 ⟨j.val, (Finset.mem_insert.mp j.property).resolve_left h⟩⟩

private def compatible {I Label : Type*} {r : ℕ} (i : I) (b : Label)
    (w : WordFeature I Label r) : Prop := ∀ h : i ∈ w.1.val, w.2 ⟨i, h⟩ = b

private theorem satisfies_extend {I Label : Type*} [DecidableEq I] {r : ℕ}
    (i : I) (b : Label) (w : WordFeature I Label r) (data : I → Option Label) :
    compatible i b w ∧ WordFeature.Matches (extendLabel i b w) data ↔
      data i = some b ∧ WordFeature.Matches w data := by
  constructor
  · rintro ⟨hc, hs⟩
    have hi := hs ⟨i, Finset.mem_insert_self _ _⟩
    simp only [extendLabel, ↓reduceDIte] at hi
    refine ⟨hi, fun j => ?_⟩
    by_cases hj : j.val = i
    · obtain ⟨j, hjmem⟩ := j
      change j = i at hj
      subst j
      simpa [hc hjmem] using hi
    · simpa [extendLabel, hj] using hs ⟨j.val, Finset.mem_insert_of_mem j.property⟩
  · rintro ⟨hi, hs⟩
    refine ⟨fun h => Option.some.inj ((hs ⟨i, h⟩).symm.trans hi), fun j => ?_⟩
    by_cases hj : j.val = i
    · simp [extendLabel, hj, hi]
    · have hmem : j.val ∈ w.1.val := by simpa [extendLabel, hj] using j.property
      simpa [extendLabel, hj] using hs ⟨j.val, hmem⟩

private noncomputable def guardedWeight {I Label : Type*} {r : ℕ}
    (i : I) (b : Label) (weights : WordFeature I Label r → ℂ) (u : WordFeature I Label r) : ℂ :=
  by classical exact if compatible i b u then weights u else 0

private theorem sum_extendLabel {I Label : Type*} [Fintype I] [Fintype Label]
    [DecidableEq I] [DecidableEq Label] {r : ℕ}
    (i : I) (b : Label) (data : I → Option Label) (weights : WordFeature I Label r → ℂ) :
    (∑ v, wordMonomial data v * pushCoeff (extendLabel i b)
      (guardedWeight i b weights) v) =
      if data i = some b then ∑ u, wordMonomial data u * weights u else 0 := by
  classical
  rw [sum_pushCoeff]
  have hterm (u : WordFeature I Label r) :
      wordMonomial data (extendLabel i b u) * guardedWeight i b weights u =
      (if data i = some b then wordMonomial data u * weights u else 0) := by
    have h := satisfies_extend i b u data
    simp only [wordMonomial, guardedWeight]
    split_ifs <;> simp_all
  simp_rw [hterm]
  exact Finset.sum_ite_irrel _ _ _ _ |>.trans (by simp)

private theorem sum_pick_nondefault {Label : Type*} [Fintype Label] [DecidableEq Label]
    (a : Option Label) (f : Label → ℂ) :
    (∑ b : Label, if a = some b then f b else 0) = a.elim 0 f := by
  cases a <;> simp

/-- A categorical read with a finite alphabet increases the degree in cell
indicators by at most one, including when it revisits an earlier address. -/
theorem wordTree_expansion {I Label O : Type*} [Fintype I] [DecidableEq I] [Fintype Label] {r : ℕ}
    (t : Tree I (Option Label) O r) (out : O → ℂ) :
    ∃ w : WordFeature I Label r → ℂ, ∀ data : I → Option Label,
      out (t.eval data) = ∑ u, wordMonomial data u * w u := by
  classical
  induction t with
  | @done r y =>
    let empty : WordFeature I Label r :=
      ⟨⟨∅, by simp⟩, fun i => False.elim (Finset.notMem_empty i.val i.property)⟩
    refine ⟨fun v => if empty = v then out y else 0, fun data => ?_⟩
    simp [Tree.eval, mul_ite, wordMonomial, WordFeature.Matches, empty]
  | @read r i next ih =>
    choose w hw using ih
    let delta (b : Label) (u : WordFeature I Label r) := w (some b) u - w none u
    refine ⟨fun v => pushCoeff retain (w none) v +
      ∑ b : Label, pushCoeff (extendLabel i b) (guardedWeight i b (delta b)) v,
      fun data => ?_⟩
    simp_rw [mul_add, Finset.mul_sum, Finset.sum_add_distrib]
    rw [sum_pushCoeff, Finset.sum_comm (s := (Finset.univ : Finset (WordFeature I Label (r + 1))))
      (t := (Finset.univ : Finset Label))]
    simp_rw [sum_extendLabel]
    rw [sum_pick_nondefault]
    have hret (u : WordFeature I Label r) :
        wordMonomial data (retain u) = wordMonomial data u := rfl
    simp only [hret, ← hw]
    cases h : data i with
    | none => simp [Tree.eval, h]
    | some b =>
      simp only [Tree.eval, h, Option.elim_some, delta, mul_sub, Finset.sum_sub_distrib, ← hw]
      abel


private theorem option_probe_rank_le {X J S I Label O : Type*} [Fintype J] [Fintype S]
    [Fintype I] [Fintype Label] {r : ℕ} (encode : X → S) (stored : X → I → Option Label)
    (protocol : S → J → Tree I (Option Label) O r) (out : O → ℂ) :
    (Matrix.of fun x j => out ((protocol (encode x) j).eval (stored x))).rank ≤
      Fintype.card S * wordVolume (Fintype.card I) (Fintype.card Label + 1) r := by
  classical
  choose w hw using fun s j => wordTree_expansion (protocol s j) out
  let E : Matrix X (S × WordFeature I Label r) ℂ :=
    Matrix.of fun x p => if encode x = p.1 then wordMonomial (stored x) p.2 else 0
  let G : Matrix (S × WordFeature I Label r) J ℂ := Matrix.of fun p j => w p.1 j p.2
  have he : (Matrix.of fun x j => out ((protocol (encode x) j).eval (stored x))) = E * G := by
    ext x j
    rw [Matrix.mul_apply, Fintype.sum_prod_type]
    simp [E, G, ite_mul, Finset.sum_ite_irrel, hw]
  rw [he]
  simpa only [Fintype.card_prod, card_wordFeature] using
    (Matrix.rank_mul_le_left E G).trans E.rank_le_card_width

private def relabelTree {I A B O : Type*} {r : ℕ} (f : B → A) (t : Tree I A O r) : Tree I B O r :=
  match t with
  | .done y => .done y
  | .read i next => .read i (fun b => relabelTree f (next (f b)))

private theorem relabelTree_eval {I A B O : Type*} {r : ℕ} (f : B → A)
    (t : Tree I A O r) (data : I → B) :
    (relabelTree f t).eval data = t.eval (f ∘ data) := by
  induction t with
  | done => rfl
  | read i next ih => exact ih (f (data i))

/-- Any `r` adaptive addressed reads from `L` cells of alphabet size `B`,
together with any question-independent `S`-state summary, have output
matrix rank at most `S · ∑_{j≤r} choose(L,j) (B-1)^j`. The cell table may be
any question-independent encoding of the input and may contain redundant
or globally mixed information. -/
theorem word_probe_rank_le {X J S I A O : Type*} [Fintype J] [Fintype S] [Fintype I]
    [Fintype A] [Nonempty A] {r : ℕ} (encode : X → S) (stored : X → I → A)
    (protocol : S → J → Tree I A O r) (out : O → ℂ) :
    (Matrix.of fun x j => out ((protocol (encode x) j).eval (stored x))).rank ≤
      Fintype.card S * wordVolume (Fintype.card I) (Fintype.card A) r := by
  classical
  let base := Classical.choice ‹Nonempty A›
  let e := Equiv.optionSubtypeNe base
  let cells (x : X) (i : I) := e.symm (stored x i)
  let decoder (s : S) (j : J) := relabelTree e (protocol s j)
  have he (x : X) (j : J) :
      (decoder (encode x) j).eval (cells x) = (protocol (encode x) j).eval (stored x) := by
    simp [decoder, relabelTree_eval, cells, Function.comp_def]
  have hcard : Fintype.card {a : A // a ≠ base} + 1 = Fintype.card A := by
    simpa only [Fintype.card_option] using Fintype.card_congr e
  simpa only [he, hcard] using option_probe_rank_le encode cells decoder out


/-- Addresses with nondefault symbols in a word table. -/
def nondefaultSupport {I A : Type*} [Fintype I] [DecidableEq A] (base : A)
    (data : I → A) : Finset I :=
  Finset.univ.filter fun i => data i ≠ base

private noncomputable def realizeFeature {I A : Type*} [DecidableEq I] (base : A) {r : ℕ}
    (w : WordFeature I {a : A // a ≠ base} r) (i : I) : A :=
  if h : i ∈ w.1.val then (w.2 ⟨i, h⟩).val else base

private theorem support_realizeFeature {I A : Type*} [Fintype I] [DecidableEq I] [DecidableEq A]
    (base : A) {r : ℕ} (w : WordFeature I {a : A // a ≠ base} r) :
    nondefaultSupport base (realizeFeature base w) = w.1.val := by
  ext i
  by_cases h : i ∈ w.1.val
  · simp [nondefaultSupport, realizeFeature, h, (w.2 ⟨i, h⟩).property]
  · simp [nondefaultSupport, realizeFeature, h]

/-- Count all categorical words with at most `r` nondefault cells. -/
theorem count_nondefaultSupport (I A : Type*) [Fintype I] [Fintype A]
    [DecidableEq I] [DecidableEq A]
    (base : A) (r : ℕ) :
    (Finset.univ.filter fun data : I → A => (nondefaultSupport base data).card ≤ r).card =
      wordVolume (Fintype.card I) (Fintype.card A) r := by
  let sparse := {data : I → A // (nondefaultSupport base data).card ≤ r}
  let map (w : WordFeature I {a : A // a ≠ base} r) : sparse :=
    ⟨realizeFeature base w, by rw [support_realizeFeature]; exact w.1.property⟩
  have inj : Function.Injective map := by
    rintro ⟨s, l⟩ ⟨t, m⟩ hm
    have he := congrArg Subtype.val hm
    change realizeFeature base ⟨s, l⟩ = realizeFeature base ⟨t, m⟩ at he
    have hs := congrArg (nondefaultSupport base) he
    simp only [support_realizeFeature] at hs
    obtain rfl : s = t := Subtype.ext hs
    congr 1
    funext j
    apply Subtype.ext
    simpa [realizeFeature, j.property] using congrFun he j.val
  have surj : Function.Surjective map := by
    intro data
    let u : LowSupport I r := ⟨nondefaultSupport base data.val, data.property⟩
    let l (j : u.val) : {a : A // a ≠ base} := ⟨data.val j.val, (Finset.mem_filter.mp j.property).2⟩
    refine ⟨⟨u, l⟩, Subtype.ext (funext fun i => ?_)⟩
    change realizeFeature base ⟨u, l⟩ i = data.val i
    by_cases h : data.val i = base <;> simp [realizeFeature, u, l, nondefaultSupport, h]
  have e := Equiv.ofBijective map ⟨inj, surj⟩
  have hc : Fintype.card {a : A // a ≠ base} + 1 = Fintype.card A := by
    simpa only [Fintype.card_option] using Fintype.card_congr (Equiv.optionSubtypeNe base)
  rw [← Fintype.card_subtype, ← Fintype.card_congr e, card_wordFeature, hc]

end RigorousNN.Autoregressive.Evidence
