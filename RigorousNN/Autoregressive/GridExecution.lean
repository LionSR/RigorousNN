/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
module

public import RigorousNN.Autoregressive.QuantizedGrid

/-! # Executing the rounded decoder with a retained prefix

The recursive mathematical definition specifies one token at a time. This
implementation appends each token to an array and uses that array for all
subsequent attention reads. An explicit enumeration supplies the vocabulary.
-/

@[expose] public section

namespace RigorousNN.Autoregressive.GridTransformer

open GridSchedule GridRetrieval

variable {A : Type*} [DecidableEq A] [Inhabited A]

/-- Prefix of the stabilized rounded-exponential decoder. -/
def roundedPrefix {w : ℕ} (hw : 0 < w) (alphabet : List A) (rule : A → A → A → A)
    (blank : A) (lastRow : ℕ) (prompt : Site w → A) : (k : ℕ) → Vector A k
  | 0 => #v[]
  | k + 1 =>
    let prev := roundedPrefix hw alphabet rule blank lastRow prompt k
    let s := atSlot hw k
    let letter := if s.row ≤ lastRow then prompt s
      else roundedNext hw alphabet rule blank prev.get (s.row - 1) s.point.2
    prev.push letter

theorem roundedPrefix_get {w : ℕ} (hw : 0 < w) (alphabet : List A) (rule : A → A → A → A)
    (blank : A) (lastRow : ℕ) (prompt : Site w → A) (k : ℕ) (i : Fin k) :
    (roundedPrefix hw alphabet rule blank lastRow prompt k).get i =
      roundedGenerate hw alphabet rule blank lastRow prompt i.val := by
  induction k with
  | zero => exact Fin.elim0 i
  | succ k ih =>
    by_cases hi : i.val < k
    · change (_ : Vector A (k + 1))[i.val] = _
      rw [roundedPrefix, Vector.getElem_push_lt hi]
      exact ih ⟨_, hi⟩
    · have he : i = Fin.last k := Fin.ext (by simp; omega)
      subst i
      change (_ : Vector A (k + 1))[k] = roundedGenerate hw alphabet rule blank lastRow prompt k
      rw [roundedPrefix, Vector.getElem_push_eq, roundedGenerate]
      split
      · rfl
      · congr 1
        exact funext ih

/-- An explicit finite enumeration equivalent to the one used by the exact
decoder. The witness only changes the order of finite sums and the scan of
a one-hot vector. -/
private theorem list_find_bit {alphabet : List A} {a : A} (ha : a ∈ alphabet) :
    (alphabet.find? (fun b => decide (a = b))).getD default = a := by
  induction alphabet with
  | nil => simp at ha
  | cons b xs ih =>
    by_cases he : a = b
    · simp [he]
    · simp [he, ih ((List.mem_cons.mp ha).resolve_left he)]

omit [Inhabited A] in
private theorem three_bits {w k : ℕ} (hw : 0 < w) (blank : A) (letters : Fin k → A)
    (t : ℕ) (y : ℤ) :
    ∃ c : A, ∀ a, readBits hw letters blank t y a = if c = a then 1 else 0 := by
  let pos := fun j : Fin k => (atSlot hw j.val).point
  have hi : Function.Injective pos := (position_injective hw).comp Fin.val_injective
  by_cases hit : ∃ j, pos j = ((t : ℤ), y)
  · obtain ⟨j, hj⟩ := hit
    exact ⟨letters j, fun a => fixedSymbolBit_hit _ pos _ _ a hi j hj⟩
  · exact ⟨blank, fun a => fixedSymbolBit_miss _ pos _ _ a hi fun j he => hit ⟨j, he⟩⟩

/-- Iteration may supply the vocabulary in any order and uses each symbol once. -/
theorem roundedNext_enum [Fintype A] {w k : ℕ} (hw : 0 < w) (alphabet : List A)
    (hd : alphabet.Nodup) (hc : ∀ a, a ∈ alphabet) (rule : A → A → A → A)
    (blank : A) (letters : Fin k → A) (t : ℕ) (x : ℤ) :
    roundedNext hw alphabet rule blank letters t x = nextLetter hw rule blank letters t x := by
  have perm := (List.perm_ext_iff_of_nodup hd (Finset.nodup_toList (Finset.univ : Finset A))).mpr
    (fun a => by simp [hc])
  have sum_enum (f : A → ℚ) : (alphabet.map f).sum = ∑ a, f a := by
    rw [(perm.map f).sum_eq, Finset.sum_map_toList]
  let read (y : ℤ) (a : A) := roundedAverage
    (rawScore ((t : ℤ), y) (fun j => (atSlot hw j.val).point))
    (fun j => if Fin.cases blank letters j = a then 1 else 0)
  have hr (y : ℤ) (a : A) : (read y a : ℝ) = readBits hw letters blank t y a :=
    roundedAverage_eq_bit _ _ _ _ _ ((position_injective hw).comp Fin.val_injective)
  obtain ⟨l, hl⟩ := three_bits hw blank letters t (x - 1)
  obtain ⟨c, hm⟩ := three_bits hw blank letters t x
  obtain ⟨r, hr'⟩ := three_bits hw blank letters t (x + 1)
  let g := ruleLogit rule (readBits hw letters blank t (x - 1)) (readBits hw letters blank t x)
    (readBits hw letters blank t (x + 1))
  have hg (a : A) : g a = if rule l c r = a then 1 else 0 := by
    simpa only [g, funext hl, funext hm, funext hr'] using ruleLogit_exact rule l c r a
  let F (a u v z : A) : ℚ := if rule u v z = a then
    max (read (x - 1) u + read x v + read (x + 1) z - 2) 0 else 0
  have hf (a : A) : ((∑ u, ∑ v, ∑ z, F a u v z : ℚ) : ℝ) = g a := by
    push_cast
    simp [F, g, ruleLogit, apply_ite (fun q : ℚ => (q : ℝ)), hr]
  have bit (a : A) : decide ((1 / 2 : ℚ) <
      (alphabet.map fun u => (alphabet.map fun v => (alphabet.map fun z => F a u v z).sum).sum).sum)
      = decide (rule l c r = a) := by
    simp only [sum_enum]
    congr 1
    rw [← Rat.cast_lt (K := ℝ), hf, hg]
    by_cases he : rule l c r = a <;> norm_num [he]
  change (alphabet.find? _).getD default = AttentionMachine.decodeSymbol (g)
  rw [funext bit]
  have hsel : (fun a => decide ((1 / 2 : ℝ) < g a)) = (fun a => decide (rule l c r = a)) := by
    funext a
    rw [hg]
    by_cases he : rule l c r = a <;> norm_num [he]
  rw [AttentionMachine.decodeSymbol, hsel, list_find_bit (hc _), list_find_bit (by simp)]

/-- Executable prefixes, with any supplied duplicate-free alphabet enumeration,
coincide with ordinary softmax on every token of the rollout. -/
theorem roundedPrefix_exact [Fintype A] {w : ℕ} (hw : 0 < w) (alphabet : List A)
    (hd : alphabet.Nodup) (hc : ∀ a, a ∈ alphabet) (rule : A → A → A → A)
    (blank : A) (lastRow : ℕ) (prompt : Site w → A) (k : ℕ) (i : Fin k) :
    (roundedPrefix hw alphabet rule blank lastRow prompt k).get i =
      generate hw rule blank lastRow prompt i.val := by
  rw [roundedPrefix_get]
  suffices h : ∀ j, roundedGenerate hw alphabet rule blank lastRow prompt j =
      generate hw rule blank lastRow prompt j from h i.val
  intro j
  induction j using Nat.strong_induction_on with
  | h j ih =>
    rw [roundedGenerate, generate]
    split
    · rfl
    · rw [roundedNext_enum hw alphabet hd hc]
      congr 1
      exact funext fun i => ih i.val i.isLt

open Turing CellularMachine

variable {Γ Λ : Type*} [Inhabited Γ] [Inhabited Λ] [DecidableEq Γ] [DecidableEq Λ]

/-- The finite computation of an individual tape token, with all earlier
predictions shared through the retained prefix. -/
def roundedTapeLetter (alphabet : List (Cell Γ Λ)) (M : TM0.Machine Γ Λ) (word : List Γ) (k : ℕ) :
    Cell Γ Λ :=
  (roundedPrefix (w := 1) (by decide) alphabet (nextCell M) blank word.length (tapePrompt word)
    (k + 1)).get (Fin.last k)

/-- The partial output is determined by the same observable marker and row
suffix as for the ideal real-valued attention computation. -/
noncomputable def roundedGridEval (alphabet : List (Cell Γ Λ)) (M : TM0.Machine Γ Λ)
    (word : List Γ) : Part (ListBlank Γ) :=
  observeTape M word.length (roundedTapeLetter alphabet M word)

theorem rounded_grid_eval_eq [Finite Γ] [Finite Λ] (alphabet : List (Cell Γ Λ))
    (hd : alphabet.Nodup) (hc : ∀ a, a ∈ alphabet) (M : TM0.Machine Γ Λ) (word : List Γ) :
    roundedGridEval alphabet M word = TM0.eval M word := by
  let := Fintype.ofFinite Γ
  let := Fintype.ofFinite Λ
  have he (k : ℕ) : roundedTapeLetter alphabet M word k = tapeLetter M word k :=
    roundedPrefix_exact _ alphabet hd hc _ _ _ _ _ (Fin.last k)
  rw [roundedGridEval, funext he]
  exact softmax_grid_eval_eq M word

/-- A single finite controller computes the universal partial numerical
function using the stabilized rounded-exponential attention kernel. -/
theorem rounded_grid_universal_interpreter :
    ∃ (k : ℕ) (init : Fin k)
      (M : Fin k → AttentionMachine.CodeAlphabet →
        Option (Fin k × TM0.Stmt AttentionMachine.CodeAlphabet)),
      letI : Inhabited (Fin k) := ⟨init⟩
      ∀ (alphabet : List (Cell AttentionMachine.CodeAlphabet (Fin k))), alphabet.Nodup →
        (∀ a, a ∈ alphabet) → ∀ (c : Nat.Partrec.Code) (x : ℕ),
        (roundedGridEval alphabet M (AttentionMachine.codeWord [Encodable.encode c, x])).map
          (fun tape => (AttentionMachine.decodeWord tape).headI) = c.eval x := by
  obtain ⟨k, init, M, hu⟩ := AttentionMachine.universal_finite_TM0
  let : Inhabited (Fin k) := ⟨init⟩
  refine ⟨k, init, M, fun alphabet hd hc c x => ?_⟩
  have hsim := rounded_grid_eval_eq (Γ := AttentionMachine.CodeAlphabet) (Λ := Fin k)
    alphabet hd hc M (AttentionMachine.codeWord [Encodable.encode c, x])
  exact (congrArg (Part.map (fun tape => (AttentionMachine.decodeWord tape).headI)) hsim).trans
    (hu c x)

end RigorousNN.Autoregressive.GridTransformer
