/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
module

public import Mathlib.Computability.TuringMachine.PostTuringMachine
public import Mathlib.Data.Fintype.Prod
public import Mathlib.Data.Fintype.Sum
public import Mathlib.Algebra.BigOperators.Fin
public import Mathlib.Data.Fin.VecNotation
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-!
# Tape simulation by a causal hard-attention decoder

A write emits an address and symbol into a growing context. Hard attention with
three integer score coordinates and newest-first tie breaking retrieves the last
write to the current address. A zero-key sentinel supplies the blank symbol.
The controller and address register are updated once per Post--Turing instruction.
The simulation compares directly to mathlib's two-sided tape and partial evaluation.

This is a recurrent decoder with exact polynomial address features, unbounded
context and discrete control. The fixed-length softmax quantum-state architecture
in `Autoregressive/Transformer.lean` has different semantics.
-/

@[expose] public section

namespace RigorousNN.Autoregressive.AttentionMachine

open Turing

variable {Γ Λ : Type*}

/-- Rightmost hard maximum, represented with the newest token first.
The sentinel supplies its own score and value. -/
def hardMax {A V : Type*} (score : A → ℤ) (value : A → V) (sentinel : ℤ × V) :
    List A → ℤ × V
  | [] => sentinel
  | a :: tail =>
    let best := hardMax score value sentinel tail
    if best.1 ≤ score a then (score a, value a) else best

/-- Polynomial features for the current address. -/
def addressQuery (p : ℤ) : Fin 3 → ℤ := ![4 * p, -2, 1 - 2 * p ^ 2]

/-- Polynomial features for a historical write. -/
def addressKey (s : ℤ) : Fin 3 → ℤ := ![s, s ^ 2, 1]

/-- Dot-product score between a query and historical key. -/
def addressScore (p s : ℤ) : ℤ :=
  ∑ d, addressQuery p d * addressKey s d

theorem addressScore_eq (p s : ℤ) : addressScore p s = 1 - 2 * (p - s) ^ 2 := by
  simp [addressScore, addressQuery, addressKey, Fin.sum_univ_succ]
  ring

private theorem addressScore_neg {p s : ℤ} (h : p ≠ s) : addressScore p s < 0 := by
  have hsq : 0 < (p - s) ^ 2 := sq_pos_of_ne_zero (sub_ne_zero.mpr h)
  rw [addressScore_eq]
  omega

/-- The memory specification: get the newest matching symbol, or the blank. -/
def latest [Inhabited Γ] (p : ℤ) : List (ℤ × Γ) → Γ
  | [] => default
  | (s, a) :: tail => if p = s then a else latest p tail

/-- A single causal hard head reads the emitted writes and the blank sentinel. -/
def hardRead [Inhabited Γ] (p : ℤ) (history : List (ℤ × Γ)) : Γ :=
  (hardMax (fun w => addressScore p w.1) Prod.snd (0, default) history).2

private theorem hardMax_address_spec [Inhabited Γ] (p : ℤ) (h : List (ℤ × Γ)) :
    let best := hardMax (fun w => addressScore p w.1) Prod.snd (0, default) h
    (0 ≤ best.1 ∧ best.1 ≤ 1) ∧ best.2 = latest p h := by
  induction h with
  | nil => simp [hardMax, latest]
  | cons w tail ih =>
    rcases w with ⟨s, a⟩
    by_cases hp : p = s
    · subst s
      have heq : addressScore p p = 1 := by rw [addressScore_eq]; simp
      simpa only [hardMax, heq, ih.1.2, ↓reduceIte, latest] using
        (show (0 ≤ (1 : ℤ) ∧ (1 : ℤ) ≤ 1) ∧ a = a from ⟨⟨by decide, le_rfl⟩, rfl⟩)
    · have hn := not_le.mpr (lt_of_lt_of_le (addressScore_neg hp) ih.1.1)
      simpa only [hardMax, hn, hp, ↓reduceIte, latest] using ih

/-- Dot-product hard attention implements exact random access to the write history. -/
theorem hardRead_eq_latest [Inhabited Γ] (p : ℤ) (h : List (ℤ × Γ)) :
    hardRead p h = latest p h :=
  (hardMax_address_spec p h).2

/-- The decoder state stores its finite-control label, current integer address, and write tokens. -/
structure Decoder (Γ Λ : Type*) where
  state : Λ
  address : ℤ
  history : List (ℤ × Γ)

/-- One loop iteration: read via attention, consult the controller, and emit one token.
Moves re-emit the old symbol, preserving the cell they leave. -/
def step [Inhabited Λ] (read : ℤ → List (ℤ × Γ) → Γ) (M : TM0.Machine Γ Λ)
    (c : Decoder Γ Λ) : Option (Decoder Γ Λ) :=
  let a := read c.address c.history
  (M c.state a).map fun (q, stmt) =>
    match stmt with
    | .move .left => ⟨q, c.address - 1, (c.address, a) :: c.history⟩
    | .move .right => ⟨q, c.address + 1, (c.address, a) :: c.history⟩
    | .write a => ⟨q, c.address, (c.address, a) :: c.history⟩

/-- Preload a finite word at consecutive addresses, with zeros or negative addresses permitted. -/
def inputTokens (start : ℤ) : List Γ → List (ℤ × Γ)
  | [] => []
  | a :: tail => (start, a) :: inputTokens (start + 1) tail

/-- The initial control label and address are the standard TM0 defaults. -/
def init [Inhabited Λ] (word : List Γ) : Decoder Γ Λ :=
  ⟨default, 0, inputTokens 0 word⟩

/-- Relate every tape cell, including cells outside the finite input and every overwritten cell. -/
def Represents [Inhabited Γ] (tm : TM0.Cfg Γ Λ) (c : Decoder Γ Λ) : Prop :=
  c.state = tm.q ∧ ∀ i : ℤ, latest (c.address + i) c.history = tm.Tape.nth i

private def wordAt [Inhabited Γ] (word : List Γ) : ℤ → Γ
  | .ofNat n => word.getI n
  | .negSucc _ => default

private theorem latest_inputTokens [Inhabited Γ] (word : List Γ) (start p : ℤ) :
    latest p (inputTokens start word) = wordAt word (p - start) := by
  induction word generalizing start p with
  | nil =>
    cases p - start <;> simp [latest, inputTokens, wordAt]
  | cons a tail ih =>
    simp only [inputTokens, latest]
    by_cases he : p = start
    · subst p
      simp [wordAt]
    · rw [ite_eq_right he, ih]
      generalize hz : p - start = z
      have hsub : p - (start + 1) = z - 1 := by omega
      rw [hsub]
      cases z with
      | ofNat n =>
        cases n with
        | zero => change p - start = 0 at hz; omega
        | succ n => simp [wordAt, List.getI]
      | negSucc n => rfl

theorem represents_init [Inhabited Γ] [Inhabited Λ] (word : List Γ) :
    Represents (TM0.init word) (init word : Decoder Γ Λ) := by
  refine ⟨rfl, fun i => ?_⟩
  change latest (0 + i) (inputTokens 0 word) = (Tape.mk₁ word).nth i
  rw [zero_add, latest_inputTokens, sub_zero]
  cases i with
  | ofNat n => simp [Tape.mk₁, Tape.mk₂, wordAt]
  | negSucc n => simp [Tape.mk₁, Tape.mk₂, Tape.mk', Tape.nth, wordAt]

/-- Preloading at an arbitrary origin gives the same relative tape. -/
theorem represents_inputTokens_shift [Inhabited Γ] [Inhabited Λ] (word : List Γ) (p : ℤ) :
    Represents (TM0.init word) (⟨default, p, inputTokens p word⟩ : Decoder Γ Λ) := by
  refine ⟨rfl, fun i => ?_⟩
  have hi := (represents_init (Λ := Λ) word).2 i
  change latest (0 + i) (inputTokens 0 word) = _ at hi
  change latest (p + i) (inputTokens p word) = _
  simpa [latest_inputTokens] using hi

/-- Exact one-step simulation. The two sides both halt or both advance one step
and agree on the successor state and the entire successor tape. -/
theorem step_simulates [Inhabited Γ] [Inhabited Λ]
    (read : ℤ → List (ℤ × Γ) → Γ) (hr : ∀ p h, read p h = latest p h)
    (M : TM0.Machine Γ Λ) {t : TM0.Cfg Γ Λ} {c : Decoder Γ Λ} (hc : Represents t c) :
    (TM0.step M t).Rel Represents (step read M c) := by
  have hhead : read c.address c.history = t.Tape.head := by simpa [hr] using hc.2 0
  have hcopy : ∀ j : ℤ, latest j ((c.address, t.Tape.head) :: c.history) = latest j c.history := by
    intro j
    by_cases he : j = c.address
    · subst j
      simp [latest, ← hhead, hr]
    · simp [latest, he]
  simp only [TM0.step, step, hhead, hc.1]
  cases M t.q t.Tape.head with
  | none => exact .none
  | some act =>
    rcases act with ⟨q, stmt⟩
    apply Option.Rel.some
    cases stmt with
    | move d =>
      cases d with
      | left =>
        refine ⟨rfl, fun i => ?_⟩
        simpa only [hcopy, Tape.move_left_nth, sub_add_eq_add_sub, ← add_sub_assoc] using
          hc.2 (i - 1)
      | right =>
        refine ⟨rfl, fun i => ?_⟩
        simpa only [hcopy, Tape.move_right_nth, add_assoc, add_comm 1 i] using hc.2 (i + 1)
    | write a =>
      refine ⟨rfl, fun i => ?_⟩
      simp [latest, Tape.write_nth, hc.2]

private theorem respects [Inhabited Γ] [Inhabited Λ]
    (read : ℤ → List (ℤ × Γ) → Γ) (hr : ∀ p h, read p h = latest p h)
    (M : TM0.Machine Γ Λ) :
    StateTransition.Respects (TM0.step M) (step read M) Represents := by
  intro t c hc
  have h := step_simulates read hr M hc
  cases ht : TM0.step M t <;> cases hs : step read M c <;> rw [ht, hs] at h <;> cases h
  exact ⟨_, by assumption, .single hs⟩

/-- Unbounded-time equivalence of halting domains for every finite input. -/
theorem halts_iff [Inhabited Γ] [Inhabited Λ]
    (read : ℤ → List (ℤ × Γ) → Γ) (hr : ∀ p h, read p h = latest p h)
    (M : TM0.Machine Γ Λ) (word : List Γ) :
    (StateTransition.eval (step read M) (init word)).Dom ↔ (TM0.eval M word).Dom :=
  StateTransition.tr_eval_dom (respects read hr M) (represents_init word)

/-- Every halting machine execution yields an attention-decoder execution with
the same final control state and every cell of its two-sided output tape. -/
theorem eval_simulates [Inhabited Γ] [Inhabited Λ]
    (read : ℤ → List (ℤ × Γ) → Γ) (hr : ∀ p h, read p h = latest p h)
    (M : TM0.Machine Γ Λ) (word : List Γ) {t : TM0.Cfg Γ Λ}
    (ht : t ∈ StateTransition.eval (TM0.step M) (TM0.init word)) :
    ∃ c ∈ StateTransition.eval (step read M) (init word), Represents t c := by
  obtain ⟨c, hrep, heval⟩ := StateTransition.tr_eval (respects read hr M) (represents_init word) ht
  exact ⟨c, heval, hrep⟩

/-- A three-coordinate, rightmost hard head with recurrent discrete control
recognizes precisely the halting domain of the compiled Post--Turing machine. -/
theorem hardAttention_halts_iff [Inhabited Γ] [Inhabited Λ]
    (M : TM0.Machine Γ Λ) (word : List Γ) :
    (StateTransition.eval (step hardRead M) (init word)).Dom ↔ (TM0.eval M word).Dom :=
  halts_iff hardRead hardRead_eq_latest M word

/-- A finite bound for reading out the right half of the tape; every address
from `p + rightSpan p h` onwards carries a blank. -/
def rightSpan (p : ℤ) : List (ℤ × Γ) → ℕ
  | [] => 0
  | (s, _) :: tail => max ((s - p).toNat + 1) (rightSpan p tail)

private theorem latest_of_rightSpan_le [Inhabited Γ] (p : ℤ) (h : List (ℤ × Γ))
    (n : ℕ) (hn : rightSpan p h ≤ n) : latest (p + n) h = default := by
  induction h with
  | nil => rfl
  | cons w tail ih =>
    rcases w with ⟨s, a⟩
    simp only [rightSpan, max_le_iff] at hn
    have hne : p + n ≠ s := by omega
    simpa only [latest, hne, ↓reduceIte] using ih hn.2

/-- Reconstruct mathlib's output convention: start at the final head, read to the
right, and quotient finite words by trailing blanks. -/
def output [Inhabited Γ] (read : ℤ → List (ℤ × Γ) → Γ) (c : Decoder Γ Λ) : ListBlank Γ :=
  ListBlank.mk ((List.range (rightSpan c.address c.history)).map
    (fun i : ℕ => read (c.address + (i : ℤ)) c.history))

theorem output_eq [Inhabited Γ] (read : ℤ → List (ℤ × Γ) → Γ)
    (hr : ∀ p h, read p h = latest p h) {t : TM0.Cfg Γ Λ} {c : Decoder Γ Λ}
    (hc : Represents t c) : output read c = t.Tape.right₀ := by
  apply ListBlank.ext
  intro i
  rw [Tape.right₀_nth, ← hc.2]
  simp only [output, ListBlank.nth_mk]
  by_cases hi : i < rightSpan c.address c.history
  · rw [List.getI_eq_getElem _ (by simpa using hi)]
    simp [hr]
  · rw [List.getI_eq_default _ (by simpa using Nat.le_of_not_gt hi),
      latest_of_rightSpan_le _ _ _ (Nat.le_of_not_gt hi)]

/-- Exact equality of partial word functions, including divergence and output
words with internal or trailing blanks. The read head can be replaced by any
architecture implementing the same memory specification. -/
theorem eval_eq [Inhabited Γ] [Inhabited Λ] (read : ℤ → List (ℤ × Γ) → Γ)
    (hr : ∀ p h, read p h = latest p h) (M : TM0.Machine Γ Λ) (word : List Γ) :
    (StateTransition.eval (step read M) (init word)).map (output read) = TM0.eval M word := by
  apply Part.ext
  intro out
  change out ∈ Part.map _ _ ↔ out ∈ Part.map _ _
  rw [Part.mem_map_iff, Part.mem_map_iff]
  constructor
  · rintro ⟨c, he, rfl⟩
    obtain ⟨t, hc, ht⟩ :=
      StateTransition.tr_eval_rev (respects read hr M) (represents_init word) he
    exact ⟨t, ht, (output_eq read hr hc).symm⟩
  · rintro ⟨t, ht, rfl⟩
    obtain ⟨c, he, hc⟩ := eval_simulates read hr M word ht
    exact ⟨c, he, output_eq read hr hc⟩

/-- Every Post--Turing partial word computation is realized by the recurrent
hard-attention decoder, with one emitted token per nonhalting instruction. -/
theorem hardAttention_eval_eq [Inhabited Γ] [Inhabited Λ] (M : TM0.Machine Γ Λ)
    (word : List Γ) :
    (StateTransition.eval (step hardRead M) (init word)).map (output hardRead) = TM0.eval M word :=
  eval_eq hardRead hardRead_eq_latest M word

/-! ### Compiling finite control into a fixed key--value table -/

/-- The dot product between two concatenated one-hot encodings of a state and a symbol. -/
def controlScore [DecidableEq Γ] [DecidableEq Λ] (x y : Λ × Γ) : ℤ :=
  (if x.1 = y.1 then 1 else 0) + (if x.2 = y.2 then 1 else 0)

/-- Query or key features for one state/symbol pair, with one coordinate per
state and one per symbol. -/
def controlFeatures [DecidableEq Γ] [DecidableEq Λ] (x : Λ × Γ) : Λ ⊕ Γ → ℤ :=
  Sum.elim (fun q => if q = x.1 then 1 else 0) (fun a => if a = x.2 then 1 else 0)

/-- The finite-control score is the dot product of the two explicit one-hot blocks. -/
theorem controlScore_eq_dot [Fintype Γ] [Fintype Λ] [DecidableEq Γ] [DecidableEq Λ]
    (x y : Λ × Γ) :
    controlScore x y = ∑ d, controlFeatures x d * controlFeatures y d := by
  simp [Fintype.sum_sum_type, controlFeatures, controlScore, eq_comm]

/-- Keys encode state/symbol pairs and values encode the next action, including halt. -/
abbrev ControlTable (Γ Λ : Type*) := List ((Λ × Γ) × Option (Λ × TM0.Stmt Γ))

/-- Compile the transition function into finite data before the simulation starts. -/
noncomputable def compile [Fintype Γ] [Fintype Λ] [Inhabited Λ]
    (M : TM0.Machine Γ Λ) : ControlTable Γ Λ :=
  (Finset.univ : Finset (Λ × Γ)).toList.map fun x => (x, M x.1 x.2)

/-- A fixed dictionary head evaluates the finite controller using only scores and stored values. -/
def controlRead [DecidableEq Γ] [DecidableEq Λ] [Inhabited Λ]
    (table : ControlTable Γ Λ) : TM0.Machine Γ Λ := fun q a =>
  (hardMax (fun row => controlScore (q, a) row.1) Prod.snd (0, none) table).2

private theorem hardMax_le {A V : Type*} (score : A → ℤ) (value : A → V)
    (s : ℤ × V) (h : List A) (b : ℤ) (hs : s.1 ≤ b) (hb : ∀ a ∈ h, score a ≤ b) :
    (hardMax score value s h).1 ≤ b := by
  induction h with
  | nil => exact hs
  | cons a t ih =>
    simp only [hardMax]
    split
    · exact hb a (List.mem_cons_self)
    · exact ih (fun x hx => hb x (List.mem_cons_of_mem _ hx))

private theorem hardMax_unique {A V : Type*} (score : A → ℤ) (value : A → V)
    (s : ℤ × V) (h : List A) (w : A) (hw : w ∈ h) (hs : s.1 ≤ score w)
    (hstrict : ∀ x ∈ h, x ≠ w → score x < score w) :
    hardMax score value s h = (score w, value w) := by
  induction h with
  | nil => simp at hw
  | cons a tail ih =>
    classical
    simp only [hardMax]
    by_cases he : a = w
    · subst a
      apply ite_eq_left
      apply hardMax_le _ _ _ _ _ hs
      intro x hx
      by_cases he : x = w
      · simp [he]
      · exact (hstrict x (List.mem_cons_of_mem _ hx) he).le
    · have ht : w ∈ tail := (List.mem_cons.mp hw).resolve_left (Ne.symm he)
      rw [ih ht (fun x hx => hstrict x (List.mem_cons_of_mem _ hx))]
      exact ite_eq_right (not_le.mpr (hstrict a List.mem_cons_self he))

private theorem hardMax_map {A B V : Type*} (score : B → ℤ) (value : B → V)
    (s : ℤ × V) (encode : A → B) (xs : List A) :
    hardMax score value s (xs.map encode) =
      hardMax (score ∘ encode) (value ∘ encode) s xs := by
  induction xs with
  | nil => rfl
  | cons a xs ih => simp [hardMax, ih, Function.comp_apply]

/-- The compiled finite table recovers each instruction exactly, including halt.
Its keys and values are independent of input word and run time. -/
theorem controlRead_compile [Fintype Γ] [Fintype Λ] [DecidableEq Γ] [DecidableEq Λ] [Inhabited Λ]
    (M : TM0.Machine Γ Λ) : controlRead (compile M) = M := by
  funext q a
  unfold controlRead compile
  rw [hardMax_map]
  change (hardMax (controlScore (q,a)) (fun x => M x.1 x.2) (0, none)
    (Finset.univ : Finset (Λ × Γ)).toList).2 = M q a
  rw [hardMax_unique _ _ _ _ (q, a) (by simp) (by simp [controlScore])]
  · intro x _ hne
    rcases x with ⟨q', a'⟩
    by_cases hq : q = q' <;> by_cases ha : a = a' <;> simp_all [controlScore]

/-- A single compiled pair of hard heads computes the same partial word function
as any given finite Post--Turing machine on all inputs. The memory head has
three address coordinates; the finite dictionary has one row per state/symbol pair. -/
theorem finite_hardAttention_simulation [Fintype Γ] [Fintype Λ] [DecidableEq Γ]
    [DecidableEq Λ] [Inhabited Γ] [Inhabited Λ] (M : TM0.Machine Γ Λ) :
    ∃ table : ControlTable Γ Λ, table.length = Fintype.card Λ * Fintype.card Γ ∧
      ∀ word : List Γ, (StateTransition.eval (step hardRead (controlRead table)) (init word)).map
        (output hardRead) = TM0.eval M word := by
  refine ⟨compile M, by simp [compile], fun word => ?_⟩
  rw [controlRead_compile]
  exact hardAttention_eval_eq M word

end RigorousNN.Autoregressive.AttentionMachine
