/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
module

public import Mathlib.Computability.TuringMachine.PostTuringMachine
public import Mathlib.Data.Fintype.Option
public import Mathlib.Data.Fintype.Prod

/-!
# A radius-one cellular simulation of a Post--Turing machine

Each cell carries a symbol and an optional finite-control label. A neighborhood of three
cells determines the next middle cell. Halting configurations stutter, so every row of
the spacetime diagram exists. Each row agrees at every integer address with the
configuration reached by mathlib's `TM0.step`, including the output tape.
-/

@[expose] public section

namespace RigorousNN.Autoregressive.CellularMachine

open Turing

variable {Γ Λ : Type*}

/-- An unmarked cell contains only a symbol. The one marked cell also carries the control label. -/
abbrev Cell (Γ Λ : Type*) := Γ × Option Λ

/-- Default symbol with no control marker. -/
def blank [Inhabited Γ] : Cell Γ Λ := (default, none)

/-- Read a finite input at an integer address, extending it on both sides by blanks. -/
def inputSymbol [Inhabited Γ] (word : List Γ) : ℤ → Γ
  | .ofNat i => word.getI i
  | .negSucc _ => default

/-- The input word occupies addresses starting at zero; the head starts at zero also
when the input word is empty. -/
def initial [Inhabited Γ] [Inhabited Λ] (word : List Γ) (x : ℤ) : Cell Γ Λ :=
  (inputSymbol word x, if x = 0 then some default else none)

/-- A neighboring head contributes its updated label when its instruction moves in
the requested direction. -/
def arrival [Inhabited Λ] (M : TM0.Machine Γ Λ) (d : Dir) (cell : Cell Γ Λ) : Option Λ :=
  match cell.2 with
  | none => none
  | some q =>
    match M q cell.1 with
    | some (q', .move d') => if d' = d then some q' else none
    | _ => none

/-- Local transition. A halting head stays at its site; a moving head is received by
the adjacent cell. On a valid row at most one of the three cells is marked. -/
def nextCell [Inhabited Λ] (M : TM0.Machine Γ Λ) (left center right : Cell Γ Λ) : Cell Γ Λ :=
  match center.2 with
  | some q =>
    match M q center.1 with
    | none => center
    | some (q', .write a) => (a, some q')
    | some (_, .move _) => (center.1, none)
  | none => (center.1, (arrival M .right left).orElse fun _ => arrival M .left right)

/-- Infinite row after exactly `t` synchronous updates. -/
def row [Inhabited Γ] [Inhabited Λ] (M : TM0.Machine Γ Λ) (word : List Γ) :
    ℕ → ℤ → Cell Γ Λ
  | 0, x => initial word x
  | t + 1, x => nextCell M (row M word t (x - 1)) (row M word t x) (row M word t (x + 1))

@[simp] theorem nextCell_blank [Inhabited Γ] [Inhabited Λ] (M : TM0.Machine Γ Λ) :
    nextCell M blank blank blank = blank := rfl

/-- Read mathlib's head-relative tape at absolute coordinate `x` with head at `p`. -/
def snapshot [Inhabited Γ] (p : ℤ) (c : TM0.Cfg Γ Λ) (x : ℤ) : Cell Γ Λ :=
  (c.Tape.nth (x - p), if x = p then some c.q else none)

/-- Displacement of one instruction, zero for a write or a halt. -/
def shift [Inhabited Γ] [Inhabited Λ] (M : TM0.Machine Γ Λ) (c : TM0.Cfg Γ Λ) : ℤ :=
  match M c.q c.Tape.head with
  | some (_, .move .left) => -1
  | some (_, .move .right) => 1
  | _ => 0

/-- Advance the absolute head position and the mathlib configuration.
A terminal state is its own successor. -/
def advance [Inhabited Γ] [Inhabited Λ] (M : TM0.Machine Γ Λ)
    (c : ℤ × TM0.Cfg Γ Λ) : ℤ × TM0.Cfg Γ Λ :=
  (c.1 + shift M c.2, (TM0.step M c.2).getD c.2)

/-- A positional trace of mathlib's computation, total after halting. -/
def trajectory [Inhabited Γ] [Inhabited Λ] (M : TM0.Machine Γ Λ) (word : List Γ) :
    ℕ → ℤ × TM0.Cfg Γ Λ
  | 0 => (0, TM0.init word)
  | t + 1 => advance M (trajectory M word t)

/-- The local input initializer encodes mathlib's initialized tape. -/
theorem initial_eq_snapshot [Inhabited Γ] [Inhabited Λ] (word : List Γ) (x : ℤ) :
    initial word x = snapshot 0 (TM0.init word : TM0.Cfg Γ Λ) x := by
  simp only [initial, snapshot, TM0.init, sub_zero, Prod.mk.injEq, and_true]
  cases x with
  | ofNat n => simp [inputSymbol, Tape.mk₁, Tape.mk₂]
  | negSucc n => simp [inputSymbol, Tape.mk₁, Tape.mk₂, Tape.mk', Tape.nth]

/-- The three-cell computation agrees with one Post--Turing step at every absolute address. -/
theorem nextCell_snapshot [Inhabited Γ] [Inhabited Λ] (M : TM0.Machine Γ Λ)
    (p : ℤ) (c : TM0.Cfg Γ Λ) (x : ℤ) :
    nextCell M (snapshot p c (x - 1)) (snapshot p c x) (snapshot p c (x + 1)) =
      snapshot (advance M (p, c)).1 (advance M (p, c)).2 x := by
  rcases c with ⟨q, T⟩
  have positions : x = p ∨ x = p - 1 ∨ x = p + 1 ∨
      (x ≠ p ∧ x - 1 ≠ p ∧ x + 1 ≠ p ∧ x ≠ p + -1 ∧ x ≠ p + 1) := by omega
  have hLL (j : ℤ) : j - 1 - 1 ≠ j := by omega
  have hRR (j : ℤ) : j + 1 + 1 ≠ j := by omega
  have hLR (j : ℤ) : j - 1 ≠ j + 1 := by omega
  have hindexL (u v : ℤ) : u - (v + -1) - 1 = u - v := by omega
  have hindexR (u v : ℤ) : u - (v + 1) + 1 = u - v := by omega
  have hsame (u v : ℤ) : (u - 1 = v + -1) ↔ u = v := by omega
  have hwrite (a : Γ) : (T.write a).head = a := rfl
  have hmvr : (T.move .right).head = T.nth 1 := by
    simpa only [Tape.nth_zero, zero_add] using Tape.move_right_nth T 0
  rcases positions with rfl | rfl | rfl | ⟨hcenter, hleft, hright, hL, hR⟩
  all_goals
    rcases hact : M q T.head with _ | ⟨q', (d | a)⟩
    all_goals try cases d
    all_goals
      simp [nextCell, arrival, snapshot, advance, shift, TM0.step, *, sub_eq_zero]

/-- Every entry of every cellular row is the corresponding symbol and marker of
the Post--Turing computation. -/
theorem row_eq_snapshot [Inhabited Γ] [Inhabited Λ] (M : TM0.Machine Γ Λ)
    (word : List Γ) (t : ℕ) (x : ℤ) :
    row M word t x = snapshot (trajectory M word t).1 (trajectory M word t).2 x := by
  induction t generalizing x with
  | zero => exact initial_eq_snapshot word x
  | succ t ih =>
    simp only [row, ih, nextCell_snapshot, trajectory]

private theorem initial_blank_of_outside [Inhabited Γ] [Inhabited Λ] (word : List Γ) (x : ℤ)
    (hx : x < 0 ∨ (max 1 word.length : ℕ) ≤ x) : initial (Λ := Λ) word x = blank := by
  have hn : x ≠ 0 := by omega
  simp only [initial, hn, ↓reduceIte, blank, Prod.mk.injEq, and_true]
  cases x with
  | negSucc _ => rfl
  | ofNat i =>
    change (i : ℤ) < 0 ∨ _ ≤ (i : ℤ) at hx
    have hi : word.length ≤ i := by omega
    exact List.getI_eq_default _ hi

/-- Local propagation expands the occupied interval by at most one site on either side
per step. The initial one-cell interval at length zero contains the head. -/
theorem row_blank_of_outside [Inhabited Γ] [Inhabited Λ] (M : TM0.Machine Γ Λ)
    (word : List Γ) (t : ℕ) (x : ℤ)
    (hx : x < -(t : ℤ) ∨ ((max 1 word.length : ℕ) : ℤ) + t ≤ x) :
    row M word t x = blank := by
  induction t generalizing x with
  | zero => exact initial_blank_of_outside word x (by simpa using hx)
  | succ t ih =>
    rw [row, ih (x - 1) (by omega), ih x (by omega), ih (x + 1) (by omega), nextCell_blank]

/-- The finite local predicate read at each decoded site. -/
def haltCell [Inhabited Λ] (M : TM0.Machine Γ Λ) (c : Cell Γ Λ) : Bool :=
  match c.2 with
  | none => false
  | some q => (M q c.1).isNone

/-- A halting head is fixed by the local rule regardless of its neighbors. -/
theorem nextCell_of_haltCell [Inhabited Λ] (M : TM0.Machine Γ Λ)
    (left center right : Cell Γ Λ) (h : haltCell M center = true) :
    nextCell M left center right = center := by
  rcases center with ⟨s, _ | q⟩
  · simp [haltCell] at h
  · cases hm : M q s <;> simp_all [haltCell, nextCell]

/-- A locally reported halt persists at the same address in the following row. -/
theorem haltCell_next_row [Inhabited Γ] [Inhabited Λ] (M : TM0.Machine Γ Λ)
    (word : List Γ) (t : ℕ) (x : ℤ) (h : haltCell M (row M word t x) = true) :
    haltCell M (row M word (t + 1) x) = true := by
  rw [row, nextCell_of_haltCell _ _ _ _ h]
  exact h

/-- A head reports termination precisely when the corresponding TM configuration is terminal. -/
theorem haltCell_snapshot [Inhabited Γ] [Inhabited Λ] (M : TM0.Machine Γ Λ)
    (p : ℤ) (c : TM0.Cfg Γ Λ) (x : ℤ) :
    haltCell M (snapshot p c x) = true ↔ x = p ∧ TM0.step M c = none := by
  rcases c with ⟨q, T⟩
  by_cases h : x = p
  · subst x
    cases hm : M q T.head <;> simp [snapshot, haltCell, TM0.step, hm]
  · simp [snapshot, haltCell, h]

private theorem trajectory_reaches [Inhabited Γ] [Inhabited Λ] (M : TM0.Machine Γ Λ)
    (word : List Γ) (t : ℕ) :
    StateTransition.Reaches (TM0.step M) (TM0.init word) (trajectory M word t).2 := by
  induction t with
  | zero => exact .refl
  | succ t ih =>
    change StateTransition.Reaches (TM0.step M) _ ((TM0.step M _).getD (trajectory M word t).2)
    cases h : TM0.step M (trajectory M word t).2 with
    | none => exact ih
    | some c => exact ih.tail h

private theorem exists_trajectory_of_reaches [Inhabited Γ] [Inhabited Λ] (M : TM0.Machine Γ Λ)
    (word : List Γ) {c : TM0.Cfg Γ Λ}
    (h : StateTransition.Reaches (TM0.step M) (TM0.init word) c) :
    ∃ t, (trajectory M word t).2 = c := by
  induction h with
  | refl => exact ⟨0, rfl⟩
  | tail _ hs ih =>
    obtain ⟨t, ht⟩ := ih
    change _ = some _ at hs
    exact ⟨t + 1, by simp only [trajectory, advance, ht, hs, Option.getD_some]⟩

/-- Some cellular row contains a halting marker exactly when the input is in the
domain of mathlib's partial evaluation. -/
theorem halts_iff [Inhabited Γ] [Inhabited Λ] (M : TM0.Machine Γ Λ) (word : List Γ) :
    (TM0.eval M word).Dom ↔ ∃ t x, haltCell M (row M word t x) = true := by
  change (StateTransition.eval (TM0.step M) (TM0.init word)).Dom ↔ _
  rw [Part.dom_iff_mem]
  constructor
  · rintro ⟨c, hc⟩
    obtain ⟨hre, hend⟩ := StateTransition.mem_eval.mp hc
    obtain ⟨t, ht⟩ := exists_trajectory_of_reaches M word hre
    refine ⟨t, (trajectory M word t).1, ?_⟩
    rw [row_eq_snapshot, haltCell_snapshot, ht]
    exact ⟨rfl, hend⟩
  · rintro ⟨t, x, hx⟩
    rw [row_eq_snapshot, haltCell_snapshot] at hx
    exact ⟨_, StateTransition.mem_eval.mpr ⟨trajectory_reaches M word t, hx.2⟩⟩

/-- A reported halting cell determines the exact output configuration and every
head-relative tape symbol. -/
theorem output_of_haltCell [Inhabited Γ] [Inhabited Λ] (M : TM0.Machine Γ Λ)
    (word : List Γ) {t : ℕ} {x : ℤ} (hx : haltCell M (row M word t x) = true) :
    ∃ c ∈ StateTransition.eval (TM0.step M) (TM0.init word),
      ∀ i : ℤ, (row M word t (x + i)).1 = c.Tape.nth i := by
  rw [row_eq_snapshot, haltCell_snapshot] at hx
  refine ⟨_, StateTransition.mem_eval.mpr ⟨trajectory_reaches M word t, hx.2⟩, fun i => ?_⟩
  rw [row_eq_snapshot, hx.1]
  simp [snapshot]

end RigorousNN.Autoregressive.CellularMachine
