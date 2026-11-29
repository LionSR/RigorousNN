/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
module

public import RigorousNN.Autoregressive.CounterAttention
public import Mathlib.Computability.TuringMachine.PostTuringMachine
public import Mathlib.Data.Fintype.EquivFin

/-!
# Three unit counters for a Post–Turing tape

A half-tape is a natural number in base one larger than the alphabet size.
The blank digit is zero, so adding trailing blanks preserves the code.
A jump can be implemented by two unit instructions which restore the selected
counter. This lets the finite stack routines below use ordinary control-flow labels.
-/

@[expose] public section

namespace RigorousNN.Autoregressive.Counter.Tape

open Turing StateTransition

variable {Γ : Type*} [Fintype Γ] [Inhabited Γ] [DecidableEq Γ]

abbrev Base (Γ : Type*) [Fintype Γ] := Fintype.card Γ + 1

/-- Reserve zero for a blank and give each nonblank a positive digit. -/
noncomputable def digit (a : Γ) : Fin (Base Γ) :=
  if a = default then 0 else ((Fintype.equivFin Γ) a).succ

/-- The inverse lookup on reachable digits. -/
noncomputable def symbol (r : Fin (Base Γ)) : Γ :=
  Fin.cases default (Fintype.equivFin Γ).symm r

theorem symbol_digit (a : Γ) : symbol (digit a) = a := by
  by_cases h : a = default <;> simp [symbol, digit, h]

noncomputable def wordCode : List Γ → ℕ
  | [] => 0
  | a :: l => (digit a).val + Base Γ * wordCode l

private theorem wordCode_append_blanks (l : List Γ) (n : ℕ) :
    wordCode (l ++ List.replicate n default) = wordCode l := by
  induction l with
  | nil =>
    simp only [List.nil_append]
    induction n with
    | zero => rfl
    | succ n ih => simp [List.replicate_succ, wordCode, digit, ih]
  | cons a l ih => simp [wordCode, ih]

/-- A well-defined natural register for a true mathlib half-tape modulo trailing blanks. -/
noncomputable def stack (xs : ListBlank Γ) : ℕ :=
  xs.liftOn wordCode (by
    rintro a _ ⟨n,rfl⟩
    exact (wordCode_append_blanks a n).symm)

theorem stack_cons (l : ListBlank Γ) (a : Γ) :
    stack (l.cons a) = (digit a).val + Base Γ * stack l := by
  induction l using ListBlank.induction_on with | _ l => rfl

theorem stack_split (l : ListBlank Γ) :
    stack l = (digit l.head).val + Base Γ * stack l.tail :=
  (congrArg stack l.cons_head_tail.symm).trans (stack_cons l.tail l.head)

/-- Programs may temporarily use pure jumps as an abbreviation. -/
inductive Op (ι σ : Type*) where
  | jump (next : σ)
  | halt
  | inc (reg : ι) (next : σ)
  | dec (reg : ι) (zero positive : σ)

variable {ι σ : Type*} [DecidableEq ι]

def opStep (P : σ → Op ι σ) (s : Config ι σ) : Option (Config ι σ) :=
  match P s.pc with
  | .jump q => some ⟨q, s.reg⟩
  | .halt => none
  | .inc c q => some ⟨q, Function.update s.reg c (s.reg c + 1)⟩
  | .dec c q z => if s.reg c = 0 then some ⟨q,s.reg⟩
      else some ⟨z,Function.update s.reg c (s.reg c - 1)⟩

/-- An intermediate label records the destination of a jump while one counter
is incremented and decremented. Both branches of that decrement have the same destination. -/
def lower (tmp : ι) (P : σ → Op ι σ) : Sum σ σ → Instr ι (Sum σ σ)
  | .inr q => .dec tmp (.inl q) (.inl q)
  | .inl q => match P q with
    | .jump z => .inc tmp (.inr z)
    | .halt => .halt
    | .inc c z => .inc c (.inl z)
    | .dec c z t => .dec c (.inl z) (.inl t)

def liftConfig (s : Config ι σ) : Config ι (Sum σ σ) := ⟨.inl s.pc,s.reg⟩

theorem lower_respects (tmp : ι) (P : σ → Op ι σ) :
    Respects (opStep P) (step (lower tmp P)) (fun a b => liftConfig a = b) := by
  apply fun_respects.mpr
  rintro ⟨q,x⟩
  cases hP : P q with
  | halt => simp [FRespects, opStep, hP, step, lower, liftConfig]
  | inc c t =>
    simp only [opStep, hP, FRespects]
    exact .single (by simp [step, lower, liftConfig, hP])
  | dec c z t =>
    simp only [opStep, hP]
    split <;> rename_i hc <;> simp only [FRespects] <;>
      exact .single (by simp [step, lower, liftConfig, hP, hc])
  | jump t =>
    simp only [opStep, hP, FRespects]
    let mid : Config ι (Sum σ σ) := ⟨.inr t, Function.update x tmp (x tmp + 1)⟩
    have h₁ : mid ∈ step (lower tmp P) (liftConfig ⟨q,x⟩) := by
      simp [mid, liftConfig, step, lower, hP]
    have h₂ : liftConfig (⟨t,x⟩ : Config ι σ) ∈ step (lower tmp P) mid := by
      simp [mid, step, lower, liftConfig, Function.update_idem]
    have hh : Reaches₁ (step (lower tmp P)) (liftConfig ⟨q,x⟩) mid := .single h₁
    exact hh.tail h₂

end RigorousNN.Autoregressive.Counter.Tape
