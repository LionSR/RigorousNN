/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
module

public import RigorousNN.Autoregressive.GeometricFeedback
public import Mathlib.Data.Fintype.Option
import Mathlib.Tactic.Ring

/-!
# Linear-size finite prompts for continuous-feedback positional softmax

The initial prompt consists of a fixed BOS vector and two fixed embeddings per
symbol in reverse input order. A zero digit followed by the symbol's one-hot
digit effects a base-four push through two successive half averages. A single
bootstrap control state moves the head right from a leading blank. The same
ReLU transition circuit performs this initial move and every later step.
-/

@[expose] public section

namespace RigorousNN.Autoregressive.GeometricFeedback

open Turing RationalStacks

/-- A nonempty sequence of scalar-head, vector-valued tokens. -/
structure Prompt (ι : Type*) where
  count : ℕ
  tokens : Fin (count + 1) → ι → ℝ

noncomputable def Prompt.push {ι : Type*} (p : Prompt ι) (v : ι → ℝ) : Prompt ι :=
  ⟨p.count + 1, Fin.snoc p.tokens v⟩

noncomputable def Prompt.context {ι : Type*} (p : Prompt ι) : ι → ℝ := read p.tokens

theorem Prompt.context_push {ι : Type*} (p : Prompt ι) (v : ι → ℝ) (i : ι) :
    (p.push v).context i = (p.context i + v i) / 2 := read_snoc p.tokens v i

/-- Append exactly the value from the fixed recurrent emission circuit. -/
noncomputable def Prompt.advance {ι : Type*} (F : (ι → ℝ) → (ι → ℝ)) (p : Prompt ι) : Prompt ι :=
  p.push fun i => 2 * F p.context i - p.context i

theorem Prompt.context_advance {ι : Type*} (F : (ι → ℝ) → (ι → ℝ)) (p : Prompt ι) :
    (p.advance F).context = F p.context := by
  funext i
  rw [Prompt.advance, Prompt.context_push]
  ring

variable {Γ Λ : Type*} [Inhabited Γ] [DecidableEq Γ] [Inhabited Λ] [DecidableEq Λ]

/-- One initialization state preceding the ordinary machine. -/
def bootstrapMachine (M : TM0.Machine Γ Λ) : TM0.Machine Γ (Option Λ)
  | none, _ => some (some default, .move .right)
  | some q, a => (M q a).map fun cmd => (some cmd.1,cmd.2)

/-- Before bootstrap, the word is the right stack of a machine scanning a blank. -/
def inputConfig (w : List Γ) : TM0.Cfg Γ (Option Λ) :=
  ⟨none, ⟨default,ListBlank.mk [],ListBlank.mk w⟩⟩

def running (c : TM0.Cfg Γ Λ) : TM0.Cfg Γ (Option Λ) := ⟨some c.q,c.Tape⟩

omit [DecidableEq Γ] [DecidableEq Λ] in
private theorem bootstrap_start (M : TM0.Machine Γ Λ) (w : List Γ) :
    TM0.step (bootstrapMachine M) (inputConfig w) = some (running (TM0.init w)) := by
  have hb : (ListBlank.mk ([] : List Γ)).cons default = ListBlank.mk [] :=
    ListBlank.cons_head_tail (ListBlank.mk ([] : List Γ))
  simp [TM0.step, bootstrapMachine, inputConfig, Turing.Tape.move, running, TM0.init,
    Turing.Tape.mk₁, Turing.Tape.mk₂, Turing.Tape.mk', hb]

omit [DecidableEq Γ] [DecidableEq Λ] in
private theorem bootstrap_running (M : TM0.Machine Γ Λ) (c : TM0.Cfg Γ Λ) :
    TM0.step (bootstrapMachine M) (running c) = (TM0.step M c).map running := by
  obtain ⟨q,t⟩ := c
  cases h : M q t.head with
  | none => simp [TM0.step, bootstrapMachine, running, h]
  | some cmd => rcases cmd with ⟨z,d | a⟩ <;> simp [TM0.step, bootstrapMachine, running, h]

/-- Token embeddings share constant values on all coordinates except the right
stack. The spacer supplies a zero vector there; a symbol supplies its one-hot. -/
def promptValue (letter : Option Γ) (i : Register Γ (Option Λ)) : ℚ :=
  match i with
  | .right a => letter.elim 0 (fun b => bit b a)
  | _ => encode (inputConfig ([] : List Γ)) i

/-- Raw input preprocessing is reversal and substitution by a pair from a fixed
finite vocabulary. It never supplies an externally packed real input. -/
noncomputable def finitePrompt : List Γ → Prompt (Register Γ (Option Λ))
  | [] => ⟨0,fun _ i => (encode (inputConfig ([] : List Γ)) i : ℝ)⟩
  | a :: w => ((finitePrompt w).push fun i => (promptValue none i : ℝ)).push
      fun i => (promptValue (some a) i : ℝ)

omit [Inhabited Λ] in
theorem finitePrompt_length (w : List Γ) :
    (finitePrompt (Λ := Λ) w).count + 1 = 2 * w.length + 1 := by
  induction w with
  | nil => rfl
  | cons a w ih => simp only [finitePrompt, Prompt.push, List.length_cons]; omega

omit [Inhabited Λ] in
/-- The ordinary softmax average of the finite prompt equals the complete
configuration encoding, including every digit of the right half-tape. -/
theorem finitePrompt_context (w : List Γ) :
    (finitePrompt (Λ := Λ) w).context = fun i => (encode (inputConfig w) i : ℝ) := by
  induction w with
  | nil =>
    funext i
    change read (history id (fun j => (encode (inputConfig ([] : List Γ)) j : ℝ)) 0) i = _
    rw [read_history]
    rfl
  | cons a w ih =>
    funext i
    simp only [finitePrompt, Prompt.context_push, ih]
    cases i with
    | state q | head u | left u =>
      simp [promptValue, encode, inputConfig]
    | right u =>
      simp only [promptValue, Option.elim, Rat.cast_zero]
      change ((((listCode u w : ℚ) : ℝ) + 0) / 2 + (bit a u : ℝ)) / 2 =
        ((listCode u (a :: w) : ℚ) : ℝ)
      simp only [listCode, Rat.cast_div, Rat.cast_add, Rat.cast_mul,
        Rat.cast_ofNat]
      ring

variable [Fintype Γ] [Fintype Λ]

private theorem realStep_encode (M : TM0.Machine Γ Λ) (c : TM0.Cfg Γ Λ) :
    realStep M (fun i => (encode c i : ℝ)) = fun i => (encode ((TM0.step M c).getD c) i : ℝ) := by
  funext i
  rw [realStep, evalReal_cast, nextCircuit_correct, act_eq_step]

/-- With one bootstrap generation followed by `t` ordinary generations, the
head context represents the original machine after exactly `t` (stuttering)
steps. The positional key and the ReLU value-emission circuit are shared. -/
theorem finite_prompt_simulates (M : TM0.Machine Γ Λ) (w : List Γ) (t : ℕ) :
    (((Prompt.advance (realStep (bootstrapMachine M)))^[t+1] (finitePrompt w)).context) =
      fun i => (encode (running (tmAt M w t)) i : ℝ) := by
  induction t with
  | zero =>
    rw [Function.iterate_one, Prompt.context_advance, finitePrompt_context,
      realStep_encode, bootstrap_start]
    rfl
  | succ t ih =>
    rw [Function.iterate_succ_apply' _ (t+1), Prompt.context_advance, ih,
      realStep_encode, bootstrap_running]
    cases h : TM0.step M (tmAt M w t) <;> simp [tmAt, h]

/-- Project out the extra bootstrap control label when inspecting a machine. -/
def runningRegister : Register Γ Λ → Register Γ (Option Λ)
  | .state q => .state (some q)
  | .head a => .head a
  | .left a => .left a
  | .right a => .right a

/-- After the one initialization step, the fixed original halt circuit detects
exactly the original stopping times on this finite-alphabet input presentation. -/
theorem finite_prompt_halt_iff (M : TM0.Machine Γ Λ) (w : List Γ) (t : ℕ) :
    evalReal ((((Prompt.advance (realStep (bootstrapMachine M)))^[t+1]
      (finitePrompt w)).context) ∘ runningRegister) (haltCircuit M) = 1 ↔
        TM0.step M (tmAt M w t) = none := by
  rw [finite_prompt_simulates]
  have hc (c : TM0.Cfg Γ Λ) :
      ((fun i => (encode (running c) i : ℝ)) ∘ runningRegister) =
        fun i => (encode c i : ℝ) := by
    funext i
    cases i with
    | state q => by_cases h : c.q = q <;> simp [runningRegister, running, encode, bit, h]
    | head a | left a | right a => rfl
  rw [hc, evalReal_cast]
  have hh := rollout_halt_iff M w t
  rw [rollout_exact] at hh
  exact_mod_cast hh

end RigorousNN.Autoregressive.GeometricFeedback
