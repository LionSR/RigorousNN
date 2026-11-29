/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
module

public import Mathlib.Basic.Real.Basic
public import Mathlib.Data.Fintype.Option
public import Mathlib.Data.Fintype.Prod
public import Mathlib.Algebra.BigOperators.Group.Finset.Basic
public import Mathlib.Algebra.BigOperators.Group.List.Basic
public import Mathlib.Logic.Function.Basic
public import Mathlib.Algebra.Order.Archimedean.Real.Basic
public import Mathlib.Algebra.BigOperators.Group.Finset.Defs
public import Mathlib.Data.Finset.Sort
public import Mathlib.Computability.StateTransition
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Positivity

/-!
# Discrete counter programs and unnormalized causal linear attention

Each autoregressive token contains a finite control state and one unit counter
update. A single head with constant key and query one sums the update vectors of
all visible tokens. Its vector-valued output is the current register content.
For nonnegative integer contents, a fixed ReLU computes the exact zero indicator.
A finite control network selects the discrete token for the next program step.
-/

@[expose] public section

namespace RigorousNN.Autoregressive.Counter

/-- Unit-increment/decrement instructions with separate zero and positive branches. -/
inductive Instr (ι σ : Type*) where
  | halt
  | inc (c : ι) (next : σ)
  | dec (c : ι) (zero positive : σ)
  deriving DecidableEq, Repr

/-- A finite program counter and a finite bank of natural-number registers. -/
structure Config (ι σ : Type*) where
  pc : σ
  reg : ι → ℕ

/-- A deterministic step on natural counters. At zero, a decrement takes its zero
branch and preserves every register. -/
def step {ι σ : Type*} [DecidableEq ι] (P : σ → Instr ι σ) (s : Config ι σ) :
    Option (Config ι σ) :=
  match P s.pc with
  | .halt => none
  | .inc c q => some ⟨q, Function.update s.reg c (s.reg c + 1)⟩
  | .dec c q z =>
    if s.reg c = 0 then some ⟨q, s.reg⟩
    else some ⟨z, Function.update s.reg c (s.reg c - 1)⟩

/-- A token carries its arrival state and an optional signed update. The Boolean
`true` means increment, `false` means decrement, and `none` leaves all counters alone. -/
abbrev Token (ι σ : Type*) := σ × Option (Bool × ι)

/-- The latest token is the local input, and all earlier tokens are visible to
the same causal head. Histories are stored newest first. -/
structure Prefix (ι σ : Type*) where
  latest : Token ι σ
  past : List (Token ι σ)

variable {ι σ : Type*} [DecidableEq ι]

/-- One coordinate of the token's fixed vector-valued embedding. -/
def tokenValue (t : Token ι σ) (i : ι) : ℝ :=
  match t.2 with
  | none => 0
  | some (sign, c) => if i = c then (if sign then 1 else -1) else 0

/-- Constant-key, constant-query unnormalized attention has unit weight at all
visible positions. -/
noncomputable def context (p : Prefix ι σ) (i : ι) : ℝ :=
  ((p.latest :: p.past).map (fun t => tokenValue t i)).sum

def Prefix.push (p : Prefix ι σ) (t : Token ι σ) : Prefix ι σ :=
  ⟨t, p.latest :: p.past⟩

lemma context_push (p : Prefix ι σ) (t : Token ι σ) (i : ι) :
    context (p.push t) i = tokenValue t i + context p i := rfl

/-- A prefix encodes the program counter locally and encodes register contents in
its attention output. -/
def Represents (s : Config ι σ) (p : Prefix ι σ) : Prop :=
  p.latest.1 = s.pc ∧ ∀ i, context p i = s.reg i

/-- A finite unary input prefix for every finite register configuration. -/
noncomputable def init [Fintype ι] (s : Config ι σ) : Prefix ι σ :=
  ⟨(s.pc, none), (Finset.univ : Finset ι).toList.flatMap fun c =>
    List.replicate (s.reg c) (s.pc, some (true, c))⟩

theorem represents_init [Fintype ι] (s : Config ι σ) : Represents s (init s) := by
  refine ⟨rfl, fun i => ?_⟩
  classical
  have hs : (∑ c : ι, if i = c then (s.reg c : ℝ) else 0) = s.reg i := by
    rw [Finset.sum_eq_single i] <;> simp_all [eq_comm]
  simpa [init, context, tokenValue, List.flatMap_def, List.sum_flatten,
    List.map_map, Function.comp_def, nsmul_eq_mul] using hs

/-- For a valid integral counter the first ReLU layer computes an exact zero bit. -/
noncomputable def zeroBit (v : ℝ) : ℝ := max (1 - v) 0

@[simp] theorem zeroBit_zero : zeroBit 0 = 1 := by norm_num [zeroBit]

theorem zeroBit_nat (n : ℕ) : zeroBit n = if n = 0 then 1 else 0 := by
  cases n with
  | zero => norm_num [zeroBit]
  | succ n => simp [zeroBit]

variable [DecidableEq σ]

/-- The output contribution of one fixed program state to a candidate discrete token.
The two positive-part gates test the conjunction of the active control state with
the zero and positive counter branches. Every equality test in this definition
is between static instruction parameters and the fixed output coordinate. -/
noncomputable def branchSignal (ins : Instr ι σ) (active : ℝ) (zero : ι → ℝ)
    (out : Token ι σ) : ℝ :=
  match ins with
  | .halt => 0
  | .inc c q => if out = (q, some (true, c)) then active else 0
  | .dec c q z =>
    (if out = (q, none) then max (active + zero c - 1) 0 else 0) +
    (if out = (z, some (false, c)) then max (active - zero c) 0 else 0)

/-- A fixed finite sum of the ReLU branch outputs, using the latest control one-hot
and the attention context. -/
noncomputable def logit [Fintype σ] (P : σ → Instr ι σ) (p : Prefix ι σ)
    (out : Token ι σ) : ℝ :=
  ∑ q, branchSignal (P q) (if p.latest.1 = q then 1 else 0)
    (fun i => zeroBit (context p i)) out

def nextToken (P : σ → Instr ι σ) (s : Config ι σ) : Option (Token ι σ) :=
  match P s.pc with
  | .halt => none
  | .inc c q => some (q, some (true, c))
  | .dec c q z => if s.reg c = 0 then some (q, none) else some (z, some (false, c))

private lemma inactive_signal (ins : Instr ι σ) (reg : ι → ℕ) (out : Token ι σ) :
    branchSignal ins 0 (fun i => zeroBit (reg i)) out = 0 := by
  cases ins with
  | halt => rfl
  | inc c q => simp [branchSignal]
  | dec c q z =>
    by_cases hc : reg c = 0 <;> simp [branchSignal, hc, zeroBit]

/-- All output coordinates of the network are zero on halt. At other states exactly
the coordinate of the required next token is one. -/
theorem logit_correct [Fintype σ] (P : σ → Instr ι σ) (s : Config ι σ) (p : Prefix ι σ)
    (h : Represents s p) (out : Token ι σ) :
    logit P p out = if nextToken P s = some out then 1 else 0 := by
  simp only [logit, h.1, h.2]
  rw [Finset.sum_eq_single s.pc]
  · cases hi : P s.pc with
    | halt => simp [branchSignal, nextToken, hi]
    | inc c q => simp [branchSignal, nextToken, hi, eq_comm]
    | dec c q z =>
      have hz := zeroBit_nat (s.reg c)
      by_cases hc : s.reg c = 0 <;> simp only [hc, ↓reduceIte] at hz <;>
        simp [branchSignal, nextToken, hi, hz, hc, eq_comm]
  · intro q _ hq
    simpa [Ne.symm hq] using inactive_signal (P q) s.reg out
  · simp

/-- Only a finite vocabulary index is fed into the next step. -/
noncomputable def emit [Fintype ι] [Fintype σ] (P : σ → Instr ι σ) (p : Prefix ι σ) :
    Option (Token ι σ) :=
  (Finset.univ : Finset (Token ι σ)).toList.find? (fun t => decide (1 / 2 < logit P p t))

theorem emit_correct [Fintype ι] [Fintype σ] (P : σ → Instr ι σ)
    (s : Config ι σ) (p : Prefix ι σ) (h : Represents s p) : emit P p = nextToken P s := by
  unfold emit
  simp_rw [logit_correct P s p h]
  cases ht : nextToken P s with
  | none => simp
  | some t =>
    have hPred (x : Token ι σ) : decide ((1 : ℝ) / 2 < (if some t = some x then 1 else 0)) =
        decide (x = t) := by
      by_cases hx : x = t
      · subst x; norm_num
      · simp [hx, Ne.symm hx]
    simp only [hPred]
    have hmem : t ∈ (Finset.univ : Finset (Token ι σ)).toList := by simp
    generalize he : (Finset.univ : Finset (Token ι σ)).toList = l at *
    clear he
    induction l with
    | nil => simp at hmem
    | cons x xs ih =>
      by_cases hx : x = t
      · simp [hx]
      · simp [hx, ih (by simpa [hx, Ne.symm hx] using hmem)]

/-- One causal autoregressive generation step on a discrete prefix. -/
noncomputable def decoderStep [Fintype ι] [Fintype σ] (P : σ → Instr ι σ) (p : Prefix ι σ) :
    Option (Prefix ι σ) := (emit P p).map p.push

/-- Each register instruction corresponds to exactly one emitted token, and halting
of the controller emits no token. -/
theorem step_simulates [Fintype ι] [Fintype σ] (P : σ → Instr ι σ)
    {s : Config ι σ} {p : Prefix ι σ} (h : Represents s p) :
    (step P s).Rel Represents (decoderStep P p) := by
  rw [decoderStep, emit_correct P s p h]
  cases hi : P s.pc with
  | halt => simp [step, hi, nextToken]
  | inc c q =>
    simp only [step, hi, nextToken, Option.map_some]
    refine .some ⟨rfl, fun i => ?_⟩
    by_cases hc : i = c <;> simp [context_push, tokenValue, hc, h.2, Function.update, add_comm]
  | dec c q z =>
    by_cases hz : s.reg c = 0
    · simp only [step, hi, nextToken, hz, ↓reduceIte, Option.map_some]
      exact .some ⟨rfl, fun i => by simp [context_push, tokenValue, h.2]⟩
    · simp only [step, hi, nextToken, hz, ↓reduceIte, Option.map_some]
      refine .some ⟨rfl, fun i => ?_⟩
      by_cases hc : i = c
      · subst i
        simp [context_push, tokenValue, h.2, Nat.cast_sub (by omega : 1 ≤ s.reg c),
          sub_eq_add_neg, add_comm]
      · simp [context_push, tokenValue, hc, h.2, Function.update]

/-- The simulation is a refinement of the full partial state transition system. -/
theorem respects [Fintype ι] [Fintype σ] (P : σ → Instr ι σ) :
    StateTransition.Respects (step P) (decoderStep P) Represents := by
  intro s p hp
  have h := step_simulates P hp
  cases hs : step P s <;> cases hd : decoderStep P p <;> rw [hs, hd] at h <;> cases h
  exact ⟨_, by assumption, .single hd⟩

/-- Read the final configuration from a valid prefix. Flooring is used only for
interpreting the real-valued output as a natural register on exit. -/
noncomputable def decodeConfig (p : Prefix ι σ) : Config ι σ :=
  ⟨p.latest.1, fun i => ⌊context p i⌋₊⟩

omit [DecidableEq σ] in
theorem decodeConfig_eq {p : Prefix ι σ} {s : Config ι σ} (h : Represents s p) :
    decodeConfig p = s := by
  cases s with
  | mk pc reg =>
    unfold decodeConfig
    congr 1
    · exact h.1
    · funext i
      rw [h.2 i, Nat.floor_natCast]

/-- Exact equality of partial computations, including divergence. The attention
decoder reads and emits only finite tokens across successive generation steps. -/
theorem attention_eval_eq [Fintype ι] [Fintype σ] (P : σ → Instr ι σ) (s : Config ι σ) :
    (StateTransition.eval (decoderStep P) (init s)).map decodeConfig =
      StateTransition.eval (step P) s := by
  apply Part.ext
  intro z
  rw [Part.mem_map_iff]
  constructor
  · rintro ⟨p, hp, rfl⟩
    obtain ⟨c, hc, he⟩ := StateTransition.tr_eval_rev (respects P) (represents_init s) hp
    rwa [decodeConfig_eq hc]
  · intro hz
    obtain ⟨p, hp, he⟩ := StateTransition.tr_eval (respects P) (represents_init s) hz
    exact ⟨p, he, decodeConfig_eq hp⟩

end RigorousNN.Autoregressive.Counter
