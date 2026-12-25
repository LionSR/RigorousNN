/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
module

public import RigorousNN.Autoregressive.RationalStacks
public import Mathlib.Data.Fintype.BigOperators

/-!
# A recurrent linear-attention decoder simulating a Post–Turing machine

The recurrent state consists of a single vector sum. A fixed rational ReLU circuit
computes the next value token as a difference of registers. With unit scalar
queries and keys the causal linear attention read is exactly the sum of the value
tokens. The decoder uses continuous feedback, a finite transition table, an
encoded input, exact rational arithmetic and arbitrarily many recurrent steps.
-/

@[expose] public section

namespace RigorousNN.Autoregressive.RationalStacks

open Turing

variable {Γ Λ : Type*} [Inhabited Γ] [DecidableEq Γ] [DecidableEq Λ]

/-- Feature coordinates of the single recurrent head. -/
inductive Register (Γ Λ : Type*) where
  | state (q : Λ)
  | head (a : Γ)
  | left (a : Γ)
  | right (a : Γ)
deriving DecidableEq

/-- Neural representation of a complete instantaneous configuration. -/
def encode (c : TM0.Cfg Γ Λ) : Register Γ Λ → ℚ
  | .state q => bit c.q q
  | .head a => bit c.Tape.head a
  | .left a => stackCode c.Tape.left a
  | .right a => stackCode c.Tape.right a

theorem encode_bounds (c : TM0.Cfg Γ Λ) (i : Register Γ Λ) :
    0 ≤ encode c i ∧ encode c i ≤ 1 := by
  cases i with
  | state q => exact bit_bounds _ _
  | head a => exact bit_bounds _ _
  | left a => exact stackCode_bounds _ _
  | right a => exact stackCode_bounds _ _

/-- The host-side specification for an instruction. Halting configurations stutter. -/
def act (c : TM0.Cfg Γ Λ) : Option (Λ × TM0.Stmt Γ) → TM0.Cfg Γ Λ
  | none => c
  | some (q, .move d) => ⟨q, c.Tape.move d⟩
  | some (q, .write a) => ⟨q, c.Tape.write a⟩

/-- Compile a fixed instruction into a circuit for each output coordinate. -/
def branch (cmd : Option (Λ × TM0.Stmt Γ)) (i : Register Γ Λ) : Circuit (Register Γ Λ) :=
  match cmd, i with
  | none, i => .input i
  | some (q, _), .state r => .const (bit q r)
  | some (_, .write a), .head b => .const (bit a b)
  | some (_, .write _), i => .input i
  | some (_, .move .left), .head a => top (.input (.left a))
  | some (_, .move .left), .left a => pop (.input (.left a))
  | some (_, .move .left), .right a => push (.input (.head a)) (.input (.right a))
  | some (_, .move .right), .head a => top (.input (.right a))
  | some (_, .move .right), .left a => push (.input (.head a)) (.input (.left a))
  | some (_, .move .right), .right a => pop (.input (.right a))

theorem branch_correct (c : TM0.Cfg Γ Λ) (cmd : Option (Λ × TM0.Stmt Γ)) (i : Register Γ Λ) :
    (branch cmd i).eval (encode c) = encode (act c cmd) i := by
  rcases cmd with _ | ⟨q,d | a⟩
  · rfl
  · cases d <;> cases i <;> first | rfl | apply top_correct _ _ _ _ rfl |
      apply pop_correct _ _ _ _ rfl | apply push_correct _ _ _ _ _ _ rfl rfl
  · cases i <;> rfl

/-- The active row of the finite transition table. -/
def selectRow (q : Λ) (a : Γ) : Circuit (Register Γ Λ) :=
  .relu (.add (.add (.input (.state q)) (.input (.head a))) (.const (-1)))

theorem selectRow_correct (c : TM0.Cfg Γ Λ) (q : Λ) (a : Γ) :
    (selectRow q a).eval (encode c) = if c.q = q ∧ c.Tape.head = a then 1 else 0 := by
  by_cases hq : c.q = q <;> by_cases ha : c.Tape.head = a <;>
    norm_num [selectRow, Circuit.eval, encode, bit, hq, ha]

/-- On unit-interval payloads this circuit gates by an exact bit. -/
def gate {ι} (b f : Circuit ι) : Circuit ι := .relu (.add (.add f b) (.const (-1)))

/-- Sum a finite family of circuits into a feedforward circuit. -/
noncomputable def sumCircuits {α ι} [Fintype α] (f : α → Circuit ι) : Circuit ι :=
  (Finset.univ : Finset α).toList.foldr (fun a expr => .add (f a) expr) (.const 0)

theorem eval_sumCircuits {α ι} [Fintype α] (f : α → Circuit ι) (x : ι → ℚ) :
    (sumCircuits f).eval x = ∑ a, (f a).eval x := by
  have aux (l : List α) :
      ((l.foldr (fun a expr => Circuit.add (f a) expr) (.const 0)).eval x) =
      (l.map (fun a => (f a).eval x)).sum := by
    induction l with
    | nil => rfl
    | cons a l ih => simp [Circuit.eval, ih]
  rw [sumCircuits, aux, Finset.sum_map_toList]

variable [Inhabited Λ] [Fintype Γ] [Fintype Λ]

/-- A fixed table of ReLU circuits, one for every output coordinate. -/
noncomputable def nextCircuit (M : TM0.Machine Γ Λ) (i : Register Γ Λ) : Circuit (Register Γ Λ) :=
  sumCircuits (fun q => sumCircuits (fun a => gate (selectRow q a) (branch (M q a) i)))

theorem nextCircuit_correct (M : TM0.Machine Γ Λ) (c : TM0.Cfg Γ Λ) (i : Register Γ Λ) :
    (nextCircuit M i).eval (encode c) = encode (act c (M c.q c.Tape.head)) i := by
  have hterm (q : Λ) (a : Γ) :
      (gate (selectRow q a) (branch (M q a) i)).eval (encode c) =
      if c.q = q then if c.Tape.head = a then encode (act c (M q a)) i else 0 else 0 := by
    have hb := encode_bounds (act c (M q a)) i
    simp only [gate, Circuit.eval, branch_correct, selectRow_correct]
    by_cases hq : c.q = q <;> by_cases ha : c.Tape.head = a <;>
      simp [hq, ha, max_eq_left hb.1,
        max_eq_right (show encode (act c (M q a)) i + -1 ≤ 0 by linarith)]
  simp [nextCircuit, eval_sumCircuits, hterm, Finset.sum_ite_irrel]

/-- Each emitted value is the difference between successive register contents. -/
noncomputable def emission (M : TM0.Machine Γ Λ) (x : Register Γ Λ → ℚ) (i : Register Γ Λ) : ℚ :=
  (Circuit.add (nextCircuit M i) (.scale (-1) (.input i))).eval x

/-- One scalar-key linear head with unit queries and keys reads a vector-valued sum. -/
def readContext {ι R : Type*} [AddMonoid R] (history : List (ι → R)) (i : ι) : R :=
  (history.map (fun v => v i)).sum

/-- The first token is the input vector. Later tokens are emitted by the fixed map
`x ↦ F(x) − x` applied to the sum of the previous tokens. -/
def linearHistory {ι R : Type*} [AddCommGroup R] (F : (ι → R) → (ι → R)) (input : ι → R) :
    ℕ → List (ι → R)
  | 0 => [input]
  | t + 1 =>
    let h := linearHistory F input t
    (F (readContext h) - readContext h) :: h

/-- The linear head reproduces the trajectory of an arbitrary update map. -/
theorem readContext_linearHistory {ι R : Type*} [AddCommGroup R] (F : (ι → R) → (ι → R))
    (input : ι → R) (t : ℕ) : readContext (linearHistory F input t) = F^[t] input := by
  induction t with
  | zero => funext i; simp [linearHistory, readContext]
  | succ t ih =>
    rw [Function.iterate_succ_apply', ← ih]
    funext i
    change (F _ i - readContext (linearHistory F input t) i) +
      readContext (linearHistory F input t) i = _
    exact sub_add_cancel ..

/-- One rollout token per tick, including stuttering ticks after halting. -/
noncomputable def rollout (M : TM0.Machine Γ Λ) (word : List Γ) : ℕ → List (Register Γ Λ → ℚ)
  | 0 => [encode (TM0.init word)]
  | t + 1 =>
    let h := rollout M word t
    emission M (readContext h) :: h

/-- The TM trajectory, held constant at and after the first halt. -/
def tmAt (M : TM0.Machine Γ Λ) (word : List Γ) : ℕ → TM0.Cfg Γ Λ
  | 0 => TM0.init word
  | t + 1 => let c := tmAt M word t; (TM0.step M c).getD c

omit [DecidableEq Γ] [DecidableEq Λ] [Fintype Γ] [Fintype Λ] in
theorem act_eq_step (M : TM0.Machine Γ Λ) (c : TM0.Cfg Γ Λ) :
    act c (M c.q c.Tape.head) = (TM0.step M c).getD c := by
  cases c with
  | mk q tape =>
    simp only [TM0.step]
    cases M q tape.head with
    | none => rfl
    | some cmd => rcases cmd with ⟨q',d | a⟩ <;> rfl

/-- At every time the single linear-attention sum contains the full TM configuration. -/
theorem rollout_exact (M : TM0.Machine Γ Λ) (word : List Γ) (t : ℕ) :
    readContext (rollout M word t) = encode (tmAt M word t) := by
  induction t with
  | zero => funext i; simp [rollout, tmAt, readContext]
  | succ t ih =>
    funext i
    change emission M (readContext (rollout M word t)) i + readContext (rollout M word t) i = _
    rw [ih]
    simp [emission, Circuit.eval, nextCircuit_correct, tmAt, act_eq_step]

/-- Separate binary output detecting halting, realized by the same finite table. -/
noncomputable def haltCircuit (M : TM0.Machine Γ Λ) : Circuit (Register Γ Λ) :=
  sumCircuits (fun q => sumCircuits (fun a => if (M q a).isNone then selectRow q a else .const 0))

theorem rollout_halt_iff (M : TM0.Machine Γ Λ) (word : List Γ) (t : ℕ) :
    (haltCircuit M).eval (readContext (rollout M word t)) = 1 ↔
      TM0.step M (tmAt M word t) = none := by
  rw [rollout_exact]
  generalize tmAt M word t = c
  have hterm (q : Λ) (a : Γ) :
      (if (M q a).isNone then selectRow q a else Circuit.const 0).eval (encode c) =
      if c.q = q then if c.Tape.head = a then (if (M q a).isNone then 1 else 0) else 0 else 0 := by
    by_cases hq : c.q = q <;> by_cases ha : c.Tape.head = a <;> cases hm : (M q a).isNone <;>
      simp [hq, ha, Circuit.eval, selectRow_correct]
  simp only [haltCircuit, eval_sumCircuits, hterm]
  simp [Finset.sum_ite_irrel, TM0.step]

end RigorousNN.Autoregressive.RationalStacks
