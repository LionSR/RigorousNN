/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
module

public import RigorousNN.Autoregressive.CounterTape
public import Mathlib.Data.Fin.VecNotation
public import Mathlib.Tactic.DeriveFintype
public import Mathlib.Data.Fintype.Sum
public import Mathlib.Data.Fintype.Sigma
import Mathlib.Tactic.FinCases

/-!
# Finite control for tape movement on three unit counters

A move pushes the old head symbol onto one stack and pops the new head from
the other. The third counter is reused for multiplication and division by the
fixed alphabet base. Its contents return to zero at every TM boundary.
-/

@[expose] public section

namespace RigorousNN.Autoregressive.Counter.Tape

open Turing StateTransition

/-- True places the pushed stack on the right, corresponding to a left move. -/
abbrev Frame (Γ Λ : Type*) := Bool × Λ × Γ

/-- All countdowns and remainders in control are bounded by the alphabet base. -/
inductive PC (Γ Λ : Type*) (B : ℕ) where
  | run (q : Λ) (a : Γ)
  | pushScan (f : Frame Γ Λ)
  | pushUnits (f : Frame Γ Λ) (k : Fin (B + 1))
  | pushRestore (f : Frame Γ Λ)
  | pushOne (f : Frame Γ Λ)
  | digitUnits (f : Frame Γ Λ) (k : Fin (B + 1))
  | popScan (f : Frame Γ Λ) (r : Fin B)
  | popCount (f : Frame Γ Λ)
  | popRestore (f : Frame Γ Λ) (r : Fin B)
  | popOne (f : Frame Γ Λ) (r : Fin B)
deriving DecidableEq, Fintype

def pushReg (leftward : Bool) : Fin 3 := if leftward then 1 else 0

def popReg (leftward : Bool) : Fin 3 := if leftward then 0 else 1

def predIndex {B : ℕ} (k : Fin (B + 1)) : Fin (B + 1) := ⟨k.val-1, by omega⟩

variable {Γ Λ : Type*} [Fintype Γ] [Inhabited Γ] [DecidableEq Γ] [Inhabited Λ]

/-- An explicit finite program using unit increments, conditional decrements,
and jumps. Pure jumps are subsequently lowered to genuine counter instructions. -/
noncomputable def program (M : TM0.Machine Γ Λ) : PC Γ Λ (Base Γ) → Op (Fin 3) (PC Γ Λ (Base Γ))
  | .run q a => match M q a with
    | none => .halt
    | some (q', .write b) => .jump (.run q' b)
    | some (q', .move .left) => .jump (.pushScan (true,q',a))
    | some (q', .move .right) => .jump (.pushScan (false,q',a))
  | .pushScan f => .dec (pushReg f.1) (.pushRestore f) (.pushUnits f (Fin.last (Base Γ)))
  | .pushUnits f k => if k.val = 0 then .jump (.pushScan f)
      else .inc 2 (.pushUnits f (predIndex k))
  | .pushRestore f => .dec 2 (.digitUnits f (digit f.2.2).castSucc) (.pushOne f)
  | .pushOne f => .inc (pushReg f.1) (.pushRestore f)
  | .digitUnits f k => if k.val = 0 then .jump (.popScan f 0)
      else .inc (pushReg f.1) (.digitUnits f (predIndex k))
  | .popScan f r => .dec (popReg f.1) (.popRestore f r)
      (if h : r.val + 1 < Base Γ then .popScan f ⟨r.val+1,h⟩ else .popCount f)
  | .popCount f => .inc 2 (.popScan f 0)
  | .popRestore f r => .dec 2 (.run f.2.1 (symbol r)) (.popOne f r)
  | .popOne f r => .inc (popReg f.1) (.popRestore f r)

/-- Both orientations of a move share the same arithmetic microprogram. -/
def bank (d : Bool) (x y t : ℕ) : Fin 3 → ℕ := if d then ![y,x,t] else ![x,y,t]

@[simp] theorem bank_push (d) (x y t : ℕ) : bank d x y t (pushReg d) = x := by
  cases d <;> rfl

@[simp] theorem bank_pop (d) (x y t : ℕ) : bank d x y t (popReg d) = y := by
  cases d <;> rfl

@[simp] theorem bank_temp (d) (x y t : ℕ) : bank d x y t 2 = t := by
  cases d <;> rfl

@[simp] theorem update_push (d) (x y t z : ℕ) :
    Function.update (bank d x y t) (pushReg d) z = bank d z y t := by
  cases d <;> funext j <;> fin_cases j <;> rfl

@[simp] theorem update_pop (d) (x y t z : ℕ) :
    Function.update (bank d x y t) (popReg d) z = bank d x z t := by
  cases d <;> funext j <;> fin_cases j <;> rfl

@[simp] theorem update_temp (d) (x y t z : ℕ) :
    Function.update (bank d x y t) 2 z = bank d x y z := by
  cases d <;> funext j <;> fin_cases j <;> rfl

abbrev MachineState (Γ Λ : Type*) [Fintype Γ] := Config (Fin 3) (PC Γ Λ (Base Γ))

def cfg (d : Bool) (pc : PC Γ Λ (Base Γ)) (x y t : ℕ) : MachineState Γ Λ := ⟨pc,bank d x y t⟩

variable (M : TM0.Machine Γ Λ) (f : Frame Γ Λ)

private theorem push_units (k : ℕ) (hk : k ≤ Base Γ) (x y t : ℕ) :
    Reaches (opStep (program M)) (cfg f.1 (.pushUnits f ⟨k,by omega⟩) x y t)
      (cfg f.1 (.pushScan f) x y (t+k)) := by
  induction k generalizing t with
  | zero => exact .single (by simp [opStep, program, cfg])
  | succ k ih =>
    apply Relation.ReflTransGen.head (b := cfg f.1 (.pushUnits f ⟨k,by omega⟩) x y (t+1))
    · simp [opStep,program,cfg,predIndex]
    · simpa [Reaches, Nat.add_assoc, Nat.add_comm 1 k] using ih (by omega) (t+1)

private theorem push_scan (x y t : ℕ) :
    Reaches (opStep (program M)) (cfg f.1 (.pushScan f) x y t)
      (cfg f.1 (.pushRestore f) 0 y (t + x * Base Γ)) := by
  induction x generalizing t with
  | zero => exact .single (by simp [opStep,program,cfg])
  | succ x ih =>
    apply Relation.ReflTransGen.head (b := cfg f.1 (.pushUnits f (Fin.last (Base Γ))) x y t)
    · simp [opStep,program,cfg]
    · apply (push_units M f (Base Γ) le_rfl x y t).trans
      simpa [Reaches, Nat.succ_mul, Nat.add_assoc, Nat.add_left_comm, Nat.add_comm] using
        ih (t+Base Γ)

private theorem push_restore (x y t : ℕ) :
    Reaches (opStep (program M)) (cfg f.1 (.pushRestore f) x y t)
      (cfg f.1 (.digitUnits f (digit f.2.2).castSucc) (x+t) y 0) := by
  induction t generalizing x with
  | zero => exact .single (by simp [opStep,program,cfg])
  | succ t ih =>
    apply Relation.ReflTransGen.head (b := cfg f.1 (.pushOne f) x y t)
    · simp [opStep,program,cfg]
    · apply Relation.ReflTransGen.head (b := cfg f.1 (.pushRestore f) (x+1) y t)
      · simp [opStep,program,cfg]
      · simpa [Reaches, Nat.add_assoc, Nat.add_comm 1 t] using ih (x+1)

private theorem digit_units (k : ℕ) (hk : k ≤ Base Γ) (x y : ℕ) :
    Reaches (opStep (program M)) (cfg f.1 (.digitUnits f ⟨k,by omega⟩) x y 0)
      (cfg f.1 (.popScan f 0) (x+k) y 0) := by
  induction k generalizing x with
  | zero => exact .single (by simp [opStep,program,cfg])
  | succ k ih =>
    apply Relation.ReflTransGen.head (b := cfg f.1 (.digitUnits f ⟨k,by omega⟩) (x+1) y 0)
    · simp [opStep,program,cfg,predIndex]
    · simpa [Reaches, Nat.add_assoc, Nat.add_comm 1 k] using ih (by omega) (x+1)

private theorem pop_scan (k : Fin (Base Γ)) (y : ℕ) (r : Fin (Base Γ)) (z x t : ℕ)
    (hsplit : r.val + y = k.val + Base Γ * z) :
    Reaches (opStep (program M)) (cfg f.1 (.popScan f r) x y t)
      (cfg f.1 (.popRestore f k) x 0 (t + z)) := by
  induction y generalizing r z t with
  | zero =>
    have hz : z = 0 := by
      cases z with
      | zero => rfl
      | succ z => simp only [Nat.mul_succ] at hsplit; have := r.isLt; omega
    subst z
    have he : r = k := Fin.ext (by simpa using hsplit)
    subst k
    exact .single (by simp [opStep,program,cfg])
  | succ y ih =>
    by_cases hr : r.val+1 < Base Γ
    · let r' : Fin (Base Γ) := ⟨r.val+1,hr⟩
      apply Relation.ReflTransGen.head (b := cfg f.1 (.popScan f r') x y t)
      · simp [opStep,program,cfg,hr,r']
      · apply ih r' z t
        dsimp [r']
        omega
    · have hr' : r.val+1 = Base Γ := by have := r.isLt; omega
      cases z with
      | zero => simp only [Nat.mul_zero, Nat.add_zero] at hsplit; have := k.isLt; omega
      | succ z =>
        apply Relation.ReflTransGen.head (b := cfg f.1 (.popCount f) x y t)
        · simp [opStep,program,cfg,hr]
        · apply Relation.ReflTransGen.head (b := cfg f.1 (.popScan f 0) x y (t+1))
          · simp [opStep,program,cfg]
          · have h : (0 : Fin (Base Γ)).val + y = k.val + Base Γ * z := by
              simp only [Nat.mul_succ] at hsplit
              change 0 + y = _
              omega
            simpa [Reaches, Nat.add_assoc, Nat.add_comm 1 z] using ih 0 z (t+1) h

private theorem pop_restore (k : Fin (Base Γ)) (x y t : ℕ) :
    Reaches (opStep (program M)) (cfg f.1 (.popRestore f k) x y t)
      (cfg f.1 (.run f.2.1 (symbol k)) x (y+t) 0) := by
  induction t generalizing y with
  | zero => exact .single (by simp [opStep,program,cfg])
  | succ t ih =>
    apply Relation.ReflTransGen.head (b := cfg f.1 (.popOne f k) x y t)
    · simp [opStep,program,cfg]
    · apply Relation.ReflTransGen.head (b := cfg f.1 (.popRestore f k) x (y+1) t)
      · simp [opStep,program,cfg]
      · simpa [Reaches, Nat.add_assoc, Nat.add_comm 1 t] using ih (y+1)

/-- Push the old symbol onto the designated stack and pop the top symbol of the
other. The final control stores the popped symbol and the scratch counter is zero. -/
theorem move_routine (x : ℕ) (l : ListBlank Γ) :
    Reaches (opStep (program M)) (cfg f.1 (.pushScan f) x (stack l) 0)
      (cfg f.1 (.run f.2.1 l.head) ((digit f.2.2).val + Base Γ * x) (stack l.tail) 0) := by
  let y := stack l
  let pushed := x * Base Γ + (digit f.2.2).val
  have h₁ := push_scan M f x y 0
  have h₂ := push_restore M f 0 y (x*Base Γ)
  have h₃ := digit_units M f (digit f.2.2).val (digit f.2.2).isLt.le (x*Base Γ) y
  have h₄ := pop_scan M f (digit l.head) y 0 (stack l.tail) pushed 0 (by
    change 0 + stack l = _
    simpa using stack_split l)
  have h₅ := pop_restore M f (digit l.head) pushed 0 (stack l.tail)
  simp only [Nat.zero_add] at h₁ h₂ h₄ h₅
  have hchain := (((h₁.trans h₂).trans h₃).trans h₄).trans h₅
  simpa [Reaches, pushed, y, Nat.mul_comm, Nat.add_comm, symbol_digit] using hchain

end RigorousNN.Autoregressive.Counter.Tape
