/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
module

public import Mathlib.Computability.TuringMachine.PostTuringMachine
public import Mathlib.Data.Rat.Cast.Order
public import Mathlib.Algebra.BigOperators.Group.Finset.Basic
public import Mathlib.Tactic.Linarith
public import Mathlib.Tactic.Ring

/-!
# Two stacks of exact rationals as neural registers

Each tape half uses a base-four fractional digit string per alphabet symbol.
Blank padding is encoded by the fixed point of pushing a blank. Consequently the
encoding descends to mathlib's quotient of finite lists modulo trailing blanks.
All push, top and pop operations on encoded states are rational ReLU circuits.
-/

@[expose] public section

namespace RigorousNN.Autoregressive.RationalStacks

open Turing

/-- Finite feedforward expressions with rational coefficients. -/
inductive Circuit (ι : Type*) where
  | input (i : ι)
  | const (c : ℚ)
  | add (f g : Circuit ι)
  | scale (c : ℚ) (f : Circuit ι)
  | relu (f : Circuit ι)

/-- Evaluate over exact rationals. -/
def Circuit.eval {ι} (x : ι → ℚ) : Circuit ι → ℚ
  | .input i => x i
  | .const c => c
  | .add f g => f.eval x + g.eval x
  | .scale c f => c * f.eval x
  | .relu f => max (f.eval x) 0

/-- Equality coordinate of a finite symbol or control label. -/
def bit {α} [DecidableEq α] (a u : α) : ℚ := if a = u then 1 else 0

theorem bit_bounds {α} [DecidableEq α] (a u : α) : 0 ≤ bit a u ∧ bit a u ≤ 1 := by
  unfold bit
  split <;> norm_num

variable {Γ : Type*} [Inhabited Γ] [DecidableEq Γ]

/-- Base-four encoding with an infinite suffix of blank symbols. -/
def listCode (u : Γ) : List Γ → ℚ
  | [] => (2/3) * bit default u
  | a :: xs => (2 * bit a u + listCode u xs) / 4

private theorem listCode_append_blanks (u : Γ) (xs : List Γ) (k : ℕ) :
    listCode u (xs ++ List.replicate k default) = listCode u xs := by
  induction xs with
  | nil =>
    simp only [List.nil_append]
    induction k with
    | zero => rfl
    | succ k ih =>
      rw [List.replicate_succ]
      change (2 * bit default u + listCode u (List.replicate k default)) / 4 = listCode u []
      rw [ih, listCode]
      ring
  | cons a xs ih => simp [listCode, ih]

/-- The same code on a genuine mathlib half-tape. -/
def stackCode (xs : ListBlank Γ) (u : Γ) : ℚ :=
  xs.liftOn (listCode u) (by
    rintro a _ ⟨k, rfl⟩
    exact (listCode_append_blanks _ _ _).symm)

theorem stackCode_bounds (xs : ListBlank Γ) (u : Γ) :
    0 ≤ stackCode xs u ∧ stackCode xs u ≤ 1 := by
  induction xs using ListBlank.induction_on with
  | _ xs =>
    change 0 ≤ listCode u xs ∧ listCode u xs ≤ 1
    induction xs with
    | nil =>
      simp only [listCode]
      constructor <;> linarith [(bit_bounds (default : Γ) u).1, (bit_bounds (default : Γ) u).2]
    | cons a xs ih =>
      simp only [listCode]
      constructor <;> linarith [ih.1, ih.2, (bit_bounds a u).1, (bit_bounds a u).2]

theorem stackCode_cons (xs : ListBlank Γ) (a u : Γ) :
    stackCode (xs.cons a) u = (2 * bit a u + stackCode xs u) / 4 := by
  induction xs using ListBlank.induction_on with | _ => rfl

variable {ι : Type*}

/-- The ramp is zero to the left of zero and one to the right of one. -/
def ramp (f : Circuit ι) : Circuit ι := .add (.relu f) (.scale (-1) (.relu (.add f (.const (-1)))))

/-- The intervals `[0,1/4]` and `[1/2,3/4]` carry digits zero and one. -/
def top (f : Circuit ι) : Circuit ι := ramp (.add (.scale 4 f) (.const (-1)))

def pop (f : Circuit ι) : Circuit ι := .add (.scale 4 f) (.scale (-2) (top f))

def push (digit tail : Circuit ι) : Circuit ι := .scale (1/4) (.add (.scale 2 digit) tail)

theorem top_correct (x : ι → ℚ) (f : Circuit ι) (xs : ListBlank Γ) (u : Γ)
    (hf : f.eval x = stackCode xs u) : (top f).eval x = bit xs.head u := by
  obtain ⟨a, ys, rfl⟩ := xs.exists_cons
  rw [ListBlank.head_cons]
  rw [stackCode_cons] at hf
  have hb := stackCode_bounds ys u
  by_cases h : a = u
  · simp only [bit, ite_eq_left h] at hf ⊢
    simp only [top, ramp, Circuit.eval, hf]
    rw [max_eq_left (by linarith : 0 ≤ 4 * ((2 * 1 + stackCode ys u) / 4) + -1),
      max_eq_left (by linarith : 0 ≤ 4 * ((2 * 1 + stackCode ys u) / 4) + -1 + -1)]
    ring
  · simp only [bit, ite_eq_right h] at hf ⊢
    simp only [top, ramp, Circuit.eval, hf]
    rw [max_eq_right (by linarith : 4 * ((2 * 0 + stackCode ys u) / 4) + -1 ≤ 0),
      max_eq_right (by linarith : 4 * ((2 * 0 + stackCode ys u) / 4) + -1 + -1 ≤ 0)]
    ring

theorem pop_correct (x : ι → ℚ) (f : Circuit ι) (xs : ListBlank Γ) (u : Γ)
    (hf : f.eval x = stackCode xs u) : (pop f).eval x = stackCode xs.tail u := by
  simp only [pop, Circuit.eval, top_correct x f xs u hf, hf]
  conv_lhs => enter [1, 2]; rw [← xs.cons_head_tail, stackCode_cons]
  ring

theorem push_correct (x : ι → ℚ) (d f : Circuit ι) (a : Γ) (xs : ListBlank Γ) (u : Γ)
    (hd : d.eval x = bit a u) (hf : f.eval x = stackCode xs u) :
    (push d f).eval x = stackCode (xs.cons a) u := by
  simp only [push, Circuit.eval, hd, hf, stackCode_cons]
  ring

end RigorousNN.Autoregressive.RationalStacks
