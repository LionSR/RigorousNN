/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
module

public import RigorousNN.Autoregressive.LoopedRounding

/-!
# Executable rational arithmetic for the rounded tied block

These vectors cache each parallel layer. The evaluator implements the actual
normalized read, two ReLU hinges, and ternary ReLU table. Coercing one complete
arithmetic step into the reals gives the rounded network on every rational
register, including inputs outside the reachable code.
-/

@[expose] public section

namespace RigorousNN.Autoregressive.LoopedTape.Exec

/-- Contiguous rational registers indexed by site, positional color and digit. -/
abbrev Packed (w m : ℕ) := Vector (Vector (Vector ℚ m) 3) w

variable {A : Type*} {w m : ℕ}

def fill (e : A ≃ Fin m) (f : Fin w → Fin 3 → A → ℚ) : Packed w m :=
  Vector.ofFn fun i => Vector.ofFn fun c => Vector.ofFn fun j => f i c (e.symm j)

def get (e : A ≃ Fin m) (X : Packed w m) (i : Fin w) (c : Fin 3) (a : A) : ℚ :=
  X[i.val][c.val][(e a).val]

@[simp] theorem get_fill (e : A ≃ Fin m) (f : Fin w → Fin 3 → A → ℚ)
    (i : Fin w) (c : Fin 3) (a : A) : get e (fill e f) i c a = f i c a := by
  simp [get, fill]

def input [DecidableEq A] (e : A ≃ Fin m) (blank : A) (s : Fin w → A) : Packed w m :=
  fill e fun i c a => if color i.val = c ∧ s i = a ∧ a ≠ blank then 1 else 0

/-- Nearest-thirty-second rational read, after normalizing the integer weights. -/
def avg (i : Fin w) (v : Fin w → ℚ) : ℚ :=
  let u := (∑ j : Fin w, (units (Nat.dist i.val j.val) : ℚ) * v j) / denominator i
  (⌊32 * u + 1/2⌋ : ℤ) / 32

/-- The two ReLU hinges used by the real-valued block. -/
def ramp (u : ℚ) : ℚ := 2 * (max (16 * u - 1/2) 0 - max (16 * u - 1) 0)

def symbol [Fintype A] [DecidableEq A] (e : A ≃ Fin m) (blank : A)
    (X : Packed w m) (i : Fin w) (c : Fin 3) (a : A) : ℚ :=
  if a = blank then 1 - ∑ b ∈ Finset.univ.erase blank, ramp (get e X i c b)
  else ramp (get e X i c a)

/-- Caches the vector head and restored symbols before evaluating the finite
ReLU transition table. -/
def step [Fintype A] [DecidableEq A] (e : A ≃ Fin m) (rule : A → A → A → A)
    (blank : A) (X : Packed w m) : Packed w m :=
  let reads := fill e fun i c a => avg i (fun j => get e X j c a)
  let digits := fill e (symbol e blank reads)
  fill e fun i c a => if a = blank then 0 else
    ∑ u, ∑ v, ∑ z, if rule u v z = a then
      max (get e digits i (color ((c.val : ℤ) - 1)) u +
        (if color i.val = c then 1 else 0) - 1 +
        get e digits i c v + get e digits i (color ((c.val : ℤ) + 1)) z - 2) 0
    else 0

/-- Embed every cached rational coordinate as a real number. -/
def toReal (e : A ≃ Fin m) (X : Packed w m) : Registers w A :=
  fun i c a => (get e X i c a : ℝ)

@[simp] theorem toReal_input [DecidableEq A] (e : A ≃ Fin m) (blank : A) (s : Fin w → A) :
    toReal e (input e blank s) = encode blank s := by
  funext i c a
  simp only [toReal, input, get_fill, encode]
  split <;> norm_num

private theorem cast_avg (i : Fin w) (v : Fin w → ℚ) :
    (avg i v : ℝ) = snapRead (roundedRead i (fun j => (v j : ℝ))) := by
  let u : ℚ := (∑ j : Fin w, (units (Nat.dist i.val j.val) : ℚ) * v j) / denominator i
  have hu : (u : ℝ) = roundedRead i (fun j => (v j : ℝ)) := by
    simp [u, roundedRead]
  have hx : ((32 * u + 1/2 : ℚ) : ℝ) = 32 * roundedRead i (fun j => (v j : ℝ)) + 1/2 := by
    push_cast
    rw [hu]
  have hfloor := Rat.floor_cast (α := ℝ) (32 * u + 1/2)
  rw [hx] at hfloor
  change (((⌊32 * u + 1/2⌋ : ℤ) / 32 : ℚ) : ℝ) = _
  push_cast
  rw [snapRead, hfloor]

private theorem cast_ramp (u : ℚ) : (ramp u : ℝ) = restore (u : ℝ) := by
  unfold ramp restore bitRamp
  push_cast
  ring_nf

private theorem cast_symbol [Fintype A] [DecidableEq A] (e : A ≃ Fin m) (blank : A)
    (X : Packed w m) (i : Fin w) (c : Fin 3) (a : A) :
    (symbol e blank X i c a : ℝ) = symbolBit blank (toReal e X i) c a := by
  unfold symbol symbolBit
  split <;> simp [cast_ramp, toReal]

/-- The rational evaluator and the specified real block coincide on all rational inputs. -/
theorem step_spec [Fintype A] [DecidableEq A] (e : A ≃ Fin m) (rule : A → A → A → A)
    (blank : A) (X : Packed w m) :
    toReal e (step e rule blank X) = quantizedBlock rule blank (toReal e X) := by
  have hread (i : Fin w) : toReal e (fill e fun k c a => avg k (fun j => get e X j c a)) i =
      fun c a => snapRead (roundedRead i (fun j => (get e X j c a : ℝ))) := by
    funext c a
    simp [toReal, cast_avg]
  funext i c a
  simp only [step, toReal, get_fill, quantizedBlock, pointwise]
  split
  · norm_num
  · unfold GridTransformer.ruleLogit
    push_cast
    apply Finset.sum_congr rfl
    intro l _
    apply Finset.sum_congr rfl
    intro b _
    apply Finset.sum_congr rfl
    intro r _
    split <;> simp [cast_symbol, hread, apply_ite]

/-- After any finite number of executable updates, every stored coordinate equals
the specified local-rule iterate encoded as a real. -/
theorem iterate_spec [Fintype A] [DecidableEq A] (e : A ≃ Fin m) (rule : A → A → A → A)
    (blank : A) (s : Fin w → A) (t : ℕ) :
    toReal e ((step e rule blank)^[t] (input e blank s)) =
      encode blank ((localStep rule blank)^[t] s) := by
  induction t with
  | zero => exact toReal_input e blank s
  | succ t ih =>
    rw [Function.iterate_succ_apply', step_spec, ih, quantizedBlock_encode,
      Function.iterate_succ_apply']

end RigorousNN.Autoregressive.LoopedTape.Exec
