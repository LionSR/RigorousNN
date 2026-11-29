/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
module

public import RigorousNN.Autoregressive.LinearAttention
public import Mathlib.Data.Matrix.Block

/-!
# Parallel iteration by a tied linear-attention head

The mutable channels of a token hold a matrix row. Its positional channels hold a
fixed one-hot key. Using the row as both query and value squares the entire matrix
in one unnormalized attention round. Homogeneous coordinates extend this to any
affine recurrence, for any initial state and all rounds with the same head.
-/

@[expose] public section

open scoped Matrix BigOperators

namespace RigorousNN.Autoregressive.ParallelIteration

variable {I J D O R : Type*}

/-- A signed, unnormalized dot-product head with vector-valued output. -/
def rawHead [Fintype J] [Fintype D] [Semiring R]
    (Q : Matrix I D R) (K : Matrix J D R) (V : Matrix J O R) : Matrix I O R :=
  (Q * K.transpose) * V

/-- This is the unit-scale specialization of the linear mixer used for head-width bounds. -/
theorem rawHead_eq_linearMixer {m n r o : ℕ}
    (Q : Matrix (Fin m) (Fin r) ℝ) (K : Matrix (Fin n) (Fin r) ℝ)
    (V : Matrix (Fin n) (Fin o) ℝ) :
    rawHead Q K V = Attention.linearMixer (fun _ => 1) Q K * V := by
  simp [rawHead, Attention.linearMixer]

variable [Fintype I] [DecidableEq I] [Semiring R]

/-- The same positional keys are retained between rounds. -/
def squareHead (M : Matrix I I R) : Matrix I I R := rawHead M 1 M

theorem squareHead_eq (M : Matrix I I R) : squareHead M = M * M := by
  simp [squareHead, rawHead]

theorem tied_squareHead (M : Matrix I I R) (t : ℕ) :
    squareHead^[t] M = M ^ (2 ^ t) := by
  induction t with
  | zero => simp
  | succ t ih => rw [Function.iterate_succ_apply', squareHead_eq, ih, ← pow_add, pow_succ, mul_two]

/-- One additional token and coordinate store the affine offset. -/
def affineMatrix (A : Matrix I I R) (b : I → R) : Matrix (I ⊕ Unit) (I ⊕ Unit) R :=
  Matrix.fromBlocks A (Matrix.of fun i (_ : Unit) => b i) 0 1

/-- Homogeneous coordinates with constant last entry. -/
def homogeneous (x : I → R) : I ⊕ Unit → R := Sum.elim x fun _ => 1

omit [DecidableEq I] in
theorem affineMatrix_mulVec (A : Matrix I I R) (b x : I → R) :
    affineMatrix A b *ᵥ homogeneous x = homogeneous (A *ᵥ x + b) := by
  rw [affineMatrix, Matrix.fromBlocks_mulVec]
  funext i
  cases i with
  | inl i => simp [homogeneous, Matrix.mulVec, dotProduct]
  | inr i => simp [homogeneous]

theorem affineMatrix_pow_mulVec (A : Matrix I I R) (b x : I → R) (n : ℕ) :
    (affineMatrix A b ^ n) *ᵥ homogeneous x =
      homogeneous ((fun z => A *ᵥ z + b)^[n] x) := by
  induction n with
  | zero => simp
  | succ n ih =>
    rw [pow_succ', ← Matrix.mulVec_mulVec, ih, affineMatrix_mulVec, Function.iterate_succ_apply']

/-- After `t` tied rounds the readout gives `2^t` serial updates, simultaneously
for every initial vector. The token array stores
a dense square matrix, so its mutable storage grows quadratically in state dimension. -/
theorem tied_head_affine_power (A : Matrix I I R) (b x : I → R) (t : ℕ) :
    (squareHead^[t] (affineMatrix A b)) *ᵥ homogeneous x =
      homogeneous ((fun z => A *ᵥ z + b)^[2 ^ t] x) := by
  rw [tied_squareHead, affineMatrix_pow_mulVec]

end RigorousNN.Autoregressive.ParallelIteration
