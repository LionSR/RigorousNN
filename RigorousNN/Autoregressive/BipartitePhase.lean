/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
module

public import Mathlib.Algebra.Field.ZMod
public import Mathlib.LinearAlgebra.Matrix.Defs
public import Mathlib.Logic.Equiv.Fin.Basic

/-! # Binary graph phases from a bounded number of neighbors per right vertex -/

@[expose] public section

namespace RigorousNN.Autoregressive

/-- Rows are the right-hand vertices and columns are the left-hand vertices.
Repeated choices still give a single edge. -/
def neighborMatrix {N d : ℕ} (f : Fin N → Fin d → Fin N) : Matrix (Fin N) (Fin N) (ZMod 2) :=
  fun r l => if ∃ j, f r j = l then 1 else 0

/-- Label the left vertices first and the right vertices second. -/
def bipartitePhase {N d : ℕ} (f : Fin N → Fin d → Fin N) (i j : Fin (N + N)) : ZMod 2 :=
  match finSumFinEquiv.symm i, finSumFinEquiv.symm j with
  | .inl l, .inr r => neighborMatrix f r l
  | .inr r, .inl l => neighborMatrix f r l
  | _, _ => 0

theorem bipartitePhase_symmetric {N d : ℕ} (f : Fin N → Fin d → Fin N) (i j : Fin (N + N)) :
    bipartitePhase f i j = bipartitePhase f j i := by
  unfold bipartitePhase
  cases finSumFinEquiv.symm i <;> cases finSumFinEquiv.symm j <;> rfl

end RigorousNN.Autoregressive
