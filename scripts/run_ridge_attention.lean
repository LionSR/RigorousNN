/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
import RigorousNN.Autoregressive.RidgeGuarantees

/-!
Run with `lake env lean --run scripts/run_ridge_attention.lean`. All arithmetic
here is rational. The training design has two identical feature columns and
ridge penalty one. Its normal matrix has eigenvalues one and nine. Compare a
shared single-head affine power against serial gradient descent, then check the
two-head Chebyshev solve against its exact worst-case error at every depth.
-/

open scoped Matrix
open RigorousNN.Autoregressive.ParallelIteration

namespace RidgeAttentionExample

private def Xmat : Matrix (Fin 4) (Fin 2) ℚ := fun _ _ => 1
private def labels : Fin 4 → ℚ := ![0, 1, 2, 3]
private def initial : Fin 2 → ℚ := ![2, -1]
private def solution : Fin 2 → ℚ := ![2/3, 2/3]

private def squared (x : Fin 2 → ℚ) : ℚ := ∑ i, x i ^ 2

private abbrev Slot := Fin 2 ⊕ Unit

private def index : Slot → Fin 3
  | .inl i => i.castSucc
  | .inr _ => 2

private def slot (i : Fin 3) : Slot := if h : i.val < 2 then .inl ⟨i.val, h⟩ else .inr ()

private abbrev Dense := Vector (Vector ℚ 3) 3

private def materialize (M : Matrix Slot Slot ℚ) : Dense :=
  Vector.ofFn fun i => Vector.ofFn fun j => M (slot i) (slot j)

private def view (M : Dense) : Matrix Slot Slot ℚ :=
  fun i j => (M[index i])[index j]

private theorem slot_index (i : Slot) : slot (index i) = i := by
  rcases i with i | ⟨⟩
  · simp [index, slot, i.isLt]
  · rfl

private theorem view_materialize (M : Matrix Slot Slot ℚ) : view (materialize M) = M := by
  ext i j
  simp [view, materialize, slot_index]

private def square (M : Dense) := materialize (squareHead (view M))

private def chebyshev (s : Dense × Dense) : Dense × Dense :=
  let next := chebBlock (view s.1, view s.2)
  (materialize next.1, materialize next.2)

def run : IO Unit := do
  let A := Xmat.transpose * Xmat + 1
  let b := Xmat.transpose *ᵥ labels
  unless A *ᵥ solution == b do
    throw <| IO.userError "The reference vector does not solve the normal equations."
  let step : ℚ := 1/5
  let S := 1 - step • A
  let v := step • b
  let q : ℚ := 1/2
  let h : ℚ := 1/4
  let M := chebStart A b q h
  for t in List.range 6 do
    let steps := 2 ^ t
    let serial := (fun w : Vector ℚ 2 => Vector.ofFn (S *ᵥ w.get + v))^[steps] (Vector.ofFn initial)
    let doubled := view (square^[t] (materialize (affineMatrix S v))) *ᵥ homogeneous initial
    unless doubled == homogeneous serial.get do
      throw <| IO.userError s!"Affine power disagrees with {steps} serial steps."
    let state := chebyshev^[t] (materialize M, materialize (q • (1 : Matrix Slot Slot ℚ)))
    let row := view state.1 *ᵥ homogeneous initial
    let den := row (Sum.inr ())
    let ratio := 2 * q^steps / (1 + (q^steps)^2)
    unless 1 ≤ den ∧ den ≤ 2 do
      throw <| IO.userError "The homogeneous divisor left the certified interval."
    unless squared (readHomogeneous row - solution) == ratio^2 * squared (initial-solution) do
      throw <| IO.userError s!"The Chebyshev endpoint error disagrees at depth {t}."
    IO.println s!"rounds {t}, serial steps {steps}, Chebyshev relative error {ratio}"
  IO.println "All six shared-head readouts matched in exact rational arithmetic."

end RidgeAttentionExample

def main : IO Unit := RidgeAttentionExample.run
