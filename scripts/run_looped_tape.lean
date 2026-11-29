/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
import RigorousNN.Autoregressive.LoopedExecutable
import RigorousNN.Autoregressive.LoopedRadixExecutable
import RigorousNN.Autoregressive.LoopedTapeBudget

/-! Run with `lake env lean --run scripts/run_looped_tape.lean`. -/

open Turing RigorousNN.Autoregressive
open CellularMachine LoopedTape

namespace LoopedTapeDemo

abbrev Token := Cell Bool (Fin 4)

/-- Move into the blank left of the word, write a one, return right and halt. -/
def machine : TM0.Machine Bool (Fin 4) := fun q a =>
  if q = 0 && a then some (1, .move .left)
  else if q = 1 && !a then some (2, .write true)
  else if q = 2 && a then some (3, .move .right)
  else none

def digit : Token ≃ Fin 10 :=
  let base := (finTwoEquiv.symm.prodCongr (finSuccEquiv 4).symm).trans finProdFinEquiv
  base.trans (Equiv.swap (base blank) 0)

theorem digit_blank : (digit blank).val = 0 := by decide

end LoopedTapeDemo

open LoopedTapeDemo

def main : IO Unit := do
  let word := [true, false, true]
  let T := 4
  let w := width word.length T
  let slots := List.finRange w
  let initialTape := window (w := w) T (initial word)
  let mut registers := Exec.input digit blank initialTape
  let mut scalars := Vector.ofFn (Scalar.digitAt digit.toEmbedding blank initialTape)
  let δ : ℚ := 1 / 2000
  let perturb (t : ℕ) (i : Fin (w+2)) := if (t+i.val)%2 = 0 then δ else -δ
  IO.println s!"Input {word}, {w} fixed slots, {T} tied-block iterations"
  for t in [:T+1] do
    let tr := trajectory machine word t
    for i in slots do
      let x := (i.val : ℤ) - T
      let cell := snapshot tr.1 tr.2 x
      for d in List.finRange 10 do
        let a := digit.symm d
        for c in List.finRange 3 do
          let expected : ℚ := if color i.val = c ∧ cell = a ∧ a ≠ blank then 1 else 0
          unless Exec.get digit registers i c a == expected do
            throw <| IO.userError s!"Read error at iteration {t}, site {x}, channel {c}/{d}"
      if let some q := cell.2 then
        IO.println s!"  iteration {t}, head {x}, state {q.val}, symbol {cell.1}, halt {haltCell machine cell}"
    for i in List.finRange (w+2) do
      let x := (i.val : ℤ) - 1 - T
      let expected : ℚ := (digit (snapshot tr.1 tr.2 x)).val / 9
      unless scalars[i.val] == expected do
        throw <| IO.userError s!"Scalar error at iteration {t}, site {x}"
    if t < T then
      registers := Exec.step digit (nextCell machine) blank registers
      scalars := Scalar.Execution.step digit.toEmbedding (nextCell machine) δ (perturb t) scalars
  IO.println "All 1,650 vector coordinates and all 65 scalar digits agree with mathlib."
  IO.println "The scalar head used alternating read errors ±1/2000. Its sharp radius is 1/1998."
  let tightTape := window (w := 3) 0 (initial word)
  unless overflow machine tightTape do
    throw <| IO.userError "Expected an outward move at the left endpoint"
  IO.println "On a three-slot allocation, the first instruction correctly reports overflow."
  for b in [9, 10] do
    let scale := 2^b
    let codes := (List.range 1000).map fun k => (2*scale*k + 999)/(2*999)
    let observed := codes.eraseDups.length
    unless observed == min 1000 (scale+1) do
      throw <| IO.userError s!"Unexpected level count at {b} fractional bits"
    IO.println s!"Using {b} fractional bits distinguishes {observed} of the 1,000 neighborhoods."
