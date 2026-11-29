/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
import RigorousNN.Autoregressive.GridExecution

/-! Execute with `lake env lean --run scripts/run_grid_example.lean`. -/

open Turing RigorousNN.Autoregressive
open CellularMachine GridSchedule GridTransformer

namespace GridExample

abbrev Token := Cell Bool (Fin 3)

/-- Read a one, move onto the blank to its right, write a one and halt. -/
def machine : TM0.Machine Bool (Fin 3) := fun state symbol =>
  if state = 0 && symbol then some (1, .move .right)
  else if state = 1 && !symbol then some (2, .write true)
  else none

def alphabet : List Token := [false, true].flatMap fun bit =>
  [none, some (0 : Fin 3), some 1, some 2].map (bit, ·)

theorem alphabet_complete : alphabet.Nodup ∧ ∀ c : Token, c ∈ alphabet := by decide

end GridExample

def main : IO Unit := do
  let word := [true]
  let cells := roundedPrefix (w := 1) (by decide) GridExample.alphabet
    (nextCell GridExample.machine) blank word.length (tapePrompt word) 16
  for i in List.finRange 16 do
    let site := atSlot (w := 1) (by decide) i.val
    let cell := cells.get i
    let expected := if site.row < word.length then blank else
      let state := trajectory GridExample.machine word (site.row - word.length)
      snapshot state.1 state.2 site.point.2
    unless cell == expected do
      throw <| IO.userError s!"Disagreement at token {i.val}"
    if let some state := cell.2 then
      IO.println s!"token {i.val}, row {site.row}, address {site.point.2}, symbol {cell.1}, state {state.val}, halt {haltCell GridExample.machine cell}"
  IO.println "All 16 tokens agree with the Turing tape."
