/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
import RigorousNN.Autoregressive.IntegerPrefixScan

/-!
Run with `lake env lean --run scripts/run_looped_scan.lean`. A three-state
automaton reads a binary number modulo three, from every possible starting
residue. The fixed causal layer is the one in `CausalPrefixScan`. All dense
softmax averages and both endpoints of the error interval are checked using
integer arithmetic. Larger words exercise the proved array implementation with
three indexed reads per bit. The two letter transitions do not commute.
-/

namespace LoopedScanExample

private def states := 3

private structure Token where
  address : Nat
  table : Array Nat
deriving Inhabited

private def pairs := Array.range (states * states)

private def table (f : Nat → Nat) : Array Nat :=
  pairs.map fun k => if f (k / states) == k % states then 1 else 0

private def step (q bit : Nat) := (2 * q + bit) % states

/-- Fixed two-hinge map with thresholds one third and two thirds. The real
argument is num/den plus a raw perturbation e/12. -/
private def clip (num den : Nat) (e : Int) : Option Nat := Id.run do
  let d : Int := 12 * den
  let z : Int := 12 * (num : Int) + e * den
  let y := max 0 (3*z-d) - max 0 (3*z-2*d)
  if y == 0 then return some 0
  if y == d then return some 1
  return none

private def block (cells : Array Token) : IO (Array Token) := do
  let mut next := #[]
  for i in [:cells.size] do
    let here := cells[i]!
    let a := here.address
    let furthest := max a (i-a)
    let slots := Array.range (i+1)
    let weights := slots.map fun j => 7 ^ (furthest^2 - (Nat.dist j a)^2)
    let den := weights.sum
    let mut copied := #[]
    for c in pairs do
      let num := (slots.map fun j => weights[j]! * cells[j]!.table[c]!).sum
      let some bit := clip num den 0
        | throw <| IO.userError s!"Unrounded value at site {i}, channel {c}"
      unless clip num den (-1) == some bit && clip num den 1 == some bit do
        throw <| IO.userError s!"Noise endpoint changed the read at site {i}, channel {c}"
      copied := copied.push bit
    let composed := pairs.map fun k =>
      ((Array.range states).map fun m =>
        copied[k / states * states + m]! + here.table[m * states + k % states]! - 1).sum
    next := next.push ⟨2*a-i, composed⟩
  return next

private def checkWord (word : Array Nat) : IO Nat := do
  let mut cells : Array Token := #[⟨0, table id⟩]
  for i in [:word.size] do
    cells := cells.push ⟨i, table (fun q => step q word[i]!)⟩
  for _ in [:Nat.clog 2 word.size] do
    cells ← block cells
  for start in [:states] do
    let mut q := start
    for i in [:word.size+1] do
      for t in [:states] do
        unless cells[i]!.table[start*states+t]! == (if q == t then 1 else 0) do
          throw <| IO.userError s!"Incorrect transition at prefix {i} of {word}"
      if i < word.size then q := step q word[i]!
  return (word.size + 1) * states

/-- Evaluate the compiled three-neighbor integer implementation on larger words. -/
private def checkNative (word : Array Nat) : IO Nat := do
  let letters : Vector (Fin 3 → Fin 3) word.size := Vector.ofFn fun i q =>
    ⟨step q.val word[i.val], Nat.mod_lt _ (by decide)⟩
  let result := RigorousNN.Autoregressive.IntegerPrefixScan.runWord letters
  for start in Array.finRange 3 do
    let mut expected := start.val
    for i in Array.finRange (word.size + 1) do
      for t in Array.finRange 3 do
        unless (result.get i start t).val == (if expected == t.val then 1 else 0) do
          throw <| IO.userError s!"Integer kernel mismatch at prefix {i.val}, start {start.val}"
      if hi : i.val < word.size then expected := step expected word[i.val]
  return (word.size + 1) * 3

end LoopedScanExample

open LoopedScanExample in
def main : IO Unit := do
  let mut words := 0
  let mut prefixes := 0
  for n in [:9] do
    for code in [:2^n] do
      prefixes := prefixes + (← checkWord ((Array.range n).map fun j => (code / 2^j) % 2))
      words := words + 1
  for n in [15, 16, 17, 31, 32, 33] do
    prefixes := prefixes + (← checkWord ((Array.range n).map fun j => ((j*j+3*j)/2) % 2))
    words := words + 1
  IO.println s!"One causal head, 2-dimensional keys, 9 value channels, 46 ReLU gates."
  IO.println s!"Identical weights across {words} words and lengths 0 through 8, 15–17, 31–33."
  IO.println s!"Every one of {prefixes} prefix/start-state pairs matches sequential evaluation."
  IO.println "Both raw noise endpoints ±1/12 preserve every decoded coordinate at every layer."
  let mut nativeChecks := 0
  for n in [0, 1, 7, 17, 63, 128, 257, 1024] do
    let word := (Array.range n).map fun j => ((j*j+3*j)/2) % 2
    nativeChecks := nativeChecks + (← checkNative word)
  IO.println s!"The proved three-read integer circuit matched {nativeChecks} prefix/start pairs through length 1024."
