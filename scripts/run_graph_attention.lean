/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
import RigorousNN.Autoregressive.DeBruijnAttention

/-!
Run with `lake env lean --run scripts/run_graph_attention.lean`. This exact-integer
example evaluates the six-coordinate single-head construction on eight sites.
At gain `log 17` the exponentials are rational powers of 17. A common row
scale removes all negative powers. The final amplitudes are signed multiples
of 1/16, so the sign suffices to check equality.
-/

namespace GraphAttentionExample

private def n := 8

private def successors (site : Nat) : List Nat := [site / 2, site / 2 + n / 2]

private def edgeCodes : List Nat :=
  ((List.range n).flatMap fun i => ((successors i).filter (· != i)).map fun j =>
    n * min i j + max i j).eraseDups

private structure Row where
  site : Nat
  count : Nat
  weight : List Nat
  denominator : Nat

private def makeRow (site : Nat) : Row := Id.run do
  let targets := ((List.range site).filter fun j =>
    (successors j).contains site || (successors site).contains j).map (· + 1)
  let powers := (List.range (site + 1)).map fun x =>
    (targets.map fun a => (Nat.dist x a) ^ 2).prod
  let high := powers.foldl max 0
  let weight := powers.map fun p => 17 ^ (high - p)
  return ⟨site, targets.length, weight, weight.sum⟩

private def bit (word position : Nat) : Nat := (word / 2 ^ position) % 2

/-- With a common integer denominator, each pair of positive parts evaluates
one of the three clipped ramps in the phase readout. -/
private def roundedCount (row : Row) (word : Nat) (noiseSign : Int) : Option Nat := Id.run do
  let ones := (row.weight.zipIdx.map fun (w, j) =>
    if j == 0 then 0 else w * bit word (j - 1)).sum
  let den : Int := 24 * row.denominator
  let num : Int := (row.count : Int) * (24 * (ones : Int) + noiseSign * row.denominator)
  let scaled := ((List.range 3).map fun k =>
    max 0 (4 * num - (4 * (k : Int) + 1) * den) -
    max 0 (4 * num - (4 * (k : Int) + 3) * den)).sum
  if scaled % (2 * den) != 0 then return none
  return some ((scaled / (2 * den)).toNat)

end GraphAttentionExample

open GraphAttentionExample in
def main : IO Unit := do
  let rows := (List.range n).map makeRow
  let edges := edgeCodes
  let mut negative := 0
  for word in List.range (2 ^ n) do
    let graphParity := ((edges.map fun e => bit word (e / n) * bit word (e % n)).sum) % 2
    let mut headParity := 0
    for row in rows do
      let some count := roundedCount row word 0
        | throw <| IO.userError s!"Fractional count at word {word}, site {row.site}"
      for noiseSign in [(-1 : Int), 1] do
        unless roundedCount row word noiseSign == some count do
          throw <| IO.userError s!"Perturbed read disagrees at word {word}, site {row.site}"
      headParity := (headParity + bit word row.site * count) % 2
    unless headParity == graphParity do
      throw <| IO.userError s!"Graph sign disagrees at word {word}"
    negative := negative + headParity
  IO.println s!"Eight sites, {edges.length} edges, one width-six head, six ReLU hinges."
  IO.println s!"All 256 amplitudes agree: {256 - negative} positive and {negative} negative."
  IO.println "At every site, both endpoint perturbations of ±1/24 preserve the decoded count."
