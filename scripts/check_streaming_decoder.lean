/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
import RigorousNN.Autoregressive.StreamingDecoder
import RigorousNN.Autoregressive.IntegerRecencyAttention
import RigorousNN.Autoregressive.PositiveTaylorCache

/-! Run with `lake env lean scripts/check_streaming_decoder.lean`. The toy
model has two query heads, one shared KV cache and two output classes. The
second Boolean of each token is its payload. Both its key and payload vary. -/

open RigorousNN.Autoregressive.Streaming

namespace StreamingDecoderCheck

private def sign (b : Bool) : ℚ := if b then 1 else - 1

private def model : GroupDecoder (Bool × Bool) 1 1 2 1 where
  key t _ := sign t.1
  value t _ := sign t.2
  query t h _ := if h = 0 then sign t.1 else - sign t.1
  bias _ _ := 0
  output _ a h _ := if a.val = h.val then 1 else 0
  transition t winner := (!t.1, decide (winner = 0))

private def table := compileTable 1 2 2 8 32

private def prompt : FullState (Bool × Bool) :=
  ⟨[(true, true), (false, false), (true, true)], (false, false)⟩

private def step := cachedStep model 2 2 8 table

/-- Direct rational normalization visits every token; it shares only the
quantized kernel and encoded values with the streaming implementation. -/
private def direct (past : List (Bool × Bool)) (t : Bool × Bool) (h : Fin 2) : ℚ :=
  let wr := table.get (rationalCell 2 (model.query t h))
  let weighted := (t :: past).map fun u =>
    ((wr.get (rationalCell 2 (model.key u)) : ℚ), (rationalUnits 8 (model.value u 0) : ℚ))
  (weighted.map (fun a => a.1 * a.2)).sum / (8 * (weighted.map Prod.fst).sum)

/-- With logits +1 and −1, exp(2) is the ratio of the two kernel values.
The order of the two opposite-query outputs can be computed over the
integers alone, even at ties. Counts a,b and sums A,B correspond to the
matching and nonmatching key groups. -/
private theorem twoGroup_order (ρ a b A B : ℝ) (hρ : 1 < ρ) (ha : 0 ≤ a) (hb : 0 ≤ b)
    (hp : 0 < a + b) :
    (A + ρ * B) / (a + ρ * b) ≤ (ρ * A + B) / (ρ * a + b) ↔ a * B ≤ b * A := by
  have h₁ : 0 < a + ρ * b := by
    nlinarith [mul_nonneg (sub_nonneg.mpr hρ.le) hb]
  have h₂ : 0 < ρ * a + b := by
    nlinarith [mul_nonneg (sub_nonneg.mpr hρ.le) ha]
  have hfac : 0 < ρ ^ 2 - 1 := by nlinarith [sq_nonneg (ρ - 1)]
  rw [div_le_div_iff₀ h₁ h₂, ← sub_nonneg]
  rw [show (ρ * A + B) * (a + ρ * b) - (A + ρ * B) * (ρ * a + b) =
    (ρ ^ 2 - 1) * (b * A - a * B) by ring, mul_nonneg_iff_of_pos_left hfac, sub_nonneg]

private def exactChoice (past : List (Bool × Bool)) (t : Bool × Bool) : Fin 2 :=
  let w := t :: past
  let same := w.filter (fun u => u.1 == t.1)
  let other := w.filter (fun u => u.1 != t.1)
  let sameSum := (same.map (fun u => if u.2 then (1 : ℤ) else -1)).sum
  let otherSum := (other.map (fun u => if u.2 then (1 : ℤ) else -1)).sum
  if (same.length : ℤ) * otherSum ≤ (other.length : ℤ) * sameSum then 0 else 1

private def checkTrajectory (steps : ℕ) : Bool := Id.run do
  let mut s := encodeState model 2 8 prompt
  let mut ref := prompt
  for _ in [:steps] do
    let ctx := s.cache.push (rationalRecord 2 8 model.key model.value s.current)
    let read := sharedValues model 2 2 8 table s.current ctx
    if !(List.finRange 2).all (fun h => read h 0 == direct ref.past ref.current h) then
      return false
    let a := greedy (model.logits ref.current (fun h _ => direct ref.past ref.current h))
    if a != exactChoice ref.past ref.current then return false
    ref := ⟨ref.current :: ref.past, model.transition ref.current a⟩
    s := step s
    if s.current != ref.current then return false
  return true

private def decayInput (t : ℕ) : DecayRecord 2 1 :=
  (⟨t % 2, by omega⟩, fun _ => (7 * t + t / 3) % 33)

/-- Direct rational age-weighted sum on the actual integers, including the
geometric bias. The finite-state implementation performs a rounded shrink
at every token, so equality with this reference need not hold. -/
private def directDecay (w : List (DecayRecord 2 1)) : ℚ := Id.run do
  let mut num : ℚ := 0
  let mut den : ℚ := 0
  let mut beta : ℚ := 1
  for r in w do
    let weight := beta * (if r.1 = 0 then 2 else 3)
    num := num + weight * (r.2 0 : ℚ)
    den := den + weight * 32
    beta := beta * (7 / 8)
  return num / den

private def checkDecay (steps : ℕ) : Bool := Id.run do
  let mut cache : FiniteDecayCache 2 1 (counterCapacity 7 8 32) := packFinite _ .empty
  let mut history : List (DecayRecord 2 1) := []
  for t in [:steps] do
    let r := decayInput t
    cache := finiteDecayStep 7 8 32 cache r
    history := r :: history
    let raw := decodeFinite cache
    let out := raw.read (fun b => if b = 0 then 2 else 3) 0
    if |out - directDecay history| > 5 / 64 then return false
  return true

/-- Compare integer moment accumulation against direct positive-kernel
attention after every new input in a stream with independently changing
query, key and value. -/
private def checkFeatureCache (steps : ℕ) : Bool := Id.run do
  let key (t : ℕ) (_ : Fin 1) : ℚ := ((t % 11 : ℕ) : ℚ) / 5 - 1
  let val (t : ℕ) (_ : Fin 1) : ℚ := ((t % 7 : ℕ) : ℚ) / 3 - 1
  let mut cache : Moments 1 3 1 := 0
  let mut seen : List ℕ := []
  for t in [:steps] do
    cache := cache + momentRecord 3 8 12 key val t
    seen := t :: seen
    let q := key (3 * t + 2)
    let kernel u := integerKernel 3 8 q (key u)
    let directOut := (seen.map (fun u => kernel u * (rationalUnits 12 (val u 0) : ℚ))).sum /
      (12 * (seen.map kernel).sum)
    if momentRead cache q 12 0 != directOut then return false
  return true

#guard checkDecay 96
#guard checkFeatureCache 32
#guard checkTrajectory 64

#eval (List.range 8).map (fun n => (step^[n] (encodeState model 2 8 prompt)).current)

end StreamingDecoderCheck
