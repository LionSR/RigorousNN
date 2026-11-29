/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
module

public import RigorousNN.Autoregressive.TapeScores
public import Mathlib.Algebra.BigOperators.Group.List.Basic

/-!
# Building address features from a stream of discrete motions

The raw value at position `j` is its signed tape displacement. Three causal
linear-attention layers at the current position compute the features used
by the softmax tape score. All keys in these layers equal one. A persistent
unit channel and the original displacement channel are copied to each layer.
The learned coefficients and the number of layers are independent of time.
The computations take place over the integers and embed exactly into the reals.
-/

@[expose] public section

namespace RigorousNN.Autoregressive.AttentionMachine

/-- A scalar query/key dot product with key one and scalar value `v token`,
summed over the causal history including a beginning-of-sequence value. -/
def motionHead (q bos : ℤ) (v : ℤ → ℤ) (xs : List ℤ) : ℤ :=
  (q * 1) * bos + (xs.map (fun δ => (q * 1) * v δ)).sum

/-- Scalar linear attention multiplies the preceding query by an additive statistic. -/
theorem motionHead_eq (q bos : ℤ) (v : ℤ → ℤ) (xs : List ℤ) :
    motionHead q bos v xs = q * (bos + (xs.map v).sum) := by
  have hsum : (xs.map (fun δ => q * v δ)).sum = q * (xs.map v).sum := by
    induction xs with
    | nil => simp
    | cons a t ih => simp [mul_add, ih]
  simpa [motionHead, mul_add] using congrArg (q * bos + ·) hsum

/-- First-layer outputs are position and clock. The BOS displacement is zero
and the BOS unit value is one. -/
def motionStatistics (xs : List ℤ) : ℤ × ℤ :=
  (motionHead 1 0 id xs, motionHead 1 1 (fun _ => 1) xs)

theorem motionStatistics_eq (xs : List ℤ) :
    motionStatistics xs = (xs.sum, (xs.length : ℤ) + 1) := by
  simp [motionStatistics, motionHead_eq, add_comm]

/-- Second-layer outputs formed by querying the displacement channel with
the first-layer position and clock. -/
def motionProducts (xs : List ℤ) : ℤ × ℤ :=
  let (p,c) := motionStatistics xs
  (motionHead p 0 id xs, motionHead c 0 id xs)

theorem motionProducts_eq (xs : List ℤ) :
    motionProducts xs = (xs.sum ^ 2, ((xs.length : ℤ) + 1) * xs.sum) := by
  simp [motionProducts, motionStatistics_eq, motionHead_eq, pow_two]

/-- A third unit-channel head computes clock times squared position.
The final four coordinates are a fixed affine combination of carried features. -/
def hybridQuery (xs : List ℤ) : Fin 4 → ℤ :=
  let (_, c) := motionStatistics xs
  let (p₂, cp) := motionProducts xs
  ![1, 2 * cp, -c, -motionHead p₂ 1 (fun _ => 1) xs]

/-- Keys depend only on the first two layers at the time of the write. -/
def hybridKey (xs : List ℤ) : Fin 4 → ℤ :=
  let (p, c) := motionStatistics xs
  ![c, p, (motionProducts xs).1, 1]

/-- The entire address query is computed from the raw signed displacement prefix. -/
theorem hybridQuery_eq (xs : List ℤ) :
    hybridQuery xs = tapeQuery xs.sum xs.length := by
  simp [hybridQuery, tapeQuery, motionStatistics_eq, motionProducts_eq, motionHead_eq,
    mul_assoc, add_comm (1 : ℤ), mul_comm (xs.sum ^ 2)]
  ring

/-- A stored token has the correct timestamp, address, and squared address. -/
theorem hybridKey_eq (xs : List ℤ) :
    hybridKey xs = tapeKey (xs.length + 1) xs.sum := by
  simp [hybridKey, tapeKey, motionStatistics_eq, motionProducts_eq]

end RigorousNN.Autoregressive.AttentionMachine
