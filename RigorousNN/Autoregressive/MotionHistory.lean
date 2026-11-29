/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
module

public import RigorousNN.Autoregressive.HybridFeatures
public import RigorousNN.Autoregressive.SoftmaxMachine

/-! # Reading a tape from a causal history of finite symbol-and-motion tokens -/

@[expose] public section

namespace RigorousNN.Autoregressive.AttentionMachine

open Turing

variable {Γ : Type*}

/-- The emitted history contains a symbol and one of three possible motions. -/
structure MotionToken (Γ : Type*) where
  symbol : Γ
  motion : Option Dir
deriving DecidableEq

/-- Integer value embedding of the three motion labels. -/
def displacement : Option Dir → ℤ
  | none => 0
  | some .left => -1
  | some .right => 1

def motions (h : List (MotionToken Γ)) : List ℤ := h.map (fun t => displacement t.motion)

def cursor (h : List (MotionToken Γ)) : ℤ := (motions h).sum

@[simp] theorem cursor_cons (t : MotionToken Γ) (h : List (MotionToken Γ)) :
    cursor (t :: h) = displacement t.motion + cursor h := rfl

/-- Semantic addresses for comparing a token history with a two-sided TM tape. -/
def writes : List (MotionToken Γ) → List (ℤ × Γ)
  | [] => []
  | t :: h => (cursor h, t.symbol) :: writes h

@[simp] theorem writes_length (h : List (MotionToken Γ)) : (writes h).length = h.length := by
  induction h <;> simp [writes, *]

private theorem writes_get (h : List (MotionToken Γ)) (j : ℕ) (hj : j < h.length) :
    (writes h)[j]'(by simpa using hj) = (cursor (h.drop (j + 1)), h[j].symbol) := by
  induction h generalizing j with
  | nil => simp at hj
  | cons t h ih =>
    cases j with
    | zero => rfl
    | succ j => exact ih j (by simpa using hj)

/-- A historical token is embedded using strictly earlier displacements;
the extra, permanently visible sentinel has the zero key. -/
def motionKey (h : List (MotionToken Γ)) (j : Fin (h.length + 1)) : Fin 4 → ℤ :=
  if j.val < h.length then hybridKey (motions (h.drop (j.val + 1))) else 0

private def writeIndex (h : List (MotionToken Γ)) :
    Fin (h.length + 1) ≃ Fin ((writes h).length + 1) :=
  finCongr (by rw [writes_length])

private theorem motionKey_eq (h : List (MotionToken Γ)) (j : Fin (h.length + 1)) :
    motionKey h j = historyKey (writes h) (writeIndex h j) := by
  have hjv : (writeIndex h j).val = j.val := rfl
  by_cases hj : j.val < h.length
  · simp only [motionKey, ite_eq_left hj, historyKey, hjv, writes_length, dite_eq_left hj,
      hybridKey_eq, writes_get h j.val hj, motions, List.length_map, List.length_drop]
    congr 1
    omega
  · simp [motionKey, hj, historyKey, hjv]

/-- The final softmax layer and two ReLU hinges operate on features computed from
finite tokens. No tape addresses are included in the input or emitted tokens. -/
noncomputable def hybridSymbolBit [Inhabited Γ] [DecidableEq Γ] (h : List (MotionToken Γ))
    (a : Γ) : ℝ :=
  bitRamp (softmaxAverage
    (fun j : Fin (h.length + 1) =>
      3 * ((∑ d, hybridQuery (motions h) d * motionKey h j d : ℤ) : ℝ))
    (fun j => if (if hj : j.val < h.length then h[j.val].symbol else default) = a then 1 else 0))

private theorem softmaxAverage_reindex {ι κ : Type*} [Fintype ι] [Fintype κ] (e : ι ≃ κ)
    (f v : κ → ℝ) : softmaxAverage (fun i => f (e i)) (fun i => v (e i)) = softmaxAverage f v := by
  unfold softmaxAverage
  rw [Fintype.sum_equiv e _ (fun j => Real.exp (f j) * v j) (fun _ => rfl),
    Fintype.sum_equiv e _ (fun j => Real.exp (f j)) (fun _ => rfl)]

theorem hybridSymbolBit_eq [Inhabited Γ] [DecidableEq Γ] (h : List (MotionToken Γ)) (a : Γ) :
    hybridSymbolBit h a = softSymbolBit (cursor h) (writes h) a := by
  have hs (j : Fin (h.length + 1)) :
      (∑ d, hybridQuery (motions h) d * motionKey h j d) =
        historyScore (cursor h) (writes h) (writeIndex h j) := by
    simp [hybridQuery_eq, motionKey_eq, cursor, historyScore, motions]
  have hv (j : Fin (h.length + 1)) :
      (if hj : j.val < h.length then h[j.val].symbol else default) =
        historyValue (writes h) (writeIndex h j) := by
    have hjv : (writeIndex h j).val = j.val := rfl
    by_cases hj : j.val < h.length <;> simp [historyValue, hjv, hj, writes_get]
  unfold hybridSymbolBit softSymbolBit
  simp_rw [hs, hv]
  congr 1
  exact softmaxAverage_reindex (writeIndex h)
    (fun j => 3 * (historyScore (cursor h) (writes h) j : ℝ))
    (fun j => if historyValue (writes h) j = a then 1 else 0)

/-- Read one tape symbol from the hybrid attention network. -/
noncomputable def hybridRead [Inhabited Γ] [Fintype Γ] [DecidableEq Γ]
    (h : List (MotionToken Γ)) : Γ := decodeSymbol (hybridSymbolBit h)

theorem hybridRead_correct [Inhabited Γ] [Fintype Γ] [DecidableEq Γ] (h : List (MotionToken Γ)) :
    hybridRead h = latest (cursor h) (writes h) := by
  unfold hybridRead
  simp_rw [funext (hybridSymbolBit_eq h)]
  exact softRead_eq_latest _ _

end RigorousNN.Autoregressive.AttentionMachine
