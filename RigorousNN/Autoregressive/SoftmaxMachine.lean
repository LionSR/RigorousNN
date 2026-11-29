/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
module

public import RigorousNN.Autoregressive.TapeScores
public import RigorousNN.Autoregressive.SoftmaxMargin
public import RigorousNN.Autoregressive.HardAttentionMachine

/-!
# Fixed-temperature softmax tape simulation

A four-coordinate positional key separates both addresses and write timestamps.
At fixed gain three, competing integer scores occupy different levels. Their
total mass is bounded by a geometric series independent of context length. A
two-hinge ReLU readout recovers every indicator of the requested tape symbol.
-/

@[expose] public section

namespace RigorousNN.Autoregressive.AttentionMachine

open Turing

variable {Γ Λ : Type*} [Inhabited Γ]

private theorem historyValue_latestIndex (p : ℤ) (h : List (ℤ × Γ)) :
    historyValue h (latestIndex p h) = latest p h := by
  let pred := fun w : ℤ × Γ => p == w.1
  have hv : historyValue h (latestIndex p h) =
      ((h[h.findIdx pred]?).map Prod.snd).getD default := by
    unfold historyValue latestIndex
    by_cases hb : h.findIdx pred < h.length
    · simp [pred] at hb
      simp [pred, hb]
    · simp [pred] at hb
      simp [pred, hb]
  rw [hv, ← List.find?_eq_getElem?_findIdx]
  clear hv
  induction h with
  | nil => rfl
  | cons w h ih =>
    rcases w with ⟨s,a⟩
    by_cases he : p = s
    · simp [pred, he, latest]
    · simpa [pred, he, latest] using ih

variable [DecidableEq Γ]

/-- One coordinate of the vector-valued softmax head, followed by a ReLU ramp. -/
noncomputable def softSymbolBit (p : ℤ) (h : List (ℤ × Γ)) (a : Γ) : ℝ :=
  bitRamp (softmaxAverage (fun j => 3 * (historyScore p h j : ℝ))
    (fun j => if historyValue h j = a then 1 else 0))

theorem softSymbolBit_correct (p : ℤ) (h : List (ℤ × Γ)) (a : Γ) :
    softSymbolBit p h a = if latest p h = a then 1 else 0 := by
  let w := latestIndex p h
  have hmax (j) : historyScore p h j ≤ historyScore p h w := by
    by_cases he : j = w
    · rw [he]
    · exact (Int.lt_of_add_one_le (historyScore_gap p h j he)).le
  have hb := softmax_retrieve_bit_of_injective_score w (historyScore p h)
    (fun j => if historyValue h j = a then (1 : Fin 2) else 0)
    (historyScore_injective p h) hmax 3 (by linarith [Real.add_one_le_exp (3 : ℝ)])
  simpa only [softSymbolBit, apply_ite Fin.val, Nat.cast_ite, Fin.val_one, Fin.val_zero,
    Nat.cast_one, Nat.cast_zero, w, historyValue_latestIndex] using hb

/-- Decode the one-hot output using a fixed enumeration of the alphabet. -/
noncomputable def decodeSymbol [Fintype Γ] (feature : Γ → ℝ) : Γ :=
  ((Finset.univ : Finset Γ).toList.find? (fun a => decide (1 / 2 < feature a))).getD default

/-- The alphabet decoder is applied to the ReLU outputs of the tape head. -/
noncomputable def softRead [Fintype Γ] (p : ℤ) (h : List (ℤ × Γ)) : Γ :=
  decodeSymbol (softSymbolBit p h)

theorem decodeSymbol_onehot [Fintype Γ] (a : Γ) :
    decodeSymbol (fun i : Γ => if i = a then (1 : ℝ) else 0) = a := by
  have he (i : Γ) : decide (1 / 2 < (if i = a then (1 : ℝ) else 0)) = decide (i = a) := by
    by_cases hi : i = a <;> norm_num [hi]
  unfold decodeSymbol
  simp_rw [he]
  have hmem : a ∈ (Finset.univ : Finset Γ).toList := by simp
  generalize hl : (Finset.univ : Finset Γ).toList = l at *
  clear hl
  induction l with
  | nil => simp at hmem
  | cons x l ih =>
    by_cases hx : x = a
    · simp [hx]
    · simp [hx, ih (by simpa [Ne.symm hx] using hmem)]

theorem softRead_eq_latest [Fintype Γ] (p : ℤ) (h : List (ℤ × Γ)) :
    softRead p h = latest p h := by
  unfold softRead
  convert decodeSymbol_onehot (latest p h) using 2
  funext i
  simp only [softSymbolBit_correct, eq_comm (a := i)]

/-- The recurrent finite-alphabet decoder with a fixed-temperature softmax read
computes exactly the TM partial word function on every input. This architecture
supplies unbounded integer address/time features and a discrete finite controller. -/
theorem softmax_tape_eval_eq [Fintype Γ] [Inhabited Λ] (M : TM0.Machine Γ Λ)
    (word : List Γ) :
    (StateTransition.eval (step softRead M) (init word)).map (output softRead) = TM0.eval M word :=
  eval_eq softRead softRead_eq_latest M word

end RigorousNN.Autoregressive.AttentionMachine
