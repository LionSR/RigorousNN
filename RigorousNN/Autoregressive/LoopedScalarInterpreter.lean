/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
module

public import RigorousNN.Autoregressive.LoopedScalarTape

/-!
# A tied one-head, one-value-channel partial-recursive interpreter

The fixed machine alphabet is numbered with blank at zero. Its entire local
state per site is just that scalar, with absolute positional keys and a static
endpoint flag. Only the final observation maps real numbers back to the finite
alphabet. Two guard slots give an allocation of `max 1 n + 2T + 2`.
-/

@[expose] public section

namespace RigorousNN.Autoregressive.LoopedTape.Scalar

open Turing CellularMachine

/-- Choose a faithful finite digit code with the blank mapped to zero. -/
noncomputable def alphabetCode {A : Type*} [Fintype A] (blank : A) : A ≃ Fin (Fintype.card A) := by
  classical
  let e := Fintype.equivFin A
  let zero : Fin (Fintype.card A) := ⟨0, Fintype.card_pos_iff.mpr ⟨blank⟩⟩
  exact e.trans (Equiv.swap (e blank) zero)

@[simp] theorem alphabetCode_blank {A : Type*} [Fintype A] (blank : A) :
    ((alphabetCode blank) blank).val = 0 := by simp [alphabetCode]

/-- Observe a final alphabet digit. Every reachable input is an exact integer digit. -/
noncomputable def decodeDigit {A : Type*} {m : ℕ} (e : A ≃ Fin m) (blank : A) (u : ℝ) : A :=
  if h : ⌊u⌋₊ < m then e.symm ⟨⌊u⌋₊, h⟩ else blank

@[simp] theorem decodeDigit_cast {A : Type*} {m : ℕ} (e : A ≃ Fin m) (blank x : A) :
    decodeDigit e blank ((e x).val : ℝ) = x := by
  simp [decodeDigit, (e x).isLt]

variable {Γ Λ : Type*} [Inhabited Γ] [Inhabited Λ] [Fintype Γ] [Fintype Λ]

/-- Decode the interior of a finite-horizon scalar-feedback run. -/
noncomputable def observedRow (M : TM0.Machine Γ Λ) (word : List Γ) (T : ℕ)
    (i : Fin (width word.length T)) : Cell Γ Λ :=
  let e := alphabetCode (blank : Cell Γ Λ)
  let run := scalarRepeat e.toEmbedding (nextCell M) (fun _ _ => 0)
    (scalarEncode e.toEmbedding blank (window (w := width word.length T) T (initial word))) T
  decodeDigit e blank (run ⟨i.val + 1, by omega⟩)

/-- Every intermediate register is the digit of its exact Turing tape cell,
with two permanently zero guards. -/
theorem scalar_registers_eq (M : TM0.Machine Γ Λ) (word : List Γ) (T t : ℕ) (ht : t ≤ T)
    (noise : ℕ → Fin (width word.length T + 2) → ℝ) (hn : ∀ t i, |noise t i| ≤ 1 / 8) :
    let e := (alphabetCode (blank : Cell Γ Λ)).toEmbedding
    scalarRepeat e (nextCell M) noise (scalarEncode e blank (window T (initial word))) t =
      scalarEncode e blank (window T (row M word t)) := by
  dsimp only
  rw [scalarRepeat_encode _ _ _ (alphabetCode_blank _) _ _ hn, finite_iterate_eq M word T t ht]

@[simp] theorem observedRow_eq (M : TM0.Machine Γ Λ) (word : List Γ) (T : ℕ)
    (i : Fin (width word.length T)) :
    observedRow M word T i = row M word T ((i.val : ℤ) - T) := by
  dsimp only [observedRow]
  rw [scalar_registers_eq M word T T le_rfl _ (by intros; norm_num)]
  simp [scalarEncode, paddedCode, window]

/-- Partial word output obtained by searching horizons of the scalar block. -/
noncomputable def scalarEval (M : TM0.Machine Γ Λ) (word : List Γ) : Part (ListBlank Γ) :=
  observe M word.length (observedRow M word)

theorem scalar_eval_eq (M : TM0.Machine Γ Λ) (word : List Γ) :
    scalarEval M word = TM0.eval M word := by
  classical
  have he : observedRow M word = outputRow gaussian M word := by
    funext t i
    rw [observedRow_eq, outputRow_eq]
  rw [← loop_eval_eq gaussian M word, scalarEval, LoopedTape.eval, he]

open AttentionMachine

/-- One shared ordinary head, a scalar recurrent channel and a single
positionwise ReLU hidden layer interpret all partial-recursive programs. -/
theorem scalar_universal_interpreter :
    ∃ (k : ℕ) (start : Fin k) (M : Fin k → CodeAlphabet → Option (Fin k × TM0.Stmt CodeAlphabet)),
      letI : Inhabited (Fin k) := ⟨start⟩
      ∀ (c : Nat.Partrec.Code) (x : ℕ), (scalarEval M (codeWord [Encodable.encode c, x])).map
        (fun tape => (decodeWord tape).headI) = c.eval x := by
  obtain ⟨k, start, M, hu⟩ := universal_finite_TM0
  let : Inhabited (Fin k) := ⟨start⟩
  refine ⟨k, start, M, fun c x => ?_⟩
  rw [scalar_eval_eq (M := M) (codeWord [Encodable.encode c, x])]
  exact hu c x

end RigorousNN.Autoregressive.LoopedTape.Scalar
