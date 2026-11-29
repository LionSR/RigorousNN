/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/

import RigorousNN.Autoregressive.SharedCoreMatrices
import RigorousNN.Autoregressive.TensorialRNN

/-! # Uniform tensor trains, tied linear RNNs, and the word Hankel invariant -/

namespace RigorousNN.Autoregressive.SharedCore

open Matrix
open scoped Matrix

variable {d : ℕ}

private theorem tied_hidden {n : ℕ} (x b : Fin d → ℂ)
    (T : Fin 2 → Matrix (Fin d) (Fin d) ℂ) (v : Fin n → Fin 2) (k : ℕ) (hk : k ≤ n) :
    (LinearTensorialRNN.mk x (fun _ => T) b : LinearTensorialRNN n d).hiddenState v k hk =
      (ofMatrices x T b).advance (List.ofFn fun i : Fin k => v (i.castLE hk)) x := by
  induction k with
  | zero => simp [LinearTensorialRNN.hiddenState]
  | succ k ih =>
    rw [List.ofFn_succ', List.concat_eq_append, advance_append, advance_cons, advance_nil,
      ofMatrices_transition, LinearTensorialRNN.hiddenState, ih]
    rfl

/-- Identical shared matrices work at every word length in the repository's
site-indexed linear tensorial RNN. -/
theorem linearRNN_eval (x b : Fin d → ℂ) (T : Fin 2 → Matrix (Fin d) (Fin d) ℂ)
    (n : ℕ) (v : Fin n → Fin 2) :
    (LinearTensorialRNN.mk x (fun _ => T) b : LinearTensorialRNN n d).eval v =
      (ofMatrices x T b).score (List.ofFn v) := by
  rw [LinearTensorialRNN.eval, tied_hidden]
  exact dotProduct_comm _ _

/-- The same coefficient family contracts the shared open-boundary MPS. -/
theorem openMPS_eval (x b : Fin d → ℂ) (T : Fin 2 → Matrix (Fin d) (Fin d) ℂ)
    (n : ℕ) (v : Fin n → Fin 2) :
    (OpenMPS.mk x (fun _ => T) b : OpenMPS n d).eval v =
      (ofMatrices x T b).score (List.ofFn v) := by
  rw [← linearRNN_eval]
  exact (openMPSLinearRNNEquiv_eval _ v).symm

/-- A binary amplitude function admits one set of bond-`d` MPS parameters for
all system sizes iff the full word Hankel space has dimension at most `d`. -/
theorem uniform_openMPS_iff_hankel {f : List (Fin 2) → ℂ} :
    (∃ (x b : Fin d → ℂ) (T : Fin 2 → Matrix (Fin d) (Fin d) ℂ),
      ∀ n (v : Fin n → Fin 2), (OpenMPS.mk x (fun _ => T) b : OpenMPS n d).eval v =
        f (List.ofFn v)) ↔
    FiniteDimensional ℂ (residualSpace f) ∧ Module.finrank ℂ (residualSpace f) ≤ d := by
  rw [← exists_iff_hankel]
  constructor
  · rintro ⟨x, b, T, h⟩
    refine ⟨ofMatrices x T b, funext fun w => ?_⟩
    simpa [openMPS_eval] using h w.length w.get
  · rintro ⟨M, rfl⟩
    obtain ⟨x, T, b, rfl⟩ := M.exists_matrices
    exact ⟨x, b, T, openMPS_eval x b T⟩

end RigorousNN.Autoregressive.SharedCore
