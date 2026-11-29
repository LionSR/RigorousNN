/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
module

public import RigorousNN.Autoregressive.SoftmaxGridMachine
public import RigorousNN.Autoregressive.PartialRecursiveAttention
import Mathlib.Tactic.Ring

/-! # A single discrete softmax decoder interpreting arbitrary partial programs -/

@[expose] public section

namespace RigorousNN.Autoregressive.GridTransformer

open Turing AttentionMachine GridSchedule

/-- One fixed finite transition table and three ordinary softmax heads suffice
for all codes and all inputs. A single uniform positional map enumerates the grid.
The equality of partial numerical functions includes divergent programs. -/
theorem softmax_grid_universal_interpreter :
    ∃ (k : ℕ) (startState : Fin k)
      (M : Fin k → CodeAlphabet → Option (Fin k × TM0.Stmt CodeAlphabet)),
      letI : Inhabited (Fin k) := ⟨startState⟩
      ∀ (c : Nat.Partrec.Code) (x : ℕ),
        (gridEval M (codeWord [Encodable.encode c, x])).map
          (fun tape => (decodeWord tape).headI) = c.eval x := by
  obtain ⟨k,init,M,hu⟩ := universal_finite_TM0
  let : Inhabited (Fin k) := ⟨init⟩
  refine ⟨k, init, M, fun c x => ?_⟩
  have hsim := softmax_grid_eval_eq (Γ := CodeAlphabet) (Λ := Fin k) M
    (codeWord [Encodable.encode c, x])
  exact (congrArg (Part.map (fun tape => (decodeWord tape).headI)) hsim).trans (hu c x)

/-- Row r starts at token r² in the input-length-independent schedule. -/
theorem start_grid_eq_sq (r : ℕ) : GridSchedule.start 1 r = r ^ 2 := by
  induction r with
  | zero => rfl
  | succ r ih => rw [GridSchedule.start, ih, width]; ring

/-- By this many tokens (including the prompt), every cell of TM step t is
available. This counts the simulation of a given machine, including padding. -/
theorem tape_row_token_budget (wordLength t : ℕ) (s : Site 1) (hs : s.row = wordLength + t) :
    s.slot < (wordLength + t + 1) ^ 2 := by
  rw [← start_grid_eq_sq, ← hs, GridSchedule.start]
  exact Nat.add_lt_add_left s.col.isLt _

end RigorousNN.Autoregressive.GridTransformer
