/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
module

public import RigorousNN.Autoregressive.FrozenAttentionAdapter

/-!
# Training traces compatible with one tied low-rank update

Stack all observed states as columns. The desired increments must respect every
linear dependency among those columns. Once this consistency holds, the rank
of the increments is precisely the required adapter rank, including when the
trained transition is rolled out using its own previous states.
-/

@[expose] public section

open Matrix
open scoped Matrix

namespace RigorousNN.Autoregressive.TiedAdapter

variable {F D I : Type*} [Field F] [Fintype D]

/-- Columnwise observations for multiple trajectories and times. -/
def traceStates (z : I → ℕ → D → F) (t start : ℕ) : Matrix D (I × Fin t) F :=
  Matrix.of fun k j => z j.1 (j.2.val + start) k

private theorem trace_step_iff (M : Matrix D D F) (z : I → ℕ → D → F) (t : ℕ) :
    M * traceStates z t 0 = traceStates z t 1 ↔
      ∀ i (j : Fin t), M *ᵥ z i j.val = z i (j.val + 1) := by
  constructor
  · intro he i j
    funext k
    simpa [traceStates, Matrix.mulVec, dotProduct, Matrix.mul_apply] using
      congrFun (congrFun he k) (i,j)
  · intro he
    ext k ⟨i,j⟩
    simpa [traceStates, Matrix.mulVec, dotProduct, Matrix.mul_apply] using congrFun (he i j) k

private theorem trace_rollout_iff (M : Matrix D D F) (z : I → ℕ → D → F) (t : ℕ) :
    (∀ i k, k ≤ t → M.mulVec^[k] (z i 0) = z i k) ↔
      M * traceStates z t 0 = traceStates z t 1 := by
  rw [trace_step_iff]
  constructor
  · intro he i j
    have h := he i (j.val + 1) j.isLt
    rwa [Function.iterate_succ_apply', he i j.val j.isLt.le] at h
  · intro he i k hk
    induction k with
    | zero => rfl
    | succ k ih => rw [Function.iterate_succ_apply', ih (by omega)]; exact he i ⟨k, hk⟩

/-- A rank budget is feasible for the entire collection of free-running trajectories
if and only if the frozen-data dependencies and the increment rank allow it. -/
theorem shared_rollout_adapter_iff [Fintype I] (A : Matrix D D F) (z : I → ℕ → D → F) (t r : ℕ) :
    let H := traceStates z t 0
    let E := traceStates z t 1 - A * H
    (∃ B : Matrix D D F, B.rank ≤ r ∧ ∀ i k, k ≤ t →
      (A+B).mulVec^[k] (z i 0) = z i k) ↔
      LinearMap.ker H.mulVecLin ≤ LinearMap.ker E.mulVecLin ∧ E.rank ≤ r := by
  classical
  let H := traceStates z t 0
  let E := traceStates z t 1 - A * H
  have h := Attention.matrix_lift_min_rank (1 : Matrix D D F) H E r
  simp only [mulVecLin_one, LinearMap.range_id, le_top, true_and, Matrix.one_mul] at h
  dsimp only
  apply Iff.trans _ h
  apply exists_congr
  intro B
  apply and_congr_right
  intro _
  rw [trace_rollout_iff, Matrix.add_mul]
  exact ⟨eq_sub_of_add_eq', fun h' => by rw [h']; dsimp [E,H]; abel⟩

end RigorousNN.Autoregressive.TiedAdapter
