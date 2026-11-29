/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/

module

public import RigorousNN.Autoregressive.SharedCoreTesting
public import Mathlib.LinearAlgebra.Matrix.Dual

/-! # Matrix coordinates for shared linear cores -/

@[expose] public section
namespace RigorousNN.Autoregressive.SharedCore

open Matrix
open scoped Matrix

variable {K A : Type*} [Field K] {d : ℕ}

/-- A uniform open-boundary tensor train, acting on row states from left to right. -/
def ofMatrices (x : Fin d → K) (T : A → Matrix (Fin d) (Fin d) K) (b : Fin d → K) :
    SharedCore K A (Fin d → K) where
  initial := x
  transition a := (T a).transpose.mulVecLin
  readout := dotProductEquiv K _ b

theorem ofMatrices_transition (x : Fin d → K) (T : A → Matrix (Fin d) (Fin d) K)
    (b y : Fin d → K) (a : A) : (ofMatrices x T b).transition a y = y ᵥ* T a := by
  change (T a).transpose *ᵥ y = _
  exact Matrix.mulVec_transpose _ _

/-- Every coordinate-state shared RNN has ordinary row-vector tensor cores. -/
theorem exists_matrices (M : SharedCore K A (Fin d → K)) :
    ∃ (x : Fin d → K) (T : A → Matrix (Fin d) (Fin d) K) (b : Fin d → K),
      ofMatrices x T b = M := by
  refine ⟨M.initial, fun a => (LinearMap.toMatrix' (M.transition a)).transpose,
    (dotProductEquiv K _).symm M.readout, ?_⟩
  cases M with
  | mk x T b =>
    dsimp only [ofMatrices]
    congr
    · funext a
      ext v
      simp
    · exact (dotProductEquiv K _).apply_symm_apply _

end RigorousNN.Autoregressive.SharedCore
