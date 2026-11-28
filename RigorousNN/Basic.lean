/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
import Mathlib.Analysis.Complex.Exponential
import Mathlib.Analysis.SpecialFunctions.Complex.Log
import QICLean.Circuit.Core.Qudit
import TNLean.MPS.Tensor.Defs
import TNLean.PEPS.Tensor.Network.Defs

/-!
# RigorousNN shared foundations

Verifies that Mathlib, QICLean, and TNLean resolve together cleanly, and
provides small complex-algebraic solvers (`exists_sq_eq`, `exists_add_inv_eq`)
reused across the RBM, Jastrow, and DBM gadget constructions.
-/

namespace RigorousNN

/-- Every complex number has a complex square root. -/
lemma exists_sq_eq (z : ℂ) : ∃ w : ℂ, w ^ 2 = z := by
  by_cases hz : z = 0
  · exact ⟨0, by simp [hz]⟩
  · refine ⟨Complex.exp (Complex.log z / 2), ?_⟩
    rw [← Complex.exp_nat_mul]
    have h2 : ((2 : ℕ) : ℂ) * (Complex.log z / 2) = Complex.log z := by push_cast; ring
    rw [h2, Complex.exp_log hz]

/-- Every nonzero complex number has a nonzero complex square root. -/
lemma exists_sq_eq_of_ne_zero {z : ℂ} (hz : z ≠ 0) : ∃ w : ℂ, w ≠ 0 ∧ w ^ 2 = z := by
  rcases exists_sq_eq z with ⟨w, hw⟩
  refine ⟨w, ?_, hw⟩
  intro h0
  rw [h0, zero_pow (by norm_num)] at hw
  exact hz hw.symm

/-- For every `s : ℂ`, the reciprocal quadratic `x + x⁻¹ = s` admits a nonzero
complex root `x : ℂ` (used for Jastrow RBM factors and DBM edge-splitting gadgets). -/
lemma exists_add_inv_eq (s : ℂ) : ∃ x : ℂ, x ≠ 0 ∧ x + x⁻¹ = s := by
  rcases exists_sq_eq (s ^ 2 - 4) with ⟨d, hd⟩
  let x : ℂ := (s + d) / 2
  let y : ℂ := (s - d) / 2
  have hxy : x * y = 1 := by
    dsimp [x, y]
    calc
      (s + d) / 2 * ((s - d) / 2) = (s ^ 2 - d ^ 2) / 4 := by ring
      _ = (s ^ 2 - (s ^ 2 - 4)) / 4 := by rw [hd]
      _ = 1 := by ring
  have hx : x ≠ 0 := by
    intro h0
    rw [h0, zero_mul] at hxy
    exact zero_ne_one hxy
  have hinv : x⁻¹ = y := inv_eq_of_mul_eq_one_right hxy
  refine ⟨x, hx, ?_⟩
  rw [hinv]
  dsimp [x, y]
  ring

end RigorousNN
