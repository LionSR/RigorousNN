/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
import TNLean.PEPS.Approximation.PolynomialPEPSTheorem
import RigorousNN.DBM.SquareLatticePEPS

/-!
# End-to-End Polynomial DBM Approximation of 2D Gapped Ground States

Instantiates `RigorousNN.DBM.isSquareGroundState_hasDBMApproximation` with TNLean's
unconditional 2D polynomial PEPS approximation theorem
(`TNLean.PEPS.Approximation.polynomialPEPSApproximation`), giving a zero-hypothesis,
end-to-end Lean proof that every unique gapped ground state of a nearest-neighbor qubit
Hamiltonian on the open `L × L` square lattice (`L ≥ 2`) is approximated within `L⁻¹`
(up to a global phase) by a two-hidden-layer Deep Boltzmann Machine of polynomial size.

* `gapped_2d_squareGroundState_polynomial_dbm` — unconditional end-to-end 2D ground-state DBM
  approximation stated via `IsSquareGroundState`.
* `gapped_2d_squareInteraction_polynomial_dbm` — unfolded form stated directly in terms of
  `SquareInteraction L 2`, `IsHermitian`, `IsGapped`, and `groundSpace`.
-/

open scoped Matrix.Norms.L2Operator

namespace RigorousNN
namespace DBM

open ManyBody (Config Qudits SquareLatticeVertex SquareInteraction IsGapped groundSpace)
open TNLean.PEPS.Approximation

/-- **End-to-End 2D Gapped Local Hamiltonian Ground State $\to$ Polynomial-Size DBM**:
for every interaction norm bound `J > 0` and spectral gap `Δ > 0`, there exist uniform
constants `C, c > 0` such that every unique gapped ground state `Ω` of a nearest-neighbor
qubit Hamiltonian on the open `L × L` square lattice (`L ≥ 2`) admits a nonzero
two-hidden-layer DBM approximation (`HasDBMApproximation C c L Ω`) with
`m₁ ≤ 128 L² (C L^c + 1)^4` hidden units, `m₂ ≤ 2 L² ⌈log₂ ⌈C L^c⌉⌉ + L²` deep units, and
normalized Euclidean error at most `L⁻¹` up to a global phase. -/
theorem gapped_2d_squareGroundState_polynomial_dbm {J Δ : ℝ} (hJ : 0 < J) (hΔ : 0 < Δ) :
    ∃ C c : ℝ, 0 < C ∧ 0 < c ∧
      ∀ L : ℕ, 2 ≤ L →
        ∀ Ω : EuclideanSpace ℂ (Config (Qudits (SquareLatticeVertex L L) 2)),
          IsSquareGroundState 2 J Δ L Ω → HasDBMApproximation C c L Ω :=
  isSquareGroundState_hasDBMApproximation polynomialPEPSApproximation hJ hΔ

/-- Unfolded end-to-end 2D ground-state DBM approximation stated directly in terms of a
Hermitian nearest-neighbor `SquareInteraction L 2` with term norms `≤ J`, spectral gap `Δ`,
and unique unit ground vector `Ω`. -/
theorem gapped_2d_squareInteraction_polynomial_dbm {J Δ : ℝ} (hJ : 0 < J) (hΔ : 0 < Δ) :
    ∃ C c : ℝ, 0 < C ∧ 0 < c ∧
      ∀ L : ℕ, 2 ≤ L → ∀ h : SquareInteraction L 2, h.hamiltonian.IsHermitian →
        (∀ i, ‖h.term i‖ ≤ J) →
        ∀ E₀ : ℝ, ∀ Ω : EuclideanSpace ℂ (Config (Qudits (SquareLatticeVertex L L) 2)),
          ‖Ω‖ = 1 → IsGapped h.hamiltonian E₀ Δ →
          groundSpace h.hamiltonian E₀ = Submodule.span ℂ {Ω} →
          HasDBMApproximation C c L Ω :=
  polynomialDBMApproximation_of_polynomialPEPSApproximation polynomialPEPSApproximation J Δ hJ hΔ

end DBM
end RigorousNN
