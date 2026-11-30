/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
import TNLean.PEPS.Approximation.PolynomialPEPSTheorem
import TNLean.PEPS.Approximation.RangePolynomialPEPSClosedConstant
import RigorousNN.DBM.SquareLatticePEPS

/-!
# End-to-End Polynomial DBM Approximation of 2D Gapped Ground States

Instantiates `RigorousNN.DBM.hasDBMApproximation_of_hasPEPSApproximation` with TNLean's
unconditional 2D polynomial PEPS approximation theorems (`polynomialPEPSApproximation_explicit`
for nearest-neighbor Hamiltonians and `rangePolynomialPEPSApproximation_explicit` for arbitrary
finite interaction range `R ≥ 1`), giving zero-hypothesis, end-to-end Lean proofs that every
unique gapped ground state of a local qubit Hamiltonian on the open `L × L` square lattice
(`L ≥ 2`) is approximated within `L⁻¹` (and quantum fidelity `≥ 1 - L⁻²`, up to a global phase)
by a two-hidden-layer Deep Boltzmann Machine of explicit polynomial size.

* `gapped_2d_squareGroundState_polynomial_dbm_explicit`,
  `gapped_2d_squareGroundState_polynomial_dbm`,
  `gapped_2d_squareGroundState_polynomial_dbm_fidelity` — nearest-neighbor 2D square-lattice
  gapped ground-state DBM approximation with explicit closed-form constants and fidelity bound.
* `gapped_2d_squareInteraction_polynomial_dbm` — unfolded form stated directly in terms of
  `SquareInteraction L 2`, `IsHermitian`, `IsGapped`, and `groundSpace`.
* `gapped_2d_rangeSquareGroundState_polynomial_dbm_explicit`,
  `gapped_2d_rangeSquareGroundState_polynomial_dbm`,
  `gapped_2d_rangeSquareGroundState_polynomial_dbm_fidelity` — arbitrary finite interaction
  range `R ≥ 1` on the open `L × L` square lattice with explicit closed-form constants and
  quantum fidelity `≥ 1 - L⁻²`.
-/

open scoped Matrix.Norms.L2Operator

namespace RigorousNN
namespace DBM

open ManyBody (Config Qudits SquareLatticeVertex SquareInteraction IsGapped groundSpace)
open TNLean.PEPS.Approximation

/-- **End-to-End 2D Gapped Nearest-Neighbor Ground State $\to$ Explicit-Constant Polynomial DBM**:
every unique gapped ground state `Ω` of a nearest-neighbor qubit Hamiltonian on the open `L × L`
square lattice (`L ≥ 2`) admits a nonzero two-hidden-layer DBM approximation
`HasDBMApproximation (pepsBondPrefactor 2 J Δ) (pepsBondExponent 2 J Δ) L Ω`. -/
theorem gapped_2d_squareGroundState_polynomial_dbm_explicit {J Δ : ℝ} (hJ : 0 < J) (hΔ : 0 < Δ)
    {L : ℕ} (hL : 2 ≤ L)
    {Ω : EuclideanSpace ℂ (Config (Qudits (SquareLatticeVertex L L) 2))}
    (hΩ : IsSquareGroundState 2 J Δ L Ω) :
    HasDBMApproximation (pepsBondPrefactor 2 J Δ) (pepsBondExponent 2 J Δ) L Ω := by
  obtain ⟨h, hHerm, hterm, E₀, hnorm, hgap, hgs⟩ := hΩ
  exact hasDBMApproximation_of_hasPEPSApproximation
    (pepsBondPrefactor_pos 2 J Δ) (pepsBondExponent_pos 2 J Δ) hL
    (polynomialPEPSApproximation_explicit (le_refl 2) hJ hΔ L hL h hHerm hterm E₀ Ω
      hnorm hgap hgs)

/-- **End-to-End 2D Gapped Nearest-Neighbor Ground State $\to$ Polynomial-Size DBM**:
existential uniform-constant form stated via `IsSquareGroundState`. -/
theorem gapped_2d_squareGroundState_polynomial_dbm {J Δ : ℝ} (hJ : 0 < J) (hΔ : 0 < Δ) :
    ∃ C c : ℝ, 0 < C ∧ 0 < c ∧
      ∀ L : ℕ, 2 ≤ L →
        ∀ Ω : EuclideanSpace ℂ (Config (Qudits (SquareLatticeVertex L L) 2)),
          IsSquareGroundState 2 J Δ L Ω → HasDBMApproximation C c L Ω :=
  ⟨pepsBondPrefactor 2 J Δ, pepsBondExponent 2 J Δ,
    pepsBondPrefactor_pos 2 J Δ, pepsBondExponent_pos 2 J Δ,
    fun _ hL _ hΩ => gapped_2d_squareGroundState_polynomial_dbm_explicit hJ hΔ hL hΩ⟩

/-- **Quantum Fidelity Corollary (2D Nearest-Neighbor Ground State $\to$ DBM)**:
every `IsSquareGroundState 2 J Δ L Ω` (`L ≥ 2`) admits a polynomial-size two-hidden-layer DBM
achieving quantum state fidelity at least `1 - L⁻²`. -/
theorem gapped_2d_squareGroundState_polynomial_dbm_fidelity {J Δ : ℝ} (hJ : 0 < J) (hΔ : 0 < Δ)
    {L : ℕ} (hL : 2 ≤ L)
    {Ω : EuclideanSpace ℂ (Config (Qudits (SquareLatticeVertex L L) 2))}
    (hΩ : IsSquareGroundState 2 J Δ L Ω) :
    let C := pepsBondPrefactor 2 J Δ
    let c := pepsBondExponent 2 J Δ
    ∃ (m₁ m₂ : ℕ) (dbm : DeepBM (L * L) m₁ m₂),
      (m₁ : ℝ) ≤ 128 * (L : ℝ) ^ 2 * (C * (L : ℝ) ^ c + 1) ^ 4 ∧
      m₂ ≤ 2 * (L * L) * Nat.clog 2 ⌈C * (L : ℝ) ^ c⌉₊ + L * L ∧
      dbmSquareVector dbm ≠ 0 ∧
      1 - (L : ℝ)⁻¹ ^ 2 ≤
        ‖@inner ℂ _ _ Ω (dbmSquareVector dbm)‖ ^ 2 / ‖dbmSquareVector dbm‖ ^ 2 :=
  (gapped_2d_squareGroundState_polynomial_dbm_explicit hJ hΔ hL hΩ).fidelity_ge hΩ.norm_eq_one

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

/-- **End-to-End 2D Arbitrary Finite-Range (`R ≥ 1`) Gapped Ground State $\to$ Explicit-Constant
Polynomial DBM**: every unique gapped ground state `Ω` of a range-`R` qubit Hamiltonian on the
open `L × L` square lattice (`L ≥ 2`) admits a nonzero two-hidden-layer DBM approximation
`HasDBMApproximation (rangePEPSBondPrefactor 2 R J Δ) (rangePEPSBondExponent 2 R J Δ) L Ω`. -/
theorem gapped_2d_rangeSquareGroundState_polynomial_dbm_explicit {R : ℕ} (hR : 1 ≤ R)
    {J Δ : ℝ} (hJ : 0 < J) (hΔ : 0 < Δ) {L : ℕ} (hL : 2 ≤ L)
    {Ω : EuclideanSpace ℂ (Config (Qudits (SquareLatticeVertex L L) 2))}
    (hΩ : IsRangeSquareGroundState 2 R J Δ L Ω) :
    HasDBMApproximation (rangePEPSBondPrefactor 2 R J Δ) (rangePEPSBondExponent 2 R J Δ) L Ω :=
  hasDBMApproximation_of_hasPEPSApproximation
    (rangePEPSBondPrefactor_pos 2 R J Δ) (rangePEPSBondExponent_pos 2 R J Δ) hL
    (rangePolynomialPEPSApproximation_explicit (le_refl 2) hR hJ hΔ L hL Ω hΩ)

/-- **End-to-End 2D Arbitrary Finite-Range (`R ≥ 1`) Gapped Ground State $\to$ Polynomial DBM**:
existential uniform-constant form stated via `IsRangeSquareGroundState`. -/
theorem gapped_2d_rangeSquareGroundState_polynomial_dbm {R : ℕ} (hR : 1 ≤ R)
    {J Δ : ℝ} (hJ : 0 < J) (hΔ : 0 < Δ) :
    ∃ C c : ℝ, 0 < C ∧ 0 < c ∧
      ∀ L : ℕ, 2 ≤ L →
        ∀ Ω : EuclideanSpace ℂ (Config (Qudits (SquareLatticeVertex L L) 2)),
          IsRangeSquareGroundState 2 R J Δ L Ω → HasDBMApproximation C c L Ω :=
  ⟨rangePEPSBondPrefactor 2 R J Δ, rangePEPSBondExponent 2 R J Δ,
    rangePEPSBondPrefactor_pos 2 R J Δ, rangePEPSBondExponent_pos 2 R J Δ,
    fun _ hL _ hΩ => gapped_2d_rangeSquareGroundState_polynomial_dbm_explicit hR hJ hΔ hL hΩ⟩

/-- **Quantum Fidelity Corollary (2D Range-`R` Ground State $\to$ DBM)**:
every `IsRangeSquareGroundState 2 R J Δ L Ω` (`R ≥ 1`, `L ≥ 2`) admits a polynomial-size
two-hidden-layer DBM achieving quantum state fidelity at least `1 - L⁻²`. -/
theorem gapped_2d_rangeSquareGroundState_polynomial_dbm_fidelity {R : ℕ} (hR : 1 ≤ R)
    {J Δ : ℝ} (hJ : 0 < J) (hΔ : 0 < Δ) {L : ℕ} (hL : 2 ≤ L)
    {Ω : EuclideanSpace ℂ (Config (Qudits (SquareLatticeVertex L L) 2))}
    (hΩ : IsRangeSquareGroundState 2 R J Δ L Ω) :
    let C := rangePEPSBondPrefactor 2 R J Δ
    let c := rangePEPSBondExponent 2 R J Δ
    ∃ (m₁ m₂ : ℕ) (dbm : DeepBM (L * L) m₁ m₂),
      (m₁ : ℝ) ≤ 128 * (L : ℝ) ^ 2 * (C * (L : ℝ) ^ c + 1) ^ 4 ∧
      m₂ ≤ 2 * (L * L) * Nat.clog 2 ⌈C * (L : ℝ) ^ c⌉₊ + L * L ∧
      dbmSquareVector dbm ≠ 0 ∧
      1 - (L : ℝ)⁻¹ ^ 2 ≤
        ‖@inner ℂ _ _ Ω (dbmSquareVector dbm)‖ ^ 2 / ‖dbmSquareVector dbm‖ ^ 2 :=
  (gapped_2d_rangeSquareGroundState_polynomial_dbm_explicit hR hJ hΔ hL hΩ).fidelity_ge
    hΩ.norm_eq_one

end DBM
end RigorousNN
