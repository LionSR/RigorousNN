/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
import TNLean.MPS.AreaLaw.Approximation.StripApproximation
import RigorousNN.NTC.ChainGroundState

/-!
# End-to-End Neural Quantum State Approximations for Quasi-1D Gapped Strip Ground States

Connects TNLean's unconditional bounded-width 2D strip MPS approximation
(`TNLean.MPS.AreaLaw.exists_stripMPS_norm_sub_le`) directly to four neural quantum state
architectures on the `L * w` physical sites in column-snake order — end-to-end in Lean with
zero external hypotheses and explicit resource bounds that are polynomial in the strip length `L`
for every fixed strip width `w ≥ 1`:

* `stripBondBound` — explicit `O_w(L^{c(R, J, Δ) · w})` bond-dimension bound.
* `gapped_strip_polynomial_openMPS` — normalized `OpenMPS (L * w) D` within `ℓ²` error `1 / L`
  and quantum fidelity `≥ 1 - (1 / L)²`.
* `gapped_strip_polynomial_relu` — native depth-`(L * w)` ReLU MLPs (`Layer (L * w) 1`) of
  width `≤ L * w + 4 D`, error `≤ 1 / L`, fidelity `≥ 1 - (1 / L)²`.
* `gapped_strip_polynomial_arTensorialRNN` — exact normalized autoregressive tensorial RNN
  (`RightCanonicalMPS.toARState : ARState (L * w)`) of hidden dimension `≤ D`, error `≤ 1 / L`,
  fidelity `≥ 1 - (1 / L)²`.
* `gapped_strip_polynomial_dbm` — two-hidden-layer `DeepBM (L * w) m₁ m₂` with
  `m₁ ≤ 32 * (L * w) * D²` and tight `m₂ ≤ (L * w - 1) * ⌈log₂ D⌉ + L * w`, error `≤ 1 / L`,
  fidelity `≥ 1 - (1 / L)²`.
* `gapped_strip_polynomial_softplus_nqs_parallel` &
  `gapped_strip_polynomial_softplus_nqs_sequential` — pure softplus feedforward NQS
  (`Layer (4 * ((L * w) * d)) 2`) via Sharir–Shashua–Carleo (2022) with explicit polynomial
  depth and neuron counts in `L` (at fixed width `w`), normalized `ℓ²` error `≤ 2 / L` up to a
  global phase, and quantum fidelity `≥ 1 - (2 / L)²`.
-/

open scoped BigOperators Matrix Matrix.Norms.L2Operator

namespace RigorousNN
namespace NTC

open RigorousNN.NN RigorousNN.DBM RigorousNN.Autoregressive
open ManyBody (PlaneInteraction rectangularDomain IsGapped groundSpace)
open TNLean.MPS.AreaLaw

/-- Explicit bond-dimension bound for a gapped range-`R` Hamiltonian of local dimension `d` on an
`L × w` rectangular strip: exponential in `w²` and polynomial in `L` with exponent
`O(w √(1 + J / Δ))`. -/
noncomputable def stripBondBound (R w L : ℕ) (J Δ : ℝ) (d : ℕ := 2) : ℝ :=
  (Real.exp (stripApproximationConst d R * (1 + J / Δ) * (w : ℝ) ^ 2) + 1) *
    (L : ℝ) ^ (stripApproximationExponent d R * Real.sqrt (1 + J / Δ) * (w : ℝ))

private lemma norm_stripSnakeState_sub {L w d : ℕ}
    (Φ Ω : EuclideanSpace ℂ (↥(rectangularDomain L w) → Fin d)) :
    ‖stripSnakeState d Φ - stripSnakeState d Ω‖ = ‖Φ - Ω‖ := by
  have hsub : stripSnakeState d Φ - stripSnakeState d Ω = stripSnakeState d (Φ - Ω) := by
    ext v; rfl
  rw [hsub, norm_stripSnakeState]

/-- **End-to-End Quasi-1D Strip Gapped Ground State $\to$ `OpenMPS`**: every unique gapped ground
state `Ω` of a finite-range Hamiltonian of local dimension `d` on the `L × w` strip (`L, w ≥ 1`) is
approximated (in column-snake order `stripSnakeState d Ω`) within `ℓ²` error `1 / L` and quantum
fidelity `≥ 1 - (1 / L)²` by a normalized `OpenMPS (L * w) D d` with
`1 ≤ D ≤ stripBondBound R w L J Δ d`. -/
theorem gapped_strip_polynomial_openMPS
    {R L w d : ℕ} (hL : 1 ≤ L) (hw : 1 ≤ w) (hd : 1 ≤ d)
    {J Δ : ℝ} (hJ : 0 ≤ J) (hΔ : 0 < Δ)
    (h : PlaneInteraction (rectangularDomain L w) d R)
    (hh : ∀ X, (h.term X).IsHermitian) (hhJ : ∀ X, ‖h.term X‖ ≤ J)
    {E₀ : ℝ} {Ω : EuclideanSpace ℂ (↥(rectangularDomain L w) → Fin d)}
    (hΩ : ‖Ω‖ = 1) (hgap : IsGapped h.hamiltonian E₀ Δ)
    (hspan : groundSpace h.hamiltonian E₀ = Submodule.span ℂ {Ω}) :
    ∃ (D : ℕ) (mps : OpenMPS (L * w) D d),
      1 ≤ D ∧
      (D : ℝ) ≤ stripBondBound R w L J Δ d ∧
      ‖stateVec mps.eval‖ = 1 ∧
      ‖stateVec mps.eval - stripSnakeState d Ω‖ ≤ 1 / (L : ℝ) ∧
      1 - (1 / (L : ℝ)) ^ 2 ≤ fidelity (fun v => stripSnakeState d Ω v) mps.eval := by
  obtain ⟨D₀, Φ, hΦ, hMPS, herr, hD₀⟩ :=
    exists_stripMPS_norm_sub_le hL hw hd hJ hΔ h hh hhJ hΩ hgap hspan
  obtain ⟨mps, hmps⟩ := isOpenMPS_to_openMPS hMPS
  have hvec : stateVec mps.eval = stripSnakeState d Φ := by
    ext v; exact hmps v
  have hL1 : (1 : ℝ) ≤ (L : ℝ) := by exact_mod_cast hL
  have hexp_nn : 0 ≤ stripApproximationExponent d R * Real.sqrt (1 + J / Δ) * (w : ℝ) := by
    unfold stripApproximationExponent
    positivity
  have hpow_ge1 : 1 ≤ (L : ℝ) ^ (stripApproximationExponent d R * Real.sqrt (1 + J / Δ) * w) :=
    Real.one_le_rpow hL1 hexp_nn
  have hD_le : ((max 1 D₀ : ℕ) : ℝ) ≤ stripBondBound R w L J Δ d := by
    have hmax : ((max 1 D₀ : ℕ) : ℝ) ≤ (D₀ : ℝ) + 1 := by
      rcases le_total 1 D₀ with h1 | h1
      · rw [max_eq_right h1]; linarith
      · rw [max_eq_left h1]; norm_cast; omega
    unfold stripBondBound
    linarith
  have hΩs : ‖stripSnakeState d Ω‖ = 1 := (norm_stripSnakeState Ω).trans hΩ
  have hnorm : ‖stateVec mps.eval‖ = 1 := by
    rw [hvec, norm_stripSnakeState, hΦ]
  have herr' : ‖stateVec mps.eval - stripSnakeState d Ω‖ ≤ 1 / (L : ℝ) := by
    rw [hvec, norm_stripSnakeState_sub]
    exact herr
  exact ⟨max 1 D₀, mps, le_max_left 1 D₀, hD_le, hnorm, herr',
    fidelity_ge_one_sub_sq_of_unit_dist_le hΩs hnorm herr'⟩

/-- **End-to-End Quasi-1D Strip Gapped Ground State $\to$ Deep ReLU FNN**: native depth-`(L * w)`
ReLU MLPs (`Layer (L * w) 1`) of width `≤ L * w + 4 D` approximating `stripSnakeState 2 Ω` within
`1 / L` and quantum fidelity `≥ 1 - (1 / L)²`. -/
theorem gapped_strip_polynomial_relu
    {R L w : ℕ} (hL : 1 ≤ L) (hw : 1 ≤ w)
    {J Δ : ℝ} (hJ : 0 ≤ J) (hΔ : 0 < Δ)
    (h : PlaneInteraction (rectangularDomain L w) 2 R)
    (hh : ∀ X, (h.term X).IsHermitian) (hhJ : ∀ X, ‖h.term X‖ ≤ J)
    {E₀ : ℝ} {Ω : EuclideanSpace ℂ (↥(rectangularDomain L w) → Fin 2)}
    (hΩ : ‖Ω‖ = 1) (hgap : IsGapped h.hamiltonian E₀ Δ)
    (hspan : groundSpace h.hamiltonian E₀ = Submodule.span ℂ {Ω}) :
    ∃ (D : ℕ) (netRe netIm : Layer (L * w) 1),
      1 ≤ D ∧
      (D : ℝ) ≤ stripBondBound R w L J Δ ∧
      netRe.IsReLUMLP ∧ netRe.depth = L * w ∧ netRe.width ≤ L * w + 4 * D ∧
      netIm.IsReLUMLP ∧ netIm.depth = L * w ∧ netIm.width ≤ L * w + 4 * D ∧
      (let ψ : (Fin (L * w) → Fin 2) → ℂ := fun v =>
         ((netRe.eval (fun i => ((v i : ℕ) : ℝ)) 0 : ℝ) : ℂ) +
           Complex.I * ((netIm.eval (fun i => ((v i : ℕ) : ℝ)) 0 : ℝ) : ℂ)
       ‖stateVec ψ‖ = 1 ∧
       ‖stateVec ψ - stripSnakeState 2 Ω‖ ≤ 1 / (L : ℝ) ∧
       1 - (1 / (L : ℝ)) ^ 2 ≤ fidelity (fun v => stripSnakeState 2 Ω v) ψ) := by
  have hN : 1 ≤ L * w := Nat.mul_le_mul hL hw
  obtain ⟨D, mps, hD1, hDle, hnorm, herr, _⟩ :=
    gapped_strip_polynomial_openMPS hL hw one_le_two hJ hΔ h hh hhJ hΩ hgap hspan
  obtain ⟨r, hr⟩ : ∃ r, L * w = r + 1 := ⟨L * w - 1, by omega⟩
  have hΩs : ‖stripSnakeState 2 Ω‖ = 1 := (norm_stripSnakeState Ω).trans hΩ
  let mpsR : OpenMPS (r + 1) D :=
    { leftVec := mps.leftVec
      tensors := fun k => mps.tensors (Fin.cast hr.symm k)
      rightVec := mps.rightVec }
  obtain ⟨netReR, netImR, ⟨hR1, hR2, hR3⟩, ⟨hI1, hI2, hI3⟩, hevalR⟩ := openMPS_exact_relu mpsR
  have hcast : ∀ {a b : ℕ} (hab : a = b) (net : Layer a 1),
      ∃ net' : Layer b 1,
        (net.IsReLUMLP → net'.IsReLUMLP) ∧
        net'.depth = net.depth ∧ net'.width = net.width ∧
        ∀ x : Fin b → ℝ, net'.eval x 0 = net.eval (fun i => x (Fin.cast hab i)) 0 := by
    rintro a b rfl net
    exact ⟨net, id, rfl, rfl, fun _ => rfl⟩
  obtain ⟨netRe, hRe1, hRe2, hRe3, hReEval⟩ := hcast hr.symm netReR
  obtain ⟨netIm, hIm1, hIm2, hIm3, hImEval⟩ := hcast hr.symm netImR
  have hmpsR_eval : ∀ v : Fin (L * w) → Fin 2,
      mpsR.eval (fun i => v (Fin.cast hr.symm i)) = mps.eval v := by
    have haux : ∀ {a b : ℕ} (hab : a = b) (m : OpenMPS a D) (v : Fin a → Fin 2),
        (OpenMPS.mk m.leftVec (fun k => m.tensors (Fin.cast hab.symm k)) m.rightVec).eval
          (fun i => v (Fin.cast hab.symm i)) = m.eval v := by
      rintro a b rfl m v; rfl
    exact haux hr mps
  let ψ : (Fin (L * w) → Fin 2) → ℂ := fun v =>
    ((netRe.eval (fun i => ((v i : ℕ) : ℝ)) 0 : ℝ) : ℂ) +
      Complex.I * ((netIm.eval (fun i => ((v i : ℕ) : ℝ)) 0 : ℝ) : ℂ)
  have hvec : stateVec ψ = stateVec mps.eval := by
    ext v
    have hv := hevalR (fun i => v (Fin.cast hr.symm i))
    change ((netRe.eval (fun i => ((v i : ℕ) : ℝ)) 0 : ℝ) : ℂ) +
        Complex.I * ((netIm.eval (fun i => ((v i : ℕ) : ℝ)) 0 : ℝ) : ℂ) = mps.eval v
    rw [hReEval, hImEval]
    have h1 : netReR.eval (fun i => ((v (Fin.cast hr.symm i) : ℕ) : ℝ)) 0 =
        (mpsR.eval (fun i => v (Fin.cast hr.symm i))).re := hv.1
    have h2 : netImR.eval (fun i => ((v (Fin.cast hr.symm i) : ℕ) : ℝ)) 0 =
        (mpsR.eval (fun i => v (Fin.cast hr.symm i))).im := hv.2
    rw [h1, h2, hmpsR_eval v, mul_comm Complex.I, Complex.re_add_im]
  have hnorm' : ‖stateVec ψ‖ = 1 := by rwa [hvec]
  have herr' : ‖stateVec ψ - stripSnakeState 2 Ω‖ ≤ 1 / (L : ℝ) := by rwa [hvec]
  exact ⟨D, netRe, netIm, hD1, hDle,
    hRe1 hR1, by omega, by omega,
    hIm1 hI1, by omega, by omega,
    hnorm', herr', fidelity_ge_one_sub_sq_of_unit_dist_le hΩs hnorm' herr'⟩

/-- **End-to-End Quasi-1D Strip Gapped Ground State $\to$ Exact Autoregressive Tensorial RNN**:
every unique gapped ground state `Ω` on an `L × w` strip (`L, w ≥ 1`) is approximated within
`1 / L` and quantum fidelity `≥ 1 - (1 / L)²` by a normalized autoregressive state
`rc.toARState : ARState (L * w)` with hidden dimension `≤ D ≤ stripBondBound R w L J Δ`. -/
theorem gapped_strip_polynomial_arTensorialRNN
    {R L w : ℕ} (hL : 1 ≤ L) (hw : 1 ≤ w)
    {J Δ : ℝ} (hJ : 0 ≤ J) (hΔ : 0 < Δ)
    (h : PlaneInteraction (rectangularDomain L w) 2 R)
    (hh : ∀ X, (h.term X).IsHermitian) (hhJ : ∀ X, ‖h.term X‖ ≤ J)
    {E₀ : ℝ} {Ω : EuclideanSpace ℂ (↥(rectangularDomain L w) → Fin 2)}
    (hΩ : ‖Ω‖ = 1) (hgap : IsGapped h.hamiltonian E₀ Δ)
    (hspan : groundSpace h.hamiltonian E₀ = Submodule.span ℂ {Ω}) :
    ∃ (D : ℕ) (rc : RightCanonicalMPS (L * w) D),
      1 ≤ D ∧
      (D : ℝ) ≤ stripBondBound R w L J Δ ∧
      ‖stateVec rc.toARState.eval‖ = 1 ∧
      ‖stateVec rc.toARState.eval - stripSnakeState 2 Ω‖ ≤ 1 / (L : ℝ) ∧
      1 - (1 / (L : ℝ)) ^ 2 ≤ fidelity (fun v => stripSnakeState 2 Ω v) rc.toARState.eval := by
  have hN : 1 ≤ L * w := Nat.mul_le_mul hL hw
  have hΩs : ‖stripSnakeState 2 Ω‖ = 1 := (norm_stripSnakeState Ω).trans hΩ
  obtain ⟨D, mps, hD1, hDle, hnorm, herr, _⟩ :=
    gapped_strip_polynomial_openMPS hL hw one_le_two hJ hΔ h hh hhJ hΩ hgap hspan
  have hnorm_sum : (∑ v : Fin (L * w) → Fin 2, ‖mps.eval v‖ ^ 2) = 1 := by
    have hsq := EuclideanSpace.norm_sq_eq (stateVec mps.eval)
    rw [hnorm, one_pow] at hsq
    exact hsq.symm
  obtain ⟨rc, hrc⟩ := exists_rightCanonical_of_openMPS mps hnorm_sum
  have hvec : stateVec rc.toARState.eval = stateVec mps.eval := by
    ext v; exact (rc.toARState_eval hN v).trans (hrc v)
  have hnorm' : ‖stateVec rc.toARState.eval‖ = 1 := by rwa [hvec]
  have herr' : ‖stateVec rc.toARState.eval - stripSnakeState 2 Ω‖ ≤ 1 / (L : ℝ) := by rwa [hvec]
  exact ⟨D, rc, hD1, hDle, hnorm', herr',
    fidelity_ge_one_sub_sq_of_unit_dist_le hΩs hnorm' herr'⟩

/-- **End-to-End Quasi-1D Strip Gapped Ground State $\to$ Two-Hidden-Layer DBM**:
every unique gapped ground state `Ω` on an `L × w` strip (`L, w ≥ 1`) is approximated within
`1 / L` and quantum fidelity `≥ 1 - (1 / L)²` by a `DeepBM (L * w) m₁ m₂` with
`m₁ ≤ 32 * (L * w) * D²` and tight `m₂ ≤ (L * w - 1) * Nat.clog 2 D + L * w`. -/
theorem gapped_strip_polynomial_dbm
    {R L w : ℕ} (hL : 1 ≤ L) (hw : 1 ≤ w)
    {J Δ : ℝ} (hJ : 0 ≤ J) (hΔ : 0 < Δ)
    (h : PlaneInteraction (rectangularDomain L w) 2 R)
    (hh : ∀ X, (h.term X).IsHermitian) (hhJ : ∀ X, ‖h.term X‖ ≤ J)
    {E₀ : ℝ} {Ω : EuclideanSpace ℂ (↥(rectangularDomain L w) → Fin 2)}
    (hΩ : ‖Ω‖ = 1) (hgap : IsGapped h.hamiltonian E₀ Δ)
    (hspan : groundSpace h.hamiltonian E₀ = Submodule.span ℂ {Ω}) :
    ∃ (D m₁ m₂ : ℕ) (dbm : DeepBM (L * w) m₁ m₂),
      1 ≤ D ∧
      (D : ℝ) ≤ stripBondBound R w L J Δ ∧
      m₁ ≤ 32 * (L * w) * D ^ 2 ∧
      m₂ ≤ (L * w - 1) * Nat.clog 2 D + L * w ∧
      ‖stateVec dbm.eval‖ = 1 ∧
      ‖stateVec dbm.eval - stripSnakeState 2 Ω‖ ≤ 1 / (L : ℝ) ∧
      1 - (1 / (L : ℝ)) ^ 2 ≤ fidelity (fun v => stripSnakeState 2 Ω v) dbm.eval := by
  have hN : 1 ≤ L * w := Nat.mul_le_mul hL hw
  have hΩs : ‖stripSnakeState 2 Ω‖ = 1 := (norm_stripSnakeState Ω).trans hΩ
  obtain ⟨D, mps, hD1, hDle, hnorm, herr, _⟩ :=
    gapped_strip_polynomial_openMPS hL hw one_le_two hJ hΔ h hh hhJ hΩ hgap hspan
  obtain ⟨m₁, m₂, dbm, hm₁, hm₂, heval⟩ := openMPS_to_dbm hN hD1 mps
  have hvec : stateVec dbm.eval = stateVec mps.eval := by
    ext v; exact heval v
  have hnorm' : ‖stateVec dbm.eval‖ = 1 := by rwa [hvec]
  have herr' : ‖stateVec dbm.eval - stripSnakeState 2 Ω‖ ≤ 1 / (L : ℝ) := by rwa [hvec]
  exact ⟨D, m₁, m₂, dbm, hD1, hDle, hm₁, hm₂, hnorm', herr',
    fidelity_ge_one_sub_sq_of_unit_dist_le hΩs hnorm' herr'⟩

/-- **End-to-End Quasi-1D Strip Gapped Ground State $\to$ Parallel Softplus NQS**:
every unique gapped ground state `Ω` on an `L × w` strip (`L, w ≥ 1`) is approximated within
normalized `ℓ²` error `2 / L` (up to global phase, hence fidelity `≥ 1 - (2 / L)²`) by a pure
softplus `Layer (4 * ((L * w) * d)) 2` with explicit depth and neuron counts polynomial in `L`
for every fixed strip width `w`. -/
theorem gapped_strip_polynomial_softplus_nqs_parallel
    {R L w d : ℕ} (hL : 1 ≤ L) (hw : 1 ≤ w) (hd : 1 ≤ d)
    {J Δ : ℝ} (hJ : 0 ≤ J) (hΔ : 0 < Δ)
    (h : PlaneInteraction (rectangularDomain L w) d R)
    (hh : ∀ X, (h.term X).IsHermitian) (hhJ : ∀ X, ‖h.term X‖ ≤ J)
    {E₀ : ℝ} {Ω : EuclideanSpace ℂ (↥(rectangularDomain L w) → Fin d)}
    (hΩ : ‖Ω‖ = 1) (hgap : IsGapped h.hamiltonian E₀ Δ)
    (hspan : groundSpace h.hamiltonian E₀ = Submodule.span ℂ {Ω}) :
    ∃ (D : ℕ) (η : ℝ) (net : Layer (4 * ((L * w) * d)) 2),
      1 ≤ D ∧ 0 < η ∧
      (D : ℝ) ≤ stripBondBound R w L J Δ d ∧
      net.IsSoftplus ∧
      (let K := softplusMPSLogScale (L * w) D d (1 / (L : ℝ))
       (net.depth : ℝ) ≤
         ((9 * (Nat.clog 2 (L * w) + 1) * Nat.clog 2 (4 * max 2 (max d (D + 1))) : ℕ) : ℝ) +
           (10 * K ^ 2 + 6 * K + 5) ∧
       (net.numNeurons : ℝ) ≤
         ((L * w * (116 * d + 620 * (D + 1)) * (D + 1) ^ 2 : ℕ) : ℝ) +
           (360 * K ^ 2 + 84 * K +
             2 * (Real.log (384 * (L : ℝ)) / Real.sqrt (1 / (96 * (L : ℝ)))) + 24) ∧
       (net.numEdges : ℝ) ≤
         ((L * w * (696 * d + 3720 * (D + 1)) * (D + 1) ^ 2 : ℕ) : ℝ) +
           (5400 * K ^ 2 + 2580 * K +
             24 * (Real.log (384 * (L : ℝ)) / Real.sqrt (1 / (96 * (L : ℝ)))) + 732)) ∧
      (let ψ : (Fin (L * w) → Fin d) → ℂ := fun v =>
         let g := net.eval (fun q => Real.log (encodeComplex (mpsOneHot v) q + η))
         Complex.exp ((g 0 : ℂ) + Complex.I * (g 1 : ℂ))
       stateVec ψ ≠ 0 ∧
       (∃ θ : ℝ,
         ‖((‖stateVec ψ‖⁻¹ : ℝ) : ℂ) • stateVec ψ -
             Complex.exp ((θ : ℂ) * Complex.I) • stripSnakeState d Ω‖ ≤ 2 / (L : ℝ)) ∧
       1 - (2 / (L : ℝ)) ^ 2 ≤ fidelity (fun v => stripSnakeState d Ω v) ψ) := by
  have hN : 1 ≤ L * w := Nat.mul_le_mul hL hw
  have hΩs : ‖stripSnakeState d Ω‖ = 1 := (norm_stripSnakeState Ω).trans hΩ
  have hLpos : (0 : ℝ) < (L : ℝ) := by exact_mod_cast (by omega : 0 < L)
  have hδ : (0 : ℝ) < 1 / (L : ℝ) := one_div_pos.mpr hLpos
  have hδ1 : 1 / (L : ℝ) ≤ 1 := by
    rw [div_le_one hLpos]; exact_mod_cast hL
  obtain ⟨D, mps, hD1, hDle, hnorm, herr, _⟩ :=
    gapped_strip_polynomial_openMPS hL hw hd hJ hΔ h hh hhJ hΩ hgap hspan
  obtain ⟨η, net, hη, hsp, hdepth, hneur, hedge, hψ_ne, θ, hcomp⟩ :=
    unitOpenMPS_softplus_nqs_parallel hN hd mps hnorm hδ hδ1
  have h384 : (384 : ℝ) / (1 / (L : ℝ)) = 384 * (L : ℝ) := by field_simp [hLpos.ne']
  have h96 : (1 / (L : ℝ)) / 96 = 1 / (96 * (L : ℝ)) := by field_simp [hLpos.ne']
  rw [h384, h96] at hneur hedge
  have hdist := (normalized_dist_le_add hcomp herr).trans_eq
    (by ring : 1 / (L : ℝ) + 1 / (L : ℝ) = 2 / (L : ℝ))
  exact ⟨D, η, net, hD1, hη, hDle, hsp, ⟨hdepth, hneur, hedge⟩, hψ_ne, ⟨θ, hdist⟩,
    fidelity_ge_one_sub_sq_of_normalized_dist_le hΩs hψ_ne hdist⟩

/-- **End-to-End Quasi-1D Strip Gapped Ground State $\to$ Sequential Softplus NQS**:
analogous explicit-polynomial compilation using the sequential MPS contraction
(`O(L w d (D + 1)²)` body neurons). -/
theorem gapped_strip_polynomial_softplus_nqs_sequential
    {R L w d : ℕ} (hL : 1 ≤ L) (hw : 1 ≤ w) (hd : 1 ≤ d)
    {J Δ : ℝ} (hJ : 0 ≤ J) (hΔ : 0 < Δ)
    (h : PlaneInteraction (rectangularDomain L w) d R)
    (hh : ∀ X, (h.term X).IsHermitian) (hhJ : ∀ X, ‖h.term X‖ ≤ J)
    {E₀ : ℝ} {Ω : EuclideanSpace ℂ (↥(rectangularDomain L w) → Fin d)}
    (hΩ : ‖Ω‖ = 1) (hgap : IsGapped h.hamiltonian E₀ Δ)
    (hspan : groundSpace h.hamiltonian E₀ = Submodule.span ℂ {Ω}) :
    ∃ (D : ℕ) (η : ℝ) (net : Layer (4 * ((L * w) * d)) 2),
      1 ≤ D ∧ 0 < η ∧
      (D : ℝ) ≤ stripBondBound R w L J Δ d ∧
      net.IsSoftplus ∧
      (let K := softplusMPSLogScale (L * w) D d (1 / (L : ℝ))
       (net.depth : ℝ) ≤
         ((9 * (L * w) * Nat.clog 2 (4 * max 2 (max d (D + 1))) : ℕ) : ℝ) +
           (10 * K ^ 2 + 6 * K + 5) ∧
       (net.numNeurons : ℝ) ≤
         ((L * w * (116 * d + 620) * (D + 1) ^ 2 : ℕ) : ℝ) +
           (360 * K ^ 2 + 84 * K +
             2 * (Real.log (384 * (L : ℝ)) / Real.sqrt (1 / (96 * (L : ℝ)))) + 24) ∧
       (net.numEdges : ℝ) ≤
         ((L * w * (696 * d + 3720) * (D + 1) ^ 2 : ℕ) : ℝ) +
           (5400 * K ^ 2 + 2580 * K +
             24 * (Real.log (384 * (L : ℝ)) / Real.sqrt (1 / (96 * (L : ℝ)))) + 732)) ∧
      (let ψ : (Fin (L * w) → Fin d) → ℂ := fun v =>
         let g := net.eval (fun q => Real.log (encodeComplex (mpsOneHot v) q + η))
         Complex.exp ((g 0 : ℂ) + Complex.I * (g 1 : ℂ))
       stateVec ψ ≠ 0 ∧
       (∃ θ : ℝ,
         ‖((‖stateVec ψ‖⁻¹ : ℝ) : ℂ) • stateVec ψ -
             Complex.exp ((θ : ℂ) * Complex.I) • stripSnakeState d Ω‖ ≤ 2 / (L : ℝ)) ∧
       1 - (2 / (L : ℝ)) ^ 2 ≤ fidelity (fun v => stripSnakeState d Ω v) ψ) := by
  have hN : 1 ≤ L * w := Nat.mul_le_mul hL hw
  have hΩs : ‖stripSnakeState d Ω‖ = 1 := (norm_stripSnakeState Ω).trans hΩ
  have hLpos : (0 : ℝ) < (L : ℝ) := by exact_mod_cast (by omega : 0 < L)
  have hδ : (0 : ℝ) < 1 / (L : ℝ) := one_div_pos.mpr hLpos
  have hδ1 : 1 / (L : ℝ) ≤ 1 := by
    rw [div_le_one hLpos]; exact_mod_cast hL
  obtain ⟨D, mps, hD1, hDle, hnorm, herr, _⟩ :=
    gapped_strip_polynomial_openMPS hL hw hd hJ hΔ h hh hhJ hΩ hgap hspan
  obtain ⟨η, net, hη, hsp, hdepth, hneur, hedge, hψ_ne, θ, hcomp⟩ :=
    unitOpenMPS_softplus_nqs_sequential hN hd mps hnorm hδ hδ1
  have h384 : (384 : ℝ) / (1 / (L : ℝ)) = 384 * (L : ℝ) := by field_simp [hLpos.ne']
  have h96 : (1 / (L : ℝ)) / 96 = 1 / (96 * (L : ℝ)) := by field_simp [hLpos.ne']
  rw [h384, h96] at hneur hedge
  have hdist := (normalized_dist_le_add hcomp herr).trans_eq
    (by ring : 1 / (L : ℝ) + 1 / (L : ℝ) = 2 / (L : ℝ))
  exact ⟨D, η, net, hD1, hη, hDle, hsp, ⟨hdepth, hneur, hedge⟩, hψ_ne, ⟨θ, hdist⟩,
    fidelity_ge_one_sub_sq_of_normalized_dist_le hΩs hψ_ne hdist⟩

end NTC
end RigorousNN
