/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
import Mathlib.Analysis.CStarAlgebra.Matrix
import Mathlib.Analysis.Matrix.Spectrum
import Mathlib.Analysis.Normed.Algebra.MatrixExponential
import Mathlib.Analysis.SpecialFunctions.Log.Basic
import RigorousNN.DBM.TensorNetworks

/-!
# Spectral Ground-State Cooling and Gao--Duan Theorem 4

This file formalizes:

1. **Unified spectral ground-state cooling** (`spectral_filter_groundState_bound`),
   specialized to:
   * `imaginaryTime_groundState_approx` — exponential convergence of normalized
     imaginary-time evolution `e^{-τ H} φ / ‖e^{-τ H} φ‖₂` to a unique gapped
     ground state with sharp `ℓ²` distance bound `(‖φ‖₂ / γ) e^{-Δ τ}` and
     infidelity bound `((‖φ‖₂² - γ²) / γ²) e^{-2 Δ τ}`.
   * `powerMethod_groundState_approx` — exponential convergence of the shifted
     contraction `A^K φ` where `A = (1/2) I - (1 / (4 Λ)) H` (`∀ i, |E_i| ≤ Λ`),
     with error `(‖φ‖₂ / γ) e^{-K Δ / (3 Λ)}`.
2. **Pigeonhole basis-state overlap** (`exists_basis_overlap_ge`): every unit
   `n`-qubit state `ψ₀` has overlap `≥ 2^{-n/2}` with some computational basis
   state `|v*⟩`.
3. **Compositional factor-graph combinators** (`FactorGraph`) reducing any
   `K`-th power of a sum of `m` local `k`-qubit operators acting on `|v*⟩` to
   a single call to `factorGraph_to_dbm`.
4. **Gao--Duan Theorem 4** (`gapped_localHamiltonian_groundState_dbm`): the
   unique gapped ground state of any `k`-local Hermitian Hamiltonian
   `H = ∑_{r=1}^m H_r` with spectral gap `Δ > 0` and eigenvalue bound `Λ > 0`
   is approximated within any `ε > 0` in `ℓ²` norm by a normalized two-hidden-layer
   DBM with explicit polynomial neuron counts scaling as
   `O((m Λ / Δ) (n + log(1/ε)) 4^k)` hidden and
   `O((m Λ / Δ) (n + log(1/ε)) k)` deep units.
-/

open scoped BigOperators Matrix Matrix.Norms.L2Operator

namespace RigorousNN
namespace DBM

open RigorousNN.RBM

/-! ### Part 1: Spectral Ground-State Cooling -/

/-- A matrix exponential acts on an eigenvector by multiplying by `exp c`. -/
lemma exp_mulVec_of_mulVec_eq_smul {ι : Type*} [Fintype ι] [DecidableEq ι]
    (X : Matrix ι ι ℂ) {w : ι → ℂ} {c : ℂ} (h : X *ᵥ w = c • w) :
    NormedSpace.exp X *ᵥ w = Complex.exp c • w := by
  have hpow : ∀ k : ℕ, (X ^ k) *ᵥ w = c ^ k • w := by
    intro k
    induction k with
    | zero => simp
    | succ k ih =>
      rw [pow_succ, ← Matrix.mulVec_mulVec, h, Matrix.mulVec_smul, ih, smul_smul, pow_succ,
        mul_comm]
  let Lin : Matrix ι ι ℂ →ₗ[ℂ] (ι → ℂ) :=
    { toFun := fun M => M *ᵥ w
      map_add' := fun M N => Matrix.add_mulVec M N w
      map_smul' := fun s M => Matrix.smul_mulVec s M w }
  let L : Matrix ι ι ℂ →L[ℂ] (ι → ℂ) := LinearMap.toContinuousLinearMap Lin
  have hL : ∀ M : Matrix ι ι ℂ, L M = M *ᵥ w := fun _ => rfl
  rw [NormedSpace.exp_eq_tsum ℂ, ← hL, L.map_tsum (NormedSpace.expSeries_summable' X)]
  simp_rw [map_smul, hL, hpow, smul_smul]
  rw [Complex.exp_eq_exp_ℂ, NormedSpace.exp_eq_tsum ℂ]
  simpa only [smul_eq_mul] using
    ((NormedSpace.expSeries_summable' (𝕂 := ℂ) c).tsum_smul_const w)

/-- A matrix power acts on an eigenvector by multiplying by `c ^ K`. -/
lemma pow_mulVec_of_mulVec_eq_smul {ι : Type*} [Fintype ι] [DecidableEq ι]
    (X : Matrix ι ι ℂ) {w : ι → ℂ} {c : ℂ} (h : X *ᵥ w = c • w) :
    ∀ K : ℕ, (X ^ K) *ᵥ w = c ^ K • w
  | 0 => by simp
  | K + 1 => by
    rw [pow_succ, ← Matrix.mulVec_mulVec, h, Matrix.mulVec_smul,
      pow_mulVec_of_mulVec_eq_smul X h K, smul_smul, pow_succ, mul_comm]

/-- Helper algebraic inequality: for `a > 0` and `b ≥ 0`, normalizing `(a, b)`
onto the unit circle gives Euclidean distance to `(1, 0)` bounded by `b / a`. -/
private lemma normalized_tail_sq_le {a bsq : ℝ} (ha : 0 < a) (hb : 0 ≤ bsq) :
    (a / Real.sqrt (a ^ 2 + bsq) - 1) ^ 2 + bsq / (a ^ 2 + bsq) ≤ bsq / a ^ 2 := by
  set r : ℝ := Real.sqrt (a ^ 2 + bsq)
  have hsum_pos : 0 < a ^ 2 + bsq := by positivity
  have hr_pos : 0 < r := Real.sqrt_pos.mpr hsum_pos
  have hr_sq : r ^ 2 = a ^ 2 + bsq := Real.sq_sqrt (le_of_lt hsum_pos)
  have ha_le_r : a ≤ r := by
    rw [← Real.sqrt_sq (le_of_lt ha)]
    exact Real.sqrt_le_sqrt (by linarith)
  have hlhs : (a / r - 1) ^ 2 + bsq / (a ^ 2 + bsq) = 2 * bsq / (r * (r + a)) := by
    have hr_ne : r ≠ 0 := ne_of_gt hr_pos
    have hra_ne : r + a ≠ 0 := by linarith
    have hsum_ne : a ^ 2 + bsq ≠ 0 := ne_of_gt hsum_pos
    have hdiff : r ^ 2 - a ^ 2 = bsq := by linarith
    have hbsq_eq : bsq = r ^ 2 - a ^ 2 := by linarith [hr_sq]
    field_simp [hr_ne, hra_ne, hsum_ne]
    rw [hbsq_eq]
    ring
  rw [hlhs]
  have hden : 2 * a ^ 2 ≤ r * (r + a) := by nlinarith
  have hden_pos : 0 < r * (r + a) := by positivity
  rw [div_le_div_iff₀ hden_pos (by positivity)]
  nlinarith

/-- Unified spectral ground-state cooling bound: applying any real spectral
filter `w : ι → ℝ` whose ground weight `w i₀ > 0` dominates every excited
weight by `|w i| ≤ ρ * w i₀` (`ρ ≥ 0`) suppresses the excited component by a
factor `ρ`, giving both a sharp infidelity bound and a constant-1 `ℓ²` distance
bound. -/
theorem spectral_filter_groundState_bound {ι : Type*} [Fintype ι]
    (b : OrthonormalBasis ι ℂ (EuclideanSpace ℂ ι)) (w : ι → ℝ) (i₀ : ι)
    {ρ : ℝ} (hρ : 0 ≤ ρ) (hw₀ : 0 < w i₀)
    (hdom : ∀ i : ι, i ≠ i₀ → |w i| ≤ ρ * w i₀)
    (φ : EuclideanSpace ℂ ι) (hγ : 0 < ‖inner ℂ (b i₀) φ‖) :
    let ψ : EuclideanSpace ℂ ι := ∑ i : ι, ((w i : ℂ) * inner ℂ (b i) φ) • b i
    let γ : ℝ := ‖inner ℂ (b i₀) φ‖
    let phase : ℂ := inner ℂ (b i₀) φ / (γ : ℂ)
    let ψHat : EuclideanSpace ℂ ι := ((‖ψ‖⁻¹ : ℝ) : ℂ) • ψ
    w i₀ * γ ≤ ‖ψ‖ ∧
    1 - ‖inner ℂ (b i₀) ψHat‖ ^ 2 ≤ ρ ^ 2 * (‖φ‖ ^ 2 - γ ^ 2) / γ ^ 2 ∧
    ‖ψHat - phase • b i₀‖ ≤ ρ * (‖φ‖ / γ) := by
  classical
  intro ψ γ phase ψHat
  have hcoord : ∀ i : ι, inner ℂ (b i) ψ = (w i : ℂ) * inner ℂ (b i) φ := by
    intro i
    simp only [ψ, inner_sum, inner_smul_right, orthonormal_iff_ite.mp b.orthonormal]
    rw [Finset.sum_eq_single i]
    · simp
    · intro j _ hji; simp [Ne.symm hji]
    · intro h; exact absurd (Finset.mem_univ i) h
  have hnorm_sq_ψ : ‖ψ‖ ^ 2 = ∑ i : ι, (w i) ^ 2 * ‖inner ℂ (b i) φ‖ ^ 2 := by
    rw [← b.sum_sq_norm_inner_right ψ]
    refine Finset.sum_congr rfl fun i _ => ?_
    rw [hcoord i, norm_mul, Complex.norm_real, Real.norm_eq_abs, mul_pow, sq_abs]
  have hnorm_sq_φ : ‖φ‖ ^ 2 = ∑ i : ι, ‖inner ℂ (b i) φ‖ ^ 2 :=
    (b.sum_sq_norm_inner_right φ).symm
  set a : ℝ := w i₀ * γ
  set bsq : ℝ := ∑ i ∈ Finset.univ.erase i₀, (w i) ^ 2 * ‖inner ℂ (b i) φ‖ ^ 2
  have ha_pos : 0 < a := mul_pos hw₀ hγ
  have hbsq_nonneg : 0 ≤ bsq := Finset.sum_nonneg fun _ _ => by positivity
  have hsplit_ψ : ‖ψ‖ ^ 2 = a ^ 2 + bsq := by
    rw [hnorm_sq_ψ, ← Finset.add_sum_erase _ _ (Finset.mem_univ i₀)]
    dsimp [a, bsq, γ]; ring
  have hsplit_φ : ‖φ‖ ^ 2 - γ ^ 2 = ∑ i ∈ Finset.univ.erase i₀, ‖inner ℂ (b i) φ‖ ^ 2 := by
    rw [hnorm_sq_φ, ← Finset.add_sum_erase _ _ (Finset.mem_univ i₀)]
    dsimp [γ]; ring
  have htail_le : bsq ≤ (ρ * w i₀) ^ 2 * (‖φ‖ ^ 2 - γ ^ 2) := by
    rw [hsplit_φ, Finset.mul_sum]
    refine Finset.sum_le_sum fun i hi => ?_
    have hne : i ≠ i₀ := (Finset.mem_erase.mp hi).1
    have hw_sq : (w i) ^ 2 ≤ (ρ * w i₀) ^ 2 := by
      have h1 : |w i| ≤ ρ * w i₀ := hdom i hne
      have h2 : |w i| ^ 2 ≤ (ρ * w i₀) ^ 2 :=
        sq_le_sq' (by linarith [abs_nonneg (w i)]) h1
      rwa [sq_abs] at h2
    exact mul_le_mul_of_nonneg_right hw_sq (sq_nonneg _)
  have hnorm_ge : a ≤ ‖ψ‖ := by
    have hsq : a ^ 2 ≤ ‖ψ‖ ^ 2 := by linarith
    have h1 := Real.sqrt_le_sqrt hsq
    rwa [Real.sqrt_sq (le_of_lt ha_pos), Real.sqrt_sq (norm_nonneg ψ)] at h1
  have hψ_pos : 0 < ‖ψ‖ := lt_of_lt_of_le ha_pos hnorm_ge
  have hnorm_ψ_eq : ‖ψ‖ = Real.sqrt (a ^ 2 + bsq) := by
    rw [← hsplit_ψ, Real.sqrt_sq (norm_nonneg ψ)]
  have hinfid : 1 - ‖inner ℂ (b i₀) ψHat‖ ^ 2 ≤ ρ ^ 2 * (‖φ‖ ^ 2 - γ ^ 2) / γ ^ 2 := by
    have hinner₀ : ‖inner ℂ (b i₀) ψHat‖ = a / ‖ψ‖ := by
      simp only [ψHat, inner_smul_right, hcoord i₀, norm_mul, Complex.norm_real,
        Real.norm_eq_abs, abs_inv, abs_of_pos hψ_pos, abs_of_pos hw₀]
      dsimp [a, γ]; ring
    rw [hinner₀, div_pow]
    have h1 : 1 - a ^ 2 / ‖ψ‖ ^ 2 = bsq / ‖ψ‖ ^ 2 := by
      have hne : ‖ψ‖ ^ 2 ≠ 0 := ne_of_gt (sq_pos_of_pos hψ_pos)
      field_simp [hne]
      linarith [hsplit_ψ]
    rw [h1]
    have h2 : bsq / ‖ψ‖ ^ 2 ≤ bsq / a ^ 2 :=
      div_le_div_of_nonneg_left hbsq_nonneg (sq_pos_of_pos ha_pos) (by linarith [hsplit_ψ])
    have h3 : bsq / a ^ 2 ≤ ρ ^ 2 * (‖φ‖ ^ 2 - γ ^ 2) / γ ^ 2 := by
      rw [div_le_div_iff₀ (sq_pos_of_pos ha_pos) (sq_pos_of_pos hγ)]
      have ha2 : a ^ 2 = (w i₀) ^ 2 * γ ^ 2 := by dsimp [a]; ring
      rw [ha2]
      have : (ρ * w i₀) ^ 2 * (‖φ‖ ^ 2 - γ ^ 2) * γ ^ 2 =
          ρ ^ 2 * (‖φ‖ ^ 2 - γ ^ 2) * (w i₀ ^ 2 * γ ^ 2) := by ring
      nlinarith [htail_le, sq_nonneg γ]
    exact h2.trans h3
  have hdist : ‖ψHat - phase • b i₀‖ ≤ ρ * (‖φ‖ / γ) := by
    have hsq_dist : ‖ψHat - phase • b i₀‖ ^ 2 =
        (a / Real.sqrt (a ^ 2 + bsq) - 1) ^ 2 + bsq / (a ^ 2 + bsq) := by
      rw [← b.sum_sq_norm_inner_right (ψHat - phase • b i₀),
        ← Finset.add_sum_erase _ _ (Finset.mem_univ i₀)]
      congr 1
      · have hphase_norm : ‖phase‖ = 1 := by
          dsimp [phase]
          rw [norm_div, Complex.norm_real, Real.norm_of_nonneg (le_of_lt hγ)]
          exact div_self (ne_of_gt hγ)
        have hinner_sub : inner ℂ (b i₀) (ψHat - phase • b i₀) =
            ((a / Real.sqrt (a ^ 2 + bsq) - 1 : ℝ) : ℂ) * phase := by
          rw [inner_sub_right, inner_smul_right, inner_smul_right, hcoord i₀,
            orthonormal_iff_ite.mp b.orthonormal, ite_eq_left rfl, mul_one]
          rw [hnorm_ψ_eq]
          have hγc : (γ : ℂ) ≠ 0 := Complex.ofReal_ne_zero.mpr (ne_of_gt hγ)
          have hr_ne : (Real.sqrt (a ^ 2 + bsq) : ℂ) ≠ 0 :=
            Complex.ofReal_ne_zero.mpr (ne_of_gt (by rwa [← hnorm_ψ_eq]))
          dsimp [a, phase]
          push_cast
          field_simp [hγc, hr_ne]
        rw [hinner_sub, norm_mul, hphase_norm, mul_one, Complex.norm_real,
          Real.norm_eq_abs, sq_abs]
      · rw [← hsplit_ψ, Finset.sum_div]
        refine Finset.sum_congr rfl fun i hi => ?_
        have hne : i ≠ i₀ := (Finset.mem_erase.mp hi).1
        rw [inner_sub_right, inner_smul_right, inner_smul_right, hcoord i,
          orthonormal_iff_ite.mp b.orthonormal, ite_eq_right hne, mul_zero, sub_zero,
          norm_mul, norm_mul, Complex.norm_real, Complex.norm_real,
          Real.norm_eq_abs, Real.norm_eq_abs, abs_inv, abs_of_pos hψ_pos]
        rw [mul_pow, mul_pow, inv_pow, sq_abs, div_eq_inv_mul]
    have hle1 : ‖ψHat - phase • b i₀‖ ^ 2 ≤ bsq / a ^ 2 := by
      rw [hsq_dist]
      exact normalized_tail_sq_le ha_pos hbsq_nonneg
    have hle2 : bsq / a ^ 2 ≤ (ρ * (‖φ‖ / γ)) ^ 2 := by
      have ha2 : a ^ 2 = (w i₀) ^ 2 * γ ^ 2 := by dsimp [a]; ring
      have hφ_ge : ‖φ‖ ^ 2 - γ ^ 2 ≤ ‖φ‖ ^ 2 := by linarith [sq_nonneg γ]
      have hsub : bsq ≤ (ρ * w i₀) ^ 2 * ‖φ‖ ^ 2 :=
        htail_le.trans (mul_le_mul_of_nonneg_left hφ_ge (sq_nonneg _))
      have hrhs : (ρ * (‖φ‖ / γ)) ^ 2 = (ρ ^ 2 * ‖φ‖ ^ 2) / γ ^ 2 := by ring
      rw [ha2, hrhs, div_le_div_iff₀ (by positivity) (sq_pos_of_pos hγ)]
      nlinarith [hsub, sq_nonneg γ]
    have hsq_le : ‖ψHat - phase • b i₀‖ ^ 2 ≤ (ρ * (‖φ‖ / γ)) ^ 2 := hle1.trans hle2
    have hsr := Real.sqrt_le_sqrt hsq_le
    rwa [Real.sqrt_sq (norm_nonneg _), Real.sqrt_sq (by positivity)] at hsr
  exact ⟨hnorm_ge, hinfid, hdist⟩

/-- **Imaginary-time ground-state convergence**: for any Hermitian matrix `H`
with unique ground state `i₀` and spectral gap `Δ > 0`, normalized imaginary-time
evolution `e^{-τ H} φ / ‖e^{-τ H} φ‖₂` converges exponentially to the ground
state `b i₀` at rate `e^{-Δ τ}`. -/
theorem imaginaryTime_groundState_approx {ι : Type*} [Fintype ι] [DecidableEq ι]
    {H : Matrix ι ι ℂ} (hH : H.IsHermitian) (i₀ : ι) {Δ : ℝ}
    (hgap : ∀ i : ι, i ≠ i₀ → hH.eigenvalues i₀ + Δ ≤ hH.eigenvalues i)
    (φ : EuclideanSpace ℂ ι) (hγ : 0 < ‖inner ℂ (hH.eigenvectorBasis i₀) φ‖)
    {τ : ℝ} (hτ : 0 ≤ τ) :
    let b := hH.eigenvectorBasis
    let ψ : EuclideanSpace ℂ ι :=
      (EuclideanSpace.equiv ι ℂ).symm (NormedSpace.exp ((-τ : ℂ) • H) *ᵥ φ.ofLp)
    let γ : ℝ := ‖inner ℂ (b i₀) φ‖
    let phase : ℂ := inner ℂ (b i₀) φ / (γ : ℂ)
    let ψHat : EuclideanSpace ℂ ι := ((‖ψ‖⁻¹ : ℝ) : ℂ) • ψ
    Real.exp (-τ * hH.eigenvalues i₀) * γ ≤ ‖ψ‖ ∧
    1 - ‖inner ℂ (b i₀) ψHat‖ ^ 2 ≤
      Real.exp (-2 * τ * Δ) * (‖φ‖ ^ 2 - γ ^ 2) / γ ^ 2 ∧
    ‖ψHat - phase • b i₀‖ ≤ Real.exp (-τ * Δ) * (‖φ‖ / γ) := by
  let b := hH.eigenvectorBasis
  have hψ_eq :
      (EuclideanSpace.equiv ι ℂ).symm (NormedSpace.exp ((-τ : ℂ) • H) *ᵥ φ.ofLp) =
      ∑ i : ι, ((Real.exp (-τ * hH.eigenvalues i) : ℂ) * inner ℂ (b i) φ) • b i := by
    have hφ_exp : φ = ∑ i : ι, inner ℂ (b i) φ • b i := (b.sum_repr' φ).symm
    have hφ_ofLp : φ.ofLp = ∑ i : ι, inner ℂ (b i) φ • (b i).ofLp := by
      conv_lhs => rw [hφ_exp]
      simp [WithLp.ofLp_sum, WithLp.ofLp_smul]
    ext v
    change (NormedSpace.exp ((-τ : ℂ) • H) *ᵥ φ.ofLp) v = _
    rw [hφ_ofLp, Matrix.mulVec_sum]
    simp only [WithLp.ofLp_sum, WithLp.ofLp_smul, Finset.sum_apply, Pi.smul_apply, smul_eq_mul]
    refine Finset.sum_congr rfl fun i _ => ?_
    rw [Matrix.mulVec_smul]
    have heig : ((-τ : ℂ) • H) *ᵥ (b i).ofLp =
        ((-τ * hH.eigenvalues i : ℝ) : ℂ) • (b i).ofLp := by
      rw [Matrix.smul_mulVec, hH.mulVec_eigenvectorBasis i]
      ext u
      simp only [Pi.smul_apply, Complex.real_smul, smul_eq_mul]
      push_cast; ring
    rw [exp_mulVec_of_mulVec_eq_smul _ heig, smul_smul, Complex.ofReal_exp]
    simp only [Pi.smul_apply, smul_eq_mul]
    ring
  have hbound := spectral_filter_groundState_bound b
    (fun i => Real.exp (-τ * hH.eigenvalues i)) i₀
    (le_of_lt (Real.exp_pos (-τ * Δ)))
    (Real.exp_pos _)
    (fun i hne => by
      rw [abs_of_pos (Real.exp_pos _), ← Real.exp_add]
      refine Real.exp_le_exp.mpr ?_
      have h := hgap i hne
      nlinarith)
    φ hγ
  dsimp only at hbound ⊢
  rw [hψ_eq]
  refine ⟨hbound.1, ?_, hbound.2.2⟩
  have hexp2 : Real.exp (-τ * Δ) ^ 2 = Real.exp (-2 * τ * Δ) := by
    rw [← Real.exp_nat_mul]; congr 1; ring
  simpa only [hexp2] using hbound.2.1

/-- **Shifted power-method ground-state cooling**: for any Hermitian matrix `H`
whose eigenvalues satisfy `|E_i| ≤ Λ` (`Λ > 0`), unique ground state `i₀`, and
spectral gap `Δ > 0`, the shifted positive contraction
`A = (1/2) I - (1 / (4 Λ)) H` satisfies `‖A^K φ / ‖A^K φ‖₂ - phase · ψ₀‖₂ ≤
(‖φ‖₂ / γ) exp(-K Δ / (3 Λ))`. -/
theorem powerMethod_groundState_approx {ι : Type*} [Fintype ι] [DecidableEq ι]
    {H : Matrix ι ι ℂ} (hH : H.IsHermitian) (i₀ : ι) {Δ Λ : ℝ}
    (hΔ : 0 ≤ Δ) (hΛ : 0 < Λ)
    (heig_bd : ∀ i : ι, |hH.eigenvalues i| ≤ Λ)
    (hgap : ∀ i : ι, i ≠ i₀ → hH.eigenvalues i₀ + Δ ≤ hH.eigenvalues i)
    (φ : EuclideanSpace ℂ ι) (hγ : 0 < ‖inner ℂ (hH.eigenvectorBasis i₀) φ‖)
    (K : ℕ) :
    let b := hH.eigenvectorBasis
    let A : Matrix ι ι ℂ := ((1 / 2 : ℝ) : ℂ) • (1 : Matrix ι ι ℂ) -
      ((1 / (4 * Λ) : ℝ) : ℂ) • H
    let ψ : EuclideanSpace ℂ ι := (EuclideanSpace.equiv ι ℂ).symm ((A ^ K) *ᵥ φ.ofLp)
    let γ : ℝ := ‖inner ℂ (b i₀) φ‖
    let phase : ℂ := inner ℂ (b i₀) φ / (γ : ℂ)
    let ψHat : EuclideanSpace ℂ ι := ((‖ψ‖⁻¹ : ℝ) : ℂ) • ψ
    (1 / 4 : ℝ) ^ K * γ ≤ ‖ψ‖ ∧
    ‖ψHat - phase • b i₀‖ ≤ Real.exp (-(K : ℝ) * Δ / (3 * Λ)) * (‖φ‖ / γ) := by
  let b := hH.eigenvectorBasis
  let A : Matrix ι ι ℂ := ((1 / 2 : ℝ) : ℂ) • (1 : Matrix ι ι ℂ) -
    ((1 / (4 * Λ) : ℝ) : ℂ) • H
  let μ : ι → ℝ := fun i => 1 / 2 - hH.eigenvalues i / (4 * Λ)
  have hμ_bounds : ∀ i : ι, 1 / 4 ≤ μ i ∧ μ i ≤ 3 / 4 := by
    intro i
    have hbd := abs_le.mp (heig_bd i)
    have h4Λ : 0 < 4 * Λ := by positivity
    constructor
    · dsimp [μ]
      have : hH.eigenvalues i / (4 * Λ) ≤ 1 / 4 := by
        rw [div_le_div_iff₀ h4Λ (by norm_num : (0 : ℝ) < 4)]; linarith
      linarith
    · dsimp [μ]
      have : (-1 : ℝ) / 4 ≤ hH.eigenvalues i / (4 * Λ) := by
        rw [div_le_div_iff₀ (by norm_num : (0 : ℝ) < 4) h4Λ]; linarith
      linarith
  have hμ_pos : ∀ i : ι, 0 < μ i := fun i => by linarith [(hμ_bounds i).1]
  have hψ_eq :
      (EuclideanSpace.equiv ι ℂ).symm ((A ^ K) *ᵥ φ.ofLp) =
      ∑ i : ι, (((μ i ^ K : ℝ) : ℂ) * inner ℂ (b i) φ) • b i := by
    have hφ_exp : φ = ∑ i : ι, inner ℂ (b i) φ • b i := (b.sum_repr' φ).symm
    have hφ_ofLp : φ.ofLp = ∑ i : ι, inner ℂ (b i) φ • (b i).ofLp := by
      conv_lhs => rw [hφ_exp]
      simp [WithLp.ofLp_sum, WithLp.ofLp_smul]
    ext v
    change ((A ^ K) *ᵥ φ.ofLp) v = _
    rw [hφ_ofLp, Matrix.mulVec_sum]
    simp only [WithLp.ofLp_sum, WithLp.ofLp_smul, Finset.sum_apply, Pi.smul_apply, smul_eq_mul]
    refine Finset.sum_congr rfl fun i _ => ?_
    rw [Matrix.mulVec_smul]
    have heigA : A *ᵥ (b i).ofLp = ((μ i : ℝ) : ℂ) • (b i).ofLp := by
      dsimp [A, μ]
      rw [Matrix.sub_mulVec, Matrix.smul_mulVec, Matrix.one_mulVec, Matrix.smul_mulVec,
        hH.mulVec_eigenvectorBasis i]
      ext u
      simp only [Pi.sub_apply, Pi.smul_apply, Complex.real_smul]
      push_cast; ring
    rw [pow_mulVec_of_mulVec_eq_smul A heigA K, smul_smul, Complex.ofReal_pow]
    simp only [Pi.smul_apply, smul_eq_mul]
    ring
  have hdom : ∀ i : ι, i ≠ i₀ →
      |μ i ^ K| ≤ Real.exp (-(K : ℝ) * Δ / (3 * Λ)) * μ i₀ ^ K := by
    intro i hne
    rw [abs_of_pos (pow_pos (hμ_pos i) K)]
    have hstep : μ i ≤ Real.exp (-Δ / (3 * Λ)) * μ i₀ := by
      have hdiff : Δ / (4 * Λ) ≤ μ i₀ - μ i := by
        have hg := hgap i hne
        have h4Λ : 0 < 4 * Λ := by positivity
        have heq : μ i₀ - μ i = (hH.eigenvalues i - hH.eigenvalues i₀) / (4 * Λ) := by
          dsimp [μ]; ring
        rw [heq, div_le_div_iff_of_pos_right h4Λ]
        linarith
      have hratio : μ i / μ i₀ ≤ 1 - Δ / (3 * Λ) := by
        have hμ₀_pos := hμ_pos i₀
        have hμ₀_le := (hμ_bounds i₀).2
        rw [div_le_iff₀ hμ₀_pos]
        have h1 : Δ / (3 * Λ) * μ i₀ ≤ Δ / (4 * Λ) := by
          have h34 : μ i₀ / (3 * Λ) ≤ 1 / (4 * Λ) := by
            rw [div_le_div_iff₀ (by positivity) (by positivity)]
            nlinarith
          have : Δ / (3 * Λ) * μ i₀ = Δ * (μ i₀ / (3 * Λ)) := by ring
          rw [this]
          calc
            Δ * (μ i₀ / (3 * Λ)) ≤ Δ * (1 / (4 * Λ)) := mul_le_mul_of_nonneg_left h34 hΔ
            _ = Δ / (4 * Λ) := by ring
        have h2 : (1 - Δ / (3 * Λ)) * μ i₀ = μ i₀ - Δ / (3 * Λ) * μ i₀ := by ring
        linarith
      have hexp : 1 - Δ / (3 * Λ) ≤ Real.exp (-Δ / (3 * Λ)) := by
        have h1 := Real.add_one_le_exp (-Δ / (3 * Λ))
        have h2 : -Δ / (3 * Λ) = -(Δ / (3 * Λ)) := neg_div _ _
        linarith
      have hcomb := hratio.trans hexp
      rwa [div_le_iff₀ (hμ_pos i₀)] at hcomb
    have hpow := pow_le_pow_left₀ (le_of_lt (hμ_pos i)) hstep K
    rw [mul_pow, ← Real.exp_nat_mul] at hpow
    have harg : (K : ℝ) * (-Δ / (3 * Λ)) = -(K : ℝ) * Δ / (3 * Λ) := by ring
    rwa [harg] at hpow
  have hbound := spectral_filter_groundState_bound b (fun i => μ i ^ K) i₀
    (le_of_lt (Real.exp_pos _)) (pow_pos (hμ_pos i₀) K) hdom φ hγ
  dsimp only [A] at hbound ⊢
  rw [hψ_eq]
  refine ⟨?_, hbound.2.2⟩
  have hpow4 : (1 / 4 : ℝ) ^ K ≤ μ i₀ ^ K :=
    pow_le_pow_left₀ (by norm_num) (hμ_bounds i₀).1 K
  exact (mul_le_mul_of_nonneg_right hpow4 (le_of_lt hγ)).trans hbound.1

/-- **Pigeonhole computational-basis overlap**: every unit `n`-qubit state `ψ₀`
has overlap at least `2^{-n/2}` with some computational basis vector `|v*⟩`. -/
theorem exists_basis_overlap_ge {n : ℕ} (ψ₀ : EuclideanSpace ℂ (Fin n → Fin 2))
    (hunit : ‖ψ₀‖ = 1) :
    ∃ vStar : Fin n → Fin 2,
      1 / Real.sqrt ((2 : ℝ) ^ n) ≤ ‖ψ₀.ofLp vStar‖ := by
  have hsum : ∑ v : Fin n → Fin 2, ‖ψ₀.ofLp v‖ ^ 2 = 1 := by
    have h1 := EuclideanSpace.norm_eq ψ₀
    rw [hunit] at h1
    have hsq := congrArg (fun x => x ^ 2) h1
    dsimp only at hsq
    rw [one_pow, Real.sq_sqrt (Finset.sum_nonneg fun _ _ => sq_nonneg _)] at hsq
    exact hsq.symm
  by_contra h
  push Not at h
  have hlt : ∑ v : Fin n → Fin 2, ‖ψ₀.ofLp v‖ ^ 2 <
      ∑ _v : Fin n → Fin 2, (1 / ((2 : ℝ) ^ n)) := by
    refine Finset.sum_lt_sum_of_nonempty Finset.univ_nonempty fun v _ => ?_
    have hv := h v
    have hsq : ‖ψ₀.ofLp v‖ ^ 2 < (1 / Real.sqrt ((2 : ℝ) ^ n)) ^ 2 :=
      sq_lt_sq' (by linarith [norm_nonneg (ψ₀.ofLp v)]) hv
    rwa [div_pow, one_pow, Real.sq_sqrt (by positivity)] at hsq
  have hcard : (∑ _v : Fin n → Fin 2, (1 / ((2 : ℝ) ^ n))) = 1 := by
    simp only [Finset.sum_const, Finset.card_univ, Fintype.card_pi, Fintype.card_fin,
      Finset.prod_const, nsmul_eq_mul]
    have hpos : ((2 : ℝ) ^ n) ≠ 0 := by positivity
    push_cast
    exact mul_one_div_cancel hpos
  linarith

/-! ### Part 2: `k`-Local Hamiltonians and Compositional Factor-Graph Combinators -/

/-- A `k`-local operator acting on an injective tuple of `arity` qubits inside
`Fin n`. -/
structure LocalTerm (n : ℕ) where
  arity : ℕ
  sites : Fin arity → Fin n
  hsites : Function.Injective sites
  mat : Matrix (Fin arity → Fin 2) (Fin arity → Fin 2) ℂ

/-- Embedding of a `LocalTerm n` into the full `2^n × 2^n` Hilbert-space
matrix: acts as `term.mat` on `term.sites` and as the identity on all other
qubits. -/
def LocalTerm.embed {n : ℕ} (term : LocalTerm n) :
    Matrix (Fin n → Fin 2) (Fin n → Fin 2) ℂ :=
  fun v u =>
    if ∀ i : Fin n, i ∉ Set.range term.sites → v i = u i then
      term.mat (fun p => v (term.sites p)) (fun p => u (term.sites p))
    else 0

/-- Replace the coordinates of `v` at `term.sites p` by `y p`, leaving all
other coordinates unchanged. -/
noncomputable def LocalTerm.updateSites {n : ℕ} (term : LocalTerm n)
    (v : Fin n → Fin 2) (y : Fin term.arity → Fin 2) : Fin n → Fin 2 := by
  classical
  exact fun i => if h : ∃ p, term.sites p = i then y h.choose else v i

lemma LocalTerm.updateSites_site {n : ℕ} (term : LocalTerm n)
    (v : Fin n → Fin 2) (y : Fin term.arity → Fin 2) (p : Fin term.arity) :
    term.updateSites v y (term.sites p) = y p := by
  classical
  unfold LocalTerm.updateSites
  have hex : ∃ q, term.sites q = term.sites p := ⟨p, rfl⟩
  simp only [dite_eq_left hex]
  exact congrArg y (term.hsites hex.choose_spec)

lemma LocalTerm.updateSites_other {n : ℕ} (term : LocalTerm n)
    (v : Fin n → Fin 2) (y : Fin term.arity → Fin 2) {i : Fin n}
    (hi : i ∉ Set.range term.sites) :
    term.updateSites v y i = v i := by
  classical
  unfold LocalTerm.updateSites
  have hnot : ¬ ∃ p, term.sites p = i := fun ⟨p, hp⟩ => hi ⟨p, hp⟩
  simp [hnot]

/-- Action of `term.embed` on any wavefunction `ψ` equals summing `term.mat`
over the `2 ^ term.arity` local input configurations `y`. -/
lemma LocalTerm.embed_mulVec {n : ℕ} (term : LocalTerm n)
    (ψ : (Fin n → Fin 2) → ℂ) (v : Fin n → Fin 2) :
    (term.embed *ᵥ ψ) v =
      ∑ y : Fin term.arity → Fin 2,
        term.mat (fun p => v (term.sites p)) y * ψ (term.updateSites v y) := by
  classical
  unfold Matrix.mulVec dotProduct LocalTerm.embed
  let S : Finset (Fin n → Fin 2) := Finset.univ.filter fun u =>
    ∀ i : Fin n, i ∉ Set.range term.sites → v i = u i
  have hsum_filter :
      (∑ u : Fin n → Fin 2,
        (if ∀ i, i ∉ Set.range term.sites → v i = u i then
          term.mat (fun p => v (term.sites p)) (fun p => u (term.sites p)) else 0) * ψ u) =
      ∑ u ∈ S, term.mat (fun p => v (term.sites p)) (fun p => u (term.sites p)) * ψ u := by
    rw [Finset.sum_filter]
    refine Finset.sum_congr rfl fun u _ => ?_
    split_ifs <;> simp
  rw [hsum_filter]
  refine Finset.sum_bij (fun u _ => fun p => u (term.sites p)) ?_ ?_ ?_ ?_
  · intro _ _; exact Finset.mem_univ _
  · intro u₁ hu₁ u₂ hu₂ heq
    have h1 := (Finset.mem_filter.mp hu₁).2
    have h2 := (Finset.mem_filter.mp hu₂).2
    funext i
    by_cases hi : i ∈ Set.range term.sites
    · rcases hi with ⟨p, rfl⟩
      exact congrFun heq p
    · rw [← h1 i hi, ← h2 i hi]
  · intro y _
    refine ⟨term.updateSites v y, ?_, funext fun p => term.updateSites_site v y p⟩
    refine Finset.mem_filter.mpr ⟨Finset.mem_univ _, fun i hi => ?_⟩
    exact (term.updateSites_other v y hi).symm
  · intro u hu
    have hu_out := (Finset.mem_filter.mp hu).2
    have hupd : term.updateSites v (fun p => u (term.sites p)) = u := by
      funext i
      by_cases hi : i ∈ Set.range term.sites
      · rcases hi with ⟨p, rfl⟩
        exact term.updateSites_site v (fun p => u (term.sites p)) p
      · rw [term.updateSites_other v _ hi, hu_out i hi]
    rw [hupd]

/-- Controlled version of a `LocalTerm`: acts as `term.mat` when control bit
`b = 1` and as the identity matrix when `b = 0`. -/
def LocalTerm.ctrlMat {n : ℕ} (term : LocalTerm n) (b : Fin 2) :
    Matrix (Fin term.arity → Fin 2) (Fin term.arity → Fin 2) ℂ :=
  if b = 1 then term.mat else 1

lemma LocalTerm.ctrlEmbed_mulVec {n : ℕ} (term : LocalTerm n) (b : Fin 2)
    (ψ : (Fin n → Fin 2) → ℂ) (v : Fin n → Fin 2) :
    (∑ y : Fin term.arity → Fin 2,
        term.ctrlMat b (fun p => v (term.sites p)) y * ψ (term.updateSites v y)) =
      ((if b = 1 then term.embed else (1 : Matrix _ _ ℂ)) *ᵥ ψ) v := by
  by_cases hb : b = 1
  · subst hb
    simp only [LocalTerm.ctrlMat, ↓reduceIte]
    exact (term.embed_mulVec ψ v).symm
  · simp only [LocalTerm.ctrlMat, hb, ↓reduceIte, Matrix.one_mulVec]
    rw [Finset.sum_eq_single (fun p => v (term.sites p))]
    · simp only [Matrix.one_apply_eq, one_mul]
      have hupd : term.updateSites v (fun p => v (term.sites p)) = v := by
        funext i
        by_cases hi : i ∈ Set.range term.sites
        · rcases hi with ⟨p, rfl⟩
          exact term.updateSites_site v _ p
        · exact term.updateSites_other v _ hi
      rw [hupd]
    · intro y _ hy
      simp [Ne.symm hy]
    · intro h; exact absurd (Finset.mem_univ _) h

/-- A `k`-local Hamiltonian `H = ∑_{r : Fin m} H_r` on `n` qubits. -/
structure LocalHamiltonian (n m k : ℕ) where
  terms : Fin m → LocalTerm n
  harity : ∀ r : Fin m, (terms r).arity ≤ k

/-- Total `2^n × 2^n` matrix of a `k`-local Hamiltonian. -/
def LocalHamiltonian.matrix {n m k : ℕ} (H : LocalHamiltonian n m k) :
    Matrix (Fin n → Fin 2) (Fin n → Fin 2) ℂ :=
  ∑ r : Fin m, (H.terms r).embed

/-- A compositional factor graph on `n` visible qubits and `dLat` latent deep
bits, ready to be compiled directly into a two-hidden-layer DBM via
`factorGraph_to_dbm`. -/
structure FactorGraph (n dLat : ℕ) where
  numTensors : ℕ
  arity : Fin numTensors → ℕ
  port : (u : Fin numTensors) → Fin (arity u) → Fin n ⊕ Fin dLat
  tensor : (u : Fin numTensors) → (Fin (arity u) → Fin 2) → ℂ

/-- Total hidden-unit cost when compiled via `factorGraph_to_dbm`. -/
def FactorGraph.hiddenCount {n dLat : ℕ} (fg : FactorGraph n dLat) : ℕ :=
  ∑ u : Fin fg.numTensors, 4 * 2 ^ (fg.arity u)

/-- Contracted wavefunction of a factor graph. -/
def FactorGraph.eval {n dLat : ℕ} (fg : FactorGraph n dLat) (v : Fin n → Fin 2) : ℂ :=
  ∑ d : Fin dLat → Fin 2,
    ∏ u : Fin fg.numTensors, fg.tensor u (fun p => Sum.elim v d (fg.port u p))

/-- Compile any `FactorGraph n dLat` directly to an exact two-hidden-layer DBM
with `fg.hiddenCount` hidden units and `dLat + fg.numTensors` deep units. -/
theorem FactorGraph.toDBM {n dLat : ℕ} (fg : FactorGraph n dLat) :
    ∃ dbm : DeepBM n fg.hiddenCount (dLat + fg.numTensors),
      ∀ v : Fin n → Fin 2, dbm.eval v = fg.eval v :=
  factorGraph_to_dbm fg.arity fg.port fg.tensor

/-- Computational basis state `|v*⟩` as a `FactorGraph n 0` with `n` unary
tensors (`8 * n` hidden units, `n` deep units). -/
def FactorGraph.basisState {n : ℕ} (vStar : Fin n → Fin 2) : FactorGraph n 0 where
  numTensors := n
  arity := fun _ => 1
  port := fun i _ => Sum.inl i
  tensor := fun i x => if x 0 = vStar i then 1 else 0

lemma FactorGraph.basisState_eval {n : ℕ} (vStar v : Fin n → Fin 2) :
    (FactorGraph.basisState vStar).eval v =
      Pi.single (M := fun _ => ℂ) vStar (1 : ℂ) v := by
  unfold FactorGraph.eval FactorGraph.basisState
  rw [Fintype.sum_unique]
  by_cases hv : v = vStar
  · subst hv
    simp [Pi.single_eq_same]
  · rw [Pi.single_eq_of_ne hv]
    have hex : ∃ i : Fin n, v i ≠ vStar i := by
      by_contra h; push Not at h; exact hv (funext h)
    rcases hex with ⟨i, hi⟩
    exact Finset.prod_eq_zero (Finset.mem_univ i) (by simp [hi])

lemma FactorGraph.basisState_hiddenCount {n : ℕ} (vStar : Fin n → Fin 2) :
    (FactorGraph.basisState vStar).hiddenCount = 8 * n := by
  unfold FactorGraph.hiddenCount FactorGraph.basisState
  simp only [Finset.sum_const, Finset.card_univ, Fintype.card_fin, smul_eq_mul]
  ring

/-- Append one extra tensor to a factor graph. -/
def FactorGraph.addTensor {n dLat : ℕ} (fg : FactorGraph n dLat) (cNew : ℕ)
    (portNew : Fin cNew → Fin n ⊕ Fin dLat) (TNew : (Fin cNew → Fin 2) → ℂ) :
    FactorGraph n dLat where
  numTensors := fg.numTensors + 1
  arity := fun u => if h : u.val < fg.numTensors then fg.arity ⟨u.val, h⟩ else cNew
  port := fun u p =>
    if h : u.val < fg.numTensors then
      fg.port ⟨u.val, h⟩ (Fin.cast (dite_eq_left h) p)
    else portNew (Fin.cast (dite_eq_right h) p)
  tensor := fun u x =>
    if h : u.val < fg.numTensors then
      fg.tensor ⟨u.val, h⟩ (fun p => x (Fin.cast (dite_eq_left h).symm p))
    else TNew (fun p => x (Fin.cast (dite_eq_right h).symm p))

lemma FactorGraph.addTensor_hiddenCount {n dLat : ℕ} (fg : FactorGraph n dLat) (cNew : ℕ)
    (portNew : Fin cNew → Fin n ⊕ Fin dLat) (TNew : (Fin cNew → Fin 2) → ℂ) :
    (fg.addTensor cNew portNew TNew).hiddenCount = fg.hiddenCount + 4 * 2 ^ cNew := by
  unfold FactorGraph.hiddenCount FactorGraph.addTensor
  rw [Fin.sum_univ_castSucc]
  congr 1
  · refine Finset.sum_congr rfl fun u _ => ?_
    simp [u.isLt]
  · simp

lemma FactorGraph.addTensor_prod {n dLat : ℕ} (fg : FactorGraph n dLat) (cNew : ℕ)
    (portNew : Fin cNew → Fin n ⊕ Fin dLat) (TNew : (Fin cNew → Fin 2) → ℂ)
    (v : Fin n → Fin 2) (d : Fin dLat → Fin 2) :
    (∏ u : Fin (fg.addTensor cNew portNew TNew).numTensors,
      (fg.addTensor cNew portNew TNew).tensor u
        (fun p => Sum.elim v d ((fg.addTensor cNew portNew TNew).port u p))) =
      (∏ u : Fin fg.numTensors, fg.tensor u (fun p => Sum.elim v d (fg.port u p))) *
        TNew (fun p => Sum.elim v d (portNew p)) := by
  unfold FactorGraph.addTensor
  dsimp only
  rw [Fin.prod_univ_castSucc]
  congr 1
  · refine Finset.prod_congr rfl fun u _ => ?_
    cases u with
    | mk uval hu =>
      simp only [Fin.val_castSucc, hu, ↓reduceDIte]
      congr 1
  · simp only [Fin.val_last, lt_self_iff_false, ↓reduceDIte]
    congr 1

/-- Lift a factor graph to `dLat + extra` latent bits, rerouting its old ports
through `remap : Fin n ⊕ Fin dLat → Fin n ⊕ Fin (dLat + extra)`. -/
def FactorGraph.lift {n dLat extra : ℕ} (fg : FactorGraph n dLat)
    (remap : Fin n ⊕ Fin dLat → Fin n ⊕ Fin (dLat + extra)) :
    FactorGraph n (dLat + extra) where
  numTensors := fg.numTensors
  arity := fg.arity
  port := fun u p => remap (fg.port u p)
  tensor := fg.tensor

lemma FactorGraph.lift_hiddenCount {n dLat extra : ℕ} (fg : FactorGraph n dLat)
    (remap : Fin n ⊕ Fin dLat → Fin n ⊕ Fin (dLat + extra)) :
    (fg.lift remap).hiddenCount = fg.hiddenCount := rfl

/-- Three-bit prefix-counter transition tensor enforcing Hamming weight `1`:
accepts `(c_in, s, c_out) ∈ {(0,0,0), (0,1,1), (1,0,1)}`. -/
def prefixStepTensor (x : Fin 3 → Fin 2) : ℂ :=
  if (x 0 = 0 ∧ x 1 = 0 ∧ x 2 = 0) ∨
     (x 0 = 0 ∧ x 1 = 1 ∧ x 2 = 1) ∨
     (x 0 = 1 ∧ x 1 = 0 ∧ x 2 = 1) then 1 else 0

/-- Apply a single controlled local gate `ctrlMat (selBit)` (wired to deep
selector bit `selIdx : Fin dLat`) to a `FactorGraph n dLat`, introducing
`term.arity` new deep bits for the old values of the touched qubits and one
new tensor of degree `2 * term.arity + 1`. -/
noncomputable def FactorGraph.applyControlledGate {n dLat : ℕ} (fg : FactorGraph n dLat)
    (selIdx : Fin dLat) (term : LocalTerm n) :
    FactorGraph n (dLat + term.arity) :=
  let remap : Fin n ⊕ Fin dLat → Fin n ⊕ Fin (dLat + term.arity) := fun z =>
    match z with
    | Sum.inr r => Sum.inr (Fin.castAdd term.arity r)
    | Sum.inl i =>
      if h : ∃ p : Fin term.arity, term.sites p = i then
        Sum.inr (Fin.natAdd dLat h.choose)
      else Sum.inl i
  let lifted := fg.lift remap
  let portNew : Fin (1 + term.arity + term.arity) → Fin n ⊕ Fin (dLat + term.arity) :=
    Fin.addCases
      (Fin.addCases
        (fun _ => Sum.inr (Fin.castAdd term.arity selIdx))
        (fun p => Sum.inl (term.sites p)))
      (fun p => Sum.inr (Fin.natAdd dLat p))
  let TNew : (Fin (1 + term.arity + term.arity) → Fin 2) → ℂ := fun x =>
    let b : Fin 2 := x (Fin.castAdd term.arity (Fin.castAdd term.arity 0))
    let vLoc : Fin term.arity → Fin 2 := fun p => x (Fin.castAdd term.arity (Fin.natAdd 1 p))
    let yLoc : Fin term.arity → Fin 2 := fun p => x (Fin.natAdd (1 + term.arity) p)
    term.ctrlMat b vLoc yLoc
  lifted.addTensor (1 + term.arity + term.arity) portNew TNew

lemma FactorGraph.applyControlledGate_hiddenCount {n dLat : ℕ} (fg : FactorGraph n dLat)
    (selIdx : Fin dLat) (term : LocalTerm n) :
    (fg.applyControlledGate selIdx term).hiddenCount =
      fg.hiddenCount + 8 * 4 ^ term.arity := by
  unfold FactorGraph.applyControlledGate
  rw [FactorGraph.addTensor_hiddenCount, FactorGraph.lift_hiddenCount]
  congr 1
  have hpow : 4 * 2 ^ (1 + term.arity + term.arity) = 8 * 4 ^ term.arity := by
    calc
      4 * 2 ^ (1 + term.arity + term.arity)
          = 4 * (2 * (2 ^ term.arity * 2 ^ term.arity)) := by
            rw [pow_add, pow_add, pow_one]; ring
      _ = 8 * (2 ^ 2) ^ term.arity := by
            rw [← mul_pow, show 2 * 2 = 2 ^ 2 by norm_num]; ring
      _ = 8 * 4 ^ term.arity := by norm_num
  exact hpow

/-- Fixed-`d` contraction lemma for `applyControlledGate`: summing out the
newly introduced `term.arity` deep bits applies `(if d selIdx = 1 then term.embed else 1)`
to the fixed-`d` slice of `fg`. -/
lemma FactorGraph.applyControlledGate_slice {n dLat : ℕ} (fg : FactorGraph n dLat)
    (selIdx : Fin dLat) (term : LocalTerm n) (d : Fin dLat → Fin 2)
    (v : Fin n → Fin 2) :
    (∑ y : Fin term.arity → Fin 2,
      ∏ u : Fin (fg.applyControlledGate selIdx term).numTensors,
        (fg.applyControlledGate selIdx term).tensor u
          (fun p => Sum.elim v (Fin.append d y)
            ((fg.applyControlledGate selIdx term).port u p))) =
      ((if d selIdx = 1 then term.embed else (1 : Matrix _ _ ℂ)) *ᵥ
        (fun w => ∏ u : Fin fg.numTensors,
          fg.tensor u (fun p => Sum.elim w d (fg.port u p)))) v := by
  classical
  rw [← term.ctrlEmbed_mulVec (d selIdx)]
  refine Finset.sum_congr rfl fun y _ => ?_
  unfold FactorGraph.applyControlledGate
  rw [FactorGraph.addTensor_prod, mul_comm]
  congr 1
  · -- Check the new tensor evaluates to `term.ctrlMat (d selIdx) (v ∘ sites) y`.
    dsimp only
    congr 1
    · simp only [Fin.addCases_left, Sum.elim_inr, Fin.append_left]
    · funext p
      simp only [Fin.addCases_left, Fin.addCases_right, Sum.elim_inl]
    · funext p
      simp only [Fin.addCases_right, Sum.elim_inr, Fin.append_right]
  · -- Check every old tensor reads `Sum.elim (term.updateSites v y) d`.
    refine Finset.prod_congr rfl fun u _ => ?_
    dsimp only [FactorGraph.lift]
    congr 1
    funext p
    cases h : fg.port u p with
    | inr r => simp [Fin.append_left]
    | inl i =>
      by_cases hi : ∃ q : Fin term.arity, term.sites q = i
      · simp only [dite_eq_left hi, Sum.elim_inr, Fin.append_right, Sum.elim_inl]
        have hq : term.sites hi.choose = i := hi.choose_spec
        conv_rhs => rw [← hq]
        rw [term.updateSites_site]
      · simp only [dite_eq_right hi, Sum.elim_inl]
        have hnot : i ∉ Set.range term.sites := fun ⟨q, hq⟩ => hi ⟨q, hq⟩
        rw [term.updateSites_other v y hnot]

/-- The contraction of a factor graph with the latent bit `i` fixed to `c`. -/
def FactorGraph.evalAt {n dLat : ℕ} (fg : FactorGraph n dLat) (i : Fin dLat) (c : Fin 2)
    (v : Fin n → Fin 2) : ℂ :=
  ∑ d : Fin dLat → Fin 2, if d i = c then
    ∏ u : Fin fg.numTensors, fg.tensor u (fun p => Sum.elim v d (fg.port u p)) else 0

lemma sum_append {a b : ℕ} (f : (Fin (a + b) → Fin 2) → ℂ) :
    ∑ d, f d = ∑ x : Fin a → Fin 2, ∑ y : Fin b → Fin 2, f (Fin.append x y) := by
  rw [← (Fin.appendEquiv a b).sum_comp, Fintype.sum_prod_type]
  rfl

/-- The new latent bits of a lifted factor graph are not used. -/
lemma FactorGraph.lift_prod {n dLat extra : ℕ} (fg : FactorGraph n dLat) (v : Fin n → Fin 2)
    (d : Fin dLat → Fin 2) (e : Fin extra → Fin 2) :
    ∏ u, (fg.lift (Sum.map id (Fin.castAdd extra))).tensor u (fun p => Sum.elim v (Fin.append d e)
      ((fg.lift (Sum.map id (Fin.castAdd extra))).port u p)) =
        ∏ u, fg.tensor u (fun p => Sum.elim v d (fg.port u p)) := by
  refine Finset.prod_congr rfl fun u _ => congrArg (fg.tensor u) (funext fun p => ?_)
  dsimp only [FactorGraph.lift]
  cases fg.port u p <;> simp

/-- One term of a sum of local operators. The latent bit `i` tells whether an operator has already
been applied. A new selector bit `s` decides whether `term` is applied, and a new bit `i'` takes the
place of `i`. -/
lemma FactorGraph.exists_localSum_step {n dLat : ℕ} (fg : FactorGraph n dLat) (i : Fin dLat)
    (term : LocalTerm n) :
    ∃ (fg' : FactorGraph n (dLat + 2 + term.arity)) (i' : Fin (dLat + 2 + term.arity)),
      fg'.numTensors = fg.numTensors + 2 ∧
      fg'.hiddenCount = fg.hiddenCount + (8 * 4 ^ term.arity + 32) ∧
      fg'.evalAt i' 0 = fg.evalAt i 0 ∧
      fg'.evalAt i' 1 = fg.evalAt i 1 + term.embed *ᵥ fg.evalAt i 0 := by
  classical
  let fg₁ : FactorGraph n (dLat + 2) := (fg.lift (Sum.map id (Fin.castAdd 2))).addTensor 3
    ![Sum.inr (Fin.castAdd 2 i), Sum.inr (Fin.natAdd dLat 0), Sum.inr (Fin.natAdd dLat 1)]
    prefixStepTensor
  have key : ∀ c', (fg₁.applyControlledGate (Fin.natAdd dLat 0) term).evalAt
      (Fin.castAdd term.arity (Fin.natAdd dLat 1)) c' = ∑ s : Fin 2, ∑ c : Fin 2,
        prefixStepTensor ![c, s, c'] •
          ((if s = 1 then term.embed else (1 : Matrix _ _ ℂ)) *ᵥ fg.evalAt i c) := by
    intro c'
    have h₁ : ∀ (d : Fin dLat → Fin 2) (e : Fin 2 → Fin 2),
        (fun w => ∏ u, fg₁.tensor u (fun p => Sum.elim w (Fin.append d e) (fg₁.port u p))) =
          prefixStepTensor ![d i, e 0, e 1] •
            fun w => ∏ u, fg.tensor u (fun p => Sum.elim w d (fg.port u p)) := fun d e => by
      funext w
      rw [FactorGraph.addTensor_prod, FactorGraph.lift_prod, mul_comm]
      congr 2
      funext p
      fin_cases p <;> simp
    have h₂ : ∀ c, fg.evalAt i c = ∑ d : Fin dLat → Fin 2, if d i = c then
        fun w => ∏ u, fg.tensor u (fun p => Sum.elim w d (fg.port u p)) else 0 := fun c => by
      funext w
      rw [FactorGraph.evalAt, Finset.sum_apply]
      exact Finset.sum_congr rfl fun d _ => by split_ifs <;> rfl
    funext v
    rw [FactorGraph.evalAt, sum_append]
    simp only [Fin.append_left, Finset.sum_ite_irrel, Finset.sum_const_zero,
      FactorGraph.applyControlledGate_slice]
    rw [sum_append]
    simp only [Fin.append_right, h₁, h₂, Matrix.mulVec_smul, Matrix.mulVec_sum, Finset.sum_apply,
      Finset.smul_sum, Pi.smul_apply]
    have hR : ∀ s : Fin 2, ∑ c, ∑ d : Fin dLat → Fin 2, prefixStepTensor ![c, s, c'] •
        ((if s = 1 then term.embed else (1 : Matrix _ _ ℂ)) *ᵥ (if d i = c then
          fun w => ∏ u, fg.tensor u (fun p => Sum.elim w d (fg.port u p)) else 0)) v =
        ∑ d : Fin dLat → Fin 2, prefixStepTensor ![d i, s, c'] •
          ((if s = 1 then term.embed else (1 : Matrix _ _ ℂ)) *ᵥ
            fun w => ∏ u, fg.tensor u (fun p => Sum.elim w d (fg.port u p))) v := fun s => by
      rw [Finset.sum_comm]
      refine Finset.sum_congr rfl fun d _ => ?_
      rw [Finset.sum_eq_single (d i) (fun c _ hc => by simp [hc.symm]) (by simp),
        ite_eq_left rfl]
    simp only [hR]
    rw [Finset.sum_comm (s := (Finset.univ : Finset (Fin 2)))]
    refine Finset.sum_congr rfl fun d _ => ?_
    rw [← (finTwoArrowEquiv (Fin 2)).symm.sum_comp, Fintype.sum_prod_type]
    refine Finset.sum_congr rfl fun s _ => ?_
    simp [finTwoArrowEquiv]
  refine ⟨fg₁.applyControlledGate (Fin.natAdd dLat 0) term,
    Fin.castAdd term.arity (Fin.natAdd dLat 1), rfl, ?_, ?_, ?_⟩
  · rw [FactorGraph.applyControlledGate_hiddenCount, FactorGraph.addTensor_hiddenCount,
      FactorGraph.lift_hiddenCount]
    ring
  · rw [key]
    simp [Fin.sum_univ_two, prefixStepTensor]
  · rw [key]
    simp [Fin.sum_univ_two, prefixStepTensor]

/-- One step of `∑_{r : Fin m} (B r).embed` applied to any `FactorGraph n dLat`:
introduces `m` selector bits, `m + 1` prefix-counter bits, `m` prefix-step
tensors, `2` boundary tensors, and `m` controlled local gates. -/
theorem FactorGraph.applyLocalSum {n dLat m k : ℕ} (fg : FactorGraph n dLat)
    (B : Fin m → LocalTerm n) (hB : ∀ r : Fin m, (B r).arity ≤ k) :
    ∃ (dNew : ℕ) (fg' : FactorGraph n dNew),
      dNew ≤ dLat + m * (k + 2) + 1 ∧
      fg'.numTensors ≤ fg.numTensors + 2 * m + 2 ∧
      fg'.hiddenCount ≤ fg.hiddenCount + m * (8 * 4 ^ k + 32) + 16 ∧
      ∀ v : Fin n → Fin 2,
        fg'.eval v = ((∑ r : Fin m, (B r).embed) *ᵥ fg.eval) v := by
  classical
  suffices h : ∃ (D : ℕ) (g : FactorGraph n D) (i : Fin D),
      D ≤ dLat + m * (k + 2) + 1 ∧ g.numTensors = fg.numTensors + 2 * m + 1 ∧
      g.hiddenCount ≤ fg.hiddenCount + m * (8 * 4 ^ k + 32) + 8 ∧
      g.evalAt i 0 = fg.eval ∧ g.evalAt i 1 = (∑ r : Fin m, (B r).embed) *ᵥ fg.eval by
    obtain ⟨D, g, i, hD, hn, hh, -, h1⟩ := h
    refine ⟨D, g.addTensor 1 (fun _ => Sum.inr i) (fun x => if x 0 = 1 then 1 else 0), hD, ?_, ?_,
      fun v => ?_⟩
    · change g.numTensors + 1 ≤ _
      omega
    · rw [FactorGraph.addTensor_hiddenCount]
      omega
    · rw [← h1]
      refine Finset.sum_congr rfl fun d _ => ?_
      rw [FactorGraph.addTensor_prod]
      by_cases hd : d i = 1 <;> simp [hd]
  induction m with
  | zero =>
    let g := (fg.lift (Sum.map id (Fin.castAdd 1))).addTensor 1
      (fun _ => Sum.inr (Fin.natAdd dLat 0)) (fun x => if x 0 = 0 then 1 else 0)
    have hg : ∀ c v, g.evalAt (Fin.natAdd dLat 0) c v = if c = 0 then fg.eval v else 0 := by
      intro c v
      rw [FactorGraph.evalAt, sum_append]
      trans ∑ d, if c = 0 then ∏ u, fg.tensor u (fun p => Sum.elim v d (fg.port u p)) else 0
      · refine Finset.sum_congr rfl fun d _ => ?_
        simp only [g, FactorGraph.addTensor_prod, FactorGraph.lift_prod, Fin.append_right,
          Sum.elim_inr]
        rw [← (Equiv.funUnique (Fin 1) (Fin 2)).symm.sum_comp, Fin.sum_univ_two]
        fin_cases c <;> simp
      · split_ifs <;> simp [FactorGraph.eval]
    refine ⟨dLat + 1, g, Fin.natAdd dLat 0, by omega, rfl, ?_, ?_, ?_⟩
    · rw [FactorGraph.addTensor_hiddenCount, FactorGraph.lift_hiddenCount]
      omega
    · funext v; simp [hg]
    · funext v; simp [hg]
  | succ m ih =>
    obtain ⟨D, g, i, hD, hn, hh, h0, h1⟩ := ih (fun r => B r.castSucc) fun r => hB _
    obtain ⟨g', i', hn', hh', h0', h1'⟩ := g.exists_localSum_step i (B (Fin.last m))
    have hk := hB (Fin.last m)
    have h4 : 4 ^ (B (Fin.last m)).arity ≤ 4 ^ k := Nat.pow_le_pow_right (by norm_num) hk
    refine ⟨_, g', i', ?_, by omega, ?_, by rw [h0', h0], ?_⟩
    · rw [add_mul, one_mul]; omega
    · rw [hh', add_mul, one_mul]; omega
    · rw [h1', h1, h0, Fin.sum_univ_castSucc, Matrix.add_mulVec]

/-- Iterating `applyLocalSum` `K` times on `|v*⟩` produces an exact
two-hidden-layer DBM realizing `((∑ r, (B r).embed)^K |v*⟩)` with polynomial
hidden and deep unit counts. -/
theorem localOpSumPower_to_dbm {n m k : ℕ} (B : Fin m → LocalTerm n)
    (hB : ∀ r : Fin m, (B r).arity ≤ k) (vStar : Fin n → Fin 2) :
    ∀ K : ℕ,
      ∃ (M_hid M_deep : ℕ) (dbm : DeepBM n M_hid M_deep),
        M_hid ≤ K * (m * (8 * 4 ^ k + 32) + 16) + 8 * n ∧
        M_deep ≤ K * (m * (k + 4) + 3) + n ∧
        ∀ v : Fin n → Fin 2,
          dbm.eval v = (((∑ r : Fin m, (B r).embed) ^ K) *ᵥ Pi.single vStar (1 : ℂ)) v := by
  have hfg : ∀ K : ℕ,
      ∃ (dLat : ℕ) (fg : FactorGraph n dLat),
        dLat ≤ K * (m * (k + 2) + 1) ∧
        fg.numTensors ≤ K * (2 * m + 2) + n ∧
        fg.hiddenCount ≤ K * (m * (8 * 4 ^ k + 32) + 16) + 8 * n ∧
        ∀ v : Fin n → Fin 2,
          fg.eval v = (((∑ r : Fin m, (B r).embed) ^ K) *ᵥ Pi.single vStar (1 : ℂ)) v := by
    intro K
    induction K with
    | zero =>
      refine ⟨0, FactorGraph.basisState vStar, by simp, by simp [FactorGraph.basisState],
        by rw [FactorGraph.basisState_hiddenCount]; omega, fun v => ?_⟩
      rw [FactorGraph.basisState_eval, pow_zero, Matrix.one_mulVec]
    | succ K ih =>
      rcases ih with ⟨dLat, fg, hd, hnt, hhc, heval⟩
      rcases fg.applyLocalSum B hB with ⟨dNew, fg', hd', hnt', hhc', heval'⟩
      refine ⟨dNew, fg', ?_, ?_, ?_, ?_⟩
      · calc
          dNew ≤ dLat + m * (k + 2) + 1 := hd'
          _ ≤ K * (m * (k + 2) + 1) + m * (k + 2) + 1 := by omega
          _ = (K + 1) * (m * (k + 2) + 1) := by ring
      · calc
          fg'.numTensors ≤ fg.numTensors + 2 * m + 2 := hnt'
          _ ≤ (K * (2 * m + 2) + n) + 2 * m + 2 := by omega
          _ = (K + 1) * (2 * m + 2) + n := by ring
      · calc
          fg'.hiddenCount ≤ fg.hiddenCount + m * (8 * 4 ^ k + 32) + 16 := hhc'
          _ ≤ (K * (m * (8 * 4 ^ k + 32) + 16) + 8 * n) + m * (8 * 4 ^ k + 32) + 16 := by omega
          _ = (K + 1) * (m * (8 * 4 ^ k + 32) + 16) + 8 * n := by ring
      · intro v
        rw [heval' v]
        have hfn : fg.eval = ((∑ r : Fin m, (B r).embed) ^ K) *ᵥ Pi.single vStar (1 : ℂ) :=
          funext heval
        rw [hfn, Matrix.mulVec_mulVec, pow_succ']
  intro K
  rcases hfg K with ⟨dLat, fg, hd, hnt, hhc, heval⟩
  rcases fg.toDBM with ⟨dbm, hdbm⟩
  refine ⟨fg.hiddenCount, dLat + fg.numTensors, dbm, hhc, ?_, fun v => by rw [hdbm v, heval v]⟩
  calc
    dLat + fg.numTensors
        ≤ K * (m * (k + 2) + 1) + (K * (2 * m + 2) + n) := by omega
    _ = K * (m * (k + 4) + 3) + n := by ring

/-! ### Part 3: Gao--Duan Theorem 4 (Gapped `k`-Local Hamiltonian Ground States) -/

/-- Rescaling and shifting a `LocalTerm n` preserves `LocalTerm` structure:
`B_r = (1 / (2 m)) I - (1 / (4 Λ)) H_r`. -/
noncomputable def LocalTerm.shiftedContract {n : ℕ} (term : LocalTerm n)
    (m : ℕ) (Λ : ℝ) : LocalTerm n where
  arity := term.arity
  sites := term.sites
  hsites := term.hsites
  mat := ((1 / (2 * (m : ℝ)) : ℝ) : ℂ) • (1 : Matrix _ _ ℂ) -
    ((1 / (4 * Λ) : ℝ) : ℂ) • term.mat

lemma LocalTerm.shiftedContract_embed {n : ℕ} (term : LocalTerm n) (m : ℕ) (Λ : ℝ) :
    (term.shiftedContract m Λ).embed =
      ((1 / (2 * (m : ℝ)) : ℝ) : ℂ) • (1 : Matrix (Fin n → Fin 2) (Fin n → Fin 2) ℂ) -
        ((1 / (4 * Λ) : ℝ) : ℂ) • term.embed := by
  ext v u
  simp only [Matrix.sub_apply, Matrix.smul_apply, Matrix.one_apply, smul_eq_mul]
  unfold LocalTerm.embed LocalTerm.shiftedContract
  dsimp only
  by_cases hout : ∀ i : Fin n, i ∉ Set.range term.sites → v i = u i
  · rw [ite_eq_left hout, ite_eq_left hout]
    simp only [Matrix.sub_apply, Matrix.smul_apply, Matrix.one_apply, smul_eq_mul]
    have hiff : (fun p => v (term.sites p)) = (fun p => u (term.sites p)) ↔ v = u := by
      constructor
      · intro h
        funext i
        by_cases hi : i ∈ Set.range term.sites
        · rcases hi with ⟨p, rfl⟩; exact congrFun h p
        · exact hout i hi
      · intro h; subst h; rfl
    by_cases hvu : v = u
    · simp [hvu]
    · have hloc : (fun p => v (term.sites p)) ≠ (fun p => u (term.sites p)) :=
        fun h => hvu (hiff.mp h)
      simp [hvu, hloc]
  · rw [ite_eq_right hout, ite_eq_right hout]
    have hvu : v ≠ u := fun h => hout fun i _ => congrFun h i
    simp [hvu]

/-- **Gao--Duan Theorem 4 (Gapped `k`-Local Hamiltonian Ground States)**:
Let `H = ∑_{r=1}^m H_r` (`m ≥ 1`) be any Hermitian `k`-local Hamiltonian on
`n` qubits with unique ground state `ψ₀ = hH.eigenvectorBasis i₀`, spectral gap
`Δ > 0`, and eigenvalue bound `∀ i, |E_i| ≤ Λ` (`Λ > 0`). For every `ε > 0`,
taking `K = ⌈(3 Λ / Δ) * ((n / 2) log 2 + log (1 / ε))⌉ + 1`, there exists a
two-hidden-layer DBM `dbm` with:
* `M_hid ≤ K * (m * (8 * 4^k + 32) + 16) + 8 * n` hidden units,
* `M_deep ≤ K * (m * (k + 4) + 3) + n` deep units,
such that `dbm.eval` is nonzero and its normalized `ℓ²` state approximates `ψ₀`
(up to a unit global phase `phase`) within `ε` in `ℓ²` norm! -/
theorem gapped_localHamiltonian_groundState_dbm {n m k : ℕ} (hm : 0 < m)
    (H : LocalHamiltonian n m k) (hH : H.matrix.IsHermitian)
    (i₀ : Fin n → Fin 2) {Δ Λ ε : ℝ} (hΔ : 0 < Δ) (hΛ : 0 < Λ) (hε : 0 < ε)
    (heig_bd : ∀ i, |hH.eigenvalues i| ≤ Λ)
    (hgap : ∀ i, i ≠ i₀ → hH.eigenvalues i₀ + Δ ≤ hH.eigenvalues i) :
    let K : ℕ := Nat.ceil ((3 * Λ / Δ) * ((n : ℝ) * Real.log 2 / 2 + Real.log (1 / ε))) + 1
    ∃ (M_hid M_deep : ℕ) (dbm : DeepBM n M_hid M_deep) (phase : ℂ),
      M_hid ≤ K * (m * (8 * 4 ^ k + 32) + 16) + 8 * n ∧
      M_deep ≤ K * (m * (k + 4) + 3) + n ∧
      ‖phase‖ = 1 ∧
      let ψ : EuclideanSpace ℂ (Fin n → Fin 2) := (EuclideanSpace.equiv _ ℂ).symm dbm.eval
      0 < ‖ψ‖ ∧
      ‖((‖ψ‖⁻¹ : ℝ) : ℂ) • ψ - phase • hH.eigenvectorBasis i₀‖ < ε := by
  intro K
  let b := hH.eigenvectorBasis
  have hunit : ‖b i₀‖ = 1 := b.orthonormal.1 i₀
  rcases exists_basis_overlap_ge (b i₀) hunit with ⟨vStar, hvStar⟩
  let φ : EuclideanSpace ℂ (Fin n → Fin 2) :=
    (EuclideanSpace.equiv _ ℂ).symm (Pi.single vStar (1 : ℂ))
  have hφ_norm : ‖φ‖ = 1 := by
    rw [EuclideanSpace.norm_eq]
    have hsum : ∑ v : Fin n → Fin 2, ‖φ.ofLp v‖ ^ 2 = 1 := by
      rw [Finset.sum_eq_single vStar]
      · simp [φ]
      · intro v _ hne
        change ‖Pi.single (M := fun _ => ℂ) vStar (1 : ℂ) v‖ ^ 2 = 0
        rw [Pi.single_eq_of_ne hne]; simp
      · intro h; exact absurd (Finset.mem_univ vStar) h
    rw [hsum, Real.sqrt_one]
  have hinner_eq : inner ℂ (b i₀) φ = star ((b i₀).ofLp vStar) := by
    rw [PiLp.inner_apply]
    rw [Finset.sum_eq_single vStar]
    · simp [φ]
    · intro v _ hne
      change inner ℂ ((b i₀).ofLp v) (Pi.single (M := fun _ => ℂ) vStar (1 : ℂ) v) = 0
      rw [Pi.single_eq_of_ne hne]; simp
    · intro h; exact absurd (Finset.mem_univ vStar) h
  have hγ_eq : ‖inner ℂ (b i₀) φ‖ = ‖(b i₀).ofLp vStar‖ := by
    rw [hinner_eq, norm_star]
  have hsqrt_pos : 0 < Real.sqrt ((2 : ℝ) ^ n) := Real.sqrt_pos.mpr (by positivity)
  have hγ_ge : 1 / Real.sqrt ((2 : ℝ) ^ n) ≤ ‖inner ℂ (b i₀) φ‖ := by
    rwa [hγ_eq]
  have hγ_pos : 0 < ‖inner ℂ (b i₀) φ‖ := lt_of_lt_of_le (div_pos one_pos hsqrt_pos) hγ_ge
  -- Construct the shifted local terms `B r` whose sum equals `A = (1/2) I - (1 / (4 Λ)) H`.
  let B : Fin m → LocalTerm n := fun r => (H.terms r).shiftedContract m Λ
  have hB_arity : ∀ r : Fin m, (B r).arity ≤ k := fun r => H.harity r
  have hsumB : (∑ r : Fin m, (B r).embed) =
      ((1 / 2 : ℝ) : ℂ) • (1 : Matrix (Fin n → Fin 2) (Fin n → Fin 2) ℂ) -
        ((1 / (4 * Λ) : ℝ) : ℂ) • H.matrix := by
    simp_rw [B, LocalTerm.shiftedContract_embed, Finset.sum_sub_distrib, Finset.sum_const,
      Finset.card_univ, Fintype.card_fin, ← Finset.smul_sum]
    congr 1
    rw [← Nat.cast_smul_eq_nsmul ℂ, smul_smul]
    congr 1
    have hm_ne : (m : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr hm.ne'
    have hm_c : (m : ℂ) ≠ 0 := Complex.ofReal_ne_zero.mpr hm_ne
    push_cast
    field_simp [hm_c]
  rcases localOpSumPower_to_dbm B hB_arity vStar K with ⟨M_hid, M_deep, dbm, hhid, hdeep, hdbm⟩
  let γ : ℝ := ‖inner ℂ (b i₀) φ‖
  let phase : ℂ := inner ℂ (b i₀) φ / (γ : ℂ)
  have hphase_norm : ‖phase‖ = 1 := by
    dsimp [phase]
    rw [norm_div, Complex.norm_real, Real.norm_of_nonneg (le_of_lt hγ_pos)]
    exact div_self (ne_of_gt hγ_pos)
  refine ⟨M_hid, M_deep, dbm, phase, hhid, hdeep, hphase_norm, ?_⟩
  have hcool := powerMethod_groundState_approx hH i₀ (le_of_lt hΔ) hΛ heig_bd hgap φ hγ_pos K
  have hψ_eq : (EuclideanSpace.equiv _ ℂ).symm dbm.eval =
      (EuclideanSpace.equiv _ ℂ).symm
        ((((((1 / 2 : ℝ) : ℂ) • (1 : Matrix _ _ ℂ) -
            ((1 / (4 * Λ) : ℝ) : ℂ) • H.matrix) ^ K)) *ᵥ φ.ofLp) := by
    ext v
    change dbm.eval v = _
    rw [hdbm v, hsumB]
    rfl
  dsimp only at hcool ⊢
  rw [hψ_eq]
  have hpos_norm : 0 < ‖(EuclideanSpace.equiv _ ℂ).symm
      (((((1 / 2 : ℝ) : ℂ) • (1 : Matrix _ _ ℂ) -
        ((1 / (4 * Λ) : ℝ) : ℂ) • H.matrix) ^ K) *ᵥ φ.ofLp)‖ :=
    lt_of_lt_of_le (mul_pos (pow_pos (by norm_num) K) hγ_pos) hcool.1
  refine ⟨hpos_norm, ?_⟩
  -- Show `exp (-K Δ / (3 Λ)) * (‖φ‖ / γ) < ε` by our choice of `K`.
  have hK_gt : (3 * Λ / Δ) * ((n : ℝ) * Real.log 2 / 2 + Real.log (1 / ε)) < (K : ℝ) := by
    have hceil : (3 * Λ / Δ) * ((n : ℝ) * Real.log 2 / 2 + Real.log (1 / ε)) ≤
        (Nat.ceil ((3 * Λ / Δ) * ((n : ℝ) * Real.log 2 / 2 + Real.log (1 / ε))) : ℝ) :=
      Nat.le_ceil _
    dsimp [K]
    push_cast
    linarith
  have harg_gt : (n : ℝ) * Real.log 2 / 2 + Real.log (1 / ε) < (K : ℝ) * Δ / (3 * Λ) := by
    have hpos_c : 0 < 3 * Λ / Δ := by positivity
    have h1 := mul_lt_mul_of_pos_left hK_gt (inv_pos.mpr hpos_c)
    have hl : (3 * Λ / Δ)⁻¹ * ((3 * Λ / Δ) * ((n : ℝ) * Real.log 2 / 2 + Real.log (1 / ε))) =
        (n : ℝ) * Real.log 2 / 2 + Real.log (1 / ε) := by
      field_simp [ne_of_gt hΔ, ne_of_gt hΛ]
    have hr : (3 * Λ / Δ)⁻¹ * (K : ℝ) = (K : ℝ) * Δ / (3 * Λ) := by
      field_simp [ne_of_gt hΔ, ne_of_gt hΛ]
    linarith
  have hsqrt_eq : Real.sqrt ((2 : ℝ) ^ n) = Real.exp ((n : ℝ) * Real.log 2 / 2) := by
    rw [Real.sqrt_eq_rpow, ← Real.rpow_natCast, ← Real.rpow_mul (by norm_num : (0 : ℝ) ≤ 2),
      Real.rpow_def_of_pos (by norm_num : (0 : ℝ) < 2)]
    congr 1; ring
  have hexp_lt : Real.exp (-(K : ℝ) * Δ / (3 * Λ)) * Real.sqrt ((2 : ℝ) ^ n) < ε := by
    rw [hsqrt_eq, ← Real.exp_add]
    have hlt_log : -(K : ℝ) * Δ / (3 * Λ) + (n : ℝ) * Real.log 2 / 2 < Real.log ε := by
      rw [Real.log_div one_ne_zero (ne_of_gt hε), Real.log_one, zero_sub] at harg_gt
      have hneg : -(K : ℝ) * Δ / (3 * Λ) = -((K : ℝ) * Δ / (3 * Λ)) := by ring
      linarith
    calc
      Real.exp (-(K : ℝ) * Δ / (3 * Λ) + (n : ℝ) * Real.log 2 / 2)
          < Real.exp (Real.log ε) := Real.exp_lt_exp.mpr hlt_log
      _ = ε := Real.exp_log hε
  have hinv_le : ‖φ‖ / γ ≤ Real.sqrt ((2 : ℝ) ^ n) := by
    rw [hφ_norm, div_le_iff₀ hγ_pos]
    have h1 := mul_le_mul_of_nonneg_right hγ_ge (le_of_lt hsqrt_pos)
    rw [div_mul_cancel₀ _ (ne_of_gt hsqrt_pos)] at h1
    linarith
  calc
    ‖((‖(EuclideanSpace.equiv _ ℂ).symm
          (((((1 / 2 : ℝ) : ℂ) • (1 : Matrix _ _ ℂ) -
            ((1 / (4 * Λ) : ℝ) : ℂ) • H.matrix) ^ K) *ᵥ φ.ofLp)‖⁻¹ : ℝ) : ℂ) •
        (EuclideanSpace.equiv _ ℂ).symm
          (((((1 / 2 : ℝ) : ℂ) • (1 : Matrix _ _ ℂ) -
            ((1 / (4 * Λ) : ℝ) : ℂ) • H.matrix) ^ K) *ᵥ φ.ofLp) -
        phase • b i₀‖
        ≤ Real.exp (-(K : ℝ) * Δ / (3 * Λ)) * (‖φ‖ / γ) := hcool.2
    _ ≤ Real.exp (-(K : ℝ) * Δ / (3 * Λ)) * Real.sqrt ((2 : ℝ) ^ n) :=
          mul_le_mul_of_nonneg_left hinv_le (le_of_lt (Real.exp_pos _))
    _ < ε := hexp_lt

end DBM
end RigorousNN
