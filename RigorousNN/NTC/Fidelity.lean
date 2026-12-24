/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
import Mathlib.Algebra.Order.BigOperators.Ring.Finset
import Mathlib.Analysis.Calculus.Deriv.MeanValue
import Mathlib.Analysis.InnerProductSpace.Basic
import Mathlib.Analysis.SpecialFunctions.Complex.Log
import Mathlib.Analysis.SpecialFunctions.Trigonometric.Bounds
import Mathlib.Analysis.SpecialFunctions.Trigonometric.DerivHyp
import Mathlib.Analysis.SpecialFunctions.Trigonometric.Inverse

/-!
# Quantum State Fidelity and Log-Space vs. Linear-Space Infinity Norm

This file formalizes **Claim 1** and **Claim 2** of Sharir, Shashua & Carleo (2022),
*Neural tensor contractions and the expressive power of deep neural quantum states*
(`arXiv:2103.10293`, Phys. Rev. B 106, 205136).

## Main definitions and results

1. **Quantum state fidelity** (`innerProd`, `normSq`, `fidelity`):
   Unnormalized inner product, squared `ℓ²` norm, and fidelity
   `F(ψ, φ) = |⟨ψ | φ⟩|² / (‖ψ‖₂² ‖φ‖₂²)` on any finite configuration space `α`, together with
   nonnegativity (`fidelity_nonneg`), Cauchy–Schwarz bound (`fidelity_le_one`), symmetry
   (`fidelity_comm`), self-fidelity (`fidelity_self`), and nonzero complex scale invariance
   (`fidelity_scale_invariant`).

2. **Claim 1 — Log-domain `ℓ∞` closeness implies high fidelity**:
   For log-polar wavefunctions `ψ s = exp (a s + i b s)` and `φ s = exp (c s + i d s)`
   (or nonvanishing wavefunctions via `Complex.log`) satisfying
   `‖(c s + i d s) - (a s + i b s)‖ ≤ ε` uniformly over `s : α`:
   - `Real.cos ε ^ 2 ≤ fidelity ψ φ` for `0 ≤ ε ≤ π / 2`
     (`exp_log_inf_norm_fidelity_ge_cos_sq`, `log_inf_norm_fidelity_ge_cos_sq`,
     `complex_log_inf_norm_fidelity_ge_cos_sq`);
   - `1 - ε ^ 2 ≤ fidelity ψ φ` for all `0 ≤ ε`
     (`exp_log_inf_norm_fidelity_ge`, `log_inf_norm_fidelity_ge`,
     `complex_log_inf_norm_fidelity_ge`).

   *Proof note*: Appendix C.1 of Sharir–Shashua–Carleo bounds `|⟨ψ | φ⟩|` below by
   `‖ψ‖₂² e^{-ε} cos ε` and `‖φ‖₂²` above by `‖ψ‖₂² e^{2ε}`, which divides to `e^{-4ε} cos² ε`
   rather than `cos² ε`. Indeed, under the weaker separate box bounds `|c s - a s| ≤ ε` and
   `|d s - b s| ≤ ε`, the sharp lower bound is `cos² ε / cosh² ε` (`log_box_fidelity_ge`), which
   is strictly smaller than `1 - ε²`. Under the true complex `ℓ∞` bound
   `‖(c s + i d s) - (a s + i b s)‖ ≤ ε`, however, the sharp disk inequality
   `cosh x * cos ε ≤ cos y` for `x² + y² ≤ ε² ≤ (π / 2)²` (`cosh_mul_cos_le_cos`) paired with
   AM–GM yields the exact claimed bounds `cos² ε` and `1 - ε²`.

3. **Claim 2 — Linear-domain `ℓ∞` closeness does not control fidelity**:
   - The Appendix C.2 witness (`badFidelityPsi`, `badFidelityPhi`) on `Fin N → Fin 2` satisfies
     `‖ψ s - φ s‖ = ε` for every configuration `s` (`badFidelity_inf_norm`) and exact fidelity
     `(1 - ε)² / ((1 - ε)² + (2^N - 1) ε²)` (`badFidelity_exact`, `badFidelity_exact_expanded`),
     yielding exponential decay `≤ (1 - ε)² / ((2^N - 1) ε²)` (`badFidelity_le_inv_exp`,
     `linear_inf_norm_bad_fidelity`), `≤ (1 - ε)² / (2^N ε²)` for `ε ≤ 1 / 2`
     (`badFidelity_le_of_le_half`), exact value `2^{-N}` at `ε = 1 / 2` (`badFidelity_half_eq`),
     and `< 2^{-N}` for `1 / 2 < ε < 1` (`badFidelity_lt_inv_two_pow_of_half_lt`).
   - An orthogonal uniform-superposition witness (`linear_inf_norm_zero_fidelity`) shows that
     whenever `4 < 2^N ε²` (`1 ≤ N`, `0 < ε`), there exist normalized wavefunctions `ψ, φ` with
     strict `‖ψ s - φ s‖ < ε` everywhere and `fidelity ψ φ = 0 < 2^{-N}`.
-/

open scoped BigOperators

namespace RigorousNN
namespace NTC

/-! ## 1. Quantum State Fidelity -/

section Fidelity

variable {α : Type*} [Fintype α]

/-- Unnormalized Hermitian inner product `⟨ψ | φ⟩ = ∑ s, conj(ψ s) * φ s` on a finite
configuration space `α`. -/
def innerProd (ψ φ : α → ℂ) : ℂ :=
  ∑ s : α, starRingEnd ℂ (ψ s) * φ s

/-- Squared `ℓ²` norm `∑ s, ‖ψ s‖²` of a wavefunction on a finite configuration space `α`. -/
noncomputable def normSq (ψ : α → ℂ) : ℝ :=
  ∑ s : α, ‖ψ s‖ ^ 2

/-- Quantum state fidelity `F(ψ, φ) = |⟨ψ | φ⟩|² / (‖ψ‖₂² ‖φ‖₂²)` between two wavefunctions on a
finite configuration space `α`. -/
noncomputable def fidelity (ψ φ : α → ℂ) : ℝ :=
  ‖innerProd ψ φ‖ ^ 2 / (normSq ψ * normSq φ)

/-- The squared `ℓ²` norm of any wavefunction is nonnegative. -/
lemma normSq_nonneg (ψ : α → ℂ) : 0 ≤ normSq ψ :=
  Finset.sum_nonneg fun _ _ => sq_nonneg _

/-- The inner product of a wavefunction with itself equals its squared `ℓ²` norm. -/
lemma innerProd_self (ψ : α → ℂ) : innerProd ψ ψ = (normSq ψ : ℂ) := by
  unfold innerProd normSq
  rw [Complex.ofReal_sum]
  refine Finset.sum_congr rfl fun s _ => ?_
  rw [Complex.conj_mul']
  push_cast
  rfl

/-- Conjugate symmetry of the Hermitian inner product: `conj ⟨ψ | φ⟩ = ⟨φ | ψ⟩`. -/
lemma innerProd_conj_symm (ψ φ : α → ℂ) :
    starRingEnd ℂ (innerProd ψ φ) = innerProd φ ψ := by
  unfold innerProd
  rw [map_sum]
  refine Finset.sum_congr rfl fun s _ => ?_
  rw [map_mul, RingHomCompTriple.comp_apply, RingHom.id_apply, mul_comm]

/-- Cauchy–Schwarz inequality on `α → ℂ`: `‖⟨ψ | φ⟩‖² ≤ ‖ψ‖₂² ‖φ‖₂²`. -/
theorem norm_innerProd_sq_le (ψ φ : α → ℂ) :
    ‖innerProd ψ φ‖ ^ 2 ≤ normSq ψ * normSq φ := by
  have h1 : ‖innerProd ψ φ‖ ≤ ∑ s : α, ‖ψ s‖ * ‖φ s‖ := by
    calc
      ‖innerProd ψ φ‖ ≤ ∑ s : α, ‖starRingEnd ℂ (ψ s) * φ s‖ := norm_sum_le _ _
      _ = ∑ s : α, ‖ψ s‖ * ‖φ s‖ := by
        refine Finset.sum_congr rfl fun s _ => ?_
        rw [norm_mul, Complex.norm_conj]
  have h2 : ‖innerProd ψ φ‖ ^ 2 ≤ (∑ s : α, ‖ψ s‖ * ‖φ s‖) ^ 2 :=
    pow_le_pow_left₀ (norm_nonneg _) h1 2
  exact h2.trans
    (Finset.sum_mul_sq_le_sq_mul_sq Finset.univ (fun s => ‖ψ s‖) (fun s => ‖φ s‖))

/-- Quantum state fidelity is always nonnegative. -/
lemma fidelity_nonneg (ψ φ : α → ℂ) : 0 ≤ fidelity ψ φ :=
  div_nonneg (sq_nonneg _) (mul_nonneg (normSq_nonneg ψ) (normSq_nonneg φ))

/-- Quantum state fidelity is always at most `1` (by Cauchy–Schwarz). -/
theorem fidelity_le_one (ψ φ : α → ℂ) : fidelity ψ φ ≤ 1 := by
  unfold fidelity
  have hden : 0 ≤ normSq ψ * normSq φ := mul_nonneg (normSq_nonneg ψ) (normSq_nonneg φ)
  rcases hden.eq_or_lt with h0 | hpos
  · rw [← h0, div_zero]
    exact zero_le_one
  · exact (div_le_one hpos).mpr (norm_innerProd_sq_le ψ φ)

/-- Quantum state fidelity is symmetric in its two arguments. -/
lemma fidelity_comm (ψ φ : α → ℂ) : fidelity ψ φ = fidelity φ ψ := by
  unfold fidelity
  rw [← innerProd_conj_symm ψ φ, Complex.norm_conj, mul_comm (normSq ψ)]

/-- Every nonzero wavefunction has fidelity `1` with itself. -/
theorem fidelity_self {ψ : α → ℂ} (hψ : 0 < normSq ψ) : fidelity ψ ψ = 1 := by
  unfold fidelity
  rw [innerProd_self, Complex.norm_real, Real.norm_of_nonneg hψ.le, sq,
    div_self (mul_pos hψ hψ).ne']

/-- Scaling the left wavefunction by a complex scalar pulls its conjugate out of `innerProd`. -/
lemma innerProd_scale_left (c : ℂ) (ψ φ : α → ℂ) :
    innerProd (fun s => c * ψ s) φ = starRingEnd ℂ c * innerProd ψ φ := by
  unfold innerProd
  rw [Finset.mul_sum]
  refine Finset.sum_congr rfl fun s _ => ?_
  rw [map_mul, mul_assoc]

/-- Scaling the right wavefunction by a complex scalar pulls it out of `innerProd`. -/
lemma innerProd_scale_right (c : ℂ) (ψ φ : α → ℂ) :
    innerProd ψ (fun s => c * φ s) = c * innerProd ψ φ := by
  unfold innerProd
  rw [Finset.mul_sum]
  refine Finset.sum_congr rfl fun s _ => ?_
  ring

/-- Scaling a wavefunction by `c : ℂ` multiplies its squared `ℓ²` norm by `‖c‖²`. -/
lemma normSq_scale (c : ℂ) (ψ : α → ℂ) :
    normSq (fun s => c * ψ s) = ‖c‖ ^ 2 * normSq ψ := by
  unfold normSq
  rw [Finset.mul_sum]
  refine Finset.sum_congr rfl fun s _ => ?_
  rw [norm_mul, mul_pow]

/-- Fidelity is invariant under scaling both wavefunctions by nonzero complex constants. -/
theorem fidelity_scale_invariant {ψ φ : α → ℂ} {c₁ c₂ : ℂ} (hc₁ : c₁ ≠ 0) (hc₂ : c₂ ≠ 0) :
    fidelity (fun s => c₁ * ψ s) (fun s => c₂ * φ s) = fidelity ψ φ := by
  unfold fidelity
  rw [innerProd_scale_left, innerProd_scale_right, normSq_scale, normSq_scale]
  have hnum :
      ‖starRingEnd ℂ c₁ * (c₂ * innerProd ψ φ)‖ ^ 2 =
        (‖c₁‖ ^ 2 * ‖c₂‖ ^ 2) * ‖innerProd ψ φ‖ ^ 2 := by
    rw [norm_mul, norm_mul, Complex.norm_conj, mul_pow, mul_pow]
    ring
  have hden :
      ‖c₁‖ ^ 2 * normSq ψ * (‖c₂‖ ^ 2 * normSq φ) =
        (‖c₁‖ ^ 2 * ‖c₂‖ ^ 2) * (normSq ψ * normSq φ) := by
    ring
  have hc : ‖c₁‖ ^ 2 * ‖c₂‖ ^ 2 ≠ 0 := by
    refine mul_ne_zero (pow_ne_zero 2 (norm_ne_zero_iff.mpr hc₁))
      (pow_ne_zero 2 (norm_ne_zero_iff.mpr hc₂))
  rw [hnum, hden, mul_div_mul_left _ _ hc]

/-- Fidelity is invariant under scaling the left wavefunction by a nonzero complex constant. -/
lemma fidelity_scale_left {ψ φ : α → ℂ} {c : ℂ} (hc : c ≠ 0) :
    fidelity (fun s => c * ψ s) φ = fidelity ψ φ := by
  simpa using fidelity_scale_invariant (ψ := ψ) (φ := φ) hc one_ne_zero

/-- Fidelity is invariant under scaling the right wavefunction by a nonzero complex constant. -/
lemma fidelity_scale_right {ψ φ : α → ℂ} {c : ℂ} (hc : c ≠ 0) :
    fidelity ψ (fun s => c * φ s) = fidelity ψ φ := by
  simpa using fidelity_scale_invariant (ψ := ψ) (φ := φ) one_ne_zero hc

end Fidelity

/-- **Normalized distance controls fidelity.** If the normalization of `ψ` is within `δ` of the
unit vector `Ω` up to a phase, then `1 - δ ^ 2 ≤ |⟨Ω, ψ⟩|² / ‖ψ‖²`: with `t = |⟨Ω, ψ⟩| / ‖ψ‖` the
squared distance is at least `2 - 2 t`, and `2 t - 1 ≤ t ^ 2`. -/
theorem one_sub_sq_le_norm_inner_sq_div {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℂ E]
    {Ω ψ : E} (hΩ : ‖Ω‖ = 1) (hψ : ψ ≠ 0) {θ δ : ℝ}
    (hdist : ‖((‖ψ‖⁻¹ : ℝ) : ℂ) • ψ - Complex.exp ((θ : ℂ) * Complex.I) • Ω‖ ≤ δ) :
    1 - δ ^ 2 ≤ ‖inner ℂ Ω ψ‖ ^ 2 / ‖ψ‖ ^ 2 := by
  have hpos : 0 < ‖ψ‖ := norm_pos_iff.mpr hψ
  have hc : ‖((‖ψ‖⁻¹ : ℝ) : ℂ)‖ = ‖ψ‖⁻¹ := by
    rw [Complex.norm_real, Real.norm_of_nonneg (inv_nonneg.mpr hpos.le)]
  have hphase : ‖Complex.exp ((θ : ℂ) * Complex.I)‖ = 1 := Complex.norm_exp_ofReal_mul_I θ
  have hre : RCLike.re (inner ℂ (((‖ψ‖⁻¹ : ℝ) : ℂ) • ψ)
      (Complex.exp ((θ : ℂ) * Complex.I) • Ω)) ≤ ‖inner ℂ Ω ψ‖ / ‖ψ‖ := by
    refine (RCLike.re_le_norm _).trans_eq ?_
    rw [inner_smul_left, inner_smul_right, norm_mul, norm_mul, RCLike.norm_conj, hc, hphase,
      one_mul, norm_inner_symm, inv_mul_eq_div]
  have hsq := pow_le_pow_left₀ (norm_nonneg _) hdist 2
  rw [@norm_sub_sq ℂ, norm_smul, norm_smul, hc, hphase, hΩ, inv_mul_cancel₀ hpos.ne'] at hsq
  rw [← div_pow]
  nlinarith [sq_nonneg (‖inner ℂ Ω ψ‖ / ‖ψ‖ - 1)]

/-! ## 2. Claim 1: Log-Domain Infinity Norm Implies High Fidelity -/

section ClaimOne

private lemma sinh_le_mul_cosh {u : ℝ} (hu : 0 ≤ u) :
    Real.sinh u ≤ u * Real.cosh u := by
  let f : ℝ → ℝ := fun t => t * Real.cosh t - Real.sinh t
  have hderiv : ∀ t, HasDerivAt f (t * Real.sinh t) t := fun t => by
    have h1 : HasDerivAt (fun x => x * Real.cosh x) (1 * Real.cosh t + t * Real.sinh t) t :=
      (hasDerivAt_id t).mul (Real.hasDerivAt_cosh t)
    have h2 : HasDerivAt Real.sinh (Real.cosh t) t := Real.hasDerivAt_sinh t
    convert h1.sub h2 using 1
    ring
  have hmono : MonotoneOn f (Set.Ici 0) := by
    refine monotoneOn_of_deriv_nonneg (convex_Ici 0) ?_ ?_ ?_
    · exact (continuous_iff_continuousAt.mpr fun t => (hderiv t).continuousAt).continuousOn
    · exact fun t _ => (hderiv t).differentiableAt.differentiableWithinAt
    · intro t ht
      rw [interior_Ici] at ht
      rw [(hderiv t).deriv]
      exact mul_nonneg ht.le (Real.sinh_nonneg_iff.mpr ht.le)
  have h0 : f 0 ≤ f u := hmono (Set.mem_Ici.mpr le_rfl) hu hu
  simp only [f, zero_mul, Real.sinh_zero, sub_self, sub_nonneg] at h0
  exact h0

private lemma mul_cos_le_sin {v : ℝ} (hv0 : 0 ≤ v) (hv : v ≤ Real.pi / 2) :
    v * Real.cos v ≤ Real.sin v := by
  let g : ℝ → ℝ := fun t => Real.sin t - t * Real.cos t
  have hderiv : ∀ t, HasDerivAt g (t * Real.sin t) t := fun t => by
    have h1 : HasDerivAt Real.sin (Real.cos t) t := Real.hasDerivAt_sin t
    have h2 : HasDerivAt (fun x => x * Real.cos x) (1 * Real.cos t + t * -Real.sin t) t :=
      (hasDerivAt_id t).mul (Real.hasDerivAt_cos t)
    convert h1.sub h2 using 1
    ring
  have hmono : MonotoneOn g (Set.Icc 0 (Real.pi / 2)) := by
    refine monotoneOn_of_deriv_nonneg (convex_Icc 0 (Real.pi / 2)) ?_ ?_ ?_
    · exact (continuous_iff_continuousAt.mpr fun t => (hderiv t).continuousAt).continuousOn
    · exact fun t _ => (hderiv t).differentiableAt.differentiableWithinAt
    · intro t ht
      rw [interior_Icc] at ht
      rw [(hderiv t).deriv]
      exact mul_nonneg ht.1.le (Real.sin_nonneg_of_nonneg_of_le_pi ht.1.le (by linarith [ht.2]))
  have h0 : g 0 ≤ g v := hmono ⟨le_rfl, by linarith [Real.pi_pos]⟩ ⟨hv0, hv⟩ hv0
  simp only [g, Real.sin_zero, zero_mul, sub_self, sub_nonneg] at h0
  exact h0

private lemma cosh_mul_cos_le_cos_arc {ε θ : ℝ} (hε0 : 0 ≤ ε) (hε : ε ≤ Real.pi / 2)
    (hθ0 : 0 ≤ θ) (hθ : θ ≤ Real.pi / 2) :
    Real.cosh (ε * Real.cos θ) * Real.cos ε ≤ Real.cos (ε * Real.sin θ) := by
  let Φ : ℝ → ℝ := fun t => Real.cos (ε * Real.sin t) / Real.cosh (ε * Real.cos t)
  have hderiv : ∀ t, HasDerivAt Φ
      ((ε * Real.sin t * Real.cos (ε * Real.sin t) * Real.sinh (ε * Real.cos t) -
        ε * Real.cos t * Real.sin (ε * Real.sin t) * Real.cosh (ε * Real.cos t)) /
        Real.cosh (ε * Real.cos t) ^ 2) t := fun t => by
    have hnum : HasDerivAt (fun s => Real.cos (ε * Real.sin s))
        (-Real.sin (ε * Real.sin t) * (ε * Real.cos t)) t :=
      ((Real.hasDerivAt_sin t).const_mul ε).cos
    have hden : HasDerivAt (fun s => Real.cosh (ε * Real.cos s))
        (Real.sinh (ε * Real.cos t) * (ε * -Real.sin t)) t :=
      ((Real.hasDerivAt_cos t).const_mul ε).cosh
    convert hnum.div hden (Real.cosh_pos _).ne' using 1
    ring
  have hanti : AntitoneOn Φ (Set.Icc 0 (Real.pi / 2)) := by
    refine antitoneOn_of_deriv_nonpos (convex_Icc 0 (Real.pi / 2)) ?_ ?_ ?_
    · exact (continuous_iff_continuousAt.mpr fun t => (hderiv t).continuousAt).continuousOn
    · exact fun t _ => (hderiv t).differentiableAt.differentiableWithinAt
    · intro t ht
      rw [interior_Icc] at ht
      rw [(hderiv t).deriv]
      refine div_nonpos_of_nonpos_of_nonneg ?_ (sq_nonneg _)
      have hcos_t : 0 ≤ Real.cos t :=
        Real.cos_nonneg_of_mem_Icc ⟨by linarith [ht.1, Real.pi_pos], ht.2.le⟩
      have hsin_t : 0 ≤ Real.sin t :=
        Real.sin_nonneg_of_nonneg_of_le_pi ht.1.le (by linarith [ht.2])
      have hu : 0 ≤ ε * Real.cos t := mul_nonneg hε0 hcos_t
      have hv0 : 0 ≤ ε * Real.sin t := mul_nonneg hε0 hsin_t
      have hv : ε * Real.sin t ≤ Real.pi / 2 :=
        (mul_le_of_le_one_right hε0 (Real.sin_le_one t)).trans hε
      have h1 : Real.sinh (ε * Real.cos t) ≤ ε * Real.cos t * Real.cosh (ε * Real.cos t) :=
        sinh_le_mul_cosh hu
      have h2 : ε * Real.sin t * Real.cos (ε * Real.sin t) ≤ Real.sin (ε * Real.sin t) :=
        mul_cos_le_sin hv0 hv
      have hprod :
          ε * Real.sin t * Real.cos (ε * Real.sin t) * Real.sinh (ε * Real.cos t) ≤
            Real.sin (ε * Real.sin t) * (ε * Real.cos t * Real.cosh (ε * Real.cos t)) :=
        mul_le_mul h2 h1 (Real.sinh_nonneg_iff.mpr hu)
          (Real.sin_nonneg_of_nonneg_of_le_pi hv0 (by linarith [hv]))
      linarith
  have hle : Φ (Real.pi / 2) ≤ Φ θ :=
    hanti ⟨hθ0, hθ⟩ ⟨by linarith [Real.pi_pos], le_rfl⟩ hθ
  have hpi2 : Φ (Real.pi / 2) = Real.cos ε := by
    simp [Φ]
  rw [hpi2, le_div_iff₀ (Real.cosh_pos _)] at hle
  linarith

/-- Sharp disk inequality relating `cosh` and `cos`: for `0 ≤ ε ≤ π / 2` and `x² + y² ≤ ε²`,
`cosh x * cos ε ≤ cos y`. Equality holds at `(x, y) = (0, ±ε)`. -/
lemma cosh_mul_cos_le_cos {x y ε : ℝ} (hε0 : 0 ≤ ε) (hε : ε ≤ Real.pi / 2)
    (hxy : x ^ 2 + y ^ 2 ≤ ε ^ 2) :
    Real.cosh x * Real.cos ε ≤ Real.cos y := by
  rcases hε0.eq_or_lt with rfl | hεpos
  · have hx : x = 0 := by nlinarith
    have hy : y = 0 := by nlinarith
    simp [hx, hy]
  · have hy_le : |y| ≤ ε := by
      have hsq : |y| ^ 2 ≤ ε ^ 2 := by
        rw [sq_abs]
        nlinarith [sq_nonneg x]
      exact le_of_sq_le_sq hsq hεpos.le
    have hdiv0 : 0 ≤ |y| / ε := div_nonneg (abs_nonneg y) hεpos.le
    have hdiv1 : |y| / ε ≤ 1 := (div_le_one hεpos).mpr hy_le
    let θ : ℝ := Real.arcsin (|y| / ε)
    have hθ0 : 0 ≤ θ := Real.arcsin_nonneg.mpr hdiv0
    have hθ : θ ≤ Real.pi / 2 := Real.arcsin_le_pi_div_two _
    have hsin : ε * Real.sin θ = |y| := by
      rw [Real.sin_arcsin (by linarith) hdiv1]
      exact mul_div_cancel₀ _ hεpos.ne'
    have hcos_nonneg : 0 ≤ Real.cos θ :=
      Real.cos_nonneg_of_mem_Icc ⟨by linarith [hθ0, Real.pi_pos], hθ⟩
    have hx_le : |x| ≤ ε * Real.cos θ := by
      have hsq : |x| ^ 2 ≤ (ε * Real.cos θ) ^ 2 := by
        rw [sq_abs]
        have hpyth : (ε * Real.cos θ) ^ 2 + (ε * Real.sin θ) ^ 2 = ε ^ 2 := by
          have := Real.sin_sq_add_cos_sq θ
          nlinarith
        rw [hsin, sq_abs] at hpyth
        linarith
      exact le_of_sq_le_sq hsq (mul_nonneg hεpos.le hcos_nonneg)
    have hcosh_le : Real.cosh x ≤ Real.cosh (ε * Real.cos θ) := by
      rw [Real.cosh_le_cosh, abs_of_nonneg (mul_nonneg hεpos.le hcos_nonneg)]
      exact hx_le
    have hcos_ε : 0 ≤ Real.cos ε :=
      Real.cos_nonneg_of_mem_Icc ⟨by linarith [hεpos, Real.pi_pos], hε⟩
    calc
      Real.cosh x * Real.cos ε ≤ Real.cosh (ε * Real.cos θ) * Real.cos ε :=
        mul_le_mul_of_nonneg_right hcosh_le hcos_ε
      _ ≤ Real.cos (ε * Real.sin θ) := cosh_mul_cos_le_cos_arc hεpos.le hε hθ0 hθ
      _ = Real.cos y := by rw [hsin, Real.cos_abs]

/-- Elementary quadratic lower bound `1 - ε² ≤ cos² ε` for all real `ε`. -/
lemma one_sub_sq_le_cos_sq (ε : ℝ) : 1 - ε ^ 2 ≤ Real.cos ε ^ 2 := by
  linarith [Real.sin_sq_le_sq (x := ε), Real.sin_sq_add_cos_sq ε]

variable {α : Type*} [Fintype α]

/-- Any exponential wavefunction on a nonempty finite configuration space has positive squared
`ℓ²` norm. -/
lemma normSq_exp_pos [Nonempty α] (u : α → ℂ) :
    0 < normSq (fun s => Complex.exp (u s)) := by
  obtain ⟨s₀⟩ := ‹Nonempty α›
  have h0 : 0 < ‖Complex.exp (u s₀)‖ ^ 2 := by
    rw [Complex.norm_exp]
    exact sq_pos_of_pos (Real.exp_pos _)
  exact lt_of_lt_of_le h0
    (Finset.single_le_sum (fun s _ => sq_nonneg (‖Complex.exp (u s)‖)) (Finset.mem_univ s₀))

private lemma re_star_exp_mul_exp (u v : ℂ) :
    (starRingEnd ℂ (Complex.exp u) * Complex.exp v).re =
      Real.exp (u.re + v.re) * Real.cos (v.im - u.im) := by
  rw [← Complex.exp_conj, ← Complex.exp_add, Complex.exp_re]
  simp [sub_eq_add_neg, add_comm]

private lemma norm_exp_sq_add (u v : ℂ) :
    ‖Complex.exp u‖ ^ 2 + ‖Complex.exp v‖ ^ 2 =
      2 * Real.exp (u.re + v.re) * Real.cosh (v.re - u.re) := by
  rw [Complex.norm_exp, Complex.norm_exp, Real.cosh_eq]
  rw [← Real.exp_nat_mul, ← Real.exp_nat_mul]
  have h1 : Real.exp (u.re + v.re) * Real.exp (v.re - u.re) = Real.exp (2 * v.re) := by
    rw [← Real.exp_add]
    congr 1
    ring
  have h2 : Real.exp (u.re + v.re) * Real.exp (-(v.re - u.re)) = Real.exp (2 * u.re) := by
    rw [← Real.exp_add]
    congr 1
    ring
  push_cast
  linarith

/-- Master pointwise-to-fidelity lower bound for exponential wavefunctions: if `0 ≤ c` satisfies
`c * cosh ((v s).re - (u s).re) ≤ cos ((v s).im - (u s).im)` for all `s`, then
`c² ≤ fidelity (exp ∘ u) (exp ∘ v)`. -/
theorem exp_fidelity_ge_sq_of_pointwise [Nonempty α] {u v : α → ℂ} {c : ℝ}
    (hc : 0 ≤ c)
    (hpt : ∀ s : α, c * Real.cosh ((v s).re - (u s).re) ≤ Real.cos ((v s).im - (u s).im)) :
    c ^ 2 ≤ fidelity (fun s => Complex.exp (u s)) (fun s => Complex.exp (v s)) := by
  let ψ : α → ℂ := fun s => Complex.exp (u s)
  let φ : α → ℂ := fun s => Complex.exp (v s)
  have hre : c * (normSq ψ + normSq φ) ≤ 2 * (innerProd ψ φ).re := by
    have hsum :
        c * (normSq ψ + normSq φ) =
          ∑ s : α, 2 * Real.exp ((u s).re + (v s).re) *
            (c * Real.cosh ((v s).re - (u s).re)) := by
      unfold normSq
      rw [← Finset.sum_add_distrib, Finset.mul_sum]
      refine Finset.sum_congr rfl fun s _ => ?_
      change c * (‖Complex.exp (u s)‖ ^ 2 + ‖Complex.exp (v s)‖ ^ 2) = _
      rw [norm_exp_sq_add]
      ring
    have hrhs :
        2 * (innerProd ψ φ).re =
          ∑ s : α, 2 * Real.exp ((u s).re + (v s).re) * Real.cos ((v s).im - (u s).im) := by
      unfold innerProd
      rw [Complex.re_sum, Finset.mul_sum]
      refine Finset.sum_congr rfl fun s _ => ?_
      change 2 * (starRingEnd ℂ (Complex.exp (u s)) * Complex.exp (v s)).re = _
      rw [re_star_exp_mul_exp]
      ring
    rw [hsum, hrhs]
    refine Finset.sum_le_sum fun s _ => ?_
    exact mul_le_mul_of_nonneg_left (hpt s) (by positivity)
  have hre_nonneg : 0 ≤ c * (normSq ψ + normSq φ) :=
    mul_nonneg hc (add_nonneg (normSq_nonneg ψ) (normSq_nonneg φ))
  have hsq1 : (c * (normSq ψ + normSq φ)) ^ 2 ≤ (2 * (innerProd ψ φ).re) ^ 2 :=
    pow_le_pow_left₀ hre_nonneg hre 2
  have hre_le_norm : (innerProd ψ φ).re ^ 2 ≤ ‖innerProd ψ φ‖ ^ 2 := by
    have h := Complex.abs_re_le_norm (innerProd ψ φ)
    simpa [sq_abs] using pow_le_pow_left₀ (abs_nonneg _) h 2
  have hamgm : 4 * (normSq ψ * normSq φ) ≤ (normSq ψ + normSq φ) ^ 2 := by
    nlinarith [sq_nonneg (normSq ψ - normSq φ)]
  have hnum : c ^ 2 * (normSq ψ * normSq φ) ≤ ‖innerProd ψ φ‖ ^ 2 := by
    have h4 : 4 * (c ^ 2 * (normSq ψ * normSq φ)) ≤ 4 * ‖innerProd ψ φ‖ ^ 2 := by
      calc
        4 * (c ^ 2 * (normSq ψ * normSq φ)) = c ^ 2 * (4 * (normSq ψ * normSq φ)) := by ring
        _ ≤ c ^ 2 * (normSq ψ + normSq φ) ^ 2 := mul_le_mul_of_nonneg_left hamgm (sq_nonneg c)
        _ = (c * (normSq ψ + normSq φ)) ^ 2 := by ring
        _ ≤ (2 * (innerProd ψ φ).re) ^ 2 := hsq1
        _ = 4 * (innerProd ψ φ).re ^ 2 := by ring
        _ ≤ 4 * ‖innerProd ψ φ‖ ^ 2 := by linarith
    linarith
  have hden : 0 < normSq ψ * normSq φ := mul_pos (normSq_exp_pos u) (normSq_exp_pos v)
  exact (le_div_iff₀ hden).mpr hnum

/-- **Claim 1 (cosine form, exponential wavefunctions)**: if `‖v s - u s‖ ≤ ε ≤ π / 2` for all
`s : α`, then `cos² ε ≤ fidelity (exp ∘ u) (exp ∘ v)`. -/
theorem exp_log_inf_norm_fidelity_ge_cos_sq [Nonempty α] {u v : α → ℂ} {ε : ℝ}
    (hε0 : 0 ≤ ε) (hε : ε ≤ Real.pi / 2) (h : ∀ s : α, ‖v s - u s‖ ≤ ε) :
    Real.cos ε ^ 2 ≤ fidelity (fun s => Complex.exp (u s)) (fun s => Complex.exp (v s)) := by
  refine exp_fidelity_ge_sq_of_pointwise
    (Real.cos_nonneg_of_mem_Icc ⟨by linarith [hε0, Real.pi_pos], hε⟩) fun s => ?_
  have hxy : ((v s).re - (u s).re) ^ 2 + ((v s).im - (u s).im) ^ 2 ≤ ε ^ 2 := by
    have hsq : ‖v s - u s‖ ^ 2 ≤ ε ^ 2 := pow_le_pow_left₀ (norm_nonneg _) (h s) 2
    rw [← Complex.normSq_eq_norm_sq, Complex.normSq_apply] at hsq
    simpa [sq] using hsq
  simpa [mul_comm] using cosh_mul_cos_le_cos hε0 hε hxy

/-- **Claim 1 (`1 - ε²` form, exponential wavefunctions)**: if `‖v s - u s‖ ≤ ε` for all `s : α`
with `0 ≤ ε`, then `1 - ε² ≤ fidelity (exp ∘ u) (exp ∘ v)`. -/
theorem exp_log_inf_norm_fidelity_ge [Nonempty α] {u v : α → ℂ} {ε : ℝ}
    (hε0 : 0 ≤ ε) (h : ∀ s : α, ‖v s - u s‖ ≤ ε) :
    1 - ε ^ 2 ≤ fidelity (fun s => Complex.exp (u s)) (fun s => Complex.exp (v s)) := by
  rcases le_or_gt ε 1 with hε1 | hε1
  · have hεpi : ε ≤ Real.pi / 2 := by linarith [Real.two_le_pi]
    exact (one_sub_sq_le_cos_sq ε).trans (exp_log_inf_norm_fidelity_ge_cos_sq hε0 hεpi h)
  · have hneg : 1 - ε ^ 2 ≤ 0 := by nlinarith
    exact hneg.trans (fidelity_nonneg _ _)

/-- **Claim 1 (cosine form, log-polar coordinates)**: for `ψ s = exp (a s + i b s)` and
`φ s = exp (c s + i d s)`, uniform complex log-error `≤ ε ≤ π / 2` implies
`cos² ε ≤ fidelity ψ φ`. -/
theorem log_inf_norm_fidelity_ge_cos_sq [Nonempty α] {a b c d : α → ℝ} {ε : ℝ}
    (hε0 : 0 ≤ ε) (hε : ε ≤ Real.pi / 2)
    (h : ∀ s : α,
      ‖((c s : ℂ) + Complex.I * (d s : ℂ)) - ((a s : ℂ) + Complex.I * (b s : ℂ))‖ ≤ ε) :
    Real.cos ε ^ 2 ≤
      fidelity (fun s => Complex.exp ((a s : ℂ) + Complex.I * (b s : ℂ)))
        (fun s => Complex.exp ((c s : ℂ) + Complex.I * (d s : ℂ))) :=
  exp_log_inf_norm_fidelity_ge_cos_sq hε0 hε h

/-- **Claim 1 (`1 - ε²` form, log-polar coordinates)**: for `ψ s = exp (a s + i b s)` and
`φ s = exp (c s + i d s)`, uniform complex log-error `≤ ε` (for any `0 ≤ ε`) implies
`1 - ε² ≤ fidelity ψ φ`. -/
theorem log_inf_norm_fidelity_ge [Nonempty α] {a b c d : α → ℝ} {ε : ℝ}
    (hε0 : 0 ≤ ε)
    (h : ∀ s : α,
      ‖((c s : ℂ) + Complex.I * (d s : ℂ)) - ((a s : ℂ) + Complex.I * (b s : ℂ))‖ ≤ ε) :
    1 - ε ^ 2 ≤
      fidelity (fun s => Complex.exp ((a s : ℂ) + Complex.I * (b s : ℂ)))
        (fun s => Complex.exp ((c s : ℂ) + Complex.I * (d s : ℂ))) :=
  exp_log_inf_norm_fidelity_ge hε0 h

/-- **Claim 1 (cosine form, nonvanishing wavefunctions via `Complex.log`)**: if `ψ, φ` are
nowhere vanishing and `‖Complex.log (ψ s) - Complex.log (φ s)‖ ≤ ε ≤ π / 2` for all `s`, then
`cos² ε ≤ fidelity ψ φ`. -/
theorem complex_log_inf_norm_fidelity_ge_cos_sq [Nonempty α] {ψ φ : α → ℂ} {ε : ℝ}
    (hψ : ∀ s : α, ψ s ≠ 0) (hφ : ∀ s : α, φ s ≠ 0)
    (hε0 : 0 ≤ ε) (hε : ε ≤ Real.pi / 2)
    (h : ∀ s : α, ‖Complex.log (ψ s) - Complex.log (φ s)‖ ≤ ε) :
    Real.cos ε ^ 2 ≤ fidelity ψ φ := by
  have hψeq : (fun s => Complex.exp (Complex.log (ψ s))) = ψ :=
    funext fun s => Complex.exp_log (hψ s)
  have hφeq : (fun s => Complex.exp (Complex.log (φ s))) = φ :=
    funext fun s => Complex.exp_log (hφ s)
  have h' : ∀ s : α, ‖Complex.log (φ s) - Complex.log (ψ s)‖ ≤ ε := fun s => by
    rw [norm_sub_rev]
    exact h s
  simpa [hψeq, hφeq] using exp_log_inf_norm_fidelity_ge_cos_sq hε0 hε h'

/-- **Claim 1 (`1 - ε²` form, nonvanishing wavefunctions via `Complex.log`)**: if `ψ, φ` are
nowhere vanishing and `‖Complex.log (ψ s) - Complex.log (φ s)‖ ≤ ε` for all `s` with `0 ≤ ε`,
then `1 - ε² ≤ fidelity ψ φ`. -/
theorem complex_log_inf_norm_fidelity_ge [Nonempty α] {ψ φ : α → ℂ} {ε : ℝ}
    (hψ : ∀ s : α, ψ s ≠ 0) (hφ : ∀ s : α, φ s ≠ 0)
    (hε0 : 0 ≤ ε) (h : ∀ s : α, ‖Complex.log (ψ s) - Complex.log (φ s)‖ ≤ ε) :
    1 - ε ^ 2 ≤ fidelity ψ φ := by
  have hψeq : (fun s => Complex.exp (Complex.log (ψ s))) = ψ :=
    funext fun s => Complex.exp_log (hψ s)
  have hφeq : (fun s => Complex.exp (Complex.log (φ s))) = φ :=
    funext fun s => Complex.exp_log (hφ s)
  have h' : ∀ s : α, ‖Complex.log (φ s) - Complex.log (ψ s)‖ ≤ ε := fun s => by
    rw [norm_sub_rev]
    exact h s
  simpa [hψeq, hφeq] using exp_log_inf_norm_fidelity_ge hε0 h'

/-- Sharp fidelity lower bound under separate log-amplitude and phase infinity-norm errors:
if `|c s - a s| ≤ ε₁` and `|d s - b s| ≤ ε₂ ≤ π / 2` for all `s`, then
`cos² ε₂ / cosh² ε₁ ≤ fidelity ψ φ`. -/
theorem log_box_fidelity_ge [Nonempty α] {a b c d : α → ℝ} {ε₁ ε₂ : ℝ}
    (hε₁ : 0 ≤ ε₁) (hε₂0 : 0 ≤ ε₂) (hε₂ : ε₂ ≤ Real.pi / 2)
    (h : ∀ s : α, |c s - a s| ≤ ε₁ ∧ |d s - b s| ≤ ε₂) :
    Real.cos ε₂ ^ 2 / Real.cosh ε₁ ^ 2 ≤
      fidelity (fun s => Complex.exp ((a s : ℂ) + Complex.I * (b s : ℂ)))
        (fun s => Complex.exp ((c s : ℂ) + Complex.I * (d s : ℂ))) := by
  have hcos_nonneg : 0 ≤ Real.cos ε₂ :=
    Real.cos_nonneg_of_mem_Icc ⟨by linarith [hε₂0, Real.pi_pos], hε₂⟩
  have hbound :=
    exp_fidelity_ge_sq_of_pointwise
      (u := fun s => (a s : ℂ) + Complex.I * (b s : ℂ))
      (v := fun s => (c s : ℂ) + Complex.I * (d s : ℂ))
      (c := Real.cos ε₂ / Real.cosh ε₁)
      (div_nonneg hcos_nonneg (Real.cosh_pos ε₁).le) fun s => by
        simp only [Complex.add_re, Complex.ofReal_re, Complex.mul_re, Complex.I_re,
          zero_mul, Complex.I_im, Complex.ofReal_im, mul_zero, sub_zero, add_zero,
          Complex.add_im, Complex.mul_im, one_mul, zero_add]
        have hcosh : Real.cosh (c s - a s) ≤ Real.cosh ε₁ := by
          rw [Real.cosh_le_cosh, abs_of_nonneg hε₁]
          exact (h s).1
        have hcos : Real.cos ε₂ ≤ Real.cos (d s - b s) := by
          rw [← Real.cos_abs (d s - b s)]
          exact Real.cos_le_cos_of_nonneg_of_le_pi (abs_nonneg _)
            (by linarith [Real.pi_pos]) (h s).2
        have h1 :
            Real.cos ε₂ / Real.cosh ε₁ * Real.cosh (c s - a s) ≤ Real.cos ε₂ := by
          rw [div_mul_eq_mul_div, div_le_iff₀ (Real.cosh_pos ε₁)]
          exact mul_le_mul_of_nonneg_left hcosh hcos_nonneg
        exact h1.trans hcos
  simpa [div_pow] using hbound

/-- Under separate coordinate bounds `|c s - a s| ≤ ε` and `|d s - b s| ≤ ε` with `0 ≤ ε`,
the complex log-error is at most `√2 ε`, yielding `1 - 2 ε² ≤ fidelity ψ φ`. -/
theorem log_box_fidelity_ge_one_sub_two_sq [Nonempty α] {a b c d : α → ℝ} {ε : ℝ}
    (hε0 : 0 ≤ ε) (h : ∀ s : α, |c s - a s| ≤ ε ∧ |d s - b s| ≤ ε) :
    1 - 2 * ε ^ 2 ≤
      fidelity (fun s => Complex.exp ((a s : ℂ) + Complex.I * (b s : ℂ)))
        (fun s => Complex.exp ((c s : ℂ) + Complex.I * (d s : ℂ))) := by
  have hnorm : ∀ s : α,
      ‖((c s : ℂ) + Complex.I * (d s : ℂ)) - ((a s : ℂ) + Complex.I * (b s : ℂ))‖ ≤
        Real.sqrt 2 * ε := fun s => by
    have hsq :
        ‖((c s : ℂ) + Complex.I * (d s : ℂ)) - ((a s : ℂ) + Complex.I * (b s : ℂ))‖ ^ 2 ≤
          (Real.sqrt 2 * ε) ^ 2 := by
      rw [← Complex.normSq_eq_norm_sq, Complex.normSq_apply, mul_pow,
        Real.sq_sqrt (by norm_num : (0 : ℝ) ≤ 2)]
      simp only [Complex.sub_re, Complex.add_re, Complex.ofReal_re, Complex.mul_re,
        Complex.I_re, zero_mul, Complex.I_im, Complex.ofReal_im, mul_zero, sub_zero, add_zero,
        Complex.sub_im, Complex.add_im, Complex.mul_im, one_mul, zero_add]
      have h1 : (c s - a s) ^ 2 ≤ ε ^ 2 := by
        simpa [sq_abs] using pow_le_pow_left₀ (abs_nonneg _) (h s).1 2
      have h2 : (d s - b s) ^ 2 ≤ ε ^ 2 := by
        simpa [sq_abs] using pow_le_pow_left₀ (abs_nonneg _) (h s).2 2
      nlinarith
    exact le_of_sq_le_sq hsq (mul_nonneg (Real.sqrt_nonneg 2) hε0)
  have hfid := log_inf_norm_fidelity_ge (mul_nonneg (Real.sqrt_nonneg 2) hε0) hnorm
  rw [mul_pow, Real.sq_sqrt (by norm_num : (0 : ℝ) ≤ 2)] at hfid
  exact hfid

end ClaimOne

/-! ## 3. Claim 2: Linear-Domain Infinity Norm Does Not Control Fidelity -/

section ClaimTwo

/-- Basis-state witness `ψ` from Appendix C.2 of Sharir–Shashua–Carleo: `1` at the all-zero
configuration and `0` elsewhere. -/
def badFidelityPsi (N : ℕ) : (Fin N → Fin 2) → ℂ :=
  fun s => if s = 0 then (1 : ℂ) else 0

/-- Perturbed witness `φ` from Appendix C.2 of Sharir–Shashua–Carleo: `1 - ε` at the all-zero
configuration and `ε` elsewhere. -/
def badFidelityPhi (N : ℕ) (ε : ℝ) : (Fin N → Fin 2) → ℂ :=
  fun s => if s = 0 then ((1 - ε : ℝ) : ℂ) else (ε : ℂ)

/-- The basis-state witness `badFidelityPsi N` is normalized (`normSq = 1`). -/
lemma badFidelityPsi_normSq (N : ℕ) : normSq (badFidelityPsi N) = 1 := by
  unfold normSq badFidelityPsi
  rw [Finset.sum_eq_single (0 : Fin N → Fin 2)]
  · simp
  · intro s _ hs
    simp [hs]
  · intro h
    exact absurd (Finset.mem_univ _) h

/-- Exact squared `ℓ²` norm of `badFidelityPhi N ε`. -/
lemma badFidelityPhi_normSq (N : ℕ) (ε : ℝ) :
    normSq (badFidelityPhi N ε) = (1 - ε) ^ 2 + ((2 ^ N - 1 : ℕ) : ℝ) * ε ^ 2 := by
  unfold normSq badFidelityPhi
  rw [← Finset.add_sum_erase _ _ (Finset.mem_univ (0 : Fin N → Fin 2))]
  have h0 : ‖if (0 : Fin N → Fin 2) = 0 then ((1 - ε : ℝ) : ℂ) else (ε : ℂ)‖ ^ 2 =
      (1 - ε) ^ 2 := by
    simp only [↓reduceIte, Complex.norm_real, Real.norm_eq_abs, sq_abs]
  have hrest :
      ∑ s ∈ Finset.univ.erase (0 : Fin N → Fin 2),
          ‖if s = 0 then ((1 - ε : ℝ) : ℂ) else (ε : ℂ)‖ ^ 2 =
        ((2 ^ N - 1 : ℕ) : ℝ) * ε ^ 2 := by
    have hcongr :
        ∑ s ∈ Finset.univ.erase (0 : Fin N → Fin 2),
            ‖if s = 0 then ((1 - ε : ℝ) : ℂ) else (ε : ℂ)‖ ^ 2 =
          ∑ _s ∈ Finset.univ.erase (0 : Fin N → Fin 2), ε ^ 2 := by
      refine Finset.sum_congr rfl fun s hs => ?_
      have hne : s ≠ 0 := (Finset.mem_erase.mp hs).1
      simp [hne, Complex.norm_real, sq_abs]
    rw [hcongr, Finset.sum_const, nsmul_eq_mul,
      Finset.card_erase_of_mem (Finset.mem_univ _), Finset.card_univ, Fintype.card_pi_const,
      Fintype.card_fin]
  rw [h0, hrest]

/-- Exact inner product between `badFidelityPsi N` and `badFidelityPhi N ε`. -/
lemma badFidelity_innerProd (N : ℕ) (ε : ℝ) :
    innerProd (badFidelityPsi N) (badFidelityPhi N ε) = ((1 - ε : ℝ) : ℂ) := by
  unfold innerProd badFidelityPsi badFidelityPhi
  rw [Finset.sum_eq_single (0 : Fin N → Fin 2)]
  · simp
  · intro s _ hs
    simp [hs]
  · intro h
    exact absurd (Finset.mem_univ _) h

/-- For every configuration `s`, the pointwise amplitude error of the Appendix C.2 witness equals
`ε` (for `0 ≤ ε`). -/
lemma badFidelity_inf_norm (N : ℕ) {ε : ℝ} (hε : 0 ≤ ε) (s : Fin N → Fin 2) :
    ‖badFidelityPsi N s - badFidelityPhi N ε s‖ = ε := by
  unfold badFidelityPsi badFidelityPhi
  by_cases hs : s = 0
  · simp only [hs, ↓reduceIte]
    have hsub : (1 : ℂ) - ((1 - ε : ℝ) : ℂ) = (ε : ℂ) := by push_cast; ring
    rw [hsub, Complex.norm_real, Real.norm_of_nonneg hε]
  · simp only [hs, ↓reduceIte, zero_sub, norm_neg, Complex.norm_real, Real.norm_of_nonneg hε]

/-- Exact closed-form fidelity of the Appendix C.2 witness:
`F(ψ, φ) = (1 - ε)² / ((1 - ε)² + (2^N - 1) ε²)`. -/
theorem badFidelity_exact (N : ℕ) (ε : ℝ) :
    fidelity (badFidelityPsi N) (badFidelityPhi N ε) =
      (1 - ε) ^ 2 / ((1 - ε) ^ 2 + ((2 ^ N - 1 : ℕ) : ℝ) * ε ^ 2) := by
  unfold fidelity
  rw [badFidelity_innerProd, badFidelityPsi_normSq, badFidelityPhi_normSq, one_mul,
    Complex.norm_real, Real.norm_eq_abs, sq_abs]

/-- Expanded closed-form fidelity matching Appendix C.2 of Sharir–Shashua–Carleo verbatim:
`F(ψ, φ) = (1 - 2 ε + ε²) / (1 - 2 ε + 2^N ε²)`. -/
theorem badFidelity_exact_expanded (N : ℕ) (ε : ℝ) :
    fidelity (badFidelityPsi N) (badFidelityPhi N ε) =
      (1 - 2 * ε + ε ^ 2) / (1 - 2 * ε + (2 : ℝ) ^ N * ε ^ 2) := by
  rw [badFidelity_exact]
  have h1 : (1 : ℕ) ≤ 2 ^ N := Nat.one_le_two_pow
  rw [Nat.cast_sub h1, Nat.cast_pow, Nat.cast_ofNat, Nat.cast_one]
  congr 1 <;> ring

/-- Exponential decay bound for the Appendix C.2 witness for any `N ≥ 1` and `0 < ε`:
`F(ψ, φ) ≤ (1 - ε)² / ((2^N - 1) ε²)`. -/
theorem badFidelity_le_inv_exp {N : ℕ} (hN : 1 ≤ N) {ε : ℝ} (hε0 : 0 < ε) :
    fidelity (badFidelityPsi N) (badFidelityPhi N ε) ≤
      (1 - ε) ^ 2 / (((2 : ℝ) ^ N - 1) * ε ^ 2) := by
  rw [badFidelity_exact]
  have h2N : (1 : ℝ) < (2 : ℝ) ^ N := by
    have : (2 : ℝ) ^ 1 ≤ (2 : ℝ) ^ N := pow_le_pow_right₀ (by norm_num) hN
    linarith
  have hcast : ((2 ^ N - 1 : ℕ) : ℝ) = (2 : ℝ) ^ N - 1 := by
    rw [Nat.cast_sub Nat.one_le_two_pow, Nat.cast_pow, Nat.cast_ofNat, Nat.cast_one]
  rw [hcast]
  have hpos : 0 < ((2 : ℝ) ^ N - 1) * ε ^ 2 := mul_pos (by linarith) (sq_pos_of_pos hε0)
  have hnum : 0 ≤ (1 - ε) ^ 2 := sq_nonneg _
  have hle : ((2 : ℝ) ^ N - 1) * ε ^ 2 ≤ (1 - ε) ^ 2 + ((2 : ℝ) ^ N - 1) * ε ^ 2 := by
    linarith
  exact div_le_div_of_nonneg_left hnum hpos hle

/-- Ratio form of the Appendix C.2 fidelity for `ε ∈ (0, 1)`:
`F(ψ, φ) = 1 / (1 + (2^N - 1) (ε / (1 - ε))²)`. -/
theorem badFidelity_ratio_form (N : ℕ) {ε : ℝ} (hε1 : ε < 1) :
    fidelity (badFidelityPsi N) (badFidelityPhi N ε) =
      1 / (1 + ((2 : ℝ) ^ N - 1) * (ε / (1 - ε)) ^ 2) := by
  rw [badFidelity_exact]
  have hcast : ((2 ^ N - 1 : ℕ) : ℝ) = (2 : ℝ) ^ N - 1 := by
    rw [Nat.cast_sub Nat.one_le_two_pow, Nat.cast_pow, Nat.cast_ofNat, Nat.cast_one]
  rw [hcast]
  have hne : (1 - ε) ^ 2 ≠ 0 := pow_ne_zero 2 (sub_ne_zero.mpr hε1.ne')
  have hden :
      (1 - ε) ^ 2 + ((2 : ℝ) ^ N - 1) * ε ^ 2 =
        (1 - ε) ^ 2 * (1 + ((2 : ℝ) ^ N - 1) * (ε / (1 - ε)) ^ 2) := by
    rw [div_pow]
    field_simp
  rw [hden, ← mul_one ((1 - ε) ^ 2), mul_assoc, mul_div_mul_left _ _ hne, one_mul]

/-- Clean `2^{-N}`-scaled bound for `0 < ε ≤ 1 / 2`:
`F(ψ, φ) ≤ (1 - ε)² / (2^N ε²)`. -/
theorem badFidelity_le_of_le_half (N : ℕ) {ε : ℝ} (hε0 : 0 < ε) (hε : ε ≤ 1 / 2) :
    fidelity (badFidelityPsi N) (badFidelityPhi N ε) ≤
      (1 - ε) ^ 2 / ((2 : ℝ) ^ N * ε ^ 2) := by
  rw [badFidelity_exact_expanded]
  have hpos : 0 < (2 : ℝ) ^ N * ε ^ 2 := mul_pos (by positivity) (sq_pos_of_pos hε0)
  have hle : (2 : ℝ) ^ N * ε ^ 2 ≤ 1 - 2 * ε + (2 : ℝ) ^ N * ε ^ 2 := by linarith
  have hnum : 1 - 2 * ε + ε ^ 2 = (1 - ε) ^ 2 := by ring
  rw [hnum]
  exact div_le_div_of_nonneg_left (sq_nonneg _) hpos hle

/-- At `ε = 1 / 2`, the Appendix C.2 witness achieves fidelity equal to `1 / 2^N` identically. -/
theorem badFidelity_half_eq (N : ℕ) :
    fidelity (badFidelityPsi N) (badFidelityPhi N (1 / 2)) = 1 / (2 : ℝ) ^ N := by
  rw [badFidelity_exact_expanded]
  have h2N : (2 : ℝ) ^ N ≠ 0 := by positivity
  field_simp
  ring

/-- For `1 / 2 < ε < 1` and `N ≥ 1`, the Appendix C.2 witness has fidelity strictly below
`1 / 2^N`. -/
theorem badFidelity_lt_inv_two_pow_of_half_lt {N : ℕ} (hN : 1 ≤ N) {ε : ℝ}
    (hε0 : 1 / 2 < ε) (hε1 : ε < 1) :
    fidelity (badFidelityPsi N) (badFidelityPhi N ε) < 1 / (2 : ℝ) ^ N := by
  rw [badFidelity_exact_expanded]
  have h2N : (1 : ℝ) < (2 : ℝ) ^ N := by
    have : (2 : ℝ) ^ 1 ≤ (2 : ℝ) ^ N := pow_le_pow_right₀ (by norm_num) hN
    linarith
  have hden : 0 < 1 - 2 * ε + (2 : ℝ) ^ N * ε ^ 2 := by
    have h1 : 1 - 2 * ε + ε ^ 2 = (1 - ε) ^ 2 := by ring
    nlinarith [sq_pos_of_pos (sub_pos.mpr hε1), sq_pos_of_pos (by linarith : 0 < ε)]
  rw [div_lt_div_iff₀ hden (by positivity)]
  nlinarith

/-- **Claim 2 (Appendix C.2 witness)**: for every `N ≥ 1` and `ε ∈ (0, 1)`, there exist
wavefunctions `ψ, φ` on `Fin N → Fin 2` with `normSq ψ = 1`, uniform error `‖ψ s - φ s‖ ≤ ε`,
exact fidelity `(1 - ε)² / ((1 - ε)² + (2^N - 1) ε²) = 1 / (1 + (2^N - 1) (ε / (1 - ε))²)`,
and exponential upper bound `(1 - ε)² / ((2^N - 1) ε²)`. -/
theorem linear_inf_norm_bad_fidelity {N : ℕ} (hN : 1 ≤ N) {ε : ℝ}
    (hε0 : 0 < ε) (hε1 : ε < 1) :
    ∃ ψ φ : (Fin N → Fin 2) → ℂ,
      normSq ψ = 1 ∧
      (∀ s, ‖ψ s - φ s‖ ≤ ε) ∧
      fidelity ψ φ = (1 - ε) ^ 2 / ((1 - ε) ^ 2 + ((2 ^ N - 1 : ℕ) : ℝ) * ε ^ 2) ∧
      fidelity ψ φ = 1 / (1 + ((2 : ℝ) ^ N - 1) * (ε / (1 - ε)) ^ 2) ∧
      fidelity ψ φ ≤ (1 - ε) ^ 2 / (((2 : ℝ) ^ N - 1) * ε ^ 2) :=
  ⟨badFidelityPsi N, badFidelityPhi N ε,
    badFidelityPsi_normSq N,
    fun s => (badFidelity_inf_norm N hε0.le s).le,
    badFidelity_exact N ε,
    badFidelity_ratio_form N hε1,
    badFidelity_le_inv_exp hN hε0⟩

/-- **Claim 2 (strict orthogonal witness)**: whenever `N ≥ 1`, `0 < ε`, and `4 < 2^N ε²`
(i.e. `4 ε⁻² < 2^N`), there exist normalized wavefunctions `ψ, φ` on `Fin N → Fin 2` satisfying
strict uniform closeness `‖ψ s - φ s‖ < ε` everywhere while `fidelity ψ φ = 0 < 1 / 2^N`. -/
theorem linear_inf_norm_zero_fidelity {N : ℕ} (hN : 1 ≤ N) {ε : ℝ}
    (hε0 : 0 < ε) (hreg : 4 < (2 : ℝ) ^ N * ε ^ 2) :
    ∃ ψ φ : (Fin N → Fin 2) → ℂ,
      normSq ψ = 1 ∧
      normSq φ = 1 ∧
      (∀ s, ‖ψ s - φ s‖ < ε) ∧
      fidelity ψ φ = 0 ∧
      fidelity ψ φ < 1 / (2 : ℝ) ^ N := by
  let idx0 : Fin N := ⟨0, hN⟩
  let c : ℝ := (Real.sqrt ((2 : ℝ) ^ N))⁻¹
  have hc_pos : 0 < c := inv_pos.mpr (Real.sqrt_pos.mpr (by positivity))
  have hc_sq : c ^ 2 = ((2 : ℝ) ^ N)⁻¹ := by
    simp only [c, inv_pow, Real.sq_sqrt (by positivity : (0 : ℝ) ≤ (2 : ℝ) ^ N)]
  let ψ : (Fin N → Fin 2) → ℂ := fun _ => (c : ℂ)
  let φ : (Fin N → Fin 2) → ℂ := fun s => if s idx0 = 0 then (c : ℂ) else -(c : ℂ)
  have hcard : ((Finset.univ : Finset (Fin N → Fin 2)).card : ℝ) = (2 : ℝ) ^ N := by
    simp
  have hnorm_ψ : normSq ψ = 1 := by
    unfold normSq
    have hcongr : ∑ s : Fin N → Fin 2, ‖ψ s‖ ^ 2 = ∑ _s : Fin N → Fin 2, c ^ 2 := by
      refine Finset.sum_congr rfl fun s _ => ?_
      simp [ψ, Complex.norm_real, Real.norm_of_nonneg hc_pos.le]
    rw [hcongr, Finset.sum_const, nsmul_eq_mul, hcard, hc_sq,
      mul_inv_cancel₀ (by positivity)]
  have hnorm_φ : normSq φ = 1 := by
    unfold normSq
    have hcongr : ∑ s : Fin N → Fin 2, ‖φ s‖ ^ 2 = ∑ _s : Fin N → Fin 2, c ^ 2 := by
      refine Finset.sum_congr rfl fun s _ => ?_
      by_cases hs : s idx0 = 0 <;> simp [φ, hs, Complex.norm_real, Real.norm_of_nonneg hc_pos.le]
    rw [hcongr, Finset.sum_const, nsmul_eq_mul, hcard, hc_sq,
      mul_inv_cancel₀ (by positivity)]
  have hdiff : ∀ s : Fin N → Fin 2, ‖ψ s - φ s‖ < ε := fun s => by
    by_cases hs : s idx0 = 0
    · simp [ψ, φ, hs, hε0]
    · simp only [ψ, φ, hs, ↓reduceIte, sub_neg_eq_add]
      have h2c : (c : ℂ) + (c : ℂ) = ((2 * c : ℝ) : ℂ) := by push_cast; ring
      rw [h2c, Complex.norm_real, Real.norm_of_nonneg (by positivity)]
      have hsq : (2 * c) ^ 2 < ε ^ 2 := by
        rw [mul_pow, hc_sq]
        have hpos : (0 : ℝ) < (2 : ℝ) ^ N := by positivity
        rw [← div_eq_mul_inv, div_lt_iff₀ hpos]
        linarith
      nlinarith
  have hip : innerProd ψ φ = 0 := by
    unfold innerProd
    let flip : (Fin N → Fin 2) → (Fin N → Fin 2) :=
      fun s => Function.update s idx0 (1 - s idx0)
    have hflip_invol : ∀ s, flip (flip s) = s := fun s => by
      funext i
      by_cases hi : i = idx0
      · subst hi
        simp only [flip, Function.update_self]
        generalize s idx0 = b
        fin_cases b <;> decide
      · simp [flip, hi]
    have hflip_val : ∀ s, (if flip s idx0 = 0 then (c : ℂ) else -(c : ℂ)) =
        -(if s idx0 = 0 then (c : ℂ) else -(c : ℂ)) := fun s => by
      simp only [flip, Function.update_self]
      generalize s idx0 = b
      fin_cases b <;> simp
    have hsum_flip :
        ∑ s : Fin N → Fin 2, starRingEnd ℂ (ψ s) * φ s =
          ∑ s : Fin N → Fin 2, starRingEnd ℂ (ψ (flip s)) * φ (flip s) := by
      refine (Fintype.sum_equiv (Equiv.ofBijective flip ⟨?_, ?_⟩)
        (fun s => starRingEnd ℂ (ψ (flip s)) * φ (flip s))
        (fun s => starRingEnd ℂ (ψ s) * φ s) fun _ => rfl).symm
      · intro s₁ s₂ heq
        have := congrArg flip heq
        simpa [hflip_invol] using this
      · intro s
        exact ⟨flip s, hflip_invol s⟩
    have hneg :
        ∑ s : Fin N → Fin 2, starRingEnd ℂ (ψ (flip s)) * φ (flip s) =
          -(∑ s : Fin N → Fin 2, starRingEnd ℂ (ψ s) * φ s) := by
      rw [← Finset.sum_neg_distrib]
      refine Finset.sum_congr rfl fun s _ => ?_
      simp only [ψ, φ, hflip_val, mul_neg]
    have heq : (∑ s : Fin N → Fin 2, starRingEnd ℂ (ψ s) * φ s) =
        -(∑ s : Fin N → Fin 2, starRingEnd ℂ (ψ s) * φ s) := hsum_flip.trans hneg
    have h2 : (2 : ℂ) * (∑ s : Fin N → Fin 2, starRingEnd ℂ (ψ s) * φ s) = 0 := by
      rw [two_mul]
      exact add_eq_zero_iff_eq_neg.mpr heq
    exact (mul_eq_zero.mp h2).resolve_left (by norm_num)
  have hfid : fidelity ψ φ = 0 := by
    unfold fidelity
    rw [hip, norm_zero, zero_pow (by norm_num), zero_div]
  refine ⟨ψ, φ, hnorm_ψ, hnorm_φ, hdiff, hfid, ?_⟩
  rw [hfid]
  positivity

end ClaimTwo

end NTC
end RigorousNN
