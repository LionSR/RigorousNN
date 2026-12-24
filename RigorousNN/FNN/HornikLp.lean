import RigorousNN.FNN.BarronTheorem
import Mathlib.Analysis.Distribution.SchwartzSpace.Fourier
import Mathlib.Analysis.Distribution.AEEqOfIntegralContDiff
import Mathlib.Analysis.Calculus.BumpFunction.FiniteDimension
import Mathlib.Analysis.Normed.Lp.SmoothApprox
import Mathlib.Analysis.InnerProductSpace.PiL2
import Mathlib.MeasureTheory.Measure.Haar.InnerProductSpace

/-!
# Hornik's `L^p` theorem for bounded activations

Hornik, *Approximation capabilities of multilayer feedforward networks* (Neural Networks 4, 1991)
states that networks with one hidden layer and a bounded nonconstant activation are dense in
`L^p(μ)` for every finite measure `μ` on `ℝ^d`. No continuity is assumed. Nonconstant has to be read
almost everywhere: the indicator of a point is bounded and not constant, and its networks are
almost everywhere constant on the line (`hornik_lp_counterexample`). For a bounded measurable
activation that is not almost everywhere constant the statement holds (`hornik_lp_uat_of_bounded`).

The proof writes a smooth function `g` with compact support as an integral of the functions
`x ↦ ψ(⟨a, x⟩ + b)` against an integrable weight. Let `θ` be a Schwartz function whose Fourier
transform has compact support away from `0`. Then `W(u, σ) = g(u / σ) θ̂(σ)` is smooth with compact
support on `ℝ^d × ℝ`. If `w` is its inverse Fourier transform, then
`∫ w(a, s - ⟨a, x⟩) da = g(x) θ(s)`, because both sides have the Fourier transform
`W(σ x, σ) = g(x) θ̂(σ)` in `s`. Integrating against `ψ` gives
`∫ ψ(⟨a, x⟩ + b) w(a, b) = g(x) ∫ ψ θ`, and `θ` can be chosen with `∫ ψ θ ≠ 0` unless `ψ` is almost
everywhere constant.
-/

open MeasureTheory Filter Topology Set FourierTransform
open scoped ContDiff ENNReal RealInnerProductSpace

namespace RigorousNN
namespace FNN

/-- An integrable function with the Fourier transform of a Schwartz function is that function. -/
private lemma ae_eq_of_fourier_eq {K : ℝ → ℂ} (hK : Integrable K) (θ : SchwartzMap ℝ ℂ)
    (h : ∀ σ, 𝓕 K σ = 𝓕 (θ : ℝ → ℂ) σ) : K =ᵐ[volume] θ := by
  refine ae_eq_of_integral_contDiff_smul_eq hK.locallyIntegrable
    θ.integrable.locallyIntegrable fun g hg hgs => ?_
  have hgcs : HasCompactSupport fun x => (g x : ℂ) := hgs.comp_left Complex.ofReal_zero
  let G : SchwartzMap ℝ ℂ := hgcs.toSchwartzMap (Complex.ofRealCLM.contDiff.comp hg)
  have key : ∀ F : ℝ → ℂ, Integrable F → ∫ x, g x • F x = ∫ σ, (𝓕⁻ G) σ * 𝓕 F σ := by
    intro F hF
    have e : 𝓕 ((𝓕⁻ G : SchwartzMap ℝ ℂ) : ℝ → ℂ) = fun x => (g x : ℂ) := by
      rw [← SchwartzMap.fourier_coe, FourierTransform.fourier_fourierInv_eq G]; rfl
    have := VectorFourier.integral_fourierIntegral_smul_eq_flip (L := innerₗ ℝ)
      (μ := volume) (ν := volume) Real.continuous_fourierChar continuous_inner
      (𝓕⁻ G : SchwartzMap ℝ ℂ).integrable hF
    rw [show (innerₗ ℝ).flip = innerₗ ℝ from by ext; simp] at this
    change ∫ x, 𝓕 ((𝓕⁻ G : SchwartzMap ℝ ℂ) : ℝ → ℂ) x • F x =
      ∫ x, (𝓕⁻ G : SchwartzMap ℝ ℂ) x • 𝓕 F x at this
    rw [e] at this
    simpa using this
  rw [key K hK, key θ θ.integrable]
  simp_rw [h]

/-- The main identity: a smooth function with compact support is an integral of translates and
dilates of `ψ` against an integrable weight. -/
private lemma exists_weight {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    [FiniteDimensional ℝ E] [MeasurableSpace E] [BorelSpace E] {ψ : ℝ → ℝ} (hψ : Measurable ψ)
    {B : ℝ} (hB : ∀ t, |ψ t| ≤ B) {g : E → ℝ} (hg : ContDiff ℝ ∞ g) (hgs : HasCompactSupport g)
    (θ : SchwartzMap ℝ ℂ) (hθs : HasCompactSupport (𝓕 (θ : ℝ → ℂ)))
    (hθ0 : ∀ᶠ σ in 𝓝 0, 𝓕 (θ : ℝ → ℂ) σ = 0) :
    ∃ w : E × ℝ → ℂ, Integrable w ∧
      ∀ x, ∫ p : E × ℝ, (ψ (⟪p.1, x⟫ + p.2) : ℂ) * w p = g x * ∫ s, (ψ s : ℂ) * θ s := by
  let T : ℝ → ℂ := 𝓕 (θ : ℝ → ℂ)
  have hT : ContDiff ℝ ∞ T := (𝓕 θ).smooth ⊤
  let W : WithLp 2 (E × ℝ) → ℂ := fun q => (g (q.snd⁻¹ • q.fst) : ℂ) * T q.snd
  have hfst : ContDiff ℝ ∞ fun q : WithLp 2 (E × ℝ) => q.fst := by
    exact contDiff_fst.comp (WithLp.prodContinuousLinearEquiv 2 ℝ E ℝ).contDiff
  have hsnd : ContDiff ℝ ∞ fun q : WithLp 2 (E × ℝ) => q.snd := by
    exact contDiff_snd.comp (WithLp.prodContinuousLinearEquiv 2 ℝ E ℝ).contDiff
  have hW : ContDiff ℝ ∞ W := by
    refine contDiff_iff_contDiffAt.2 fun q => ?_
    by_cases h0 : q.snd = 0
    · have h1 : ∀ᶠ y in 𝓝 q, T (WithLp.snd y) = 0 := by
        have hc : Tendsto (fun y : WithLp 2 (E × ℝ) => y.snd) (𝓝 q) (𝓝 0) := by
          rw [← h0]; exact hsnd.continuous.tendsto q
        exact hc.eventually hθ0
      exact (contDiffAt_const (c := (0 : ℂ))).congr_of_eventuallyEq
        (h1.mono fun y hy => by simp [W, hy])
    · refine ContDiffAt.mul ?_ (hT.contDiffAt.comp q hsnd.contDiffAt)
      refine Complex.ofRealCLM.contDiff.contDiffAt.comp q (hg.contDiffAt.comp q ?_)
      exact (hsnd.contDiffAt.inv h0).smul hfst.contDiffAt
  have hWs : HasCompactSupport W := by
    obtain ⟨R, hR⟩ := hgs.isBounded.subset_closedBall 0
    obtain ⟨L, hL⟩ := hθs.isBounded.subset_closedBall 0
    refine HasCompactSupport.of_support_subset_isCompact
      (isCompact_closedBall (0 : WithLp 2 (E × ℝ)) (L * R + L)) fun q hq => ?_
    have hq' : (g (q.snd⁻¹ • q.fst) : ℂ) * T q.snd ≠ 0 := hq
    have h1 : g (q.snd⁻¹ • q.fst) ≠ 0 := fun h => hq' (by simp [h])
    have h2 : T q.snd ≠ 0 := fun h => hq' (by simp [h])
    have h3 := hR (subset_tsupport _ h1)
    have h4 := hL (subset_tsupport _ h2)
    have h0 : q.snd ≠ 0 := fun h => h2 (by rw [h]; exact hθ0.self_of_nhds)
    rw [mem_closedBall_zero_iff] at h3 h4 ⊢
    have h5 : ‖q.fst‖ ≤ L * R := by
      have : q.fst = q.snd • (q.snd⁻¹ • q.fst) := by rw [smul_smul, mul_inv_cancel₀ h0, one_smul]
      rw [this, norm_smul]
      exact mul_le_mul h4 h3 (norm_nonneg _) ((norm_nonneg _).trans h4)
    have h6 : ‖q‖ ≤ ‖q.fst‖ + ‖q.snd‖ := by
      rw [WithLp.prod_norm_eq_of_L2]
      refine Real.sqrt_le_iff.2 ⟨by positivity, ?_⟩
      nlinarith [norm_nonneg q.fst, norm_nonneg q.snd]
    linarith
  let G : SchwartzMap (WithLp 2 (E × ℝ)) ℂ := hWs.toSchwartzMap hW
  let w₀ : SchwartzMap (WithLp 2 (E × ℝ)) ℂ := 𝓕⁻ G
  have hw₀ : 𝓕 (w₀ : WithLp 2 (E × ℝ) → ℂ) = W := by
    rw [← SchwartzMap.fourier_coe, FourierTransform.fourier_fourierInv_eq G]; rfl
  let w : E × ℝ → ℂ := fun p => w₀ (WithLp.toLp 2 p)
  have hmp := (WithLp.volume_preserving_toLp E ℝ)
  have hw : Integrable w := hmp.integrable_comp_of_integrable w₀.integrable
  refine ⟨w, hw, fun x => ?_⟩
  -- shear
  have hsh : MeasurePreserving (fun p : E × ℝ => (p.1, p.2 - ⟪p.1, x⟫)) :=
    (MeasurePreserving.id volume).skew_product (g := fun a s => s - ⟪a, x⟫) (by fun_prop)
      (ae_of_all _ fun a => (measurePreserving_sub_right volume ⟪a, x⟫).map_eq)
  let v : E × ℝ → ℂ := fun p => w (p.1, p.2 - ⟪p.1, x⟫)
  have hv : Integrable v := hsh.integrable_comp_of_integrable hw
  have hshi : ∀ F : E × ℝ → ℂ, AEStronglyMeasurable F →
      ∫ p, F p = ∫ p : E × ℝ, F (p.1, p.2 - ⟪p.1, x⟫) := by
    intro F hF
    rw [← hsh.map_eq] at hF
    conv_lhs => rw [← hsh.map_eq]
    exact integral_map hsh.measurable.aemeasurable hF
  let K : ℝ → ℂ := fun s => ∫ a : E, v (a, s)
  have hK : Integrable K := hv.integral_prod_right
  have hKF : ∀ σ, 𝓕 K σ = g x * T σ := by
    intro σ
    have h1 : 𝓕 K σ = ∫ p : E × ℝ, Real.fourierChar (-(p.2 * σ)) • v p := by
      have hi : Integrable fun p : E × ℝ => Real.fourierChar (-(p.2 * σ)) • v p := by
        refine (integrable_norm_iff ?_).1 ?_
        · have : Continuous fun p : E × ℝ => Real.fourierChar (-(p.2 * σ)) :=
            Real.continuous_fourierChar.comp (by fun_prop)
          exact this.aestronglyMeasurable.smul hv.1
        · simpa [Circle.norm_smul] using hv.norm
      rw [Real.fourier_real_eq, Measure.volume_eq_prod, integral_prod_symm _ hi]
      refine integral_congr_ae (ae_of_all _ fun s => ?_)
      simp only [K, Circle.smul_def]
      rw [← integral_smul]
    have h2 : W (WithLp.toLp 2 (σ • x, σ)) = g x * T σ := by
      by_cases h0 : σ = 0
      · have : T 0 = 0 := hθ0.self_of_nhds
        simp [W, h0, this]
      · simp [W, smul_smul, inv_mul_cancel₀ h0]
    rw [h1, ← h2, ← hw₀, Real.fourier_eq]
    rw [← hmp.map_eq, integral_map hmp.measurable.aemeasurable]
    · rw [hshi (fun p : E × ℝ => Real.fourierChar (-⟪WithLp.toLp 2 p, WithLp.toLp 2 (σ • x, σ)⟫) •
        w₀ (WithLp.toLp 2 p)) ?_]
      · refine integral_congr_ae (ae_of_all _ fun p => ?_)
        have : ⟪WithLp.toLp 2 (p.1, p.2 - ⟪p.1, x⟫), WithLp.toLp 2 (σ • x, σ)⟫ = p.2 * σ := by
          simp [WithLp.prod_inner_apply, inner_smul_right]
          ring
        simp only [v, w, this]
      · have hc : Continuous fun p : E × ℝ =>
            Real.fourierChar (-⟪WithLp.toLp 2 p, WithLp.toLp 2 (σ • x, σ)⟫) :=
          Real.continuous_fourierChar.comp (Continuous.neg (Continuous.inner
            (WithLp.prod_continuous_toLp 2 E ℝ) continuous_const))
        exact hc.aestronglyMeasurable.smul hw.1
    · have hc : Continuous fun q : WithLp 2 (E × ℝ) =>
          Real.fourierChar (-⟪q, WithLp.toLp 2 (σ • x, σ)⟫) :=
        Real.continuous_fourierChar.comp (by fun_prop)
      exact (hc.smul w₀.continuous).aestronglyMeasurable
  have hKae : K =ᵐ[volume] fun s => (g x : ℂ) * θ s := by
    refine (ae_eq_of_fourier_eq hK ((g x : ℂ) • θ) fun σ => ?_).trans (ae_of_all _ fun s => by simp)
    rw [hKF]
    have : (((g x : ℂ) • θ : SchwartzMap ℝ ℂ) : ℝ → ℂ) = (g x : ℂ) • (θ : ℝ → ℂ) := rfl
    rw [this, Real.fourier_real_eq]
    simp only [T, Real.fourier_real_eq, Pi.smul_apply]
    rw [← smul_eq_mul, ← integral_smul]
    simp_rw [smul_comm (g x : ℂ)]
  have hψc : Measurable fun s => (ψ s : ℂ) := Complex.measurable_ofReal.comp hψ
  have hbd : ∀ s, ‖(ψ s : ℂ)‖ ≤ B := fun s => by simpa using hB s
  rw [hshi (fun p => (ψ (⟪p.1, x⟫ + p.2) : ℂ) * w p)
    ((hψc.comp (by fun_prop : Measurable fun p : E × ℝ => ⟪p.1, x⟫ + p.2)).aestronglyMeasurable.mul
      hw.1)]
  simp only [add_sub_cancel]
  have hi2 : Integrable fun p : E × ℝ => (ψ p.2 : ℂ) * v p :=
    hv.bdd_mul (hψc.comp measurable_snd).aestronglyMeasurable (ae_of_all _ fun p => hbd _)
  calc ∫ p : E × ℝ, (ψ p.2 : ℂ) * v p = ∫ s, (ψ s : ℂ) * K s := by
        rw [Measure.volume_eq_prod, integral_prod_symm _ hi2]
        simp_rw [K, integral_const_mul]
    _ = ∫ s, (g x : ℂ) * ((ψ s : ℂ) * θ s) := integral_congr_ae (hKae.mono fun s hs => by
        dsimp only; rw [hs]; ring)
    _ = _ := integral_const_mul _ _

/-- A bounded measurable function that is not almost everywhere constant has a nonzero frequency:
it does not annihilate all Schwartz functions whose Fourier transform has compact support away from
`0`. -/
private lemma exists_test {ψ : ℝ → ℝ} (hψ : Measurable ψ) {B : ℝ} (hB : ∀ t, |ψ t| ≤ B)
    (hnc : ¬ ∃ c : ℝ, ψ =ᵐ[volume] fun _ => c) :
    ∃ θ : SchwartzMap ℝ ℂ, HasCompactSupport (𝓕 (θ : ℝ → ℂ)) ∧
      (∀ᶠ σ in 𝓝 0, 𝓕 (θ : ℝ → ℂ) σ = 0) ∧ ∫ s, (ψ s : ℂ) * θ s ≠ 0 := by
  by_contra! hz
  have hB0 : 0 ≤ B := (abs_nonneg _).trans (hB 0)
  have hψc : Measurable fun s => (ψ s : ℂ) := Complex.measurable_ofReal.comp hψ
  have hbd : ∀ s, ‖(ψ s : ℂ)‖ ≤ B := fun s => by simpa using hB s
  -- a Schwartz function `η` whose transform `χ` is a bump function
  let χ : ContDiffBump (0 : ℝ) := ⟨1, 2, one_pos, one_lt_two⟩
  have hχc : ContDiff ℝ ∞ fun σ : ℝ => (χ σ : ℂ) := Complex.ofRealCLM.contDiff.comp χ.contDiff
  have hχs : HasCompactSupport fun σ : ℝ => (χ σ : ℂ) :=
    χ.hasCompactSupport.comp_left Complex.ofReal_zero
  let X : SchwartzMap ℝ ℂ := hχs.toSchwartzMap hχc
  let η : SchwartzMap ℝ ℂ := 𝓕⁻ X
  have hη : ∀ s, η s = ∫ σ : ℝ, Real.fourierChar (σ * s) • (χ σ : ℂ) := fun s => by
    have : (η : ℝ → ℂ) = 𝓕⁻ (X : ℝ → ℂ) := SchwartzMap.fourierInv_coe X
    rw [this, Real.fourierInv_eq']
    refine integral_congr_ae (ae_of_all _ fun σ => ?_)
    simp [X, Circle.smul_def, Real.fourierChar_apply, mul_comm]
  have hη1 : ∫ s, η s = 1 := by
    have e : 𝓕 (η : ℝ → ℂ) = X := by
      rw [← SchwartzMap.fourier_coe, FourierTransform.fourier_fourierInv_eq X]
    have h0 := congrFun e 0
    rw [Real.fourier_real_eq] at h0
    have h1 : X 0 = 1 := by
      change (χ 0 : ℂ) = 1
      rw [χ.one_of_mem_closedBall (by simp [χ])]; simp
    simpa [h1] using h0
  -- averages of `ψ` at scale `R`
  let P : ℝ → ℝ → ℂ := fun R x => ∫ s, (ψ (x + R * s) : ℂ) * η s
  have hcs : ∀ R : ℝ, 0 < R → ∀ x : ℝ, ∃ T : SchwartzMap ℝ ℂ,
      (∀ σ, T σ = Real.fourierChar (-(σ * x)) • (χ (R * σ) : ℂ)) ∧ HasCompactSupport T ∧
      ∫ s, (ψ s : ℂ) * (𝓕⁻ T : SchwartzMap ℝ ℂ) s = P R x := by
    intro R hR x
    have h1 : ContDiff ℝ ∞ fun σ : ℝ => Real.fourierChar (-(σ * x)) • (χ (R * σ) : ℂ) := by
      have : (fun σ : ℝ => Real.fourierChar (-(σ * x)) • (χ (R * σ) : ℂ)) = fun σ : ℝ =>
          Complex.exp (((2 * Real.pi * -(σ * x) : ℝ) : ℂ) * Complex.I) * (χ (R * σ) : ℂ) := by
        funext σ; simp [Circle.smul_def, Real.fourierChar_apply]
      rw [this]
      refine ContDiff.mul (ContDiff.cexp (ContDiff.mul (Complex.ofRealCLM.contDiff.comp
        (contDiff_const.mul (contDiff_id.mul contDiff_const).neg)) contDiff_const))
        (hχc.comp (contDiff_const.mul contDiff_id))
    have h2 : HasCompactSupport fun σ : ℝ => Real.fourierChar (-(σ * x)) • (χ (R * σ) : ℂ) := by
      refine HasCompactSupport.of_support_subset_isCompact
        (isCompact_closedBall (0 : ℝ) (2 / R)) fun σ hσ => ?_
      have : χ (R * σ) ≠ 0 := fun h => hσ (by simp [h])
      have h3 : R * σ ∈ Metric.ball (0 : ℝ) 2 := by
        have := Function.mem_support.2 this
        rwa [χ.support_eq] at this
      rw [mem_ball_zero_iff, Real.norm_eq_abs, abs_mul, abs_of_pos hR] at h3
      rw [mem_closedBall_zero_iff, Real.norm_eq_abs, le_div_iff₀ hR]
      linarith
    refine ⟨h2.toSchwartzMap h1, fun σ => rfl, h2, ?_⟩
    have h4 : ∀ s, (𝓕⁻ (h2.toSchwartzMap h1) : SchwartzMap ℝ ℂ) (x + R * s) = (R⁻¹ : ℝ) • η s := by
      intro s
      have : ((𝓕⁻ (h2.toSchwartzMap h1) : SchwartzMap ℝ ℂ) : ℝ → ℂ) =
        𝓕⁻ ((h2.toSchwartzMap h1 : SchwartzMap ℝ ℂ) : ℝ → ℂ) := SchwartzMap.fourierInv_coe _
      rw [this, Real.fourierInv_eq', hη]
      have h5 := Measure.integral_comp_mul_left
        (fun σ : ℝ => Real.fourierChar (σ * s) • (χ σ : ℂ)) R
      rw [abs_of_pos (inv_pos.2 hR)] at h5
      rw [← h5]
      refine integral_congr_ae (ae_of_all _ fun σ => ?_)
      change Complex.exp _ • (Real.fourierChar (-(σ * x)) • (χ (R * σ) : ℂ)) = _
      simp only [Circle.smul_def, Real.fourierChar_apply, smul_eq_mul]
      rw [← mul_assoc, ← Complex.exp_add]
      congr 2
      simp
      ring
    have h6 := Measure.integral_comp_mul_left
      (fun s => (ψ (x + s) : ℂ) * (𝓕⁻ (h2.toSchwartzMap h1) : SchwartzMap ℝ ℂ) (x + s)) R
    rw [integral_add_left_eq_self
      (fun s => (ψ s : ℂ) * (𝓕⁻ (h2.toSchwartzMap h1) : SchwartzMap ℝ ℂ) s) x,
      abs_of_pos (inv_pos.2 hR)] at h6
    simp only [h4] at h6
    have h7 : ∫ s, (ψ (x + R * s) : ℂ) * ((R⁻¹ : ℝ) • η s) = (R⁻¹ : ℝ) • P R x := by
      rw [← integral_smul]
      exact integral_congr_ae (ae_of_all _ fun s => by simp only [Complex.real_smul]; ring)
    rw [h7] at h6
    exact (smul_right_injective ℂ (inv_pos.2 hR).ne' h6).symm
  -- the averages do not depend on the scale
  have hPR : ∀ R : ℝ, 0 < R → ∀ x, P R x = P 1 x := by
    intro R hR x
    obtain ⟨T, hT, hTs, hTP⟩ := hcs R hR x
    obtain ⟨T', hT', hTs', hTP'⟩ := hcs 1 one_pos x
    have e : 𝓕 ((𝓕⁻ (T - T') : SchwartzMap ℝ ℂ) : ℝ → ℂ) = (T : ℝ → ℂ) - T' := by
      rw [← SchwartzMap.fourier_coe, FourierTransform.fourier_fourierInv_eq (T - T')]; rfl
    have h0 := hz (𝓕⁻ (T - T')) (by rw [e]; exact hTs.sub hTs') (by
      rw [e]
      have h1 : ∀ a : ℝ, ∀ᶠ σ : ℝ in 𝓝 0, χ (a * σ) = 1 := by
        intro a
        have : Tendsto (fun σ : ℝ => a * σ) (𝓝 0) (𝓝 0) :=
          (by fun_prop : Continuous fun σ : ℝ => a * σ).tendsto' 0 0 (mul_zero a)
        exact this.eventually χ.eventuallyEq_one
      filter_upwards [h1 R, h1 1] with σ h2 h3
      rw [Pi.sub_apply, hT, hT', h2, h3, sub_self])
    have hi : ∀ U : SchwartzMap ℝ ℂ, Integrable fun s => (ψ s : ℂ) * U s := fun U =>
      U.integrable.bdd_mul hψc.aestronglyMeasurable (ae_of_all _ hbd)
    have h2 : ∫ s, (ψ s : ℂ) * (𝓕⁻ (T - T') : SchwartzMap ℝ ℂ) s = P R x - P 1 x := by
      rw [← hTP, ← hTP', ← integral_sub (hi _) (hi _)]
      have : (𝓕⁻ (T - T') : SchwartzMap ℝ ℂ) = 𝓕⁻ T - 𝓕⁻ T' := by
        rw [sub_eq_add_neg, FourierTransform.fourierInv_add, FourierTransform.fourierInv_neg,
          ← sub_eq_add_neg]
      simp only [this, sub_apply, mul_sub]
    exact sub_eq_zero.1 (h2.symm.trans h0)
  -- they do not depend on the point either
  have hPx : ∀ x, P 1 x = P 1 0 := by
    intro x
    obtain ⟨C, hC, hCd⟩ := η.decay 2 0
    obtain ⟨C', hC', hCd'⟩ := η.decay 0 0
    simp only [norm_iteratedFDeriv_zero, pow_zero, one_mul] at hCd hCd'
    have hdec : ∀ v, (1 + v ^ 2) * ‖η v‖ ≤ C + C' := fun v => by
      have := hCd v
      rw [Real.norm_eq_abs, sq_abs] at this
      linarith [hCd' v]
    -- translations are continuous in `L¹` on Schwartz functions
    have hΦ : Tendsto (fun h : ℝ => ∫ u, ‖η (u - h) - η u‖) (𝓝 0) (𝓝 (∫ _ : ℝ, (0 : ℝ))) := by
      refine tendsto_integral_filter_of_dominated_convergence
        (fun u => 4 * (C + C') * (1 + u ^ 2)⁻¹) ?_ ?_ (integrable_inv_one_add_sq.const_mul _) ?_
      · exact Eventually.of_forall fun h => (by
          have := η.continuous
          fun_prop : Continuous fun u => ‖η (u - h) - η u‖).aestronglyMeasurable
      · filter_upwards [Metric.closedBall_mem_nhds (0 : ℝ) one_pos] with h hh
        refine ae_of_all _ fun u => ?_
        rw [mem_closedBall_zero_iff, Real.norm_eq_abs] at hh
        have hh2 : h ^ 2 ≤ 1 := (sq_le_one_iff_abs_le_one h).2 hh
        have hu : 0 < 1 + u ^ 2 := by positivity
        rw [norm_norm, ← div_eq_mul_inv, le_div_iff₀ hu]
        have h1 : 1 + u ^ 2 ≤ 3 * (1 + (u - h) ^ 2) := by nlinarith [sq_nonneg (u - 2 * h)]
        have h2 := norm_sub_le (η (u - h)) (η u)
        have h3 := mul_le_mul_of_nonneg_right h1 (norm_nonneg (η (u - h)))
        nlinarith [hdec (u - h), hdec u, mul_le_mul_of_nonneg_right h2 hu.le]
      · refine ae_of_all _ fun u => ?_
        have : Continuous fun h : ℝ => ‖η (u - h) - η u‖ := by
          have := η.continuous
          fun_prop
        exact this.tendsto' 0 0 (by simp)
    rw [integral_zero] at hΦ
    have hlim : Tendsto (fun R : ℝ => B * ∫ u, ‖η (u - x / R) - η u‖) atTop (𝓝 0) := by
      have := (hΦ.comp (tendsto_const_nhds.div_atTop tendsto_id : Tendsto (fun R : ℝ => x / R)
        atTop (𝓝 0))).const_mul B
      rwa [mul_zero] at this
    have hle : ∀ᶠ R : ℝ in atTop, ‖P 1 x - P 1 0‖ ≤ B * ∫ u, ‖η (u - x / R) - η u‖ := by
      filter_upwards [eventually_gt_atTop 0] with R hR
      have hm : AEStronglyMeasurable (fun u : ℝ => (ψ (R * u) : ℂ)) :=
        (hψc.comp (measurable_const_mul R)).aestronglyMeasurable
      have hi : ∀ a : ℝ, Integrable fun u => (ψ (R * u) : ℂ) * η (u - a) := fun a =>
        (η.integrable.comp_sub_right a).bdd_mul hm (ae_of_all _ fun u => hbd _)
      have h1 : ∀ y, P R y = ∫ u, (ψ (R * u) : ℂ) * η (u - y / R) := by
        intro y
        rw [← integral_add_right_eq_self (fun u => (ψ (R * u) : ℂ) * η (u - y / R)) (y / R)]
        refine integral_congr_ae (ae_of_all _ fun s => ?_)
        have : R * (s + y / R) = y + R * s := by field_simp; ring
        simp only [this, add_sub_cancel_right]
      rw [← hPR R hR x, ← hPR R hR 0, h1, h1, ← integral_sub (hi _) (hi _), ← integral_const_mul]
      refine norm_integral_le_of_norm_le
        (((η.integrable.comp_sub_right _).sub η.integrable).norm.const_mul B)
        (ae_of_all _ fun u => ?_)
      rw [zero_div, sub_zero, ← mul_sub, norm_mul]
      exact mul_le_mul_of_nonneg_right (hbd _) (norm_nonneg _)
    have := le_of_tendsto_of_tendsto tendsto_const_nhds hlim hle
    exact sub_eq_zero.1 (norm_le_zero_iff.1 this)
  have hc : ∀ R : ℝ, 0 < R → ∀ x, P R x = P 1 0 := fun R hR x => (hPR R hR x).trans (hPx x)
  -- as the scale tends to `0` the averages tend to `ψ` weakly
  have hψL : LocallyIntegrable ψ := (locallyIntegrable_const B).mono hψ.aestronglyMeasurable
    (ae_of_all _ fun x => (hB x).trans (le_abs_self B))
  refine hnc ⟨(P 1 0).re, ae_eq_of_integral_contDiff_smul_eq hψL (locallyIntegrable_const _)
    fun g hg hgs => ?_⟩
  have hgi : Integrable g := hg.continuous.integrable_of_hasCompactSupport hgs
  have hgci : Integrable fun x => (g x : ℂ) := hgi.ofReal
  let h : ℝ → ℂ := fun t => ∫ y, (g (y - t) : ℂ) * ψ y
  have hhc : Continuous h := by
    have h1 : HasCompactSupport fun z : ℝ => (g (-z) : ℂ) :=
      (hgs.comp_homeomorph (Homeomorph.neg ℝ)).comp_left Complex.ofReal_zero
    have h2 : Continuous fun z : ℝ => (g (-z) : ℂ) :=
      Complex.continuous_ofReal.comp (hg.continuous.comp continuous_neg)
    have h3 : LocallyIntegrable fun s => (ψ s : ℂ) := fun x => by
      obtain ⟨s, hs, hi⟩ := hψL x
      exact ⟨s, hs, hi.ofReal⟩
    have := h1.continuous_convolution_right (ContinuousLinearMap.mul ℝ ℂ) h3 h2
    refine this.congr fun t => ?_
    refine integral_congr_ae (ae_of_all _ fun y => ?_)
    simp [mul_comm]
  have hhb : ∀ t, ‖h t‖ ≤ B * ∫ y, ‖(g y : ℂ)‖ := by
    intro t
    rw [← integral_sub_right_eq_self (fun y => ‖(g y : ℂ)‖) t, ← integral_const_mul]
    refine norm_integral_le_of_norm_le ((hgci.comp_sub_right t).norm.const_mul B)
      (ae_of_all _ fun y => ?_)
    rw [norm_mul, mul_comm]
    exact mul_le_mul_of_nonneg_right (hbd _) (norm_nonneg _)
  have hR : ∀ R : ℝ, 0 < R → ∫ s, η s * h (R * s) = P 1 0 * ∫ x, (g x : ℂ) := by
    intro R hR
    have hi : Integrable (Function.uncurry fun (x s : ℝ) => (g x : ℂ) * ((ψ (x + R * s) : ℂ) * η s))
        (volume.prod volume) := by
      refine ((hgci.mul_prod η.integrable).bdd_mul (c := B)
        (hψc.comp (by fun_prop : Measurable fun q : ℝ × ℝ => q.1 + R * q.2)).aestronglyMeasurable
        (ae_of_all _ fun q => hbd _)).congr (ae_of_all _ fun q => ?_)
      simp only [Function.uncurry, Function.comp]; ring
    calc ∫ s, η s * h (R * s) = ∫ s, ∫ x, (g x : ℂ) * ((ψ (x + R * s) : ℂ) * η s) := by
          refine integral_congr_ae (ae_of_all _ fun s => ?_)
          dsimp only [h]
          rw [← integral_add_right_eq_self (fun y => (g (y - R * s) : ℂ) * ψ y) (R * s),
            ← integral_const_mul]
          refine integral_congr_ae (ae_of_all _ fun x => ?_)
          simp only [add_sub_cancel_right]; ring
      _ = ∫ x, ∫ s, (g x : ℂ) * ((ψ (x + R * s) : ℂ) * η s) := (integral_integral_swap hi).symm
      _ = ∫ x, P 1 0 * (g x : ℂ) := by
          refine integral_congr_ae (ae_of_all _ fun x => ?_)
          dsimp only
          rw [integral_const_mul, mul_comm, ← hc R hR x]
      _ = _ := integral_const_mul _ _
  have hlim : Tendsto (fun R : ℝ => ∫ s, η s * h (R * s)) (𝓝[>] 0) (𝓝 (∫ s, η s * h 0)) := by
    refine tendsto_integral_filter_of_dominated_convergence
      (fun s => ‖η s‖ * (B * ∫ y, ‖(g y : ℂ)‖)) ?_ ?_ (η.integrable.norm.mul_const _) ?_
    · exact Eventually.of_forall fun R => (η.continuous.mul
        (hhc.comp (continuous_const.mul continuous_id))).aestronglyMeasurable
    · refine Eventually.of_forall fun R => ae_of_all _ fun s => ?_
      rw [norm_mul]
      exact mul_le_mul_of_nonneg_left (hhb _) (norm_nonneg _)
    · refine ae_of_all _ fun s => ?_
      have : Continuous fun R : ℝ => η s * h (R * s) :=
        continuous_const.mul (hhc.comp (continuous_id.mul continuous_const))
      exact (this.tendsto' 0 _ (by simp)).mono_left nhdsWithin_le_nhds
  have h0 : ∫ s, η s * h 0 = P 1 0 * ∫ x, (g x : ℂ) :=
    tendsto_nhds_unique hlim (tendsto_const_nhds.congr' (by
      filter_upwards [self_mem_nhdsWithin] with R hR' using (hR R hR').symm))
  rw [integral_mul_const, hη1, one_mul] at h0
  have h1 : ((∫ x, g x * ψ x : ℝ) : ℂ) = P 1 0 * ((∫ x, g x : ℝ) : ℂ) := by
    rw [← integral_complex_ofReal, ← integral_complex_ofReal, ← h0]
    refine integral_congr_ae (ae_of_all _ fun x => ?_)
    simp
  have h2 := congrArg Complex.re h1
  rw [Complex.ofReal_re, Complex.re_mul_ofReal] at h2
  simp only [smul_eq_mul]
  rw [h2, integral_mul_const, mul_comm]

/-- A bounded function with small square integral has small `L^p` norm. -/
private lemma eLpNorm_lt_of_sq {X : Type*} [MeasurableSpace X] (μ : Measure X) [IsFiniteMeasure μ]
    {p : ℝ≥0∞} (hp1 : 1 ≤ p) (hpt : p ≠ ⊤) (D : ℝ) {ε : ℝ} (hε : 0 < ε) :
    ∃ δ > 0, ∀ h : X → ℝ, AEStronglyMeasurable h μ → (∀ x, |h x| ≤ D) →
      ∫ x, h x ^ 2 ∂μ < δ → eLpNorm h p μ < ENNReal.ofReal ε := by
  have hp0 : p ≠ 0 := (zero_lt_one.trans_le hp1).ne'
  set r := p.toReal with hr
  have hr1 : 1 ≤ r := by simpa using (ENNReal.toReal_le_toReal ENNReal.one_ne_top hpt).2 hp1
  let A : ℝ := (|D| + 1) ^ (r - 1)
  have hA : 0 < A := by positivity
  let m := μ.real univ
  have hm : 0 ≤ m := measureReal_nonneg
  let τ := ε ^ r
  have hτ : 0 < τ := by positivity
  let a := τ / (2 * A * (m + 1))
  have ha : 0 < a := by positivity
  refine ⟨τ * a / (2 * A), by positivity, fun h hh hD hs => ?_⟩
  have hmem : MemLp h p μ := MemLp.of_bound hh D (ae_of_all _ hD)
  have hi2 : Integrable (fun x => h x ^ 2) μ :=
    (MemLp.of_bound (p := 2) hh D (ae_of_all _ hD)).integrable_sq
  rw [hmem.eLpNorm_eq_integral_rpow_norm hp0 hpt]
  refine (ENNReal.ofReal_lt_ofReal_iff hε).2 ?_
  have key : ∫ x, ‖h x‖ ^ r ∂μ < τ := by
    have hpt' : ∀ x, ‖h x‖ ^ r ≤ A * (a + a⁻¹ * h x ^ 2) := by
      intro x
      have hn : 0 ≤ ‖h x‖ := norm_nonneg _
      have h1 : ‖h x‖ ^ r ≤ A * ‖h x‖ := by
        rcases hn.eq_or_lt with h0 | h0
        · rw [← h0, Real.zero_rpow (by linarith), mul_zero]
        · calc ‖h x‖ ^ r = ‖h x‖ ^ (r - 1) * ‖h x‖ := by
                rw [← Real.rpow_add_one h0.ne', sub_add_cancel]
            _ ≤ _ := mul_le_mul_of_nonneg_right (Real.rpow_le_rpow hn
                ((hD x).trans ((le_abs_self D).trans (by linarith))) (by linarith)) hn
      refine h1.trans (mul_le_mul_of_nonneg_left ?_ hA.le)
      have h2 : h x ^ 2 = ‖h x‖ ^ 2 := by simp
      rw [h2, ← sub_nonneg]
      have : a + a⁻¹ * ‖h x‖ ^ 2 - ‖h x‖ = a⁻¹ * ((a - ‖h x‖ / 2) ^ 2 + 3 / 4 * ‖h x‖ ^ 2) := by
        field_simp; ring
      rw [this]; positivity
    calc ∫ x, ‖h x‖ ^ r ∂μ ≤ ∫ x, A * (a + a⁻¹ * h x ^ 2) ∂μ :=
          integral_mono_of_nonneg (ae_of_all _ fun x => by positivity)
            (((integrable_const a).add (hi2.const_mul _)).const_mul A) (ae_of_all _ hpt')
      _ = A * (m * a + a⁻¹ * ∫ x, h x ^ 2 ∂μ) := by
          rw [integral_const_mul, integral_add (integrable_const a) (hi2.const_mul _),
            integral_const_mul, integral_const, smul_eq_mul]
      _ < A * (m * a + a⁻¹ * (τ * a / (2 * A))) := by gcongr
      _ = τ * (m / (2 * (m + 1))) + τ / 2 := by simp only [a]; field_simp
      _ ≤ τ := by
          have : m / (2 * (m + 1)) ≤ 1 / 2 := by
            rw [div_le_div_iff₀ (by positivity) two_pos]; linarith
          nlinarith
  calc (∫ x, ‖h x‖ ^ r ∂μ) ^ r⁻¹ < τ ^ r⁻¹ :=
        Real.rpow_lt_rpow (integral_nonneg fun x => by positivity) key (by positivity)
    _ = ε := by rw [← Real.rpow_mul hε.le, mul_inv_cancel₀ (by linarith), Real.rpow_one]

/-- An integral of uniformly bounded functions against an integrable weight is a limit in `L^p` of
finite linear combinations of the functions. -/
private lemma exists_lp_sum_near {X Ω : Type*} [MeasurableSpace X] [MeasurableSpace Ω]
    {μ : Measure X} [IsFiniteMeasure μ] {m : Measure Ω} [SFinite m] {U : X → Ω → ℝ}
    (hU : Measurable (Function.uncurry U)) {B : ℝ} (hB : ∀ x w, |U x w| ≤ B) {k : Ω → ℝ}
    (hk : Integrable k m) {G : X → ℝ} (hG : ∀ x, G x = ∫ w, U x w * k w ∂m) {p : ℝ≥0∞}
    (hp1 : 1 ≤ p) (hpt : p ≠ ⊤) {ε : ℝ} (hε : 0 < ε) :
    ∃ (n : ℕ) (c : Fin n → ℝ) (w : Fin n → Ω),
      eLpNorm (fun x => G x - ∑ i, c i * U x (w i)) p μ < ENNReal.ofReal ε := by
  let M : ℝ := ∫ w, |k w| ∂m
  have hM0 : 0 ≤ M := integral_nonneg fun _ => abs_nonneg _
  have hUw : ∀ w, Measurable fun x => U x w := fun w => hU.comp measurable_prodMk_right
  have hGm : AEStronglyMeasurable G μ := by
    have h1 : AEStronglyMeasurable (fun q : X × Ω => U q.1 q.2 * k q.2) (μ.prod m) :=
      hU.aestronglyMeasurable.mul hk.1.comp_snd
    exact h1.integral_prod_right'.congr (ae_of_all _ fun x => (hG x).symm)
  have hGb : ∀ x, |G x| ≤ B * M := by
    intro x
    rw [hG x]
    have h1 : ∀ w, ‖U x w * k w‖ ≤ B * |k w| := fun w => by
      rw [norm_mul]
      exact mul_le_mul_of_nonneg_right (hB x w) (abs_nonneg _)
    exact (norm_integral_le_of_norm_le (hk.abs.const_mul B) (ae_of_all _ h1)).trans
      (integral_const_mul _ _).le
  rcases hM0.eq_or_lt with hM | hM
  · refine ⟨0, Fin.elim0, Fin.elim0, ?_⟩
    have : (fun x => G x - ∑ i : Fin 0, Fin.elim0 i * U x (Fin.elim0 i)) = 0 := by
      funext x
      have := hGb x
      rw [← hM, mul_zero] at this
      simpa using abs_nonpos_iff.1 this
    rw [this, eLpNorm_zero]
    exact ENNReal.ofReal_pos.2 hε
  have hUL : ∀ w, MemLp (fun x => U x w) 2 μ := fun w =>
    MemLp.of_bound (hUw w).aestronglyMeasurable B (ae_of_all _ fun x => hB x w)
  have hGL : MemLp G 2 μ := MemLp.of_bound hGm _ (ae_of_all _ hGb)
  let S : Set (Lp ℝ 2 μ) := {y | ∃ (c : ℝ) (w : Ω), |c| ≤ M ∧ y = c • (hUL w).toLp _}
  have hhull : hGL.toLp _ ∈ closure (convexHull ℝ S) := by
    by_contra hnot
    obtain ⟨ℓ, u, hℓ, hu⟩ := geometric_hahn_banach_closed_point
      (convex_convexHull ℝ S).closure isClosed_closure hnot
    have hℓS : ∀ y ∈ S, ℓ y < u := fun y hy => hℓ y (subset_closure (subset_convexHull ℝ S hy))
    let g : Lp ℝ 2 μ := (InnerProductSpace.toDual ℝ _).symm ℓ
    have hg : ∀ y, ℓ y = inner ℝ g y := fun y =>
      (InnerProductSpace.toDual_symm_apply (𝕜 := ℝ)).symm
    have hgi : Integrable g μ := (Lp.memLp g).integrable one_le_two
    have hinner : ∀ {v : X → ℝ} (hv : MemLp v 2 μ), ℓ (hv.toLp v) = ∫ x, g x * v x ∂μ := by
      intro v hv
      rw [hg, L2.inner_def]
      refine integral_congr_ae (hv.coeFn_toLp.mono fun x hx => ?_)
      simp [hx, mul_comm]
    have hβ : ∀ w, |ℓ ((hUL w).toLp _)| ≤ u / M := by
      intro w
      have hp := hℓS _ ⟨M, w, (abs_of_pos hM).le, rfl⟩
      have hq := hℓS _ ⟨-M, w, by rw [abs_neg, abs_of_pos hM], rfl⟩
      rw [map_smul, smul_eq_mul] at hp hq
      rw [le_div_iff₀ hM]
      rcases abs_cases (ℓ ((hUL w).toLp _)) with ⟨h', -⟩ | ⟨h', -⟩ <;> rw [h'] <;> linarith
    have hfub : Integrable (Function.uncurry fun x w => g x * (U x w * k w)) (μ.prod m) := by
      have h1 := (hgi.mul_prod hk).bdd_mul (c := B) hU.aestronglyMeasurable
        (ae_of_all _ fun q => hB q.1 q.2)
      refine h1.congr (ae_of_all _ fun q => ?_)
      simp only [Function.uncurry]; ring
    have : ℓ (hGL.toLp _) ≤ u := by
      rw [hinner hGL]
      calc ∫ x, g x * G x ∂μ = ∫ x, ∫ w, g x * (U x w * k w) ∂m ∂μ :=
            integral_congr_ae (ae_of_all _ fun x => by dsimp only; rw [hG x, integral_const_mul])
        _ = ∫ w, ∫ x, g x * (U x w * k w) ∂μ ∂m := integral_integral_swap hfub
        _ ≤ ∫ w, u / M * |k w| ∂m := by
            refine integral_mono hfub.integral_prod_right (hk.abs.const_mul _) fun w => ?_
            have e : ∫ x, g x * (U x w * k w) ∂μ = ℓ ((hUL w).toLp _) * k w := by
              rw [hinner (hUL w), ← integral_mul_const]
              exact integral_congr_ae (ae_of_all _ fun x => by dsimp only; ring)
            dsimp only
            rw [e]
            refine (le_abs_self _).trans ?_
            rw [abs_mul]
            exact mul_le_mul_of_nonneg_right (hβ w) (abs_nonneg _)
        _ = u := by rw [integral_const_mul]; exact div_mul_cancel₀ _ hM.ne'
    linarith
  obtain ⟨δ, hδ, hδh⟩ := eLpNorm_lt_of_sq μ hp1 hpt (B * M + M * B) hε
  obtain ⟨y, hy, hyd⟩ := Metric.mem_closure_iff.1 hhull (√δ) (Real.sqrt_pos.2 hδ)
  obtain ⟨ι, _, a, z, ha0, ha1, hz, rfl⟩ := mem_convexHull_iff_exists_fintype.1 hy
  choose c w hc hzc using hz
  let q := (Fintype.equivFin ι).symm
  refine ⟨Fintype.card ι, fun i => a (q i) * c (q i), fun i => w (q i), ?_⟩
  have hre : ∀ x, ∑ i, a (q i) * c (q i) * U x (w (q i)) = ∑ i, a i * c i * U x (w i) := fun x =>
    Equiv.sum_comp q fun i => a i * c i * U x (w i)
  simp_rw [hre]
  have hsm : AEStronglyMeasurable (fun x => G x - ∑ i, a i * c i * U x (w i)) μ :=
    hGm.sub (Finset.aestronglyMeasurable_fun_sum _ fun i _ =>
      ((hUw (w i)).const_mul _).aestronglyMeasurable)
  refine hδh _ hsm (fun x => ?_) ?_
  · refine (abs_sub _ _).trans (add_le_add (hGb x) ?_)
    refine (Finset.abs_sum_le_sum_abs _ _).trans ?_
    calc ∑ i, |a i * c i * U x (w i)| ≤ ∑ i, a i * (M * B) := Finset.sum_le_sum fun i _ => by
          rw [abs_mul, abs_mul, abs_of_nonneg (ha0 i), mul_assoc]
          exact mul_le_mul_of_nonneg_left
            (mul_le_mul (hc i) (hB _ _) (abs_nonneg _) hM0) (ha0 i)
      _ = M * B := by rw [← Finset.sum_mul, ha1, one_mul]
  · have hsL : MemLp (fun x => G x - ∑ i, a i * c i * U x (w i)) 2 μ :=
      hGL.sub (memLp_finsetSum _ fun i _ => (hUL (w i)).const_mul _)
    have hLp : hGL.toLp _ - ∑ i, a i • z i = hsL.toLp _ := by
      apply Lp.ext
      have h1 : ∀ᵐ x ∂μ, ∀ i, (hUL (w i)).toLp _ x = U x (w i) :=
        ae_all_iff.2 fun i => (hUL (w i)).coeFn_toLp
      have h2 : ∀ᵐ x ∂μ, ∀ i, (a i • z i : Lp ℝ 2 μ) x = a i * z i x :=
        ae_all_iff.2 fun i => Lp.coeFn_smul (a i) (z i)
      have h3 : ∀ᵐ x ∂μ, ∀ i, z i x = c i * (hUL (w i)).toLp _ x :=
        ae_all_iff.2 fun i => by rw [hzc i]; exact Lp.coeFn_smul (c i) _
      filter_upwards [hsL.coeFn_toLp, hGL.coeFn_toLp, h1, h2, h3,
        Lp.coeFn_sub (hGL.toLp _) (∑ i, a i • z i),
        Lp.coeFn_finsetSum Finset.univ fun i => a i • z i] with x e1 e2 e3 e4 e5 e6 e7
      rw [e1, e6, Pi.sub_apply, e2, e7]
      simp [e3, e4, e5, mul_assoc]
    rw [dist_eq_norm, hLp] at hyd
    have h1 := pow_lt_pow_left₀ hyd (norm_nonneg _) two_ne_zero
    rw [Real.sq_sqrt hδ.le, ← real_inner_self_eq_norm_sq, L2.inner_def] at h1
    refine lt_of_eq_of_lt (integral_congr_ae (hsL.coeFn_toLp.mono fun x hx => ?_)) h1
    simp [hx, sq]

/-- **Hornik's `L^p` theorem** (Hornik 1991, with nonconstant read almost everywhere).
Let `ψ` be bounded, measurable, and not almost everywhere constant. For every finite measure `μ` on
`ℝ^d` and `1 ≤ p < ∞`, networks with one hidden layer and activation `ψ` are dense in `L^p(μ)`. -/
theorem hornik_lp_uat_of_bounded {d : ℕ} {ψ : ℝ → ℝ} (hψ : Measurable ψ)
    (hb : ∃ B, ∀ t, |ψ t| ≤ B) (hnc : ¬ ∃ c : ℝ, ψ =ᵐ[volume] fun _ => c)
    {μ : Measure (Fin d → ℝ)} [IsFiniteMeasure μ] {p : ℝ≥0∞} (hp1 : 1 ≤ p) (hpt : p ≠ ⊤)
    {f : (Fin d → ℝ) → ℝ} (hf : MemLp f p μ) {ε : ℝ} (hε : 0 < ε) :
    ∃ u ∈ fnnSpace d ψ, MemLp u p μ ∧ eLpNorm (f - u) p μ < ENNReal.ofReal ε := by
  obtain ⟨B, hB⟩ := hb
  obtain ⟨g, hgs, hg, hfg⟩ := MemLp.exist_eLpNorm_sub_le hpt hp1 hf (half_pos hε)
  obtain ⟨θ, hθs, hθ0, hθ⟩ := exists_test hψ hB hnc
  let e : EuclideanSpace ℝ (Fin d) ≃L[ℝ] (Fin d → ℝ) := EuclideanSpace.equiv (Fin d) ℝ
  obtain ⟨w, hw, hwx⟩ := exists_weight (E := EuclideanSpace ℝ (Fin d)) hψ hB
    (hg.comp e.contDiff) (hgs.comp_homeomorph e.toHomeomorph) θ hθs hθ0
  set c₀ : ℂ := ∫ s, (ψ s : ℂ) * θ s
  let U : (Fin d → ℝ) → EuclideanSpace ℝ (Fin d) × ℝ → ℝ := fun x q => ψ (⟪q.1, e.symm x⟫ + q.2)
  have hUm : Measurable (Function.uncurry U) := by
    refine hψ.comp (Continuous.measurable ?_)
    exact ((continuous_fst.comp continuous_snd).inner (e.symm.continuous.comp continuous_fst)).add
      (continuous_snd.comp continuous_snd)
  have hG : ∀ x, g x = ∫ q, U x q * (w q / c₀).re := by
    intro x
    have h1 : (g x : ℂ) = ∫ q, (U x q : ℂ) * (w q / c₀) := by
      have := hwx (e.symm x)
      simp only [Function.comp_apply, ContinuousLinearEquiv.apply_symm_apply] at this
      rw [← mul_div_cancel_right₀ (g x : ℂ) hθ, ← this, ← integral_div]
      simp only [mul_div_assoc, U]
    have hi : Integrable fun q => (U x q : ℂ) * (w q / c₀) := by
      refine (hw.div_const c₀).bdd_mul (c := B)
        (Complex.measurable_ofReal.comp (hUm.comp measurable_prodMk_left)).aestronglyMeasurable
        (ae_of_all _ fun q => ?_)
      simpa using hB _
    have h2 := congrArg Complex.re h1
    rw [Complex.ofReal_re] at h2
    rw [h2]
    refine (integral_re hi).symm.trans (integral_congr_ae (ae_of_all _ fun q => ?_))
    exact Complex.re_ofReal_mul _ _
  obtain ⟨n, c, q, hq⟩ := exists_lp_sum_near hUm (fun x q => hB _) (hw.div_const c₀).re hG hp1 hpt
    (μ := μ) (half_pos hε)
  refine ⟨fun x => ∑ i, c i * U x (q i), ?_, ?_, ?_⟩
  · refine mem_fnnSpace_iff.2 ⟨n, fun i j => (q i).1 j, fun i => (q i).2, c, fun x => ?_⟩
    refine Finset.sum_congr rfl fun i _ => ?_
    simp [U, e, PiLp.inner_apply, mul_comm]
  · exact memLp_finsetSum _ fun i _ => (MemLp.of_bound
      (hUm.comp measurable_prodMk_right).aestronglyMeasurable B
      (ae_of_all _ fun x => hB _)).const_mul _
  · have hum : AEStronglyMeasurable (fun x => ∑ i, c i * U x (q i)) μ :=
      Finset.aestronglyMeasurable_fun_sum _ fun i _ =>
        ((hUm.comp measurable_prodMk_right).const_mul _).aestronglyMeasurable
    have h1 : f - (fun x => ∑ i, c i * U x (q i)) =
        (f - g) + fun x => g x - ∑ i, c i * U x (q i) := by
      funext x; simp
    rw [h1]
    refine (eLpNorm_add_le hp1).trans_lt ?_
    calc _ < ENNReal.ofReal (ε / 2) + ENNReal.ofReal (ε / 2) :=
          ENNReal.add_lt_add_of_le_of_lt (hfg.trans_lt ENNReal.ofReal_lt_top).ne hfg hq
      _ = ENNReal.ofReal ε := by rw [← ENNReal.ofReal_add (by linarith) (by linarith), add_halves]

/-- If `ψ` is almost everywhere constant, then networks on the line with activation `ψ` are almost
everywhere constant, and they are not dense in `L^p` of the unit interval. -/
theorem not_dense_of_ae_const {ψ : ℝ → ℝ} {c₀ : ℝ} (hψ : ψ =ᵐ[volume] fun _ => c₀) {p : ℝ≥0∞}
    (hp0 : p ≠ 0) (hpt : p ≠ ⊤) :
    ∃ f : (Fin 1 → ℝ) → ℝ, MemLp f p (volume.restrict (Icc 0 1)) ∧
      ∃ ε > 0, ∀ u ∈ fnnSpace 1 ψ, ε ≤ eLpNorm (f - u) p (volume.restrict (Icc 0 1)) := by
  let I : Set (Fin 1 → ℝ) := Icc 0 1
  let J : Set (Fin 1 → ℝ) := Icc 0 (fun _ => 1 / 2)
  have hvJ : volume J = ENNReal.ofReal (1 / 2) := by simp [J, Real.volume_Icc_pi]
  have hvI : volume I = 1 := by simp [I, Real.volume_Icc_pi]
  have hJI : J ⊆ I := Icc_subset_Icc le_rfl fun _ => by norm_num
  have hvd : ENNReal.ofReal (1 / 2) ≤ volume (I \ J) := by
    rw [measure_sdiff hJI measurableSet_Icc.nullMeasurableSet
      (by rw [hvJ]; exact ENNReal.ofReal_ne_top), hvI, hvJ, ← ENNReal.ofReal_one, ← ENNReal.ofReal_sub _ (by norm_num)]
    norm_num
  have : IsFiniteMeasure (volume.restrict I) := ⟨by simp [hvI]⟩
  refine ⟨J.indicator fun _ => 1, MemLp.indicator measurableSet_Icc.nullMeasurableSet
    (memLp_const (1 : ℝ) (μ := (volume.restrict I : Measure (Fin 1 → ℝ)))),
    ENNReal.ofReal (1 / 2) * ENNReal.ofReal (1 / 2) ^ (1 / p.toReal),
    ENNReal.mul_pos (by simp) (ENNReal.rpow_pos (by simp) ENNReal.ofReal_ne_top).ne', ?_⟩
  intro u hu
  obtain ⟨m, W, b, a, hu⟩ := mem_fnnSpace_iff.1 hu
  -- the network is almost everywhere constant
  obtain ⟨C, hC⟩ : ∃ C : ℝ, u =ᵐ[volume] fun _ => C := by
    have hj : ∀ j, ∃ C : ℝ, ∀ᵐ x : Fin 1 → ℝ, ψ ((∑ i, W j i * x i) + b j) = C := by
      intro j
      by_cases h0 : W j 0 = 0
      · exact ⟨ψ (b j), ae_of_all _ fun x => by simp [h0]⟩
      · refine ⟨c₀, ?_⟩
        have h1 : ∀ᵐ t : ℝ, ψ (W j 0 * t + b j) = c₀ := by
          have h2 : ∀ᵐ t : ℝ, ψ (t + b j) = c₀ :=
            (measurePreserving_add_right volume (b j)).quasiMeasurePreserving.ae hψ
          exact (Measure.quasiMeasurePreserving_smul (volume : Measure ℝ) h0).ae h2
        have h3 := (volume_preserving_funUnique (Fin 1) ℝ).quasiMeasurePreserving.ae h1
        filter_upwards [h3] with x hx
        simpa using hx
    choose C hC using hj
    refine ⟨∑ j, a j * C j, ?_⟩
    filter_upwards [ae_all_iff.2 hC] with x hx
    rw [← hu x]
    exact Finset.sum_congr rfl fun j _ => by rw [hx j]
  -- on one of the two halves the error is at least `1 / 2`
  have key : ∀ T : Set (Fin 1 → ℝ), MeasurableSet T → T ⊆ I → ENNReal.ofReal (1 / 2) ≤ volume T →
      (∀ x ∈ T, 1 / 2 ≤ |J.indicator (fun _ => (1 : ℝ)) x - C|) →
      ENNReal.ofReal (1 / 2) * ENNReal.ofReal (1 / 2) ^ (1 / p.toReal) ≤
        eLpNorm (J.indicator (fun _ => 1) - u) p (volume.restrict I) := by
    intro T hT hTI hvT hTC
    have h0 : (volume.restrict T : Measure (Fin 1 → ℝ)) ≠ 0 := by
      rw [Ne, Measure.restrict_eq_zero]
      intro h
      rw [h] at hvT
      simp at hvT
    calc _ ≤ ‖(1 / 2 : ℝ)‖ₑ * (volume.restrict T) univ ^ (1 / p.toReal) := by
          rw [Measure.restrict_apply_univ, Real.enorm_eq_ofReal (by norm_num)]
          gcongr
      _ = eLpNorm (fun _ : Fin 1 → ℝ => (1 / 2 : ℝ)) p (volume.restrict T) :=
          (eLpNorm_const _ hp0 h0).symm
      _ ≤ eLpNorm (J.indicator (fun _ => 1) - u) p (volume.restrict T) := by
          refine eLpNorm_mono_ae aestronglyMeasurable_const ?_
          filter_upwards [ae_restrict_of_ae hC, ae_restrict_mem hT] with x hx hxT
          rw [Pi.sub_apply, hx, Real.norm_eq_abs, Real.norm_eq_abs, abs_of_pos (by norm_num)]
          exact hTC x hxT
      _ ≤ _ := eLpNorm_mono_measure _ (Measure.restrict_mono hTI le_rfl)
  rcases le_total C (1 / 2) with h | h
  · refine key J measurableSet_Icc hJI hvJ.ge fun x hx => ?_
    rw [indicator_of_mem hx]
    exact le_trans (by linarith) (le_abs_self _)
  · refine key (I \ J) (measurableSet_Icc.diff measurableSet_Icc) sdiff_subset hvd fun x hx => ?_
    rw [indicator_of_notMem hx.2, zero_sub, abs_neg]
    exact h.trans (le_abs_self _)

/-- **Counterexample.** The indicator of a point is bounded, measurable, and not constant, but its
networks with one hidden layer are not dense in `L^p` of the unit interval. -/
theorem hornik_lp_counterexample {p : ℝ≥0∞} (hp0 : p ≠ 0) (hpt : p ≠ ⊤) :
    ∃ ψ : ℝ → ℝ, Measurable ψ ∧ (∀ t, |ψ t| ≤ 1) ∧ (¬ ∃ c, ∀ t, ψ t = c) ∧
      ∃ f : (Fin 1 → ℝ) → ℝ, MemLp f p (volume.restrict (Icc 0 1)) ∧
        ∃ ε > 0, ∀ u ∈ fnnSpace 1 ψ, ε ≤ eLpNorm (f - u) p (volume.restrict (Icc 0 1)) := by
  refine ⟨({0} : Set ℝ).indicator fun _ => 1,
    measurable_const.indicator (measurableSet_singleton 0), fun t => ?_, ?_, not_dense_of_ae_const (c₀ := 0) ?_ hp0 hpt⟩
  · by_cases h : t = 0 <;> simp [h]
  · rintro ⟨c, hc⟩
    have h0 := hc 0
    have h1 := hc 1
    simp at h0 h1
    linarith
  · exact indicator_meas_zero (by simp)

end FNN
end RigorousNN
