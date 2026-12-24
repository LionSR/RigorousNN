import RigorousNN.FNN.UATVariants
import Mathlib.Analysis.Calculus.BumpFunction.FiniteDimension
import Mathlib.Analysis.Calculus.BumpFunction.SmoothApprox
import Mathlib.Analysis.Calculus.ContDiff.Convolution
import Mathlib.Analysis.LocallyConvex.Separation
import Mathlib.Analysis.Distribution.SchwartzSpace.Fourier
import Mathlib.Analysis.Fourier.FourierTransformDeriv
import Mathlib.Geometry.Manifold.PartitionOfUnity
import Mathlib.MeasureTheory.Integral.Bochner.ContinuousLinearMap
import Mathlib.Topology.ContinuousMap.Compact

/-!
# Approximation of a function together with its derivative

For a `C¹` activation that is not a polynomial, networks with one hidden layer are dense in
`C¹(ℝ^d)` for uniform convergence of the function and of its derivative on compact sets
(Hornik, Stinchcombe, and White 1990; Pinkus 1999, Theorem 4.1 for first derivatives).

`hsw_c1_ridge_sum_uat` treats finite sums of `C¹` ridge functions. Here these are shown to be
dense. Cutting off and mollifying gives a smooth function `g` with compact support. By Fourier
inversion `(g, Dg)` is an integral of plane waves and their derivatives, as an element of the Banach
space of continuous functions on the compact set. The integral lies in the closed span of its
integrand.
-/

open MeasureTheory Filter Topology Set Metric FourierTransform
open scoped ContDiff BigOperators Convolution RealInnerProductSpace

namespace RigorousNN
namespace FNN

/-- A `C¹` function is close on a compact set, with its derivative, to a smooth function with
compact support. -/
private lemma exists_smooth_near {V : Type*} [NormedAddCommGroup V] [NormedSpace ℝ V]
    [FiniteDimensional ℝ V] {f : V → ℝ} (hf : ContDiff ℝ 1 f) {K : Set V} (hK : IsCompact K)
    {ε : ℝ} (hε : 0 < ε) :
    ∃ g : V → ℝ, ContDiff ℝ ∞ g ∧ HasCompactSupport g ∧
      ∀ x ∈ K, |f x - g x| < ε ∧ ‖fderiv ℝ f x - fderiv ℝ g x‖ < ε := by
  have : ProperSpace V := FiniteDimensional.proper_real V
  let : MeasurableSpace V := borel V
  have : BorelSpace V := ⟨rfl⟩
  let μ : Measure V := .addHaar
  -- cut off
  obtain ⟨χ, hχ, -, hχs, hχ1⟩ := exists_contDiff_support_eq_eq_one_iff (n := (⊤ : ℕ∞))
    (isOpen_thickening (δ := 2) (E := K)) (isClosed_cthickening (δ := 1) (E := K))
    (cthickening_subset_thickening' two_pos one_lt_two K)
  set F : V → ℝ := fun x => χ x * f x
  have hF : ContDiff ℝ 1 F := (hχ.of_le (by simp)).mul hf
  have hFs : HasCompactSupport F := by
    refine HasCompactSupport.mul_right ?_
    refine isCompact_of_isClosed_isBounded (isClosed_tsupport _) ?_
    rw [tsupport, hχs]
    exact hK.isBounded.thickening.closure
  have hFf : ∀ x ∈ K, F =ᶠ[𝓝 x] f := by
    intro x hx
    filter_upwards [isOpen_thickening.mem_nhds (self_subset_thickening one_pos K hx)] with y hy
    simp [F, (hχ1 y).1 (thickening_subset_cthickening 1 K hy)]
  -- mollify
  have hdF : Continuous (fderiv ℝ F) := hF.continuous_fderiv one_ne_zero
  have u₁ := hFs.uniformContinuous_of_continuous hF.continuous
  have u₂ := (hFs.fderiv (𝕜 := ℝ)).uniformContinuous_of_continuous hdF
  obtain ⟨η₁, h₁, hu₁⟩ := Metric.uniformContinuous_iff.1 u₁ (ε / 2) (half_pos hε)
  obtain ⟨η₂, h₂, hu₂⟩ := Metric.uniformContinuous_iff.1 u₂ (ε / 2) (half_pos hε)
  have hη : 0 < min η₁ η₂ := lt_min h₁ h₂
  let φ : ContDiffBump (0 : V) := ⟨min η₁ η₂ / 2, min η₁ η₂, half_pos hη, half_lt_self hη⟩
  have hd : ∀ x, HasFDerivAt (φ.normed μ ⋆[ContinuousLinearMap.lsmul ℝ ℝ, μ] F)
      ((φ.normed μ ⋆[ContinuousLinearMap.lsmul ℝ ℝ, μ] fderiv ℝ F) x) x := by
    intro x
    exact hFs.hasFDerivAt_convolution_right (ContinuousLinearMap.lsmul ℝ ℝ)
      φ.continuous_normed.locallyIntegrable hF x
  refine ⟨φ.normed μ ⋆[ContinuousLinearMap.lsmul ℝ ℝ, μ] F,
    φ.hasCompactSupport_normed.contDiff_convolution_left _ φ.contDiff_normed
      hF.continuous.locallyIntegrable, φ.hasCompactSupport_normed.convolution _ hFs, ?_⟩
  intro x hx
  have e₁ : f x = F x := (hFf x hx).eq_of_nhds.symm
  have e₂ : fderiv ℝ f x = fderiv ℝ F x := (hFf x hx).fderiv_eq.symm
  rw [e₁, e₂, (hd x).fderiv, ← Real.dist_eq, ← dist_eq_norm, dist_comm, dist_comm (fderiv ℝ F x)]
  constructor
  · exact (φ.dist_normed_convolution_le hF.continuous.aestronglyMeasurable fun y hy =>
      (hu₁ (hy.trans_le (min_le_left _ _))).le).trans_lt (half_lt_self hε)
  · exact (φ.dist_normed_convolution_le hdF.aestronglyMeasurable fun y hy =>
      (hu₂ (hy.trans_le (min_le_right _ _))).le).trans_lt (half_lt_self hε)

/-- An integral of continuous functions on a compact space is a uniform limit of finite linear
combinations of the integrand. -/
private lemma exists_sum_near_integral {X Y E : Type*} [TopologicalSpace X] [MeasurableSpace X]
    [BorelSpace X] [SecondCountableTopology X] {μ : Measure X} [TopologicalSpace Y] [CompactSpace Y]
    [NormedAddCommGroup E] [NormedSpace ℝ E] [CompleteSpace E] (F : X → Y → E)
    (hF : Continuous (Function.uncurry F)) {b : X → ℝ} (hb : Integrable b μ)
    (hFb : ∀ x y, ‖F x y‖ ≤ b x) (hb0 : ∀ x, 0 ≤ b x) {ε : ℝ} (hε : 0 < ε) :
    ∃ (r : ℕ) (a : Fin r → ℝ) (w : Fin r → X),
      ∀ y, ‖∫ x, F x y ∂μ - ∑ k, a k • F (w k) y‖ < ε := by
  let Φ : C(X, C(Y, E)) := ContinuousMap.curry ⟨Function.uncurry F, hF⟩
  have hΦi : Integrable Φ μ := hb.mono' Φ.continuous.aestronglyMeasurable
    (ae_of_all _ fun x => (ContinuousMap.norm_le _ (hb0 x)).2 fun y => hFb x y)
  let S : Submodule ℝ C(Y, E) := (Submodule.span ℝ (range Φ)).topologicalClosure
  have hmem : ∫ x, Φ x ∂μ ∈ S := by
    by_contra hn
    obtain ⟨ℓ, u, hℓ, hu⟩ := geometric_hahn_banach_closed_point S.convex
      (Submodule.isClosed_topologicalClosure _) hn
    have hz : ∀ y ∈ S, ℓ y = 0 := by
      intro y hy
      by_contra hne
      have := hℓ (((u + 1) / ℓ y) • y) (S.smul_mem _ hy)
      rw [map_smul, smul_eq_mul, div_mul_cancel₀ _ hne] at this
      linarith
    have h0 : ℓ (∫ x, Φ x ∂μ) = 0 := by
      rw [← ℓ.integral_comp_comm hΦi]
      simp [hz _ (Submodule.le_topologicalClosure _ (Submodule.subset_span (mem_range_self _)))]
    have := hℓ 0 S.zero_mem
    rw [map_zero] at this
    linarith
  obtain ⟨c, hc, hcd⟩ := Metric.mem_closure_iff.1 hmem ε hε
  obtain ⟨r, a, y, rfl⟩ := Submodule.mem_span_set'.1 hc
  choose w hw using fun k => (y k).2
  refine ⟨r, a, w, fun t => ?_⟩
  have h1 : ∫ x, F x t ∂μ = (∫ x, Φ x ∂μ) t := (ContinuousMap.integral_apply hΦi t).symm
  have h2 : ∑ k, a k • F (w k) t = (∑ k, a k • (y k : C(Y, E))) t := by
    simp only [← hw, ContinuousMap.sum_apply, ContinuousMap.smul_apply]
    rfl
  rw [h1, h2, ← dist_eq_norm]
  exact (ContinuousMap.dist_apply_le_dist _).trans_lt hcd

/-- A smooth function with compact support is close on a compact set, with its derivative, to a
finite sum of smooth ridge functions. -/
private lemma exists_ridge_near {V : Type*} [NormedAddCommGroup V] [InnerProductSpace ℝ V]
    [FiniteDimensional ℝ V] {g : V → ℝ} (hg : ContDiff ℝ ∞ g) (hgs : HasCompactSupport g)
    {K : Set V} (hK : IsCompact K) {ε : ℝ} (hε : 0 < ε) :
    ∃ (r : ℕ) (φ : Fin r → ℝ → ℝ) (w : Fin r → V), (∀ k, ContDiff ℝ 1 (φ k)) ∧
      ∀ x ∈ K, |g x - ∑ k, φ k ⟪w k, x⟫| < ε ∧
        ‖fderiv ℝ g x - fderiv ℝ (fun y => ∑ k, φ k ⟪w k, y⟫) x‖ < ε := by
  let : MeasurableSpace V := borel V
  have : BorelSpace V := ⟨rfl⟩
  have : CompactSpace K := isCompact_iff_compactSpace.1 hK
  -- `g` is the Fourier transform of a Schwartz function `h`
  let gc : V → ℂ := fun x => (g x : ℂ)
  have hgcs : HasCompactSupport gc := hgs.comp_left Complex.ofReal_zero
  let G : SchwartzMap V ℂ := hgcs.toSchwartzMap (Complex.ofRealCLM.contDiff.comp hg)
  let h : SchwartzMap V ℂ := 𝓕⁻ G
  have hGh : 𝓕 (h : V → ℂ) = gc := by
    have e : 𝓕 h = G := FourierTransform.fourier_fourierInv_eq G
    rw [← SchwartzMap.fourier_coe, e]
    rfl
  have hi : Integrable h := h.integrable
  have hvi : Integrable fun v => ‖v‖ * ‖h v‖ := by
    simpa using h.integrable_pow_mul volume 1
  let D : V → V →L[ℝ] ℂ := VectorFourier.fourierSMulRight (innerSL ℝ) h
  have hDc : Continuous D := by
    have : D = fun v => -(2 * Real.pi * Complex.I) •
      ((innerSL ℝ v : V →L[ℝ] ℝ).smulRight (h v)) := rfl
    rw [this]
    have := h.continuous
    fun_prop
  have hDg : ∀ x, HasFDerivAt gc (∫ v, Real.fourierChar (-⟪v, x⟫) • D v) x := by
    intro x
    have := Real.hasFDerivAt_fourier hi hvi x
    rwa [hGh, Real.fourier_eq] at this
  have hgx : ∀ x, gc x = ∫ v, Real.fourierChar (-⟪v, x⟫) • h v := fun x => by
    rw [← hGh, Real.fourier_eq]
  -- approximate the integral of the plane waves and of their derivatives
  let W : V → K → ℂ × (V →L[ℝ] ℂ) := fun v x =>
    (Real.fourierChar (-⟪v, (x : V)⟫) • h v, Real.fourierChar (-⟪v, (x : V)⟫) • D v)
  have hW : Continuous (Function.uncurry W) := by
    have := h.continuous
    have hc : Continuous fun p : V × K => Real.fourierChar (-⟪p.1, (p.2 : V)⟫) :=
      Real.continuous_fourierChar.comp (by fun_prop)
    exact (hc.smul (by fun_prop)).prodMk (hc.smul (by fun_prop))
  have hnn : ∀ v, 0 ≤ 2 * Real.pi * ‖innerSL ℝ (E := V)‖ * (‖v‖ * ‖h v‖) := fun v => by positivity
  have hDn : ∀ v, ‖D v‖ ≤ 2 * Real.pi * ‖innerSL ℝ (E := V)‖ * (‖v‖ * ‖h v‖) := fun v =>
    (VectorFourier.norm_fourierSMulRight_le (innerSL ℝ) h v).trans (le_of_eq (by ring))
  have hDi : Integrable D := (hvi.const_mul _).mono' hDc.aestronglyMeasurable (ae_of_all _ hDn)
  obtain ⟨r, a, w, hr⟩ := exists_sum_near_integral W hW
    (hi.norm.add (hvi.const_mul (2 * Real.pi * ‖innerSL ℝ (E := V)‖)))
    (fun v x => max_le
      ((Circle.norm_smul _ _).le.trans (le_add_of_nonneg_right (hnn v)))
      ((Circle.norm_smul _ _).le.trans ((hDn v).trans (le_add_of_nonneg_left (norm_nonneg _)))))
    (fun v => add_nonneg (norm_nonneg _) (hnn v)) hε
  have hint : ∀ x : K, ∫ v, W v x = (gc x, fderiv ℝ gc x) := by
    intro x
    rw [(hDg x).fderiv, hgx x]
    exact integral_pair ((Real.fourierIntegral_convergent_iff (x : V)).2 hi)
      ((Real.fourierIntegral_convergent_iff (x : V)).2 hDi)
  let φ : Fin r → ℝ → ℝ := fun k t => a k * (Real.fourierChar (-t) • h (w k)).re
  have hφ : ∀ k, ContDiff ℝ 1 (φ k) := by
    intro k
    have : φ k = fun t : ℝ =>
        a k * (Complex.exp (((2 * Real.pi * -t : ℝ) : ℂ) * Complex.I) * h (w k)).re := by
      funext t
      simp [φ, Circle.smul_def, Real.fourierChar_apply]
    rw [this]
    refine contDiff_const.mul (Complex.reCLM.contDiff.comp (ContDiff.mul ?_ contDiff_const))
    refine ContDiff.cexp (ContDiff.mul (Complex.ofRealCLM.contDiff.comp ?_) contDiff_const)
    exact contDiff_const.mul contDiff_neg
  refine ⟨r, φ, w, hφ, fun x hx => ?_⟩
  -- the ridge sum is the real part of the combination of plane waves
  let P : ℂ × (V →L[ℝ] ℂ) := ∑ k, a k • W (w k) ⟨x, hx⟩
  have hval : ∑ k, φ k ⟪w k, x⟫ = P.1.re := by
    simp only [P, Prod.fst_sum, Complex.re_sum, Prod.smul_fst, Complex.real_smul,
      Complex.re_ofReal_mul]
    rfl
  have hder : HasFDerivAt (fun y => ∑ k, φ k ⟪w k, y⟫) (Complex.reCLM ∘L P.2) x := by
    have : Complex.reCLM ∘L P.2 = ∑ k, a k • (Complex.reCLM ∘L (W (w k) ⟨x, hx⟩).2) := by
      ext z
      simp [P, Prod.snd_sum]
    rw [this]
    refine HasFDerivAt.fun_sum fun k _ => HasFDerivAt.const_mul ?_ (a k)
    exact Complex.reCLM.hasFDerivAt.comp x
      (VectorFourier.hasFDerivAt_fourierChar_smul (innerSL ℝ) h (w k) x)
  have hgder : fderiv ℝ g x = Complex.reCLM ∘L fderiv ℝ gc x := by
    have := (Complex.reCLM.hasFDerivAt.comp x (hDg x)).fderiv
    rw [(hDg x).fderiv, ← this]
    rfl
  have hdist : ‖(gc x, fderiv ℝ gc x) - P‖ < ε := by
    rw [← hint ⟨x, hx⟩]
    exact hr ⟨x, hx⟩
  constructor
  · rw [hval]
    have : g x - P.1.re = (gc x - P.1).re := by simp [gc]
    rw [this]
    exact (Complex.abs_re_le_norm _).trans_lt ((norm_fst_le _).trans_lt hdist)
  · rw [hder.fderiv, hgder, ← ContinuousLinearMap.comp_sub]
    refine (ContinuousLinearMap.opNorm_comp_le _ _).trans_lt ?_
    have hre : ‖Complex.reCLM‖ ≤ 1 := ContinuousLinearMap.opNorm_le_bound _ zero_le_one fun z => by
      simpa using Complex.abs_re_le_norm z
    exact (mul_le_of_le_one_left (norm_nonneg _) hre).trans_lt ((norm_snd_le _).trans_lt hdist)

/-- **Density in `C¹`** (Hornik, Stinchcombe, and White 1990). Let `σ` be continuously
differentiable and not a polynomial. For every continuously differentiable `f` on `ℝ^d`, every
compact set, and every `ε > 0` there is a network with one hidden layer that approximates `f` and
its derivative within `ε` on the compact set. -/
theorem hsw_c1_uat {d : ℕ} {σ : ℝ → ℝ} (hσ : ContDiff ℝ 1 σ)
    (hnp : ¬ ∃ p : Polynomial ℝ, ∀ t : ℝ, σ t = p.eval t)
    {K : Set (Fin d → ℝ)} (hK : IsCompact K) {f : (Fin d → ℝ) → ℝ} (hf : ContDiff ℝ 1 f)
    {ε : ℝ} (hε : 0 < ε) :
    ∃ u ∈ fnnSpace d σ, ∀ x ∈ K, |f x - u x| < ε ∧ ‖fderiv ℝ f x - fderiv ℝ u x‖ < ε := by
  let e : (Fin d → ℝ) ≃L[ℝ] EuclideanSpace ℝ (Fin d) := (EuclideanSpace.equiv (Fin d) ℝ).symm
  let N : ℝ := ‖(e : (Fin d → ℝ) →L[ℝ] EuclideanSpace ℝ (Fin d))‖ + 1
  have hN : 1 ≤ N := le_add_of_nonneg_left (norm_nonneg _)
  have hη : 0 < ε / (3 * N) := by positivity
  have hηε : ε / (3 * N) ≤ ε / 3 := div_le_div_of_nonneg_left hε.le three_pos (by linarith)
  obtain ⟨g, hg, hgs, hfg⟩ := exists_smooth_near (f := f ∘ e.symm)
    (hf.comp e.symm.contDiff) (hK.image e.continuous) hη
  obtain ⟨r, φ, w, hφ, hgr⟩ := exists_ridge_near hg hgs (hK.image e.continuous) hη
  obtain ⟨u, hu, hru⟩ := hsw_c1_ridge_sum_uat hσ hnp hK φ hφ (fun k i => w k i)
    (ε := ε / 3) (by positivity)
  refine ⟨u, hu, fun x hx => ?_⟩
  set R : EuclideanSpace ℝ (Fin d) → ℝ := fun y => ∑ k, φ k ⟪w k, y⟫ with hR
  have hRe : (fun x : Fin d → ℝ => ∑ k, φ k (∑ i, w k i * x i)) = R ∘ e := by
    funext x
    simp [hR, e, PiLp.inner_apply, mul_comm]
  have hRd : Differentiable ℝ R := Differentiable.fun_sum fun k _ =>
    ((hφ k).differentiable one_ne_zero).comp (innerSL ℝ (w k)).differentiable
  obtain ⟨a₁, a₂⟩ := hfg _ (mem_image_of_mem e hx)
  obtain ⟨b₁, b₂⟩ := hgr _ (mem_image_of_mem e hx)
  obtain ⟨c₁, c₂⟩ := hru x hx
  replace c₁ : |(R ∘ e) x - u x| < ε / 3 := by rw [← hRe]; exact c₁
  rw [hRe] at c₂
  have hfe : f = (f ∘ e.symm) ∘ e := by funext y; simp
  have hfd : fderiv ℝ f x = (fderiv ℝ (f ∘ e.symm) (e x)).comp (e : (Fin d → ℝ) →L[ℝ] _) := by
    conv_lhs => rw [hfe]
    exact ContinuousLinearEquiv.comp_right_fderiv e
  have hRd' : fderiv ℝ (R ∘ e) x = (fderiv ℝ R (e x)).comp (e : (Fin d → ℝ) →L[ℝ] _) :=
    ContinuousLinearEquiv.comp_right_fderiv e
  constructor
  · simp only [Function.comp_apply, ContinuousLinearEquiv.symm_apply_apply] at a₁ c₁
    rw [abs_lt] at *
    constructor <;> linarith [a₁.1, a₁.2, b₁.1, b₁.2, c₁.1, c₁.2]
  · have h1 : ‖fderiv ℝ f x - fderiv ℝ (R ∘ e) x‖ ≤ 2 * (ε / 3) := by
      rw [hfd, hRd', ← ContinuousLinearMap.sub_comp]
      refine (ContinuousLinearMap.opNorm_comp_le _ _).trans ?_
      have h2 : ‖fderiv ℝ (f ∘ e.symm) (e x) - fderiv ℝ R (e x)‖ ≤ 2 * (ε / (3 * N)) := by
        refine (norm_sub_le_norm_sub_add_norm_sub _ (fderiv ℝ g (e x)) _).trans ?_
        linarith
      calc _ ≤ 2 * (ε / (3 * N)) * N := mul_le_mul h2 (by simp [N]) (norm_nonneg _) (by positivity)
        _ = 2 * (ε / 3) := by field_simp
    refine (norm_sub_le_norm_sub_add_norm_sub _ (fderiv ℝ (R ∘ e) x) _).trans_lt ?_
    linarith

end FNN
end RigorousNN
