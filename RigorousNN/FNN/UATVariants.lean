/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
import Mathlib.Analysis.Calculus.Deriv.Comp
import Mathlib.Analysis.Calculus.FDeriv.Add
import Mathlib.Analysis.InnerProductSpace.PiL2
import Mathlib.Analysis.SpecialFunctions.Pow.Continuity
import Mathlib.Analysis.SpecialFunctions.Pow.Real
import Mathlib.Analysis.SpecialFunctions.Trigonometric.Deriv
import Mathlib.Logic.Equiv.Prod
import Mathlib.MeasureTheory.Function.ContinuousMapDense
import Mathlib.MeasureTheory.Measure.Regular
import RigorousNN.FNN.Cybenko

/-!
# Major Variants of the Universal Approximation Theorem

Building on `RigorousNN.FNN.LLPS` (Leshno--Lin--Pinkus--Schocken characterization),
this file formalizes five major extensions and quantitative refinements of the
Universal Approximation Theorem for feedforward neural networks:

1. **Vector-Valued & Complex-Valued UAT** (`Layer.shallow`,
   `vector_llps_uat`, `complex_llps_uat`).
2. **`L^p` approximation on compact sets for continuous activations**
   (`hornik_lp_uat_continuous`, `hornik_lp_uat`). The theorem of Hornik (1991) for bounded
   activations and finite measures on `ℝ^d` is in `HornikLp`.
3. **Hornik--Stinchcombe--White (1990) `C^1` Derivative UAT**
   (`deriv_not_polynomial_of_not_polynomial`, `hsw_c1_oneDim_uat`,
   `hsw_c1_ridge_sum_uat`); all `C¹` functions are in `C1Approximation`.
4. **Barron (1993) / Maurey Dimension-Independent Quantitative `O(B / √m)` `L^2` Rate**
   (`maurey_empirical_bound`, `barron_l2_rate`).
5. **Constructive Quantitative 1D ReLU Modulus-of-Continuity Rate & Deep Multi-Layer
   FNN UAT** (`relu_oneDim_quantitative_rate`,
   `reluId`, `padReLUDepth`, `relu_depth_uat`).
-/

open scoped BigOperators ENNReal RealInnerProductSpace Topology
open MeasureTheory

namespace RigorousNN
namespace FNN

open RigorousNN.NN
open scoped RigorousNN.NN.Layer

/-! ## Helper lemmas -/

private lemma llps_uat_anyDim {d : ℕ} {σ : ℝ → ℝ} (hσ : Continuous σ)
    (hnp : ¬ ∃ p : Polynomial ℝ, ∀ t : ℝ, σ t = p.eval t)
    {K : Set (Fin d → ℝ)} (hK : IsCompact K)
    (f : (Fin d → ℝ) → ℝ) (hf : ContinuousOn f K) {ε : ℝ} (hε : 0 < ε) :
    ∃ u ∈ fnnSpace d σ, ∀ x ∈ K, |f x - u x| < ε :=
  uat_of_oneDim (fun a b g hg _ hδ => llps_oneDim_uat hσ hnp a b g hg hδ) hK f hf hε

/-- Every function realized by a single-hidden-layer network with a continuous
activation `σ` is continuous on `ℝ^d`. -/
lemma continuous_of_mem_fnnSpace {d : ℕ} {σ : ℝ → ℝ} (hσ : Continuous σ)
    {u : (Fin d → ℝ) → ℝ} (hu : u ∈ fnnSpace d σ) : Continuous u := by
  obtain ⟨m, W, b, c, hnet⟩ := hu
  have hc : (Layer.shallowScalar σ W b c).IsContinuous := by
    unfold Layer.shallowScalar Layer.shallow Layer.linear
    exact ⟨⟨trivial, hσ⟩, trivial⟩
  have hcont : Continuous fun x => (Layer.shallowScalar σ W b c).eval x 0 :=
    (continuous_apply 0).comp (Layer.continuous_eval _ hc)
  rwa [show u = fun x => (Layer.shallowScalar σ W b c).eval x 0 from
    funext fun x => (hnet x).symm]

/-! ## 1. Vector-Valued and Complex-Valued Universal Approximation -/

section VectorAndComplexUAT

/-- Any `k`-tuple of scalar networks in `fnnSpace d σ` can be merged into a single
vector-valued layer `Layer.shallow σ W b C : Layer d k` with a shared hidden layer. -/
lemma exists_shallow_of_mem_fnnSpace {d k : ℕ} {σ : ℝ → ℝ}
    {u : Fin k → (Fin d → ℝ) → ℝ} (hu : ∀ r : Fin k, u r ∈ fnnSpace d σ) :
    ∃ (m : ℕ) (W : Fin m → Fin d → ℝ) (b : Fin m → ℝ) (C : Fin k → Fin m → ℝ),
      ∀ (x : Fin d → ℝ) (r : Fin k), (Layer.shallow σ W b C).eval x r = u r x := by
  choose m W b c hnets using fun r => mem_fnnSpace_iff.mp (hu r)
  let mTotal : ℕ := Fintype.card (Σ r : Fin k, Fin (m r))
  let e : Fin mTotal ≃ Σ r : Fin k, Fin (m r) := (Fintype.equivFin _).symm
  refine ⟨mTotal, fun j => W (e j).1 (e j).2, fun j => b (e j).1 (e j).2,
    fun r j => if (e j).1 = r then c (e j).1 (e j).2 else 0, fun x r => ?_⟩
  rw [Layer.shallow_eval]
  rw [Fintype.sum_equiv e _
    (fun p : (Σ r₀ : Fin k, Fin (m r₀)) =>
      (if p.1 = r then c p.1 p.2 else 0) *
        σ ((∑ i : Fin d, W p.1 p.2 i * x i) + b p.1 p.2))
    (fun _ => rfl)]
  rw [Fintype.sum_sigma, Finset.sum_eq_single r]
  · simp only [↓reduceIte]
    exact hnets r x
  · intro r₀ _ hr₀
    simp [hr₀]
  · intro h
    exact absurd (Finset.mem_univ r) h

/-- **Vector-Valued LLPS Universal Approximation Theorem**: for any continuous
non-polynomial activation `σ`, compact `K ⊂ ℝ^d`, continuous `f : ℝ^d → ℝ^k` on `K`,
and `ε > 0`, there is a layer `Layer.shallow σ W b C` approximating `f` uniformly within
`ε` both coordinatewise and in the sup norm on `ℝ^k`. -/
theorem vector_llps_uat {d k : ℕ} {σ : ℝ → ℝ} (hσ : Continuous σ)
    (hnp : ¬ ∃ p : Polynomial ℝ, ∀ t : ℝ, σ t = p.eval t)
    {K : Set (Fin d → ℝ)} (hK : IsCompact K)
    (f : (Fin d → ℝ) → (Fin k → ℝ)) (hf : ContinuousOn f K) {ε : ℝ} (hε : 0 < ε) :
    ∃ (m : ℕ) (W : Fin m → Fin d → ℝ) (b : Fin m → ℝ) (C : Fin k → Fin m → ℝ),
      (∀ x ∈ K, ∀ r : Fin k, |f x r - (Layer.shallow σ W b C).eval x r| < ε) ∧
      (∀ x ∈ K, ‖f x - (Layer.shallow σ W b C).eval x‖ < ε) := by
  have hcoord : ∀ r : Fin k, ∃ u ∈ fnnSpace d σ, ∀ x ∈ K, |f x r - u x| < ε := by
    intro r
    exact llps_uat_anyDim hσ hnp hK (fun x => f x r)
      ((continuous_apply r).comp_continuousOn hf) hε
  choose u hu hbd using hcoord
  rcases exists_shallow_of_mem_fnnSpace hu with ⟨m, W, b, C, hnet⟩
  refine ⟨m, W, b, C, ?_, ?_⟩
  · intro x hx r
    rw [hnet x r]
    exact hbd r x hx
  · intro x hx
    rw [pi_norm_lt_iff hε]
    intro r
    rw [Pi.sub_apply, Real.norm_eq_abs, hnet x r]
    exact hbd r x hx

/-- **Complex-Valued LLPS Universal Approximation Theorem**: for any continuous
non-polynomial activation `σ`, compact `K ⊂ ℝ^d`, continuous `f : ℝ^d → ℂ` on `K`,
and `ε > 0`, there exist `uRe, uIm ∈ fnnSpace d σ` uniformly approximating `f` within
`ε` on `K`. -/
theorem complex_llps_uat {d : ℕ} {σ : ℝ → ℝ} (hσ : Continuous σ)
    (hnp : ¬ ∃ p : Polynomial ℝ, ∀ t : ℝ, σ t = p.eval t)
    {K : Set (Fin d → ℝ)} (hK : IsCompact K)
    (f : (Fin d → ℝ) → ℂ) (hf : ContinuousOn f K) {ε : ℝ} (hε : 0 < ε) :
    ∃ uRe ∈ fnnSpace d σ, ∃ uIm ∈ fnnSpace d σ,
      ∀ x ∈ K, ‖f x - ((uRe x : ℂ) + (uIm x : ℂ) * Complex.I)‖ < ε := by
  rcases llps_uat_anyDim hσ hnp hK (fun x => (f x).re)
      (Complex.continuous_re.comp_continuousOn hf) (half_pos hε) with ⟨uRe, huRe, hbdRe⟩
  rcases llps_uat_anyDim hσ hnp hK (fun x => (f x).im)
      (Complex.continuous_im.comp_continuousOn hf) (half_pos hε) with ⟨uIm, huIm, hbdIm⟩
  refine ⟨uRe, huRe, uIm, huIm, fun x hx => ?_⟩
  have htri := Complex.norm_le_abs_re_add_abs_im
    (f x - ((uRe x : ℂ) + (uIm x : ℂ) * Complex.I))
  simp only [Complex.sub_re, Complex.add_re, Complex.ofReal_re, Complex.mul_re,
    Complex.I_re, mul_zero, Complex.ofReal_im, Complex.I_im, mul_one, sub_zero, add_zero,
    Complex.sub_im, Complex.add_im, Complex.mul_im, zero_add] at htri
  linarith [hbdRe x hx, hbdIm x hx]

end VectorAndComplexUAT

/-! ## 2. Hornik (1991) `L^p` Universal Approximation Theorem -/

section HornikLpUAT

private lemma rpow_inv_le_add_one {M p : ℝ} (hM : 0 ≤ M) (hp : 1 ≤ p) :
    M ^ (1 / p) ≤ M + 1 := by
  have hp0 : 0 < p := lt_of_lt_of_le zero_lt_one hp
  have hinv_nonneg : 0 ≤ 1 / p := div_nonneg zero_le_one (le_of_lt hp0)
  have hinv_le : 1 / p ≤ 1 := div_le_one_of_le₀ hp (le_of_lt hp0)
  calc
    M ^ (1 / p) ≤ (M + 1) ^ (1 / p) := Real.rpow_le_rpow hM (by linarith) hinv_nonneg
    _ ≤ (M + 1) ^ (1 : ℝ) := Real.rpow_le_rpow_of_exponent_le (by linarith) hinv_le
    _ = M + 1 := Real.rpow_one _

/-- **Hornik (1991) `L^p` UAT for continuous targets**: for any continuous
non-polynomial activation `σ`, compact `K ⊂ ℝ^d`, Borel measure `μ` with `μ K < ⊤`,
real `p ≥ 1`, continuous `f` on `K`, and `ε > 0`, there is `u ∈ fnnSpace d σ`
approximating `f` within `ε` in both the `ENNReal` and real `L^p(K, μ)` norms. -/
theorem hornik_lp_uat_continuous {d : ℕ} {σ : ℝ → ℝ} (hσ : Continuous σ)
    (hnp : ¬ ∃ q : Polynomial ℝ, ∀ t : ℝ, σ t = q.eval t)
    {K : Set (Fin d → ℝ)} (hK : IsCompact K)
    {μ : Measure (Fin d → ℝ)} (hμK : μ K < ⊤)
    {p : ℝ} (hp : 1 ≤ p)
    (f : (Fin d → ℝ) → ℝ) (hf : ContinuousOn f K) {ε : ℝ} (hε : 0 < ε) :
    ∃ u ∈ fnnSpace d σ,
      (∫⁻ x in K, (ENNReal.ofReal |f x - u x|) ^ p ∂μ) ^ (1 / p) < ENNReal.ofReal ε ∧
      (∫ x in K, |f x - u x| ^ p ∂μ) ^ (1 / p) < ε := by
  have hp0 : 0 < p := lt_of_lt_of_le zero_lt_one hp
  have hinv_pos : 0 < 1 / p := div_pos zero_lt_one hp0
  set M : ℝ := (μ K).toReal
  have hM_nonneg : 0 ≤ M := ENNReal.toReal_nonneg
  have hM_eq : μ K = ENNReal.ofReal M := (ENNReal.ofReal_toReal (ne_of_lt hμK)).symm
  set δ : ℝ := ε / (2 * (M + 1))
  have hδ_pos : 0 < δ := div_pos hε (by positivity)
  rcases llps_uat_anyDim hσ hnp hK f hf hδ_pos with ⟨u, hu, hbd⟩
  have hu_cont : Continuous u := continuous_of_mem_fnnSpace hσ hu
  have hM_prod : M ^ (1 / p) * δ ≤ ε / 2 := by
    have hpow := rpow_inv_le_add_one hM_nonneg hp
    have hmul : M ^ (1 / p) * δ ≤ (M + 1) * δ :=
      mul_le_mul_of_nonneg_right hpow (le_of_lt hδ_pos)
    have hsimp : (M + 1) * δ = ε / 2 := by
      dsimp [δ]
      field_simp [show (M + 1 : ℝ) ≠ 0 by linarith]
    linarith
  refine ⟨u, hu, ?_, ?_⟩
  · have hlint_le : (∫⁻ x in K, (ENNReal.ofReal |f x - u x|) ^ p ∂μ) ≤
        (ENNReal.ofReal δ) ^ p * μ K := by
      calc
        (∫⁻ x in K, (ENNReal.ofReal |f x - u x|) ^ p ∂μ)
            ≤ ∫⁻ _ in K, (ENNReal.ofReal δ) ^ p ∂μ := by
              refine lintegral_mono_ae ?_
              filter_upwards [ae_restrict_mem hK.measurableSet] with x hx
              exact ENNReal.rpow_le_rpow
                (ENNReal.ofReal_le_ofReal (le_of_lt (hbd x hx))) (le_of_lt hp0)
        _ = (ENNReal.ofReal δ) ^ p * μ K := setLIntegral_const K _
    have hrpow_le :
        (∫⁻ x in K, (ENNReal.ofReal |f x - u x|) ^ p ∂μ) ^ (1 / p) ≤
        ENNReal.ofReal (M ^ (1 / p) * δ) := by
      calc
        (∫⁻ x in K, (ENNReal.ofReal |f x - u x|) ^ p ∂μ) ^ (1 / p)
            ≤ ((ENNReal.ofReal δ) ^ p * μ K) ^ (1 / p) :=
              ENNReal.rpow_le_rpow hlint_le (le_of_lt hinv_pos)
        _ = ((ENNReal.ofReal δ) ^ p) ^ (1 / p) * (μ K) ^ (1 / p) :=
              ENNReal.mul_rpow_of_nonneg _ _ (le_of_lt hinv_pos)
        _ = ENNReal.ofReal δ * (μ K) ^ (1 / p) := by
              rw [← ENNReal.rpow_mul, mul_one_div_cancel (ne_of_gt hp0), ENNReal.rpow_one]
        _ = ENNReal.ofReal δ * ENNReal.ofReal (M ^ (1 / p)) := by
              rw [hM_eq, ENNReal.ofReal_rpow_of_nonneg hM_nonneg (le_of_lt hinv_pos)]
        _ = ENNReal.ofReal (M ^ (1 / p) * δ) := by
              rw [mul_comm, ← ENNReal.ofReal_mul (Real.rpow_nonneg hM_nonneg _)]
    calc
      (∫⁻ x in K, (ENNReal.ofReal |f x - u x|) ^ p ∂μ) ^ (1 / p)
          ≤ ENNReal.ofReal (M ^ (1 / p) * δ) := hrpow_le
      _ ≤ ENNReal.ofReal (ε / 2) := ENNReal.ofReal_le_ofReal hM_prod
      _ < ENNReal.ofReal ε := (ENNReal.ofReal_lt_ofReal_iff hε).mpr (half_lt_self hε)
  · have hfin : IsFiniteMeasure (μ.restrict K) := ⟨by simp [hμK]⟩
    have hcont_pow : ContinuousOn (fun x => |f x - u x| ^ p) K :=
      ((hf.sub hu_cont.continuousOn).abs).rpow_const fun _ _ => Or.inr (le_of_lt hp0)
    have hint_pow : Integrable (fun x => |f x - u x| ^ p) (μ.restrict K) := by
      refine (integrable_const (δ ^ p)).mono'
        (hcont_pow.aestronglyMeasurable hK.measurableSet) ?_
      filter_upwards [ae_restrict_mem hK.measurableSet] with x hx
      rw [Real.norm_eq_abs, abs_of_nonneg (Real.rpow_nonneg (abs_nonneg _) p)]
      exact Real.rpow_le_rpow (abs_nonneg _) (le_of_lt (hbd x hx)) (le_of_lt hp0)
    have hint_nonneg : 0 ≤ ∫ x in K, |f x - u x| ^ p ∂μ :=
      setIntegral_nonneg hK.measurableSet fun x _ => Real.rpow_nonneg (abs_nonneg _) p
    have hint_le : (∫ x in K, |f x - u x| ^ p ∂μ) ≤ M * δ ^ p := by
      have hle : (∫ x in K, |f x - u x| ^ p ∂μ) ≤ ∫ _ in K, δ ^ p ∂μ := by
        refine integral_mono_ae hint_pow (integrable_const (δ ^ p)) ?_
        filter_upwards [ae_restrict_mem hK.measurableSet] with x hx
        exact Real.rpow_le_rpow (abs_nonneg _) (le_of_lt (hbd x hx)) (le_of_lt hp0)
      simpa [setIntegral_const, Measure.real, smul_eq_mul, M] using hle
    calc
      (∫ x in K, |f x - u x| ^ p ∂μ) ^ (1 / p)
          ≤ (M * δ ^ p) ^ (1 / p) :=
            Real.rpow_le_rpow hint_nonneg hint_le (le_of_lt hinv_pos)
      _ = M ^ (1 / p) * (δ ^ p) ^ (1 / p) :=
            Real.mul_rpow hM_nonneg (Real.rpow_nonneg (le_of_lt hδ_pos) p)
      _ = M ^ (1 / p) * δ := by
            rw [← Real.rpow_mul (le_of_lt hδ_pos), mul_one_div_cancel (ne_of_gt hp0),
              Real.rpow_one]
      _ ≤ ε / 2 := hM_prod
      _ < ε := half_lt_self hε

/-- **`L^p` approximation on compact sets** (compare `hornik_lp_uat_of_bounded`): for any
continuous non-polynomial activation `σ`, compact `K ⊂ ℝ^d`, Borel measure `μ` with
`IsFiniteMeasure (μ.restrict K)`, `1 ≤ p < ∞`, arbitrary `f : Lp ℝ p (μ.restrict K)`,
and `ε > 0`, there is `u ∈ fnnSpace d σ` approximating `f` within `ε` in
`Lp ℝ p (μ.restrict K)`. -/
theorem hornik_lp_uat {d : ℕ} {σ : ℝ → ℝ} (hσ : Continuous σ)
    (hnp : ¬ ∃ q : Polynomial ℝ, ∀ t : ℝ, σ t = q.eval t)
    {K : Set (Fin d → ℝ)} (hK : IsCompact K)
    {μ : Measure (Fin d → ℝ)} [IsFiniteMeasure (μ.restrict K)]
    {p : ℝ≥0∞} (hp1 : 1 ≤ p) (hp_top : p ≠ ⊤)
    (f : Lp ℝ p (μ.restrict K)) {ε : ℝ} (hε : 0 < ε) :
    ∃ u ∈ fnnSpace d σ, ∃ hu : MemLp u p (μ.restrict K),
      ‖f - hu.toLp u‖ < ε ∧
      eLpNorm (fun x => f x - u x) p (μ.restrict K) < ENNReal.ofReal ε := by
  let ν : Measure (Fin d → ℝ) := μ.restrict K
  have hν_fin : IsFiniteMeasure ν := inferInstance
  have hμK_lt : μ K < ⊤ := by
    have h := measure_lt_top ν Set.univ
    simpa [ν] using h
  have hf_mem : MemLp (f : (Fin d → ℝ) → ℝ) p ν := Lp.memLp f
  have hhalf_ne : ENNReal.ofReal (ε / 2) ≠ 0 := by
    simp [ENNReal.ofReal_eq_zero, not_le.mpr (half_pos hε)]
  rcases hf_mem.exists_boundedContinuous_eLpNorm_sub_le hp_top hhalf_ne with
    ⟨g, hfg, hg_mem⟩
  have hpReal_ge : 1 ≤ p.toReal := by
    have h := ENNReal.toReal_mono hp_top hp1
    simpa using h
  have hpReal_pos : 0 < p.toReal := lt_of_lt_of_le zero_lt_one hpReal_ge
  have hinv_pos : 0 < 1 / p.toReal := div_pos zero_lt_one hpReal_pos
  set M : ℝ := (μ K).toReal
  have hM_nonneg : 0 ≤ M := ENNReal.toReal_nonneg
  set δ : ℝ := ε / (4 * (M + 1))
  have hδ_pos : 0 < δ := div_pos hε (by positivity)
  rcases llps_uat_anyDim hσ hnp hK (g : (Fin d → ℝ) → ℝ) g.continuous.continuousOn hδ_pos with
    ⟨u, hu, hbd⟩
  have hu_cont : Continuous u := continuous_of_mem_fnnSpace hσ hu
  rcases hK.exists_bound_of_continuousOn hu_cont.continuousOn with ⟨Cu, hCu⟩
  have hu_mem : MemLp u p ν := by
    refine MemLp.of_bound hu_cont.aestronglyMeasurable Cu ?_
    filter_upwards [ae_restrict_mem hK.measurableSet] with x hx
    exact hCu x hx
  have hgu_eLp : eLpNorm (fun x => (g : (Fin d → ℝ) → ℝ) x - u x) p ν ≤
      ENNReal.ofReal (ε / 4) := by
    have hle := eLpNorm_le_of_ae_bound (p := p) (μ := ν)
      (g.continuous.sub hu_cont).aestronglyMeasurable (C := δ) (by
        filter_upwards [ae_restrict_mem hK.measurableSet] with x hx
        rw [Real.norm_eq_abs]
        exact le_of_lt (hbd x hx))
    have hν_univ : ν Set.univ = ENNReal.ofReal M := by
      simp [ν, M, ENNReal.ofReal_toReal (ne_of_lt hμK_lt)]
    have hM_prod : M ^ (1 / p.toReal) * δ ≤ ε / 4 := by
      have hpow := rpow_inv_le_add_one hM_nonneg hpReal_ge
      have hmul : M ^ (1 / p.toReal) * δ ≤ (M + 1) * δ :=
        mul_le_mul_of_nonneg_right hpow (le_of_lt hδ_pos)
      have hsimp : (M + 1) * δ = ε / 4 := by
        dsimp [δ]
        field_simp [show (M + 1 : ℝ) ≠ 0 by linarith]
      linarith
    calc
      eLpNorm (fun x => (g : (Fin d → ℝ) → ℝ) x - u x) p ν
          ≤ ν Set.univ ^ (1 / p.toReal) * ENNReal.ofReal δ := by
            simpa [Pi.sub_def, one_div] using hle
      _ = ENNReal.ofReal (M ^ (1 / p.toReal)) * ENNReal.ofReal δ := by
            rw [hν_univ, ENNReal.ofReal_rpow_of_nonneg hM_nonneg (le_of_lt hinv_pos)]
      _ = ENNReal.ofReal (M ^ (1 / p.toReal) * δ) := by
            rw [← ENNReal.ofReal_mul (Real.rpow_nonneg hM_nonneg _)]
      _ ≤ ENNReal.ofReal (ε / 4) := ENNReal.ofReal_le_ofReal hM_prod
  have hfu_eLp : eLpNorm (fun x => f x - u x) p ν < ENNReal.ofReal ε := by
    have hsplit : (fun x => f x - u x) =
        ((f : (Fin d → ℝ) → ℝ) - (g : (Fin d → ℝ) → ℝ)) +
        (fun x => (g : (Fin d → ℝ) → ℝ) x - u x) := by
      ext x
      simp only [Pi.add_apply, Pi.sub_apply]
      ring
    have htri : eLpNorm (fun x => f x - u x) p ν ≤
        eLpNorm ((f : (Fin d → ℝ) → ℝ) - (g : (Fin d → ℝ) → ℝ)) p ν +
        eLpNorm (fun x => (g : (Fin d → ℝ) → ℝ) x - u x) p ν := by
      rw [hsplit]
      exact eLpNorm_add_le hp1
    have hsum_le : eLpNorm (fun x => f x - u x) p ν ≤ ENNReal.ofReal (3 * ε / 4) := by
      calc
        eLpNorm (fun x => f x - u x) p ν
            ≤ ENNReal.ofReal (ε / 2) + ENNReal.ofReal (ε / 4) := add_le_add hfg hgu_eLp
              |>.trans' htri
        _ = ENNReal.ofReal (ε / 2 + ε / 4) :=
              (ENNReal.ofReal_add (le_of_lt (half_pos hε)) (by positivity)).symm
        _ = ENNReal.ofReal (3 * ε / 4) := by ring_nf
    exact lt_of_le_of_lt hsum_le
      ((ENNReal.ofReal_lt_ofReal_iff hε).mpr (by linarith))
  refine ⟨u, hu, hu_mem, ?_, hfu_eLp⟩
  rw [Lp.norm_def]
  have hae : (⇑(f - hu_mem.toLp u) : (Fin d → ℝ) → ℝ) =ᵐ[ν] fun x => f x - u x := by
    filter_upwards [Lp.coeFn_sub f (hu_mem.toLp u), hu_mem.coeFn_toLp] with x hx1 hx2
    simp only [Pi.sub_apply] at hx1
    rw [hx1, hx2]
  rw [eLpNorm_congr_ae hae]
  have hlt := ENNReal.toReal_strict_mono ENNReal.ofReal_ne_top hfu_eLp
  rwa [ENNReal.toReal_ofReal (le_of_lt hε)] at hlt

end HornikLpUAT

/-! ## 3. Hornik--Stinchcombe--White (1990) `C^1` Derivative UAT -/

section HornikStinchcombeWhiteC1

/-- If `σ : ℝ → ℝ` is `C^1` and not a polynomial, then `deriv σ` is continuous and
not a polynomial. -/
theorem deriv_not_polynomial_of_not_polynomial {σ : ℝ → ℝ}
    (hσ : ContDiff ℝ 1 σ) (hnp : ¬ ∃ p : Polynomial ℝ, ∀ t : ℝ, σ t = p.eval t) :
    Continuous (deriv σ) ∧ ¬ ∃ p : Polynomial ℝ, ∀ t : ℝ, deriv σ t = p.eval t := by
  refine ⟨hσ.continuous_deriv (by simp), ?_⟩
  rintro ⟨p, hp⟩
  obtain ⟨q, rfl⟩ : ∃ q : Polynomial ℝ, q.derivative = p := by
    clear hp
    induction p using Polynomial.induction_on' with
    | add p₁ p₂ h₁ h₂ =>
      obtain ⟨⟨q₁, rfl⟩, q₂, rfl⟩ := h₁, h₂
      exact ⟨q₁ + q₂, Polynomial.derivative_add⟩
    | monomial n a =>
      refine ⟨Polynomial.monomial (n + 1) (a / (n + 1)), ?_⟩
      rw [Polynomial.derivative_monomial, Nat.add_sub_cancel]
      push_cast
      rw [div_mul_cancel₀ a (by positivity)]
  have hderiv : ∀ t, HasDerivAt (fun x => σ x - q.eval x) 0 t := fun t => by
    have h := ((hσ.differentiable (by simp) t).hasDerivAt).sub (q.hasDerivAt t)
    rw [hp t, sub_self] at h
    exact h
  refine hnp ⟨q + Polynomial.C (σ 0 - q.eval 0), fun t => ?_⟩
  have := is_const_of_deriv_eq_zero (fun t => (hderiv t).differentiableAt)
    (fun t => (hderiv t).deriv) t 0
  simp only [Polynomial.eval_add, Polynomial.eval_C]
  linarith

private lemma hasDerivAt_singleUnit_one {σ : ℝ → ℝ} (hσ : ContDiff ℝ 1 σ)
    (c w b t : ℝ) :
    HasDerivAt (fun x : ℝ => c * σ (w * x + b)) (c * (deriv σ (w * t + b) * w)) t := by
  have hσ_diff : Differentiable ℝ σ := hσ.differentiable (by simp)
  have haff : HasDerivAt (fun x : ℝ => w * x + b) w t := by
    simpa using ((hasDerivAt_id t).const_mul w).add_const b
  exact ((hσ_diff (w * t + b)).hasDerivAt.comp t haff).const_mul c

private lemma differentiable_one_of_mem_fnnSpace {σ : ℝ → ℝ} (hσ : ContDiff ℝ 1 σ)
    {u : (Fin 1 → ℝ) → ℝ} (hu : u ∈ fnnSpace 1 σ) :
    Differentiable ℝ (fun t : ℝ => u (fun _ => t)) := by
  rcases hu with ⟨m, netW, netB, netC, hnet⟩
  have heq : (fun t : ℝ => u (fun _ => t)) = fun t =>
      ∑ j : Fin m, netC j * σ (netW j 0 * t + netB j) := by
    ext t
    rw [← hnet (fun _ => t)]
    simp [Layer.shallowScalar_eval]
  rw [heq]
  intro t
  have hsum := HasDerivAt.fun_sum fun j (_ : j ∈ (Finset.univ : Finset (Fin m))) =>
    hasDerivAt_singleUnit_one hσ (netC j) (netW j 0) (netB j) t
  exact hsum.differentiableAt

/-- **Hornik--Stinchcombe--White (1990) 1D `C^1` UAT**: for any `C^1` non-polynomial
activation `σ`, interval `[a, b]` (`a ≤ b`), `C^1` target `g : ℝ → ℝ`, and `ε > 0`,
there exists a single-hidden-layer network simultaneously approximating `g` and
`deriv g` uniformly within `ε` on `[a, b]`. -/
theorem hsw_c1_oneDim_uat {σ : ℝ → ℝ} (hσ : ContDiff ℝ 1 σ)
    (hnp : ¬ ∃ p : Polynomial ℝ, ∀ t : ℝ, σ t = p.eval t)
    {a b : ℝ} (hab : a ≤ b) {g : ℝ → ℝ} (hg : ContDiff ℝ 1 g)
    {ε : ℝ} (hε : 0 < ε) :
    ∃ (m : ℕ) (netW : Fin m → Fin 1 → ℝ) (netB netC : Fin m → ℝ),
      ∀ x ∈ Set.Icc a b,
        |g x - (Layer.shallowScalar σ netW netB netC).eval (fun _ => x) 0| < ε ∧
        |deriv g x -
          deriv (fun t => (Layer.shallowScalar σ netW netB netC).eval (fun _ => t) 0) x| < ε := by
  obtain ⟨hdσ_cont, hdσ_np⟩ := deriv_not_polynomial_of_not_polynomial hσ hnp
  obtain ⟨s₀, hs₀⟩ : ∃ s₀ : ℝ, σ s₀ ≠ 0 := by
    by_contra! h
    exact hnp ⟨0, fun t => by simp [h t]⟩
  set L : ℝ := max (b - a) 1
  have hL : 1 ≤ L := le_max_right _ _
  have hη : 0 < ε / (2 * L) := by positivity
  have hηε : ε / (2 * L) < ε := div_lt_self hε (by linarith)
  -- A network with activation `σ'` is close to `g'`.
  obtain ⟨v, ⟨m, W, B, c, hnet⟩, hg'⟩ :=
    llps_oneDim_uat hdσ_cont hdσ_np a b (deriv g) (hg.continuous_deriv (by simp)).continuousOn hη
  let F : (Fin m → ℝ) → ℝ → ℝ := fun w x => ∑ j, c j * deriv σ (w j * x + B j)
  have hF : Continuous fun q : (Fin m → ℝ) × ℝ => |deriv g q.2 - F q.1 q.2| := by
    have := hg.continuous_deriv (by simp)
    fun_prop
  -- This persists for nearby weights, so we may take all weights nonzero.
  have hnear : ∀ᶠ w in 𝓝 fun j => W j 0, ∀ x ∈ Set.Icc a b,
      |deriv g x - F w x| < ε / (2 * L) := by
    refine isCompact_Icc.eventually_forall_of_forall_eventually fun x hx =>
      hF.continuousAt.eventually_lt continuousAt_const ?_
    simpa [F, ← hnet, Layer.shallowScalar_eval] using hg' x hx
  obtain ⟨w, hw₀, hw⟩ := ((dense_pi Set.univ fun (_ : Fin m) _ =>
    dense_compl_singleton (0 : ℝ)).inter_nhds_nonempty hnear)
  -- With nonzero weights the network has an antiderivative with activation `σ`.
  let G : ℝ → ℝ := fun x => ∑ j, c j / w j * σ (w j * x + B j)
  have hG : ∀ x, HasDerivAt G (F w x) x := fun x => by
    refine HasDerivAt.fun_sum fun j _ => ?_
    convert hasDerivAt_singleUnit_one hσ (c j / w j) (w j) (B j) x using 1
    have : w j ≠ 0 := hw₀ j trivial
    field_simp
  have hmem : (fun x : Fin 1 → ℝ => G (x 0) + (g a - G a)) ∈ fnnSpace 1 σ := by
    have h := mem_fnnSpace_add (mem_fnnSpace_finset_sum Finset.univ _ fun j _ =>
      mem_fnnSpace_singleUnit σ (c j / w j) (fun _ : Fin 1 => w j) (B j))
      (mem_fnnSpace_singleUnit σ ((g a - G a) / σ s₀) (0 : Fin 1 → ℝ) s₀)
    convert h using 1
    ext x
    simp [G, div_mul_cancel₀ _ hs₀]
  obtain ⟨m', W', B', c', hu⟩ := hmem
  refine ⟨m', W', B', c', fun x hx => ?_⟩
  simp only [hu]
  rw [((hG x).add_const (g a - G a)).deriv]
  refine ⟨?_, (hw x hx).trans hηε⟩
  have hmvt := Convex.norm_image_sub_le_of_norm_hasDerivWithin_le
    (fun t _ => (((hg.differentiable (by simp) t).hasDerivAt).sub (hG t)).hasDerivWithinAt)
    (fun t ht => (hw t ht).le) (convex_Icc a b) ⟨le_rfl, hab⟩ hx
  calc |g x - (G x + (g a - G a))| = ‖(g x - G x) - (g a - G a)‖ := by
        rw [Real.norm_eq_abs]; ring_nf
    _ ≤ ε / (2 * L) * ‖x - a‖ := hmvt
    _ ≤ ε / (2 * L) * L := by
        gcongr
        rw [Real.norm_of_nonneg (sub_nonneg.mpr hx.1)]
        exact (sub_le_sub_right hx.2 a).trans (le_max_left _ _)
    _ < ε := by field_simp; linarith

/-- The dot product `x ↦ ∑ i, w i * x i` as a continuous linear map on `Fin d → ℝ`. -/
private def dotCLM {d : ℕ} (w : Fin d → ℝ) : (Fin d → ℝ) →L[ℝ] ℝ :=
  ∑ i : Fin d, w i • ContinuousLinearMap.proj (R := ℝ) (φ := fun _ : Fin d => ℝ) i

private lemma dotCLM_apply {d : ℕ} (w x : Fin d → ℝ) :
    dotCLM w x = ∑ i : Fin d, w i * x i := by
  simp [dotCLM, smul_eq_mul]

private lemma hasFDerivAt_comp_dot {d : ℕ} {φ : ℝ → ℝ} (hφ : Differentiable ℝ φ)
    (w x : Fin d → ℝ) :
    HasFDerivAt (fun y : Fin d → ℝ => φ (∑ i : Fin d, w i * y i))
      (deriv φ (∑ i : Fin d, w i * x i) • dotCLM w) x := by
  have heq : (fun y : Fin d → ℝ => φ (∑ i : Fin d, w i * y i)) = φ ∘ dotCLM w := by
    ext y
    simp [dotCLM_apply]
  rw [heq, ← dotCLM_apply w x]
  exact (hφ (dotCLM w x)).hasDerivAt.comp_hasFDerivAt x (dotCLM w).hasFDerivAt

/-- **Hornik--Stinchcombe--White (1990) `C^1` Ridge-Sum UAT**: simultaneous uniform
approximation of values and Fréchet derivatives for any finite sum of `C^1` ridge
functions `∑ k, φ_k(⟨w_k, x⟩)` on any compact `K ⊂ ℝ^d`. -/
theorem hsw_c1_ridge_sum_uat {d r : ℕ} {σ : ℝ → ℝ} (hσ : ContDiff ℝ 1 σ)
    (hnp : ¬ ∃ p : Polynomial ℝ, ∀ t : ℝ, σ t = p.eval t)
    {K : Set (Fin d → ℝ)} (hK : IsCompact K)
    (φ : Fin r → ℝ → ℝ) (hφ : ∀ k : Fin r, ContDiff ℝ 1 (φ k))
    (w : Fin r → Fin d → ℝ) {ε : ℝ} (hε : 0 < ε) :
    let f : (Fin d → ℝ) → ℝ := fun x => ∑ k : Fin r, φ k (∑ i : Fin d, w k i * x i)
    ∃ u ∈ fnnSpace d σ,
      ∀ x ∈ K, |f x - u x| < ε ∧ ‖fderiv ℝ f x - fderiv ℝ u x‖ < ε := by
  intro f
  have hterm : ∀ k : Fin r,
      ∃ uk ∈ fnnSpace d σ,
        Differentiable ℝ uk ∧
        ∀ x ∈ K,
          |φ k (∑ i : Fin d, w k i * x i) - uk x| < ε / ((r : ℝ) + 1) ∧
          ‖fderiv ℝ (fun y : Fin d → ℝ => φ k (∑ i : Fin d, w k i * y i)) x -
            fderiv ℝ uk x‖ < ε / ((r : ℝ) + 1) := by
    intro k
    have htol_pos : 0 < ε / ((r : ℝ) + 1) := div_pos hε (by positivity)
    rcases hK.exists_bound_of_continuousOn (continuous_dot (w k)).continuousOn with ⟨R, hR⟩
    set R' : ℝ := max R 0
    have hR'_nonneg : 0 ≤ R' := le_max_right R 0
    set η : ℝ := (ε / ((r : ℝ) + 1)) / (‖dotCLM (w k)‖ + 1)
    have hη_pos : 0 < η := div_pos htol_pos (by positivity)
    have hη_le : η ≤ ε / ((r : ℝ) + 1) := by
      dsimp [η]
      exact div_le_self (le_of_lt htol_pos) (by linarith [norm_nonneg (dotCLM (w k))])
    rcases hsw_c1_oneDim_uat hσ hnp (by linarith : -R' ≤ R') (hφ k) hη_pos with
      ⟨mk, netkW, netkB, netkC, hbd_k⟩
    let u1 : (Fin 1 → ℝ) → ℝ := fun y => (Layer.shallowScalar σ netkW netkB netkC).eval y 0
    have hu1_mem : u1 ∈ fnnSpace 1 σ := ⟨mk, netkW, netkB, netkC, fun _ => rfl⟩
    let uk : (Fin d → ℝ) → ℝ := fun x => u1 (fun _ => ∑ i : Fin d, w k i * x i)
    have huk_mem : uk ∈ fnnSpace d σ := mem_fnnSpace_comp_dot hu1_mem (w k)
    have hu1_diff : Differentiable ℝ (fun t : ℝ => u1 (fun _ => t)) :=
      differentiable_one_of_mem_fnnSpace hσ hu1_mem
    have huk_fderiv : ∀ x : Fin d → ℝ,
        HasFDerivAt uk (deriv (fun t => u1 (fun _ => t)) (∑ i : Fin d, w k i * x i) •
          dotCLM (w k)) x :=
      fun x => hasFDerivAt_comp_dot hu1_diff (w k) x
    have hφk_fderiv : ∀ x : Fin d → ℝ,
        HasFDerivAt (fun y : Fin d → ℝ => φ k (∑ i : Fin d, w k i * y i))
          (deriv (φ k) (∑ i : Fin d, w k i * x i) • dotCLM (w k)) x :=
      fun x => hasFDerivAt_comp_dot ((hφ k).differentiable (by simp)) (w k) x
    refine ⟨uk, huk_mem, fun x => (huk_fderiv x).differentiableAt, fun x hx => ?_⟩
    have hdot_mem : (∑ i : Fin d, w k i * x i) ∈ Set.Icc (-R') R' := by
      have h := hR x hx
      rw [Real.norm_eq_abs] at h
      exact abs_le.mp (le_trans h (le_max_left R 0))
    obtain ⟨hval, hder⟩ := hbd_k (∑ i : Fin d, w k i * x i) hdot_mem
    constructor
    · exact lt_of_lt_of_le hval hη_le
    · rw [(hφk_fderiv x).fderiv, (huk_fderiv x).fderiv]
      have hsub_clm : deriv (φ k) (∑ i : Fin d, w k i * x i) • dotCLM (w k) -
          deriv (fun t => u1 (fun _ => t)) (∑ i : Fin d, w k i * x i) • dotCLM (w k) =
          (deriv (φ k) (∑ i : Fin d, w k i * x i) -
            deriv (fun t => u1 (fun _ => t)) (∑ i : Fin d, w k i * x i)) • dotCLM (w k) :=
        (sub_smul _ _ _).symm
      rw [hsub_clm, norm_smul, Real.norm_eq_abs]
      have hlt : |deriv (φ k) (∑ i : Fin d, w k i * x i) -
          deriv (fun t => u1 (fun _ => t)) (∑ i : Fin d, w k i * x i)| * ‖dotCLM (w k)‖ ≤
          η * ‖dotCLM (w k)‖ :=
        mul_le_mul_of_nonneg_right (le_of_lt hder) (norm_nonneg _)
      have hstrict : η * ‖dotCLM (w k)‖ < ε / ((r : ℝ) + 1) := by
        dsimp [η]
        have hpos : 0 < ‖dotCLM (w k)‖ + 1 := by positivity
        rw [div_mul_eq_mul_div, div_lt_iff₀ hpos]
        nlinarith
      exact lt_of_le_of_lt hlt hstrict
  choose uk huk_mem huk_diff huk_bd using hterm
  let u : (Fin d → ℝ) → ℝ := fun x => ∑ k : Fin r, uk k x
  have hu_mem : u ∈ fnnSpace d σ :=
    mem_fnnSpace_finset_sum Finset.univ uk fun k _ => huk_mem k
  refine ⟨u, hu_mem, fun x hx => ?_⟩
  have hsum_bound : (r : ℝ) * (ε / ((r : ℝ) + 1)) < ε := by
    have hpos : (0 : ℝ) < (r : ℝ) + 1 := by positivity
    rw [mul_div_assoc', div_lt_iff₀ hpos]
    nlinarith
  constructor
  · have hsub : f x - u x = ∑ k : Fin r, (φ k (∑ i : Fin d, w k i * x i) - uk k x) := by
      simp [f, u, Finset.sum_sub_distrib]
    rw [hsub]
    calc
      |∑ k : Fin r, (φ k (∑ i : Fin d, w k i * x i) - uk k x)|
          ≤ ∑ k : Fin r, |φ k (∑ i : Fin d, w k i * x i) - uk k x| :=
            Finset.abs_sum_le_sum_abs _ _
      _ ≤ ∑ _k : Fin r, (ε / ((r : ℝ) + 1)) :=
            Finset.sum_le_sum fun k _ => le_of_lt (huk_bd k x hx).1
      _ = (r : ℝ) * (ε / ((r : ℝ) + 1)) := by simp
      _ < ε := hsum_bound
  · have hf_deriv : fderiv ℝ f x =
        ∑ k : Fin r, fderiv ℝ (fun y : Fin d → ℝ => φ k (∑ i : Fin d, w k i * y i)) x := by
      refine fderiv_fun_sum fun k _ => ?_
      exact (hasFDerivAt_comp_dot ((hφ k).differentiable (by simp)) (w k) x).differentiableAt
    have hu_deriv : fderiv ℝ u x = ∑ k : Fin r, fderiv ℝ (uk k) x :=
      fderiv_fun_sum fun k _ => huk_diff k x
    rw [hf_deriv, hu_deriv, ← Finset.sum_sub_distrib]
    calc
      ‖∑ k : Fin r,
          (fderiv ℝ (fun y : Fin d → ℝ => φ k (∑ i : Fin d, w k i * y i)) x -
            fderiv ℝ (uk k) x)‖
          ≤ ∑ k : Fin r,
              ‖fderiv ℝ (fun y : Fin d → ℝ => φ k (∑ i : Fin d, w k i * y i)) x -
                fderiv ℝ (uk k) x‖ := norm_sum_le _ _
      _ ≤ ∑ _k : Fin r, (ε / ((r : ℝ) + 1)) :=
            Finset.sum_le_sum fun k _ => le_of_lt (huk_bd k x hx).2
      _ = (r : ℝ) * (ε / ((r : ℝ) + 1)) := by simp
      _ < ε := hsum_bound

end HornikStinchcombeWhiteC1

/-! ## 4. Barron (1993) / Maurey Dimension-Independent `O(B / √m)` `L^2` Rate -/

section BarronMaurey

/-- Terms chosen one after another: if the weighted mean of the vectors `x j` is `0`, then there are
`m` of them whose sum has squared norm at most `m` times the weighted mean of `‖x j‖²`. -/
private lemma exists_norm_sum_sq_le {E ι : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    [Fintype ι] {p : ι → ℝ} (hp : ∀ j, 0 ≤ p j) (hp1 : ∑ j, p j = 1) {x : ι → E}
    (hx : ∑ j, p j • x j = 0) :
    ∀ m : ℕ, ∃ idx : Fin m → ι, ‖∑ r, x (idx r)‖ ^ 2 ≤ m * ∑ j, p j * ‖x j‖ ^ 2
  | 0 => ⟨Fin.elim0, by simp⟩
  | m + 1 => by
    obtain ⟨idx, hidx⟩ := exists_norm_sum_sq_le hp hp1 hx m
    set S := ∑ r, x (idx r)
    set V := ∑ j, p j * ‖x j‖ ^ 2 with hV
    have hmean : ∑ j, p j * ‖S + x j‖ ^ 2 = ‖S‖ ^ 2 + V := by
      have h : ∀ j, p j * ‖S + x j‖ ^ 2 = p j * ‖S‖ ^ 2 + 2 * ⟪S, p j • x j⟫ + p j * ‖x j‖ ^ 2 :=
        fun j => by rw [norm_add_sq_real, real_inner_smul_right]; ring
      simp_rw [h, Finset.sum_add_distrib, ← Finset.sum_mul, ← Finset.mul_sum, ← inner_sum, hx, hp1,
        inner_zero_right, hV]
      ring
    obtain ⟨j, hj⟩ : ∃ j, ‖S + x j‖ ^ 2 ≤ ‖S‖ ^ 2 + V := by
      by_contra! h
      obtain ⟨i, -, hi⟩ := Finset.exists_ne_zero_of_sum_ne_zero (hp1.trans_ne one_ne_zero)
      refine lt_irrefl (‖S‖ ^ 2 + V) ?_
      calc ‖S‖ ^ 2 + V = ∑ j, p j * (‖S‖ ^ 2 + V) := by rw [← Finset.sum_mul, hp1, one_mul]
        _ < ∑ j, p j * ‖S + x j‖ ^ 2 :=
          Finset.sum_lt_sum (fun j _ => mul_le_mul_of_nonneg_left (h j).le (hp j))
            ⟨i, Finset.mem_univ i, mul_lt_mul_of_pos_left (h i) ((hp i).lt_of_ne' hi)⟩
        _ = _ := hmean
    refine ⟨Fin.snoc idx j, ?_⟩
    simp only [Fin.sum_univ_castSucc, Fin.snoc_castSucc, Fin.snoc_last]
    push_cast
    linarith

/-- **Maurey's Empirical Approximation Bound**: for any real inner product space `E`,
finite dictionary `G : Fin N → E` bounded by `‖G j‖ ≤ B`, convex combination
`f = ∑ j, p j • G j`, and `m ≥ 1`, there exists an `m`-term empirical average
achieving squared error `≤ (B ^ 2 - ‖f‖ ^ 2) / m ≤ B ^ 2 / m`. -/
theorem maurey_empirical_bound {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    {N m : ℕ} (hm : 1 ≤ m) (G : Fin N → E) {B : ℝ} (_hB_nonneg : 0 ≤ B)
    (hG : ∀ j : Fin N, ‖G j‖ ≤ B)
    (p : Fin N → ℝ) (hp_nonneg : ∀ j : Fin N, 0 ≤ p j) (hp_sum : ∑ j : Fin N, p j = 1) :
    let f : E := ∑ j : Fin N, p j • G j
    ∃ idx : Fin m → Fin N,
      ‖f - (1 / (m : ℝ)) • ∑ r : Fin m, G (idx r)‖ ^ 2 ≤ (B ^ 2 - ‖f‖ ^ 2) / (m : ℝ) ∧
      ‖f - (1 / (m : ℝ)) • ∑ r : Fin m, G (idx r)‖ ^ 2 ≤ B ^ 2 / (m : ℝ) := by
  intro f
  have hm₀ : (0 : ℝ) < m := Nat.cast_pos.mpr hm
  have hmean : ∑ j, p j • (f - G j) = 0 := by
    simp only [smul_sub, Finset.sum_sub_distrib, ← Finset.sum_smul, hp_sum, one_smul]
    exact sub_self f
  have hvar : ∑ j, p j * ‖f - G j‖ ^ 2 ≤ B ^ 2 - ‖f‖ ^ 2 := by
    calc ∑ j, p j * ‖f - G j‖ ^ 2
        ≤ ∑ j, (p j * (‖f‖ ^ 2 + B ^ 2) - 2 * ⟪f, p j • G j⟫) := by
          refine Finset.sum_le_sum fun j _ => ?_
          rw [norm_sub_sq_real, real_inner_smul_right]
          nlinarith [mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (norm_nonneg _) (hG j) 2)
            (hp_nonneg j)]
      _ = (‖f‖ ^ 2 + B ^ 2) - 2 * ⟪f, f⟫ := by
          rw [Finset.sum_sub_distrib, ← Finset.sum_mul, hp_sum, one_mul, ← Finset.mul_sum,
            ← inner_sum]
      _ = B ^ 2 - ‖f‖ ^ 2 := by rw [real_inner_self_eq_norm_sq]; ring
  obtain ⟨idx, hidx⟩ := exists_norm_sum_sq_le hp_nonneg hp_sum hmean m
  have h : ‖f - (1 / (m : ℝ)) • ∑ r, G (idx r)‖ ^ 2 ≤ (B ^ 2 - ‖f‖ ^ 2) / m := by
    have hf : f - (1 / (m : ℝ)) • ∑ r, G (idx r) = (1 / (m : ℝ)) • ∑ r, (f - G (idx r)) := by
      rw [Finset.sum_sub_distrib, Finset.sum_const, Finset.card_univ, Fintype.card_fin,
        smul_sub, ← Nat.cast_smul_eq_nsmul ℝ, smul_smul, one_div_mul_cancel hm₀.ne', one_smul]
    rw [hf, norm_smul, mul_pow, Real.norm_of_nonneg (by positivity), le_div_iff₀ hm₀]
    calc (1 / (m : ℝ)) ^ 2 * ‖∑ r, (f - G (idx r))‖ ^ 2 * m
        ≤ (1 / (m : ℝ)) ^ 2 * (m * (B ^ 2 - ‖f‖ ^ 2)) * m := by
          gcongr
          exact hidx.trans (mul_le_mul_of_nonneg_left hvar hm₀.le)
      _ = B ^ 2 - ‖f‖ ^ 2 := by field_simp
  exact ⟨idx, h, h.trans (div_le_div_of_nonneg_right (sub_le_self _ (sq_nonneg _)) hm₀.le)⟩

/-- **Variance-Reduced Barron `L²` Rate**: retains the exact `- ‖f‖²_{L²}` variance reduction
from `maurey_empirical_bound`. -/
theorem barron_l2_rate_variance_reduced {d N K m : ℕ} (hm : 1 ≤ m) (σ : ℝ → ℝ)
    (c : Fin N → ℝ) (w : Fin N → Fin d → ℝ) (b : Fin N → ℝ)
    (pts : Fin K → Fin d → ℝ)
    (μ : Fin K → ℝ) (hμ_nonneg : ∀ k : Fin K, 0 ≤ μ k) (hμ_sum : ∑ k : Fin K, μ k = 1)
    {M : ℝ} (hM_nonneg : 0 ≤ M)
    (hM : ∀ (j : Fin N) (k : Fin K), |σ ((∑ i : Fin d, w j i * pts k i) + b j)| ≤ M) :
    let f : (Fin d → ℝ) → ℝ := fun x =>
      ∑ j : Fin N, c j * σ ((∑ i : Fin d, w j i * x i) + b j)
    ∃ (netW : Fin m → Fin d → ℝ) (netB netC : Fin m → ℝ),
      ∑ k : Fin K, μ k *
        (f (pts k) - (Layer.shallowScalar σ netW netB netC).eval (pts k) 0) ^ 2 ≤
      ((M * ∑ j : Fin N, |c j|) ^ 2 - ∑ k : Fin K, μ k * (f (pts k)) ^ 2) / (m : ℝ) := by
  intro f
  set C : ℝ := ∑ j : Fin N, |c j|
  have hC_nonneg : 0 ≤ C := Finset.sum_nonneg fun j _ => abs_nonneg (c j)
  by_cases hC0 : C = 0
  · have hc0 : ∀ j : Fin N, c j = 0 := by
      intro j
      have hle : |c j| ≤ C :=
        Finset.single_le_sum (fun i _ => abs_nonneg (c i)) (Finset.mem_univ j)
      exact abs_eq_zero.mp (le_antisymm (hC0 ▸ hle) (abs_nonneg (c j)))
    refine ⟨fun _ _ => 0, fun _ => 0, fun _ => 0, ?_⟩
    have hf0 : ∀ x, f x = 0 := fun x => Finset.sum_eq_zero fun j _ => by simp [hc0 j]
    have hnet0 : ∀ x : Fin d → ℝ,
        (Layer.shallowScalar σ (fun (_ : Fin m) (_ : Fin d) => (0 : ℝ)) (fun _ => 0)
          (fun _ => 0)).eval x 0 = 0 := fun x => by simp
    simp [hf0, hnet0, hC0]
  · have hC_pos : 0 < C := lt_of_le_of_ne hC_nonneg (Ne.symm hC0)
    let Φ : (Fin K → ℝ) → EuclideanSpace ℝ (Fin K) :=
      fun g => WithLp.toLp 2 (fun k : Fin K => Real.sqrt (μ k) * g k)
    have hΦ_norm_sq : ∀ g : Fin K → ℝ,
        ‖Φ g‖ ^ 2 = ∑ k : Fin K, μ k * (g k) ^ 2 := by
      intro g
      rw [EuclideanSpace.real_norm_sq_eq]
      refine Finset.sum_congr rfl fun k _ => ?_
      change (Real.sqrt (μ k) * g k) ^ 2 = μ k * (g k) ^ 2
      rw [mul_pow, Real.sq_sqrt (hμ_nonneg k)]
    let sgn : Fin N → ℝ := fun j => if 0 ≤ c j then 1 else -1
    have hsgn_mul : ∀ j : Fin N, sgn j * |c j| = c j := by
      intro j
      by_cases h : 0 ≤ c j
      · simp [sgn, h, abs_of_nonneg h]
      · simp [sgn, h, abs_of_neg (lt_of_not_ge h)]
    have hsgn_abs : ∀ j : Fin N, |sgn j| = 1 := by
      intro j
      by_cases h : 0 ≤ c j <;> simp [sgn, h]
    let p : Fin N → ℝ := fun j => |c j| / C
    have hp_nonneg : ∀ j : Fin N, 0 ≤ p j :=
      fun j => div_nonneg (abs_nonneg _) (le_of_lt hC_pos)
    have hp_sum : ∑ j : Fin N, p j = 1 := by
      dsimp [p]
      rw [← Finset.sum_div, div_self (ne_of_gt hC_pos)]
    let G : Fin N → EuclideanSpace ℝ (Fin K) := fun j =>
      Φ (fun k => (sgn j * C) * σ ((∑ i : Fin d, w j i * pts k i) + b j))
    have hG_bd : ∀ j : Fin N, ‖G j‖ ≤ M * C := by
      intro j
      have hsq : ‖G j‖ ^ 2 ≤ (M * C) ^ 2 := by
        rw [hΦ_norm_sq]
        calc
          ∑ k : Fin K, μ k * ((sgn j * C) * σ ((∑ i : Fin d, w j i * pts k i) + b j)) ^ 2
              ≤ ∑ k : Fin K, μ k * (M * C) ^ 2 := by
                refine Finset.sum_le_sum fun k _ =>
                  mul_le_mul_of_nonneg_left ?_ (hμ_nonneg k)
                have habs :
                    |(sgn j * C) * σ ((∑ i : Fin d, w j i * pts k i) + b j)| ≤ M * C := by
                  rw [abs_mul, abs_mul, hsgn_abs j, one_mul, abs_of_pos hC_pos, mul_comm C]
                  exact mul_le_mul_of_nonneg_right (hM j k) (le_of_lt hC_pos)
                have h1 := sq_le_sq₀ (abs_nonneg _) (mul_nonneg hM_nonneg hC_nonneg) |>.mpr habs
                rwa [sq_abs] at h1
          _ = (∑ k : Fin K, μ k) * (M * C) ^ 2 := (Finset.sum_mul _ _ _).symm
          _ = (M * C) ^ 2 := by rw [hμ_sum, one_mul]
      exact (sq_le_sq₀ (norm_nonneg (G j)) (mul_nonneg hM_nonneg hC_nonneg)).mp hsq
    have hf_eq : ∑ j : Fin N, p j • G j = Φ (fun k => f (pts k)) := by
      ext k
      simp only [Φ, G, p, f, WithLp.ofLp_sum, WithLp.ofLp_smul, Finset.sum_apply, Pi.smul_apply,
        smul_eq_mul]
      rw [Finset.mul_sum]
      refine Finset.sum_congr rfl fun j _ => ?_
      have hcoeff : (|c j| / C) * (sgn j * C) = c j := by
        calc
          (|c j| / C) * (sgn j * C) = sgn j * |c j| * (C / C) := by ring
          _ = c j := by rw [hsgn_mul j, div_self (ne_of_gt hC_pos), mul_one]
      calc
        (|c j| / C) * (Real.sqrt (μ k) * ((sgn j * C) *
            σ ((∑ i : Fin d, w j i * pts k i) + b j)))
            = Real.sqrt (μ k) * (((|c j| / C) * (sgn j * C)) *
                σ ((∑ i : Fin d, w j i * pts k i) + b j)) := by ring
        _ = Real.sqrt (μ k) * (c j * σ ((∑ i : Fin d, w j i * pts k i) + b j)) := by
              rw [hcoeff]
    rcases maurey_empirical_bound hm G (mul_nonneg hM_nonneg hC_nonneg) hG_bd p hp_nonneg hp_sum
      with ⟨idx, hvar, _⟩
    rw [hf_eq] at hvar
    let netW : Fin m → Fin d → ℝ := fun r => w (idx r)
    let netB : Fin m → ℝ := fun r => b (idx r)
    let netC : Fin m → ℝ := fun r => (sgn (idx r) * C) / (m : ℝ)
    have hnet_eq : (1 / (m : ℝ)) • ∑ r : Fin m, G (idx r) =
        Φ (fun k => (Layer.shallowScalar σ netW netB netC).eval (pts k) 0) := by
      ext k
      simp only [Φ, G, netW, netB, netC, Layer.shallowScalar_eval, WithLp.ofLp_smul,
        WithLp.ofLp_sum, Pi.smul_apply, Finset.sum_apply, smul_eq_mul]
      rw [Finset.mul_sum, Finset.mul_sum]
      refine Finset.sum_congr rfl fun r _ => by ring
    have hdiff_eq : Φ (fun k => f (pts k)) - (1 / (m : ℝ)) • ∑ r : Fin m, G (idx r) =
        Φ (fun k => f (pts k) - (Layer.shallowScalar σ netW netB netC).eval (pts k) 0) := by
      rw [hnet_eq]
      ext k
      simp only [Φ, WithLp.ofLp_sub, Pi.sub_apply]
      ring
    rw [hdiff_eq, hΦ_norm_sq, hΦ_norm_sq] at hvar
    exact ⟨netW, netB, netC, hvar⟩

/-- **Barron (1993) Dimension-Independent Quantitative `L^2` Rate**: any finite
linear combination `f(x) = ∑_{j=1}^N c_j σ(⟨w_j, x⟩ + b_j)` with `|σ| ≤ M` on the
support points `pts : Fin K → ℝ^d` is approximated in weighted `ℓ^2(pts, μ)` by a
width-`m` single-hidden-layer network with error at most `(M * ∑_j |c_j|) / √m`,
independent of both input dimension `d` and dictionary size `N`. -/
theorem barron_l2_rate {d N K m : ℕ} (hm : 1 ≤ m) (σ : ℝ → ℝ)
    (c : Fin N → ℝ) (w : Fin N → Fin d → ℝ) (b : Fin N → ℝ)
    (pts : Fin K → Fin d → ℝ)
    (μ : Fin K → ℝ) (hμ_nonneg : ∀ k : Fin K, 0 ≤ μ k) (hμ_sum : ∑ k : Fin K, μ k = 1)
    {M : ℝ} (hM_nonneg : 0 ≤ M)
    (hM : ∀ (j : Fin N) (k : Fin K), |σ ((∑ i : Fin d, w j i * pts k i) + b j)| ≤ M) :
    let f : (Fin d → ℝ) → ℝ := fun x =>
      ∑ j : Fin N, c j * σ ((∑ i : Fin d, w j i * x i) + b j)
    ∃ (netW : Fin m → Fin d → ℝ) (netB netC : Fin m → ℝ),
      Real.sqrt (∑ k : Fin K, μ k *
        (f (pts k) - (Layer.shallowScalar σ netW netB netC).eval (pts k) 0) ^ 2) ≤
      (M * ∑ j : Fin N, |c j|) / Real.sqrt m := by
  intro f
  obtain ⟨netW, netB, netC, h⟩ :=
    barron_l2_rate_variance_reduced hm σ c w b pts μ hμ_nonneg hμ_sum hM_nonneg hM
  have hC : 0 ≤ M * ∑ j : Fin N, |c j| :=
    mul_nonneg hM_nonneg (Finset.sum_nonneg fun j _ => abs_nonneg (c j))
  refine ⟨netW, netB, netC, Real.sqrt_le_iff.mpr ⟨by positivity, h.trans ?_⟩⟩
  rw [div_pow, Real.sq_sqrt (Nat.cast_nonneg m)]
  exact div_le_div_of_nonneg_right
    (sub_le_self _ (Finset.sum_nonneg fun k _ => mul_nonneg (hμ_nonneg k) (sq_nonneg _)))
    (Nat.cast_nonneg m)

end BarronMaurey

/-! ## 5. Quantitative 1D ReLU Interpolation Rate and Deep Multi-Layer FNN UAT -/

section ReLUQuantitativeAndDeep

private lemma relu_eq_self_of_nonneg {t : ℝ} (ht : 0 ≤ t) : relu t = t :=
  max_eq_left ht

private lemma relu_eq_zero_of_nonpos {t : ℝ} (ht : t ≤ 0) : relu t = 0 :=
  max_eq_right ht

private lemma relu_sub_relu_neg (t : ℝ) : relu t - relu (-t) = t := by
  rcases le_total 0 t with ht | ht
  · rw [relu_eq_self_of_nonneg ht, relu_eq_zero_of_nonpos (by linarith), sub_zero]
  · rw [relu_eq_zero_of_nonpos ht, relu_eq_self_of_nonneg (by linarith)]
    ring

/-- **Constructive Quantitative 1D ReLU Rate**: piecewise-linear interpolation on `N + 1`
uniform knots yields an explicit width-`(N + 2)` single-hidden-layer ReLU network on
`[a, b]` whose uniform error is bounded by the modulus of continuity `ω` at mesh size
`(b - a) / N`. -/
theorem relu_oneDim_quantitative_rate {a b : ℝ} (hab : a < b) (g : ℝ → ℝ)
    {N : ℕ} (hN : 1 ≤ N) {ω : ℝ}
    (hmod : ∀ x ∈ Set.Icc a b, ∀ y ∈ Set.Icc a b,
      |x - y| ≤ (b - a) / (N : ℝ) → |g x - g y| ≤ ω) :
    ∃ (netW : Fin (N + 2) → Fin 1 → ℝ) (netB netC : Fin (N + 2) → ℝ),
      ∀ x ∈ Set.Icc a b,
        |g x - (Layer.shallowScalar relu netW netB netC).eval (fun _ => x) 0| ≤ ω := by
  have hN_pos : 0 < N := lt_of_lt_of_le zero_lt_one hN
  have hN_real : (0 : ℝ) < (N : ℝ) := Nat.cast_pos.mpr hN_pos
  set h : ℝ := (b - a) / (N : ℝ)
  have hh_pos : 0 < h := div_pos (sub_pos.mpr hab) hN_real
  have hh_ne : h ≠ 0 := ne_of_gt hh_pos
  let knot : ℕ → ℝ := fun k => a + (k : ℝ) * h
  let slope : ℕ → ℝ := fun k => (g (knot (k + 1)) - g (knot k)) / h
  have hknot_step : ∀ k : ℕ, knot (k + 1) - knot k = h := by
    intro k
    dsimp [knot]
    push_cast
    ring
  have hknot_N : knot N = b := by
    dsimp [knot, h]
    rw [mul_div_cancel₀ _ (ne_of_gt hN_real)]
    ring
  have hknot_mem : ∀ k : ℕ, k ≤ N → knot k ∈ Set.Icc a b := by
    intro k hk
    constructor
    · dsimp [knot]
      have : 0 ≤ (k : ℝ) * h := mul_nonneg (Nat.cast_nonneg k) (le_of_lt hh_pos)
      linarith
    · dsimp [knot]
      have hk' : (k : ℝ) ≤ (N : ℝ) := Nat.cast_le.mpr hk
      have hmul : (k : ℝ) * h ≤ (N : ℝ) * h :=
        mul_le_mul_of_nonneg_right hk' (le_of_lt hh_pos)
      have hNh : (N : ℝ) * h = b - a := mul_div_cancel₀ _ (ne_of_gt hN_real)
      linarith
  let coeff : Fin (N + 1) → ℝ := fun k =>
    if k.val = 0 then slope 0
    else if k.val < N then slope k.val - slope (k.val - 1)
    else -slope (N - 1)
  let netW : Fin (N + 2) → Fin 1 → ℝ := fun j _ => if j.val = 0 then 0 else 1
  let netB : Fin (N + 2) → ℝ := fun j => if j.val = 0 then 1 else -knot (j.val - 1)
  let netC : Fin (N + 2) → ℝ := fun j =>
    if hj : j.val = 0 then g a else coeff ⟨j.val - 1, by omega⟩
  have heval_split : ∀ x : ℝ,
      (Layer.shallowScalar relu netW netB netC).eval (fun _ => x) 0 =
      g a + ∑ k : Fin (N + 1), coeff k * relu (x - knot k.val) := by
    intro x
    simp only [Layer.shallowScalar_eval]
    rw [Fin.sum_univ_succ]
    simp only [netW, netB, netC, Fin.val_zero, ↓reduceDIte, ↓reduceIte, Fin.sum_univ_one,
      zero_mul, zero_add,
      relu_eq_self_of_nonneg zero_le_one, mul_one, Fin.val_succ, Nat.add_eq_zero_iff,
      one_ne_zero, and_false, Nat.add_sub_cancel, one_mul, sub_eq_add_neg]
  have htele : ∀ j : ℕ, j < N → ∀ x : ℝ,
      g a + ∑ k : Fin (N + 1) with k.val ≤ j, coeff k * (x - knot k.val) =
      g (knot j) + slope j * (x - knot j) := by
    intro j hj x
    induction j with
    | zero =>
      have hfilt :
          (Finset.univ.filter fun k : Fin (N + 1) => k.val ≤ 0) = {⟨0, Nat.succ_pos N⟩} := by
        ext k
        simp only [Finset.mem_filter, Finset.mem_univ, true_and, Finset.mem_singleton, Fin.ext_iff]
        omega
      rw [hfilt, Finset.sum_singleton]
      simp [coeff, knot]
    | succ j ih =>
      have hj_lt : j < N := Nat.lt_of_succ_lt hj
      have hj1_lt : j + 1 < N + 1 := Nat.lt_succ_of_lt hj
      have hfilt : (Finset.univ.filter fun k : Fin (N + 1) => k.val ≤ j + 1) =
          insert ⟨j + 1, hj1_lt⟩ (Finset.univ.filter fun k : Fin (N + 1) => k.val ≤ j) := by
        ext k
        simp only [Finset.mem_filter, Finset.mem_univ, true_and, Finset.mem_insert, Fin.ext_iff]
        omega
      have hnotmem : (⟨j + 1, hj1_lt⟩ : Fin (N + 1)) ∉
          (Finset.univ.filter fun k : Fin (N + 1) => k.val ≤ j) := by
        simp
      rw [hfilt, Finset.sum_insert hnotmem]
      have hih := ih hj_lt
      have hcoeff : coeff ⟨j + 1, hj1_lt⟩ = slope (j + 1) - slope j := by
        simp [coeff, hj]
      rw [hcoeff]
      have hstep_mul : slope j * (knot (j + 1) - knot j) = g (knot (j + 1)) - g (knot j) := by
        rw [hknot_step j]
        dsimp [slope]
        exact div_mul_cancel₀ _ hh_ne
      linarith
  refine ⟨netW, netB, netC, fun x hx => ?_⟩
  let q : ℕ := Nat.floor ((x - a) / h)
  let j : ℕ := min (N - 1) q
  have hj_lt : j < N := lt_of_le_of_lt (min_le_left _ _) (Nat.sub_lt hN_pos zero_lt_one)
  have hq_nonneg : 0 ≤ (x - a) / h := div_nonneg (sub_nonneg.mpr hx.1) (le_of_lt hh_pos)
  have hx_ge : knot j ≤ x := by
    have h1 : (j : ℝ) ≤ (q : ℝ) := Nat.cast_le.mpr (min_le_right _ _)
    have h2 : (q : ℝ) ≤ (x - a) / h := Nat.floor_le hq_nonneg
    have h3 : (j : ℝ) * h ≤ x - a := (le_div_iff₀ hh_pos).mp (le_trans h1 h2)
    dsimp [knot]; linarith
  have hx_le : x ≤ knot (j + 1) := by
    by_cases hmin : q ≤ N - 1
    · have hjq : j = q := min_eq_right hmin
      rw [hjq]
      have hlt : (x - a) / h < (q : ℝ) + 1 := Nat.lt_floor_add_one _
      have hmul : x - a < ((q : ℝ) + 1) * h := (div_lt_iff₀ hh_pos).mp hlt
      dsimp [knot]; push_cast; linarith
    · push Not at hmin
      have hjN : j = N - 1 := min_eq_left (le_of_lt hmin)
      have hj1 : j + 1 = N := by omega
      rw [hj1, hknot_N]
      exact hx.2
  have heval_eq : (Layer.shallowScalar relu netW netB netC).eval (fun _ => x) 0 =
      g (knot j) + slope j * (x - knot j) := by
    rw [heval_split x, ← htele j hj_lt x]
    congr 1
    rw [Finset.sum_filter]
    refine Finset.sum_congr rfl fun k _ => ?_
    by_cases hkj : k.val ≤ j
    · rw [ite_eq_left hkj]
      have hk_le_x : knot k.val ≤ x := by
        have h1 : (k.val : ℝ) ≤ (j : ℝ) := Nat.cast_le.mpr hkj
        have h2 : knot k.val ≤ knot j := by dsimp [knot]; nlinarith
        linarith
      rw [relu_eq_self_of_nonneg (sub_nonneg.mpr hk_le_x)]
    · rw [ite_eq_right hkj]
      have hge : j + 1 ≤ k.val := by omega
      have hx_le_k : x ≤ knot k.val := by
        have h1 : ((j + 1 : ℕ) : ℝ) ≤ (k.val : ℝ) := Nat.cast_le.mpr hge
        have h2 : knot (j + 1) ≤ knot k.val := by dsimp [knot]; nlinarith
        linarith
      rw [relu_eq_zero_of_nonpos (sub_nonpos.mpr hx_le_k), mul_zero]
  rw [heval_eq]
  set lam : ℝ := (x - knot j) / h
  have hlam_nonneg : 0 ≤ lam := div_nonneg (sub_nonneg.mpr hx_ge) (le_of_lt hh_pos)
  have hlam_le_one : lam ≤ 1 := by
    rw [div_le_one hh_pos]
    linarith [hknot_step j]
  have h1m_nonneg : 0 ≤ 1 - lam := by linarith
  have hconv : g x - (g (knot j) + slope j * (x - knot j)) =
      (1 - lam) * (g x - g (knot j)) + lam * (g x - g (knot (j + 1))) := by
    dsimp [lam, slope]
    field_simp [hh_ne]
    ring
  have hdx1 : |x - knot j| ≤ h := by
    rw [abs_of_nonneg (sub_nonneg.mpr hx_ge)]
    linarith [hknot_step j]
  have hdx2 : |x - knot (j + 1)| ≤ h := by
    rw [abs_of_nonpos (sub_nonpos.mpr hx_le)]
    linarith [hknot_step j]
  have hbd1 : |g x - g (knot j)| ≤ ω :=
    hmod x hx (knot j) (hknot_mem j (le_of_lt hj_lt)) hdx1
  have hbd2 : |g x - g (knot (j + 1))| ≤ ω :=
    hmod x hx (knot (j + 1)) (hknot_mem (j + 1) hj_lt) hdx2
  rw [hconv]
  calc
    |(1 - lam) * (g x - g (knot j)) + lam * (g x - g (knot (j + 1)))|
        ≤ |(1 - lam) * (g x - g (knot j))| + |lam * (g x - g (knot (j + 1)))| := abs_add_le _ _
    _ = (1 - lam) * |g x - g (knot j)| + lam * |g x - g (knot (j + 1))| := by
          rw [abs_mul, abs_mul, abs_of_nonneg h1m_nonneg, abs_of_nonneg hlam_nonneg]
    _ ≤ (1 - lam) * ω + lam * ω :=
          add_le_add (mul_le_mul_of_nonneg_left hbd1 h1m_nonneg)
            (mul_le_mul_of_nonneg_left hbd2 hlam_nonneg)
    _ = ω := by ring

/-! ### Deep ReLU networks -/

/-- A depth-`1` ReLU pass-through layer on `ℝ^d` implementing the identity map via
`t = ReLU(t) - ReLU(-t)`. -/
def reluId (d : ℕ) : Layer d d :=
  Layer.dense
      (Fin.append (fun i k => if i = k then (1 : ℝ) else 0)
        (fun i k => if i = k then (-1 : ℝ) else 0))
      (fun _ => 0) ⨟
    Layer.relu ⨟
    Layer.dense
      (fun r => Fin.append (fun i => if r = i then (1 : ℝ) else 0)
        (fun i => if r = i then (-1 : ℝ) else 0))
      (fun _ => 0)

lemma eval_reluId {d : ℕ} (x : Fin d → ℝ) : (reluId d).eval x = x := by
  ext r
  simp only [reluId, Layer.relu, Layer.eval_seq, Layer.eval_dense, Layer.eval_act, add_zero,
    Fin.sum_univ_add, Fin.append_left, Fin.append_right]
  have hpos : ∑ i : Fin d, (if r = i then (1 : ℝ) else 0) *
      relu (∑ k : Fin d, (if i = k then (1 : ℝ) else 0) * x k) = relu (x r) := by
    rw [Finset.sum_eq_single r]
    · simp
    · intro i _ hir
      simp [Ne.symm hir]
    · intro h; exact absurd (Finset.mem_univ r) h
  have hneg : ∑ i : Fin d, (if r = i then (-1 : ℝ) else 0) *
      relu (∑ k : Fin d, (if i = k then (-1 : ℝ) else 0) * x k) = -relu (-x r) := by
    rw [Finset.sum_eq_single r]
    · simp
    · intro i _ hir
      simp [Ne.symm hir]
    · intro h; exact absurd (Finset.mem_univ r) h
  rw [hpos, hneg]
  simpa [sub_eq_add_neg] using relu_sub_relu_neg (x r)

lemma reluId_isReLUMLP (d : ℕ) : (reluId d).IsReLUMLP := ⟨⟨trivial, rfl⟩, trivial⟩

lemma reluId_depth (d : ℕ) : (reluId d).depth = 1 := rfl

/-- Prepend `k` identity pass-through layers to a ReLU layer, increasing its nonlinear
depth by `k` without changing the function it computes. -/
def padReLUDepth {d dOut : ℕ} (net : Layer d dOut) : ℕ → Layer d dOut
  | 0 => net
  | k + 1 => reluId d ⨟ padReLUDepth net k

lemma eval_padReLUDepth {d dOut : ℕ} (net : Layer d dOut) :
    ∀ (k : ℕ) (x : Fin d → ℝ), (padReLUDepth net k).eval x = net.eval x
  | 0, _ => rfl
  | k + 1, x => by
    change (padReLUDepth net k).eval ((reluId d).eval x) = _
    rw [eval_reluId, eval_padReLUDepth net k x]

lemma padReLUDepth_depth {d dOut : ℕ} (net : Layer d dOut) :
    ∀ k : ℕ, (padReLUDepth net k).depth = k + net.depth
  | 0 => by simp [padReLUDepth]
  | k + 1 => by
    change (reluId d).depth + (padReLUDepth net k).depth = _
    rw [reluId_depth, padReLUDepth_depth net k]
    omega

lemma padReLUDepth_isReLUMLP {d dOut : ℕ} {net : Layer d dOut} (h : net.IsReLUMLP) :
    ∀ k : ℕ, (padReLUDepth net k).IsReLUMLP
  | 0 => h
  | k + 1 => ⟨reluId_isReLUMLP d, padReLUDepth_isReLUMLP h k⟩

/-- **Deep Multi-Layer ReLU Universal Approximation Theorem**: for EVERY depth `L ≥ 1`,
every compact `K ⊂ ℝ^d`, every continuous `f` on `K`, and every `ε > 0`, there exists
a ReLU multilayer perceptron of nonlinear depth exactly `L` uniformly approximating `f`
within `ε` on `K`. -/
theorem relu_depth_uat {d L : ℕ} (hL : 1 ≤ L)
    {K : Set (Fin d → ℝ)} (hK : IsCompact K)
    (f : (Fin d → ℝ) → ℝ) (hf : ContinuousOn f K) {ε : ℝ} (hε : 0 < ε) :
    ∃ l : Layer d 1, l.IsReLUMLP ∧ l.depth = L ∧ ∀ x ∈ K, |f x - l.eval x 0| < ε := by
  rcases Nat.exists_eq_succ_of_ne_zero (by omega : L ≠ 0) with ⟨k, rfl⟩
  rcases relu_uat hK f hf hε with ⟨u, ⟨m, W, b, c, hnet⟩, hbd⟩
  refine ⟨padReLUDepth (Layer.shallowScalar relu W b c) k,
    padReLUDepth_isReLUMLP (Layer.shallowScalar_isReLUMLP W b c) k, ?_, fun x hx => ?_⟩
  · rw [padReLUDepth_depth, Layer.shallowScalar_depth]
  · rw [eval_padReLUDepth, hnet x]
    exact hbd x hx

end ReLUQuantitativeAndDeep

end FNN
end RigorousNN
