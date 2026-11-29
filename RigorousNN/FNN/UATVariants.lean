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
import RigorousNN.FNN.LLPS

/-!
# Major Variants of the Universal Approximation Theorem

Building on `RigorousNN.FNN.LLPS` (Leshno--Lin--Pinkus--Schocken characterization),
this file formalizes five major extensions and quantitative refinements of the
Universal Approximation Theorem for feedforward neural networks:

1. **Vector-Valued & Complex-Valued UAT** (`VectorSingleHiddenLayer`,
   `vector_llps_uat`, `complex_llps_uat`).
2. **Hornik (1991) `L^p` Universal Approximation Theorem**
   (`hornik_lp_uat_continuous`, `hornik_lp_uat`).
3. **Hornik--Stinchcombe--White (1990) `C^1` Derivative UAT**
   (`deriv_not_polynomial_of_not_polynomial`, `hsw_c1_oneDim_uat`,
   `hsw_c1_ridge_sum_uat`, `hsw_c1_ridge_uat`).
4. **Barron (1993) / Maurey Dimension-Independent Quantitative `O(B / √m)` `L^2` Rate**
   (`maurey_empirical_bound`, `barron_l2_rate`).
5. **Constructive Quantitative 1D ReLU Modulus-of-Continuity Rate & Deep Multi-Layer
   FNN UAT** (`relu_oneDim_quantitative_rate`, `AffineLayer`, `DeepFNN`,
   `DeepFNN.eval_comp`, `DeepFNN.ofSingleHiddenLayer`, `deepFNN_relu_depth_uat`).
-/

open scoped BigOperators ENNReal RealInnerProductSpace Topology
open MeasureTheory

namespace RigorousNN
namespace FNN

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
  rcases hu with ⟨m, net, hnet⟩
  have hcont : Continuous (net.eval σ) := by
    unfold SingleHiddenLayer.eval
    have hsum : ∀ s : Finset (Fin m),
        Continuous (fun x : Fin d → ℝ =>
          ∑ j ∈ s, net.outWeights j *
            σ ((∑ i : Fin d, net.weights j i * x i) + net.biases j)) := by
      intro s
      classical
      induction s using Finset.induction_on with
      | empty => simpa using continuous_const
      | @insert j s hj ih =>
        simp_rw [Finset.sum_insert hj]
        exact (continuous_const.mul
          (hσ.comp ((continuous_dot (net.weights j)).add continuous_const))).add ih
    exact hsum Finset.univ
  rwa [show u = net.eval σ from funext fun x => (hnet x).symm]

/-! ## 1. Vector-Valued and Complex-Valued Universal Approximation -/

section VectorAndComplexUAT

/-- A vector-valued single-hidden-layer feedforward neural network with `d` real
inputs, a shared hidden layer of width `m`, and `k` real outputs. -/
structure VectorSingleHiddenLayer (d m k : ℕ) where
  /-- Input-to-hidden weight matrix (`m × d`). -/
  weights : Fin m → Fin d → ℝ
  /-- Hidden-layer biases. -/
  biases : Fin m → ℝ
  /-- Hidden-to-output weight matrix (`k × m`). -/
  outWeights : Fin k → Fin m → ℝ

/-- Evaluate a vector-valued single-hidden-layer network with activation `σ` at `x`. -/
def VectorSingleHiddenLayer.eval {d m k : ℕ} (σ : ℝ → ℝ)
    (net : VectorSingleHiddenLayer d m k) (x : Fin d → ℝ) : Fin k → ℝ :=
  fun r =>
    ∑ j : Fin m,
      net.outWeights r j * σ ((∑ i : Fin d, net.weights j i * x i) + net.biases j)

/-- Any `k`-tuple of scalar networks in `fnnSpace d σ` can be merged into a single
`VectorSingleHiddenLayer` with a shared hidden layer. -/
lemma exists_vectorSingleHiddenLayer_of_mem_fnnSpace {d k : ℕ} {σ : ℝ → ℝ}
    {u : Fin k → (Fin d → ℝ) → ℝ} (hu : ∀ r : Fin k, u r ∈ fnnSpace d σ) :
    ∃ (m : ℕ) (net : VectorSingleHiddenLayer d m k),
      ∀ (x : Fin d → ℝ) (r : Fin k), net.eval σ x r = u r x := by
  choose m nets hnets using hu
  let mTotal : ℕ := Fintype.card (Σ r : Fin k, Fin (m r))
  let e : Fin mTotal ≃ Σ r : Fin k, Fin (m r) := (Fintype.equivFin _).symm
  let net : VectorSingleHiddenLayer d mTotal k :=
    { weights := fun j => (nets (e j).1).weights (e j).2
      biases := fun j => (nets (e j).1).biases (e j).2
      outWeights := fun r j =>
        if (e j).1 = r then (nets (e j).1).outWeights (e j).2 else 0 }
  refine ⟨mTotal, net, fun x r => ?_⟩
  dsimp only [VectorSingleHiddenLayer.eval, net]
  rw [Fintype.sum_equiv e _
    (fun p : (Σ r₀ : Fin k, Fin (m r₀)) =>
      (if p.1 = r then (nets p.1).outWeights p.2 else 0) *
        σ ((∑ i : Fin d, (nets p.1).weights p.2 i * x i) + (nets p.1).biases p.2))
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
and `ε > 0`, there is a `VectorSingleHiddenLayer` approximating `f` uniformly within
`ε` both coordinatewise and in the sup norm on `ℝ^k`. -/
theorem vector_llps_uat {d k : ℕ} {σ : ℝ → ℝ} (hσ : Continuous σ)
    (hnp : ¬ ∃ p : Polynomial ℝ, ∀ t : ℝ, σ t = p.eval t)
    {K : Set (Fin d → ℝ)} (hK : IsCompact K)
    (f : (Fin d → ℝ) → (Fin k → ℝ)) (hf : ContinuousOn f K) {ε : ℝ} (hε : 0 < ε) :
    ∃ (m : ℕ) (net : VectorSingleHiddenLayer d m k),
      (∀ x ∈ K, ∀ r : Fin k, |f x r - net.eval σ x r| < ε) ∧
      (∀ x ∈ K, ‖f x - net.eval σ x‖ < ε) := by
  have hcoord : ∀ r : Fin k, ∃ u ∈ fnnSpace d σ, ∀ x ∈ K, |f x r - u x| < ε := by
    intro r
    exact llps_uat_anyDim hσ hnp hK (fun x => f x r)
      ((continuous_apply r).comp_continuousOn hf) hε
  choose u hu hbd using hcoord
  rcases exists_vectorSingleHiddenLayer_of_mem_fnnSpace hu with ⟨m, net, hnet⟩
  refine ⟨m, net, ?_, ?_⟩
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

/-- **Hornik (1991) General `L^p` Universal Approximation Theorem**: for any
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
  let q : Polynomial ℝ := Polynomial.C (σ 0) +
    ∑ i ∈ Finset.range (p.natDegree + 1),
      Polynomial.C (p.coeff i / ((i + 1 : ℕ) : ℝ)) * Polynomial.X ^ (i + 1)
  have hq_deriv : ∀ t : ℝ, HasDerivAt (fun x => q.eval x) (p.eval t) t := by
    intro t
    have hq_eq : (fun x : ℝ => q.eval x) = fun x =>
        σ 0 + ∑ i ∈ Finset.range (p.natDegree + 1),
          (p.coeff i / ((i + 1 : ℕ) : ℝ)) * x ^ (i + 1) := by
      ext x
      simp [q, Polynomial.eval_finsetSum]
    rw [hq_eq]
    have hsum_deriv : HasDerivAt
        (fun x : ℝ => ∑ i ∈ Finset.range (p.natDegree + 1),
          (p.coeff i / ((i + 1 : ℕ) : ℝ)) * x ^ (i + 1))
        (∑ i ∈ Finset.range (p.natDegree + 1), p.coeff i * t ^ i) t := by
      have hterm : ∀ i ∈ Finset.range (p.natDegree + 1),
          HasDerivAt (fun x : ℝ => (p.coeff i / ((i + 1 : ℕ) : ℝ)) * x ^ (i + 1))
            (p.coeff i * t ^ i) t := by
        intro i _
        have hd := (hasDerivAt_pow (i + 1) t).const_mul (p.coeff i / ((i + 1 : ℕ) : ℝ))
        have hval : (p.coeff i / ((i + 1 : ℕ) : ℝ)) * (((i + 1 : ℕ) : ℝ) * t ^ i) =
            p.coeff i * t ^ i := by
          have hne : ((i + 1 : ℕ) : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr (Nat.succ_ne_zero i)
          field_simp [hne]
        convert hd using 1
        exact hval.symm
      simpa using HasDerivAt.fun_sum hterm
    rw [Polynomial.eval_eq_sum_range (p := p) t]
    exact hsum_deriv.const_add (σ 0)
  have hσ_diff : Differentiable ℝ σ := hσ.differentiable (by simp)
  have hdiff_diff : Differentiable ℝ (fun x => σ x - q.eval x) :=
    fun t => ((hσ_diff t).hasDerivAt.sub (hq_deriv t)).differentiableAt
  have hdiff_zero : ∀ t : ℝ, deriv (fun x => σ x - q.eval x) t = 0 := by
    intro t
    have hsub : HasDerivAt (fun x => σ x - q.eval x) (deriv σ t - p.eval t) t :=
      (hσ_diff t).hasDerivAt.sub (hq_deriv t)
    rw [hsub.deriv, hp t, sub_self]
  have hq0 : q.eval 0 = σ 0 := by
    simp [q, Polynomial.eval_finsetSum]
  apply hnp
  refine ⟨q, fun t => ?_⟩
  have hconst := is_const_of_deriv_eq_zero hdiff_diff hdiff_zero t 0
  rw [hq0, sub_self] at hconst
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
  rcases hu with ⟨m, net, hnet⟩
  have heq : (fun t : ℝ => u (fun _ => t)) = fun t =>
      ∑ j : Fin m, net.outWeights j * σ (net.weights j 0 * t + net.biases j) := by
    ext t
    rw [← hnet (fun _ => t)]
    simp [SingleHiddenLayer.eval]
  rw [heq]
  intro t
  have hsum := HasDerivAt.fun_sum fun j (_ : j ∈ (Finset.univ : Finset (Fin m))) =>
    hasDerivAt_singleUnit_one hσ (net.outWeights j) (net.weights j 0) (net.biases j) t
  exact hsum.differentiableAt

/-- **Hornik--Stinchcombe--White (1990) 1D `C^1` UAT**: for any `C^1` non-polynomial
activation `σ`, interval `[a, b]` (`a ≤ b`), `C^1` target `g : ℝ → ℝ`, and `ε > 0`,
there exists a single-hidden-layer network simultaneously approximating `g` and
`deriv g` uniformly within `ε` on `[a, b]`. -/
theorem hsw_c1_oneDim_uat {σ : ℝ → ℝ} (hσ : ContDiff ℝ 1 σ)
    (hnp : ¬ ∃ p : Polynomial ℝ, ∀ t : ℝ, σ t = p.eval t)
    {a b : ℝ} (hab : a ≤ b) {g : ℝ → ℝ} (hg : ContDiff ℝ 1 g)
    {ε : ℝ} (hε : 0 < ε) :
    ∃ (m : ℕ) (net : SingleHiddenLayer 1 m),
      ∀ x ∈ Set.Icc a b,
        |g x - net.eval σ (fun _ => x)| < ε ∧
        |deriv g x - deriv (fun t => net.eval σ (fun _ => t)) x| < ε := by
  obtain ⟨hdσ_cont, hdσ_np⟩ := deriv_not_polynomial_of_not_polynomial hσ hnp
  have hs₀ : ∃ s₀ : ℝ, σ s₀ ≠ 0 := by
    by_contra h
    push Not at h
    exact hnp ⟨0, fun t => by simp [h t]⟩
  rcases hs₀ with ⟨s₀, hs₀_ne⟩
  have ht₀ : ∃ t₀ : ℝ, deriv σ t₀ ≠ 0 := by
    by_contra h
    push Not at h
    exact hdσ_np ⟨0, fun t => by simp [h t]⟩
  rcases ht₀ with ⟨t₀, ht₀_ne⟩
  set L : ℝ := max (b - a) 1
  have hL_ge : 1 ≤ L := le_max_right _ _
  have hL_pos : 0 < L := lt_of_lt_of_le zero_lt_one hL_ge
  set η : ℝ := ε / (2 * L)
  have hη_pos : 0 < η := div_pos hε (by positivity)
  have hη_lt : η < ε := by
    dsimp [η]
    rw [div_lt_iff₀ (by positivity : (0 : ℝ) < 2 * L)]
    nlinarith
  have hdg_cont : Continuous (deriv g) := hg.continuous_deriv (by simp)
  rcases llps_oneDim_uat hdσ_cont hdσ_np a b (deriv g) hdg_cont.continuousOn (half_pos hη_pos)
    with ⟨uDeriv, ⟨m₀, net₀, hnet₀⟩, hdg_approx⟩
  set R : ℝ := max |a| |b| + 1
  have hR_pos : 0 < R := by positivity
  have hx_le_R : ∀ x ∈ Set.Icc a b, |x| ≤ R := by
    intro x hx
    rw [abs_le]
    have ha : -max |a| |b| ≤ a := by
      have h1 : |a| ≤ max |a| |b| := le_max_left _ _
      linarith [(abs_le.mp h1).1]
    have hb : b ≤ max |a| |b| := by
      have h1 : |b| ≤ max |a| |b| := le_max_right _ _
      linarith [(abs_le.mp h1).2]
    exact ⟨by dsimp [R]; linarith [hx.1], by dsimp [R]; linarith [hx.2]⟩
  have hunit : ∀ j : Fin m₀,
      ∃ v ∈ fnnSpace 1 σ,
        ∀ x ∈ Set.Icc a b,
          |net₀.outWeights j * deriv σ (net₀.weights j 0 * x + net₀.biases j) -
            deriv (fun t => v (fun _ => t)) x| < η / (2 * ((m₀ : ℝ) + 1)) := by
    intro j
    set cj : ℝ := net₀.outWeights j
    set wj : ℝ := net₀.weights j 0
    set bj : ℝ := net₀.biases j
    have htol_pos : 0 < η / (2 * ((m₀ : ℝ) + 1)) := div_pos hη_pos (by positivity)
    by_cases hwj : wj = 0
    · set Cj : ℝ := cj * deriv σ bj
      set τ : ℝ := (η / (2 * ((m₀ : ℝ) + 1))) * |deriv σ t₀| / (|Cj| + 1)
      have hτ_pos : 0 < τ := div_pos (mul_pos htol_pos (abs_pos.mpr ht₀_ne)) (by positivity)
      rcases Metric.continuousAt_iff.mp hdσ_cont.continuousAt τ hτ_pos with ⟨ρ, hρ_pos, hρ_spec⟩
      set δ : ℝ := ρ / (2 * R)
      have hδ_pos : 0 < δ := div_pos hρ_pos (by positivity)
      have hδ_ne : δ ≠ 0 := ne_of_gt hδ_pos
      let v : (Fin 1 → ℝ) → ℝ := fun x =>
        (Cj / (δ * deriv σ t₀)) * σ ((∑ i : Fin 1, δ * x i) + t₀)
      refine ⟨v, mem_fnnSpace_singleUnit σ (Cj / (δ * deriv σ t₀)) (fun _ => δ) t₀, fun x hx => ?_⟩
      have hv_deriv : deriv (fun t => v (fun _ => t)) x =
          Cj * (deriv σ (δ * x + t₀) / deriv σ t₀) := by
        have hd := hasDerivAt_singleUnit_one hσ (Cj / (δ * deriv σ t₀)) δ t₀ x
        have hfun : (fun t : ℝ => v (fun _ => t)) =
            fun t => (Cj / (δ * deriv σ t₀)) * σ (δ * t + t₀) := by
          ext t; simp [v]
        rw [hfun, hd.deriv]
        field_simp [hδ_ne, ht₀_ne]
      have hdist : dist (δ * x + t₀) t₀ < ρ := by
        rw [Real.dist_eq]
        have hsub : δ * x + t₀ - t₀ = δ * x := by ring
        rw [hsub, abs_mul, abs_of_pos hδ_pos]
        have h1 : δ * |x| ≤ δ * R := mul_le_mul_of_nonneg_left (hx_le_R x hx) (le_of_lt hδ_pos)
        have h2 : δ * R = ρ / 2 := by
          dsimp [δ]; field_simp [ne_of_gt hR_pos]
        linarith
      have hdσ_close : |deriv σ (δ * x + t₀) - deriv σ t₀| < τ := by
        simpa [Real.dist_eq] using hρ_spec hdist
      have hdiff_eq : cj * deriv σ (wj * x + bj) - deriv (fun t => v (fun _ => t)) x =
          -(Cj * (deriv σ (δ * x + t₀) - deriv σ t₀) / deriv σ t₀) := by
        rw [hwj, zero_mul, zero_add, hv_deriv]
        dsimp [Cj]
        field_simp [ht₀_ne]
        ring
      rw [hdiff_eq, abs_neg, abs_div, abs_mul]
      have hnum : |Cj| * |deriv σ (δ * x + t₀) - deriv σ t₀| ≤ |Cj| * τ :=
        mul_le_mul_of_nonneg_left (le_of_lt hdσ_close) (abs_nonneg Cj)
      have hquot : |Cj| * τ / |deriv σ t₀| < η / (2 * ((m₀ : ℝ) + 1)) := by
        dsimp [τ]
        have h1 : |Cj| * ((η / (2 * ((m₀ : ℝ) + 1))) * |deriv σ t₀| / (|Cj| + 1)) /
            |deriv σ t₀| = (η / (2 * ((m₀ : ℝ) + 1))) * (|Cj| / (|Cj| + 1)) := by
          field_simp [ne_of_gt (abs_pos.mpr ht₀_ne), show (|Cj| + 1 : ℝ) ≠ 0 by positivity]
        rw [h1]
        have hlt1 : |Cj| / (|Cj| + 1) < 1 := by
          rw [div_lt_one (by positivity)]
          linarith
        nlinarith
      calc
        |Cj| * |deriv σ (δ * x + t₀) - deriv σ t₀| / |deriv σ t₀|
            ≤ |Cj| * τ / |deriv σ t₀| :=
              div_le_div_of_nonneg_right hnum (abs_nonneg _)
        _ < η / (2 * ((m₀ : ℝ) + 1)) := hquot
    · let v : (Fin 1 → ℝ) → ℝ := fun x =>
        (cj / wj) * σ ((∑ i : Fin 1, wj * x i) + bj)
      refine ⟨v, mem_fnnSpace_singleUnit σ (cj / wj) (fun _ => wj) bj, fun x _ => ?_⟩
      have hfun : (fun t : ℝ => v (fun _ => t)) = fun t => (cj / wj) * σ (wj * t + bj) := by
        ext t; simp [v]
      have hd := hasDerivAt_singleUnit_one hσ (cj / wj) wj bj x
      rw [hfun, hd.deriv]
      have heq : cj / wj * (deriv σ (wj * x + bj) * wj) = cj * deriv σ (wj * x + bj) := by
        field_simp [hwj]
      rw [heq, sub_self, abs_zero]
      exact htol_pos
  choose v hv hv_bd using hunit
  let u₁ : (Fin 1 → ℝ) → ℝ := fun x => ∑ j : Fin m₀, v j x
  have hu₁_mem : u₁ ∈ fnnSpace 1 σ :=
    mem_fnnSpace_finset_sum Finset.univ v fun j _ => hv j
  have hu₁_deriv : ∀ x : ℝ,
      deriv (fun t => u₁ (fun _ => t)) x = ∑ j : Fin m₀, deriv (fun t => v j (fun _ => t)) x := by
    intro x
    have hdiff : ∀ j ∈ (Finset.univ : Finset (Fin m₀)),
        DifferentiableAt ℝ (fun t => v j (fun _ => t)) x :=
      fun j _ => differentiable_one_of_mem_fnnSpace hσ (hv j) x
    simpa [u₁] using deriv_fun_sum hdiff
  let cShift : ℝ := g a - u₁ (fun _ => a)
  let u₀ : (Fin 1 → ℝ) → ℝ := fun x => (cShift / σ s₀) * σ ((∑ i : Fin 1, (0 : ℝ) * x i) + s₀)
  have hu₀_mem : u₀ ∈ fnnSpace 1 σ :=
    mem_fnnSpace_singleUnit σ (cShift / σ s₀) (fun _ => 0) s₀
  have hu₀_val : ∀ t : ℝ, u₀ (fun _ => t) = cShift := by
    intro t
    simp [u₀, div_mul_cancel₀ _ hs₀_ne]
  let u : (Fin 1 → ℝ) → ℝ := u₁ + u₀
  have hu_mem : u ∈ fnnSpace 1 σ := mem_fnnSpace_add hu₁_mem hu₀_mem
  have hu_deriv : ∀ x : ℝ,
      deriv (fun t => u (fun _ => t)) x = deriv (fun t => u₁ (fun _ => t)) x := by
    intro x
    have hfun : (fun t : ℝ => u (fun _ => t)) = fun t => u₁ (fun _ => t) + cShift := by
      ext t; simp [u, hu₀_val t]
    rw [hfun]
    exact (((differentiable_one_of_mem_fnnSpace hσ hu₁_mem x).hasDerivAt).add_const cShift).deriv
  have hderiv_bound : ∀ x ∈ Set.Icc a b,
      |deriv g x - deriv (fun t => u (fun _ => t)) x| < η := by
    intro x hx
    rw [hu_deriv x, hu₁_deriv x]
    have h1 : |deriv g x - net₀.eval (deriv σ) (fun _ => x)| < η / 2 := by
      rw [hnet₀ (fun _ => x)]
      exact hdg_approx x hx
    have h2 : |net₀.eval (deriv σ) (fun _ => x) -
        ∑ j : Fin m₀, deriv (fun t => v j (fun _ => t)) x| < η / 2 := by
      have hsub : net₀.eval (deriv σ) (fun _ => x) -
          ∑ j : Fin m₀, deriv (fun t => v j (fun _ => t)) x =
          ∑ j : Fin m₀, (net₀.outWeights j * deriv σ (net₀.weights j 0 * x + net₀.biases j) -
            deriv (fun t => v j (fun _ => t)) x) := by
        simp [SingleHiddenLayer.eval, Finset.sum_sub_distrib]
      rw [hsub]
      calc
        |∑ j : Fin m₀, (net₀.outWeights j * deriv σ (net₀.weights j 0 * x + net₀.biases j) -
            deriv (fun t => v j (fun _ => t)) x)|
            ≤ ∑ j : Fin m₀,
                |net₀.outWeights j * deriv σ (net₀.weights j 0 * x + net₀.biases j) -
                  deriv (fun t => v j (fun _ => t)) x| := Finset.abs_sum_le_sum_abs _ _
        _ ≤ ∑ _j : Fin m₀, (η / (2 * ((m₀ : ℝ) + 1))) :=
              Finset.sum_le_sum fun j _ => le_of_lt (hv_bd j x hx)
        _ = (m₀ : ℝ) * (η / (2 * ((m₀ : ℝ) + 1))) := by simp
        _ < η / 2 := by
              have hpos : (0 : ℝ) < 2 * ((m₀ : ℝ) + 1) := by positivity
              rw [mul_div_assoc', div_lt_div_iff₀ hpos (by norm_num : (0 : ℝ) < 2)]
              nlinarith
    calc
      |deriv g x - ∑ j : Fin m₀, deriv (fun t => v j (fun _ => t)) x|
          = |(deriv g x - net₀.eval (deriv σ) (fun _ => x)) +
              (net₀.eval (deriv σ) (fun _ => x) -
                ∑ j : Fin m₀, deriv (fun t => v j (fun _ => t)) x)| := by ring_nf
      _ ≤ |deriv g x - net₀.eval (deriv σ) (fun _ => x)| +
            |net₀.eval (deriv σ) (fun _ => x) -
              ∑ j : Fin m₀, deriv (fun t => v j (fun _ => t)) x| := abs_add_le _ _
      _ < η / 2 + η / 2 := add_lt_add h1 h2
      _ = η := add_halves η
  rcases hu_mem with ⟨m, net, hnet⟩
  have hnet_fun : (fun t : ℝ => net.eval σ (fun _ => t)) = fun t => u (fun _ => t) :=
    funext fun t => hnet (fun _ => t)
  refine ⟨m, net, fun x hx => ?_⟩
  rw [hnet (fun _ => x), hnet_fun]
  constructor
  · let h : ℝ → ℝ := fun t => g t - u (fun _ => t)
    have hh_deriv : ∀ t : ℝ,
        HasDerivAt h (deriv g t - deriv (fun s => u (fun _ => s)) t) t := by
      intro t
      exact ((hg.differentiable (by simp) t).hasDerivAt).sub
        ((differentiable_one_of_mem_fnnSpace hσ ⟨m, net, fun y => by rw [hnet y]⟩ t).hasDerivAt)
    have hh_bd : ∀ t ∈ Set.Icc a b, ‖deriv g t - deriv (fun s => u (fun _ => s)) t‖ ≤ η :=
      fun t ht => by rw [Real.norm_eq_abs]; exact le_of_lt (hderiv_bound t ht)
    have hmvt := Convex.norm_image_sub_le_of_norm_hasDerivWithin_le
      (fun t _ => (hh_deriv t).hasDerivWithinAt) hh_bd (convex_Icc a b) ⟨le_rfl, hab⟩ hx
    have hha : h a = 0 := by
      simp [h, u, hu₀_val a, cShift]
    rw [hha, sub_zero, Real.norm_eq_abs, Real.norm_eq_abs] at hmvt
    have hxa : |x - a| ≤ L := by
      rw [abs_of_nonneg (sub_nonneg.mpr hx.1)]
      exact le_trans (sub_le_sub_right hx.2 a) (le_max_left _ _)
    have hηL : η * L = ε / 2 := by
      dsimp [η]
      field_simp [ne_of_gt hL_pos]
    have hle : |g x - u (fun _ => x)| ≤ ε / 2 := by
      calc
        |g x - u (fun _ => x)| ≤ η * |x - a| := hmvt
        _ ≤ η * L := mul_le_mul_of_nonneg_left hxa (le_of_lt hη_pos)
        _ = ε / 2 := hηL
    linarith
  · exact lt_trans (hderiv_bound x hx) hη_lt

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
      ⟨mk, netk, hbd_k⟩
    let u1 : (Fin 1 → ℝ) → ℝ := fun y => netk.eval σ y
    have hu1_mem : u1 ∈ fnnSpace 1 σ := ⟨mk, netk, fun _ => rfl⟩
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
      have hsub_clm :
          deriv (φ k) (∑ i : Fin d, w k i * x i) • dotCLM (w k) -
          deriv (fun t => u1 (fun _ => t)) (∑ i : Fin d, w k i * x i) • dotCLM (w k) =
          (deriv (φ k) (∑ i : Fin d, w k i * x i) -
            deriv (fun t => u1 (fun _ => t)) (∑ i : Fin d, w k i * x i)) • dotCLM (w k) := by
        ext v
        simp [sub_mul]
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

/-- **Hornik--Stinchcombe--White (1990) `C^1` Trigonometric Ridge UAT**: simultaneous
uniform approximation of both values and Fréchet derivatives for any finite
trigonometric ridge combination `∑ k, (α_k cos⟨w_k, x⟩ + β_k sin⟨w_k, x⟩)` on any
compact `K ⊂ ℝ^d`. -/
theorem hsw_c1_ridge_uat {d r : ℕ} {σ : ℝ → ℝ} (hσ : ContDiff ℝ 1 σ)
    (hnp : ¬ ∃ p : Polynomial ℝ, ∀ t : ℝ, σ t = p.eval t)
    {K : Set (Fin d → ℝ)} (hK : IsCompact K)
    (α β : Fin r → ℝ) (w : Fin r → Fin d → ℝ) {ε : ℝ} (hε : 0 < ε) :
    let f : (Fin d → ℝ) → ℝ := fun x =>
      ∑ k : Fin r, (α k * Real.cos (∑ i : Fin d, w k i * x i) +
        β k * Real.sin (∑ i : Fin d, w k i * x i))
    ∃ u ∈ fnnSpace d σ,
      ∀ x ∈ K, |f x - u x| < ε ∧ ‖fderiv ℝ f x - fderiv ℝ u x‖ < ε := by
  let φ : Fin r → ℝ → ℝ := fun k t => α k * Real.cos t + β k * Real.sin t
  have hφ : ∀ k : Fin r, ContDiff ℝ 1 (φ k) := fun k =>
    (contDiff_const.mul Real.contDiff_cos).add (contDiff_const.mul Real.contDiff_sin)
  exact hsw_c1_ridge_sum_uat hσ hnp hK φ hφ w hε

end HornikStinchcombeWhiteC1

/-! ## 4. Barron (1993) / Maurey Dimension-Independent `O(B / √m)` `L^2` Rate -/

section BarronMaurey

/-- **Maurey's Empirical Approximation Bound**: for any real inner product space `E`,
finite dictionary `G : Fin N → E` bounded by `‖G j‖ ≤ B`, convex combination
`f = ∑ j, p j • G j`, and `m ≥ 1`, there exists an `m`-term empirical average
achieving squared error `≤ (B ^ 2 - ‖f‖ ^ 2) / m ≤ B ^ 2 / m`. -/
theorem maurey_empirical_bound {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    {N m : ℕ} (hm : 1 ≤ m) (G : Fin N → E) {B : ℝ} (hB_nonneg : 0 ≤ B)
    (hG : ∀ j : Fin N, ‖G j‖ ≤ B)
    (p : Fin N → ℝ) (hp_nonneg : ∀ j : Fin N, 0 ≤ p j) (hp_sum : ∑ j : Fin N, p j = 1) :
    let f : E := ∑ j : Fin N, p j • G j
    ∃ idx : Fin m → Fin N,
      ‖f - (1 / (m : ℝ)) • ∑ r : Fin m, G (idx r)‖ ^ 2 ≤ (B ^ 2 - ‖f‖ ^ 2) / (m : ℝ) ∧
      ‖f - (1 / (m : ℝ)) • ∑ r : Fin m, G (idx r)‖ ^ 2 ≤ B ^ 2 / (m : ℝ) := by
  intro f
  have hm_pos : (0 : ℝ) < (m : ℝ) := Nat.cast_pos.mpr (lt_of_lt_of_le zero_lt_one hm)
  have hm_ne : (m : ℝ) ≠ 0 := ne_of_gt hm_pos
  let W : (Fin m → Fin N) → ℝ := fun idx => ∏ r : Fin m, p (idx r)
  have hW_nonneg : ∀ idx : Fin m → Fin N, 0 ≤ W idx :=
    fun idx => Finset.prod_nonneg fun r _ => hp_nonneg (idx r)
  have hW_sum : ∑ idx : Fin m → Fin N, W idx = 1 := by
    calc
      ∑ idx : Fin m → Fin N, ∏ r : Fin m, p (idx r)
          = ∏ _r : Fin m, ∑ j : Fin N, p j := (Fintype.prod_sum fun _ j => p j).symm
      _ = 1 := by simp [hp_sum]
  have hzero_mean : ∑ j : Fin N, p j • (f - G j) = 0 := by
    simp only [smul_sub, Finset.sum_sub_distrib, ← Finset.sum_smul, hp_sum, one_smul]
    exact sub_self f
  have hvar_eq : ∑ j : Fin N, p j * ‖f - G j‖ ^ 2 =
      (∑ j : Fin N, p j * ‖G j‖ ^ 2) - ‖f‖ ^ 2 := by
    have hterm : ∀ j : Fin N,
        p j * ‖f - G j‖ ^ 2 =
          p j * ‖f‖ ^ 2 - 2 * ⟪f, p j • G j⟫ + p j * ‖G j‖ ^ 2 := by
      intro j
      rw [norm_sub_sq_real, inner_smul_right]
      ring
    have hf_def : ∑ j : Fin N, p j • G j = f := rfl
    simp_rw [hterm, Finset.sum_add_distrib, Finset.sum_sub_distrib, ← Finset.sum_mul,
      hp_sum, one_mul, ← Finset.mul_sum, ← inner_sum, hf_def, real_inner_self_eq_norm_sq]
    ring
  have hvar_le : ∑ j : Fin N, p j * ‖f - G j‖ ^ 2 ≤ B ^ 2 - ‖f‖ ^ 2 := by
    rw [hvar_eq]
    have hB_sum : ∑ j : Fin N, p j * ‖G j‖ ^ 2 ≤ B ^ 2 := by
      calc
        ∑ j : Fin N, p j * ‖G j‖ ^ 2
            ≤ ∑ j : Fin N, p j * B ^ 2 := by
              refine Finset.sum_le_sum fun j _ =>
                mul_le_mul_of_nonneg_left ?_ (hp_nonneg j)
              exact sq_le_sq₀ (norm_nonneg (G j)) hB_nonneg |>.mpr (hG j)
        _ = (∑ j : Fin N, p j) * B ^ 2 := (Finset.sum_mul _ _ _).symm
        _ = B ^ 2 := by rw [hp_sum, one_mul]
    linarith
  have hcross : ∀ (r s : Fin m), r ≠ s →
      ∑ idx : Fin m → Fin N, W idx * ⟪f - G (idx r), f - G (idx s)⟫ = 0 := by
    intro r s hrs
    let e := Equiv.funSplitAt r (Fin N)
    have hsplit : ∑ idx : Fin m → Fin N, W idx * ⟪f - G (idx r), f - G (idx s)⟫ =
        ∑ q : Fin N × ({t : Fin m // t ≠ r} → Fin N),
          (p q.1 * ∏ t : {t : Fin m // t ≠ r}, p (q.2 t)) *
            ⟪f - G q.1, f - G (q.2 ⟨s, hrs.symm⟩)⟫ := by
      refine Fintype.sum_equiv e _ _ fun idx => ?_
      have hprod : W idx = p (idx r) * ∏ t : {t : Fin m // t ≠ r}, p (idx t.1) :=
        Fintype.prod_eq_mul_prod_subtype_ne (fun t => p (idx t)) r
      simp [e, hprod]
    rw [hsplit, Fintype.sum_prod_type_right]
    refine Finset.sum_eq_zero fun rest _ => ?_
    have hpull : (∑ j : Fin N,
        (p j * ∏ t : {t : Fin m // t ≠ r}, p (rest t)) *
          ⟪f - G j, f - G (rest ⟨s, hrs.symm⟩)⟫) =
        (∏ t : {t : Fin m // t ≠ r}, p (rest t)) *
          ⟪∑ j : Fin N, p j • (f - G j), f - G (rest ⟨s, hrs.symm⟩)⟫ := by
      rw [sum_inner, Finset.mul_sum]
      refine Finset.sum_congr rfl fun j _ => ?_
      rw [real_inner_smul_left]
      ring
    rw [hpull, hzero_mean, inner_zero_left, mul_zero]
  have hdiag : ∀ r : Fin m,
      ∑ idx : Fin m → Fin N, W idx * ⟪f - G (idx r), f - G (idx r)⟫ =
      ∑ j : Fin N, p j * ‖f - G j‖ ^ 2 := by
    intro r
    let e := Equiv.funSplitAt r (Fin N)
    have hsplit : ∑ idx : Fin m → Fin N, W idx * ⟪f - G (idx r), f - G (idx r)⟫ =
        ∑ q : Fin N × ({t : Fin m // t ≠ r} → Fin N),
          (p q.1 * ∏ t : {t : Fin m // t ≠ r}, p (q.2 t)) * ‖f - G q.1‖ ^ 2 := by
      refine Fintype.sum_equiv e _ _ fun idx => ?_
      have hprod : W idx = p (idx r) * ∏ t : {t : Fin m // t ≠ r}, p (idx t.1) :=
        Fintype.prod_eq_mul_prod_subtype_ne (fun t => p (idx t)) r
      simp [e, hprod]
    rw [hsplit, Fintype.sum_prod_type_right]
    have hrest_sum : ∑ rest : ({t : Fin m // t ≠ r} → Fin N),
        ∏ t : {t : Fin m // t ≠ r}, p (rest t) = 1 := by
      calc
        ∑ rest : ({t : Fin m // t ≠ r} → Fin N), ∏ t : {t : Fin m // t ≠ r}, p (rest t)
            = ∏ _t : {t : Fin m // t ≠ r}, ∑ j : Fin N, p j :=
              (Fintype.prod_sum fun _ j => p j).symm
        _ = 1 := by simp [hp_sum]
    calc
      ∑ rest : ({t : Fin m // t ≠ r} → Fin N),
          ∑ j : Fin N, (p j * ∏ t : {t : Fin m // t ≠ r}, p (rest t)) * ‖f - G j‖ ^ 2
          = ∑ rest : ({t : Fin m // t ≠ r} → Fin N),
              (∏ t : {t : Fin m // t ≠ r}, p (rest t)) *
                (∑ j : Fin N, p j * ‖f - G j‖ ^ 2) := by
            refine Finset.sum_congr rfl fun rest _ => ?_
            rw [Finset.mul_sum]
            refine Finset.sum_congr rfl fun j _ => by ring
      _ = (∑ rest : ({t : Fin m // t ≠ r} → Fin N),
              ∏ t : {t : Fin m // t ≠ r}, p (rest t)) *
            (∑ j : Fin N, p j * ‖f - G j‖ ^ 2) := (Finset.sum_mul _ _ _).symm
      _ = ∑ j : Fin N, p j * ‖f - G j‖ ^ 2 := by rw [hrest_sum, one_mul]
  have hexp : ∀ idx : Fin m → Fin N,
      ‖f - (1 / (m : ℝ)) • ∑ r : Fin m, G (idx r)‖ ^ 2 =
      (1 / (m : ℝ) ^ 2) *
        ∑ r : Fin m, ∑ s : Fin m, ⟪f - G (idx r), f - G (idx s)⟫ := by
    intro idx
    have hrewrite : f - (1 / (m : ℝ)) • ∑ r : Fin m, G (idx r) =
        (1 / (m : ℝ)) • ∑ r : Fin m, (f - G (idx r)) := by
      rw [Finset.sum_sub_distrib, Finset.sum_const, Finset.card_univ, Fintype.card_fin,
        smul_sub, ← Nat.cast_smul_eq_nsmul ℝ, smul_smul]
      simp [hm_ne]
    rw [hrewrite, norm_smul, Real.norm_eq_abs, abs_of_pos (div_pos zero_lt_one hm_pos),
      mul_pow, one_div, inv_pow, ← one_div, ← real_inner_self_eq_norm_sq, sum_inner]
    congr 1
    refine Finset.sum_congr rfl fun r _ => ?_
    rw [inner_sum]
  have havg_eq :
      ∑ idx : Fin m → Fin N, W idx * ‖f - (1 / (m : ℝ)) • ∑ r : Fin m, G (idx r)‖ ^ 2 =
      (∑ j : Fin N, p j * ‖f - G j‖ ^ 2) / (m : ℝ) := by
    simp_rw [hexp]
    have hpull : (∑ idx : Fin m → Fin N,
        W idx * ((1 / (m : ℝ) ^ 2) *
          ∑ r : Fin m, ∑ s : Fin m, ⟪f - G (idx r), f - G (idx s)⟫)) =
        (1 / (m : ℝ) ^ 2) * ∑ r : Fin m, ∑ s : Fin m,
          ∑ idx : Fin m → Fin N, W idx * ⟪f - G (idx r), f - G (idx s)⟫ := by
      have h1 : ∀ idx : Fin m → Fin N,
          W idx * ((1 / (m : ℝ) ^ 2) *
            ∑ r : Fin m, ∑ s : Fin m, ⟪f - G (idx r), f - G (idx s)⟫) =
          (1 / (m : ℝ) ^ 2) *
            ∑ r : Fin m, ∑ s : Fin m, W idx * ⟪f - G (idx r), f - G (idx s)⟫ := by
        intro idx
        rw [← mul_assoc, mul_comm (W idx), mul_assoc, Finset.mul_sum]
        congr 1
        refine Finset.sum_congr rfl fun r _ => Finset.mul_sum _ _ _
      simp_rw [h1]
      rw [← Finset.mul_sum]
      congr 1
      rw [Finset.sum_comm]
      refine Finset.sum_congr rfl fun r _ => Finset.sum_comm
    rw [hpull]
    have hinner : ∑ r : Fin m, ∑ s : Fin m,
        ∑ idx : Fin m → Fin N, W idx * ⟪f - G (idx r), f - G (idx s)⟫ =
        (m : ℝ) * ∑ j : Fin N, p j * ‖f - G j‖ ^ 2 := by
      have hrow : ∀ r : Fin m,
          ∑ s : Fin m, ∑ idx : Fin m → Fin N, W idx * ⟪f - G (idx r), f - G (idx s)⟫ =
          ∑ j : Fin N, p j * ‖f - G j‖ ^ 2 := by
        intro r
        rw [Finset.sum_eq_single r]
        · exact hdiag r
        · intro s _ hsr
          exact hcross r s (Ne.symm hsr)
        · intro h; exact absurd (Finset.mem_univ r) h
      simp [hrow]
    rw [hinner]
    field_simp [hm_ne]
  have havg_le :
      ∑ idx : Fin m → Fin N, W idx * ‖f - (1 / (m : ℝ)) • ∑ r : Fin m, G (idx r)‖ ^ 2 ≤
      (B ^ 2 - ‖f‖ ^ 2) / (m : ℝ) := by
    rw [havg_eq]
    exact div_le_div_of_nonneg_right hvar_le (le_of_lt hm_pos)
  have hexists : ∃ idx : Fin m → Fin N,
      ‖f - (1 / (m : ℝ)) • ∑ r : Fin m, G (idx r)‖ ^ 2 ≤ (B ^ 2 - ‖f‖ ^ 2) / (m : ℝ) := by
    by_contra hall
    push Not at hall
    have hpos_ex : ∃ idx₀ : Fin m → Fin N, 0 < W idx₀ := by
      by_contra hnone
      push Not at hnone
      have h0 : ∑ idx : Fin m → Fin N, W idx = 0 :=
        Finset.sum_eq_zero fun idx _ => le_antisymm (hnone idx) (hW_nonneg idx)
      linarith
    rcases hpos_ex with ⟨idx₀, hidx₀⟩
    have hlt : ∑ idx : Fin m → Fin N, W idx * ((B ^ 2 - ‖f‖ ^ 2) / (m : ℝ)) <
        ∑ idx : Fin m → Fin N, W idx * ‖f - (1 / (m : ℝ)) • ∑ r : Fin m, G (idx r)‖ ^ 2 := by
      refine Finset.sum_lt_sum (fun idx _ =>
          mul_le_mul_of_nonneg_left (le_of_lt (hall idx)) (hW_nonneg idx))
        ⟨idx₀, Finset.mem_univ idx₀, mul_lt_mul_of_pos_left (hall idx₀) hidx₀⟩
    rw [← Finset.sum_mul, hW_sum, one_mul] at hlt
    linarith
  rcases hexists with ⟨idx, hidx⟩
  refine ⟨idx, hidx, le_trans hidx ?_⟩
  exact div_le_div_of_nonneg_right (by linarith [sq_nonneg ‖f‖]) (le_of_lt hm_pos)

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
    ∃ net : SingleHiddenLayer d m,
      Real.sqrt (∑ k : Fin K, μ k * (f (pts k) - net.eval σ (pts k)) ^ 2) ≤
      (M * ∑ j : Fin N, |c j|) / Real.sqrt m := by
  intro f
  set C : ℝ := ∑ j : Fin N, |c j|
  have hC_nonneg : 0 ≤ C := Finset.sum_nonneg fun j _ => abs_nonneg (c j)
  by_cases hC0 : C = 0
  · have hc0 : ∀ j : Fin N, c j = 0 := by
      intro j
      have hle : |c j| ≤ C :=
        Finset.single_le_sum (fun i _ => abs_nonneg (c i)) (Finset.mem_univ j)
      have habs : |c j| = 0 := le_antisymm (hC0 ▸ hle) (abs_nonneg (c j))
      exact abs_eq_zero.mp habs
    let net0 : SingleHiddenLayer d m := ⟨fun _ _ => 0, fun _ => 0, fun _ => 0⟩
    refine ⟨net0, ?_⟩
    have hf0 : ∀ x, f x = 0 := fun x => Finset.sum_eq_zero fun j _ => by simp [hc0 j]
    have hnet0 : ∀ x, net0.eval σ x = 0 := fun x => by simp [net0, SingleHiddenLayer.eval]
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
    have hp_nonneg : ∀ j : Fin N, 0 ≤ p j := fun j => div_nonneg (abs_nonneg _) (le_of_lt hC_pos)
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
                have habs : |(sgn j * C) * σ ((∑ i : Fin d, w j i * pts k i) + b j)| ≤ M * C := by
                  rw [abs_mul, abs_mul, hsgn_abs j, one_mul, abs_of_pos hC_pos, mul_comm C]
                  exact mul_le_mul_of_nonneg_right (hM j k) (le_of_lt hC_pos)
                have h1 := sq_le_sq₀ (abs_nonneg _) (mul_nonneg hM_nonneg hC_nonneg) |>.mpr habs
                rw [sq_abs] at h1
                exact h1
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
      with ⟨idx, _, hbound⟩
    rw [hf_eq] at hbound
    let net : SingleHiddenLayer d m :=
      { weights := fun r => w (idx r)
        biases := fun r => b (idx r)
        outWeights := fun r => (sgn (idx r) * C) / (m : ℝ) }
    have hnet_eq : (1 / (m : ℝ)) • ∑ r : Fin m, G (idx r) = Φ (fun k => net.eval σ (pts k)) := by
      ext k
      simp only [Φ, G, net, SingleHiddenLayer.eval, WithLp.ofLp_smul, WithLp.ofLp_sum,
        Pi.smul_apply, Finset.sum_apply, smul_eq_mul]
      rw [Finset.mul_sum, Finset.mul_sum]
      refine Finset.sum_congr rfl fun r _ => by ring
    have hdiff_eq : Φ (fun k => f (pts k)) - (1 / (m : ℝ)) • ∑ r : Fin m, G (idx r) =
        Φ (fun k => f (pts k) - net.eval σ (pts k)) := by
      rw [hnet_eq]
      ext k
      simp only [Φ, WithLp.ofLp_sub, Pi.sub_apply]
      ring
    rw [hdiff_eq, hΦ_norm_sq] at hbound
    refine ⟨net, ?_⟩
    calc
      Real.sqrt (∑ k : Fin K, μ k * (f (pts k) - net.eval σ (pts k)) ^ 2)
          ≤ Real.sqrt ((M * C) ^ 2 / (m : ℝ)) := Real.sqrt_le_sqrt hbound
      _ = Real.sqrt ((M * C) ^ 2) / Real.sqrt m := Real.sqrt_div (sq_nonneg _) _
      _ = (M * C) / Real.sqrt m := by
            rw [Real.sqrt_sq (mul_nonneg hM_nonneg hC_nonneg)]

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
    ∃ net : SingleHiddenLayer 1 (N + 2),
      ∀ x ∈ Set.Icc a b, |g x - net.eval relu (fun _ => x)| ≤ ω := by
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
  let net : SingleHiddenLayer 1 (N + 2) :=
    { weights := fun j _ => if j.val = 0 then 0 else 1
      biases := fun j => if j.val = 0 then 1 else -knot (j.val - 1)
      outWeights := fun j =>
        if hj : j.val = 0 then g a else coeff ⟨j.val - 1, by omega⟩ }
  have heval_split : ∀ x : ℝ,
      net.eval relu (fun _ => x) =
      g a + ∑ k : Fin (N + 1), coeff k * relu (x - knot k.val) := by
    intro x
    unfold SingleHiddenLayer.eval
    rw [Fin.sum_univ_succ]
    simp only [net, Fin.val_zero, ↓reduceDIte, ↓reduceIte, Fin.sum_univ_one, zero_mul, zero_add,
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
  refine ⟨net, fun x hx => ?_⟩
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
  have heval_eq : net.eval relu (fun _ => x) = g (knot j) + slope j * (x - knot j) := by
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

/-! ### Multi-layer (deep) feedforward neural networks -/

/-- An affine transformation `x ↦ W x + b` from `ℝ^{dIn}` to `ℝ^{dOut}`. -/
structure AffineLayer (dIn dOut : ℕ) where
  /-- Weight matrix (`dOut × dIn`). -/
  weights : Fin dOut → Fin dIn → ℝ
  /-- Bias vector (`dOut`). -/
  biases : Fin dOut → ℝ

/-- Evaluate an affine layer at `x : Fin dIn → ℝ`. -/
def AffineLayer.eval {dIn dOut : ℕ} (layer : AffineLayer dIn dOut)
    (x : Fin dIn → ℝ) : Fin dOut → ℝ :=
  fun j => (∑ i : Fin dIn, layer.weights j i * x i) + layer.biases j

/-- Compose two affine layers (`l₂ ∘ l₁`). -/
def AffineLayer.comp {d₁ d₂ d₃ : ℕ} (l₂ : AffineLayer d₂ d₃) (l₁ : AffineLayer d₁ d₂) :
    AffineLayer d₁ d₃ where
  weights := fun r i => ∑ j : Fin d₂, l₂.weights r j * l₁.weights j i
  biases := fun r => (∑ j : Fin d₂, l₂.weights r j * l₁.biases j) + l₂.biases r

lemma AffineLayer.eval_comp {d₁ d₂ d₃ : ℕ} (l₂ : AffineLayer d₂ d₃) (l₁ : AffineLayer d₁ d₂)
    (x : Fin d₁ → ℝ) :
    (l₂.comp l₁).eval x = l₂.eval (l₁.eval x) := by
  ext r
  simp only [AffineLayer.eval, AffineLayer.comp]
  have h1 : ∑ j : Fin d₂, l₂.weights r j * ((∑ i : Fin d₁, l₁.weights j i * x i) + l₁.biases j) =
      (∑ i : Fin d₁, (∑ j : Fin d₂, l₂.weights r j * l₁.weights j i) * x i) +
      ∑ j : Fin d₂, l₂.weights r j * l₁.biases j := by
    simp_rw [mul_add, Finset.sum_add_distrib, Finset.mul_sum, Finset.sum_mul]
    congr 1
    rw [Finset.sum_comm]
    refine Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => by ring
  rw [h1]
  ring

/-- A multi-layer feedforward neural network from `ℝ^{dIn}` to `ℝ^{dOut}` with `L`
hidden activation layers (`L = 0` is an affine map; `L = 1` is a single-hidden-layer
network). -/
inductive DeepFNN : ℕ → ℕ → ℕ → Type
  | affine {dIn dOut : ℕ} (layer : AffineLayer dIn dOut) : DeepFNN dIn dOut 0
  | cons {dIn dMid dOut L : ℕ} (layer : AffineLayer dIn dMid)
      (rest : DeepFNN dMid dOut L) : DeepFNN dIn dOut (L + 1)

/-- Evaluate a multi-layer feedforward neural network with activation `σ` at `x`. -/
def DeepFNN.eval {dIn dOut L : ℕ} (σ : ℝ → ℝ) :
    DeepFNN dIn dOut L → (Fin dIn → ℝ) → (Fin dOut → ℝ)
  | .affine layer, x => layer.eval x
  | .cons layer rest, x => rest.eval σ (fun j => σ (layer.eval x j))

/-- Compose two multi-layer feedforward networks (`net₂ ∘ net₁`), adding their
hidden-layer depths. -/
def DeepFNN.comp {d₁ d₂ d₃ L₁ L₂ : ℕ} :
    DeepFNN d₂ d₃ L₂ → DeepFNN d₁ d₂ L₁ → DeepFNN d₁ d₃ (L₂ + L₁)
  | .affine l₂, .affine l₁ => .affine (l₂.comp l₁)
  | .cons l₂ rest₂, .affine l₁ => .cons (l₂.comp l₁) rest₂
  | net₂, .cons l₁ rest₁ => .cons l₁ (net₂.comp rest₁)

/-- Composition of `DeepFNN` networks evaluates to function composition. -/
theorem DeepFNN.eval_comp {d₁ d₂ d₃ L₁ L₂ : ℕ} (σ : ℝ → ℝ)
    (net₂ : DeepFNN d₂ d₃ L₂) (net₁ : DeepFNN d₁ d₂ L₁) (x : Fin d₁ → ℝ) :
    (net₂.comp net₁).eval σ x = net₂.eval σ (net₁.eval σ x) := by
  cases net₁ with
  | affine l₁ =>
    cases net₂ with
    | affine l₂ =>
      simp [DeepFNN.comp, DeepFNN.eval, AffineLayer.eval_comp]
    | cons l₂ rest₂ =>
      simp [DeepFNN.comp, DeepFNN.eval, AffineLayer.eval_comp]
  | cons l₁ rest₁ =>
    simp only [DeepFNN.comp, DeepFNN.eval]
    exact DeepFNN.eval_comp σ net₂ rest₁ _

/-- Embed a scalar `SingleHiddenLayer d m` into a depth-`1` `DeepFNN d 1 1`. -/
def DeepFNN.ofSingleHiddenLayer {d m : ℕ} (net : SingleHiddenLayer d m) :
    DeepFNN d 1 1 :=
  .cons ⟨net.weights, net.biases⟩ (.affine ⟨fun _ => net.outWeights, fun _ => 0⟩)

lemma DeepFNN.eval_ofSingleHiddenLayer {d m : ℕ} (σ : ℝ → ℝ)
    (net : SingleHiddenLayer d m) (x : Fin d → ℝ) :
    (DeepFNN.ofSingleHiddenLayer net).eval σ x 0 = net.eval σ x := by
  simp [DeepFNN.ofSingleHiddenLayer, DeepFNN.eval, AffineLayer.eval, SingleHiddenLayer.eval]

/-- Embed a `VectorSingleHiddenLayer d m k` into a depth-`1` `DeepFNN d k 1`. -/
def DeepFNN.ofVectorSingleHiddenLayer {d m k : ℕ} (net : VectorSingleHiddenLayer d m k) :
    DeepFNN d k 1 :=
  .cons ⟨net.weights, net.biases⟩ (.affine ⟨net.outWeights, fun _ => 0⟩)

lemma DeepFNN.eval_ofVectorSingleHiddenLayer {d m k : ℕ} (σ : ℝ → ℝ)
    (net : VectorSingleHiddenLayer d m k) (x : Fin d → ℝ) :
    (DeepFNN.ofVectorSingleHiddenLayer net).eval σ x = net.eval σ x := by
  ext r
  simp [DeepFNN.ofVectorSingleHiddenLayer, DeepFNN.eval, AffineLayer.eval,
    VectorSingleHiddenLayer.eval]

/-- A depth-`1` ReLU pass-through network on `ℝ^d` implementing the identity map via
`t = ReLU(t) - ReLU(-t)`. -/
def reluId (d : ℕ) : DeepFNN d d 1 :=
  .cons
    ⟨Fin.append (fun i k => if i = k then (1 : ℝ) else 0)
      (fun i k => if i = k then (-1 : ℝ) else 0),
     fun _ => 0⟩
    (.affine
      ⟨fun r => Fin.append (fun i => if r = i then (1 : ℝ) else 0)
        (fun i => if r = i then (-1 : ℝ) else 0),
       fun _ => 0⟩)

lemma eval_reluId {d : ℕ} (x : Fin d → ℝ) :
    (reluId d).eval relu x = x := by
  ext r
  simp only [reluId, DeepFNN.eval, AffineLayer.eval, add_zero, Fin.sum_univ_add,
    Fin.append_left, Fin.append_right]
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

/-- Pad a depth-`1` ReLU network by `k` identity pass-through layers to obtain a
depth-`(k + 1)` ReLU network realizing the exact same function. -/
def DeepFNN.padReLUDepth {d dOut : ℕ} (net : DeepFNN d dOut 1) :
    ∀ k : ℕ, DeepFNN d dOut (k + 1)
  | 0 => net
  | k + 1 => (net.padReLUDepth k).comp (reluId d)

lemma DeepFNN.eval_padReLUDepth {d dOut : ℕ} (net : DeepFNN d dOut 1) :
    ∀ (k : ℕ) (x : Fin d → ℝ), (net.padReLUDepth k).eval relu x = net.eval relu x
  | 0, _ => rfl
  | k + 1, x => by
    simp only [DeepFNN.padReLUDepth]
    rw [DeepFNN.eval_comp, eval_reluId, DeepFNN.eval_padReLUDepth net k x]

/-- **Deep Multi-Layer ReLU Universal Approximation Theorem**: for EVERY depth `L ≥ 1`,
every compact `K ⊂ ℝ^d`, every continuous `f` on `K`, and every `ε > 0`, there exists
a depth-`L` ReLU `DeepFNN` uniformly approximating `f` within `ε` on `K`. -/
theorem deepFNN_relu_depth_uat {d L : ℕ} (hL : 1 ≤ L)
    {K : Set (Fin d → ℝ)} (hK : IsCompact K)
    (f : (Fin d → ℝ) → ℝ) (hf : ContinuousOn f K) {ε : ℝ} (hε : 0 < ε) :
    ∃ net : DeepFNN d 1 L, ∀ x ∈ K, |f x - net.eval relu x 0| < ε := by
  rcases Nat.exists_eq_succ_of_ne_zero (by omega : L ≠ 0) with ⟨k, rfl⟩
  rcases relu_uat hK f hf hε with ⟨u, ⟨m, net, hnet⟩, hbd⟩
  refine ⟨(DeepFNN.ofSingleHiddenLayer net).padReLUDepth k, fun x hx => ?_⟩
  rw [DeepFNN.eval_padReLUDepth, DeepFNN.eval_ofSingleHiddenLayer, hnet x]
  exact hbd x hx

end ReLUQuantitativeAndDeep

end FNN
end RigorousNN
