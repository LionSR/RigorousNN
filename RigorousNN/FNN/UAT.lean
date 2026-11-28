/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
import Mathlib.Topology.ContinuousMap.StoneWeierstrass
import Mathlib.Analysis.SpecialFunctions.Trigonometric.Basic
import Mathlib.Topology.MetricSpace.Bounded
import RigorousNN.FNN.Defs

/-!
# Universal approximation theorems for feedforward neural networks

This file proves:
1. Uniform density of trigonometric ridge polynomials on any compact subset
   `K ⊂ ℝ^d` via Mathlib's Stone--Weierstrass theorem (`trigRidge_dense`).
2. One-dimensional to `d`-dimensional lifting for any activation `σ`
   (`uat_of_oneDim`).
3. One-dimensional uniform approximation for every continuous sigmoidal
   activation (`sigmoidal_oneDim_uat`).
4. Cybenko's (1989) universal approximation theorem (`cybenko_uat`) and the
   ReLU universal approximation theorem (`relu_uat`).
5. Universal approximation of arbitrary `n`-qubit quantum state vectors
   `ψ : (Fin n → Fin 2) → ℂ` by single-hidden-layer FNNs
   (`sigmoidal_quantum_state_uat`, `relu_quantum_state_uat`).
-/

open scoped BigOperators Topology

namespace RigorousNN
namespace FNN

section TrigRidge

variable {d : ℕ}

/-- The dot product `x ↦ ∑ i, w i * x i` on `Fin d → ℝ` is continuous. -/
lemma continuous_dot (w : Fin d → ℝ) :
    Continuous (fun x : Fin d → ℝ => ∑ i : Fin d, w i * x i) := by
  have h : ∀ s : Finset (Fin d), Continuous (fun x : Fin d → ℝ => ∑ i ∈ s, w i * x i) := by
    intro s
    classical
    induction s using Finset.induction_on with
    | empty => simpa using continuous_const
    | @insert i s hi ih =>
      simp_rw [Finset.sum_insert hi]
      exact (continuous_const.mul (continuous_apply i)).add ih
  exact h Finset.univ

/-- The cosine ridge function restricted to `K` as an element of `C(K, ℝ)`. -/
noncomputable def cosRidge (K : Set (Fin d → ℝ)) (w : Fin d → ℝ) : C(K, ℝ) :=
  ⟨fun x => Real.cos (∑ i : Fin d, w i * x.1 i),
    Real.continuous_cos.comp ((continuous_dot w).comp continuous_subtype_val)⟩

/-- The sine ridge function restricted to `K` as an element of `C(K, ℝ)`. -/
noncomputable def sinRidge (K : Set (Fin d → ℝ)) (w : Fin d → ℝ) : C(K, ℝ) :=
  ⟨fun x => Real.sin (∑ i : Fin d, w i * x.1 i),
    Real.continuous_sin.comp ((continuous_dot w).comp continuous_subtype_val)⟩

/-- The set of cosine and sine ridge generators on `K`. -/
noncomputable def trigRidgeGenerators (K : Set (Fin d → ℝ)) : Set C(K, ℝ) :=
  Set.range (cosRidge K) ∪ Set.range (sinRidge K)

/-- The real linear span of trigonometric ridge functions on `K`. -/
noncomputable def trigRidgeSubmodule (K : Set (Fin d → ℝ)) : Submodule ℝ C(K, ℝ) :=
  Submodule.span ℝ (trigRidgeGenerators K)

lemma cosRidge_mem_span (K : Set (Fin d → ℝ)) (w : Fin d → ℝ) :
    cosRidge K w ∈ trigRidgeSubmodule K :=
  Submodule.subset_span (Or.inl ⟨w, rfl⟩)

lemma sinRidge_mem_span (K : Set (Fin d → ℝ)) (w : Fin d → ℝ) :
    sinRidge K w ∈ trigRidgeSubmodule K :=
  Submodule.subset_span (Or.inr ⟨w, rfl⟩)

lemma cosRidge_mul_cosRidge (K : Set (Fin d → ℝ)) (w₁ w₂ : Fin d → ℝ) :
    cosRidge K w₁ * cosRidge K w₂ =
      (1 / 2 : ℝ) • cosRidge K (w₁ + w₂) + (1 / 2 : ℝ) • cosRidge K (w₁ - w₂) := by
  ext x
  simp only [ContinuousMap.mul_apply, ContinuousMap.add_apply, ContinuousMap.smul_apply,
    smul_eq_mul, cosRidge, ContinuousMap.coe_mk, Pi.add_apply, Pi.sub_apply]
  have hadd : ∑ i : Fin d, (w₁ i + w₂ i) * x.1 i =
      (∑ i : Fin d, w₁ i * x.1 i) + (∑ i : Fin d, w₂ i * x.1 i) := by
    simp [add_mul, Finset.sum_add_distrib]
  have hsub : ∑ i : Fin d, (w₁ i - w₂ i) * x.1 i =
      (∑ i : Fin d, w₁ i * x.1 i) - (∑ i : Fin d, w₂ i * x.1 i) := by
    simp [sub_mul, Finset.sum_sub_distrib]
  rw [hadd, hsub, Real.cos_add, Real.cos_sub]
  ring

lemma sinRidge_mul_sinRidge (K : Set (Fin d → ℝ)) (w₁ w₂ : Fin d → ℝ) :
    sinRidge K w₁ * sinRidge K w₂ =
      (1 / 2 : ℝ) • cosRidge K (w₁ - w₂) + (-(1 / 2 : ℝ)) • cosRidge K (w₁ + w₂) := by
  ext x
  simp only [ContinuousMap.mul_apply, ContinuousMap.add_apply, ContinuousMap.smul_apply,
    smul_eq_mul, cosRidge, sinRidge, ContinuousMap.coe_mk, Pi.add_apply, Pi.sub_apply]
  have hadd : ∑ i : Fin d, (w₁ i + w₂ i) * x.1 i =
      (∑ i : Fin d, w₁ i * x.1 i) + (∑ i : Fin d, w₂ i * x.1 i) := by
    simp [add_mul, Finset.sum_add_distrib]
  have hsub : ∑ i : Fin d, (w₁ i - w₂ i) * x.1 i =
      (∑ i : Fin d, w₁ i * x.1 i) - (∑ i : Fin d, w₂ i * x.1 i) := by
    simp [sub_mul, Finset.sum_sub_distrib]
  rw [hadd, hsub, Real.cos_add, Real.cos_sub]
  ring

lemma sinRidge_mul_cosRidge (K : Set (Fin d → ℝ)) (w₁ w₂ : Fin d → ℝ) :
    sinRidge K w₁ * cosRidge K w₂ =
      (1 / 2 : ℝ) • sinRidge K (w₁ + w₂) + (1 / 2 : ℝ) • sinRidge K (w₁ - w₂) := by
  ext x
  simp only [ContinuousMap.mul_apply, ContinuousMap.add_apply, ContinuousMap.smul_apply,
    smul_eq_mul, cosRidge, sinRidge, ContinuousMap.coe_mk, Pi.add_apply, Pi.sub_apply]
  have hadd : ∑ i : Fin d, (w₁ i + w₂ i) * x.1 i =
      (∑ i : Fin d, w₁ i * x.1 i) + (∑ i : Fin d, w₂ i * x.1 i) := by
    simp [add_mul, Finset.sum_add_distrib]
  have hsub : ∑ i : Fin d, (w₁ i - w₂ i) * x.1 i =
      (∑ i : Fin d, w₁ i * x.1 i) - (∑ i : Fin d, w₂ i * x.1 i) := by
    simp [sub_mul, Finset.sum_sub_distrib]
  rw [hadd, hsub, Real.sin_add, Real.sin_sub]
  ring

/-- The real subalgebra of `C(K, ℝ)` spanned by cosine and sine ridge functions. -/
noncomputable def trigRidgeSubalgebra (K : Set (Fin d → ℝ)) : Subalgebra ℝ C(K, ℝ) where
  carrier := (trigRidgeSubmodule K : Set C(K, ℝ))
  add_mem' := fun hf hg => (trigRidgeSubmodule K).add_mem hf hg
  zero_mem' := (trigRidgeSubmodule K).zero_mem
  algebraMap_mem' := fun r => by
    have h1 : algebraMap ℝ C(K, ℝ) r = r • cosRidge K 0 := by
      ext x
      simp [cosRidge]
    rw [h1]
    exact (trigRidgeSubmodule K).smul_mem r (cosRidge_mem_span K 0)
  one_mem' := by
    have h1 : (1 : C(K, ℝ)) = cosRidge K 0 := by
      ext x
      simp [cosRidge]
    rw [h1]
    exact cosRidge_mem_span K 0
  mul_mem' := by
    intro f g hf hg
    induction hf using Submodule.span_induction with
    | zero => simp [(trigRidgeSubmodule K).zero_mem]
    | add f₁ f₂ _ _ ih₁ ih₂ =>
      rw [add_mul]
      exact (trigRidgeSubmodule K).add_mem ih₁ ih₂
    | smul a f₁ _ ih =>
      rw [smul_mul_assoc]
      exact (trigRidgeSubmodule K).smul_mem a ih
    | mem f₀ hf₀ =>
      induction hg using Submodule.span_induction with
      | zero => simp [(trigRidgeSubmodule K).zero_mem]
      | add g₁ g₂ _ _ ih₁ ih₂ =>
        rw [mul_add]
        exact (trigRidgeSubmodule K).add_mem ih₁ ih₂
      | smul b g₁ _ ih =>
        rw [mul_smul_comm]
        exact (trigRidgeSubmodule K).smul_mem b ih
      | mem g₀ hg₀ =>
        rcases hf₀ with ⟨w₁, rfl⟩ | ⟨w₁, rfl⟩ <;> rcases hg₀ with ⟨w₂, rfl⟩ | ⟨w₂, rfl⟩
        · rw [cosRidge_mul_cosRidge]
          exact (trigRidgeSubmodule K).add_mem
            ((trigRidgeSubmodule K).smul_mem _ (cosRidge_mem_span K _))
            ((trigRidgeSubmodule K).smul_mem _ (cosRidge_mem_span K _))
        · rw [mul_comm, sinRidge_mul_cosRidge]
          exact (trigRidgeSubmodule K).add_mem
            ((trigRidgeSubmodule K).smul_mem _ (sinRidge_mem_span K _))
            ((trigRidgeSubmodule K).smul_mem _ (sinRidge_mem_span K _))
        · rw [sinRidge_mul_cosRidge]
          exact (trigRidgeSubmodule K).add_mem
            ((trigRidgeSubmodule K).smul_mem _ (sinRidge_mem_span K _))
            ((trigRidgeSubmodule K).smul_mem _ (sinRidge_mem_span K _))
        · rw [sinRidge_mul_sinRidge]
          exact (trigRidgeSubmodule K).add_mem
            ((trigRidgeSubmodule K).smul_mem _ (cosRidge_mem_span K _))
            ((trigRidgeSubmodule K).smul_mem _ (cosRidge_mem_span K _))

lemma trigRidgeSubalgebra_separatesPoints (K : Set (Fin d → ℝ)) :
    (trigRidgeSubalgebra K).SeparatesPoints := by
  intro x y hxy
  have hne : x.1 ≠ y.1 := fun h => hxy (Subtype.ext h)
  have hex : ∃ i : Fin d, x.1 i ≠ y.1 i := by
    by_contra hall
    push Not at hall
    exact hne (funext hall)
  rcases hex with ⟨i, hi⟩
  let w : Fin d → ℝ := Pi.single i (Real.pi / (x.1 i - y.1 i))
  have hdiff : (∑ j : Fin d, w j * x.1 j) - (∑ j : Fin d, w j * y.1 j) = Real.pi := by
    have hx : ∑ j : Fin d, w j * x.1 j = (Real.pi / (x.1 i - y.1 i)) * x.1 i := by
      simp [w, Pi.single_apply]
    have hy : ∑ j : Fin d, w j * y.1 j = (Real.pi / (x.1 i - y.1 i)) * y.1 i := by
      simp [w, Pi.single_apply]
    rw [hx, hy]
    have hsub : x.1 i - y.1 i ≠ 0 := sub_ne_zero.mpr hi
    field_simp [hsub]
  have hsum_eq : ∑ j : Fin d, w j * x.1 j = (∑ j : Fin d, w j * y.1 j) + Real.pi := by
    linarith
  by_cases hcos : Real.cos (∑ j : Fin d, w j * x.1 j) ≠ Real.cos (∑ j : Fin d, w j * y.1 j)
  · exact ⟨cosRidge K w, ⟨cosRidge K w, cosRidge_mem_span K w, rfl⟩, hcos⟩
  · push Not at hcos
    have hcos_neg : Real.cos (∑ j : Fin d, w j * x.1 j) = -Real.cos (∑ j : Fin d, w j * y.1 j) := by
      rw [hsum_eq, Real.cos_add_pi]
    have hcos_zero : Real.cos (∑ j : Fin d, w j * y.1 j) = 0 := by linarith
    have hsin_neg : Real.sin (∑ j : Fin d, w j * x.1 j) = -Real.sin (∑ j : Fin d, w j * y.1 j) := by
      rw [hsum_eq, Real.sin_add_pi]
    have hsin_ne : Real.sin (∑ j : Fin d, w j * x.1 j) ≠ Real.sin (∑ j : Fin d, w j * y.1 j) := by
      intro hsin_eq
      have hsin_zero : Real.sin (∑ j : Fin d, w j * y.1 j) = 0 := by linarith
      have h1 := Real.sin_sq_add_cos_sq (∑ j : Fin d, w j * y.1 j)
      rw [hsin_zero, hcos_zero] at h1
      norm_num at h1
    exact ⟨sinRidge K w, ⟨sinRidge K w, sinRidge_mem_span K w, rfl⟩, hsin_ne⟩

/-- Trigonometric ridge polynomials are uniformly dense in `C(K, ℝ)` for every
compact subset `K ⊂ ℝ^d`. -/
theorem trigRidge_dense {K : Set (Fin d → ℝ)} (hK : IsCompact K)
    (f : (Fin d → ℝ) → ℝ) (hf : ContinuousOn f K) {ε : ℝ} (hε : 0 < ε) :
    ∃ g ∈ trigRidgeSubalgebra K, ∀ x (hx : x ∈ K), |f x - g ⟨x, hx⟩| < ε := by
  have : CompactSpace K := isCompact_iff_compactSpace.mp hK
  let fC : C(K, ℝ) := ⟨fun x => f x.1, continuousOn_iff_continuous_domRestrict.mp hf⟩
  have htop : (trigRidgeSubalgebra K).topologicalClosure = ⊤ :=
    ContinuousMap.subalgebra_topologicalClosure_eq_top_of_separatesPoints
      (trigRidgeSubalgebra K) (trigRidgeSubalgebra_separatesPoints K)
  have hmem : fC ∈ closure (trigRidgeSubalgebra K : Set C(K, ℝ)) := by
    have h : fC ∈ (trigRidgeSubalgebra K).topologicalClosure := by rw [htop]; trivial
    exact h
  rw [Metric.mem_closure_iff] at hmem
  rcases hmem ε hε with ⟨g, hg, hdist⟩
  refine ⟨g, hg, fun x hx => ?_⟩
  have hle : dist (fC ⟨x, hx⟩) (g ⟨x, hx⟩) ≤ dist fC g :=
    ContinuousMap.dist_apply_le_dist (⟨x, hx⟩ : K)
  rw [Real.dist_eq] at hle
  exact lt_of_le_of_lt hle hdist

/-- Lifting theorem: if single-hidden-layer 1D networks with activation `σ`
approximate every continuous function on compact intervals `[a, b]`, then
`d`-dimensional networks with activation `σ` approximate every continuous
function on every compact `K ⊂ ℝ^d`. -/
theorem uat_of_oneDim {σ : ℝ → ℝ}
    (h1D : ∀ (a b : ℝ) (g : ℝ → ℝ), ContinuousOn g (Set.Icc a b) →
      ∀ ε > 0, ∃ u ∈ fnnSpace 1 σ, ∀ t ∈ Set.Icc a b, |g t - u (fun _ => t)| < ε)
    {d : ℕ} {K : Set (Fin d → ℝ)} (hK : IsCompact K)
    (f : (Fin d → ℝ) → ℝ) (hf : ContinuousOn f K) {ε : ℝ} (hε : 0 < ε) :
    ∃ u ∈ fnnSpace d σ, ∀ x ∈ K, |f x - u x| < ε := by
  rcases trigRidge_dense hK f hf (half_pos hε) with ⟨g, hg, hfg⟩
  have happrox : ∀ h ∈ trigRidgeSubmodule K,
      ∀ δ > 0, ∃ u ∈ fnnSpace d σ, ∀ x (hx : x ∈ K), |h ⟨x, hx⟩ - u x| < δ := by
    intro h hh
    induction hh using Submodule.span_induction with
    | zero =>
      intro δ hδ
      exact ⟨0, mem_fnnSpace_zero d σ, fun x hx => by simpa using hδ⟩
    | add h₁ h₂ _ _ ih₁ ih₂ =>
      intro δ hδ
      rcases ih₁ (δ / 2) (half_pos hδ) with ⟨u₁, hu₁, hbound₁⟩
      rcases ih₂ (δ / 2) (half_pos hδ) with ⟨u₂, hu₂, hbound₂⟩
      refine ⟨u₁ + u₂, mem_fnnSpace_add hu₁ hu₂, fun x hx => ?_⟩
      have htri : |(h₁ ⟨x, hx⟩ + h₂ ⟨x, hx⟩) - (u₁ x + u₂ x)| ≤
          |h₁ ⟨x, hx⟩ - u₁ x| + |h₂ ⟨x, hx⟩ - u₂ x| := by
        calc
          |(h₁ ⟨x, hx⟩ + h₂ ⟨x, hx⟩) - (u₁ x + u₂ x)|
              = |(h₁ ⟨x, hx⟩ - u₁ x) + (h₂ ⟨x, hx⟩ - u₂ x)| := by ring_nf
          _ ≤ |h₁ ⟨x, hx⟩ - u₁ x| + |h₂ ⟨x, hx⟩ - u₂ x| := abs_add_le _ _
      simp only [ContinuousMap.add_apply, Pi.add_apply]
      linarith [hbound₁ x hx, hbound₂ x hx]
    | smul c h₁ _ ih =>
      intro δ hδ
      by_cases hc : c = 0
      · subst hc
        exact ⟨0, mem_fnnSpace_zero d σ, fun x hx => by simpa using hδ⟩
      · have hpos : 0 < δ / |c| := div_pos hδ (abs_pos.mpr hc)
        rcases ih (δ / |c|) hpos with ⟨u₁, hu₁, hbound₁⟩
        refine ⟨c • u₁, mem_fnnSpace_smul c hu₁, fun x hx => ?_⟩
        simp only [ContinuousMap.smul_apply, Pi.smul_apply, smul_eq_mul]
        rw [← mul_sub, abs_mul]
        have hlt := mul_lt_mul_of_pos_left (hbound₁ x hx) (abs_pos.mpr hc)
        rwa [mul_div_cancel₀ _ (ne_of_gt (abs_pos.mpr hc))] at hlt
    | mem h₀ hh₀ =>
      intro δ hδ
      rcases hh₀ with ⟨w, rfl⟩ | ⟨w, rfl⟩
      · have hbd := hK.exists_bound_of_continuousOn (continuous_dot w).continuousOn
        rcases hbd with ⟨R, hR⟩
        have hR0 : 0 ≤ max R 0 := le_max_right _ _
        rcases h1D (-max R 0) (max R 0) Real.cos Real.continuous_cos.continuousOn δ hδ with
          ⟨u1, hu1, hu1_bd⟩
        refine ⟨fun x => u1 (fun _ => ∑ i, w i * x i), mem_fnnSpace_comp_dot hu1 w, fun x hx => ?_⟩
        have hnorm : |∑ i : Fin d, w i * x i| ≤ max R 0 := by
          have h := hR x hx
          rw [Real.norm_eq_abs] at h
          exact le_trans h (le_max_left R 0)
        have hIcc : (∑ i : Fin d, w i * x i) ∈ Set.Icc (-max R 0) (max R 0) :=
          abs_le.mp hnorm
        exact hu1_bd _ hIcc
      · have hbd := hK.exists_bound_of_continuousOn (continuous_dot w).continuousOn
        rcases hbd with ⟨R, hR⟩
        rcases h1D (-max R 0) (max R 0) Real.sin Real.continuous_sin.continuousOn δ hδ with
          ⟨u1, hu1, hu1_bd⟩
        refine ⟨fun x => u1 (fun _ => ∑ i, w i * x i), mem_fnnSpace_comp_dot hu1 w, fun x hx => ?_⟩
        have hnorm : |∑ i : Fin d, w i * x i| ≤ max R 0 := by
          have h := hR x hx
          rw [Real.norm_eq_abs] at h
          exact le_trans h (le_max_left R 0)
        have hIcc : (∑ i : Fin d, w i * x i) ∈ Set.Icc (-max R 0) (max R 0) :=
          abs_le.mp hnorm
        exact hu1_bd _ hIcc
  rcases happrox g hg (ε / 2) (half_pos hε) with ⟨u, hu, hgu⟩
  refine ⟨u, hu, fun x hx => ?_⟩
  calc
    |f x - u x| = |(f x - g ⟨x, hx⟩) + (g ⟨x, hx⟩ - u x)| := by ring_nf
    _ ≤ |f x - g ⟨x, hx⟩| + |g ⟨x, hx⟩ - u x| := abs_add_le _ _
    _ < ε / 2 + ε / 2 := add_lt_add (hfg x hx) (hgu x hx)
    _ = ε := add_halves ε

end TrigRidge

section SigmoidalAndReLU

/-- Every continuous sigmoidal function is globally bounded on `ℝ` by some `M ≥ 1`. -/
lemma IsSigmoidal.exists_bound {σ : ℝ → ℝ} (hcont : Continuous σ) (hsig : IsSigmoidal σ) :
    ∃ M : ℝ, 1 ≤ M ∧ ∀ t : ℝ, |σ t| ≤ M := by
  have hbot : ∀ᶠ t in Filter.atBot, |σ t - 0| < 1 :=
    (Metric.tendsto_nhds.mp hsig.1) 1 one_pos
  have htop : ∀ᶠ t in Filter.atTop, |σ t - 1| < 1 :=
    (Metric.tendsto_nhds.mp hsig.2) 1 one_pos
  rcases Filter.eventually_atBot.mp hbot with ⟨A, hA⟩
  rcases Filter.eventually_atTop.mp htop with ⟨B, hB⟩
  have hcomp : IsCompact (Set.Icc (min A B) (max A B)) := isCompact_Icc
  rcases hcomp.exists_bound_of_continuousOn hcont.continuousOn with ⟨C, hC⟩
  refine ⟨max 2 C, le_trans (by norm_num) (le_max_left 2 C), fun t => ?_⟩
  by_cases h1 : t ≤ A
  · have := hA t h1
    simp only [sub_zero] at this
    exact le_trans (le_of_lt this) (le_trans (by norm_num) (le_max_left 2 C))
  · by_cases h2 : B ≤ t
    · have := hB t h2
      have hle : |σ t| ≤ 2 := by
        calc
          |σ t| = |(σ t - 1) + 1| := by ring_nf
          _ ≤ |σ t - 1| + |(1 : ℝ)| := abs_add_le _ _
          _ ≤ 1 + 1 := by norm_num; linarith
          _ = 2 := by norm_num
      exact le_trans hle (le_max_left 2 C)
    · push Not at h1 h2
      have hmem : t ∈ Set.Icc (min A B) (max A B) :=
        ⟨le_trans (min_le_left A B) (le_of_lt h1), le_trans (le_of_lt h2) (le_max_right A B)⟩
      have hnorm := hC t hmem
      rw [Real.norm_eq_abs] at hnorm
      exact le_trans hnorm (le_max_right 2 C)

/-- Every constant function on `Fin 1 → ℝ` belongs to `fnnSpace 1 σ` for any
sigmoidal activation `σ`. -/
lemma IsSigmoidal.const_mem_fnnSpace {σ : ℝ → ℝ} (hsig : IsSigmoidal σ) (c : ℝ) :
    (fun _ : Fin 1 → ℝ => c) ∈ fnnSpace 1 σ := by
  have htop : ∀ᶠ t in Filter.atTop, |σ t - 1| < 1 / 2 :=
    (Metric.tendsto_nhds.mp hsig.2) (1 / 2) (by norm_num)
  rcases Filter.eventually_atTop.mp htop with ⟨s₀, hs₀⟩
  have hne : σ s₀ ≠ 0 := by
    have h := hs₀ s₀ le_rfl
    intro h0
    rw [h0] at h
    norm_num at h
  have hu := mem_fnnSpace_singleUnit σ (c / σ s₀) (0 : Fin 1 → ℝ) s₀
  convert hu using 1
  ext x
  simp [div_mul_cancel₀ _ hne]

/-- Telescoping identity for finite differences over `Fin N`. -/
lemma sum_diff_lt {N : ℕ} (f : ℕ → ℝ) (j : ℕ) (hj : j ≤ N) :
    (∑ k : Fin N with k.1 < j, (f (k.1 + 1) - f k.1)) = f j - f 0 := by
  induction j with
  | zero =>
    simp
  | succ j ih =>
    have hjN : j < N := Nat.lt_of_succ_le hj
    have hsplit :
        (Finset.univ.filter fun k : Fin N => k.1 < j + 1) =
        insert ⟨j, hjN⟩ (Finset.univ.filter fun k : Fin N => k.1 < j) := by
      ext k
      simp only [Finset.mem_filter, Finset.mem_univ, true_and, Finset.mem_insert,
        Fin.ext_iff]
      omega
    have hnotmem : (⟨j, hjN⟩ : Fin N) ∉ (Finset.univ.filter fun k : Fin N => k.1 < j) := by
      simp
    rw [hsplit, Finset.sum_insert hnotmem, ih (Nat.le_of_succ_le hj)]
    ring

/-- One-dimensional Cybenko approximation: single-hidden-layer networks with any
continuous sigmoidal activation are uniformly dense in `C([a, b], ℝ)`. -/
theorem sigmoidal_oneDim_uat {σ : ℝ → ℝ} (hcont : Continuous σ) (hsig : IsSigmoidal σ)
    (a b : ℝ) (g : ℝ → ℝ) (hg : ContinuousOn g (Set.Icc a b)) {ε : ℝ} (hε : 0 < ε) :
    ∃ u ∈ fnnSpace 1 σ, ∀ t ∈ Set.Icc a b, |g t - u (fun _ => t)| < ε := by
  by_cases hab : a < b
  · rcases hsig.exists_bound hcont with ⟨M, hM1, hM⟩
    have hMpos : 0 < M := lt_of_lt_of_le zero_lt_one hM1
    let η : ℝ := ε / (4 * M + 4)
    have hη : 0 < η := div_pos hε (by linarith)
    have hunif : UniformContinuousOn g (Set.Icc a b) :=
      isCompact_Icc.uniformContinuousOn_of_continuous hg
    rw [Metric.uniformContinuousOn_iff] at hunif
    rcases hunif η hη with ⟨δ, hδ, hδ_spec⟩
    obtain ⟨N, hN⟩ := exists_nat_gt ((b - a) / δ)
    let N' : ℕ := max N 1
    have hN'pos : 0 < N' := lt_of_lt_of_le zero_lt_one (le_max_right N 1)
    have hN'real : (0 : ℝ) < (N' : ℝ) := Nat.cast_pos.mpr hN'pos
    let step : ℝ := (b - a) / (N' : ℝ)
    have hstep_pos : 0 < step := div_pos (sub_pos.mpr hab) hN'real
    have hstep_lt : step < δ := by
      have h1 : (b - a) / δ < (N' : ℝ) :=
        lt_of_lt_of_le hN (Nat.cast_le.mpr (le_max_left N 1))
      have h2 : b - a < (N' : ℝ) * δ := (div_lt_iff₀ hδ).mp h1
      exact (div_lt_iff₀ hN'real).mpr (by linarith)
    let grid : ℕ → ℝ := fun k => a + (k : ℝ) * step
    have hgrid_mem : ∀ k : ℕ, k ≤ N' → grid k ∈ Set.Icc a b := by
      intro k hk
      constructor
      · dsimp [grid]
        have : 0 ≤ (k : ℝ) * step := mul_nonneg (Nat.cast_nonneg k) (le_of_lt hstep_pos)
        linarith
      · dsimp [grid]
        have hk' : (k : ℝ) ≤ (N' : ℝ) := Nat.cast_le.mpr hk
        have hmul : (k : ℝ) * step ≤ (N' : ℝ) * step :=
          mul_le_mul_of_nonneg_right hk' (le_of_lt hstep_pos)
        have hNstep : (N' : ℝ) * step = b - a := by
          dsimp [step]
          exact mul_div_cancel₀ _ (ne_of_gt hN'real)
        linarith
    have hjump_lt : ∀ k : Fin N', |g (grid (k.1 + 1)) - g (grid k.1)| < η := by
      intro k
      have hk1 : grid (k.1 + 1) ∈ Set.Icc a b := hgrid_mem (k.1 + 1) k.2
      have hk0 : grid k.1 ∈ Set.Icc a b := hgrid_mem k.1 (le_of_lt k.2)
      have hdist : dist (grid (k.1 + 1)) (grid k.1) < δ := by
        rw [Real.dist_eq]
        have hsub : grid (k.1 + 1) - grid k.1 = step := by
          dsimp [grid]; push_cast; ring
        rw [hsub, abs_of_pos hstep_pos]
        exact hstep_lt
      simpa [Real.dist_eq] using hδ_spec (grid (k.1 + 1)) hk1 (grid k.1) hk0 hdist
    let V : ℝ := ∑ k : Fin N', |g (grid (k.1 + 1)) - g (grid k.1)|
    have hV_nonneg : 0 ≤ V := Finset.sum_nonneg fun k _ => abs_nonneg _
    let τ : ℝ := ε / (4 * (V + 1))
    have hτ : 0 < τ := div_pos hε (by linarith)
    rcases Filter.eventually_atBot.mp ((Metric.tendsto_nhds.mp hsig.1) τ hτ) with ⟨R₁, hR₁⟩
    rcases Filter.eventually_atTop.mp ((Metric.tendsto_nhds.mp hsig.2) τ hτ) with ⟨R₂, hR₂⟩
    let R : ℝ := max (max (-R₁) R₂) 1
    have hR_pos : 0 < R := lt_of_lt_of_le zero_lt_one (le_max_right _ _)
    let lam : ℝ := (R + 1) / step
    have hlam_pos : 0 < lam := div_pos (by linarith) hstep_pos
    have hlam_step : lam * step = R + 1 := div_mul_cancel₀ _ (ne_of_gt hstep_pos)
    let u : (Fin 1 → ℝ) → ℝ := fun x =>
      g a + ∑ k : Fin N', (g (grid (k.1 + 1)) - g (grid k.1)) * σ (lam * (x 0 - grid k.1))
    have hu_mem : u ∈ fnnSpace 1 σ := by
      have hconst := hsig.const_mem_fnnSpace (g a)
      have hterms : ∀ k ∈ (Finset.univ : Finset (Fin N')),
          (fun x : Fin 1 → ℝ =>
            (g (grid (k.1 + 1)) - g (grid k.1)) * σ (lam * (x 0 - grid k.1))) ∈ fnnSpace 1 σ := by
        intro k _
        have hs := mem_fnnSpace_singleUnit σ (g (grid (k.1 + 1)) - g (grid k.1))
          (fun _ : Fin 1 => lam) (-(lam * grid k.1))
        convert hs using 1
        ext x
        simp only [Fin.sum_univ_one]
        congr 2
        ring
      have hsum := mem_fnnSpace_finset_sum Finset.univ _ hterms
      exact mem_fnnSpace_add hconst hsum
    refine ⟨u, hu_mem, fun t ht => ?_⟩
    -- Locate the cell `j < N'` such that `grid j ≤ t ≤ grid (j + 1)`.
    let q : ℕ := Nat.floor ((t - a) / step)
    let j : ℕ := min (N' - 1) q
    have hj_lt : j < N' := lt_of_le_of_lt (min_le_left _ _) (Nat.sub_lt hN'pos zero_lt_one)
    have hq_nonneg : 0 ≤ (t - a) / step := div_nonneg (sub_nonneg.mpr ht.1) (le_of_lt hstep_pos)
    have ht_ge : grid j ≤ t := by
      have h1 : (j : ℝ) ≤ (q : ℝ) := Nat.cast_le.mpr (min_le_right _ _)
      have h2 : (q : ℝ) ≤ (t - a) / step := Nat.floor_le hq_nonneg
      have h3 : (j : ℝ) * step ≤ t - a := (le_div_iff₀ hstep_pos).mp (le_trans h1 h2)
      dsimp [grid]; linarith
    have ht_le : t ≤ grid (j + 1) := by
      by_cases hmin : q ≤ N' - 1
      · have hjq : j = q := min_eq_right hmin
        rw [hjq]
        have hlt : (t - a) / step < (q : ℝ) + 1 := Nat.lt_floor_add_one _
        have hmul : t - a < ((q : ℝ) + 1) * step := (div_lt_iff₀ hstep_pos).mp hlt
        dsimp [grid]; push_cast; linarith
      · push Not at hmin
        have hjN : j = N' - 1 := min_eq_left (le_of_lt hmin)
        have hj1 : j + 1 = N' := by omega
        rw [hj1]
        have hgridN : grid N' = b := by
          dsimp [grid, step]
          rw [mul_div_cancel₀ _ (ne_of_gt hN'real)]
          ring
        rw [hgridN]
        exact ht.2
    have hgt_close : |g t - g (grid j)| < η := by
      have hdist : dist t (grid j) < δ := by
        rw [Real.dist_eq, abs_of_nonneg (sub_nonneg.mpr ht_ge)]
        have hsub : grid (j + 1) - grid j = step := by dsimp [grid]; push_cast; ring
        linarith
      simpa [Real.dist_eq] using hδ_spec t ht (grid j) (hgrid_mem j (le_of_lt hj_lt)) hdist
    have htele :
        g (grid j) = g a + ∑ k : Fin N' with k.1 < j, (g (grid (k.1 + 1)) - g (grid k.1)) := by
      have h0 : grid 0 = a := by simp [grid]
      have hs := sum_diff_lt (fun k => g (grid k)) j (le_of_lt hj_lt)
      rw [h0] at hs
      linarith
    have hdiff_eq : u (fun _ => t) - g (grid j) =
        ∑ k : Fin N', (g (grid (k.1 + 1)) - g (grid k.1)) *
          (σ (lam * (t - grid k.1)) - if k.1 < j then 1 else 0) := by
      dsimp [u]
      rw [htele]
      have hsub_sum :
          (∑ k : Fin N', (g (grid (k.1 + 1)) - g (grid k.1)) * σ (lam * (t - grid k.1))) -
          (∑ k : Fin N' with k.1 < j, (g (grid (k.1 + 1)) - g (grid k.1))) =
          ∑ k : Fin N', (g (grid (k.1 + 1)) - g (grid k.1)) *
            (σ (lam * (t - grid k.1)) - if k.1 < j then 1 else 0) := by
        rw [Finset.sum_filter, ← Finset.sum_sub_distrib]
        congr 1; ext k
        split_ifs <;> ring
      linarith
    have hterm_bound : ∀ k : Fin N',
        |(g (grid (k.1 + 1)) - g (grid k.1)) *
          (σ (lam * (t - grid k.1)) - if k.1 < j then 1 else 0)| ≤
        |g (grid (k.1 + 1)) - g (grid k.1)| * τ +
        (if k.1 = j ∨ k.1 = j + 1 then η * M else 0) := by
      intro k
      rw [abs_mul]
      by_cases hklt : k.1 < j
      · rw [ite_eq_left hklt]
        have hk1 : (k.1 + 1 : ℕ) ≤ j := hklt
        have hstep_le : step ≤ t - grid k.1 := by
          have : (k.1 : ℝ) + 1 ≤ (j : ℝ) := by exact_mod_cast hk1
          have h1 : grid k.1 + step ≤ grid j := by
            dsimp [grid]
            nlinarith
          linarith
        have harg : R₂ ≤ lam * (t - grid k.1) := by
          have h1 : lam * step ≤ lam * (t - grid k.1) :=
            mul_le_mul_of_nonneg_left hstep_le (le_of_lt hlam_pos)
          have h2 : R₂ ≤ R := le_trans (le_max_right _ _) (le_max_left _ _)
          linarith
        have hsig_le : |σ (lam * (t - grid k.1)) - 1| ≤ τ := by
          simpa [Real.dist_eq] using le_of_lt (hR₂ _ harg)
        have hmul := mul_le_mul_of_nonneg_left hsig_le
          (abs_nonneg (g (grid (k.1 + 1)) - g (grid k.1)))
        have hnonneg : (0 : ℝ) ≤ if k.1 = j ∨ k.1 = j + 1 then η * M else 0 := by
          split_ifs <;> positivity
        linarith
      · rw [ite_eq_right hklt, sub_zero]
        by_cases hmid : k.1 = j ∨ k.1 = j + 1
        · rw [ite_eq_left hmid]
          have h1 : |g (grid (k.1 + 1)) - g (grid k.1)| * |σ (lam * (t - grid k.1))| ≤ η * M :=
            mul_le_mul (le_of_lt (hjump_lt k)) (hM _) (abs_nonneg _) (le_of_lt hη)
          have h2 : 0 ≤ |g (grid (k.1 + 1)) - g (grid k.1)| * τ := by positivity
          linarith
        · rw [ite_eq_right hmid, add_zero]
          have hge : j + 2 ≤ k.1 := by omega
          have hstep_le : t - grid k.1 ≤ -step := by
            have : (j : ℝ) + 2 ≤ (k.1 : ℝ) := by exact_mod_cast hge
            have h1 : grid (j + 1) + step ≤ grid k.1 := by
              dsimp [grid]; push_cast; nlinarith
            linarith
          have harg : lam * (t - grid k.1) ≤ R₁ := by
            have h1 : lam * (t - grid k.1) ≤ lam * (-step) :=
              mul_le_mul_of_nonneg_left hstep_le (le_of_lt hlam_pos)
            have h2 : -R₁ ≤ R := le_trans (le_max_left _ _) (le_max_left _ _)
            linarith
          have hsig_le : |σ (lam * (t - grid k.1))| ≤ τ := by
            simpa [Real.dist_eq, sub_zero] using le_of_lt (hR₁ _ harg)
          exact mul_le_mul_of_nonneg_left hsig_le (abs_nonneg _)
    have hsum_mid : (∑ k : Fin N', if k.1 = j ∨ k.1 = j + 1 then η * M else 0) ≤ 2 * (η * M) := by
      have hle : ∀ k : Fin N', (if k.1 = j ∨ k.1 = j + 1 then η * M else 0) ≤
          (if k.1 = j then η * M else 0) + (if k.1 = j + 1 then η * M else 0) := by
        intro k
        by_cases h1 : k.1 = j <;> by_cases h2 : k.1 = j + 1 <;> simp [h1, h2]
      calc
        (∑ k : Fin N', if k.1 = j ∨ k.1 = j + 1 then η * M else 0)
            ≤ ∑ k : Fin N', ((if k.1 = j then η * M else 0) + (if k.1 = j + 1 then η * M else 0)) :=
              Finset.sum_le_sum fun k _ => hle k
        _ = (∑ k : Fin N', if k.1 = j then η * M else 0) +
            (∑ k : Fin N', if k.1 = j + 1 then η * M else 0) := Finset.sum_add_distrib
        _ ≤ η * M + η * M := by
          have h1 : (∑ k : Fin N', if k.1 = j then η * M else 0) ≤ η * M := by
            rw [← Finset.sum_filter]
            have hsub : (Finset.univ.filter fun k : Fin N' => k.1 = j) ⊆ {⟨j, hj_lt⟩} := by
              intro k hk; simp only [Finset.mem_filter, Finset.mem_univ, true_and] at hk
              simp [Fin.ext_iff, hk]
            calc
              (∑ k ∈ Finset.univ.filter fun k : Fin N' => k.1 = j, η * M)
                  ≤ ∑ _k ∈ ({⟨j, hj_lt⟩} : Finset (Fin N')), η * M :=
                    Finset.sum_le_sum_of_subset_of_nonneg hsub (fun _ _ _ => by positivity)
              _ = η * M := by simp
          have h2 : (∑ k : Fin N', if k.1 = j + 1 then η * M else 0) ≤ η * M := by
            by_cases hj1 : j + 1 < N'
            · rw [← Finset.sum_filter]
              have hsub : (Finset.univ.filter fun k : Fin N' => k.1 = j + 1) ⊆ {⟨j + 1, hj1⟩} := by
                intro k hk; simp only [Finset.mem_filter, Finset.mem_univ, true_and] at hk
                simp [Fin.ext_iff, hk]
              calc
                (∑ k ∈ Finset.univ.filter fun k : Fin N' => k.1 = j + 1, η * M)
                    ≤ ∑ _k ∈ ({⟨j + 1, hj1⟩} : Finset (Fin N')), η * M :=
                      Finset.sum_le_sum_of_subset_of_nonneg hsub (fun _ _ _ => by positivity)
                _ = η * M := by simp
            · have hempty : ∀ k : Fin N', k.1 ≠ j + 1 := fun k hk => hj1 (hk ▸ k.2)
              simp only [hempty, ↓reduceIte, Finset.sum_const_zero]
              positivity
          linarith
        _ = 2 * (η * M) := by ring
    have hdiff_bound : |u (fun _ => t) - g (grid j)| ≤ V * τ + 2 * (η * M) := by
      rw [hdiff_eq]
      calc
        |∑ k : Fin N', (g (grid (k.1 + 1)) - g (grid k.1)) *
            (σ (lam * (t - grid k.1)) - if k.1 < j then 1 else 0)|
            ≤ ∑ k : Fin N', |(g (grid (k.1 + 1)) - g (grid k.1)) *
                (σ (lam * (t - grid k.1)) - if k.1 < j then 1 else 0)| :=
              Finset.abs_sum_le_sum_abs _ _
        _ ≤ ∑ k : Fin N', (|g (grid (k.1 + 1)) - g (grid k.1)| * τ +
              (if k.1 = j ∨ k.1 = j + 1 then η * M else 0)) :=
            Finset.sum_le_sum fun k _ => hterm_bound k
        _ = V * τ + ∑ k : Fin N', (if k.1 = j ∨ k.1 = j + 1 then η * M else 0) := by
            rw [Finset.sum_add_distrib, ← Finset.sum_mul]
        _ ≤ V * τ + 2 * (η * M) := by linarith
    have hVtau : V * τ < ε / 4 := by
      dsimp [τ]
      have hpos : (0 : ℝ) < 4 * (V + 1) := by linarith
      rw [mul_div_assoc', div_lt_div_iff₀ hpos (by norm_num : (0 : ℝ) < 4)]
      nlinarith
    have hη_bound : (2 * M + 1) * η < ε / 2 := by
      dsimp [η]
      have hpos : (0 : ℝ) < 4 * M + 4 := by linarith
      rw [mul_div_assoc', div_lt_div_iff₀ hpos (by norm_num : (0 : ℝ) < 2)]
      nlinarith
    calc
      |g t - u (fun _ => t)| = |(g t - g (grid j)) - (u (fun _ => t) - g (grid j))| := by ring_nf
      _ ≤ |g t - g (grid j)| + |u (fun _ => t) - g (grid j)| := abs_sub _ _
      _ < η + (V * τ + 2 * (η * M)) := by linarith
      _ = (2 * M + 1) * η + V * τ := by ring
      _ < ε / 2 + ε / 4 := by linarith
      _ < ε := by linarith
  · -- Degenerate interval `b ≤ a`: either empty or singleton `{a}`.
    refine ⟨fun _ => g a, hsig.const_mem_fnnSpace (g a), fun t ht => ?_⟩
    have hta : t = a := le_antisymm (le_trans ht.2 (not_lt.mp hab)) ht.1
    rw [hta, sub_self, abs_zero]
    exact hε

/-- **Cybenko's Universal Approximation Theorem (1989)**: single-hidden-layer
feedforward networks with any continuous sigmoidal activation `σ` uniformly
approximate every continuous function on every compact subset `K ⊂ ℝ^d`. -/
theorem cybenko_uat {σ : ℝ → ℝ} (hcont : Continuous σ) (hsig : IsSigmoidal σ)
    {d : ℕ} {K : Set (Fin d → ℝ)} (hK : IsCompact K)
    (f : (Fin d → ℝ) → ℝ) (hf : ContinuousOn f K) {ε : ℝ} (hε : 0 < ε) :
    ∃ u ∈ fnnSpace d σ, ∀ x ∈ K, |f x - u x| < ε :=
  uat_of_oneDim (fun a b g hg _ hδ => sigmoidal_oneDim_uat hcont hsig a b g hg hδ) hK f hf hε

/-- **Universal Approximation Theorem for ReLU Networks**: single-hidden-layer
`ReLU` networks uniformly approximate every continuous function on every compact
subset `K ⊂ ℝ^d`. -/
theorem relu_uat {d : ℕ} {K : Set (Fin d → ℝ)} (hK : IsCompact K)
    (f : (Fin d → ℝ) → ℝ) (hf : ContinuousOn f K) {ε : ℝ} (hε : 0 < ε) :
    ∃ u ∈ fnnSpace d relu, ∀ x ∈ K, |f x - u x| < ε := by
  rcases cybenko_uat continuous_ramp isSigmoidal_ramp hK f hf hε with ⟨u, hu, hbound⟩
  exact ⟨u, mem_fnnSpace_relu_of_ramp hu, hbound⟩

end SigmoidalAndReLU

section QuantumStates

/-- Canonical embedding of `n`-qubit basis configurations into `{0, 1}^n ⊂ ℝ^n`. -/
def bitEmbed {n : ℕ} (v : Fin n → Fin 2) : Fin n → ℝ :=
  fun i => ((v i : ℕ) : ℝ)

lemma bitEmbed_injective {n : ℕ} : Function.Injective (@bitEmbed n) := by
  intro v w h
  ext i
  have hi : ((v i : ℕ) : ℝ) = ((w i : ℕ) : ℝ) := congrFun h i
  exact Nat.cast_injective hi

/-- Every function on the finite discrete set `Set.range (@bitEmbed n)` extends
to a function continuous on that compact set. -/
lemma continuousOn_range_bitEmbed {n : ℕ} (f : (Fin n → ℝ) → ℝ) :
    ContinuousOn f (Set.range (@bitEmbed n)) := by
  have hfin : (Set.range (@bitEmbed n)).Finite := Set.finite_range _
  rw [continuousOn_iff_continuous_domRestrict]
  have : Finite (Set.range (@bitEmbed n)) := hfin.to_subtype
  have : DiscreteTopology (Set.range (@bitEmbed n)) :=
    Finite.instDiscreteTopology
  exact continuous_of_discreteTopology

/-- Universal approximation of arbitrary `n`-qubit quantum state vectors by
single-hidden-layer networks with any continuous sigmoidal activation `σ`,
in both `ℓ^∞` and `ℓ^2` norms. -/
theorem sigmoidal_quantum_state_uat {σ : ℝ → ℝ} (hcont : Continuous σ) (hsig : IsSigmoidal σ)
    {n : ℕ} (ψ : (Fin n → Fin 2) → ℂ) {ε : ℝ} (hε : 0 < ε) :
    ∃ uRe ∈ fnnSpace n σ, ∃ uIm ∈ fnnSpace n σ,
      let u : (Fin n → Fin 2) → ℂ := fun v =>
        (uRe (bitEmbed v) : ℂ) + (uIm (bitEmbed v) : ℂ) * Complex.I
      (∀ v, ‖ψ v - u v‖ < ε) ∧
      Real.sqrt (∑ v : Fin n → Fin 2, ‖ψ v - u v‖ ^ 2) < ε := by
  let K : Set (Fin n → ℝ) := Set.range (@bitEmbed n)
  have hK : IsCompact K := (Set.finite_range _).isCompact
  let fRe : (Fin n → ℝ) → ℝ := fun x =>
    if h : ∃ v, bitEmbed v = x then (ψ h.choose).re else 0
  let fIm : (Fin n → ℝ) → ℝ := fun x =>
    if h : ∃ v, bitEmbed v = x then (ψ h.choose).im else 0
  have hfRe_val : ∀ v : Fin n → Fin 2, fRe (bitEmbed v) = (ψ v).re := by
    intro v
    have hex : ∃ w, bitEmbed w = bitEmbed v := ⟨v, rfl⟩
    simp only [fRe, dite_eq_left hex]
    rw [bitEmbed_injective hex.choose_spec]
  have hfIm_val : ∀ v : Fin n → Fin 2, fIm (bitEmbed v) = (ψ v).im := by
    intro v
    have hex : ∃ w, bitEmbed w = bitEmbed v := ⟨v, rfl⟩
    simp only [fIm, dite_eq_left hex]
    rw [bitEmbed_injective hex.choose_spec]
  let δ : ℝ := ε / (2 * (2 ^ n : ℝ))
  have hpow_pos : (0 : ℝ) < (2 ^ n : ℝ) := by positivity
  have hδ : 0 < δ := div_pos hε (by positivity)
  rcases cybenko_uat hcont hsig hK fRe (continuousOn_range_bitEmbed fRe) hδ with
    ⟨uRe, huRe, hbdRe⟩
  rcases cybenko_uat hcont hsig hK fIm (continuousOn_range_bitEmbed fIm) hδ with
    ⟨uIm, huIm, hbdIm⟩
  refine ⟨uRe, huRe, uIm, huIm, ?_, ?_⟩
  · intro v
    have hre : |(ψ v).re - uRe (bitEmbed v)| < δ := by
      simpa [hfRe_val v] using hbdRe (bitEmbed v) ⟨v, rfl⟩
    have him : |(ψ v).im - uIm (bitEmbed v)| < δ := by
      simpa [hfIm_val v] using hbdIm (bitEmbed v) ⟨v, rfl⟩
    have hnorm : ‖ψ v - ((uRe (bitEmbed v) : ℂ) + (uIm (bitEmbed v) : ℂ) * Complex.I)‖ ≤
        |(ψ v).re - uRe (bitEmbed v)| + |(ψ v).im - uIm (bitEmbed v)| := by
      have h := Complex.norm_le_abs_re_add_abs_im
        (ψ v - ((uRe (bitEmbed v) : ℂ) + (uIm (bitEmbed v) : ℂ) * Complex.I))
      simpa using h
    have h2δ : 2 * δ ≤ ε := by
      dsimp [δ]
      have h1 : (1 : ℝ) ≤ (2 ^ n : ℝ) := one_le_pow₀ (by norm_num)
      rw [mul_div_assoc', div_le_iff₀ (by positivity : (0 : ℝ) < 2 * (2 ^ n : ℝ))]
      nlinarith
    linarith
  · have hpt : ∀ v : Fin n → Fin 2,
        ‖ψ v - ((uRe (bitEmbed v) : ℂ) + (uIm (bitEmbed v) : ℂ) * Complex.I)‖ < 2 * δ := by
      intro v
      have hre : |(ψ v).re - uRe (bitEmbed v)| < δ := by
        simpa [hfRe_val v] using hbdRe (bitEmbed v) ⟨v, rfl⟩
      have him : |(ψ v).im - uIm (bitEmbed v)| < δ := by
        simpa [hfIm_val v] using hbdIm (bitEmbed v) ⟨v, rfl⟩
      have h := Complex.norm_le_abs_re_add_abs_im
        (ψ v - ((uRe (bitEmbed v) : ℂ) + (uIm (bitEmbed v) : ℂ) * Complex.I))
      simp only [Complex.sub_re, Complex.add_re, Complex.ofReal_re, Complex.mul_re,
        Complex.I_re, mul_zero, Complex.ofReal_im, Complex.I_im, mul_one, sub_zero, add_zero,
        Complex.sub_im, Complex.add_im, Complex.mul_im, zero_add] at h
      linarith
    have hsq_sum :
        (∑ v : Fin n → Fin 2,
          ‖ψ v - ((uRe (bitEmbed v) : ℂ) + (uIm (bitEmbed v) : ℂ) * Complex.I)‖ ^ 2) < ε ^ 2 := by
      have hle : (∑ v : Fin n → Fin 2,
          ‖ψ v - ((uRe (bitEmbed v) : ℂ) + (uIm (bitEmbed v) : ℂ) * Complex.I)‖ ^ 2) <
          ∑ _v : Fin n → Fin 2, (2 * δ) ^ 2 := by
        refine Finset.sum_lt_sum_of_nonempty Finset.univ_nonempty fun v _ => ?_
        exact sq_lt_sq' (by linarith [norm_nonneg (ψ v - ((uRe (bitEmbed v) : ℂ) +
          (uIm (bitEmbed v) : ℂ) * Complex.I))]) (hpt v)
      have hcard : (∑ _v : Fin n → Fin 2, (2 * δ) ^ 2) = (2 ^ n : ℝ) * (2 * δ) ^ 2 := by
        simp [Fintype.card_fin]
      rw [hcard] at hle
      have hbound : (2 ^ n : ℝ) * (2 * δ) ^ 2 ≤ ε ^ 2 := by
        dsimp [δ]
        have h1 : (1 : ℝ) ≤ (2 ^ n : ℝ) := one_le_pow₀ (by norm_num)
        have hsq : (2 ^ n : ℝ) ≤ (2 ^ n : ℝ) ^ 2 := by nlinarith
        have h2 : (2 * (ε / (2 * (2 ^ n : ℝ)))) ^ 2 = ε ^ 2 / ((2 ^ n : ℝ) ^ 2) := by
          field_simp [ne_of_gt hpow_pos]
        rw [h2]
        rw [mul_div_assoc', div_le_iff₀ (by positivity)]
        nlinarith [sq_nonneg ε]
      linarith
    exact (Real.sqrt_lt' hε).mpr hsq_sum

/-- Universal approximation of arbitrary `n`-qubit quantum state vectors by
single-hidden-layer `ReLU` networks in both `ℓ^∞` and `ℓ^2` norms. -/
theorem relu_quantum_state_uat {n : ℕ} (ψ : (Fin n → Fin 2) → ℂ) {ε : ℝ} (hε : 0 < ε) :
    ∃ uRe ∈ fnnSpace n relu, ∃ uIm ∈ fnnSpace n relu,
      let u : (Fin n → Fin 2) → ℂ := fun v =>
        (uRe (bitEmbed v) : ℂ) + (uIm (bitEmbed v) : ℂ) * Complex.I
      (∀ v, ‖ψ v - u v‖ < ε) ∧
      Real.sqrt (∑ v : Fin n → Fin 2, ‖ψ v - u v‖ ^ 2) < ε := by
  rcases sigmoidal_quantum_state_uat continuous_ramp isSigmoidal_ramp ψ hε with
    ⟨uRe, huRe, uIm, huIm, h1, h2⟩
  exact ⟨uRe, mem_fnnSpace_relu_of_ramp huRe, uIm, mem_fnnSpace_relu_of_ramp huIm, h1, h2⟩

end QuantumStates

end FNN
end RigorousNN
