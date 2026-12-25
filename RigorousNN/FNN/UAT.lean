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
3. If the networks with activation `σ` are uniformly dense on compact sets, they
   approximate every `n`-qubit quantum state vector `ψ : (Fin n → Fin 2) → ℂ`
   (`quantum_state_uat_of_universal`).

Activations are treated in `RigorousNN.FNN.LLPS` and `RigorousNN.FNN.Cybenko`.
-/

open scoped BigOperators Topology

namespace RigorousNN
namespace FNN

open RigorousNN.NN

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

private lemma dot_add (w₁ w₂ x : Fin d → ℝ) :
    ∑ i : Fin d, (w₁ i + w₂ i) * x i = (∑ i : Fin d, w₁ i * x i) + (∑ i : Fin d, w₂ i * x i) := by
  simp [add_mul, Finset.sum_add_distrib]

private lemma dot_sub (w₁ w₂ x : Fin d → ℝ) :
    ∑ i : Fin d, (w₁ i - w₂ i) * x i = (∑ i : Fin d, w₁ i * x i) - (∑ i : Fin d, w₂ i * x i) := by
  simp [sub_mul, Finset.sum_sub_distrib]

lemma cosRidge_mul_cosRidge (K : Set (Fin d → ℝ)) (w₁ w₂ : Fin d → ℝ) :
    cosRidge K w₁ * cosRidge K w₂ =
      (1 / 2 : ℝ) • cosRidge K (w₁ + w₂) + (1 / 2 : ℝ) • cosRidge K (w₁ - w₂) := by
  ext x
  simp only [ContinuousMap.mul_apply, ContinuousMap.add_apply, ContinuousMap.smul_apply,
    smul_eq_mul, cosRidge, ContinuousMap.coe_mk, Pi.add_apply, Pi.sub_apply]
  rw [dot_add, dot_sub, Real.cos_add, Real.cos_sub]
  ring

lemma sinRidge_mul_sinRidge (K : Set (Fin d → ℝ)) (w₁ w₂ : Fin d → ℝ) :
    sinRidge K w₁ * sinRidge K w₂ =
      (1 / 2 : ℝ) • cosRidge K (w₁ - w₂) + (-(1 / 2 : ℝ)) • cosRidge K (w₁ + w₂) := by
  ext x
  simp only [ContinuousMap.mul_apply, ContinuousMap.add_apply, ContinuousMap.smul_apply,
    smul_eq_mul, cosRidge, sinRidge, ContinuousMap.coe_mk, Pi.add_apply, Pi.sub_apply]
  rw [dot_add, dot_sub, Real.cos_add, Real.cos_sub]
  ring

lemma sinRidge_mul_cosRidge (K : Set (Fin d → ℝ)) (w₁ w₂ : Fin d → ℝ) :
    sinRidge K w₁ * cosRidge K w₂ =
      (1 / 2 : ℝ) • sinRidge K (w₁ + w₂) + (1 / 2 : ℝ) • sinRidge K (w₁ - w₂) := by
  ext x
  simp only [ContinuousMap.mul_apply, ContinuousMap.add_apply, ContinuousMap.smul_apply,
    smul_eq_mul, cosRidge, sinRidge, ContinuousMap.coe_mk, Pi.add_apply, Pi.sub_apply]
  rw [dot_add, dot_sub, Real.sin_add, Real.sin_sub]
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
      have hridge : ∀ (φ : ℝ → ℝ) (hφ : Continuous φ) (w : Fin d → ℝ),
          ∃ u ∈ fnnSpace d σ, ∀ x ∈ K, |φ (∑ i : Fin d, w i * x i) - u x| < δ := by
        intro φ hφ w
        rcases hK.exists_bound_of_continuousOn (continuous_dot w).continuousOn with ⟨R, hR⟩
        rcases h1D (-max R 0) (max R 0) φ hφ.continuousOn δ hδ with ⟨u1, hu1, hu1_bd⟩
        refine ⟨fun x => u1 (fun _ => ∑ i, w i * x i), mem_fnnSpace_comp_dot hu1 w, fun x hx => ?_⟩
        have hnorm : |∑ i : Fin d, w i * x i| ≤ max R 0 := by
          have h := hR x hx
          rw [Real.norm_eq_abs] at h
          exact le_trans h (le_max_left R 0)
        exact hu1_bd _ (abs_le.mp hnorm)
      rcases hh₀ with ⟨w, rfl⟩ | ⟨w, rfl⟩
      · exact hridge Real.cos Real.continuous_cos w
      · exact hridge Real.sin Real.continuous_sin w
  rcases happrox g hg (ε / 2) (half_pos hε) with ⟨u, hu, hgu⟩
  refine ⟨u, hu, fun x hx => ?_⟩
  calc
    |f x - u x| = |(f x - g ⟨x, hx⟩) + (g ⟨x, hx⟩ - u x)| := by ring_nf
    _ ≤ |f x - g ⟨x, hx⟩| + |g ⟨x, hx⟩ - u x| := abs_add_le _ _
    _ < ε / 2 + ε / 2 := add_lt_add (hfg x hx) (hgu x hx)
    _ = ε := add_halves ε

end TrigRidge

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

/-- Any activation `σ` whose single-hidden-layer networks are uniformly dense on
compact subsets of `ℝ^n` universally approximates every `n`-qubit quantum state
vector in both `ℓ^∞` and `ℓ^2` norms. -/
theorem quantum_state_uat_of_universal {σ : ℝ → ℝ} {n : ℕ}
    (hUAT : ∀ (K : Set (Fin n → ℝ)), IsCompact K → ∀ (f : (Fin n → ℝ) → ℝ),
      ContinuousOn f K → ∀ {ε : ℝ}, 0 < ε →
        ∃ u ∈ fnnSpace n σ, ∀ x ∈ K, |f x - u x| < ε)
    (ψ : (Fin n → Fin 2) → ℂ) {ε : ℝ} (hε : 0 < ε) :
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
  rcases hUAT K hK fRe (continuousOn_range_bitEmbed fRe) hδ with ⟨uRe, huRe, hbdRe⟩
  rcases hUAT K hK fIm (continuousOn_range_bitEmbed fIm) hδ with ⟨uIm, huIm, hbdIm⟩
  have hpt : ∀ v : Fin n → Fin 2,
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
  refine ⟨uRe, huRe, uIm, huIm, ?_, ?_⟩
  · intro v
    have h2δ : 2 * δ ≤ ε := by
      dsimp [δ]
      have h1 : (1 : ℝ) ≤ (2 ^ n : ℝ) := one_le_pow₀ (by norm_num)
      rw [mul_div_assoc', div_le_iff₀ (by positivity : (0 : ℝ) < 2 * (2 ^ n : ℝ))]
      nlinarith
    linarith [hpt v]
  · have hsq_sum :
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
        rw [h2, mul_div_assoc', div_le_iff₀ (by positivity)]
        nlinarith [sq_nonneg ε]
      linarith
    exact (Real.sqrt_lt' hε).mpr hsq_sum

end QuantumStates

end FNN
end RigorousNN
