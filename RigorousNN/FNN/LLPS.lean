/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
import Mathlib.Analysis.Calculus.BumpFunction.Convolution
import Mathlib.Analysis.Calculus.ContDiff.Convolution
import Mathlib.Analysis.Calculus.Deriv.Pow
import Mathlib.Analysis.Calculus.IteratedDeriv.Lemmas
import Mathlib.Analysis.Calculus.Deriv.MeanValue
import Mathlib.Analysis.Convex.Integral
import Mathlib.Analysis.Normed.Module.FiniteDimension
import Mathlib.LinearAlgebra.Lagrange
import Mathlib.MeasureTheory.Integral.IntervalIntegral.Basic
import Mathlib.Topology.ContinuousMap.Weierstrass
import RigorousNN.FNN.UAT

/-!
# Leshno--Lin--Pinkus--Schocken Universal Approximation Theorem

This file proves the sharp characterization of continuous universal activation
functions for single-hidden-layer feedforward neural networks due to Leshno,
Lin, Pinkus, and Schocken (1993) and Pinkus (1999):

* `RigorousNN.FNN.llps_uat`: for a continuous activation function `σ : ℝ → ℝ`,
  `fnnSpace d σ` is uniformly dense in `C(K, ℝ)` for every `d ≥ 1` and every
  compact `K ⊂ ℝ^d` if and only if `σ` is not a polynomial.

## Proof outline

* **(⇒)** If `σ t = p.eval t` for a polynomial `p` of degree `k`, then every
  function in `fnnSpace 1 σ` restricts on `[0, 1]` to the finite-dimensional
  (hence closed) subspace of polynomials of degree `≤ k`, which cannot contain
  `t ↦ t ^ (k + 1)`.
* **(⇐)** Assume `σ` is continuous and non-polynomial.
  1. Smooth compactly supported mollifications `g_φ = φ.normed ⋆ σ` are `C^∞`
     and lie in the uniform closure of `fnnSpace 1 σ` on every compact interval,
     being integrals of the functions `x ↦ φ y * σ (x - y)` in that closed subspace.
  2. Differentiating `x ↦ g_φ (w * x + b)` with respect to the weight `w`
     (inductively via the mean value theorem) shows that
     `x ↦ x ^ k * iteratedDeriv k g_φ b` lies in the closure of `fnnSpace 1 σ`.
  3. For every `k : ℕ`, some mollification `g_φ` has a nonvanishing `k`-th
     derivative; otherwise every `g_φ` would be a polynomial of degree `< k`,
     and Lagrange interpolation on `0, ..., k - 1` would force their pointwise
     limit `σ` to be a polynomial.
  4. Dividing by that nonzero derivative yields every monomial `x ↦ x ^ k`,
     hence all polynomials, hence all continuous functions on `[a, b]` by
     Weierstrass approximation, and finally `d`-dimensional density via
     `RigorousNN.FNN.uat_of_oneDim`.
-/

open scoped BigOperators ContDiff Convolution Polynomial Topology
open MeasureTheory

namespace RigorousNN
namespace FNN

open RigorousNN.NN

section PolynomialNotUniversal

/-- Composing a polynomial of degree `≤ k` with an affine map and scaling preserves
the degree bound `≤ k`. -/
private lemma exists_poly_affine_comp (p : ℝ[X]) (c w b : ℝ) :
    ∃ q : ℝ[X], q.natDegree ≤ p.natDegree ∧ ∀ t : ℝ, c * p.eval (w * t + b) = q.eval t := by
  let lin : ℝ[X] := Polynomial.C w * Polynomial.X + Polynomial.C b
  refine ⟨Polynomial.C c * p.comp lin, ?_, fun t => ?_⟩
  · have hlin_deg : lin.natDegree ≤ 1 := by
      have h1 : (Polynomial.C w * Polynomial.X).natDegree ≤ 1 :=
        le_trans (Polynomial.natDegree_C_mul_le w Polynomial.X) Polynomial.natDegree_X_le
      have h2 : (Polynomial.C b : ℝ[X]).natDegree ≤ 1 := by
        simp [Polynomial.natDegree_C]
      exact le_trans (Polynomial.natDegree_add_le _ _) (max_le h1 h2)
    calc
      (Polynomial.C c * p.comp lin).natDegree
          ≤ (p.comp lin).natDegree := Polynomial.natDegree_C_mul_le c (p.comp lin)
      _ ≤ p.natDegree * lin.natDegree := Polynomial.natDegree_comp_le
      _ ≤ p.natDegree * 1 := Nat.mul_le_mul_left p.natDegree hlin_deg
      _ = p.natDegree := Nat.mul_one _
  · simp [lin, Polynomial.eval_comp]

/-- If `σ` agrees with a polynomial `p`, then every 1D single-hidden-layer network
with activation `σ` agrees with a polynomial of degree `≤ p.natDegree`. -/
lemma exists_poly_of_mem_fnnSpace_poly {σ : ℝ → ℝ} {p : ℝ[X]}
    (hσp : ∀ t : ℝ, σ t = p.eval t) {u : (Fin 1 → ℝ) → ℝ} (hu : u ∈ fnnSpace 1 σ) :
    ∃ q : ℝ[X], q.natDegree ≤ p.natDegree ∧ ∀ t : ℝ, u (fun _ => t) = q.eval t := by
  obtain ⟨m, W, b, c, hnet⟩ := mem_fnnSpace_iff.mp hu
  choose qj hdeg_j heval_j using fun j : Fin m =>
    exists_poly_affine_comp p (c j) (W j 0) (b j)
  refine ⟨∑ j : Fin m, qj j, ?_, fun t => ?_⟩
  · exact Polynomial.natDegree_sum_le_of_forall_le Finset.univ qj (fun j _ => hdeg_j j)
  · rw [← hnet (fun _ => t), Polynomial.eval_finsetSum]
    refine Finset.sum_congr rfl fun j _ => ?_
    simp only [Fin.sum_univ_one, hσp]
    exact heval_j j t

/-- A polynomial activation function is not universally approximating even in
dimension `d = 1` on `[0, 1]`. -/
theorem not_universal_of_polynomial {σ : ℝ → ℝ} (p : ℝ[X]) (hσp : ∀ t : ℝ, σ t = p.eval t) :
    ¬ (∀ (d : ℕ), 1 ≤ d → ∀ (K : Set (Fin d → ℝ)), IsCompact K →
      ∀ (f : (Fin d → ℝ) → ℝ), ContinuousOn f K → ∀ {ε : ℝ}, 0 < ε →
        ∃ u ∈ fnnSpace d σ, ∀ x ∈ K, |f x - u x| < ε) := by
  intro huniv
  -- The polynomials of degree at most `k` form a closed subspace of `C([0, 1], ℝ)`.
  set k : ℕ := p.natDegree
  let I : Set ℝ := Set.Icc 0 1
  let V : Submodule ℝ C(I, ℝ) :=
    (Polynomial.degreeLT ℝ (k + 1)).map (Polynomial.toContinuousMapOnAlgHom I).toLinearMap
  have : FiniteDimensional ℝ (Polynomial.degreeLT ℝ (k + 1)) :=
    Module.Finite.equiv (Polynomial.degreeLTEquiv ℝ (k + 1)).symm
  have hmem : (Polynomial.X ^ (k + 1) : ℝ[X]).toContinuousMapOn I ∈ V := by
    refine V.closed_of_finiteDimensional.closure_subset (Metric.mem_closure_iff.mpr fun ε hε => ?_)
    obtain ⟨u, hu, hubd⟩ := huniv 1 le_rfl ((fun t : ℝ => fun _ : Fin 1 => t) '' I)
      (isCompact_Icc.image (by fun_prop)) (fun x => x 0 ^ (k + 1)) (by fun_prop) hε
    obtain ⟨q, hqdeg, hqeval⟩ := exists_poly_of_mem_fnnSpace_poly hσp hu
    refine ⟨q.toContinuousMapOn I, ⟨q, Polynomial.mem_degreeLT.mpr ?_, rfl⟩, ?_⟩
    · exact Polynomial.degree_le_natDegree.trans_lt
        (by exact_mod_cast Nat.lt_succ_of_le hqdeg)
    · refine (ContinuousMap.dist_lt_iff hε).mpr fun x => ?_
      have hbd := hubd (fun _ => x.1) ⟨x.1, x.2, rfl⟩
      rw [hqeval] at hbd
      simpa [Real.dist_eq] using hbd
  -- Hence `t ^ (k + 1)` agrees on `[0, 1]`, and so everywhere, with such a polynomial.
  obtain ⟨q, hq, hqX⟩ := hmem
  have hqe : q = Polynomial.X ^ (k + 1) := Polynomial.eq_of_infinite_eval_eq _ _
    ((Set.Icc_infinite (zero_lt_one' ℝ)).mono fun t ht =>
      congrArg (fun f : C(I, ℝ) => f ⟨t, ht⟩) hqX)
  have h := Polynomial.mem_degreeLT.mp hq
  rw [hqe, Polynomial.degree_X_pow] at h
  exact lt_irrefl _ h

end PolynomialNotUniversal

section NonPolynomialUniversal

/-- Predicate stating that `g : ℝ → ℝ` lies in the uniform closure on every
compact interval `[a, b]` of 1D single-hidden-layer networks with activation `σ`. -/
def ApproxByFNN (σ g : ℝ → ℝ) : Prop :=
  ∀ (a b : ℝ) {ε : ℝ}, 0 < ε →
    ∃ u ∈ fnnSpace 1 σ, ∀ t ∈ Set.Icc a b, |g t - u (fun _ => t)| < ε

private lemma approxByFNN_self (σ : ℝ → ℝ) : ApproxByFNN σ σ := by
  intro a b ε hε
  refine ⟨fun x => (1 : ℝ) * σ ((∑ i : Fin 1, (1 : ℝ) * x i) + 0),
    mem_fnnSpace_singleUnit σ 1 (fun _ => 1) 0, fun t _ => ?_⟩
  simpa using hε

private lemma approxByFNN_zero (σ : ℝ → ℝ) : ApproxByFNN σ 0 := by
  intro a b ε hε
  exact ⟨0, mem_fnnSpace_zero 1 σ, fun t _ => by simpa using hε⟩

private lemma approxByFNN_add {σ g₁ g₂ : ℝ → ℝ}
    (h₁ : ApproxByFNN σ g₁) (h₂ : ApproxByFNN σ g₂) :
    ApproxByFNN σ (fun t => g₁ t + g₂ t) := by
  intro a b ε hε
  rcases h₁ a b (half_pos hε) with ⟨u₁, hu₁, hbd₁⟩
  rcases h₂ a b (half_pos hε) with ⟨u₂, hu₂, hbd₂⟩
  refine ⟨u₁ + u₂, mem_fnnSpace_add hu₁ hu₂, fun t ht => ?_⟩
  calc
    |g₁ t + g₂ t - (u₁ + u₂) (fun _ => t)|
        = |(g₁ t - u₁ (fun _ => t)) + (g₂ t - u₂ (fun _ => t))| := by
          simp only [Pi.add_apply]; ring_nf
    _ ≤ |g₁ t - u₁ (fun _ => t)| + |g₂ t - u₂ (fun _ => t)| := abs_add_le _ _
    _ < ε / 2 + ε / 2 := add_lt_add (hbd₁ t ht) (hbd₂ t ht)
    _ = ε := add_halves ε

private lemma approxByFNN_smul {σ g : ℝ → ℝ} (c : ℝ) (hg : ApproxByFNN σ g) :
    ApproxByFNN σ (fun t => c * g t) := by
  intro a b ε hε
  by_cases hc : c = 0
  · subst hc
    exact ⟨0, mem_fnnSpace_zero 1 σ, fun t _ => by simpa using hε⟩
  · rcases hg a b (div_pos hε (abs_pos.mpr hc)) with ⟨u, hu, hbd⟩
    refine ⟨c • u, mem_fnnSpace_smul c hu, fun t ht => ?_⟩
    simp only [Pi.smul_apply, smul_eq_mul]
    rw [← mul_sub, abs_mul]
    have hlt := mul_lt_mul_of_pos_left (hbd t ht) (abs_pos.mpr hc)
    rwa [mul_div_cancel₀ _ (ne_of_gt (abs_pos.mpr hc))] at hlt

private lemma approxByFNN_sub {σ g₁ g₂ : ℝ → ℝ}
    (h₁ : ApproxByFNN σ g₁) (h₂ : ApproxByFNN σ g₂) :
    ApproxByFNN σ (fun t => g₁ t - g₂ t) := by
  have h := approxByFNN_add h₁ (approxByFNN_smul (-1) h₂)
  simpa [sub_eq_add_neg] using h

private lemma approxByFNN_finset_sum {σ : ℝ → ℝ} {ι : Type*} (s : Finset ι)
    (f : ι → ℝ → ℝ) (hf : ∀ i ∈ s, ApproxByFNN σ (f i)) :
    ApproxByFNN σ (fun t => ∑ i ∈ s, f i t) := by
  classical
  induction s using Finset.induction_on with
  | empty =>
    simp only [Finset.sum_empty]
    exact approxByFNN_zero σ
  | @insert a s ha ih =>
    have h1 := hf a (Finset.mem_insert_self a s)
    have h2 := ih fun i hi => hf i (Finset.mem_insert_of_mem hi)
    have h := approxByFNN_add h1 h2
    simpa [Finset.sum_insert ha] using h

private lemma approxByFNN_comp_affine {σ g : ℝ → ℝ} (hg : ApproxByFNN σ g) (w b : ℝ) :
    ApproxByFNN σ (fun t => g (w * t + b)) := by
  intro a₁ a₂ ε hε
  let A : ℝ := min (w * a₁ + b) (w * a₂ + b)
  let B : ℝ := max (w * a₁ + b) (w * a₂ + b)
  rcases hg A B hε with ⟨u, hu, hbd⟩
  refine ⟨fun x => u (fun _ => w * x 0 + b), mem_fnnSpace_one_comp_affine hu w b, fun t ht => ?_⟩
  have hmem : w * t + b ∈ Set.Icc A B := by
    rcases le_total 0 w with hw | hw
    · constructor
      · exact le_trans (min_le_left _ _) (by nlinarith [ht.1])
      · exact le_trans (by nlinarith [ht.2]) (le_max_right _ _)
    · constructor
      · exact le_trans (min_le_right _ _) (by nlinarith [ht.2])
      · exact le_trans (by nlinarith [ht.1]) (le_max_left _ _)
  exact hbd (w * t + b) hmem

private lemma approxByFNN_of_approx {σ g : ℝ → ℝ}
    (h : ∀ (a b : ℝ) {ε : ℝ}, 0 < ε →
      ∃ g', ApproxByFNN σ g' ∧ ∀ t ∈ Set.Icc a b, |g t - g' t| < ε) :
    ApproxByFNN σ g := by
  intro a b ε hε
  rcases h a b (half_pos hε) with ⟨g', hg', hgg'⟩
  rcases hg' a b (half_pos hε) with ⟨u, hu, hg'u⟩
  refine ⟨u, hu, fun t ht => ?_⟩
  calc
    |g t - u (fun _ => t)| = |(g t - g' t) + (g' t - u (fun _ => t))| := by ring_nf
    _ ≤ |g t - g' t| + |g' t - u (fun _ => t)| := abs_add_le _ _
    _ < ε / 2 + ε / 2 := add_lt_add (hgg' t ht) (hg'u t ht)
    _ = ε := add_halves ε

/-! ### Step 1: Smooth mollifications belong to `ApproxByFNN σ` -/

/-- Convolution of `σ` with a normalized smooth bump function centered at `0`. -/
noncomputable def mollify (φ : ContDiffBump (0 : ℝ)) (σ : ℝ → ℝ) : ℝ → ℝ :=
  (φ.normed volume) ⋆[ContinuousLinearMap.lsmul ℝ ℝ, volume] σ

private lemma contDiff_mollify (φ : ContDiffBump (0 : ℝ)) {σ : ℝ → ℝ} (hσ : Continuous σ) :
    ContDiff ℝ (⊤ : ℕ∞) (mollify φ σ) :=
  φ.hasCompactSupport_normed.contDiff_convolution_left
    (ContinuousLinearMap.lsmul ℝ ℝ) φ.contDiff_normed hσ.locallyIntegrable

/-- A mollification of `σ` is an integral of approximable functions `x ↦ φ y * σ (x - y)` over a
compact interval, with values in `C([a, b], ℝ)`; it stays in the closed subspace they span. -/
private lemma approxByFNN_mollify (φ : ContDiffBump (0 : ℝ)) {σ : ℝ → ℝ} (hσ : Continuous σ) :
    ApproxByFNN σ (mollify φ σ) := by
  refine approxByFNN_of_approx fun a b ε hε => ?_
  let V : Submodule ℝ C(Set.Icc a b, ℝ) :=
    { carrier := {f | ∃ g, ApproxByFNN σ g ∧ ∀ t, f t = g t}
      zero_mem' := ⟨0, approxByFNN_zero σ, fun _ => rfl⟩
      add_mem' := fun ⟨g, hg, h⟩ ⟨g', hg', h'⟩ =>
        ⟨_, approxByFNN_add hg hg', fun t => congrArg₂ (· + ·) (h t) (h' t)⟩
      smul_mem' := fun c _ ⟨g, hg, h⟩ =>
        ⟨_, approxByFNN_smul c hg, fun t => congrArg (c * ·) (h t)⟩ }
  let f : C(ℝ, C(Set.Icc a b, ℝ)) := ContinuousMap.curry
    ⟨fun p : ℝ × Set.Icc a b => φ.normed volume p.1 * σ (p.2 - p.1),
      (φ.continuous_normed.comp continuous_fst).mul (hσ.comp (by fun_prop))⟩
  have hf : ∀ y, f y ∈ V := fun y => ⟨_, approxByFNN_smul (φ.normed volume y)
    (approxByFNN_comp_affine (approxByFNN_self σ) 1 (-y)), fun t => by
      simp [f, sub_eq_add_neg]⟩
  set I := Set.Icc (-φ.rOut) φ.rOut
  have hI : volume I ≠ 0 := by simp [I, φ.rOut_pos]
  have hfi : IntegrableOn f I := f.continuous.continuousOn.integrableOn_compact isCompact_Icc
  have hmem : ∫ y in I, f y ∈ V.topologicalClosure := by
    rw [← measure_smul_setAverage f isCompact_Icc.measure_lt_top.ne]
    exact V.topologicalClosure.smul_mem _ (V.topologicalClosure.convex.set_average_mem
      V.isClosed_topologicalClosure hI isCompact_Icc.measure_lt_top.ne
      (.of_forall fun y => V.le_topologicalClosure (hf y)) hfi)
  obtain ⟨h, ⟨g, hg, hgh⟩, hd⟩ := Metric.mem_closure_iff.mp hmem ε hε
  refine ⟨g, hg, fun t ht => ?_⟩
  have key := (ContinuousMap.dist_apply_le_dist ⟨t, ht⟩).trans_lt hd
  rw [ContinuousMap.integral_apply hfi, hgh, Real.dist_eq] at key
  have hsupp : ∫ y in I, f y ⟨t, ht⟩ = mollify φ σ t :=
    setIntegral_eq_integral_of_forall_compl_eq_zero fun y hy => by
      have : φ y = 0 := φ.zero_of_le_dist (by
        rw [Real.dist_eq, sub_zero]
        exact (not_le.mp fun h => hy (abs_le.mp h)).le)
      simp [f, ContDiffBump.normed_def, this]
  rwa [hsupp] at key

/-! ### Step 2: Differentiating with respect to the weight parameter -/

/-- If `F s` is approximable for every `s` and has a jointly continuous derivative `G s` in `s`,
then `G s` is approximable: by the mean value theorem the difference quotients converge to it
uniformly on compact intervals. -/
private lemma approxByFNN_of_hasDerivAt {σ : ℝ → ℝ} {F G : ℝ → ℝ → ℝ}
    (hF : ∀ s, ApproxByFNN σ (F s)) (hG : Continuous (Function.uncurry G))
    (hd : ∀ s x, HasDerivAt (fun s => F s x) (G s x) s) (s : ℝ) : ApproxByFNN σ (G s) := by
  refine approxByFNN_of_approx fun a b ε hε => ?_
  have hev : ∀ᶠ r in 𝓝 s, ∀ x ∈ Set.Icc a b, |G s x - G r x| < ε := by
    refine isCompact_Icc.eventually_forall_of_forall_eventually fun x _ => ?_
    have hc : Continuous fun p : ℝ × ℝ => |G s p.2 - G p.1 p.2| :=
      ((hG.comp (by fun_prop : Continuous fun p : ℝ × ℝ => (s, p.2))).sub hG).abs
    exact hc.continuousAt.eventually_lt_const (by simpa using hε)
  obtain ⟨δ, hδ, h⟩ := Metric.eventually_nhds_iff.mp hev
  refine ⟨fun x => (δ / 2)⁻¹ * (F (s + δ / 2) x - F s x),
    approxByFNN_smul _ (approxByFNN_sub (hF _) (hF _)), fun x hx => ?_⟩
  obtain ⟨r, hr, hr'⟩ := exists_hasDerivAt_eq_slope (fun s => F s x) (fun s => G s x)
    (lt_add_of_pos_right s (half_pos hδ)) (fun r _ => (hd r x).continuousAt.continuousWithinAt)
    fun r _ => hd r x
  rw [add_sub_cancel_left, div_eq_inv_mul] at hr'
  change |G s x - (δ / 2)⁻¹ * (F (s + δ / 2) x - F s x)| < ε
  rw [← hr']
  refine h ?_ x hx
  rw [Real.dist_eq, abs_of_pos (sub_pos.mpr hr.1)]
  linarith [hr.2]

private lemma approxByFNN_pow_mul_iteratedDeriv {σ g : ℝ → ℝ}
    (hg : ContDiff ℝ (⊤ : ℕ∞) g) (happrox : ApproxByFNN σ g) :
    ∀ (k : ℕ) (w b : ℝ),
      ApproxByFNN σ (fun x => x ^ k * iteratedDeriv k g (w * x + b))
  | 0, w, b => by
    simpa using approxByFNN_comp_affine happrox w b
  | k + 1, w, b => by
    have hd : Differentiable ℝ (iteratedDeriv k g) :=
      hg.differentiable_iteratedDeriv k (WithTop.coe_lt_coe.mpr (ENat.natCast_lt_top k))
    have hc : Continuous (iteratedDeriv (k + 1) g) := hg.continuous_iteratedDeriv (k + 1) (by simp)
    refine approxByFNN_of_hasDerivAt
      (fun w => approxByFNN_pow_mul_iteratedDeriv hg happrox k w b)
      (G := fun w x => x ^ (k + 1) * iteratedDeriv (k + 1) g (w * x + b)) (by fun_prop)
      (fun w x => ?_) w
    have h := (((hd (w * x + b)).hasDerivAt.comp w
      (((hasDerivAt_id w).mul_const x).add_const b))).const_mul (x ^ k)
    rw [← iteratedDeriv_succ] at h
    exact h.congr_deriv (by ring)

/-! ### Step 3: Nonvanishing `k`-th derivative of some mollification -/

/-- A `C^∞` function whose `k`-th derivative vanishes identically is a polynomial
of degree strictly less than `k`. -/
private lemma exists_poly_of_iteratedDeriv_eq_zero :
    ∀ (k : ℕ) {g : ℝ → ℝ}, ContDiff ℝ (⊤ : ℕ∞) g →
      (∀ t : ℝ, iteratedDeriv k g t = 0) →
      ∃ p : ℝ[X], p.degree < (k : WithBot ℕ) ∧ ∀ t : ℝ, g t = p.eval t
  | 0, g, _, h0 => by
    refine ⟨0, ?_, fun t => ?_⟩
    · simp
    · simpa using h0 t
  | k + 1, g, hg, hk => by
    have hg_inf : ContDiff ℝ ∞ g := hg
    have ⟨hg_diff, hdg_inf⟩ := contDiff_infty_iff_deriv.mp hg_inf
    have hk' : ∀ t : ℝ, iteratedDeriv k (deriv g) t = 0 := by
      intro t
      have h := congrFun (iteratedDeriv_succ' (n := k) (f := g)) t
      rw [← h]
      exact hk t
    rcases exists_poly_of_iteratedDeriv_eq_zero k hdg_inf hk' with ⟨q, hqdeg, hqeval⟩
    let p : ℝ[X] := Polynomial.C (g 0) +
      ∑ i ∈ Finset.range k, Polynomial.C (q.coeff i / ((i + 1 : ℕ) : ℝ)) * Polynomial.X ^ (i + 1)
    have hp_deg : p.degree < ((k + 1 : ℕ) : WithBot ℕ) := by
      have hC : (Polynomial.C (g 0) : ℝ[X]).degree < ((k + 1 : ℕ) : WithBot ℕ) :=
        lt_of_le_of_lt Polynomial.degree_C_le (WithBot.coe_lt_coe.mpr (Nat.succ_pos k))
      have hS : (∑ i ∈ Finset.range k,
          Polynomial.C (q.coeff i / ((i + 1 : ℕ) : ℝ)) * Polynomial.X ^ (i + 1)).degree <
          ((k + 1 : ℕ) : WithBot ℕ) := by
        refine lt_of_le_of_lt (Polynomial.degree_sum_le _ _) ?_
        rw [Nat.cast_withBot, Finset.sup_lt_iff (WithBot.bot_lt_coe (k + 1))]
        intro i hi
        have hilt : i < k := Finset.mem_range.mp hi
        exact lt_of_le_of_lt (Polynomial.degree_C_mul_X_pow_le (i + 1) _)
          (WithBot.coe_lt_coe.mpr (Nat.succ_lt_succ hilt))
      exact lt_of_le_of_lt (Polynomial.degree_add_le _ _) (max_lt hC hS)
    have hp_deriv : ∀ t : ℝ, HasDerivAt (fun x => p.eval x) (q.eval t) t := by
      intro t
      have hp_eq : (fun x : ℝ => p.eval x) = fun x =>
          g 0 + ∑ i ∈ Finset.range k, (q.coeff i / ((i + 1 : ℕ) : ℝ)) * x ^ (i + 1) := by
        ext x
        simp [p, Polynomial.eval_finsetSum]
      rw [hp_eq]
      have hsum_deriv : HasDerivAt
          (fun x : ℝ => ∑ i ∈ Finset.range k, (q.coeff i / ((i + 1 : ℕ) : ℝ)) * x ^ (i + 1))
          (∑ i ∈ Finset.range k, q.coeff i * t ^ i) t := by
        have hterm : ∀ i ∈ Finset.range k,
            HasDerivAt (fun x : ℝ => (q.coeff i / ((i + 1 : ℕ) : ℝ)) * x ^ (i + 1))
              (q.coeff i * t ^ i) t := by
          intro i _
          have hd := (hasDerivAt_pow (i + 1) t).const_mul (q.coeff i / ((i + 1 : ℕ) : ℝ))
          have hval : (q.coeff i / ((i + 1 : ℕ) : ℝ)) * (((i + 1 : ℕ) : ℝ) * t ^ i) =
              q.coeff i * t ^ i := by
            have hne : ((i + 1 : ℕ) : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr (Nat.succ_ne_zero i)
            field_simp [hne]
          convert hd using 1
          exact hval.symm
        simpa using HasDerivAt.fun_sum hterm
      have hq_sum : ∑ i ∈ Finset.range k, q.coeff i * t ^ i = q.eval t := by
        by_cases hq0 : q = 0
        · simp [hq0]
        · have hnd : q.natDegree < k := by
            rw [Polynomial.degree_eq_natDegree hq0] at hqdeg
            exact WithBot.coe_lt_coe.mp hqdeg
          exact (Polynomial.eval_eq_sum_range' hnd t).symm
      rw [← hq_sum]
      exact hsum_deriv.const_add (g 0)
    have hdiff_zero : ∀ t : ℝ, deriv (fun x => g x - p.eval x) t = 0 := by
      intro t
      have hsub : HasDerivAt (fun x => g x - p.eval x) (deriv g t - q.eval t) t :=
        (hg_diff t).hasDerivAt.sub (hp_deriv t)
      rw [hsub.deriv, hqeval t, sub_self]
    have hdiff_diff : Differentiable ℝ (fun x => g x - p.eval x) :=
      fun t => ((hg_diff t).hasDerivAt.sub (hp_deriv t)).differentiableAt
    have hp0 : p.eval 0 = g 0 := by
      simp [p, Polynomial.eval_finsetSum]
    refine ⟨p, hp_deg, fun t => ?_⟩
    have hconst := is_const_of_deriv_eq_zero hdiff_diff hdiff_zero t 0
    rw [hp0, sub_self] at hconst
    linarith

/-- If `σ` is continuous and not a polynomial, then for every `k : ℕ` there exist
a smooth bump function `φ` and a point `b : ℝ` where the `k`-th derivative of
`mollify φ σ` is nonzero. -/
private lemma exists_mollify_iteratedDeriv_ne_zero {σ : ℝ → ℝ} (hσ : Continuous σ)
    (hnp : ¬ ∃ p : ℝ[X], ∀ t : ℝ, σ t = p.eval t) (k : ℕ) :
    ∃ (φ : ContDiffBump (0 : ℝ)) (b : ℝ), iteratedDeriv k (mollify φ σ) b ≠ 0 := by
  by_contra hall
  push Not at hall
  let φSeq : ℕ → ContDiffBump (0 : ℝ) := fun n =>
    { rIn := 1 / (2 * ((n : ℝ) + 1))
      rOut := 1 / ((n : ℝ) + 1)
      rIn_pos := by positivity
      rIn_lt_rOut := by
        have hn : (0 : ℝ) < (n : ℝ) + 1 := by positivity
        rw [div_lt_div_iff₀ (by positivity) hn]
        linarith }
  let nodes : Fin k → ℝ := fun i => (i.val : ℝ)
  have hnodes_inj : Set.InjOn nodes (Finset.univ : Finset (Fin k)) := by
    intro i _ j _ hij
    exact Fin.ext (Nat.cast_injective hij)
  have hmoll_interp : ∀ (n : ℕ) (t : ℝ),
      mollify (φSeq n) σ t =
        ∑ i : Fin k, mollify (φSeq n) σ (nodes i) *
          (Lagrange.basis (Finset.univ : Finset (Fin k)) nodes i).eval t := by
    intro n t
    rcases exists_poly_of_iteratedDeriv_eq_zero k (contDiff_mollify (φSeq n) hσ) (hall (φSeq n))
      with ⟨pn, hpn_deg, hpn_eval⟩
    have hcard : ((Finset.univ : Finset (Fin k)).card : WithBot ℕ) = (k : WithBot ℕ) := by
      simp
    have hlag := Lagrange.eq_interpolate (s := (Finset.univ : Finset (Fin k)))
      (v := nodes) hnodes_inj (by rwa [hcard])
    rw [hpn_eval t, hlag, Lagrange.interpolate_apply, Polynomial.eval_finsetSum]
    refine Finset.sum_congr rfl fun i _ => ?_
    simp [hpn_eval (nodes i)]
  have hrOut_tendsto : Filter.Tendsto (fun n : ℕ => (φSeq n).rOut) Filter.atTop (nhds 0) :=
    tendsto_one_div_add_atTop_nhds_zero_nat
  have htendsto : ∀ x : ℝ,
      Filter.Tendsto (fun n : ℕ => mollify (φSeq n) σ x) Filter.atTop (nhds (σ x)) :=
    fun x => ContDiffBump.convolution_tendsto_right_of_continuous hrOut_tendsto hσ x
  let pLimit : ℝ[X] :=
    Lagrange.interpolate (Finset.univ : Finset (Fin k)) nodes (fun i => σ (nodes i))
  apply hnp
  refine ⟨pLimit, fun t => ?_⟩
  have hrhs_tendsto : Filter.Tendsto
      (fun n : ℕ => ∑ i : Fin k, mollify (φSeq n) σ (nodes i) *
        (Lagrange.basis (Finset.univ : Finset (Fin k)) nodes i).eval t)
      Filter.atTop
      (nhds (∑ i : Fin k, σ (nodes i) *
        (Lagrange.basis (Finset.univ : Finset (Fin k)) nodes i).eval t)) := by
    have hsum_lim : ∀ (s : Finset (Fin k)),
        Filter.Tendsto
          (fun n : ℕ => ∑ i ∈ s, mollify (φSeq n) σ (nodes i) *
            (Lagrange.basis (Finset.univ : Finset (Fin k)) nodes i).eval t)
          Filter.atTop
          (nhds (∑ i ∈ s, σ (nodes i) *
            (Lagrange.basis (Finset.univ : Finset (Fin k)) nodes i).eval t)) := by
      intro s
      induction s using Finset.induction_on with
      | empty => simp
      | @insert a s ha ih =>
        simp_rw [Finset.sum_insert ha]
        exact ((htendsto (nodes a)).mul_const _).add ih
    exact hsum_lim Finset.univ
  have hlhs_tendsto : Filter.Tendsto
      (fun n : ℕ => ∑ i : Fin k, mollify (φSeq n) σ (nodes i) *
        (Lagrange.basis (Finset.univ : Finset (Fin k)) nodes i).eval t)
      Filter.atTop (nhds (σ t)) :=
    (htendsto t).congr fun n => hmoll_interp n t
  have heq := tendsto_nhds_unique hlhs_tendsto hrhs_tendsto
  rw [heq]
  simp [pLimit, Lagrange.interpolate_apply, Polynomial.eval_finsetSum]

/-! ### Step 4: Monomials, polynomials, Weierstrass, and lifting to `ℝ^d` -/

/-- Every monomial `x ↦ x ^ k` lies in the uniform closure of 1D networks for any
continuous non-polynomial activation `σ`. -/
theorem approxByFNN_pow {σ : ℝ → ℝ} (hσ : Continuous σ)
    (hnp : ¬ ∃ p : ℝ[X], ∀ t : ℝ, σ t = p.eval t) (k : ℕ) :
    ApproxByFNN σ (fun x => x ^ k) := by
  rcases exists_mollify_iteratedDeriv_ne_zero hσ hnp k with ⟨φ, b, hne⟩
  have h1 := approxByFNN_pow_mul_iteratedDeriv (contDiff_mollify φ hσ)
    (approxByFNN_mollify φ hσ) k 0 b
  simp only [zero_mul, zero_add] at h1
  have h2 := approxByFNN_smul (iteratedDeriv k (mollify φ σ) b)⁻¹ h1
  have hfn : (fun x : ℝ => (iteratedDeriv k (mollify φ σ) b)⁻¹ *
      (x ^ k * iteratedDeriv k (mollify φ σ) b)) = fun x => x ^ k := by
    ext x
    field_simp [hne]
  rwa [hfn] at h2

/-- One-dimensional Leshno--Lin--Pinkus--Schocken universal approximation:
for any continuous non-polynomial activation `σ`, 1D networks are uniformly
dense in `C([a, b], ℝ)`. -/
theorem llps_oneDim_uat {σ : ℝ → ℝ} (hσ : Continuous σ)
    (hnp : ¬ ∃ p : ℝ[X], ∀ t : ℝ, σ t = p.eval t)
    (a b : ℝ) (g : ℝ → ℝ) (hg : ContinuousOn g (Set.Icc a b)) {ε : ℝ} (hε : 0 < ε) :
    ∃ u ∈ fnnSpace 1 σ, ∀ t ∈ Set.Icc a b, |g t - u (fun _ => t)| < ε := by
  rcases exists_polynomial_near_of_continuousOn a b g hg (ε / 2) (half_pos hε) with ⟨p, hp⟩
  have hp_approx : ApproxByFNN σ (fun x => p.eval x) := by
    have heq : (fun x : ℝ => p.eval x) =
        fun x => ∑ k ∈ Finset.range (p.natDegree + 1), p.coeff k * x ^ k := by
      ext x
      exact Polynomial.eval_eq_sum_range (p := p) x
    rw [heq]
    exact approxByFNN_finset_sum (Finset.range (p.natDegree + 1)) _ fun k _ =>
      approxByFNN_smul (p.coeff k) (approxByFNN_pow hσ hnp k)
  rcases hp_approx a b (half_pos hε) with ⟨u, hu, hpu⟩
  refine ⟨u, hu, fun t ht => ?_⟩
  have hgp : |g t - p.eval t| < ε / 2 := by
    rw [abs_sub_comm]
    exact hp t ht
  calc
    |g t - u (fun _ => t)| = |(g t - p.eval t) + (p.eval t - u (fun _ => t))| := by ring_nf
    _ ≤ |g t - p.eval t| + |p.eval t - u (fun _ => t)| := abs_add_le _ _
    _ < ε / 2 + ε / 2 := add_lt_add hgp (hpu t ht)
    _ = ε := add_halves ε

/-- **Leshno--Lin--Pinkus--Schocken (1993) / Pinkus (1999) Characterization**:
a continuous activation function `σ : ℝ → ℝ` is universally approximating for
single-hidden-layer feedforward neural networks on every compact subset
`K ⊂ ℝ^d` (`d ≥ 1`) if and only if `σ` is not a polynomial. -/
theorem llps_uat {σ : ℝ → ℝ} (hσ : Continuous σ) :
    (∀ (d : ℕ), 1 ≤ d → ∀ (K : Set (Fin d → ℝ)), IsCompact K →
      ∀ (f : (Fin d → ℝ) → ℝ), ContinuousOn f K → ∀ {ε : ℝ}, 0 < ε →
        ∃ u ∈ fnnSpace d σ, ∀ x ∈ K, |f x - u x| < ε) ↔
    ¬ ∃ p : Polynomial ℝ, ∀ t : ℝ, σ t = p.eval t := by
  constructor
  · intro huniv ⟨p, hσp⟩
    exact not_universal_of_polynomial p hσp huniv
  · intro hnp d _ K hK f hf ε hε
    exact uat_of_oneDim (fun a b g hg _ hδ => llps_oneDim_uat hσ hnp a b g hg hδ) hK f hf hε

/-- Universal approximation of arbitrary `n`-qubit quantum state vectors by
single-hidden-layer networks with any continuous non-polynomial activation `σ`,
in both `ℓ^∞` and `ℓ^2` norms. -/
theorem llps_quantum_state_uat {σ : ℝ → ℝ} (hσ : Continuous σ)
    (hnp : ¬ ∃ p : Polynomial ℝ, ∀ t : ℝ, σ t = p.eval t)
    {n : ℕ} (ψ : (Fin n → Fin 2) → ℂ) {ε : ℝ} (hε : 0 < ε) :
    ∃ uRe ∈ fnnSpace n σ, ∃ uIm ∈ fnnSpace n σ,
      let u : (Fin n → Fin 2) → ℂ := fun v =>
        (uRe (bitEmbed v) : ℂ) + (uIm (bitEmbed v) : ℂ) * Complex.I
      (∀ v, ‖ψ v - u v‖ < ε) ∧
      Real.sqrt (∑ v : Fin n → Fin 2, ‖ψ v - u v‖ ^ 2) < ε :=
  quantum_state_uat_of_universal
    (fun _ hK f hf _ hδ =>
      uat_of_oneDim (fun a b g hg _ hγ => llps_oneDim_uat hσ hnp a b g hg hγ) hK f hf hδ)
    ψ hε

/-! ### Exact representation of `n`-qubit quantum states and sharp discrete converse -/

/-- Exact single-hidden-layer `ReLU` representation of an arbitrary `n`-qubit quantum
state with explicit width bound `m = |supp(ψ)| ≤ 2^n`. Each computational basis vector
`u ∈ supp(ψ)` is isolated by one Hamming-distance spike `ReLU (1 - d_H(v, u))`. -/
theorem relu_quantum_state_exact {n : ℕ} (ψ : (Fin n → Fin 2) → ℂ) :
    let m := (Finset.univ.filter fun u : Fin n → Fin 2 => ψ u ≠ 0).card
    ∃ (W : Fin m → Fin n → ℝ) (β : Fin m → ℝ) (C : Fin 2 → Fin m → ℝ),
      m ≤ 2 ^ n ∧
      ∀ v : Fin n → Fin 2,
        ψ v = ((Layer.shallow relu W β C).eval (bitEmbed v) 0 : ℂ) +
              ((Layer.shallow relu W β C).eval (bitEmbed v) 1 : ℂ) * Complex.I := by
  let S : Finset (Fin n → Fin 2) := Finset.univ.filter fun u => ψ u ≠ 0
  let e : Fin S.card ≃ S := (Fintype.equivFinOfCardEq (Fintype.card_coe S)).symm
  let w : Fin S.card → Fin n → ℝ := fun j i => if (e j).1 i = 0 then -1 else 1
  let b : Fin S.card → ℝ := fun j =>
    1 - ∑ i : Fin n, if (e j).1 i = 0 then (0 : ℝ) else 1
  let C : Fin 2 → Fin S.card → ℝ := ![fun j => (ψ (e j).1).re, fun j => (ψ (e j).1).im]
  have hspike : ∀ (u v : Fin n → Fin 2),
      relu ((∑ i : Fin n, (if u i = 0 then (-1 : ℝ) else 1) * bitEmbed v i) +
        (1 - ∑ i : Fin n, if u i = 0 then (0 : ℝ) else 1)) =
      if v = u then (1 : ℝ) else 0 := by
    intro u v
    have harg : (∑ i : Fin n, (if u i = 0 then (-1 : ℝ) else 1) * bitEmbed v i) +
        (1 - ∑ i : Fin n, if u i = 0 then (0 : ℝ) else 1) =
        1 - ∑ i : Fin n, if v i = u i then (0 : ℝ) else 1 := by
      rw [add_sub_left_comm, ← Finset.sum_sub_distrib, sub_eq_add_neg, ← Finset.sum_neg_distrib]
      refine congrArg (1 + ·) (Finset.sum_congr rfl fun i _ => ?_)
      rcases (by omega : u i = 0 ∨ u i = 1) with hu | hu <;>
        rcases (by omega : v i = 0 ∨ v i = 1) with hv | hv <;>
        simp [hu, hv, bitEmbed]
    rw [harg]
    by_cases hvu : v = u
    · subst hvu
      simp [relu]
    · have hex : ∃ i : Fin n, v i ≠ u i := by
        by_contra h
        push Not at h
        exact hvu (funext h)
      rcases hex with ⟨i₀, hi₀⟩
      have hsum_ge : (1 : ℝ) ≤ ∑ i : Fin n, if v i = u i then (0 : ℝ) else 1 := by
        calc
          (1 : ℝ) = if v i₀ = u i₀ then (0 : ℝ) else 1 := by simp [hi₀]
          _ ≤ ∑ i : Fin n, if v i = u i then (0 : ℝ) else 1 :=
            Finset.single_le_sum (f := fun i => if v i = u i then (0 : ℝ) else 1)
              (fun i _ => by split_ifs <;> norm_num) (Finset.mem_univ i₀)
      simp only [hvu, ↓reduceIte, relu]
      exact max_eq_right (by linarith)
  have heval_fn : ∀ (f : (Fin n → Fin 2) → ℝ) (v : Fin n → Fin 2),
      (∑ j : Fin S.card, f (e j).1 *
        relu ((∑ i : Fin n, w j i * bitEmbed v i) + b j)) =
      if v ∈ S then f v else 0 := by
    intro f v
    have h1 : (∑ j : Fin S.card, f (e j).1 *
        relu ((∑ i : Fin n, w j i * bitEmbed v i) + b j)) =
        ∑ u ∈ S, f u * (if v = u then (1 : ℝ) else 0) := by
      rw [← Finset.sum_coe_sort S]
      refine Fintype.sum_equiv e _ _ fun j => ?_
      simp only [w, b, hspike (e j).1 v]
    simp [h1]
  refine ⟨w, b, C, ?_, ?_⟩
  · calc
      S.card ≤ (Finset.univ : Finset (Fin n → Fin 2)).card := Finset.card_le_univ S
      _ = 2 ^ n := by simp [Fintype.card_fin]
  · intro v
    have hre : (Layer.shallow relu w b C).eval (bitEmbed v) 0 = (ψ v).re := by
      rw [Layer.shallow_eval]
      change (∑ j : Fin S.card, (ψ (e j).1).re *
        relu ((∑ i : Fin n, w j i * bitEmbed v i) + b j)) = (ψ v).re
      rw [heval_fn (fun u => (ψ u).re) v]
      by_cases hv : ψ v = 0
      · simp [S, hv]
      · simp [S, hv]
    have him : (Layer.shallow relu w b C).eval (bitEmbed v) 1 = (ψ v).im := by
      rw [Layer.shallow_eval]
      change (∑ j : Fin S.card, (ψ (e j).1).im *
        relu ((∑ i : Fin n, w j i * bitEmbed v i) + b j)) = (ψ v).im
      rw [heval_fn (fun u => (ψ u).im) v]
      by_cases hv : ψ v = 0
      · simp [S, hv]
      · simp [S, hv]
    rw [hre, him]
    exact (Complex.re_add_im (ψ v)).symm

/-- Exact representation of arbitrary `n`-qubit quantum states by single-hidden-layer
networks with any continuous non-polynomial activation `σ`. Since the restricted network
class on `{0, 1}^n` is a dense linear subspace of the finite-dimensional space
`ℝ^({0, 1}^n)`, it is closed and hence equals the entire space. -/
theorem llps_quantum_state_exact {σ : ℝ → ℝ} (hσ : Continuous σ)
    (hnp : ¬ ∃ p : Polynomial ℝ, ∀ t : ℝ, σ t = p.eval t)
    {n : ℕ} (ψ : (Fin n → Fin 2) → ℂ) :
    ∃ uRe ∈ fnnSpace n σ, ∃ uIm ∈ fnnSpace n σ,
      ∀ v : Fin n → Fin 2,
        ψ v = (uRe (bitEmbed v) : ℂ) + (uIm (bitEmbed v) : ℂ) * Complex.I := by
  let sub : Submodule ℝ ((Fin n → Fin 2) → ℝ) :=
    { carrier := { g | ∃ u ∈ fnnSpace n σ, ∀ v, u (bitEmbed v) = g v }
      zero_mem' := ⟨0, mem_fnnSpace_zero n σ, fun _ => rfl⟩
      add_mem' := by
        rintro _ _ ⟨u₁, hu₁, h₁⟩ ⟨u₂, hu₂, h₂⟩
        exact ⟨fun x => u₁ x + u₂ x, mem_fnnSpace_add hu₁ hu₂, fun v => by simp [h₁ v, h₂ v]⟩
      smul_mem' := by
        rintro c _ ⟨u, hu, h⟩
        exact ⟨fun x => c * u x, mem_fnnSpace_smul c hu, fun v => by simp [h v]⟩ }
  have hclosed : IsClosed (sub : Set ((Fin n → Fin 2) → ℝ)) :=
    Submodule.closed_of_finiteDimensional sub
  have hmem : ∀ g : (Fin n → Fin 2) → ℝ, g ∈ sub := by
    intro g
    change g ∈ (sub : Set ((Fin n → Fin 2) → ℝ))
    rw [← hclosed.closure_eq, Metric.mem_closure_iff]
    intro ε hε
    rcases llps_quantum_state_uat hσ hnp (fun v => (g v : ℂ)) hε with
      ⟨uRe, huRe, uIm, _, hpt, _⟩
    refine ⟨fun v => uRe (bitEmbed v), ⟨uRe, huRe, fun _ => rfl⟩, ?_⟩
    rw [dist_pi_lt_iff hε]
    intro v
    have hv := hpt v
    have hre_le : |g v - uRe (bitEmbed v)| ≤
        ‖(g v : ℂ) - ((uRe (bitEmbed v) : ℂ) + (uIm (bitEmbed v) : ℂ) * Complex.I)‖ := by
      simpa using Complex.abs_re_le_norm
        ((g v : ℂ) - ((uRe (bitEmbed v) : ℂ) + (uIm (bitEmbed v) : ℂ) * Complex.I))
    rw [Real.dist_eq]
    exact lt_of_le_of_lt hre_le hv
  rcases hmem (fun v => (ψ v).re) with ⟨uRe, huRe, hRe⟩
  rcases hmem (fun v => (ψ v).im) with ⟨uIm, huIm, hIm⟩
  refine ⟨uRe, huRe, uIm, huIm, fun v => ?_⟩
  rw [hRe v, hIm v]
  exact (Complex.re_add_im (ψ v)).symm

private def hypercubeAltSum {n : ℕ} (g : (Fin n → Fin 2) → ℝ) : ℝ :=
  ∑ v : Fin n → Fin 2, (∏ i : Fin n, if v i = 1 then (1 : ℝ) else -1) * g v

private lemma hypercubeAltSum_eq_zero_of_indep {n : ℕ} (g : (Fin n → Fin 2) → ℝ)
    (i₀ : Fin n) (hindep : ∀ v : Fin n → Fin 2,
      g (Function.update v i₀ (if v i₀ = 0 then 1 else 0)) = g v) :
    hypercubeAltSum g = 0 := by
  let flip : (Fin n → Fin 2) ≃ (Fin n → Fin 2) :=
    { toFun := fun v => Function.update v i₀ (if v i₀ = 0 then 1 else 0)
      invFun := fun v => Function.update v i₀ (if v i₀ = 0 then 1 else 0)
      left_inv := fun v => by
        funext i
        by_cases h : i = i₀
        · subst h
          have hv : v i = 0 ∨ v i = 1 := by omega
          rcases hv with hv | hv <;> simp [hv]
        · simp [Function.update, h]
      right_inv := fun v => by
        funext i
        by_cases h : i = i₀
        · subst h
          have hv : v i = 0 ∨ v i = 1 := by omega
          rcases hv with hv | hv <;> simp [hv]
        · simp [Function.update, h] }
  have hneg : ∀ v : Fin n → Fin 2,
      (∏ i : Fin n, if flip v i = 1 then (1 : ℝ) else -1) =
      -(∏ i : Fin n, if v i = 1 then (1 : ℝ) else -1) := by
    intro v
    rw [← Finset.mul_prod_erase _ _ (Finset.mem_univ i₀),
        ← Finset.mul_prod_erase _ _ (Finset.mem_univ i₀)]
    have hrest : (∏ i ∈ Finset.univ.erase i₀, if flip v i = 1 then (1 : ℝ) else -1) =
        ∏ i ∈ Finset.univ.erase i₀, if v i = 1 then (1 : ℝ) else -1 := by
      refine Finset.prod_congr rfl fun i hi => ?_
      have hne : i ≠ i₀ := (Finset.mem_erase.mp hi).1
      simp [flip, Function.update, hne]
    rw [hrest]
    have hv : v i₀ = 0 ∨ v i₀ = 1 := by omega
    rcases hv with hv | hv <;> simp [flip, hv]
  have hself : hypercubeAltSum g = -hypercubeAltSum g := by
    unfold hypercubeAltSum
    calc
      (∑ v : Fin n → Fin 2, (∏ i : Fin n, if v i = 1 then (1 : ℝ) else -1) * g v)
          = ∑ v : Fin n → Fin 2,
              (∏ i : Fin n, if flip v i = 1 then (1 : ℝ) else -1) * g (flip v) :=
            (Fintype.sum_equiv flip _ _ fun _ => rfl).symm
      _ = ∑ v : Fin n → Fin 2,
              -((∏ i : Fin n, if v i = 1 then (1 : ℝ) else -1) * g v) := by
            refine Finset.sum_congr rfl fun v _ => ?_
            have hgf : g (flip v) = g v := hindep v
            rw [hneg v, hgf]; ring
      _ = -(∑ v : Fin n → Fin 2,
              (∏ i : Fin n, if v i = 1 then (1 : ℝ) else -1) * g v) :=
            Finset.sum_neg_distrib _
  linarith

private lemma hypercubeAltSum_affine_pow_eq_zero {n r : ℕ} (hr : r < n)
    (w : Fin n → ℝ) (b : ℝ) :
    hypercubeAltSum (fun v => (∑ i : Fin n, w i * bitEmbed v i + b) ^ r) = 0 := by
  let coeff : Option (Fin n) → ℝ := fun o => match o with
    | none => b
    | some i => w i
  let term : Option (Fin n) → (Fin n → Fin 2) → ℝ := fun o v => match o with
    | none => 1
    | some i => bitEmbed v i
  have hsum_eq : ∀ v : Fin n → Fin 2,
      (∑ i : Fin n, w i * bitEmbed v i + b) =
      ∑ o : Option (Fin n), coeff o * term o v := by
    intro v
    rw [Fintype.sum_option]
    simp [coeff, term, add_comm]
  have hexp : ∀ v : Fin n → Fin 2,
      (∑ i : Fin n, w i * bitEmbed v i + b) ^ r =
      ∑ f : Fin r → Option (Fin n),
        (∏ t : Fin r, coeff (f t)) * (∏ t : Fin r, term (f t) v) := by
    intro v
    rw [hsum_eq v, Fintype.sum_pow]
    refine Finset.sum_congr rfl fun f _ => ?_
    rw [Finset.prod_mul_distrib]
  simp_rw [hexp]
  unfold hypercubeAltSum
  simp_rw [Finset.mul_sum]
  rw [Finset.sum_comm]
  refine Finset.sum_eq_zero fun f _ => ?_
  have hpull : (∑ v : Fin n → Fin 2,
      (∏ i : Fin n, if v i = 1 then (1 : ℝ) else -1) *
        ((∏ t : Fin r, coeff (f t)) * (∏ t : Fin r, term (f t) v))) =
      (∏ t : Fin r, coeff (f t)) *
        hypercubeAltSum (fun v => ∏ t : Fin r, term (f t) v) := by
    unfold hypercubeAltSum
    rw [Finset.mul_sum]
    refine Finset.sum_congr rfl fun v _ => by ring
  rw [hpull]
  let used : Finset (Fin n) := Finset.univ.biUnion fun t : Fin r =>
    match f t with | none => ∅ | some i => {i}
  have hcard : used.card < (Finset.univ : Finset (Fin n)).card := by
    have hle : used.card ≤ r := by
      calc
        used.card ≤ ∑ t : Fin r,
            (match f t with | none => (∅ : Finset (Fin n)) | some i => {i}).card :=
          Finset.card_biUnion_le
        _ ≤ ∑ _t : Fin r, 1 := by
          refine Finset.sum_le_sum fun t _ => ?_
          cases f t <;> simp
        _ = r := by simp
    simpa [Finset.card_univ, Fintype.card_fin] using lt_of_le_of_lt hle hr
  have hne : used ≠ Finset.univ := fun h => by rw [h] at hcard; exact lt_irrefl _ hcard
  obtain ⟨i₀, hi₀⟩ : ∃ i₀ : Fin n, i₀ ∉ used := by
    by_contra h
    push Not at h
    exact hne (Finset.eq_univ_of_forall h)
  have hindep : ∀ v : Fin n → Fin 2,
      (∏ t : Fin r, term (f t) (Function.update v i₀ (if v i₀ = 0 then 1 else 0))) =
      ∏ t : Fin r, term (f t) v := by
    intro v
    refine Finset.prod_congr rfl fun t _ => ?_
    cases hft : f t with
    | none => rfl
    | some i =>
      have hneq : i ≠ i₀ := by
        intro heq
        apply hi₀
        refine Finset.mem_biUnion.mpr ⟨t, Finset.mem_univ t, ?_⟩
        simp [hft, heq]
      simp [term, bitEmbed, Function.update, hneq]
  rw [hypercubeAltSum_eq_zero_of_indep _ i₀ hindep, mul_zero]

/-- Sharp Leshno--Lin--Pinkus--Schocken characterization for **exact** representation of
all finite-qubit quantum states: a continuous activation `σ : ℝ → ℝ` represents every
`n`-qubit quantum state identically for all `n : ℕ` if and only if `σ` is not a
polynomial. -/
theorem llps_quantum_state_exact_iff {σ : ℝ → ℝ} (hσ : Continuous σ) :
    (∀ (n : ℕ) (ψ : (Fin n → Fin 2) → ℂ),
      ∃ uRe ∈ fnnSpace n σ, ∃ uIm ∈ fnnSpace n σ,
        ∀ v : Fin n → Fin 2,
          ψ v = (uRe (bitEmbed v) : ℂ) + (uIm (bitEmbed v) : ℂ) * Complex.I) ↔
    (¬ ∃ p : Polynomial ℝ, ∀ t : ℝ, σ t = p.eval t) := by
  constructor
  · intro hexact ⟨p, hp⟩
    let n : ℕ := p.natDegree + 1
    let ψ : (Fin n → Fin 2) → ℂ := fun v =>
      (((∏ i : Fin n, bitEmbed v i : ℝ)) : ℂ)
    rcases hexact n ψ with ⟨uRe, huRe, _, _, hψ⟩
    obtain ⟨m, W, b, c, hnet⟩ := mem_fnnSpace_iff.mp huRe
    let netEval : (Fin n → ℝ) → ℝ := fun x =>
      ∑ j : Fin m, c j * σ ((∑ i : Fin n, W j i * x i) + b j)
    have hnet : ∀ x, netEval x = uRe x := hnet
    have hre : ∀ v : Fin n → Fin 2,
        netEval (bitEmbed v) = ∏ i : Fin n, bitEmbed v i := by
      intro v
      have hv := congrArg Complex.re (hψ v)
      rw [← hnet (bitEmbed v)] at hv
      have hψre : (ψ v).re = ∏ i : Fin n, bitEmbed v i := Complex.ofReal_re _
      rw [hψre] at hv
      simpa using hv.symm
    have hprod_sum : hypercubeAltSum (fun v : Fin n → Fin 2 => ∏ i : Fin n, bitEmbed v i) = 1 := by
      unfold hypercubeAltSum
      rw [Finset.sum_eq_single (fun _ : Fin n => (1 : Fin 2))]
      · simp [bitEmbed]
      · intro v _ hv
        have hex : ∃ i : Fin n, v i ≠ 1 := by
          by_contra h
          push Not at h
          exact hv (funext h)
        rcases hex with ⟨i₀, hi₀⟩
        have hv0 : v i₀ = 0 := by omega
        have hzero : (∏ i : Fin n, bitEmbed v i) = 0 :=
          Finset.prod_eq_zero (Finset.mem_univ i₀) (by simp [bitEmbed, hv0])
        simp [hzero]
      · intro h; exact absurd (Finset.mem_univ _) h
    have hnet_sum : hypercubeAltSum (fun v : Fin n → Fin 2 => netEval (bitEmbed v)) = 0 := by
      simp only [hypercubeAltSum, netEval, hp, Polynomial.eval_eq_sum_range, Finset.mul_sum]
      rw [Finset.sum_comm]
      refine Finset.sum_eq_zero fun j _ => ?_
      rw [Finset.sum_comm]
      refine Finset.sum_eq_zero fun r hr => ?_
      have h := hypercubeAltSum_affine_pow_eq_zero (Finset.mem_range.mp hr) (W j) (b j)
      rw [hypercubeAltSum] at h
      rw [← mul_zero (c j * p.coeff r), ← h, Finset.mul_sum]
      exact Finset.sum_congr rfl fun v _ => by ring
    have heq : hypercubeAltSum (fun v : Fin n → Fin 2 => netEval (bitEmbed v)) =
        hypercubeAltSum (fun v : Fin n → Fin 2 => ∏ i : Fin n, bitEmbed v i) := by
      unfold hypercubeAltSum
      exact Finset.sum_congr rfl fun v _ => by dsimp only; rw [hre v]
    linarith
  · intro hnp n ψ
    exact llps_quantum_state_exact hσ hnp ψ

end NonPolynomialUniversal

end FNN
end RigorousNN
