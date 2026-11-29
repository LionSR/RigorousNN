/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
import Mathlib.Analysis.Calculus.BumpFunction.Convolution
import Mathlib.Analysis.Calculus.ContDiff.Convolution
import Mathlib.Analysis.Calculus.Deriv.Pow
import Mathlib.Analysis.Calculus.IteratedDeriv.Lemmas
import Mathlib.Analysis.Calculus.MeanValue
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
     and lie in the uniform closure of `fnnSpace 1 σ` on every compact interval
     via Riemann sums.
  2. Differentiating `x ↦ g_φ (w * x + b)` with respect to the weight `w`
     (inductively via the mean value inequality) shows that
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
private lemma exists_poly_of_mem_fnnSpace_poly {σ : ℝ → ℝ} {p : ℝ[X]}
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
  set k : ℕ := p.natDegree
  let I : Set ℝ := Set.Icc (0 : ℝ) 1
  let monom : Fin (k + 1) → C(I, ℝ) := fun j =>
    ⟨fun x => x.1 ^ j.val, continuous_subtype_val.pow j.val⟩
  let V : Submodule ℝ C(I, ℝ) := Submodule.span ℝ (Set.range monom)
  have hfinV : FiniteDimensional ℝ V :=
    FiniteDimensional.span_of_finite ℝ (Set.finite_range monom)
  have hclosedV : IsClosed (V : Set C(I, ℝ)) := V.closed_of_finiteDimensional
  let target : C(I, ℝ) := ⟨fun x => x.1 ^ (k + 1), continuous_subtype_val.pow (k + 1)⟩
  let K : Set (Fin 1 → ℝ) := (fun t : ℝ => fun _ : Fin 1 => t) '' I
  have hK : IsCompact K := isCompact_Icc.image (continuous_pi fun _ => continuous_id)
  have htarget_mem_closure : target ∈ closure (V : Set C(I, ℝ)) := by
    rw [Metric.mem_closure_iff]
    intro ε hε
    have hf_cont : ContinuousOn (fun x : Fin 1 → ℝ => (x 0) ^ (k + 1)) K :=
      ((continuous_apply (0 : Fin 1)).pow (k + 1)).continuousOn
    rcases huniv 1 le_rfl K hK (fun x => (x 0) ^ (k + 1)) hf_cont (half_pos hε) with
      ⟨u, hu, hubd⟩
    rcases exists_poly_of_mem_fnnSpace_poly hσp hu with ⟨q, hqdeg, hqeval⟩
    let qC : C(I, ℝ) := ⟨fun x => q.eval x.1, q.continuous.comp continuous_subtype_val⟩
    have hqC_mem : qC ∈ V := by
      have hq_eq : qC = ∑ j : Fin (k + 1), q.coeff j.val • monom j := by
        ext x
        simp only [qC, monom, ContinuousMap.coe_mk, ContinuousMap.coe_sum, Finset.sum_apply,
          ContinuousMap.smul_apply, smul_eq_mul]
        rw [Polynomial.eval_eq_sum_range' (Nat.lt_succ_of_le hqdeg)]
        exact (Fin.sum_univ_eq_sum_range (fun i => q.coeff i * x.1 ^ i) (k + 1)).symm
      rw [hq_eq]
      exact Submodule.sum_mem V fun j _ =>
        Submodule.smul_mem V _ (Submodule.subset_span ⟨j, rfl⟩)
    refine ⟨qC, hqC_mem, ?_⟩
    have hdist_lt : dist target qC < ε := by
      rw [ContinuousMap.dist_lt_iff hε]
      intro x
      have hxK : (fun _ : Fin 1 => x.1) ∈ K := ⟨x.1, x.2, rfl⟩
      have hbd := hubd (fun _ : Fin 1 => x.1) hxK
      rw [hqeval x.1] at hbd
      rw [Real.dist_eq]
      exact lt_trans hbd (half_lt_self hε)
    exact hdist_lt
  have htarget_mem : target ∈ V := hclosedV.closure_subset htarget_mem_closure
  rw [Submodule.mem_span_range_iff_exists_fun] at htarget_mem
  rcases htarget_mem with ⟨c, hc⟩
  let q : ℝ[X] := ∑ j : Fin (k + 1), Polynomial.C (c j) * Polynomial.X ^ j.val
  have hq_deg : q.natDegree ≤ k := by
    refine Polynomial.natDegree_sum_le_of_forall_le Finset.univ _ fun j _ => ?_
    calc
      (Polynomial.C (c j) * Polynomial.X ^ j.val).natDegree
          ≤ (Polynomial.X ^ j.val : ℝ[X]).natDegree :=
            Polynomial.natDegree_C_mul_le (c j) (Polynomial.X ^ j.val)
      _ = j.val := Polynomial.natDegree_X_pow j.val
      _ ≤ k := Nat.le_of_lt_succ j.2
  have hq_eq : ∀ t ∈ I, q.eval t = t ^ (k + 1) := by
    intro t ht
    have hval := congrArg (fun f : C(I, ℝ) => f ⟨t, ht⟩) hc
    simp only [target, monom, ContinuousMap.coe_mk, ContinuousMap.coe_sum, Finset.sum_apply,
      ContinuousMap.smul_apply, smul_eq_mul] at hval
    rw [← hval]
    simp [q, Polynomial.eval_finsetSum]
  let r : ℝ[X] := Polynomial.X ^ (k + 1) - q
  have hr_ne : r ≠ 0 := by
    intro hr0
    have hcoeff := congrArg (fun s : ℝ[X] => s.coeff (k + 1)) hr0
    have hq0 : q.coeff (k + 1) = 0 :=
      Polynomial.coeff_eq_zero_of_natDegree_lt (Nat.lt_succ_of_le hq_deg)
    simp [r, hq0] at hcoeff
  have hr_deg_lt : r.degree < ((Finset.univ : Finset (Fin (k + 2))).card : WithBot ℕ) := by
    have hle : r.degree ≤ ((k + 1 : ℕ) : WithBot ℕ) := by
      refine le_trans (Polynomial.degree_sub_le _ _) (max_le ?_ ?_)
      · simp
      · exact le_trans Polynomial.degree_le_natDegree
          (WithBot.coe_le_coe.mpr (le_trans hq_deg (Nat.le_succ k)))
    have hlt : ((k + 1 : ℕ) : WithBot ℕ) < ((k + 2 : ℕ) : WithBot ℕ) :=
      WithBot.coe_lt_coe.mpr (Nat.lt_succ_self (k + 1))
    simpa [Finset.card_univ, Fintype.card_fin] using lt_of_le_of_lt hle hlt
  let nodes : Fin (k + 2) → ℝ := fun i => (i.val : ℝ) / ((k + 1 : ℕ) : ℝ)
  have hnodes_inj : Set.InjOn nodes (Finset.univ : Finset (Fin (k + 2))) := by
    intro i _ j _ hij
    have hkpos : ((k + 1 : ℕ) : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr (Nat.succ_ne_zero k)
    have hmul : (i.val : ℝ) = (j.val : ℝ) := (div_left_inj' hkpos).mp hij
    exact Fin.ext (Nat.cast_injective hmul)
  have hr_eval : ∀ i ∈ (Finset.univ : Finset (Fin (k + 2))), r.eval (nodes i) = 0 := by
    intro i _
    have hmem : nodes i ∈ I := by
      have hkpos : (0 : ℝ) < ((k + 1 : ℕ) : ℝ) := Nat.cast_pos.mpr (Nat.succ_pos k)
      refine ⟨div_nonneg (Nat.cast_nonneg i.val) (le_of_lt hkpos), ?_⟩
      rw [div_le_one hkpos]
      exact Nat.cast_le.mpr (Nat.le_of_lt_succ i.2)
    simp [r, hq_eq (nodes i) hmem]
  exact hr_ne (Polynomial.eq_zero_of_degree_lt_of_eval_index_eq_zero Finset.univ
    hnodes_inj hr_deg_lt hr_eval)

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

private lemma intervalIntegral_eq_sum_grid (F : ℝ → ℝ) (hF : Continuous F) (a step : ℝ) :
    ∀ N : ℕ,
      (∫ y in a..(a + (N : ℝ) * step), F y) =
        ∑ k ∈ Finset.range N,
          ∫ y in (a + (k : ℝ) * step)..(a + ((k + 1 : ℕ) : ℝ) * step), F y
  | 0 => by simp
  | N + 1 => by
    rw [Finset.sum_range_succ, ← intervalIntegral_eq_sum_grid F hF a step N]
    exact (intervalIntegral.integral_add_adjacent_intervals
      (hF.intervalIntegrable _ _) (hF.intervalIntegrable _ _)).symm

private lemma mollify_eq_intervalIntegral (φ : ContDiffBump (0 : ℝ)) (σ : ℝ → ℝ) (x : ℝ) :
    mollify φ σ x = ∫ y in (-φ.rOut)..φ.rOut, φ.normed volume y * σ (x - y) := by
  have hle : -φ.rOut ≤ φ.rOut := by linarith [φ.rOut_pos]
  rw [intervalIntegral.integral_of_le hle]
  change (∫ y, φ.normed volume y * σ (x - y)) =
    ∫ y in Set.Ioc (-φ.rOut) φ.rOut, φ.normed volume y * σ (x - y)
  symm
  refine MeasureTheory.setIntegral_eq_integral_of_forall_compl_eq_zero fun y hy => ?_
  have hdist : φ.rOut ≤ dist y 0 := by
    rw [Real.dist_eq, sub_zero]
    simp only [Set.mem_Ioc, not_and_or, not_lt, not_le] at hy
    rcases hy with hy | hy
    · rw [abs_of_nonpos (by linarith [φ.rOut_pos])]; linarith
    · rw [abs_of_pos (lt_trans φ.rOut_pos hy)]; exact le_of_lt hy
  have hzero : φ y = 0 := φ.zero_of_le_dist hdist
  simp [ContDiffBump.normed_def, hzero]

private lemma approxByFNN_mollify (φ : ContDiffBump (0 : ℝ)) {σ : ℝ → ℝ} (hσ : Continuous σ) :
    ApproxByFNN σ (mollify φ σ) := by
  refine approxByFNN_of_approx fun a b ε hε => ?_
  by_cases hab : a ≤ b
  · set R : ℝ := φ.rOut
    have hR : 0 < R := φ.rOut_pos
    let F : ℝ × ℝ → ℝ := fun p => φ.normed volume p.2 * σ (p.1 - p.2)
    have hF_cont : Continuous F :=
      (φ.continuous_normed.comp continuous_snd).mul
        (hσ.comp (continuous_fst.sub continuous_snd))
    have hcomp : IsCompact (Set.Icc a b ×ˢ Set.Icc (-R) R) := isCompact_Icc.prod isCompact_Icc
    have hunif : UniformContinuousOn F (Set.Icc a b ×ˢ Set.Icc (-R) R) :=
      hcomp.uniformContinuousOn_of_continuous hF_cont.continuousOn
    rw [Metric.uniformContinuousOn_iff] at hunif
    set η : ℝ := ε / (4 * R)
    have hη : 0 < η := div_pos hε (by positivity)
    rcases hunif η hη with ⟨δ, hδ, hδ_spec⟩
    obtain ⟨N₀, hN₀⟩ := exists_nat_gt ((2 * R) / δ)
    set N : ℕ := max N₀ 1
    have hN_pos : 0 < N := lt_of_lt_of_le zero_lt_one (le_max_right N₀ 1)
    have hN_real : (0 : ℝ) < (N : ℝ) := Nat.cast_pos.mpr hN_pos
    set step : ℝ := (2 * R) / (N : ℝ)
    have hstep_pos : 0 < step := div_pos (by linarith) hN_real
    have hstep_lt : step < δ := by
      have h1 : (2 * R) / δ < (N : ℝ) :=
        lt_of_lt_of_le hN₀ (Nat.cast_le.mpr (le_max_left N₀ 1))
      have h2 : 2 * R < (N : ℝ) * δ := (div_lt_iff₀ hδ).mp h1
      exact (div_lt_iff₀ hN_real).mpr (by linarith)
    let yGrid : ℕ → ℝ := fun k => -R + (k : ℝ) * step
    have hyGrid_N : yGrid N = R := by
      dsimp [yGrid, step]
      rw [mul_div_cancel₀ _ (ne_of_gt hN_real)]
      ring
    have hyGrid_mem : ∀ k ≤ N, yGrid k ∈ Set.Icc (-R) R := by
      intro k hk
      constructor
      · dsimp [yGrid]
        have : 0 ≤ (k : ℝ) * step := mul_nonneg (Nat.cast_nonneg k) (le_of_lt hstep_pos)
        linarith
      · have hk' : (k : ℝ) ≤ (N : ℝ) := Nat.cast_le.mpr hk
        have hmul : (k : ℝ) * step ≤ (N : ℝ) * step :=
          mul_le_mul_of_nonneg_right hk' (le_of_lt hstep_pos)
        have hNstep : (N : ℝ) * step = 2 * R := mul_div_cancel₀ _ (ne_of_gt hN_real)
        dsimp [yGrid]; linarith
    let gR : ℝ → ℝ := fun x =>
      ∑ k ∈ Finset.range N, (step * φ.normed volume (yGrid k)) * σ (x - yGrid k)
    refine ⟨gR, ?_, fun x hx => ?_⟩
    · refine approxByFNN_finset_sum (Finset.range N) _ fun k _ => ?_
      refine approxByFNN_smul _ ?_
      have haff := approxByFNN_comp_affine (approxByFNN_self σ) 1 (-yGrid k)
      simpa [one_mul, sub_eq_add_neg] using haff
    · have hFx_cont : Continuous (fun y => F (x, y)) :=
        hF_cont.comp (continuous_const.prodMk continuous_id)
      have hint_eq : mollify φ σ x =
          ∑ k ∈ Finset.range N, ∫ y in yGrid k..yGrid (k + 1), F (x, y) := by
        rw [mollify_eq_intervalIntegral]
        have h1 := intervalIntegral_eq_sum_grid (fun y => F (x, y)) hFx_cont (-R) step N
        simpa [R, yGrid, hyGrid_N] using h1
      have hterm_diff : ∀ k ∈ Finset.range N,
          |(∫ y in yGrid k..yGrid (k + 1), F (x, y)) -
              (step * φ.normed volume (yGrid k)) * σ (x - yGrid k)| ≤ η * step := by
        intro k hk
        have hklt : k < N := Finset.mem_range.mp hk
        have hsub_len : yGrid (k + 1) - yGrid k = step := by
          dsimp [yGrid]; push_cast; ring
        have hconst : (step * φ.normed volume (yGrid k)) * σ (x - yGrid k) =
            ∫ _ in yGrid k..yGrid (k + 1), F (x, yGrid k) := by
          rw [intervalIntegral.integral_const, smul_eq_mul, hsub_len]
          dsimp [F]; ring
        rw [hconst, ← intervalIntegral.integral_sub
          (hFx_cont.intervalIntegrable _ _) intervalIntegrable_const]
        have hle_grid : yGrid k ≤ yGrid (k + 1) := by linarith
        have hbound : ∀ y ∈ Set.uIoc (yGrid k) (yGrid (k + 1)),
            ‖F (x, y) - F (x, yGrid k)‖ ≤ η := by
          intro y hy
          rw [Set.uIoc_of_le hle_grid] at hy
          have hy_mem : y ∈ Set.Icc (-R) R :=
            ⟨le_trans (hyGrid_mem k (le_of_lt hklt)).1 (le_of_lt hy.1),
             le_trans hy.2 (hyGrid_mem (k + 1) hklt).2⟩
          have hdist : dist (x, y) (x, yGrid k) < δ := by
            rw [Prod.dist_eq, dist_self, max_eq_right dist_nonneg, Real.dist_eq,
              abs_of_pos (sub_pos.mpr hy.1)]
            linarith [hy.2, hsub_len, hstep_lt]
          have hlt := hδ_spec (x, y) ⟨hx, hy_mem⟩ (x, yGrid k)
            ⟨hx, hyGrid_mem k (le_of_lt hklt)⟩ hdist
          rw [Real.dist_eq] at hlt
          simpa [Real.norm_eq_abs] using le_of_lt hlt
        have hni := intervalIntegral.norm_integral_le_of_norm_le_const hbound
        rw [Real.norm_eq_abs, hsub_len, abs_of_pos hstep_pos] at hni
        exact hni
      have hsum_le : |mollify φ σ x - gR x| ≤ (N : ℝ) * (η * step) := by
        rw [hint_eq]
        dsimp [gR]
        rw [← Finset.sum_sub_distrib]
        calc
          |∑ k ∈ Finset.range N, ((∫ y in yGrid k..yGrid (k + 1), F (x, y)) -
              (step * φ.normed volume (yGrid k)) * σ (x - yGrid k))|
              ≤ ∑ k ∈ Finset.range N,
                  |(∫ y in yGrid k..yGrid (k + 1), F (x, y)) -
                    (step * φ.normed volume (yGrid k)) * σ (x - yGrid k)| :=
                Finset.abs_sum_le_sum_abs _ _
          _ ≤ ∑ _k ∈ Finset.range N, (η * step) := Finset.sum_le_sum hterm_diff
          _ = (N : ℝ) * (η * step) := by simp
      have hfinal : (N : ℝ) * (η * step) = ε / 2 := by
        dsimp [η, step]
        field_simp [ne_of_gt hR, ne_of_gt hN_real]
        ring
      linarith
  · refine ⟨0, approxByFNN_zero σ, fun t ht => ?_⟩
    exact absurd (le_trans ht.1 ht.2) hab

/-! ### Step 2: Differentiating with respect to the weight parameter -/

private lemma approxByFNN_pow_mul_iteratedDeriv {σ g : ℝ → ℝ}
    (hg : ContDiff ℝ (⊤ : ℕ∞) g) (happrox : ApproxByFNN σ g) :
    ∀ (k : ℕ) (w b : ℝ),
      ApproxByFNN σ (fun x => x ^ k * iteratedDeriv k g (w * x + b))
  | 0, w, b => by
    simpa using approxByFNN_comp_affine happrox w b
  | k + 1, w, b => by
    have ih := approxByFNN_pow_mul_iteratedDeriv hg happrox k
    refine approxByFNN_of_approx fun a' b' ε hε => ?_
    set M : ℝ := max (max |a'| |b'|) 1
    have hM1 : 1 ≤ M := le_max_right _ _
    have hMpos : 0 < M := lt_of_lt_of_le zero_lt_one hM1
    set gk : ℝ → ℝ := iteratedDeriv k g
    set gk1 : ℝ → ℝ := iteratedDeriv (k + 1) g
    have hgk_diff : Differentiable ℝ gk :=
      hg.differentiable_iteratedDeriv k (WithTop.coe_lt_coe.mpr (ENat.natCast_lt_top k))
    have hgk_deriv : ∀ z : ℝ, HasDerivAt gk (gk1 z) z := by
      intro z
      have hd := (hgk_diff z).hasDerivAt
      rwa [← iteratedDeriv_succ] at hd
    have hgk1_cont : Continuous gk1 := hg.continuous_iteratedDeriv (k + 1) (by simp)
    set R : ℝ := |w| * M + |b| + M
    have hunif : UniformContinuousOn gk1 (Set.Icc (-R) R) :=
      isCompact_Icc.uniformContinuousOn_of_continuous hgk1_cont.continuousOn
    rw [Metric.uniformContinuousOn_iff] at hunif
    set η : ℝ := ε / (2 * M ^ (k + 1))
    have hη : 0 < η := div_pos hε (by positivity)
    rcases hunif η hη with ⟨δ, hδ, hδ_spec⟩
    set h : ℝ := min (δ / (2 * M)) (1 / 2)
    have hh_pos : 0 < h := lt_min (div_pos hδ (by positivity)) (by norm_num)
    have hh_ne : h ≠ 0 := ne_of_gt hh_pos
    have hh_le_one : h ≤ 1 := le_trans (min_le_right _ _) (by norm_num)
    have hhM_lt : h * M < δ := by
      have h1 : h ≤ δ / (2 * M) := min_le_left _ _
      have h2 : h * M ≤ (δ / (2 * M)) * M :=
        mul_le_mul_of_nonneg_right h1 (le_of_lt hMpos)
      have h3 : (δ / (2 * M)) * M = δ / 2 := by
        field_simp [ne_of_gt hMpos]
      linarith
    let Dh : ℝ → ℝ := fun x =>
      h⁻¹ * (x ^ k * gk ((w + h) * x + b) - x ^ k * gk (w * x + b))
    refine ⟨Dh, approxByFNN_smul h⁻¹ (approxByFNN_sub (ih (w + h) b) (ih w b)), fun x hx => ?_⟩
    have hxM : |x| ≤ M := by
      rw [abs_le]
      have ha : -M ≤ a' := by
        have h1 : |a'| ≤ M := le_trans (le_max_left _ _) (le_max_left _ _)
        linarith [(abs_le.mp h1).1]
      have hb : b' ≤ M := by
        have h1 : |b'| ≤ M := le_trans (le_max_right _ _) (le_max_left _ _)
        linarith [(abs_le.mp h1).2]
      exact ⟨le_trans ha hx.1, le_trans hx.2 hb⟩
    have hwx_mem : w * x + b ∈ Set.Icc (-R) R := by
      have habs : |w * x + b| ≤ |w| * M + |b| := by
        calc
          |w * x + b| ≤ |w * x| + |b| := abs_add_le _ _
          _ = |w| * |x| + |b| := by rw [abs_mul]
          _ ≤ |w| * M + |b| := by
            have := mul_le_mul_of_nonneg_left hxM (abs_nonneg w)
            linarith
      rw [abs_le] at habs
      exact ⟨by dsimp [R]; linarith, by dsimp [R]; linarith⟩
    -- Apply the mean value inequality on `closedBall 0 (h * M)` to
    -- `ψ(t) = gk (w * x + b + t) - t * gk1 (w * x + b)`.
    let ψ : ℝ → ℝ := fun t => gk (w * x + b + t) - t * gk1 (w * x + b)
    let ψ' : ℝ → ℝ := fun t => gk1 (w * x + b + t) - gk1 (w * x + b)
    have hψ_deriv : ∀ t : ℝ, HasDerivAt ψ (ψ' t) t := by
      intro t
      have h1 : HasDerivAt (fun s : ℝ => gk (w * x + b + s)) (gk1 (w * x + b + t) * 1) t :=
        (hgk_deriv (w * x + b + t)).comp t ((hasDerivAt_id t).const_add (w * x + b))
      have h2 : HasDerivAt (fun s : ℝ => s * gk1 (w * x + b)) (1 * gk1 (w * x + b)) t :=
        (hasDerivAt_id t).mul_const (gk1 (w * x + b))
      simpa [ψ, ψ'] using h1.fun_sub h2
    let S : Set ℝ := Metric.closedBall (0 : ℝ) (h * M)
    have hψ'_bound : ∀ t ∈ S, ‖ψ' t‖ ≤ η := by
      intro t ht
      have ht_le : |t| ≤ h * M := by simpa [S, Metric.mem_closedBall, Real.dist_eq] using ht
      have ht_le_M : |t| ≤ M := le_trans ht_le (by nlinarith)
      have ht_mem : w * x + b + t ∈ Set.Icc (-R) R := by
        have habs : |w * x + b + t| ≤ R := by
          calc
            |w * x + b + t| ≤ |w * x + b| + |t| := abs_add_le _ _
            _ ≤ |w * x| + |b| + |t| := by linarith [abs_add_le (w * x) b]
            _ = |w| * |x| + |b| + |t| := by rw [abs_mul]
            _ ≤ |w| * M + |b| + M := by
              have := mul_le_mul_of_nonneg_left hxM (abs_nonneg w)
              linarith
        exact abs_le.mp habs
      have hdist : dist (w * x + b + t) (w * x + b) < δ := by
        rw [Real.dist_eq]
        have : w * x + b + t - (w * x + b) = t := by ring
        rw [this]
        exact lt_of_le_of_lt ht_le hhM_lt
      have hlt := hδ_spec (w * x + b + t) ht_mem (w * x + b) hwx_mem hdist
      rw [Real.dist_eq] at hlt
      simpa [ψ', Real.norm_eq_abs] using le_of_lt hlt
    have h0S : (0 : ℝ) ∈ S := Metric.mem_closedBall_self (by positivity)
    have hhxS : h * x ∈ S := by
      simp only [S, Metric.mem_closedBall, Real.dist_eq, sub_zero, abs_mul, abs_of_pos hh_pos]
      exact mul_le_mul_of_nonneg_left hxM (le_of_lt hh_pos)
    have hmvt := Convex.norm_image_sub_le_of_norm_hasDerivWithin_le
      (fun t _ => (hψ_deriv t).hasDerivWithinAt) hψ'_bound (convex_closedBall 0 (h * M)) h0S hhxS
    simp only [Real.norm_eq_abs, sub_zero] at hmvt
    have hψ_diff : ψ (h * x) - ψ 0 =
        gk ((w + h) * x + b) - gk (w * x + b) - h * x * gk1 (w * x + b) := by
      dsimp [ψ]
      have harg : w * x + b + h * x = (w + h) * x + b := by ring
      rw [harg, add_zero]
      ring
    have halg : x ^ (k + 1) * gk1 (w * x + b) - Dh x =
        -(h⁻¹ * x ^ k * (ψ (h * x) - ψ 0)) := by
      rw [hψ_diff]
      dsimp [Dh]
      field_simp [hh_ne]
      ring
    have hx_pow_le : |x| ^ (k + 1) ≤ M ^ (k + 1) :=
      pow_le_pow_left₀ (abs_nonneg x) hxM (k + 1)
    calc
      |x ^ (k + 1) * gk1 (w * x + b) - Dh x|
          = |-(h⁻¹ * x ^ k * (ψ (h * x) - ψ 0))| := by rw [halg]
      _ = h⁻¹ * |x| ^ k * |ψ (h * x) - ψ 0| := by
            rw [abs_neg, abs_mul, abs_mul, abs_inv, abs_of_pos hh_pos, abs_pow]
      _ ≤ h⁻¹ * |x| ^ k * (η * |h * x|) :=
            mul_le_mul_of_nonneg_left hmvt (by positivity)
      _ = η * |x| ^ (k + 1) := by
            rw [abs_mul, abs_of_pos hh_pos, pow_succ]
            field_simp [hh_ne]
      _ ≤ η * M ^ (k + 1) := mul_le_mul_of_nonneg_left hx_pow_le (le_of_lt hη)
      _ = ε / 2 := by
            dsimp [η]
            field_simp [ne_of_gt (pow_pos hMpos (k + 1))]
      _ < ε := half_lt_self hε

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
      have hterm : ∀ i : Fin n,
          (if u i = 0 then (-1 : ℝ) else 1) * bitEmbed v i -
          (if u i = 0 then (0 : ℝ) else 1) =
          -(if v i = u i then (0 : ℝ) else 1) := by
        intro i
        have hu : u i = 0 ∨ u i = 1 := by omega
        have hv : v i = 0 ∨ v i = 1 := by omega
        rcases hu with hu | hu <;> rcases hv with hv | hv <;>
          simp [hu, hv, bitEmbed]
      calc
        (∑ i : Fin n, (if u i = 0 then (-1 : ℝ) else 1) * bitEmbed v i) +
            (1 - ∑ i : Fin n, if u i = 0 then (0 : ℝ) else 1)
            = 1 + ∑ i : Fin n, ((if u i = 0 then (-1 : ℝ) else 1) * bitEmbed v i -
                (if u i = 0 then (0 : ℝ) else 1)) := by
              rw [Finset.sum_sub_distrib]; ring
        _ = 1 + ∑ i : Fin n, -(if v i = u i then (0 : ℝ) else 1) := by
              congr 1; exact Finset.sum_congr rfl fun i _ => hterm i
        _ = 1 - ∑ i : Fin n, if v i = u i then (0 : ℝ) else 1 := by
              rw [Finset.sum_neg_distrib]; ring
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
    rw [h1]
    by_cases hv : v ∈ S
    · rw [ite_eq_left hv, Finset.sum_eq_single v]
      · simp
      · intro u _ huv
        simp [Ne.symm huv]
      · intro hnot; exact absurd hv hnot
    · rw [ite_eq_right hv]
      refine Finset.sum_eq_zero fun u hu => ?_
      have hne : v ≠ u := fun h => hv (h ▸ hu)
      simp [hne]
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
      have heval_poly : ∀ v : Fin n → Fin 2,
          netEval (bitEmbed v) =
          ∑ j : Fin m, c j *
            ∑ r ∈ Finset.range (p.natDegree + 1),
              p.coeff r * (∑ i : Fin n, W j i * bitEmbed v i + b j) ^ r := by
        intro v
        dsimp only [netEval]
        refine Finset.sum_congr rfl fun j _ => ?_
        congr 1
        rw [hp, Polynomial.eval_eq_sum_range]
      have hstep : hypercubeAltSum (fun v : Fin n → Fin 2 => netEval (bitEmbed v)) =
          ∑ v : Fin n → Fin 2, (∏ i : Fin n, if v i = 1 then (1 : ℝ) else -1) *
            (∑ j : Fin m, c j *
              ∑ r ∈ Finset.range (p.natDegree + 1),
                p.coeff r * (∑ i : Fin n, W j i * bitEmbed v i + b j) ^ r) := by
        unfold hypercubeAltSum
        exact Finset.sum_congr rfl fun v _ => by dsimp only; rw [heval_poly v]
      rw [hstep]
      simp_rw [Finset.mul_sum]
      rw [Finset.sum_comm]
      refine Finset.sum_eq_zero fun j _ => ?_
      rw [Finset.sum_comm]
      refine Finset.sum_eq_zero fun r hr => ?_
      have hr_lt : r < n := Finset.mem_range.mp hr
      have hpull : (∑ v : Fin n → Fin 2,
          (∏ i : Fin n, if v i = 1 then (1 : ℝ) else -1) *
            (c j *
              (p.coeff r * (∑ i : Fin n, W j i * bitEmbed v i + b j) ^ r))) =
          c j * p.coeff r *
            hypercubeAltSum (fun v =>
              (∑ i : Fin n, W j i * bitEmbed v i + b j) ^ r) := by
        unfold hypercubeAltSum
        rw [Finset.mul_sum]
        refine Finset.sum_congr rfl fun v _ => by ring
      rw [hpull, hypercubeAltSum_affine_pow_eq_zero hr_lt, mul_zero]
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
