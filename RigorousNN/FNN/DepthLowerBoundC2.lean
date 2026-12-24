/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
import RigorousNN.FNN.SemialgebraicNetwork
import Mathlib.Analysis.Calculus.Deriv.Prod
import Mathlib.Analysis.Calculus.FDeriv.Symmetric
import Mathlib.Analysis.Convex.Deriv

/-!
# Networks of fixed depth approximate curved functions slowly (Yarotsky)

A ReLU network with `L` hidden layers and `N` hidden units is, on every line, affine on
`(N + 1) ^ L` intervals. An affine function cannot follow a curved one: on an interval of length
`ℓ` its error is at least of order `ℓ ^ 2`. Hence a function that is not affine costs a network
of fixed depth a power of `1 / ε`.

1. **Curved lines** (`exists_curved_line`): a `C²` function on the cube that is not affine there
   has, up to sign, such a curvature bound on some segment.
2. **The network model** (`ReLUNetwork`): hidden ReLU units in layers, connections from any layer
   to any later one, and an affine output unit; `numUnits` and `numWeights` count as in the
   source.
3. **The lower bound** (`c2_depth_lower_bound`): a `C²` function that is not affine needs at least
   `c ε ^ (-1 / (2 L))` units and weights with `L` hidden layers. The comparison of curvature with
   the number of pieces is `IsPiecewisePoly.curvature_error`.

## References

* [Yar17] D. Yarotsky, *Error bounds for approximations with deep ReLU networks*,
  arXiv:1610.01145, Theorem 6. The source counts the input and the output as layers, so its
  depth is `L + 2`.
-/

open scoped BigOperators Topology

namespace RigorousNN
namespace FNN

/-! ## Curved lines -/

/-- The affine functions on the cube `[0, 1]ᵈ`. -/
def IsAffineOnCube {d : ℕ} (f : (Fin d → ℝ) → ℝ) : Prop :=
  ∃ (a : Fin d → ℝ) (b : ℝ), ∀ x ∈ Set.Icc (0 : Fin d → ℝ) 1, f x = (∑ i, a i * x i) + b

/-- If all pure second derivatives of a `C²` function vanish in the open cube, the function is
affine on the cube. -/
lemma isAffineOnCube_of_second_deriv {d : ℕ} {f : (Fin d → ℝ) → ℝ}
    (hf : ContDiffOn ℝ 2 f (Set.Icc 0 1))
    (h : ∀ x ∈ interior (Set.Icc (0 : Fin d → ℝ) 1), ∀ v, fderiv ℝ (fderiv ℝ f) x v v = 0) :
    IsAffineOnCube f := by
  set U := interior (Set.Icc (0 : Fin d → ℝ) 1) with hU
  have hUo : IsOpen U := isOpen_interior
  have hconv : Convex ℝ U := (convex_Icc _ _).interior
  have hne : U.Nonempty := ⟨fun _ => 1 / 2, by
    rw [hU, ← Set.pi_univ_Icc, interior_pi_set Set.finite_univ]
    intro i _
    simp only [interior_Icc, Pi.zero_apply, Pi.one_apply, Set.mem_Ioo]
    norm_num⟩
  have hfU : ∀ x ∈ U, ContDiffAt ℝ 2 f x := fun x hx =>
    hf.contDiffAt (mem_interior_iff_mem_nhds.mp hx)
  have hD : ∀ x ∈ U, DifferentiableAt ℝ (fderiv ℝ f) x := fun x hx =>
    ((hfU x hx).fderiv_right (m := 1) (by norm_num)).differentiableAt (by norm_num)
  have hzero : U.EqOn (fderiv ℝ (fderiv ℝ f)) 0 := by
    intro x hx
    ext v w
    have hsymm : fderiv ℝ (fderiv ℝ f) x v w = fderiv ℝ (fderiv ℝ f) x w v :=
      (hfU x hx).isSymmSndFDerivAt (by simp) v w
    have hvw := h x hx (v + w)
    simp only [map_add, add_apply, h x hx v, h x hx w, hsymm] at hvw
    simp only [Pi.zero_apply, zero_apply]
    linarith
  obtain ⟨A, hA⟩ := hUo.exists_is_const_of_fderiv_eq_zero hconv.isPreconnected
    (fun x hx => (hD x hx).differentiableWithinAt) hzero
  obtain ⟨b, hb⟩ := hUo.exists_eq_add_of_fderiv_eq (g := A) hconv.isPreconnected
    (fun x hx => ((hfU x hx).differentiableAt (by norm_num)).differentiableWithinAt)
    A.differentiable.differentiableOn fun x hx => by rw [hA x hx, A.fderiv]
  have hAsum : ∀ x : Fin d → ℝ, A x = ∑ i, A (Pi.single i 1) * x i := fun x => by
    conv_lhs => rw [← Finset.univ_sum_single x, map_sum]
    refine Finset.sum_congr rfl fun i _ => ?_
    rw [mul_comm, ← smul_eq_mul, ← map_smul, ← Pi.single_smul, smul_eq_mul, mul_one]
  refine ⟨fun i => A (Pi.single i 1), b, fun x hx => ?_⟩
  have hcl : closure U = Set.Icc (0 : Fin d → ℝ) 1 := by
    rw [hU, (convex_Icc (𝕜 := ℝ) _ _).closure_interior_eq_closure_of_nonempty_interior hne,
      isClosed_Icc.closure_eq]
  have hext : Set.EqOn f (A · + b) (Set.Icc 0 1) := by
    refine Set.EqOn.of_subset_closure hb hf.continuousOn (by fun_prop) interior_subset hcl.ge
  rw [hext hx, ← hAsum]

/-- **Curved lines.** A `C²` function on the cube that is not affine there is, up to sign,
uniformly convex on some segment in the cube. -/
theorem exists_curved_line {d : ℕ} {f : (Fin d → ℝ) → ℝ} (hf : ContDiffOn ℝ 2 f (Set.Icc 0 1))
    (hnl : ¬ IsAffineOnCube f) :
    ∃ (v x : Fin d → ℝ) (s r κ : ℝ), |s| = 1 ∧ 0 < r ∧ 0 < κ ∧
      (∀ t ∈ Set.Icc (-r) r, (fun i => v i * t + x i) ∈ Set.Icc (0 : Fin d → ℝ) 1) ∧
      ∀ p q, -r ≤ p → p ≤ q → q ≤ r → κ * (q - p) ^ 2 ≤
        s * f (fun i => v i * p + x i) + s * f (fun i => v i * q + x i) -
          2 * (s * f fun i => v i * ((p + q) / 2) + x i) := by
  obtain ⟨x, hx, v, hv⟩ : ∃ x ∈ interior (Set.Icc (0 : Fin d → ℝ) 1), ∃ v,
      fderiv ℝ (fderiv ℝ f) x v v ≠ 0 := by
    by_contra hcon
    push Not at hcon
    exact hnl (isAffineOnCube_of_second_deriv hf hcon)
  set U := interior (Set.Icc (0 : Fin d → ℝ) 1)
  have hUo : IsOpen U := isOpen_interior
  have hfU : ∀ y ∈ U, ContDiffAt ℝ 2 f y := fun y hy =>
    hf.contDiffAt (mem_interior_iff_mem_nhds.mp hy)
  have hD : ∀ y ∈ U, ContDiffAt ℝ 1 (fderiv ℝ f) y := fun y hy =>
    (hfU y hy).fderiv_right (by norm_num)
  let ℓ : ℝ → Fin d → ℝ := fun t i => v i * t + x i
  have hℓ0 : ℓ 0 = x := by funext i; simp [ℓ]
  have hℓc : Continuous ℓ := by fun_prop
  have hℓd : ∀ t, HasDerivAt ℓ v t := fun t => hasDerivAt_pi.mpr fun i => by
    have h := ((hasDerivAt_id' t).const_mul (v i)).add_const (x i)
    rwa [mul_one] at h
  set c := fderiv ℝ (fderiv ℝ f) x v v with hc
  obtain ⟨s, hs1, hs⟩ : ∃ s : ℝ, |s| = 1 ∧ 0 < s * c := by
    rcases lt_or_gt_of_ne hv with h | h
    · exact ⟨-1, by simp, by linarith⟩
    · exact ⟨1, by simp, by linarith⟩
  have hcont : ContinuousAt (fun t => s * fderiv ℝ (fderiv ℝ f) (ℓ t) v v) 0 := by
    have h2 : ContinuousAt (fderiv ℝ (fderiv ℝ f)) (ℓ 0) := by
      rw [hℓ0]; exact (hD x hx).continuousAt_fderiv one_ne_zero
    exact continuousAt_const.mul
      (((h2.comp hℓc.continuousAt).clm_apply continuousAt_const).clm_apply continuousAt_const)
  have hnear : ∀ᶠ t in 𝓝 (0 : ℝ), ℓ t ∈ U ∧
      s * c / 2 < s * fderiv ℝ (fderiv ℝ f) (ℓ t) v v := by
    refine (hℓc.continuousAt.eventually_mem (hUo.mem_nhds (by rwa [hℓ0]))).and
      (hcont.eventually_const_lt ?_)
    change _ < s * fderiv ℝ (fderiv ℝ f) (ℓ 0) v v
    rw [hℓ0]
    linarith
  obtain ⟨r, hr, hball⟩ := Metric.nhds_basis_closedBall.eventually_iff.mp hnear
  have hball' : ∀ t ∈ Set.Icc (-r) r, ℓ t ∈ U ∧
      s * c / 2 < s * fderiv ℝ (fderiv ℝ f) (ℓ t) v v := fun t ht =>
    hball (by simpa [Real.closedBall_eq_Icc] using ht)
  refine ⟨v, x, s, r, s * c / 8, hs1, hr, by positivity,
    fun t ht => interior_subset (hball' t ht).1, fun p q hp hpq hq => ?_⟩
  -- `s f - (s c / 4) t²` is convex on the segment.
  have hconv : ConvexOn ℝ (Set.Icc (-r) r) fun t => s * f (ℓ t) - s * c / 4 * t ^ 2 := by
    refine convexOn_of_hasDerivWithinAt2_nonneg (convex_Icc _ _)
      (f' := fun t => s * fderiv ℝ f (ℓ t) v - s * c / 4 * (2 * t))
      (f'' := fun t => s * fderiv ℝ (fderiv ℝ f) (ℓ t) v v - s * c / 4 * 2) ?_ ?_ ?_ ?_
    · intro t ht
      have h1 := (hfU _ (hball' t ht).1).continuousAt.comp hℓc.continuousAt
      exact ((continuousAt_const.mul h1).sub (by fun_prop)).continuousWithinAt
    · intro t ht
      have ht' := interior_subset ht
      have h1 := ((hfU _ (hball' t ht').1).differentiableAt (by norm_num)).hasFDerivAt.comp_hasDerivAt
        t (hℓd t)
      have h2 := (hasDerivAt_pow 2 t).const_mul (s * c / 4)
      convert ((h1.const_mul s).sub h2).hasDerivWithinAt using 1
      · rfl
      · simp
    · intro t ht
      have ht' := interior_subset ht
      have h1 := ((hD _ (hball' t ht').1).differentiableAt one_ne_zero).hasFDerivAt.comp_hasDerivAt
        t (hℓd t)
      have h2 := (h1.clm_apply (hasDerivAt_const t v)).const_mul s
      have h3 := ((hasDerivAt_id t).const_mul 2).const_mul (s * c / 4)
      convert (h2.sub h3).hasDerivWithinAt using 1
      · rfl
      · simp
    · intro t ht
      have := (hball' t (interior_subset ht)).2
      linarith
  have hmid := hconv.2 ⟨hp, hpq.trans hq⟩ ⟨hp.trans hpq, hq⟩
    (show (0 : ℝ) ≤ 1 / 2 by norm_num) (show (0 : ℝ) ≤ 1 / 2 by norm_num) (by norm_num)
  have e : (1 / 2 : ℝ) • p + (1 / 2 : ℝ) • q = (p + q) / 2 := by simp only [smul_eq_mul]; ring
  rw [e] at hmid
  simp only [smul_eq_mul, ℓ] at hmid
  linarith

/-! ## ReLU networks with connections between arbitrary layers -/

/-- A ReLU network with `d` inputs and `N` hidden units: every hidden unit applies ReLU to an
affine function of inputs and of hidden units in smaller layers, and the output unit is an affine
function of inputs and hidden units. -/
structure ReLUNetwork (d N : ℕ) where
  /-- The graph of the hidden units, with the functions they compute. -/
  hidden : SemialgebraicNetwork d N
  /-- The weights on the connections into a hidden unit. -/
  weight : (v : Fin N) → Fin (hidden.arity v) → ℝ
  /-- The bias of a hidden unit. -/
  bias : Fin N → ℝ
  /-- Hidden units are ReLU units. -/
  gate_eq : ∀ v y, hidden.gate v y = NN.relu ((∑ i, weight v i * y i) + bias v)
  /-- The number of connections into the output unit. -/
  outArity : ℕ
  /-- The units connected to the output unit. -/
  outParent : Fin outArity → Fin d ⊕ Fin N
  /-- The weights on the connections into the output unit. -/
  outWeight : Fin outArity → ℝ
  /-- The bias of the output unit. -/
  outBias : ℝ

namespace ReLUNetwork

variable {d N : ℕ} (net : ReLUNetwork d N)

/-- The function computed by the network. -/
noncomputable def eval (x : Fin d → ℝ) : ℝ :=
  (∑ i, net.outWeight i * Sum.elim x (net.hidden.value x) (net.outParent i)) + net.outBias

/-- The number of computation units: the hidden units and the output unit. -/
def numUnits (_ : ReLUNetwork d N) : ℕ := N + 1

/-- The number of weights: one for each connection and one bias for each computation unit. -/
def numWeights : ℕ := (∑ v, (net.hidden.arity v + 1)) + (net.outArity + 1)

lemma numUnits_le_numWeights : net.numUnits ≤ net.numWeights := by
  simp only [numUnits, numWeights, Finset.sum_add_distrib, Finset.sum_const, Finset.card_univ,
    Fintype.card_fin, smul_eq_mul, mul_one]
  omega

/-- On a line, a network with `L` hidden layers is affine off fewer than `(N + 1) ^ L` points. -/
theorem isPiecewisePoly {L : ℕ} (hL : ∀ v, net.hidden.layer v < L) (a b : Fin d → ℝ) :
    ∃ S : Finset ℝ, S.card + 1 ≤ net.numUnits ^ L ∧
      IsPiecewisePoly (fun z => net.eval fun i => a i * z + b i) S 1 := by
  have htype : net.hidden.HasType L 1 1 1 := fun v => ⟨hL v, by
    rw [funext (net.gate_eq v)]
    exact isSemialgebraicGate_relu _ _⟩
  obtain ⟨S, hS, h⟩ := htype.isPiecewisePoly le_rfl a b L
  refine ⟨S, by simpa [numUnits, add_comm] using hS, ?_⟩
  have hpar : ∀ i, IsPiecewisePoly (fun z => Sum.elim (fun i => a i * z + b i)
      (net.hidden.value fun i => a i * z + b i) (net.outParent i)) S 1 := by
    intro i
    cases net.outParent i with
    | inl j => exact isPiecewisePoly_affine _ _ S
    | inr u => simpa using h u (hL u)
  have := IsPiecewisePoly.mvPolynomial_comp hpar
    ((∑ i, MvPolynomial.C (net.outWeight i) * MvPolynomial.X i) + MvPolynomial.C net.outBias)
    (totalDegree_affine_le _ _)
  simpa [eval] using this

end ReLUNetwork

/-! ## The lower bound -/

/-- **Networks of fixed depth approximate curved functions slowly** ([Yar17], Theorem 6). Let `f`
be a `C²` function on `[0, 1]ᵈ` that is not affine there. For every number `L ≥ 1` of hidden
layers there is `c > 0` such that every ReLU network with `L` hidden layers within `ε ∈ (0, 1)` of
`f` on the cube has at least `c ε ^ (-1 / (2 L))` computation units and at least as many
weights. -/
theorem c2_depth_lower_bound {d : ℕ} {f : (Fin d → ℝ) → ℝ}
    (hf : ContDiffOn ℝ 2 f (Set.Icc 0 1)) (hnl : ¬ IsAffineOnCube f) (L : ℕ) (hL : 1 ≤ L) :
    ∃ c : ℝ, 0 < c ∧ ∀ (N : ℕ) (net : ReLUNetwork d N), (∀ v, net.hidden.layer v < L) →
      ∀ ε : ℝ, 0 < ε → ε < 1 →
        (∀ x ∈ Set.Icc (0 : Fin d → ℝ) 1, |net.eval x - f x| ≤ ε) →
          c * ε ^ (-(1 / (2 * L : ℝ))) ≤ net.numUnits ∧
          c * ε ^ (-(1 / (2 * L : ℝ))) ≤ net.numWeights := by
  obtain ⟨v, x, s, r, κ, hs, hr, hκ, hmem, hcurv⟩ := exists_curved_line hf hnl
  have hL0 : (0 : ℝ) < 2 * L := by positivity
  refine ⟨(κ * r ^ 2) ^ (1 / (2 * L : ℝ)), by positivity, fun N net hlayer ε hε _ happ => ?_⟩
  suffices h : (κ * r ^ 2) ^ (1 / (2 * L : ℝ)) * ε ^ (-(1 / (2 * L : ℝ))) ≤ net.numUnits from
    ⟨h, h.trans (by exact_mod_cast net.numUnits_le_numWeights)⟩
  obtain ⟨S, hS, hpoly⟩ := net.isPiecewisePoly hlayer v x
  have hspoly : IsPiecewisePoly (fun z => s * net.eval fun i => v i * z + x i) S 1 := by
    intro I hI hd
    obtain ⟨P, hP, hPe⟩ := hpoly I hI hd
    exact ⟨Polynomial.C s * P, (Polynomial.natDegree_C_mul_le _ _).trans hP,
      fun z hz => by simp [hPe z hz]⟩
  have hmain := hspoly.curvature_error (F := fun z => s * f fun i => v i * z + x i)
    (by linarith : -r ≤ r) hcurv fun z h1 h2 => by
      rw [← mul_sub, abs_mul, hs, one_mul]
      exact happ _ (hmem z ⟨h1, h2⟩)
  have hS' : ((S.card : ℝ) + 1) ≤ (net.numUnits : ℝ) ^ L := by exact_mod_cast hS
  have hkey : κ * r ^ 2 / ε ≤ (net.numUnits : ℝ) ^ (2 * L) := by
    rw [div_le_iff₀ hε, mul_comm 2 L, pow_mul]
    have : ((S.card : ℝ) + 1) ^ 2 ≤ ((net.numUnits : ℝ) ^ L) ^ 2 :=
      pow_le_pow_left₀ (by positivity) hS' 2
    nlinarith
  calc (κ * r ^ 2) ^ (1 / (2 * L : ℝ)) * ε ^ (-(1 / (2 * L : ℝ)))
      = (κ * r ^ 2 / ε) ^ (1 / (2 * L : ℝ)) := by
        rw [Real.div_rpow (by positivity) hε.le, Real.rpow_neg hε.le, ← div_eq_mul_inv]
    _ ≤ ((net.numUnits : ℝ) ^ (2 * L)) ^ (1 / (2 * L : ℝ)) :=
        Real.rpow_le_rpow (by positivity) hkey (by positivity)
    _ = net.numUnits := by
        rw [← Real.rpow_natCast, ← Real.rpow_mul (by positivity)]
        push_cast
        rw [mul_one_div_cancel hL0.ne', Real.rpow_one]

end FNN
end RigorousNN
