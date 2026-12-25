/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
import Mathlib.Analysis.Calculus.LineDeriv.IntegrationByParts
import Mathlib.Analysis.Calculus.SmoothSeries
import Mathlib.Analysis.SpecialFunctions.Log.Base
import Mathlib.Data.Fin.Tuple.Sort
import RigorousNN.FNN.NetworkVC
import RigorousNN.FNN.SobolevTaylor

/-!
# Lower Bounds for the Approximation of Sobolev Functions by ReLU Networks

Formalizes Theorems 4 and 5 of Yarotsky (2017, `arXiv:1610.01145`, [Yar17]). Let `F` be the unit
ball of `W^{n,∞}([0, 1]ᵈ)` (`sobolevBall`).

* `yarotsky_vc_lower_bound`: one architecture that expresses every function of `F` with the error
  `ε` has at least `c ε ^ (-d / (2 n))` weights.
* `yarotsky_vc_lower_bound_of_depth`: if its depth is at most `c₁ log(1 / ε) ^ p`, it has at least
  `c₂ ε ^ (-d / n) log(1 / ε) ^ (-2 p - 1)` weights. `vc_lower_bound_of_depth` has the larger
  power `-p - 1` of the logarithm.
* `yarotsky_hard_function`: for one function in `F` the number of hidden units, with an architecture
  that may depend on `ε`, is not `o(ε ^ (-d / (9 n)))`. `exists_hard_function` has every exponent
  `γ < d / (4 n)`.

For the first two, sums of small smooth bumps (`exists_bumps`) at `M ^ d` grid points show that the
architecture shatters the grid (`exists_gridFun`, `exists_shatters`), and `NetworkVC` bounds the
number of its points.

The hard function is a series of such sums. The source subtracts the network of a partial sum. Here
the partial sum enters the thresholds instead, which may differ from point to point, so no networks
are added. The amplitudes and the grids are chosen in advance, and only the sets of grid points
depend on the partial sums. All networks with at most `m` hidden units are cases of one architecture
with at most `(m + d + 1)²` weights (`exists_fullArchitecture_eval`).
-/

open scoped BigOperators Topology ContDiff Distributions LineDeriv
open MeasureTheory Set
namespace RigorousNN.FNN
variable {d : ℕ}

/-- Integration by parts: the distributional derivative of a `C¹` function is its derivative. -/
lemma lineDeriv_toDistribution {f : (Fin d → ℝ) → ℝ} (hf : ContDiff ℝ 1 f) (v : Fin d → ℝ) :
    ∂_{v} (toDistribution f) = toDistribution fun x => fderiv ℝ f x v := by
  have hf' : Continuous fun x => fderiv ℝ f x v :=
    (hf.continuous_fderiv one_ne_zero).clm_apply continuous_const
  ext φ
  rw [Distribution.lineDerivOp_apply_apply, toDistribution, toDistribution,
    Distribution.ofFun_apply (hf.continuous.locallyIntegrable.locallyIntegrableOn _),
    Distribution.ofFun_apply (hf'.locallyIntegrable.locallyIntegrableOn _)]
  have hφ : ContDiff ℝ 1 φ := φ.contDiff.of_le (by exact_mod_cast le_top)
  have hφ' : Continuous fun x => fderiv ℝ φ x v :=
    (hφ.continuous_fderiv one_ne_zero).clm_apply continuous_const
  have hφd : ∀ t, (-∂_{v} φ) t = -fderiv ℝ φ t v := fun t => by
    change -((∂_{v} φ) t) = _
    rw [TestFunction.lineDerivOp_eq_lineDerivCLM ℝ, TestFunction.lineDerivCLM_apply,
      ite_eq_left le_top, (hφ.differentiable one_ne_zero t).lineDeriv_eq_fderiv]
  have hc := φ.hasCompactSupport
  have hcd : HasCompactSupport fun x => fderiv ℝ φ x v := hc.fderiv_apply ℝ v
  have h := integral_mul_fderiv_eq_neg_fderiv_mul_of_integrable (μ := volume) (f := f) (g := φ)
    (v := v)
    ((hf'.mul hφ.continuous).integrable_of_hasCompactSupport hc.mul_left)
    ((hf.continuous.mul hφ').integrable_of_hasCompactSupport hcd.mul_left)
    ((hf.continuous.mul hφ.continuous).integrable_of_hasCompactSupport hc.mul_left)
    (fun x _ => hf.differentiable one_ne_zero x) (fun x _ => hφ.differentiable one_ne_zero x)
  simp only [hφd, smul_eq_mul, neg_mul, integral_neg]
  rw [neg_eq_iff_eq_neg]
  simpa only [mul_comm] using h

/-- A `Cⁿ` function whose partial derivatives up to order `n` are bounded by `1` lies in the unit
ball of `W^{n,∞}([0, 1]ᵈ)`. -/
lemma mem_sobolevBall_of_partialDeriv {n : ℕ} {f : (Fin d → ℝ) → ℝ} (hf : ContDiff ℝ n f)
    (hb : ∀ m ≤ n, ∀ (v : Fin m → Fin d) x,
      ‖iteratedFDeriv ℝ m f x fun j => Pi.single (v j) 1‖ ≤ 1) : f ∈ sobolevBall n d := by
  have key : ∀ (m : ℕ), m ≤ n → ∀ v : Fin m → Fin d → ℝ,
      ∂^{v} (toDistribution f) = toDistribution fun x => iteratedFDeriv ℝ m f x v := by
    intro m
    induction m with
    | zero => intro _ v; simp [LineDeriv.iteratedLineDerivOp_fin_zero]
    | succ m ih =>
      intro hm v
      have hsm : ContDiff ℝ 1 (iteratedFDeriv ℝ m f) :=
        hf.iteratedFDeriv_right (by exact_mod_cast (by omega : 1 + m ≤ n))
      have h1 : ContDiff ℝ 1 fun x => iteratedFDeriv ℝ m f x (Fin.tail v) :=
        (ContinuousMultilinearMap.apply ℝ (fun _ : Fin m => Fin d → ℝ) ℝ _).contDiff.comp hsm
      rw [LineDeriv.iteratedLineDerivOp_succ_left, ih (by omega), lineDeriv_toDistribution h1]
      congr 1
      funext x
      rw [iteratedFDeriv_succ_apply_left]
      exact congrArg (fun T => T (v 0))
        ((ContinuousMultilinearMap.apply ℝ (fun _ : Fin m => Fin d → ℝ) ℝ _).hasFDerivAt.comp x
          (hsm.differentiable one_ne_zero x).hasFDerivAt).fderiv
  refine ⟨hf.continuous.locallyIntegrable.locallyIntegrableOn _, fun m hm v =>
    ⟨_, ⟨?_, Filter.Eventually.of_forall fun x => hb m hm v x⟩, key m hm _⟩⟩
  have : Continuous fun x => iteratedFDeriv ℝ m f x
      fun j => (Pi.single (v j) 1 : Fin d → ℝ) := by
    have := hf.continuous_iteratedFDeriv (m := m) (by exact_mod_cast hm)
    fun_prop
  exact this.aestronglyMeasurable

/-- A `Cⁿ` function whose derivatives up to order `n` are bounded by `1` lies in the unit ball
of `W^{n,∞}([0, 1]ᵈ)`. -/
lemma mem_sobolevBall_of_contDiff {n : ℕ} {f : (Fin d → ℝ) → ℝ} (hf : ContDiff ℝ n f)
    (hb : ∀ m ≤ n, ∀ x, ‖iteratedFDeriv ℝ m f x‖ ≤ 1) : f ∈ sobolevBall n d := by
  refine mem_sobolevBall_of_partialDeriv hf fun m hm v x =>
    ((iteratedFDeriv ℝ m f x).le_opNorm _).trans ?_
  have h1 : ∀ i : Fin d, ‖(Pi.single i 1 : Fin d → ℝ)‖ = 1 := fun i => by
    rw [Pi.norm_single, norm_one]
  simpa [h1] using hb m hm x

/-! ## Bump functions with bounds independent of the dimension -/

/-- The derivatives of the identity are bounded by `1` on the unit ball. -/
private lemma norm_iteratedFDeriv_id_le {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]
    {x : E} (hx : ‖x‖ ≤ 1) : ∀ m : ℕ, ‖iteratedFDeriv ℝ m (fun y : E => y) x‖ ≤ 1
  | 0 => by simpa using hx
  | 1 => by
    rw [norm_iteratedFDeriv_one, fderiv_fun_id]
    exact ContinuousLinearMap.norm_id_le
  | m + 2 => by
    rw [← norm_iteratedFDeriv_fderiv]
    have : fderiv ℝ (fun y : E => y) = fun _ => ContinuousLinearMap.id ℝ E := by
      funext y; exact fderiv_fun_id
    rw [this, iteratedFDeriv_const_of_ne (Nat.succ_ne_zero m)]
    simp

/-- There is a smooth `φ` with `φ 0 = 1` such that `x ↦ φ (|x|²)` is supported in the unit ball of
`ℝᵈ` with the Euclidean norm, and its derivatives of order `m ≤ n` are bounded by `K ^ m`, where
`K` does not depend on `d`. -/
lemma exists_radial_bump (n : ℕ) : ∃ (φ : ℝ → ℝ) (K : ℝ), 1 ≤ K ∧ ContDiff ℝ ∞ φ ∧ φ 0 = 1 ∧
    ∀ (d m : ℕ) (x : EuclideanSpace ℝ (Fin d)),
      (1 ≤ ‖x‖ → iteratedFDeriv ℝ m (fun x => φ (‖x‖ ^ 2)) x = 0) ∧
      (m ≤ n → ‖iteratedFDeriv ℝ m (fun x => φ (‖x‖ ^ 2)) x‖ ≤ K ^ m) := by
  let φ : ContDiffBump (0 : ℝ) := ⟨1 / 4, 1 / 2, by norm_num, by norm_num⟩
  have hφ : ContDiff ℝ ∞ φ := φ.contDiff
  have hB : ∀ m, ∃ C, ∀ x, ‖iteratedFDeriv ℝ m φ x‖ ≤ C := fun m =>
    (hφ.continuous_iteratedFDeriv (m := m)
      (by exact_mod_cast le_top)).bounded_above_of_compact_support
      (φ.hasCompactSupport.iteratedFDeriv m)
  choose C hC using hB
  let D : ℝ := ∑ m ∈ Finset.range (n + 1), |C m|
  have hD0 : 0 ≤ D := Finset.sum_nonneg fun _ _ => abs_nonneg _
  have hD : ∀ m ≤ n, ∀ t, ‖iteratedFDeriv ℝ m φ t‖ ≤ D := fun m hm t =>
    ((hC m t).trans (le_abs_self _)).trans (Finset.single_le_sum (f := fun m => |C m|)
      (fun _ _ => abs_nonneg _) (Finset.mem_range.2 (Nat.lt_succ_of_le hm)))
  let K : ℝ := 1 + n.factorial * D * 2 ^ n
  have hK1 : 1 ≤ K := le_add_of_nonneg_right (by positivity)
  refine ⟨φ, K, hK1, hφ, φ.one_of_mem_closedBall (Metric.mem_closedBall_self φ.rIn_pos.le),
    fun d m x => ?_⟩
  have h0 : 1 ≤ ‖x‖ → iteratedFDeriv ℝ m (fun x => φ (‖x‖ ^ 2)) x = 0 := fun hx => by
    have hev : (fun x : EuclideanSpace ℝ (Fin d) => φ (‖x‖ ^ 2)) =ᶠ[𝓝 x] fun _ => 0 := by
      have : ∀ᶠ y in 𝓝 x, 1 / 2 < ‖y‖ ^ 2 :=
        ((continuous_norm.pow 2).tendsto x).eventually_const_lt
          (show 1 / 2 < ‖x‖ ^ 2 by nlinarith)
      filter_upwards [this] with y hy
      refine φ.zero_of_le_dist ?_
      rw [Real.dist_eq, sub_zero, abs_of_nonneg (by positivity)]
      exact hy.le
    rw [(hev.iteratedFDeriv ℝ m).eq_of_nhds]
    exact congrFun (iteratedFDeriv_fun_zero (𝕜 := ℝ)) x
  refine ⟨h0, fun hm => ?_⟩
  rcases Nat.eq_zero_or_pos m with rfl | hm0
  · rw [norm_iteratedFDeriv_zero, pow_zero, Real.norm_of_nonneg φ.nonneg]
    exact φ.le_one
  refine le_trans ?_ (le_self_pow₀ hK1 hm0.ne')
  rcases le_total 1 ‖x‖ with hx | hx
  · rw [h0 hx, norm_zero]; exact zero_le_one.trans hK1
  have hsq : ∀ i, ‖iteratedFDeriv ℝ i (fun x : EuclideanSpace ℝ (Fin d) => ‖x‖ ^ 2) x‖ ≤ 2 ^ i := by
    intro i
    have h := ContinuousLinearMap.norm_iteratedFDeriv_le_of_bilinear_of_le_one
      (innerSL ℝ (E := EuclideanSpace ℝ (Fin d))) (f := fun y => y) (g := fun y => y)
      (N := i) contDiff_id contDiff_id x (n := i) le_rfl (norm_innerSL_le ℝ)
    have e : (fun y : EuclideanSpace ℝ (Fin d) => innerSL ℝ y y) = fun y => ‖y‖ ^ 2 := by
      funext y; simp
    rw [e] at h
    refine h.trans ?_
    calc _ ≤ ∑ j ∈ Finset.range (i + 1), (i.choose j : ℝ) * 1 * 1 := by
          gcongr <;> exact norm_iteratedFDeriv_id_le hx _
      _ = 2 ^ i := by
          simp only [mul_one]
          exact_mod_cast Nat.sum_range_choose i
  have h := norm_iteratedFDeriv_comp_le (g := φ)
    (f := fun x : EuclideanSpace ℝ (Fin d) => ‖x‖ ^ 2) (n := m) (N := ∞)
    hφ (contDiff_norm_sq ℝ) (by exact_mod_cast le_top) x (C := D) (D := 2)
    (fun i hi => hD i (hi.trans hm) _) fun i _ _ => hsq i
  refine (h.trans ?_).trans (le_add_of_nonneg_left zero_le_one)
  gcongr
  norm_num

/-- Bumps at separated points: sums with coefficients in `[-r, r]` have derivatives up to order `n`
bounded by `r`, and take the value `u ^ n y j` at the point `q j`. The constant `K` does not depend
on the dimension. -/
lemma exists_bumps (n : ℕ) : ∃ K : ℝ, 1 ≤ K ∧
    ∀ (d N : ℕ) (q : Fin N → EuclideanSpace ℝ (Fin d)) (u : ℝ), 0 < u → u ≤ 1 →
    (∀ i j, i ≠ j → 2 * (K * u) ≤ ‖q i - q j‖) →
    ∃ b : Fin N → EuclideanSpace ℝ (Fin d) → ℝ, ∀ (y : Fin N → ℝ) (r : ℝ), (∀ j, |y j| ≤ r) →
      0 ≤ r → ContDiff ℝ ∞ (fun x => ∑ j, y j * b j x) ∧
      (∀ m ≤ n, ∀ x, ‖iteratedFDeriv ℝ m (fun x => ∑ j, y j * b j x) x‖ ≤ r) ∧
      ∀ j, ∑ i, y i * b i (q j) = u ^ n * y j := by
  classical
  obtain ⟨φ, K, hK, hφ, hφ0, hb⟩ := exists_radial_bump n
  refine ⟨K, hK, fun d N q u hu hu1 hq => ?_⟩
  let R : ℝ := K * u
  have hR : 0 < R := by positivity
  let B : EuclideanSpace ℝ (Fin d) → ℝ := fun x => φ (‖x‖ ^ 2)
  have hB : ContDiff ℝ ∞ B := hφ.comp (contDiff_norm_sq ℝ)
  let g : Fin N → EuclideanSpace ℝ (Fin d) → ℝ := fun j x => B (R⁻¹ • (x - q j))
  have hg : ∀ j, ContDiff ℝ ∞ (g j) := fun j => hB.comp (by fun_prop)
  have hgd : ∀ j m x, iteratedFDeriv ℝ m (g j) x =
      R⁻¹ ^ m • iteratedFDeriv ℝ m B (R⁻¹ • (x - q j)) := fun j m x => by
    have h1 := iteratedFDeriv_comp_sub (𝕜 := ℝ) (f := fun y => B (R⁻¹ • y)) m (q j) x
    rw [iteratedFDeriv_comp_const_smul R⁻¹ (hB.of_le (by exact_mod_cast le_top))] at h1
    exact h1
  -- The supports are disjoint.
  have hfar : ∀ i j x, i ≠ j → ‖R⁻¹ • (x - q j)‖ < 1 → 1 ≤ ‖R⁻¹ • (x - q i)‖ := by
    intro i j x hij h
    rw [norm_smul, norm_inv, Real.norm_of_nonneg hR.le, inv_mul_lt_iff₀ hR, mul_one] at h
    rw [norm_smul, norm_inv, Real.norm_of_nonneg hR.le, le_inv_mul_iff₀ hR, mul_one]
    have h1 : 2 * R ≤ ‖q i - q j‖ := hq i j hij
    have h2 := norm_sub_le_norm_sub_add_norm_sub (q i) x (q j)
    rw [norm_sub_rev (q i) x] at h2
    linarith
  refine ⟨fun j x => u ^ n * g j x, fun y r hy hr => ?_⟩
  simp only [← mul_assoc]
  refine ⟨ContDiff.sum fun j _ => contDiff_const.mul (hg j), fun m hm x => ?_, fun j => ?_⟩
  · have h1 : iteratedFDeriv ℝ m (fun x => ∑ j, y j * u ^ n * g j x) x =
        ∑ j, (y j * u ^ n * R⁻¹ ^ m) • iteratedFDeriv ℝ m B (R⁻¹ • (x - q j)) := by
      rw [iteratedFDeriv_fun_sum_apply fun j _ =>
        ((contDiff_const.mul (hg j)).of_le (by exact_mod_cast le_top)).contDiffAt]
      refine Finset.sum_congr rfl fun j _ => ?_
      rw [mul_smul, ← hgd]
      exact iteratedFDeriv_const_smul_apply (a := y j * u ^ n)
        ((hg j).of_le (by exact_mod_cast le_top)).contDiffAt
    have h2 : ∀ j, ‖(y j * u ^ n * R⁻¹ ^ m) •
        iteratedFDeriv ℝ m B (R⁻¹ • (x - q j))‖ ≤ r := fun j => by
      rw [norm_smul, norm_mul, norm_mul, Real.norm_of_nonneg (by positivity : 0 ≤ u ^ n),
        Real.norm_of_nonneg (by positivity : 0 ≤ R⁻¹ ^ m)]
      calc _ ≤ r * u ^ m * R⁻¹ ^ m * K ^ m := by
            gcongr ?_ * ?_ * _ * ?_
            · exact hy j
            · exact pow_le_pow_of_le_one hu.le hu1 hm
            · exact (hb d m _).2 hm
        _ = r := by
            have : u * R⁻¹ * K = 1 := by simp only [R]; field_simp
            rw [mul_assoc, mul_assoc, ← mul_pow, ← mul_pow, ← mul_assoc, this, one_pow, mul_one]
    rw [h1]
    by_cases hex : ∃ j, ‖R⁻¹ • (x - q j)‖ < 1
    · obtain ⟨j, hj⟩ := hex
      rw [Finset.sum_eq_single_of_mem j (Finset.mem_univ _)]
      · exact h2 j
      · intro i _ hij
        rw [(hb d m _).1 (hfar i j _ hij hj), smul_zero]
    · push Not at hex
      rw [Finset.sum_eq_zero fun j _ => by rw [(hb d m _).1 (hex j), smul_zero], norm_zero]
      exact hr
  · have h1 : ∀ i, g i (q j) = if i = j then 1 else 0 := fun i => by
      split_ifs with h
      · subst h; simp [g, B, hφ0]
      · have := congrArg (fun T => T 0) ((hb d 0 _).1 (hfar i j (q j) h (by simp)))
        simpa using this
    simp [h1, mul_comm]

/-! ## Shattering a grid -/

lemma ReLUArchitecture.continuous_value {N : ℕ} (A : ReLUArchitecture d N) (w : A.Param → ℝ)
    (v : Fin N) : Continuous fun x => A.value w x v := by
  induction hl : A.layer v using Nat.strong_induction_on generalizing v with
  | _ k ih =>
    simp only [value, SemialgebraicNetwork.value_eq, toNetwork]
    have hrelu : Continuous NN.relu := continuous_id.max continuous_const
    refine hrelu.comp (Continuous.add (continuous_finsetSum _ fun i _ =>
      continuous_const.mul ?_) continuous_const)
    cases hp : A.parent v i with
    | inl j => exact continuous_apply j
    | inr u => exact ih _ (hl ▸ A.layer_lt v i u hp) u rfl

lemma ReLUArchitecture.continuous_eval {N : ℕ} (A : ReLUArchitecture d N) (w : A.Param → ℝ) :
    Continuous (A.eval w) := by
  refine Continuous.add (continuous_finsetSum _ fun i _ => continuous_const.mul ?_)
    continuous_const
  simp only [toNetwork]
  cases A.outParent i with
  | inl j => exact continuous_apply j
  | inr u => exact A.continuous_value w u

/-- The architecture `A` can express every function of the unit ball of `W^{n,∞}([0, 1]ᵈ)` with
the error `ε`, for a suitable choice of the weights. -/
def ReLUArchitecture.Expresses {N : ℕ} (A : ReLUArchitecture d N) (n : ℕ) (ε : ℝ) : Prop :=
  ∀ f ∈ sobolevBall n d, ∃ w, ∀ᵐ x ∂volume.restrict (openCube d), |f x - A.eval w x| ≤ ε

/-- The points `(k + 1/2) / M` of the open cube. -/
noncomputable def cubePoint (M : ℕ) (k : Fin d → Fin M) (i : Fin d) : ℝ := ((k i : ℕ) + 1 / 2) / M

lemma cubePoint_mem {M : ℕ} (k : Fin d → Fin M) :
    cubePoint M k ∈ (openCube d : Set (Fin d → ℝ)) := by
  intro i _
  have h1 : (0 : ℝ) < M := Nat.cast_pos.2 ((Nat.zero_le _).trans_lt (k i).2)
  have h2 : ((k i : ℕ) : ℝ) + 1 ≤ M := by exact_mod_cast (k i).2
  constructor
  · unfold cubePoint; positivity
  · unfold cubePoint; rw [div_lt_one h1]; linarith

/-- The grid points, numbered from `0` to `M ^ d - 1`. -/
noncomputable def gridPoint (d M : ℕ) (j : Fin (M ^ d)) : Fin d → ℝ :=
  cubePoint M (finFunctionFinEquiv.symm j)

lemma gridPoint_mem {M : ℕ} (j : Fin (M ^ d)) :
    gridPoint d M j ∈ (openCube d : Set (Fin d → ℝ)) := cubePoint_mem _

/-- For every set of grid points there is a smooth function with derivatives up to order `n`
bounded by `1` that is `1 / (K M ^ n)` on the set and `0` at the other grid points. -/
lemma exists_gridFun (d n : ℕ) : ∃ K : ℝ, 1 ≤ K ∧ ∀ M : ℕ, 0 < M → ∀ S : Finset (Fin (M ^ d)),
    ∃ f : (Fin d → ℝ) → ℝ, ContDiff ℝ ∞ f ∧ (∀ m ≤ n, ∀ x, ‖iteratedFDeriv ℝ m f x‖ ≤ 1) ∧
      (∀ j ∈ S, f (gridPoint d M j) = 1 / (K * (M : ℝ) ^ n)) ∧
      ∀ j ∉ S, f (gridPoint d M j) = 0 := by
  classical
  obtain ⟨K, hK1, hK⟩ := exists_bumps n
  let L : (Fin d → ℝ) →L[ℝ] EuclideanSpace ℝ (Fin d) := (EuclideanSpace.equiv (Fin d) ℝ).symm
  let A : ℝ := max 1 ‖L‖
  have hA1 : 1 ≤ A := le_max_left _ _
  refine ⟨A ^ n * (2 * K) ^ n, one_le_mul_of_one_le_of_one_le (one_le_pow₀ hA1)
    (one_le_pow₀ (by linarith)), fun M hM S => ?_⟩
  have hM' : (0 : ℝ) < M := Nat.cast_pos.2 hM
  have hMn : (1 : ℝ) ≤ M := by exact_mod_cast hM
  obtain ⟨b, hb⟩ := hK d (M ^ d) (fun j => L (gridPoint d M j)) (2 * K * M)⁻¹ (by positivity)
    (inv_le_one_of_one_le₀ (by nlinarith)) fun i j hij => by
      obtain ⟨k, hk⟩ := Function.ne_iff.1 (finFunctionFinEquiv.symm.injective.ne hij)
      refine le_trans ?_ (PiLp.norm_apply_le _ k)
      have h1 : (1 : ℝ) ≤ |((finFunctionFinEquiv.symm i k : ℕ) : ℝ) -
          (finFunctionFinEquiv.symm j k : ℕ)| := by
        have := Int.one_le_abs (sub_ne_zero.2 fun h : ((finFunctionFinEquiv.symm i k : ℕ) : ℤ) =
          (finFunctionFinEquiv.symm j k : ℕ) => hk (Fin.ext (by exact_mod_cast h)))
        exact_mod_cast this
      have h2 : (L (gridPoint d M i) - L (gridPoint d M j)) k =
          (((finFunctionFinEquiv.symm i k : ℕ) : ℝ) - (finFunctionFinEquiv.symm j k : ℕ)) / M := by
        change gridPoint d M i k - gridPoint d M j k = _
        simp only [gridPoint, cubePoint]; ring
      rw [h2, Real.norm_eq_abs, abs_div, abs_of_pos hM', le_div_iff₀ hM']
      refine le_trans (le_of_eq ?_) h1
      field_simp
  obtain ⟨h1, h2, h3⟩ := hb (fun j => if j ∈ S then (A ^ n)⁻¹ else 0) (A ^ n)⁻¹
    (fun j => by split_ifs <;> simp [abs_of_pos (zero_lt_one.trans_le hA1)]; positivity)
    (by positivity)
  refine ⟨_, h1.comp L.contDiff, fun m hm x => ?_, fun j hj => ?_, fun j hj => ?_⟩
  · rw [L.iteratedFDeriv_comp_right h1 x (by exact_mod_cast le_top)]
    refine (ContinuousMultilinearMap.norm_compContinuousLinearMap_le _ _).trans ?_
    rw [Finset.prod_const, Finset.card_univ, Fintype.card_fin]
    calc _ ≤ (A ^ n)⁻¹ * A ^ n := by
          gcongr
          · exact h2 m hm _
          · exact (pow_le_pow_left₀ (norm_nonneg _) (le_max_right _ _) m).trans
              (pow_le_pow_right₀ hA1 hm)
      _ = 1 := inv_mul_cancel₀ (by positivity)
  · refine (h3 j).trans ?_
    rw [ite_eq_left hj, inv_pow, mul_pow, one_div, mul_inv, mul_inv]
    ring
  · exact (h3 j).trans (by rw [ite_eq_right hj, mul_zero])

/-- For continuous functions a bound almost everywhere on the cube holds at every point. -/
lemma le_of_ae_openCube {f : (Fin d → ℝ) → ℝ} (hf : Continuous f) {ε : ℝ}
    (h : ∀ᵐ x ∂volume.restrict (openCube d), |f x| ≤ ε) {x : Fin d → ℝ}
    (hx : x ∈ (openCube d : Set (Fin d → ℝ))) : |f x| ≤ ε := by
  have ho : IsOpen ((openCube d : Set (Fin d → ℝ)) ∩ {x | ε < |f x|}) :=
    isOpen_openCube.inter (isOpen_lt continuous_const hf.abs)
  have h0 : volume ((openCube d : Set (Fin d → ℝ)) ∩ {x | ε < |f x|}) = 0 := by
    rw [ae_restrict_iff' isOpen_openCube.measurableSet] at h
    refine measure_mono_null (fun x hx => ?_) h
    exact fun h' => (h' hx.1).not_gt hx.2
  rw [ho.measure_eq_zero_iff volume] at h0
  by_contra h
  have h1 : x ∈ (openCube d : Set (Fin d → ℝ)) ∩ {x | ε < |f x|} := ⟨hx, not_le.1 h⟩
  rw [h0] at h1
  exact h1

/-- If `A` expresses the unit ball with a small error, then the grid points are shattered. -/
lemma exists_shatters (d n : ℕ) : ∃ K : ℝ, 1 ≤ K ∧ ∀ (M N : ℕ) (A : ReLUArchitecture d N) (ε : ℝ),
    0 < M → A.Expresses n ε → ε < 1 / (2 * K * (M : ℝ) ^ n) →
    A.Shatters (fun _ => 1 / (2 * K * (M : ℝ) ^ n)) (gridPoint d M) := by
  obtain ⟨K, hK1, hK⟩ := exists_gridFun d n
  refine ⟨K, hK1, fun M N A ε hM hA hε S => ?_⟩
  obtain ⟨f, hf, hfb, hS, hS'⟩ := hK M hM S
  obtain ⟨w, hw⟩ := hA f (mem_sobolevBall_of_contDiff (hf.of_le (by exact_mod_cast le_top)) hfb)
  refine ⟨w, fun j => ?_⟩
  have h1 : |f (gridPoint d M j) - A.eval w (gridPoint d M j)| ≤ ε :=
    le_of_ae_openCube (hf.continuous.sub (A.continuous_eval w)) hw (gridPoint_mem j)
  rw [abs_le] at h1
  have h2 : 1 / (K * (M : ℝ) ^ n) = 2 * (1 / (2 * K * (M : ℝ) ^ n)) := by field_simp
  constructor
  · intro hj
    rw [hS j hj] at h1; linarith
  · intro hj
    by_contra hS0
    rw [hS' j hS0] at h1; linarith

/-- A grid with at least `c ε ^ (-d / n)` points on which functions of size `1 / (K M ^ n)` are
larger than `2 ε`, unless this number is at most `1`. -/
lemma exists_grid_size (d n : ℕ) (hn : 1 ≤ n) {K : ℝ} (hK0 : 0 < K) : ∃ c : ℝ, 0 < c ∧
    ∀ ε : ℝ, 0 < ε → c * ε ^ (-(d : ℝ) / n) ≤ 1 ∨ ∃ M : ℕ, 0 < M ∧
      ε < 1 / (2 * K * (M : ℝ) ^ n) ∧ c * ε ^ (-(d : ℝ) / n) ≤ (M : ℝ) ^ d := by
  have hn0 : (0 : ℝ) < n := Nat.cast_pos.2 hn
  refine ⟨(2 * K) ^ (-(d : ℝ) / n) * (1 / 2) ^ d, by positivity, fun ε hε => ?_⟩
  set y : ℝ := (2 * K * ε) ^ (-(1 : ℝ) / n) with hy
  have hy0 : 0 < y := by positivity
  have hyn : y ^ n = 1 / (2 * K * ε) := by
    rw [hy, ← Real.rpow_natCast, ← Real.rpow_mul (by positivity), div_mul_cancel₀ _ hn0.ne',
      Real.rpow_neg_one, one_div]
  have hyd : (2 * K) ^ (-(d : ℝ) / n) * (1 / 2) ^ d * ε ^ (-(d : ℝ) / n) = (y / 2) ^ d := by
    rw [div_pow y, hy, ← Real.rpow_natCast ((2 * K * ε) ^ (-(1 : ℝ) / n)) d,
      ← Real.rpow_mul (by positivity), Real.mul_rpow (by positivity) hε.le,
      show -(1 : ℝ) / n * d = -(d : ℝ) / n by ring, one_div, inv_pow]
    ring
  rw [hyd]
  by_cases h1 : y ≤ 1
  · exact Or.inl (pow_le_one₀ (by positivity) (by linarith))
  push Not at h1
  set M : ℕ := ⌈y⌉₊ - 1 with hM
  have hc1 : 1 < ⌈y⌉₊ := Nat.lt_ceil.2 (by simpa using h1)
  have hM0 : 0 < M := by omega
  have hMc : (M : ℝ) + 1 = ⌈y⌉₊ := by exact_mod_cast (by omega : M + 1 = ⌈y⌉₊)
  have hMy : (M : ℝ) < y := by have := Nat.ceil_lt_add_one hy0.le; linarith
  have hMge : y / 2 ≤ M := by
    have h2 := Nat.le_ceil y
    have h3 : (1 : ℝ) ≤ M := by exact_mod_cast hM0
    linarith
  refine Or.inr ⟨M, hM0, ?_, pow_le_pow_left₀ (by positivity) hMge _⟩
  have h2 : (M : ℝ) ^ n < 1 / (2 * K * ε) := hyn ▸ pow_lt_pow_left₀ hMy (by positivity) (by omega)
  have hM' : (0 : ℝ) < (M : ℝ) ^ n := by positivity
  rw [lt_div_iff₀ (by positivity)] at h2 ⊢
  linarith

/-- An architecture that expresses the unit ball with the error `ε` shatters a set of at least
`c ε ^ (-d / n) - 1` points. -/
lemma exists_shatters_card (d n : ℕ) (hn : 1 ≤ n) : ∃ c : ℝ, 0 < c ∧
    ∀ (N : ℕ) (A : ReLUArchitecture d N) (ε : ℝ), 0 < ε → A.Expresses n ε →
      ∃ (m : ℕ) (θ : Fin m → ℝ) (x : Fin m → Fin d → ℝ), A.Shatters θ x ∧
        c * ε ^ (-(d : ℝ) / n) ≤ max 1 (m : ℝ) := by
  obtain ⟨K, hK1, hK⟩ := exists_shatters d n
  obtain ⟨c, hc, h⟩ := exists_grid_size d n hn (by linarith : 0 < K)
  refine ⟨c, hc, fun N A ε hε hA => ?_⟩
  obtain h1 | ⟨M, hM0, hM, hcard⟩ := h ε hε
  · exact ⟨0, Fin.elim0, Fin.elim0, fun S => ⟨0, fun j => j.elim0⟩, le_max_of_le_left h1⟩
  · exact ⟨M ^ d, _, _, hK M N A ε hM0 hA hM, le_max_of_le_right (by exact_mod_cast hcard)⟩

/-- **Yarotsky (2017), Theorem 4 (a).** For all `d` and `n ≥ 1` there is `c > 0` such that for every
`ε ∈ (0, 1)` a ReLU architecture that expresses every function of the unit ball of
`W^{n,∞}([0, 1]ᵈ)` with the error `ε` has at least `c ε ^ (-d / (2 n))` weights. The weights may
depend on the function in any way. -/
theorem yarotsky_vc_lower_bound (d n : ℕ) (hn : 1 ≤ n) : ∃ c : ℝ, 0 < c ∧
    ∀ ε : ℝ, 0 < ε → ε < 1 → ∀ (N : ℕ) (A : ReLUArchitecture d N), A.Expresses n ε →
      c * ε ^ (-(d : ℝ) / (2 * n)) ≤ A.numWeights := by
  obtain ⟨c, hc, h⟩ := exists_shatters_card d n hn
  refine ⟨√(c / 12), by positivity, fun ε hε _ N A hA => ?_⟩
  obtain ⟨m, θ, x, hx, hm⟩ := h N A ε hε hA
  have hW : (1 : ℝ) ≤ A.numWeights := by
    exact_mod_cast (Nat.succ_le_succ (Nat.zero_le N)).trans A.units_le_numWeights
  have hm' : (m : ℝ) ≤ 12 * (A.numWeights : ℝ) ^ 2 := by exact_mod_cast hx.card_le
  have h1 : c * ε ^ (-(d : ℝ) / n) ≤ 12 * (A.numWeights : ℝ) ^ 2 :=
    hm.trans (max_le (by nlinarith) hm')
  have h2 : ε ^ (-(d : ℝ) / (2 * n)) = √(ε ^ (-(d : ℝ) / n)) := by
    rw [Real.sqrt_eq_rpow, ← Real.rpow_mul hε.le]
    congr 1
    ring
  rw [h2, ← Real.sqrt_mul (by positivity)]
  refine Real.sqrt_le_iff.2 ⟨by positivity, ?_⟩
  linarith

/-- A lower bound for networks of bounded depth, with one power of the depth. -/
theorem vc_lower_bound_of_depth (d n : ℕ) (hn : 1 ≤ n) (p c₁ : ℝ) (hp : 0 ≤ p) (hc₁ : 0 < c₁) :
    ∃ c₂ : ℝ, 0 < c₂ ∧ ∀ ε : ℝ, 0 < ε → ε < 1 / 2 → ∀ (N L : ℕ) (A : ReLUArchitecture d N),
      (∀ v, A.layer v < L) → (L : ℝ) + 2 ≤ c₁ * Real.log (1 / ε) ^ p → A.Expresses n ε →
        c₂ * ε ^ (-(d : ℝ) / n) * Real.log (1 / ε) ^ (-p - 1) ≤ A.numWeights := by
  obtain ⟨c, hc, h⟩ := exists_shatters_card d n hn
  have hlog2 : 0 < Real.log 2 := Real.log_pos (by norm_num)
  have hn0 : (0 : ℝ) < n := Nat.cast_pos.2 hn
  -- A bound for the logarithm of `W (L + 1)`.
  let C : ℝ := (d / n + c₁ + |Real.log c₁| / Real.log 2 + p) / Real.log 2 + 1 / Real.log 2
  have hC : 0 < C := by positivity
  let B : ℝ := 2 * c₁ * (2 * C + 4 / Real.log 2)
  have hB : 0 < B := by positivity
  refine ⟨min (Real.log 2 ^ (p + 1)) (c / (B + (1 / Real.log 2) ^ (p + 1))), by positivity,
    fun ε hε hε2 N L A hL hLp hA => ?_⟩
  obtain ⟨m, θ, x, hx, hm⟩ := h N A ε hε hA
  set ℓ := Real.log (1 / ε) with hℓ
  have hℓ2 : Real.log 2 ≤ ℓ := Real.log_le_log (by norm_num) (by
    rw [le_div_iff₀ hε]; linarith)
  have hℓ0 : 0 < ℓ := hlog2.trans_le hℓ2
  have hW : (1 : ℝ) ≤ A.numWeights := by
    exact_mod_cast (Nat.succ_le_succ (Nat.zero_le N)).trans A.units_le_numWeights
  set W : ℝ := (A.numWeights : ℝ) with hWdef
  set E := ε ^ (-(d : ℝ) / n)
  have hE : 0 < E := by positivity
  have hpow : ℓ ^ (-p - 1) = (ℓ ^ (p + 1))⁻¹ := by
    rw [← Real.rpow_neg hℓ0.le]; congr 1; ring
  have hℓp : 0 < ℓ ^ (p + 1) := by positivity
  rw [hpow, ← div_eq_mul_inv, div_le_iff₀ hℓp]
  by_cases hWE : E ≤ W
  · calc _ ≤ Real.log 2 ^ (p + 1) * E := by gcongr; exact min_le_left _ _
      _ ≤ ℓ ^ (p + 1) * W := by gcongr
      _ = _ := mul_comm _ _
  push Not at hWE
  set V : ℕ := A.numWeights * (L + 1) with hV
  have hVr : (V : ℝ) = W * (L + 1) := by rw [hV]; push_cast; rfl
  have hV1 : (1 : ℝ) ≤ V := by rw [hVr]; nlinarith [(Nat.cast_nonneg L : (0 : ℝ) ≤ L)]
  have hVle : (V : ℝ) ≤ W * (c₁ * ℓ ^ p) := by rw [hVr]; gcongr; linarith
  have hlogV : Real.log V ≤ (d / n + c₁ + |Real.log c₁| / Real.log 2 + p) * ℓ := by
    have h1 : Real.log V ≤ Real.log (E * (c₁ * ℓ ^ p)) :=
      Real.log_le_log (by linarith) (hVle.trans (by gcongr))
    rw [Real.log_mul hE.ne' (by positivity), Real.log_mul hc₁.ne' (by positivity),
      Real.log_rpow hε, Real.log_rpow hℓ0] at h1
    have h2 : Real.log ε = -ℓ := by rw [hℓ, one_div, Real.log_inv, neg_neg]
    have h3 : Real.log ℓ ≤ ℓ := (Real.log_le_sub_one_of_pos hℓ0).trans (by linarith)
    have h4 : Real.log c₁ ≤ |Real.log c₁| / Real.log 2 * ℓ := by
      calc Real.log c₁ ≤ |Real.log c₁| / Real.log 2 * Real.log 2 := by
            rw [div_mul_cancel₀ _ hlog2.ne']; exact le_abs_self _
        _ ≤ _ := by gcongr
    have h5 : p * Real.log ℓ ≤ p * ℓ := by gcongr
    have h6 : 0 ≤ c₁ * ℓ := by positivity
    rw [h2] at h1
    have h7 : -(d : ℝ) / n * -ℓ = d / n * ℓ := by ring
    rw [h7] at h1
    linarith
  have hclog : (Nat.clog 2 V : ℝ) ≤ C * ℓ := by
    have h1 : (Nat.clog 2 V : ℝ) ≤ Real.logb 2 V + 1 := by
      have := Real.natCeil_logb_natCast 2 V
      rw [← Nat.cast_two] at *
      rw [← this]
      exact (Nat.ceil_lt_add_one (Real.logb_nonneg (by norm_num) hV1)).le
    have h2 : Real.logb 2 V ≤ (d / n + c₁ + |Real.log c₁| / Real.log 2 + p) * ℓ / Real.log 2 := by
      rw [Real.logb]; gcongr
    have h3 : 1 ≤ 1 / Real.log 2 * ℓ := by
      rw [one_div, ← div_eq_inv_mul, le_div_iff₀ hlog2]; linarith
    calc _ ≤ _ := h1
      _ ≤ (d / n + c₁ + |Real.log c₁| / Real.log 2 + p) * ℓ / Real.log 2 + 1 / Real.log 2 * ℓ :=
          add_le_add h2 h3
      _ = _ := by simp only [C]; ring
  have hmB : (m : ℝ) ≤ B * (W * ℓ ^ (p + 1)) := by
    have h1 : (m : ℝ) ≤ 2 * V * (2 * Nat.clog 2 V + 4) := by
      exact_mod_cast hx.card_le_of_depth hL
    have h4 : (4 : ℝ) ≤ 4 / Real.log 2 * ℓ := by
      rw [div_mul_eq_mul_div, le_div_iff₀ hlog2]; linarith
    calc (m : ℝ) ≤ 2 * V * (2 * Nat.clog 2 V + 4) := h1
      _ ≤ 2 * (W * (c₁ * ℓ ^ p)) * (2 * (C * ℓ) + 4 / Real.log 2 * ℓ) := by gcongr
      _ = _ := by rw [Real.rpow_add_one hℓ0.ne']; simp only [B]; ring
  have h1B : (1 : ℝ) ≤ (1 / Real.log 2) ^ (p + 1) * (W * ℓ ^ (p + 1)) := by
    have h1 : 1 ≤ (1 / Real.log 2 * ℓ) ^ (p + 1) := Real.one_le_rpow (by
      rw [one_div, ← div_eq_inv_mul, le_div_iff₀ hlog2]; linarith) (by linarith)
    rw [Real.mul_rpow (by positivity) hℓ0.le] at h1
    calc (1 : ℝ) ≤ 1 * ((1 / Real.log 2) ^ (p + 1) * ℓ ^ (p + 1)) := by linarith
      _ ≤ W * ((1 / Real.log 2) ^ (p + 1) * ℓ ^ (p + 1)) := by gcongr
      _ = _ := by ring
  have hD : 0 < B + (1 / Real.log 2) ^ (p + 1) := by positivity
  have hfin : c * E ≤ (B + (1 / Real.log 2) ^ (p + 1)) * (W * ℓ ^ (p + 1)) := by
    refine hm.trans (max_le ?_ ?_)
    · have : 0 ≤ B * (W * ℓ ^ (p + 1)) := by positivity
      linarith
    · have : 0 ≤ (1 / Real.log 2) ^ (p + 1) * (W * ℓ ^ (p + 1)) := by positivity
      linarith
  calc _ ≤ c / (B + (1 / Real.log 2) ^ (p + 1)) * E := by gcongr; exact min_le_right _ _
    _ = c * E / (B + (1 / Real.log 2) ^ (p + 1)) := by ring
    _ ≤ _ := by rw [div_le_iff₀ hD]; linarith

/-- **Yarotsky (2017), Theorem 4 (b).** Let `p ≥ 0` and `c₁ > 0`. There is `c₂ > 0` such that for
every `ε ∈ (0, 1/2)` a ReLU architecture of depth at most `c₁ log(1 / ε) ^ p` that expresses every
function of the unit ball of `W^{n,∞}([0, 1]ᵈ)` with the error `ε` has at least
`c₂ ε ^ (-d / n) log(1 / ε) ^ (-2 p - 1)` weights. The depth of the source counts the input and the
output layer, so it is `L + 2` for `L` hidden layers. -/
theorem yarotsky_vc_lower_bound_of_depth (d n : ℕ) (hn : 1 ≤ n) (p c₁ : ℝ) (hp : 0 ≤ p)
    (hc₁ : 0 < c₁) :
    ∃ c₂ : ℝ, 0 < c₂ ∧ ∀ ε : ℝ, 0 < ε → ε < 1 / 2 → ∀ (N L : ℕ) (A : ReLUArchitecture d N),
      (∀ v, A.layer v < L) → (L : ℝ) + 2 ≤ c₁ * Real.log (1 / ε) ^ p → A.Expresses n ε →
        c₂ * ε ^ (-(d : ℝ) / n) * Real.log (1 / ε) ^ (-2 * p - 1) ≤ A.numWeights := by
  obtain ⟨c₂, hc₂, h⟩ := vc_lower_bound_of_depth d n hn p c₁ hp hc₁
  have hlog2 : 0 < Real.log 2 := Real.log_pos (by norm_num)
  refine ⟨c₂ * Real.log 2 ^ p, by positivity, fun ε hε hε2 N L A hL hLp hA => ?_⟩
  refine le_trans ?_ (h ε hε hε2 N L A hL hLp hA)
  have hℓ2 : Real.log 2 ≤ Real.log (1 / ε) := Real.log_le_log (by norm_num) (by
    rw [le_div_iff₀ hε]; linarith)
  have hℓ0 := hlog2.trans_le hℓ2
  have h1 : Real.log (1 / ε) ^ (-p - 1) =
      Real.log (1 / ε) ^ p * Real.log (1 / ε) ^ (-2 * p - 1) := by
    rw [← Real.rpow_add hℓ0]; congr 1; ring
  rw [h1]
  calc _ = c₂ * ε ^ (-(d : ℝ) / n) * (Real.log 2 ^ p * Real.log (1 / ε) ^ (-2 * p - 1)) := by ring
    _ ≤ _ := by gcongr
/-! ## One network for all architectures of a given size -/

/-- The architecture with one hidden unit in each of `m` layers and all possible connections. -/
def fullArchitecture (d m : ℕ) : ReLUArchitecture d m where
  layer := fun v => v
  arity := fun v => d + v
  parent := fun v => Fin.append (fun j => .inl j) fun u : Fin v => .inr ⟨u, u.2.trans v.2⟩
  layer_lt := fun v i u h => by
    refine Fin.addCases (fun j h => ?_) (fun j h => ?_) i h
    · simp at h
    · simp only [Fin.append_right, Sum.inr.injEq] at h
      rw [← h]; exact j.2
  outArity := d + m
  outParent := Fin.append (fun j => .inl j) fun u : Fin m => .inr u

lemma fullArchitecture_parent_inl {m : ℕ} (v : Fin m) (j : Fin d) :
    (fullArchitecture d m).parent v (Fin.castAdd v j) = .inl j := by
  simp only [fullArchitecture, Fin.append_left]

lemma fullArchitecture_parent_inr {m : ℕ} (v : Fin m) (u : Fin v) :
    (fullArchitecture d m).parent v (Fin.natAdd d u) = .inr ⟨u, u.2.trans v.2⟩ := by
  simp only [fullArchitecture, Fin.append_right]

lemma numWeights_fullArchitecture (d m : ℕ) :
    (fullArchitecture d m).numWeights ≤ (m + d + 1) ^ 2 := by
  have h : ∑ v : Fin m, (d + (v : ℕ) + 1) ≤ ∑ _v : Fin m, (d + m) :=
    Finset.sum_le_sum fun v _ => by have := v.2; omega
  simp only [Finset.sum_const, Finset.card_univ, Fintype.card_fin, smul_eq_mul] at h
  simp only [ReLUArchitecture.numWeights, fullArchitecture]
  nlinarith

/-- Collecting parallel connections. -/
lemma sum_collect {ι ι' T : Type*} [Fintype ι] [Fintype ι'] [DecidableEq T] {p : ι' → T}
    (hp : Function.Injective p) {q : ι → T} (hq : ∀ i, ∃ i', p i' = q i) (c : ι → ℝ) (y : T → ℝ) :
    ∑ i', (∑ i, if q i = p i' then c i else 0) * y (p i') = ∑ i, c i * y (q i) := by
  simp only [Finset.sum_mul]
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun i _ => ?_
  obtain ⟨i', hi'⟩ := hq i
  rw [Finset.sum_eq_single i']
  · simp [hi']
  · intro j _ hj
    rw [ite_eq_right fun h => hj (hp (h.symm.trans hi'.symm)), zero_mul]
  · simp

lemma injective_append_inl_inr {m k : ℕ} (h : k ≤ m) : Function.Injective
    (Fin.append (fun j => .inl j) (fun u : Fin k => .inr ⟨u, u.2.trans_le h⟩) :
      Fin (d + k) → Fin d ⊕ Fin m) := by
  intro a b
  refine Fin.addCases (fun a => ?_) (fun a => ?_) a <;>
    refine Fin.addCases (fun b => ?_) (fun b => ?_) b <;> intro h
  · simpa using h
  · simp at h
  · simp at h
  · simp only [Fin.append_right, Sum.inr.injEq, Fin.mk.injEq] at h
    rw [Fin.ext h]

/-- Every ReLU network with at most `m` hidden units is a case of the full architecture. -/
lemma exists_fullArchitecture_eval {N m : ℕ} (hN : N ≤ m) (net : ReLUNetwork d N) :
    ∃ w, (fullArchitecture d m).eval w = net.eval := by
  classical
  -- Sort the units by their layers.
  let σ := Tuple.sort net.hidden.layer
  let e : Fin N → Fin m := fun v => Fin.castLE hN (σ.symm v)
  have he : Function.Injective e := (Fin.castLE_injective hN).comp σ.symm.injective
  have hlt : ∀ u v, net.hidden.layer u < net.hidden.layer v → e u < e v := fun u v h => by
    have hm : Monotone (net.hidden.layer ∘ σ) := Tuple.monotone_sort _
    by_contra hcon
    have h1 : σ.symm v ≤ σ.symm u := not_lt.1 fun h' => hcon (by simpa [e] using h')
    have := hm h1
    simp only [Function.comp_apply, Equiv.apply_symm_apply] at this
    omega
  let q : Fin d ⊕ Fin N → Fin d ⊕ Fin m := Sum.map id e
  let w : (fullArchitecture d m).Param → ℝ := fun a => match a with
    | .inl ⟨v', some i'⟩ => if h : ∃ v, e v = v' then
        ∑ i, if q (net.hidden.parent h.choose i) = (fullArchitecture d m).parent v' i'
          then net.weight h.choose i else 0 else 0
    | .inl ⟨v', none⟩ => if h : ∃ v, e v = v' then net.bias h.choose else 0
    | .inr (some i') => ∑ i, if q (net.outParent i) = (fullArchitecture d m).outParent i'
          then net.outWeight i else 0
    | .inr none => net.outBias
  have hch : ∀ v, ∃ h : (∃ v₀, e v₀ = e v), h.choose = v := fun v =>
    ⟨⟨v, rfl⟩, he (Exists.choose_spec (⟨v, rfl⟩ : ∃ v₀, e v₀ = e v))⟩
  have hw1 : ∀ v i', w (.inl ⟨e v, some i'⟩) = ∑ i, if q (net.hidden.parent v i) =
      (fullArchitecture d m).parent (e v) i' then net.weight v i else 0 := fun v i' => by
    obtain ⟨h, hv⟩ := hch v
    simp only [w, dite_eq_left h]
    exact congrArg (fun v₁ => ∑ i, if q (net.hidden.parent v₁ i) =
      (fullArchitecture d m).parent (e v) i' then net.weight v₁ i else 0) hv
  have hw2 : ∀ v, w (.inl ⟨e v, none⟩) = net.bias v := fun v => by
    obtain ⟨h, hv⟩ := hch v
    simp only [w, dite_eq_left h, hv]
  refine ⟨w, funext fun x => ?_⟩
  let val' : Fin d ⊕ Fin m → ℝ := Sum.elim x ((fullArchitecture d m).value w x)
  have hval : ∀ v, (fullArchitecture d m).value w x (e v) = net.hidden.value x v := by
    intro v
    induction hl : net.hidden.layer v using Nat.strong_induction_on generalizing v with
    | _ k ih =>
      rw [ReLUArchitecture.value, SemialgebraicNetwork.value_eq, SemialgebraicNetwork.value_eq,
        net.gate_eq]
      change NN.relu ((∑ i', w (.inl ⟨e v, some i'⟩) *
        val' ((fullArchitecture d m).parent (e v) i')) + w (.inl ⟨e v, none⟩)) = _
      simp only [hw1, hw2]
      rw [sum_collect (p := (fullArchitecture d m).parent (e v))
        (injective_append_inl_inr (e v).2.le) (fun i => ?_)]
      · congr 2
        refine Finset.sum_congr rfl fun i _ => ?_
        congr 1
        cases hp : net.hidden.parent v i with
        | inl j => rfl
        | inr u => exact ih _ (hl ▸ net.hidden.layer_lt v i u hp) u rfl
      · cases hp : net.hidden.parent v i with
        | inl j => exact ⟨Fin.castAdd _ j, fullArchitecture_parent_inl _ j⟩
        | inr u =>
          have := hlt u v (net.hidden.layer_lt v i u hp)
          exact ⟨Fin.natAdd d ⟨e u, this⟩, fullArchitecture_parent_inr _ _⟩
  change (∑ i', w (.inr (some i')) * val' ((fullArchitecture d m).outParent i')) +
    w (.inr none) = _
  simp only [w]
  rw [sum_collect (p := (fullArchitecture d m).outParent)
    (injective_append_inl_inr le_rfl) (fun i => ?_)]
  · rw [ReLUNetwork.eval]
    congr 1
    refine Finset.sum_congr rfl fun i _ => ?_
    congr 1
    cases net.outParent i with
    | inl j => rfl
    | inr u => exact hval u
  · cases net.outParent i with
    | inl j => exact ⟨Fin.castAdd _ j, by simp [q, fullArchitecture]⟩
    | inr u => exact ⟨Fin.natAdd d (e u), by simp [q, fullArchitecture]⟩

/-! ## A single function -/

/-- One step of the construction: to `P` a multiple of a smooth function can be added such that
all networks with at most `m` hidden units have a large error at a grid point. -/
lemma exists_bad_summand (d n : ℕ) : ∃ K : ℝ, 1 ≤ K ∧ ∀ (P : (Fin d → ℝ) → ℝ) (a : ℝ) (M m : ℕ),
    0 < a → 0 < M → 12 * (m + d + 1) ^ 4 < M ^ d →
    ∃ f : (Fin d → ℝ) → ℝ, ContDiff ℝ ∞ f ∧ (∀ k ≤ n, ∀ x, ‖iteratedFDeriv ℝ k f x‖ ≤ 1) ∧
      ∀ N ≤ m, ∀ net : ReLUNetwork d N, ∃ x ∈ (openCube d : Set (Fin d → ℝ)),
        a / (2 * K * (M : ℝ) ^ n) ≤ |P x + a * f x - net.eval x| := by
  obtain ⟨K, hK1, hK⟩ := exists_gridFun d n
  refine ⟨K, hK1, fun P a M m ha hM hm => ?_⟩
  by_contra! hcon
  have hM' : (0 : ℝ) < (M : ℝ) ^ n := by positivity
  have hsh : (fullArchitecture d m).Shatters
      (fun j => P (gridPoint d M j) + a / (2 * K * (M : ℝ) ^ n)) (gridPoint d M) := by
    intro S
    obtain ⟨f, hf, hfb, hS, hS'⟩ := hK M hM S
    obtain ⟨N, hN, net, hnet⟩ := hcon f hf hfb
    obtain ⟨w, hw⟩ := exists_fullArchitecture_eval hN net
    refine ⟨w, fun j => ?_⟩
    have h1 := abs_lt.1 (hnet _ (gridPoint_mem j))
    have h2 : a * (1 / (K * (M : ℝ) ^ n)) = 2 * (a / (2 * K * (M : ℝ) ^ n)) := by field_simp
    rw [hw]
    constructor
    · intro hj
      rw [hS j hj, h2] at h1; linarith
    · intro hj
      by_contra hS0
      rw [hS' j hS0] at h1; linarith
  have h1 := hsh.card_le
  have h2 : (fullArchitecture d m).numWeights ^ 2 ≤ (m + d + 1) ^ 4 :=
    (Nat.pow_le_pow_left (numWeights_fullArchitecture d m) 2).trans_eq (by ring)
  omega

/-- **Yarotsky (2017), Theorem 5**, with a larger exponent. For `γ < d / (4 n)` there is a `Cⁿ`
function in the unit ball of `W^{n,∞}([0, 1]ᵈ)` such that for arbitrarily small `ε` every ReLU
network that approximates it with the error `ε` has more than `ε ^ (-γ)` hidden units. -/
theorem exists_hard_function (d n : ℕ) (hn : 1 ≤ n) {γ : ℝ} (hγ0 : 0 ≤ γ)
    (hγ : γ < d / (4 * n)) :
    ∃ f : (Fin d → ℝ) → ℝ, ContDiff ℝ n f ∧ f ∈ sobolevBall n d ∧
      ∀ δ > 0, ∃ ε : ℝ, 0 < ε ∧ ε < δ ∧ ∀ (N : ℕ) (net : ReLUNetwork d N),
        (∀ᵐ x ∂volume.restrict (openCube d), |f x - net.eval x| ≤ ε) → ε ^ (-γ) < N := by
  obtain ⟨K, hK1, hK⟩ := exists_bad_summand d n
  have hK0 : 0 < K := by linarith
  have hn0 : (0 : ℝ) < n := Nat.cast_pos.2 hn
  -- The grid for a given amplitude.
  let err : ℝ → ℕ → ℝ := fun a M => a / (8 * K * (M : ℝ) ^ n)
  have hgrid : ∀ a : ℝ, 0 < a → ∃ M : ℕ, 0 < M ∧ 12 * (⌊err a M ^ (-γ)⌋₊ + d + 1) ^ 4 < M ^ d := by
    intro a ha
    set C : ℝ := (a / (8 * K)) ^ (-γ) with hC
    have hC0 : 0 < C := by positivity
    set D : ℝ := C + d + 1 with hD
    have hD0 : 0 < D := by positivity
    have hexp : 0 < (d : ℝ) - 4 * (n * γ) := by
      rw [lt_div_iff₀ (by positivity)] at hγ; linarith
    have hlim := (tendsto_rpow_atTop hexp).comp tendsto_natCast_atTop_atTop
    obtain ⟨M, hM1, hM2⟩ := ((hlim.eventually (Filter.eventually_gt_atTop (12 * D ^ 4))).and
      (Filter.eventually_ge_atTop 1)).exists
    refine ⟨M, hM2, ?_⟩
    have hMr : (1 : ℝ) ≤ M := by exact_mod_cast hM2
    have hM0 : (0 : ℝ) < M := by linarith
    have he : err a M ^ (-γ) = C * (M : ℝ) ^ (n * γ) := by
      simp only [err]
      rw [← div_div, Real.div_rpow (by positivity) (by positivity), ← Real.rpow_natCast,
        ← Real.rpow_mul hM0.le, mul_neg, Real.rpow_neg hM0.le, div_inv_eq_mul]
    have hM3 : 1 ≤ (M : ℝ) ^ (n * γ) := Real.one_le_rpow hMr (by positivity)
    have h1 : ((⌊err a M ^ (-γ)⌋₊ : ℝ) + d + 1) ≤ D * (M : ℝ) ^ (n * γ) := by
      have h2 := Nat.floor_le (a := err a M ^ (-γ)) (by rw [he]; positivity)
      rw [he] at h2 ⊢
      have h3 : ((d : ℝ) + 1) * 1 ≤ (d + 1) * (M : ℝ) ^ (n * γ) := by gcongr
      rw [hD]; linarith
    have h4 : (12 : ℝ) * ((⌊err a M ^ (-γ)⌋₊ : ℝ) + d + 1) ^ 4 < (M : ℝ) ^ d := by
      calc _ ≤ 12 * (D * (M : ℝ) ^ (n * γ)) ^ 4 := by gcongr
        _ = 12 * D ^ 4 * (M : ℝ) ^ (4 * (n * γ)) := by
          rw [mul_pow, ← Real.rpow_natCast ((M : ℝ) ^ (n * γ)), ← Real.rpow_mul hM0.le]
          push_cast
          rw [mul_comm (n * γ) 4]; ring
        _ < (M : ℝ) ^ ((d : ℝ) - 4 * (n * γ)) * (M : ℝ) ^ (4 * (n * γ)) := by
          gcongr; exact hM1
        _ = (M : ℝ) ^ d := by rw [← Real.rpow_add hM0, sub_add_cancel, Real.rpow_natCast]
    exact_mod_cast h4
  choose! G hG0 hG using hgrid
  let a : ℕ → ℝ := fun k => Nat.rec (1 / 2) (fun _ a => err a (G a) / 2) k
  have ha0 : ∀ k, 0 < a k := fun k => by
    induction k with
    | zero => norm_num [a]
    | succ k ih =>
      have := hG0 _ ih
      change 0 < err (a k) (G (a k)) / 2
      simp only [err]; positivity
  have hsucc : ∀ k, a (k + 1) = err (a k) (G (a k)) / 2 := fun k => rfl
  have herr : ∀ k, err (a k) (G (a k)) ≤ a k := fun k => by
    have h1 : (1 : ℝ) ≤ (G (a k) : ℝ) ^ n := one_le_pow₀ (by exact_mod_cast hG0 _ (ha0 k))
    refine div_le_self (ha0 k).le (by nlinarith)
  have hhalf : ∀ k, a (k + 1) ≤ a k / 2 := fun k => by rw [hsucc]; linarith [herr k]
  have hgeom : ∀ k i, a (k + i) ≤ a k * (1 / 2) ^ i := fun k i => by
    induction i with
    | zero => simp
    | succ i ih => rw [← add_assoc, pow_succ]; linarith [hhalf (k + i)]
  -- The summands.
  let next : ((Fin d → ℝ) → ℝ) → ℕ → (Fin d → ℝ) → ℝ := fun P k =>
    (hK P (a k) (G (a k)) ⌊err (a k) (G (a k)) ^ (-γ)⌋₊ (ha0 k) (hG0 _ (ha0 k))
      (hG _ (ha0 k))).choose
  have hnext := fun P k => (hK P (a k) (G (a k)) ⌊err (a k) (G (a k)) ^ (-γ)⌋₊ (ha0 k)
    (hG0 _ (ha0 k)) (hG _ (ha0 k))).choose_spec
  let P : ℕ → (Fin d → ℝ) → ℝ := fun k =>
    Nat.rec (fun _ => 0) (fun k P x => P x + a k * next P k x) k
  let g : ℕ → (Fin d → ℝ) → ℝ := fun k => next (P k) k
  have hP : ∀ k x, P k x = ∑ i ∈ Finset.range k, a i * g i x := fun k x => by
    induction k with
    | zero => rfl
    | succ k ih => rw [Finset.sum_range_succ, ← ih]
  have hgs : ∀ k, ContDiff ℝ ∞ (g k) := fun k => (hnext (P k) k).1
  have hgb : ∀ k, ∀ m ≤ n, ∀ x, ‖iteratedFDeriv ℝ m (g k) x‖ ≤ 1 := fun k => (hnext (P k) k).2.1
  have hbad : ∀ k, ∀ N ≤ ⌊err (a k) (G (a k)) ^ (-γ)⌋₊, ∀ net : ReLUNetwork d N,
      ∃ x ∈ (openCube d : Set (Fin d → ℝ)),
        a k / (2 * K * (G (a k) : ℝ) ^ n) ≤ |P (k + 1) x - net.eval x| := fun k =>
    (hnext (P k) k).2.2
  have hg1 : ∀ k x, |g k x| ≤ 1 := fun k x => by simpa using hgb k 0 (Nat.zero_le _) x
  have hsum : ∀ k, HasSum (fun i => a k * (1 / 2 : ℝ) ^ i) (2 * a k) := fun k => by
    simpa [mul_comm] using hasSum_geometric_two.mul_left (a k)
  have hsa : ∀ k, Summable fun i => a (k + i) := fun k =>
    Summable.of_nonneg_of_le (fun i => (ha0 _).le) (hgeom k) (hsum k).summable
  have hta : ∀ k, ∑' i, a (k + i) ≤ 2 * a k := fun k =>
    ((hsa k).tsum_le_tsum (hgeom k) (hsum k).summable).trans (hsum k).tsum_eq.le
  have hsa0 : Summable a := by simpa using hsa 0
  have hta0 : ∑' i, a i ≤ 1 := by simpa [a] using hta 0
  let F : ℕ → (Fin d → ℝ) → ℝ := fun k x => a k * g k x
  have hF : ∀ k, ContDiff ℝ n (F k) := fun k =>
    contDiff_const.mul ((hgs k).of_le (by exact_mod_cast le_top))
  have hFb : ∀ (m k : ℕ) (x : Fin d → ℝ), m ≤ n → ‖iteratedFDeriv ℝ m (F k) x‖ ≤ a k := by
    intro m k x hm
    have h1 : iteratedFDeriv ℝ m (F k) x = a k • iteratedFDeriv ℝ m (g k) x :=
      iteratedFDeriv_const_smul_apply (a := a k)
        ((hgs k).of_le (by exact_mod_cast le_top)).contDiffAt
    rw [h1, norm_smul, Real.norm_of_nonneg (ha0 k).le]
    exact mul_le_of_le_one_right (ha0 k).le (hgb k m hm x)
  have hfs : ContDiff ℝ n fun x => ∑' k, F k x :=
    contDiff_tsum hF (v := fun _ => a) (fun _ _ => hsa0) fun m k x hm =>
      hFb m k x (by exact_mod_cast hm)
  have hfd : ∀ m ≤ n, ∀ x, ‖iteratedFDeriv ℝ m (fun x => ∑' k, F k x) x‖ ≤ 1 := by
    intro m hm x
    rw [iteratedFDeriv_tsum_apply hF (v := fun _ => a) (fun _ _ => hsa0)
      (fun m k x hm => hFb m k x (by exact_mod_cast hm)) (by exact_mod_cast hm)]
    exact (tsum_of_norm_bounded hsa0.hasSum fun k => hFb m k x hm).trans hta0
  refine ⟨fun x => ∑' k, F k x, hfs, mem_sobolevBall_of_contDiff hfs hfd, fun δ hδ => ?_⟩
  obtain ⟨k, hk⟩ : ∃ k, a k < δ := by
    have := hsa0.tendsto_atTop_zero
    exact (this.eventually (gt_mem_nhds hδ)).exists
  have hε0 : 0 < err (a k) (G (a k)) := by have := ha0 (k + 1); rw [hsucc] at this; linarith
  refine ⟨err (a k) (G (a k)), hε0, (herr k).trans_lt hk, fun N net hnet => ?_⟩
  by_contra hN
  obtain ⟨x, hx, hx2⟩ := hbad k N (Nat.le_floor (not_lt.1 hN)) net
  have hcn : Continuous net.eval := by
    obtain ⟨w, hw⟩ := exists_fullArchitecture_eval le_rfl net
    rw [← hw]; exact ReLUArchitecture.continuous_eval _ w
  have h1 : |(∑' i, F i x) - net.eval x| ≤ err (a k) (G (a k)) :=
    le_of_ae_openCube (hfs.continuous.sub hcn) hnet hx
  have hFs : Summable fun i => F i x := Summable.of_norm_bounded hsa0 fun i => by
    simpa using hFb 0 i x (Nat.zero_le _)
  have h2 : |(∑' i, F i x) - P (k + 1) x| ≤ err (a k) (G (a k)) := by
    rw [show P (k + 1) x = _ from hP (k + 1) x, ← hFs.sum_add_tsum_nat_add (k + 1),
      add_sub_cancel_left]
    have h3 : ∀ i, ‖F (i + (k + 1)) x‖ ≤ a (k + 1 + i) := fun i => by
      rw [add_comm (k + 1) i]; simpa using hFb 0 (i + (k + 1)) x (Nat.zero_le _)
    calc _ ≤ ∑' i, a (k + 1 + i) := tsum_of_norm_bounded (hsa (k + 1)).hasSum h3
      _ ≤ 2 * a (k + 1) := hta _
      _ = _ := by rw [hsucc]; ring
  have h4 : a k / (2 * K * (G (a k) : ℝ) ^ n) = 4 * err (a k) (G (a k)) := by
    simp only [err]; ring
  rw [h4] at hx2
  have h5 : |P (k + 1) x - net.eval x| ≤ |(∑' i, F i x) - P (k + 1) x| +
      |(∑' i, F i x) - net.eval x| := by
    rw [abs_sub_comm _ (P (k + 1) x)]; exact abs_sub_le _ _ _
  linarith

/-- **Yarotsky (2017), Theorem 5.** There is a function in `W^{n,∞}([0, 1]ᵈ)` for which the number
of hidden units needed for the error `ε` is not `o(ε ^ (-d / (9 n)))`. -/
theorem yarotsky_hard_function (d n : ℕ) (hd : 1 ≤ d) (hn : 1 ≤ n) :
    ∃ f ∈ sobolevBall n d, ∀ δ > 0, ∃ ε : ℝ, 0 < ε ∧ ε < δ ∧ ∀ (N : ℕ) (net : ReLUNetwork d N),
      (∀ᵐ x ∂volume.restrict (openCube d), |f x - net.eval x| ≤ ε) →
        ε ^ (-(d : ℝ) / (9 * n)) < N := by
  have hd0 : (0 : ℝ) < d := Nat.cast_pos.2 hd
  have hn0 : (0 : ℝ) < n := Nat.cast_pos.2 hn
  obtain ⟨f, -, hf, h⟩ := exists_hard_function d n hn (γ := d / (9 * n)) (by positivity)
    (by gcongr; norm_num)
  exact ⟨f, hf, by simpa only [neg_div] using h⟩

end RigorousNN.FNN
