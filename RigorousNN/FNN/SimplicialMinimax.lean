/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
import RigorousNN.FNN.SimplicialApproximation
import RigorousNN.FNN.PerfectSpline
import RigorousNN.FNN.EuclideanCurvature

/-!
# Exact optimal recovery from a rectangular grid for bounded curvature

Coordinatewise signs of perfect splines can be chosen to align at any query.
The resulting pair of targets has identical admissible observations at every
node. Its separation matches the query-dependent ReLU interpolation guarantee.
-/

namespace RigorousNN.FNN.SimplicialGrid
noncomputable section
open Set
open scoped BigOperators NNReal

private def splineSum {k : ℕ} (m : Fin k → ℕ) (a : Fin k → ℝ) (y : Fin k → ℝ) : ℝ :=
  ∑ i, a i * alternatingSpline (1 / (m i : ℝ)) (y i)

private theorem splineSum_remainder {k : ℕ} (m : Fin k → ℕ) (a : Fin k → ℝ) (c : ℝ) :
    DiagonalRemainder Set.univ (fun i => |a i|) (fun y => splineSum m a y + c) := by
  intro x _
  let L : (Fin k → ℝ) →ₗ[ℝ] ℝ := ∑ i,
    (a i * alternatingSlope (1 / (m i : ℝ)) (x i)) • LinearMap.proj i
  refine ⟨L, fun y _ => ?_⟩
  have hid : splineSum m a y + c - (splineSum m a x + c) - L (y-x) =
      ∑ i, a i * (alternatingSpline (1/(m i:ℝ)) (y i) - alternatingSpline (1/(m i:ℝ)) (x i)
        - alternatingSlope (1/(m i:ℝ)) (x i)*(y i-x i)) := by
    simp only [splineSum, L, LinearMap.sum_apply, LinearMap.smul_apply, LinearMap.proj_apply,
      Pi.sub_apply, smul_eq_mul, add_sub_add_right_eq_sub, ← Finset.sum_sub_distrib]
    apply Finset.sum_congr rfl
    intro i _
    ring
  rw [hid, Finset.sum_div]
  apply (Finset.abs_sum_le_sum_abs _ _).trans
  apply Finset.sum_le_sum
  intro i _
  rw [abs_mul, mul_div_assoc]
  exact mul_le_mul_of_nonneg_left (alternatingSpline_tangent _ _ _) (abs_nonneg _)

private theorem splineSum_euclidean {k : ℕ} (m : Fin k → ℕ) (a : Fin k → ℝ) (c : ℝ) (M : ℝ≥0)
    (ha : ∀ i, |a i| ≤ M) : EuclideanSmoothOn Set.univ M (fun y => splineSum m a y + c) := by
  let g (x : Fin k → ℝ) (i : Fin k) := a i * alternatingSlope (1 / (m i:ℝ)) (x i)
  refine ⟨g, fun x _ => ?_, fun x _ y _ => ?_⟩
  · apply HasFDerivAt.hasFDerivWithinAt
    apply HasFDerivAt.add_const
    unfold splineSum gradientForm
    apply HasFDerivAt.fun_sum
    intro i _
    have hp := (alternatingSpline_deriv (1 / (m i:ℝ)) (x i)).comp_hasFDerivAt x
      (hasFDerivAt_apply (𝕜 := ℝ) i x)
    simpa [g, smul_smul, Function.comp_def, Pi.smul_def] using hp.const_smul (a i)
  · rw [Finset.mul_sum]
    apply Finset.sum_le_sum
    intro i _
    have h := (alternatingSlope_lipschitz (1/(m i:ℝ))).dist_le_mul (y i) (x i)
    simp only [Real.dist_eq, NNReal.coe_one, one_mul] at h
    have h' := mul_le_mul (ha i) h (abs_nonneg _) M.2
    have hs := (sq_le_sq₀ (mul_nonneg (abs_nonneg _) (abs_nonneg _))
      (mul_nonneg M.2 (abs_nonneg _))).mpr h'
    simpa [g, ← mul_sub, mul_pow, sq_abs] using hs

private theorem splineSum_zero {k : ℕ} {m : Fin k → ℕ} (hm : ∀ i, 0 < m i)
    (a : Fin k → ℝ) (z : Nodes k m) : splineSum m a (node z) = 0 := by
  apply Finset.sum_eq_zero
  intro i _
  have h := alternatingSpline_zero (by positivity [hm i] : 0 < 1/(m i:ℝ)) (z i).val
  simpa [node, div_eq_mul_inv] using congrArg (a i * ·) h

/-- A smooth, signed sum of univariate splines vanishes at every node and
achieves the full curvature error at the prescribed query, even between
unequally spaced coordinate grids. -/
private theorem aligned_splines {k : ℕ} {m : Fin k → ℕ} (hm : ∀ i, 0 < m i)
    (K : Fin k → ℝ) (hK : ∀ i, 0 ≤ K i) {x : Fin k → ℝ} (hx : x ∈ CubeRecovery.cube k) :
    ∃ a : Fin k → ℝ, (∀ i, |a i| = K i) ∧ splineSum m a x = varianceError m K x := by
  let z (i : Fin k) := alternatingSpline (1/(m i:ℝ)) (x i)
  let a (i : Fin k) := if 0 ≤ z i then K i else -K i
  refine ⟨a, fun i => by dsimp [a]; split <;> simp [abs_of_nonneg (hK i)], ?_⟩
  have habs (i) : a i * z i = K i * |z i| := by
    dsimp [a]
    split_ifs with h
    · rw [abs_of_nonneg h]
    · rw [abs_of_neg (lt_of_not_ge h)]
      ring
  unfold varianceError
  rw [Finset.sum_div]
  apply Finset.sum_congr rfl
  intro i _
  let p := meshCoordinates m x i
  let j := ⌊p⌋₊
  let t : ℝ := p-j
  have hm' : (0:ℝ) < m i := by exact_mod_cast hm i
  have hp : 0 ≤ p := mul_nonneg hm'.le (hx.1 i)
  have ht : t ∈ Icc 0 1 := ⟨sub_nonneg.mpr (Nat.floor_le hp), by
    dsimp [t, j]; linarith [Nat.lt_floor_add_one p]⟩
  have hgap := alternatingSpline_cell_abs (div_pos one_pos hm') j ht
  have he : ((j:ℝ)+t)*(1/(m i:ℝ)) = x i := by
    dsimp [t, p, meshCoordinates]
    field_simp
    ring
  rw [he] at hgap
  change a i * z i = K i * (t*(1-t)/(m i:ℝ)^2)/2
  rw [habs, show |z i| = _ from hgap]
  ring

/-- No decoder for the nodal labels can beat the cellwise error formula.
At every specified query, the adversary uses the same zero observation table
and globally controlled curvature; the observation noise bound is attained. -/
theorem fixed_grid_pointwise_lower {k : ℕ} {m : Fin k → ℕ} (hm : ∀ i, 0 < m i)
    (K : Fin k → ℝ) (hK : ∀ i, 0 ≤ K i) {η : ℝ} (hη : 0 ≤ η)
    (predict : (Nodes k m → ℝ) → (Fin k → ℝ) → ℝ) {x : Fin k → ℝ}
    (hx : x ∈ CubeRecovery.cube k) :
    ∃ f : (Fin k → ℝ) → ℝ, DiagonalRemainder Set.univ K f ∧
      (∀ M : ℝ≥0, (∀ i, K i ≤ M) → EuclideanSmoothOn Set.univ M f) ∧
      (∀ z : Nodes k m, |f (node z)| ≤ η) ∧
      η + varianceError m K x ≤ |predict 0 x - f x| := by
  obtain ⟨a, ha, hfit⟩ := aligned_splines hm K hK hx
  by_cases hp : predict 0 x ≤ 0
  · refine ⟨fun z => splineSum m a z + η, ?_, ?_, fun z => ?_, ?_⟩
    · simpa only [ha] using splineSum_remainder m a η
    · exact fun M hM => splineSum_euclidean m a η M (fun i => (ha i).trans_le (hM i))
    · simp [splineSum_zero hm, abs_of_nonneg hη]
    · dsimp only
      rw [hfit]
      linarith [neg_le_abs (predict 0 x - (varianceError m K x + η))]
  · have hneg (z) : splineSum m (fun i => -a i) z = -splineSum m a z := by
      simp [splineSum, Finset.sum_neg_distrib]
    refine ⟨fun z => splineSum m (fun i => -a i) z - η, ?_, ?_, fun z => ?_, ?_⟩
    · simpa only [abs_neg, ha, ← sub_eq_add_neg] using splineSum_remainder m (fun i => -a i) (-η)
    · intro M hM
      simpa only [← sub_eq_add_neg] using splineSum_euclidean m (fun i => -a i) (-η) M
        (fun i => by simpa only [abs_neg, ha] using hM i)
    · simp [splineSum_zero hm, abs_of_nonneg hη]
    · dsimp only
      rw [hneg, hfit]
      linarith [le_abs_self (predict 0 x - (-varianceError m K x - η))]

/-- A first-cell midpoint simultaneously saturates every coordinate variance. -/
theorem midpoint_variance {k : ℕ} {m : Fin k → ℕ} (hm : ∀ i, 0 < m i) (K : Fin k → ℝ) :
    varianceError m K (fun i => 1/(2*(m i:ℝ))) = (∑ i, K i / (m i:ℝ)^2) / 8 := by
  unfold varianceError
  have he (i) : meshCoordinates m (fun j => 1/(2*(m j:ℝ))) i = 1/2 := by
    dsimp [meshCoordinates]
    field_simp [(Nat.cast_pos.mpr (hm i)).ne']
  simp only [he, show ⌊(1/2:ℝ)⌋₊ = 0 by norm_num, Nat.cast_zero, sub_zero]
  rw [Finset.sum_div, Finset.sum_div]
  apply Finset.sum_congr rfl
  intro i _
  ring

/-- The sharp worst-case uniform accuracy of the fixed-grid data, against all
estimators. The corresponding upper bound is attained by the fixed ReLU
feature extractor with the observed values as its output weights. -/
theorem fixed_grid_uniform_lower {k : ℕ} {m : Fin k → ℕ} (hm : ∀ i, 0 < m i)
    (K : Fin k → ℝ) (hK : ∀ i, 0 ≤ K i) {η : ℝ} (hη : 0 ≤ η)
    (predict : (Nodes k m → ℝ) → (Fin k → ℝ) → ℝ) :
    ∃ (f : (Fin k → ℝ) → ℝ) (x : Fin k → ℝ), x ∈ CubeRecovery.cube k ∧
      DiagonalRemainder Set.univ K f ∧
      (∀ M : ℝ≥0, (∀ i, K i ≤ M) → EuclideanSmoothOn Set.univ M f) ∧
      (∀ z : Nodes k m, |f (node z)| ≤ η) ∧
      η + (∑ i, K i / (m i:ℝ)^2) / 8 ≤ |predict 0 x - f x| := by
  let x (i : Fin k) : ℝ := 1/(2*(m i:ℝ))
  have hx : x ∈ CubeRecovery.cube k := by
    constructor
    · intro i; exact one_div_nonneg.mpr (by positivity)
    · intro i
      change 1/(2*(m i:ℝ)) ≤ 1
      have h₁ : (1:ℝ) ≤ m i := by exact_mod_cast hm i
      exact (div_le_one (by positivity)).mpr (by linarith)
  obtain ⟨f, hf, hreg, hzero, hgap⟩ := fixed_grid_pointwise_lower hm K hK hη predict hx
  exact ⟨f, x, hx, hf, hreg, hzero, by simpa only [x, midpoint_variance hm] using hgap⟩


/-- Exact pointwise and uniform minimax for the conventional Euclidean
Lipschitz-gradient class, with one common ReLU feature extractor. -/
theorem euclidean_grid_minimax {k : ℕ} {m : Fin k → ℕ} (hm : ∀ i, 0 < m i)
    (K : ℝ≥0) {η : ℝ} (hη : 0 ≤ η) :
    (∀ v : Nodes k m → ℝ, ∃ p : IndexedMLP k 1 (Nat.clog 2 (k+1)+1),
      p.hiddenUnits ≤ 12*(k+1)*(∏ i, (m i+1)) ∧
      ∀ f, EuclideanSmoothOn (CubeRecovery.cube k) K f → (∀ z, |v z - f (node z)| ≤ η) →
      ∀ x ∈ CubeRecovery.cube k,
        |p.eval relu x 0 - f x| ≤ η + varianceError m (fun _ => (K:ℝ)) x) ∧
    (∀ (predict : (Nodes k m → ℝ) → (Fin k → ℝ) → ℝ) (x : Fin k → ℝ),
      x ∈ CubeRecovery.cube k → ∃ f : (Fin k → ℝ) → ℝ, EuclideanSmoothOn Set.univ K f ∧
      (∀ z : Nodes k m, |f (node z)| ≤ η) ∧
      η + varianceError m (fun _ => (K:ℝ)) x ≤ |predict 0 x - f x|) := by
  constructor
  · intro v
    let E : AffineParams k k := AffineParams.fromLinear LinearMap.id
    obtain ⟨P, hs, hdec⟩ := fixed_simplicial_decoder m E
    obtain ⟨A, _, hA⟩ := hdec v
    obtain ⟨p, hp, hP⟩ := P.exists_readout A
    refine ⟨p, hp.trans_le hs, fun f hf hv x hx => ?_⟩
    have hI : E.eval x = x := by simp [E, AffineParams.eval_fromLinear]
    rw [hP, hA, hI]
    exact nodal_error hm (hf.diagonalRemainder (convex_Icc 0 1)) v hv hx
  · intro predict x hx
    obtain ⟨f, _, hf, hz, hgap⟩ := fixed_grid_pointwise_lower hm (fun _ => (K:ℝ))
      (fun _ => K.2) hη predict hx
    exact ⟨f, hf K (fun _ => le_rfl), hz, hgap⟩

end
end RigorousNN.FNN.SimplicialGrid
