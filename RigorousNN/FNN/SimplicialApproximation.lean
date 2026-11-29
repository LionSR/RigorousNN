/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
import RigorousNN.FNN.IntrinsicCubeRecovery
import RigorousNN.FNN.SimplicialFeatures
import RigorousNN.FNN.DirectionalTaylor

/-!
# Quantitative, resolution-independent-depth interpolation

The same multivariate ReLU features interpolate all possible grid labels.
They reproduce affine maps exactly. Coordinatewise variances give sharp
second-order constants on anisotropic meshes, and uniform label noise is
preserved at its original scale.
-/

namespace RigorousNN.FNN.SimplicialGrid
noncomputable section
open Set
open scoped BigOperators

/-- Interpolation of the scalar nodal data. -/
def interpolate {k : ℕ} (m : Fin k → ℕ) (v : Nodes k m → ℝ) (x : Fin k → ℝ) : ℝ :=
  ∑ z, hat z (meshCoordinates m x) * v z

private theorem mesh_mem {k : ℕ} (m : Fin k → ℕ) {x : Fin k → ℝ} (hx : x ∈ CubeRecovery.cube k)
    (i : Fin k) : 0 ≤ meshCoordinates m x i ∧ meshCoordinates m x i ≤ m i := by
  exact ⟨mul_nonneg (Nat.cast_nonneg _) (hx.1 i),
    by simpa [meshCoordinates] using mul_le_mul_of_nonneg_left (hx.2 i) (Nat.cast_nonneg (m i))⟩

theorem node_mem {k : ℕ} {m : Fin k → ℕ} (hm : ∀ i, 0 < m i) (z : Nodes k m) :
    node z ∈ CubeRecovery.cube k := by
  constructor
  · exact fun i => div_nonneg (Nat.cast_nonneg _) (Nat.cast_nonneg _)
  · intro i
    exact (div_le_one (by exact_mod_cast hm i : (0:ℝ) < m i)).mpr
      (by exact_mod_cast Nat.le_of_lt_succ (z i).isLt)

private theorem node_mean {k : ℕ} {m : Fin k → ℕ} (hm : ∀ i, 0 < m i)
    {x : Fin k → ℝ} (hx : x ∈ CubeRecovery.cube k) (i : Fin k) :
    ∑ z : Nodes k m, hat z (meshCoordinates m x) * node z i = x i := by
  simp only [node, mul_div_assoc', ← Finset.sum_div, hat_barycenter (mesh_mem m hx)]
  simp [meshCoordinates, (Nat.cast_pos.mpr (hm i)).ne']

private theorem centered_sum {k : ℕ} {m : Fin k → ℕ} (hm : ∀ i, 0 < m i)
    {x : Fin k → ℝ} (hx : x ∈ CubeRecovery.cube k) :
    ∑ z : Nodes k m, hat z (meshCoordinates m x) • (node z - x) = 0 := by
  funext i
  simp only [Finset.sum_apply, Pi.smul_apply, Pi.sub_apply, smul_eq_mul, mul_sub,
    Finset.sum_sub_distrib, node_mean hm hx, ← Finset.sum_mul, hat_sum (mesh_mem m hx), one_mul,
    sub_self, Pi.zero_apply]

/-- A coordinate variance after rescaling the mesh to the physical unit box. -/
theorem node_variance {k : ℕ} {m : Fin k → ℕ} (hm : ∀ i, 0 < m i)
    {x : Fin k → ℝ} (hx : x ∈ CubeRecovery.cube k) (i : Fin k) :
    ∑ z : Nodes k m, hat z (meshCoordinates m x) * (node z i - x i)^2 =
      let t : ℝ := meshCoordinates m x i - ⌊meshCoordinates m x i⌋₊
      t * (1-t) / (m i:ℝ)^2 := by
  have he (z : Nodes k m) : node z i - x i = ((z i).val - meshCoordinates m x i)/(m i:ℝ) := by
    dsimp [node, meshCoordinates]
    field_simp [(Nat.cast_pos.mpr (hm i)).ne']
  simp only [he, div_pow, mul_div_assoc', ← Finset.sum_div, hat_variance (mesh_mem m hx)]

/-- Cell-dependent error term; the fractional position in each mesh interval
controls the corresponding interpolation uncertainty. -/
def varianceError {k : ℕ} (m : Fin k → ℕ) (K : Fin k → ℝ) (x : Fin k → ℝ) : ℝ :=
  (∑ i, let t : ℝ := meshCoordinates m x i - ⌊meshCoordinates m x i⌋₊
        K i * (t * (1-t) / (m i:ℝ)^2)) / 2

theorem varianceError_le {k : ℕ} (m : Fin k → ℕ) (K : Fin k → ℝ) (hK : ∀ i, 0 ≤ K i)
    (x : Fin k → ℝ) : varianceError m K x ≤ (∑ i, K i / (m i:ℝ)^2) / 8 := by
  have h (t : ℝ) : t*(1-t) ≤ 1/4 := by nlinarith [sq_nonneg (t-1/2)]
  have he (i : Fin k) : K i *
      ((meshCoordinates m x i - ⌊meshCoordinates m x i⌋₊) *
      (1-(meshCoordinates m x i - ⌊meshCoordinates m x i⌋₊)) / (m i:ℝ)^2) ≤
      (K i / (m i:ℝ)^2) / 4 := by
    calc _ ≤ K i * ((1/4)/(m i:ℝ)^2) :=
              mul_le_mul_of_nonneg_left (div_le_div_of_nonneg_right (h _) (sq_nonneg _)) (hK i)
         _ = _ := by ring
  have hs := Finset.sum_le_sum (fun i (_ : i ∈ Finset.univ) => he i)
  rw [← Finset.sum_div] at hs
  unfold varianceError
  linarith

/-- Pointwise second-order error with noise, keeping the location of the query
inside each grid cell. This also implies exact reproduction when the curvature
is zero, for arbitrarily large slopes or intercepts. -/
theorem nodal_error {k : ℕ} {m : Fin k → ℕ} (hm : ∀ i, 0 < m i)
    {K : Fin k → ℝ} {f : (Fin k → ℝ) → ℝ} (hf : DiagonalRemainder (CubeRecovery.cube k) K f)
    (v : Nodes k m → ℝ) {η : ℝ} (hv : ∀ z, |v z - f (node z)| ≤ η)
    {x : Fin k → ℝ} (hx : x ∈ CubeRecovery.cube k) :
    |interpolate m v x - f x| ≤ η + varianceError m K x := by
  let w (z : Nodes k m) := hat z (meshCoordinates m x)
  have hw : ∑ z, w z = 1 := hat_sum (mesh_mem m hx)
  obtain ⟨L, hL⟩ := hf x hx
  have hc : ∑ z, w z * L (node z-x) = 0 := by
    have := congrArg L (centered_sum hm hx)
    simpa [w, map_sum, map_smul] using this
  have hsingle (z : Nodes k m) :
      |v z - f x - L (node z-x)| ≤ η + (∑ i, K i*(node z i-x i)^2) / 2 := by
    rw [show v z - f x - L (node z-x) = (v z - f (node z)) + (f (node z)-f x-L (node z-x)) by ring]
    exact (abs_add_le _ _).trans (add_le_add (hv z) (hL _ (node_mem hm z)))
  have hid : interpolate m v x - f x = ∑ z, w z * (v z - f x - L (node z-x)) := by
    simp only [mul_sub, Finset.sum_sub_distrib, hc, sub_zero, ← Finset.sum_mul, hw, one_mul]
    rfl
  rw [hid]
  apply (Finset.abs_sum_le_sum_abs _ _).trans
  calc _ ≤ ∑ z, w z * (η + (∑ i, K i*(node z i-x i)^2) / 2) := by
         apply Finset.sum_le_sum
         intro z _
         rw [abs_mul, abs_of_nonneg (hat_nonneg z _)]
         exact mul_le_mul_of_nonneg_left (hsingle z) (hat_nonneg z _)
       _ = η + varianceError m K x := by
         simp only [mul_add, Finset.sum_add_distrib, ← Finset.sum_mul, hw, one_mul,
           mul_div_assoc', ← Finset.sum_div, Finset.mul_sum]
         rw [Finset.sum_comm]
         unfold varianceError
         congr 2
         apply Finset.sum_congr rfl
         intro i _
         calc ∑ z, w z * (K i * (node z i-x i)^2) =
                K i * ∑ z, w z * (node z i-x i)^2 := by
                  rw [Finset.mul_sum]
                  apply Finset.sum_congr rfl
                  intro z _
                  ring
              _ = _ := by rw [show (∑ z, w z * (node z i-x i)^2) = _ from node_variance hm hx i]

/-- For fixed features and mesh, the hidden layers realize all shape functions
independently of the table. Every choice of scalar nodal values is a linear
readout of this same extractor. -/
theorem fixed_simplicial_decoder {d k : ℕ} (m : Fin k → ℕ) (E : AffineParams d k) :
    ∃ P : IndexedMLP d (∏ i, (m i+1)) (Nat.clog 2 (k+1)+1),
      P.hiddenUnits ≤ 12*(k+1)*(∏ i, (m i+1)) ∧
      ∀ v : Nodes k m → ℝ, ∃ A : AffineParams (∏ i, (m i+1)) 1,
        (∀ i, A.biases i = 0) ∧ ∀ x, A.eval (P.eval relu x) 0 = interpolate m v (E.eval x) := by
  classical
  obtain ⟨idx, P, hP, hs⟩ := fixed_simplicial_features m E
  refine ⟨P, hP, fun v => ?_⟩
  let A : AffineParams (∏ i, (m i+1)) 1 := ⟨fun _ i => v (idx.symm i), 0⟩
  refine ⟨A, fun _ => rfl, fun x => ?_⟩
  rw [AffineParams.eval_eq A]
  simp only [A, Pi.zero_apply, add_zero, interpolate]
  rw [← idx.sum_comp]
  simp [hs, mul_comm]

/-- Ordinary ReLU approximation on an anisotropic grid in known affine
features. Depth is independent of the resolutions and hidden size is linear
in the number of grid points times the feature dimension. -/
theorem smooth_simplicial_uat {d k : ℕ} {m : Fin k → ℕ} (hm : ∀ i, 0 < m i)
    (E : AffineParams d k) (v : Nodes k m → ℝ) :
    ∃ p : IndexedMLP d 1 (Nat.clog 2 (k+1)+1), p.hiddenUnits ≤ 12*(k+1)*(∏ i, (m i+1)) ∧
      ∀ K : Fin k → ℝ, (∀ i, 0 ≤ K i) → ∀ f, DiagonalRemainder (CubeRecovery.cube k) K f →
      ∀ η, (∀ z, |v z - f (node z)| ≤ η) → ∀ x, E.eval x ∈ CubeRecovery.cube k →
      |p.eval relu x 0 - f (E.eval x)| ≤ η + (∑ i, K i / (m i:ℝ)^2) / 8 := by
  obtain ⟨P, hs, hdec⟩ := fixed_simplicial_decoder m E
  obtain ⟨A, _, hA⟩ := hdec v
  obtain ⟨p, hp, heval⟩ := P.exists_readout A
  refine ⟨p, hp.trans_le hs, fun K hK f hf η hv x hx => ?_⟩
  rw [heval, hA]
  exact (nodal_error hm hf v hv hx).trans (add_le_add_right (varianceError_le m K hK _) η)

end
end RigorousNN.FNN.SimplicialGrid
