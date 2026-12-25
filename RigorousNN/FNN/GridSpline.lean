/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
import RigorousNN.FNN.SmoothInterpolation
import RigorousNN.FNN.IntrinsicCubeRecovery

/-!
# Quantized quadratic-rate splines

Rounding values on a mesh of width `1/m` at precision `1/m²` leaves all
second differences in the fixed integer range from minus three to three.
The resulting linear spline has uniform error at most `5/(8*m²)`.
-/

namespace RigorousNN.FNN.SmoothRecovery
noncomputable section
open Set
open scoped NNReal BigOperators

/-- Knot with natural index in a mesh of width `1/m`. -/
def knot (m i : ℕ) : ℝ := i / (m : ℝ)

theorem knot_mem {m i : ℕ} (hm : 0 < m) (hi : i ≤ m) : knot m i ∈ Icc 0 1 := by
  have hm' : (0 : ℝ) < m := by exact_mod_cast hm
  exact ⟨div_nonneg (Nat.cast_nonneg _) hm'.le, (div_le_one hm').mpr (by exact_mod_cast hi)⟩

/-- Rounded grid value in integer units of `1/m²`. -/
def sampleLevel (m : ℕ) (f : ℝ → ℝ) (i : ℕ) : ℤ := round ((m : ℝ)^2 * f (knot m i))

theorem sampleLevel_error (m : ℕ) (f : ℝ → ℝ) (i : ℕ) :
    |(m : ℝ)^2 * f (knot m i) - sampleLevel m f i| ≤ 1/2 := abs_sub_round _

theorem sampleLevel_bounds {m i : ℕ} (hm : 0 < m) (hi : i ≤ m) {f : ℝ → ℝ}
    (hval : MapsTo f (Icc 0 1) (Icc 0 1)) :
    0 ≤ sampleLevel m f i ∧ sampleLevel m f i ≤ (m : ℤ)^2 := by
  have hv := hval (knot_mem hm hi)
  obtain ⟨h₀, h₁⟩ := abs_le.mp (sampleLevel_error m f i)
  have hlow : (-1 : ℝ) < sampleLevel m f i := by nlinarith [mul_nonneg (sq_nonneg (m : ℝ)) hv.1]
  have hhigh : (sampleLevel m f i : ℝ) < (m : ℝ)^2 + 1 := by
    nlinarith [mul_le_mul_of_nonneg_left hv.2 (sq_nonneg (m : ℝ))]
  have hlow' : (-1 : ℤ) < sampleLevel m f i := by exact_mod_cast hlow
  have hhigh' : sampleLevel m f i < (m : ℤ)^2 + 1 := by exact_mod_cast hhigh
  omega

theorem sampleLevel_curvature {m i : ℕ} (hi : i + 2 ≤ m)
    {f : ℝ → ℝ} (hf : SmoothOnUnit 1 f) :
    -3 ≤ sampleLevel m f (i+2) - 2*sampleLevel m f (i+1) + sampleLevel m f i ∧
      sampleLevel m f (i+2) - 2*sampleLevel m f (i+1) + sampleLevel m f i ≤ 3 := by
  have hm : 0 < m := by omega
  have hm' : (0 : ℝ) < m := by exact_mod_cast hm
  have hk₁ : knot m (i+1) = knot m i + 1 / (m : ℝ) := by simp [knot, add_div]
  have hk₂ : knot m (i+2) = knot m i + 2 * (1 / (m : ℝ)) := by
    simp [knot, div_eq_mul_inv, add_mul]
  have h := second_difference_error hf (knot_mem hm (by omega : i ≤ m))
    (hk₂ ▸ knot_mem hm hi)
  rw [← hk₁, ← hk₂, NNReal.coe_one, one_mul] at h
  obtain ⟨hlo, hhi⟩ := abs_le.mp h
  have hhi' := mul_le_mul_of_nonneg_left hhi (sq_nonneg (m : ℝ))
  have hlo' := mul_le_mul_of_nonneg_left hlo (sq_nonneg (m : ℝ))
  have hscale : (m : ℝ)^2 * (1/(m : ℝ))^2 = 1 := by field_simp
  obtain ⟨h₀, h₀'⟩ := abs_le.mp (sampleLevel_error m f i)
  obtain ⟨h₁, h₁'⟩ := abs_le.mp (sampleLevel_error m f (i+1))
  obtain ⟨h₂, h₂'⟩ := abs_le.mp (sampleLevel_error m f (i+2))
  have ht : (-3:ℝ) ≤ (sampleLevel m f (i+2) : ℝ) - 2*sampleLevel m f (i+1) + sampleLevel m f i ∧
      (sampleLevel m f (i+2) : ℝ) - 2*sampleLevel m f (i+1) + sampleLevel m f i ≤ 3 := by
    constructor <;> nlinarith only [hlo', hhi', hscale, h₀, h₀', h₁, h₁', h₂, h₂']
  exact_mod_cast ht

/-- Piecewise-linear interpolation in mesh coordinates. `n` is the number of interior knots. -/
def rampSpline (n : ℕ) (q : ℕ → ℝ) (u : ℝ) : ℝ :=
  q 0 + (q 1 - q 0) * u +
    ∑ j ∈ Finset.range n, (q (j+2)-2*q (j+1)+q j) * relu (u-(j+1))

private theorem partial_ramp (i : ℕ) (q : ℕ → ℝ) (u : ℝ) :
    q 0 + (q 1 - q 0) * u +
      ∑ j ∈ Finset.range i, (q (j+2)-2*q (j+1)+q j) * (u-(j+1)) =
      q i + (q (i+1)-q i) * (u-i) := by
  induction i with
  | zero => simp
  | succ i ih =>
    rw [Finset.sum_range_succ, ← add_assoc, ih]
    push_cast
    ring

theorem rampSpline_cell {n i : ℕ} (hi : i ≤ n) (q : ℕ → ℝ) {u : ℝ}
    (hu : i ≤ u) (hu' : u ≤ i + 1) :
    rampSpline n q u = (1-(u-i))*q i + (u-i)*q (i+1) := by
  have htail : ∑ j ∈ Finset.range n, (q (j+2)-2*q (j+1)+q j) * relu (u-(j+1)) =
      ∑ j ∈ Finset.range i, (q (j+2)-2*q (j+1)+q j) * relu (u-(j+1)) := by
    apply Eq.symm
    apply Finset.sum_subset (Finset.range_mono hi)
    intro j _ hj
    have hle : (i : ℝ) ≤ j := by exact_mod_cast Nat.le_of_not_gt (hj ∘ Finset.mem_range.mpr)
    rw [show relu (u-(j+1)) = 0 from max_eq_right (by linarith), mul_zero]
  have hhead (j) (hj : j ∈ Finset.range i) : relu (u-(j+1)) = u-(j+1) := by
    have hle : (j : ℝ) + 1 ≤ i := by exact_mod_cast Finset.mem_range.mp hj
    exact max_eq_left (by linarith)
  rw [rampSpline, htail, Finset.sum_congr rfl (fun j hj => by rw [hhead j hj]), partial_ramp]
  ring

/-- The quantized spline attains error `5/(8m²)` across the whole unit interval.
No a priori bound on the function values is required. -/
theorem quantized_spline_error {n : ℕ} {f : ℝ → ℝ} (hf : SmoothOnUnit 1 f) {x : ℝ}
    (hx : x ∈ Icc 0 1) :
    |rampSpline n (fun i => (sampleLevel (n+1) f i : ℝ)) ((n+1:ℕ)*x) / (n+1:ℝ)^2 - f x|
      ≤ 5 / (8*(n+1:ℝ)^2) := by
  let m := n + 1
  have hm : 0 < m := by simp [m]
  have hm' : (0 : ℝ) < m := by exact_mod_cast hm
  obtain ⟨a, hlo, hhi⟩ := CubeRecovery.cell_index hm hx.1 hx.2
  let t : ℝ := x*m-a.val
  have ht : t ∈ Icc 0 1 := ⟨by dsimp [t]; linarith, by dsimp [t]; linarith⟩
  have ha : a.val ≤ n := Nat.le_of_lt_succ a.isLt
  have ha' : a.val+1 ≤ m := a.isLt
  have hdelta : knot m (a.val+1) - knot m a.val = 1/(m:ℝ) := by simp [knot, add_div]
  have hxmix : (1-t)*knot m a.val + t*knot m (a.val+1) = x := by
    dsimp [t, knot]
    push_cast
    field_simp
    ring
  have hchord := uniform_chord_error hf (knot_mem hm a.isLt.le) (knot_mem hm ha') ht
  rw [hxmix, hdelta, NNReal.coe_one, one_mul] at hchord
  let q (i : ℕ) := (sampleLevel m f i : ℝ)
  have hquant (i : ℕ) : |q i / (m:ℝ)^2 - f (knot m i)| ≤ 1 / (2*(m:ℝ)^2) := by
    have h := abs_le.mp (sampleLevel_error m f i)
    rw [abs_le]
    dsimp [q]
    constructor <;> field_simp <;> nlinarith only [h.1, h.2]
  have hA := abs_le.mp (hquant a.val)
  have hB := abs_le.mp (hquant (a.val+1))
  let b := a.val + 1
  let δ : ℝ := 1/(2*(m:ℝ)^2)
  have herr : |(1-t) * (q a.val / (m:ℝ)^2 - f (knot m a.val)) +
      t * (q b / (m:ℝ)^2 - f (knot m b))| ≤ δ := by
    rw [abs_le]
    constructor
    · nlinarith only [mul_le_mul_of_nonneg_left hA.1 (sub_nonneg.mpr ht.2),
        mul_le_mul_of_nonneg_left hB.1 ht.1, show b = a.val + 1 from rfl, show δ = _ from rfl]
    · nlinarith only [mul_le_mul_of_nonneg_left hA.2 (sub_nonneg.mpr ht.2),
        mul_le_mul_of_nonneg_left hB.2 ht.1, show b = a.val + 1 from rfl, show δ = _ from rfl]
  rw [← Nat.cast_one (R := ℝ), ← Nat.cast_add]
  change |rampSpline n q ((m:ℝ)*x) / (m:ℝ)^2 - f x| ≤ 5 / (8*(m:ℝ)^2)
  rw [mul_comm (m:ℝ) x, rampSpline_cell ha q hlo hhi]
  change |((1-t)*q a.val+t*q b)/(m:ℝ)^2-f x| ≤ _
  have hid : ((1-t)*q a.val+t*q b)/(m:ℝ)^2-f x =
      ((1-t) * (q a.val/(m:ℝ)^2-f (knot m a.val)) + t*(q b/(m:ℝ)^2-f (knot m b))) +
      ((1-t)*f (knot m a.val)+t*f (knot m b)-f x) := by ring
  rw [hid]
  apply (abs_add_le _ _).trans
  apply (add_le_add herr hchord).trans_eq
  dsimp [δ]
  ring

end
end RigorousNN.FNN.SmoothRecovery
