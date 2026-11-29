/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
import RigorousNN.FNN.SplineLoop
import RigorousNN.FNN.GridSpline

/-!
# Finite-bit smooth approximation with a fixed shared ReLU cell

The target-dependent code consists of two finite anchor levels and a seven-symbol
word. Decoding uses the same fixed, four-dimensional ReLU cell at every step.
-/

namespace RigorousNN.FNN.SmoothRecovery
noncomputable section
open Set
open scoped BigOperators

/-- Two bounded anchor levels and one curvature digit per interior knot. -/
abbrev SplineCode (n : ℕ) :=
  Fin ((n + 1)^2 + 1) × Fin ((n + 1)^2 + 1) × (Fin n → Fin 7)

theorem splineCode_card (n : ℕ) :
    Fintype.card (SplineCode n) = ((n+1)^2+1)^2 * 7^n := by
  simp [SplineCode, sq]
  ring

/-- A feature-independent readout and a target-dependent affine initialization
surround `n` applications of the fixed cell. -/
def splinePredictWith {n : ℕ} (c : SplineCode n) (word x : ℝ) : ℝ :=
  let m : ℝ := n + 1
  let initial : Fin 4 → ℝ :=
    ![word, x - 1/m, 1/m, (c.1.val : ℝ)/m + ((c.2.1.val : ℝ)-c.1.val)*x]
  (splineCell.eval relu)^[n] initial 3 / m

/-- Decode the exact stored finite word. -/
def splinePredict {n : ℕ} (c : SplineCode n) : ℝ → ℝ :=
  splinePredictWith c (splineWord (List.ofFn c.2.2))

private theorem hingeSum_ofFn {n : ℕ} (d : Fin n → Fin 7) (u h : ℝ) :
    hingeSum (List.ofFn d) u h =
      ∑ i : Fin n, ((d i).val-3 : ℝ) * relu (u-(i.val:ℝ)*h) := by
  induction n generalizing u with
  | zero => simp [hingeSum]
  | succ n ih =>
    rw [List.ofFn_succ, hingeSum, ih, Fin.sum_univ_succ]
    simp only [Fin.val_zero, Nat.cast_zero, zero_mul, sub_zero, Fin.val_succ, Nat.cast_add,
      Nat.cast_one]
    congr 1
    apply Finset.sum_congr rfl
    intro j _
    rw [show u - h - j.val*h = u - (j.val + 1)*h by ring]

private def targetCode {n : ℕ} {f : ℝ → ℝ} (hf : SmoothOnUnit 1 f)
    (hv : MapsTo f (Icc 0 1) (Icc 0 1)) : SplineCode n := by
  let m := n + 1
  have hm : 0 < m := by simp [m]
  let q := sampleLevel m f
  let anchor (i : ℕ) (hi : i ≤ m) : Fin (m^2+1) :=
    ⟨(q i).toNat, Nat.lt_succ_of_le (Int.toNat_le.mpr (by
      simpa [q] using (sampleLevel_bounds hm hi hv).2))⟩
  let digits (i : Fin n) : Fin 7 := by
    let Δ := q (i.val+2) - 2*q (i.val+1) + q i.val
    have h := sampleLevel_curvature hm (show i.val+2 ≤ m by dsimp [m]; omega) hf
    exact ⟨(Δ+3).toNat, by dsimp [Δ, q]; omega⟩
  exact (anchor 0 (by omega), anchor 1 hm, digits)

private lemma code_anchors {n : ℕ} {f : ℝ → ℝ} (hf : SmoothOnUnit 1 f)
    (hv : MapsTo f (Icc 0 1) (Icc 0 1)) :
    (((targetCode (n := n) hf hv).1.val : ℝ) = sampleLevel (n+1) f 0) ∧
    (((targetCode (n := n) hf hv).2.1.val : ℝ) = sampleLevel (n+1) f 1) := by
  have h₀ := (sampleLevel_bounds (Nat.succ_pos n) (Nat.zero_le _) hv).1
  have h₁ := (sampleLevel_bounds (Nat.succ_pos n) (show 1 ≤ n+1 by omega) hv).1
  constructor
  · exact_mod_cast Int.toNat_of_nonneg h₀
  · exact_mod_cast Int.toNat_of_nonneg h₁

private lemma code_digits {n : ℕ} {f : ℝ → ℝ} (hf : SmoothOnUnit 1 f)
    (hv : MapsTo f (Icc 0 1) (Icc 0 1)) (i : Fin n) :
    (((targetCode hf hv).2.2 i).val : ℝ) - 3 =
      sampleLevel (n+1) f (i.val+2) - 2 * (sampleLevel (n+1) f (i.val+1) : ℝ) +
        sampleLevel (n+1) f i.val := by
  have h := sampleLevel_curvature (show 0 < n+1 by omega) (show i.val+2 ≤ n+1 by omega) hf
  let Δ := sampleLevel (n+1) f (i.val+2) - 2*sampleLevel (n+1) f (i.val+1) +
    sampleLevel (n+1) f i.val
  have hz : ((Δ+3).toNat : ℤ) - 3 = Δ := by
    rw [Int.toNat_of_nonneg (by dsimp [Δ]; omega)]
    ring
  exact_mod_cast hz

private theorem target_predict_eq {n : ℕ} {f : ℝ → ℝ} (hf : SmoothOnUnit 1 f)
    (hv : MapsTo f (Icc 0 1) (Icc 0 1)) {x : ℝ} (hx : x ∈ Icc 0 1) :
    splinePredict (targetCode (n := n) hf hv) x =
      rampSpline n (fun i => (sampleLevel (n+1) f i : ℝ)) ((n+1:ℕ)*x) / (n+1:ℝ)^2 := by
  let c := targetCode (n := n) hf hv
  let m : ℝ := n + 1
  let q (i : ℕ) := (sampleLevel (n+1) f i : ℝ)
  have hm : 0 < m := by dsimp [m]; positivity
  have hrun := splineCell_iterate (List.ofFn c.2.2) (x-1/m) (1/m)
    ((c.1.val : ℝ)/m + ((c.2.1.val : ℝ)-c.1.val)*x)
    (by linarith [hx.2, (by positivity : 0 ≤ 1/m)]) (by positivity)
  simp only [List.length_ofFn] at hrun
  change (splineCell.eval relu)^[n] _ 3 / m = _
  rw [hrun, hingeSum_ofFn, rampSpline]
  simp only [c, (code_anchors (n := n) hf hv).1, (code_anchors (n := n) hf hv).2, code_digits]
  push_cast
  change (q 0 / m + (q 1 - q 0) * x + ∑ j : Fin n,
      (q (j.val+2)-2*q (j.val+1)+q j.val) * relu (x-1/m-j.val*(1/m))) / m =
    (q 0+(q 1-q 0)*(m*x) + ∑ j ∈ Finset.range n,
      (q (j+2)-2*q (j+1)+q j) * relu (m*x-(j+1))) / m^2
  rw [← Fin.sum_univ_eq_sum_range]
  have hscale (j : ℕ) : relu (x-1/m-j*(1/m)) = relu (m*x-(j+1))/m := by
    rw [show x-1/m-j*(1/m) = (m*x-(j+1))/m by field_simp; ring]
    simpa only [relu, zero_div] using max_div_div_right hm.le (m*x-(j+1)) 0
  simp_rw [hscale, mul_div_assoc']
  rw [← Finset.sum_div]
  field_simp

/-- A single four-state, thirty-hidden-unit ReLU cell, reused `n` times, covers
the entire unit-range `C¹,¹` class at quadratic rate. Only the finite code
depends on the target. -/
theorem shared_spline_uat (n : ℕ) {f : ℝ → ℝ} (hf : SmoothOnUnit 1 f)
    (hval : MapsTo f (Icc 0 1) (Icc 0 1)) :
    ∃ c : SplineCode n, ∀ x ∈ Icc 0 1, |splinePredict c x - f x| ≤ 5 / (8*(n+1:ℝ)^2) := by
  refine ⟨targetCode hf hval, fun x hx => ?_⟩
  rw [target_predict_eq hf hval hx]
  exact quantized_spline_error hf hx


/-- The guarded scalar code may be perturbed by one quarter of its least
base-sixteen place with exactly the same decoded function on the interval. -/
theorem splinePredict_guard {n : ℕ} (c : SplineCode n) {word x : ℝ}
    (hw : |word - (splineWord (List.ofFn c.2.2) + 1 / (4 * (16 : ℝ) ^ n))| ≤ 1 / (4 * (16 : ℝ) ^ n))
    (hx : x ∈ Icc 0 1) : splinePredictWith c word x = splinePredict c x := by
  let h : ℝ := 1/(n+1:ℝ)
  let A : ℝ := (c.1.val:ℝ)/(n+1:ℝ) + ((c.2.1.val:ℝ)-c.1.val)*x
  have hh : 0 ≤ h := by dsimp [h]; positivity
  have hu : x-h ≤ 1 := by linarith [hx.2]
  have h₁ := splineCell_guarded_iterate (List.ofFn c.2.2) word (x-h) h A (by simpa using hw) hu hh
  have h₂ := splineCell_iterate (List.ofFn c.2.2) (x-h) h A hu hh
  simp only [List.length_ofFn] at h₁ h₂
  apply congrArg (· / (n+1:ℝ)) (h₁.trans h₂.symm)

end
end RigorousNN.FNN.SmoothRecovery
