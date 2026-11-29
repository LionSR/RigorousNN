/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
import RigorousNN.FNN.ProductApproximation

/-!
# A fixed ReLU cell for seven-symbol spline codes

Four state coordinates carry the remaining base-sixteen word, the distance to
the current knot, the mesh width, and a signed accumulator. The same two hidden
layers extract the next symbol and add its signed multiple of a ReLU hinge.
-/

namespace RigorousNN.FNN.SmoothRecovery
noncomputable section
open scoped BigOperators

private abbrev Form (d : ℕ) := (Fin d → ℝ) →ₗ[ℝ] ℝ

private def coord {d : ℕ} (i : Fin d) : Form d := LinearMap.proj i

private def formsLayer {a b : ℕ} (L : Fin b → Form a) (bias : Fin b → ℝ) : AffineParams a b :=
  { AffineParams.fromLinear (LinearMap.pi L) with biases := bias }

private lemma eval_formsLayer {a b : ℕ} (L : Fin b → Form a) (bias : Fin b → ℝ)
    (x : Fin a → ℝ) (i : Fin b) : (formsLayer L bias).eval x i = L i x + bias i := by
  have h := congrFun (AffineParams.eval_fromLinear (LinearMap.pi L) x) i
  simpa [formsLayer, AffineParams.eval_eq, AffineParams.fromLinear] using congrArg (· + bias i) h

private lemma coord_apply {d : ℕ} (i : Fin d) (v : Fin d → ℝ) : coord i v = v i := rfl

private def extract : AffineParams 4 (6 + (6 + 6)) :=
  formsLayer
    (Fin.append ![(16 : ℝ) • coord 0, coord 1, -coord 1, coord 2, coord 3, -coord 3]
      (fun _ => (16 : ℝ) • coord 0))
    (Fin.append 0 (Fin.append (fun j : Fin 6 => -(j.val + (1 : ℝ) / 2))
      (fun j : Fin 6 => -(j.val + (1 : ℝ)))))

private lemma extract_eval (c u h A : ℝ) :
    extract.eval ![c, u, h, A] =
      Fin.append ![16*c,u,-u,h,A,-A] (Fin.append
        (fun j : Fin 6 => 16*c - (j.val + (1:ℝ)/2)) (fun j : Fin 6 => 16*c - (j.val+1))) := by
  ext i
  refine Fin.addCases (fun j => ?_) (fun j => ?_) i
  · simp only [extract, eval_formsLayer, Fin.append_left, Pi.zero_apply, add_zero]
    fin_cases j <;> simp [coord_apply]
  · refine Fin.addCases (fun j => ?_) (fun j => ?_) j <;>
      simp only [extract, eval_formsLayer, Fin.append_left, Fin.append_right] <;>
      simp [coord_apply, sub_eq_add_neg]

private def memForm (i : Fin 6) : Form (6 + (6 + 6)) := coord (i.castAdd (6 + 6))

private def thresholdForm (j : Fin 6) : Form (6 + (6 + 6)) :=
  (2 : ℝ) • (coord ((j.castAdd 6).natAdd 6) - coord ((j.natAdd 6).natAdd 6))

private def gate : AffineParams (6 + (6 + 6)) (6 + 6) :=
  formsLayer (Fin.append
    ![memForm 0 - ∑ j, thresholdForm j,
      memForm 1 - memForm 2 - memForm 3, - (memForm 1 - memForm 2 - memForm 3), memForm 3,
      memForm 4 - memForm 5 - (3 : ℝ) • memForm 1, -(memForm 4 - memForm 5 - (3 : ℝ) • memForm 1)]
    (fun j => memForm 1 + thresholdForm j))
    (Fin.append 0 (fun _ => -1))

private lemma threshold_apply (v : Fin 6 → ℝ) (a b : Fin 6 → ℝ) (j : Fin 6) :
    thresholdForm j (Fin.append v (Fin.append a b)) = 2 * (a j - b j) := by
  simp only [thresholdForm, LinearMap.smul_apply, LinearMap.sub_apply, coord_apply,
    Fin.append_left, Fin.append_right, smul_eq_mul]

private lemma mem_apply (v : Fin 6 → ℝ) (a b : Fin 6 → ℝ) (j : Fin 6) :
    memForm j (Fin.append v (Fin.append a b)) = v j := by simp [memForm, coord_apply]

private lemma gate_eval (v : Fin 6 → ℝ) (a b : Fin 6 → ℝ) :
    gate.eval (Fin.append v (Fin.append a b)) = Fin.append
      ![v 0 - ∑ j, 2 * (a j-b j), v 1-v 2-v 3, -(v 1-v 2-v 3), v 3,
        v 4-v 5-3*v 1, -(v 4-v 5-3*v 1)] (fun j => v 1+2*(a j-b j)-1) := by
  ext i
  refine Fin.addCases (fun j => ?_) (fun j => ?_) i
  · simp only [gate, eval_formsLayer, Fin.append_left, Pi.zero_apply, add_zero]
    fin_cases j <;> simp [LinearMap.sum_apply] <;>
      simp only [mem_apply v a b, threshold_apply v a b]
  · simp only [gate, eval_formsLayer, Fin.append_right, LinearMap.add_apply, mem_apply,
      threshold_apply, sub_eq_add_neg]

private def collect : AffineParams (6 + 6) 4 :=
  formsLayer ![coord 0, coord 1 - coord 2, coord 3,
    coord 4 - coord 5 + ∑ j : Fin 6, coord (j.natAdd 6)] 0

private lemma collect_eval (v w : Fin 6 → ℝ) :
    collect.eval (Fin.append v w) = ![v 0, v 1-v 2, v 3, v 4-v 5+∑ j, w j] := by
  ext i
  fin_cases i <;> simp [collect, eval_formsLayer, LinearMap.sum_apply, coord_apply,
    Fin.append, Fin.addCases]

/-- The fixed spline cell has two hidden layers of widths 18 and 12. -/
def splineCell : IndexedMLP 4 4 2 := .cons extract (.cons gate (.affine collect))

theorem splineCell_hiddenUnits : splineCell.hiddenUnits = 30 := rfl


/-- Base-sixteen storage of a finite list of digits from zero to six. -/
def splineWord : List (Fin 7) → ℝ
  | [] => 0
  | d :: w => (d.val + splineWord w) / 16

theorem splineWord_bounds (w : List (Fin 7)) : splineWord w ∈ Set.Icc 0 (1/2 : ℝ) := by
  induction w with
  | nil => norm_num [splineWord]
  | cons d w ih =>
    have hd : (d.val : ℝ) ≤ 6 := by exact_mod_cast Nat.le_of_lt_succ d.isLt
    constructor
    · exact div_nonneg (add_nonneg (Nat.cast_nonneg _) ih.1) (by norm_num)
    · change (_ + _) / 16 ≤ _
      linarith [ih.2]

/-- A length-`n` stored word is exactly a dyadic rational with at most
`4*n` fractional binary digits. -/
theorem splineWord_precision (w : List (Fin 7)) :
    ∃ q : ℕ, q < 16 ^ w.length ∧ splineWord w = q / (16 : ℝ) ^ w.length := by
  induction w with
  | nil => exact ⟨0, by simp, by simp [splineWord]⟩
  | cons d w ih =>
    obtain ⟨q, hq, he⟩ := ih
    refine ⟨d.val * 16 ^ w.length + q, ?_, ?_⟩
    · simp only [List.length_cons, pow_succ]
      nlinarith [Nat.mul_le_mul_right (16 ^ w.length) (Nat.le_of_lt_succ d.isLt)]
    · simp only [splineWord, he, List.length_cons, pow_succ, Nat.cast_add, Nat.cast_mul,
        Nat.cast_pow, Nat.cast_ofNat]
      field_simp

private lemma threshold_value (d : Fin 7) (j : Fin 6) {r : ℝ} (hr : r ∈ Set.Icc 0 (1 / 2 : ℝ)) :
    2 * (relu (d.val+r-(j.val+(1:ℝ)/2)) - relu (d.val+r-(j.val+1))) =
      if j.val < d.val then 1 else 0 := by
  by_cases h : j.val < d.val
  · have h' : (j.val : ℝ) + 1 ≤ d.val := by exact_mod_cast h
    rw [ite_eq_left h, relu, max_eq_left (by linarith [hr.1]),
      relu, max_eq_left (by linarith [hr.1])]
    ring
  · have h' : (d.val : ℝ) ≤ j.val := by exact_mod_cast le_of_not_gt h
    rw [ite_eq_right h, relu, max_eq_right (by linarith [hr.2]),
      relu, max_eq_right (by linarith [hr.2])]
    norm_num

private lemma flag_sum (d : Fin 7) :
    ∑ j : Fin 6, (if j.val < d.val then (1 : ℝ) else 0) = d.val := by
  simp only [Fin.sum_univ_succ]
  fin_cases d <;> norm_num

private lemma signed_relu (x : ℝ) : relu x - relu (-x) = x := by
  rcases le_total 0 x with h | h
  · simp [relu, max_eq_left h, max_eq_right (neg_nonpos.mpr h)]
  · simp [relu, max_eq_right h, max_eq_left (neg_nonneg.mpr h)]

private lemma relu_vec6 (a b c d e f : ℝ) :
    (fun j => relu (![a,b,c,d,e,f] j)) = ![relu a,relu b,relu c,relu d,relu e,relu f] := by
  ext j
  fin_cases j <;> rfl

/-- One exact extraction step on a valid word. The accumulator receives the
signed symbol, in `{-3,…,3}`, times the positive part of the current gap. -/
theorem splineCell_extract (d : Fin 7) (r u h A : ℝ) (hr : r ∈ Set.Icc 0 (1 / 2 : ℝ))
    (hu : u ≤ 1) (hh : 0 ≤ h) :
    splineCell.eval relu ![(d.val + r)/16, u, h, A] =
      ![r, u-h, h, A+((d.val : ℝ)-3)*relu u] := by
  have hhead : 16 * ((d.val + r) / 16) = d.val + r := by ring
  have hrelu_head : relu ((d.val : ℝ)+r) = d.val+r :=
    max_eq_left (add_nonneg (Nat.cast_nonneg _) hr.1)
  have hrelu_tail : relu r = r := max_eq_left hr.1
  have hmul (j : Fin 6) : relu (relu u + (if j.val < d.val then (1:ℝ) else 0) - 1) =
      (if j.val < d.val then 1 else 0) * relu u := by
    by_cases hj : j.val < d.val
    · simp [hj, relu]
    · have hu' : relu u ≤ 1 := max_le hu zero_le_one
      simp [hj, show relu (relu u - 1) = 0 from max_eq_right (by linarith)]
  simp only [splineCell, IndexedMLP.eval_affine, IndexedMLP.eval_cons, extract_eval, hhead,
    OuterProduct.map_halves, relu_vec6,
    hrelu_head, show relu h = h from max_eq_left hh, gate_eval, threshold_value d _ hr,
    flag_sum, collect_eval]
  ext i
  fin_cases i
  · change relu (d.val + r - d.val) = r
    rw [add_sub_cancel_left, hrelu_tail]
  · change relu (relu u - relu (-u) - h) - relu (-(relu u - relu (-u) - h)) = u - h
    rw [signed_relu, signed_relu]
  · exact max_eq_left hh
  · change relu (relu A - relu (-A) - 3 * relu u) -
        relu (-(relu A - relu (-A) - 3 * relu u)) +
        ∑ j : Fin 6, relu (relu u + (if j.val < d.val then (1:ℝ) else 0) - 1) =
        A + (d.val - 3) * relu u
    simp only [signed_relu, hmul, ← Finset.sum_mul, flag_sum]
    ring


/-- A cell step drops the first digit of the finite code. -/
theorem splineCell_step (d : Fin 7) (w : List (Fin 7)) (u h A : ℝ) (hu : u ≤ 1) (hh : 0 ≤ h) :
    splineCell.eval relu ![splineWord (d::w), u, h, A] =
      ![splineWord w, u-h, h, A+((d.val : ℝ)-3)*relu u] :=
  splineCell_extract d _ u h A (splineWord_bounds w) hu hh

/-- Value of the decoded hinge expansion from a given first gap. -/
def hingeSum : List (Fin 7) → ℝ → ℝ → ℝ
  | [], _, _ => 0
  | d::w, u, h => ((d.val : ℝ)-3) * relu u + hingeSum w (u-h) h

/-- Repeating precisely the same cell for the length of the code evaluates
the entire spline hinge expansion. -/
theorem splineCell_iterate (w : List (Fin 7)) (u h A : ℝ) (hu : u ≤ 1) (hh : 0 ≤ h) :
    (splineCell.eval relu)^[w.length] ![splineWord w, u, h, A] 3 = A + hingeSum w u h := by
  induction w generalizing u A with
  | nil => simp [hingeSum]
  | cons d w ih =>
    rw [List.length_cons, Function.iterate_succ_apply, splineCell_step d w u h A hu hh]
    rw [ih _ _ (by linarith)]
    simp [hingeSum, add_assoc]


private def guardedWord (w : List (Fin 7)) (r : ℝ) := splineWord w + r / (16 : ℝ) ^ w.length

private lemma guarded_cons (d : Fin 7) (w : List (Fin 7)) (r : ℝ) :
    guardedWord (d::w) r = (d.val + guardedWord w r)/16 := by
  simp only [guardedWord, splineWord, List.length_cons, pow_succ]
  field_simp
  ring

private lemma guarded_bounds (w : List (Fin 7)) {r : ℝ} (hr : r ∈ Set.Icc 0 (1 / 2 : ℝ)) :
    guardedWord w r ∈ Set.Icc 0 (1 / 2 : ℝ) := by
  induction w with
  | nil => simpa [guardedWord, splineWord] using hr
  | cons d w ih =>
    rw [guarded_cons]
    have hd : (d.val : ℝ) ≤ 6 := by exact_mod_cast Nat.le_of_lt_succ d.isLt
    exact ⟨div_nonneg (add_nonneg (Nat.cast_nonneg _) ih.1) (by norm_num), by linarith [ih.2]⟩

private theorem guarded_iterate (w : List (Fin 7)) (r u h A : ℝ) (hr : r ∈ Set.Icc 0 (1 / 2 : ℝ))
    (hu : u ≤ 1) (hh : 0 ≤ h) :
    (splineCell.eval relu)^[w.length] ![guardedWord w r, u, h, A] 3 = A + hingeSum w u h := by
  induction w generalizing u A with
  | nil => simp [hingeSum]
  | cons d w ih =>
    rw [List.length_cons, Function.iterate_succ_apply, guarded_cons,
      splineCell_extract d _ u h A (guarded_bounds w hr) hu hh, ih _ _ (by linarith)]
    simp [hingeSum, add_assoc]

/-- Center a stored word inside its decoding interval. Every perturbation up
to a quarter of its least base-sixteen place preserves the decoded spline
exactly through all iterations. -/
theorem splineCell_guarded_iterate (w : List (Fin 7)) (word u h A : ℝ)
    (hw : |word - (splineWord w + 1 / (4 * (16 : ℝ) ^ w.length))| ≤
      1 / (4 * (16 : ℝ) ^ w.length)) (hu : u ≤ 1) (hh : 0 ≤ h) :
    (splineCell.eval relu)^[w.length] ![word, u, h, A] 3 = A + hingeSum w u h := by
  let p : ℝ := (16:ℝ)^w.length
  have hp : 0 < p := by dsimp [p]; positivity
  let r := (word - splineWord w) * p
  have hb := abs_le.mp hw
  change -(1/(4*p)) ≤ word - (splineWord w + 1/(4*p)) ∧
    word - (splineWord w + 1/(4*p)) ≤ 1/(4*p) at hb
  have hr : r ∈ Set.Icc 0 (1 / 2 : ℝ) := by
    refine ⟨mul_nonneg (by linarith [hb.1]) hp.le, ?_⟩
    have h' : word - splineWord w ≤ 1 / (2*p) := by
      have e : 1 / (2*p) = 2 * (1/(4*p)) := by ring
      linarith [hb.2]
    have h'' := (le_div_iff₀ (by positivity : 0 < 2*p)).mp h'
    dsimp [r]
    nlinarith
  have he : guardedWord w r = word := by
    dsimp [guardedWord, r, p]
    field_simp
    ring
  rw [← he]
  exact guarded_iterate w r u h A hr hu hh

end
end RigorousNN.FNN.SmoothRecovery
