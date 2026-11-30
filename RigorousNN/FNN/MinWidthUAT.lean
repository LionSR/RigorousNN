/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
import RigorousNN.FNN.DepthSeparation
import RigorousNN.FNN.Euclidean
import RigorousNN.FNN.UAT
import RigorousNN.NN.Lipschitz

/-!
# Exact Minimum-Width `d + 1` ReLU MLP Universal Approximation Theorem

This file proves the **exact minimum-width universal approximation theorem** for ReLU multilayer
perceptrons (Hanin & Sellke 2017; Park et al. 2021) natively over `RigorousNN.NN.Layer`:
for every input dimension `d : ℕ`, compact set `K ⊂ ℝ^d`, continuous `f : (Fin d → ℝ) → ℝ` on
`K`, and `ε > 0`, there is a native ReLU MLP `net : Layer d 1` of width and signal dimension at
most `d + 1` (`net.IsReLUMLP`, `net.width ≤ d + 1`, `net.DimLE (d + 1)`) approximating `f`
uniformly within `ε` on `K`.

In dimension `d = 1`, this yields universality at signal dimension `2`
(`relu_width_two_uat_oneDim`), closing the exact minimum-width gap with
`RigorousNN.FNN.relu_width_one_not_universal` (`net.DimLE 1` is never universal).

## Main definitions and results

1. **Max-min strings and exact width-`(d + 1)` realization**
   (`MaxMinString`, `MaxMinString.eval`, `maxMinString_exact_width_d_add_one`,
   `relu_convex_min_width_exact`): every sequential alternating `max`/`min` of affine functions
   on `ℝ^d` — and in particular every finite pointwise maximum of affine functions — is realized
   identically on `{x | ∀ i, a i ≤ x i}` by a native ReLU MLP with `width ≤ d + 1` and
   `DimLE (d + 1)`.
2. **Density of max-min strings via radial-peeling paraboloids**
   (`sqNorm`, `dot`, `eucNorm`, `maxMinString_approx_lipschitz`, `maxMinString_uat`): ordering a
   finite `δ`-net of `K` by increasing Euclidean norm and successively clamping between upper and
   lower tangent hyperplanes to steep paraboloids shows that max-min strings uniformly approximate
   every Lipschitz function, and hence every continuous function, on every compact `K ⊂ ℝ^d`.
3. **Exact minimum-width native ReLU UAT**
   (`relu_min_width_uat`, `relu_width_two_uat_oneDim`): every continuous function on a compact
   subset of `ℝ^d` is uniformly approximated by native `Layer d 1` ReLU MLPs with
   `width ≤ d + 1` and `DimLE (d + 1)`.
-/

open scoped BigOperators RigorousNN.NN.Layer

namespace RigorousNN
namespace FNN

open RigorousNN.NN

/-! ## 1. Max-Min Strings and Exact Width-`(d + 1)` Realization -/

section MaxMinStrings

/-- A max-min string on `ℝ^d`: an expression built from an initial affine functional by
repeatedly taking pointwise maxima (`maxStep`) and minima (`minStep`) with affine functionals. -/
inductive MaxMinString (d : ℕ) : Type
  /-- Base affine functional `x ↦ ∑ i, w i * x i + b`. -/
  | affine (w : Fin d → ℝ) (b : ℝ)
  /-- Pointwise maximum with an affine functional. -/
  | maxStep (s : MaxMinString d) (w : Fin d → ℝ) (b : ℝ)
  /-- Pointwise minimum with an affine functional. -/
  | minStep (s : MaxMinString d) (w : Fin d → ℝ) (b : ℝ)

/-- Pointwise evaluation of a max-min string on `Fin d → ℝ`. -/
noncomputable def MaxMinString.eval {d : ℕ} : MaxMinString d → (Fin d → ℝ) → ℝ
  | .affine w b, x => (∑ i : Fin d, w i * x i) + b
  | .maxStep s w b, x => max (s.eval x) ((∑ i : Fin d, w i * x i) + b)
  | .minStep s w b, x => min (s.eval x) ((∑ i : Fin d, w i * x i) + b)

/-- Input dense layer mapping `x : Fin d → ℝ` to `(x - a, 0) : Fin (d + 1) → ℝ`. -/
private noncomputable def mmInitDense {d : ℕ} (a : Fin d → ℝ) : Layer d (d + 1) :=
  Layer.dense
    (fun r i => if r.val = i.val then 1 else 0)
    (fun r => if h : r.val < d then -a ⟨r.val, h⟩ else 0)

/-- Step dense layer preserving the first `d` coordinates and updating the last coordinate to
`(∑ i, v i * h i.castSucc) + c * h (Fin.last d) + β`. -/
private noncomputable def mmStepDense {d : ℕ} (v : Fin d → ℝ) (c β : ℝ) :
    Layer (d + 1) (d + 1) :=
  Layer.dense
    (fun r s =>
      if r.val < d then (if r = s then 1 else 0)
      else if hs : s.val < d then v ⟨s.val, hs⟩ else c)
    (fun r => if r.val < d then 0 else β)

/-- Output dense layer computing the affine readout
`(∑ i, wOut i * h i.castSucc) + bOut + sign * h (Fin.last d)`. -/
private noncomputable def mmOutDense {d : ℕ} (wOut : Fin d → ℝ) (bOut sign : ℝ) :
    Layer (d + 1) 1 :=
  Layer.dense
    (fun _ s => if hs : s.val < d then wOut ⟨s.val, hs⟩ else sign)
    (fun _ => bOut)

private lemma mmInitDense_eval_coord {d : ℕ} (a x : Fin d → ℝ) (i : Fin d) :
    (mmInitDense a).eval x i.castSucc = x i - a i := by
  simp only [mmInitDense, Layer.eval_dense, Fin.val_castSucc, i.isLt, ↓reduceDIte, Fin.eta]
  rw [Finset.sum_eq_single i]
  · simp [sub_eq_add_neg]
  · intro k _ hki
    have hval : i.val ≠ k.val := fun h => hki (Fin.ext h.symm)
    simp [hval]
  · intro h
    exact absurd (Finset.mem_univ i) h

private lemma mmInitDense_eval_last {d : ℕ} (a x : Fin d → ℝ) :
    (mmInitDense a).eval x (Fin.last d) = 0 := by
  simp only [mmInitDense, Layer.eval_dense, Fin.val_last, lt_self_iff_false, ↓reduceDIte,
    add_zero]
  refine Finset.sum_eq_zero fun k _ => ?_
  have hne : d ≠ k.val := Nat.ne_of_gt k.isLt
  simp [hne]

private lemma mmStepDense_eval_coord {d : ℕ} (v : Fin d → ℝ) (c β : ℝ)
    (h : Fin (d + 1) → ℝ) (i : Fin d) :
    (mmStepDense v c β).eval h i.castSucc = h i.castSucc := by
  simp only [mmStepDense, Layer.eval_dense, Fin.val_castSucc, i.isLt, ↓reduceIte, add_zero]
  rw [Finset.sum_eq_single i.castSucc]
  · simp
  · intro s _ hs
    simp [Ne.symm hs]
  · intro hm
    exact absurd (Finset.mem_univ _) hm

private lemma mmStepDense_eval_last {d : ℕ} (v : Fin d → ℝ) (c β : ℝ)
    (h : Fin (d + 1) → ℝ) :
    (mmStepDense v c β).eval h (Fin.last d) =
      (∑ i : Fin d, v i * h i.castSucc) + c * h (Fin.last d) + β := by
  simp only [mmStepDense, Layer.eval_dense, Fin.val_last, lt_self_iff_false, ↓reduceIte]
  rw [Fin.sum_univ_castSucc]
  simp only [Fin.val_castSucc, Fin.val_last, Fin.is_lt, ↓reduceDIte, Fin.eta, lt_self_iff_false]

private lemma mmOutDense_eval {d : ℕ} (wOut : Fin d → ℝ) (bOut sign : ℝ)
    (h : Fin (d + 1) → ℝ) :
    (mmOutDense wOut bOut sign).eval h 0 =
      (∑ i : Fin d, wOut i * h i.castSucc) + bOut + sign * h (Fin.last d) := by
  simp only [mmOutDense, Layer.eval_dense]
  rw [Fin.sum_univ_castSucc]
  simp only [Fin.val_castSucc, Fin.val_last, Fin.is_lt, ↓reduceDIte, Fin.eta, lt_self_iff_false]
  ring

private lemma add_relu_sub_eq_max (g L : ℝ) : L + relu (g - L) = max g L := by
  rcases le_total g L with h | h
  · rw [relu_of_nonpos (sub_nonpos.mpr h), max_eq_right h, add_zero]
  · rw [relu_of_nonneg (sub_nonneg.mpr h), max_eq_left h]
    ring

private lemma sub_relu_sub_eq_min (g L : ℝ) : L - relu (L - g) = min g L := by
  rcases le_total g L with h | h
  · rw [relu_of_nonneg (sub_nonneg.mpr h), min_eq_left h]
    ring
  · rw [relu_of_nonpos (sub_nonpos.mpr h), min_eq_right h, sub_zero]

private lemma sum_mul_sub_add {d : ℕ} (w x a : Fin d → ℝ) (b : ℝ) :
    (∑ i : Fin d, w i * (x i - a i)) + ((∑ i : Fin d, w i * a i) + b) =
      (∑ i : Fin d, w i * x i) + b := by
  have h : ∑ i : Fin d, w i * (x i - a i) =
      (∑ i : Fin d, w i * x i) - ∑ i : Fin d, w i * a i := by
    rw [← Finset.sum_sub_distrib]
    refine Finset.sum_congr rfl fun i _ => by ring
  linarith

/-- State-carrying invariant for realizing a max-min string in width `d + 1`: the first `d`
channels carry the nonnegative shifted input `x - a`, while a linear readout of all `d + 1`
channels equals `s.eval x`. -/
private lemma maxMinString_state_width_d_add_one {d : ℕ} (s : MaxMinString d) (a : Fin d → ℝ) :
    ∃ (net : Layer d (d + 1)) (wOut : Fin d → ℝ) (bOut sign : ℝ),
      net.IsReLUMLP ∧ net.width ≤ d + 1 ∧ net.DimLE (d + 1) ∧
      ∀ x : Fin d → ℝ, (∀ i : Fin d, a i ≤ x i) →
        (∀ i : Fin d, net.eval x i.castSucc = x i - a i) ∧
        (∑ i : Fin d, wOut i * net.eval x i.castSucc) + bOut +
          sign * net.eval x (Fin.last d) = s.eval x := by
  induction s with
  | affine w b =>
    refine ⟨mmInitDense a, w, (∑ i : Fin d, w i * a i) + b, 0,
      trivial, Nat.zero_le _, ⟨Nat.le_succ d, le_rfl⟩, fun x _ => ?_⟩
    refine ⟨fun i => mmInitDense_eval_coord a x i, ?_⟩
    have hsum : ∑ i : Fin d, w i * (mmInitDense a).eval x i.castSucc =
        ∑ i : Fin d, w i * (x i - a i) :=
      Finset.sum_congr rfl fun i _ => by rw [mmInitDense_eval_coord]
    rw [hsum, mmInitDense_eval_last, mul_zero, add_zero]
    exact sum_mul_sub_add w x a b
  | maxStep s w b ih =>
    obtain ⟨net, wOut, bOut, sign, hmlp, hw, hdim, heval⟩ := ih
    let bL : ℝ := (∑ i : Fin d, w i * a i) + b
    let v : Fin d → ℝ := fun i => wOut i - w i
    let net' : Layer d (d + 1) := net ⨟ mmStepDense v sign (bOut - bL) ⨟ Layer.relu
    refine ⟨net', w, bL, 1, ⟨⟨hmlp, trivial⟩, rfl⟩, ?_, ⟨⟨hdim, ⟨le_rfl, le_rfl⟩⟩, le_rfl⟩,
      fun x hax => ?_⟩
    · change max (max net.width 0) (d + 1) ≤ d + 1
      omega
    · obtain ⟨hcoord, hread⟩ := heval x hax
      have hcoord' : ∀ i : Fin d, net'.eval x i.castSucc = x i - a i := by
        intro i
        simp only [net', Layer.eval_seq, Layer.relu, Layer.eval_act]
        rw [mmStepDense_eval_coord, hcoord i, relu_of_nonneg (sub_nonneg.mpr (hax i))]
      have hlast' : net'.eval x (Fin.last d) =
          relu (s.eval x - ((∑ i : Fin d, w i * x i) + b)) := by
        simp only [net', Layer.eval_seq, Layer.relu, Layer.eval_act]
        rw [mmStepDense_eval_last]
        congr 1
        have hv : ∑ i : Fin d, v i * net.eval x i.castSucc =
            (∑ i : Fin d, wOut i * net.eval x i.castSucc) -
            ∑ i : Fin d, w i * (x i - a i) := by
          rw [← Finset.sum_sub_distrib]
          refine Finset.sum_congr rfl fun i _ => ?_
          dsimp [v]
          rw [hcoord i]
          ring
        have hL := sum_mul_sub_add w x a b
        linarith
      refine ⟨hcoord', ?_⟩
      have hsum : ∑ i : Fin d, w i * net'.eval x i.castSucc =
          ∑ i : Fin d, w i * (x i - a i) :=
        Finset.sum_congr rfl fun i _ => by rw [hcoord' i]
      rw [hsum, hlast', one_mul]
      have hL : (∑ i : Fin d, w i * (x i - a i)) + bL = (∑ i : Fin d, w i * x i) + b :=
        sum_mul_sub_add w x a b
      rw [hL]
      exact add_relu_sub_eq_max (s.eval x) ((∑ i : Fin d, w i * x i) + b)
  | minStep s w b ih =>
    obtain ⟨net, wOut, bOut, sign, hmlp, hw, hdim, heval⟩ := ih
    let bL : ℝ := (∑ i : Fin d, w i * a i) + b
    let v : Fin d → ℝ := fun i => w i - wOut i
    let net' : Layer d (d + 1) := net ⨟ mmStepDense v (-sign) (bL - bOut) ⨟ Layer.relu
    refine ⟨net', w, bL, -1, ⟨⟨hmlp, trivial⟩, rfl⟩, ?_, ⟨⟨hdim, ⟨le_rfl, le_rfl⟩⟩, le_rfl⟩,
      fun x hax => ?_⟩
    · change max (max net.width 0) (d + 1) ≤ d + 1
      omega
    · obtain ⟨hcoord, hread⟩ := heval x hax
      have hcoord' : ∀ i : Fin d, net'.eval x i.castSucc = x i - a i := by
        intro i
        simp only [net', Layer.eval_seq, Layer.relu, Layer.eval_act]
        rw [mmStepDense_eval_coord, hcoord i, relu_of_nonneg (sub_nonneg.mpr (hax i))]
      have hlast' : net'.eval x (Fin.last d) =
          relu (((∑ i : Fin d, w i * x i) + b) - s.eval x) := by
        simp only [net', Layer.eval_seq, Layer.relu, Layer.eval_act]
        rw [mmStepDense_eval_last]
        congr 1
        have hv : ∑ i : Fin d, v i * net.eval x i.castSucc =
            (∑ i : Fin d, w i * (x i - a i)) -
            ∑ i : Fin d, wOut i * net.eval x i.castSucc := by
          rw [← Finset.sum_sub_distrib]
          refine Finset.sum_congr rfl fun i _ => ?_
          dsimp [v]
          rw [hcoord i]
          ring
        have hL := sum_mul_sub_add w x a b
        linarith
      refine ⟨hcoord', ?_⟩
      have hsum : ∑ i : Fin d, w i * net'.eval x i.castSucc =
          ∑ i : Fin d, w i * (x i - a i) :=
        Finset.sum_congr rfl fun i _ => by rw [hcoord' i]
      rw [hsum, hlast']
      have hL : (∑ i : Fin d, w i * (x i - a i)) + bL = (∑ i : Fin d, w i * x i) + b :=
        sum_mul_sub_add w x a b
      rw [hL, show ((∑ i : Fin d, w i * x i) + b) +
          -1 * relu (((∑ i : Fin d, w i * x i) + b) - s.eval x) =
          ((∑ i : Fin d, w i * x i) + b) -
          relu (((∑ i : Fin d, w i * x i) + b) - s.eval x) by ring]
      exact sub_relu_sub_eq_min (s.eval x) ((∑ i : Fin d, w i * x i) + b)

/-- **Exact width-`(d + 1)` realization of max-min strings.** Every max-min string on `ℝ^d`
is realized identically on the orthant `{x | ∀ i, a i ≤ x i}` by a native ReLU MLP `Layer d 1`
with width and all signal dimensions at most `d + 1`. -/
theorem maxMinString_exact_width_d_add_one {d : ℕ} (s : MaxMinString d) (a : Fin d → ℝ) :
    ∃ net : Layer d 1, net.IsReLUMLP ∧ net.width ≤ d + 1 ∧ net.DimLE (d + 1) ∧
      ∀ x : Fin d → ℝ, (∀ i : Fin d, a i ≤ x i) → net.eval x 0 = s.eval x := by
  obtain ⟨net, wOut, bOut, sign, hmlp, hw, hdim, heval⟩ :=
    maxMinString_state_width_d_add_one s a
  refine ⟨net ⨟ mmOutDense wOut bOut sign, ⟨hmlp, trivial⟩, ?_,
    ⟨hdim, ⟨le_rfl, Nat.succ_le_succ (Nat.zero_le d)⟩⟩, fun x hax => ?_⟩
  · change max net.width 0 ≤ d + 1
    omega
  · simp only [Layer.eval_seq]
    rw [mmOutDense_eval]
    exact (heval x hax).2

/-- Recursive construction of a max-min string realizing the maximum of `n + 1` affine maps. -/
private def maxAffineString {d : ℕ} :
    {n : ℕ} → (Fin (n + 1) → Fin d → ℝ) → (Fin (n + 1) → ℝ) → MaxMinString d
  | 0, W, b => MaxMinString.affine (W 0) (b 0)
  | _ + 1, W, b =>
      MaxMinString.maxStep
        (maxAffineString (fun j => W j.castSucc) (fun j => b j.castSucc))
        (W (Fin.last _)) (b (Fin.last _))

private lemma sup'_fin_succ {n : ℕ} (f : Fin (n + 2) → ℝ) :
    Finset.univ.sup' Finset.univ_nonempty f =
      max (Finset.univ.sup' Finset.univ_nonempty fun j : Fin (n + 1) => f j.castSucc)
        (f (Fin.last (n + 1))) := by
  refine le_antisymm ?_ ?_
  · refine Finset.sup'_le _ _ fun j _ => ?_
    refine Fin.lastCases ?_ (fun i => ?_) j
    · exact le_max_right _ _
    · exact le_trans (Finset.le_sup' (f := fun k : Fin (n + 1) => f k.castSucc)
        (Finset.mem_univ i)) (le_max_left _ _)
  · refine max_le ?_ (Finset.le_sup' (f := f) (Finset.mem_univ _))
    refine Finset.sup'_le _ _ fun i _ => ?_
    exact Finset.le_sup' (f := f) (Finset.mem_univ i.castSucc)

private lemma maxAffineString_eval {d : ℕ} :
    ∀ {n : ℕ} (W : Fin (n + 1) → Fin d → ℝ) (b : Fin (n + 1) → ℝ) (x : Fin d → ℝ),
      (maxAffineString W b).eval x =
        Finset.univ.sup' Finset.univ_nonempty
          (fun j : Fin (n + 1) => (∑ i : Fin d, W j i * x i) + b j)
  | 0, W, b, x => by
    simp [maxAffineString, MaxMinString.eval]
  | n + 1, W, b, x => by
    simp only [maxAffineString, MaxMinString.eval]
    rw [maxAffineString_eval (fun j => W j.castSucc) (fun j => b j.castSucc) x]
    exact (sup'_fin_succ fun j : Fin (n + 2) => (∑ i : Fin d, W j i * x i) + b j).symm

/-- **Exact width-`(d + 1)` realization of convex piecewise-affine functions.** Every finite
pointwise maximum of `n + 1` affine functions on `ℝ^d` is realized identically on
`{x | ∀ i, a i ≤ x i}` by a native ReLU MLP `Layer d 1` with `width ≤ d + 1` and
`DimLE (d + 1)`. -/
theorem relu_convex_min_width_exact {d n : ℕ} (W : Fin (n + 1) → Fin d → ℝ)
    (b : Fin (n + 1) → ℝ) (a : Fin d → ℝ) :
    ∃ net : Layer d 1, net.IsReLUMLP ∧ net.width ≤ d + 1 ∧ net.DimLE (d + 1) ∧
      ∀ x : Fin d → ℝ, (∀ i : Fin d, a i ≤ x i) →
        net.eval x 0 =
          Finset.univ.sup' Finset.univ_nonempty
            (fun j : Fin (n + 1) => (∑ i : Fin d, W j i * x i) + b j) := by
  obtain ⟨net, hmlp, hw, hdim, heval⟩ :=
    maxMinString_exact_width_d_add_one (maxAffineString W b) a
  refine ⟨net, hmlp, hw, hdim, fun x hax => ?_⟩
  rw [heval x hax, maxAffineString_eval]

end MaxMinStrings

/-! ## 2. Density of Max-Min Strings via Radial-Peeling Paraboloids -/

section MaxMinDensity

/-- Insertion into a list sorted by a real-valued key `f`. -/
private noncomputable def insertBy {α : Type*} (f : α → ℝ) (x : α) : List α → List α
  | [] => [x]
  | y :: ys =>
      haveI := Classical.propDecidable
      if f x ≤ f y then x :: y :: ys else y :: insertBy f x ys

/-- Insertion sort on lists by a real-valued key `f`. -/
private noncomputable def sortBy {α : Type*} (f : α → ℝ) : List α → List α
  | [] => []
  | x :: xs => insertBy f x (sortBy f xs)

private lemma mem_insertBy {α : Type*} (f : α → ℝ) (x a : α) (l : List α) :
    a ∈ insertBy f x l ↔ a = x ∨ a ∈ l := by
  induction l with
  | nil => simp [insertBy]
  | cons y ys ih =>
    unfold insertBy
    split_ifs
    · simp only [List.mem_cons]
    · simp only [List.mem_cons, ih]
      tauto

private lemma mem_sortBy {α : Type*} (f : α → ℝ) (a : α) (l : List α) :
    a ∈ sortBy f l ↔ a ∈ l := by
  induction l with
  | nil => simp [sortBy]
  | cons x xs ih => simp [sortBy, mem_insertBy, ih]

private lemma pairwise_insertBy {α : Type*} (f : α → ℝ) (x : α) {l : List α}
    (hl : l.Pairwise (fun a b => f a ≤ f b)) :
    (insertBy f x l).Pairwise (fun a b => f a ≤ f b) := by
  induction l with
  | nil => simp [insertBy]
  | cons y ys ih =>
    rw [List.pairwise_cons] at hl
    rcases hl with ⟨hy, hys⟩
    unfold insertBy
    split_ifs with hxy
    · rw [List.pairwise_cons]
      refine ⟨fun z hz => ?_, List.pairwise_cons.mpr ⟨hy, hys⟩⟩
      rcases List.mem_cons.mp hz with rfl | hzs
      · exact hxy
      · exact le_trans hxy (hy z hzs)
    · rw [List.pairwise_cons]
      refine ⟨fun z hz => ?_, ih hys⟩
      rcases (mem_insertBy f x z ys).mp hz with rfl | hzs
      · exact le_of_not_ge hxy
      · exact hy z hzs

private lemma pairwise_sortBy {α : Type*} (f : α → ℝ) (l : List α) :
    (sortBy f l).Pairwise (fun a b => f a ≤ f b) := by
  induction l with
  | nil => simp [sortBy]
  | cons x xs ih => exact pairwise_insertBy f x ih

private lemma clamp_preserves_approx {y v A R ε : ℝ} (hε : 0 ≤ ε)
    (hv : |y - v| ≤ ε) (hA : A ≤ y) (hR : y ≤ R) :
    |y - min (max v A) R| ≤ ε := by
  rw [abs_le] at hv ⊢
  constructor
  · have h1 : max v A ≤ y + ε := max_le (by linarith) (by linarith)
    linarith [min_le_left (max v A) R]
  · have h2 : y - ε ≤ max v A := le_trans (by linarith) (le_max_left v A)
    have h3 : y - ε ≤ min (max v A) R := le_min h2 (by linarith)
    linarith

private lemma clamp_enforces_approx {y v A R ε : ℝ}
    (hA : y - ε ≤ A) (hAR : A ≤ R) (hR : R ≤ y + ε) :
    |y - min (max v A) R| ≤ ε := by
  rw [abs_le]
  constructor
  · linarith [min_le_right (max v A) R]
  · have h1 : A ≤ min (max v A) R := le_min (le_max_right v A) hAR
    linarith

/-- **Radial-peeling paraboloid approximation by max-min strings.** Every function `g` that is
`L`-Lipschitz in the Euclidean norm on a compact set `K ⊂ ℝ^d` is approximated uniformly within
`ε` on `K` by a `MaxMinString d`. -/
theorem maxMinString_approx_lipschitz {d : ℕ} {K : Set (Fin d → ℝ)} (hK : IsCompact K)
    {g : (Fin d → ℝ) → ℝ} {L : ℝ}
    (hg : ∀ x ∈ K, ∀ y ∈ K, |g x - g y| ≤ L * eucNorm (x - y))
    {ε : ℝ} (hε : 0 < ε) :
    ∃ s : MaxMinString d, ∀ x ∈ K, |g x - s.eval x| ≤ ε := by
  rcases K.eq_empty_or_nonempty with rfl | _
  · exact ⟨MaxMinString.affine 0 0, fun _ hx => False.elim hx⟩
  obtain ⟨R₀, hR₀⟩ := hK.exists_bound_of_continuousOn continuous_eucNorm.continuousOn
  let R : ℝ := max R₀ 1
  have hR_pos : 0 < R := lt_of_lt_of_le zero_lt_one (le_max_right R₀ 1)
  have hK_R : ∀ x ∈ K, eucNorm x ≤ R := fun x hx => by
    have h := hR₀ x hx
    rw [Real.norm_eq_abs, abs_of_nonneg (eucNorm_nonneg x)] at h
    exact le_trans h (le_max_left R₀ 1)
  let L' : ℝ := max L 1
  have hL'_pos : 0 < L' := lt_of_lt_of_le zero_lt_one (le_max_right L 1)
  have hg' : ∀ x ∈ K, ∀ y ∈ K, |g x - g y| ≤ L' * eucNorm (x - y) := fun x hx y hy =>
    le_trans (hg x hx y hy)
      (mul_le_mul_of_nonneg_right (le_max_left L 1) (eucNorm_nonneg _))
  let S : ℝ := 2 * L' ^ 2 / ε
  have hS_pos : 0 < S := div_pos (mul_pos two_pos (sq_pos_of_pos hL'_pos)) hε
  have hquad : ∀ t : ℝ, L' * t ≤ ε / 4 + (S / 2) * t ^ 2 := by
    intro t
    have hsq : 0 ≤ (L' * t - ε / 2) ^ 2 / ε := div_nonneg (sq_nonneg _) hε.le
    have hid : (S / 2) * t ^ 2 - L' * t + ε / 4 = (L' * t - ε / 2) ^ 2 / ε := by
      dsimp [S]
      field_simp [hε.ne']
      ring
    linarith
  let δ : ℝ := min (ε / (8 * L')) (min (ε / (8 * S * R)) (Real.sqrt (ε / (4 * S))))
  have hδ_pos : 0 < δ := by
    have h1 : 0 < ε / (8 * L') := div_pos hε (by positivity)
    have h2 : 0 < ε / (8 * S * R) := div_pos hε (by positivity)
    have h3 : 0 < Real.sqrt (ε / (4 * S)) := Real.sqrt_pos.mpr (div_pos hε (by positivity))
    exact lt_min h1 (lt_min h2 h3)
  have hLδ : L' * δ ≤ ε / 8 := by
    have h1 : δ ≤ ε / (8 * L') := min_le_left _ _
    calc L' * δ ≤ L' * (ε / (8 * L')) := mul_le_mul_of_nonneg_left h1 hL'_pos.le
      _ = ε / 8 := by field_simp [hL'_pos.ne']
  have hSRδ : S * R * δ ≤ ε / 8 := by
    have h1 : δ ≤ ε / (8 * S * R) := le_trans (min_le_right _ _) (min_le_left _ _)
    have hSR_pos : 0 < S * R := mul_pos hS_pos hR_pos
    calc S * R * δ ≤ S * R * (ε / (8 * S * R)) := mul_le_mul_of_nonneg_left h1 hSR_pos.le
      _ = ε / 8 := by field_simp [hS_pos.ne', hR_pos.ne']
  have hSδ2 : S * δ ^ 2 / 2 ≤ ε / 8 := by
    have h1 : δ ≤ Real.sqrt (ε / (4 * S)) := le_trans (min_le_right _ _) (min_le_right _ _)
    have h2 : δ ^ 2 ≤ ε / (4 * S) := by
      calc δ ^ 2 ≤ (Real.sqrt (ε / (4 * S))) ^ 2 :=
            pow_le_pow_left₀ hδ_pos.le h1 2
        _ = ε / (4 * S) := Real.sq_sqrt (div_nonneg hε.le (by positivity))
    calc S * δ ^ 2 / 2 ≤ S * (ε / (4 * S)) / 2 := by nlinarith
      _ = ε / 8 := by field_simp [hS_pos.ne']; ring
  -- Extract a finite `δ`-net of `K` and sort centers by nondecreasing Euclidean norm.
  let U : K → Set (Fin d → ℝ) := fun p => {x | eucNorm (x - p.1) < δ}
  have hU_open : ∀ p : K, IsOpen (U p) := fun p =>
    isOpen_lt (continuous_eucNorm.comp (continuous_id.sub continuous_const)) continuous_const
  have hU_cover : K ⊆ ⋃ p : K, U p := fun x hx =>
    Set.mem_iUnion.mpr ⟨⟨x, hx⟩, by simpa [U, eucNorm_zero] using hδ_pos⟩
  obtain ⟨t, ht⟩ := hK.elim_finite_subcover U hU_open hU_cover
  let ps : List (Fin d → ℝ) := t.toList.map Subtype.val
  let sorted : List (Fin d → ℝ) := sortBy eucNorm ps
  have hsorted_K : ∀ p ∈ sorted, p ∈ K := by
    intro p hp
    have hps : p ∈ ps := (mem_sortBy eucNorm p ps).mp hp
    rcases List.mem_map.mp hps with ⟨q, _, rfl⟩
    exact q.2
  have hsorted_cover : ∀ x ∈ K, ∃ p ∈ sorted, eucNorm (x - p) < δ := by
    intro x hx
    have hmem := ht hx
    simp only [Set.mem_iUnion, exists_prop] at hmem
    rcases hmem with ⟨q, hqt, hxq⟩
    refine ⟨q.1, (mem_sortBy eucNorm q.1 ps).mpr ?_, hxq⟩
    exact List.mem_map.mpr ⟨q, Finset.mem_toList.mpr hqt, rfl⟩
  -- Tangent affine lower floor `A_p` and upper ceiling `R_p` at each center `p`.
  let wA : (Fin d → ℝ) → (Fin d → ℝ) := fun p i => S * p i
  let bA : (Fin d → ℝ) → ℝ := fun p => g p - 3 * ε / 4 - S * sqNorm p
  let wR : (Fin d → ℝ) → (Fin d → ℝ) := fun p i => -(S * p i)
  let bR : (Fin d → ℝ) → ℝ := fun p => g p + 3 * ε / 4 + S * sqNorm p
  have hA_eval : ∀ p x : Fin d → ℝ,
      (∑ i : Fin d, wA p i * x i) + bA p = g p - 3 * ε / 4 - S * (sqNorm p - dot p x) := by
    intro p x
    have hsum : ∑ i : Fin d, wA p i * x i = S * dot p x := by
      unfold dot
      rw [Finset.mul_sum]
      refine Finset.sum_congr rfl fun i _ => by dsimp [wA]; ring
    rw [hsum]
    dsimp [bA]
    ring
  have hR_eval : ∀ p x : Fin d → ℝ,
      (∑ i : Fin d, wR p i * x i) + bR p = g p + 3 * ε / 4 + S * (sqNorm p - dot p x) := by
    intro p x
    have hsum : ∑ i : Fin d, wR p i * x i = -(S * dot p x) := by
      unfold dot
      rw [Finset.mul_sum, ← Finset.sum_neg_distrib]
      refine Finset.sum_congr rfl fun i _ => by dsimp [wR]; ring
    rw [hsum]
    dsimp [bR]
    ring
  have hsafe : ∀ {p x : Fin d → ℝ}, p ∈ K → x ∈ K → eucNorm x ≤ eucNorm p + δ →
      ((∑ i : Fin d, wA p i * x i) + bA p ≤ g x) ∧
      (g x ≤ (∑ i : Fin d, wR p i * x i) + bR p) := by
    intro p x hp hx hrad
    rw [hA_eval, hR_eval]
    have hsq_x : sqNorm x ≤ sqNorm p + 2 * R * δ + δ ^ 2 := by
      have hpR : eucNorm p ≤ R := hK_R p hp
      have hsq_le : eucNorm x ^ 2 ≤ (eucNorm p + δ) ^ 2 :=
        pow_le_pow_left₀ (eucNorm_nonneg x) hrad 2
      rw [sq_eucNorm] at hsq_le
      have hsq_p : eucNorm p ^ 2 = sqNorm p := sq_eucNorm p
      nlinarith
    have hid := two_mul_sqNorm_sub_dot p x
    have hparab : S * (sqNorm p - dot p x) ≥ L' * eucNorm (x - p) - ε / 2 := by
      have h1 : sqNorm p - dot p x ≥ sqNorm (x - p) / 2 - R * δ - δ ^ 2 / 2 := by linarith
      have h2 : S * (sqNorm p - dot p x) ≥
          (S / 2) * sqNorm (x - p) - S * R * δ - S * δ ^ 2 / 2 := by
        nlinarith
      have hq := hquad (eucNorm (x - p))
      rw [sq_eucNorm] at hq
      linarith
    have hlip := abs_le.mp (hg' x hx p hp)
    constructor <;> linarith
  have htight : ∀ {p x : Fin d → ℝ}, p ∈ K → x ∈ K → eucNorm (x - p) < δ →
      (g x - ε ≤ (∑ i : Fin d, wA p i * x i) + bA p) ∧
      ((∑ i : Fin d, wR p i * x i) + bR p ≤ g x + ε) := by
    intro p x hp hx hball
    rw [hA_eval, hR_eval]
    have hcs : |sqNorm p - dot p x| ≤ R * δ := by
      rw [← dot_sub_self_right p x]
      calc |dot p (p - x)|
          ≤ eucNorm p * eucNorm (p - x) := abs_dot_le_eucNorm_mul p (p - x)
        _ = eucNorm p * eucNorm (x - p) := by rw [eucNorm_sub_comm]
        _ ≤ R * δ :=
            mul_le_mul (hK_R p hp) hball.le (eucNorm_nonneg _) hR_pos.le
    have hS_bd : |S * (sqNorm p - dot p x)| ≤ ε / 8 := by
      rw [abs_mul, abs_of_pos hS_pos]
      calc S * |sqNorm p - dot p x| ≤ S * (R * δ) := mul_le_mul_of_nonneg_left hcs hS_pos.le
        _ = S * R * δ := by ring
        _ ≤ ε / 8 := hSRδ
    have hS_le := abs_le.mp hS_bd
    have hlip_bd : |g x - g p| ≤ ε / 8 :=
      le_trans (hg' x hx p hp)
        (le_trans (mul_le_mul_of_nonneg_left hball.le hL'_pos.le) hLδ)
    have hlip := abs_le.mp hlip_bd
    constructor <;> linarith
  -- Fold the radial-peeling clamp over the sorted list of centers.
  let step : MaxMinString d → (Fin d → ℝ) → MaxMinString d := fun s p =>
    MaxMinString.minStep (MaxMinString.maxStep s (wA p) (bA p)) (wR p) (bR p)
  have hfold : ∀ l : List (Fin d → ℝ),
      (∀ p ∈ l, p ∈ K) →
      l.Pairwise (fun p q => eucNorm p ≤ eucNorm q) →
      ∀ x ∈ K, (∃ p ∈ l, eucNorm (x - p) < δ) →
        |g x - (l.foldl step (MaxMinString.affine 0 0)).eval x| ≤ ε := by
    intro l
    induction l using List.reverseRecOn with
    | nil =>
      intro _ _ _ _ ⟨_, hp, _⟩
      exact False.elim (List.not_mem_nil hp)
    | append_singleton l' p ih =>
      intro hlK hlP x hx ⟨q, hq_mem, hq_ball⟩
      rw [List.foldl_append, List.foldl_cons, List.foldl_nil]
      simp only [step, MaxMinString.eval]
      have hpK : p ∈ K := hlK p (by simp)
      have hl'K : ∀ r ∈ l', r ∈ K := fun r hr => hlK r (List.mem_append_left _ hr)
      rw [List.pairwise_append] at hlP
      rcases hlP with ⟨hl'P, _, hle_p⟩
      rcases List.mem_append.mp hq_mem with hq_l' | hq_p
      · have hprev := ih hl'K hl'P x hx ⟨q, hq_l', hq_ball⟩
        have hqp : eucNorm q ≤ eucNorm p := hle_p q hq_l' p List.mem_cons_self
        have hrad : eucNorm x ≤ eucNorm p + δ := by
          have htri := eucNorm_le_add_eucNorm_sub x q
          linarith
        obtain ⟨hA_le, hR_ge⟩ := hsafe hpK hx hrad
        exact clamp_preserves_approx hε.le hprev hA_le hR_ge
      · have hqp : q = p := by simpa using hq_p
        subst hqp
        have hrad : eucNorm x ≤ eucNorm q + δ := by
          have htri := eucNorm_le_add_eucNorm_sub x q
          linarith
        obtain ⟨hA_le, hR_ge⟩ := hsafe hpK hx hrad
        obtain ⟨hA_ge, hR_le⟩ := htight hpK hx hq_ball
        exact clamp_enforces_approx hA_ge (le_trans hA_le hR_ge) hR_le
  refine ⟨sorted.foldl step (MaxMinString.affine 0 0), fun x hx => ?_⟩
  exact hfold sorted hsorted_K (pairwise_sortBy eucNorm ps) x hx (hsorted_cover x hx)

/-- **Uniform density of max-min strings in `C(K, ℝ)`.** For every dimension `d : ℕ`, compact
`K ⊂ ℝ^d`, continuous `f` on `K`, and `ε > 0`, there is a `MaxMinString d` uniformly
approximating `f` within `ε` on `K`. -/
theorem maxMinString_uat {d : ℕ} {K : Set (Fin d → ℝ)} (hK : IsCompact K)
    (f : (Fin d → ℝ) → ℝ) (hf : ContinuousOn f K) {ε : ℝ} (hε : 0 < ε) :
    ∃ s : MaxMinString d, ∀ x ∈ K, |f x - s.eval x| < ε := by
  obtain ⟨u, hu, hfu⟩ := relu_uat hK f hf (half_pos hε)
  obtain ⟨m, W, b, c, hnet⟩ := hu
  let shallowNet : Layer d 1 := Layer.shallowScalar relu W b c
  have hlip := Layer.lipschitzWith_of_isReLU (Layer.shallowScalar_isReLUMLP W b c).isReLU
  let L : ℝ := (shallowNet.reluLipConst : ℝ)
  have hu_lip : ∀ x ∈ K, ∀ y ∈ K, |u x - u y| ≤ L * eucNorm (x - y) := by
    intro x _ y _
    rw [← hnet x, ← hnet y]
    have h1 : |shallowNet.eval x 0 - shallowNet.eval y 0| ≤
        dist (shallowNet.eval x) (shallowNet.eval y) := by
      simpa only [Real.dist_eq] using dist_le_pi_dist (shallowNet.eval x) (shallowNet.eval y) 0
    have h2 : dist (shallowNet.eval x) (shallowNet.eval y) ≤ L * dist x y :=
      hlip.dist_le_mul x y
    have h3 : dist x y ≤ eucNorm (x - y) := by
      rw [dist_eq_norm]
      exact norm_inf_le_eucNorm (x - y)
    exact le_trans h1
      (le_trans h2 (mul_le_mul_of_nonneg_left h3 shallowNet.reluLipConst.coe_nonneg))
  obtain ⟨s, hus⟩ := maxMinString_approx_lipschitz hK hu_lip (half_pos hε)
  refine ⟨s, fun x hx => ?_⟩
  calc |f x - s.eval x|
      = |(f x - u x) + (u x - s.eval x)| := by ring_nf
    _ ≤ |f x - u x| + |u x - s.eval x| := abs_add_le _ _
    _ < ε / 2 + ε / 2 := add_lt_add_of_lt_of_le (hfu x hx) (hus x hx)
    _ = ε := add_halves ε

end MaxMinDensity

/-! ## 3. Exact Minimum-Width `d + 1` Native ReLU MLP UAT -/

section MinWidthUAT

/-- **Exact minimum-width `d + 1` ReLU MLP Universal Approximation Theorem** (Hanin & Sellke
2017; Park et al. 2021). For every input dimension `d : ℕ`, compact subset `K ⊂ ℝ^d`,
continuous function `f` on `K`, and `ε > 0`, there exists a native ReLU MLP `net : Layer d 1`
with width and all intermediate signal dimensions at most `d + 1` (`net.width ≤ d + 1` and
`net.DimLE (d + 1)`) uniformly approximating `f` within `ε` on `K`. -/
theorem relu_min_width_uat {d : ℕ} {K : Set (Fin d → ℝ)} (hK : IsCompact K)
    (f : (Fin d → ℝ) → ℝ) (hf : ContinuousOn f K) {ε : ℝ} (hε : 0 < ε) :
    ∃ net : Layer d 1, net.IsReLUMLP ∧ net.width ≤ d + 1 ∧ net.DimLE (d + 1) ∧
      ∀ x ∈ K, |f x - net.eval x 0| < ε := by
  obtain ⟨s, hs⟩ := maxMinString_uat hK f hf hε
  obtain ⟨R, hR⟩ := hK.isBounded.subset_closedBall (0 : Fin d → ℝ)
  obtain ⟨net, hmlp, hw, hdim, heval⟩ := maxMinString_exact_width_d_add_one s (fun _ => -R)
  refine ⟨net, hmlp, hw, hdim, fun x hx => ?_⟩
  have hax : ∀ i : Fin d, -R ≤ x i := by
    intro i
    have hnorm : ‖x‖ ≤ R := mem_closedBall_zero_iff.mp (hR hx)
    have hi : |x i| ≤ R := le_trans (norm_le_pi_norm x i) hnorm
    exact (abs_le.mp hi).1
  rw [heval x hax]
  exact hs x hx

/-- **Width-`2` 1D ReLU MLP Universal Approximation Theorem.** Every continuous function on a
closed interval `[a, b]` is uniformly approximated by native `Layer 1 1` ReLU MLPs with width
and signal dimension at most `2` (`net.width ≤ 2`, `net.DimLE 2`). Together with
`RigorousNN.FNN.relu_width_one_not_universal` (width `1` is never universal), this establishes
width `2` as the exact minimum universal width in dimension `1`. -/
theorem relu_width_two_uat_oneDim (a b : ℝ) (g : ℝ → ℝ)
    (hg : ContinuousOn g (Set.Icc a b)) {ε : ℝ} (hε : 0 < ε) :
    ∃ net : Layer 1 1, net.IsReLUMLP ∧ net.width ≤ 2 ∧ net.DimLE 2 ∧
      ∀ x ∈ Set.Icc a b, |g x - net.eval (fun _ => x) 0| < ε := by
  let φ : ℝ → (Fin 1 → ℝ) := fun t _ => t
  have hφ : Continuous φ := continuous_pi fun _ => continuous_id
  have hK : IsCompact (φ '' Set.Icc a b) := isCompact_Icc.image hφ
  have hf : ContinuousOn (fun x : Fin 1 → ℝ => g (x 0)) (φ '' Set.Icc a b) :=
    hg.comp (continuous_apply 0).continuousOn (by rintro _ ⟨t, ht, rfl⟩; exact ht)
  obtain ⟨net, hmlp, hw, hdim, hbd⟩ := relu_min_width_uat hK _ hf hε
  exact ⟨net, hmlp, hw, hdim, fun x hx => hbd (φ x) ⟨x, hx, rfl⟩⟩

end MinWidthUAT

end FNN
end RigorousNN
