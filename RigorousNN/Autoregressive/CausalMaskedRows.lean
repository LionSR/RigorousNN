/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
module

public import RigorousNN.Autoregressive.SoftmaxCollapse
public import RigorousNN.Autoregressive.AttentionDimension

/-!
# Softmax on a causal prefix with a shared reference key

At position i the visible keys are the reference and sites 0 through i.
The rows have different lengths. Subtracting the reference key from the
ordinary keys turns equality of probabilities into equality of a triangular
part of a matrix. A uniform error on that part controls every bounded value
read at every prefix, independently of prefix length.
-/

@[expose] public section

open Matrix
open scoped BigOperators Matrix

namespace RigorousNN.Autoregressive.CausalDiagonal

/-- The reference key is `none`. The ordinary keys are local prefix coordinates. -/
abbrev Visible {n : ℕ} (i : Fin n) := Option (Fin (i.val + 1))

def site {n : ℕ} (i : Fin n) (j : Fin (i.val + 1)) : Fin n := j.castLE i.isLt

theorem site_le {n : ℕ} (i : Fin n) (j : Fin (i.val + 1)) : site i j ≤ i := Nat.le_of_lt_succ j.isLt

/-- Restrict a complete centered logit matrix to the actual visible sites.
No score of a future key enters normalization. -/
def visibleScores {n : ℕ} (M : Matrix (Fin n) (Fin n) ℝ) (i : Fin n) : Visible i → ℝ
  | none => 0
  | some j => M i (site i j)

/-- An additive score on the current key, with zero score for the reference and history. -/
def selfBias (n : ℕ) (a : ℝ) : Matrix (Fin n) (Fin n) ℝ :=
  Matrix.of fun i j => if i = j then a else 0

/-- Row normalization at the actual prefix length. -/
noncomputable def probabilities {J : Type*} [Fintype J] (s : J → ℝ) : J → ℝ :=
  fun j => Real.exp (s j) / ∑ k, Real.exp (s k)

noncomputable def causalRows {n : ℕ} (M : Matrix (Fin n) (Fin n) ℝ) (i : Fin n) :=
  probabilities (visibleScores M i)

/-- Raw learned position queries and keys, with an independently learned reference key. -/
noncomputable def learnedRows {n d : ℕ} (Q K : Matrix (Fin n) (Fin d) ℝ) (ref : Fin d → ℝ)
    (i : Fin n) : Visible i → ℝ :=
  probabilities (fun j => Q i ⬝ᵥ (j.elim ref fun k => K (site i k)))

/-- Subtract the same reference key in every key coordinate. -/
def relativeKeys {n d : ℕ} (K : Matrix (Fin n) (Fin d) ℝ) (ref : Fin d → ℝ) :
    Matrix (Fin n) (Fin d) ℝ := Matrix.of fun j h => K j h - ref h

private theorem probabilities_shift {J : Type*} [Fintype J] (s : J → ℝ) (b : ℝ) :
    probabilities (fun j => s j + b) = probabilities s := by
  funext j
  simp only [probabilities, Real.exp_add, ← Finset.sum_mul]
  exact mul_div_mul_right _ _ (Real.exp_pos b).ne'

/-- Standard finite dot-product attention agrees with zero-reference attention after
key subtraction. The reference is present at every site, including the first. -/
theorem learnedRows_eq {n d : ℕ} (Q K : Matrix (Fin n) (Fin d) ℝ) (ref : Fin d → ℝ)
    (i : Fin n) :
    learnedRows Q K ref i = causalRows (Q * (relativeKeys K ref).transpose) i := by
  let M := Q * (relativeKeys K ref).transpose
  have h (j : Visible i) :
      Q i ⬝ᵥ (j.elim ref fun k => K (site i k)) = visibleScores M i j + Q i ⬝ᵥ ref := by
    cases j with
    | none => simp [visibleScores]
    | some j =>
      change Q i ⬝ᵥ K (site i j) = _ + _
      simp only [visibleScores, M, Matrix.mul_apply, relativeKeys, Matrix.transpose_apply,
        Matrix.of_apply, dotProduct, mul_sub, Finset.sum_sub_distrib, sub_add_cancel]
  exact (congrArg probabilities (funext h)).trans (probabilities_shift _ _)

private theorem logContrast {J : Type*} [Fintype J] (s : J → ℝ) (j ref : J) :
    Real.log (probabilities s j) - Real.log (probabilities s ref) = s j - s ref := by
  have hden : 0 < ∑ k, Real.exp (s k) := (Real.exp_pos (s ref)).trans_le
    (Finset.single_le_sum (fun k _ => (Real.exp_pos (s k)).le) (Finset.mem_univ ref))
  simp [probabilities, Real.log_div (Real.exp_pos _).ne' hden.ne', Real.log_exp]

/-- The observable data are precisely the lower triangle; no choice for an
invisible upper-triangular entry affects a probability. -/
theorem causalRows_eq_iff {n : ℕ} (M N : Matrix (Fin n) (Fin n) ℝ) :
    (∀ i, causalRows M i = causalRows N i) ↔ ∀ i j, j ≤ i → M i j = N i j := by
  constructor
  · intro h i j hj
    let k : Fin (i.val+1) := ⟨j.val, Nat.lt_succ_of_le hj⟩
    have hM := logContrast (visibleScores M i) (some k) none
    have hN := logContrast (visibleScores N i) (some k) none
    change Real.log (causalRows M i (some k)) - Real.log (causalRows M i none) = _ at hM
    rw [h i] at hM
    have e := hM.symm.trans hN
    have hk : site i k = j := Fin.ext rfl
    simpa only [visibleScores, sub_zero, hk] using e
  · intro h i
    apply congrArg probabilities
    funext j
    cases j with
    | none => rfl
    | some j => exact h i (site i j) (site_le ..)

/-- A matrix error bounded on the lower triangle bounds every visible scalar
value read in [-1,1], even on the longest row. -/
theorem prefix_read_error {n : ℕ} (M N : Matrix (Fin n) (Fin n) ℝ) {δ : ℝ} (hδ : 0 ≤ δ)
    (i : Fin n) (h : ∀ j, j ≤ i → |M i j - N i j| ≤ δ)
    (v : Visible i → ℝ) (hv : ∀ j, |v j| ≤ 1) :
    |softmaxAverage (visibleScores M i) v - softmaxAverage (visibleScores N i) v| ≤ δ := by
  have hs (j : Visible i) : |visibleScores M i j - (visibleScores N i j + 0)| ≤ δ := by
    cases j with
    | none => simpa [visibleScores] using hδ
    | some k => simpa [visibleScores] using h (site i k) (site_le ..)
  have hb := Streaming.softmax_perturbation _ _ v v 0 δ 0 hδ hs hv (by simp)
  simp only [zero_add] at hb
  apply hb.trans
  have hg := Collapse.gain_le_quarter (D := 2*δ) (by positivity)
  rw [Collapse.contrastGain, show 2*δ/2 = δ by ring] at hg
  linarith

/-- Uniform error for every causal value probe. -/
theorem causal_read_error {n : ℕ} (M N : Matrix (Fin n) (Fin n) ℝ) {δ : ℝ} (hδ : 0 ≤ δ)
    (h : ∀ i j, j ≤ i → |M i j - N i j| ≤ δ)
    (i : Fin n) (v : Visible i → ℝ) (hv : ∀ j, |v j| ≤ 1) :
    |softmaxAverage (visibleScores M i) v - softmaxAverage (visibleScores N i) v| ≤ δ :=
  prefix_read_error M N hδ i (h i) v hv

end RigorousNN.Autoregressive.CausalDiagonal
