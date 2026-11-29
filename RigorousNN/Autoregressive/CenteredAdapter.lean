/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
module

public import RigorousNN.Autoregressive.CalibrationGeometry

/-!
# Spectral certificates for cross-entropy on a frozen head

One projected singular-value calculation supplies an attained squared score
error, an upper bound on the cross-entropy of the fitted head, and a lower
bound on the cross-entropy of every rank-limited competitor with a given
probability floor. All comparisons use scores centered across the visible keys.
-/

@[expose] public section

open Matrix
open scoped BigOperators Matrix

namespace RigorousNN.Autoregressive.Attention

/-- Subtract the mean score before comparing two rows of logits. -/
noncomputable def scoreProjection (n : ℕ) : Matrix (Fin n) (Fin n) ℝ :=
  1 - Matrix.of (fun _ _ => (n : ℝ)⁻¹)

theorem mul_scoreProjection {m n : ℕ} (A : Matrix (Fin m) (Fin n) ℝ) (i j) :
    (A * scoreProjection n) i j = centerScores (A i) j := by
  rw [scoreProjection, Matrix.mul_sub, Matrix.mul_one]
  simp [Matrix.mul_apply, centerScores, scoreMean, div_eq_mul_inv, Finset.sum_mul]

private theorem centerScores_shift {n : ℕ} (hn : 0 < n) (v : Fin n → ℝ) (a : ℝ) :
    centerScores (fun j => v j - a) = centerScores v := by
  have hn' : (n : ℝ) ≠ 0 := by positivity
  funext j
  simp only [centerScores, scoreMean, Finset.sum_sub_distrib, Finset.sum_const, Finset.card_univ,
    Fintype.card_fin, nsmul_eq_mul]
  field_simp
  ring

noncomputable def logScores {m n : ℕ} (P : Matrix (Fin m) (Fin n) ℝ) : Matrix (Fin m) (Fin n) ℝ :=
  P.map Real.log

/-- Positivity and normalization of the frozen-data softmax read. -/
theorem projectedHead_row {m n p d : ℕ} (X : Matrix (Fin m) (Fin p) ℝ)
    (W : Matrix (Fin p) (Fin d) ℝ) (K : Matrix (Fin n) (Fin d) ℝ) (ref : Fin n) (i : Fin m) :
    (∀ j, 0 < projectedHead X W K i j) ∧ ∑ j, projectedHead X W K i j = 1 := by
  let A := X * W * K.transpose
  have hden : 0 < ∑ j, Real.exp (A i j) :=
    (Real.exp_pos (A i ref)).trans_le
      (Finset.single_le_sum (fun j _ => (Real.exp_pos (A i j)).le) (Finset.mem_univ ref))
  refine ⟨fun j => div_pos (Real.exp_pos _) hden, ?_⟩
  change ∑ j, softmax A i j = 1
  simp [softmax, div_eq_mul_inv, ← Finset.sum_mul, hden.ne']

/-- The observable two-sided matrix loss is the sum of the squared centered
log-ratio errors in the actual probability rows. -/
theorem centered_adapter_loss {m n p d : ℕ} (X : Matrix (Fin m) (Fin p) ℝ)
    (W B : Matrix (Fin p) (Fin d) ℝ) (K : Matrix (Fin n) (Fin d) ℝ)
    (P : Matrix (Fin m) (Fin n) ℝ) (ref : Fin n) :
    let Y := K.transpose * scoreProjection n
    let R := (logScores P - X * W * K.transpose) * scoreProjection n
    let Q := projectedHead X (W + B) K
    fitLoss R (X * B * Y) = ∑ i, ∑ j,
      (centerScores (fun l => Real.log (Q i l) - Real.log (P i l)) j)^2 := by
  let A := X * (W + B) * K.transpose
  let Q := projectedHead X (W + B) K
  let Y := K.transpose * scoreProjection n
  let R := (logScores P - X * W * K.transpose) * scoreProjection n
  let D (i : Fin m) (j : Fin n) := Real.log (Q i j) - Real.log (P i j)
  let C i := centerScores (D i)
  have hden (i : Fin m) : 0 < ∑ j, Real.exp (A i j) :=
    (Real.exp_pos (A i ref)).trans_le
      (Finset.single_le_sum (fun j _ => (Real.exp_pos (A i j)).le) (Finset.mem_univ ref))
  have hn : 0 < n := by have := ref.isLt; omega
  have hlog (i) : C i = centerScores ((A - logScores P) i) := by
    have hde : D i = fun j => (A - logScores P) i j - Real.log (∑ l, Real.exp (A i l)) := by
      funext j
      change Real.log (Real.exp (A i j) / _) - _ = (A i j - Real.log (P i j)) - _
      rw [Real.log_div (Real.exp_pos _).ne' (hden i).ne', Real.log_exp]
      ring
    exact (congrArg centerScores hde).trans (centerScores_shift hn _ _)
  have hmat : X * B * Y - R = (A - logScores P) * scoreProjection n := by
    simp only [A, Y, R, Matrix.sub_mul, Matrix.add_mul, Matrix.mul_add, Matrix.mul_assoc]
    abel
  change fitLoss R (X * B * Y) = ∑ i, ∑ j, (C i j)^2
  rw [fitLoss, frobPair_eq_sum]
  apply Finset.sum_congr rfl
  intro i _
  apply Finset.sum_congr rfl
  intro j _
  rw [hlog, ← mul_scoreProjection, ← hmat]
  simp only [Matrix.sub_apply]
  ring

/-- The cross-entropy bounds apply to the exact residual fit measured in the
two-sided centered design, for any update on the fixed inputs and keys. -/
theorem centered_adapter_KL {m n p d : ℕ} (X : Matrix (Fin m) (Fin p) ℝ)
    (W B : Matrix (Fin p) (Fin d) ℝ) (K : Matrix (Fin n) (Fin d) ℝ)
    (P : Matrix (Fin m) (Fin n) ℝ) (ref : Fin n)
    (hp : ∀ i j, 0 < P i j) (hs : ∀ i, ∑ j, P i j = 1)
    {a : ℝ} (ha : 0 ≤ a) (hf : ∀ i j, a ≤ min (P i j) (projectedHead X (W + B) K i j)) :
    let Y := K.transpose * scoreProjection n
    let R := (logScores P - X * W * K.transpose) * scoreProjection n
    let Q := projectedHead X (W + B) K
    let e := fitLoss R (X * B * Y)
    a / 2 * e ≤ ∑ i, rowKL (P i) (Q i) ∧ ∑ i, rowKL (P i) (Q i) ≤ e / 4 := by
  let Q := projectedHead X (W + B) K
  have prob := projectedHead_row X (W + B) K ref
  have hrow i := centered_KL_bounds ref (P i) (Q i) (hp i) (prob i).1 (hs i) (prob i).2 ha (hf i)
  dsimp only
  rw [centered_adapter_loss X W B K P ref, Finset.mul_sum, Finset.sum_div]
  exact ⟨Finset.sum_le_sum (fun i _ => (hrow i).1), Finset.sum_le_sum (fun i _ => (hrow i).2)⟩

/-- One pair of frozen-design lifts works for every target distribution and rank.
The lower certificate is conditional on positive mass in both rows. The upper
certificate on the fitted head requires only strictly positive target probabilities. -/
theorem centered_adapter_spectral_KL {m n p d : ℕ} (X : Matrix (Fin m) (Fin p) ℝ)
    (W : Matrix (Fin p) (Fin d) ℝ) (K : Matrix (Fin n) (Fin d) ℝ) (ref : Fin n) :
    let Y := K.transpose * scoreProjection n
    ∃ (G : Matrix (Fin p) (Fin m) ℝ) (H : Matrix (Fin n) (Fin d) ℝ),
      ∀ (P : Matrix (Fin m) (Fin n) ℝ), (∀ i j, 0 < P i j) → (∀ i, ∑ j, P i j = 1) →
      ∀ r : ℕ, let R := (logScores P - X * W * K.transpose) * scoreProjection n
        let C := (X * G) * R * (H * Y)
        let e := fitLoss R C + singularTail C r
        (∃ B, B.rank ≤ r ∧ fitLoss R (X * B * Y) = e ∧
          (∑ i, rowKL (P i) (projectedHead X (W + B) K i)) ≤ e / 4) ∧
        (∀ (B : Matrix (Fin p) (Fin d) ℝ), B.rank ≤ r → ∀ a : ℝ, 0 ≤ a →
          (∀ i j, a ≤ min (P i j) (projectedHead X (W + B) K i j)) →
          a / 2 * e ≤ ∑ i, rowKL (P i) (projectedHead X (W + B) K i)) := by
  let Y := K.transpose * scoreProjection n
  obtain ⟨G, H, h⟩ := exists_optimal_spectral_adapter X Y
  refine ⟨G, H, fun P hp hs r => ?_⟩
  let R := (logScores P - X * W * K.transpose) * scoreProjection n
  obtain ⟨B, hb, he, hmin⟩ := h R r
  constructor
  · refine ⟨B, hb, he, ?_⟩
    have hf (i j) : 0 ≤ min (P i j) (projectedHead X (W + B) K i j) := by
      refine le_min (hp i j).le ?_
      apply div_nonneg (Real.exp_pos _).le
      exact Finset.sum_nonneg fun _ _ => (Real.exp_pos _).le
    exact (centered_adapter_KL X W B K P ref hp hs le_rfl hf).2.trans_eq (congrArg (· / 4) he)
  · intro Z hz a ha hf
    have hbound := (centered_adapter_KL X W Z K P ref hp hs ha hf).1
    exact (mul_le_mul_of_nonneg_left (he ▸ hmin Z hz) (by positivity : 0 ≤ a / 2)).trans hbound

end RigorousNN.Autoregressive.Attention
