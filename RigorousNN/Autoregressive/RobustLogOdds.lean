/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
module

public import RigorousNN.Autoregressive.AttentionDimension
public import RigorousNN.Autoregressive.RampRank

/-!
# Robust width separation in reference log odds

The two strictly positive feature coordinates generate a positional softplus
kernel. At scale `t`, its reference log odds differ entrywise by at most
`log 2` from a triangular ramp of slope `t`. A uniform log-odds error
bound therefore gives a quantitative lower bound on softmax key dimension.
-/

@[expose] public section

namespace RigorousNN.Autoregressive.Attention

/-- Normalization cancels in log odds. Both softplus corrections lie in
the interval from zero to `log 2`, so subtracting the reference changes
the ramp by at most `log 2`. -/
theorem softplus_logOdds_ramp {n : ℕ} {t : ℝ} (ht : 0 ≤ t) (i j : Fin n) :
    |logOdds (softmax (softplusScores n t)) 0 i j.succ -
      t * max 0 ((j.val : ℝ) + 1 - i.val)| ≤ Real.log 2 := by
  rw [logOdds_softmax]
  simp only [Matrix.of_apply, softplusScores, Fin.val_succ, Nat.cast_add, Nat.cast_one,
    Fin.val_zero, Nat.cast_zero, zero_sub]
  have base := softplus_bounds (t * -(i.val : ℝ))
  have point := softplus_bounds (t * ((j.val : ℝ) + 1 - i.val))
  rw [max_eq_left (mul_nonpos_of_nonneg_of_nonpos ht (neg_nonpos.mpr (Nat.cast_nonneg _)))] at base
  have he : max 0 (t * ((j.val : ℝ) + 1 - i.val)) =
      t * max 0 ((j.val : ℝ) + 1 - i.val) := by rw [mul_max_of_nonneg _ _ ht, mul_zero]
  rw [he] at point
  exact abs_le.mpr ⟨by linarith [base.2, point.1], by linarith [base.1, point.2]⟩

/-- At a scale above the displayed threshold, every head approximating all
reference log odds within `ε` must have full row dimension. -/
theorem softplus_logOdds_require_width {n r : ℕ} {ε t : ℝ} (hε : 0 ≤ ε)
    (hgap : 4 * (n : ℝ) * (ε + Real.log 2) < t)
    (U : Matrix (Fin n) (Fin r) ℝ) (V : Matrix (Fin (n + 1)) (Fin r) ℝ)
    (happrox : ∀ i j, |logOdds (softmax (U * V.transpose)) 0 i j -
      logOdds (softmax (softplusScores n t)) 0 i j| ≤ ε) : n ≤ r := by
  have hδ := add_nonneg hε (Real.log_nonneg (by norm_num : (1 : ℝ) ≤ 2))
  have ht : 0 ≤ t := le_trans (by positivity) hgap.le
  let L := logOdds (softmax (U * V.transpose)) 0
  have hminor : (L.submatrix id Fin.succ).rank = n := by
    apply stable_ramp_rank _ hδ hgap
    intro i j
    change |L i j.succ - t * max 0 ((j.val : ℝ) + 1 - i.val)| ≤ ε + Real.log 2
    exact (abs_sub_le _ (logOdds (softmax (softplusScores n t)) 0 i j.succ) _).trans
      (add_le_add (happrox i j.succ) (softplus_logOdds_ramp ht i j))
  rw [← hminor]
  exact (L.rank_submatrix_le id Fin.succ).trans (logOdds_softmax_rank_le U V 0)

/-- At any reference-log-odds tolerance, two strictly positive normalized
linear features produce an example requiring `n` softmax coordinates. -/
theorem positive_two_features_robust_logOdds (n : ℕ) {ε : ℝ} (hε : 0 ≤ ε) :
    ∃ (Q : Matrix (Fin n) (Fin 2) ℝ) (K : Matrix (Fin (n + 1)) (Fin 2) ℝ),
      (∀ i l, 0 < Q i l) ∧ (∀ j l, 0 < K j l) ∧
      ∀ (r : ℕ) (U : Matrix (Fin n) (Fin r) ℝ) (V : Matrix (Fin (n + 1)) (Fin r) ℝ),
        (∀ i j, |logOdds (softmax (U * V.transpose)) 0 i j -
          logOdds (normalizedLinearMixer Q K) 0 i j| ≤ ε) → n ≤ r := by
  let t := 4 * (n : ℝ) * (ε + Real.log 2) + 1
  obtain ⟨Q, K, hQ, hK, realization⟩ := softplusScores_two_features n t
  refine ⟨Q, K, hQ, hK, fun r U V approx => ?_⟩
  rw [realization] at approx
  exact softplus_logOdds_require_width hε (by dsimp [t]; linarith) U V approx

/-- Requiring uniform entrywise log-probability accuracy also forces full width.
This controls multiplicative probability distortion, including very rare keys. -/
theorem positive_two_features_robust_logProb (n : ℕ) {ε : ℝ} (hε : 0 ≤ ε) :
    ∃ (Q : Matrix (Fin n) (Fin 2) ℝ) (K : Matrix (Fin (n + 1)) (Fin 2) ℝ),
      (∀ i l, 0 < Q i l) ∧ (∀ j l, 0 < K j l) ∧
      ∀ (r : ℕ) (U : Matrix (Fin n) (Fin r) ℝ) (V : Matrix (Fin (n + 1)) (Fin r) ℝ),
        (∀ i j, |Real.log (softmax (U * V.transpose) i j) -
          Real.log (normalizedLinearMixer Q K i j)| ≤ ε) → n ≤ r := by
  obtain ⟨Q, K, hQ, hK, width⟩ := positive_two_features_robust_logOdds n (add_nonneg hε hε)
  refine ⟨Q, K, hQ, hK, fun r U V approx => width r U V (fun i j => ?_)⟩
  simp only [logOdds, Matrix.of_apply]
  calc
    _ = |(Real.log (softmax (U * V.transpose) i j) - Real.log (normalizedLinearMixer Q K i j)) -
        (Real.log (softmax (U * V.transpose) i 0) - Real.log (normalizedLinearMixer Q K i 0))| := by
      congr 1
      ring
    _ ≤ _ := (abs_sub _ _).trans (add_le_add (approx i j) (approx i 0))

end RigorousNN.Autoregressive.Attention
