/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
module

public import RigorousNN.Autoregressive.RobustLogOdds
public import Mathlib.Algebra.BigOperators.Field
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Positivity

/-!
# A log-odds width obstruction concentrated on rare keys

At the scale that forces full softmax width in reference log odds, the
two-feature witness can be as close as desired, in absolute row probabilities,
to a shared width-one softmax. Its rows are mixtures of the uniform law and
the common exponentially tilted key law. Their uniform component has mass at
most `(n + 1) / exp t`, even at the final query.
-/

@[expose] public section

namespace RigorousNN.Autoregressive.Attention

open Finset Matrix

/-- At every nonnegative scale, a width-one constant-query head approximates
all rows of the softplus attention witness in absolute probabilities. -/
theorem softplus_width_one_l1 (n : ℕ) (t : ℝ) (ht : 0 ≤ t) :
    ∃ (Q : Matrix (Fin n) (Fin 1) ℝ) (K : Matrix (Fin (n+1)) (Fin 1) ℝ), ∀ i,
      ∑ j, |softmax (softplusScores n t) i j - softmax (Q * K.transpose) i j| ≤
        2 * ((n : ℝ) + 1) / Real.exp t := by
  let e (j : Fin (n+1)) := Real.exp (t * j.val)
  let c (i : Fin n) := Real.exp (-(t * i.val))
  let S := ∑ j, e j
  let N := (n : ℝ) + 1
  have hN : 0 < N := by dsimp [N]; positivity
  have hSlast : e (Fin.last n) ≤ S :=
    single_le_sum (f := e) (fun j _ => (Real.exp_pos _).le) (mem_univ (Fin.last n))
  have hS : 0 < S := (Real.exp_pos _).trans_le hSlast
  let den (i : Fin n) := N + c i * S
  have hden (i : Fin n) : 0 < den i := add_pos hN (mul_pos (Real.exp_pos _) hS)
  have he (i : Fin n) (j : Fin (n+1)) :
      Real.exp (softplusScores n t i j) = 1 + c i * e j := by
    simp only [softplusScores, Matrix.of_apply, softplus,
      Real.exp_log (by positivity : 0 < 1 + Real.exp _), c, e, ← Real.exp_add]
    congr 2
    ring
  have hsum (i : Fin n) : (∑ j, Real.exp (softplusScores n t i j)) = den i := by
    simp [he, den, N, sum_add_distrib, ← mul_sum, S]
  let Q : Matrix (Fin n) (Fin 1) ℝ := Matrix.of fun _ _ => 1
  let K : Matrix (Fin (n+1)) (Fin 1) ℝ := Matrix.of fun j _ => t * j.val
  have htilt (i j) : softmax (Q*K.transpose) i j = e j / S := by
    simp [softmax, Matrix.mul_apply, Q, K, e, S, div_eq_mul_inv, mul_comm]
  have hmass : ∑ j : Fin (n+1), (1/N : ℝ) = 1 := by
    simp [N, field]
  have htiltmass : ∑ j, e j / S = 1 := by
    rw [← sum_div, show (∑ j, e j) = S from rfl, div_self hS.ne']
  have hdist : ∑ j, |1/N - e j/S| ≤ 2 := by
    calc
      _ ≤ ∑ j, (1/N + e j/S) := sum_le_sum fun j _ =>
        (abs_sub _ _).trans_eq (by
          rw [abs_of_pos (one_div_pos.mpr hN), abs_of_pos (div_pos (Real.exp_pos _) hS)])
      _ = _ := by rw [sum_add_distrib, hmass, htiltmass]; norm_num
  refine ⟨Q,K,fun i => ?_⟩
  have hbig : Real.exp t ≤ den i := by
    calc
      Real.exp t ≤ Real.exp (-(t * i.val) + t * n) := by
        apply Real.exp_le_exp.mpr
        have hi : (i.val : ℝ) + 1 ≤ n := by exact_mod_cast i.isLt
        nlinarith [mul_nonneg ht (sub_nonneg.mpr hi)]
      _ = c i * e (Fin.last n) := by simp [c, e, Real.exp_add]
      _ ≤ c i * S := mul_le_mul_of_nonneg_left hSlast (Real.exp_pos _).le
      _ ≤ den i := le_add_of_nonneg_left hN.le
  have herr (j : Fin (n+1)) : softmax (softplusScores n t) i j - softmax (Q * K.transpose) i j =
      (N / den i) * (1/N - e j/S) := by
    rw [htilt]
    simp only [softmax, Matrix.of_apply]
    rw [hsum, he]
    field_simp [(hden i).ne', hN.ne', hS.ne']
    dsimp [den]
    ring
  simp_rw [herr, abs_mul, abs_of_pos (div_pos hN (hden i)), ← mul_sum]
  calc
    _ ≤ N / den i * 2 := mul_le_mul_of_nonneg_left hdist (div_pos hN (hden i)).le
    _ ≤ N / Real.exp t * 2 := by gcongr
    _ = _ := by dsimp [N]; ring

/-- One two-feature positive linear attention pattern simultaneously requires
dimension `n` at any specified reference log-odds tolerance and admits a
width-one softmax at any positive absolute row tolerance. -/
theorem positive_two_features_logOdds_vs_width_one (n : ℕ) {ε δ : ℝ} (hε : 0 ≤ ε) (hδ : 0 < δ) :
    ∃ (Q : Matrix (Fin n) (Fin 2) ℝ) (K : Matrix (Fin (n+1)) (Fin 2) ℝ),
      (∀ i l, 0 < Q i l) ∧ (∀ j l, 0 < K j l) ∧
      (∀ (r : ℕ) (U : Matrix (Fin n) (Fin r) ℝ) (V : Matrix (Fin (n+1)) (Fin r) ℝ),
        (∀ i j, |logOdds (softmax (U * V.transpose)) 0 i j -
          logOdds (normalizedLinearMixer Q K) 0 i j| ≤ ε) → n ≤ r) ∧
      ∃ (U : Matrix (Fin n) (Fin 1) ℝ) (V : Matrix (Fin (n+1)) (Fin 1) ℝ),
        ∀ i, ∑ j, |normalizedLinearMixer Q K i j - softmax (U * V.transpose) i j| ≤ δ := by
  let L := 4 * (n : ℝ) * (ε + Real.log 2)
  have hL : 0 ≤ L := by dsimp [L]; positivity
  let t := L + 1 + 2 * ((n : ℝ)+1) / δ
  have hbig : L < t := by
    dsimp [t]
    have : 0 ≤ 2 * ((n : ℝ) + 1) / δ := by positivity
    linarith
  have ht : 0 ≤ t := hL.trans hbig.le
  have hsmall : 2 * ((n : ℝ)+1) / Real.exp t ≤ δ := by
    apply (div_le_iff₀ (Real.exp_pos _)).mpr
    have hlo : 2 * ((n : ℝ)+1) / δ ≤ Real.exp t :=
      (by dsimp [t]; linarith : 2 * ((n : ℝ)+1) / δ ≤ t + 1).trans (Real.add_one_le_exp t)
    simpa [mul_comm] using (div_le_iff₀ hδ).mp hlo
  obtain ⟨Q,K,hQ,hK,he⟩ := softplusScores_two_features n t
  obtain ⟨U,V,h⟩ := softplus_width_one_l1 n t ht
  refine ⟨Q,K,hQ,hK,?_,U,V,fun i => ?_⟩
  · intro r A B ha
    rw [he] at ha
    exact softplus_logOdds_require_width hε hbig A B ha
  · rw [he]
    exact (h i).trans hsmall

end RigorousNN.Autoregressive.Attention
