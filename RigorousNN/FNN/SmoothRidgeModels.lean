/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
import RigorousNN.FNN.SharedSplineApproximation

/-!
# Shared spline cells in ordinary feedforward ridge models

Unrolling the tied computation gives an ordinary deep ReLU network. Parallel
copies approximate a sum of smooth functions of known scalar affine features.
-/

namespace RigorousNN.FNN.SmoothRecovery
noncomputable section
open Set
open scoped BigOperators

private def repeatedCell : (n : ℕ) → IndexedMLP 4 4 (2*n)
  | 0 => .affine (.fromLinear LinearMap.id)
  | n+1 => (repeatedCell n).comp splineCell

private theorem repeatedCell_size (n : ℕ) : (repeatedCell n).hiddenUnits = 30*n := by
  induction n with
  | zero => rfl
  | succ n ih =>
    rw [repeatedCell, IndexedMLP.hiddenUnits_comp, ih, splineCell_hiddenUnits, Nat.mul_succ]

private theorem repeatedCell_eval (n : ℕ) (x : Fin 4 → ℝ) :
    (repeatedCell n).eval relu x = (splineCell.eval relu)^[n] x := by
  induction n generalizing x with
  | zero => simp [repeatedCell, IndexedMLP.eval_affine, AffineParams.eval_fromLinear]
  | succ n ih => rw [repeatedCell, IndexedMLP.eval_comp, ih, Function.iterate_succ_apply]

private def startLayer {n : ℕ} (c : SplineCode n) (word : ℝ) : AffineParams 1 4 :=
  ⟨fun i _ => ![0,1,0,(c.2.1.val:ℝ)-c.1.val] i,
    ![word, -(1/(n+1:ℝ)), 1/(n+1:ℝ), (c.1.val:ℝ)/(n+1:ℝ)]⟩

private lemma startLayer_eval {n : ℕ} (c : SplineCode n) (word : ℝ) (x : Fin 1 → ℝ) :
    (startLayer c word).eval x =
      ![word, x 0 - 1/(n+1:ℝ), 1/(n+1:ℝ),
        (c.1.val:ℝ)/(n+1:ℝ)+((c.2.1.val:ℝ)-c.1.val)*x 0] := by
  ext i
  fin_cases i <;> simp [startLayer, AffineParams.eval_eq, sub_eq_add_neg, add_comm]

/-- Unrolling the cell gives a standard ReLU network of depth `2n` containing
exactly `30n` hidden units. The representation agrees on the entire real line. -/
theorem splinePredict_realization {n : ℕ} (c : SplineCode n) :
    ∃ p : IndexedMLP 1 1 (2*n), p.hiddenUnits = 30*n ∧
      ∀ x, p.eval relu x 0 = splinePredict c (x 0) := by
  let word := splineWord (List.ofFn c.2.2)
  let start := startLayer c word
  let read : AffineParams 4 1 := ⟨fun _ j => if j = 3 then 1/(n+1:ℝ) else 0, 0⟩
  obtain ⟨net, hsize, heval⟩ := ((repeatedCell n).comp (.affine start)).exists_readout read
  refine ⟨net, ?_, fun x => ?_⟩
  · simpa [IndexedMLP.hiddenUnits_comp, IndexedMLP.hiddenUnits, repeatedCell_size] using hsize
  rw [heval, IndexedMLP.eval_comp, IndexedMLP.eval_affine, repeatedCell_eval]
  rw [AffineParams.eval_eq read]
  simp [read, start, startLayer_eval, splinePredict, splinePredictWith, word,
    ite_mul, div_eq_mul_inv, mul_comm]

private theorem weighted_realization {d L B : ℕ} (s : ℕ)
    (f : Fin (s + 1) → (Fin d → ℝ) → ℝ) (a : Fin (s + 1) → ℝ)
    (hf : ∀ i, ReLUWithBudget d L B (f i)) :
    ReLUWithBudget d L (B*(s + 1)) (fun x => ∑ i, a i * f i x) := by
  induction s with
  | zero => simpa using (hf 0).affine₁ (a 0) 0
  | succ s ih =>
    have htail := ih (fun i => f i.succ) (fun i => a i.succ) (fun i => hf i.succ)
    have h := (hf 0).affine₂ htail (a 0) 1 0
    simpa [Fin.sum_univ_succ, Nat.mul_succ B (s + 1), Nat.add_comm B] using h

/-- A signed sum of `s + 1` smooth scalar ridge functions has a single ordinary ReLU
approximant. Depth and the mesh rate depend on the one-dimensional regularity.
The cost is linear in the number of ridges and independent of the ambient
dimension in hidden neurons. -/
theorem smooth_ridge_sum_uat {d s : ℕ} (n : ℕ)
    (E : Fin (s + 1) → AffineParams d 1) (a : Fin (s + 1) → ℝ) (g : Fin (s + 1) → ℝ → ℝ)
    (hg : ∀ i, SmoothOnUnit 1 (g i)) (hv : ∀ i, MapsTo (g i) (Icc 0 1) (Icc 0 1)) :
    ∃ p : IndexedMLP d 1 (2*n), p.hiddenUnits ≤ 30*n*(s + 1) ∧
      ∀ x, (∀ i, (E i).eval x 0 ∈ Icc 0 1) →
      |p.eval relu x 0 - ∑ i, a i * g i ((E i).eval x 0)| ≤
        (∑ i, |a i|) * (5 / (8*(n+1:ℝ)^2)) := by
  choose c hc using fun i => shared_spline_uat n (hg i) (hv i)
  let f (i : Fin (s + 1)) (x : Fin d → ℝ) := splinePredict (c i) ((E i).eval x 0)
  have hreal (i : Fin (s + 1)) : ReLUWithBudget d (2*n) (30*n) (f i) := by
    obtain ⟨p, hp, heval⟩ := splinePredict_realization (c i)
    refine ⟨p.comp (.affine (E i)), ?_, fun x => ?_⟩
    · simp [IndexedMLP.hiddenUnits_comp, IndexedMLP.hiddenUnits, hp]
    · simp [f, IndexedMLP.eval_comp, IndexedMLP.eval_affine, heval]
  obtain ⟨p, hp, heval⟩ := weighted_realization s f a hreal
  refine ⟨p, hp, fun x hx => ?_⟩
  rw [heval, ← Finset.sum_sub_distrib, Finset.sum_mul]
  apply (Finset.abs_sum_le_sum_abs _ _).trans
  apply Finset.sum_le_sum
  intro i _
  rw [← mul_sub, abs_mul]
  exact mul_le_mul_of_nonneg_left (hc i _ (hx i)) (abs_nonneg _)

end
end RigorousNN.FNN.SmoothRecovery
