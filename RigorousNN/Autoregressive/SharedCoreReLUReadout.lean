/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
import RigorousNN.Autoregressive.SharedCoreProductSeparation
import RigorousNN.FNN.OptimalRecovery

/-!
# Five shared linear registers and a six-unit ReLU readout

The registers track twice the first marker position plus one minus the word
length, the indicators of zero and one markers, the even-length indicator,
and a constant. All updates are integer matrices. Only the terminal readout
uses ReLU.
-/

namespace RigorousNN.Autoregressive.SharedCore.CenterMarker

open RigorousNN.FNN Matrix Finset
open scoped Matrix

/-- Integer transition matrices in column-vector convention. -/
def counterMatrix (a : Fin 2) : Matrix (Fin 5) (Fin 5) ℤ :=
  if a = 0 then !![1, 2, 0, 0, -1; 0, 1, 0, 0, 0; 0, 0, 1, 0, 0; 0, 0, 0, -1, 1; 0, 0, 0, 0, 1]
  else !![1, 0, 0, 0, -1; 0, 0, 0, 0, 0; 0, 1, 0, 0, 0; 0, 0, 0, -1, 1; 0, 0, 0, 0, 1]

theorem counterMatrix_bound (a : Fin 2) (i j : Fin 5) : |counterMatrix a i j| ≤ 2 := by
  decide +revert

/-- The readout field is unused here. `counterReadout` supplies the terminal network. -/
noncomputable def counterCore : SharedCore ℝ (Fin 2) (Fin 5 → ℝ) where
  initial := ![1, 1, 0, 1, 1]
  transition a := ((counterMatrix a).map (Int.castRingHom ℝ)).mulVecLin
  readout := 0

private theorem counter_update (a : Fin 2) (x : Fin 5 → ℝ) :
    counterCore.transition a x =
      ![x 0 + (if a = 0 then 2 * x 1 else 0) - x 4,
        if a = 0 then x 1 else 0, if a = 0 then x 2 else x 1, x 4 - x 3, x 4] := by
  fin_cases a <;> ext i <;> fin_cases i <;>
    simp [counterCore, counterMatrix, Matrix.mulVec, dotProduct, Fin.sum_univ_succ] <;> ring

private def statistics (w : List (Fin 2)) : Fin 5 → ℝ :=
  ![2 * (w.idxOf 1 : ℝ) + 1 - w.length,
    if w.count 1 = 0 then 1 else 0, if w.count 1 = 1 then 1 else 0,
    if w.length % 2 = 0 then 1 else 0, 1]

private theorem index_zero (w : List (Fin 2)) :
    (w ++ [0]).idxOf 1 = w.idxOf 1 + if w.count 1 = 0 then 1 else 0 := by
  by_cases h : 1 ∈ w
  · simp [List.idxOf_append_of_mem h, List.count_eq_zero, h]
  · rw [List.idxOf_append_of_notMem h, List.idxOf_of_notMem h]
    simp [List.count_eq_zero, h, List.idxOf]

private theorem index_one (w : List (Fin 2)) : (w ++ [1]).idxOf 1 = w.idxOf 1 := by
  by_cases h : 1 ∈ w
  · exact List.idxOf_append_of_mem h
  · rw [List.idxOf_append_of_notMem h, List.idxOf_of_notMem h]
    simp

private theorem counter_statistics (w : List (Fin 2)) :
    counterCore.advance w counterCore.initial = statistics w := by
  induction w using List.reverseRecOn with
  | nil => simp [counterCore, statistics]
  | append_singleton w a ih =>
    rw [advance_append, advance_cons, advance_nil, ih, counter_update]
    have hpar : (w.length + 1) % 2 = 0 ↔ w.length % 2 ≠ 0 := by omega
    by_cases hc : w.count 1 = 0 <;> fin_cases a <;> ext i <;> fin_cases i <;>
      simp [statistics, index_zero, index_one, hpar, hc, apply_ite] <;> ring

private theorem indicator_bound (n : ℕ) (p : Prop) [Decidable p] :
    ∃ z : ℤ, (if p then (1 : ℝ) else 0) = z ∧ |z| ≤ (n : ℤ) + 1 := by
  by_cases h : p
  · exact ⟨1, by simp [h], by simp⟩
  · exact ⟨0, by simp [h], by simp; omega⟩

/-- Each hidden coordinate is an integer of magnitude at most `length+1`.
In particular, exact inference through a finite horizon requires only
logarithmically many bits per stored register. -/
theorem hidden_integer_bound (w : List (Fin 2)) (i : Fin 5) :
    ∃ z : ℤ, counterCore.advance w counterCore.initial i = z ∧ |z| ≤ (w.length : ℤ) + 1 := by
  rw [counter_statistics]
  fin_cases i
  · refine ⟨2 * (w.idxOf 1 : ℤ) + 1 - w.length, by simp [statistics], ?_⟩
    have h := List.idxOf_le_length (l := w) (a := (1 : Fin 2))
    rw [abs_le]; omega
  · exact indicator_bound w.length (w.count 1 = 0)
  · exact indicator_bound w.length (w.count 1 = 1)
  · exact indicator_bound w.length (w.length % 2 = 0)
  · exact ⟨1, by simp [statistics], by simp⟩


private def counterFirst : AffineParams 5 4 where
  weights := !![1, 0, 0, 0, 0; -1, 0, 0, 0, 0; 0, 0, 1, 0, 0; 0, 1, 0, 1, -1]
  biases := 0

private def counterSecond : AffineParams 4 2 where
  weights := !![-1, -1, 1, 0; 0, 0, 0, 1]
  biases := 0

/-- Positive and negative parts of the center offset give its absolute value.
The second layer accepts a unique centered marker or an all-zero even word. -/
def counterReadout : IndexedMLP 5 1 2 :=
  .cons counterFirst (.cons counterSecond (.affine ⟨fun _ _ => 1, 0⟩))

theorem counterReadout_units : counterReadout.hiddenUnits = 6 := rfl

private theorem counterReadout_eval (x : Fin 5 → ℝ) :
    counterReadout.eval relu x 0 =
      relu (relu (x 2) - |x 0|) + relu (relu (x 1 + x 3 - x 4)) := by
  have h : relu (x 0) + relu (-x 0) = |x 0| := by
    rcases le_total 0 (x 0) with ha | ha
    · simp [relu, max_eq_left ha, max_eq_right (neg_nonpos.mpr ha), abs_of_nonneg ha]
    · simp [relu, max_eq_right ha, max_eq_left (neg_nonneg.mpr ha), abs_of_nonpos ha]
  conv_lhs => simp [counterReadout, IndexedMLP.eval_cons, IndexedMLP.eval_affine, AffineParams.eval_eq,
    counterFirst, counterSecond, Fin.sum_univ_succ]
  rw [show x 1 + (x 3 + -x 4) = x 1 + x 3 - x 4 by ring, ← h]
  congr 2
  ring

private theorem count_zeros (n : ℕ) : (zeros n).count 1 = 0 := by
  simp [zeros, List.count_replicate]

private theorem count_marked (i j : ℕ) : (marked i j).count 1 = 1 := by
  simp [marked, count_zeros]

private theorem word_shape (w : List (Fin 2)) :
    (∃ n, w = zeros n) ∨ (∃ i j, w = marked i j) ∨ 2 ≤ w.count 1 := by
  induction w with
  | nil => exact Or.inl ⟨0, rfl⟩
  | cons a w ih =>
    rcases ih with ⟨n, rfl⟩ | ⟨i, j, rfl⟩ | hw
    · fin_cases a
      · exact Or.inl ⟨n + 1, by simp [zeros, List.replicate_succ]⟩
      · exact Or.inr (Or.inl ⟨0, n, rfl⟩)
    · fin_cases a
      · exact Or.inr (Or.inl ⟨i + 1, j, by simp [marked, zeros, List.replicate_succ]⟩)
      · exact Or.inr (Or.inr (by simp [count_marked]))
    · right; right
      exact hw.trans List.count_le_count_cons

private theorem amplitude_zero_run (n : ℕ) :
    amplitude (zeros n) = if n % 2 = 0 then 1 else 0 := by
  have hl : (zeros n).length = n := by simp [zeros]
  by_cases h : n % 2 = 0
  · simp [amplitude, targetWord, hl, h]
  · simp [amplitude, targetWord, hl, h, (marked_ne_zeros _ _ _).symm]

private theorem amplitude_many (w : List (Fin 2)) (hc : 2 ≤ w.count 1) : amplitude w = 0 := by
  have h (n : ℕ) : (targetWord n).count 1 ≤ 1 := by
    unfold targetWord
    split <;> simp [count_zeros, count_marked]
  exact ite_eq_right (fun he => by have := h w.length; rw [← he] at this; omega)

private theorem stats_eval (w : List (Fin 2)) :
    (counterReadout.eval relu (statistics w) 0 : ℂ) = amplitude w := by
  rw [counterReadout_eval]
  rcases word_shape w with ⟨n, rfl⟩ | ⟨i, j, rfl⟩ | hm
  · rw [amplitude_zero_run]
    have hl : (zeros n).length = n := by simp [zeros]
    by_cases he : n % 2 = 0 <;>
      simp [statistics, count_zeros, hl, he, relu]
  · rw [amplitude_marked]
    have he : 2 * (i : ℝ) + 1 - (i + j + 1) = i - j := by ring
    have hpar (p : Prop) [Decidable p] :
        relu (relu ((if p then 1 else 0) - 1)) = 0 := by by_cases h : p <;> norm_num [h, relu]
    conv_lhs => simp [statistics, index_marked, marked_length, count_marked, he, hpar]
    by_cases hij : i = j
    · subst j; norm_num [relu]
    · have hg : (1 : ℝ) ≤ |(i : ℝ) - j| := by
        rcases lt_or_gt_of_ne hij with h | h
        · rw [abs_of_nonpos (sub_nonpos.mpr (by exact_mod_cast h.le))]
          linarith [show (i : ℝ) + 1 ≤ j by exact_mod_cast h]
        · rw [abs_of_nonneg (sub_nonneg.mpr (by exact_mod_cast h.le))]
          linarith [show (j : ℝ) + 1 ≤ i by exact_mod_cast h]
      simp [hij, relu, max_eq_right (sub_nonpos.mpr hg)]
  · rw [amplitude_many w hm]
    have hz : w.count 1 ≠ 0 := by omega
    have ho : w.count 1 ≠ 1 := by omega
    by_cases he : w.length % 2 = 0 <;>
      simp [statistics, hz, ho, he, relu]

/-- A fixed five-register linear recurrence followed by a two-hidden-layer,
six-unit ordinary ReLU terminal network represents every word exactly. -/
theorem counter_readout_exact (w : List (Fin 2)) :
    (counterReadout.eval relu (counterCore.advance w counterCore.initial) 0 : ℂ) = amplitude w := by
  rw [counter_statistics]
  exact stats_eval w

/-- The two-layer readout also realizes the all-length series in the native
sequential layer API, with the same six hidden units. -/
theorem counter_readout_layer :
    ∃ P : NN.Layer 5 1, P.IsReLUMLP ∧ P.depth = 2 ∧ P.numNeurons = 6 ∧
      ∀ w, (P.eval (counterCore.advance w counterCore.initial) 0 : ℂ) = amplitude w := by
  refine ⟨counterReadout.toLayer NN.relu, counterReadout.toLayer_isReLUMLP, ?_, ?_, ?_⟩
  · simp only [IndexedMLP.toLayer_depth]
  · simpa only [IndexedMLP.toLayer_numNeurons] using counterReadout_units
  · simpa only [IndexedMLP.toLayer_eval] using counter_readout_exact

/-- Replacing the six-unit ReLU readout by any finite-dimensional shared
linear core and a linear readout forces worst-case squared slice error one. -/
theorem relu_readout_separates (d : ℕ) (ε : ℝ) (hε : ε < 1) :
    counterReadout.hiddenUnits = 6 ∧
    (∀ w, (counterReadout.eval relu (counterCore.advance w counterCore.initial) 0 : ℂ) =
      amplitude w) ∧
    ∀ M : SharedCore ℂ (Fin 2) (Fin d → ℂ), ∃ n, ε < sliceError M.score n := by
  refine ⟨counterReadout_units, counter_readout_exact, fun M => ?_⟩
  by_contra! h
  exact hε.not_ge ((uniform_error_iff d ε).mp ⟨M, h⟩)

end RigorousNN.Autoregressive.SharedCore.CenterMarker
