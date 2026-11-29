/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
module

public import RigorousNN.Autoregressive.CalibrationGeometry

/-!
# Exact cross-entropy cost of indistinguishable attention queries

When several target rows must receive the same prediction, their arithmetic
mean is the unique cross-entropy optimum. The excess over this irreducible
loss is the group size times the KL from the mean. This can be applied to a
frozen query projection whenever two feature rows coincide.
-/

@[expose] public section

open Matrix
open scoped BigOperators Matrix

namespace RigorousNN.Autoregressive.Attention

/-- The positive KL of two distinct probability rows. -/
theorem rowKL_pos_of_ne {n : ℕ} (p q : Fin n → ℝ)
    (hp : ∀ j, 0 < p j) (hq : ∀ j, 0 < q j) (hs : ∑ j, p j = 1) (ht : ∑ j, q j = 1)
    (hne : p ≠ q) : 0 < rowKL p q := by
  obtain ⟨j, hj⟩ := Function.ne_iff.mp hne
  let h (k : Fin n) := p k*(Real.log (p k)-Real.log (q k))-p k+q k
  have hmin (k) : 0 < min (p k) (q k) / 2 := div_pos (lt_min (hp k) (hq k)) zero_lt_two
  have h0 (k) : 0 ≤ h k := (mul_nonneg (hmin k).le (sq_nonneg _)).trans
    (scalar_log_error_lower (hp k) (hq k))
  have h1 : 0 < h j := by
    have hl : Real.log (p j) ≠ Real.log (q j) :=
      fun he => hj (Real.log_injOn_pos (hp j) (hq j) he)
    apply lt_of_lt_of_le _ (scalar_log_error_lower (hp j) (hq j))
    exact mul_pos (hmin j) (sq_pos_of_ne_zero (sub_ne_zero.mpr hl))
  have hh := h1.trans_le (Finset.single_le_sum (fun k _ => h0 k) (Finset.mem_univ j))
  simpa [h, rowKL, Finset.sum_add_distrib, Finset.sum_sub_distrib, hs, ht] using hh

/-- The mean distribution of a group of rows known to share their prediction. -/
noncomputable def groupMean {m n : ℕ} (P : Matrix (Fin m) (Fin n) ℝ) (j : Fin n) : ℝ :=
  (∑ i, P i j)/m

/-- Exact KL decomposition into within-group disagreement and the loss of the
shared prediction against the group mean. All quantities are in nats. -/
theorem tied_row_KL {m n : ℕ} (hm : 0 < m) (P : Matrix (Fin m) (Fin n) ℝ) (q : Fin n → ℝ) :
    ∑ i, rowKL (P i) q = (∑ i, rowKL (P i) (groupMean P)) + m * rowKL (groupMean P) q := by
  have hsum (j : Fin n) : (m : ℝ) * groupMean P j = ∑ i, P i j := by
    dsimp [groupMean]
    field_simp
  simp only [rowKL, Finset.mul_sum]
  rw [Finset.sum_comm, Finset.sum_comm (f := fun i j => P i j * (Real.log (P i j) -
    Real.log (groupMean P j))), ← Finset.sum_add_distrib]
  apply Finset.sum_congr rfl
  intro j _
  simp only [mul_sub, Finset.sum_sub_distrib, ← Finset.sum_mul]
  rw [← hsum j]
  ring

/-- The unique shared positive probability row minimizing summed
cross-entropy is the arithmetic mean, including when targets are repeated. -/
theorem groupMean_unique {m n : ℕ} (hm : 0 < m) (P : Matrix (Fin m) (Fin n) ℝ)
    (hp : ∀ i j, 0 < P i j) (hs : ∀ i, ∑ j, P i j = 1) :
    (∀ j, 0 < groupMean P j) ∧ (∑ j, groupMean P j = 1) ∧
      ∀ q : Fin n → ℝ, (∀ j, 0 < q j) → ∑ j, q j = 1 → q ≠ groupMean P →
        ∑ i, rowKL (P i) (groupMean P) < ∑ i, rowKL (P i) q := by
  have hm' : (0 : ℝ) < m := by exact_mod_cast hm
  let : Nonempty (Fin m) := ⟨⟨0, hm⟩⟩
  have hpos (j) : 0 < groupMean P j :=
    div_pos (Finset.sum_pos (fun i _ => hp i j) Finset.univ_nonempty) hm'
  have ht : ∑ j, groupMean P j = 1 := by
    simp only [groupMean, ← Finset.sum_div, Finset.sum_comm (f := fun j i => P i j)]
    simp [hs, hm'.ne']
  refine ⟨hpos, ht, fun q hq hqs hne => ?_⟩
  rw [tied_row_KL hm P q]
  exact lt_add_of_pos_right _ (mul_pos hm' (rowKL_pos_of_ne _ _ hpos hq ht hqs hne.symm))

/-- Coincident frozen feature rows give the same distribution after every
query update, at unrestricted rank. -/
theorem projectedHead_same_input {m n d p : ℕ} (X : Matrix (Fin m) (Fin p) ℝ)
    (W : Matrix (Fin p) (Fin d) ℝ) (K : Matrix (Fin n) (Fin d) ℝ)
    {i j : Fin m} (h : X i = X j) : projectedHead X W K i = projectedHead X W K j := by
  have hscore (k : Fin n) : (X * W * K.transpose) i k = (X * W * K.transpose) j k := by
    simp only [Matrix.mul_apply, h]
  funext k
  simp only [projectedHead, softmax, Matrix.of_apply, hscore]

end RigorousNN.Autoregressive.Attention
