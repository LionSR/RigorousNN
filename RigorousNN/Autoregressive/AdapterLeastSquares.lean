/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
module

public import RigorousNN.Autoregressive.FrozenAttentionAdapter
public import Mathlib.Algebra.Order.Star.Real
public import Mathlib.LinearAlgebra.Matrix.Trace

/-!
# Least-squares adaptation with frozen input and output features

Orthogonally projecting a desired score change onto the observable feature spaces
separates the irreducible squared error from a standard low-rank matrix fit. A
minimizer of the latter can be lifted to a single adapter of the prescribed rank.
-/

@[expose] public section

open Matrix
open scoped Matrix BigOperators

namespace RigorousNN.Autoregressive.Attention

variable {I J S T : Type*} [Fintype I] [Fintype J] [Fintype S] [Fintype T]

/-- Choose a left lift for which the fitted columns are their Euclidean projections.
This construction works for a rank-deficient design. -/
theorem exists_orthogonal_lift (X : Matrix I S ℝ) :
    ∃ G : Matrix S I ℝ, X * G * X = X ∧ (X * G).transpose = X * G := by
  classical
  let A := X.transpose * X
  obtain ⟨C, hC⟩ := exists_matrix_innerInverse A
  have hzero : (X.conjTranspose * X) * (C * A - 1) = 0 := by
    rw [conjTranspose_eq_transpose_of_trivial]
    change A * (C * A - 1) = 0
    rw [Matrix.mul_sub, ← Matrix.mul_assoc, hC, Matrix.mul_one, sub_self]
  have hleft := (conjTranspose_mul_self_mul_eq_zero X _).mp hzero
  rw [Matrix.mul_sub, Matrix.mul_one, sub_eq_zero] at hleft
  let G := C * X.transpose
  have hX : X * G * X = X := by simpa only [G, A, Matrix.mul_assoc] using hleft
  have ht : (X * G) * (X * G).transpose = (X * G).transpose := by
    calc
      (X * G) * (X * G).transpose = (X * G * X) * C.transpose * X.transpose := by
        simp only [G, transpose_mul, transpose_transpose, Matrix.mul_assoc]
      _ = (X * G).transpose := by rw [hX]; simp [G, Matrix.mul_assoc]
  have ht' := congrArg Matrix.transpose ht
  rw [transpose_mul, transpose_transpose] at ht'
  exact ⟨G, hX, ht.symm.trans ht'⟩

/-- The Euclidean entrywise inner product; the trace form makes projection identities
independent of the choice of orthonormal coordinates. -/
def frobPair (A B : Matrix I J ℝ) : ℝ := (A.transpose * B).trace

theorem frobPair_eq_sum (A B : Matrix I J ℝ) :
    frobPair A B = ∑ i, ∑ j, A i j * B i j := by
  simp only [frobPair, trace, diag, mul_apply, transpose_apply]
  exact Finset.sum_comm

private theorem pair_comm (A B : Matrix I J ℝ) : frobPair A B = frobPair B A := by
  simp only [frobPair_eq_sum, mul_comm]

/-- Squared Frobenius distance in the observable coordinates. -/
def fitLoss (A B : Matrix I J ℝ) : ℝ := frobPair (A - B) (A - B)

theorem fitLoss_nonneg (A B : Matrix I J ℝ) : 0 ≤ fitLoss A B := by
  simp only [fitLoss, frobPair_eq_sum]
  exact Finset.sum_nonneg fun i _ => Finset.sum_nonneg fun j _ => mul_self_nonneg _

private theorem loss_comm (A B : Matrix I J ℝ) : fitLoss A B = fitLoss B A := by
  simp only [fitLoss, frobPair_eq_sum, Matrix.sub_apply]
  apply Finset.sum_congr rfl
  intro i _
  apply Finset.sum_congr rfl
  intro j _
  ring

/-- Moving a two-sided orthogonal projection across a Frobenius inner product. -/
private theorem pair_project (P : Matrix I I ℝ) (Q : Matrix J J ℝ)
    (hP : P.transpose = P) (hQ : Q.transpose = Q) (A B : Matrix I J ℝ) :
    frobPair (P * A * Q) B = frobPair A (P * B * Q) := by
  simp only [frobPair, transpose_mul, hP, hQ]
  calc
    _ = (Q * (A.transpose * (P * B))).trace := by simp only [Matrix.mul_assoc]
    _ = _ := by rw [trace_mul_comm]; simp only [Matrix.mul_assoc]

private theorem pair_sub_left (A B C : Matrix I J ℝ) :
    frobPair (A - B) C = frobPair A C - frobPair B C := by
  simp [frobPair, Matrix.sub_mul]

private theorem pair_sub_right (A B C : Matrix I J ℝ) :
    frobPair A (B - C) = frobPair A B - frobPair A C := by
  simp [frobPair, Matrix.mul_sub]

/-- Pythagoras at the two-sided projection. All points fixed by the projection
have the same irreducible contribution to their squared error. -/
theorem projected_fitLoss (P : Matrix I I ℝ) (Q : Matrix J J ℝ)
    (hP : P.transpose = P) (hQ : Q.transpose = Q) (hp : P * P = P) (hq : Q * Q = Q)
    (R M : Matrix I J ℝ) (hM : P * M * Q = M) :
    fitLoss R M = fitLoss R (P * R * Q) + fitLoss (P * R * Q) M := by
  let C := P * R * Q
  have hC : P * C * Q = C := by
    change P * (P * R * Q) * Q = P * R * Q
    calc
      _ = (P * P) * R * (Q * Q) := by simp only [Matrix.mul_assoc]
      _ = _ := by rw [hp, hq]
  have h1 : frobPair C C = frobPair R C := (pair_project P Q hP hQ R C).trans (by rw [hC])
  have h2 : frobPair C M = frobPair R M := (pair_project P Q hP hQ R M).trans (by rw [hM])
  change fitLoss R M = fitLoss R C + fitLoss C M
  simp only [fitLoss, pair_sub_left, pair_sub_right]
  rw [pair_comm M R, pair_comm M C, pair_comm C R]
  linarith

/-- For every threshold, a constrained adapter achieves it exactly when an ordinary
rank-bounded fit to the projected target achieves the remaining error budget. The
lifts depend only on the frozen features, so the same pair works for every target,
budget and tolerance. -/
theorem adapter_least_squares (X : Matrix I S ℝ) (Y : Matrix T J ℝ) :
    ∃ (G : Matrix S I ℝ) (H : Matrix J T ℝ), ∀ (R : Matrix I J ℝ) (r : ℕ) (e : ℝ),
      let C := (X * G) * R * (H * Y)
      (∃ B : Matrix S T ℝ, B.rank ≤ r ∧ fitLoss R (X * B * Y) ≤ e) ↔
        ∃ Z : Matrix I J ℝ, Z.rank ≤ r ∧ fitLoss R C + fitLoss C Z ≤ e := by
  obtain ⟨G, hx, hxT⟩ := exists_orthogonal_lift X
  obtain ⟨F, hy', hyT'⟩ := exists_orthogonal_lift Y.transpose
  let H := F.transpose
  have hy : Y * H * Y = Y := by
    simpa only [H, transpose_mul, transpose_transpose, Matrix.mul_assoc] using
      congrArg Matrix.transpose hy'
  have hyT : (H * Y).transpose = H * Y := by
    simpa only [H, transpose_mul, transpose_transpose] using hyT'.symm
  have hp : (X * G) * (X * G) = X * G := by rw [← Matrix.mul_assoc, hx]
  have hq : (H * Y) * (H * Y) = H * Y := by rw [Matrix.mul_assoc H Y, ← Matrix.mul_assoc Y, hy]
  have fixB (B : Matrix S T ℝ) : (X * G) * (X * B * Y) * (H * Y) = X * B * Y := by
    calc
      _ = (X * G * X) * B * (Y * H * Y) := by simp only [Matrix.mul_assoc]
      _ = X * B * Y := by rw [hx, hy, Matrix.mul_assoc]
  refine ⟨G, H, fun R r e => ?_⟩
  let C := (X * G) * R * (H * Y)
  have hC : (X * G) * C * (H * Y) = C := by
    calc
      _ = ((X * G) * (X * G)) * R * ((H * Y) * (H * Y)) := by
        simp only [C, Matrix.mul_assoc]
      _ = C := by rw [hp, hq]
  constructor
  · rintro ⟨B, hr, he⟩
    refine ⟨X * B * Y, ((rank_mul_le_left _ _).trans (rank_mul_le_right _ _)).trans hr, ?_⟩
    rwa [← projected_fitLoss _ _ hxT hyT hp hq _ _ (fixB B)]
  · rintro ⟨Z, hr, he⟩
    have hproj : fitLoss C ((X * G) * Z * (H * Y)) ≤ fitLoss C Z := by
      have hz := projected_fitLoss _ _ hxT hyT hp hq Z C hC
      rw [loss_comm Z C, loss_comm ((X * G) * Z * (H * Y)) C] at hz
      linarith [fitLoss_nonneg Z ((X * G) * Z * (H * Y))]
    refine ⟨G * Z * H, ((rank_mul_le_left _ _).trans (rank_mul_le_right _ _)).trans hr, ?_⟩
    rw [projected_fitLoss _ _ hxT hyT hp hq _ _ (fixB _)]
    have heq : X * (G * Z * H) * Y = (X * G) * Z * (H * Y) := by simp only [Matrix.mul_assoc]
    rw [heq]
    exact (add_le_add (le_refl (fitLoss R C)) hproj).trans he

end RigorousNN.Autoregressive.Attention
