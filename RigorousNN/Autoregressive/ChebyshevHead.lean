/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
module

public import RigorousNN.Autoregressive.NewtonAttention
public import Mathlib.RingTheory.Polynomial.Chebyshev

/-!
# Scaled Chebyshev doubling with tied linear attention

Two unnormalized heads share positional keys and use separate mutable row
channels. One squares the current matrix, the other squares a scaled identity.
A fixed pointwise linear combination implements the Chebyshev doubling rule.
Scaling the polynomial throughout keeps the final scalar divisor between one
and two across all depths.
-/

@[expose] public section

open Matrix
open scoped Matrix Matrix.Norms.L2Operator

namespace RigorousNN.Autoregressive.ParallelIteration

variable {D : Type*} [Fintype D] [DecidableEq D]

/-- Both heads read the same token array. Their query and value projections
select the corresponding bank of mutable channels. -/
def chebBlock {R : Type*} [CommRing R] (s : Matrix D D R × Matrix D D R) :
    Matrix D D R × Matrix D D R :=
  (squareHead s.1 - (2 : R) • squareHead s.2, squareHead s.2)

/-- Initialize the second head with a scaled copy of the positional identity. -/
def chebState {R : Type*} [CommRing R] (M : Matrix D D R) (q : R) (t : ℕ) :=
  chebBlock^[t] (M, q • (1 : Matrix D D R))

private theorem scalarId_sq (q : ℝ) :
    squareHead (q • (1 : Matrix D D ℝ)) = (q ^ 2) • (1 : Matrix D D ℝ) := by
  simp [squareHead_eq, smul_smul, pow_two]

theorem chebState_scale (M : Matrix D D ℝ) (q : ℝ) (t : ℕ) :
    (chebState M q t).2 = (q ^ (2 ^ t)) • 1 := by
  induction t with
  | zero => simp [chebState]
  | succ t ih =>
    change (chebBlock^[t + 1] (M, q • 1)).2 = _
    rw [Function.iterate_succ_apply']
    change squareHead (chebState M q t).2 = _
    rw [ih, scalarId_sq, ← pow_mul, pow_succ]

theorem chebState_step (M : Matrix D D ℝ) (q : ℝ) (t : ℕ) :
    (chebState M q (t + 1)).1 =
      (chebState M q t).1 ^ 2 - (2 * (q ^ (2 ^ t)) ^ 2) • 1 := by
  change (chebBlock^[t + 1] (M, q • 1)).1 = _
  rw [Function.iterate_succ_apply']
  change squareHead (chebState M q t).1 - (2 : ℝ) • squareHead (chebState M q t).2 = _
  rw [chebState_scale, scalarId_sq, squareHead_eq, pow_two (chebState M q t).1, smul_smul]

/-- A scalar coordinate initialized at `x` undergoes exactly the same update as
an eigenmode. -/
def chebMode (q x : ℝ) : ℕ → ℝ
  | 0 => x
  | t + 1 => (chebMode q x t) ^ 2 - 2 * (q ^ (2 ^ t)) ^ 2

theorem chebMode_bound {q x : ℝ} (hx : |x| ≤ 2 * q) (t : ℕ) :
    |chebMode q x t| ≤ 2 * q ^ (2 ^ t) := by
  induction t with
  | zero => simpa [chebMode] using hx
  | succ t ih =>
    rw [chebMode, pow_succ (2 : ℕ) t, pow_mul, abs_le]
    have h := pow_le_pow_left₀ (abs_nonneg _) ih 2
    rw [sq_abs] at h
    constructor <;> nlinarith [sq_nonneg (chebMode q x t)]

/-- Scalar normalization at the distinguished solution eigenvalue. -/
theorem chebMode_normalizer (q : ℝ) (t : ℕ) :
    chebMode q (1 + q ^ 2) t = 1 + (q ^ (2 ^ t)) ^ 2 := by
  induction t with
  | zero => simp [chebMode]
  | succ t ih => rw [chebMode, ih, pow_succ (2 : ℕ) t, pow_mul]; ring

/-- Closed form on the spectral interval identifies the polynomial and its degree. -/
theorem chebMode_polynomial (q u : ℝ) (t : ℕ) :
    chebMode q (2 * q * u) t =
      2 * q ^ (2 ^ t) * (Polynomial.Chebyshev.T ℝ (2 ^ t : ℕ)).eval u := by
  induction t with
  | zero => simp [chebMode]
  | succ t ih =>
    rw [chebMode, ih]
    have ht : ((2 ^ (t + 1) : ℕ) : ℤ) = 2 * ((2 ^ t : ℕ) : ℤ) := by
      push_cast
      ring
    rw [ht, Polynomial.Chebyshev.T_mul, Polynomial.eval_comp, Polynomial.Chebyshev.T_two,
      pow_succ (2 : ℕ) t, pow_mul]
    simp only [Polynomial.eval_sub, Polynomial.eval_mul, Polynomial.eval_ofNat,
      Polynomial.eval_pow, Polynomial.eval_X, Polynomial.eval_one]
    ring

/-- Polynomial iteration commutes with an orthogonal change of basis. -/
theorem chebState_diagonal {M : Matrix D D ℝ} (U : unitary (Matrix D D ℝ))
    (s : D → ℝ) (hs : M = Unitary.conjStarAlgAut ℝ _ U (diagonal s)) (q : ℝ) (t : ℕ) :
    (chebState M q t).1 =
      Unitary.conjStarAlgAut ℝ _ U (diagonal fun i => chebMode q (s i) t) := by
  let c := Unitary.conjStarAlgAut ℝ _ U
  induction t with
  | zero => simpa [chebState, chebMode] using hs
  | succ t ih =>
    rw [chebState_step, ih]
    have hd : (diagonal fun i => chebMode q (s i) (t+1)) =
        (diagonal fun i => chebMode q (s i) t) ^ 2 - (2 * (q ^ (2 ^ t)) ^ 2) • 1 := by
      ext i j
      by_cases hij : i = j <;> simp [chebMode, pow_two, hij]
    rw [hd, map_sub, map_pow, map_smul, map_one]

/-- Operator-norm control of every intermediate polynomial on the whole training
spectrum. The array carrying the spectral error stays bounded when `q ≤ 1`. -/
theorem chebState_norm_le (M : Matrix D D ℝ) (hM : M.IsHermitian) {q : ℝ} (hq : 0 ≤ q)
    (hb : ∀ i, |hM.eigenvalues i| ≤ 2 * q) (t : ℕ) :
    ‖(chebState M q t).1‖ ≤ 2 * q ^ (2 ^ t) := by
  have hs : M = Unitary.conjStarAlgAut ℝ _ hM.eigenvectorUnitary (diagonal hM.eigenvalues) := by
    simpa [RCLike.ofReal_real_eq_id] using hM.spectral_theorem
  rw [chebState_diagonal _ _ hs]
  simp only [Unitary.conjStarAlgAut_apply, ← Unitary.coe_star, CStarRing.norm_mul_coe_unitary,
    CStarRing.norm_coe_unitary_mul, l2_opNorm_diagonal]
  exact (pi_norm_le_iff_of_nonneg (by positivity)).mpr fun i => chebMode_bound (hb i) t

end RigorousNN.Autoregressive.ParallelIteration
