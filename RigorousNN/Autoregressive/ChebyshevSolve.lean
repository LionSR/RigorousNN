/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
module

public import RigorousNN.Autoregressive.ChebyshevHead

/-!
# An accelerated linear solve with fixed weights and a bounded readout divisor

The two tied heads store two square arrays on one working token per coordinate
plus one homogeneous coordinate. On a positive definite system the rate is
governed by the square root of the spectral condition number. All matrix and
right-hand-side dependence is in the initial state.
-/

@[expose] public section

open Matrix
open scoped Matrix Matrix.Norms.L2Operator

namespace RigorousNN.Autoregressive.ParallelIteration

variable {D E : Type*} [Fintype D] [DecidableEq D] [Fintype E] [DecidableEq E]

private def embedZero (D : Type*) : (D → ℝ) →ₗ[ℝ] (D ⊕ Unit → ℝ) where
  toFun x := Sum.elim x fun _ => 0
  map_add' x y := funext fun i => by cases i <;> simp
  map_smul' c x := funext fun i => by cases i <;> simp

/-- The augmented initial matrix. Its lower-right entry starts at the same
scalar used for the identity part of the upper-left block. -/
def chebStart {R : Type*} [CommRing R] (A : Matrix D D R) (b : D → R) (q h : R) :
    Matrix (D ⊕ Unit) (D ⊕ Unit) R :=
  fromBlocks ((1 + q ^ 2) • 1 - h • A)
    (Matrix.of fun i (_ : Unit) => h * b i) 0 ((1 + q ^ 2) • 1)

private theorem start_solution (A : Matrix D D ℝ) (b z : D → ℝ) (q h : ℝ)
    (hz : A *ᵥ z = b) :
    chebStart A b q h *ᵥ homogeneous z = (1 + q ^ 2) • homogeneous z := by
  rw [chebStart, fromBlocks_mulVec]
  funext i
  cases i with
  | inl j =>
    change (((1+q^2) • 1 - h • A) *ᵥ z + _ ) j = _
    simp [sub_mulVec, smul_mulVec, homogeneous, Matrix.mulVec, dotProduct, hz]
  | inr j => simp [homogeneous, smul_mulVec]

private theorem start_zero (A : Matrix D D ℝ) (b : D → ℝ) (q h : ℝ) (x : D → ℝ) :
    chebStart A b q h *ᵥ embedZero D x =
      embedZero D (((1 + q ^ 2) • 1 - h • A) *ᵥ x) := by
  rw [chebStart, fromBlocks_mulVec]
  funext i
  cases i <;> simp [embedZero, Function.comp_def, Matrix.mulVec, dotProduct]

private theorem intertwine (M : Matrix D D ℝ) (N : Matrix E E ℝ)
    (f : (E → ℝ) →ₗ[ℝ] (D → ℝ)) (hf : ∀ x, M *ᵥ f x = f (N *ᵥ x)) (q : ℝ) (t : ℕ) :
    ∀ x, (chebState M q t).1 *ᵥ f x = f ((chebState N q t).1 *ᵥ x) := by
  induction t with
  | zero => simpa [chebState] using hf
  | succ t ih =>
    intro x
    rw [chebState_step, chebState_step, sub_mulVec, sub_mulVec, pow_two,
      pow_two (chebState N q t).1,
      ← mulVec_mulVec, ← mulVec_mulVec, ih, ih, smul_mulVec, smul_mulVec, one_mulVec, one_mulVec,
      map_sub, map_smul]

private theorem cheb_eigen (M : Matrix D D ℝ) (x : D → ℝ) (v q : ℝ) (hv : M *ᵥ x = v • x)
    (t : ℕ) : (chebState M q t).1 *ᵥ x = chebMode q v t • x := by
  induction t with
  | zero => simpa [chebState, chebMode] using hv
  | succ t ih =>
    rw [chebState_step, sub_mulVec, pow_two, ← mulVec_mulVec, ih, mulVec_smul, ih,
      smul_mulVec, one_mulVec, smul_smul, ← sub_smul, chebMode, pow_two (chebMode q v t)]

/-- Read a parameter vector by dividing by the last coordinate of the actual output. -/
def readHomogeneous {R : Type*} [Field R] (v : D ⊕ Unit → R) : D → R :=
  fun i => v (.inl i) / v (.inr ())

/-- Full output decomposition. The last coordinate is `1+(q^(2^t))²` for every
input. In particular it lies between one and two as soon as `0 ≤ q ≤ 1`. -/
theorem cheb_output (A : Matrix D D ℝ) (b z w : D → ℝ) (hz : A *ᵥ z = b) (q h : ℝ) (t : ℕ) :
    let v := (chebState (chebStart A b q h) q t).1 *ᵥ homogeneous w
    let S : Matrix D D ℝ := (1 + q ^ 2) • 1 - h • A
    v (.inr ()) = 1 + (q ^ (2 ^ t)) ^ 2 ∧
    readHomogeneous v - z =
      (1 + (q ^ (2 ^ t)) ^ 2)⁻¹ • ((chebState S q t).1 *ᵥ (w - z)) := by
  let S : Matrix D D ℝ := (1 + q ^ 2) • 1 - h • A
  have hw : homogeneous w = homogeneous z + embedZero D (w - z) := by
    funext i
    cases i <;> simp [homogeneous, embedZero]
  have he := cheb_eigen _ _ _ q (start_solution A b z q h hz) t
  rw [chebMode_normalizer] at he
  have he' := intertwine _ S (embedZero D) (start_zero A b q h) q t (w-z)
  dsimp only
  rw [hw, mulVec_add, he, he']
  have hpos : 0 < 1 + (q ^ (2 ^ t)) ^ 2 := by positivity
  constructor
  · simp [homogeneous, embedZero]
  · funext i
    simp [readHomogeneous, homogeneous, embedZero, S, div_eq_mul_inv]
    field_simp
    ring

private theorem shifted_diagonal (A : Matrix D D ℝ) (hA : A.IsHermitian) (a h : ℝ) :
    a • 1 - h • A = Unitary.conjStarAlgAut ℝ _ hA.eigenvectorUnitary
      (diagonal fun i => a - h * hA.eigenvalues i) := by
  have hs : A = Unitary.conjStarAlgAut ℝ _ hA.eigenvectorUnitary (diagonal hA.eigenvalues) := by
    simpa [RCLike.ofReal_real_eq_id] using hA.spectral_theorem
  have hd : (diagonal fun i => a - h * hA.eigenvalues i) =
      a • 1 - h • diagonal hA.eigenvalues := by
    ext i j
    by_cases hij : i = j <;> simp [hij]
  rw [hd, map_sub, map_smul, map_one, map_smul, ← hs]

/-- The scaled two-head iteration for an arbitrary spectral interval. The endpoints
`u²` and `v²` may coincide. No eigendecomposition appears in the head or its input. -/
theorem tied_chebyshev_solve (A : Matrix D D ℝ) (hA : A.IsHermitian)
    (b z w : D → ℝ) (hz : A *ᵥ z = b) {u v : ℝ} (hu : 0 < u) (hv : u ≤ v)
    (hb : ∀ i, u ^ 2 ≤ hA.eigenvalues i ∧ hA.eigenvalues i ≤ v ^ 2) (t : ℕ) :
    let q := (v - u) / (v + u)
    let h := 4 / (v + u) ^ 2
    let out := (chebState (chebStart A b q h) q t).1 *ᵥ homogeneous w
    1 ≤ out (.inr ()) ∧ out (.inr ()) ≤ 2 ∧
    ‖WithLp.toLp 2 (readHomogeneous out - z)‖ ≤
      (2 * q ^ (2 ^ t) / (1 + (q ^ (2 ^ t)) ^ 2)) * ‖WithLp.toLp 2 (w - z)‖ := by
  let q := (v - u) / (v + u)
  let h := 4 / (v + u) ^ 2
  let S : Matrix D D ℝ := (1 + q ^ 2) • 1 - h • A
  let s (i : D) := (1 + q ^ 2) - h * hA.eigenvalues i
  have hpos : 0 < v + u := by linarith
  have hq : 0 ≤ q := div_nonneg (sub_nonneg.mpr hv) hpos.le
  have hq1 : q ≤ 1 := (div_le_one hpos).mpr (by linarith)
  have hlo : 1 + q ^ 2 - h * u ^ 2 = 2 * q := by dsimp [q, h]; field_simp; ring
  have hhi : 1 + q ^ 2 - h * v ^ 2 = -(2 * q) := by dsimp [q, h]; field_simp; ring
  have hs (i : D) : |s i| ≤ 2 * q := by
    obtain ⟨ha, hb'⟩ := hb i
    have hh : 0 ≤ h := by dsimp [h]; positivity
    exact abs_le.mpr ⟨by dsimp [s]; nlinarith [mul_le_mul_of_nonneg_left hb' hh],
      by dsimp [s]; nlinarith [mul_le_mul_of_nonneg_left ha hh]⟩
  have ha : ‖(chebState S q t).1‖ ≤ 2 * q ^ (2 ^ t) := by
    rw [chebState_diagonal _ s (shifted_diagonal A hA _ _)]
    simp only [Unitary.conjStarAlgAut_apply, ← Unitary.coe_star, CStarRing.norm_mul_coe_unitary,
      CStarRing.norm_coe_unitary_mul, l2_opNorm_diagonal]
    exact (pi_norm_le_iff_of_nonneg (by positivity)).mpr fun i => chebMode_bound (hs i) t
  obtain ⟨hden, herr⟩ := cheb_output A b z w hz q h t
  have hscale : 0 < 1 + (q ^ (2 ^ t)) ^ 2 := by positivity
  have hb1 : (q ^ (2 ^ t)) ^ 2 ≤ 1 := pow_le_one₀ (pow_nonneg hq _) (pow_le_one₀ hq hq1)
  dsimp only
  rw [hden, herr, WithLp.toLp_smul, norm_smul, Real.norm_eq_abs, abs_of_pos (inv_pos.mpr hscale)]
  refine ⟨by linarith [sq_nonneg (q ^ (2 ^ t))], by linarith, ?_⟩
  have hvec := (chebState S q t).1.l2_opNorm_mulVec (WithLp.toLp 2 (w - z))
  calc
    _ ≤ (1 + (q ^ (2 ^ t)) ^ 2)⁻¹ *
        ((2 * q ^ (2 ^ t)) * ‖WithLp.toLp 2 (w - z)‖) :=
      mul_le_mul_of_nonneg_left (hvec.trans (mul_le_mul_of_nonneg_right ha (norm_nonneg _)))
        (inv_nonneg.mpr hscale.le)
    _ = _ := by ring

end RigorousNN.Autoregressive.ParallelIteration
