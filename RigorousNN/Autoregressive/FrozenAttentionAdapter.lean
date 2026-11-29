/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
module

public import RigorousNN.Autoregressive.AttentionDimension

/-!
# Minimum adapter rank with frozen features and keys

A low-rank query update is observed only through the input features and the centered
keys. Two subspace tests detect the unreachable part of a requested attention change.
For every reachable change, its log-odds residual gives the exact adapter rank.
-/

@[expose] public section

open scoped Matrix BigOperators

namespace RigorousNN.Autoregressive.Attention

section MatrixLift

variable {F I J S T : Type*} [Field F] [Fintype J] [Fintype S] [Fintype T]

/-- An inner inverse on finite-dimensional coordinates. Both domain and codomain
may have redundant coordinates or dimension zero. -/
theorem exists_matrix_innerInverse [Fintype I] (A : Matrix I J F) :
    ∃ G : Matrix J I F, A * G * A = A := by
  classical
  let f := A.toLin'
  obtain ⟨s, hs⟩ := f.rangeRestrict.exists_rightInverse_of_surjective f.range_rangeRestrict
  obtain ⟨p, hp⟩ := (LinearMap.range f).subtype.exists_leftInverse_of_injective
    (LinearMap.range f).ker_subtype
  refine ⟨(s.comp p).toMatrix', Matrix.toLin'.injective ?_⟩
  apply LinearMap.ext
  intro x
  rw [Matrix.toLin'_mul_apply, Matrix.toLin'_mul_apply, Matrix.toLin'_toMatrix']
  funext i
  change f (s (p (f x))) i = f x i
  have hx : p (f x) = f.rangeRestrict x := LinearMap.congr_fun hp (f.rangeRestrict x)
  rw [hx]
  exact congrArg (fun z : LinearMap.range f => z.val i) (LinearMap.congr_fun hs (f.rangeRestrict x))

/-- The optimum rank for a two-sided matrix lift. The range test says each desired
output column can be produced; the kernel test says inputs identified by the frozen
right factor receive the same response. -/
theorem matrix_lift_min_rank [Finite I] (X : Matrix I S F) (Y : Matrix T J F)
    (R : Matrix I J F) (r : ℕ) :
    (∃ B : Matrix S T F, B.rank ≤ r ∧ X * B * Y = R) ↔
      LinearMap.range R.mulVecLin ≤ LinearMap.range X.mulVecLin ∧
      LinearMap.ker Y.mulVecLin ≤ LinearMap.ker R.mulVecLin ∧ R.rank ≤ r := by
  classical
  let := Fintype.ofFinite I
  constructor
  · rintro ⟨B, hr, rfl⟩
    refine ⟨?_, ?_, ((Matrix.rank_mul_le_left _ _).trans (Matrix.rank_mul_le_right _ _)).trans hr⟩
    · rintro _ ⟨x, rfl⟩
      exact ⟨B.mulVecLin (Y.mulVecLin x), by simp⟩
    · intro x hx
      simp [LinearMap.mem_ker, LinearMap.mem_ker.mp hx]
  · rintro ⟨hc, hk, hr⟩
    obtain ⟨G, hG⟩ := exists_matrix_innerInverse X
    obtain ⟨H, hH⟩ := exists_matrix_innerInverse Y
    have left : X * G * R = R := by
      apply Matrix.toLin'.injective
      apply LinearMap.ext
      intro x
      obtain ⟨v, hv⟩ := hc (LinearMap.mem_range_self R.mulVecLin x)
      have hx := LinearMap.congr_fun (congrArg Matrix.mulVecLin hG) v
      simpa only [Matrix.toLin'_apply', Matrix.mulVecLin_mul, LinearMap.comp_apply, ← hv] using hx
    have right : R * H * Y = R := by
      apply Matrix.toLin'.injective
      apply LinearMap.ext
      intro x
      have hx := LinearMap.congr_fun (congrArg Matrix.mulVecLin hH) x
      have hy : H.mulVecLin (Y.mulVecLin x) - x ∈ LinearMap.ker Y.mulVecLin := by
        simpa only [LinearMap.mem_ker, map_sub, sub_eq_zero, Matrix.mulVecLin_mul,
          LinearMap.comp_apply] using hx
      simpa only [LinearMap.mem_ker, map_sub, sub_eq_zero, Matrix.toLin'_apply',
        Matrix.mulVecLin_mul, LinearMap.comp_apply] using hk hy
    refine ⟨G * R * H, ?_, ?_⟩
    · exact ((Matrix.rank_mul_le_left _ _).trans (Matrix.rank_mul_le_right _ _)).trans hr
    · calc
        X * (G * R * H) * Y = (X * G * R) * H * Y := by simp only [Matrix.mul_assoc]
        _ = R := by rw [left, right]

end MatrixLift

/-- Query projection with frozen input features and frozen keys. -/
noncomputable def projectedHead {m n p d : ℕ} (X : Matrix (Fin m) (Fin p) ℝ)
    (W : Matrix (Fin p) (Fin d) ℝ) (K : Matrix (Fin n) (Fin d) ℝ) :=
  softmax (X * W * K.transpose)

/-- Key differences from the reference token, stored as columns. -/
def keyDifferences {n d : ℕ} (K : Matrix (Fin n) (Fin d) ℝ) (ref : Fin n) :
    Matrix (Fin d) (Fin n) ℝ := Matrix.of fun k j => K j k - K ref k

theorem logOdds_projectedHead {m n p d : ℕ} (X : Matrix (Fin m) (Fin p) ℝ)
    (W : Matrix (Fin p) (Fin d) ℝ) (K : Matrix (Fin n) (Fin d) ℝ) (ref : Fin n) :
    logOdds (projectedHead X W K) ref = X * W * keyDifferences K ref := by
  rw [projectedHead, logOdds_softmax]
  ext i j
  simp [keyDifferences, Matrix.mul_apply, mul_sub, Finset.sum_sub_distrib]

private theorem softmax_center_scores {m n : ℕ} (A : Matrix (Fin m) (Fin n) ℝ) (ref : Fin n) :
    softmax (logOdds (softmax A) ref) = softmax A := by
  have hpos (i : Fin m) : 0 < ∑ j, Real.exp (A i j) :=
    (Real.exp_pos (A i ref)).trans_le (Finset.single_le_sum (fun j _ => (Real.exp_pos _).le)
      (Finset.mem_univ ref))
  apply softmax_logOdds
  · exact fun i j => div_pos (Real.exp_pos _) (hpos i)
  · intro i
    simp [softmax, div_eq_mul_inv, ← Finset.sum_mul, (hpos i).ne']

/-- Necessary and sufficient conditions for an adapter of budget `r` to realize a
prescribed positive stochastic attention pattern. Rows may stack any finite set of
query observations to which the same projection must apply. -/
theorem frozen_query_adapter_iff {m n p d : ℕ} (X : Matrix (Fin m) (Fin p) ℝ)
    (W : Matrix (Fin p) (Fin d) ℝ) (K : Matrix (Fin n) (Fin d) ℝ)
    (P : Matrix (Fin m) (Fin n) ℝ) (ref : Fin n)
    (hp : ∀ i j, 0 < P i j) (hs : ∀ i, ∑ j, P i j = 1) (r : ℕ) :
    let Y := keyDifferences K ref
    let R := logOdds P ref - X * W * Y
    (∃ B : Matrix (Fin p) (Fin d) ℝ, B.rank ≤ r ∧ projectedHead X (W + B) K = P) ↔
      LinearMap.range R.mulVecLin ≤ LinearMap.range X.mulVecLin ∧
      LinearMap.ker Y.mulVecLin ≤ LinearMap.ker R.mulVecLin ∧ R.rank ≤ r := by
  dsimp only
  rw [← matrix_lift_min_rank]
  apply exists_congr
  intro B
  apply and_congr_right
  intro _
  constructor
  · intro h
    have e := congrArg (fun S => logOdds S ref) h
    rw [logOdds_projectedHead, Matrix.mul_add, Matrix.add_mul] at e
    exact eq_sub_of_add_eq' e
  · intro h
    have e : logOdds (projectedHead X (W + B) K) ref = logOdds P ref := by
      rw [logOdds_projectedHead, Matrix.mul_add, Matrix.add_mul, h]
      abel
    have a := congrArg softmax e
    rw [softmax_logOdds P ref hp hs] at a
    exact (softmax_center_scores _ ref).symm.trans a

/-- Minimum inner width in the usual two-matrix adapter parameterization.
Reachability is determined by the two frozen subspaces. Every feasible change
has a factorization of precisely its observable rank, including rank zero. -/
theorem frozen_query_lora_min_width {m n p d : ℕ} (X : Matrix (Fin m) (Fin p) ℝ)
    (W : Matrix (Fin p) (Fin d) ℝ) (K : Matrix (Fin n) (Fin d) ℝ)
    (P : Matrix (Fin m) (Fin n) ℝ) (ref : Fin n)
    (hp : ∀ i j, 0 < P i j) (hs : ∀ i, ∑ j, P i j = 1) :
    let Y := keyDifferences K ref
    let R := logOdds P ref - X * W * Y
    (LinearMap.range R.mulVecLin ≤ LinearMap.range X.mulVecLin ∧
      LinearMap.ker Y.mulVecLin ≤ LinearMap.ker R.mulVecLin) ↔
      (∃ (U : Matrix (Fin p) (Fin R.rank) ℝ) (V : Matrix (Fin d) (Fin R.rank) ℝ),
        projectedHead X (W + U * V.transpose) K = P) ∧
      ∀ (r : ℕ) (U : Matrix (Fin p) (Fin r) ℝ) (V : Matrix (Fin d) (Fin r) ℝ),
        projectedHead X (W + U * V.transpose) K = P → R.rank ≤ r := by
  let R := logOdds P ref - X * W * keyDifferences K ref
  have test := frozen_query_adapter_iff X W K P ref hp hs
  have lower (r : ℕ) (U : Matrix (Fin p) (Fin r) ℝ) (V : Matrix (Fin d) (Fin r) ℝ)
      (h : projectedHead X (W + U * V.transpose) K = P) :=
    (test r |>.mp ⟨U * V.transpose, (Matrix.rank_mul_le_left ..).trans U.rank_le_width, h⟩).2.2
  constructor
  · rintro ⟨hc, hk⟩
    obtain ⟨B, hB, he⟩ := (test R.rank).mpr ⟨hc, hk, le_rfl⟩
    have eqn : B.rank = R.rank := le_antisymm hB ((test B.rank).mp ⟨B, le_rfl, he⟩).2.2
    obtain ⟨U, V, hUV⟩ := exists_query_key_factorization B
    have w : ∃ (U : Matrix (Fin p) (Fin B.rank) ℝ) (V : Matrix (Fin d) (Fin B.rank) ℝ),
        projectedHead X (W + U * V.transpose) K = P := ⟨U, V, by simpa [hUV] using he⟩
    rw [eqn] at w
    exact ⟨w, lower⟩
  · rintro ⟨⟨U, V, h⟩, _⟩
    have e := (test R.rank).mp ⟨U * V.transpose,
      (Matrix.rank_mul_le_left ..).trans U.rank_le_width, h⟩
    exact ⟨e.1, e.2.1⟩

end RigorousNN.Autoregressive.Attention
