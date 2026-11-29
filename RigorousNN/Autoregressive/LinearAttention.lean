/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
module

public import Mathlib.Analysis.SpecialFunctions.Log.Basic
public import Mathlib.LinearAlgebra.Matrix.Rank
public import Mathlib.LinearAlgebra.Matrix.ToLinearEquiv
public import Mathlib.LinearAlgebra.Vandermonde

/-!
# Head width and retrieval on a fully visible attention block

We compare single-layer scalar-value mixing matrices with fixed queries and keys.
On a fully visible block a linear feature head factors through its feature coordinates.
A scalar softmax head can already have full rank, because exponentiation takes its
rank-one score matrix to a row-scaled Vandermonde matrix. A two-coordinate positional
softmax head can also approximate simultaneous retrieval. This yields a uniform
error lower bound on bounded real values for narrower linear feature mixers.
-/

@[expose] public section

open scoped BigOperators Matrix

namespace RigorousNN.Autoregressive.Attention

/-- A fixed-query/key softmax mixing matrix on a fully visible block. -/
noncomputable def softmax {I J : Type*} [Fintype J] (s : Matrix I J ℝ) : Matrix I J ℝ :=
  Matrix.of fun i j => Real.exp (s i j) / ∑ t, Real.exp (s i t)

/-- A linear feature mixer, including arbitrary per-row scaling. Row normalization
is obtained by taking the reciprocal row sum as the scale. -/
noncomputable def linearMixer {m n r : ℕ} (scale : Fin m → ℝ)
    (Q : Matrix (Fin m) (Fin r) ℝ) (K : Matrix (Fin n) (Fin r) ℝ) :
    Matrix (Fin m) (Fin n) ℝ :=
  Matrix.diagonal scale * (Q * K.transpose)

/-- The row-normalized linear feature head. Its denominator is the sum of feature
inner products across the visible keys. -/
noncomputable def normalizedLinearMixer {m n r : ℕ}
    (Q : Matrix (Fin m) (Fin r) ℝ) (K : Matrix (Fin n) (Fin r) ℝ) :
    Matrix (Fin m) (Fin n) ℝ :=
  linearMixer (fun i => (∑ j, (Q * K.transpose) i j)⁻¹) Q K

theorem normalizedLinearMixer_apply {m n r : ℕ}
    (Q : Matrix (Fin m) (Fin r) ℝ) (K : Matrix (Fin n) (Fin r) ℝ) (i : Fin m) (j : Fin n) :
    normalizedLinearMixer Q K i j = (Q * K.transpose) i j / ∑ t, (Q * K.transpose) i t := by
  simp [normalizedLinearMixer, linearMixer, Matrix.diagonal_mul, div_eq_inv_mul]

/-- Width bounds rank on a fully visible block, even with a row normalization. -/
theorem linearMixer_rank_le {m n r : ℕ} (scale : Fin m → ℝ)
    (Q : Matrix (Fin m) (Fin r) ℝ) (K : Matrix (Fin n) (Fin r) ℝ) :
    (linearMixer scale Q K).rank ≤ r :=
  (Matrix.rank_mul_le_right _ _).trans ((Matrix.rank_mul_le_left _ _).trans Q.rank_le_width)

private theorem denom_pos {m n : ℕ} (s : Matrix (Fin m) (Fin n) ℝ) (i : Fin m) (j : Fin n) :
    0 < ∑ t, Real.exp (s i t) :=
  (Real.exp_pos _).trans_le (Finset.single_le_sum (fun t _ => (Real.exp_pos (s i t)).le)
    (Finset.mem_univ j))

/-- Consecutive scalar keys and arbitrary distinct scalar queries produce full rank
for every positive row scaling of the exponential kernel. In particular the block
may sit inside a longer causal context with additional denominator terms. -/
theorem exp_scalar_block_rank {n : ℕ} (q : Fin n → ℝ) (hq : Function.Injective q)
    (scale : Fin n → ℝ) (hs : ∀ i, scale i ≠ 0) :
    (Matrix.of fun i j : Fin n => scale i * Real.exp (q i * (j.val : ℝ))).rank = n := by
  have heq : (Matrix.of fun i j : Fin n => scale i * Real.exp (q i * (j.val : ℝ))) =
      Matrix.diagonal scale * Matrix.vandermonde (fun i => Real.exp (q i)) := by
    ext i j
    simp [Matrix.diagonal_mul, mul_comm (q i), Real.exp_nat_mul]
  rw [heq]
  have hV := Matrix.det_vandermonde_ne_zero_iff.mpr (Real.exp_injective.comp hq)
  have hD : (Matrix.diagonal scale).det ≠ 0 := by
    rw [Matrix.det_diagonal]
    exact Finset.prod_ne_zero_iff.mpr fun i _ => hs i
  simpa using Matrix.rank_of_det_ne_zero (by
    rw [Matrix.det_mul]
    exact mul_ne_zero hD hV :
    (Matrix.diagonal scale * Matrix.vandermonde (fun i => Real.exp (q i))).det ≠ 0)

/-- One scalar dot-product softmax head has maximal mixing rank at every length. -/
theorem scalar_softmax_rank {n : ℕ} (q : Fin n → ℝ) (hq : Function.Injective q) :
    (softmax (Matrix.of fun i j : Fin n => q i * (j.val : ℝ))).rank = n := by
  let s := Matrix.of fun i j : Fin n => q i * (j.val : ℝ)
  let scale := fun i : Fin n => (∑ t, Real.exp (s i t))⁻¹
  have heq : softmax s = Matrix.of fun i j : Fin n =>
      scale i * Real.exp (q i * (j.val : ℝ)) := by
    ext i j
    simp [softmax, scale, s, div_eq_inv_mul]
  change (softmax s).rank = n
  rw [heq]
  exact exp_scalar_block_rank q hq scale (fun i => inv_ne_zero (denom_pos s i i).ne')

/-- Exact linear-feature simulation of this scalar softmax head needs width at least
the number of keys. The upper bound is attained by factoring through the identity. -/
theorem scalar_softmax_min_width {n r : ℕ} (q : Fin n → ℝ) (hq : Function.Injective q)
    (scale : Fin n → ℝ) (Q K : Matrix (Fin n) (Fin r) ℝ)
    (h : linearMixer scale Q K = softmax (Matrix.of fun i j : Fin n => q i * (j.val : ℝ))) :
    n ≤ r := by
  simpa [h, scalar_softmax_rank q hq] using linearMixer_rank_le scale Q K

private theorem sum_softmax {m n : ℕ} (s : Matrix (Fin m) (Fin n) ℝ) (i : Fin m) (j : Fin n) :
    ∑ t, softmax s i t = 1 := by
  simp [softmax, div_eq_mul_inv, ← Finset.sum_mul, (denom_pos s i j).ne']

private theorem softmax_le_of_gap {m n : ℕ} (s : Matrix (Fin m) (Fin n) ℝ)
    (i : Fin m) (j k : Fin n) (g : ℝ) (hg : s i k + g ≤ s i j) :
    softmax s i k ≤ Real.exp (-g) := by
  change Real.exp (s i k) / (∑ t, Real.exp (s i t)) ≤ _
  rw [div_le_iff₀ (denom_pos s i j)]
  calc
    Real.exp (s i k) ≤ Real.exp (-g + s i j) := Real.exp_le_exp.mpr (by linarith)
    _ = Real.exp (-g) * Real.exp (s i j) := Real.exp_add _ _
    _ ≤ _ := mul_le_mul_of_nonneg_left
      (Finset.single_le_sum (fun t _ => (Real.exp_pos (s i t)).le) (Finset.mem_univ j))
      (Real.exp_pos _).le

/-- If a key wins by margin `g`, its value is recovered with absolute error at most
`2 n exp(-g)` for all scalar values in the unit interval centered at zero. -/
theorem softmax_retrieval_error {m n : ℕ} (s : Matrix (Fin m) (Fin n) ℝ)
    (i : Fin m) (j : Fin n) (g : ℝ) (hg : ∀ k, k ≠ j → s i k + g ≤ s i j)
    (x : Fin n → ℝ) (hx : ∀ k, |x k| ≤ 1) :
    |(softmax s *ᵥ x) i - x j| ≤ 2 * n * Real.exp (-g) := by
  have hsum : (softmax s *ᵥ x) i - x j = ∑ k, softmax s i k * (x k - x j) := by
    simp only [Matrix.mulVec, dotProduct, mul_sub, Finset.sum_sub_distrib, ← Finset.sum_mul,
      sum_softmax s i j, one_mul]
  rw [hsum]
  calc
    _ ≤ ∑ k, |softmax s i k * (x k - x j)| := Finset.abs_sum_le_sum_abs _ _
    _ ≤ ∑ _ : Fin n, Real.exp (-g) * 2 := by
      refine Finset.sum_le_sum fun k _ => ?_
      by_cases h : k = j
      · simp [h, (Real.exp_pos _).le]
      have hnonneg : 0 ≤ softmax s i k := div_nonneg (Real.exp_pos _).le (denom_pos s i j).le
      rw [abs_mul, abs_of_nonneg hnonneg]
      apply mul_le_mul (softmax_le_of_gap s i j k g (hg k h)) _ (abs_nonneg _) (Real.exp_pos _).le
      exact (abs_sub _ _).trans (by linarith [hx k, hx j])
    _ = _ := by simp; ring

/-- Two-dimensional positional dot-product scores for nearest-position retrieval. -/
noncomputable def positionalScores (n : ℕ) (g : ℝ) : Matrix (Fin n) (Fin n) ℝ :=
  (Matrix.of fun (i : Fin n) => ![2 * g * (i.val : ℝ), -g]) *
    (Matrix.of fun (j : Fin n) => ![(j.val : ℝ), (j.val : ℝ)^2]).transpose

private theorem positional_gap {n : ℕ} (g : ℝ) (hg : 0 ≤ g) (i k : Fin n) (hki : k ≠ i) :
    positionalScores n g i k + g ≤ positionalScores n g i i := by
  have hsq : 1 ≤ ((i.val : ℝ) - (k.val : ℝ)) ^ 2 := by
    rcases lt_or_gt_of_ne hki with h | h
    · have hd : (k.val : ℝ) + 1 ≤ (i.val : ℝ) := by exact_mod_cast h
      nlinarith [mul_nonneg (by linarith : 0 ≤ (i.val : ℝ) - k.val - 1)
        (by linarith : 0 ≤ (i.val : ℝ) - k.val + 1)]
    · have hd : (i.val : ℝ) + 1 ≤ (k.val : ℝ) := by exact_mod_cast h
      nlinarith [mul_nonneg (by linarith : 0 ≤ (k.val : ℝ) - i.val - 1)
        (by linarith : 0 ≤ (k.val : ℝ) - i.val + 1)]
  simp [positionalScores, Matrix.mul_apply, Fin.sum_univ_two]
  nlinarith [mul_nonneg hg (sub_nonneg.mpr hsq)]

/-- Every rank-deficient mixer kills a bounded value vector attaining one at some
coordinate. The argument normalizes a nonzero null vector at a maximal entry. -/
private theorem exists_bounded_null {n : ℕ} (A : Matrix (Fin n) (Fin n) ℝ)
    (hA : A.rank < n) : ∃ (x : Fin n → ℝ) (i : Fin n),
      (∀ j, |x j| ≤ 1) ∧ x i = 1 ∧ A *ᵥ x = 0 := by
  have hd : A.det = 0 := by
    by_contra hn
    have he : A.rank = n := by simpa using Matrix.rank_of_det_ne_zero hn
    omega
  obtain ⟨v, hv, hAv⟩ := Matrix.exists_mulVec_eq_zero_iff.mpr hd
  obtain ⟨j, hj⟩ : ∃ j, v j ≠ 0 := by
    by_contra! h
    exact hv (funext h)
  obtain ⟨i, _, hi⟩ := Finset.exists_max_image Finset.univ (fun k => |v k|)
    ⟨j, Finset.mem_univ _⟩
  have hi' : 0 < |v i| := (abs_pos.mpr hj).trans_le (hi j (Finset.mem_univ _))
  have hvi : v i ≠ 0 := abs_pos.mp hi'
  refine ⟨(v i)⁻¹ • v, i, ?_, ?_, ?_⟩
  · intro k
    change |(v i)⁻¹ * v k| ≤ 1
    rw [abs_mul, abs_inv, ← div_eq_inv_mul, div_le_one hi']
    exact hi k (Finset.mem_univ _)
  · simp [hvi]
  · simp [Matrix.mulVec_smul, hAv]

/-- For any tolerance in `(0,1]`, finite two-coordinate positional softmax
retrieves all bounded values within that tolerance. The same scores give,
against every width strictly below the number of keys, a bounded input with
absolute error at least `1 - ε` at some query position. -/
theorem robust_positional_softmax_separation {n : ℕ} (hn : 0 < n) {ε : ℝ}
    (hε : 0 < ε) (hε1 : ε ≤ 1) :
    ∃ g : ℝ,
      (∀ (x : Fin n → ℝ), (∀ j, |x j| ≤ 1) → ∀ i,
        |(softmax (positionalScores n g) *ᵥ x) i - x i| ≤ ε) ∧
      ∀ (r : ℕ), r < n → ∀ (scale : Fin n → ℝ) (Q K : Matrix (Fin n) (Fin r) ℝ),
        ∃ (x : Fin n → ℝ) (i : Fin n), (∀ j, |x j| ≤ 1) ∧
          1 - ε ≤ |(softmax (positionalScores n g) *ᵥ x) i - (linearMixer scale Q K *ᵥ x) i| := by
  have hn' : (1 : ℝ) ≤ n := by exact_mod_cast hn
  let g := Real.log (2 * (n : ℝ) / ε)
  have hg : 0 ≤ g := Real.log_nonneg ((le_div_iff₀ hε).mpr (by linarith))
  have he : 2 * (n : ℝ) * Real.exp (-g) = ε := by
    rw [Real.exp_neg, Real.exp_log (by positivity : 0 < 2 * (n : ℝ) / ε)]
    field_simp
  have hretrieve (x : Fin n → ℝ) (hx : ∀ j, |x j| ≤ 1) (i : Fin n) :
      |(softmax (positionalScores n g) *ᵥ x) i - x i| ≤ ε :=
    (softmax_retrieval_error _ i i g (positional_gap g hg i) x hx).trans_eq he
  refine ⟨g, hretrieve, ?_⟩
  intro r hr scale Q K
  obtain ⟨x, i, hx, hxi, hzero⟩ := exists_bounded_null (linearMixer scale Q K)
    ((linearMixer_rank_le scale Q K).trans_lt hr)
  refine ⟨x, i, hx, ?_⟩
  have h := (abs_le.mp (hretrieve x hx i)).1
  rw [hxi] at h
  rw [hzero, Pi.zero_apply, sub_zero]
  exact (by linarith : 1 - ε ≤ (softmax (positionalScores n g) *ᵥ x) i).trans
    (le_abs_self _)

end RigorousNN.Autoregressive.Attention
