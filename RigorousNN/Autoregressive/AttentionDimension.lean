/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
module

public import RigorousNN.Autoregressive.LinearAttention
public import Mathlib.Topology.Instances.Matrix

/-!
# Exact key dimension for a positive stochastic attention pattern

For fixed queries and keys, ordinary matrix rank gives the minimum width of a
linear-feature mixer. Softmax has a different invariant. Subtract the log probability
of one reference key from each log probability in a row. The rank of the resulting
log-odds matrix is exactly the least query/key dimension of a dot-product softmax head.
-/

@[expose] public section

open scoped Matrix BigOperators

namespace RigorousNN.Autoregressive.Attention

/-- Factorization through exactly as many feature coordinates as the matrix's rank.
The keys encode column coordinates in a basis of the image. -/
theorem exists_query_key_factorization {F I J : Type*} [Field F] [Fintype J]
    (A : Matrix I J F) :
    ∃ (Q : Matrix I (Fin A.rank) F) (K : Matrix J (Fin A.rank) F),
      Q * K.transpose = A := by
  classical
  let W := LinearMap.range A.mulVecLin
  let b : Module.Basis (Fin A.rank) F W := Module.finBasis F W
  let col (j : J) : W := ⟨A.col j, Pi.single j 1, by simp⟩
  refine ⟨Matrix.of fun i k => (b k).val i, Matrix.of fun j k => b.repr (col j) k, ?_⟩
  ext i j
  have he := congrArg (fun (w : W) => (w : I → F) i) (b.sum_repr (col j))
  rw [show (col j).val i = A i j by rfl] at he
  simpa only [Matrix.mul_apply, Matrix.transpose_apply, Matrix.of_apply, Submodule.coe_sum,
    Finset.sum_apply, Submodule.coe_smul, Pi.smul_apply, smul_eq_mul, mul_comm] using he

/-- For linear feature mixers the minimum feature dimension of any real mixing
matrix is precisely its ordinary rank. -/
theorem linearMixer_min_dimension {m n : ℕ} (A : Matrix (Fin m) (Fin n) ℝ) :
    (∃ (Q : Matrix (Fin m) (Fin A.rank) ℝ) (K : Matrix (Fin n) (Fin A.rank) ℝ),
      linearMixer (fun _ => 1) Q K = A) ∧
    ∀ r (scale : Fin m → ℝ) (Q : Matrix (Fin m) (Fin r) ℝ) (K : Matrix (Fin n) (Fin r) ℝ),
      linearMixer scale Q K = A → A.rank ≤ r := by
  obtain ⟨Q, K, h⟩ := exists_query_key_factorization A
  exact ⟨⟨Q, K, by simp [linearMixer, h]⟩, fun _ scale Q K h => h ▸ linearMixer_rank_le scale Q K⟩

/-- Reference-key log odds. Subtracting the same log probability in each row removes
exactly the per-row additive constant invisible to softmax. -/
noncomputable def logOdds {m n : ℕ} (P : Matrix (Fin m) (Fin n) ℝ) (ref : Fin n) :
    Matrix (Fin m) (Fin n) ℝ :=
  Matrix.of fun i j => Real.log (P i j) - Real.log (P i ref)

/-- Softmax cancels its own log normalization when taking reference-key log odds. -/
theorem logOdds_softmax {m n : ℕ} (s : Matrix (Fin m) (Fin n) ℝ) (ref : Fin n) :
    logOdds (softmax s) ref = Matrix.of fun i j => s i j - s i ref := by
  ext i j
  have hpos : 0 < ∑ t, Real.exp (s i t) :=
    (Real.exp_pos (s i ref)).trans_le (Finset.single_le_sum (fun k _ => (Real.exp_pos _).le)
      (Finset.mem_univ ref))
  simp [logOdds, softmax, Real.log_div (Real.exp_pos _).ne' hpos.ne', Real.log_exp]

/-- Inverting the row-wise softmax on strictly positive probability rows. -/
theorem softmax_logOdds {m n : ℕ} (P : Matrix (Fin m) (Fin n) ℝ) (ref : Fin n)
    (hp : ∀ i j, 0 < P i j) (hs : ∀ i, ∑ j, P i j = 1) :
    softmax (logOdds P ref) = P := by
  ext i j
  simp [softmax, logOdds, Real.exp_sub, Real.exp_log (hp _ _), div_eq_mul_inv,
    ← Finset.sum_mul, hs, (hp i ref).ne']

/-- A dot-product head of width `r` has reference log odds of rank at most `r`. -/
theorem logOdds_softmax_rank_le {m n r : ℕ} (Q : Matrix (Fin m) (Fin r) ℝ)
    (K : Matrix (Fin n) (Fin r) ℝ) (ref : Fin n) :
    (logOdds (softmax (Q * K.transpose)) ref).rank ≤ r := by
  let centered : Matrix (Fin n) (Fin r) ℝ := Matrix.of fun j k => K j k - K ref k
  have h : logOdds (softmax (Q * K.transpose)) ref = Q * centered.transpose := by
    rw [logOdds_softmax]
    ext i j
    simp [centered, Matrix.mul_apply, mul_sub, Finset.sum_sub_distrib]
  rw [h]
  exact (Matrix.rank_mul_le_left _ _).trans Q.rank_le_width

/-- The least key dimension of a dot-product softmax head realizing `P` equals the
rank of its log odds for any fixed reference key. The logits and parameters are real,
and each probability is strictly positive. -/
theorem softmax_min_dimension {m n : ℕ} (P : Matrix (Fin m) (Fin n) ℝ) (ref : Fin n)
    (hp : ∀ i j, 0 < P i j) (hs : ∀ i, ∑ j, P i j = 1) :
    (∃ (Q : Matrix (Fin m) (Fin (logOdds P ref).rank) ℝ)
      (K : Matrix (Fin n) (Fin (logOdds P ref).rank) ℝ), softmax (Q * K.transpose) = P) ∧
    ∀ r (Q : Matrix (Fin m) (Fin r) ℝ) (K : Matrix (Fin n) (Fin r) ℝ),
      softmax (Q * K.transpose) = P → (logOdds P ref).rank ≤ r := by
  constructor
  · obtain ⟨Q, K, he⟩ := exists_query_key_factorization (logOdds P ref)
    exact ⟨Q, K, by rw [he, softmax_logOdds P ref hp hs]⟩
  · intro r Q K he
    rw [← he]
    exact logOdds_softmax_rank_le Q K ref


open Filter Topology

/-- The logarithm of the sum of the two positive exponential features. -/
noncomputable def softplus (x : ℝ) := Real.log (1 + Real.exp x)

/-- Softplus stays between the ReLU ramp and that ramp plus `log 2`. -/
lemma softplus_bounds (x : ℝ) :
    max 0 x ≤ softplus x ∧ softplus x ≤ max 0 x + Real.log 2 := by
  have hp : 0 < 1 + Real.exp x := by positivity
  constructor
  · apply (Real.le_log_iff_exp_le hp).mpr
    rcases le_total 0 x with hx | hx
    · simp [max_eq_right hx]
    · simp [max_eq_left hx, (Real.exp_pos _).le]
  · apply (Real.log_le_iff_le_exp hp).mpr
    rw [Real.exp_add, Real.exp_log (by norm_num)]
    linarith [Real.one_le_exp (le_max_left 0 x), Real.exp_le_exp.mpr (le_max_right 0 x)]

private lemma tendsto_scaled_softplus (x : ℝ) :
    Tendsto (fun t : ℝ => softplus (t * x) / t) atTop (𝓝 (max 0 x)) := by
  have hu : Tendsto (fun t : ℝ => max 0 x + Real.log 2 / t) atTop (𝓝 (max 0 x)) := by
    simpa using (tendsto_const_nhds (x := max 0 x)).add
      (tendsto_const_nhds.div_atTop tendsto_id : Tendsto (fun t : ℝ => Real.log 2 / t) atTop (𝓝 0))
  apply tendsto_of_tendsto_of_tendsto_of_le_of_le' tendsto_const_nhds hu
  · filter_upwards [eventually_gt_atTop (0 : ℝ)] with t ht
    rw [le_div_iff₀ ht, mul_comm]
    simpa [mul_max_of_nonneg _ _ ht.le] using (softplus_bounds (t * x)).1
  · filter_upwards [eventually_gt_atTop (0 : ℝ)] with t ht
    rw [div_le_iff₀ ht, add_mul, div_mul_cancel₀ _ ht.ne', mul_comm (max 0 x)]
    simpa [mul_max_of_nonneg _ _ ht.le] using (softplus_bounds (t * x)).2

/-- Finite positional logits for the two-feature positive kernel. -/
noncomputable def softplusScores (n : ℕ) (t : ℝ) : Matrix (Fin n) (Fin (n + 1)) ℝ :=
  Matrix.of fun i j => softplus (t * ((j.val : ℝ) - (i.val : ℝ)))

/-- For a sufficiently large finite temperature, log odds of the positive two-feature
kernel have a nonsingular minor. The scaled minor converges to a triangular matrix
with ones on the diagonal. -/
private theorem exists_full_logOdds (n : ℕ) : ∃ t : ℝ,
    (logOdds (softmax (softplusScores n t)) 0).rank = n := by
  let L (t : ℝ) := logOdds (softmax (softplusScores n t)) 0
  let B (t : ℝ) := t⁻¹ • (L t).submatrix id Fin.succ
  let T : Matrix (Fin n) (Fin n) ℝ := Matrix.of fun i j => max 0 ((j.val : ℝ) + 1 - i.val)
  have ht : Tendsto B atTop (𝓝 T) := by
    apply tendsto_pi_nhds.mpr
    intro i
    apply tendsto_pi_nhds.mpr
    intro j
    have h := (tendsto_scaled_softplus (((j.succ.val : ℕ) : ℝ) - i.val)).sub
      (tendsto_scaled_softplus (0 - (i.val : ℝ)))
    have hi : -(i.val : ℝ) ≤ 0 := neg_nonpos.mpr (Nat.cast_nonneg _)
    simp only [zero_sub, max_eq_left hi, sub_zero] at h
    simpa [B, L, logOdds_softmax, T, softplusScores, sub_div, div_eq_inv_mul, mul_sub] using h
  have htri : T.IsUpperTriangular := by
    intro i j h
    have hij : (j.val : ℝ) + 1 ≤ (i.val : ℝ) := by exact_mod_cast h
    exact max_eq_left (sub_nonpos.mpr hij)
  have hdet : T.det ≠ 0 := htri.det_ne_zero_iff.mpr fun i => by simp [T, Matrix.diag]
  have hd : Tendsto (fun t => (B t).det) atTop (𝓝 T.det) :=
    (continuous_id.matrix_det.continuousAt.tendsto.comp ht)
  obtain ⟨t, hB, htpos⟩ := ((hd.eventually (eventually_ne_nhds hdet)).and
    (eventually_gt_atTop (0 : ℝ))).exists
  have hr : (B t).rank = n := by simpa using Matrix.rank_of_det_ne_zero hB
  rw [show B t = t⁻¹ • (L t).submatrix id Fin.succ by rfl,
    Matrix.rank_smul_of_mem_nonZeroDivisors _
      (mem_nonZeroDivisors_of_ne_zero (inv_ne_zero htpos.ne'))]
    at hr
  exact ⟨t, le_antisymm (L t).rank_le_height
    (hr.symm.trans_le ((L t).rank_submatrix_le id Fin.succ))⟩

/-- Two strictly positive coordinates realize the normalized softplus kernel
at every prescribed scale. -/
theorem softplusScores_two_features (n : ℕ) (t : ℝ) :
    ∃ (Q : Matrix (Fin n) (Fin 2) ℝ) (K : Matrix (Fin (n + 1)) (Fin 2) ℝ),
      (∀ i k, 0 < Q i k) ∧ (∀ j k, 0 < K j k) ∧
        normalizedLinearMixer Q K = softmax (softplusScores n t) := by
  let Q : Matrix (Fin n) (Fin 2) ℝ := Matrix.of fun i => ![1, Real.exp (-(t * i.val))]
  let K : Matrix (Fin (n+1)) (Fin 2) ℝ := Matrix.of fun j => ![1, Real.exp (t * j.val)]
  have hkernel (i : Fin n) (j : Fin (n+1)) :
      (Q * K.transpose) i j = Real.exp (softplusScores n t i j) := by
    simp [Q, K, Matrix.mul_apply, Fin.sum_univ_two, softplusScores, softplus,
      Real.exp_log (by positivity : 0 < 1 + Real.exp _), ← Real.exp_add, mul_sub]
    ring_nf
  have hsoft : normalizedLinearMixer Q K = softmax (softplusScores n t) := by
    ext i j
    simp [normalizedLinearMixer_apply, hkernel, softmax]
  refine ⟨Q, K, ?_, ?_, hsoft⟩
  · intro i k
    fin_cases k <;> simp [Q, Real.exp_pos]
  · intro j k
    fin_cases k <;> simp [K, Real.exp_pos]

/-- Converse separation on positive attention patterns. At every length, a normalized
linear head with two strictly positive features realizes a mixing matrix on `n`
queries and `n+1` keys requiring softmax query/key dimension at least `n`. -/
theorem positive_linear_two_features_require_softmax_width (n : ℕ) :
    ∃ (Q : Matrix (Fin n) (Fin 2) ℝ) (K : Matrix (Fin (n + 1)) (Fin 2) ℝ),
      (∀ i k, 0 < Q i k) ∧ (∀ j k, 0 < K j k) ∧
      ∀ r (Q' : Matrix (Fin n) (Fin r) ℝ) (K' : Matrix (Fin (n + 1)) (Fin r) ℝ),
        softmax (Q' * K'.transpose) = normalizedLinearMixer Q K → n ≤ r := by
  obtain ⟨t, ht⟩ := exists_full_logOdds n
  obtain ⟨Q, K, hQ, hK, hsoft⟩ := softplusScores_two_features n t
  let P := softmax (softplusScores n t)
  have hd (i : Fin n) : 0 < ∑ j, Real.exp (softplusScores n t i j) :=
    Finset.sum_pos (fun _ _ => Real.exp_pos _) Finset.univ_nonempty
  have hp (i : Fin n) (j : Fin (n+1)) : 0 < P i j := div_pos (Real.exp_pos _) (hd i)
  have hs (i : Fin n) : ∑ j, P i j = 1 := by
    simp [P, softmax, div_eq_mul_inv, ← Finset.sum_mul, (hd i).ne']
  refine ⟨Q, K, hQ, hK, ?_⟩
  intro r Q' K' he
  have h := (softmax_min_dimension P 0 hp hs).2 r Q' K' (he.trans hsoft)
  rwa [ht] at h

end RigorousNN.Autoregressive.Attention
