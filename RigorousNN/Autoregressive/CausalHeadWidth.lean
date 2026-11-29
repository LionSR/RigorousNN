/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
import RigorousNN.Autoregressive.CausalHeadTables
import RigorousNN.Autoregressive.LinearAttention

/-!
# Causal scalar context separation on binary prefixes

A common fully visible past block permits comparisons of the effect of changing
one past bit at one time. This cancels arbitrary value offsets. For a projected
collection of causal linear heads with position-only queries, the rank of the
response matrix is bounded by the total feature dimension. Keys and scalar
values may depend on both position and token.
One scalar softmax head attains every rank on such blocks.
-/

open scoped Matrix BigOperators

namespace RigorousNN.Autoregressive.Attention

/-- Prefix with one past bit set, given its global position. -/
def singletonPrefix {N : ℕ} (i j : Fin N) (t : Fin i) : Fin 2 :=
  if t.val = j.val then 1 else 0

private theorem single_diff {N r : ℕ} (head : LinearHeadTable N r)
    (i j : Fin N) (hji : j < i) :
    head.eval i (singletonPrefix i j) - head.eval i (fun _ => 0) =
      ∑ d, head.query i d * (head.keyTok j 1 d * head.valTok j 1 -
        head.keyTok j 0 d * head.valTok j 0) := by
  let k : Fin i := ⟨j.val, hji⟩
  rw [LinearHeadTable.eval_eq, LinearHeadTable.eval_eq, ← Finset.sum_sub_distrib]
  rw [Finset.sum_eq_single k]
  · simp only [k, singletonPrefix, ↓reduceIte, Fin.eta, Finset.sum_mul, mul_sub,
      Finset.sum_sub_distrib, mul_assoc]
  · intro l _ hl
    have hlj : l.val ≠ j.val := fun h => hl (Fin.ext h)
    simp [singletonPrefix, hlj]
  · simp

/-- The change in a scalar head or projected context, measured from the all-zero
prefix to each singleton. All selected keys must precede all selected queries in
the rank bound below. -/
noncomputable def bitResponse {N m n : ℕ}
    (f : (i : Fin N) → (Fin i → Fin 2) → ℝ) (query : Fin m → Fin N) (key : Fin n → Fin N) :
    Matrix (Fin m) (Fin n) ℝ :=
  Matrix.of fun i j => f (query i) (singletonPrefix (query i) (key j)) -
    f (query i) (fun _ => 0)

/-- One scalar projection of `H` width-`r` causal linear heads with an optional
per-query bias. Both the keys and the values of each head may depend on the bit. -/
noncomputable def projectedLinear {N H r : ℕ} (heads : Fin H → LinearHeadTable N r)
    (weight : Fin H → ℝ) (bias : Fin N → ℝ) (i : Fin N) (x : Fin i → Fin 2) : ℝ :=
  bias i + ∑ h, weight h * (heads h).eval i x

/-- The effective feature budget bounds the rank of responses to past-bit flips. -/
theorem projectedLinear_response_rank {N m n H r : ℕ} (heads : Fin H → LinearHeadTable N r)
    (weight : Fin H → ℝ) (bias : Fin N → ℝ) (query : Fin m → Fin N) (key : Fin n → Fin N)
    (hvisible : ∀ i j, key j < query i) :
    (bitResponse (projectedLinear heads weight bias) query key).rank ≤ H * r := by
  let Q : Matrix (Fin m) (Fin H × Fin r) ℝ :=
    Matrix.of fun i hd => weight hd.1 * (heads hd.1).query (query i) hd.2
  let K : Matrix (Fin H × Fin r) (Fin n) ℝ := Matrix.of fun hd j =>
    (heads hd.1).keyTok (key j) 1 hd.2 * (heads hd.1).valTok (key j) 1 -
    (heads hd.1).keyTok (key j) 0 hd.2 * (heads hd.1).valTok (key j) 0
  have he : bitResponse (projectedLinear heads weight bias) query key = Q * K := by
    ext i j
    simp only [bitResponse, Matrix.of_apply, projectedLinear, add_sub_add_left_eq_sub,
      ← Finset.sum_sub_distrib, ← mul_sub, single_diff _ _ _ (hvisible i j)]
    simp [Q, K, Matrix.mul_apply, Fintype.sum_prod_type, Finset.mul_sum, mul_assoc]
  rw [he]
  simpa using (Matrix.rank_mul_le_left Q K).trans Q.rank_le_card_width

/-- One standard-softmax head with scalar positions, a zero BOS key/value, and
bit-valued tokens. -/
noncomputable def scalarCausalHead (N : ℕ) : SoftmaxHeadTable N 1 where
  query i _ := i.val
  keyBOS _ := 0
  keyTok j _ _ := j.val
  valBOS := 0
  valTok _ b := b.val

private noncomputable def causalScale {N : ℕ} (i : Fin N) : ℝ :=
  (1 + ∑ t : Fin i, Real.exp ((i.val : ℝ) * (t.val : ℝ)))⁻¹

private theorem scalarCausal_single {N : ℕ} (i j : Fin N) (hji : j < i) :
    (scalarCausalHead N).eval i (singletonPrefix i j) -
      (scalarCausalHead N).eval i (fun _ => 0) =
      causalScale i * Real.exp ((i.val : ℝ) * (j.val : ℝ)) := by
  let k : Fin i := ⟨j.val, hji⟩
  have hsum : (∑ t : Fin i, Real.exp ((i.val : ℝ) * t.val) * ((singletonPrefix i j t).val : ℝ)) =
      Real.exp ((i.val : ℝ) * j.val) := by
    rw [Finset.sum_eq_single k]
    · simp [k, singletonPrefix]
    · intro t _ ht
      have htj : t.val ≠ j.val := fun h => ht (Fin.ext h)
      simp [singletonPrefix, htj]
    · simp
  simp [SoftmaxHeadTable.eval_eq, SoftmaxHeadTable.attnScoreBOS, SoftmaxHeadTable.attnScoreTok,
    scalarCausalHead, hsum, causalScale, div_eq_inv_mul]

/-- On the first `n` keys and the last `n` queries of a length-`2n` sequence, one
causal scalar softmax head has a full-rank response to singleton prefixes. The
denominator includes BOS and every visible token at its true query position. -/
theorem scalarCausal_response_rank (n : ℕ) :
    (bitResponse (scalarCausalHead (n + n)).eval (Fin.natAdd n) (Fin.castAdd n)).rank = n := by
  let q (i : Fin n) : ℝ := (i.natAdd n).val
  have hi : Function.Injective q := by
    intro i j h
    change ((n + i.val : ℕ) : ℝ) = ((n + j.val : ℕ) : ℝ) at h
    exact Fin.ext (Nat.add_left_cancel (Nat.cast_injective (R := ℝ) h))
  have hv (i j : Fin n) : j.castAdd n < i.natAdd n := by
    change j.val < n + i.val
    omega
  have he : bitResponse (scalarCausalHead (n + n)).eval (Fin.natAdd n) (Fin.castAdd n) =
      Matrix.of fun i j : Fin n => causalScale (i.natAdd n) * Real.exp (q i * (j.val : ℝ)) := by
    ext i j
    exact scalarCausal_single _ _ (hv i j)
  rw [he]
  apply exp_scalar_block_rank q hi
  intro i
  unfold causalScale
  positivity

/-- A width-one softmax head disagrees on a binary prefix with every scalar linear
projection of `H` unnormalized causal heads when their total feature budget is
below half the sequence length. -/
theorem scalarCausal_exceeds_projectedLinear {n H r : ℕ} (hr : H * r < n)
    (heads : Fin H → LinearHeadTable (n + n) r) (weight : Fin H → ℝ) (bias : Fin (n + n) → ℝ) :
    ∃ (i : Fin (n + n)) (x : Fin i → Fin 2),
      (scalarCausalHead (n + n)).eval i x ≠ projectedLinear heads weight bias i x := by
  by_contra! he
  have hfun : (scalarCausalHead (n + n)).eval = projectedLinear heads weight bias := by
    funext i x
    exact he i x
  have h := projectedLinear_response_rank heads weight bias (Fin.natAdd n) (Fin.castAdd n)
    (fun i j => by change j.val < n + i.val; omega)
  rw [← hfun, scalarCausal_response_rank] at h
  omega

end RigorousNN.Autoregressive.Attention
