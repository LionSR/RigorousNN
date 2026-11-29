/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
import RigorousNN.Autoregressive.Evidence.HybridValueMinimax
import RigorousNN.Autoregressive.NativeLinearAttention
import RigorousNN.FNN.DepthSeparation

/-!
# Reading a post-query subset with a dense attention row

The last token carries a query mask in its feature coordinates. Each earlier
token carries a public one-hot position and one private bit. A signed linear
head returns the selected count. A softmax head with logits zero and log two
returns the count after calibration by the query weight and one cached total.
The input and key width grow with the number of independently selectable facts.
-/


namespace RigorousNN.Autoregressive.Evidence.Dense

open RigorousNN.Autoregressive.ParallelIteration RigorousNN.NN
open scoped BigOperators

/-- Count selected positions using natural numbers before converting to activations. -/
def count {n : ℕ} (bits : Fin n → Bool) : ℕ :=
  ∑ j, if bits j then 1 else 0

/-- The data tokens precede the query. Keys and values are independent of the later mask. -/
def tokens {n : ℕ} (strength : ℝ) (x q : Fin n → Bool) :
    Fin (n + 1) → Fin (n + (n + 1)) → ℝ :=
  Fin.snoc (α := fun _ => Fin (n + (n + 1)) → ℝ)
    (fun j : Fin n => packQKV 0 (fun k : Fin n => if k = j then (1 : ℝ) else 0)
      (fun _ : Fin 1 => if x j then 1 else 0))
    (packQKV (fun k => if q k then strength else 0) 0 0)

/-- The query row may attend to every data token. -/
def dataMask (n : ℕ) : Fin (n + 1) → Finset (Fin (n + 1)) :=
  fun _ => Finset.univ.map (Fin.castSuccEmb (n := n))

private theorem score_data {n : ℕ} (a : ℝ) (x q : Fin n → Bool) (i : Fin n) :
    (projectionHead n 1).score (tokens a x q (Fin.last n)) (tokens a x q i.castSucc) =
      if q i then a else 0 := by
  suffices (∑ j : Fin n, if q j then (if i = j then a else 0) else 0) =
      (if q i then a else 0) by
    simpa [tokens, AttentionHead.score, projectionHead, packQKV, Fin.sum_univ_add,
      ite_mul, mul_ite] using this
  rw [Finset.sum_eq_single i]
  · simp
  · intro j _ hji
    simp [Ne.symm hji]
  · simp

private theorem value_data {n : ℕ} (a : ℝ) (x q : Fin n → Bool) (i : Fin n) :
    (projectionHead n 1).value (tokens a x q i.castSucc) 0 = if x i then 1 else 0 := by
  simp [tokens, AttentionHead.value, projectionHead, packQKV, Fin.sum_univ_add]

private theorem coe_count {n : ℕ} (q : Fin n → Bool) :
    (count q : ℝ) = ∑ j, if q j then (1 : ℝ) else 0 := by
  simp [count]

/-- A single native unnormalized linear attention head gives the selected integer sum. -/
theorem linear_selected_count {n : ℕ} (x q : Fin n → Bool) :
    (projectionHead n 1).attendLinear (dataMask n) (tokens 1 x q) (Fin.last n) 0 =
      (count (fun j => q j && x j) : ℝ) := by
  rw [coe_count]
  simp only [AttentionHead.attendLinear, dataMask, Finset.sum_map, Fin.castSuccEmb_apply,
    score_data, value_data]
  apply Finset.sum_congr rfl
  intro j _
  cases q j <;> cases x j <;> norm_num

private theorem exp_logit (b : Bool) :
    Real.exp (if b then Real.log 2 else 0) = 1 + (if b then 1 else 0) := by
  cases b <;> norm_num [Real.exp_log (by norm_num : (0 : ℝ) < 2)]

/-- The fixed width-two tent network decodes the selected count's parity
    using logarithmic depth. The head has one key coordinate per data position. -/
theorem linear_selected_parity {n k : ℕ} (hn : n ≤ 2 ^ (k + 1)) (x q : Fin n → Bool) :
    (FNN.sawtoothNet k).eval (fun _ =>
      (projectionHead n 1).attendLinear (dataMask n) (tokens 1 x q) (Fin.last n) 0 *
        (1 / 2) ^ (k + 1)) 0 = (((count (fun j => q j && x j) % 2 : ℕ) : ℝ)) := by
  rw [linear_selected_count, FNN.sawtoothNet_eval]
  apply FNN.tent_iterate_dyadic
  apply le_trans _ hn
  calc
    count (fun j => q j && x j) ≤ ∑ _ : Fin n, 1 := by
      apply Finset.sum_le_sum
      intro j _
      split <;> decide
    _ = n := by simp

/-- The finite-temperature softmax read exposes a selected count after adding the
cached total count and dividing by a denominator known to the questioner. -/
theorem softmax_selected_count {n : ℕ} (x q : Fin n → Bool) :
    (projectionHead n 1).attend (dataMask n) (tokens (Real.log 2) x q) (Fin.last n) 0 =
      ((count x : ℝ) + count (fun j => q j && x j)) / (n + (count q : ℝ)) := by
  simp only [AttentionHead.attend, AttentionHead.weight, dataMask, Finset.sum_map,
    Fin.castSuccEmb_apply, score_data, value_data, exp_logit]
  have hden : (∑ j : Fin n, (1 + (if q j then 1 else 0) : ℝ)) = n + (count q : ℝ) := by
    rw [Finset.sum_add_distrib, coe_count]
    simp
  rw [hden]
  simp_rw [div_mul_eq_mul_div]
  rw [← Finset.sum_div]
  congr 1
  rw [coe_count, coe_count, ← Finset.sum_add_distrib]
  apply Finset.sum_congr rfl
  intro j _
  cases q j <;> cases x j <;> norm_num

/-- Calibration separates adjacent selected counts even with absolute output
error strictly below half a count step. Nonempty contexts have positive denominator. -/
theorem softmax_count_margin {n : ℕ} (hn : 0 < n) (x q : Fin n → Bool) (observed : ℝ)
    (he : |observed - (projectionHead n 1).attend (dataMask n)
      (tokens (Real.log 2) x q) (Fin.last n) 0| < 1 / (2 * (n + (count q : ℝ)))) :
    |((n + (count q : ℝ)) * observed - count x) - count (fun j => q j && x j)| < 1 / 2 := by
  let denom : ℝ := n + (count q : ℝ)
  have hd : 0 < denom := by dsimp [denom]; positivity
  rw [softmax_selected_count] at he
  change |observed - _ / denom| < 1 / (2 * denom) at he
  have hmul := mul_lt_mul_of_pos_left he hd
  have hprod (z : ℝ) : denom * |z| = |denom * z| := by rw [abs_mul, abs_of_pos hd]
  rw [hprod] at hmul
  have heq : denom * (observed - ((count x : ℝ) + count (fun j => q j && x j)) / denom) =
      denom * observed - count x - count (fun j => q j && x j) := by field_simp; ring
  rw [heq] at hmul
  calc
    _ < denom * (1 / (2 * denom)) := hmul
    _ = _ := by field_simp

end RigorousNN.Autoregressive.Evidence.Dense

namespace RigorousNN.Autoregressive.HybridValueMinimax

open scoped BigOperators Matrix

/-- On the actual projected value channel, the frozen operator equals the
native masked head output for the given input sequence. -/
theorem native_attend_eq_frozen {d dk dv T : ℕ} (h : RigorousNN.NN.AttentionHead d dk dv)
    (mask : Fin T → Finset (Fin T)) (X : Fin T → Fin d → ℝ) (j : Fin T) (c : Fin dv) :
    h.attend mask X j c = (maskedWeights mask (h.weight mask X) *ᵥ (fun i => h.value (X i) c)) j :=
  (maskedWeights_mulVec mask (h.weight mask X) _ _).symm

/-- With a head's queries and keys fixed, the provable error for arbitrary
unit-norm scalar value perturbations is exactly its rowwise approximation
by the cache and a row-sparse correction. -/
theorem frozen_attention_minimax_iff {K : Type*} [Fintype K] {d dk dv T : ℕ}
    (h : RigorousNN.NN.AttentionHead d dk dv)
    (mask : Fin T → Finset (Fin T)) (X : Fin T → Fin d → ℝ)
    (A : Matrix K (Fin T) ℝ) (r : ℕ) (ε : ℝ) :
    (∃ D : Fin T → (K → ℝ) → ValueTree (Fin T) r, ∀ j (v : EuclideanSpace ℝ (Fin T)), ‖v‖ ≤ 1 →
      |(∑ i ∈ mask j, h.weight mask X j i * v i) -
        (D j (A *ᵥ (fun i => v i))).run (fun i => v i)| ≤ ε) ↔
    ∃ (S : Fin T → Finset (Fin T)) (L : Matrix (Fin T) K ℝ) (B : Matrix (Fin T) (Fin T) ℝ),
      ∀ j, (S j).card ≤ r ∧ ‖rowVector (maskedWeights mask (h.weight mask X) j) -
        rowVector (fun i => (L * A) j i + if i ∈ S j then B j i else 0)‖ ≤ ε := by
  exact masked_attention_minimax_iff mask (h.weight mask X) A r ε

end RigorousNN.Autoregressive.HybridValueMinimax
