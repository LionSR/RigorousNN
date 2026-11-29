/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
import RigorousNN.Autoregressive.Evidence.ScalarSoftmaxRigidity
import RigorousNN.NN.Attention

/-!
# One scalar head before and after softmax

The query token carries the scalar query. The other tokens carry the fixed key
and an arbitrary scalar value. Both operations use the same head and visibility
mask. Before softmax the head factors through one query-independent first moment
of the values. After softmax exact recovery requires the shared cache rank plus
the number of adaptive coordinate reads to cover the context dimension.
-/

namespace RigorousNN.Autoregressive.HybridValueMinimax.ScalarComparison

open RigorousNN.NN
open scoped BigOperators Matrix

/-- Scalar query, key, and value projections from the three independent token fields. -/
def head : AttentionHead 3 1 1 where
  WQ := fun _ => ![1, 0, 0]
  WK := fun _ => ![0, 1, 0]
  WV := fun _ => ![0, 0, 1]

/-- A query token followed by the context tokens with keys `0, …, n - 1`. -/
def tokens {n : ℕ} (q : ℝ) (x : Fin n → ℝ) : Fin (n + 1) → Fin 3 → ℝ :=
  Fin.cons ![q, 0, 0] fun j => ![0, (j.val : ℝ), x j]

/-- The query attends to precisely the context positions, including the empty context. -/
def mask (n : ℕ) : Fin (n + 1) → Finset (Fin (n + 1)) :=
  fun _ => Finset.univ.map (Fin.succEmb n)

/-- The raw-score head reads one cached scalar independent of the query. -/
theorem linear_output {n : ℕ} (q : ℝ) (x : Fin n → ℝ) :
    head.attendLinear (mask n) (tokens q x) 0 0 = q * ∑ i, (i.val : ℝ) * x i := by
  simp [AttentionHead.attendLinear, AttentionHead.score, AttentionHead.value, mask, tokens, head,
    Fin.sum_univ_three, mul_assoc, Finset.mul_sum]

/-- The same projections and mask yield the normalized exponential row after softmax. -/
theorem softmax_output {n : ℕ} (q : ℝ) (x : Fin n → ℝ) :
    head.attend (mask n) (tokens q x) 0 0 =
      ∑ i, (Real.exp (q * (i.val : ℝ)) / ∑ t : Fin n, Real.exp (q * (t.val : ℝ))) * x i := by
  simp [AttentionHead.attend, AttentionHead.weight, AttentionHead.score, AttentionHead.value,
    mask, tokens, head, Fin.sum_univ_three]

/-- A matrix workload that is exact on the unit ball admits an exact decoder on
the whole value space with the same cache and budget. The replacement decoder
is linear in its observations on a fixed support for each query. -/
theorem exact_all_values_of_ball {n : ℕ} {K J : Type*} [Finite K]
    (A : Matrix K (Fin n) ℝ) (P : Matrix J (Fin n) ℝ) (r : ℕ)
    (D : J → (K → ℝ) → ValueTree (Fin n) r)
    (h : ∀ j (x : EuclideanSpace ℝ (Fin n)), ‖x‖ ≤ 1 →
      (D j (A *ᵥ (fun i => x i))).run (fun i => x i) = (P *ᵥ (fun i => x i)) j) :
    ∃ D' : J → (K → ℝ) → ValueTree (Fin n) r, ∀ j (x : Fin n → ℝ),
      (D' j (A *ᵥ x)).run x = (P *ᵥ x) j := by
  classical
  let _ := Fintype.ofFinite K
  obtain ⟨S, L, B, he⟩ := (matrix_minimax_iff A P r 0).mp
    ⟨D, fun j x hx => by simp [h j x hx]⟩
  have rows : P = L * A + maskedWeights S B := by
    ext j i
    have hzero := norm_eq_zero.mp (le_antisymm (he j).2 (norm_nonneg _))
    exact congrArg (fun v : EuclideanSpace ℝ (Fin n) => v i) (sub_eq_zero.mp hzero)
  choose reader hreader using fun j (c : K → ℝ) =>
    exists_sum_tree (S j) (B j) ((L *ᵥ c) j) r (he j).1
  refine ⟨reader, fun j x => ?_⟩
  rw [hreader, rows, Matrix.add_mulVec, ← Matrix.mulVec_mulVec]
  exact congrArg (_ + ·) (maskedWeights_mulVec S B x j).symm

/-- The same scalar-score head on the same real payloads has two exact costs.
The raw-score operation is served by one query-independent moment and zero
reads. For the normalized softmax operation, a fixed matrix cache and adaptive
raw reads serve every query precisely at the indicated rank threshold. -/
theorem linear_and_softmax_cache_laws {n : ℕ} {K J : Type*} [Finite K] [Infinite J]
    (A : Matrix K (Fin n) ℝ) (q : J → ℝ) (hq : Function.Injective q) (r : ℕ) :
    (∃ D₀ : J → ℝ → ValueTree (Fin n) 0, ∀ j (x : Fin n → ℝ),
      (D₀ j (∑ i, (i.val : ℝ) * x i)).run x = head.attendLinear (mask n) (tokens (q j) x) 0 0) ∧
    ((∃ D : J → (K → ℝ) → ValueTree (Fin n) r, ∀ j (x : Fin n → ℝ),
      (D j (A *ᵥ x)).run x = head.attend (mask n) (tokens (q j) x) 0 0) ↔
      n ≤ A.rank + r) := by
  classical
  let _ := Fintype.ofFinite K
  refine ⟨⟨fun j c => .leaf (q j * c), fun j x => (linear_output (q j) x).symm⟩, ?_⟩
  let P : Matrix J (Fin n) ℝ := fun j i =>
    Real.exp (q j * (i.val : ℝ)) / ∑ t : Fin n, Real.exp (q j * (t.val : ℝ))
  have native (j : J) (x : Fin n → ℝ) :
      head.attend (mask n) (tokens (q j) x) 0 0 = (P *ᵥ x) j := softmax_output (q j) x
  have budget := scalar_softmax_coordinate_rank_iff A q hq r
  constructor
  · rintro ⟨D, hD⟩
    exact budget.mp ⟨D, fun j x _ => (hD j _).trans (native j _)⟩
  · intro hr
    obtain ⟨D, hD⟩ := budget.mpr hr
    obtain ⟨D', hD'⟩ := exact_all_values_of_ball A P r D hD
    exact ⟨D', fun j x => (hD' j x).trans (native j x).symm⟩

end RigorousNN.Autoregressive.HybridValueMinimax.ScalarComparison
