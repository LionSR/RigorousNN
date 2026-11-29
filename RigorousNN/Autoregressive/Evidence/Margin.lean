/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
import RigorousNN.Autoregressive.Evidence.FourierBound

/-!
# Continuous normalized embeddings for late queries

The context and the question each produce a vector of Euclidean norm at most
one. Their dot product predicts a binary answer. For a subfamily of L Walsh
queries, the largest possible uniform signed margin is 1 / sqrt L, even when
the dimension is free. This alternative to counting finite states specifies
the readout and its robustness in continuous coordinates.
-/


namespace RigorousNN.Autoregressive.Evidence.Margin

open scoped BigOperators Matrix
open RigorousNN.Autoregressive.Attention

private theorem parseval {X J : Type*} [Fintype X] [Fintype J] [DecidableEq X]
    (H : Matrix X J ℝ) (N : ℝ) (hG : H * Hᵀ = N • 1) (u : X → ℝ) :
    (∑ j, (∑ x, H x j * u x) ^ 2) = N * ∑ x, u x ^ 2 := by
  calc
    _ = (u ᵥ* H) ⬝ᵥ (Hᵀ *ᵥ u) := by
      simp [Matrix.vecMul, Matrix.mulVec, dotProduct, pow_two, mul_comm]
    _ = u ⬝ᵥ ((H * Hᵀ) *ᵥ u) := by
      rw [← Matrix.dotProduct_mulVec, Matrix.mulVec_mulVec]
    _ = _ := by
      rw [hG, Matrix.smul_mulVec, Matrix.one_mulVec]
      simp [dotProduct, pow_two, Finset.mul_sum, mul_left_comm]

/-- Sum of target-aligned dot products for unit-bounded, independently encoded
contexts and questions. The question family can select any subset of the columns. -/
theorem signed_sum_sq_le {X J D : Type*} [Fintype X] [Fintype J] [Fintype D] [DecidableEq X]
    (H : Matrix X J ℝ) (hG : H * Hᵀ = (Fintype.card X : ℝ) • 1) (Q : Finset J)
    (u : X → D → ℝ) (v : J → D → ℝ) (hu : ∀ x, ∑ i, u x i ^ 2 ≤ 1)
    (hv : ∀ j ∈ Q, ∑ i, v j i ^ 2 ≤ 1) :
    (∑ j ∈ Q, ∑ x, H x j * (∑ i, u x i * v j i)) ^ 2 ≤
      (Fintype.card X : ℝ) ^ 2 * Q.card := by
  classical
  let N : ℝ := Fintype.card X
  let a := fun j i => ∑ x, H x j * u x i
  have hN : 0 ≤ N := by dsimp [N]; positivity
  have hu' : (∑ j ∈ Q, ∑ i, (a j i) ^ 2) ≤ N ^ 2 := by
    calc
      _ ≤ ∑ j, ∑ i, (a j i) ^ 2 :=
        Finset.sum_le_sum_of_subset_of_nonneg Q.subset_univ (fun _ _ _ => by positivity)
      _ = ∑ i, ∑ j, (a j i) ^ 2 := Finset.sum_comm
      _ = ∑ i, N * ∑ x, (u x i) ^ 2 := by
        exact Finset.sum_congr rfl fun i _ => parseval H N hG (fun x => u x i)
      _ = N * ∑ x, ∑ i, (u x i) ^ 2 := by rw [← Finset.mul_sum, Finset.sum_comm]
      _ ≤ N * ∑ _ : X, (1 : ℝ) := mul_le_mul_of_nonneg_left (Finset.sum_le_sum fun x _ => hu x) hN
      _ = N ^ 2 := by simp [N, pow_two]
  have hv' : (∑ j ∈ Q, ∑ i, v j i ^ 2) ≤ Q.card := by
    simpa using Finset.sum_le_sum hv
  have hsum (j : J) : (∑ x, H x j * ∑ i, u x i * v j i) = ∑ i, a j i * v j i := by
    simp only [a, Finset.mul_sum, Finset.sum_mul, mul_assoc]
    exact Finset.sum_comm
  simp_rw [hsum]
  have hc := Finset.sum_mul_sq_le_sq_mul_sq (Q ×ˢ (Finset.univ : Finset D))
      (fun z => a z.1 z.2) (fun z => v z.1 z.2)
  simp only [Finset.sum_product] at hc
  exact hc.trans (mul_le_mul hu' hv' (by positivity) (sq_nonneg _))

/-- The mean signed margins across independent questions occupy the Euclidean
unit ball. This controls arbitrary nonuniform workloads by Cauchy--Schwarz. -/
theorem margin_profile {X J D : Type*} [Fintype X] [Nonempty X] [Fintype J]
    [Fintype D] [DecidableEq X] (H : Matrix X J ℝ)
    (hG : H * Hᵀ = (Fintype.card X : ℝ) • 1) (u : X → D → ℝ) (v : J → D → ℝ)
    (hu : ∀ x, ∑ i, u x i ^ 2 ≤ 1) (hv : ∀ j, ∑ i, v j i ^ 2 ≤ 1) :
    (∑ j, ((∑ x, H x j * ∑ i, u x i * v j i) / Fintype.card X) ^ 2) ≤ 1 := by
  let N : ℝ := Fintype.card X
  have hN : 0 < N := by dsimp [N]; exact_mod_cast Fintype.card_pos
  let a := fun j i => ∑ x, H x j * u x i
  have hrow (j : J) : (∑ x, H x j * ∑ i, u x i * v j i) ^ 2 ≤ ∑ i, (a j i) ^ 2 := by
    have heq : (∑ x, H x j * ∑ i, u x i * v j i) = ∑ i, a j i * v j i := by
      simp only [a, Finset.mul_sum, Finset.sum_mul, mul_assoc]
      exact Finset.sum_comm
    rw [heq]
    exact (Finset.sum_mul_sq_le_sq_mul_sq Finset.univ (a j) (v j)).trans
      (mul_le_of_le_one_right (by positivity) (hv j))
  simp_rw [div_pow]
  rw [← Finset.sum_div]
  apply (div_le_one (sq_pos_of_pos hN)).mpr
  calc
    _ ≤ ∑ j, ∑ i, (a j i) ^ 2 := Finset.sum_le_sum fun j _ => hrow j
    _ = ∑ i, ∑ j, (a j i) ^ 2 := Finset.sum_comm
    _ = ∑ i, N * ∑ x, (u x i) ^ 2 :=
      Finset.sum_congr rfl fun i _ => parseval H N hG (fun x => u x i)
    _ = N * ∑ x, ∑ i, (u x i) ^ 2 := by rw [← Finset.mul_sum, Finset.sum_comm]
    _ ≤ N * ∑ _ : X, (1 : ℝ) :=
      mul_le_mul_of_nonneg_left (Finset.sum_le_sum fun x _ => hu x) hN.le
    _ = N ^ 2 := by simp [N, pow_two]

/-- Every point of the same unit ball is achievable simultaneously on every context,
using one feature per question and a fixed one-hot query embedding. -/
theorem realize_profile {X J : Type*} [Fintype J] (H : X → J → ℝ)
    (hs : ∀ x j, H x j ^ 2 = 1) (g : J → ℝ) (hg : ∑ j, g j ^ 2 ≤ 1) :
    ∃ (u : X → J → ℝ) (v : J → J → ℝ),
      (∀ x, ∑ i, u x i ^ 2 ≤ 1) ∧ (∀ j, ∑ i, v j i ^ 2 = 1) ∧
      ∀ x j, H x j * (∑ i, u x i * v j i) = g j := by
  classical
  refine ⟨fun x i => H x i * g i, fun j i => if i = j then 1 else 0, ?_, ?_, ?_⟩
  · intro x
    simpa only [mul_pow, hs, one_mul] using hg
  · intro j
    simp
  · intro x j
    simp [mul_ite, ← mul_assoc, ← pow_two, hs]

/-- A common signed margin puts a dimension-independent limit on robustness. -/
theorem margin_sq_mul_queries_le_one {X J D : Type*}
    [Fintype X] [Nonempty X] [Fintype J] [Fintype D] [DecidableEq X]
    (H : Matrix X J ℝ) (hG : H * Hᵀ = (Fintype.card X : ℝ) • 1)
    (Q : Finset J) (hQ : Q.Nonempty) (u : X → D → ℝ) (v : J → D → ℝ)
    (hu : ∀ x, ∑ i, u x i ^ 2 ≤ 1) (hv : ∀ j ∈ Q, ∑ i, v j i ^ 2 ≤ 1)
    {g : ℝ} (hg : 0 ≤ g) (hm : ∀ x, ∀ j ∈ Q, g ≤ H x j * (∑ i, u x i * v j i)) :
    g ^ 2 * Q.card ≤ 1 := by
  let N : ℝ := Fintype.card X
  have hN : 0 < N := by dsimp [N]; exact_mod_cast Fintype.card_pos
  have hL : (0 : ℝ) < Q.card := by exact_mod_cast hQ.card_pos
  have hsum := Finset.sum_le_sum (s := Q) fun j hj =>
    Finset.sum_le_sum (s := Finset.univ) fun x _ => hm x j hj
  simp only [Finset.sum_const, Finset.card_univ, nsmul_eq_mul] at hsum
  have hsq := pow_le_pow_left₀ (by positivity) hsum 2
  have h := hsq.trans (signed_sum_sq_le H hG Q u v hu hv)
  change ((Q.card : ℝ) * (N * g)) ^ 2 ≤ N ^ 2 * Q.card at h
  apply (mul_le_mul_iff_of_pos_right (show 0 < N ^ 2 * (Q.card : ℝ) by positivity)).mp
  calc
    _ = ((Q.card : ℝ) * (N * g)) ^ 2 := by ring
    _ ≤ N ^ 2 * Q.card := h
    _ = _ := by ring

/-- Real signed Walsh table for odd masked parity. -/
noncomputable def table (n : ℕ) : Matrix (WalshIndex n) (WalshIndex n) ℝ :=
  Matrix.of fun x q => sign (parity x q)

theorem table_gram (n : ℕ) :
    table n * (table n)ᵀ = (Fintype.card (WalshIndex n) : ℝ) • 1 := by
  ext x z
  have h := congrArg (fun M : Matrix (WalshIndex n) (WalshIndex n) ℂ => (M x z).re)
    (parity_gram n)
  have hpow : ((2 : ℂ) ^ n).re = (2 : ℝ) ^ n := by
    change (((2 : ℝ) : ℂ) ^ n).re = _
    rw [← Complex.ofReal_pow, Complex.ofReal_re]
  by_cases he : x = z <;> simpa [table, signTable, Matrix.mul_apply, Matrix.one_apply,
    Complex.mul_re, he, hpow] using h

/-- Matching construction using one coordinate per possible question. -/
theorem attain {X J : Type*} (H : X → J → ℝ)
    (hs : ∀ x j, H x j ^ 2 = 1) (Q : Finset J) (hQ : Q.Nonempty) :
    ∃ (u : X → Q → ℝ) (v : J → Q → ℝ),
      (∀ x, ∑ i, u x i ^ 2 = 1) ∧ (∀ j ∈ Q, ∑ i, v j i ^ 2 = 1) ∧
      ∀ x, ∀ j ∈ Q, H x j * (∑ i, u x i * v j i) = (Real.sqrt (Q.card : ℝ))⁻¹ := by
  classical
  have hpos : (0 : ℝ) < Q.card := by exact_mod_cast hQ.card_pos
  have hne : (Q.card : ℝ) ≠ 0 := hpos.ne'
  refine ⟨fun x i => H x i * (Real.sqrt (Q.card : ℝ))⁻¹,
    fun j i => if i.val = j then 1 else 0, ?_, ?_, ?_⟩
  · intro x
    simp [mul_pow, hs, inv_pow, Real.sq_sqrt hpos.le, hne]
  · intro j hj
    let t : Q := ⟨j, hj⟩
    have he (i : Q) : i.val = j ↔ i = t :=
      ⟨fun h => Subtype.ext h, fun h => congrArg Subtype.val h⟩
    simp [he]
  · intro x j hj
    let t : Q := ⟨j, hj⟩
    have he (i : Q) : i.val = j ↔ i = t :=
      ⟨fun h => Subtype.ext h, fun h => congrArg Subtype.val h⟩
    simp [he, mul_ite, t, ← mul_assoc, ← pow_two, hs]

end RigorousNN.Autoregressive.Evidence.Margin
