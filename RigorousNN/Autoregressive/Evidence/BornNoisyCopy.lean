/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
import RigorousNN.Autoregressive.Evidence.BornDistinguishability
import RigorousNN.Autoregressive.RetrievalCovering

/-!
# A Born cut approximating independent noisy softmax copies

A finite-logit binary head can implement a binary symmetric channel.
For independent draws from these heads, decoding within a Hamming radius
succeeds with the corresponding binomial cumulative probability. A Born
tensor train matching this distribution in mean conditional total variation
must pay the inverse fraction of the Boolean cube covered by one such ball,
times the retained probability. Both noise and approximation error can be
positive in this test.
-/

namespace RigorousNN.Autoregressive.BornCopy

open Matrix Finset Retrieval
open scoped BigOperators Matrix

/-- The independent binary channel flips each coordinate with probability `e`.
Its first argument is the output, its second argument is the input. -/
noncomputable def noisyCopy {n : ℕ} (e : ℝ) (y x : Fin n → Bool) : ℝ :=
  ∏ i, if y i ≠ x i then e else 1 - e

private theorem binary_product_eq_weight {n : ℕ} (a b : ℝ) (y x : Fin n → Bool) :
    (∏ i, if y i ≠ x i then a else b) =
      a ^ (errorMask y x).card * b ^ (n - (errorMask y x).card) := by
  classical
  rw [Finset.prod_ite (fun _ => a) (fun _ => b)]
  simp only [prod_const]
  congr 2
  have h := card_filter_add_card_filter_not (s := (univ : Finset (Fin n)))
    (fun i => y i ≠ x i)
  simp only [card_univ, Fintype.card_fin] at h
  dsimp [errorMask]
  simp only [ne_eq, not_not] at h ⊢
  omega

/-- Any statistic depending only on the Hamming error weight can be summed by
shells. There are `n.choose k` outputs in shell `k`, independently of the input. -/
private theorem hammingBall_sum_by_weight {n : ℕ} (x : Fin n → Bool) (r : ℕ) (w : ℕ → ℝ) :
    (∑ y ∈ hammingBall x r, w (errorMask y x).card) =
      ∑ k ∈ range (r + 1), (n.choose k : ℝ) * w k := by
  classical
  have shell (k : ℕ) : (univ.filter fun y => (errorMask y x).card = k).card =
      n.choose k := by
    trans ((univ : Finset (Fin n)).powersetCard k).card
    swap
    · simp
    apply card_bij (fun y _ => errorMask y x)
    · intro y hy
      simpa using hy
    · intro _ _ _ _ h
      exact eq_of_errorMask_eq h
    · intro S hS
      let y (i : Fin n) := if i ∈ S then !(x i) else x i
      have he : errorMask y x = S := by
        ext i
        by_cases hi : i ∈ S <;> simp [errorMask, y, hi]
      exact ⟨y, by simpa [he] using hS, he⟩
  have h := sum_fiberwise_eq_sum_filter' (univ : Finset (Fin n → Bool)) (range (r + 1))
    (fun y => (errorMask y x).card) w
  simpa [hammingBall, Nat.lt_succ_iff, shell, nsmul_eq_mul] using h.symm

/-- Exact Hamming-list recovery success for a binary symmetric memoryless channel. -/
theorem noisyCopy_ball_mass {n : ℕ} (e : ℝ) (x : Fin n → Bool) (r : ℕ) :
    (∑ y ∈ hammingBall x r, noisyCopy e y x) =
      ∑ k ∈ range (r + 1), (n.choose k : ℝ) * (e ^ k * (1 - e) ^ (n - k)) := by
  simp only [noisyCopy, binary_product_eq_weight]
  exact hammingBall_sum_by_weight x r (fun k => e ^ k * (1 - e) ^ (n - k))

/-- Each interior crossover probability is realized exactly by a two-label
softmax. The matching logit is the finite log odds; the other logit is zero. -/
theorem noisyCopy_softmax {n : ℕ} (e : ℝ) (he : 0 < e) (he' : e < 1)
    (y x : Fin n → Bool) :
    noisyCopy e y x = ∏ i, Attention.softmax
      (Matrix.of fun a b : Bool => if a = b then Real.log ((1 - e) / e) else 0) (x i) (y i) := by
  unfold noisyCopy
  apply prod_congr rfl
  intro i _
  have odds := Real.exp_log (div_pos (sub_pos.mpr he') he)
  cases hx : x i <;> cases hy : y i <;>
    simp [Attention.softmax, odds] <;> field_simp <;> ring

/-- A single query feature and a single key feature realize the same channel.
The features depend only on the two possible symbols and the log odds. -/
theorem noisyCopy_rankOne_softmax (e : ℝ) (he : 0 < e) (he' : e < 1) :
    ∃ Q K : Matrix Bool Unit ℝ, ∀ (n : ℕ) (y x : Fin n → Bool),
      noisyCopy e y x = ∏ i, Attention.softmax (Q * Kᵀ) (x i) (y i) := by
  let g := Real.log ((1 - e) / e)
  let Q : Matrix Bool Unit ℝ := fun b _ => if b then g else -g
  let K : Matrix Bool Unit ℝ := fun b _ => if b then 1 else 0
  let s : Matrix Bool Bool ℝ := Matrix.of fun a b => if a = b then g else 0
  let offset (a : Bool) := if a then 0 else -g
  have shifted (a b : Bool) : (Q * Kᵀ) a b = s a b + offset a := by
    simp only [Matrix.mul_apply, Matrix.transpose_apply]
    cases a <;> cases b <;> simp [Q, K, s, offset]
  have same (a b : Bool) : Attention.softmax (Q * Kᵀ) a b = Attention.softmax s a b := by
    simp only [Attention.softmax, Matrix.of_apply, shifted, Real.exp_add, ← Finset.sum_mul]
    exact mul_div_mul_right _ _ (Real.exp_pos _).ne'
  refine ⟨Q, K, fun n y x => ?_⟩
  simp_rw [same]
  exact noisyCopy_softmax e he he' y x

/-- Every crossover probability in the closed unit interval gives a normalized
nonnegative channel, including the deterministic endpoints. -/
theorem noisyCopy_isChannel {n : ℕ} {e : ℝ} (he₀ : 0 ≤ e) (he₁ : e ≤ 1) :
    (∀ (y x : Fin n → Bool), 0 ≤ noisyCopy e y x) ∧
      ∀ x : Fin n → Bool, ∑ y, noisyCopy e y x = 1 := by
  constructor
  · intro y x
    apply prod_nonneg
    intro i _
    split <;> linarith
  · intro x
    unfold noisyCopy
    rw [← Fintype.prod_sum (fun i (b : Bool) => if b ≠ x i then e else 1 - e)]
    have bit (b : Bool) : (∑ a : Bool, if a ≠ b then e else 1 - e) = 1 := by
      cases b <;> simp
    simp only [bit, prod_const_one]

/-- A tensor train approximating independent binary softmax corruption in average TV
must support Hamming-list recovery. The rank cost is the inverse volume fraction
of the Hamming ball times its binomial probability mass less the TV tolerance. -/
theorem noisyCopy_bond_lower {n D m : ℕ} (mps : OpenMPS n D) (k r : ℕ)
    (encode : (Fin m → Bool) → (↥(prefixCut n k) → Fin 2))
    (K : (Fin m → Bool) → (↥((prefixCut n k)ᶜ) → Fin 2) → ℝ)
    (hK : ∀ ys z, 0 ≤ K ys z) (hKs : ∀ z, ∑ ys, K ys z = 1)
    (hpos : ∀ xs,
      0 < ∑ z, ‖(RBM.bipartitionMatrix (prefixCut n k) mps.eval)ᵀ z (encode xs)‖ ^ 2)
    (e ε : ℝ) (he₀ : 0 ≤ e) (he₁ : e ≤ 1)
    (he : (∑ xs, (∑ ys, |noisyCopy e ys xs - observedCut mps k encode K ys xs|) / 2)
      ≤ (2 : ℝ) ^ m * ε) :
    (2 : ℝ) ^ m * ((∑ j ∈ range (r + 1), (m.choose j : ℝ) * (e ^ j * (1 - e) ^ (m - j))) - ε) ≤
      (ballVolume m r : ℝ) * D := by
  have hsum (y : Fin m → Bool) : ∑ x ∈ hammingBall y r, noisyCopy e y x =
      ∑ j ∈ range (r + 1), (m.choose j : ℝ) * (e ^ j * (1 - e) ^ (m - j)) := by
    have symm (x : Fin m → Bool) : noisyCopy e y x = noisyCopy e x y := by
      simp only [noisyCopy, ne_comm]
    simp_rw [symm]
    exact noisyCopy_ball_mass e y r
  have budget := list_bond_lower_of_meanTV mps k encode K hK hKs hpos
    (noisyCopy e) (noisyCopy_isChannel he₀ he₁).2 (fun y => hammingBall y r) (ballVolume m r)
    (fun y => (hammingBall_card y r).le) ε (by simpa using he)
  simpa [listRecoveryMass, hsum, mul_sub] using budget

end RigorousNN.Autoregressive.BornCopy
