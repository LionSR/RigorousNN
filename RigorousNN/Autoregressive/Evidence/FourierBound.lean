/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
import RigorousNN.Autoregressive.WalshKeyBank

/-!
# Query accuracy from a predictor's matrix rank

The rows index possible contexts and the columns index questions asked after
prefill. An upper bound on the real or complex feature dimension of a Boolean
predictor bounds its agreement with an orthogonal family of Boolean queries.
The more general estimate allows independent, nonuniform draws of the context
and the question and requires only a spectral bound on the target table.
-/

open scoped BigOperators Matrix ComplexOrder
open RigorousNN.Autoregressive.Attention

namespace RigorousNN.Autoregressive.Evidence

/-- The sign representation of a Boolean output. -/
def sign (b : Bool) : ℝ := if b then 1 else -1

/-- The matrix of signs of a context-by-query Boolean function. -/
def signTable {X J : Type*} (f : X → J → Bool) : Matrix X J ℂ :=
  Matrix.of fun x j => (sign (f x j) : ℂ)

/-- Accuracy under a product law on the context and the query. -/
noncomputable def weightedAgreement {X J Y : Type*} [Fintype X] [Fintype J] [DecidableEq Y]
    (px : X → ℝ) (pq : J → ℝ) (target predictor : X → J → Y) : ℝ :=
  ∑ j, ∑ x, px x * pq j * (if target x j = predictor x j then 1 else 0)

/-- Accuracy for a uniformly and independently drawn context and query. -/
noncomputable def agreement {X J Y : Type*} [Fintype X] [Fintype J] [DecidableEq Y]
    (target predictor : X → J → Y) : ℝ :=
  weightedAgreement (fun _ => (Fintype.card X : ℝ)⁻¹)
    (fun _ => (Fintype.card J : ℝ)⁻¹) target predictor

private theorem sign_indicator (a b : Bool) :
    (if a = b then (1 : ℝ) else 0) = (1 + sign a * sign b) / 2 := by
  cases a <;> cases b <;> norm_num [sign]

private theorem norm_sign_sq (b : Bool) : ‖(sign b : ℂ)‖ ^ 2 = 1 := by
  cases b <;> norm_num [sign]

/-- Boolean accuracy is the affine rescaling of signed correlation. -/
theorem weightedAgreement_eq_correlation {X J : Type*} [Fintype X] [Fintype J]
    (target predictor : X → J → Bool) (px : X → ℝ) (pq : J → ℝ)
    (hx : ∑ x, px x = 1) (hq : ∑ j, pq j = 1) :
    weightedAgreement px pq target predictor =
      (1 + ∑ j, ∑ x, px x * pq j * (sign (target x j) * sign (predictor x j))) / 2 := by
  have h (x : X) (j : J) :
      px x * pq j * (if target x j = predictor x j then (1 : ℝ) else 0) =
        (px x * pq j + px x * pq j * (sign (target x j) * sign (predictor x j))) / 2 := by
    rw [sign_indicator]
    ring
  simp only [weightedAgreement, h, ← Finset.sum_div, Finset.sum_add_distrib, ← Finset.sum_mul,
    hx, one_mul, hq]

/-- If the target sign table has squared operator norm at most `γ`, a predictor
of rank at most `d` can have advantage at most one half of the displayed root.
The two sums are the collision probabilities of the independent marginals. -/
theorem weightedAgreement_le_of_gram {X J : Type*} [Fintype X] [Fintype J] [DecidableEq X]
    (target predictor : X → J → Bool) (px : X → ℝ) (pq : J → ℝ)
    (hx : ∑ x, px x = 1) (hq : ∑ j, pq j = 1) (γ : ℝ) (hγ : 0 ≤ γ)
    (hgram : ((γ : ℂ) • 1 - signTable target * (signTable target)ᴴ).PosSemidef)
    (d : ℕ) (hrank : (signTable predictor).rank ≤ d) :
    weightedAgreement px pq target predictor ≤
      1 / 2 + Real.sqrt (γ * d * ((∑ x, px x ^ 2) * ∑ j, pq j ^ 2)) / 2 := by
  classical
  let T := signTable target
  let D := signTable predictor
  let B := Matrix.diagonal (fun x => (px x : ℂ)) * D * Matrix.diagonal (fun j => (pq j : ℂ))
  let c : ℝ := ∑ j, ∑ x, px x * pq j * (sign (target x j) * sign (predictor x j))
  have hB (x : X) (j : J) : B x j = (px x : ℂ) * (sign (predictor x j) : ℂ) * (pq j : ℂ) := by
    simp [B, D, signTable]
  have htrace : (c : ℂ) = (Tᴴ * B).trace := by
    simp [c, T, signTable, Matrix.trace, Matrix.mul_apply, Matrix.diag, hB,
      mul_comm, mul_left_comm, mul_assoc]
  have hnorm : ‖Matrix.toEuclid B‖ ^ 2 = (∑ x, px x ^ 2) * ∑ j, pq j ^ 2 := by
    rw [EuclideanSpace.norm_sq_eq, Fintype.sum_prod_type, Finset.sum_mul]
    apply Finset.sum_congr rfl
    intro x _
    rw [Finset.mul_sum]
    apply Finset.sum_congr rfl
    intro j _
    change ‖B x j‖ ^ 2 = _
    rw [hB, norm_mul, norm_mul, mul_pow, mul_pow, norm_sign_sq, mul_one,
      Complex.norm_real, Complex.norm_real, Real.norm_eq_abs, Real.norm_eq_abs, sq_abs, sq_abs]
  have hr : B.rank ≤ d :=
    (Matrix.rank_mul_le_left _ _).trans ((Matrix.rank_mul_le_right _ _).trans hrank)
  have hcorr := cut_overlap_bound_of_gram_le T B γ hgram
  rw [← htrace, Complex.norm_real, Real.norm_eq_abs, sq_abs, hnorm] at hcorr
  have hr' : (B.rank : ℝ) ≤ d := by exact_mod_cast hr
  have hroot : c ≤ Real.sqrt (γ * d * ((∑ x, px x ^ 2) * ∑ j, pq j ^ 2)) := by
    apply Real.le_sqrt_of_sq_le
    exact hcorr.trans (mul_le_mul_of_nonneg_right
      (mul_le_mul_of_nonneg_left hr' hγ) (by positivity))
  have hc : weightedAgreement px pq target predictor = (1 + c) / 2 :=
    weightedAgreement_eq_correlation target predictor px pq hx hq
  rw [hc]
  linarith

/-- An orthogonal sign table with `N` rows admits average accuracy at most
`(1 + sqrt(d/N))/2` for any Boolean predictor of matrix rank at most `d`. -/
theorem agreement_le_of_orthogonal {X J : Type*} [Fintype X] [Nonempty X] [DecidableEq X]
    [Fintype J] [Nonempty J] (target predictor : X → J → Bool)
    (horth : signTable target * (signTable target)ᴴ = (Fintype.card J : ℂ) • 1)
    (d : ℕ) (hrank : (signTable predictor).rank ≤ d) :
    agreement target predictor ≤ 1 / 2 + Real.sqrt ((d : ℝ) / Fintype.card X) / 2 := by
  have hX : (Fintype.card X : ℝ) ≠ 0 := by exact_mod_cast Fintype.card_ne_zero
  have hJ : (Fintype.card J : ℝ) ≠ 0 := by exact_mod_cast Fintype.card_ne_zero
  have hgram : ((((Fintype.card J : ℝ) : ℂ)) • 1 -
      signTable target * (signTable target)ᴴ).PosSemidef := by simp [horth, Matrix.PosSemidef.zero]
  have h := weightedAgreement_le_of_gram target predictor
    (fun _ => (Fintype.card X : ℝ)⁻¹) (fun _ => (Fintype.card J : ℝ)⁻¹)
    (by simp [hX]) (by simp [hJ]) (Fintype.card J) (by positivity) hgram d hrank
  apply h.trans_eq
  simp only [Finset.sum_const, Finset.card_univ, nsmul_eq_mul]
  congr 3
  field_simp

/-- An odd-parity query returns the parity of the selected context bits. -/
noncomputable def parity {n : ℕ} (x q : WalshIndex n) : Bool := !(walshBit x q)

/-- The query sign agrees with the negative of the usual Walsh character,
since `sign true = 1` and an odd parity bit is true. -/
theorem signTable_parity (n : ℕ) : signTable (parity (n := n)) = -walshRows id := by
  ext x j
  have hpm : walshRows id x j = 1 ∨ walshRows id x j = -1 := by
    simp only [walshRows, Finset.prod_pow_eq_pow_sum]
    exact neg_one_pow_eq_or ℂ _
  rcases hpm with h | h <;> norm_num [signTable, sign, parity, walshBit, h]

/-- The full query family has orthogonal rows. -/
theorem parity_gram (n : ℕ) :
    signTable (parity (n := n)) * (signTable (parity (n := n)))ᴴ =
      (Fintype.card (WalshIndex n) : ℂ) • 1 := by
  rw [signTable_parity, Matrix.conjTranspose_neg, neg_mul_neg]
  ext x j
  rw [walshRows_gram]
  by_cases h : x = j <;> simp [WalshIndex, h]

/-- Uniform post-prefill parity accuracy in dimension `n`. -/
theorem parity_agreement_le (n d : ℕ) (predictor : WalshIndex n → WalshIndex n → Bool)
    (hrank : (signTable predictor).rank ≤ d) :
    agreement parity predictor ≤ 1 / 2 + Real.sqrt ((d : ℝ) / 2 ^ n) / 2 := by
  simpa [WalshIndex] using agreement_le_of_orthogonal parity predictor (parity_gram n) d hrank

/-- Uniform contexts and any independent query distribution. In particular
the collision probability of the question distribution determines the
effective number of Walsh queries. -/
theorem weighted_parity_agreement_le (n d : ℕ)
    (predictor : WalshIndex n → WalshIndex n → Bool)
    (pq : WalshIndex n → ℝ) (hq : ∑ q, pq q = 1)
    (hrank : (signTable predictor).rank ≤ d) :
    weightedAgreement (fun _ : WalshIndex n => ((2 : ℝ) ^ n)⁻¹) pq parity predictor ≤
      1 / 2 + Real.sqrt (d * ∑ q, pq q ^ 2) / 2 := by
  have hg : (((2 : ℝ) ^ n : ℝ) : ℂ) • (1 : Matrix (WalshIndex n) (WalshIndex n) ℂ) -
      signTable parity * (signTable parity)ᴴ = 0 := by simp [parity_gram, WalshIndex]
  have h := weightedAgreement_le_of_gram parity predictor
    (fun _ => ((2 : ℝ) ^ n)⁻¹) pq (by simp [WalshIndex]) hq ((2 : ℝ) ^ n)
    (by positivity) (by rw [hg]; exact Matrix.PosSemidef.zero) d hrank
  apply h.trans_eq
  simp only [Finset.sum_const, Finset.card_univ, nsmul_eq_mul, WalshIndex,
    Fintype.card_fun, Fintype.card_fin, ZMod.card, Nat.cast_pow, Nat.cast_ofNat]
  congr 3
  field_simp

/-- A uniform distribution supported on a finite collection of questions. -/
noncomputable def uniformOn {J : Type*} [DecidableEq J] (Q : Finset J) (j : J) : ℝ :=
  if j ∈ Q then (Q.card : ℝ)⁻¹ else 0

/-- Uniform contexts and a uniform test set of `L` distinct parity masks yield
the bound with denominator `L`, irrespective of the ambient dimension. -/
theorem queryFamily_agreement_le (n d : ℕ)
    (predictor : WalshIndex n → WalshIndex n → Bool) (Q : Finset (WalshIndex n))
    (hQ : Q.Nonempty) (hrank : (signTable predictor).rank ≤ d) :
    weightedAgreement (fun _ : WalshIndex n => ((2 : ℝ) ^ n)⁻¹) (uniformOn Q)
      parity predictor ≤ 1 / 2 + Real.sqrt ((d : ℝ) / Q.card) / 2 := by
  classical
  have hcard : (Q.card : ℝ) ≠ 0 := by exact_mod_cast hQ.card_ne_zero
  have hm : ∑ j, uniformOn Q j = 1 := by simp [uniformOn, hcard]
  have hs : ∑ j, (uniformOn Q j) ^ 2 = (Q.card : ℝ)⁻¹ := by
    simp [uniformOn, ite_pow, hcard, pow_two]
  have h := weighted_parity_agreement_le n d predictor (uniformOn Q) hm hrank
  simpa [hs, div_eq_mul_inv] using h

/-- Averaging the signed agreement of all parity tests gives the exact-match
indicator of two output words. -/
theorem sum_sign_parity_pair {k : ℕ} (y z : WalshIndex k) :
    (∑ a, sign (parity y a) * sign (parity z a)) =
      if y = z then (2 : ℝ) ^ k else 0 := by
  have hg := congrArg (fun A : Matrix (WalshIndex k) (WalshIndex k) ℂ => A y z) (parity_gram k)
  apply Complex.ofReal_injective
  by_cases he : y = z <;>
    simpa [Matrix.mul_apply, signTable, WalshIndex, he] using hg

private theorem weighted_parity_sum_of_word_match {X J : Type*} [Fintype X] [Fintype J]
    (k : ℕ) (target predictor : X → J → WalshIndex k) (px : X → ℝ) (pq : J → ℝ) :
    (∑ a, ∑ j, ∑ x, px x * pq j *
      (sign (parity (target x j) a) * sign (parity (predictor x j) a))) =
      (2 : ℝ) ^ k * weightedAgreement px pq target predictor := by
  rw [Finset.sum_comm, weightedAgreement, Finset.mul_sum]
  apply Finset.sum_congr rfl
  intro j _
  rw [Finset.sum_comm, Finset.mul_sum]
  apply Finset.sum_congr rfl
  intro x _
  rw [← Finset.mul_sum, sum_sign_parity_pair]
  by_cases he : target x j = predictor x j <;> simp [he, mul_comm]

/-- Joint accuracy for a `k`-bit answer from a shared protocol. Each nonzero
output parity must define an orthogonal target table, and postprocessing the
predicted word by the same parity must give a rank-`d` Boolean predictor.
An independent, uniformly random word has exact-match probability `2⁻ᵏ`. -/
theorem word_agreement_le_of_orthogonal {X J : Type*} [Fintype X] [Nonempty X]
    [DecidableEq X] [Fintype J] [Nonempty J] (k d : ℕ)
    (target predictor : X → J → WalshIndex k)
    (horth : ∀ a : WalshIndex k, a ≠ 0 →
      let T := signTable fun x j => parity (target x j) a
      T * Tᴴ = (Fintype.card J : ℂ) • 1)
    (hrank : ∀ a : WalshIndex k, a ≠ 0 →
      (signTable fun x j => parity (predictor x j) a).rank ≤ d) :
    agreement target predictor ≤ ((2 : ℝ) ^ k)⁻¹ +
      (1 - ((2 : ℝ) ^ k)⁻¹) * Real.sqrt ((d : ℝ) / Fintype.card X) := by
  classical
  let px : X → ℝ := fun _ => (Fintype.card X : ℝ)⁻¹
  let pq : J → ℝ := fun _ => (Fintype.card J : ℝ)⁻¹
  have hx : ∑ x, px x = 1 := by simp [px, Fintype.card_ne_zero]
  have hq : ∑ j, pq j = 1 := by simp [pq, Fintype.card_ne_zero]
  let c (a : WalshIndex k) := ∑ j, ∑ x, px x * pq j *
    (sign (parity (target x j) a) * sign (parity (predictor x j) a))
  let R := Real.sqrt ((d : ℝ) / Fintype.card X)
  have hcell (a : WalshIndex k) : c a ≤ if a = 0 then 1 else R := by
    by_cases ha : a = 0
    · subst a
      have hp (y : WalshIndex k) : parity y 0 = false := by simp [parity, walshBit, walshRows]
      simp [c, hp, sign, ← Finset.sum_mul, hx, hq]
    · rw [ite_eq_right ha]
      have h := agreement_le_of_orthogonal _ _ (horth a ha) d (hrank a ha)
      have he := weightedAgreement_eq_correlation (fun x j => parity (target x j) a)
        (fun x j => parity (predictor x j) a) px pq hx hq
      change weightedAgreement px pq _ _ ≤ 1 / 2 + R / 2 at h
      rw [he] at h
      change (1 + c a) / 2 ≤ 1 / 2 + R / 2 at h
      linarith
  have ht := Finset.sum_le_sum (s := Finset.univ) fun a _ => hcell a
  rw [show (∑ a, c a) = (2 : ℝ) ^ k * agreement target predictor from
    weighted_parity_sum_of_word_match k target predictor px pq] at ht
  have hi : (∑ a : WalshIndex k, if a = 0 then (1 : ℝ) else R) =
      1 + (((2 : ℝ) ^ k) - 1) * R := by
    have he (a : WalshIndex k) : (if a = 0 then (1 : ℝ) else R) =
        (if a = 0 then 1 - R else 0) + R := by by_cases ha : a = 0 <;> simp [ha]
    simp [he, Finset.sum_add_distrib, WalshIndex]
    ring
  rw [hi] at ht
  have hK : 0 < (2 : ℝ) ^ k := by positivity
  calc
    agreement target predictor ≤ (1 + ((2 : ℝ) ^ k - 1) * R) / (2 : ℝ) ^ k :=
      (le_div_iff₀ hK).mpr (by
        simpa only [mul_comm ((2 : ℝ) ^ k) (agreement target predictor)] using ht)
    _ = _ := by change _ = ((2 : ℝ) ^ k)⁻¹ + (1 - ((2 : ℝ) ^ k)⁻¹) * R; field_simp

private theorem binary_phase_add (a b : ZMod 2) :
    (-1 : ℂ) ^ (a + b).val = (-1 : ℂ) ^ a.val * (-1 : ℂ) ^ b.val := by
  have h (x y : Fin 2) :
      (-1 : ℂ) ^ (x + y).val = (-1 : ℂ) ^ x.val * (-1 : ℂ) ^ y.val := by
    fin_cases x <;> fin_cases y <;> norm_num [Fin.add_def]
  exact h a b

private theorem binary_phase_mul (a b : ZMod 2) :
    (-1 : ℂ) ^ (a * b).val = (-1 : ℂ) ^ (a.val * b.val) := by
  have h (x y : Fin 2) :
      (-1 : ℂ) ^ (x * y).val = (-1 : ℂ) ^ (x.val * y.val) := by
    fin_cases x <;> fin_cases y <;> norm_num [Fin.mul_def]
  exact h a b

/-- The Walsh character is the sign of the binary-field inner product. -/
theorem walshRows_eq_binary_dot {I : Type*} [Fintype I] (u v : I → ZMod 2) :
    walshRows id u v = (-1 : ℂ) ^ (∑ i, u i * v i).val := by
  classical
  suffices h : ∀ s : Finset I, (∏ i ∈ s, (-1 : ℂ) ^ ((u i).val * (v i).val)) =
      (-1 : ℂ) ^ (∑ i ∈ s, u i * v i).val from h Finset.univ
  intro s
  induction s using Finset.induction_on with
  | empty => simp
  | insert i s hi ih =>
    simp only [Finset.prod_insert hi, Finset.sum_insert hi, binary_phase_add,
      binary_phase_mul, ih]

/-- A batch query is an independently sampled binary mask at each of `k`
output coordinates. Its reply is the ordinary binary matrix-vector product. -/
def parityBatch {n k : ℕ} (x : WalshIndex n) (q : (Fin n × Fin k) → ZMod 2) :
    WalshIndex k := fun j => ∑ i, x i * q (i, j)

/-- Any nonzero parity of a batch of independent linear questions is itself
an orthogonal family. In the Walsh basis its frequency is `x ⊗ a`. -/
theorem parityBatch_gram (n k : ℕ) (a : WalshIndex k) (ha : a ≠ 0) :
    let T := signTable fun (x : WalshIndex n) (q : (Fin n × Fin k) → ZMod 2) =>
      parity (parityBatch x q) a
    T * Tᴴ = (Fintype.card ((Fin n × Fin k) → ZMod 2) : ℂ) • 1 := by
  classical
  let freq (x : WalshIndex n) (p : Fin n × Fin k) := x p.1 * a p.2
  have he : (signTable fun x q => parity (parityBatch x q) a) = -walshRows freq := by
    ext x q
    change (sign (parity (parityBatch x q) a) : ℂ) = -(walshRows id (freq x) q)
    have hp := congrArg (fun A : Matrix (WalshIndex k) (WalshIndex k) ℂ => A (parityBatch x q) a)
      (signTable_parity k)
    change (sign (parity (parityBatch x q) a) : ℂ) = -(walshRows id (parityBatch x q) a) at hp
    rw [hp, walshRows_eq_binary_dot, walshRows_eq_binary_dot]
    congr 3
    rw [Fintype.sum_prod_type, Finset.sum_comm]
    simp [parityBatch, freq, Finset.mul_sum, mul_assoc, mul_comm]
  obtain ⟨j, hj⟩ := Function.ne_iff.mp ha
  have hj' : a j ≠ 0 := hj
  have hinj : Function.Injective freq := by
    intro x z hx
    funext i
    have hi := congrFun hx (i, j)
    exact mul_right_cancel₀ hj' hi
  dsimp only
  rw [he, Matrix.conjTranspose_neg, Matrix.neg_mul, Matrix.mul_neg, neg_neg]
  ext x z
  rw [walshRows_gram]
  by_cases h : x = z <;> simp [hinj.eq_iff, h]

/-- Exact-match accuracy for `k` independent random parity masks of the same
uniform context. Every scalar postprocessing consumes the same read transcript. -/
theorem parityBatch_agreement_le (n k d : ℕ)
    (predictor : WalshIndex n → ((Fin n × Fin k) → ZMod 2) → WalshIndex k)
    (hrank : ∀ a : WalshIndex k, a ≠ 0 →
      (signTable fun x q => parity (predictor x q) a).rank ≤ d) :
    agreement parityBatch predictor ≤ ((2 : ℝ) ^ k)⁻¹ +
      (1 - ((2 : ℝ) ^ k)⁻¹) * Real.sqrt ((d : ℝ) / 2 ^ n) := by
  simpa [WalshIndex] using
    word_agreement_le_of_orthogonal k d parityBatch predictor (parityBatch_gram n k) hrank

end RigorousNN.Autoregressive.Evidence
