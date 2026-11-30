/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
import Mathlib.Analysis.Calculus.FDeriv.Add
import Mathlib.Analysis.Calculus.FDeriv.Comp
import Mathlib.Analysis.Calculus.FDeriv.Linear
import Mathlib.Analysis.Calculus.FDeriv.Mul
import Mathlib.Analysis.Convex.Function
import Mathlib.Analysis.MeanInequalities
import Mathlib.Analysis.SpecialFunctions.Log.Deriv
import RigorousNN.NN.FlashAttention

/-!
# Loss functions, information-theoretic inequalities, convexity, and gradients

Standard deep-learning loss functions (`torch.nn`, `optax`) built directly over the native
`RigorousNN.NN` primitives (`softmax`, `logSoftmax`, `softplus`, and `logSumExp`).

## Regression losses

* `RigorousNN.NN.mseLoss` — mean squared error (`torch.nn.MSELoss`); nonnegative, symmetric,
  zero iff `pred = target`, continuous, and smoothly differentiable.
* `RigorousNN.NN.l1Loss` — mean absolute error (`torch.nn.L1Loss`); nonnegative, symmetric,
  zero iff `pred = target`, and continuous.
* `RigorousNN.NN.huberScalar`, `RigorousNN.NN.huberLoss` — Huber penalty and loss
  (`torch.nn.HuberLoss`); bounded above by both `(1 / 2) * mseLoss` (`huberLoss_le_half_mseLoss`)
  and `δ * l1Loss` (`huberLoss_le_mul_l1Loss`).

## Information-theoretic and classification losses

* `RigorousNN.NN.klDiv`, `RigorousNN.NN.shannonEntropy` — Kullback–Leibler divergence and
  Shannon entropy, with Gibbs' inequality (`klDiv_nonneg`) and exact equality characterization
  (`klDiv_eq_zero_iff`).
* `RigorousNN.NN.crossEntropyLoss`, `RigorousNN.NN.crossEntropyIndex` — multi-class
  cross-entropy (`torch.nn.CrossEntropyLoss`), satisfying `H(p, softmax z) = H(p) + D_KL(p ‖
  softmax z)` (`crossEntropyLoss_eq_entropy_add_klDiv`), logit-shift invariance
  (`crossEntropyLoss_add_const`), and `crossEntropyLoss p z = logSumExp z univ - ∑ p_i z_i`
  (`crossEntropyLoss_eq_logSumExp_sub`).
* `RigorousNN.NN.bceWithLogits` — binary cross-entropy with logits `softplus z - y * z`
  (`torch.nn.BCEWithLogitsLoss`).

## Convexity, Fréchet gradients, and SGD

* `RigorousNN.NN.convexOn_logSumExp`, `RigorousNN.NN.convexOn_crossEntropyLoss` — exact global
  convexity of `logSumExp` and `crossEntropyLoss`.
* `RigorousNN.NN.hasFDerivAt_logSumExp`, `RigorousNN.NN.hasFDerivAt_crossEntropyLoss`,
  `RigorousNN.NN.hasDerivAt_softplus`, `RigorousNN.NN.hasDerivAt_bceWithLogits`,
  `RigorousNN.NN.hasFDerivAt_mseLoss` — exact closed-form Fréchet derivatives.
* `RigorousNN.NN.sgdStep`, `RigorousNN.NN.mseLoss_sgdStep`, `RigorousNN.NN.mseLoss_sgdStep_le`
  — exact one-step contraction and monotonicity of gradient descent on MSE loss.
-/

open scoped BigOperators

namespace RigorousNN
namespace NN

/-! ## Regression losses -/

/-- Mean squared error loss `(1 / n) ∑_i (pred_i - target_i)^2` (`torch.nn.MSELoss`). -/
noncomputable def mseLoss {n : ℕ} (pred target : Fin n → ℝ) : ℝ :=
  (∑ i : Fin n, (pred i - target i) ^ 2) / (n : ℝ)

lemma mseLoss_nonneg {n : ℕ} (pred target : Fin n → ℝ) : 0 ≤ mseLoss pred target :=
  div_nonneg (Finset.sum_nonneg fun _ _ => sq_nonneg _) (Nat.cast_nonneg n)

lemma mseLoss_symm {n : ℕ} (pred target : Fin n → ℝ) :
    mseLoss pred target = mseLoss target pred := by
  unfold mseLoss
  congr 1
  exact Finset.sum_congr rfl fun _ _ => by ring

/-- For nonempty vectors, MSE loss vanishes if and only if prediction equals target. -/
theorem mseLoss_eq_zero_iff {n : ℕ} [NeZero n] (pred target : Fin n → ℝ) :
    mseLoss pred target = 0 ↔ pred = target := by
  have hn : (n : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr (NeZero.ne n)
  unfold mseLoss
  rw [div_eq_zero_iff, or_iff_left hn,
    Finset.sum_eq_zero_iff_of_nonneg fun _ _ => sq_nonneg _]
  simp [sub_eq_zero, funext_iff]

lemma continuous_mseLoss {n : ℕ} :
    Continuous (fun p : (Fin n → ℝ) × (Fin n → ℝ) => mseLoss p.1 p.2) :=
  (continuous_finsetSum _ fun i _ =>
    (((continuous_apply i).comp continuous_fst).sub
      ((continuous_apply i).comp continuous_snd)).pow 2).div_const _

/-- Mean absolute error (L1) loss `(1 / n) ∑_i |pred_i - target_i|` (`torch.nn.L1Loss`). -/
noncomputable def l1Loss {n : ℕ} (pred target : Fin n → ℝ) : ℝ :=
  (∑ i : Fin n, |pred i - target i|) / (n : ℝ)

lemma l1Loss_nonneg {n : ℕ} (pred target : Fin n → ℝ) : 0 ≤ l1Loss pred target :=
  div_nonneg (Finset.sum_nonneg fun _ _ => abs_nonneg _) (Nat.cast_nonneg n)

lemma l1Loss_symm {n : ℕ} (pred target : Fin n → ℝ) :
    l1Loss pred target = l1Loss target pred := by
  unfold l1Loss
  congr 1
  exact Finset.sum_congr rfl fun _ _ => abs_sub_comm _ _

/-- For nonempty vectors, L1 loss vanishes if and only if prediction equals target. -/
theorem l1Loss_eq_zero_iff {n : ℕ} [NeZero n] (pred target : Fin n → ℝ) :
    l1Loss pred target = 0 ↔ pred = target := by
  have hn : (n : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr (NeZero.ne n)
  unfold l1Loss
  rw [div_eq_zero_iff, or_iff_left hn,
    Finset.sum_eq_zero_iff_of_nonneg fun _ _ => abs_nonneg _]
  simp [sub_eq_zero, funext_iff]

lemma continuous_l1Loss {n : ℕ} :
    Continuous (fun p : (Fin n → ℝ) × (Fin n → ℝ) => l1Loss p.1 p.2) :=
  (continuous_finsetSum _ fun i _ =>
    (((continuous_apply i).comp continuous_fst).sub
      ((continuous_apply i).comp continuous_snd)).abs).div_const _

/-- Scalar Huber penalty with transition threshold `δ`: quadratic `e^2 / 2` for `|e| ≤ δ`
and linear `δ (|e| - δ / 2)` for `|e| > δ`. -/
noncomputable def huberScalar (δ e : ℝ) : ℝ :=
  if |e| ≤ δ then e ^ 2 / 2 else δ * (|e| - δ / 2)

lemma huberScalar_nonneg {δ : ℝ} (hδ : 0 ≤ δ) (e : ℝ) : 0 ≤ huberScalar δ e := by
  unfold huberScalar
  split_ifs with h
  · exact div_nonneg (sq_nonneg e) (by norm_num)
  · have hlt : δ < |e| := lt_of_not_ge h
    nlinarith

lemma huberScalar_eq_zero_iff {δ : ℝ} (hδ : 0 < δ) (e : ℝ) :
    huberScalar δ e = 0 ↔ e = 0 := by
  constructor
  · intro h
    unfold huberScalar at h
    split_ifs at h with hle
    · nlinarith [sq_nonneg e]
    · have hlt : δ < |e| := lt_of_not_ge hle
      nlinarith
  · rintro rfl
    unfold huberScalar
    simp [hδ.le]

lemma huberScalar_neg (δ e : ℝ) : huberScalar δ (-e) = huberScalar δ e := by
  unfold huberScalar
  simp [abs_neg]

lemma continuous_huberScalar (δ : ℝ) : Continuous (huberScalar δ) := by
  unfold huberScalar
  refine Continuous.if_le ((continuous_id.pow 2).div_const 2)
    (continuous_const.mul (continuous_abs.sub continuous_const))
    continuous_abs continuous_const fun e he => ?_
  have hsq : e ^ 2 = δ ^ 2 := by rw [← sq_abs, he]
  rw [hsq, he]
  ring

private lemma huberScalar_le_half_sq (δ e : ℝ) : huberScalar δ e ≤ e ^ 2 / 2 := by
  unfold huberScalar
  split_ifs
  · exact le_rfl
  · have hsq : e ^ 2 = |e| ^ 2 := (sq_abs e).symm
    rw [hsq]
    nlinarith [sq_nonneg (|e| - δ)]

private lemma huberScalar_le_mul_abs (δ e : ℝ) : huberScalar δ e ≤ δ * |e| := by
  unfold huberScalar
  split_ifs with h
  · have hsq : e ^ 2 = |e| ^ 2 := (sq_abs e).symm
    rw [hsq]
    nlinarith [abs_nonneg e]
  · nlinarith [sq_nonneg δ]

/-- Huber loss `(1 / n) ∑_i huberScalar δ (pred_i - target_i)` (`torch.nn.HuberLoss`). -/
noncomputable def huberLoss {n : ℕ} (δ : ℝ) (pred target : Fin n → ℝ) : ℝ :=
  (∑ i : Fin n, huberScalar δ (pred i - target i)) / (n : ℝ)

lemma huberLoss_nonneg {n : ℕ} {δ : ℝ} (hδ : 0 ≤ δ) (pred target : Fin n → ℝ) :
    0 ≤ huberLoss δ pred target :=
  div_nonneg (Finset.sum_nonneg fun _ _ => huberScalar_nonneg hδ _) (Nat.cast_nonneg n)

lemma huberLoss_symm {n : ℕ} (δ : ℝ) (pred target : Fin n → ℝ) :
    huberLoss δ pred target = huberLoss δ target pred := by
  unfold huberLoss
  congr 1
  exact Finset.sum_congr rfl fun i _ => by
    rw [← neg_sub (target i) (pred i), huberScalar_neg]

/-- For nonempty vectors and positive threshold `δ`, Huber loss vanishes iff `pred = target`. -/
theorem huberLoss_eq_zero_iff {n : ℕ} [NeZero n] {δ : ℝ} (hδ : 0 < δ)
    (pred target : Fin n → ℝ) :
    huberLoss δ pred target = 0 ↔ pred = target := by
  have hn : (n : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr (NeZero.ne n)
  unfold huberLoss
  rw [div_eq_zero_iff, or_iff_left hn,
    Finset.sum_eq_zero_iff_of_nonneg fun _ _ => huberScalar_nonneg hδ.le _]
  simp [huberScalar_eq_zero_iff hδ, sub_eq_zero, funext_iff]

lemma continuous_huberLoss {n : ℕ} (δ : ℝ) :
    Continuous (fun p : (Fin n → ℝ) × (Fin n → ℝ) => huberLoss δ p.1 p.2) :=
  (continuous_finsetSum _ fun i _ =>
    (continuous_huberScalar δ).comp
      (((continuous_apply i).comp continuous_fst).sub
        ((continuous_apply i).comp continuous_snd))).div_const _

/-- Huber loss is always bounded above by half the MSE loss. -/
theorem huberLoss_le_half_mseLoss {n : ℕ} (δ : ℝ) (pred target : Fin n → ℝ) :
    huberLoss δ pred target ≤ (1 / 2) * mseLoss pred target := by
  unfold huberLoss mseLoss
  calc (∑ i : Fin n, huberScalar δ (pred i - target i)) / (n : ℝ)
      ≤ (∑ i : Fin n, (pred i - target i) ^ 2 / 2) / (n : ℝ) :=
        div_le_div_of_nonneg_right
          (Finset.sum_le_sum fun i _ => huberScalar_le_half_sq δ (pred i - target i))
          (Nat.cast_nonneg n)
    _ = ((∑ i : Fin n, (pred i - target i) ^ 2) / 2) / (n : ℝ) := by
        rw [← Finset.sum_div]
    _ = (1 / 2) * ((∑ i : Fin n, (pred i - target i) ^ 2) / (n : ℝ)) := by ring

/-- Huber loss is always bounded above by `δ` times the L1 loss. -/
theorem huberLoss_le_mul_l1Loss {n : ℕ} (δ : ℝ) (pred target : Fin n → ℝ) :
    huberLoss δ pred target ≤ δ * l1Loss pred target := by
  unfold huberLoss l1Loss
  calc (∑ i : Fin n, huberScalar δ (pred i - target i)) / (n : ℝ)
      ≤ (∑ i : Fin n, δ * |pred i - target i|) / (n : ℝ) :=
        div_le_div_of_nonneg_right
          (Finset.sum_le_sum fun i _ => huberScalar_le_mul_abs δ (pred i - target i))
          (Nat.cast_nonneg n)
    _ = (δ * ∑ i : Fin n, |pred i - target i|) / (n : ℝ) := by
        rw [Finset.mul_sum]
    _ = δ * ((∑ i : Fin n, |pred i - target i|) / (n : ℝ)) := mul_div_assoc _ _ _

/-! ## Information-theoretic and classification losses -/

/-- Kullback–Leibler divergence `D_KL(p ‖ q) = ∑_i p_i log(p_i / q_i)`, using the standard
convention `0 log(0 / q_i) = 0` (`torch.nn.KLDivLoss`). -/
noncomputable def klDiv {n : ℕ} (p q : Fin n → ℝ) : ℝ :=
  ∑ i : Fin n, if p i = 0 then 0 else p i * Real.log (p i / q i)

/-- Shannon entropy `H(p) = -∑_i p_i log(p_i)`, with `0 log 0 = 0`. -/
noncomputable def shannonEntropy {n : ℕ} (p : Fin n → ℝ) : ℝ :=
  -∑ i : Fin n, if p i = 0 then 0 else p i * Real.log (p i)

/-- Cross-entropy loss `-∑_i p_i logSoftmax(logits)_i` (`torch.nn.CrossEntropyLoss`). -/
noncomputable def crossEntropyLoss {n : ℕ} (p logits : Fin n → ℝ) : ℝ :=
  -∑ i : Fin n, p i * logSoftmax logits i

/-- Single-class cross-entropy loss `-logSoftmax(logits)_y` for target class index `y`. -/
noncomputable def crossEntropyIndex {n : ℕ} (y : Fin n) (logits : Fin n → ℝ) : ℝ :=
  -logSoftmax logits y

/-- Binary cross-entropy with logits `softplus(z) - y · z` (`torch.nn.BCEWithLogitsLoss`). -/
noncomputable def bceWithLogits (y z : ℝ) : ℝ :=
  softplus z - y * z

lemma crossEntropyIndex_eq_crossEntropyLoss {n : ℕ} (y : Fin n) (logits : Fin n → ℝ) :
    crossEntropyIndex y logits = crossEntropyLoss (fun i => if i = y then 1 else 0) logits := by
  unfold crossEntropyIndex crossEntropyLoss
  simp

private lemma klTerm_ge_sub {p q : ℝ} (hp : 0 ≤ p) (hq : 0 < q) :
    p - q ≤ if p = 0 then 0 else p * Real.log (p / q) := by
  split_ifs with h0
  · linarith
  · have hp_pos : 0 < p := lt_of_le_of_ne hp (Ne.symm h0)
    have hlog := Real.log_le_sub_one_of_pos (div_pos hq hp_pos)
    have hlog_inv : Real.log (q / p) = -Real.log (p / q) := by
      rw [Real.log_div hq.ne' hp_pos.ne', Real.log_div hp_pos.ne' hq.ne']
      ring
    have hmul : p * Real.log (q / p) ≤ p * (q / p - 1) :=
      mul_le_mul_of_nonneg_left hlog hp
    have hrhs : p * (q / p - 1) = q - p := by
      field_simp [hp_pos.ne']
    rw [hlog_inv, hrhs] at hmul
    linarith

private lemma klTerm_gt_sub_of_ne {p q : ℝ} (hp : 0 ≤ p) (hq : 0 < q) (hne : p ≠ q) :
    p - q < if p = 0 then 0 else p * Real.log (p / q) := by
  split_ifs with h0
  · linarith
  · have hp_pos : 0 < p := lt_of_le_of_ne hp (Ne.symm h0)
    have hdiv_ne : q / p ≠ 1 := by
      intro h1
      exact hne ((div_eq_one_iff_eq hp_pos.ne').mp h1).symm
    have hlog := Real.log_lt_sub_one_of_pos (div_pos hq hp_pos) hdiv_ne
    have hlog_inv : Real.log (q / p) = -Real.log (p / q) := by
      rw [Real.log_div hq.ne' hp_pos.ne', Real.log_div hp_pos.ne' hq.ne']
      ring
    have hmul : p * Real.log (q / p) < p * (q / p - 1) :=
      mul_lt_mul_of_pos_left hlog hp_pos
    have hrhs : p * (q / p - 1) = q - p := by
      field_simp [hp_pos.ne']
    rw [hlog_inv, hrhs] at hmul
    linarith

/-- **Gibbs' inequality**: the KL divergence between discrete probability distributions with
strictly positive reference distribution `q` is nonnegative. -/
theorem klDiv_nonneg {n : ℕ} {p q : Fin n → ℝ}
    (hp_nonneg : ∀ i, 0 ≤ p i) (hp_sum : ∑ i, p i = 1)
    (hq_pos : ∀ i, 0 < q i) (hq_sum : ∑ i, q i = 1) :
    0 ≤ klDiv p q := by
  have hdiff : ∑ i : Fin n, (p i - q i) = 0 := by
    rw [Finset.sum_sub_distrib, hp_sum, hq_sum, sub_self]
  rw [← hdiff]
  exact Finset.sum_le_sum fun i _ => klTerm_ge_sub (hp_nonneg i) (hq_pos i)

/-- Under the hypotheses of Gibbs' inequality, the KL divergence vanishes if and only if the
two distributions coincide. -/
theorem klDiv_eq_zero_iff {n : ℕ} {p q : Fin n → ℝ}
    (hp_nonneg : ∀ i, 0 ≤ p i) (hp_sum : ∑ i, p i = 1)
    (hq_pos : ∀ i, 0 < q i) (hq_sum : ∑ i, q i = 1) :
    klDiv p q = 0 ↔ p = q := by
  constructor
  · intro hkl
    have hsum :
        ∑ i : Fin n, ((if p i = 0 then 0 else p i * Real.log (p i / q i)) - (p i - q i)) = 0 := by
      rw [Finset.sum_sub_distrib, Finset.sum_sub_distrib, hp_sum, hq_sum, sub_self, sub_zero]
      exact hkl
    have hall :=
      (Finset.sum_eq_zero_iff_of_nonneg fun i _ =>
        sub_nonneg.mpr (klTerm_ge_sub (hp_nonneg i) (hq_pos i))).mp hsum
    funext i
    by_contra hne
    have hlt := klTerm_gt_sub_of_ne (hp_nonneg i) (hq_pos i) hne
    have hi := hall i (Finset.mem_univ i)
    linarith
  · rintro rfl
    unfold klDiv
    exact Finset.sum_eq_zero fun i _ => by
      split_ifs with h0
      · rfl
      · rw [div_self h0, Real.log_one, mul_zero]

/-- Cross-entropy decomposes as Shannon entropy plus KL divergence to the softmax distribution. -/
theorem crossEntropyLoss_eq_entropy_add_klDiv {n : ℕ} (p logits : Fin n → ℝ) :
    crossEntropyLoss p logits = shannonEntropy p + klDiv p (softmax logits) := by
  unfold crossEntropyLoss shannonEntropy klDiv
  rw [← Finset.sum_neg_distrib, ← Finset.sum_neg_distrib, ← Finset.sum_add_distrib]
  refine Finset.sum_congr rfl fun i _ => ?_
  rw [logSoftmax_eq_log_softmax]
  split_ifs with h0
  · simp [h0]
  · rw [Real.log_div h0 (softmax_pos logits i).ne']
    ring

/-- Shannon entropy is a lower bound on cross-entropy loss for any logit vector. -/
theorem entropy_le_crossEntropyLoss {n : ℕ} {p : Fin n → ℝ}
    (hp_nonneg : ∀ i, 0 ≤ p i) (hp_sum : ∑ i, p i = 1) (logits : Fin n → ℝ) :
    shannonEntropy p ≤ crossEntropyLoss p logits := by
  have : NeZero n := ⟨fun h => by subst h; simp at hp_sum⟩
  rw [crossEntropyLoss_eq_entropy_add_klDiv]
  linarith [klDiv_nonneg hp_nonneg hp_sum (softmax_pos logits) (softmax_sum logits)]

/-- Cross-entropy achieves the Shannon-entropy lower bound if and only if `softmax logits = p`. -/
theorem crossEntropyLoss_eq_entropy_iff {n : ℕ} {p : Fin n → ℝ}
    (hp_nonneg : ∀ i, 0 ≤ p i) (hp_sum : ∑ i, p i = 1) (logits : Fin n → ℝ) :
    crossEntropyLoss p logits = shannonEntropy p ↔ softmax logits = p := by
  have : NeZero n := ⟨fun h => by subst h; simp at hp_sum⟩
  rw [crossEntropyLoss_eq_entropy_add_klDiv, add_eq_left,
    klDiv_eq_zero_iff hp_nonneg hp_sum (softmax_pos logits) (softmax_sum logits), eq_comm]

/-- Cross-entropy loss is nonnegative for nonnegative target weights. -/
theorem crossEntropyLoss_nonneg {n : ℕ} {p : Fin n → ℝ}
    (hp_nonneg : ∀ i, 0 ≤ p i) (logits : Fin n → ℝ) :
    0 ≤ crossEntropyLoss p logits := by
  unfold crossEntropyLoss
  exact neg_nonneg.mpr (Finset.sum_nonpos fun i _ =>
    mul_nonpos_of_nonneg_of_nonpos (hp_nonneg i) (logSoftmax_nonpos logits i))

/-- Cross-entropy loss is invariant under shifting every logit by the same constant. -/
theorem crossEntropyLoss_add_const {n : ℕ} (p logits : Fin n → ℝ) (c : ℝ) :
    crossEntropyLoss p (fun i => logits i + c) = crossEntropyLoss p logits := by
  unfold crossEntropyLoss
  rw [logSoftmax_add_const]

/-- When target weights sum to `1`, cross-entropy equals `logSumExp` minus the target-weighted
logit inner product. -/
theorem crossEntropyLoss_eq_logSumExp_sub {n : ℕ} {p : Fin n → ℝ}
    (hp : ∑ i, p i = 1) (logits : Fin n → ℝ) :
    crossEntropyLoss p logits = logSumExp logits Finset.univ - ∑ i, p i * logits i := by
  unfold crossEntropyLoss logSoftmax logSumExp
  have hsum : ∑ i : Fin n, p i * (logits i - Real.log (∑ j : Fin n, Real.exp (logits j))) =
      (∑ i : Fin n, p i * logits i) -
        (∑ i : Fin n, p i) * Real.log (∑ j : Fin n, Real.exp (logits j)) := by
    simp only [mul_sub, Finset.sum_sub_distrib, Finset.sum_mul]
  rw [hsum, hp, one_mul]
  ring

lemma continuous_crossEntropyLoss {n : ℕ} :
    Continuous (fun pair : (Fin n → ℝ) × (Fin n → ℝ) => crossEntropyLoss pair.1 pair.2) :=
  (continuous_finsetSum _ fun i _ =>
    ((continuous_apply i).comp continuous_fst).mul
      ((continuous_apply i).comp (continuous_logSoftmax.comp continuous_snd))).neg

lemma continuous_crossEntropyIndex {n : ℕ} (y : Fin n) :
    Continuous (crossEntropyIndex y) :=
  ((continuous_apply y).comp continuous_logSoftmax).neg

lemma continuous_bceWithLogits :
    Continuous (fun p : ℝ × ℝ => bceWithLogits p.1 p.2) :=
  (continuous_softplus.comp continuous_snd).sub (continuous_fst.mul continuous_snd)

/-! ## Exact convexity -/

/-- Log-sum-exp `x ↦ log ∑_i exp(x_i)` is convex on `ℝⁿ`. -/
theorem convexOn_logSumExp {n : ℕ} [NeZero n] :
    ConvexOn ℝ Set.univ (fun x : Fin n → ℝ => logSumExp x Finset.univ) := by
  refine ⟨convex_univ, fun x _ y _ a b ha hb hab => ?_⟩
  set Zx : ℝ := ∑ i : Fin n, Real.exp (x i)
  set Zy : ℝ := ∑ i : Fin n, Real.exp (y i)
  have hZx : 0 < Zx := softmax_denom_pos x 0
  have hZy : 0 < Zy := softmax_denom_pos y 0
  have hpow_pos : 0 < Zx ^ a * Zy ^ b :=
    mul_pos (Real.rpow_pos_of_pos hZx a) (Real.rpow_pos_of_pos hZy b)
  have hterm : ∀ i : Fin n,
      Real.exp (a * x i + b * y i) / (Zx ^ a * Zy ^ b) ≤
        a * (Real.exp (x i) / Zx) + b * (Real.exp (y i) / Zy) := by
    intro i
    have hgm := Real.geom_mean_le_arith_mean2_weighted ha hb
      (div_nonneg (Real.exp_pos (x i)).le hZx.le)
      (div_nonneg (Real.exp_pos (y i)).le hZy.le) hab
    have hlhs :
        (Real.exp (x i) / Zx) ^ a * (Real.exp (y i) / Zy) ^ b =
          Real.exp (a * x i + b * y i) / (Zx ^ a * Zy ^ b) := by
      rw [Real.div_rpow (Real.exp_pos (x i)).le hZx.le,
        Real.div_rpow (Real.exp_pos (y i)).le hZy.le,
        ← Real.exp_mul, ← Real.exp_mul, mul_comm (x i) a, mul_comm (y i) b,
        div_mul_div_comm, ← Real.exp_add]
    rwa [hlhs] at hgm
  have hsum_le : (∑ i : Fin n, Real.exp (a * x i + b * y i)) / (Zx ^ a * Zy ^ b) ≤ 1 := by
    calc (∑ i : Fin n, Real.exp (a * x i + b * y i)) / (Zx ^ a * Zy ^ b)
        = ∑ i : Fin n, Real.exp (a * x i + b * y i) / (Zx ^ a * Zy ^ b) :=
          Finset.sum_div _ _ _
      _ ≤ ∑ i : Fin n, (a * (Real.exp (x i) / Zx) + b * (Real.exp (y i) / Zy)) :=
          Finset.sum_le_sum fun i _ => hterm i
      _ = a * (Zx / Zx) + b * (Zy / Zy) := by
          rw [Finset.sum_add_distrib, ← Finset.mul_sum, ← Finset.mul_sum,
            ← Finset.sum_div, ← Finset.sum_div]
      _ = 1 := by rw [div_self hZx.ne', div_self hZy.ne', mul_one, mul_one, hab]
  have hexp_le : ∑ i : Fin n, Real.exp (a * x i + b * y i) ≤ Zx ^ a * Zy ^ b :=
    (div_le_one hpow_pos).mp hsum_le
  have hcomb_pos : 0 < ∑ i : Fin n, Real.exp ((a • x + b • y) i) :=
    softmax_denom_pos (a • x + b • y) 0
  have hcomb_eq : ∑ i : Fin n, Real.exp ((a • x + b • y) i) =
      ∑ i : Fin n, Real.exp (a * x i + b * y i) := rfl
  simp only [logSumExp, smul_eq_mul]
  calc Real.log (∑ i : Fin n, Real.exp ((a • x + b • y) i))
      ≤ Real.log (Zx ^ a * Zy ^ b) :=
        Real.log_le_log hcomb_pos (hcomb_eq.symm ▸ hexp_le)
    _ = Real.log (Zx ^ a) + Real.log (Zy ^ b) :=
        Real.log_mul (Real.rpow_pos_of_pos hZx a).ne' (Real.rpow_pos_of_pos hZy b).ne'
    _ = a * Real.log Zx + b * Real.log Zy := by
        rw [Real.log_rpow hZx, Real.log_rpow hZy]

/-- Cross-entropy loss is convex in the logits whenever the target weights sum to `1`. -/
theorem convexOn_crossEntropyLoss {n : ℕ} [NeZero n] (p : Fin n → ℝ) (hp : ∑ i, p i = 1) :
    ConvexOn ℝ Set.univ (crossEntropyLoss p) := by
  refine ⟨convex_univ, fun x hx y hy a b ha hb hab => ?_⟩
  have hlse := convexOn_logSumExp.2 hx hy ha hb hab
  have hlin : ∑ i : Fin n, p i * (a * x i + b * y i) =
      a * (∑ i : Fin n, p i * x i) + b * (∑ i : Fin n, p i * y i) := by
    calc ∑ i : Fin n, p i * (a * x i + b * y i)
        = ∑ i : Fin n, (a * (p i * x i) + b * (p i * y i)) :=
          Finset.sum_congr rfl fun _ _ => by ring
      _ = a * (∑ i : Fin n, p i * x i) + b * (∑ i : Fin n, p i * y i) := by
          rw [Finset.sum_add_distrib, ← Finset.mul_sum, ← Finset.mul_sum]
  simp only [crossEntropyLoss_eq_logSumExp_sub hp, smul_eq_mul, Pi.add_apply, Pi.smul_apply] at *
  linarith

/-! ## Exact closed-form Fréchet gradients and SGD -/

/-- The Fréchet derivative of `logSumExp` at `z` is the linear functional weighted by
`softmax z`. -/
theorem hasFDerivAt_logSumExp {n : ℕ} [NeZero n] (z : Fin n → ℝ) :
    HasFDerivAt (fun x : Fin n → ℝ => logSumExp x Finset.univ)
      (∑ i : Fin n, softmax z i •
        (ContinuousLinearMap.proj (R := ℝ) i : (Fin n → ℝ) →L[ℝ] ℝ)) z := by
  have hsum : HasFDerivAt (fun x : Fin n → ℝ => ∑ i : Fin n, Real.exp (x i))
      (∑ i : Fin n, Real.exp (z i) •
        (ContinuousLinearMap.proj (R := ℝ) i : (Fin n → ℝ) →L[ℝ] ℝ)) z := by
    refine HasFDerivAt.fun_sum fun i _ => ?_
    exact (Real.hasDerivAt_exp (z i)).comp_hasFDerivAt z
      (ContinuousLinearMap.proj (R := ℝ) i : (Fin n → ℝ) →L[ℝ] ℝ).hasFDerivAt
  have hlog : HasFDerivAt (fun x : Fin n → ℝ => logSumExp x Finset.univ)
      ((∑ i : Fin n, Real.exp (z i))⁻¹ •
        ∑ i : Fin n, Real.exp (z i) •
          (ContinuousLinearMap.proj (R := ℝ) i : (Fin n → ℝ) →L[ℝ] ℝ)) z :=
    (Real.hasDerivAt_log (softmax_denom_pos z 0).ne').comp_hasFDerivAt z hsum
  convert hlog using 1
  rw [Finset.smul_sum]
  refine Finset.sum_congr rfl fun i _ => ?_
  rw [smul_smul, inv_mul_eq_div]
  rfl

/-- The Fréchet derivative of cross-entropy loss with respect to the logits is
`softmax(z) - p`. -/
theorem hasFDerivAt_crossEntropyLoss {n : ℕ} [NeZero n] (p : Fin n → ℝ)
    (hp : ∑ i, p i = 1) (z : Fin n → ℝ) :
    HasFDerivAt (crossEntropyLoss p)
      (∑ i : Fin n, (softmax z i - p i) •
        (ContinuousLinearMap.proj (R := ℝ) i : (Fin n → ℝ) →L[ℝ] ℝ)) z := by
  have hfn : crossEntropyLoss p =
      fun x : Fin n → ℝ => logSumExp x Finset.univ - ∑ i : Fin n, p i * x i :=
    funext fun x => crossEntropyLoss_eq_logSumExp_sub hp x
  rw [hfn]
  have hlin : HasFDerivAt (fun x : Fin n → ℝ => ∑ i : Fin n, p i * x i)
      (∑ i : Fin n, p i • (ContinuousLinearMap.proj (R := ℝ) i : (Fin n → ℝ) →L[ℝ] ℝ)) z := by
    refine HasFDerivAt.fun_sum fun i _ => ?_
    exact ((ContinuousLinearMap.proj (R := ℝ) i : (Fin n → ℝ) →L[ℝ] ℝ).hasFDerivAt).const_mul
      (p i)
  convert (hasFDerivAt_logSumExp z).sub hlin using 1
  rw [← Finset.sum_sub_distrib]
  refine Finset.sum_congr rfl fun i _ => ?_
  exact sub_smul (softmax z i) (p i) (ContinuousLinearMap.proj (R := ℝ) i : (Fin n → ℝ) →L[ℝ] ℝ)

/-- The derivative of `softplus` is the logistic sigmoid function `Real.sigmoid`. -/
theorem hasDerivAt_softplus (z : ℝ) : HasDerivAt softplus (Real.sigmoid z) z := by
  have hpos : 0 < 1 + Real.exp z := add_pos one_pos (Real.exp_pos z)
  have hinner : HasDerivAt (fun t : ℝ => 1 + Real.exp t) (Real.exp z) z := by
    simpa using (Real.hasDerivAt_exp z).const_add 1
  have hlog : HasDerivAt softplus ((1 + Real.exp z)⁻¹ * Real.exp z) z :=
    (Real.hasDerivAt_log hpos.ne').comp z hinner
  convert hlog using 1
  rw [Real.sigmoid_def]
  have h1 : Real.exp z * Real.exp (-z) = 1 := by
    rw [← Real.exp_add, add_neg_cancel, Real.exp_zero]
  have hneg : 0 < 1 + Real.exp (-z) := add_pos one_pos (Real.exp_pos (-z))
  field_simp [hpos.ne', hneg.ne']
  linarith [h1]

/-- The derivative of binary cross-entropy with logits `softplus(z) - y · z` is
`sigmoid(z) - y`. -/
theorem hasDerivAt_bceWithLogits (y z : ℝ) :
    HasDerivAt (bceWithLogits y) (Real.sigmoid z - y) z := by
  have hlin : HasDerivAt (fun t : ℝ => y * t) y z := by
    simpa using (hasDerivAt_id z).const_mul y
  exact (hasDerivAt_softplus z).sub hlin

/-- The Fréchet derivative of MSE loss with respect to the prediction vector `z`. -/
theorem hasFDerivAt_mseLoss {n : ℕ} (target z : Fin n → ℝ) :
    HasFDerivAt (fun x : Fin n → ℝ => mseLoss x target)
      (∑ i : Fin n, (2 * (z i - target i) / (n : ℝ)) •
        (ContinuousLinearMap.proj (R := ℝ) i : (Fin n → ℝ) →L[ℝ] ℝ)) z := by
  have hfn : (fun x : Fin n → ℝ => mseLoss x target) =
      fun x : Fin n → ℝ => (n : ℝ)⁻¹ * ∑ i : Fin n, (x i - target i) ^ 2 := by
    funext x
    unfold mseLoss
    rw [div_eq_inv_mul]
  rw [hfn]
  have hsum : HasFDerivAt (fun x : Fin n → ℝ => ∑ i : Fin n, (x i - target i) ^ 2)
      (∑ i : Fin n, (2 * (z i - target i)) •
        (ContinuousLinearMap.proj (R := ℝ) i : (Fin n → ℝ) →L[ℝ] ℝ)) z := by
    refine HasFDerivAt.fun_sum fun i _ => ?_
    have hsub : HasFDerivAt (fun x : Fin n → ℝ => x i - target i)
        (ContinuousLinearMap.proj (R := ℝ) i : (Fin n → ℝ) →L[ℝ] ℝ) z :=
      (ContinuousLinearMap.proj (R := ℝ) i : (Fin n → ℝ) →L[ℝ] ℝ).hasFDerivAt.sub_const
        (target i)
    convert hsub.pow 2 using 1
    ext v
    simp
  convert hsum.const_mul (n : ℝ)⁻¹ using 1
  rw [Finset.smul_sum]
  refine Finset.sum_congr rfl fun i _ => ?_
  rw [smul_smul, inv_mul_eq_div]

/-- One step of stochastic gradient descent with learning rate `η` and gradient `g`. -/
def sgdStep {n : ℕ} (η : ℝ) (θ g : Fin n → ℝ) : Fin n → ℝ :=
  fun i => θ i - η * g i

/-- Exact one-step contraction identity for gradient descent on MSE loss. -/
theorem mseLoss_sgdStep {n : ℕ} (η : ℝ) (θ target : Fin n → ℝ) :
    mseLoss (sgdStep η θ (fun i => 2 * (θ i - target i) / (n : ℝ))) target =
      (1 - 2 * η / (n : ℝ)) ^ 2 * mseLoss θ target := by
  unfold mseLoss sgdStep
  have hsum :
      ∑ i : Fin n, (θ i - η * (2 * (θ i - target i) / (n : ℝ)) - target i) ^ 2 =
        (1 - 2 * η / (n : ℝ)) ^ 2 * ∑ i : Fin n, (θ i - target i) ^ 2 := by
    rw [Finset.mul_sum]
    exact Finset.sum_congr rfl fun _ _ => by ring
  rw [hsum, mul_div_assoc]

/-- One step of gradient descent on MSE loss with step size `0 ≤ η ≤ n` never increases the
loss. -/
theorem mseLoss_sgdStep_le {n : ℕ} {η : ℝ} (hη₀ : 0 ≤ η) (hηn : η ≤ (n : ℝ))
    (θ target : Fin n → ℝ) :
    mseLoss (sgdStep η θ (fun i => 2 * (θ i - target i) / (n : ℝ))) target ≤
      mseLoss θ target := by
  rw [mseLoss_sgdStep]
  have hsq : (1 - 2 * η / (n : ℝ)) ^ 2 ≤ 1 := by
    rcases Nat.eq_zero_or_pos n with rfl | hn
    · simp
    · have hn' : (0 : ℝ) < (n : ℝ) := Nat.cast_pos.mpr hn
      have h0 : 0 ≤ η / (n : ℝ) := div_nonneg hη₀ hn'.le
      have h1 : η / (n : ℝ) ≤ 1 := (div_le_one hn').mpr hηn
      have h2 : 2 * η / (n : ℝ) = 2 * (η / (n : ℝ)) := mul_div_assoc 2 η (n : ℝ)
      rw [h2]
      nlinarith
  nlinarith [mseLoss_nonneg θ target]

end NN
end RigorousNN
