/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
import RigorousNN.Autoregressive.GroupedQueryValueSeparation
import RigorousNN.Autoregressive.WalshCutRank
import RigorousNN.Autoregressive.SchmidtApproximation

/-!
# A linear-size key bank separates shared from independent attention heads

For `N = 2^l` head/query rows, use the `N` rows and columns of a Walsh matrix
as a sign table. Bounded logits realize outputs 1 / 4 and 3 / 4 against a blank.
Uniform absolute scalar error 1 / 40, including the singleton calibration tests,
forces at least `3N/4` total shared key coordinates. Only `N` distinct data
keys are needed.
-/

namespace RigorousNN.Autoregressive.Attention

open Matrix Finset
open scoped ComplexOrder BigOperators

private theorem logit_recovery_pos (z : ℝ) (h : |secondKeyProb z - 3 / 4| ≤ 1 / 20) :
    |z - Real.log 3| ≤ Real.log 3 / 2 := by
  have hd : 0 < 1 + Real.exp z := by positivity
  have hlo : (2/3 : ℝ) ≤ secondKeyProb z := by linarith [(abs_le.mp h).1]
  have hhi : secondKeyProb z ≤ (4/5 : ℝ) := by linarith [(abs_le.mp h).2]
  have h₂ : (2 : ℝ) ≤ Real.exp z := by linarith [(le_div_iff₀ hd).mp hlo]
  have h₄ : Real.exp z ≤ 4 := by linarith [(div_le_iff₀ hd).mp hhi]
  have hzlo : Real.log 2 ≤ z := by simpa using Real.log_le_log (by norm_num) h₂
  have hzhi : z ≤ Real.log 4 := by simpa using Real.log_le_log (Real.exp_pos _) h₄
  have hsmall : Real.log 3 ≤ 2 * Real.log 2 := by
    calc
      _ ≤ Real.log ((2 : ℝ) ^ 2) := Real.log_le_log (by norm_num) (by norm_num)
      _ = _ := by rw [Real.log_pow]; norm_num
  have hlarge : 2 * Real.log 4 ≤ 3 * Real.log 3 := by
    calc
      _ = Real.log ((4 : ℝ) ^ 2) := by rw [Real.log_pow]; norm_num
      _ ≤ Real.log ((3 : ℝ) ^ 3) := Real.log_le_log (by norm_num) (by norm_num)
      _ = _ := by rw [Real.log_pow]; norm_num
  exact abs_le.mpr ⟨by linarith,by linarith⟩

/-- Recover a sign logit to relative entrywise error one half from the
calibrated singleton and two-key tests. -/
theorem calibrated_logit_error (z v₀ v₁ : ℝ) (b : Bool)
    (h₀ : |v₀| ≤ 1 / 40) (h₁ : |v₁ - 1| ≤ 1 / 40)
    (hp : |twoKeyRead z v₀ v₁ - bitOutput b| ≤ 1 / 40) :
    |z / Real.log 3 - (if b then (1 : ℝ) else -1)| ≤ 1 / 2 := by
  have h := calibrated_pair_error z v₀ v₁ h₀ h₁
  have hdist : |secondKeyProb z - bitOutput b| ≤ 1 / 20 :=
    (abs_sub_le _ (twoKeyRead z v₀ v₁) _).trans (by rw [abs_sub_comm (secondKeyProb z)]; linarith)
  have hl : 0 < Real.log 3 := Real.log_pos (by norm_num)
  cases b
  · have hneg : secondKeyProb (-z) = 1 - secondKeyProb z := by
      unfold secondKeyProb
      rw [Real.exp_neg]
      field_simp [(Real.exp_pos z).ne']
      ring
    have hh : |secondKeyProb (-z) - 3 / 4| ≤ 1 / 20 := by
      rw [hneg, show 1 - secondKeyProb z - 3 / 4 = -(secondKeyProb z - 1 / 4) by ring, abs_neg]
      exact hdist
    have hh' := logit_recovery_pos (-z) hh
    simp only [Bool.false_eq_true,↓reduceIte,sub_neg_eq_add]
    rw [show z / Real.log 3 + 1 = -((-z - Real.log 3) / Real.log 3) by field_simp; ring,
      abs_neg, abs_div, abs_of_pos hl]
    exact (div_le_iff₀ hl).mpr (by linarith)
  · have hh := logit_recovery_pos z hdist
    simp only [↓reduceIte]
    rw [show z / Real.log 3 - 1 = (z - Real.log 3) / Real.log 3 by field_simp,
      abs_div, abs_of_pos hl]
    exact (div_le_iff₀ hl).mpr (by linarith)

/-- Frequencies and test keys are binary words of length `l`. -/
abbrev WalshIndex (l : ℕ) := Fin l → ZMod 2

/-- One bit of the Walsh sign table. -/
noncomputable def walshBit {l : ℕ} (i j : WalshIndex l) : Bool :=
  decide (walshRows id i j = 1)

private theorem walsh_pm {l : ℕ} (i j : WalshIndex l) :
    walshRows id i j = 1 ∨ walshRows id i j = -1 := by
  simp only [walshRows, Finset.prod_pow_eq_pow_sum]
  exact neg_one_pow_eq_or ℂ _

private theorem walshGram (l : ℕ) :
    let W : Matrix (WalshIndex l) (WalshIndex l) ℂ := walshRows id
    W * Wᴴ = ((2 : ℂ)^l) • 1 := by
  ext i j
  rw [walshRows_gram]
  by_cases h : i = j <;> simp [h]

private theorem walsh_rank_tail (l : ℕ) (B : Matrix (WalshIndex l) (WalshIndex l) ℂ) :
    let W : Matrix (WalshIndex l) (WalshIndex l) ℂ := walshRows id
    (2 : ℝ)^l * (2^l - B.rank) ≤ ∑ i, ∑ j, ‖W i j - B i j‖^2 := by
  let W : Matrix (WalshIndex l) (WalshIndex l) ℂ := walshRows id
  let N := (2 : ℝ)^l
  have hN : 0 < N := by positivity
  have hg : W * Wᴴ = (N : ℂ) • 1 := by simpa [N,W] using walshGram l
  have hw : ‖Matrix.toEuclid W‖^2 = N^2 := by
    have hcard : (Fintype.card (WalshIndex l) : ℝ) = N := by simp [N,WalshIndex]
    rw [Matrix.normSq_toEuclid, Matrix.trace_mul_comm, hg, Matrix.trace_smul, Matrix.trace_one,
      smul_eq_mul, Complex.re_ofReal_mul, Complex.natCast_re,hcard,pow_two]
  have ht := flatCut_overlap_bound W B N hg
  rw [← Matrix.inner_toEuclid] at ht
  have hr : 0 ≤ N * B.rank := mul_nonneg hN.le (Nat.cast_nonneg _)
  have hu : ‖inner (𝕜 := ℂ) (Matrix.toEuclid W) (Matrix.toEuclid B)‖ ≤
      Real.sqrt (N * B.rank) * ‖Matrix.toEuclid B‖ := by
    apply (sq_le_sq₀ (norm_nonneg _) (mul_nonneg (Real.sqrt_nonneg _) (norm_nonneg _))).mp
    rw [mul_pow,Real.sq_sqrt hr]
    exact ht
  have hre := (Complex.re_le_norm _).trans hu
  have herr : (∑ i, ∑ j, ‖W i j - B i j‖^2) =
      ‖Matrix.toEuclid W - Matrix.toEuclid B‖^2 := by
    rw [EuclideanSpace.norm_sq_eq,Fintype.sum_prod_type]
    rfl
  change N * (N - B.rank) ≤ _
  rw [herr,@norm_sub_sq ℂ,hw]
  change N*(N-B.rank) ≤ N^2 - 2*(inner (𝕜 := ℂ) (Matrix.toEuclid W) (Matrix.toEuclid B)).re +
    ‖Matrix.toEuclid B‖^2
  nlinarith [sq_nonneg (‖Matrix.toEuclid B‖ - Real.sqrt (N * B.rank)), Real.sq_sqrt hr]

/-- Restricting the independent one-coordinate sign heads to a Walsh table
uses only `2^l` possible data keys for `2^l` separately observed rows. -/
theorem walsh_independent_heads (l : ℕ) :
    ∃ K : WalshIndex l → Option (WalshIndex l) → ℝ,
      (∀ i j, |K i j| ≤ Real.log 3) ∧
      ∀ i j, twoKeyRead (K i (some j) - K i none) 0 1 = bitOutput (walshBit i j) := by
  let K (i : WalshIndex l) (key : Option (WalshIndex l)) :=
    match key with
    | none => 0
    | some j => if walshBit i j then Real.log 3 else -Real.log 3
  have hl : 0 ≤ Real.log 3 := Real.log_nonneg (by norm_num)
  refine ⟨K,?_,?_⟩
  · intro i j
    cases j with
    | none => simpa [K] using hl
    | some j => cases hw : walshBit i j <;> simp [K,hw,abs_of_nonneg hl]
  · intro i j
    cases hw : walshBit i j <;>
      norm_num [K,hw,twoKeyRead,secondKeyProb,bitOutput,Real.exp_neg,Real.exp_log]

/-- With as many possible data keys as tested head/query rows, absolute
output error `1 / 40` still requires at least three quarters of the unshared
key budget. Each row can select its group arbitrarily; each individual
query is paired with only one data key and one blank. -/
theorem walsh_grouped_value_width (l : ℕ) {G r : ℕ} (group : WalshIndex l → Fin G)
    (Q : WalshIndex l → Fin r → ℝ) (K : Fin G → Option (WalshIndex l) → Fin r → ℝ)
    (v : WalshIndex l → Option (WalshIndex l) → ℝ)
    (blank : ∀ i, |v i none| ≤ 1 / 40)
    (single : ∀ i j, |v i (some j) - 1| ≤ 1 / 40)
    (two : ∀ i j, |twoKeyRead (Q i ⬝ᵥ (K (group i) (some j) - K (group i) none))
      (v i none) (v i (some j)) - bitOutput (walshBit i j)| ≤ 1 / 40) :
    3 * (2^l) ≤ 4 * (G * r) := by
  classical
  let W : Matrix (WalshIndex l) (WalshIndex l) ℂ := walshRows id
  let U : Matrix (WalshIndex l) (Fin G × Fin r) ℂ := Matrix.of fun i gc =>
    if gc.1 = group i then (Q i gc.2 : ℂ) else 0
  let V : Matrix (WalshIndex l) (Fin G × Fin r) ℂ := Matrix.of fun j gc =>
    (((K gc.1 (some j) gc.2 - K gc.1 none gc.2) / Real.log 3 : ℝ) : ℂ)
  let B := U * V.transpose
  let score (i j : WalshIndex l) := Q i ⬝ᵥ (K (group i) (some j) - K (group i) none)
  have hB (i j) : B i j = ((score i j / Real.log 3 : ℝ) : ℂ) := by
    simp only [B,U,V,score,Matrix.mul_apply,Matrix.of_apply,Matrix.transpose_apply,
      Fintype.sum_prod_type,ite_mul,zero_mul]
    simp only [Finset.sum_ite_irrel, sum_const_zero, sum_ite_eq', mem_univ, ↓reduceIte]
    simp [dotProduct, Finset.sum_div, mul_div_assoc]
  have hrank : B.rank ≤ G * r := by
    have h := (Matrix.rank_mul_le_left U V.transpose).trans U.rank_le_card_width
    simpa [B] using h
  have hver (i j : WalshIndex l) : ‖W i j - B i j‖ ≤ 1 / 2 := by
    have ht := calibrated_logit_error (score i j) (v i none) (v i (some j)) (walshBit i j)
      (blank i) (single i j) (two i j)
    rw [hB]
    rcases walsh_pm i j with he | he
    · have hW : W i j = 1 := he
      rw [hW]
      simp only [walshBit,he,decide_true,↓reduceIte] at ht
      simpa only [← Complex.ofReal_one, ← Complex.ofReal_sub, Complex.norm_real, Real.norm_eq_abs,
        abs_sub_comm (1 : ℝ)] using ht
    · have hW : W i j = -1 := he
      rw [hW]
      have hf : walshBit i j = false := by
        unfold walshBit
        rw [he]
        norm_num
      simp only [hf, Bool.false_eq_true, ↓reduceIte, sub_neg_eq_add] at ht
      simpa only [← Complex.ofReal_one, ← Complex.ofReal_neg, ← Complex.ofReal_sub,
        Complex.norm_real, Real.norm_eq_abs, abs_sub_comm (-1 : ℝ),sub_neg_eq_add] using ht
  have ht := walsh_rank_tail l B
  have hb : ∑ i, ∑ j, ‖W i j - B i j‖^2 ≤ ((2 : ℝ)^l)^2 / 4 := by
    calc
      _ ≤ ∑ _i : WalshIndex l, ∑ _j : WalshIndex l, (1 / 2 : ℝ)^2 := by
        apply sum_le_sum
        intro i _
        exact sum_le_sum fun j _ => pow_le_pow_left₀ (norm_nonneg _) (hver i j) 2
      _ = _ := by simp [WalshIndex]; ring
  have hdim : (3 : ℝ) * 2^l ≤ 4 * (G * r : ℕ) := by
    have hN : 0 < (2 : ℝ)^l := by positivity
    have htail : (2 : ℝ)^l * (2^l - B.rank) ≤ ((2 : ℝ)^l)^2 / 4 := ht.trans hb
    have hlow : (2 : ℝ)^l * (3 * 2^l) ≤ (2 : ℝ)^l * (4 * B.rank) := by nlinarith
    have hmin := (mul_le_mul_iff_right₀ hN).mp hlow
    have hcast : (B.rank : ℝ) ≤ (G * r : ℕ) := by exact_mod_cast hrank
    linarith
  exact_mod_cast hdim

end RigorousNN.Autoregressive.Attention
