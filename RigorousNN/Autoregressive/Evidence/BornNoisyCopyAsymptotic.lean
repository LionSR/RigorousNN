/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
import RigorousNN.Autoregressive.Evidence.BornNoisyCopy

/-!
# Exponential Born bond for independent noisy softmax outputs

Fix the independent bit-flip probability strictly below one half. A Hamming
radius strictly between the flip rate and one half recovers almost all target
mass, while its fraction of the Boolean cube tends to zero exponentially.
The finite Hamming-list converse therefore forces exponential bond growth at
any fixed average total-variation tolerance below one.
-/

namespace RigorousNN.Autoregressive.BornCopy

open Finset Retrieval Filter Matrix Set
open scoped BigOperators Topology Matrix

private theorem weight_generating {n : ℕ} (a b t : ℝ) (x : Fin n → Bool) :
    (∑ y : Fin n → Bool, t ^ (errorMask y x).card *
      ∏ i, if y i ≠ x i then a else b) = (t * a + b) ^ n := by
  classical
  have power (y : Fin n → Bool) : t ^ (errorMask y x).card =
      ∏ i, if y i ≠ x i then t else 1 := by
    rw [← Finset.prod_filter]
    simp [errorMask]
  have localFactor (v w : Bool) :
      (if v ≠ w then t else 1) * (if v ≠ w then a else b) =
        if v ≠ w then t * a else b := by split_ifs <;> simp
  simp_rw [power, ← Finset.prod_mul_distrib, localFactor]
  rw [← Fintype.prod_sum (fun i (v : Bool) => if v ≠ x i then t * a else b)]
  have bit (w : Bool) : (∑ v : Bool, if v ≠ w then t * a else b) = t * a + b := by
    cases w <;> simp [add_comm]
  simp only [bit, prod_const, card_univ, Fintype.card_fin]

private theorem noisyCopy_generating {n : ℕ} (e t : ℝ) (x : Fin n → Bool) :
    (∑ y, t ^ (errorMask y x).card * noisyCopy e y x) = (t * e + (1 - e)) ^ n :=
  weight_generating e (1 - e) t x

/-- A finite Chernoff bound on the Hamming-list failure probability. Each
choice `t ≥ 1` supplies a valid upper bound on the missing mass. -/
private theorem noisyCopy_ball_mass_lower {n : ℕ} {e t : ℝ} (he : 0 ≤ e) (he' : e ≤ 1)
    (ht : 1 ≤ t) (x : Fin n → Bool) (r : ℕ) :
    1 - (t * e + (1 - e)) ^ n / t ^ (r + 1) ≤ ∑ y ∈ hammingBall x r, noisyCopy e y x := by
  classical
  let B := hammingBall x r
  have pos : 0 < t := zero_lt_one.trans_le ht
  have hp (y : Fin n → Bool) : 0 ≤ noisyCopy e y x := by
    apply prod_nonneg
    intro i _
    split <;> linarith
  have bound : t ^ (r + 1) * (∑ y ∈ Bᶜ, noisyCopy e y x) ≤ (t * e + (1 - e)) ^ n := by
    rw [← noisyCopy_generating e t x, mul_sum]
    apply le_trans (b := ∑ y ∈ Bᶜ, t ^ (errorMask y x).card * noisyCopy e y x)
    · apply sum_le_sum
      intro y hy
      apply mul_le_mul_of_nonneg_right _ (hp y)
      apply pow_le_pow_right₀ ht
      simpa [B, hammingBall] using hy
    · exact sum_le_sum_of_subset_of_nonneg (subset_univ _) fun y _ _ =>
        mul_nonneg (pow_nonneg pos.le _) (hp y)
  have total : ∑ y, noisyCopy e y x = 1 := by
    simpa using noisyCopy_generating e 1 x
  have decomp := sum_add_sum_compl B (fun y => noisyCopy e y x)
  rw [total] at decomp
  have tail : (∑ y ∈ Bᶜ, noisyCopy e y x) ≤ (t * e + (1 - e)) ^ n / t ^ (r + 1) :=
    (le_div_iff₀ (pow_pos pos _)).mpr (by rwa [mul_comm])
  change _ ≤ ∑ y ∈ B, noisyCopy e y x
  linarith

/-- Exponential upper bound for the Hamming list size. Adjusting `u` permits
constant relative radii to have exponentially small relative volume. -/
private theorem hammingBall_volume_weighted {n r : ℕ} {u : ℝ} (hu : 0 ≤ u) (hu' : u ≤ 1) :
    (ballVolume n r : ℝ) * u ^ r ≤ (u + 1) ^ n := by
  classical
  let x : Fin n → Bool := fun _ => false
  let B := hammingBall x r
  have hcard : B.card = ballVolume n r := hammingBall_card x r
  have gen : (∑ y, u ^ (errorMask y x).card) = (u + 1) ^ n := by
    simpa using weight_generating 1 1 u x
  calc
    _ = ∑ _y ∈ B, u ^ r := by simp [hcard, nsmul_eq_mul]
    _ ≤ ∑ y ∈ B, u ^ (errorMask y x).card := by
      apply sum_le_sum
      intro y hy
      exact pow_le_pow_of_le_one hu hu' (by simpa [B, hammingBall] using hy)
    _ ≤ ∑ y, u ^ (errorMask y x).card := sum_le_sum_of_subset_of_nonneg (subset_univ _)
      (fun _ _ _ => pow_nonneg hu _)
    _ = _ := gen

private theorem derivative_straddles_zero {f : ℝ → ℝ} {a : ℝ}
    (hf : HasDerivAt f a 1) (ha : 0 < a) (h0 : f 1 = 0) :
    (∃ t : ℝ, 1 < t ∧ 0 < f t) ∧ (∃ u : ℝ, 0 < u ∧ u < 1 ∧ f u < 0) := by
  obtain ⟨left, right⟩ := hasDerivAt_iff_tendsto_slope_left_right.mp hf
  constructor
  · have h : ∀ᶠ t in 𝓝[>] (1 : ℝ), 1 < t ∧ 0 < f t := by
      filter_upwards [self_mem_nhdsWithin, right.eventually (eventually_gt_nhds ha)] with t ht hs
      exact ⟨ht, pos_of_slope_pos ht hs h0⟩
    exact h.exists
  · have pos : ∀ᶠ u in 𝓝[<] (1 : ℝ), 0 < u :=
      (eventually_gt_nhds zero_lt_one).filter_mono nhdsWithin_le_nhds
    have h : ∀ᶠ u in 𝓝[<] (1 : ℝ), 0 < u ∧ u < 1 ∧ f u < 0 := by
      filter_upwards [pos, self_mem_nhdsWithin, left.eventually (eventually_gt_nhds ha)]
        with u hu hl hs
      exact ⟨hu, hl, neg_of_slope_pos hl hs h0⟩
    exact h.exists

/-- Whenever the error rate is below the chosen relative radius and that
radius is below one half, the tail and relative list volume both have strictly
decaying geometric bounds along repeated blocks of length `m` and radius `r`. -/
private theorem noisyCopy_geometric_parameters {m r : ℕ} {e : ℝ}
    (he : (m : ℝ) * e < r) (hr : 2 * r < m) :
    ∃ t u : ℝ, 1 < t ∧ 0 < u ∧ u < 1 ∧
      (t * e + (1 - e)) ^ m < t ^ r ∧ (u + 1) ^ m < (2 : ℝ) ^ m * u ^ r := by
  have first : HasDerivAt (fun t : ℝ => t ^ r - (t * e + (1 - e)) ^ m) (r - m * e) 1 := by
    simpa [Pi.sub_def] using (hasDerivAt_pow r (1 : ℝ)).sub
      ((((hasDerivAt_id (1 : ℝ)).mul_const e).add_const (1 - e)).fun_pow m)
  obtain ⟨t, ht, htbound⟩ :=
    (derivative_straddles_zero first (sub_pos.mpr he) (by simp)).1
  have second : HasDerivAt (fun u : ℝ => (u + 1) ^ m - (2 : ℝ) ^ m * u ^ r)
      (m * 2 ^ (m - 1) - (2 : ℝ) ^ m * r) 1 := by
    simpa [Pi.sub_def, one_add_one_eq_two] using
      (((hasDerivAt_id (1 : ℝ)).add_const 1).fun_pow m).sub
        ((hasDerivAt_pow r (1 : ℝ)).const_mul ((2 : ℝ) ^ m))
  have hd : 0 < (m : ℝ) * 2 ^ (m - 1) - (2 : ℝ) ^ m * r := by
    have pos : 0 < (m : ℝ) - 2 * r := sub_pos.mpr (by exact_mod_cast hr)
    have hm : m ≠ 0 := by omega
    obtain ⟨k, rfl⟩ := Nat.exists_eq_succ_of_ne_zero hm
    simp only [Nat.succ_sub_one] at *
    rw [pow_succ]
    nlinarith [mul_pos pos (pow_pos (by norm_num : (0 : ℝ) < 2) k)]
  obtain ⟨u, hu, hu', hubound⟩ :=
    (derivative_straddles_zero second hd (by norm_num)).2
  exact ⟨t, u, ht, hu, hu', sub_pos.mp htbound, sub_neg.mp hubound⟩

/-- Every binary channel more accurate than a fair coin admits an integer slope
strictly between its bit error rate and one half. -/
private theorem exists_noisyCopy_block {e : ℝ} (he : e < 1 / 2) :
    ∃ m r : ℕ, (m : ℝ) * e < r ∧ 2 * r < m := by
  obtain ⟨r, hr⟩ := exists_nat_gt (2 * e / (1 - 2 * e))
  have positive : 0 < 1 - 2 * e := by linarith
  have h := (div_lt_iff₀ positive).mp hr
  refine ⟨2 * (r + 1), r, ?_, by omega⟩
  push_cast
  linarith

/-- All sufficiently long binary messages require exponential bond, for every
fixed crossover rate below one half and every fixed TV tolerance below one. -/
private theorem noisyCopy_all_lengths_exponential {e ε : ℝ} (he₀ : 0 ≤ e) (he : e < 1 / 2)
    (hε : ε < 1) (D : ℕ → ℕ)
    (budget : ∀ n R : ℕ, (2 : ℝ) ^ n *
      ((∑ k ∈ range (R + 1), (n.choose k : ℝ) * (e ^ k * (1 - e) ^ (n - k))) - ε)
      ≤ (ballVolume n R : ℝ) * D n) :
    ∃ b C : ℝ, 1 < b ∧ 0 < C ∧ ∀ᶠ n : ℕ in atTop, C * b ^ n ≤ D n := by
  obtain ⟨m, r, hme, hr⟩ := exists_noisyCopy_block he
  obtain ⟨t, u, ht, hu, hu', htBound, huBound⟩ := noisyCopy_geometric_parameters hme hr
  have hm : 0 < m := by omega
  have ht₀ : 0 < t := zero_lt_one.trans ht
  have hu₁ : 0 < u + 1 := by linarith
  let v := t * e + (1 - e)
  have hv : 1 ≤ v := by dsimp [v]; nlinarith [mul_nonneg (sub_nonneg.mpr ht.le) he₀]
  have hv₀ : 0 < v := zero_lt_one.trans_le hv
  let a := v ^ m / t ^ r
  have ha₀ : 0 ≤ a := div_nonneg (pow_nonneg hv₀.le _) (pow_pos ht₀ _).le
  have ha₁ : a < 1 := (div_lt_one (pow_pos ht₀ _)).mpr htBound
  let c := ((2 : ℝ) ^ m * u ^ r) / (u + 1) ^ m
  have hc : 1 < c := (one_lt_div (pow_pos hu₁ _)).mpr huBound
  let b := c ^ ((m : ℝ)⁻¹ : ℝ)
  have hb : 1 < b := Real.one_lt_rpow hc (inv_pos.mpr (by exact_mod_cast hm))
  have hbm : b ^ m = c := Real.rpow_inv_natCast_pow (zero_lt_one.trans hc).le hm.ne'
  let w := (1 - ε) / 2
  have hw : 0 < w := by dsimp [w]; linarith
  refine ⟨b, w / c, hb, div_pos hw (zero_lt_one.trans hc), ?_⟩
  have hsmall : ∀ᶠ n : ℕ in atTop, a ^ (n / m) < w / v ^ m :=
    ((tendsto_pow_atTop_nhds_zero_of_lt_one ha₀ ha₁).comp
      (Nat.tendsto_div_const_atTop hm.ne')).eventually
        (eventually_lt_nhds (div_pos hw (pow_pos hv₀ _)))
  filter_upwards [hsmall] with n hn
  let j := n / m
  let q := n % m
  have hq : q < m := Nat.mod_lt _ hm
  have hnq : m * j + q = n := Nat.div_add_mod _ _
  have hTail : v ^ n / t ^ (r * j + 1) ≤ a ^ j * v ^ m := by
    calc
      _ ≤ v ^ n / t ^ (r * j) := div_le_div_of_nonneg_left (pow_nonneg hv₀.le _)
        (pow_pos ht₀ _) (pow_le_pow_right₀ ht.le (by omega))
      _ = a ^ j * v ^ q := by
        rw [← hnq, pow_add]
        simp only [a, div_pow, ← pow_mul]
        ring
      _ ≤ _ := mul_le_mul_of_nonneg_left (pow_le_pow_right₀ hv hq.le) (pow_nonneg ha₀ _)
  have near := noisyCopy_ball_mass_lower he₀ (by linarith) ht.le (fun _ : Fin n => false) (r * j)
  rw [noisyCopy_ball_mass] at near
  have hsmall' : a ^ j * v ^ m < w := (lt_div_iff₀ (pow_pos hv₀ _)).mp hn
  have good : w ≤
      (∑ k ∈ range (r * j + 1), (n.choose k : ℝ) * (e ^ k * (1 - e) ^ (n - k))) - ε := by
    change 1 - v ^ n / t ^ (r * j + 1) ≤ _ at near
    dsimp [w] at *
    linarith
  have bound := (mul_le_mul_of_nonneg_left good (by positivity)).trans (budget n (r * j))
  have volumeBound := hammingBall_volume_weighted (n := n) (r := r * j) hu.le hu'.le
  have core : w * ((2 : ℝ) ^ n * u ^ (r * j)) / (u + 1) ^ n ≤ D n := by
    apply (div_le_iff₀ (pow_pos hu₁ _)).mpr
    calc
      _ = ((2 : ℝ) ^ n * w) * u ^ (r * j) := by ring
      _ ≤ ((ballVolume n (r * j) : ℝ) * D n) * u ^ (r * j) :=
        mul_le_mul_of_nonneg_right bound (pow_pos hu _).le
      _ = ((ballVolume n (r * j) : ℝ) * u ^ (r * j)) * D n := by ring
      _ ≤ (u + 1) ^ n * D n := mul_le_mul_of_nonneg_right volumeBound (Nat.cast_nonneg _)
      _ = _ := mul_comm ..
  have hratio : 1 ≤ (2 : ℝ) ^ q / (u + 1) ^ q := by
    apply (one_le_div (pow_pos hu₁ _)).mpr
    exact pow_le_pow_left₀ hu₁.le (by linarith) _
  have factor : w * ((2 : ℝ) ^ n * u ^ (r * j)) / (u + 1) ^ n =
      (w * c ^ j) * ((2 : ℝ) ^ q / (u + 1) ^ q) := by
    rw [← hnq]
    simp only [c, pow_add, div_pow, mul_pow, ← pow_mul]
    ring
  rw [factor] at core
  have coarse : w * c ^ j ≤ D n := (le_mul_of_one_le_right (mul_nonneg hw.le
    (pow_nonneg (zero_lt_one.trans hc).le _)) hratio).trans core
  have words : b ^ n ≤ c ^ (j + 1) := by
    rw [← hbm, ← pow_mul]
    exact pow_le_pow_right₀ hb.le (by rw [Nat.mul_add, Nat.mul_one]; omega)
  calc
    (w / c) * b ^ n ≤ (w / c) * c ^ (j + 1) := mul_le_mul_of_nonneg_left words
      (div_nonneg hw.le (zero_lt_one.trans hc).le)
    _ = w * c ^ j := by rw [pow_succ]; field_simp
    _ ≤ _ := coarse

/-- A family of Born tensor trains approximating the same finite-logit noisy-copy
channel at every length needs exponentially growing bond dimension at all
sufficiently large lengths. The input encoder, physical cut, bond dimension and
stochastic decoder may all change with length. The total-variation error is
averaged over the uniform messages. The scalar query and key are provided by
`noisyCopy_rankOne_softmax`. -/
theorem openMPS_noisyCopy_exponential_bond {e ε : ℝ} (he₀ : 0 < e) (he : e < 1 / 2)
    (hε : ε < 1) (sites bond cut : ℕ → ℕ) (mps : ∀ n, OpenMPS (sites n) (bond n))
    (encode : ∀ n, (Fin n → Bool) → (↥(prefixCut (sites n) (cut n)) → Fin 2))
    (K : ∀ n, (Fin n → Bool) → (↥((prefixCut (sites n) (cut n))ᶜ) → Fin 2) → ℝ)
    (hK : ∀ n y z, 0 ≤ K n y z) (hKs : ∀ n z, ∑ y, K n y z = 1)
    (hpos : ∀ n x, 0 < ∑ z,
      ‖(RBM.bipartitionMatrix (prefixCut (sites n) (cut n)) (mps n).eval)ᵀ z (encode n x)‖ ^ 2)
    (hTV : ∀ n, (∑ x, (∑ y, |noisyCopy e y x -
      observedCut (mps n) (cut n) (encode n) (K n) y x|) / 2) ≤ (2 : ℝ) ^ n * ε) :
    ∃ b C : ℝ, 1 < b ∧ 0 < C ∧ ∀ᶠ n : ℕ in atTop, C * b ^ n ≤ bond n := by
  apply noisyCopy_all_lengths_exponential he₀.le he hε
  intro n r
  exact noisyCopy_bond_lower (mps n) (cut n) r (encode n) (K n) (hK n) (hKs n) (hpos n)
    e ε he₀.le (by linarith) (hTV n)

end RigorousNN.Autoregressive.BornCopy
