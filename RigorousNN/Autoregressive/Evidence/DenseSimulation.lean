/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
import RigorousNN.Autoregressive.Evidence.Dense
import RigorousNN.Autoregressive.Evidence.Protocol

/-!
# Simulating a native linear attention head by adaptive binary reads

Each of the first `n` tokens carries a public position key and one data bit.
The final token supplies a new mask. One dense linear head and a width-two
ReLU network of depth `Nat.log 2 n + 1` produce a binary scalar. The head has
key dimension `n`.

A simulator may precompute an arbitrary finite state and an arbitrary table
of binary cells from the data. Once the mask arrives, it may adaptively read
at most `r` of those cells. Its real-valued leaves are unrestricted. Theorems
below bound the fraction of inputs on which it approximates the actual scalar
to within half a unit, and the resources required to do so on every input.
-/

namespace RigorousNN.Autoregressive.Evidence

open RigorousNN.Autoregressive.Attention RigorousNN.Autoregressive.ParallelIteration
open scoped Matrix ComplexOrder

/-- Apply an output function after an adaptive protocol has completed its reads. -/
def ReadTree.mapOutput {I A B : Type*} (f : A → B) {r : ℕ} : ReadTree I A r → ReadTree I B r
  | .leaf value => .leaf (f value)
  | .probe i lo hi => .probe i (lo.mapOutput f) (hi.mapOutput f)

@[simp] theorem ReadTree.run_mapOutput {I A B : Type*} (f : A → B) {r : ℕ}
    (tree : ReadTree I A r) (bits : I → Bool) :
    (tree.mapOutput f).run bits = f (tree.run bits) := by
  induction tree with
  | leaf => rfl
  | probe i lo hi hlo hhi =>
    cases h : bits i <;> simp [ReadTree.mapOutput, ReadTree.run, h, hlo, hhi]

private theorem predict_mapOutput {X J S I A B : Type*} {r : ℕ} (f : A → B)
    (encode : X → S) (cells : X → I → Bool) (decode : S → J → ReadTree I A r) :
    predict encode cells (fun s q => (decode s q).mapOutput f) =
      fun x q => f (predict encode cells decode x q) := by
  funext x q
  simp [predict]

/-- A Gram bound controls how much squared Frobenius energy an arbitrary low-rank
matrix can capture. The candidate may have any scale. -/
theorem squaredResidual_ge_of_gram {X J : Type*} [Fintype X] [Fintype J] [DecidableEq X]
    (T B : Matrix X J ℂ) (γ : ℝ) (hγ : 0 ≤ γ)
    (hgram : ((γ : ℂ) • 1 - T * Tᴴ).PosSemidef) :
    ‖Matrix.toEuclid T‖ ^ 2 - γ * B.rank ≤ ∑ x, ∑ q, ‖T x q - B x q‖ ^ 2 := by
  have h := cut_overlap_bound_of_gram_le T B γ hgram
  rw [← Matrix.inner_toEuclid] at h
  have hdim : 0 ≤ γ * B.rank := mul_nonneg hγ (Nat.cast_nonneg _)
  have hcross : ‖inner (𝕜 := ℂ) (Matrix.toEuclid T) (Matrix.toEuclid B)‖ ≤
      Real.sqrt (γ * B.rank) * ‖Matrix.toEuclid B‖ := by
    apply (sq_le_sq₀ (norm_nonneg _) (by positivity)).mp
    simpa only [mul_pow, Real.sq_sqrt hdim] using h
  have hreal := (Complex.re_le_norm _).trans hcross
  have residual : (∑ x, ∑ q, ‖T x q - B x q‖ ^ 2) =
      ‖Matrix.toEuclid T - Matrix.toEuclid B‖ ^ 2 := by
    rw [EuclideanSpace.norm_sq_eq, Fintype.sum_prod_type]
    rfl
  rw [residual, @norm_sub_sq ℂ]
  change _ ≤ ‖Matrix.toEuclid T‖ ^ 2 -
    2 * (inner (𝕜 := ℂ) (Matrix.toEuclid T) (Matrix.toEuclid B)).re + ‖Matrix.toEuclid B‖ ^ 2
  nlinarith [sq_nonneg (‖Matrix.toEuclid B‖ - Real.sqrt (γ * B.rank)), Real.sq_sqrt hdim]

namespace Dense

/-- The evaluated native head and ReLU network on binary-field input and mask. -/
noncomputable def parityActivation {n : ℕ} (x q : WalshIndex n) : ℝ :=
  (FNN.sawtoothNet (Nat.log 2 n)).eval (fun _ =>
    (projectionHead n 1).attendLinear (dataMask n) (tokens 1 (rawBit x) (rawBit q))
      (Fin.last n) 0 * (1 / 2) ^ (Nat.log 2 n + 1)) 0

/-- The selected-bit count and the Walsh character give the same parity convention. -/
private theorem character_as_count {n : ℕ} (x q : WalshIndex n) :
    walshRows id x q = (-1 : ℂ) ^ (count (fun i => rawBit q i && rawBit x i) % 2) := by
  rw [← neg_one_pow_eq_pow_mod_two]
  change (∏ i, (-1 : ℂ) ^ ((x i).val * (q i).val)) = _
  rw [Finset.prod_pow_eq_pow_sum]
  congr 1
  apply Finset.sum_congr rfl
  intro i _
  have bit (a b : Fin 2) : a.val * b.val =
      (if decide (b ≠ 0) && decide (a ≠ 0) then 1 else 0) := by decide +revert
  exact bit (x i) (q i)

/-- The actual architecture outputs one for odd selected parity and zero for even parity. -/
theorem parityActivation_eq {n : ℕ} (x q : WalshIndex n) :
    parityActivation x q = if parity x q then 1 else 0 := by
  unfold parityActivation
  rw [linear_selected_parity (Nat.lt_pow_succ_log_self (by decide : 1 < 2) n).le]
  simp only [parity, walshBit, character_as_count]
  rcases Nat.mod_two_eq_zero_or_one (count (fun i => rawBit q i && rawBit x i)) with h | h <;>
    norm_num [h]

/-- Classify a scalar at the midpoint of the two exact activations. -/
noncomputable def halfThreshold (z : ℝ) : Bool := decide ((1 / 2 : ℝ) ≤ z)

@[simp] theorem threshold_parityActivation {n : ℕ} (x q : WalshIndex n) :
    halfThreshold (parityActivation x q) = parity x q := by
  rw [parityActivation_eq]
  cases parity x q <;> norm_num [halfThreshold]

private theorem threshold_eq_of_close {n : ℕ} {x q : WalshIndex n} {z : ℝ}
    (h : |z - parityActivation x q| < 1 / 2) : halfThreshold z = parity x q := by
  rw [parityActivation_eq] at h
  obtain ⟨hl, hu⟩ := abs_lt.mp h
  cases hb : parity x q <;> simp [hb] at hl hu
  · simpa [halfThreshold] using hu
  · simp only [halfThreshold, decide_eq_true_eq]
    linarith

/-- Uniform threshold-agreement bound for simulating the native network. -/
theorem threshold_simulation_bound {n r : ℕ} {S I : Type*} [Fintype S] [Fintype I]
    (encode : WalshIndex n → S) (cells : WalshIndex n → I → Bool)
    (decode : S → WalshIndex n → ReadTree I ℝ r) :
    agreement (fun x q => halfThreshold (parityActivation x q))
      (fun x q => halfThreshold (predict encode cells decode x q)) ≤
      1 / 2 +
        Real.sqrt (((Fintype.card S * binaryVolume (Fintype.card I) r : ℕ) : ℝ) / 2 ^ n) / 2 := by
  simpa only [predict_mapOutput, threshold_parityActivation] using
    adaptive_parity_bound encode cells (fun s q => (decode s q).mapOutput halfThreshold)

/-- The uniform probability that a simulator reproduces the native scalar to
strictly less than half a unit of absolute error. -/
noncomputable def withinHalfFraction {n : ℕ} (sim : WalshIndex n → WalshIndex n → ℝ) : ℝ :=
  ∑ q, ∑ x, (Fintype.card (WalshIndex n) : ℝ)⁻¹ * (Fintype.card (WalshIndex n) : ℝ)⁻¹ *
    (if |sim x q - parityActivation x q| < 1 / 2 then 1 else 0)

private theorem withinHalfFraction_le_agreement {n : ℕ}
    (sim : WalshIndex n → WalshIndex n → ℝ) :
    withinHalfFraction sim ≤ agreement parity (fun x q => halfThreshold (sim x q)) := by
  unfold withinHalfFraction agreement weightedAgreement
  apply Finset.sum_le_sum
  intro q _
  apply Finset.sum_le_sum
  intro x _
  apply mul_le_mul_of_nonneg_left _ (by positivity)
  by_cases h : |sim x q - parityActivation x q| < 1 / 2
  · simp only [h, threshold_eq_of_close h, ↓reduceIte, le_refl]
  · simp only [h, ↓reduceIte]
    split <;> norm_num

/-- Approximating the real output to within half a unit on a fraction `p ≥ 1/2`
of all data–mask pairs requires at least `(2p - 1)² 2ⁿ` state/support pairs. -/
theorem resources_of_approximate_simulation {n r : ℕ} {S I : Type*} [Fintype S] [Fintype I]
    (encode : WalshIndex n → S) (cells : WalshIndex n → I → Bool)
    (decode : S → WalshIndex n → ReadTree I ℝ r) (p : ℝ) (hp : 1 / 2 ≤ p)
    (h : p ≤ withinHalfFraction (predict encode cells decode)) :
    (2 * p - 1) ^ 2 * (2 : ℝ) ^ n ≤ Fintype.card S * binaryVolume (Fintype.card I) r := by
  apply resources_of_accuracy encode cells (fun s q => (decode s q).mapOutput halfThreshold) p hp
  rw [predict_mapOutput]
  exact h.trans (withinHalfFraction_le_agreement _)

/-- Pointwise error below half a unit forces an exponential state and probe-support product. -/
theorem resources_of_uniform_simulation {n r : ℕ} {S I : Type*} [Fintype S] [Fintype I]
    (encode : WalshIndex n → S) (cells : WalshIndex n → I → Bool)
    (decode : S → WalshIndex n → ReadTree I ℝ r)
    (h : ∀ x q, |predict encode cells decode x q - parityActivation x q| < 1 / 2) :
    2 ^ n ≤ Fintype.card S * binaryVolume (Fintype.card I) r := by
  apply exact_parity_states encode cells (fun s q => (decode s q).mapOutput halfThreshold)
  intro x q
  simpa [predict] using threshold_eq_of_close (h x q)

/-- Mean squared error on independent, uniformly distributed data and masks. -/
noncomputable def meanSquaredSimulationError {n : ℕ}
    (sim : WalshIndex n → WalshIndex n → ℝ) : ℝ :=
  (∑ x, ∑ q, (sim x q - parityActivation x q) ^ 2) / ((2 : ℝ) ^ n) ^ 2

/-- A direct regression lower bound for unrestricted real leaves. If the
state/support dictionary covers only a small fraction of the Walsh modes,
the average squared error is close to that of the constant one-half predictor. -/
theorem meanSquared_simulation_lower_bound {n r : ℕ} {S I : Type*} [Fintype S] [Fintype I]
    (encode : WalshIndex n → S) (cells : WalshIndex n → I → Bool)
    (decode : S → WalshIndex n → ReadTree I ℝ r) :
    (1 - (Fintype.card S * binaryVolume (Fintype.card I) r : ℕ) / (2 : ℝ) ^ n) / 4 ≤
      meanSquaredSimulationError (predict encode cells decode) := by
  let N := (2 : ℝ) ^ n
  let D := Fintype.card S * binaryVolume (Fintype.card I) r
  let sim := predict encode cells decode
  let T := signTable (parity (n := n))
  let B : Matrix (WalshIndex n) (WalshIndex n) ℂ :=
    Matrix.of fun x q => ((2 * sim x q - 1 : ℝ) : ℂ)
  have hN : 0 < N := by dsimp [N]; positivity
  have hrank : B.rank ≤ D :=
    summary_probe_rank_le encode cells decode fun z => ((2 * z - 1 : ℝ) : ℂ)
  have gram : T * Tᴴ = (N : ℂ) • 1 := by
    simpa [T, N, WalshIndex] using parity_gram n
  have tail := squaredResidual_ge_of_gram T B N hN.le (by rw [gram, sub_self]; exact .zero)
  have signNorm (b : Bool) : ‖(sign b : ℂ)‖ ^ 2 = 1 := by cases b <;> norm_num [sign]
  have hnorm : ‖Matrix.toEuclid T‖ ^ 2 = N ^ 2 := by
    rw [EuclideanSpace.norm_sq_eq, Fintype.sum_prod_type]
    change (∑ x : WalshIndex n, ∑ q : WalshIndex n, ‖(sign (parity x q) : ℂ)‖ ^ 2) = _
    simp_rw [signNorm]
    simp [N, WalshIndex, pow_two]
  have hentry (x q : WalshIndex n) :
      ‖T x q - B x q‖ ^ 2 = 4 * (sim x q - parityActivation x q) ^ 2 := by
    have target : T x q = ((2 * parityActivation x q - 1 : ℝ) : ℂ) := by
      rw [parityActivation_eq]
      cases hb : parity x q <;> norm_num [T, signTable, sign, hb]
    change ‖T x q - ((2 * sim x q - 1 : ℝ) : ℂ)‖ ^ 2 = _
    rw [target, ← Complex.ofReal_sub, Complex.norm_real, Real.norm_eq_abs, sq_abs]
    ring
  rw [hnorm] at tail
  simp_rw [hentry, ← Finset.mul_sum] at tail
  have hcast : (B.rank : ℝ) ≤ D := by exact_mod_cast hrank
  change (1 - D / N) / 4 ≤ (∑ x, ∑ q, (sim x q - parityActivation x q) ^ 2) / N ^ 2
  apply (le_div_iff₀ (sq_pos_of_pos hN)).mpr
  rw [show (1 - D / N) / 4 * N ^ 2 = (N ^ 2 - N * D) / 4 by field_simp]
  linarith [mul_le_mul_of_nonneg_left hcast hN.le]

/-- With one probe, `m` arbitrary precomputed bits and no free context state,
the least achievable MSE is exactly the fraction of uncovered masks divided
by four. Natural subtraction gives zero once all nonempty masks can be stored. -/
theorem optimal_one_read_regression (n m : ℕ) :
    IsLeast {e : ℝ | ∃ (cells : WalshIndex n → Fin m → Bool)
      (reader : WalshIndex n → ReadTree (Fin m) ℝ 1),
      meanSquaredSimulationError (fun x q => (reader q).run (cells x)) = e}
      (((2 ^ n - (m + 1) : ℕ) : ℝ) / (4 * (2 : ℝ) ^ n)) := by
  classical
  let N := 2 ^ n
  have hN : 0 < N := Nat.two_pow_pos n
  have hN' : (0 : ℝ) < N := by exact_mod_cast hN
  have card : Fintype.card (WalshIndex n) = N := by simp [WalshIndex, N]
  have coeN : (N : ℝ) = (2 : ℝ) ^ n := by simp [N]
  constructor
  · let available := (Finset.univ : Finset (WalshIndex n)).erase 0
    have available_card : available.card = N - 1 := by simp [available, card]
    obtain ⟨Q, hsub, hsize⟩ := Finset.exists_subset_card_eq (s := available)
      (n := min m (N - 1)) (by rw [available_card]; exact min_le_right _ _)
    have hzero : (0 : WalshIndex n) ∉ Q := fun h => (Finset.mem_erase.mp (hsub h)).1 rfl
    let covered := insert (0 : WalshIndex n) Q
    obtain ⟨addr⟩ : Nonempty (Q ↪ Fin m) := Function.Embedding.nonempty_of_card_le (by
      simp [hsize])
    let cells (x : WalshIndex n) (i : Fin m) : Bool :=
      decide (∃ a : Q, addr a = i ∧ parity x a)
    have read_stored (x : WalshIndex n) (a : Q) : cells x (addr a) = parity x a := by
      simp [cells]
    let reader (q : WalshIndex n) : ReadTree (Fin m) ℝ 1 :=
      if h : q ∈ Q then .probe (addr ⟨q, h⟩) (.leaf 0) (.leaf 1)
      else .leaf (if q = 0 then 0 else 1 / 2)
    refine ⟨cells, reader, ?_⟩
    have entry (x q : WalshIndex n) :
        ((reader q).run (cells x) - parityActivation x q) ^ 2 =
          if q ∈ coveredᶜ then 1 / 4 else 0 := by
      rw [parityActivation_eq]
      by_cases hq : q ∈ Q
      · simp [reader, hq, ReadTree.run, read_stored, covered]
      · by_cases hz : q = 0
        · subst q
          simp [reader, hzero, ReadTree.run, covered, parity, walshBit, walshRows]
        · have active : q ∈ coveredᶜ := by simp [covered, hz, hq]
          have value : (reader q).run (cells x) = 1 / 2 := by simp [reader, hq, hz, ReadTree.run]
          rw [value]
          simp only [active, ↓reduceIte]
          cases parity x q <;> norm_num
    have remaining : coveredᶜ.card = N - (m + 1) := by
      rw [Finset.card_compl, card, Finset.card_insert_of_notMem hzero, hsize]
      omega
    have each : (∑ q, if q ∈ coveredᶜ then (1 / 4 : ℝ) else 0) =
        (N - (m + 1) : ℕ) / 4 := by
      have filter : Finset.univ.filter (fun q => q ∈ coveredᶜ) = coveredᶜ := by
        ext q
        simp
      rw [← Finset.sum_filter, filter, Finset.sum_const, remaining, nsmul_eq_mul]
      ring
    unfold meanSquaredSimulationError
    simp_rw [entry, each]
    simp only [Finset.sum_const, Finset.card_univ, card, nsmul_eq_mul, ← coeN]
    change _ = ((N - (m + 1) : ℕ) : ℝ) / (4 * N)
    field_simp
  · rintro e ⟨cells, reader, rfl⟩
    by_cases fits : m + 1 ≤ N
    · have h := meanSquared_simulation_lower_bound (fun _ : WalshIndex n => ())
        cells (fun _ q => reader q)
      unfold predict at h
      have h' : (1 - ((m + 1 : ℕ) : ℝ) / N) / 4 ≤
          meanSquaredSimulationError (fun x q => (reader q).run (cells x)) := by
        simpa [binaryVolume, Finset.sum_range_succ, N, add_comm] using h
      refine le_trans ?_ h'
      change ((N - (m + 1) : ℕ) : ℝ) / (4 * (2 : ℝ) ^ n) ≤ _
      rw [Nat.cast_sub fits, ← coeN]
      have eq : ((N : ℝ) - (m + 1 : ℕ)) / (4 * N) = (1 - ((m + 1 : ℕ) : ℝ) / N) / 4 := by
        field_simp
      exact eq.le
    · have empty : 2 ^ n - (m + 1) = 0 := Nat.sub_eq_zero_of_le (by change N ≤ m + 1; omega)
      simp only [empty, Nat.cast_zero, zero_div]
      unfold meanSquaredSimulationError
      positivity

end Dense
end RigorousNN.Autoregressive.Evidence
