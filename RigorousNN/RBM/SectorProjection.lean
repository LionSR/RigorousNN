/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
import Mathlib.Analysis.SpecialFunctions.Complex.Log
import Mathlib.Algebra.Order.Ring.Abs
import Mathlib.Data.Nat.Size
import Mathlib.Order.Interval.Finset.Nat
import Mathlib.Tactic.FieldSimp
import RigorousNN.RBM.Entanglement

/-!
# Particle-number sectors with logarithmically many hidden units

A hidden unit with uniform coupling `π i / 2 ^ t` and bias `-π i k / 2 ^ t`
contributes the factor `1 + exp (π i (w - k) / 2 ^ t)`, where `w` is the
Hamming weight of the visible configuration. The factor vanishes exactly when
the `2`-adic valuation of `w - k` equals `t`. Taking `t = 0, …, K - 1` therefore
annihilates every configuration with `w ≢ k (mod 2 ^ K)` and gives the constant
`2 ^ K` on the others.

Consequently the indicator of a particle-number (magnetization) sector, i.e.
the unnormalized Dicke state, is an RBM with `⌈log₂ (max (k, n - k) + 1)⌉`
hidden units, and the GHZ state on `2 ^ K` qubits is an RBM with `K` hidden
units. At half filling this is optimal: the Schmidt-rank bound
`rbm_schmidtRank_le` gives `L + 1 ≤ 2 ^ m` for every RBM proportional to the
sector indicator on `2 L` qubits, so the minimal number of hidden units is
exactly the number of binary digits of `L`.

## Main results

* `sectorRBM_eval` — the amplitude is the indicator of `w ≡ k (mod 2 ^ K)`.
* `sectorRBM_eval_of_lt` — the particle-number sector with `K` hidden units.
* `ghzRBM_eval` — the GHZ state on `2 ^ K` qubits with `K` hidden units.
* `rbm_halfFilling_hidden_lower_bound` — `L + 1 ≤ 2 ^ m` at half filling.
* `halfFilling_rbm_iff` — an `m`-hidden-unit RBM equals the half-filling
  indicator on `2 L` qubits if and only if `L < 2 ^ m`.
-/

open scoped BigOperators

namespace RigorousNN
namespace RBM

/-- Number of excitations (Hamming weight) of a computational-basis configuration. -/
def hammingWeight {n : ℕ} (v : Fin n → Fin 2) : ℕ := ∑ i, (v i : ℕ)

lemma sum_bitVal_eq_hammingWeight {n : ℕ} (v : Fin n → Fin 2) :
    ∑ i, bitVal (v i) = (hammingWeight v : ℂ) := by
  simp [hammingWeight, bitVal]

lemma hammingWeight_le {n : ℕ} (v : Fin n → Fin 2) : hammingWeight v ≤ n := by
  calc hammingWeight v ≤ ∑ _i : Fin n, 1 :=
        Finset.sum_le_sum fun i _ => Nat.le_of_lt_succ (v i).isLt
    _ = n := by simp

/-- `exp (π i q) = -1` for odd integers `q`. -/
lemma exp_pi_mul_I_mul_odd {q : ℤ} (hq : Odd q) :
    Complex.exp (Real.pi * Complex.I * q) = -1 := by
  obtain ⟨j, rfl⟩ := hq
  have h : (Real.pi : ℂ) * Complex.I * ((2 * j + 1 : ℤ) : ℂ) =
      j * (2 * Real.pi * Complex.I) + Real.pi * Complex.I := by
    push_cast
    ring
  rw [h, Complex.exp_add, Complex.exp_int_mul_two_pi_mul_I, Complex.exp_pi_mul_I, one_mul]

/-- `exp (π i q) = 1` for even integers `q`. -/
lemma exp_pi_mul_I_mul_even {q : ℤ} (hq : Even q) :
    Complex.exp (Real.pi * Complex.I * q) = 1 := by
  obtain ⟨j, rfl⟩ := hq
  have h : (Real.pi : ℂ) * Complex.I * ((j + j : ℤ) : ℂ) = j * (2 * Real.pi * Complex.I) := by
    push_cast
    ring
  rw [h, Complex.exp_int_mul_two_pi_mul_I]

/-- The sector-projecting RBM: `K` hidden units with uniform couplings
`π i / 2 ^ t` and biases `-π i k / 2 ^ t`, `t = 0, …, K - 1`. -/
noncomputable def sectorRBM (n k K : ℕ) : BinaryRBM n K where
  scale := -((K : ℂ) * Complex.log 2)
  visBias := fun _ => 0
  hidBias := fun t => -(Real.pi * Complex.I * (k : ℂ) / 2 ^ (t : ℕ))
  weights := fun t _ => Real.pi * Complex.I / 2 ^ (t : ℕ)

lemma sectorRBM_theta (n k K : ℕ) (v : Fin n → Fin 2) (t : Fin K) :
    (sectorRBM n k K).theta v t =
      Real.pi * Complex.I * (((hammingWeight v : ℤ) - (k : ℤ) : ℤ) : ℂ) / 2 ^ (t : ℕ) := by
  simp only [BinaryRBM.theta, sectorRBM, ← Finset.mul_sum, sum_bitVal_eq_hammingWeight]
  push_cast
  ring

/-- If `2 ^ K` divides `d`, every hidden factor equals `2`. -/
private lemma factor_of_dvd {K : ℕ} {d : ℤ} (hd : (2 : ℤ) ^ K ∣ d) {t : ℕ} (ht : t < K) :
    1 + Complex.exp (Real.pi * Complex.I * (d : ℂ) / 2 ^ t) = 2 := by
  obtain ⟨e, rfl⟩ := hd
  have hpow : (2 : ℤ) ^ K = 2 ^ t * (2 * 2 ^ (K - t - 1)) := by
    rw [← pow_succ', ← pow_add]
    congr 1
    omega
  have h : (Real.pi : ℂ) * Complex.I * (((2 : ℤ) ^ K * e : ℤ) : ℂ) / 2 ^ t =
      Real.pi * Complex.I * ((2 * (2 ^ (K - t - 1) * e) : ℤ) : ℂ) := by
    have h2 : (2 : ℂ) ^ t ≠ 0 := pow_ne_zero _ two_ne_zero
    rw [hpow]
    push_cast
    field_simp
  rw [h, exp_pi_mul_I_mul_even (even_two_mul _)]
  norm_num

/-- If `2 ^ K` does not divide `d`, the hidden unit indexed by the `2`-adic
valuation of `d` vanishes. -/
private lemma exists_factor_zero {K : ℕ} {d : ℤ} (hd : ¬ (2 : ℤ) ^ K ∣ d) :
    ∃ t : Fin K, 1 + Complex.exp (Real.pi * Complex.I * (d : ℂ) / 2 ^ (t : ℕ)) = 0 := by
  have hd0 : d.natAbs ≠ 0 := by
    intro h
    exact hd (by rw [Int.natAbs_eq_zero.mp h]; exact dvd_zero _)
  obtain ⟨t, q, hq, hdq⟩ := Nat.exists_eq_two_pow_mul_odd hd0
  have hqz : Odd (q : ℤ) := by exact_mod_cast hq
  obtain ⟨q', hq', hdq'⟩ : ∃ q' : ℤ, Odd q' ∧ d = 2 ^ t * q' := by
    rcases Int.natAbs_eq d with h | h
    · exact ⟨q, hqz, by rw [h, hdq]; push_cast; ring⟩
    · exact ⟨-q, hqz.neg, by rw [h, hdq]; push_cast; ring⟩
  have htK : t < K := by
    by_contra hge
    push Not at hge
    exact hd (hdq' ▸ Dvd.dvd.mul_right (pow_dvd_pow 2 hge) q')
  refine ⟨⟨t, htK⟩, ?_⟩
  have h : (Real.pi : ℂ) * Complex.I * (d : ℂ) / 2 ^ t = Real.pi * Complex.I * (q' : ℂ) := by
    have h2 : (2 : ℂ) ^ t ≠ 0 := pow_ne_zero _ two_ne_zero
    rw [hdq']
    push_cast
    field_simp
  simp only [h, exp_pi_mul_I_mul_odd hq']
  ring

/-- **Residue-class projector.** The RBM `sectorRBM n k K` with `K` hidden units
is the indicator of the configurations whose Hamming weight is congruent to
`k` modulo `2 ^ K`. -/
theorem sectorRBM_eval (n k K : ℕ) (v : Fin n → Fin 2) :
    (sectorRBM n k K).eval v =
      if (2 : ℤ) ^ K ∣ (hammingWeight v : ℤ) - k then 1 else 0 := by
  rw [BinaryRBM.eval_eq_prod]
  simp only [sectorRBM_theta]
  split_ifs with hd
  · have hprod : ∏ t : Fin K, (1 + Complex.exp (Real.pi * Complex.I *
        (((hammingWeight v : ℤ) - (k : ℤ) : ℤ) : ℂ) / 2 ^ (t : ℕ))) = 2 ^ K := by
      rw [Finset.prod_congr rfl fun t _ => factor_of_dvd hd t.isLt]
      simp
    have hscale : Complex.exp ((sectorRBM n k K).scale +
        ∑ i, (sectorRBM n k K).visBias i * bitVal (v i)) = ((2 : ℂ) ^ K)⁻¹ := by
      simp only [sectorRBM, zero_mul, Finset.sum_const_zero, add_zero]
      rw [Complex.exp_neg, Complex.exp_nat_mul, Complex.exp_log two_ne_zero]
    rw [hprod, hscale, inv_mul_cancel₀ (pow_ne_zero _ two_ne_zero)]
  · obtain ⟨t, ht⟩ := exists_factor_zero hd
    rw [Finset.prod_eq_zero (Finset.mem_univ t) ht, mul_zero]

/-- **A particle-number sector with logarithmically many hidden units.** If
`k < 2 ^ K` and `n - k < 2 ^ K`, the RBM `sectorRBM n k K` is exactly the
indicator of Hamming weight `k`, the unnormalized Dicke state. -/
theorem sectorRBM_eval_of_lt {n k K : ℕ} (hk : k < 2 ^ K) (hnk : n - k < 2 ^ K)
    (v : Fin n → Fin 2) :
    (sectorRBM n k K).eval v = if hammingWeight v = k then 1 else 0 := by
  rw [sectorRBM_eval]
  have hw := hammingWeight_le v
  have hiff : (2 : ℤ) ^ K ∣ (hammingWeight v : ℤ) - k ↔ hammingWeight v = k := by
    constructor
    · intro hdvd
      by_contra hne
      have hpos : 0 < |(hammingWeight v : ℤ) - k| := abs_pos.mpr (by omega)
      have hle := Int.le_of_dvd hpos ((dvd_abs _ _).mpr hdvd)
      have hK : ((2 ^ K : ℕ) : ℤ) = (2 : ℤ) ^ K := by push_cast; rfl
      have habs : |(hammingWeight v : ℤ) - k| < (2 : ℤ) ^ K := by
        rw [abs_lt, ← hK]
        constructor <;> omega
      omega
    · intro h
      simp [h]
  simp only [hiff]

/-- **GHZ state with logarithmically many hidden units.** On `2 ^ K` qubits the
RBM `sectorRBM (2 ^ K) 0 K` equals one on the all-zero and all-one
configurations and vanishes elsewhere. -/
theorem ghzRBM_eval (K : ℕ) (v : Fin (2 ^ K) → Fin 2) :
    (sectorRBM (2 ^ K) 0 K).eval v =
      if hammingWeight v = 0 ∨ hammingWeight v = 2 ^ K then 1 else 0 := by
  rw [sectorRBM_eval]
  have hw := hammingWeight_le v
  have hiff : (2 : ℤ) ^ K ∣ (hammingWeight v : ℤ) - (0 : ℕ) ↔
      hammingWeight v = 0 ∨ hammingWeight v = 2 ^ K := by
    have hcast : ((2 : ℤ) ^ K ∣ (hammingWeight v : ℤ) - (0 : ℕ)) ↔
        2 ^ K ∣ hammingWeight v := by
      rw [Nat.cast_zero, sub_zero]
      exact_mod_cast Int.natCast_dvd_natCast (m := 2 ^ K) (n := hammingWeight v)
    rw [hcast]
    constructor
    · intro hdvd
      by_cases h0 : hammingWeight v = 0
      · exact Or.inl h0
      · exact Or.inr (le_antisymm hw (Nat.le_of_dvd (Nat.pos_of_ne_zero h0) hdvd))
    · rintro (h | h) <;> simp [h]
  simp only [hiff]

/-! ### Optimality at half filling -/

/-- Left configuration with the first `a` sites excited. -/
private def leftRow (L : ℕ) (a : Fin (L + 1)) : ↥(leftHalf L) → Fin 2 :=
  fun i => if i.1.val < a.val then 1 else 0

/-- Right configuration with `L - b` sites excited. -/
private def rightCol (L : ℕ) (b : Fin (L + 1)) : ↥(leftHalf L)ᶜ → Fin 2 :=
  fun j => if j.1.val < 2 * L - b.val then 1 else 0

private lemma hammingWeight_join (L : ℕ) (a b : Fin (L + 1)) :
    hammingWeight (joinConfig (leftHalf L) (leftRow L a) (rightCol L b)) =
      a.val + (L - b.val) := by
  classical
  have hval : ∀ i : Fin (2 * L),
      ((joinConfig (leftHalf L) (leftRow L a) (rightCol L b) i : Fin 2) : ℕ) =
        if i.val < a.val ∨ (L ≤ i.val ∧ i.val < 2 * L - b.val) then 1 else 0 := by
    intro i
    have ha := a.isLt
    by_cases hi : i ∈ leftHalf L
    · have hlt : i.val < L := (Finset.mem_filter.mp hi).2
      simp only [joinConfig, hi, ↓reduceDIte, leftRow]
      by_cases h1 : i.val < a.val
      · simp [h1]
      · have : ¬ (L ≤ i.val ∧ i.val < 2 * L - b.val) := by omega
        simp [h1, this]
    · have hge : L ≤ i.val := by
        by_contra hlt
        exact hi (Finset.mem_filter.mpr ⟨Finset.mem_univ _, by omega⟩)
      simp only [joinConfig, hi, ↓reduceDIte, rightCol]
      have h1 : ¬ i.val < a.val := by omega
      by_cases h2 : i.val < 2 * L - b.val
      · simp [h1, h2, hge]
      · simp [h1, h2]
  unfold hammingWeight
  simp only [hval]
  rw [Fin.sum_univ_eq_sum_range
    (fun i => if i < a.val ∨ (L ≤ i ∧ i < 2 * L - b.val) then 1 else 0) (2 * L),
    Finset.sum_boole]
  have hset : (Finset.range (2 * L)).filter
      (fun i => i < a.val ∨ (L ≤ i ∧ i < 2 * L - b.val)) =
      Finset.range a.val ∪ Finset.Ico L (2 * L - b.val) := by
    ext i
    have ha := a.isLt
    simp only [Finset.mem_filter, Finset.mem_range, Finset.mem_union, Finset.mem_Ico]
    omega
  have hdisj : Disjoint (Finset.range a.val) (Finset.Ico L (2 * L - b.val)) := by
    rw [Finset.disjoint_left]
    intro i hi hi'
    have ha := a.isLt
    simp only [Finset.mem_range] at hi
    simp only [Finset.mem_Ico] at hi'
    omega
  have hb := b.isLt
  rw [hset, Finset.card_union_of_disjoint hdisj, Finset.card_range, Nat.card_Ico]
  simp only [Nat.cast_id]
  omega

/-- **Hidden-unit lower bound at half filling.** Every RBM proportional to the
indicator of Hamming weight `L` on `2 L` qubits has `m` hidden units with
`L + 1 ≤ 2 ^ m`. -/
theorem rbm_halfFilling_hidden_lower_bound {L m : ℕ} (rbm : BinaryRBM (2 * L) m)
    (c : ℂ) (hc : c ≠ 0)
    (h : ∀ v, rbm.eval v = if hammingWeight v = L then c else 0) :
    L + 1 ≤ 2 ^ m := by
  classical
  set M := bipartitionMatrix (leftHalf L) rbm.eval with hM
  have hsub : M.submatrix (leftRow L) (rightCol L) =
      c • (1 : Matrix (Fin (L + 1)) (Fin (L + 1)) ℂ) := by
    ext a b
    simp only [Matrix.submatrix_apply, hM, bipartitionMatrix, h, hammingWeight_join,
      Matrix.smul_apply, Matrix.one_apply, smul_eq_mul, mul_ite, mul_one, mul_zero]
    have hb := b.isLt
    have hiff : a.val + (L - b.val) = L ↔ a = b := by
      rw [Fin.ext_iff]
      omega
    simp only [hiff]
  have hrank : (M.submatrix (leftRow L) (rightCol L)).rank = L + 1 := by
    rw [hsub, Matrix.rank_smul_of_mem_nonZeroDivisors _ (mem_nonZeroDivisors_of_ne_zero hc),
      Matrix.rank_one, Fintype.card_fin]
  have h1 : L + 1 ≤ M.rank := hrank ▸ Matrix.rank_submatrix_le M (leftRow L) (rightCol L)
  have h2 : M.rank ≤ 2 ^ (boundaryHidden rbm (leftHalf L)).card :=
    rbm_schmidtRank_le rbm (leftHalf L)
  have h3 : (boundaryHidden rbm (leftHalf L)).card ≤ m := by
    simpa using Finset.card_le_univ (boundaryHidden rbm (leftHalf L))
  exact h1.trans (h2.trans (Nat.pow_le_pow_right (by norm_num) h3))

/-- **Exact hidden-unit complexity of the half-filling sector.** An RBM with `m`
hidden units equals the indicator of Hamming weight `L` on `2 L` qubits if and
only if `L < 2 ^ m`. The minimal number of hidden units is therefore the number
of binary digits of `L`. -/
theorem halfFilling_rbm_iff (L m : ℕ) :
    (∃ rbm : BinaryRBM (2 * L) m,
      ∀ v, rbm.eval v = if hammingWeight v = L then 1 else 0) ↔ L < 2 ^ m := by
  constructor
  · rintro ⟨rbm, h⟩
    exact rbm_halfFilling_hidden_lower_bound rbm 1 one_ne_zero h
  · intro hL
    exact ⟨sectorRBM (2 * L) L m, sectorRBM_eval_of_lt hL (by omega)⟩

/-- The minimal number of hidden units for the half-filling sector on `2 L`
qubits is `Nat.size L`, the number of binary digits of `L`. -/
theorem halfFilling_rbm_iff_size_le (L m : ℕ) :
    (∃ rbm : BinaryRBM (2 * L) m,
      ∀ v, rbm.eval v = if hammingWeight v = L then 1 else 0) ↔ Nat.size L ≤ m := by
  rw [halfFilling_rbm_iff, Nat.size_le]

end RBM
end RigorousNN
