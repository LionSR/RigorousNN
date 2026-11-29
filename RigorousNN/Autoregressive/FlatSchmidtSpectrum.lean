/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
import RigorousNN.Autoregressive.SchmidtApproximation

/-!
# Approximation at a flat, possibly rank-deficient Schmidt spectrum

For a normalized bipartite state, if its marginal squares to a positive multiple of
itself, each nonzero eigenvalue equals the reciprocal Schmidt rank. This gives an
exact rank-constrained fidelity law, including cuts with a nontrivial nullspace.
-/

open scoped BigOperators Matrix ComplexOrder

namespace RigorousNN.Autoregressive

/-- Trace normalization fixes the nonzero eigenvalue of a scaled orthogonal projection.
The matrix in the conclusion is positive semidefinite even if the marginal is singular. -/
theorem flatGram_spectral_cap {a b : Type*} [Fintype a] [Fintype b] [DecidableEq a]
    (C : Matrix a b ℂ) {μ : ℝ} (hμ : 0 < μ)
    (hflat : (C * Cᴴ) * (C * Cᴴ) = (μ : ℂ) • (C * Cᴴ))
    (hunit : ‖Matrix.toEuclid C‖ ^ 2 = 1) :
    μ * C.rank = 1 ∧ (((μ : ℂ) • 1) - C * Cᴴ).PosSemidef := by
  let G := C * Cᴴ
  let P := ((μ : ℂ)⁻¹) • G
  have hG : G.IsHermitian := Matrix.isHermitian_mul_conjTranspose_self C
  have hP : P.IsHermitian := hG.smul (by simp [IsSelfAdjoint])
  have hμc : (μ : ℂ) ≠ 0 := by exact_mod_cast hμ.ne'
  have hPi : P * P = P := by
    simp only [P, Matrix.smul_mul, Matrix.mul_smul, G, hflat, smul_smul]
    congr 1
    field_simp
  have hGP : (μ : ℂ) • P = G := by simp [P, smul_smul, hμc]
  have htrG : G.trace.re = 1 := by
    rw [Matrix.normSq_toEuclid, Matrix.trace_mul_comm] at hunit
    exact hunit
  have hPrank : P.rank = C.rank := by
    change (((μ : ℂ)⁻¹) • (C * Cᴴ)).rank = C.rank
    rw [Matrix.rank_smul_of_mem_nonZeroDivisors _ (mem_nonZeroDivisors_of_ne_zero
      (inv_ne_zero hμc)), Matrix.rank_self_mul_conjTranspose]
  have hscale : μ * C.rank = 1 := by
    rw [← hPrank, hP.rank_eq_trace_re_of_idem hPi, ← Complex.re_ofReal_mul,
      ← smul_eq_mul, ← Matrix.trace_smul, hGP, htrG]
  refine ⟨hscale, ?_⟩
  have hQh : (1 - P).IsHermitian := Matrix.isHermitian_one.sub hP
  have hQi : (1 - P) * (1 - P) = 1 - P := by
    simp only [Matrix.sub_mul, Matrix.mul_sub, Matrix.one_mul, Matrix.mul_one, hPi, sub_self,
      sub_zero]
  have hQ : (1 - P).PosSemidef := by
    have h := Matrix.posSemidef_self_mul_conjTranspose (1 - P)
    rw [hQh.eq, hQi] at h
    exact h
  have hμnn : 0 ≤ (μ : ℂ) := by exact_mod_cast hμ.le
  simpa only [smul_sub, hGP] using hQ.smul hμnn

private lemma flatGram_eigenvalue {a : Type*} [Fintype a] [DecidableEq a]
    {G : Matrix a a ℂ} (hG : G.IsHermitian) {μ : ℝ} (hflat : G * G = (μ : ℂ) • G)
    (i : a) : hG.eigenvalues i = 0 ∨ hG.eigenvalues i = μ := by
  let e : a → ℂ := hG.eigenvectorBasis i
  have he : e ≠ 0 := by
    intro hz
    have h0 : hG.eigenvectorBasis i = 0 := by ext j; exact congrFun hz j
    exact (hG.eigenvectorBasis.orthonormal.ne_zero i) h0
  obtain ⟨j, hj⟩ : ∃ j, e j ≠ 0 := Function.ne_iff.mp he
  have h := congrFun (congrArg (fun M : Matrix a a ℂ => M.mulVec e) hflat) j
  have hev : G.mulVec e = (hG.eigenvalues i) • e := hG.mulVec_eigenvectorBasis i
  simp only [← Matrix.mulVec_mulVec, hev, Matrix.mulVec_smul, Matrix.smul_mulVec,
    Pi.smul_apply, Complex.real_smul, smul_eq_mul] at h
  have hh : (hG.eigenvalues i : ℂ) * hG.eigenvalues i =
      (μ : ℂ) * hG.eigenvalues i := mul_right_cancel₀ hj (by simpa [mul_assoc] using h)
  exact_mod_cast (mul_eq_mul_right_iff.mp hh).symm

/-- The Ky Fan sum of a flat marginal at every rank up to its support size. -/
theorem flatGram_kyFanNorm {a b : Type*} [Fintype a] [Fintype b] [DecidableEq a]
    (C : Matrix a b ℂ) {μ : ℝ} (hμ : 0 < μ)
    (hflat : (C * Cᴴ) * (C * Cᴴ) = (μ : ℂ) • (C * Cᴴ))
    (hunit : ‖Matrix.toEuclid C‖ ^ 2 = 1) {k : ℕ} (hk : k ≤ C.rank) :
    (Matrix.isHermitian_mul_conjTranspose_self C).kyFanNorm k = k * μ := by
  classical
  let hG := Matrix.isHermitian_mul_conjTranspose_self C
  let N := Fintype.card a
  have hscale := (flatGram_spectral_cap C hμ hflat hunit).1
  have hrN : C.rank ≤ N := Matrix.rank_le_card_height C
  have hpair i (hi : i < N) : hG.descEigenvalue i = 0 ∨ hG.descEigenvalue i = μ := by
    let e : Fin (Fintype.card a) ≃ a := Fintype.equivOfCardEq (Fintype.card_fin _)
    simpa [Matrix.IsHermitian.descEigenvalue, Matrix.IsHermitian.eigenvalues, e, hi, N] using
      flatGram_eigenvalue hG hflat (e ⟨i, hi⟩)
  have hone : hG.kyFanNorm N = 1 := by
    rw [hG.kyFanNorm_card_eq_trace_re, ← Matrix.trace_mul_comm, ← Matrix.normSq_toEuclid]
    exact hunit
  have htop i (hi : i < k) : hG.descEigenvalue i = μ := by
    have hiN := hi.trans_le (hk.trans hrN)
    rcases hpair i hiN with hz | h
    · have htail j (hij : i ≤ j) (hj : j < N) : hG.descEigenvalue j = 0 := by
        have hle : hG.descEigenvalue j ≤ hG.descEigenvalue i := by
          rw [Matrix.IsHermitian.descEigenvalue, Matrix.IsHermitian.descEigenvalue,
            dite_eq_left hj, dite_eq_left hiN]
          exact hG.eigenvalues₀_antitone (by exact_mod_cast hij)
        rcases hpair j hj with hh | hh
        · exact hh
        · linarith
      have hcap : (1 : ℝ) ≤ i * μ := by
        rw [← hone, Matrix.IsHermitian.kyFanNorm]
        calc
          (∑ j ∈ Finset.range N, hG.descEigenvalue j) =
              ∑ j ∈ Finset.range i, hG.descEigenvalue j := by
            symm
            apply Finset.sum_subset (Finset.range_mono hiN.le)
            intro j hj hji
            exact htail j (Nat.le_of_not_gt (by simpa using hji)) (Finset.mem_range.mp hj)
          _ ≤ ∑ _j ∈ Finset.range i, μ := by
            apply Finset.sum_le_sum
            intro j hj
            rcases hpair j ((Finset.mem_range.mp hj).trans hiN) with h | h <;> linarith
          _ = _ := by simp
      have hil : (i : ℝ) < C.rank := by exact_mod_cast hi.trans_le hk
      nlinarith [mul_lt_mul_of_pos_right hil hμ]
    · exact h
  unfold Matrix.IsHermitian.kyFanNorm
  calc
    _ = ∑ _i ∈ Finset.range k, μ := Finset.sum_congr rfl fun i hi => htop i (Finset.mem_range.mp hi)
    _ = _ := by simp

/-- For unit candidates of rank at most `k`, the maximum squared overlap with a normalized
flat-spectrum target is `k * μ`. A unit candidate requires `k ≥ 1`. -/
theorem flatGram_optimal_fidelity {a b : Type*} [Fintype a] [Fintype b]
    (C : Matrix a b ℂ) {μ : ℝ} (hμ : 0 < μ)
    (hflat : (C * Cᴴ) * (C * Cᴴ) = (μ : ℂ) • (C * Cᴴ))
    (hunit : ‖Matrix.toEuclid C‖ ^ 2 = 1) {k : ℕ} (hk₁ : 1 ≤ k) (hk : k ≤ C.rank) :
    IsGreatest {s : ℝ | ∃ B : Matrix a b ℂ, ‖Matrix.toEuclid B‖ ^ 2 = 1 ∧
      B.rank ≤ k ∧ ‖(Cᴴ * B).trace‖ ^ 2 = s} (k * μ) := by
  classical
  have hG := flatGram_spectral_cap C hμ hflat hunit
  have hle (B : Matrix a b ℂ) (hB : ‖Matrix.toEuclid B‖ ^ 2 = 1) (hrank : B.rank ≤ k) :
      ‖(Cᴴ * B).trace‖ ^ 2 ≤ k * μ := by
    have h := cut_overlap_bound_of_gram_le C B μ hG.2
    rw [hB, mul_one, mul_comm μ] at h
    exact h.trans (mul_le_mul_of_nonneg_right (by exact_mod_cast hrank) hμ.le)
  refine ⟨?_, fun _ ⟨B, hB, hrank, h⟩ => h ▸ hle B hB hrank⟩
  by_cases hlt : k < Fintype.card a
  · have hky := flatGram_kyFanNorm C hμ hflat hunit hk
    have hpos : 0 < (Matrix.posSemidef_self_mul_conjTranspose C).isHermitian.kyFanNorm k := by
      rw [hky]
      positivity
    obtain ⟨B, hn, hr, he⟩ := Matrix.exists_normSq_trace_conjTranspose_mul_eq_kyFanNorm C hlt hpos
    exact ⟨B, by rw [Matrix.normSq_toEuclid, hn, Complex.one_re], hr, he.trans hky⟩
  · have hkr : k = C.rank := by have := Matrix.rank_le_card_height C; omega
    refine ⟨C, hunit, hkr.ge, ?_⟩
    rw [hkr, mul_comm, hG.1, ← Matrix.inner_toEuclid, inner_self_eq_norm_sq_to_K]
    have hone : ‖Matrix.toEuclid C‖ = 1 := by nlinarith [norm_nonneg (Matrix.toEuclid C)]
    rw [hone]
    norm_num

end RigorousNN.Autoregressive
