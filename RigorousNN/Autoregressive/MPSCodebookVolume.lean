/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
import RigorousNN.Autoregressive.MPSFiniteCodebook
import TNLean.MPS.Preparation.Sequential.SequentialResources

/-! # A finite-precision storage converse at full MPS bond capacity -/

namespace RigorousNN.Autoregressive.MPSPrecision

open Finset Metric MeasureTheory Module
open scoped Matrix BigOperators

noncomputable section

/-- A finite cover of a normed ball must have enough total volume. -/
theorem finite_ball_cover_volume {E ι : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]
    [FiniteDimensional ℝ E] (C : Finset ι) (f : ι → E) {R ε : ℝ} (hR : 0 ≤ R) (hε : 0 ≤ ε)
    (h : ∀ x : E, ‖x‖ ≤ R → ∃ c ∈ C, dist x (f c) ≤ ε) :
    R ^ finrank ℝ E ≤ C.card * ε ^ finrank ℝ E := by
  classical
  borelize E
  let μ : Measure E := Measure.addHaar
  have hs : closedBall (0 : E) R ⊆ ⋃ c ∈ C, closedBall (f c) ε := by
    intro x hx
    obtain ⟨c, hc, hcx⟩ := h x (by simpa using hx)
    exact Set.mem_iUnion.mpr ⟨c, Set.mem_iUnion.mpr ⟨hc, hcx⟩⟩
  have hfin : μ (⋃ c ∈ C, closedBall (f c) ε) ≠ ⊤ := by
    apply ne_top_of_le_ne_top _ (measure_biUnion_finset_le _ _)
    exact (ENNReal.sum_ne_top.mpr fun _ _ => measure_closedBall_lt_top.ne)
  have hvol := (measureReal_mono (μ := μ) hs hfin).trans
    (measureReal_biUnion_finset_le C (fun c => closedBall (f c) ε))
  simp only [μ.addHaar_real_closedBall' _ hR, μ.addHaar_real_closedBall' _ hε,
    sum_const, nsmul_eq_mul, ← mul_assoc] at hvol
  have hpos : 0 < μ.real (closedBall (0 : E) 1) := ENNReal.toReal_pos
    (measure_closedBall_pos μ _ zero_lt_one).ne' measure_closedBall_lt_top.ne
  exact le_of_mul_le_mul_right hvol hpos

/-- At bond capacity `d^(n/2)`, every normalized amplitude vector is
representable. Projecting its unit sphere onto a complex coordinate ball
forces any global error codebook to use at least `ε^(-2*(d^n-1))` centers. -/
theorem saturated_codebook_volume_lower {d D n p : ℕ} [NeZero d] (hn : 0 < n)
    (hp : p + 1 = d ^ n) (hD : d ^ (n / 2) ≤ D) {ε : ℝ} (hε : 0 ≤ ε)
    (C : Finset ((Fin n → Fin d) → ℂ))
    (hC : ∀ B : OBCChainTensor d D n, star B.coeff ⬝ᵥ B.coeff = 1 →
      ∃ f ∈ C, (∑ w, ‖f w - B.coeff w‖ ^ 2) ≤ ε ^ 2) :
    1 ≤ (C.card : ℝ) * ε ^ (2 * p) := by
  classical
  let e : (Fin n → Fin d) ≃ Fin (p + 1) := Fintype.equivFinOfCardEq (by simp [hp])
  let proj (f : (Fin n → Fin d) → ℂ) : EuclideanSpace ℂ (Fin p) :=
    WithLp.toLp 2 (fun i => f (e.symm i.castSucc))
  have hc (x : EuclideanSpace ℂ (Fin p)) (hx : ‖x‖ ≤ 1) :
      ∃ c ∈ C, dist x (proj c) ≤ ε := by
    let z : Fin (p + 1) → ℂ := Fin.lastCases (↑(Real.sqrt (1 - ‖x‖ ^ 2))) (fun i => x i)
    let ψ (w : Fin n → Fin d) := z (e w)
    have hz : ∑ j, ‖z j‖ ^ 2 = 1 := by
      have hs : 0 ≤ 1 - ‖x‖ ^ 2 := by nlinarith [norm_nonneg x]
      rw [Fin.sum_univ_castSucc]
      simp only [z, Fin.lastCases_castSucc, Fin.lastCases_last, Complex.norm_real, Real.norm_eq_abs,
        abs_of_nonneg (Real.sqrt_nonneg _), Real.sq_sqrt hs, ← EuclideanSpace.norm_sq_eq]
      ring
    have hψ : star ψ ⬝ᵥ ψ = 1 := by
      simp only [dotProduct, Pi.star_apply, Complex.star_def, ← Complex.normSq_eq_conj_mul_self,
        ← Complex.ofReal_sum, Complex.normSq_eq_norm_sq, ψ]
      rw [e.sum_comp (fun j => ‖z j‖ ^ 2), hz, Complex.ofReal_one]
    obtain ⟨B, hB⟩ := (MPSPreparation.hasOBCRep_iff_cutRank_le hn
      ((pow_pos (NeZero.pos d) _).trans_le hD)).mpr
      (fun k => (MPSPreparation.cutRank_le_pow_half ψ k.val).trans hD)
    obtain ⟨c, hc, herr⟩ := hC B (by simpa only [hB] using hψ)
    rw [← hB] at herr
    refine ⟨c, hc, (sq_le_sq₀ dist_nonneg hε).mp ?_⟩
    rw [dist_eq_norm, EuclideanSpace.norm_sq_eq]
    calc
      _ = ∑ i : Fin p, ‖c (e.symm i.castSucc) - z i.castSucc‖ ^ 2 := by
        apply sum_congr rfl
        intro i _
        simp only [PiLp.sub_apply, proj, z, Fin.lastCases_castSucc]
        exact congrArg (fun a : ℝ => a ^ 2) (norm_sub_rev _ _)
      _ ≤ ∑ j : Fin (p + 1), ‖c (e.symm j) - z j‖ ^ 2 := by
        rw [Fin.sum_univ_castSucc]
        exact le_add_of_nonneg_right (sq_nonneg _)
      _ = ∑ w, ‖c w - ψ w‖ ^ 2 := by
        simpa [ψ] using e.symm.sum_comp (fun w => ‖c w - ψ w‖ ^ 2)
      _ ≤ _ := herr
  have hd : finrank ℝ (EuclideanSpace ℂ (Fin p)) = 2 * p := by
    rw [← finrank_mul_finrank ℝ ℂ, Complex.finrank_real_complex, finrank_euclideanSpace_fin]
  simpa only [hd, one_pow] using finite_ball_cover_volume C proj zero_le_one hε hc

end
end RigorousNN.Autoregressive.MPSPrecision
