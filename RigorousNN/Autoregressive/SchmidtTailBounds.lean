/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
import RigorousNN.Autoregressive.MinimalBond
import QICLean.Analysis.Topology.MatrixRankClosed
import QICLean.Channel.Schmidt.MaximalOverlap
import TNLean.MPS.Tensor.VaryingBond.SequentialTruncation

/-!
# Approximation by finite-width linear tensorial RNNs

At each cut, the mass beyond the leading `D` Schmidt coefficients squared is
a lower bound on squared error. A single recurrent network of width `D` has
squared error at most the sum of these tails across all internal prefix cuts.
The approximating amplitude vector may have arbitrary norm.
-/

namespace RigorousNN.Autoregressive

open ManyBody Matrix TNLean.MPS.AreaLaw
open scoped BigOperators Matrix InnerProductSpace ComplexOrder

/-- The width-`D` recurrent realization class is closed in the ambient
wavefunction space. It is the intersection of finitely many closed rank
conditions on continuous matrix flattenings. -/
theorem isClosed_linearRNN_states (n D : ℕ) :
    IsClosed {φ : EuclideanSpace ℂ (Fin n → Fin 2) |
      ∃ R : LinearTensorialRNN n D, R.eval = WithLp.ofLp φ} := by
  classical
  simp only [linearTensorialRNN_iff_prefixRank_le, prefixRank, Finset.sup_le_iff,
    Finset.mem_univ, forall_const, Set.ofPred_forall]
  apply isClosed_iInter
  intro k
  apply (Matrix.isClosed_setOf_rank_le D).preimage
  exact continuous_pi fun a => continuous_pi fun b =>
    PiLp.continuous_apply 2 _ (RigorousNN.RBM.joinConfig (prefixCut n k) a b)

/-- A best finite-width recurrent approximation exists, even when its
parameters are unbounded and the requested hidden dimension is zero. -/
theorem exists_best_linearRNN {n : ℕ} (D : ℕ) (ψ : EuclideanSpace ℂ (Fin n → Fin 2)) :
    ∃ R : LinearTensorialRNN n D, ∀ R' : LinearTensorialRNN n D,
      ‖WithLp.toLp 2 R.eval - ψ‖ ≤ ‖WithLp.toLp 2 R'.eval - ψ‖ := by
  let A := {φ : EuclideanSpace ℂ (Fin n → Fin 2) |
    ∃ R : LinearTensorialRNN n D, R.eval = WithLp.ofLp φ}
  let Z : LinearTensorialRNN n D := ⟨0, fun _ _ => 0, 0⟩
  have hZ : WithLp.toLp 2 Z.eval ∈ A := ⟨Z, rfl⟩
  obtain ⟨φ, hφ, hdist⟩ := (isClosed_linearRNN_states n D).exists_infDist_eq_dist ⟨_, hZ⟩ ψ
  obtain ⟨R, hR⟩ := hφ
  refine ⟨R, fun R' => ?_⟩
  have hmem : WithLp.toLp 2 R'.eval ∈ A := ⟨R', rfl⟩
  have h := Metric.infDist_le_dist_of_mem (x := ψ) hmem
  rw [hR, WithLp.toLp_ofLp, ← dist_eq_norm, dist_comm φ, ← hdist]
  simpa only [dist_eq_norm, norm_sub_rev ψ] using h

/-- Discarded marginal eigenvalue mass for a unit vector and a rank budget. -/
noncomputable def schmidtTail {n : ℕ} (ψ : EuclideanSpace ℂ (Fin n → Fin 2))
    (S : Finset (Fin n)) (D : ℕ) : ℝ :=
  1 - (regionState_isHermitian (X := fun _ => Fin 2) S ψ).kyFanNorm D

/-- The one-cut error lower bound is homogeneous in the candidate vector,
which need not be normalized. -/
theorem schmidtTail_le_error {n D : ℕ} (S : Finset (Fin n))
    (ψ φ : EuclideanSpace ℂ (Fin n → Fin 2)) (hψ : ‖ψ‖ = 1)
    (hr : (cutMatrix S φ).rank ≤ D) :
    schmidtTail ψ S D ≤ ‖φ - ψ‖ ^ 2 := by
  classical
  let m := (regionState_isHermitian (X := fun _ => Fin 2) S ψ).kyFanNorm D
  have hm : 0 ≤ m := (regionState_posSemidef S ψ).kyFanNorm_nonneg D
  have hov : ‖inner ℂ ψ φ‖ ≤ Real.sqrt m * ‖φ‖ := by
    by_cases hφ : φ = 0
    · simp [hφ]
    have hn : ‖φ‖ ≠ 0 := norm_ne_zero_iff.mpr hφ
    let U := LinearIsometryEquiv.piLpCongrLeft 2 ℂ ℂ (cutEquiv (fun _ : Fin n => Fin 2) S)
    let φ' := (‖φ‖ : ℂ)⁻¹ • φ
    have hunit : ‖U φ'‖ = 1 := by simp [φ', norm_smul, hn]
    have hmat (ξ : EuclideanSpace ℂ (Fin n → Fin 2)) :
        schmidtCoeffMatrix (WithLp.ofLp (U ξ)) = cutMatrix S ξ := by ext; rfl
    have hr' : (schmidtCoeffMatrix (WithLp.ofLp (U φ'))).rank ≤ D := by
      rw [hmat]
      change (cutMatrix S (((‖φ‖ : ℂ)⁻¹) • (WithLp.ofLp φ))).rank ≤ D
      have hc (a : ℂ) (g : (Fin n → Fin 2) → ℂ) :
          cutMatrix S (a • g) = a • cutMatrix S g := rfl
      rw [hc]
      rw [Matrix.rank_smul_of_mem_nonZeroDivisors _
        (mem_nonZeroDivisors_of_ne_zero (inv_ne_zero (by exact_mod_cast hn)))]
      exact hr
    have h := Matrix.normSq_inner_le_kyFanNorm (U ψ) (U φ') hunit D hr'
    rw [U.inner_map_map, hmat] at h
    have heq : m =
        (Matrix.posSemidef_self_mul_conjTranspose (cutMatrix S ψ)).isHermitian.kyFanNorm D := by
      dsimp [m]
      congr 1
    rw [← heq] at h
    have hle := Real.le_sqrt_of_sq_le h
    simpa [φ', inner_smul_right, norm_mul, abs_of_nonneg (norm_nonneg φ),
      ← div_eq_inv_mul, div_le_iff₀ (lt_of_le_of_ne (norm_nonneg φ) hn.symm)] using hle
  have hre : (inner ℂ ψ φ).re ≤ Real.sqrt m * ‖φ‖ :=
    (Complex.re_le_norm _).trans hov
  rw [norm_sub_rev, norm_sub_sq (𝕜 := ℂ), hψ]
  change 1 - m ≤ 1 ^ 2 - 2 * (inner ℂ ψ φ).re + ‖φ‖ ^ 2
  nlinarith [Real.sq_sqrt hm, sq_nonneg (‖φ‖ - Real.sqrt m)]

/-- Rescaling the final readout implements a global complex rescaling without
changing the hidden dimension or the transition matrices. -/
def LinearTensorialRNN.rescale {n D : ℕ} (R : LinearTensorialRNN n D) (c : ℂ) :
    LinearTensorialRNN n D := {R with readout := c • R.readout}

theorem LinearTensorialRNN.eval_rescale {n D : ℕ} (R : LinearTensorialRNN n D) (c : ℂ) :
    (R.rescale c).eval = c • R.eval := by
  funext v
  have h (k : ℕ) (hk : k ≤ n) : (R.rescale c).hiddenState v k hk = R.hiddenState v k hk := by
    induction k with
    | zero => rfl
    | succ k ih => rw [hiddenState, hiddenState, ih]; rfl
  rw [eval, h]
  exact dotProduct_smul c _ _

/-- Normalizing a nonzero approximant to a unit target gives squared fidelity
at least one minus its original squared Euclidean error. -/
private theorem normalized_fidelity_ge {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℂ E]
    (u v : E) (hu : ‖u‖ = 1) (hv : v ≠ 0) :
    1 - ‖v - u‖ ^ 2 ≤ ‖inner ℂ u ((‖v‖ : ℂ)⁻¹ • v)‖ ^ 2 := by
  let w := (‖v‖ : ℂ)⁻¹ • v
  have hn : (‖v‖ : ℂ) ≠ 0 := by exact_mod_cast norm_ne_zero_iff.mpr hv
  have hscale : (‖v‖ : ℂ) • w = v := by simp [w, smul_smul, hn]
  have hre : (inner ℂ u v).re = ‖v‖ * (inner ℂ u w).re := by
    calc (inner ℂ u v).re = (inner ℂ u ((‖v‖ : ℂ) • w)).re := by rw [hscale]
         _ = _ := by rw [inner_smul_right]; simp
  rw [norm_sub_rev, norm_sub_sq (𝕜 := ℂ), hu]
  change 1 - (1 ^ 2 - 2 * (inner ℂ u v).re + ‖v‖ ^ 2) ≤ ‖inner ℂ u w‖ ^ 2
  rw [hre]
  have h := pow_le_pow_left₀ (abs_nonneg _) (Complex.abs_re_le_norm (inner ℂ u w)) 2
  rw [sq_abs] at h
  nlinarith [sq_nonneg (‖v‖ - (inner ℂ u w).re)]

/-- Every recurrent state of width `D` incurs each individual prefix tail. -/
theorem linearRNN_prefixTail_le_error {n D : ℕ}
    (ψ : EuclideanSpace ℂ (Fin n → Fin 2)) (hψ : ‖ψ‖ = 1) (R : LinearTensorialRNN n D)
    (k : ℕ) :
    schmidtTail ψ (prefixCut n k) D ≤ ‖WithLp.toLp 2 R.eval - ψ‖ ^ 2 := by
  apply schmidtTail_le_error _ _ _ hψ
  change ManyBody.cutRank (prefixCut n k) R.eval ≤ D
  rw [← rank_bipartitionMatrix_eq_cutRank]
  exact linearTensorialRNN_schmidtRank_le R k

/-- The actual projected wavefunction: apply the leading-`D` marginal
projections of the original state from the rightmost internal prefix to the
leftmost. Eigenvalue ties use the chosen Hermitian eigenbasis. -/
noncomputable def prefixSpectralProjection {n : ℕ} (D : ℕ)
    (ψ : EuclideanSpace ℂ (Fin n → Fin 2)) : EuclideanSpace ℂ (Fin n → Fin 2) :=
  sequentialTruncation (fun k => (regionState_isHermitian (X := fun _ => Fin 2)
    (interval n 0 k) ψ).leadingEigenprojection D) (n - 1) ψ

/-- Sequential projection onto the leading prefix marginal eigenspaces
constructs one width-`D` recurrent model achieving the sum of discarded masses.
The unit target may be arbitrary, and `D ≥ 1`. -/
theorem exists_linearRNN_error_le_sum_prefixTails {n D : ℕ}
    (ψ : EuclideanSpace ℂ (Fin n → Fin 2)) (hψ : ‖ψ‖ = 1) (hD : 1 ≤ D) :
    ∃ R : LinearTensorialRNN n D, WithLp.toLp 2 R.eval = prefixSpectralProjection D ψ ∧
      ‖WithLp.toLp 2 R.eval - ψ‖ ^ 2 ≤ ∑ k ∈ Finset.Ico 1 n, schmidtTail ψ (prefixCut n k) D := by
  classical
  let P : ∀ k : ℕ, LeftBlockMatrix n 2 k := fun k =>
    (regionState_isHermitian (X := fun _ => Fin 2) (interval n 0 k) ψ).leadingEigenprojection D
  let φ := sequentialTruncation P (n-1) ψ
  have hspec (k : ℕ) := (regionState_isHermitian (X := fun _ => Fin 2)
    (interval n 0 k) ψ).leadingEigenprojection_spec D
  have hP (k : ℕ) : IsStarProjection (P k) :=
    ⟨(hspec k).2.1, Matrix.isHermitian_iff_isSelfAdjoint.mp (hspec k).1⟩
  have hr (k : ℕ) :
      (cutMatrix (interval n 0 k) φ).rank ≤ D := by
    rcases Nat.eq_zero_or_pos k with rfl | hk
    · exact (rank_cutMatrix_zero_le φ).trans hD
    rcases le_or_gt n k with hnk | hkn
    · exact (rank_cutMatrix_le_one_of_le hnk φ).trans hD
    exact ((sequentialTruncation_prefix_rank_error P ψ hP).1 k hk hkn).trans
      ((hspec k).2.2.2.1.trans_le (min_le_left _ _))
  have hinterval (k : ℕ) : prefixCut n k = interval n 0 k := by
    ext; simp [prefixCut, interval]
  have hrank : prefixRank (WithLp.ofLp φ) ≤ D := by
    exact Finset.sup_le fun k _ => by
      rw [rank_bipartitionMatrix_eq_cutRank, hinterval]
      exact hr k
  obtain ⟨R, hR⟩ := (linearTensorialRNN_iff_prefixRank_le _).mpr hrank
  refine ⟨R, congrArg (WithLp.toLp 2) hR, ?_⟩
  rw [hR, WithLp.toLp_ofLp]
  have hh : ‖φ - ψ‖ ^ 2 ≤ ∑ k ∈ Finset.Ico 1 n,
      (1 - (regionState_isHermitian (X := fun _ => Fin 2) (interval n 0 k) ψ).kyFanNorm D) :=
    norm_sequentialTruncation_leadingEigenprojection_sub_sq_le ψ hψ D
  exact hh.trans_eq (Finset.sum_congr rfl fun k _ => by rw [schmidtTail, hinterval])

/-- A single width-`D` network has squared error within `n-1` of every
competing network's squared error, without a best-approximant assumption. -/
theorem exists_quasioptimal_linearRNN {n D : ℕ}
    (ψ : EuclideanSpace ℂ (Fin n → Fin 2)) (hψ : ‖ψ‖ = 1) (hD : 1 ≤ D) :
    ∃ R : LinearTensorialRNN n D, WithLp.toLp 2 R.eval = prefixSpectralProjection D ψ ∧
      ∀ R' : LinearTensorialRNN n D,
        ‖WithLp.toLp 2 R.eval - ψ‖ ^ 2 ≤ (↑(n - 1) : ℝ) * ‖WithLp.toLp 2 R'.eval - ψ‖ ^ 2 := by
  obtain ⟨R, hproj, hR⟩ := exists_linearRNN_error_le_sum_prefixTails ψ hψ hD
  refine ⟨R, hproj, fun R' => hR.trans ?_⟩
  calc ∑ k ∈ Finset.Ico 1 n, schmidtTail ψ (prefixCut n k) D
      ≤ ∑ _k ∈ Finset.Ico 1 n, ‖WithLp.toLp 2 R'.eval - ψ‖ ^ 2 :=
        Finset.sum_le_sum fun k _ => linearRNN_prefixTail_le_error ψ hψ R' k
    _ = _ := by simp [nsmul_eq_mul]

/-- If the total discarded mass is less than one, a unit-norm recurrent
state of the same width captures at least one minus that mass in squared
fidelity. Only the final readout needs normalization. -/
theorem exists_unit_linearRNN_fidelity_ge {n D : ℕ}
    (ψ : EuclideanSpace ℂ (Fin n → Fin 2)) (hψ : ‖ψ‖ = 1) (hD : 1 ≤ D)
    (hδ : (∑ k ∈ Finset.Ico 1 n, schmidtTail ψ (prefixCut n k) D) < 1) :
    ∃ R : LinearTensorialRNN n D, ‖WithLp.toLp 2 R.eval‖ = 1 ∧
      1 - (∑ k ∈ Finset.Ico 1 n, schmidtTail ψ (prefixCut n k) D) ≤
        ‖inner ℂ ψ (WithLp.toLp 2 R.eval)‖ ^ 2 := by
  obtain ⟨R, _, hR⟩ := exists_linearRNN_error_le_sum_prefixTails ψ hψ hD
  let v := WithLp.toLp 2 R.eval
  have hv : v ≠ 0 := by
    intro hz
    change ‖v - ψ‖ ^ 2 ≤ _ at hR
    rw [hz, zero_sub, norm_neg, hψ, one_pow] at hR
    exact hδ.not_ge hR
  let c := (‖v‖ : ℂ)⁻¹
  refine ⟨R.rescale c, ?_, ?_⟩
  · rw [LinearTensorialRNN.eval_rescale]
    exact norm_smul_inv_norm (𝕜 := ℂ) hv
  · rw [LinearTensorialRNN.eval_rescale]
    exact (sub_le_sub_left hR 1).trans (normalized_fidelity_ge ψ v hψ hv)

end RigorousNN.Autoregressive
