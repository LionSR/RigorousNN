/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
import QICLean.Channel.Schmidt.MaximalOverlap
import RigorousNN.Autoregressive.Transformer

/-!
# Robust approximation barriers at a flat Schmidt cut

The half-chain amplitude matrix of the normalized, two-head volume-law transformer has
Gram matrix `2⁻ᴸ I`. Projecting onto the column space of a candidate state bounds the
squared overlap by its Schmidt rank times `2⁻ᴸ` times its squared norm. Consequently,
any open MPS or linear tensorial RNN of width `D` has squared approximation error at
least `1 - D / 2^L` on this state. A periodic MPS crosses two bonds, giving the bound
`1 - D² / 2^L`.
-/

open scoped BigOperators Matrix ComplexOrder

namespace RigorousNN.Autoregressive

open RigorousNN.RBM

/-- Splitting a bit configuration at an arbitrary cut is a bijection. -/
def cutConfigEquiv {n : ℕ} (S : Finset (Fin n)) :
    ((↥S → Fin 2) × (↥Sᶜ → Fin 2)) ≃ (Fin n → Fin 2) where
  toFun p := joinConfig S p.1 p.2
  invFun v := (fun j => v j, fun j => v j)
  left_inv p := by
    apply Prod.ext <;> funext j
    · simp [joinConfig, j.property]
    · simp [joinConfig, Finset.mem_compl.mp j.property]
  right_inv v := by
    funext i
    simp [joinConfig]

/-- A bound on the largest squared Schmidt coefficient controls the overlap with every
low-rank candidate, including unnormalized candidates. -/
theorem cut_overlap_bound_of_gram_le {a b : Type*} [Fintype a] [Fintype b] [DecidableEq a]
    (C B : Matrix a b ℂ) (γ : ℝ) (hC : ((γ : ℂ) • 1 - C * Cᴴ).PosSemidef) :
    ‖(Cᴴ * B).trace‖ ^ 2 ≤ γ * B.rank * ‖Matrix.toEuclid B‖ ^ 2 := by
  classical
  let P := (Matrix.isHermitian_mul_conjTranspose_self B).supportProj
  have hP : P.IsHermitian := (Matrix.isHermitian_mul_conjTranspose_self B).supportProj_isHermitian
  have hPP : P * P = P := (Matrix.isHermitian_mul_conjTranspose_self B).supportProj_idem
  have hPB : P * B = B := Matrix.supportProj_mul_conjTranspose_mul_self B
  have htrP : P.trace.re = (B.rank : ℝ) := by
    rw [show P.trace = ((B * Bᴴ).rank : ℂ) from
      (Matrix.isHermitian_mul_conjTranspose_self B).supportProj_trace,
      Matrix.rank_self_mul_conjTranspose, Complex.natCast_re]
  have hPpos : P.PosSemidef := by
    simpa only [hP.eq, hPP] using Matrix.posSemidef_self_mul_conjTranspose P
  have htr := (Complex.nonneg_iff.mp (hPpos.trace_mul_nonneg hC)).1
  rw [Matrix.mul_sub, Matrix.trace_sub, Complex.sub_re, Matrix.mul_smul,
    Matrix.mul_one, Matrix.trace_smul, smul_eq_mul, Complex.re_ofReal_mul, htrP] at htr
  have hPC : ‖Matrix.toEuclid (P * C)‖ ^ 2 ≤ γ * B.rank := by
    rw [Matrix.normSq_toEuclid, Matrix.conjTranspose_mul, hP.eq, Matrix.mul_assoc,
      ← Matrix.mul_assoc P P C, hPP, Matrix.trace_mul_comm Cᴴ (P * C), Matrix.mul_assoc]
    exact sub_nonneg.mp htr
  have hpair : (Cᴴ * B).trace = inner (𝕜 := ℂ) (Matrix.toEuclid (P * C))
      (Matrix.toEuclid B) := by
    rw [Matrix.inner_toEuclid, Matrix.conjTranspose_mul, hP.eq, Matrix.mul_assoc, hPB]
  calc
    _ ≤ (‖Matrix.toEuclid (P * C)‖ * ‖Matrix.toEuclid B‖) ^ 2 := by
      rw [hpair]
      exact pow_le_pow_left₀ (norm_nonneg _) (norm_inner_le_norm _ _) 2
    _ ≤ _ := by rw [mul_pow]; gcongr

/-- Equality to a scalar identity is the special case of a full flat Schmidt spectrum. -/
theorem flatCut_overlap_bound {a b : Type*} [Fintype a] [Fintype b] [DecidableEq a]
    (C B : Matrix a b ℂ) (γ : ℝ) (hC : C * Cᴴ = (γ : ℂ) • 1) :
    ‖(Cᴴ * B).trace‖ ^ 2 ≤ γ * B.rank * ‖Matrix.toEuclid B‖ ^ 2 :=
  cut_overlap_bound_of_gram_le C B γ (by rw [hC, sub_self]; exact Matrix.PosSemidef.zero)

private abbrev stateVector {n : ℕ} (ψ : (Fin n → Fin 2) → ℂ) :
    EuclideanSpace ℂ (Fin n → Fin 2) := WithLp.toLp 2 ψ

private lemma cut_trace_eq_inner {n : ℕ} (S : Finset (Fin n)) (φ ψ : (Fin n → Fin 2) → ℂ) :
    ((bipartitionMatrix S φ)ᴴ * bipartitionMatrix S ψ).trace =
      inner (𝕜 := ℂ) (stateVector φ) (stateVector ψ) := by
  rw [← Matrix.inner_toEuclid, EuclideanSpace.inner_eq_star_dotProduct,
    EuclideanSpace.inner_eq_star_dotProduct]
  exact Fintype.sum_equiv (cutConfigEquiv S) _ _ (fun _ => rfl)

private lemma cut_norm_sq {n : ℕ} (S : Finset (Fin n)) (ψ : (Fin n → Fin 2) → ℂ) :
    ‖Matrix.toEuclid (bipartitionMatrix S ψ)‖ ^ 2 = ‖stateVector ψ‖ ^ 2 := by
  rw [EuclideanSpace.norm_sq_eq, EuclideanSpace.norm_sq_eq]
  exact Fintype.sum_equiv (cutConfigEquiv S) _ _ (fun _ => rfl)

/-- A spectral cap on a cut gives a squared-overlap budget in wavefunction coordinates. -/
theorem cut_overlap_le {n r : ℕ} (S : Finset (Fin n)) (u ψ : (Fin n → Fin 2) → ℂ)
    (γ : ℝ) (hγ : 0 ≤ γ)
    (hG : ((γ : ℂ) • 1 - bipartitionMatrix S u * (bipartitionMatrix S u)ᴴ).PosSemidef)
    (hr : (bipartitionMatrix S ψ).rank ≤ r) :
    ‖∑ v, star (u v) * ψ v‖ ^ 2 ≤ γ * r * ∑ v, ‖ψ v‖ ^ 2 := by
  have h := cut_overlap_bound_of_gram_le (bipartitionMatrix S u) (bipartitionMatrix S ψ) γ hG
  rw [cut_trace_eq_inner, cut_norm_sq, EuclideanSpace.norm_sq_eq,
    EuclideanSpace.inner_eq_star_dotProduct] at h
  calc
    _ ≤ γ * (bipartitionMatrix S ψ).rank * ∑ v, ‖ψ v‖ ^ 2 := by
      simpa [dotProduct, stateVector, mul_comm] using h
    _ ≤ _ := by gcongr

/-- The normalized half-chain reduced density matrix of the two-head transformer is
exactly `2⁻ᴸ I`. -/
theorem volumeLawTransformer_flat_cut (L : ℕ) :
    let M := bipartitionMatrix (leftHalf L) (volumeLawTransformer L).eval
    M * Mᴴ = (((2 : ℝ) ^ L)⁻¹ : ℂ) • 1 := by
  let R := bipartitionMatrix (leftHalf L) (volumeLawRBM L).eval
  have hM : bipartitionMatrix (leftHalf L) (volumeLawTransformer L).eval =
      ((2 : ℂ) ^ L)⁻¹ • R := by
    ext i j
    simp [R, bipartitionMatrix, volumeLawTransformer_eval, pow_mul, Complex.invSqrtTwo_sq]
  change bipartitionMatrix _ _ * (bipartitionMatrix _ _)ᴴ = _
  rw [hM, Matrix.conjTranspose_smul, Matrix.smul_mul, Matrix.mul_smul,
    show R * Rᴴ = ((2 ^ L : ℕ) : ℂ) • 1 from volumeLawRBM_bipartition_mul_conjTranspose L,
    smul_smul, smul_smul]
  congr 1
  push_cast
  simp

/-- Squared overlap of the two-head transformer with a candidate of half-chain
Schmidt rank at most `r`. For a normalized candidate the right-hand side is `r/2^L`. -/
theorem volumeLawTransformer_overlap_le {L r : ℕ} (ψ : (Fin (2 * L) → Fin 2) → ℂ)
    (hψ : (bipartitionMatrix (leftHalf L) ψ).rank ≤ r) :
    ‖∑ v, star ((volumeLawTransformer L).eval v) * ψ v‖ ^ 2 ≤
      (r : ℝ) / 2 ^ L * ∑ v, ‖ψ v‖ ^ 2 := by
  rw [div_eq_inv_mul]
  apply cut_overlap_le (leftHalf L) _ _ _ (by positivity) _ hψ
  rw [volumeLawTransformer_flat_cut]
  push_cast
  simpa only [sub_self] using (Matrix.PosSemidef.zero : (0 : Matrix _ _ ℂ).PosSemidef)

/-- Completing the square converts a homogeneous overlap budget into a squared-error
lower bound against a normalized target. -/
theorem squaredError_ge_of_overlap {n : ℕ} (u₀ ψ : (Fin n → Fin 2) → ℂ)
    (hu₀ : ∑ v, ‖u₀ v‖ ^ 2 = 1) (t : ℝ) (ht : 0 ≤ t)
    (hψ : ‖∑ v, star (u₀ v) * ψ v‖ ^ 2 ≤ t * ∑ v, ‖ψ v‖ ^ 2) :
    1 - t ≤ ∑ v, ‖u₀ v - ψ v‖ ^ 2 := by
  let u := stateVector u₀
  let w := stateVector ψ
  have hu : ‖u‖ ^ 2 = 1 := by
    rw [EuclideanSpace.norm_sq_eq]
    exact hu₀
  have hpair : ‖inner (𝕜 := ℂ) u w‖ ^ 2 ≤ t * ‖w‖ ^ 2 := by
    simpa [w, u, EuclideanSpace.inner_eq_star_dotProduct, EuclideanSpace.norm_sq_eq,
      dotProduct, stateVector, mul_comm] using hψ
  have hroot : ‖inner (𝕜 := ℂ) u w‖ ≤ Real.sqrt t * ‖w‖ := by
    apply (sq_le_sq₀ (norm_nonneg _) (mul_nonneg (Real.sqrt_nonneg _) (norm_nonneg _))).mp
    rw [mul_pow, Real.sq_sqrt ht]
    exact hpair
  have hre := (Complex.re_le_norm (inner (𝕜 := ℂ) u w)).trans hroot
  rw [show (∑ v, ‖u₀ v - ψ v‖ ^ 2) = ‖u - w‖ ^ 2 from
    (EuclideanSpace.norm_sq_eq (u - w)).symm, @norm_sub_sq ℂ, hu]
  change 1 - t ≤ 1 - 2 * (inner (𝕜 := ℂ) u w).re + ‖w‖ ^ 2
  nlinarith [sq_nonneg (‖w‖ - Real.sqrt t), Real.sq_sqrt ht]

/-- Absolute squared error for an arbitrary unnormalized candidate. Every choice of global
scale is included by choosing the scaled wavefunction as `ψ`. -/
theorem volumeLawTransformer_error_ge {L r : ℕ} (ψ : (Fin (2 * L) → Fin 2) → ℂ)
    (hψ : (bipartitionMatrix (leftHalf L) ψ).rank ≤ r) :
    1 - (r : ℝ) / 2 ^ L ≤ ∑ v, ‖(volumeLawTransformer L).eval v - ψ v‖ ^ 2 := by
  exact squaredError_ge_of_overlap _ _ (volumeLawTransformer L).norm_sq_eq_one _ (by positivity)
    (volumeLawTransformer_overlap_le ψ hψ)

/-- Bond dimension `D` bounds squared-error accuracy on the volume-law state even for
site-dependent open-boundary cores. -/
theorem volumeLawTransformer_openMPS_error_ge {L D : ℕ} (A : OpenMPS (2 * L) D) :
    1 - (D : ℝ) / 2 ^ L ≤ ∑ v, ‖(volumeLawTransformer L).eval v - A.eval v‖ ^ 2 :=
  volumeLawTransformer_error_ge _ (openMPS_schmidtRank_le A L)

/-- Hidden dimension `D` yields the same obstruction for the linear tensorial RNN. -/
theorem volumeLawTransformer_linearRNN_error_ge {L D : ℕ} (A : LinearTensorialRNN (2 * L) D) :
    1 - (D : ℝ) / 2 ^ L ≤ ∑ v, ‖(volumeLawTransformer L).eval v - A.eval v‖ ^ 2 :=
  volumeLawTransformer_error_ge _ (linearTensorialRNN_schmidtRank_le A L)

/-- Periodic MPS cross two bonds and have effective rank bound `D²`. -/
theorem volumeLawTransformer_periodicMPS_error_ge {L D : ℕ} (A : MPSTensor 2 D) :
    1 - (D : ℝ) ^ 2 / 2 ^ L ≤ ∑ v, ‖(volumeLawTransformer L).eval v - A.mpv v‖ ^ 2 := by
  exact_mod_cast volumeLawTransformer_error_ge _ (mps_schmidtRank_le L D A)


/-- A diagonal open MPS sums `D` product states, with arbitrary complex coefficients. -/
def OpenMPS.ofProductSum {n D : ℕ} (c : Fin D → ℂ)
    (f : Fin D → Fin n → Fin 2 → ℂ) : OpenMPS n D where
  leftVec := c
  tensors i s := Matrix.diagonal (fun j => f j i s)
  rightVec _ := 1

theorem OpenMPS.ofProductSum_eval {n D : ℕ} (c : Fin D → ℂ)
    (f : Fin D → Fin n → Fin 2 → ℂ) (v : Fin n → Fin 2) :
    (OpenMPS.ofProductSum c f).eval v = ∑ j, c j * ∏ i, f j i (v i) := by
  have hp : ∀ (k : ℕ) (hk : k ≤ n) (j : Fin D),
      (OpenMPS.ofProductSum c f).prefixVec v k hk j =
        c j * ∏ i : Fin k, f j (Fin.castLE hk i) (v (Fin.castLE hk i)) := by
    intro k
    induction k with
    | zero => simp [OpenMPS.prefixVec, OpenMPS.ofProductSum]
    | succ k ih =>
      intro hk j
      rw [OpenMPS.prefixVec, show (OpenMPS.ofProductSum c f).tensors ⟨k, hk⟩ (v ⟨k, hk⟩) =
        Matrix.diagonal (fun j => f j ⟨k, hk⟩ (v ⟨k, hk⟩)) from rfl,
        Matrix.vecMul_diagonal, ih, Fin.prod_univ_castSucc, mul_assoc]
      rfl
  unfold OpenMPS.eval dotProduct
  apply Finset.sum_congr rfl
  intro j _
  rw [hp]
  change (c j * ∏ i, f j i (v i)) * 1 = _
  rw [mul_one]

private def walshRowFactor {L : ℕ} (a : ↥(leftHalf L) → Fin 2)
    (i : Fin (2 * L)) (s : Fin 2) : ℂ :=
  if h : i ∈ leftHalf L then
    if a ⟨i, h⟩ = s then 1 else 0
  else
    (-1 : ℂ) ^ ((a (leftHalfEquiv L ((rightHalfEquiv L).symm
      ⟨i, Finset.mem_compl.mpr h⟩)) : ℕ) * (s : ℕ))

private lemma walshRowFactor_prod {L : ℕ} (a : ↥(leftHalf L) → Fin 2) (v : Fin (2 * L) → Fin 2) :
    (∏ i, walshRowFactor a i (v i)) =
      if a = (fun i : ↥(leftHalf L) => v i.val) then (volumeLawRBM L).eval v else 0 := by
  classical
  by_cases ha : a = (fun i : ↥(leftHalf L) => v i.val)
  · subst a
    rw [ite_eq_left rfl, ← Finset.prod_mul_prod_compl (leftHalf L)]
    have hleft : (∏ i ∈ leftHalf L,
        walshRowFactor (fun j : ↥(leftHalf L) => v j.val) i (v i)) = 1 :=
      Finset.prod_eq_one (fun _ hi => by simp [walshRowFactor, hi])
    rw [hleft, one_mul, ← Finset.prod_coe_sort, volumeLawRBM_eval,
      ← Finset.prod_pow_eq_pow_sum]
    symm
    refine Fintype.prod_equiv (rightHalfEquiv L) _ _ fun i => ?_
    have hni := Finset.mem_compl.mp ((rightHalfEquiv L) i).property
    simp [walshRowFactor, hni]
    rfl
  · rw [ite_eq_right ha]
    obtain ⟨i, hi⟩ : ∃ i : ↥(leftHalf L), a i ≠ v i := Function.ne_iff.mp ha
    exact Finset.prod_eq_zero (Finset.mem_univ i.val) (by simp [walshRowFactor, i.property, hi])

/-- Retain precisely the Walsh rows indexed by `rows`. Each retained row is a product state,
so diagonal tensors suffice to represent the truncation at all cuts simultaneously. -/
private theorem exists_rowTruncated_openMPS {L D : ℕ}
    (rows : Finset (↥(leftHalf L) → Fin 2)) (hc : rows.card = D) :
    ∃ A : OpenMPS (2 * L) D, ∀ v,
      A.eval v = if (fun i : ↥(leftHalf L) => v i) ∈ rows
        then (volumeLawTransformer L).eval v else 0 := by
  classical
  let e : Fin D ≃ ↥rows := (Fintype.equivFinOfCardEq (by simpa using hc)).symm
  let c : ℂ := Complex.invSqrtTwo ^ (2 * L)
  refine ⟨OpenMPS.ofProductSum (fun _ => c) (fun j => walshRowFactor (e j).val), ?_⟩
  intro v
  rw [OpenMPS.ofProductSum_eval]
  simp_rw [walshRowFactor_prod]
  let a : ↥(leftHalf L) → Fin 2 := fun i => v i
  change (∑ j, c * (if (e j).val = a then (volumeLawRBM L).eval v else 0)) = _
  by_cases ha : a ∈ rows
  · rw [ite_eq_left ha, Finset.sum_eq_single (e.symm ⟨a, ha⟩)]
    · simp [c, volumeLawTransformer_eval]
    · intro j _ hj
      have hne : (e j).val ≠ a := by
        intro he
        exact hj ((e.eq_symm_apply).mpr (Subtype.ext he))
      simp [hne]
    · simp
  · rw [ite_eq_right ha]
    apply Finset.sum_eq_zero
    intro j _
    have hne : (e j).val ≠ a := fun h => ha (h ▸ (e j).property)
    simp [hne]

/-- The best squared error over all bond-`D` open MPS is exactly `1 - D/2^L`
throughout the compression regime, including zero bonds and exact reproduction at full rank. -/
theorem volumeLawTransformer_openMPS_optimal_error {L D : ℕ} (hD : D ≤ 2 ^ L) :
    IsLeast {e : ℝ | ∃ A : OpenMPS (2 * L) D,
      e = ∑ v, ‖(volumeLawTransformer L).eval v - A.eval v‖ ^ 2}
      (1 - (D : ℝ) / 2 ^ L) := by
  classical
  let S := leftHalf L
  have hleft : Fintype.card (↥S → Fin 2) = 2 ^ L := by
    rw [Fintype.card_fun, Fintype.card_fin, ← Fintype.card_congr (leftHalfEquiv L),
      Fintype.card_fin]
  have hright : Fintype.card (↥Sᶜ → Fin 2) = 2 ^ L := by
    rw [Fintype.card_fun, Fintype.card_fin, ← Fintype.card_congr (rightHalfEquiv L),
      Fintype.card_fin]
  obtain ⟨rows, _, hc⟩ := Finset.exists_subset_card_eq
    (s := (Finset.univ : Finset (↥S → Fin 2))) (n := D) (by simpa [hleft] using hD)
  obtain ⟨A, heval⟩ := exists_rowTruncated_openMPS rows hc
  refine ⟨⟨A, ?_⟩, ?_⟩
  · let c := ((2 : ℝ) ^ L)⁻¹
    have hmag v : ‖(volumeLawTransformer L).eval v‖ = c := by
      simp [volumeLawTransformer_eval, volumeLawRBM_eval, pow_mul, Complex.invSqrtTwo_sq, c]
    let err := fun v => ‖(volumeLawTransformer L).eval v - A.eval v‖ ^ 2
    have hrow (a : ↥S → Fin 2) (b : ↥Sᶜ → Fin 2) :
        err (joinConfig S a b) = if a ∈ rows then 0 else c ^ 2 := by
      have hres : (fun i : ↥S => joinConfig S a b i) = a := by
        funext i
        simp [joinConfig, i.property]
      dsimp only [err]
      rw [heval, hres]
      split_ifs <;> simp [hmag]
    change 1 - (D : ℝ) / 2 ^ L = ∑ v, err v
    rw [← Fintype.sum_equiv (cutConfigEquiv S) (fun p => err (joinConfig S p.1 p.2))
      err (fun _ => rfl), Fintype.sum_prod_type]
    simp_rw [hrow]
    rw [← Finset.sum_add_sum_compl rows]
    have hon : (∑ a ∈ rows, ∑ _b : ↥Sᶜ → Fin 2, if a ∈ rows then 0 else c ^ 2) = 0 :=
      Finset.sum_eq_zero fun a ha => by simp [ha]
    rw [hon, zero_add]
    have hoff : (∑ a ∈ rowsᶜ, ∑ _b : ↥Sᶜ → Fin 2, if a ∈ rows then 0 else c ^ 2) =
        ∑ _a ∈ rowsᶜ, (2 ^ L : ℝ) * c ^ 2 :=
      Finset.sum_congr rfl fun a ha => by
        simp only [ite_eq_right (Finset.mem_compl.mp ha), Finset.sum_const, Finset.card_univ,
          nsmul_eq_mul, hright, Nat.cast_pow, Nat.cast_ofNat]
    rw [hoff, Finset.sum_const, nsmul_eq_mul, Finset.card_compl, hleft, hc, Nat.cast_sub hD]
    push_cast
    dsimp only [c]
    field_simp
  · rintro x ⟨A', rfl⟩
    exact volumeLawTransformer_openMPS_error_ge A'

/-- Exact optimum for width-`D` linear tensorial RNNs, by the parameter-level
open-MPS equivalence. -/
theorem volumeLawTransformer_linearRNN_optimal_error {L D : ℕ} (hD : D ≤ 2 ^ L) :
    IsLeast {e : ℝ | ∃ A : LinearTensorialRNN (2 * L) D,
      e = ∑ v, ‖(volumeLawTransformer L).eval v - A.eval v‖ ^ 2}
      (1 - (D : ℝ) / 2 ^ L) := by
  obtain ⟨⟨A, hA⟩, _⟩ := volumeLawTransformer_openMPS_optimal_error hD
  refine ⟨⟨openMPSLinearRNNEquiv _ _ A, by simpa using hA⟩, ?_⟩
  rintro x ⟨rnn, rfl⟩
  exact volumeLawTransformer_linearRNN_error_ge rnn

end RigorousNN.Autoregressive
