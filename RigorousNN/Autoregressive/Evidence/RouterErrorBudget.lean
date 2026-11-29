/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
module

public import RigorousNN.Autoregressive.Evidence.HybridValueMinimax

/-!
# Separating address selection and coefficient estimation

After a restricted router chooses a read span `W`, it estimates the unknown
attention row and projects this estimate onto `W`. Orthogonality separates
its squared row error into the best error for these addresses and an excess
term from estimating their coefficients.
-/

@[expose] public section

namespace RigorousNN.Autoregressive.HybridValueMinimax

open scoped RealInnerProductSpace

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E] [FiniteDimensional ℝ E]

/-- Exact per-row decomposition for any estimated row and any chosen read span.
The span may depend arbitrarily on the estimate. -/
theorem restricted_router_error (W : Submodule ℝ E) (p estimate : E) :
    ‖p - W.starProjection estimate‖ ^ 2 =
      ‖p - W.starProjection p‖ ^ 2 + ‖W.starProjection (p - estimate)‖ ^ 2 := by
  have ho := W.sub_starProjection_mem_orthogonal p
  have hm := W.starProjection_apply_mem (p - estimate)
  have he : ⟪p - W.starProjection p, W.starProjection (p - estimate)⟫ = 0 :=
    (W.mem_orthogonal' _).mp ho _ hm
  have hsum : p - W.starProjection estimate =
      (p - W.starProjection p) + W.starProjection (p - estimate) := by
    rw [map_sub]
    abel
  rw [hsum, norm_add_sq_real, he]
  ring

/-- A router can lose at most its squared estimation error in addition to the
best approximation error for the addresses it actually chose. -/
theorem restricted_router_error_le (W : Submodule ℝ E) (p estimate : E) :
    ‖p - W.starProjection estimate‖ ^ 2 ≤
      ‖p - W.starProjection p‖ ^ 2 + ‖p - estimate‖ ^ 2 := by
  rw [restricted_router_error]
  gcongr
  exact W.norm_starProjection_apply_le _

omit [FiniteDimensional ℝ E] [InnerProductSpace ℝ E] in
/-- If the estimated row is optimized up to tolerance δ over admissible
coefficient vectors, its operational error exceeds any comparison vector's
true-row error by at most two estimation errors and δ. -/
theorem estimated_row_oracle_regret (p estimate chosen compare : E) (δ : ℝ)
    (hchoose : ‖estimate - chosen‖ ≤ ‖estimate - compare‖ + δ) :
    ‖p - chosen‖ ≤ ‖p - compare‖ + 2 * ‖p - estimate‖ + δ := by
  have ha := norm_sub_le_norm_sub_add_norm_sub p estimate chosen
  have hb := norm_sub_le_norm_sub_add_norm_sub estimate p compare
  rw [norm_sub_rev estimate p] at hb
  linarith

end RigorousNN.Autoregressive.HybridValueMinimax

namespace RigorousNN.Autoregressive.UniformValueResidual

open scoped BigOperators

variable {I E : Type*} [Fintype I] [DecidableEq I] [NormedAddCommGroup E] [NormedSpace ℝ E]

/-- Value contribution with the original weights on a finite set of positions. -/
def contribution (s : Finset I) (p : I → ℝ) (v : I → E) : E := ∑ i ∈ s, p i • v i

/-- Arithmetic mean of selected value vectors. Lean's total inverse makes this zero
when the set is empty. -/
noncomputable def selectedMean (s : Finset I) (v : I → E) : E := (s.card : ℝ)⁻¹ • ∑ i ∈ s, v i

/-- Total weight of the positions outside the selected set. -/
def omittedMass (s : Finset I) (p : I → ℝ) : ℝ := ∑ i ∈ sᶜ, p i

/-- Weighted mean of the omitted values, with zero for an empty or zero-mass tail. -/
noncomputable def omittedMean (s : Finset I) (p : I → ℝ) (v : I → E) : E :=
  (omittedMass s p)⁻¹ • contribution sᶜ p v

/-- Add the estimated missing mass uniformly to the selected positions. -/
noncomputable def estimate (s : Finset I) (p : I → ℝ) (v : I → E) (massEstimate : ℝ) : E :=
  contribution s p v + massEstimate • selectedMean s v

private theorem reconstruct (s : Finset I) (p : I → ℝ) (v : I → E) (hp : ∀ i, 0 ≤ p i) :
    omittedMass s p • omittedMean s p v = contribution sᶜ p v := by
  by_cases hz : omittedMass s p = 0
  · have zeroWeights := (Finset.sum_eq_zero_iff_of_nonneg
      (s := sᶜ) (f := p) (fun i _ => hp i)).mp hz
    rw [hz, zero_smul]
    exact (Finset.sum_eq_zero (fun i hi => by rw [zeroWeights i hi, zero_smul])).symm
  · rw [omittedMean, smul_smul, mul_inv_cancel₀ hz, one_smul]

private theorem raw_error (s : Finset I) (p : I → ℝ) (v : I → E) (hp : ∀ i, 0 ≤ p i) :
    contribution Finset.univ p v - contribution s p v = omittedMass s p • omittedMean s p v := by
  rw [reconstruct s p v hp]
  have split : contribution s p v + contribution sᶜ p v = contribution Finset.univ p v :=
    Finset.sum_add_sum_compl s (fun i => p i • v i)
  rw [← split]
  abel

/-- The exact vector error is the sum of an omitted-mean discrepancy and a mass
estimation error. Nonnegativity covers zero omitted mass as well. -/
theorem error_eq (s : Finset I) (p : I → ℝ) (v : I → E) (hp : ∀ i, 0 ≤ p i)
    (massEstimate : ℝ) :
    contribution Finset.univ p v - estimate s p v massEstimate =
      omittedMass s p • (omittedMean s p v - selectedMean s v) +
        (omittedMass s p - massEstimate) • selectedMean s v := by
  rw [estimate, ← sub_sub, raw_error s p v hp, smul_sub, sub_smul]
  abel

private theorem norm_error_bound {F : Type*} [NormedAddCommGroup F] [NormedSpace ℝ F]
    (a b : F) (m est : ℝ) (hm : 0 ≤ m) :
    ‖m • (a - b) + (m - est) • b‖ ≤ m * dist a b + |m - est| * ‖b‖ := by
  simpa only [norm_smul, Real.norm_eq_abs, abs_of_nonneg hm, dist_eq_norm] using
    norm_add_le (m • (a - b)) ((m - est) • b)

/-- The omitted value geometry and mass-estimation error control the output error. -/
theorem error_le (s : Finset I) (p : I → ℝ) (v : I → E) (hp : ∀ i, 0 ≤ p i)
    (massEstimate : ℝ) :
    ‖contribution Finset.univ p v - estimate s p v massEstimate‖ ≤
      omittedMass s p * dist (omittedMean s p v) (selectedMean s v) +
        |omittedMass s p - massEstimate| * ‖selectedMean s v‖ := by
  rw [error_eq s p v hp]
  exact norm_error_bound _ _ _ _ (Finset.sum_nonneg (fun i _ => hp i))

/-- Apply an arbitrary linear output map before measuring the discrepancy. -/
theorem projected_error_le {F : Type*} [NormedAddCommGroup F] [NormedSpace ℝ F]
    (L : E →ₗ[ℝ] F) (s : Finset I) (p : I → ℝ) (v : I → E) (hp : ∀ i, 0 ≤ p i)
    (massEstimate : ℝ) :
    ‖L (contribution Finset.univ p v - estimate s p v massEstimate)‖ ≤
      omittedMass s p * dist (L (omittedMean s p v)) (L (selectedMean s v)) +
        |omittedMass s p - massEstimate| * ‖L (selectedMean s v)‖ := by
  rw [error_eq s p v hp, map_add, map_smul, map_smul, map_sub]
  exact norm_error_bound _ _ _ _ (Finset.sum_nonneg (fun i _ => hp i))

/-- With exact positive missing mass, the correction strictly improves on keeping
only the original selected weights precisely when the selected mean is closer to
the omitted mean than the origin is, in the output coordinates being evaluated. -/
theorem oracle_improves_iff {F : Type*} [NormedAddCommGroup F] [NormedSpace ℝ F]
    (L : E →ₗ[ℝ] F) (s : Finset I) (p : I → ℝ) (v : I → E) (hp : ∀ i, 0 ≤ p i)
    (hm : 0 < omittedMass s p) :
    ‖L (contribution Finset.univ p v - estimate s p v (omittedMass s p))‖ <
      ‖L (contribution Finset.univ p v - contribution s p v)‖ ↔
      dist (L (omittedMean s p v)) (L (selectedMean s v)) < ‖L (omittedMean s p v)‖ := by
  rw [error_eq s p v hp, sub_self, zero_smul, add_zero, raw_error s p v hp,
    map_smul, map_smul, map_sub, norm_smul, norm_smul, Real.norm_eq_abs,
    abs_of_pos hm, dist_eq_norm]
  exact mul_lt_mul_iff_right₀ hm

end RigorousNN.Autoregressive.UniformValueResidual
