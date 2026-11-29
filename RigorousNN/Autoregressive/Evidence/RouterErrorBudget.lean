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
