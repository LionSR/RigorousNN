/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
import Mathlib.Analysis.MeanInequalities

/-!
# Power-law scaling of the loss and the compute-optimal allocation

A *scaling law* models the loss of a trained model as a function of the number of parameters
`N` and the number of training tokens `D`. This file treats the parametric form

`L(N, D) = E + A / N ^ α + B / D ^ β`

of Hoffmann et al. (arXiv:2203.15556, Approach 3) and the single power law `(c / x) ^ α` of
Kaplan et al. (arXiv:2001.08361). The form of the law is an assumption; the theorems are
consequences of it.

## Main definitions

* `LossLaw` — the five constants `E, A, B, α, β`; `LossLaw.loss`.
* `LossLaw.paramExponent`, `LossLaw.dataExponent`, `LossLaw.lossExponent` — the exponents
  `β / (α + β)`, `α / (α + β)` and `α β / (α + β)`.
* `LossLaw.frontier K` — the loss `E + c · K ^ (-α β / (α + β))` on the efficient frontier at
  budget `K = N · D`.
* `LossLaw.optParams`, `LossLaw.optTokens` — the allocation `N = G · K ^ (β / (α + β))`,
  `D = G⁻¹ · K ^ (α / (α + β))` with `G = (α A / (β B)) ^ (1 / (α + β))`.
* `powerLaw c α x` — the single power law `(c / x) ^ α`; `perplexity L = exp L`.

## Main results

* `LossLaw.frontier_le_loss` — every allocation with `N · D = K` has loss at least
  `frontier K`.
* `LossLaw.loss_eq_frontier_of_balanced` — the bound is attained when
  `α · A / N ^ α = β · B / D ^ β`.
* `LossLaw.balanced_of_loss_eq_frontier` — and only then.
* `LossLaw.optParams_mul_optTokens`, `LossLaw.loss_opt` — the closed-form allocation spends
  exactly the budget and attains the frontier.
* `LossLaw.reducibleFrontier_mul`, `LossLaw.reducibleFrontier_halve` — multiplying the budget
  by `k` multiplies the reducible loss on the frontier by `k ^ (-α β / (α + β))`; halving it
  costs a factor `2 ^ ((α + β) / (α β))`.
* `powerLaw_mul`, `powerLaw_halve` — the same for a single power law; with exponent `1 / q`
  halving the loss costs a factor `2 ^ q` in the argument.
* `le_rpow_natDiv`, `rpow_natDiv_le`, `rpow_neg_natDiv_le`, `le_rpow_neg_natDiv` — bounds on
  rational powers from inequalities between natural powers, used for numerical statements.
-/

namespace RigorousNN
namespace Scaling

/-! ## Rational powers from natural powers -/

/-- `(x ^ (p / q)) ^ q = x ^ p` for natural `p`, `q ≠ 0` and `x ≥ 0`. -/
theorem rpow_natDiv_pow {x : ℝ} (hx : 0 ≤ x) (p : ℕ) {q : ℕ} (hq : q ≠ 0) :
    (x ^ ((p : ℝ) / q)) ^ q = x ^ p := by
  have hq' : (q : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr hq
  rw [← Real.rpow_natCast, ← Real.rpow_mul hx, div_mul_cancel₀ _ hq', Real.rpow_natCast]

/-- Lower bound on a rational power: `y ^ q ≤ x ^ p` gives `y ≤ x ^ (p / q)`. -/
theorem le_rpow_natDiv {x y : ℝ} (hx : 0 ≤ x) {p q : ℕ} (hq : q ≠ 0)
    (h : y ^ q ≤ x ^ p) : y ≤ x ^ ((p : ℝ) / q) := by
  have h0 : 0 ≤ x ^ ((p : ℝ) / q) := Real.rpow_nonneg hx _
  refine le_of_pow_le_pow_left₀ hq h0 ?_
  rw [rpow_natDiv_pow hx p hq]
  exact h

/-- Upper bound on a rational power: `x ^ p ≤ y ^ q` with `y ≥ 0` gives `x ^ (p / q) ≤ y`. -/
theorem rpow_natDiv_le {x y : ℝ} (hx : 0 ≤ x) (hy : 0 ≤ y) {p q : ℕ} (hq : q ≠ 0)
    (h : x ^ p ≤ y ^ q) : x ^ ((p : ℝ) / q) ≤ y := by
  refine le_of_pow_le_pow_left₀ hq hy ?_
  rw [rpow_natDiv_pow hx p hq]
  exact h

/-- Upper bound on a negative rational power: `y ^ q ≤ x ^ p` gives `x ^ (-(p / q)) ≤ y⁻¹`. -/
theorem rpow_neg_natDiv_le {x y : ℝ} (hx : 0 ≤ x) (hy : 0 < y) {p q : ℕ} (hq : q ≠ 0)
    (h : y ^ q ≤ x ^ p) : x ^ (-((p : ℝ) / q)) ≤ y⁻¹ := by
  rw [Real.rpow_neg hx]
  exact inv_anti₀ hy (le_rpow_natDiv hx hq h)

/-- Lower bound on a negative rational power: `x ^ p ≤ y ^ q` gives `y⁻¹ ≤ x ^ (-(p / q))`. -/
theorem le_rpow_neg_natDiv {x y : ℝ} (hx : 0 < x) (hy : 0 ≤ y) {p q : ℕ} (hq : q ≠ 0)
    (h : x ^ p ≤ y ^ q) : y⁻¹ ≤ x ^ (-((p : ℝ) / q)) := by
  rw [Real.rpow_neg hx.le]
  exact inv_anti₀ (Real.rpow_pos_of_pos hx _) (rpow_natDiv_le hx.le hy hq h)

/-! ## A single power law -/

/-- The power law `(c / x) ^ α` of Kaplan et al. -/
noncomputable def powerLaw (c α x : ℝ) : ℝ := (c / x) ^ α

/-- Perplexity of a cross-entropy loss measured in nats per token. -/
noncomputable def perplexity (L : ℝ) : ℝ := Real.exp L

theorem perplexity_lt_perplexity {L L' : ℝ} : perplexity L < perplexity L' ↔ L < L' :=
  Real.exp_lt_exp

/-- A loss lower by `δ` nats divides the perplexity by `exp δ`. -/
theorem perplexity_sub (L δ : ℝ) : perplexity (L - δ) = perplexity L / Real.exp δ :=
  Real.exp_sub L δ

/-- Multiplying the argument of a power law by `k` multiplies the loss by `k ^ (-α)`. -/
theorem powerLaw_mul {c x k : ℝ} (hc : 0 ≤ c) (hx : 0 < x) (hk : 0 < k) (α : ℝ) :
    powerLaw c α (k * x) = k ^ (-α) * powerLaw c α x := by
  unfold powerLaw
  have h : c / (k * x) = k⁻¹ * (c / x) := by field_simp
  rw [h, Real.mul_rpow (inv_nonneg.mpr hk.le) (div_nonneg hc hx.le), Real.inv_rpow hk.le,
    Real.rpow_neg hk.le]

/-- With exponent `1 / q`, halving the loss costs a factor `2 ^ q` in the argument. -/
theorem powerLaw_halve {c x : ℝ} (hc : 0 ≤ c) (hx : 0 < x) {q : ℕ} (hq : q ≠ 0) :
    powerLaw c (1 / q) ((2 : ℝ) ^ q * x) = powerLaw c (1 / q) x / 2 := by
  rw [powerLaw_mul hc hx (by positivity)]
  have h2 : ((2 : ℝ) ^ q) ^ (-(1 / (q : ℝ))) = 2⁻¹ := by
    have hq' : (q : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr hq
    rw [← Real.rpow_natCast, ← Real.rpow_mul (by norm_num)]
    have : (q : ℝ) * -(1 / (q : ℝ)) = -1 := by field_simp
    rw [this, Real.rpow_neg (by norm_num), Real.rpow_one]
  rw [h2]
  ring

/-! ## The two-term law -/

/-- Constants of the law `L(N, D) = E + A / N ^ α + B / D ^ β`. -/
structure LossLaw where
  /-- Irreducible loss. -/
  E : ℝ
  /-- Coefficient of the model-size term. -/
  A : ℝ
  /-- Coefficient of the data term. -/
  B : ℝ
  /-- Exponent of the model-size term. -/
  α : ℝ
  /-- Exponent of the data term. -/
  β : ℝ

namespace LossLaw

variable (l : LossLaw)

/-- The four constants `A, B, α, β` are positive. -/
structure Pos : Prop where
  A_pos : 0 < l.A
  B_pos : 0 < l.B
  α_pos : 0 < l.α
  β_pos : 0 < l.β

/-- The model-size term `A / N ^ α`. -/
noncomputable def paramTerm (N : ℝ) : ℝ := l.A * N ^ (-l.α)

/-- The data term `B / D ^ β`. -/
noncomputable def dataTerm (D : ℝ) : ℝ := l.B * D ^ (-l.β)

/-- The loss `E + A / N ^ α + B / D ^ β`. -/
noncomputable def loss (N D : ℝ) : ℝ := l.E + l.paramTerm N + l.dataTerm D

/-- Exponent of the optimal model size in the budget: `β / (α + β)`. -/
noncomputable def paramExponent : ℝ := l.β / (l.α + l.β)

/-- Exponent of the optimal number of tokens in the budget: `α / (α + β)`. -/
noncomputable def dataExponent : ℝ := l.α / (l.α + l.β)

/-- Exponent of the reducible loss on the frontier: `α β / (α + β)`. -/
noncomputable def lossExponent : ℝ := l.α * l.β / (l.α + l.β)

/-- Coefficient of the reducible loss on the frontier. -/
noncomputable def frontierCoeff : ℝ :=
  (l.α + l.β) * (l.A / l.β) ^ l.paramExponent * (l.B / l.α) ^ l.dataExponent

/-- Reducible loss on the efficient frontier at budget `K = N · D`. -/
noncomputable def reducibleFrontier (K : ℝ) : ℝ := l.frontierCoeff * K ^ (-l.lossExponent)

/-- Loss on the efficient frontier at budget `K = N · D`. -/
noncomputable def frontier (K : ℝ) : ℝ := l.E + l.reducibleFrontier K

/-- The scale `G = (α A / (β B)) ^ (1 / (α + β))` of the optimal allocation. -/
noncomputable def scale : ℝ := (l.α * l.A / (l.β * l.B)) ^ (1 / (l.α + l.β))

/-- Optimal number of parameters at budget `K`. -/
noncomputable def optParams (K : ℝ) : ℝ := l.scale * K ^ l.paramExponent

/-- Optimal number of tokens at budget `K`. -/
noncomputable def optTokens (K : ℝ) : ℝ := l.scale⁻¹ * K ^ l.dataExponent

theorem paramExponent_add_dataExponent (h : l.Pos) : l.paramExponent + l.dataExponent = 1 := by
  have hs : l.α + l.β ≠ 0 := (add_pos h.α_pos h.β_pos).ne'
  unfold paramExponent dataExponent
  field_simp
  ring

variable {l}

theorem paramTerm_nonneg (h : l.Pos) {N : ℝ} (hN : 0 ≤ N) : 0 ≤ l.paramTerm N :=
  mul_nonneg h.A_pos.le (Real.rpow_nonneg hN _)

theorem dataTerm_nonneg (h : l.Pos) {D : ℝ} (hD : 0 ≤ D) : 0 ≤ l.dataTerm D :=
  mul_nonneg h.B_pos.le (Real.rpow_nonneg hD _)

/-- The weighted geometric mean of the two reducible terms is the frontier value. -/
theorem geomMean_eq_reducibleFrontier (h : l.Pos) {N D : ℝ} (hN : 0 < N) (hD : 0 < D) :
    (l.paramTerm N / l.paramExponent) ^ l.paramExponent *
        (l.dataTerm D / l.dataExponent) ^ l.dataExponent = l.reducibleFrontier (N * D) := by
  obtain ⟨hA, hB, hα, hβ⟩ := h
  have hs : 0 < l.α + l.β := add_pos hα hβ
  have e1 : l.paramTerm N / l.paramExponent = (l.α + l.β) * (l.A / l.β) * N ^ (-l.α) := by
    unfold paramTerm paramExponent
    field_simp
  have e2 : l.dataTerm D / l.dataExponent = (l.α + l.β) * (l.B / l.α) * D ^ (-l.β) := by
    unfold dataTerm dataExponent
    field_simp
  have x1 : -l.α * l.paramExponent = -l.lossExponent := by
    unfold paramExponent lossExponent
    field_simp
  have x2 : -l.β * l.dataExponent = -l.lossExponent := by
    unfold dataExponent lossExponent
    field_simp
  have hsum : l.paramExponent + l.dataExponent = 1 :=
    l.paramExponent_add_dataExponent ⟨hA, hB, hα, hβ⟩
  rw [e1, e2, Real.mul_rpow (by positivity) (Real.rpow_nonneg hN.le _),
    Real.mul_rpow hs.le (by positivity), ← Real.rpow_mul hN.le, x1,
    Real.mul_rpow (by positivity) (Real.rpow_nonneg hD.le _),
    Real.mul_rpow hs.le (by positivity), ← Real.rpow_mul hD.le, x2]
  unfold reducibleFrontier frontierCoeff
  rw [Real.mul_rpow hN.le hD.le]
  have hpow : (l.α + l.β) ^ l.paramExponent * (l.α + l.β) ^ l.dataExponent = l.α + l.β := by
    rw [← Real.rpow_add hs, hsum, Real.rpow_one]
  linear_combination ((l.A / l.β) ^ l.paramExponent * N ^ (-l.lossExponent) *
    ((l.B / l.α) ^ l.dataExponent * D ^ (-l.lossExponent))) * hpow

/-- **Efficient frontier.** Every allocation of the budget `K = N · D` has loss at least
`frontier K`. -/
theorem frontier_le_loss (h : l.Pos) {N D : ℝ} (hN : 0 < N) (hD : 0 < D) :
    l.frontier (N * D) ≤ l.loss N D := by
  have hs : 0 < l.α + l.β := add_pos h.α_pos h.β_pos
  have hw1 : 0 < l.paramExponent := div_pos h.β_pos hs
  have hw2 : 0 < l.dataExponent := div_pos h.α_pos hs
  have hu : 0 ≤ l.paramTerm N / l.paramExponent :=
    div_nonneg (paramTerm_nonneg h hN.le) hw1.le
  have hv : 0 ≤ l.dataTerm D / l.dataExponent := div_nonneg (dataTerm_nonneg h hD.le) hw2.le
  have key := Real.geom_mean_le_arith_mean2_weighted hw1.le hw2.le hu hv
    (l.paramExponent_add_dataExponent h)
  rw [geomMean_eq_reducibleFrontier h hN hD, mul_div_cancel₀ _ hw1.ne',
    mul_div_cancel₀ _ hw2.ne'] at key
  unfold frontier loss
  linarith

/-- The frontier is attained when the two reducible terms balance:
`α · A / N ^ α = β · B / D ^ β`. -/
theorem loss_eq_frontier_of_balanced (h : l.Pos) {N D : ℝ} (hN : 0 < N) (hD : 0 < D)
    (hbal : l.α * l.paramTerm N = l.β * l.dataTerm D) : l.loss N D = l.frontier (N * D) := by
  have hs : 0 < l.α + l.β := add_pos h.α_pos h.β_pos
  have hw1 : 0 < l.paramExponent := div_pos h.β_pos hs
  have hsum := l.paramExponent_add_dataExponent h
  have hα := h.α_pos
  have hβ := h.β_pos
  have e1 : l.paramTerm N / l.paramExponent = l.paramTerm N + l.dataTerm D := by
    unfold paramExponent
    field_simp
    linear_combination hbal
  have e2 : l.dataTerm D / l.dataExponent = l.paramTerm N + l.dataTerm D := by
    unfold dataExponent
    field_simp
    linear_combination -hbal
  have hm : 0 ≤ l.paramTerm N + l.dataTerm D :=
    add_nonneg (paramTerm_nonneg h hN.le) (dataTerm_nonneg h hD.le)
  have key := geomMean_eq_reducibleFrontier h hN hD
  rw [e1, e2] at key
  unfold frontier loss
  rcases hm.eq_or_lt with hm0 | hm0
  · rw [← hm0, Real.zero_rpow hw1.ne', zero_mul] at key
    linarith
  · rw [← Real.rpow_add hm0, hsum, Real.rpow_one] at key
    linarith

/-- The frontier is attained only when the two reducible terms balance. -/
theorem balanced_of_loss_eq_frontier (h : l.Pos) {N D : ℝ} (hN : 0 < N) (hD : 0 < D)
    (heq : l.loss N D = l.frontier (N * D)) : l.α * l.paramTerm N = l.β * l.dataTerm D := by
  have hs : 0 < l.α + l.β := add_pos h.α_pos h.β_pos
  have hw1 : 0 < l.paramExponent := div_pos h.β_pos hs
  have hw2 : 0 < l.dataExponent := div_pos h.α_pos hs
  have hu : 0 ≤ l.paramTerm N / l.paramExponent :=
    div_nonneg (paramTerm_nonneg h hN.le) hw1.le
  have hv : 0 ≤ l.dataTerm D / l.dataExponent := div_nonneg (dataTerm_nonneg h hD.le) hw2.le
  have key := (Real.geom_mean_eq_arith_mean2_weighted_iff_of_pos hw1 hw2 hu hv
    (l.paramExponent_add_dataExponent h)).mp (by
      rw [geomMean_eq_reducibleFrontier h hN hD, mul_div_cancel₀ _ hw1.ne',
        mul_div_cancel₀ _ hw2.ne']
      unfold frontier loss at heq
      linarith)
  have hα := h.α_pos
  have hβ := h.β_pos
  unfold paramExponent dataExponent at key
  field_simp at key
  linear_combination key

/-- The closed-form allocation spends exactly the budget. -/
theorem optParams_mul_optTokens (h : l.Pos) {K : ℝ} (hK : 0 < K) :
    l.optParams K * l.optTokens K = K := by
  have hG : 0 < l.scale :=
    Real.rpow_pos_of_pos (div_pos (mul_pos h.α_pos h.A_pos) (mul_pos h.β_pos h.B_pos)) _
  unfold optParams optTokens
  have hKK : K ^ l.paramExponent * K ^ l.dataExponent = K := by
    rw [← Real.rpow_add hK, l.paramExponent_add_dataExponent h, Real.rpow_one]
  have hGG : l.scale * l.scale⁻¹ = 1 := mul_inv_cancel₀ hG.ne'
  linear_combination hKK + K ^ l.paramExponent * K ^ l.dataExponent * hGG

theorem optParams_pos (h : l.Pos) {K : ℝ} (hK : 0 < K) : 0 < l.optParams K :=
  mul_pos (Real.rpow_pos_of_pos
    (div_pos (mul_pos h.α_pos h.A_pos) (mul_pos h.β_pos h.B_pos)) _) (Real.rpow_pos_of_pos hK _)

theorem optTokens_pos (h : l.Pos) {K : ℝ} (hK : 0 < K) : 0 < l.optTokens K :=
  mul_pos (inv_pos.mpr (Real.rpow_pos_of_pos
    (div_pos (mul_pos h.α_pos h.A_pos) (mul_pos h.β_pos h.B_pos)) _)) (Real.rpow_pos_of_pos hK _)

/-- The closed-form allocation balances the two reducible terms. -/
theorem balanced_opt (h : l.Pos) {K : ℝ} (hK : 0 < K) :
    l.α * l.paramTerm (l.optParams K) = l.β * l.dataTerm (l.optTokens K) := by
  obtain ⟨hA, hB, hα, hβ⟩ := h
  have hs : 0 < l.α + l.β := add_pos hα hβ
  have hr : 0 < l.α * l.A / (l.β * l.B) := div_pos (mul_pos hα hA) (mul_pos hβ hB)
  have hG : 0 < l.scale := Real.rpow_pos_of_pos hr _
  have hGs : l.scale ^ (l.α + l.β) = l.α * l.A / (l.β * l.B) := by
    unfold scale
    rw [← Real.rpow_mul hr.le, one_div_mul_cancel hs.ne', Real.rpow_one]
  have hGβ : l.scale ^ l.β = l.α * l.A / (l.β * l.B) * l.scale ^ (-l.α) := by
    rw [← hGs, ← Real.rpow_add hG]
    congr 1
    ring
  have x1 : l.paramExponent * -l.α = -l.lossExponent := by
    unfold paramExponent lossExponent
    field_simp
  have x2 : l.dataExponent * -l.β = -l.lossExponent := by
    unfold dataExponent lossExponent
    field_simp
  unfold paramTerm dataTerm optParams optTokens
  rw [Real.mul_rpow hG.le (Real.rpow_nonneg hK.le _), ← Real.rpow_mul hK.le, x1,
    Real.mul_rpow (inv_nonneg.mpr hG.le) (Real.rpow_nonneg hK.le _), ← Real.rpow_mul hK.le, x2,
    Real.inv_rpow hG.le, Real.rpow_neg hG.le l.β, inv_inv, hGβ]
  field_simp

/-- **Compute-optimal allocation.** The closed-form allocation attains the frontier. -/
theorem loss_opt (h : l.Pos) {K : ℝ} (hK : 0 < K) :
    l.loss (l.optParams K) (l.optTokens K) = l.frontier K := by
  rw [loss_eq_frontier_of_balanced h (optParams_pos h hK) (optTokens_pos h hK)
    (balanced_opt h hK), optParams_mul_optTokens h hK]

/-- The closed-form allocation is optimal among all allocations of the same budget. -/
theorem loss_opt_le (h : l.Pos) {N D : ℝ} (hN : 0 < N) (hD : 0 < D) :
    l.loss (l.optParams (N * D)) (l.optTokens (N * D)) ≤ l.loss N D := by
  rw [loss_opt h (mul_pos hN hD)]
  exact frontier_le_loss h hN hD

/-- Multiplying the budget by `k` multiplies the reducible loss on the frontier by
`k ^ (-α β / (α + β))`. -/
theorem reducibleFrontier_mul (l : LossLaw) {K k : ℝ} (hK : 0 ≤ K) (hk : 0 ≤ k) :
    l.reducibleFrontier (k * K) = k ^ (-l.lossExponent) * l.reducibleFrontier K := by
  unfold reducibleFrontier
  rw [Real.mul_rpow hk hK]
  ring

/-- Halving the reducible loss on the frontier costs a factor `2 ^ ((α + β) / (α β))` in the
budget. -/
theorem reducibleFrontier_halve (h : l.Pos) {K : ℝ} (hK : 0 ≤ K) :
    l.reducibleFrontier ((2 : ℝ) ^ (1 / l.lossExponent) * K) = l.reducibleFrontier K / 2 := by
  have hs : 0 < l.α + l.β := add_pos h.α_pos h.β_pos
  have hγ : 0 < l.lossExponent := div_pos (mul_pos h.α_pos h.β_pos) hs
  rw [reducibleFrontier_mul l hK (Real.rpow_nonneg (by norm_num) _),
    ← Real.rpow_mul (by norm_num)]
  have : 1 / l.lossExponent * -l.lossExponent = -1 := by field_simp
  rw [this, Real.rpow_neg (by norm_num), Real.rpow_one]
  ring

/-- The reducible loss on the frontier decreases with the budget. -/
theorem reducibleFrontier_anti (h : l.Pos) {K K' : ℝ} (hK : 0 < K) (hKK' : K ≤ K') :
    l.reducibleFrontier K' ≤ l.reducibleFrontier K := by
  have hs : 0 < l.α + l.β := add_pos h.α_pos h.β_pos
  have hγ : 0 ≤ l.lossExponent := (div_pos (mul_pos h.α_pos h.β_pos) hs).le
  have hc : 0 ≤ l.frontierCoeff := by
    unfold frontierCoeff
    have h1 : 0 ≤ (l.A / l.β) ^ l.paramExponent := Real.rpow_nonneg (div_pos h.A_pos h.β_pos).le _
    have h2 : 0 ≤ (l.B / l.α) ^ l.dataExponent := Real.rpow_nonneg (div_pos h.B_pos h.α_pos).le _
    positivity
  unfold reducibleFrontier
  exact mul_le_mul_of_nonneg_left
    (Real.rpow_le_rpow_of_nonpos hK hKK' (neg_nonpos.mpr hγ)) hc

end LossLaw

end Scaling
end RigorousNN
