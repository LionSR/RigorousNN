/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
import RigorousNN.Scaling.Law

/-!
# The compute-efficient frontier at the critical batch size

Kaplan et al. (arXiv:2001.08361, Appendix *Empirical Model of Compute-Efficient Frontier*) model
the loss after `S` steps at the critical batch size by `L = (N_c / N) ^ α_N + (S_c / S) ^ α_S`, the
critical batch size by `B(L) = B_* / L ^ (1 / α_B)`, and the compute by `C = 6 N B(L) S`. These forms
are assumptions. Their consequences, derived here, are

* `StepLaw.powerLaw_le_loss` — the loss is at least `(C_c / C) ^ α_C`, where
  `1 / α_C = 1 / α_S + 1 / α_B + 1 / α_N` and `C_c` is the constant of the source;
* `StepLaw.compute_opt`, `StepLaw.loss_opt` — the allocation of the source, in which `N` grows like
  `C ^ (α_C / α_N)` and `S` like `C ^ (α_C / α_S)`, spends `C` and attains this loss.

The source sets a derivative to zero; the proof here is the weighted inequality between the
geometric and the arithmetic mean, which also shows that the critical point is the minimum.
-/

namespace RigorousNN
namespace Scaling

/-- Constants of the loss `(N_c / N) ^ α_N + (S_c / S) ^ α_S` and of the critical batch size
`B_* / L ^ (1 / α_B)`. -/
structure StepLaw where
  /-- Scale of the model size. -/
  Nc : ℝ
  /-- Scale of the number of steps. -/
  Sc : ℝ
  /-- Scale of the critical batch size. -/
  Bs : ℝ
  /-- Exponent of the model-size term. -/
  αN : ℝ
  /-- Exponent of the step term. -/
  αS : ℝ
  /-- Exponent of the critical batch size. -/
  αB : ℝ

namespace StepLaw

variable (l : StepLaw)

/-- All constants are positive. -/
structure Pos : Prop where
  Nc : 0 < l.Nc
  Sc : 0 < l.Sc
  Bs : 0 < l.Bs
  αN : 0 < l.αN
  αS : 0 < l.αS
  αB : 0 < l.αB

/-- The loss of a model with `N` parameters after `S` steps. -/
noncomputable def loss (N S : ℝ) : ℝ := powerLaw l.Nc l.αN N + powerLaw l.Sc l.αS S

/-- The critical batch size at the loss `L`. -/
noncomputable def batch (L : ℝ) : ℝ := l.Bs / L ^ (1 / l.αB)

/-- The compute `6 N B S` at the critical batch size of the final loss. -/
noncomputable def compute (N S : ℝ) : ℝ := 6 * N * l.batch (l.loss N S) * S

/-- The exponent of the loss in the compute. -/
noncomputable def αC : ℝ := 1 / (1 / l.αS + 1 / l.αB + 1 / l.αN)

/-- The scale of the compute. -/
noncomputable def critC : ℝ :=
  6 * l.Nc * l.Bs * l.Sc * (1 + l.αN / l.αS) ^ (1 / l.αS + 1 / l.αN) *
    (l.αS / l.αN) ^ (1 / l.αS)

/-- The compute-efficient model size. -/
noncomputable def optParams (C : ℝ) : ℝ :=
  l.Nc * ((C / l.critC) ^ (l.αC / l.αN) * (1 + l.αN / l.αS) ^ (1 / l.αN))

/-- The compute-efficient number of steps. -/
noncomputable def optSteps (C : ℝ) : ℝ :=
  l.critC / (6 * l.Nc * l.Bs) * (1 + l.αN / l.αS) ^ (-(1 / l.αN)) *
    (C / l.critC) ^ (l.αC / l.αS)

variable {l}

lemma αC_pos (h : l.Pos) : 0 < l.αC := by
  have := h.αN; have := h.αS; have := h.αB
  unfold αC; positivity

lemma critC_pos (h : l.Pos) : 0 < l.critC := by
  have := h.αN; have := h.αS; have := h.Nc; have := h.Sc; have := h.Bs
  unfold critC; positivity

/-- A power law inverted. -/
private lemma eq_mul_powerLaw_rpow {c α x : ℝ} (hc : 0 < c) (hα : 0 < α) (hx : 0 < x) :
    x = c * powerLaw c α x ^ (-(1 / α)) := by
  unfold powerLaw
  rw [← Real.rpow_mul (by positivity), show α * -(1 / α) = -1 by field_simp,
    Real.rpow_neg_one]
  field_simp

private lemma powerLaw_mul_rpow {c α u : ℝ} (hc : 0 < c) (hα : 0 < α) (hu : 0 < u) :
    powerLaw c α (c * u ^ (-(1 / α))) = u := by
  unfold powerLaw
  rw [Real.rpow_neg hu.le, div_mul_cancel_left₀ hc.ne', inv_inv, ← Real.rpow_mul hu.le,
    one_div_mul_cancel hα.ne', Real.rpow_one]

/-- The compute in terms of the two parts `u`, `w` of the loss. -/
private lemma compute_eq (h : l.Pos) {u w : ℝ} (hu : 0 < u) (hw : 0 < w) :
    l.compute (l.Nc * u ^ (-(1 / l.αN))) (l.Sc * w ^ (-(1 / l.αS))) =
      6 * l.Nc * l.Bs * l.Sc * (u + w) ^ (-(1 / l.αB)) *
        (u ^ (-(1 / l.αN)) * w ^ (-(1 / l.αS))) := by
  rw [compute, loss, powerLaw_mul_rpow h.Nc h.αN hu, powerLaw_mul_rpow h.Sc h.αS hw, batch,
    Real.rpow_neg (add_pos hu hw).le]
  ring

/-- Weighted geometric and arithmetic mean: for exponents `p`, `q` and `r = q / p`. -/
private lemma geom_le {p q u w : ℝ} (hp : 0 < p) (hq : 0 < q) (hu : 0 < u) (hw : 0 < w) :
    (1 + q / p) ^ (q + p) * (p / q) ^ q * (u + w) ^ (-(q + p)) ≤ u ^ (-p) * w ^ (-q) := by
  have hs : 0 < p + q := add_pos hp hq
  have key := Real.geom_mean_le_arith_mean2_weighted (div_pos hp hs).le (div_pos hq hs).le
    (div_pos hu (div_pos hp hs)).le (div_pos hw (div_pos hq hs)).le (by field_simp)
  rw [mul_div_cancel₀ _ (div_pos hp hs).ne', mul_div_cancel₀ _ (div_pos hq hs).ne'] at key
  have key' := Real.rpow_le_rpow (by positivity) key hs.le
  rw [Real.mul_rpow (by positivity) (by positivity), ← Real.rpow_mul (by positivity),
    ← Real.rpow_mul (by positivity), div_mul_cancel₀ _ hs.ne', div_mul_cancel₀ _ hs.ne',
    show u / (p / (p + q)) = u * (1 + q / p) by field_simp,
    show w / (q / (p + q)) = w * ((1 + q / p) * (p / q)) by field_simp,
    Real.mul_rpow hu.le (by positivity), Real.mul_rpow hw.le (by positivity),
    Real.mul_rpow (by positivity) (by positivity)] at key'
  rw [Real.rpow_neg (by positivity), Real.rpow_neg hu.le, Real.rpow_neg hw.le, ← mul_inv,
    ← div_eq_mul_inv, ← one_div, div_le_div_iff₀ (by positivity) (by positivity),
    Real.rpow_add (by positivity), add_comm q p]
  linarith

/-- **The compute-efficient frontier is a lower bound.** Whatever the model size and the number of
steps, the loss is at least `(C_c / C) ^ α_C` for the compute `C` spent. -/
theorem powerLaw_le_loss (h : l.Pos) {N S : ℝ} (hN : 0 < N) (hS : 0 < S) :
    powerLaw l.critC l.αC (l.compute N S) ≤ l.loss N S := by
  have hu : 0 < powerLaw l.Nc l.αN N := Real.rpow_pos_of_pos (div_pos h.Nc hN) _
  have hw : 0 < powerLaw l.Sc l.αS S := Real.rpow_pos_of_pos (div_pos h.Sc hS) _
  have hL : 0 < l.loss N S := add_pos hu hw
  have hB := h.Bs
  have hC : 0 < l.compute N S := by unfold compute batch; positivity
  -- It suffices to bound the compute from below at a given loss.
  suffices hmain : l.critC * l.loss N S ^ (-(1 / l.αC)) ≤ l.compute N S by
    have hdiv : l.critC / l.compute N S ≤ l.loss N S ^ (1 / l.αC) := by
      rw [div_le_iff₀ hC]
      rw [Real.rpow_neg hL.le, ← div_eq_mul_inv, div_le_iff₀ (by positivity)] at hmain
      linarith
    refine (Real.rpow_le_rpow (div_pos (critC_pos h) hC).le hdiv (αC_pos h).le).trans
      (le_of_eq ?_)
    rw [← Real.rpow_mul hL.le, one_div_mul_cancel (αC_pos h).ne', Real.rpow_one]
  have hgeom := geom_le (one_div_pos.mpr h.αN) (one_div_pos.mpr h.αS) hu hw
  have e := compute_eq h hu hw
  rw [← eq_mul_powerLaw_rpow h.Nc h.αN hN, ← eq_mul_powerLaw_rpow h.Sc h.αS hS] at e
  rw [e]
  have hr : 1 / l.αS / (1 / l.αN) = l.αN / l.αS := by field_simp
  have hr' : 1 / l.αN / (1 / l.αS) = l.αS / l.αN := by field_simp
  rw [hr, hr'] at hgeom
  have hexp : l.loss N S ^ (-(1 / l.αC)) =
      l.loss N S ^ (-(1 / l.αB)) * l.loss N S ^ (-(1 / l.αS + 1 / l.αN)) := by
    rw [← Real.rpow_add hL, αC, one_div_one_div]
    congr 1; ring
  have hK : 0 ≤ 6 * l.Nc * l.Bs * l.Sc * l.loss N S ^ (-(1 / l.αB)) := by
    have := h.Nc; have := h.Sc; positivity
  calc _ = 6 * l.Nc * l.Bs * l.Sc * l.loss N S ^ (-(1 / l.αB)) *
        ((1 + l.αN / l.αS) ^ (1 / l.αS + 1 / l.αN) * (l.αS / l.αN) ^ (1 / l.αS) *
          l.loss N S ^ (-(1 / l.αS + 1 / l.αN))) := by rw [hexp, critC]; ring
    _ ≤ _ := mul_le_mul_of_nonneg_left hgeom hK

/-- The two parts of the loss of the optimal allocation. -/
private lemma opt_eq (h : l.Pos) {C : ℝ} (hC : 0 < C) :
    let L := powerLaw l.critC l.αC C
    l.optParams C = l.Nc * (L / (1 + l.αN / l.αS)) ^ (-(1 / l.αN)) ∧
      l.optSteps C = l.Sc * (L * (l.αN / l.αS) / (1 + l.αN / l.αS)) ^ (-(1 / l.αS)) := by
  have hαN := h.αN; have hαS := h.αS; have hNc := h.Nc; have hSc := h.Sc; have hBs := h.Bs
  have hK := critC_pos h
  have hL : ∀ a : ℝ, powerLaw l.critC l.αC C ^ (-(1 / a)) = (C / l.critC) ^ (l.αC / a) := by
    intro a
    unfold powerLaw
    rw [← Real.rpow_mul (by positivity), ← inv_div C, Real.inv_rpow (by positivity),
      ← Real.rpow_neg (by positivity)]
    congr 1; ring
  have hLpos : 0 < powerLaw l.critC l.αC C := Real.rpow_pos_of_pos (div_pos hK hC) _
  have hr : 0 < l.αN / l.αS := div_pos hαN hαS
  refine ⟨?_, ?_⟩
  · rw [optParams, Real.div_rpow hLpos.le (by positivity), hL, Real.rpow_neg (by positivity)
      (1 / l.αN), div_inv_eq_mul]
  · rw [mul_div_assoc, Real.mul_rpow hLpos.le (by positivity), hL, optSteps]
    have e1 : l.critC / (6 * l.Nc * l.Bs) = l.Sc * ((1 + l.αN / l.αS) ^ (1 / l.αS) *
        (1 + l.αN / l.αS) ^ (1 / l.αN) * (l.αS / l.αN) ^ (1 / l.αS)) := by
      rw [critC, Real.rpow_add (by positivity)]
      field_simp
    have e2 : (l.αN / l.αS / (1 + l.αN / l.αS)) ^ (-(1 / l.αS)) =
        (1 + l.αN / l.αS) ^ (1 / l.αS) * (l.αS / l.αN) ^ (1 / l.αS) := by
      rw [Real.rpow_neg (by positivity), ← Real.inv_rpow (by positivity),
        ← Real.mul_rpow (by positivity) (by positivity)]
      congr 1; field_simp
    have e3 : (1 + l.αN / l.αS) ^ (1 / l.αN) * (1 + l.αN / l.αS) ^ (-(1 / l.αN)) = 1 := by
      rw [← Real.rpow_add (by positivity), add_neg_cancel, Real.rpow_zero]
    rw [e1, e2]
    linear_combination (l.Sc * (1 + l.αN / l.αS) ^ (1 / l.αS) * (l.αS / l.αN) ^ (1 / l.αS) *
      (C / l.critC) ^ (l.αC / l.αS)) * e3

/-- **The frontier is attained**: the loss of the allocation of the source is
`(C_c / C) ^ α_C`. -/
theorem loss_opt (h : l.Pos) {C : ℝ} (hC : 0 < C) :
    l.loss (l.optParams C) (l.optSteps C) = powerLaw l.critC l.αC C := by
  have hL : 0 < powerLaw l.critC l.αC C := Real.rpow_pos_of_pos (div_pos (critC_pos h) hC) _
  have hr : 0 < l.αN / l.αS := div_pos h.αN h.αS
  obtain ⟨e1, e2⟩ := opt_eq h hC
  rw [e1, e2, loss, powerLaw_mul_rpow h.Nc h.αN (by positivity),
    powerLaw_mul_rpow h.Sc h.αS (by positivity)]
  field_simp

/-- The allocation of the source spends the compute `C`. -/
theorem compute_opt (h : l.Pos) {C : ℝ} (hC : 0 < C) :
    l.compute (l.optParams C) (l.optSteps C) = C := by
  have hαN := h.αN; have hαS := h.αS; have hNc := h.Nc; have hSc := h.Sc; have hBs := h.Bs
  have hK := critC_pos h
  have hL : 0 < powerLaw l.critC l.αC C := Real.rpow_pos_of_pos (div_pos hK hC) _
  have hr : 0 < l.αN / l.αS := div_pos h.αN h.αS
  have hloss := loss_opt h hC
  rw [compute, hloss, batch, optParams, optSteps]
  have e1 : powerLaw l.critC l.αC C ^ (1 / l.αB) = (C / l.critC) ^ (-(l.αC / l.αB)) := by
    unfold powerLaw
    rw [← Real.rpow_mul (by positivity), ← inv_div C, Real.inv_rpow (by positivity),
      ← Real.rpow_neg (by positivity)]
    congr 1; ring
  have e2 : (C / l.critC) ^ (l.αC / l.αN) * (C / l.critC) ^ (l.αC / l.αB) *
      (C / l.critC) ^ (l.αC / l.αS) = C / l.critC := by
    rw [← Real.rpow_add (by positivity), ← Real.rpow_add (by positivity)]
    have : l.αC / l.αN + l.αC / l.αB + l.αC / l.αS = 1 := by
      have := h.αB
      rw [αC]; field_simp; ring
    rw [this, Real.rpow_one]
  have e3 : (1 + l.αN / l.αS) ^ (1 / l.αN) * (1 + l.αN / l.αS) ^ (-(1 / l.αN)) = 1 := by
    rw [← Real.rpow_add (by positivity), add_neg_cancel, Real.rpow_zero]
  rw [e1, Real.rpow_neg (by positivity), div_inv_eq_mul]
  have e4 : 6 * (l.Nc * ((C / l.critC) ^ (l.αC / l.αN) * (1 + l.αN / l.αS) ^ (1 / l.αN))) *
      (l.Bs * (C / l.critC) ^ (l.αC / l.αB)) * (l.critC / (6 * l.Nc * l.Bs) *
        (1 + l.αN / l.αS) ^ (-(1 / l.αN)) * (C / l.critC) ^ (l.αC / l.αS)) =
      l.critC * ((1 + l.αN / l.αS) ^ (1 / l.αN) * (1 + l.αN / l.αS) ^ (-(1 / l.αN))) *
        ((C / l.critC) ^ (l.αC / l.αN) * (C / l.critC) ^ (l.αC / l.αB) *
          (C / l.critC) ^ (l.αC / l.αS)) := by
    field_simp
  rw [e4, e2, e3, mul_one, mul_div_cancel₀ _ hK.ne']

end StepLaw

end Scaling
end RigorousNN
