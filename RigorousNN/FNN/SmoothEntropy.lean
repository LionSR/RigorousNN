/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
module

public import RigorousNN.FNN.SmoothInterpolation
public import Mathlib.MeasureTheory.Integral.IntervalIntegral.FundThmCalculus
public import Mathlib.Analysis.SpecialFunctions.Integrals.Basic

/-!
# A finite-bit converse for smooth spline approximation

Integrals of arbitrarily selected, disjoint triangular tents have globally
one-Lipschitz derivatives. Each interval increment of the integral carries
one independent bit.
-/

@[expose] public section

namespace RigorousNN.FNN.SmoothRecovery
noncomputable section
open Set MeasureTheory
open scoped NNReal

private def tent (l r x : ℝ) := max 0 (min (x-l) (r-x))

private lemma tent_lipschitz (l r : ℝ) : LipschitzWith 1 (tent l r) := by
  have h₁ : LipschitzWith 1 (fun x : ℝ => x-l) := LipschitzWith.of_dist_le_mul fun x y => by
    simp [Real.dist_eq]
  have h₂ : LipschitzWith 1 (fun x : ℝ => r-x) := LipschitzWith.of_dist_le_mul fun x y => by
    simp only [Real.dist_eq, NNReal.coe_one, one_mul]
    rw [show r-x-(r-y) = -(x-y) by ring, abs_neg]
  change LipschitzWith 1 (fun x => max 0 (min (x-l) (r-x)))
  simpa only [max_self] using (h₁.min h₂).const_max 0

private lemma tent_integral (l r : ℝ) (hlr : l ≤ r) :
    (∫ x in l..r, tent l r x) = (r-l)^2 / 4 := by
  let mid := (l+r)/2
  have hl : l ≤ mid := by dsimp [mid]; linarith
  have hr : mid ≤ r := by dsimp [mid]; linarith
  have hcont := (tent_lipschitz l r).continuous
  rw [← intervalIntegral.integral_add_adjacent_intervals (hcont.intervalIntegrable l mid)
    (hcont.intervalIntegrable mid r)]
  have hleft : (∫ x in l..mid, tent l r x) = ∫ x in l..mid, x-l := by
    apply intervalIntegral.integral_congr
    intro x hx
    rw [uIcc_of_le hl] at hx
    dsimp [tent]
    rw [min_eq_left (by dsimp [mid] at hx; linarith [hx.2]), max_eq_right (sub_nonneg.mpr hx.1)]
  have hright : (∫ x in mid..r, tent l r x) = ∫ x in mid..r, r-x := by
    apply intervalIntegral.integral_congr
    intro x hx
    rw [uIcc_of_le hr] at hx
    dsimp [tent]
    rw [min_eq_right (by dsimp [mid] at hx; linarith [hx.1]), max_eq_right (sub_nonneg.mpr hx.2)]
  rw [hleft, hright, intervalIntegral.integral_sub (f := fun x : ℝ => x) (g := fun _ => l)
    (continuous_id.intervalIntegrable _ _) (continuous_const.intervalIntegrable _ _),
    intervalIntegral.integral_sub (f := fun _ => r) (g := fun x : ℝ => x)
    (continuous_const.intervalIntegrable _ _) (continuous_id.intervalIntegrable _ _)]
  simp [mid, intervalIntegral.integral_const, smul_eq_mul]
  ring

private def leftEnd {n : ℕ} (i : Fin (n + 1)) : ℝ := i.val / (n + 1:ℝ)

private def rightEnd {n : ℕ} (i : Fin (n + 1)) : ℝ := (i.val+1) / (n + 1:ℝ)

private lemma ends {n : ℕ} (i : Fin (n + 1)) :
    0 ≤ leftEnd i ∧ leftEnd i ≤ rightEnd i ∧ rightEnd i ≤ 1 := by
  have h : (0:ℝ) < n + 1 := by positivity
  refine ⟨by dsimp [leftEnd]; positivity, (div_le_div_iff_of_pos_right h).mpr (by linarith), ?_⟩
  exact (div_le_one h).mpr (by exact_mod_cast i.isLt)

private def choiceTent {n : ℕ} (b : Fin (n + 1) → Bool) (i : Fin (n + 1)) (x : ℝ) :=
  if b i then tent (leftEnd i) (rightEnd i) x else 0

private def slope {n : ℕ} (b : Fin (n + 1) → Bool) (x : ℝ) : ℝ :=
  Finset.univ.sup' Finset.univ_nonempty (fun i => choiceTent b i x)

private theorem slope_lipschitz {n : ℕ} (b : Fin (n + 1) → Bool) : LipschitzWith 1 (slope b) := by
  apply LipschitzWith.of_le_add_mul
  intro x y
  obtain ⟨i, _, hx⟩ := Finset.univ.exists_mem_eq_sup' Finset.univ_nonempty
    (fun i => choiceTent b i x)
  have hy : choiceTent b i y ≤ slope b y :=
    Finset.le_sup' (fun j => choiceTent b j y) (Finset.mem_univ i)
  have hl : LipschitzWith 1 (choiceTent b i) := by
    change LipschitzWith 1 (fun x => if b i then tent (leftEnd i) (rightEnd i) x else 0)
    cases h : b i
    · simpa using (LipschitzWith.const' (α := ℝ) (K := 1) (0:ℝ))
    · simpa using tent_lipschitz (leftEnd i) (rightEnd i)
  have hd := hl.dist_le_mul x y
  rw [Real.dist_eq] at hd
  change Finset.univ.sup' _ _ ≤ _
  rw [hx]
  linarith [le_abs_self (choiceTent b i x - choiceTent b i y)]

private theorem slope_on_cell {n : ℕ} (b : Fin (n + 1) → Bool) (i : Fin (n + 1)) {x : ℝ}
    (hx : x ∈ Icc (leftEnd i) (rightEnd i)) : slope b x = choiceTent b i x := by
  apply le_antisymm (Finset.sup'_le _ _ ?_) (Finset.le_sup' _ (Finset.mem_univ _))
  intro j _
  by_cases he : j = i
  · simp [he]
  have h₀ : 0 ≤ choiceTent b i x := by
    cases h : b i <;> simp [choiceTent, h, tent]
  apply le_trans _ h₀
  cases h : b j
  · simp [choiceTent, h]
  · simp only [choiceTent, h, ↓reduceIte, tent, max_le_iff, le_refl, true_and]
    rcases lt_or_gt_of_ne he with hlt | hgt
    · apply (min_le_right _ _).trans
      have he : rightEnd j ≤ leftEnd i := by
        apply (div_le_div_iff_of_pos_right (by positivity : (0:ℝ)<n + 1)).mpr
        exact_mod_cast hlt
      linarith [hx.1]
    · apply (min_le_left _ _).trans
      have he : rightEnd i ≤ leftEnd j := by
        apply (div_le_div_iff_of_pos_right (by positivity : (0:ℝ)<n + 1)).mpr
        exact_mod_cast hgt
      linarith [hx.2]

private theorem slope_range {n : ℕ} (b : Fin (n + 1) → Bool) (x : ℝ) :
    slope b x ∈ Icc 0 1 := by
  have hb (i : Fin (n + 1)) : choiceTent b i x ∈ Icc 0 1 := by
    cases h : b i
    · simp [choiceTent, h]
    · simp only [choiceTent, h, ↓reduceIte, tent, mem_Icc]
      refine ⟨le_max_left _ _, max_le zero_le_one ?_⟩
      obtain ⟨hl, _, hr⟩ := ends i
      linarith [min_le_left (x-leftEnd i) (rightEnd i-x), min_le_right (x-leftEnd i) (rightEnd i-x)]
  exact ⟨(hb 0).1.trans (Finset.le_sup' (fun i => choiceTent b i x) (Finset.mem_univ 0)),
    Finset.sup'_le _ _ fun i _ => (hb i).2⟩

private def integratedTents {n : ℕ} (b : Fin (n + 1) → Bool) (x : ℝ) : ℝ := ∫ t in 0..x, slope b t

private theorem integrated_smooth {n : ℕ} (b : Fin (n + 1) → Bool) :
    SmoothOnUnit 1 (integratedTents b) := by
  have hd (x : ℝ) : HasDerivAt (integratedTents b) (slope b x) x :=
    ((slope_lipschitz b).continuous.integral_hasStrictDerivAt 0 x).hasDerivAt
  refine ⟨fun x _ => (hd x).continuousAt.continuousWithinAt,
    fun x _ => (hd x).differentiableAt.differentiableWithinAt, ?_⟩
  simpa only [funext fun x => (hd x).deriv] using (slope_lipschitz b).lipschitzOnWith (s := Ioo 0 1)

private theorem integrated_bounded {n : ℕ} (b : Fin (n + 1) → Bool) :
    MapsTo (integratedTents b) (Icc 0 1) (Icc 0 1) := by
  intro x hx
  have h := (slope_lipschitz b).continuous.intervalIntegrable (μ := volume) 0 x
  exact ⟨intervalIntegral.integral_nonneg hx.1 (fun t _ => (slope_range b t).1),
    (intervalIntegral.integral_mono_on hx.1 h (continuous_const.intervalIntegrable _ _)
      (fun t _ => (slope_range b t).2)).trans (by simpa using hx.2)⟩

private theorem integrated_increment {n : ℕ} (b : Fin (n + 1) → Bool) (i : Fin (n + 1)) :
    integratedTents b (rightEnd i) - integratedTents b (leftEnd i) =
      if b i then 1 / (4*(n + 1:ℝ)^2) else 0 := by
  have hc := (slope_lipschitz b).continuous
  have h := intervalIntegral.integral_add_adjacent_intervals (μ := volume)
    (hc.intervalIntegrable 0 (leftEnd i))
    (hc.intervalIntegrable (leftEnd i) (rightEnd i))
  unfold integratedTents
  rw [show (∫ t in 0..rightEnd i, slope b t) - (∫ t in 0..leftEnd i, slope b t) =
    ∫ t in leftEnd i..rightEnd i, slope b t by linarith]
  have he : (∫ x in leftEnd i..rightEnd i, slope b x) =
      ∫ x in leftEnd i..rightEnd i, choiceTent b i x := by
    apply intervalIntegral.integral_congr
    intro x hx
    exact slope_on_cell b i (by rwa [uIcc_of_le (ends i).2.1] at hx)
  rw [he]
  cases hb : b i
  · simp [choiceTent, hb]
  · simp only [choiceTent, hb, ↓reduceIte]
    rw [tent_integral _ _ (ends i).2.1]
    dsimp [leftEnd, rightEnd]
    field_simp
    ring


/-- A codebook for the unit-range class with one-Lipschitz derivative needs
at least `2^(n+1)` codewords to achieve strict error `1/(8(n+1)²)`. This
converse applies to all decoders, with no network or regularity assumption. -/
theorem smooth_codebook_lower {C : Type*} [Fintype C] (n : ℕ) (decode : C → ℝ → ℝ)
    (hcover : ∀ f, SmoothOnUnit 1 f → MapsTo f (Icc 0 1) (Icc 0 1) →
      ∃ c, ∀ x ∈ Icc 0 1, |decode c x - f x| < 1 / (8 * (n + 1 : ℝ) ^ 2)) :
    2 ^ (n + 1) ≤ Fintype.card C := by
  classical
  choose enc henc using fun b : Fin (n + 1) → Bool =>
    hcover (integratedTents b) (integrated_smooth b) (integrated_bounded b)
  have hinj : Function.Injective enc := by
    intro b c hbc
    have recover (i : Fin (n + 1))
        (hl : integratedTents b (leftEnd i) = integratedTents c (leftEnd i)) : b i = c i := by
      have hx : rightEnd i ∈ Icc 0 1 :=
        ⟨(ends i).1.trans (ends i).2.1, (ends i).2.2⟩
      have hb := abs_lt.mp (henc b _ hx)
      have hc := abs_lt.mp (henc c _ hx)
      rw [hbc] at hb
      have hb' := integrated_increment b i
      have hc' := integrated_increment c i
      have hsep : 1 / (4 * (n + 1 : ℝ) ^ 2) = 2 * (1 / (8 * (n + 1 : ℝ) ^ 2)) := by
        field_simp
        norm_num
      cases hbᵢ : b i <;> cases hcᵢ : c i <;> try rfl
      all_goals
        simp only [hbᵢ, hcᵢ, Bool.false_eq_true, ↓reduceIte] at hb' hc'
        exfalso
        linarith [hb.1, hb.2, hc.1, hc.2]
    have same (i : Fin (n + 1)) :
        integratedTents b (leftEnd i) = integratedTents c (leftEnd i) := by
      induction i using Fin.induction with
      | zero => simp [leftEnd, integratedTents]
      | succ j ih =>
        have he := recover j.castSucc ih
        have hb := integrated_increment b j.castSucc
        have hc := integrated_increment c j.castSucc
        rw [he] at hb
        have hnext : leftEnd j.succ = rightEnd j.castSucc := by simp [leftEnd, rightEnd]
        rw [hnext]
        linarith
    funext i
    exact recover i (same i)
  simpa using Fintype.card_le_of_injective enc hinj

/-- In particular, a fixed binary representation needs at least `n+1` bits.
The order in the accuracy matches the explicit shared spline code. -/
theorem smooth_bit_budget_lower (n B : ℕ) (decode : (Fin B → Bool) → ℝ → ℝ)
    (hcover : ∀ f, SmoothOnUnit 1 f → MapsTo f (Icc 0 1) (Icc 0 1) →
      ∃ c, ∀ x ∈ Icc 0 1, |decode c x - f x| < 1 / (8 * (n + 1 : ℝ) ^ 2)) :
    n + 1 ≤ B := by
  have h := smooth_codebook_lower n decode hcover
  simp only [Fintype.card_fun, Fintype.card_bool, Fintype.card_fin] at h
  exact (Nat.pow_le_pow_iff_right (by decide : 1 < 2)).mp h

end
end RigorousNN.FNN.SmoothRecovery
