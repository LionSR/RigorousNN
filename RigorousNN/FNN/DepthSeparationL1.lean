/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
import Mathlib.Analysis.SpecialFunctions.Integrals.Basic
import Mathlib.Analysis.SpecialFunctions.Trigonometric.Inverse
import Mathlib.MeasureTheory.Integral.Prod
import Mathlib.MeasureTheory.Constructions.Pi
import RigorousNN.FNN.SemialgebraicNetwork

/-!
# Depth Separation in `L¹` (Telgarsky, Theorem 1.1)

For all `k ≥ 1` and `d ≥ 1` there is a ReLU network on `ℝᵈ` with `2 k³ + 8` layers,
`3 k³ + 12` nodes and at most `4 + d` distinct parameters whose `L¹([0, 1]ᵈ)` distance to each
of the following functions is at least `1 / 16` (the source has `1 / 64`):

* functions computed by at most `2ᵏ / (t α β)` gates of type `(t, α, β)` in at most `k`
  layers (`telgarsky_semialgebraic`);
* linear combinations of at most `t` decision trees with at most `2 ^ (k³) / t` nodes each
  (`telgarsky_decision_trees`).

The two parts are combined in `telgarsky_depth_separation`.

## The argument

Let `f = tent^[K]` and `h = 2 ^ (-K)`. Then `f (x + h) = 1 - f x` on `[0, 1 - h]`
(`tent_iterate_add`). If `g` stays on one side of the level `1 / 2` between `x` and `x + h`,
one of the two errors `|f - g|` at `x` and `x + h` is at least `|f x - 1 / 2|`. Integrating
over `x`, and discarding an interval of length `h` for every crossing of `g`, gives
`∫ |f - g| ≥ 1 / 8 - (number of crossings + 1) / 2 ^ (K + 2)`
(`sawtooth_integral_error`). The case of dimension `d` follows by Fubini's theorem
(`sawtooth_cube_error`). The same bound applies to all ReLU layers of the library
(`relu_depth_separation_L1`).
-/

open scoped BigOperators
open MeasureTheory Set

namespace RigorousNN
namespace FNN

open RigorousNN.NN
open scoped RigorousNN.NN.Layer

/-! ## The iterated tent map -/

lemma continuous_tent : Continuous tent := by
  unfold tent NN.relu
  fun_prop

/-- The triangle wave of period `2` that is equal to `|y|` on `[-1, 1]`. -/
private noncomputable def wave (y : ℝ) : ℝ := Real.arccos (Real.cos (Real.pi * y)) / Real.pi

private lemma wave_of_mem {y : ℝ} (h0 : 0 ≤ y) (h1 : y ≤ 1) : wave y = y := by
  have hπ := Real.pi_pos
  rw [wave, Real.arccos_cos (by positivity) (by nlinarith)]
  field_simp

private lemma tent_iterate_eq_wave (K : ℕ) {x : ℝ} (h0 : 0 ≤ x) (h1 : x ≤ 1) :
    tent^[K] x = wave (2 ^ K * x) := by
  induction K generalizing x with
  | zero => simpa using (wave_of_mem h0 h1).symm
  | succ K ih =>
    obtain ⟨ht0, ht1⟩ := tent_mem_unit h0 h1
    rw [Function.iterate_succ_apply, ih ht0 ht1]
    rcases le_total x (1 / 2) with h | h
    · rw [tent_of_le_half h0 h]
      ring_nf
    · rw [tent_of_ge_half h, wave, wave]
      have : Real.pi * (2 ^ K * (2 - 2 * x)) =
          ((2 ^ K : ℕ) : ℝ) * (2 * Real.pi) - Real.pi * (2 ^ (K + 1) * x) := by
        push_cast; ring
      rw [this, Real.cos_nat_mul_two_pi_sub]

/-- **Half a period flips the sawtooth**: `f (x + 2 ^ (-K)) = 1 - f x` for `f = tent^[K]`. -/
theorem tent_iterate_add (K : ℕ) {x : ℝ} (h0 : 0 ≤ x) (h1 : x + (1 / 2) ^ K ≤ 1) :
    tent^[K] (x + (1 / 2) ^ K) = 1 - tent^[K] x := by
  have hh : (0 : ℝ) < (1 / 2) ^ K := by positivity
  rw [tent_iterate_eq_wave K (by linarith) h1, tent_iterate_eq_wave K h0 (by linarith), wave,
    wave]
  have : Real.pi * (2 ^ K * (x + (1 / 2) ^ K)) = Real.pi * (2 ^ K * x) + Real.pi := by
    rw [mul_add, ← mul_pow]; norm_num; ring
  rw [this, Real.cos_add_pi, Real.arccos_neg]
  field_simp

/-- The tent map preserves the integral over `[0, 1]`. -/
lemma integral_comp_tent {φ : ℝ → ℝ} (hφ : Continuous φ) :
    ∫ x in (0 : ℝ)..1, φ (tent x) = ∫ x in (0 : ℝ)..1, φ x := by
  have hc : Continuous fun x => φ (tent x) := hφ.comp continuous_tent
  rw [← intervalIntegral.integral_add_adjacent_intervals (b := 1 / 2)
    (hc.intervalIntegrable _ _) (hc.intervalIntegrable _ _)]
  have e1 : ∫ x in (0 : ℝ)..(1 / 2), φ (tent x) = ∫ x in (0 : ℝ)..(1 / 2), φ (2 * x) := by
    refine intervalIntegral.integral_congr fun x hx => ?_
    rw [uIcc_of_le (by norm_num)] at hx
    simp only [tent_of_le_half hx.1 hx.2]
  have e2 : ∫ x in (1 / 2 : ℝ)..1, φ (tent x) = ∫ x in (1 / 2 : ℝ)..1, φ (2 - 2 * x) := by
    refine intervalIntegral.integral_congr fun x hx => ?_
    rw [uIcc_of_le (by norm_num)] at hx
    simp only [tent_of_ge_half hx.1]
  rw [e1, e2, intervalIntegral.integral_comp_mul_left _ two_ne_zero,
    intervalIntegral.integral_comp_sub_mul _ two_ne_zero]
  norm_num
  ring

lemma integral_abs_tent_iterate_sub_half (K : ℕ) :
    ∫ x in (0 : ℝ)..1, |tent^[K] x - 1 / 2| = 1 / 4 := by
  have h : ∀ φ : ℝ → ℝ, Continuous φ →
      ∫ x in (0 : ℝ)..1, φ (tent^[K] x) = ∫ x in (0 : ℝ)..1, φ x := by
    induction K with
    | zero => exact fun φ _ => rfl
    | succ K ih =>
      intro φ hφ
      simp only [Function.iterate_succ_apply]
      rw [integral_comp_tent (φ := fun y => φ (tent^[K] y))
        (hφ.comp (continuous_tent.iterate K)), ih φ hφ]
  have hc : Continuous fun y : ℝ => |y - 1 / 2| := by fun_prop
  rw [h _ hc, ← intervalIntegral.integral_add_adjacent_intervals (b := 1 / 2)
    (hc.intervalIntegrable _ _) (hc.intervalIntegrable _ _)]
  have e1 : ∫ x in (0 : ℝ)..(1 / 2), |x - 1 / 2| = ∫ x in (0 : ℝ)..(1 / 2), (1 / 2 - x) := by
    refine intervalIntegral.integral_congr fun x hx => ?_
    rw [uIcc_of_le (by norm_num)] at hx
    simp only [abs_of_nonpos (sub_nonpos.mpr hx.2), neg_sub]
  have e2 : ∫ x in (1 / 2 : ℝ)..1, |x - 1 / 2| = ∫ x in (1 / 2 : ℝ)..1, (x - 1 / 2) := by
    refine intervalIntegral.integral_congr fun x hx => ?_
    rw [uIcc_of_le (by norm_num)] at hx
    simp only [abs_of_nonneg (sub_nonneg.mpr hx.1)]
  rw [e1, e2, intervalIntegral.integral_sub (continuous_const.intervalIntegrable _ _)
      (continuous_id'.intervalIntegrable _ _),
    intervalIntegral.integral_sub (continuous_id'.intervalIntegrable _ _)
      (continuous_const.intervalIntegrable _ _), integral_id, integral_id]
  norm_num

/-! ## Few crossings imply a large integral error -/

/-- **Oscillation in `L¹`, one variable.** If `g` lies on one side of the level `1 / 2` on
every interval that avoids the finite set `T`, its `L¹([0, 1])` distance to the `K`-fold tent
map is at least `1 / 8 - (|T| + 1) / 2 ^ (K + 2)`. -/
theorem sawtooth_integral_error (K : ℕ) {g : ℝ → ℝ} {T : Finset ℝ}
    (hg : ∀ I : Set ℝ, I.OrdConnected → Disjoint I (T : Set ℝ) → ConstantSide g (1 / 2) I)
    (hint : IntervalIntegrable g volume 0 1) :
    1 / 8 - ((T.card : ℝ) + 1) / 2 ^ (K + 2) ≤ ∫ x in (0 : ℝ)..1, |tent^[K] x - g x| := by
  set f := tent^[K] with hf
  set h : ℝ := (1 / 2) ^ K with hh
  have h0 : 0 < h := by positivity
  have h1 : h ≤ 1 := pow_le_one₀ (by norm_num) (by norm_num)
  have hfc : Continuous f := continuous_tent.iterate K
  let F : ℝ → ℝ := fun x => |f x - g x|
  have hF : IntervalIntegrable F volume 0 1 := ((hfc.intervalIntegrable 0 1).sub hint).abs
  have hF0 : ∀ x, 0 ≤ F x := fun x => abs_nonneg _
  have hFl : IntervalIntegrable F volume 0 (1 - h) := hF.mono_set (by
    rw [uIcc_of_le (by linarith), uIcc_of_le zero_le_one]
    exact Icc_subset_Icc le_rfl (by linarith))
  have hFr : IntervalIntegrable F volume h 1 := hF.mono_set (by
    rw [uIcc_of_le h1, uIcc_of_le zero_le_one]
    exact Icc_subset_Icc h0.le le_rfl)
  have hFs : IntervalIntegrable (fun x => F (x + h)) volume 0 (1 - h) := by
    simpa using hFr.comp_add_right h
  -- The error at `x` and at `x + h`, unless `T` meets `[x, x + h]`.
  let χ : ℝ → ℝ → ℝ := fun s => (Icc (s - h) s).indicator fun _ => 1 / 2
  have hpt : ∀ x ∈ Icc 0 (1 - h), |f x - 1 / 2| - ∑ s ∈ T, χ s x ≤ F x + F (x + h) := by
    intro x hx
    have hfx := tent_iterate_mem_unit K hx.1 (by linarith [hx.2] : x ≤ 1)
    have hflip : f (x + h) = 1 - f x := tent_iterate_add K hx.1 (by linarith [hx.2])
    have hχ0 : ∀ s, 0 ≤ χ s x := fun s => indicator_nonneg (fun _ _ => by norm_num) _
    by_cases hd : Disjoint (Icc x (x + h)) (T : Set ℝ)
    · have hsum : 0 ≤ ∑ s ∈ T, χ s x := Finset.sum_nonneg fun s _ => hχ0 s
      suffices |f x - 1 / 2| ≤ F x + F (x + h) by linarith
      have hx1 : x ∈ Icc x (x + h) := ⟨le_rfl, by linarith⟩
      have hx2 : x + h ∈ Icc x (x + h) := ⟨by linarith, le_rfl⟩
      simp only [F, hflip]
      have a1 := le_abs_self (f x - g x)
      have a2 := neg_abs_le (f x - g x)
      have a3 := le_abs_self (1 - f x - g (x + h))
      have a4 := neg_abs_le (1 - f x - g (x + h))
      have a5 := abs_nonneg (f x - g x)
      have a6 := abs_nonneg (1 - f x - g (x + h))
      rcases hg _ ordConnected_Icc hd with hs | hs
      · have b1 := hs x hx1
        have b2 := hs _ hx2
        rw [abs_le]; constructor <;> linarith
      · have b1 := hs x hx1
        have b2 := hs _ hx2
        rw [abs_le]; constructor <;> linarith
    · obtain ⟨s, hsI, hsT⟩ := Set.not_disjoint_iff.mp hd
      have hone : χ s x = 1 / 2 := indicator_of_mem
        (show x ∈ Icc (s - h) s from ⟨by linarith [hsI.2], hsI.1⟩) _
      have hle : 1 / 2 ≤ ∑ s ∈ T, χ s x := by
        rw [← hone]
        exact Finset.single_le_sum (f := fun s => χ s x) (fun s _ => hχ0 s) hsT
      have : |f x - 1 / 2| ≤ 1 / 2 := by
        rw [abs_le]; constructor <;> linarith [hfx.1, hfx.2]
      linarith [hF0 x, hF0 (x + h)]
  have hχint : ∀ s, Integrable (χ s) := fun s =>
    (integrable_indicator_iff measurableSet_Icc).mpr (by simp)
  have hχval : ∀ s, ∫ x in (0 : ℝ)..(1 - h), χ s x ≤ h / 2 := by
    intro s
    rw [intervalIntegral.integral_of_le (by linarith)]
    refine (setIntegral_le_integral (hχint s) (Filter.Eventually.of_forall fun x =>
      indicator_nonneg (fun _ _ => by norm_num) _)).trans ?_
    rw [integral_indicator measurableSet_Icc]
    simp [h0.le]
    linarith
  have hfh : Continuous fun x => |f x - 1 / 2| := by fun_prop
  have hχsum : IntervalIntegrable (fun x => ∑ s ∈ T, χ s x) volume 0 (1 - h) :=
    (integrable_finsetSum T fun s _ => hχint s).intervalIntegrable
  -- Integrate the pointwise bound over `[0, 1 - h]`.
  have hI := intervalIntegral.integral_mono_on (a := 0) (b := 1 - h) (by linarith)
    ((hfh.intervalIntegrable _ _).sub hχsum) (hFl.add hFs) hpt
  rw [intervalIntegral.integral_sub (hfh.intervalIntegrable _ _) hχsum,
    intervalIntegral.integral_finsetSum (μ := volume) fun s _ => (hχint s).intervalIntegrable,
    intervalIntegral.integral_add hFl hFs, intervalIntegral.integral_comp_add_right] at hI
  have hsumχ : ∑ s ∈ T, ∫ x in (0 : ℝ)..(1 - h), χ s x ≤ T.card * (h / 2) := by
    simpa using Finset.sum_le_card_nsmul T _ _ fun s _ => hχval s
  have hleft : ∫ x in (0 : ℝ)..(1 - h), F x ≤ ∫ x in (0 : ℝ)..1, F x :=
    intervalIntegral.integral_mono_interval le_rfl (by linarith) (by linarith)
      (Filter.Eventually.of_forall hF0) hF
  have hright : ∫ x in (0 + h)..(1 - h + h), F x ≤ ∫ x in (0 : ℝ)..1, F x := by
    rw [zero_add, sub_add_cancel]
    exact intervalIntegral.integral_mono_interval h0.le h1 le_rfl
      (Filter.Eventually.of_forall hF0) hF
  have hwave : 1 / 4 - h / 2 ≤ ∫ x in (0 : ℝ)..(1 - h), |f x - 1 / 2| := by
    have hsplit := intervalIntegral.integral_add_adjacent_intervals (μ := volume)
      (hfh.intervalIntegrable 0 (1 - h)) (hfh.intervalIntegrable (1 - h) 1)
    rw [integral_abs_tent_iterate_sub_half] at hsplit
    have hlast : ∫ x in (1 - h)..1, |f x - 1 / 2| ≤ ∫ _x in (1 - h)..1, (1 / 2 : ℝ) := by
      refine intervalIntegral.integral_mono_on (by linarith) (hfh.intervalIntegrable _ _)
        (continuous_const.intervalIntegrable _ _) fun x hx => ?_
      have := tent_iterate_mem_unit K (by linarith [hx.1] : 0 ≤ x) hx.2
      rw [abs_le]; constructor <;> linarith [this.1, this.2]
    rw [intervalIntegral.integral_const, smul_eq_mul] at hlast
    linarith
  have hpow : ((T.card : ℝ) + 1) / 2 ^ (K + 2) = ((T.card : ℝ) + 1) * h / 4 := by
    rw [hh, pow_add, one_div, inv_pow]
    field_simp
    norm_num
  rw [hpow]
  linarith

/-- **Oscillation in `L¹`, any dimension.** If on every line parallel to the first axis `g`
crosses the level `1 / 2` fewer than `C` times, its `L¹([0, 1]^{n+1})` distance to the `K`-fold
tent map of the first coordinate is at least `1 / 8 - C / 2 ^ (K + 2)`. -/
theorem sawtooth_cube_error {n : ℕ} (K C : ℕ) {g : (Fin (n + 1) → ℝ) → ℝ}
    (hint : IntegrableOn g (Icc 0 1))
    (hg : ∀ y : Fin n → ℝ, ∃ T : Finset ℝ, T.card + 1 ≤ C ∧
      ∀ I : Set ℝ, I.OrdConnected → Disjoint I (T : Set ℝ) →
        ConstantSide (fun z => g (Fin.cons z y)) (1 / 2) I) :
    1 / 8 - (C : ℝ) / 2 ^ (K + 2) ≤
      ∫ x in Icc (0 : Fin (n + 1) → ℝ) 1, |tent^[K] (x 0) - g x| := by
  let e := (MeasurableEquiv.piFinSuccAbove (fun _ : Fin (n + 1) => ℝ) 0).symm
  have hmp : MeasurePreserving e := (volume_preserving_piFinSuccAbove (fun _ => ℝ) 0).symm _
  have he : ∀ p : ℝ × (Fin n → ℝ), e p = Fin.cons p.1 p.2 := fun p => by
    simp [e, MeasurableEquiv.piFinSuccAbove_symm_apply, Fin.insertNthEquiv]
  have hpre : e ⁻¹' Icc 0 1 = Icc (0 : ℝ) 1 ×ˢ Icc (0 : Fin n → ℝ) 1 := by
    ext p
    simp only [mem_preimage, he, mem_prod, mem_Icc, Pi.le_def, Fin.forall_fin_succ,
      Fin.cons_zero, Fin.cons_succ, Pi.zero_apply, Pi.one_apply]
    tauto
  have hsaw : IntegrableOn (fun x : Fin (n + 1) → ℝ => tent^[K] (x 0)) (Icc 0 1) :=
    ((continuous_tent.iterate K).comp (continuous_apply 0)).continuousOn.integrableOn_compact
      isCompact_Icc
  have hF : IntegrableOn (fun x => |tent^[K] (x 0) - g x|) (Icc 0 1) := (hsaw.sub hint).abs
  have hswap : ∀ G : (Fin (n + 1) → ℝ) → ℝ, IntegrableOn G (Icc 0 1) →
      Integrable (fun p => G (e p))
        ((volume.restrict (Icc (0 : ℝ) 1)).prod (volume.restrict (Icc (0 : Fin n → ℝ) 1))) := by
    intro G hG
    rw [Measure.prod_restrict, ← hpre]
    exact (hmp.integrableOn_comp_preimage e.measurableEmbedding).mpr hG
  have hval : ∫ x in Icc (0 : Fin (n + 1) → ℝ) 1, |tent^[K] (x 0) - g x| =
      ∫ y in Icc (0 : Fin n → ℝ) 1, ∫ z in Icc (0 : ℝ) 1,
        |tent^[K] z - g (Fin.cons z y)| := by
    rw [← hmp.setIntegral_preimage_emb e.measurableEmbedding, hpre, Measure.volume_eq_prod,
      ← Measure.prod_restrict, integral_prod_symm _ (hswap _ hF)]
    simp only [he, Fin.cons_zero]
  rw [hval]
  have hfin : volume.real (Icc (0 : Fin n → ℝ) 1) = 1 := by
    simp [Measure.real, Real.volume_Icc_pi]
  have hconst : 1 / 8 - (C : ℝ) / 2 ^ (K + 2) =
      ∫ _y in Icc (0 : Fin n → ℝ) 1, (1 / 8 - (C : ℝ) / 2 ^ (K + 2)) := by
    rw [setIntegral_const, hfin, one_smul]
  rw [hconst]
  refine integral_mono_ae (integrableOn_const isCompact_Icc.measure_ne_top) ?_ ?_
  · simpa only [he, Fin.cons_zero] using (hswap _ hF).integral_prod_right
  · filter_upwards [(hswap _ hint).prod_left_ae] with y hy
    obtain ⟨T, hT, hside⟩ := hg y
    have hi : IntervalIntegrable (fun z => g (Fin.cons z y)) volume 0 1 := by
      rw [intervalIntegrable_iff_integrableOn_Icc_of_le zero_le_one]
      simp only [he] at hy
      exact hy
    have h := sawtooth_integral_error K hside hi
    rw [intervalIntegral.integral_of_le zero_le_one, ← integral_Icc_eq_integral_Ioc] at h
    refine le_trans ?_ h
    have hC : (T.card : ℝ) + 1 ≤ C := by exact_mod_cast hT
    gcongr

/-- A measurable function that is bounded on the unit cube is integrable there. -/
private lemma integrableOn_cube {n : ℕ} {g : (Fin n → ℝ) → ℝ} (hg : Measurable g) {B : ℝ}
    (hB : ∀ x : Fin n → ℝ, (∀ i, |x i| ≤ 1) → |g x| ≤ B) : IntegrableOn g (Icc 0 1) :=
  Measure.integrableOn_of_bounded (M := B) isCompact_Icc.measure_ne_top hg.aestronglyMeasurable
    ((ae_restrict_mem measurableSet_Icc).mono fun x hx => hB x fun i =>
      abs_le.mpr ⟨by linarith [hx.1 i, show (0 : Fin n → ℝ) i = 0 from rfl], hx.2 i⟩)

private lemma cons_eq_line {n : ℕ} (z : ℝ) (y : Fin n → ℝ) :
    (Fin.cons z y : Fin (n + 1) → ℝ) = fun i =>
      (Fin.cons 1 0 : Fin (n + 1) → ℝ) i * z + (Fin.cons 0 y : Fin (n + 1) → ℝ) i := by
  funext i
  refine Fin.cases ?_ (fun j => ?_) i <;> simp

private lemma sixteenth_le (k : ℕ) :
    (1 : ℝ) / 16 ≤ 1 / 8 - ((4 * 2 ^ k ^ 3 : ℕ) : ℝ) / 2 ^ (k ^ 3 + 4 + 2) := by
  have : ((4 * 2 ^ k ^ 3 : ℕ) : ℝ) / 2 ^ (k ^ 3 + 4 + 2) = 1 / 16 := by
    push_cast
    rw [pow_add, pow_add]
    field_simp
    norm_num
  rw [this]; norm_num

/-! ## The deep network of the source -/

/-- The gate values `(z, z - 1 / 2)` of the first coordinate. -/
private noncomputable def foldBlock (n : ℕ) : Layer (n + 1) 1 :=
  .dense (fun _ => Fin.cons 1 0) ![0, -(1 / 2)] ⨟ Layer.relu (a := 2) ⨟
    .dense (fun _ => ![2, -4]) 0 ⨟ Layer.relu

/-- The ReLU network with `2 (j + 1)` layers and `3 (j + 1)` nodes that applies the map
`z ↦ relu (2 relu z - 4 relu (z - 1 / 2))` `j + 1` times to the first coordinate. -/
noncomputable def foldNet (n : ℕ) : ℕ → Layer (n + 1) 1
  | 0 => foldBlock n
  | j + 1 => foldNet n j ⨟ foldBlock 0

private lemma foldBlock_eval (n : ℕ) (x : Fin (n + 1) → ℝ) :
    (foldBlock n).eval x 0 = NN.relu (tent (x 0)) := by
  simp [foldBlock, Layer.relu, tent, Fin.sum_univ_succ, sub_eq_add_neg]

lemma foldNet_eval (n j : ℕ) (x : Fin (n + 1) → ℝ) (h0 : 0 ≤ x 0) (h1 : x 0 ≤ 1) :
    (foldNet n j).eval x 0 = tent^[j + 1] (x 0) := by
  induction j with
  | zero => rw [foldNet, foldBlock_eval, relu_of_nonneg (tent_mem_unit h0 h1).1]; rfl
  | succ j ih =>
    rw [foldNet, Layer.eval_seq, foldBlock_eval, ih, ← Function.iterate_succ_apply' tent (j + 1),
      relu_of_nonneg (tent_iterate_mem_unit _ h0 h1).1]

lemma foldNet_isReLUMLP (n j : ℕ) : (foldNet n j).IsReLUMLP := by
  have h : ∀ m, (foldBlock m).IsReLUMLP := fun m => ⟨⟨⟨trivial, rfl⟩, trivial⟩, rfl⟩
  induction j with
  | zero => exact h n
  | succ j ih => exact ⟨ih, h 0⟩

lemma foldNet_depth (n j : ℕ) : (foldNet n j).depth = 2 * (j + 1) := by
  induction j with
  | zero => rfl
  | succ j ih => rw [foldNet, Layer.depth_seq, ih]; rfl

lemma foldNet_numNeurons (n j : ℕ) : (foldNet n j).numNeurons = 3 * (j + 1) := by
  induction j with
  | zero => rfl
  | succ j ih => rw [foldNet, Layer.numNeurons_seq, ih]; rfl

end FNN

namespace NN.Layer

/-- ReLU layers are continuous. -/
lemma IsReLU.isContinuous {a b : ℕ} {l : Layer a b} (h : l.IsReLU) : l.IsContinuous := by
  induction l with
  | act σ => rw [show σ = NN.relu from h]; exact continuous_id.max continuous_const
  | seq l₁ l₂ ih₁ ih₂ => exact ⟨ih₁ h.1, ih₂ h.2⟩
  | par l₁ l₂ ih₁ ih₂ => exact ⟨ih₁ h.1, ih₂ h.2⟩
  | concat l₁ l₂ ih₁ ih₂ => exact ⟨ih₁ h.1, ih₂ h.2⟩
  | residual l ih => exact ih h
  | dense => trivial
  | identity => trivial
  | _ => exact absurd h id

/-- The set of values of the weights, biases, gains and stabilizers of a layer. Its
cardinality is the number of distinct parameters of a network with shared parameters. -/
def paramValues : {a b : ℕ} → Layer a b → Set ℝ
  | _, _, .dense W bias => (range fun p : _ × _ => W p.1 p.2) ∪ range bias
  | _, _, .act _ => ∅
  | _, _, .softmax => ∅
  | _, _, .layerNorm γ β ε => range γ ∪ range β ∪ {ε}
  | _, _, .rmsNorm γ ε => range γ ∪ {ε}
  | _, _, .glu _ => ∅
  | _, _, .maxPool => ∅
  | _, _, .identity => ∅
  | _, _, .seq l₁ l₂ => l₁.paramValues ∪ l₂.paramValues
  | _, _, .par l₁ l₂ => l₁.paramValues ∪ l₂.paramValues
  | _, _, .concat l₁ l₂ => l₁.paramValues ∪ l₂.paramValues
  | _, _, .residual l => l.paramValues

end NN.Layer

namespace FNN

open RigorousNN.NN
open scoped RigorousNN.NN.Layer

/-- The network `foldNet` uses only the five numbers `1, 0, -1/2, 2, -4`. -/
lemma foldNet_paramValues (n j : ℕ) :
    (foldNet n j).paramValues ⊆ (({1, 0, -(1 / 2), 2, -4} : Finset ℝ) : Set ℝ) := by
  have h : ∀ m, (foldBlock m).paramValues ⊆
      (({1, 0, -(1 / 2), 2, -4} : Finset ℝ) : Set ℝ) := by
    intro m
    simp only [foldBlock, Layer.paramValues, Layer.relu, union_subset_iff, range_subset_iff,
      Prod.forall, empty_subset, and_true]
    refine ⟨⟨fun _ i => ?_, fun i => ?_⟩, fun _ i => ?_, fun i => ?_⟩
    · refine Fin.cases ?_ (fun _ => ?_) i <;> simp
    · fin_cases i <;> simp
    · fin_cases i <;> simp
    · simp
  induction j with
  | zero => exact h n
  | succ j ih => exact union_subset ih (h 0)

/-! ## Depth separation -/

/-- **Telgarsky's theorem, first class of approximants.** The network `foldNet n (k³ + 3)` is
at `L¹` distance at least `1 / 16` on the unit cube from every function computed by `N` gates
of type `(t, α, β)` in at most `k` layers when `N t α β ≤ 2ᵏ`. -/
theorem telgarsky_semialgebraic (n k : ℕ) {N t α β : ℕ} (net : SemialgebraicNetwork (n + 1) N)
    (h : net.HasType k t α β) (ht : 1 ≤ t) (hα : 1 ≤ α) (hβ : 1 ≤ β)
    (hsize : N * (t * α * β) ≤ 2 ^ k) (o : Fin N) :
    1 / 16 ≤ ∫ x in Icc (0 : Fin (n + 1) → ℝ) 1,
      |(foldNet n (k ^ 3 + 3)).eval x 0 - net.value x o| := by
  obtain ⟨B, hB⟩ := h.exists_bound 1 o
  have hcross : ∀ y : Fin n → ℝ, ∃ T : Finset ℝ, T.card + 1 ≤ 4 * 2 ^ k ^ 3 ∧
      ∀ I : Set ℝ, I.OrdConnected → Disjoint I (T : Set ℝ) →
        ConstantSide (fun z => net.value (Fin.cons z y) o) (1 / 2) I := fun y => by
    obtain ⟨T, hT, hs⟩ := h.exists_constantSide ht hα hβ hsize o (Fin.cons 1 0) (Fin.cons 0 y)
      (1 / 2)
    exact ⟨T, hT, fun I hI hd => by simpa only [← cons_eq_line] using hs I hI hd⟩
  refine (sixteenth_le k).trans ((sawtooth_cube_error (k ^ 3 + 4) _
    (integrableOn_cube (h.measurable o) hB) hcross).trans_eq ?_)
  exact setIntegral_congr_fun measurableSet_Icc fun x hx => by
    simp only [foldNet_eval n _ x (hx.1 0) (hx.2 0)]

/-- **Telgarsky's theorem, second class of approximants.** The network `foldNet n (k³ + 3)` is
at `L¹` distance at least `1 / 16` on the unit cube from every linear combination of at most
`t` decision trees with at most `2 ^ (k³) / t` nodes each. -/
theorem telgarsky_decision_trees (n k : ℕ) {r t : ℕ} (hr : r ≤ t) (w : Fin r → ℝ)
    (T : Fin r → DecisionTree (n + 1)) (hsize : ∀ i, t * (T i).size ≤ 2 ^ k ^ 3) :
    1 / 16 ≤ ∫ x in Icc (0 : Fin (n + 1) → ℝ) 1,
      |(foldNet n (k ^ 3 + 3)).eval x 0 - ∑ i, w i * (T i).eval x| := by
  choose B hB using fun i => (T i).exists_bound
  have hsum : ∑ i, (T i).size ≤ 2 ^ k ^ 3 := by
    rcases Nat.eq_zero_or_pos r with rfl | hr0
    · simp
    refine Nat.le_of_mul_le_mul_left ?_ (hr0.trans_le hr)
    calc t * ∑ i, (T i).size = ∑ i, t * (T i).size := Finset.mul_sum _ _ _
      _ ≤ ∑ _i : Fin r, 2 ^ k ^ 3 := Finset.sum_le_sum fun i _ => hsize i
      _ = r * 2 ^ k ^ 3 := by simp
      _ ≤ t * 2 ^ k ^ 3 := Nat.mul_le_mul_right _ hr
  have hcross : ∀ y : Fin n → ℝ, ∃ S : Finset ℝ, S.card + 1 ≤ 4 * 2 ^ k ^ 3 ∧
      ∀ I : Set ℝ, I.OrdConnected → Disjoint I (S : Set ℝ) →
        ConstantSide (fun z => ∑ i, w i * (T i).eval (Fin.cons z y)) (1 / 2) I := fun y => by
    obtain ⟨S, hS, hs⟩ := exists_constantSide_sum_trees w T hsum (Fin.cons 1 0) (Fin.cons 0 y)
      (1 / 2)
    exact ⟨S, by have := Nat.one_le_two_pow (n := k ^ 3); omega,
      fun I hI hd => by simpa only [← cons_eq_line] using hs I hI hd⟩
  have hmeas : Measurable fun x => ∑ i, w i * (T i).eval x :=
    Finset.measurable_sum _ fun i _ => (T i).measurable_eval.const_mul _
  have hbound : ∀ x : Fin (n + 1) → ℝ, (∀ i, |x i| ≤ 1) →
      |∑ i, w i * (T i).eval x| ≤ ∑ i, |w i| * B i := fun x _ => by
    refine (Finset.abs_sum_le_sum_abs _ _).trans (Finset.sum_le_sum fun i _ => ?_)
    rw [abs_mul]
    exact mul_le_mul_of_nonneg_left (hB i x) (abs_nonneg _)
  refine (sixteenth_le k).trans ((sawtooth_cube_error (k ^ 3 + 4) _
    (integrableOn_cube hmeas hbound) hcross).trans_eq ?_)
  exact setIntegral_congr_fun measurableSet_Icc fun x hx => by
    simp only [foldNet_eval n _ x (hx.1 0) (hx.2 0)]

/-- **Benefits of depth (Telgarsky 2016, Theorem 1.1), with `1 / 16` in place of `1 / 64`.**
For all `k` and every dimension `d = n + 1 ≥ 1` there is a ReLU network with `2 k³ + 8` layers,
`3 k³ + 12` nodes and at most `4 + d` distinct parameters, computing `f`, such that
`∫_{[0,1]ᵈ} |f - g| ≥ 1 / 16` for every `g` computed

* by a network of at most `2ᵏ / (t α β)` gates of type `(t, α, β)` in at most `k` layers, or
* by a linear combination of at most `t` decision trees with at most `2 ^ (k³) / t` nodes. -/
theorem telgarsky_depth_separation (n k : ℕ) :
    ∃ deep : Layer (n + 1) 1, deep.IsReLUMLP ∧ deep.depth = 2 * k ^ 3 + 8 ∧
      deep.numNeurons = 3 * k ^ 3 + 12 ∧ deep.paramValues.Finite ∧
      deep.paramValues.ncard ≤ 4 + (n + 1) ∧
      (∀ (N t α β : ℕ) (net : SemialgebraicNetwork (n + 1) N), net.HasType k t α β →
        1 ≤ t → 1 ≤ α → 1 ≤ β → N * (t * α * β) ≤ 2 ^ k → ∀ o : Fin N,
          1 / 16 ≤ ∫ x in Icc (0 : Fin (n + 1) → ℝ) 1, |deep.eval x 0 - net.value x o|) ∧
      ∀ (r t : ℕ) (w : Fin r → ℝ) (T : Fin r → DecisionTree (n + 1)), r ≤ t →
        (∀ i, t * (T i).size ≤ 2 ^ k ^ 3) →
          1 / 16 ≤ ∫ x in Icc (0 : Fin (n + 1) → ℝ) 1,
            |deep.eval x 0 - ∑ i, w i * (T i).eval x| := by
  have hsub := foldNet_paramValues n (k ^ 3 + 3)
  refine ⟨foldNet n (k ^ 3 + 3), foldNet_isReLUMLP _ _, by rw [foldNet_depth]; ring,
    by rw [foldNet_numNeurons]; ring, (Finset.finite_toSet _).subset hsub, ?_,
    fun N t α β net h ht hα hβ hsize o => telgarsky_semialgebraic n k net h ht hα hβ hsize o,
    fun r t w T hr hsize => telgarsky_decision_trees n k hr w T hsize⟩
  refine (Set.ncard_le_ncard hsub (Finset.finite_toSet _)).trans ?_
  rw [Set.ncard_coe_finset]
  exact Finset.card_le_five.trans (by omega)

/-- **Depth separation in `L¹` for all depths and widths.** A ReLU layer `ℝ^{n+1} → ℝ` of
nonlinear depth at most `L` and width at most `m`, with or without skip connections, is at
`L¹([0,1]^{n+1})` distance at least `1 / 8 - (m + 1) ^ L / 2 ^ (k + 2)` from the `(k + 1)`-fold
tent map of the first coordinate, a ReLU network with `k + 1` hidden layers of width `2`. -/
theorem relu_depth_separation_L1 (n k L m : ℕ) (net : Layer (n + 1) 1) (hrelu : net.IsReLU)
    (hd : net.depth ≤ L) (hw : net.width ≤ m) :
    1 / 8 - ((m : ℝ) + 1) ^ L / 2 ^ (k + 2) ≤
      ∫ x in Icc (0 : Fin (n + 1) → ℝ) 1, |tent^[k + 1] (x 0) - net.eval x 0| := by
  have hc : Continuous fun x => net.eval x 0 :=
    (continuous_apply 0).comp (net.continuous_eval hrelu.isContinuous)
  have hcross : ∀ y : Fin n → ℝ, ∃ T : Finset ℝ, T.card + 1 ≤ 2 * (m + 1) ^ L ∧
      ∀ I : Set ℝ, I.OrdConnected → Disjoint I (T : Set ℝ) →
        ConstantSide (fun z => net.eval (Fin.cons z y) 0) (1 / 2) I := fun y => by
    let line : Layer 1 (n + 1) := .dense (fun i _ => (Fin.cons 1 0 : Fin (n + 1) → ℝ) i)
      (Fin.cons 0 y)
    have hline : ∀ z : ℝ, line.eval (fun _ => z) = Fin.cons z y := fun z => by
      rw [cons_eq_line]; funext i; simp [line]
    obtain ⟨T, hT, hcpwa⟩ := (line ⨟ net).isCPWA_scalar (L := L) (m := m) ⟨trivial, hrelu⟩
      (by simpa [line, Layer.depth] using hd) (by simpa [line, Layer.width] using hw)
    simp only [Layer.eval_seq, hline] at hcpwa
    obtain ⟨S, hS, hside⟩ := hcpwa.isPiecewisePoly.exists_constantSide (1 / 2)
    exact ⟨S, by omega, hside⟩
  have h := sawtooth_cube_error (k + 1) _
    (hc.continuousOn.integrableOn_compact isCompact_Icc) hcross
  convert h using 2
  push_cast
  rw [show k + 1 + 2 = (k + 2) + 1 by ring, pow_succ (2 : ℝ) (k + 2)]
  field_simp

end FNN
end RigorousNN
