/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
module

public import Mathlib.Analysis.SpecialFunctions.Sqrt
public import Mathlib.Algebra.BigOperators.Field
public import Mathlib.Data.Fintype.BigOperators
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Positivity

/-!
# What token normalization can identify

With positive stabilizer, RMS normalization is a bijection onto the open
unit mean-square ball; radial information is still encoded. Centered layer
normalization identifies exactly those tokens differing by a coordinatewise
constant. A residual stack whose sublayers read only normalized token rows is
equivariant under independent shifts of each row, even when sublayers mix tokens.
-/

@[expose] public section

namespace RigorousNN.Autoregressive.TokenNorm

open Finset

variable {ι : Type*} [Fintype ι]

/-- Mean square over all feature coordinates of one token. -/
noncomputable def meanSquare (x : ι → ℝ) : ℝ := (∑ i, x i ^ 2) / Fintype.card ι

theorem meanSquare_nonneg (x : ι → ℝ) : 0 ≤ meanSquare x :=
  div_nonneg (sum_nonneg fun _ _ => sq_nonneg _) (Nat.cast_nonneg _)

theorem meanSquare_scale (a : ℝ) (x : ι → ℝ) :
    meanSquare (fun i => a * x i) = a ^ 2 * meanSquare x := by
  simp [meanSquare,mul_pow,← mul_sum,mul_div_assoc]

/-- RMS normalization before optional learned coordinatewise gains. -/
noncomputable def rms (ε : ℝ) (x : ι → ℝ) (i : ι) : ℝ :=
  (Real.sqrt (ε + meanSquare x))⁻¹ * x i

/-- The inverse radial map on the open mean-square unit ball. -/
noncomputable def rmsInverse (ε : ℝ) (y : ι → ℝ) (i : ι) : ℝ :=
  Real.sqrt (ε / (1 - meanSquare y)) * y i

theorem meanSquare_rms {ε : ℝ} (hε : 0 < ε) (x : ι → ℝ) :
    meanSquare (rms ε x) = meanSquare x / (ε + meanSquare x) := by
  have h := add_nonneg hε.le (meanSquare_nonneg x)
  change meanSquare (fun i => (Real.sqrt (ε + meanSquare x))⁻¹ * x i) = _
  rw [meanSquare_scale,inv_pow,Real.sq_sqrt h,div_eq_inv_mul]

theorem rms_mem_ball {ε : ℝ} (hε : 0 < ε) (x : ι → ℝ) : meanSquare (rms ε x) < 1 := by
  rw [meanSquare_rms hε,div_lt_one (add_pos_of_pos_of_nonneg hε (meanSquare_nonneg x))]
  linarith

theorem rmsInverse_rms {ε : ℝ} (hε : 0 < ε) (x : ι → ℝ) : rmsInverse ε (rms ε x) = x := by
  have hs : 0 < ε + meanSquare x := add_pos_of_pos_of_nonneg hε (meanSquare_nonneg x)
  have h : ε / (1 - meanSquare x / (ε + meanSquare x)) = ε + meanSquare x := by
    field_simp [hs.ne',hε.ne']
    ring
  ext i
  simp only [rmsInverse,meanSquare_rms hε,h,rms]
  rw [← mul_assoc, mul_inv_cancel₀ (Real.sqrt_pos.mpr hs).ne', one_mul]

theorem rms_rmsInverse {ε : ℝ} (hε : 0 < ε) (y : ι → ℝ) (hy : meanSquare y < 1) :
    rms ε (rmsInverse ε y) = y := by
  let t := ε / (1-meanSquare y)
  have ht : 0 < t := div_pos hε (sub_pos.mpr hy)
  have hw : ε + t * meanSquare y = t := by
    dsimp [t]
    field_simp [(sub_pos.mpr hy).ne']
    ring
  ext i
  change (Real.sqrt (ε + meanSquare (fun j => Real.sqrt t * y j)))⁻¹ * (Real.sqrt t * y i) = y i
  rw [meanSquare_scale,Real.sq_sqrt ht.le,hw,← mul_assoc,inv_mul_cancel₀ (Real.sqrt_pos.mpr ht).ne',
    one_mul]

/-- Positive stabilizer gives an explicit bijection onto an open ball. It
applies also to the empty feature index, with the unique zero-dimensional token. -/
theorem rms_injective_range {ε : ℝ} (hε : 0 < ε) :
    Function.Injective (rms (ι := ι) ε) ∧
      Set.range (rms (ι := ι) ε) = {y | meanSquare y < 1} := by
  refine ⟨(show Function.LeftInverse (rmsInverse ε) (rms ε) from rmsInverse_rms hε).injective,?_⟩
  ext y
  exact ⟨fun ⟨x,h⟩ => h ▸ rms_mem_ball hε x,
    fun h => ⟨rmsInverse ε y,rms_rmsInverse hε y h⟩⟩

/-- With zero stabilizer positive radial scalings agree exactly. -/
theorem rms_zero_scale (a : ℝ) (ha : 0 < a) (x : ι → ℝ) :
    rms 0 (fun i => a * x i) = rms 0 x := by
  ext i
  simp only [rms,zero_add,meanSquare_scale,Real.sqrt_mul (sq_nonneg a),Real.sqrt_sq_eq_abs,
    abs_of_pos ha, mul_inv_rev]
  field_simp [ha.ne']

noncomputable def mean (x : ι → ℝ) : ℝ := (∑ i, x i) / Fintype.card ι

noncomputable def center (x : ι → ℝ) (i : ι) : ℝ := x i - mean x

/-- Layer normalization uses the centered variance; learned diagonal gains and
biases can be applied afterward. -/
noncomputable def layerNorm (ε : ℝ) (x : ι → ℝ) : ι → ℝ := rms ε (center x)

theorem center_shift [Nonempty ι] (x : ι → ℝ) (c : ℝ) :
    center (fun i => x i + c) = center x := by
  have h : (Fintype.card ι : ℝ) ≠ 0 := by exact_mod_cast Fintype.card_ne_zero
  ext i
  simp [center,mean,sum_add_distrib,add_div,h]

/-- At positive stabilizer, equality is precisely equality up to an additive
coordinate shift; the statement concerns the pre-affine normalized features. -/
theorem layerNorm_eq_iff [Nonempty ι] {ε : ℝ} (hε : 0 < ε) (x y : ι → ℝ) :
    layerNorm ε x = layerNorm ε y ↔ ∃ c : ℝ, ∀ i, x i = y i + c := by
  constructor
  · intro he
    have hc := (rms_injective_range hε).1 he
    refine ⟨mean x - mean y,fun i => ?_⟩
    change center x = center y at hc
    have hi := congrFun hc i
    unfold center at hi
    linarith
  · rintro ⟨c,h⟩
    rw [funext h,layerNorm,center_shift]
    rfl

/-- An arbitrary token-mixing sublayer, evaluated exclusively on normalized
rows, followed by a residual connection. The function may mix all positions. -/
noncomputable def preNormBlock {τ : Type*} (ε : ℝ)
    (F : (τ → ι → ℝ) → τ → ι → ℝ) (x : τ → ι → ℝ) (t : τ) (i : ι) : ℝ :=
  x t i + F (fun u => layerNorm ε (x u)) t i

/-- A finite stack may vary both its stabilizer and its mixing sublayer. -/
noncomputable def preNormStack {τ : Type*} (x : τ → ι → ℝ) :
    List (ℝ × ((τ → ι → ℝ) → τ → ι → ℝ)) → (τ → ι → ℝ)
  | [] => x
  | (ε,F) :: fs => preNormStack (preNormBlock ε F x) fs

/-- Each token may have a different shift, even if the intervening sublayers
use unrestricted cross-token attention. A final normalization erases the shifts. -/
theorem preNormStack_shift [Nonempty ι] {τ : Type*} (x : τ → ι → ℝ) (c : τ → ℝ)
    (fs : List (ℝ × ((τ → ι → ℝ) → τ → ι → ℝ))) :
    preNormStack (fun t i => x t i + c t) fs = (fun t i => preNormStack x fs t i + c t) := by
  induction fs generalizing x with
  | nil => rfl
  | cons f fs ih =>
    rcases f with ⟨ε,F⟩
    have hblock : preNormBlock ε F (fun t i => x t i + c t) =
        fun t i => preNormBlock ε F x t i + c t := by
      have hnorm : (fun t => layerNorm ε (fun i => x t i + c t)) =
          fun t => layerNorm ε (x t) := funext fun t => congrArg (rms ε) (center_shift _ _)
      ext t i
      simp only [preNormBlock,hnorm]
      ring
    simp only [preNormStack,hblock,ih]

theorem finalNorm_shift [Nonempty ι] {τ : Type*} (x : τ → ι → ℝ) (c : τ → ℝ)
    (fs : List (ℝ × ((τ → ι → ℝ) → τ → ι → ℝ))) (ε : ℝ) (t : τ) :
    layerNorm ε (preNormStack (fun t i => x t i + c t) fs t) =
      layerNorm ε (preNormStack x fs t) := by
  rw [preNormStack_shift]
  exact congrArg (rms ε) (center_shift _ _)

end RigorousNN.Autoregressive.TokenNorm
