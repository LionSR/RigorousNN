/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
module

public import RigorousNN.Autoregressive.LayerNormalization
public import RigorousNN.Autoregressive.GeometricFeedback
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Positivity

/-!
# Compiling rational-weight ReLU classifiers through layer normalization

Append a zero and one to every token. Their normalized difference is positive
and supplies a common scale. A finite compiler realizes each original ReLU
score times that scale without division at any gate, preserving all class
comparisons and ties.
-/

@[expose] public section

namespace RigorousNN.Autoregressive.TokenNorm

open Finset RationalStacks GeometricFeedback

variable {ι : Type*}

/-- False and true are the two fixed anchors. -/
def anchored (x : ι → ℝ) : ι ⊕ Bool → ℝ :=
  Sum.elim x (fun b => if b then 1 else 0)

private theorem anchored_square_pos [Fintype ι] (x : ι → ℝ) :
    0 < meanSquare (center (anchored x)) := by
  have h : ∃ j, center (anchored x) j ≠ 0 := by
    by_contra! h
    have h₀ := h (Sum.inr false)
    have h₁ := h (Sum.inr true)
    simp [center,anchored] at h₀ h₁
    linarith
  obtain ⟨j,hj⟩ := h
  exact div_pos (sum_pos' (fun _ _ => sq_nonneg _) ⟨j,mem_univ _,sq_pos_of_ne_zero hj⟩)
    (by exact_mod_cast (Fintype.card_pos : 0 < Fintype.card (ι ⊕ Bool)))

/-- The inverse standard deviation is positive even with zero stabilizer,
since a token containing a zero and a one has nonzero variance. -/
noncomputable def anchorScale [Fintype ι] (ε : ℝ) (x : ι → ℝ) : ℝ :=
  (Real.sqrt (ε + meanSquare (center (anchored x))))⁻¹

theorem anchorScale_pos [Fintype ι] {ε : ℝ} (hε : 0 ≤ ε) (x : ι → ℝ) :
    0 < anchorScale ε x := inv_pos.mpr (Real.sqrt_pos.mpr
      (add_pos_of_nonneg_of_pos hε (anchored_square_pos x)))

theorem anchor_difference [Fintype ι] (ε : ℝ) (x : ι → ℝ) :
    let y := layerNorm ε (anchored x)
    y (.inr true) - y (.inr false) = anchorScale ε x := by
  dsimp [layerNorm,rms,center,anchored,anchorScale]
  ring

theorem anchored_coordinate [Fintype ι] (ε : ℝ) (x : ι → ℝ) (i : ι) :
    let y := layerNorm ε (anchored x)
    y (.inl i) - y (.inr false) = anchorScale ε x * x i := by
  dsimp [layerNorm,rms,center,anchored,anchorScale]
  ring

/-- Compile original constants onto the scale channel and subtract the zero
anchor from input coordinates. All operations remain rational affine/ReLU. -/
def liftAnchored : Circuit ι → Circuit (ι ⊕ Bool)
  | .input i => .add (.input (.inl i)) (.scale (-1) (.input (.inr false)))
  | .const c => .scale c (.add (.input (.inr true)) (.scale (-1) (.input (.inr false))))
  | .add f g => .add (liftAnchored f) (liftAnchored g)
  | .scale c f => .scale c (liftAnchored f)
  | .relu f => .relu (liftAnchored f)

/-- One common positive factor relates every compiled score to its source. -/
theorem liftAnchored_correct [Fintype ι] {ε : ℝ} (hε : 0 ≤ ε) (x : ι → ℝ) (f : Circuit ι) :
    evalReal (layerNorm ε (anchored x)) (liftAnchored f) = anchorScale ε x * evalReal x f := by
  let y := layerNorm ε (anchored x)
  have ha : 0 ≤ anchorScale ε x := (anchorScale_pos hε x).le
  induction f with
  | input i =>
    simpa [liftAnchored,evalReal,sub_eq_add_neg] using anchored_coordinate ε x i
  | const c =>
    change (c : ℝ) * (y (.inr true) + ((-1 : ℚ) : ℝ) * y (.inr false)) = _
    rw [show y (.inr true) + ((-1 : ℚ) : ℝ) * y (.inr false) =
      y (.inr true) - y (.inr false) by norm_num [sub_eq_add_neg],anchor_difference ε x]
    simp only [evalReal]
    ring
  | add f g hf hg => simp only [liftAnchored,evalReal,hf,hg,mul_add]
  | scale c f hf => simp only [liftAnchored,evalReal,hf]; ring
  | relu f hf =>
    simp only [liftAnchored,evalReal,hf,mul_max_of_nonneg _ _ ha,mul_zero]

/-- Pairwise score order includes ties, hence all argmax decisions survive. -/
theorem liftAnchored_order [Fintype ι] {ε : ℝ} (hε : 0 ≤ ε) (x : ι → ℝ) (f g : Circuit ι) :
    evalReal (layerNorm ε (anchored x)) (liftAnchored f) ≤
      evalReal (layerNorm ε (anchored x)) (liftAnchored g) ↔ evalReal x f ≤ evalReal x g := by
  rw [liftAnchored_correct hε, liftAnchored_correct hε,
    mul_le_mul_iff_right₀ (anchorScale_pos hε x)]

/-- One appended coordinate of arbitrary fixed value. -/
def singleAnchored (c : ℝ) (x : ι → ℝ) : ι ⊕ Unit → ℝ := Sum.elim x (fun _ => c)

/-- At positive stabilizer a single anchor makes the representation injective. -/
theorem singleAnchor_injective [Fintype ι] {ε : ℝ} (hε : 0 < ε) (c : ℝ) :
    Function.Injective (fun x : ι → ℝ => layerNorm ε (singleAnchored c x)) := by
  intro x y h
  obtain ⟨k,hk⟩ := (layerNorm_eq_iff hε _ _).mp h
  have hk₀ : c = c + k := hk (.inr ())
  funext i
  have hi : x i = y i + k := hk (.inl i)
  linarith

/-- At zero stabilizer, positive dilations about a single anchor agree. -/
theorem singleAnchor_zero_dilation [Fintype ι] (c : ℝ) {s : ℝ} (hs : 0 < s) (x : ι → ℝ) :
    layerNorm 0 (singleAnchored c (fun i => c + s*(x i-c))) = layerNorm 0 (singleAnchored c x) := by
  let u := singleAnchored c x
  have h : singleAnchored c (fun i => c + s*(x i-c)) =
      fun i => s * u i + (c - s*c) := by
    funext i
    cases i with
    | inl i => change c+s*(x i-c) = s*x i+(c-s*c); ring
    | inr i => change c = s*c+(c-s*c); ring
  have hscale : center (fun i => s * u i) = fun i => s * center u i := by
    funext i
    simp only [center,mean,← mul_sum,mul_div_assoc]
    ring
  rw [h,layerNorm,center_shift,hscale,rms_zero_scale s hs]
  rfl

/-- For every real anchor at zero stabilizer, some rational scalar threshold
cannot be recovered by any postprocessing of the normalized token. -/
theorem singleAnchor_threshold_impossible (c : ℝ) :
    ∃ q : ℚ, ¬ ∃ classify : (Unit ⊕ Unit → ℝ) → Prop, ∀ x : ℝ,
      classify (layerNorm 0 (singleAnchored c (fun _ : Unit => x))) ↔ (q : ℝ) ≤ x := by
  obtain ⟨n,hn⟩ := exists_nat_gt c
  refine ⟨n,?_⟩
  rintro ⟨classify,hclass⟩
  let x := (c + n)/2
  have hx : x < n := by dsimp [x]; linarith
  have he := singleAnchor_zero_dilation c (s := 2) (by norm_num) (fun _ : Unit => x)
  have hy : c + 2 * (x-c) = n := by dsimp [x]; ring
  simp only [hy] at he
  have hyes := (hclass n).2 (by norm_cast)
  rw [he] at hyes
  have hno := (hclass x).1 hyes
  exact hx.not_ge (by exact_mod_cast hno)

private theorem singleAnchor_same_side (c x y : ℝ)
    (h : (c < x ∧ c < y) ∨ (x < c ∧ y < c)) :
    layerNorm 0 (singleAnchored c (fun _ : Unit => x)) =
      layerNorm 0 (singleAnchored c (fun _ : Unit => y)) := by
  have h₀ : x-c ≠ 0 := sub_ne_zero.mpr (h.elim (fun h => h.1.ne') (fun h => h.1.ne))
  have hs : 0 < (y-c)/(x-c) := h.elim
    (fun h => div_pos (sub_pos.mpr h.2) (sub_pos.mpr h.1))
    (fun h => div_pos_of_neg_of_neg (sub_neg.mpr h.2) (sub_neg.mpr h.1))
  have he := singleAnchor_zero_dilation c hs (fun _ : Unit => x)
  rw [div_mul_cancel₀ _ h₀, add_sub_cancel] at he
  exact he.symm

/-- A fixed two-ReLU score giving the absolute value of a scalar feature. -/
def magnitudeCircuit : Circuit Unit :=
  .add (.relu (.input ())) (.relu (.scale (-1) (.input ())))

private theorem magnitudeCircuit_eval (x : ℝ) :
    evalReal (fun _ : Unit => x) magnitudeCircuit = |x| := by
  by_cases h : 0 ≤ x
  · simp [evalReal,magnitudeCircuit,abs_of_nonneg h,max_eq_left h,
      max_eq_right (neg_nonpos.mpr h)]
  · have h' := (lt_of_not_ge h).le
    simp [evalReal,magnitudeCircuit,abs_of_nonpos h',max_eq_right h',
      max_eq_left (neg_nonneg.mpr h')]

/-- Even when the single anchor may be chosen *for this classifier*, no
decoder can recover the fixed rational ReLU decision |x| ≤ 1 at zero stabilizer. -/
theorem singleAnchor_band_impossible (c : ℝ) :
    ¬ ∃ classify : (Unit ⊕ Unit → ℝ) → Prop, ∀ x : ℝ,
      classify (layerNorm 0 (singleAnchored c (fun _ : Unit => x))) ↔
        evalReal (fun _ : Unit => x) magnitudeCircuit ≤ 1 := by
  rintro ⟨classify,h⟩
  simp only [magnitudeCircuit_eval] at h
  by_cases hc : c ≤ 0
  · have he := singleAnchor_same_side c 1 2 (Or.inl ⟨by linarith,by linarith⟩)
    have hyes := (h 1).2 (by norm_num)
    rw [he] at hyes
    have hbad := (h 2).1 hyes
    norm_num at hbad
  · have he := singleAnchor_same_side c (-1) (-2) (Or.inr ⟨by linarith,by linarith⟩)
    have hyes := (h (-1)).2 (by norm_num)
    rw [he] at hyes
    have hbad := (h (-2)).1 hyes
    norm_num at hbad

end RigorousNN.Autoregressive.TokenNorm
