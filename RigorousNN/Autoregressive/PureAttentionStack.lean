/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
module

public import RigorousNN.Autoregressive.SoftmaxCollapse
public import Mathlib.Topology.MetricSpace.Pseudo.Pi
public import Mathlib.Topology.MetricSpace.Lipschitz

/-!
# Token separation after repeated content-only multihead attention

The signed output projection may mix any number of heads. Each scalar value
coordinate has a corresponding query/key pair; vector-valued heads use the
same pair for their coordinates. All positions use the same tokenwise maps.
The theorem accounts for their Lipschitz constants in the token sup norm.
-/

@[expose] public section

open Finset
open scoped NNReal

namespace RigorousNN.Autoregressive.Collapse

variable {I H D E : Type*} [Fintype I] [Nonempty I] [Fintype H] [Fintype D]
  [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-- All-to-all content attention, followed by a shared affine projection. -/
noncomputable def projectHeads (q k : H → (D → ℝ) → E) (v : H → (D → ℝ) → ℝ)
    (w : D → H → ℝ) (bias : D → ℝ) (x : I → D → ℝ) : I → D → ℝ := fun i c =>
  bias c + ∑ h, w c h * contentHead (q h ∘ x) (k h ∘ x) (v h ∘ x) i

/-- Per-layer cubic diameter bound with the actual output projection weights.
No positional features are inserted between layers. -/
theorem projected_head_cubic (q k : H → (D → ℝ) → E) (v : H → (D → ℝ) → ℝ)
    (w : D → H → ℝ) (bias : D → ℝ) (Q K V : H → ℝ≥0)
    (hq : ∀ h, LipschitzWith (Q h) (q h)) (hk : ∀ h, LipschitzWith (K h) (k h))
    (hv : ∀ h, LipschitzWith (V h) (v h)) {C R : ℝ} (hC : 0 ≤ C) (hR : 0 ≤ R)
    (hw : ∀ c, (∑ h, |w c h| * V h * Q h * K h) ≤ 4 * C)
    (x : I → D → ℝ) (hx : ∀ i j, dist (x i) (x j) ≤ R) (i j : I) :
    dist (projectHeads q k v w bias x i) (projectHeads q k v w bias x j) ≤ C * R ^ 3 := by
  apply (dist_pi_le_iff (by positivity)).mpr
  intro c
  let read h := contentHead (q h ∘ x) (k h ∘ x) (v h ∘ x)
  have hh (h) : |read h i - read h j| ≤ (V h : ℝ)*R*((Q h : ℝ)*R)*((K h : ℝ)*R)/4 := by
    apply content_head_cubic _ _ _ (by positivity) (by positivity) (by positivity)
    · intro a b
      simpa only [Function.comp_apply, ← dist_eq_norm] using (hq h).dist_le_mul_of_le (hx a b)
    · intro a b
      simpa only [Function.comp_apply, ← dist_eq_norm] using (hk h).dist_le_mul_of_le (hx a b)
    · intro a b
      simpa only [Function.comp_apply, ← Real.dist_eq] using (hv h).dist_le_mul_of_le (hx a b)
  change |(bias c + ∑ h, w c h * read h i) - (bias c + ∑ h, w c h * read h j)| ≤ _
  rw [add_sub_add_left_eq_sub, ← sum_sub_distrib]
  simp_rw [← mul_sub]
  apply (abs_sum_le_sum_abs ..).trans
  calc
    _ ≤ ∑ h, (|w c h| * V h * Q h * K h) * (R ^ 3/4) := by
      apply sum_le_sum
      intro h _
      rw [abs_mul]
      exact (mul_le_mul_of_nonneg_left (hh h) (abs_nonneg _)).trans_eq (by ring)
    _ = (∑ h, |w c h| * V h * Q h * K h) * (R ^ 3/4) := (sum_mul ..).symm
    _ ≤ (4 * C) * (R ^ 3/4) := mul_le_mul_of_nonneg_right (hw c) (by positivity)
    _ = _ := by ring

/-- At any scale s with Cs²≤1, an initial diameter at most s z gives diameter
at most s z^(3^t) after t tied rounds. The conclusion is informative for z<1. -/
theorem tied_content_collapse (q k : H → (D → ℝ) → E) (v : H → (D → ℝ) → ℝ)
    (w : D → H → ℝ) (bias : D → ℝ) (Q K V : H → ℝ≥0)
    (hq : ∀ h, LipschitzWith (Q h) (q h)) (hk : ∀ h, LipschitzWith (K h) (k h))
    (hv : ∀ h, LipschitzWith (V h) (v h)) {C s z : ℝ} (hC : 0 ≤ C) (hs : 0 ≤ s) (hz : 0 ≤ z)
    (hw : ∀ c, (∑ h, |w c h| * V h * Q h * K h) ≤ 4 * C)
    (hscale : C * s ^ 2 ≤ 1) (x : I → D → ℝ) (hx : ∀ i j, dist (x i) (x j) ≤ s * z) (t : ℕ) :
    let x' := (projectHeads q k v w bias)^[t] x
    ∀ i j, dist (x' i) (x' j) ≤ s * z^(3^t) := by
  dsimp only
  induction t with
  | zero => simpa using hx
  | succ t ih =>
    intro i j
    rw [Function.iterate_succ_apply']
    apply (projected_head_cubic q k v w bias Q K V hq hk hv hC (by positivity) hw _ ih i j).trans
    rw [pow_succ 3, pow_mul]
    calc
      C*(s * z^(3^t))^3 = (C * s ^ 2)*(s*(z^(3^t))^3) := by ring
      _ ≤ 1*(s*(z^(3^t))^3) := mul_le_mul_of_nonneg_right hscale (by positivity)
      _ = _ := one_mul _

end RigorousNN.Autoregressive.Collapse
