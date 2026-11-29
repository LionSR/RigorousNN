/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
module

public import Mathlib.Topology.MetricSpace.HausdorffDistance
public import Mathlib.Data.Finset.Lattice.Fold
import Mathlib.Tactic.Linarith

/-!
# Sharp recovery of a Lipschitz function from finitely many values

The two extremal Lipschitz extensions give an interval containing the value at
each new point. Its midpoint is optimal among all predictions from the data.
The error bound also allows uniformly perturbed observations.
-/

@[expose] public section

open scoped NNReal

namespace RigorousNN.FNN
namespace LipschitzRecovery

variable {X : Type*} [PseudoMetricSpace X] {s : Finset X}

noncomputable section

/-- Upper McShane--Whitney envelope of the observed values. -/
def upper (hs : s.Nonempty) (K : ℝ≥0) (v : X → ℝ) (x : X) : ℝ :=
  s.inf' hs fun a => v a + (K : ℝ) * dist x a

/-- Lower envelope, obtained by reversing the sign of the observations. -/
def lower (hs : s.Nonempty) (K : ℝ≥0) (v : X → ℝ) (x : X) : ℝ :=
  -upper hs K (fun a => -v a) x

/-- The center of the interval permitted by the samples. -/
def midpoint (hs : s.Nonempty) (K : ℝ≥0) (v : X → ℝ) (x : X) : ℝ :=
  (lower hs K v x + upper hs K v x) / 2

theorem upper_le {a : X} (ha : a ∈ s) (K : ℝ≥0) (v : X → ℝ) (x : X) :
    upper ⟨a, ha⟩ K v x ≤ v a + (K : ℝ) * dist x a :=
  Finset.inf'_le _ ha

theorem le_lower {a : X} (ha : a ∈ s) (K : ℝ≥0) (v : X → ℝ) (x : X) :
    v a - (K : ℝ) * dist x a ≤ lower ⟨a, ha⟩ K v x := by
  unfold lower
  linarith [upper_le ha K (fun z => -v z) x]

/-- The envelope globally preserves the metric's Lipschitz constant. -/
theorem lipschitz_upper (hs : s.Nonempty) (K : ℝ≥0) (v : X → ℝ) :
    LipschitzWith K (upper hs K v) := by
  apply LipschitzWith.of_le_add_mul
  intro x y
  obtain ⟨a, ha, hmin⟩ := s.exists_mem_eq_inf' hs (fun a => v a + (K : ℝ) * dist y a)
  change upper hs K v x ≤ s.inf' hs _ + _
  rw [hmin]
  have htri := mul_le_mul_of_nonneg_left (dist_triangle x y a) K.2
  rw [mul_add] at htri
  rw [add_right_comm (v a), add_assoc]
  exact (upper_le ha K v x).trans (add_le_add_right htri _)

theorem lipschitz_lower (hs : s.Nonempty) (K : ℝ≥0) (v : X → ℝ) :
    LipschitzWith K (lower hs K v) := by
  apply LipschitzWith.of_dist_le_mul
  intro x y
  simpa only [lower, Real.dist_eq, neg_sub_neg, abs_sub_comm (upper hs K (fun a => -v a) y)] using
    (lipschitz_upper hs K (fun a => -v a)).dist_le_mul x y

theorem lipschitz_midpoint (hs : s.Nonempty) (K : ℝ≥0) (v : X → ℝ) :
    LipschitzWith K (midpoint hs K v) := by
  apply LipschitzWith.of_le_add_mul
  intro x y
  have h₁ := (lipschitz_lower hs K v).dist_le_mul x y
  have h₂ := (lipschitz_upper hs K v).dist_le_mul x y
  rw [Real.dist_eq, abs_le] at h₁ h₂
  unfold midpoint
  linarith [h₁.2, h₂.2]

/-- Any target consistent with the samples up to error `η` lies between the
two envelopes expanded by `η`. -/
theorem bracket (hs : s.Nonempty) {K : ℝ≥0} {f v : X → ℝ} {η : ℝ}
    (hf : LipschitzWith K f) (hv : ∀ a ∈ s, |f a - v a| ≤ η) (x : X) :
    lower hs K v x - η ≤ f x ∧ f x ≤ upper hs K v x + η := by
  have hub (g w : X → ℝ) (hg : LipschitzWith K g)
      (hw : ∀ a ∈ s, g a - w a ≤ η) : g x - η ≤ upper hs K w x := by
    apply Finset.le_inf'
    intro a ha
    have hdist := hg.dist_le_mul x a
    rw [Real.dist_eq, abs_le] at hdist
    linarith [hdist.2, hw a ha]
  have hneg : LipschitzWith K (fun z => -f z) := by
    apply LipschitzWith.of_dist_le_mul
    intro a b
    simpa only [Real.dist_eq, neg_sub_neg, abs_sub_comm (f b)] using hf.dist_le_mul a b
  have h₁ := hub (fun z => -f z) (fun z => -v z) hneg
    (fun a ha => by linarith [(abs_le.mp (hv a ha)).1])
  have h₂ := hub f v hf (fun a ha => (abs_le.mp (hv a ha)).2)
  unfold lower
  constructor <;> linarith

/-- Sharp error bound in terms of the distance to the closest observed point.
The constant on deterministic bounded noise is also one. -/
theorem midpoint_error (hs : s.Nonempty) {K : ℝ≥0} {f v : X → ℝ} {η : ℝ}
    (hf : LipschitzWith K f) (hv : ∀ a ∈ s, |f a - v a| ≤ η) (x : X) :
    |midpoint hs K v x - f x| ≤ (K : ℝ) * Metric.infDist x (s : Set X) + η := by
  obtain ⟨a, ha, hdist⟩ := s.finite_toSet.isCompact.exists_infDist_eq_dist (by simpa using hs) x
  rw [hdist, abs_le]
  have hb := bracket hs hf hv x
  have h₁ := upper_le ha K v x
  have h₂ := le_lower ha K v x
  unfold midpoint
  constructor <;> linarith [hb.1, hb.2]

/-- At an observed point, both envelopes agree with every consistent target. -/
theorem exact_on_samples {K : ℝ≥0} {f : X → ℝ} (hf : LipschitzWith K f)
    {a : X} (ha : a ∈ s) :
    lower ⟨a, ha⟩ K f a = f a ∧ upper ⟨a, ha⟩ K f a = f a := by
  have hb := bracket ⟨a, ha⟩ hf (η := 0) (v := f) (by simp) a
  have h₁ := upper_le ha K f a
  have h₂ := le_lower ha K f a
  simp only [dist_self, mul_zero, add_zero, sub_zero] at *
  exact ⟨le_antisymm hb.1 h₂, le_antisymm h₁ hb.2⟩

/-- At each query point the half-width of the admissible interval is the exact
minimax error conditional on the data. Every competing scalar prediction `t`
has error at least that large for some globally Lipschitz extension of the
same samples. -/
theorem conditional_minimax (hs : s.Nonempty) {K : ℝ≥0} {f : X → ℝ}
    (hf : LipschitzWith K f) (x : X) :
    let radius := (upper hs K f x - lower hs K f x) / 2
    (∀ g : X → ℝ, LipschitzWith K g → (∀ a ∈ s, g a = f a) →
      |midpoint hs K f x - g x| ≤ radius) ∧
    (∀ t : ℝ, ∃ g : X → ℝ, LipschitzWith K g ∧ (∀ a ∈ s, g a = f a) ∧
      radius ≤ |t - g x|) := by
  dsimp only
  constructor
  · intro g hg hgf
    have hb := bracket hs hg (η := 0) (v := f) (fun a ha => by simp [hgf a ha]) x
    rw [abs_le]
    unfold midpoint
    constructor <;> linarith [hb.1, hb.2]
  · intro t
    by_cases ht : t ≤ midpoint hs K f x
    · refine ⟨upper hs K f, lipschitz_upper hs K f,
        fun _ ha => (exact_on_samples hf ha).2, ?_⟩
      unfold midpoint at ht
      linarith [neg_le_abs (t - upper hs K f x)]
    · refine ⟨lower hs K f, lipschitz_lower hs K f,
        fun _ ha => (exact_on_samples hf ha).1, ?_⟩
      unfold midpoint at ht
      linarith [le_abs_self (t - lower hs K f x)]

/-- A matching pointwise lower bound against every estimator from observations.
The two possible targets have the same admissible all-zero observation vector
and opposite values at the query. -/
theorem sampling_lower_bound (A : Set X) (K : ℝ≥0) {η : ℝ} (hη : 0 ≤ η)
    (estimate : (A → ℝ) → X → ℝ) (x : X) :
    ∃ f : X → ℝ, LipschitzWith K f ∧ (∀ a ∈ A, |f a| ≤ η) ∧
      (K : ℝ) * Metric.infDist x A + η ≤ |estimate 0 x - f x| := by
  let g : X → ℝ := fun z => (K : ℝ) * Metric.infDist z A + η
  have hg : LipschitzWith K g := by
    apply LipschitzWith.of_dist_le_mul
    intro y z
    have h := (Metric.lipschitz_infDist_pt A).dist_le_mul y z
    simp only [Real.dist_eq, NNReal.coe_one, one_mul] at h
    change |((K : ℝ) * _ + η) - ((K : ℝ) * _ + η)| ≤ _
    rw [add_sub_add_right_eq_sub, ← mul_sub, abs_mul, abs_of_nonneg (NNReal.coe_nonneg K)]
    exact mul_le_mul_of_nonneg_left h K.2
  have hsamp (a : X) (ha : a ∈ A) : g a = η := by simp [g, Metric.infDist_zero_of_mem ha]
  by_cases h : estimate 0 x ≤ 0
  · refine ⟨g, hg, fun a ha => by simp [hsamp a ha, abs_of_nonneg hη], ?_⟩
    change g x ≤ _
    linarith [neg_le_abs (estimate 0 x - g x)]
  · refine ⟨fun z => -g z, ?_, fun a ha => by simp [hsamp a ha, abs_of_nonneg hη], ?_⟩
    · apply LipschitzWith.of_dist_le_mul
      intro y z
      simpa only [Real.dist_eq, neg_sub_neg, abs_sub_comm (g z)] using hg.dist_le_mul y z
    · change g x ≤ _
      linarith [le_abs_self (estimate 0 x - -g x)]

end
end LipschitzRecovery
end RigorousNN.FNN
