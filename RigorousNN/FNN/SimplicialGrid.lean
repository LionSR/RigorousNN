/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
module

public import Mathlib.MeasureTheory.Measure.Lebesgue.Basic
public import Mathlib.MeasureTheory.Measure.Real
public import Mathlib.Data.Fin.Tuple.Basic
public import Mathlib.Tactic.Linarith

/-!
# Barycentric weights on the standard simplicial grid

Rounding all coordinates with the same uniform threshold produces the nodal
weights of the standard subdivision of a cube into simplices. Each weight
is the length of a single interval, hence the positive part of the difference
between a minimum and a maximum of affine forms.
-/

@[expose] public section

namespace RigorousNN.FNN.SimplicialGrid
noncomputable section
open Set MeasureTheory
open scoped BigOperators Function

/-- Grid labels before division by the common number of cells. -/
abbrev Nodes (k : ℕ) (m : Fin k → ℕ) := (i : Fin k) → Fin (m i + 1)

/-- Affine lower endpoints, including the threshold zero. -/
def lowerForms {k : ℕ} {m : Fin k → ℕ} (z : Nodes k m) (u : Fin k → ℝ) : Fin (k + 1) → ℝ :=
  Fin.cons 0 (fun i => (z i).val - u i)

/-- Affine upper endpoints, including the threshold one. -/
def upperForms {k : ℕ} {m : Fin k → ℕ} (z : Nodes k m) (u : Fin k → ℝ) : Fin (k + 1) → ℝ :=
  Fin.cons 1 (fun i => (z i).val + 1 - u i)

def lowerEnd {k : ℕ} {m : Fin k → ℕ} (z : Nodes k m) (u : Fin k → ℝ) : ℝ :=
  Finset.univ.sup' Finset.univ_nonempty (lowerForms z u)

def upperEnd {k : ℕ} {m : Fin k → ℕ} (z : Nodes k m) (u : Fin k → ℝ) : ℝ :=
  Finset.univ.inf' Finset.univ_nonempty (upperForms z u)

/-- Simplicial nodal weight, evaluated in mesh coordinates. -/
def hat {k : ℕ} {m : Fin k → ℕ} (z : Nodes k m) (u : Fin k → ℝ) : ℝ :=
  max (upperEnd z u - lowerEnd z u) 0

private def event {k : ℕ} {m : Fin k → ℕ} (u : Fin k → ℝ) (z : Nodes k m) :=
  Ioc (lowerEnd z u) (upperEnd z u)

private lemma event_length {k : ℕ} {m : Fin k → ℕ} (u : Fin k → ℝ) (z : Nodes k m) :
    volume.real (event u z) = hat z u := Real.volume_real_Ioc

private lemma mem_event {k : ℕ} {m : Fin k → ℕ} {u : Fin k → ℝ} {z : Nodes k m} {t : ℝ} :
    t ∈ event u z ↔ t ∈ Ioc 0 1 ∧ ∀ i, (z i).val < u i + t ∧ u i + t ≤ (z i).val + 1 := by
  simp only [event, mem_Ioc, lowerEnd, upperEnd, Finset.sup'_lt_iff, Finset.le_inf'_iff,
    Finset.mem_univ, forall_const, Fin.forall_fin_succ, lowerForms, upperForms,
    Fin.cons_zero, Fin.cons_succ, sub_lt_iff_lt_add', le_sub_iff_add_le']
  exact ⟨fun h => ⟨⟨h.1.1, h.2.1⟩, fun i => ⟨h.1.2 i, h.2.2 i⟩⟩,
    fun h => ⟨⟨h.1.1, fun i => (h.2 i).1⟩, h.1.2, fun i => (h.2 i).2⟩⟩

private lemma event_disjoint {k : ℕ} {m : Fin k → ℕ} (u : Fin k → ℝ) :
    Pairwise (Disjoint on event (m := m) u) := by
  intro z w hzw
  change Disjoint (event u z) (event u w)
  rw [Set.disjoint_left]
  intro t hz hw
  have he (i) : z i = w i := by
    obtain ⟨hz₁, hz₂⟩ := (mem_event.mp hz).2 i
    obtain ⟨hw₁, hw₂⟩ := (mem_event.mp hw).2 i
    apply Fin.ext
    have h₁ : ((z i).val : ℝ) < (w i).val + 1 := hz₁.trans_le hw₂
    have h₂ : ((w i).val : ℝ) < (z i).val + 1 := hw₁.trans_le hz₂
    have h₁' : (z i).val < (w i).val + 1 := by exact_mod_cast h₁
    have h₂' : (w i).val < (z i).val + 1 := by exact_mod_cast h₂
    omega
  exact hzw (funext he)

private lemma event_exists {k : ℕ} {m : Fin k → ℕ} {u : Fin k → ℝ} (hu : ∀ i, 0 ≤ u i ∧ u i ≤ m i)
    {t : ℝ} (ht : t ∈ Ioc 0 1) : ∃ z : Nodes k m, t ∈ event u z := by
  let a (i : Fin k) := ⌈u i + t⌉₊
  have hpos (i) : 0 < a i := Nat.ceil_pos.mpr (by linarith [(hu i).1, ht.1])
  have hle (i) : a i ≤ m i + 1 := Nat.ceil_le.mpr (by push_cast; linarith [(hu i).2, ht.2])
  let z (i : Fin k) : Fin (m i + 1) := ⟨a i - 1, by have := hle i; omega⟩
  refine ⟨z, mem_event.mpr ⟨ht, fun i => ?_⟩⟩
  have h₁ : a i - 1 < a i := by have := hpos i; omega
  have h₂ := Nat.le_ceil (u i+t)
  have hsum : (z i).val + 1 = a i := Nat.sub_add_cancel (hpos i)
  exact ⟨Nat.lt_ceil.mp h₁, (by exact_mod_cast hsum : ((z i).val : ℝ) + 1 = a i) ▸ h₂⟩

private theorem event_union {k : ℕ} {m : Fin k → ℕ} {u : Fin k → ℝ}
    (hu : ∀ i, 0 ≤ u i ∧ u i ≤ m i) :
    (⋃ z : Nodes k m, event u z) = Ioc 0 1 := by
  ext t
  simp only [mem_iUnion]
  exact ⟨fun ⟨z, hz⟩ => (mem_event.mp hz).1, event_exists hu⟩

/-- The nodal weights form a partition of unity in the entire mesh box. -/
theorem hat_sum {k : ℕ} {m : Fin k → ℕ} {u : Fin k → ℝ} (hu : ∀ i, 0 ≤ u i ∧ u i ≤ m i) :
    ∑ z : Nodes k m, hat z u = 1 := by
  have h := measureReal_iUnion_fintype (μ := volume) (event_disjoint (m := m) u)
    (fun _ => measurableSet_Ioc) (fun _ => by simp [event, Real.volume_Ioc])
  simpa only [event_union hu, Real.volume_real_Ioc_of_le zero_le_one, sub_zero, event_length]
    using h.symm

theorem hat_nonneg {k : ℕ} {m : Fin k → ℕ} (z : Nodes k m) (u : Fin k → ℝ) :
    0 ≤ hat z u := le_max_right _ _

private lemma event_nonempty_of_hat_pos {k : ℕ} {m : Fin k → ℕ} {z : Nodes k m} {u : Fin k → ℝ}
    (hz : 0 < hat z u) : (event u z).Nonempty := by
  apply Set.nonempty_Ioc.mpr
  change 0 < max (upperEnd z u - lowerEnd z u) 0 at hz
  simpa using hz

/-- A positive nodal weight is local to the nearest two grid levels in each coordinate. -/
theorem hat_support {k : ℕ} {m : Fin k → ℕ} {u : Fin k → ℝ} {z : Nodes k m}
    (hz : 0 < hat z u) (i : Fin k) : |(z i).val - u i| ≤ 1 := by
  obtain ⟨t, ht⟩ := event_nonempty_of_hat_pos hz
  obtain ⟨h₀, h₁⟩ := (mem_event.mp ht).1
  obtain ⟨hl, hr⟩ := (mem_event.mp ht).2 i
  rw [abs_le]
  constructor <;> linarith

/-- Although the label table has a product number of vertices, at each query
at most `k+1` of their nodal weights are positive. This includes ties and
points on grid faces. -/
theorem active_hats_card {k : ℕ} {m : Fin k → ℕ} {u : Fin k → ℝ}
    (hu : ∀ i, 0 ≤ u i ∧ u i ≤ m i) :
    (Finset.univ.filter (fun z : Nodes k m => 0 < hat z u)).card ≤ k + 1 := by
  classical
  let S := Finset.univ.filter (fun z : Nodes k m => 0 < hat z u)
  let point (i : Fin k) : ℝ := ⌊u i⌋₊ + 1 - u i
  let T := insert 0 (Finset.univ.image point)
  have hT (z : Nodes k m) (hz : z ∈ S) : lowerEnd z u ∈ T := by
    by_cases h₀ : lowerEnd z u = 0
    · simp [T, h₀]
    have hn : 0 ≤ lowerEnd z u := Finset.le_sup' (lowerForms z u) (Finset.mem_univ 0)
    have hpos : 0 < lowerEnd z u := lt_of_le_of_ne hn (Ne.symm h₀)
    obtain ⟨t, ht⟩ := event_nonempty_of_hat_pos (Finset.mem_filter.mp hz).2
    have hlt : lowerEnd z u < 1 := ht.1.trans_le (mem_event.mp ht).1.2
    obtain ⟨j, _, he⟩ := Finset.univ.exists_mem_eq_sup' Finset.univ_nonempty (lowerForms z u)
    change lowerEnd z u = lowerForms z u j at he
    cases j using Fin.cases with
    | zero => exact (h₀ he).elim
    | succ i =>
      change lowerEnd z u = (z i).val - u i at he
      have hfloor := Nat.floor_le (hu i).1
      have hceil := Nat.lt_floor_add_one (u i)
      have h₁ : (⌊u i⌋₊ : ℝ) < (z i).val := by linarith
      have h₂ : ((z i).val : ℝ) < ⌊u i⌋₊ + 2 := by linarith
      have h₁' : ⌊u i⌋₊ < (z i).val := by exact_mod_cast h₁
      have h₂' : (z i).val < ⌊u i⌋₊ + 2 := by exact_mod_cast h₂
      have he' : lowerEnd z u = point i := by
        rw [he, show (z i).val = ⌊u i⌋₊ + 1 by omega]
        simp [point]
      exact he' ▸ Finset.mem_insert_of_mem (Finset.mem_image_of_mem _ (Finset.mem_univ i))
  let enc (z : S) : T := ⟨lowerEnd z.val u, hT _ z.prop⟩
  have hinj : Function.Injective enc := by
    intro a b he
    apply Subtype.ext
    by_contra hab
    have hlow : lowerEnd a.val u = lowerEnd b.val u := congrArg Subtype.val he
    obtain ⟨_, ha⟩ := event_nonempty_of_hat_pos (Finset.mem_filter.mp a.prop).2
    obtain ⟨_, hb⟩ := event_nonempty_of_hat_pos (Finset.mem_filter.mp b.prop).2
    have ha' : lowerEnd a.val u < upperEnd a.val u := ha.1.trans_le ha.2
    have hb' : lowerEnd b.val u < upperEnd b.val u := hb.1.trans_le hb.2
    let t := min (upperEnd a.val u) (upperEnd b.val u)
    have hat : t ∈ event u a.val := ⟨lt_min ha' (hlow ▸ hb'), min_le_left _ _⟩
    have hbt : t ∈ event u b.val := ⟨hlow ▸ hat.1, min_le_right _ _⟩
    exact Set.disjoint_left.mp (event_disjoint u hab) hat hbt
  have hc := Fintype.card_le_of_injective enc hinj
  simp only [Fintype.card_coe] at hc
  apply hc.trans
  have hi := Finset.card_image_le (s := Finset.univ) (f := point)
  have ht := Finset.card_insert_le 0 (Finset.univ.image point)
  simp only [Finset.card_univ, Fintype.card_fin] at hi
  exact ht.trans (Nat.add_le_add_right hi 1)

private lemma coordinate_union {k : ℕ} {m : Fin k → ℕ} {u : Fin k → ℝ}
    (hu : ∀ i, 0 ≤ u i ∧ u i ≤ m i)
    (i : Fin k) (a : ℕ) (ha' : u i < a + 1) :
    (⋃ z ∈ Finset.univ.filter (fun z : Nodes k m => a < (z i).val), event u z) =
      Ioc (a + 1 - u i) 1 := by
  ext t
  simp only [mem_iUnion, Finset.mem_filter, Finset.mem_univ, true_and, exists_prop]
  constructor
  · rintro ⟨z, hz, ht⟩
    have hl : (a : ℝ) + 1 ≤ (z i).val := by exact_mod_cast hz
    exact ⟨by linarith [((mem_event.mp ht).2 i).1], (mem_event.mp ht).1.2⟩
  · intro ht
    have hz₀ : 0 < t := by linarith [ht.1]
    obtain ⟨z, hz⟩ := event_exists hu ⟨hz₀, ht.2⟩
    refine ⟨z, ?_, hz⟩
    have h : (a:ℝ) < (z i).val := by linarith [ht.1, ((mem_event.mp hz).2 i).2]
    exact_mod_cast h

/-- Every coordinate has exactly the law of unbiased rounding between its
two nearest levels, for any observable of that coordinate. -/
theorem hat_marginal {k : ℕ} {m : Fin k → ℕ} {u : Fin k → ℝ}
    (hu : ∀ i, 0 ≤ u i ∧ u i ≤ m i) (i : Fin k) (a : ℕ)
    (ha : a ≤ u i) (ha' : u i < a + 1) (φ : ℕ → ℝ) :
    ∑ z : Nodes k m, hat z u * φ (z i).val =
      (a + 1 - u i) * φ a + (u i - a) * φ (a + 1) := by
  classical
  let S := Finset.univ.filter (fun z : Nodes k m => a < (z i).val)
  have hS : (∑ z ∈ S, hat z u) = u i-a := by
    have h := measureReal_biUnion_finset (μ := volume) (s := S) ((event_disjoint u).set_pairwise _)
      (fun _ _ => measurableSet_Ioc) (fun _ _ => by simp [event, Real.volume_Ioc])
    change volume.real (⋃ z ∈ Finset.univ.filter _, event u z) = _ at h
    rw [coordinate_union hu i a ha', Real.volume_real_Ioc_of_le (by linarith)] at h
    simp only [event_length] at h
    dsimp [S]
    linarith
  have hstep (z : Nodes k m) : hat z u * φ (z i).val = hat z u * φ a +
      (if a < (z i).val then hat z u else 0) * (φ (a + 1) - φ a) := by
    by_cases hz : hat z u = 0
    · simp [hz]
    obtain ⟨t, ht⟩ := event_nonempty_of_hat_pos ((hat_nonneg z u).lt_of_ne' hz)
    obtain ⟨hl, hr⟩ := (mem_event.mp ht).2 i
    obtain ⟨h₀, h₁⟩ := (mem_event.mp ht).1
    have hlo : (a : ℝ) < (z i).val + 1 := by linarith
    have hhi : ((z i).val : ℝ) < a + 2 := by linarith
    have hlo' : a < (z i).val + 1 := by exact_mod_cast hlo
    have hhi' : (z i).val < a + 2 := by exact_mod_cast hhi
    rcases (show (z i).val = a ∨ (z i).val = a+1 by omega) with he | he
    · simp [he]
    · simp [he]
      ring
  simp only [hstep, Finset.sum_add_distrib, ← Finset.sum_mul, hat_sum hu, one_mul,
    ← Finset.sum_filter]
  change φ a + (∑ z ∈ S, hat z u) * (φ (a + 1) - φ a) = _
  rw [hS]
  ring

/-- Reproduction of every coordinate, hence of every affine function. -/
theorem hat_barycenter {k : ℕ} {m : Fin k → ℕ} {u : Fin k → ℝ}
    (hu : ∀ i, 0 ≤ u i ∧ u i ≤ m i) (i : Fin k) :
    ∑ z : Nodes k m, hat z u * (z i).val = u i := by
  rw [hat_marginal hu i _ (Nat.floor_le (hu i).1) (Nat.lt_floor_add_one _) (fun j => (j : ℝ))]
  push_cast
  ring

/-- The exact coordinate variance is the Bernoulli variance of the fractional
part. It never exceeds a quarter of one squared mesh unit. -/
theorem hat_variance {k : ℕ} {m : Fin k → ℕ} {u : Fin k → ℝ}
    (hu : ∀ i, 0 ≤ u i ∧ u i ≤ m i) (i : Fin k) :
    ∑ z : Nodes k m, hat z u * ((z i).val - u i)^2 =
      (u i - ⌊u i⌋₊) * (1 - (u i - ⌊u i⌋₊)) := by
  rw [hat_marginal hu i _ (Nat.floor_le (hu i).1) (Nat.lt_floor_add_one _)
    (fun j => ((j:ℝ) - u i)^2)]
  push_cast
  ring

theorem hat_variance_le {k : ℕ} {m : Fin k → ℕ} {u : Fin k → ℝ}
    (hu : ∀ i, 0 ≤ u i ∧ u i ≤ m i) (i : Fin k) :
    ∑ z : Nodes k m, hat z u * ((z i).val - u i)^2 ≤ 1 / 4 := by
  rw [hat_variance hu]
  nlinarith [sq_nonneg (u i - ⌊u i⌋₊ - 1/2)]

end
end RigorousNN.FNN.SimplicialGrid
