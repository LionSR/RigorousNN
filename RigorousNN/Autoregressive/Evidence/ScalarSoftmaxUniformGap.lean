/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
module

public import RigorousNN.Autoregressive.Evidence.ScalarSoftmaxRigidity
public import Mathlib.Analysis.Normed.Module.FiniteDimension
public import Mathlib.Combinatorics.Pigeonhole

/-!
# A finite softmax workload with a uniform cache error floor

Each group of `n` distinct rows is linearly independent and stays independent
under sufficiently small perturbations. On a fixed finite panel the minimum
of these margins is positive. If too many rows share the same bounded-size
zero-transcript read set, their projections into its measurement span force
that span to be the whole payload space. The margin is chosen before the cache.
-/

@[expose] public section

namespace RigorousNN.Autoregressive.HybridValueMinimax

open scoped RealInnerProductSpace BigOperators Matrix
open Submodule

universe u

private theorem panel_stability {n : ℕ} {J E : Type*} [Finite J]
    [NormedAddCommGroup E] [NormedSpace ℝ E] (p : J → E)
    (h : ∀ f : Fin n ↪ J, LinearIndependent ℝ (p ∘ f)) :
    ∃ ε : ℝ, 0 < ε ∧ ∀ (f : Fin n ↪ J) (v : Fin n → E),
      (∀ i, ‖v i - p (f i)‖ ≤ ε) → LinearIndependent ℝ v := by
  classical
  choose radius hpos hball using fun f : Fin n ↪ J => Metric.mem_nhds_iff.mp (h f).eventually
  by_cases he : Nonempty (Fin n ↪ J)
  · let _ := he
    obtain ⟨f₀, hmin⟩ := Finite.exists_min radius
    refine ⟨radius f₀ / 2, half_pos (hpos f₀), fun f v hv => hball f ?_⟩
    apply (dist_pi_lt_iff (hpos f)).mpr
    intro i
    rw [dist_eq_norm]
    exact (hv i).trans_lt ((half_lt_self (hpos f₀)).trans_le (hmin f))
  · exact ⟨1, by norm_num, fun f => (he ⟨f⟩).elim⟩

/-- Sufficiently accurate adaptive representation of a finite full-spark panel
forces a single common set of reads that completes the cache. The uniform radius
is independent of all cache rows, raw dictionary vectors, and decoders. -/
theorem finite_panel_forces_completion {n r : ℕ} {J I E : Type*} [Fintype J]
    [Fintype I] [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    [FiniteDimensional ℝ E] (p : J → E) (hdim : Module.finrank ℝ E = n)
    (hrows : ∀ f : Fin n ↪ J, LinearIndependent ℝ (p ∘ f))
    (hsize : Fintype.card {S : Finset I // S.card ≤ r} * (n - 1) < Fintype.card J) :
    ∃ ε : ℝ, 0 < ε ∧ ∀ {K : Type u} (cache : K → E) (raw : I → E)
      (D : J → (K → ℝ) → ValueTree I r),
      (∀ j x, ‖x‖ ≤ 1 → |⟪p j,x⟫ - (D j (measurements cache x)).run (measurements raw x)| ≤ ε) →
      ∃ S : Finset I, S.card ≤ r ∧ measurementSpan cache raw S = ⊤ := by
  classical
  obtain ⟨ε, hε, hstable⟩ := panel_stability p hrows
  refine ⟨ε, hε, ?_⟩
  intro K cache raw D hD
  choose S hc he using fun j => adaptive_lower cache raw (p j) r (D j) ε (hD j)
  let tag (j : J) : {S : Finset I // S.card ≤ r} := ⟨S j, hc j⟩
  obtain ⟨T,hT⟩ := Fintype.exists_lt_card_fiber_of_mul_lt_card tag hsize
  let group := Finset.univ.filter (fun j => tag j = T)
  have hcount : n ≤ group.card := by change n-1 < group.card at hT; omega
  obtain ⟨f, hgroup⟩ := Function.Embedding.exists_of_card_le_finset (α := Fin n)
    (s := group) (by simpa using hcount)
  let W := measurementSpan cache raw T.val
  have hsame (i : Fin n) : S (f i) = T.val := by
    have hm := hgroup (Set.mem_range_self i)
    have htag : tag (f i) = T := (Finset.mem_filter.mp hm).2
    exact congrArg Subtype.val htag
  let v (i : Fin n) := W.starProjection (p (f i))
  have hlin : LinearIndependent ℝ v := hstable f v (fun i => by
    rw [norm_sub_rev]
    simpa only [residual, hsame i, W, v] using he (f i))
  refine ⟨T.val,T.property,top_unique ?_⟩
  rw [← hlin.span_eq_top_of_card_eq_finrank' (by simp [hdim])]
  apply span_le.mpr
  rintro _ ⟨i,rfl⟩
  exact W.starProjection_apply_mem _

/-- **A uniform finite-panel error floor for scalar-key softmax.** On a sufficiently
large fixed panel of distinct queries against keys `0, ..., n-1`, a single positive
margin defeats all deficient cache matrices of any finite shape and all adaptive
coordinate readers. The failing query and payload may depend on the chosen reader. -/
theorem scalar_softmax_finite_panel_error_floor {n m r : ℕ} (q : Fin m → ℝ)
    (hq : Function.Injective q)
    (hsize : Fintype.card {S : Finset (Fin n) // S.card ≤ r} * (n - 1) < m) :
    ∃ ε : ℝ, 0 < ε ∧ ∀ {K : Type u} [Finite K] (A : Matrix K (Fin n) ℝ), A.rank + r < n →
      ∀ D : Fin m → (K → ℝ) → ValueTree (Fin n) r, ∃ (j : Fin m) (x : EuclideanSpace ℝ (Fin n)),
        ‖x‖ ≤ 1 ∧ ε < |⟪scalarSoftmaxRow n (q j), x⟫ -
          (D j (A *ᵥ (fun i => x i))).run (fun i => x i)| := by
  classical
  let p := scalarSoftmaxRow n ∘ q
  have hrows (f : Fin n ↪ Fin m) : LinearIndependent ℝ (p ∘ f) :=
    scalar_rows_independent (q ∘ f) (hq.comp f.injective)
  obtain ⟨ε,hε,hforce⟩ := finite_panel_forces_completion (I := Fin n) (r := r) p
    finrank_euclideanSpace_fin hrows (by simpa using hsize)
  refine ⟨ε,hε,?_⟩
  intro K _ A hdef D
  by_contra! hall
  let cache := fun k => rowVector (A k)
  let raw := fun i : Fin n => EuclideanSpace.single i (1 : ℝ)
  have hv (x : EuclideanSpace ℝ (Fin n)) : measurements raw x = (fun i => x i) := by
    funext i
    simp [raw, measurements, EuclideanSpace.inner_single_left]
  obtain ⟨S,hs,ht⟩ := hforce cache raw D (fun j x hx => by
    simpa only [cache, cache_matrix_observations, hv, p, Function.comp_apply] using hall j x hx)
  rw [measurementSpan, span_union] at ht
  have hrank := budget_of_completion _ _ _ ht
  rw [finrank_euclideanSpace_fin, finrank_cache_rows A] at hrank
  omega

/-- There is a finite panel of scalar queries in `[0,1)`, with all logits in `[0,1]`,
on which every deficient cache has worst-case error above a common positive radius.
The panel and the radius depend only on `n` and `r`. The panel is the grid
`j / m / (n + 1)`, `j < m`, with `m` one larger than `(n - 1)` times the number of
admissible supports. -/
theorem scalar_softmax_bounded_query_error_floor (n r : ℕ) :
    ∃ T : Finset ℝ, (∀ t ∈ T, t ∈ Set.Ico (0 : ℝ) 1 ∧ ∀ i : Fin n, |t * (i.val : ℝ)| ≤ 1) ∧
      ∃ ε : ℝ, 0 < ε ∧ ∀ {K : Type u} [Finite K] (A : Matrix K (Fin n) ℝ), A.rank + r < n →
      ∀ D : ℝ → (K → ℝ) → ValueTree (Fin n) r,
      ∃ t ∈ T, ∃ x : EuclideanSpace ℝ (Fin n), ‖x‖ ≤ 1 ∧
        ε < |⟪scalarSoftmaxRow n t, x⟫ - (D t (A *ᵥ (fun i => x i))).run (fun i => x i)| := by
  let m := Fintype.card {S : Finset (Fin n) // S.card ≤ r} * (n - 1) + 1
  have hm : 0 < (m : ℝ) := Nat.cast_pos.mpr (Nat.zero_lt_succ _)
  have hn : 0 < (n : ℝ) + 1 := by positivity
  let q (j : Fin m) : ℝ := (j.val : ℝ) / m / (n + 1)
  have hq : Function.Injective q := by
    intro i j hij
    apply Fin.ext
    have hcast : (i.val : ℝ) = j.val :=
      (div_left_inj' hm.ne').mp ((div_left_inj' hn.ne').mp hij)
    exact_mod_cast hcast
  obtain ⟨ε,hε,hfloor⟩ := scalar_softmax_finite_panel_error_floor (n := n) (r := r) q hq
    (by dsimp [m]; omega)
  refine ⟨Finset.univ.image q, ?_, ε, hε, fun A hdef D => ?_⟩
  swap
  · obtain ⟨i, x, hx, he⟩ := hfloor A hdef (fun i => D (q i))
    exact ⟨q i, Finset.mem_image_of_mem q (Finset.mem_univ i), x, hx, he⟩
  intro t ht
  obtain ⟨i, -, rfl⟩ := Finset.mem_image.mp ht
  have hbase : (i.val : ℝ) / m < 1 := (div_lt_one hm).mpr (by exact_mod_cast i.isLt)
  have hzero : 0 ≤ q i := div_nonneg (div_nonneg (Nat.cast_nonneg _) hm.le) hn.le
  have hone : q i < 1 := (div_lt_one hn).mpr
    (hbase.trans_le (by linarith [Nat.cast_nonneg (α := ℝ) n]))
  refine ⟨⟨hzero, hone⟩, fun j => ?_⟩
  rw [abs_of_nonneg (mul_nonneg hzero (Nat.cast_nonneg _))]
  calc
    q i * j.val ≤ q i * ((n : ℝ) + 1) := mul_le_mul_of_nonneg_left
      (by exact_mod_cast (j.isLt.le.trans (Nat.le_succ n))) hzero
    _ = (i.val : ℝ) / m := div_mul_cancel₀ _ hn.ne'
    _ ≤ 1 := hbase.le

end RigorousNN.Autoregressive.HybridValueMinimax
