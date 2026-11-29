/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
module

public import RigorousNN.Autoregressive.Evidence.HybridValueMinimax
public import RigorousNN.Autoregressive.LinearAttention
public import Mathlib.Data.Fintype.Pigeonhole

/-!
# Exact representation of a scalar-key softmax family by a shared value cache

One-dimensional queries against the fixed scalar keys `0, …, n - 1` trace a
normalized exponential curve in `n`-dimensional row space. Every `n` distinct
rows span that space. An arbitrary deterministic adaptive reader with a fixed
linear cache has only finitely many candidate zero-transcript supports. If it
computes the whole curve exactly, a single support with the same read budget
already completes the cache to the full row space.
-/

@[expose] public section

namespace RigorousNN.Autoregressive.HybridValueMinimax

open scoped RealInnerProductSpace BigOperators Matrix
open Submodule

variable {E K I J : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E] [FiniteDimensional ℝ E]

/-- A shared linear cache followed by a query- and cache-dependent adaptive read tree.
The cache and each raw dictionary entry return one exact real scalar. -/
def ExactWorkload (cache : K → E) (raw : I → E) (target : J → E) (r : ℕ) : Prop :=
  ∃ D : J → (K → ℝ) → ValueTree I r, ∀ j x, ‖x‖ ≤ 1 →
    (D j (measurements cache x)).run (measurements raw x) = ⟪target j, x⟫

private theorem exactRow_iff [Finite K] (cache : K → E) (raw : I → E) (p : E) (r : ℕ) :
    (∃ D : (K → ℝ) → ValueTree I r, ∀ x, ‖x‖ ≤ 1 →
      (D (measurements cache x)).run (measurements raw x) = ⟪p,x⟫) ↔
    ∃ S : Finset I, S.card ≤ r ∧ p ∈ measurementSpan cache raw S := by
  constructor
  · rintro ⟨D, hD⟩
    obtain ⟨S, hs, he⟩ := adaptive_lower cache raw p r D 0 (fun x hx => by simp [hD x hx])
    have hzero := norm_eq_zero.mp (le_antisymm he (norm_nonneg _))
    exact ⟨S, hs, starProjection_eq_self_iff.mp (sub_eq_zero.mp hzero).symm⟩
  · rintro ⟨S, hs, hp⟩
    obtain ⟨D, hD⟩ := fixed_attains cache raw p r S hs
    refine ⟨D, fun x hx => ?_⟩
    have he := hD x hx
    rw [residual, starProjection_eq_self_iff.mpr hp, sub_self, norm_zero] at he
    exact (sub_eq_zero.mp (abs_eq_zero.mp (le_antisymm he (abs_nonneg _)))).symm

/-- When any `d` distinct queries span the payload space, all query-dependent adaptive
strategies collapse to one common static batch. The query type can be any infinite type. -/
theorem exact_full_spark_iff [Finite K] [Finite I] [Infinite J]
    (cache : K → E) (raw : I → E) (p : J → E) (r d : ℕ)
    (hspan : ∀ f : Fin d → J, Function.Injective f → span ℝ (Set.range (p ∘ f)) = ⊤) :
    ExactWorkload cache raw p r ↔
      ∃ S : Finset I, S.card ≤ r ∧ measurementSpan cache raw S = ⊤ := by
  classical
  constructor
  · rintro ⟨D,hD⟩
    choose S hc hm using fun j => (exactRow_iff cache raw (p j) r).mp ⟨D j,hD j⟩
    obtain ⟨T, hinf⟩ := Finite.exists_infinite_fiber S
    let F := S ⁻¹' {T}
    let _ : Infinite F := hinf
    let f : Fin d → J := fun i => ((Infinite.natEmbedding F i.val).val : J)
    have hT (y : F) : S y.val = T := y.property
    have hf : Function.Injective f := Subtype.val_injective.comp
      ((Infinite.natEmbedding F).injective.comp Fin.val_injective)
    obtain ⟨y⟩ := Infinite.nonempty F
    refine ⟨T, hT y ▸ hc y.val, top_unique ?_⟩
    rw [← hspan f hf]
    apply span_le.mpr
    rintro _ ⟨i,rfl⟩
    exact hT (Infinite.natEmbedding F i.val) ▸ hm (f i)
  · rintro ⟨S,hs,hS⟩
    choose D hD using fun j => (exactRow_iff cache raw (p j) r).mpr
      ⟨S,hs,by simp [hS]⟩
    exact ⟨D,hD⟩

/-- The normalized row from a single scalar query against the consecutive fixed keys. -/
noncomputable def scalarSoftmaxRow (n : ℕ) (q : ℝ) : EuclideanSpace ℝ (Fin n) :=
  rowVector (fun i => Real.exp (q * (i.val : ℝ)) / ∑ j : Fin n, Real.exp (q * (j.val : ℝ)))

/-- Any `n` distinct scalar queries give linearly independent normalized attention rows. -/
theorem scalar_rows_independent {n : ℕ} (q : Fin n → ℝ) (hq : Function.Injective q) :
    LinearIndependent ℝ (scalarSoftmaxRow n ∘ q) := by
  let M := Attention.softmax (Matrix.of fun i j : Fin n => q i * (j.val : ℝ))
  have hM : M.rank = n := Attention.scalar_softmax_rank q hq
  have hlin : LinearIndependent ℝ M.row := linearIndependent_iff_card_eq_finrank_span.mpr (by
    rw [Fintype.card_fin, Set.finrank, ← Matrix.rank_eq_finrank_span_row, hM])
  let e := (WithLp.linearEquiv 2 ℝ (Fin n → ℝ)).symm
  exact hlin.map' e.toLinearMap e.ker

/-- Even a one-dimensional fixed-key softmax query family requires full linear
observability. Exactness on *any infinite set of distinct query scalars* already
forces a common batch that suffices for every linear query of the value table. -/
theorem scalar_softmax_static_completion_iff {n : ℕ} [Finite K] [Finite I] [Infinite J]
    (cache : K → EuclideanSpace ℝ (Fin n)) (raw : I → EuclideanSpace ℝ (Fin n))
    (q : J → ℝ) (hq : Function.Injective q) (r : ℕ) :
    ExactWorkload cache raw (scalarSoftmaxRow n ∘ q) r ↔
      ∃ S : Finset I, S.card ≤ r ∧ measurementSpan cache raw S = ⊤ := by
  apply exact_full_spark_iff _ _ _ r n
  intro f hf
  exact (scalar_rows_independent (q ∘ f) (hq.comp hf)).span_eq_top_of_card_eq_finrank' (by simp)

/-- Completing a row space with `S` measurements costs at least its codimension. -/
theorem budget_of_completion (U : Submodule ℝ E) (raw : I → E) (S : Finset I)
    (h : U ⊔ span ℝ (raw '' (S : Set I)) = ⊤) :
    Module.finrank ℝ E ≤ Module.finrank ℝ U + S.card := by
  classical
  let V := span ℝ (raw '' (S : Set I))
  have himage : Set.range (fun i : S => raw i.val) = raw '' (S : Set I) := by
    ext x
    constructor
    · rintro ⟨i,rfl⟩
      exact ⟨i.val,i.property,rfl⟩
    · rintro ⟨i,hi,rfl⟩
      exact ⟨⟨i,hi⟩,rfl⟩
  have hv : Module.finrank ℝ V ≤ S.card := by
    change Module.finrank ℝ (span ℝ (raw '' (S : Set I))) ≤ S.card
    rw [← himage]
    simpa only [Set.finrank, Fintype.card_coe] using
      (finrank_range_le_card (R := ℝ) (fun i : S => raw i.val))
  have hrank := finrank_sup_add_finrank_inf_eq U V
  change U ⊔ V = ⊤ at h
  rw [h, finrank_top] at hrank
  omega

private theorem completion_of_budget (raw : I → E) (hraw : span ℝ (Set.range raw) = ⊤)
    (U : Submodule ℝ E) (r : ℕ) (h : Module.finrank ℝ E ≤ Module.finrank ℝ U + r) :
    ∃ S : Finset I, S.card ≤ r ∧ U ⊔ span ℝ (raw '' (S : Set I)) = ⊤ := by
  classical
  induction r generalizing U with
  | zero =>
    have hU : U = ⊤ := by
      by_contra hn
      have := U.finrank_lt hn
      omega
    exact ⟨∅, by simp, by simp [hU]⟩
  | succ r ih =>
    by_cases hU : U = ⊤
    · exact ⟨∅, by simp, by simp [hU]⟩
    have hex : ∃ i, raw i ∉ U := by
      by_contra! hall
      apply hU
      apply top_unique
      rw [← hraw]
      exact span_le.mpr (by rintro _ ⟨i,rfl⟩; exact hall i)
    obtain ⟨i, hi⟩ := hex
    let V := U ⊔ span ℝ {raw i}
    have hmem : raw i ∈ V := (show span ℝ {raw i} ≤ V from le_sup_right)
      (subset_span (Set.mem_singleton _))
    have hUV : U < V := lt_of_le_of_ne le_sup_left (fun he => hi (he.symm ▸ hmem))
    have hd := finrank_lt_finrank_of_lt hUV
    obtain ⟨S,hc,ht⟩ := ih V (by omega)
    refine ⟨insert i S, (Finset.card_insert_le _ _).trans (by omega), ?_⟩
    simpa only [Finset.coe_insert, Set.image_insert_eq, span_insert, V, sup_assoc] using ht

/-- For a spanning raw dictionary, the exact tradeoff is the dimension of the
payload table minus the actual rank of the shared cache. This applies to arbitrary
cache and dictionary measurements, including repeated and zero measurements. -/
theorem scalar_softmax_cache_dimension_iff {n : ℕ} [Finite K] [Finite I] [Infinite J]
    (cache : K → EuclideanSpace ℝ (Fin n)) (raw : I → EuclideanSpace ℝ (Fin n))
    (hraw : span ℝ (Set.range raw) = ⊤) (q : J → ℝ) (hq : Function.Injective q) (r : ℕ) :
    ExactWorkload cache raw (scalarSoftmaxRow n ∘ q) r ↔
      n ≤ Module.finrank ℝ (span ℝ (Set.range cache)) + r := by
  rw [scalar_softmax_static_completion_iff cache raw q hq r]
  simp only [measurementSpan, span_union]
  constructor
  · rintro ⟨S, hc, ht⟩
    have h := budget_of_completion _ _ _ ht
    rw [finrank_euclideanSpace_fin] at h
    omega
  · intro h
    apply completion_of_budget raw hraw
    simpa only [finrank_euclideanSpace_fin] using h

/-- The Euclidean span of the cache rows has the algebraic rank of the cache matrix. -/
theorem finrank_cache_rows {n : ℕ} [Finite K] (A : Matrix K (Fin n) ℝ) :
    Module.finrank ℝ (span ℝ (Set.range (fun k => rowVector (A k)))) = A.rank := by
  let e := (WithLp.linearEquiv 2 ℝ (Fin n → ℝ)).symm
  change Module.finrank ℝ (span ℝ (Set.range (e ∘ A.row))) = A.rank
  rw [Set.range_comp]
  change Module.finrank ℝ (span ℝ (e.toLinearMap '' Set.range A.row)) = A.rank
  rw [← Submodule.map_span e.toLinearMap, e.finrank_map_eq,
      Matrix.rank_eq_finrank_span_row]

/-- Inner products with the lifted cache rows give exactly its matrix-vector product. -/
theorem cache_matrix_observations {n : ℕ} (A : Matrix K (Fin n) ℝ)
    (x : EuclideanSpace ℝ (Fin n)) :
    measurements (fun k => rowVector (A k)) x = A *ᵥ (fun i => x i) := by
  funext k
  simp [measurements, rowVector, EuclideanSpace.inner_eq_star_dotProduct, Matrix.mulVec,
    dotProduct, mul_comm]

/-- **Sharp cache/reread law for scalar-key softmax.** The same matrix `A` is measured
once on each payload vector before its query is known. The query can come from any
infinite set of distinct real scalars; the read tree may depend on the query, cache
contents and earlier scalar replies. Exact representation on the Euclidean unit ball
is possible exactly when the actual matrix rank plus probe budget covers the context. -/
theorem scalar_softmax_coordinate_rank_iff {n : ℕ} [Finite K] [Infinite J]
    (A : Matrix K (Fin n) ℝ) (q : J → ℝ) (hq : Function.Injective q) (r : ℕ) :
    (∃ D : J → (K → ℝ) → ValueTree (Fin n) r, ∀ j (x : EuclideanSpace ℝ (Fin n)), ‖x‖ ≤ 1 →
      (D j (A *ᵥ (fun i => x i))).run (fun i => x i) =
        ∑ i : Fin n, (Real.exp (q j * (i.val : ℝ)) /
          ∑ t : Fin n, Real.exp (q j * (t.val : ℝ))) * x i) ↔
    n ≤ A.rank + r := by
  let c := fun k => rowVector (A k)
  let v := fun i : Fin n => EuclideanSpace.single i (1 : ℝ)
  have hspan : span ℝ (Set.range v) = ⊤ := by
    simpa only [v, ← EuclideanSpace.basisFun_apply, OrthonormalBasis.coe_toBasis] using
      (EuclideanSpace.basisFun (Fin n) ℝ).toBasis.span_eq
  have h := scalar_softmax_cache_dimension_iff c v hspan q hq r
  have hc (x : EuclideanSpace ℝ (Fin n)) : measurements c x = A *ᵥ (fun i => x i) :=
    cache_matrix_observations A x
  have hv (x : EuclideanSpace ℝ (Fin n)) : measurements v x = (fun i => x i) := by
    funext i
    simp [measurements, v, EuclideanSpace.inner_single_left]
  have hrow (j : J) (x : EuclideanSpace ℝ (Fin n)) :
      ⟪(scalarSoftmaxRow n ∘ q) j, x⟫ = ∑ i : Fin n,
        (Real.exp (q j * (i.val : ℝ)) / ∑ t : Fin n, Real.exp (q j * (t.val : ℝ))) * x i := by
    simp [scalarSoftmaxRow, rowVector, EuclideanSpace.inner_eq_star_dotProduct, dotProduct,
      mul_comm]
  have hr : Module.finrank ℝ (span ℝ (Set.range c)) = A.rank :=
    finrank_cache_rows A
  simpa only [ExactWorkload, hc, hv, hrow, hr] using h

/-- A deficient fixed cache admits a query with a positive error floor against *every*
adaptive decoder, even for an arbitrary finite dictionary of raw measurements. The
floor can depend on the cache, dictionary and query family. -/
theorem scalar_softmax_fixed_cache_error_floor {n : ℕ} [Finite K] [Finite I] [Infinite J]
    (A : Matrix K (Fin n) ℝ) (raw : I → EuclideanSpace ℝ (Fin n)) (q : J → ℝ)
    (hq : Function.Injective q) (r : ℕ) (hdef : A.rank + r < n) :
    ∃ (j : J) (ε : ℝ), 0 < ε ∧ ∀ D : (K → ℝ) → ValueTree I r,
      ∃ x : EuclideanSpace ℝ (Fin n), ‖x‖ ≤ 1 ∧
        ε < |⟪scalarSoftmaxRow n (q j), x⟫ -
          (D (A *ᵥ (fun i => x i))).run (measurements raw x)| := by
  classical
  let c := fun k => rowVector (A k)
  let p := scalarSoftmaxRow n ∘ q
  have hbad : ¬ ExactWorkload c raw p r := by
    intro hD
    obtain ⟨S, hs, ht⟩ := (scalar_softmax_static_completion_iff c raw q hq r).mp hD
    rw [measurementSpan, span_union] at ht
    have hn := budget_of_completion _ _ _ ht
    rw [finrank_euclideanSpace_fin, finrank_cache_rows A] at hn
    omega
  have hmiss : ∃ j, ∀ S : Finset I, S.card ≤ r → p j ∉ measurementSpan c raw S := by
    by_contra! hex
    choose D hD using fun j => (exactRow_iff c raw (p j) r).mpr (hex j)
    exact hbad ⟨D,hD⟩
  obtain ⟨j, hj⟩ := hmiss
  let B := {S : Finset I // S.card ≤ r}
  let _ : Nonempty B := ⟨⟨∅, by simp⟩⟩
  let dist := fun S : B => ‖residual c raw (p j) S.val‖
  obtain ⟨T, hmin⟩ := Finite.exists_min dist
  have hpos : 0 < dist T := norm_pos_iff.mpr (fun he =>
    hj T.val T.property (starProjection_eq_self_iff.mp (sub_eq_zero.mp he).symm))
  refine ⟨j, dist T / 2, half_pos hpos, ?_⟩
  intro D
  by_contra! hD
  have hc (x : EuclideanSpace ℝ (Fin n)) : measurements c x = A *ᵥ (fun i => x i) :=
    cache_matrix_observations A x
  obtain ⟨S,hs,he⟩ := adaptive_lower c raw (p j) r D (dist T / 2)
    (fun x hx => by simpa only [hc, p, Function.comp_apply] using hD x hx)
  exact (not_le.mpr (half_lt_self hpos)) ((hmin ⟨S,hs⟩).trans he)

end RigorousNN.Autoregressive.HybridValueMinimax
