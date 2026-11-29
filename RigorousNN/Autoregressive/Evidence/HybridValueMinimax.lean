/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
module

public import Mathlib.Analysis.InnerProductSpace.Projection.FiniteDimensional
public import Mathlib.Analysis.InnerProductSpace.PiL2
public import Mathlib.Tactic.Linarith
public import Mathlib.Tactic.FieldSimp
public import Mathlib.Tactic.Ring

/-!
# Minimax continuous-value reads from a compressed cache

A prefix cache stores finitely many exact real linear measurements. After a query
row is revealed, an arbitrary deterministic decoder may request up to `r` raw
measurements, choosing later addresses from earlier real replies. On the
Euclidean unit ball, the best worst-case absolute error is exactly the smallest
distance from that row to the span of the cache and `r` fixed measurements.
-/

@[expose] public section

namespace RigorousNN.Autoregressive.HybridValueMinimax

open scoped BigOperators RealInnerProductSpace Matrix
open Finset

/-- A bounded-depth real-reply tree. A branch may use an arbitrary function of
the reply to choose its next subtree. -/
inductive ValueTree (I : Type*) : ℕ → Type _ where
  | leaf {r : ℕ} (value : ℝ) : ValueTree I r
  | probe {r : ℕ} (i : I) (next : ℝ → ValueTree I r) : ValueTree I (r+1)

/-- Evaluate on an addressable table of real payloads. -/
def ValueTree.run {I : Type*} {r : ℕ} (tree : ValueTree I r) (v : I → ℝ) : ℝ :=
  match tree with
  | .leaf b => b
  | .probe i next => (next (v i)).run v

private def ValueTree.zeroPath {I : Type*} [DecidableEq I] {r : ℕ}
    (tree : ValueTree I r) : Finset I :=
  match tree with
  | .leaf _ => ∅
  | .probe i next => insert i (next 0).zeroPath

private theorem ValueTree.card_zeroPath {I : Type*} [DecidableEq I] {r : ℕ}
    (t : ValueTree I r) : t.zeroPath.card ≤ r := by
  induction t with
  | leaf => simp [zeroPath]
  | probe i next ih => exact (Finset.card_insert_le _ _).trans (Nat.succ_le_succ (ih 0))

private theorem ValueTree.run_zeroPath {I : Type*} [DecidableEq I] {r : ℕ}
    (t : ValueTree I r) (v : I → ℝ) (h : ∀ i ∈ t.zeroPath, v i = 0) :
    t.run v = t.run (fun _ => 0) := by
  induction t with
  | leaf => rfl
  | probe i next ih =>
    have hi := h i (by simp [zeroPath])
    simp only [run, hi]
    exact ih 0 (fun j hj => h j (Finset.mem_insert_of_mem hj))

/-- A fixed set of probed coordinates evaluates an affine weighted sum for every payload. -/
theorem exists_sum_tree {I : Type*} (S : Finset I)
    (w : I → ℝ) (b : ℝ) (r : ℕ) (hr : S.card ≤ r) :
    ∃ t : ValueTree I r, ∀ v : I → ℝ, t.run v = b + ∑ i ∈ S, w i * v i := by
  classical
  induction S using Finset.induction_on generalizing b r with
  | empty => exact ⟨.leaf b, fun _ => by simp [ValueTree.run]⟩
  | insert i S hi ih =>
    rw [Finset.card_insert_of_notMem hi] at hr
    cases r with
    | zero => omega
    | succ r =>
      choose next hnext using fun y : ℝ => ih (b + w i * y) r (by omega)
      use .probe i next
      intro v
      rw [ValueTree.run, hnext, Finset.sum_insert hi]
      ring

variable {E K I : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
  [FiniteDimensional ℝ E] [Fintype K]

/-- Cached or raw measurements against fixed vectors in the value space. -/
def measurements {J : Type*} (rows : J → E) (x : E) : J → ℝ := fun j => ⟪rows j, x⟫

/-- All linear queries expressible using the cache and a chosen static batch. -/
def measurementSpan (cache : K → E) (raw : I → E) (S : Finset I) : Submodule ℝ E :=
  Submodule.span ℝ (Set.range cache ∪ raw '' (S : Set I))

/-- Residual of the query row after its optimal projection onto the available span. -/
noncomputable def residual (cache : K → E) (raw : I → E) (q : E) (S : Finset I) : E :=
  q - (measurementSpan cache raw S).starProjection q

/-- The cached approximation row plus a correction supported on the selected raw measurements. -/
def staticRow (cache : K → E) (raw : I → E) (S : Finset I) (a : K → ℝ) (b : I → ℝ) : E :=
  (∑ j, a j • cache j) + ∑ i ∈ S, b i • raw i

omit [FiniteDimensional ℝ E] in
private theorem span_expansion (cache : K → E) (raw : I → E) (S : Finset I) (p : E)
    (hp : p ∈ measurementSpan cache raw S) :
    ∃ (a : K → ℝ) (b : I → ℝ), p = staticRow cache raw S a b := by
  classical
  change p ∈ Submodule.span ℝ _ at hp
  induction hp using Submodule.span_induction with
  | mem p hp =>
    rcases hp with ⟨j, rfl⟩ | ⟨i, hi, rfl⟩
    · refine ⟨fun k => if k = j then 1 else 0, fun _ => 0, ?_⟩
      simp [staticRow, ite_smul]
    · refine ⟨fun _ => 0, fun j => if j = i then 1 else 0, ?_⟩
      simp [staticRow, ite_smul, show i ∈ S from hi]
  | zero => exact ⟨0, 0, by simp [staticRow]⟩
  | add p t _ _ ih₁ ih₂ =>
    obtain ⟨a,b,rfl⟩ := ih₁
    obtain ⟨c,d,rfl⟩ := ih₂
    refine ⟨a+c,b+d, ?_⟩
    simp only [staticRow, Pi.add_apply, add_smul, Finset.sum_add_distrib]
    abel
  | smul s p _ ih =>
    obtain ⟨a,b,rfl⟩ := ih
    refine ⟨fun j => s*a j, fun i => s*b i, ?_⟩
    simp only [staticRow, smul_add, Finset.smul_sum, mul_smul]

omit [FiniteDimensional ℝ E] in
private theorem staticRow_inner (cache : K → E) (raw : I → E) (S : Finset I) (a : K → ℝ)
    (b : I → ℝ) (x : E) :
    ⟪staticRow cache raw S a b, x⟫ =
      (∑ j, a j * measurements cache x j) + ∑ i ∈ S, b i * measurements raw x i := by
  simp [staticRow, measurements, inner_add_left, sum_inner, real_inner_smul_left]

private theorem zero_witness (W : Submodule ℝ E) (q : E) :
    ∃ u : E, ‖u‖ ≤ 1 ∧ u ∈ Wᗮ ∧ ⟪q,u⟫ = ‖q - W.starProjection q‖ := by
  let p := q - W.starProjection q
  have hor : p ∈ Wᗮ := W.sub_starProjection_mem_orthogonal q
  have hinner : ⟪q,p⟫ = ‖p‖ ^ 2 := by
    calc
      _ = ⟪W.starProjection q + p, p⟫ := by simp [p]
      _ = _ := by rw [inner_add_left, (W.mem_orthogonal _).mp hor _ (W.starProjection_apply_mem q),
        zero_add, real_inner_self_eq_norm_sq]
  refine ⟨‖p‖⁻¹ • p, ?_, Wᗮ.smul_mem _ hor, ?_⟩
  · rw [norm_smul, Real.norm_eq_abs, abs_of_nonneg (inv_nonneg.mpr (norm_nonneg _))]
    by_cases hz : p = 0 <;> simp [hz]
  · rw [real_inner_smul_right, hinner]
    change ‖p‖⁻¹ * ‖p‖ ^ 2 = ‖p‖
    by_cases hz : p = 0
    · simp [hz]
    · field_simp [norm_ne_zero_iff.mpr hz]

omit [Fintype K] in
/-- The zero-transcript branch of an arbitrary adaptive protocol produces
a static batch whose projection residual already lower-bounds its worst-case error. -/
theorem adaptive_lower (cache : K → E) (raw : I → E) (q : E) (r : ℕ)
    (D : (K → ℝ) → ValueTree I r) (ε : ℝ)
    (hD : ∀ x : E, ‖x‖ ≤ 1 → |⟪q,x⟫ - (D (measurements cache x)).run (measurements raw x)| ≤ ε) :
    ∃ S : Finset I, S.card ≤ r ∧ ‖residual cache raw q S‖ ≤ ε := by
  classical
  let t := D (fun _ => 0)
  let S := t.zeroPath
  let W := measurementSpan cache raw S
  obtain ⟨u, hu, hor, hq⟩ := zero_witness W q
  have hzero (x : E) (hx : x ∈ Wᗮ) :
      (D (measurements cache x)).run (measurements raw x) = t.run (fun _ => 0) := by
    have hcache : measurements cache x = (fun _ => 0) := by
      funext j
      exact (W.mem_orthogonal x).mp hx _ (Submodule.subset_span (Or.inl ⟨j, rfl⟩))
    rw [hcache]
    apply t.run_zeroPath
    intro i hi
    exact (W.mem_orthogonal x).mp hx _ (Submodule.subset_span (Or.inr ⟨i, hi, rfl⟩))
  have hsucc := hD u hu
  have hneg := hD (-u) (by simpa using hu)
  rw [hzero u hor, hq] at hsucc
  rw [hzero (-u) (Wᗮ.neg_mem hor), inner_neg_right, hq] at hneg
  refine ⟨S, t.card_zeroPath, ?_⟩
  change ‖q - W.starProjection q‖ ≤ ε
  linarith [(abs_le.mp hsucc).2, (abs_le.mp hneg).1]

omit [FiniteDimensional ℝ E] in
private theorem staticRow_attains (cache : K → E) (raw : I → E) (q : E) (r : ℕ)
    (S : Finset I) (hs : S.card ≤ r) (a : K → ℝ) (b : I → ℝ) :
    ∃ D : (K → ℝ) → ValueTree I r, ∀ x : E, ‖x‖ ≤ 1 →
      |⟪q,x⟫ - (D (measurements cache x)).run (measurements raw x)| ≤
        ‖q - staticRow cache raw S a b‖ := by
  choose D hD using fun c : K → ℝ => exists_sum_tree S b (∑ j, a j * c j) r hs
  refine ⟨D, fun x hx => ?_⟩
  rw [hD, ← staticRow_inner, ← inner_sub_left]
  exact (abs_real_inner_le_norm _ _).trans (mul_le_of_le_one_right (norm_nonneg _) hx)

omit [Fintype K] in
/-- A fixed batch attains the projection residual using a linear readout of
the cached and selected real payloads. -/
theorem fixed_attains [Finite K] (cache : K → E) (raw : I → E) (q : E) (r : ℕ)
    (S : Finset I) (hs : S.card ≤ r) :
    ∃ D : (K → ℝ) → ValueTree I r, ∀ x : E, ‖x‖ ≤ 1 →
      |⟪q,x⟫ - (D (measurements cache x)).run (measurements raw x)| ≤ ‖residual cache raw q S‖ := by
  let _ := Fintype.ofFinite K
  let W := measurementSpan cache raw S
  obtain ⟨a,b,hp⟩ := span_expansion cache raw S (W.starProjection q) (W.starProjection_apply_mem q)
  unfold residual
  change ∃ D, ∀ x, _ → _ ≤ ‖q - W.starProjection q‖
  rw [hp]
  exact staticRow_attains cache raw q r S hs a b

omit [Fintype K] in
/-- Exact characterization of every attainable worst-case error tolerance
on the Euclidean unit ball, allowing arbitrary adaptive reads and nonlinear decoding. -/
theorem minimax_iff [Finite K] (cache : K → E) (raw : I → E) (q : E) (r : ℕ) (ε : ℝ) :
    (∃ D : (K → ℝ) → ValueTree I r, ∀ x : E, ‖x‖ ≤ 1 →
      |⟪q,x⟫ - (D (measurements cache x)).run (measurements raw x)| ≤ ε) ↔
    ∃ S : Finset I, S.card ≤ r ∧ ‖residual cache raw q S‖ ≤ ε := by
  constructor
  · rintro ⟨D,h⟩
    exact adaptive_lower cache raw q r D ε h
  · rintro ⟨S, hs, he⟩
    obtain ⟨D, h⟩ := fixed_attains cache raw q r S hs
    exact ⟨D, fun x hx => (h x hx).trans he⟩

/-- One fixed cache shared across a workload of post-prefill query rows. The
attainable error is equivalent to a common cached linear approximation and a
query-specific correction using at most `r` dictionary atoms in every row. -/
theorem workload_iff {J : Type*} (cache : K → E) (raw : I → E) (target : J → E) (r : ℕ) (ε : ℝ) :
    (∃ D : J → (K → ℝ) → ValueTree I r, ∀ j x, ‖x‖ ≤ 1 →
      |⟪target j,x⟫ - (D j (measurements cache x)).run (measurements raw x)| ≤ ε) ↔
    ∃ (S : J → Finset I) (a : J → K → ℝ) (b : J → I → ℝ), ∀ j,
      (S j).card ≤ r ∧ ‖target j - staticRow cache raw (S j) (a j) (b j)‖ ≤ ε := by
  constructor
  · rintro ⟨D, hD⟩
    choose S hcard herr using fun j => adaptive_lower cache raw (target j) r (D j) ε (hD j)
    choose a b hab using fun j => span_expansion cache raw (S j)
      ((measurementSpan cache raw (S j)).starProjection (target j))
      ((measurementSpan cache raw (S j)).starProjection_apply_mem (target j))
    refine ⟨S, a, b, fun j => ⟨hcard j, ?_⟩⟩
    rw [← hab j]
    exact herr j
  · rintro ⟨S, a, b, h⟩
    choose D hD using fun j => staticRow_attains cache raw (target j) r (S j) (h j).1 (a j) (b j)
    exact ⟨D, fun j x hx => (hD j x hx).trans (h j).2⟩

section MatrixRows

variable [Fintype I]

/-- Represent one row of a real matrix in the Euclidean context-value space. -/
def rowVector (p : I → ℝ) : EuclideanSpace ℝ I := WithLp.toLp 2 p

private lemma rowVector_inner (p : I → ℝ) (x : EuclideanSpace ℝ I) :
    ⟪rowVector p, x⟫ = p ⬝ᵥ (fun i => x i) := by
  rw [EuclideanSpace.inner_eq_star_dotProduct]
  simp [rowVector, dotProduct, mul_comm]

private lemma coordinate_measurements [DecidableEq I] (x : EuclideanSpace ℝ I) :
    measurements (fun i : I => EuclideanSpace.single i (1 : ℝ)) x = (fun i => x i) := by
  funext i
  simp [measurements, EuclideanSpace.inner_single_left]

omit [Fintype K] in
private lemma cache_measurements (A : Matrix K I ℝ) (x : EuclideanSpace ℝ I) :
    measurements (fun k => rowVector (A k)) x = A *ᵥ (fun i => x i) := by
  funext k
  exact rowVector_inner _ _

private lemma staticRow_matrix [DecidableEq I] (A : Matrix K I ℝ) (S : Finset I)
    (a : K → ℝ) (b : I → ℝ) :
    staticRow (fun j => rowVector (A j)) (fun i : I => EuclideanSpace.single i (1 : ℝ)) S a b =
      rowVector (fun i => (∑ k, a k * A k i) + if i ∈ S then b i else 0) := by
  ext i
  have h := staticRow_inner (fun j => rowVector (A j))
    (fun j : I => EuclideanSpace.single j (1 : ℝ)) S a b (EuclideanSpace.single i 1)
  simpa [measurements, EuclideanSpace.inner_single_right, EuclideanSpace.single, rowVector,
    mul_ite, Finset.sum_ite_eq'] using h

/-- Fixed value-cache matrix `A` and query matrix `P`. The best worst-case
operator error over independent scalar payloads equals the best rowwise
Euclidean approximation by `L*A` plus a matrix with at most `r` nonzeros
per row. Each query may use a different raw support and readout. -/
theorem matrix_minimax_iff {J : Type*} [DecidableEq I] (A : Matrix K I ℝ)
    (P : Matrix J I ℝ) (r : ℕ) (ε : ℝ) :
    (∃ D : J → (K → ℝ) → ValueTree I r, ∀ j (x : EuclideanSpace ℝ I), ‖x‖ ≤ 1 →
      |(P *ᵥ (fun i => x i)) j - (D j (A *ᵥ (fun i => x i))).run (fun i => x i)| ≤ ε) ↔
    ∃ (S : J → Finset I) (L : Matrix J K ℝ) (B : Matrix J I ℝ), ∀ j,
      (S j).card ≤ r ∧ ‖rowVector (P j) -
        rowVector (fun i => (L*A) j i + if i ∈ S j then B j i else 0)‖ ≤ ε := by
  have h := workload_iff (fun k => rowVector (A k))
    (fun i : I => EuclideanSpace.single i (1 : ℝ)) (fun j => rowVector (P j)) r ε
  simp only [cache_measurements, coordinate_measurements, rowVector_inner, staticRow_matrix] at h
  constructor
  · rintro ⟨D, hD⟩
    obtain ⟨S, a, b, hab⟩ := h.mp ⟨D, hD⟩
    exact ⟨S, Matrix.of a, Matrix.of b, hab⟩
  · rintro ⟨S, L, B, hLB⟩
    exact h.mpr ⟨S, (fun j k => L j k), (fun j i => B j i), hLB⟩

end MatrixRows

/-- A matrix of query coefficients folded with its admissible position mask. -/
def maskedWeights {J : Type*} [DecidableEq I] (mask : J → Finset I) (weight : J → I → ℝ) :
    Matrix J I ℝ := fun j i => if i ∈ mask j then weight j i else 0

/-- Multiplying independent scalar payloads by a masked row operator. -/
theorem maskedWeights_mulVec {J : Type*} [Fintype I] [DecidableEq I] (mask : J → Finset I)
    (weight : J → I → ℝ) (v : I → ℝ) (j : J) :
    (maskedWeights mask weight *ᵥ v) j = ∑ i ∈ mask j, weight j i * v i := by
  simp [maskedWeights, Matrix.mulVec, dotProduct, ite_mul]

/-- The matrix characterization evaluated directly on masked softmax, signed,
or other frozen attention weights. -/
theorem masked_attention_minimax_iff {J : Type*} [Fintype I] [DecidableEq I]
    (mask : J → Finset I) (weight : J → I → ℝ) (A : Matrix K I ℝ) (r : ℕ) (ε : ℝ) :
    (∃ D : J → (K → ℝ) → ValueTree I r, ∀ j (v : EuclideanSpace ℝ I), ‖v‖ ≤ 1 →
      |(∑ i ∈ mask j, weight j i * v i) -
        (D j (A *ᵥ (fun i => v i))).run (fun i => v i)| ≤ ε) ↔
    ∃ (S : J → Finset I) (L : Matrix J K ℝ) (B : Matrix J I ℝ),
      ∀ j, (S j).card ≤ r ∧ ‖rowVector (maskedWeights mask weight j) -
        rowVector (fun i => (L * A) j i + if i ∈ S j then B j i else 0)‖ ≤ ε := by
  simpa only [maskedWeights_mulVec] using matrix_minimax_iff A (maskedWeights mask weight) r ε

end RigorousNN.Autoregressive.HybridValueMinimax
