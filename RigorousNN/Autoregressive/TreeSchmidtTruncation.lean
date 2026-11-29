/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
import RigorousNN.Autoregressive.TreeApproximation

/-! # Schmidt-tail upper bounds on prescribed binary tensor hierarchies -/

namespace RigorousNN.Autoregressive.TreeTensor

open ManyBody Matrix RBM
open scoped BigOperators Matrix InnerProductSpace

private abbrev H (n : ℕ) := EuclideanSpace ℂ (Fin n → Fin 2)
private abbrev M {n : ℕ} (S : Finset (Fin n)) :=
  Matrix (RegionConfig (fun _ : Fin n => Fin 2) S) (RegionConfig (fun _ : Fin n => Fin 2) S) ℂ

private noncomputable def act {n : ℕ} (S : Finset (Fin n)) (P : M S) (v : H n) : H n :=
  toEuclideanLin (place S P) v

private theorem act_matrix {n : ℕ} (S : Finset (Fin n)) (P : M S) (v : H n) :
    cutMatrix S (act S P v) = P * cutMatrix S v := by
  exact cutMatrix_place_mulVec P (WithLp.ofLp v)

private theorem act_rank_inside {n : ℕ} (S U : Finset (Fin n)) (hs : S ⊆ U) (P : M S) (v : H n) :
    cutRank U (WithLp.ofLp (act S P v)) ≤ cutRank U (WithLp.ofLp v) := by
  obtain ⟨K, hK⟩ := Entropy.exists_localLift_eq_localLift_of_subset hs P
  have he : act S P v = act U K v := by simp only [act, hK]
  rw [he]
  change (cutMatrix U (act U K v)).rank ≤ _
  rw [act_matrix]
  exact Matrix.rank_mul_le_right _ _

private theorem act_rank_disjoint {n : ℕ} (S U : Finset (Fin n)) (hs : Disjoint S U)
    (P : M S) (v : H n) : cutRank U (WithLp.ofLp (act S P v)) ≤ cutRank U (WithLp.ofLp v) := by
  rw [← cutRank_compl (D := U), ← cutRank_compl (D := U) (WithLp.ofLp v)]
  exact act_rank_inside S Uᶜ (Finset.subset_compl_iff_disjoint_right.mpr hs) P v

private theorem act_error {n : ℕ} (S : Finset (Fin n)) (P : M S) (hP : IsStarProjection P)
    (u v : H n) : ‖u - act S P v‖ ^ 2 ≤ ‖u - v‖ ^ 2 + ‖act S (1-P) u‖ ^ 2 := by
  have hH : Pᴴ = P := by
    have h := hP.isSelfAdjoint.star_eq
    rwa [star_eq_conjTranspose] at h
  have hPP : Pᴴ * (1-P) = 0 := by
    rw [Matrix.mul_sub, Matrix.mul_one, hH, hP.isIdempotentElem.eq, sub_self]
  have hsplit : u - act S P v = act S P (u-v) + act S (1-P) u := by
    simp only [act, place_sub, place_one, map_sub, LinearMap.sub_apply, toEuclideanLin_one_apply]
    abel
  have horth : ⟪act S P (u-v), act S (1-P) u⟫_ℂ = 0 := by
    unfold act
    rw [← LinearMap.adjoint_inner_right, ← toEuclideanLin_conjTranspose_eq_adjoint,
      ← toEuclideanLin_mul_apply, ← place_conjTranspose, ← place_mul, hPP]
    simp [place]
  have hcontr : ‖act S P (u-v)‖ ≤ ‖u-v‖ := Entropy.norm_toEuclideanLin_localLift_le hP _
  rw [hsplit, sq, norm_add_sq_eq_norm_sq_add_norm_sq_of_inner_eq_zero _ _ horth]
  nlinarith [norm_nonneg (act S P (u-v)), norm_nonneg (act S (1-P) u)]

/-- Sum a scalar cost over the rooted clusters, with each tree vertex visited once. -/
def clusterSum {n d : ℕ} {S : Finset (Fin n)} (t : TreeTensor n d S) (f : Finset (Fin n) → ℝ) : ℝ :=
  match t with
  | .leaf i _ => f {i}
  | .branch _ l r _ => f S + l.clusterSum f + r.clusterSum f

private noncomputable def sweep {n d : ℕ} {S : Finset (Fin n)} (t : TreeTensor n d S)
    (P : ∀ U : Finset (Fin n), M U) (v : H n) : H n :=
  match t with
  | .leaf i _ => act {i} (P {i}) v
  | .branch _ l r _ => sweep r P (sweep l P (act S (P S) v))

private theorem sweep_rank_outside {n d : ℕ} {S : Finset (Fin n)} (t : TreeTensor n d S)
    (P : ∀ U : Finset (Fin n), M U) (U : Finset (Fin n)) (h : S ⊆ U ∨ Disjoint S U)
    (v : H n) : cutRank U (WithLp.ofLp (sweep t P v)) ≤ cutRank U (WithLp.ofLp v) := by
  have hact (T : Finset (Fin n)) (w : H n) (hh : T ⊆ U ∨ Disjoint T U) :
      cutRank U (WithLp.ofLp (act T (P T) w)) ≤ cutRank U (WithLp.ofLp w) := by
    rcases hh with hh | hh
    · exact act_rank_inside _ _ hh _ _
    · exact act_rank_disjoint _ _ hh _ _
  induction t generalizing v with
  | leaf i A => exact hact _ v h
  | @branch L R hd l r A ihl ihr =>
    have sub (T : Finset (Fin n)) (ht : T ⊆ L ∪ R) : T ⊆ U ∨ Disjoint T U :=
      h.elim (fun hs => Or.inl (ht.trans hs)) (fun hd => Or.inr (hd.mono_left ht))
    exact (ihr (sub _ Finset.subset_union_right) _).trans
      ((ihl (sub _ Finset.subset_union_left) _).trans (hact _ v h))

private theorem sweep_rank {n d D : ℕ} {S U : Finset (Fin n)} (t : TreeTensor n d S)
    (P : ∀ T : Finset (Fin n), M T) (hP : ∀ T, (P T).rank ≤ D) (h : t.HasCluster U)
    (v : H n) : cutRank U (WithLp.ofLp (sweep t P v)) ≤ D := by
  induction h generalizing v with
  | root t =>
    cases t with
    | leaf i A =>
      change (cutMatrix _ (act _ _ v)).rank ≤ _
      rw [act_matrix]
      exact (Matrix.rank_mul_le_left _ _).trans (hP _)
    | @branch L R hd l r A =>
      apply (sweep_rank_outside r P (L ∪ R) (.inl Finset.subset_union_right) _).trans
      apply (sweep_rank_outside l P (L ∪ R) (.inl Finset.subset_union_left) _).trans
      change (cutMatrix _ (act _ _ v)).rank ≤ _
      rw [act_matrix]
      exact (Matrix.rank_mul_le_left _ _).trans (hP _)
  | left hd l r A hc ih =>
    exact (sweep_rank_outside r P _ (.inr (hd.symm.mono_right hc.subset)) _).trans (ih _)
  | right hd l r A hc ih => exact ih _

private theorem sweep_error {n d : ℕ} {S : Finset (Fin n)} (t : TreeTensor n d S)
    (P : ∀ T : Finset (Fin n), M T) (hP : ∀ T, IsStarProjection (P T)) (u v : H n) :
    ‖u - sweep t P v‖ ^ 2 ≤ ‖u - v‖ ^ 2 + t.clusterSum (fun T => ‖act T (1-P T) u‖ ^ 2) := by
  induction t generalizing v with
  | leaf i A => exact act_error _ _ (hP _) _ _
  | @branch L R hd l r A ihl ihr =>
    dsimp only [sweep, clusterSum]
    have h₁ := act_error (L ∪ R) _ (hP _) u v
    have h₂ := ihl (act (L ∪ R) (P (L ∪ R)) v)
    have h₃ := ihr (sweep l P (act (L ∪ R) (P (L ∪ R)) v))
    linarith

/-- A single same-layout tensor tree attains squared error at most the sum of all
cluster Schmidt tails of the normalized target. Projections use the original
target's marginal at each cluster, processing each parent before its children. -/
theorem exists_error_le_sum_clusterTails {n d : ℕ} (t : TreeTensor n d Finset.univ)
    (ψ : EuclideanSpace ℂ (Fin n → Fin 2)) (hψ : ‖ψ‖ = 1) (D : ℕ) :
    ∃ (t' : TreeTensor n D Finset.univ) (b : Fin D → ℂ), t.SameLayout t' ∧
      ‖WithLp.toLp 2 (t'.eval b) - ψ‖ ^ 2 ≤ t.clusterSum (fun U => schmidtTail ψ U D) := by
  let P (U : Finset (Fin n)) : M U := (regionState_isHermitian U ψ).leadingEigenprojection D
  have hs (U : Finset (Fin n)) := (regionState_isHermitian U ψ).leadingEigenprojection_spec D
  have hp (U) : IsStarProjection (P U) :=
    ⟨(hs U).2.1, Matrix.isHermitian_iff_isSelfAdjoint.mp (hs U).1⟩
  have hm (U) : ‖act U (1-P U) ψ‖ ^ 2 = schmidtTail ψ U D := by
    rw [act, Entropy.norm_sq_toEuclideanLin_localLift_eq_trace (hp U).one_sub]
    refine (hs U).2.2.2.2.2.trans ?_
    rw [trace_regionState_eq_one hψ, Complex.one_re, schmidtTail]
  let φ := sweep t P ψ
  have hφ (U) (hU : t.HasCluster U) : (bipartitionMatrix U (WithLp.ofLp φ)).rank ≤ D := by
    rw [rank_bipartitionMatrix_eq_cutRank]
    exact sweep_rank t P (fun T => (hs T).2.2.2.1.trans_le (min_le_left _ _)) hU _
  obtain ⟨t', b, hshape, he⟩ := (t.sameLayout_iff_cluster_ranks (WithLp.ofLp φ)).mpr hφ
  refine ⟨t', b, hshape, ?_⟩
  rw [he, WithLp.toLp_ofLp, norm_sub_rev]
  simpa only [sub_self, norm_zero, ne_eq, OfNat.ofNat_ne_zero, not_false_eq_true,
    zero_pow, zero_add, hm] using sweep_error t P hp ψ ψ

private theorem sum_le_nodes {n d : ℕ} {S : Finset (Fin n)} (t : TreeTensor n d S)
    (f : Finset (Fin n) → ℝ) (C : ℝ) (h : ∀ U, t.HasCluster U → f U ≤ C) :
    t.clusterSum f ≤ (2 * (S.card : ℝ) - 1) * C := by
  induction t with
  | leaf i A => simpa [clusterSum, show (2 : ℝ) - 1 = 1 by norm_num] using h _ (.root _)
  | branch hd l r A il ir =>
    have hl := il (fun U hu => h U (.left _ _ _ _ hu))
    have hr := ir (fun U hu => h U (.right _ _ _ _ hu))
    rw [clusterSum, Finset.card_union_of_disjoint hd, Nat.cast_add]
    linarith [h _ (.root _)]

private theorem sum_le_branches {n d : ℕ} {S : Finset (Fin n)} (t : TreeTensor n d S)
    (f : Finset (Fin n) → ℝ) (C : ℝ) (h : ∀ U, t.HasCluster U → f U ≤ C)
    (hleaf : ∀ i, f {i} ≤ 0) : t.clusterSum f ≤ ((S.card : ℝ) - 1) * C := by
  induction t with
  | leaf i A => simpa [clusterSum] using hleaf i
  | branch hd l r A il ir =>
    have hl := il (fun U hu => h U (.left _ _ _ _ hu))
    have hr := ir (fun U hu => h U (.right _ _ _ _ hu))
    rw [clusterSum, Finset.card_union_of_disjoint hd, Nat.cast_add]
    linarith [h _ (.root _)]

private theorem sum_le_proper_branches {n d : ℕ} {S : Finset (Fin n)} (t : TreeTensor n d S)
    (f : Finset (Fin n) → ℝ) (C : ℝ) (hC : 0 ≤ C)
    (h : ∀ U, t.HasCluster U → f U ≤ C) (hleaf : ∀ i, f {i} ≤ 0) (hroot : f S ≤ 0) :
    t.clusterSum f ≤ max 0 ((S.card : ℝ) - 2) * C := by
  cases t with
  | leaf i A => simpa [clusterSum] using hleaf i
  | branch hd l r A =>
    have hl := sum_le_branches l f C (fun U hu => h U (.left _ _ _ _ hu)) hleaf
    have hr := sum_le_branches r f C (fun U hu => h U (.right _ _ _ _ hu)) hleaf
    apply le_trans _ (mul_le_mul_of_nonneg_right (le_max_right 0 _) hC)
    rw [clusterSum, Finset.card_union_of_disjoint hd, Nat.cast_add]
    linarith

/-- Quasioptimality on a prescribed topology. For bond at least two, leaf and
root tails vanish, leaving at most max(n-2,0) times the best squared error.
The factor 2n-1 works for all bonds, including one. -/
theorem exists_quasioptimal_tree {n d : ℕ} (t : TreeTensor n d Finset.univ)
    (ψ : EuclideanSpace ℂ (Fin n → Fin 2)) (hψ : ‖ψ‖ = 1) (D : ℕ) :
    ∃ (t' : TreeTensor n D Finset.univ) (b : Fin D → ℂ), t.SameLayout t' ∧
      ∀ (s : TreeTensor n D Finset.univ) (c : Fin D → ℂ), t.SameLayout s →
        ‖WithLp.toLp 2 (t'.eval b) - ψ‖ ^ 2 ≤
          (if 2 ≤ D then max 0 ((n : ℝ) - 2) else 2 * n - 1) *
            ‖WithLp.toLp 2 (s.eval c) - ψ‖ ^ 2 := by
  obtain ⟨t', b, hshape, he⟩ := exists_error_le_sum_clusterTails t ψ hψ D
  refine ⟨t', b, hshape, fun s c hsc => he.trans ?_⟩
  let C := ‖WithLp.toLp 2 (s.eval c) - ψ‖ ^ 2
  have h (U) (hu : t.HasCluster U) : schmidtTail ψ U D ≤ C := by
    have hc := s.rank_le_of_cluster c (hsc.hasCluster hu)
    rw [rank_bipartitionMatrix_eq_cutRank] at hc
    exact schmidtTail_le_error U ψ (WithLp.toLp 2 (s.eval c)) hψ hc
  by_cases hD : 2 ≤ D
  · have hz (U : Finset (Fin n)) (hr : cutRank U (WithLp.ofLp ψ) ≤ D) :
        schmidtTail ψ U D ≤ 0 := by
      simpa using schmidtTail_le_error U ψ ψ hψ hr
    have hl (i : Fin n) : schmidtTail ψ {i} D ≤ 0 := by
      apply hz
      exact (cutRank_le_pow_card (D := {i}) (WithLp.ofLp ψ)).trans (by simpa using hD)
    have hr : schmidtTail ψ Finset.univ D ≤ 0 :=
      hz _ ((cutRank_univ_le_one _).trans (by omega))
    simpa [hD, C] using sum_le_proper_branches t _ C (sq_nonneg _) h hl hr
  · simpa [hD, C] using sum_le_nodes t _ C h

/-- The all-topology best approximant simultaneously meets the sum-of-tails
certificate of every proposed hierarchy, including one chosen after the target. -/
theorem exists_best_tree_le_every_layout_sum {n : ℕ} (hn : 0 < n)
    (ψ : EuclideanSpace ℂ (Fin n → Fin 2)) (hψ : ‖ψ‖ = 1) (D : ℕ) :
    ∃ (t : TreeTensor n D Finset.univ) (b : Fin D → ℂ),
      (∀ (s : TreeTensor n D Finset.univ) (c : Fin D → ℂ),
        ‖WithLp.toLp 2 (t.eval b) - ψ‖ ≤ ‖WithLp.toLp 2 (s.eval c) - ψ‖) ∧
      ∀ {d : ℕ} (layout : TreeTensor n d Finset.univ),
        ‖WithLp.toLp 2 (t.eval b) - ψ‖ ^ 2 ≤ layout.clusterSum (fun U => schmidtTail ψ U D) := by
  obtain ⟨t, b, hmin⟩ := exists_best_tree hn D ψ
  refine ⟨t, b, hmin, fun layout => ?_⟩
  obtain ⟨s, c, _, hs⟩ := exists_error_le_sum_clusterTails layout ψ hψ D
  exact (pow_le_pow_left₀ (norm_nonneg _) (hmin s c) 2).trans hs

end RigorousNN.Autoregressive.TreeTensor
