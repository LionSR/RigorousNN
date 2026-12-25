/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
import Mathlib.Analysis.SpecificLimits.Normed
import Mathlib.Geometry.Manifold.PartitionOfUnity
import Mathlib.Topology.MetricSpace.HausdorffDimension
import QICLean.Analysis.FixedPoint.BrouwerProduct
import RigorousNN.FNN.NetworkLowerBound

/-!
# Continuous Nonlinear Widths

Formalizes Theorem 3 of Yarotsky (2017, `arXiv:1610.01145`, [Yar17]), which is quoted there from
DeVore, Howard, and Micchelli (*Optimal nonlinear approximation*, 1989, Theorem 4.2). Suppose that
every function `f` of the unit ball of `W^{n,∞}([0, 1]ᵈ)` is approximated within `ε` by
`η (P f)`, where the `W` parameters `P f` depend continuously on `f` and `η` is any map. Then
`W ≥ c ε ^ (-d / n)` (`continuous_width_lower_bound`). Networks with a fixed architecture whose
weights depend continuously on `f` are an example (`continuous_weights_lower_bound`).

The topological part is `exists_far_of_continuousOn`: a continuous map from a cube of dimension `N`
to `ℝ^W` with `W < N` takes the same value at two points whose distance is at least `r`, for every
`r` less than the diameter `2`. The usual proof uses the Borsuk–Ulam theorem. Here a smooth map
`h : ℝ^W → ℝ^N` with `‖h (P x) - x‖ ≤ r / 2` is constructed with a partition of unity if there are
no such points. The range of `h` has measure zero and misses a point `p` near `0`, but by Brouwer's
theorem `x ↦ x - h (P x) + p` has a fixed point.

The constant `c` depends only on `n`. This needs bumps `x ↦ φ (|x|²)` in the Euclidean norm, whose
derivatives are bounded independently of `d` (`exists_bumps`), and sets of
`c ε ^ (-d / n)` points of the cube with Euclidean distances at least `K ε ^ (1 / n)`
(`exists_separated_points`).
-/

open MeasureTheory Set Filter Metric
open scoped BigOperators Topology ContDiff Manifold

namespace RigorousNN.FNN

/-- In `ℝ^N` with the maximum norm a bounded set of diameter at most `r` lies in a ball of radius
`r / 2`. -/
private lemma exists_center {N : ℕ} {A : Set (Fin N → ℝ)} (hA : Bornology.IsBounded A) {r : ℝ}
    (hr : 0 ≤ r) (h : ∀ x ∈ A, ∀ y ∈ A, dist x y ≤ r) : ∃ a, ∀ x ∈ A, dist a x ≤ r / 2 := by
  rcases A.eq_empty_or_nonempty with rfl | hne
  · exact ⟨0, by simp⟩
  have hb : ∀ i, BddAbove ((fun x : Fin N → ℝ => x i) '' A) ∧
      BddBelow ((fun x : Fin N → ℝ => x i) '' A) := fun i =>
    have := (LipschitzWith.eval (α := fun _ : Fin N => ℝ) i).isBounded_image hA
    ⟨this.bddAbove, this.bddBelow⟩
  refine ⟨fun i => (sSup ((fun x => x i) '' A) + sInf ((fun x => x i) '' A)) / 2, fun x hx =>
    (dist_pi_le_iff (by linarith)).2 fun i => ?_⟩
  have h1 := le_csSup (hb i).1 (mem_image_of_mem _ hx)
  have h2 := csInf_le (hb i).2 (mem_image_of_mem _ hx)
  have h3 : sSup ((fun x => x i) '' A) ≤ sInf ((fun x => x i) '' A) + r := by
    refine csSup_le (hne.image _) ?_
    rintro _ ⟨y, hy, rfl⟩
    rw [← sub_le_iff_le_add]
    refine le_csInf (hne.image _) ?_
    rintro _ ⟨z, hz, rfl⟩
    have := (le_abs_self _).trans ((dist_le_pi_dist y z i).trans (h y hy z hz))
    linarith
  rw [Real.dist_eq, abs_le]
  constructor <;> linarith

/-- **Continuous maps to a space of smaller dimension have large fibres.** The cube has diameter
`2`, and there is a fibre of diameter at least `r` for every `r < 2`. -/
theorem exists_far_of_continuousOn {N W : ℕ} (hWN : W < N) {P : (Fin N → ℝ) → Fin W → ℝ}
    (hP : ContinuousOn P (closedBall 0 1)) {r : ℝ} (hr0 : 0 < r) (hr : r < 2) :
    ∃ x ∈ closedBall (0 : Fin N → ℝ) 1,
      ∃ y ∈ closedBall (0 : Fin N → ℝ) 1, P x = P y ∧ r ≤ dist x y := by
  by_contra! hcon
  set Q : Set (Fin N → ℝ) := closedBall 0 1 with hQ
  have hQc : IsCompact Q := isCompact_closedBall 0 1
  -- Points with close values are close.
  obtain ⟨δ, hδ, hclose⟩ : ∃ δ > 0, ∀ x ∈ Q, ∀ y ∈ Q, dist (P x) (P y) < δ →
      dist x y < r := by
    set T : Set ((Fin N → ℝ) × (Fin N → ℝ)) := (Q ×ˢ Q) ∩ {z | r ≤ dist z.1 z.2} with hT
    have hTc : IsCompact T := (hQc.prod hQc).inter_right
      (isClosed_le continuous_const (continuous_fst.dist continuous_snd))
    have hcont : ContinuousOn (fun z : (Fin N → ℝ) × (Fin N → ℝ) => dist (P z.1) (P z.2)) T :=
      continuous_dist.comp_continuousOn
        ((hP.comp continuousOn_fst fun z (hz : z ∈ T) => hz.1.1).prodMk
          (hP.comp continuousOn_snd fun z (hz : z ∈ T) => hz.1.2))
    rcases T.eq_empty_or_nonempty with h0 | hne
    · refine ⟨1, one_pos, fun x hx y hy _ => ?_⟩
      by_contra! h
      have : (x, y) ∈ T := ⟨⟨hx, hy⟩, h⟩
      rw [h0] at this
      exact this
    · obtain ⟨z, hz, hmin⟩ := hTc.exists_isMinOn hne hcont
      refine ⟨dist (P z.1) (P z.2), dist_pos.2 fun h =>
        (hcon z.1 hz.1.1 z.2 hz.1.2 h).not_ge hz.2, fun x hx y hy hxy => ?_⟩
      by_contra! h
      exact (hmin (⟨⟨hx, hy⟩, h⟩ : (x, y) ∈ T)).not_gt hxy
  -- An approximate inverse.
  obtain ⟨h, hh⟩ := exists_contMDiffMap_forall_mem_convex_of_local_const (n := 1) 𝓘(ℝ, Fin W → ℝ)
    (t := fun z => ⋂ x ∈ {x ∈ Q | P x = z}, closedBall x (r / 2))
    (fun z => convex_iInter₂ fun x _ => convex_closedBall x _) (fun z => by
      obtain ⟨a, ha⟩ := exists_center (A := {x ∈ Q | dist (P x) z < δ / 2})
        (isBounded_closedBall.subset fun x hx => hx.1) hr0.le fun x hx y hy =>
          (hclose x hx.1 y hy.1 (by
            have := dist_triangle_right (P x) (P y) z
            linarith [hx.2, hy.2])).le
      refine ⟨a, eventually_of_mem (ball_mem_nhds z (half_pos hδ)) fun z' hz' => ?_⟩
      simp only [mem_iInter₂]
      rintro x ⟨hx, rfl⟩
      exact ha x ⟨hx, hz'⟩)
  have hh1 : ∀ x ∈ Q, dist (h (P x)) x ≤ r / 2 := fun x hx => by
    have := hh (P x)
    simp only [mem_iInter₂] at this
    exact this x ⟨hx, rfl⟩
  have hsm : ContDiff ℝ 1 h := h.contMDiff.contDiff
  -- A point outside the range.
  obtain ⟨p, hp, hp1⟩ := (Differentiable.dense_compl_range_of_finrank_lt_finrank
    (hsm.differentiable one_ne_zero) (by simpa using hWN)).exists_mem_open isOpen_ball
      (nonempty_ball.2 (by linarith : 0 < 1 - r / 2) : (ball (0 : Fin N → ℝ) (1 - r / 2)).Nonempty)
  have hmem : ∀ x : ClosedCube (Fin N) 1, (fun i => (x i : ℝ)) ∈ Q := fun x => by
    rw [hQ, mem_closedBall_zero_iff]
    exact (pi_norm_le_iff_of_nonneg zero_le_one).2 fun i => abs_le.2 (x i).2
  have hval : ∀ (x : ClosedCube (Fin N) 1) i,
      (x i : ℝ) - h (P fun i => (x i : ℝ)) i + p i ∈ Icc (-1 : ℝ) 1 := fun x i => by
    have h1 := (dist_le_pi_dist _ _ i).trans (hh1 _ (hmem x))
    have h2 := (norm_le_pi_norm p i).trans (mem_ball_zero_iff.1 hp1).le
    rw [Real.dist_eq, abs_le] at h1
    rw [Real.norm_eq_abs, abs_le] at h2
    constructor <;> linarith [h1.1, h1.2, h2.1, h2.2]
  have : Inhabited (Fin N) := ⟨⟨0, by omega⟩⟩
  have hcx : Continuous fun x : ClosedCube (Fin N) 1 => fun i => (x i : ℝ) :=
    continuous_pi fun i => continuous_subtype_val.comp (continuous_apply i)
  obtain ⟨x, hx⟩ := exists_fixedPoint_closedCube (Fin N) one_pos
    (fun x i => ⟨_, hval x i⟩) (continuous_pi fun i => Continuous.subtype_mk
      (((continuous_subtype_val.comp (continuous_apply i)).sub ((continuous_apply i).comp
        (hsm.continuous.comp (hP.comp_continuous hcx hmem)))).add continuous_const) _)
  refine hp ⟨P fun i => (x i : ℝ), funext fun i => ?_⟩
  have := congrArg Subtype.val (congrFun hx i)
  simp only at this
  linarith

/-! ## Separated points -/

/-- An integer vector with `∑ |v i| ≤ T` is a sum of `T` vectors that are `0` or `± e i`. -/
private lemma exists_sum_units {d : ℕ} : ∀ (T : ℕ) (v : Fin d → ℤ), ∑ i, |v i| ≤ T →
    ∃ w : Fin T → Option (Fin d × Bool), v = ∑ t, (w t).elim 0 fun a =>
      Pi.single a.1 (if a.2 then 1 else -1)
  | 0, v, hv => by
    refine ⟨fun t => none, ?_⟩
    have := (Finset.sum_eq_zero_iff_of_nonneg fun i _ => abs_nonneg (v i)).1
      (le_antisymm (by simpa using hv) (Finset.sum_nonneg fun i _ => abs_nonneg (v i)))
    funext i
    simpa using this i (Finset.mem_univ i)
  | T + 1, v, hv => by
    by_cases h0 : v = 0
    · exact ⟨fun _ => none, by simp [h0]⟩
    obtain ⟨i, hi⟩ := Function.ne_iff.1 h0
    let b : Bool := decide (0 < v i)
    let e : Fin d → ℤ := Pi.single i (if b then 1 else -1)
    have hlt : ∑ j, |(v - e) j| + 1 ≤ ∑ j, |v j| := by
      rw [← Finset.add_sum_erase _ _ (Finset.mem_univ i),
        ← Finset.add_sum_erase _ (fun j => |v j|) (Finset.mem_univ i)]
      have h1 : ∑ j ∈ Finset.univ.erase i, |(v - e) j| = ∑ j ∈ Finset.univ.erase i, |v j| :=
        Finset.sum_congr rfl fun j hj => by simp [e, Finset.ne_of_mem_erase hj]
      have h2 : |(v - e) i| + 1 ≤ |v i| := by
        have hi : v i ≠ 0 := hi
        simp only [Pi.sub_apply, e, Pi.single_eq_same, b, decide_eq_true_eq]
        split_ifs with h
        · rw [abs_of_pos h, abs_of_nonneg (by omega)]; omega
        · rw [abs_of_neg (by omega : v i < 0), abs_of_nonpos (by omega)]; omega
      rw [h1]; linarith
    obtain ⟨w, hw⟩ := exists_sum_units T (v - e) (by push_cast at hv; linarith)
    refine ⟨Fin.cons (some (i, b)) w, ?_⟩
    rw [Fin.sum_univ_succ]
    simp only [Fin.cons_zero, Fin.cons_succ, Option.elim_some]
    rw [← hw, add_sub_cancel]

/-- There are at most `(2 d + 1) ^ T` integer vectors with `∑ |v i| ≤ T`. -/
private lemma card_le_of_sum_abs_le {α : Type*} {d T : ℕ} {s : Finset α} {v : α → Fin d → ℤ}
    (hv : Set.InjOn v s) (h : ∀ a ∈ s, ∑ i, |v a i| ≤ T) : s.card ≤ (2 * d + 1) ^ T := by
  classical
  choose! w hw using fun a ha => exists_sum_units T (v a) (h a ha)
  calc s.card ≤ (Finset.univ : Finset (Fin T → Option (Fin d × Bool))).card :=
        Finset.card_le_card_of_injOn w (fun _ _ => Finset.mem_univ _) fun a ha b hb hab =>
          hv ha hb ((hw a ha).trans (by rw [hab, ← hw b hb]))
    _ = (2 * d + 1) ^ T := by simp [mul_comm]

/-- A power of `2 d + 1` is at most a multiple of `2 ^ d`. -/
private lemma exists_pow_le_two_pow (T : ℕ) : ∃ C : ℝ, 1 ≤ C ∧
    ∀ d : ℕ, ((2 * d + 1 : ℕ) : ℝ) ^ T ≤ C * 2 ^ d := by
  obtain ⟨B, hB⟩ :=
    (tendsto_pow_const_div_const_pow_of_one_lt T (one_lt_two (α := ℝ))).bddAbove_range
  have hB' : ∀ d : ℕ, (d : ℝ) ^ T ≤ B * 2 ^ d := fun d =>
    (div_le_iff₀ (by positivity)).1 (hB ⟨d, rfl⟩)
  have hB0 : 0 ≤ B := le_trans (by positivity) (hB ⟨0, rfl⟩)
  refine ⟨1 + 3 ^ T * B, le_add_of_nonneg_right (by positivity), fun d => ?_⟩
  rcases Nat.eq_zero_or_pos d with rfl | hd
  · simp; positivity
  calc ((2 * d + 1 : ℕ) : ℝ) ^ T ≤ (3 * (d : ℝ)) ^ T := by
        gcongr
        have : (1 : ℝ) ≤ d := by exact_mod_cast hd
        push_cast; linarith
    _ = 3 ^ T * (d : ℝ) ^ T := mul_pow _ _ _
    _ ≤ 3 ^ T * (B * 2 ^ d) := by gcongr; exact hB' d
    _ ≤ _ := by nlinarith [pow_pos (two_pos (α := ℝ)) d]

/-- For every distance `2 K u` with `u ≤ 1` there are at least `c u ^ (-d)` points of the cube with
at least this distance in the Euclidean norm. The constant depends only on `K`. -/
lemma exists_separated_points (K : ℝ) (hK : 0 ≤ K) : ∃ c : ℝ, 0 < c ∧ c ≤ 1 ∧
    ∀ (d : ℕ) (u : ℝ), 0 < u → u ≤ 1 → ∃ (N : ℕ) (q : Fin N → Fin d → ℝ),
      (∀ j, q j ∈ (openCube d : Set (Fin d → ℝ))) ∧
      (∀ i j, i ≠ j → 2 * (K * u) ≤ ‖WithLp.toLp 2 (q i) - WithLp.toLp 2 (q j)‖) ∧
      c * (u ^ d)⁻¹ ≤ N := by
  classical
  let T : ℕ := ⌈36 * K ^ 2⌉₊
  obtain ⟨C, hC1, hC⟩ := exists_pow_le_two_pow T
  refine ⟨C⁻¹, by positivity, inv_le_one_of_one_le₀ hC1, fun d u hu hu1 => ?_⟩
  let m : ℕ := ⌈2 / u⌉₊
  have hm1 : 2 / u ≤ m := Nat.le_ceil _
  have hm0 : (0 : ℝ) < m := lt_of_lt_of_le (by positivity) hm1
  have hm2 : u * m ≤ 3 := by
    have h := (Nat.ceil_lt_add_one (by positivity : 0 ≤ 2 / u)).le
    calc u * m ≤ u * (2 / u + 1) := by gcongr
      _ = 2 + u := by field_simp
      _ ≤ 3 := by linarith
  let P : (Fin d → Fin m) → EuclideanSpace ℝ (Fin d) := fun z => WithLp.toLp 2 (cubePoint m z)
  -- A maximal separated set of grid points.
  let sep : Finset (Fin d → Fin m) → Prop := fun A =>
    ∀ x ∈ A, ∀ y ∈ A, x ≠ y → 2 * (K * u) ≤ ‖P x - P y‖
  obtain ⟨A, hA, hmax⟩ := Finset.exists_max_image (Finset.univ.filter sep) Finset.card
    ⟨∅, by simp [sep]⟩
  replace hA : sep A := (Finset.mem_filter.1 hA).2
  have hcov : ∀ z, ∃ x ∈ A, z = x ∨ ‖P z - P x‖ < 2 * (K * u) := by
    intro z
    by_contra! h
    have hz : z ∉ A := fun hz => (h z hz).1 rfl
    have := hmax (insert z A) (Finset.mem_filter.2 ⟨Finset.mem_univ _, fun x hx y hy hxy => by
      rcases Finset.mem_insert.1 hx with rfl | hx' <;> rcases Finset.mem_insert.1 hy with rfl | hy'
      · exact absurd rfl hxy
      · exact (h y hy').2
      · rw [norm_sub_rev]; exact (h x hx').2
      · exact hA x hx' y hy' hxy⟩)
    rw [Finset.card_insert_of_notMem hz] at this
    omega
  -- Each point of the set is near at most `(2 d + 1) ^ T` grid points.
  let near : (Fin d → Fin m) → Finset (Fin d → Fin m) := fun x =>
    Finset.univ.filter fun z => z = x ∨ ‖P z - P x‖ < 2 * (K * u)
  have hnear : ∀ x, (near x).card ≤ (2 * d + 1) ^ T := by
    intro x
    refine card_le_of_sum_abs_le (v := fun z i => ((z i : ℕ) : ℤ) - (x i : ℕ)) (fun z _ z' _ h =>
      funext fun i => Fin.ext (by have := congrFun h i; simp only at this; omega)) fun z hz => ?_
    have hle : ∑ i, |((z i : ℕ) : ℤ) - (x i : ℕ)| ≤ ∑ i, (((z i : ℕ) : ℤ) - (x i : ℕ)) ^ 2 :=
      Finset.sum_le_sum fun i _ => by
        rw [← sq_abs]; exact Int.le_self_sq _
    refine hle.trans ?_
    rcases (Finset.mem_filter.1 hz).2 with rfl | h
    · simp
    have h1 : ‖P z - P x‖ ^ 2 * (m : ℝ) ^ 2 = ∑ i, (((z i : ℕ) : ℝ) - (x i : ℕ)) ^ 2 := by
      rw [EuclideanSpace.norm_sq_eq, Finset.sum_mul]
      refine Finset.sum_congr rfl fun i _ => ?_
      simp only [P, PiLp.sub_apply, cubePoint, Real.norm_eq_abs, sq_abs]
      field_simp
      ring
    have h2 : ‖P z - P x‖ * m ≤ 6 * K := by
      calc ‖P z - P x‖ * m ≤ 2 * (K * u) * m := by gcongr
        _ = 2 * K * (u * m) := by ring
        _ ≤ 2 * K * 3 := by gcongr
        _ = 6 * K := by ring
    have h3 : ∑ i, (((z i : ℕ) : ℝ) - (x i : ℕ)) ^ 2 ≤ T := by
      rw [← h1, ← mul_pow]
      calc (‖P z - P x‖ * m) ^ 2 ≤ (6 * K) ^ 2 := by gcongr
        _ = 36 * K ^ 2 := by ring
        _ ≤ T := Nat.le_ceil _
    exact_mod_cast h3
  have hcard : m ^ d ≤ A.card * (2 * d + 1) ^ T := by
    calc m ^ d = (Finset.univ : Finset (Fin d → Fin m)).card := by simp
      _ ≤ (A.biUnion near).card := Finset.card_le_card fun z _ => by
          obtain ⟨x, hx, h⟩ := hcov z
          exact Finset.mem_biUnion.2 ⟨x, hx, Finset.mem_filter.2 ⟨Finset.mem_univ _, h⟩⟩
      _ ≤ _ := Finset.card_biUnion_le_card_mul _ _ _ fun x _ => hnear x
  refine ⟨A.card, fun j => cubePoint m (A.equivFin.symm j).1, fun j => cubePoint_mem _,
    fun i j hij => hA _ (A.equivFin.symm i).2 _ (A.equivFin.symm j).2 fun h =>
      hij (A.equivFin.symm.injective (Subtype.ext h)), ?_⟩
  have h1 : (2 / u) ^ d ≤ A.card * (C * 2 ^ d) :=
    calc (2 / u) ^ d ≤ (m : ℝ) ^ d := by gcongr
      _ ≤ A.card * ((2 * d + 1 : ℕ) : ℝ) ^ T := by exact_mod_cast hcard
      _ ≤ _ := by gcongr; exact hC d
  rw [div_pow, div_eq_mul_inv] at h1
  have h2 : (0 : ℝ) < 2 ^ d := by positivity
  rw [inv_mul_le_iff₀ (by linarith)]
  refine le_of_mul_le_mul_left (h1.trans_eq (by ring)) h2

variable {d : ℕ}

/-- The map `P` on the unit ball of `W^{n,∞}([0, 1]ᵈ)` is continuous in the norm of this space:
`f - g` has norm at most `r` if `(f - g) / r` is in the unit ball. -/
def SobolevContinuous {W : ℕ} (n : ℕ) (P : ((Fin d → ℝ) → ℝ) → Fin W → ℝ) : Prop :=
  ∀ f ∈ sobolevBall n d, ∀ δ > 0, ∃ r > 0, ∀ g ∈ sobolevBall n d,
    (fun x => (f x - g x) / r) ∈ sobolevBall n d → dist (P f) (P g) < δ

/-- A function on the Euclidean space whose derivatives up to order `n` are bounded by `1` lies in
the unit ball of `W^{n,∞}([0, 1]ᵈ)`. -/
private lemma mem_sobolevBall_of_euclidean {n : ℕ} {G : EuclideanSpace ℝ (Fin d) → ℝ}
    (hG : ContDiff ℝ n G) (hb : ∀ m ≤ n, ∀ x, ‖iteratedFDeriv ℝ m G x‖ ≤ 1) :
    (fun x => G (WithLp.toLp 2 x)) ∈ sobolevBall n d := by
  let L : (Fin d → ℝ) →L[ℝ] EuclideanSpace ℝ (Fin d) := (EuclideanSpace.equiv (Fin d) ℝ).symm
  refine mem_sobolevBall_of_partialDeriv (f := G ∘ L) (hG.comp L.contDiff) fun m hm v x => ?_
  have h : iteratedFDeriv ℝ m (G ∘ L) x (fun j => Pi.single (v j) 1) =
      iteratedFDeriv ℝ m G (L x) fun j => EuclideanSpace.single (v j) 1 :=
    congrArg (fun T => T fun j => Pi.single (v j) 1)
      (L.iteratedFDeriv_comp_right hG x (by exact_mod_cast hm))
  rw [h]
  refine ((iteratedFDeriv ℝ m G (L x)).le_opNorm _).trans ?_
  simpa using hb m hm (L x)

/-- **Yarotsky (2017), Theorem 3** (DeVore, Howard, and Micchelli 1989). For all `n ≥ 1` there is
`c > 0` with the following property for every `d`. Let `η` be any map from `ℝ^W`, `W ≥ 1`, to
functions on the cube, and let `P` be a continuous map from the unit ball of `W^{n,∞}([0, 1]ᵈ)` to
`ℝ^W` such that the error of `η (P f)` is at most `ε` for every `f` in the unit ball. Then
`W ≥ c ε ^ (-d / n)`. -/
theorem continuous_width_lower_bound (n : ℕ) (hn : 1 ≤ n) : ∃ c : ℝ, 0 < c ∧
    ∀ (d : ℕ) (ε : ℝ) (W : ℕ) (η : (Fin W → ℝ) → (Fin d → ℝ) → ℝ)
      (P : ((Fin d → ℝ) → ℝ) → Fin W → ℝ), 0 < ε → 1 ≤ W → SobolevContinuous n P →
      (∀ f ∈ sobolevBall n d, ∀ᵐ x ∂volume.restrict (openCube d), |f x - η (P f) x| ≤ ε) →
        c * ε ^ (-(d : ℝ) / n) ≤ W := by
  obtain ⟨K, hK0, hK⟩ := exists_bumps n
  obtain ⟨c, hc, hc1, hsep⟩ := exists_separated_points K (zero_le_one.trans hK0)
  refine ⟨c, hc, fun d ε W η P hε hW hP hη => ?_⟩
  have hn0 : (n : ℝ) ≠ 0 := by positivity
  rcases le_or_gt 1 ε with h1 | hε1
  · have : ε ^ (-(d : ℝ) / n) ≤ 1 :=
      Real.rpow_le_one_of_one_le_of_nonpos h1 (div_nonpos_of_nonpos_of_nonneg (by simp) (by simp))
    calc c * ε ^ (-(d : ℝ) / n) ≤ 1 * 1 := by gcongr
      _ ≤ W := by rw [one_mul]; exact_mod_cast hW
  -- It suffices to prove the bound for every `s > ε` in place of `ε`.
  have hlim : Tendsto (fun s : ℝ => c * s ^ (-(d : ℝ) / n)) (𝓝[>] ε)
      (𝓝 (c * ε ^ (-(d : ℝ) / n))) :=
    ((Real.continuousAt_rpow_const _ _ (Or.inl hε.ne')).tendsto.const_mul c).mono_left
      nhdsWithin_le_nhds
  refine le_of_tendsto hlim ?_
  filter_upwards [Ioo_mem_nhdsGT hε1] with s ⟨hεs, hs1⟩
  have hs : 0 < s := hε.trans hεs
  set u : ℝ := s ^ (1 / (n : ℝ)) with hu
  have hu0 : 0 < u := Real.rpow_pos_of_pos hs _
  have hun : u ^ n = s := by
    rw [hu, ← Real.rpow_natCast, ← Real.rpow_mul hs.le, one_div_mul_cancel hn0, Real.rpow_one]
  have hud : (u ^ d)⁻¹ = s ^ (-(d : ℝ) / n) := by
    rw [hu, ← Real.rpow_natCast, ← Real.rpow_mul hs.le, ← Real.rpow_neg hs.le]
    congr 1; ring
  obtain ⟨N, q, hq, hdist, hN⟩ := hsep d u hu0 (Real.rpow_le_one hs.le hs1.le (by positivity))
  rw [hud] at hN
  refine hN.trans ?_
  by_contra! hlt
  have hlt : W < N := by exact_mod_cast hlt
  obtain ⟨b, hb⟩ := hK d N (fun j => WithLp.toLp 2 (q j)) u hu0
    (Real.rpow_le_one hs.le hs1.le (by positivity)) hdist
  let F : (Fin N → ℝ) → (Fin d → ℝ) → ℝ := fun y x =>
    ∑ j, y j * b j (WithLp.toLp 2 x)
  have hF : ∀ y ∈ closedBall (0 : Fin N → ℝ) 1, Continuous (F y) ∧ F y ∈ sobolevBall n d ∧
      ∀ j, F y (q j) = s * y j := fun y hy => by
    obtain ⟨h1, h2, h3⟩ := hb y 1
      (fun j => (norm_le_pi_norm y j).trans (mem_closedBall_zero_iff.1 hy)) zero_le_one
    exact ⟨h1.continuous.comp (PiLp.continuous_toLp 2 _),
      mem_sobolevBall_of_euclidean (h1.of_le (by exact_mod_cast le_top)) h2,
      fun j => (h3 j).trans (by rw [hun])⟩
  -- The parameters depend continuously on the coefficients.
  have hcont : ContinuousOn (fun y => P (F y)) (closedBall 0 1) := by
    refine Metric.continuousOn_iff.2 fun y hy δ hδ => ?_
    obtain ⟨r, hr, h⟩ := hP _ (hF y hy).2.1 δ hδ
    refine ⟨r, hr, fun y' hy' hd => ?_⟩
    rw [dist_comm]
    refine h _ (hF y' hy').2.1 ?_
    have e : (fun x => (F y x - F y' x) / r) = F (r⁻¹ • (y - y')) := by
      funext x
      simp only [F, ← Finset.sum_sub_distrib, Finset.sum_div, Pi.smul_apply, Pi.sub_apply,
        smul_eq_mul]
      exact Finset.sum_congr rfl fun j _ => by ring
    rw [e]
    refine (hF _ (mem_closedBall_zero_iff.2 ?_)).2.1
    rw [norm_smul, norm_inv, Real.norm_of_nonneg hr.le, inv_mul_le_iff₀ hr, mul_one,
      ← dist_eq_norm, dist_comm]
    exact hd.le
  have hr2 : 2 * ε / s < 2 := by rw [div_lt_iff₀ hs]; linarith
  obtain ⟨r, hr, hr2⟩ := exists_between hr2
  have hr0 : 0 < r := lt_trans (by positivity) hr
  obtain ⟨y, hy, y', hy', hyy, hdist⟩ := exists_far_of_continuousOn hlt hcont hr0 hr2
  -- Both functions are close to the same function.
  have hae : ∀ᵐ x ∂volume.restrict (openCube d), |(F y - F y') x| ≤ 2 * ε := by
    filter_upwards [hη _ (hF y hy).2.1, hη _ (hF y' hy').2.1] with x h1 h2
    rw [← hyy] at h2
    rw [Pi.sub_apply, abs_le]
    rw [abs_le] at h1 h2
    constructor <;> linarith [h1.1, h1.2, h2.1, h2.2]
  obtain ⟨j, hj⟩ : ∃ j, r ≤ |y j - y' j| := by
    by_contra! h
    exact ((dist_pi_lt_iff hr0).2 fun j => by rw [Real.dist_eq]; exact h j).not_ge hdist
  have h1 := le_of_ae_openCube ((hF y hy).1.sub (hF y' hy').1) hae (hq j)
  rw [Pi.sub_apply, (hF y hy).2.2, (hF y' hy').2.2, ← mul_sub, abs_mul, abs_of_pos hs] at h1
  rw [div_lt_iff₀ hs] at hr
  nlinarith

/-- **Continuous weight selection.** If an architecture expresses the unit ball of
`W^{n,∞}([0, 1]ᵈ)` with the error `ε`, and the weights depend continuously on the function, then
there are at least `c ε ^ (-d / n)` weights, where `c` depends only on `n`. -/
theorem continuous_weights_lower_bound (n : ℕ) (hn : 1 ≤ n) : ∃ c : ℝ, 0 < c ∧
    ∀ (d : ℕ) (ε : ℝ) (N : ℕ) (A : ReLUArchitecture d N)
      (P : ((Fin d → ℝ) → ℝ) → Fin A.numWeights → ℝ), 0 < ε → SobolevContinuous n P →
      (∀ f ∈ sobolevBall n d, ∀ᵐ x ∂volume.restrict (openCube d),
        |f x - A.eval (P f ∘ Fintype.equivFinOfCardEq A.card_param) x| ≤ ε) →
        c * ε ^ (-(d : ℝ) / n) ≤ A.numWeights := by
  obtain ⟨c, hc, h⟩ := continuous_width_lower_bound n hn
  refine ⟨c, hc, fun d ε N A P hε hP hη => ?_⟩
  exact h d ε _ (fun w => A.eval (w ∘ Fintype.equivFinOfCardEq A.card_param)) P hε
    ((Nat.succ_le_succ (Nat.zero_le N)).trans A.units_le_numWeights) hP hη

end RigorousNN.FNN
