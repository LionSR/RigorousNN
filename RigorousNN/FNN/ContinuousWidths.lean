/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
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
to `ℝ^W` with `W < N` takes the same value at two points whose distance is at least `1 / 2`. The
usual proof uses the Borsuk–Ulam theorem. Here a smooth map `h : ℝ^W → ℝ^N` with
`‖h (P x) - x‖ ≤ 1 / 2` is constructed with a partition of unity if there are no such points. The
range of `h` has measure zero and misses a point `p` near `0`, but by Brouwer's theorem
`x ↦ x - h (P x) + p` has a fixed point.
-/

open MeasureTheory Set Filter Metric
open scoped BigOperators Topology ContDiff Manifold

namespace RigorousNN.FNN

/-- **Continuous maps to a space of smaller dimension have large fibres.** -/
theorem exists_far_of_continuousOn {N W : ℕ} (hWN : W < N) {P : (Fin N → ℝ) → Fin W → ℝ}
    (hP : ContinuousOn P (closedBall 0 1)) : ∃ x ∈ closedBall (0 : Fin N → ℝ) 1,
      ∃ y ∈ closedBall (0 : Fin N → ℝ) 1, P x = P y ∧ 1 / 2 ≤ dist x y := by
  by_contra! hcon
  set Q : Set (Fin N → ℝ) := closedBall 0 1 with hQ
  have hQc : IsCompact Q := isCompact_closedBall 0 1
  -- Points with close values are close.
  obtain ⟨δ, hδ, hclose⟩ : ∃ δ > 0, ∀ x ∈ Q, ∀ y ∈ Q, dist (P x) (P y) < δ →
      dist x y < 1 / 2 := by
    set T : Set ((Fin N → ℝ) × (Fin N → ℝ)) := (Q ×ˢ Q) ∩ {z | 1 / 2 ≤ dist z.1 z.2} with hT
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
    (t := fun z => ⋂ x ∈ {x ∈ Q | P x = z}, closedBall x (1 / 2))
    (fun z => convex_iInter₂ fun x _ => convex_closedBall x _) (fun z => by
      by_cases hz : ∃ x ∈ Q, dist (P x) z < δ / 2
      · obtain ⟨x₀, hx₀, hd⟩ := hz
        refine ⟨x₀, eventually_of_mem (ball_mem_nhds z (half_pos hδ)) fun z' hz' => ?_⟩
        simp only [mem_iInter₂]
        rintro x ⟨hx, rfl⟩
        refine (hclose x₀ hx₀ x hx ?_).le
        have := dist_triangle_right (P x₀) (P x) z
        rw [mem_ball] at hz'
        linarith
      · refine ⟨0, eventually_of_mem (ball_mem_nhds z (half_pos hδ)) fun z' hz' => ?_⟩
        simp only [mem_iInter₂]
        rintro x ⟨hx, rfl⟩
        exact (hz ⟨x, hx, hz'⟩).elim)
  have hh1 : ∀ x ∈ Q, dist (h (P x)) x ≤ 1 / 2 := fun x hx => by
    have := hh (P x)
    simp only [mem_iInter₂] at this
    exact this x ⟨hx, rfl⟩
  have hsm : ContDiff ℝ 1 h := h.contMDiff.contDiff
  -- A point outside the range.
  obtain ⟨p, hp, hp1⟩ := (Differentiable.dense_compl_range_of_finrank_lt_finrank
    (hsm.differentiable one_ne_zero) (by simpa using hWN)).exists_mem_open isOpen_ball
      (nonempty_ball.2 (by norm_num : (0 : ℝ) < 1 / 2) : (ball (0 : Fin N → ℝ) (1 / 2)).Nonempty)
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

variable {d : ℕ}

/-- The map `P` on the unit ball of `W^{n,∞}([0, 1]ᵈ)` is continuous in the norm of this space:
`f - g` has norm at most `r` if `(f - g) / r` is in the unit ball. -/
def SobolevContinuous {W : ℕ} (n : ℕ) (P : ((Fin d → ℝ) → ℝ) → Fin W → ℝ) : Prop :=
  ∀ f ∈ sobolevBall n d, ∀ δ > 0, ∃ r > 0, ∀ g ∈ sobolevBall n d,
    (fun x => (f x - g x) / r) ∈ sobolevBall n d → dist (P f) (P g) < δ

/-- **Yarotsky (2017), Theorem 3** (DeVore, Howard, and Micchelli 1989). For all `d` and `n ≥ 1`
there is `c > 0` with the following property. Let `η` be any map from `ℝ^W`, `W ≥ 1`, to functions
on the cube, and let `P` be a continuous map from the unit ball of `W^{n,∞}([0, 1]ᵈ)` to `ℝ^W` such
that the error of `η (P f)` is at most `ε` for every `f` in the unit ball. Then
`W ≥ c ε ^ (-d / n)`. -/
theorem continuous_width_lower_bound (d n : ℕ) (hn : 1 ≤ n) : ∃ c : ℝ, 0 < c ∧
    ∀ (ε : ℝ) (W : ℕ) (η : (Fin W → ℝ) → (Fin d → ℝ) → ℝ) (P : ((Fin d → ℝ) → ℝ) → Fin W → ℝ),
      0 < ε → 1 ≤ W → SobolevContinuous n P →
      (∀ f ∈ sobolevBall n d, ∀ᵐ x ∂volume.restrict (openCube d), |f x - η (P f) x| ≤ ε) →
        c * ε ^ (-(d : ℝ) / n) ≤ W := by
  obtain ⟨K, hK1, hK⟩ := exists_gridBasis d n
  obtain ⟨c, hc, hgrid⟩ := exists_grid_size d n hn (by linarith : 0 < 2 * K)
  refine ⟨c, hc, fun ε W η P hε hW hP hη => ?_⟩
  obtain h1 | ⟨M, hM0, hM, hcard⟩ := hgrid ε hε
  · exact h1.trans (by exact_mod_cast hW)
  refine hcard.trans ?_
  by_contra! hlt
  have hlt : W < M ^ d := by exact_mod_cast hlt
  obtain ⟨b, hb⟩ := hK M hM0
  let F : (Fin (M ^ d) → ℝ) → (Fin d → ℝ) → ℝ := fun y x => ∑ j, y j * b j x
  have hball : ∀ y ∈ closedBall (0 : Fin (M ^ d) → ℝ) 1, F y ∈ sobolevBall n d := fun y hy => by
    obtain ⟨h1, h2, -⟩ := hb y 1
      (fun j => (norm_le_pi_norm y j).trans (mem_closedBall_zero_iff.1 hy)) zero_le_one
    exact mem_sobolevBall_of_contDiff (h1.of_le (by exact_mod_cast le_top)) h2
  -- The parameters depend continuously on the coefficients.
  have hcont : ContinuousOn (fun y => P (F y)) (closedBall 0 1) := by
    refine Metric.continuousOn_iff.2 fun y hy δ hδ => ?_
    obtain ⟨r, hr, h⟩ := hP _ (hball y hy) δ hδ
    refine ⟨r, hr, fun y' hy' hd => ?_⟩
    rw [dist_comm]
    refine h _ (hball y' hy') ?_
    have e : (fun x => (F y x - F y' x) / r) = F (r⁻¹ • (y - y')) := by
      funext x
      simp only [F, ← Finset.sum_sub_distrib, Finset.sum_div, Pi.smul_apply, Pi.sub_apply,
        smul_eq_mul]
      exact Finset.sum_congr rfl fun j _ => by ring
    rw [e]
    refine hball _ (mem_closedBall_zero_iff.2 ?_)
    rw [norm_smul, norm_inv, Real.norm_of_nonneg hr.le, inv_mul_le_iff₀ hr, mul_one,
      ← dist_eq_norm, dist_comm]
    exact hd.le
  obtain ⟨y, hy, y', hy', hyy, hdist⟩ := exists_far_of_continuousOn hlt hcont
  -- Both functions are close to the same function.
  have hae : ∀ᵐ x ∂volume.restrict (openCube d), |(F y - F y') x| ≤ 2 * ε := by
    filter_upwards [hη _ (hball y hy), hη _ (hball y' hy')] with x h1 h2
    rw [← hyy] at h2
    rw [Pi.sub_apply, abs_le]
    rw [abs_le] at h1 h2
    constructor <;> linarith [h1.1, h1.2, h2.1, h2.2]
  have hcd : ∀ y ∈ closedBall (0 : Fin (M ^ d) → ℝ) 1, Continuous (F y) := fun y hy =>
    (hb y 1 (fun j => (norm_le_pi_norm y j).trans (mem_closedBall_zero_iff.1 hy))
      zero_le_one).1.continuous
  obtain ⟨j, hj⟩ : ∃ j, 1 / 2 ≤ |y j - y' j| := by
    by_contra! h
    exact ((dist_pi_lt_iff (by norm_num)).2 fun j => by rw [Real.dist_eq]; exact h j).not_ge hdist
  have h1 := le_of_ae_openCube ((hcd y hy).sub (hcd y' hy')) hae (gridPoint_mem j)
  have hv : ∀ y ∈ closedBall (0 : Fin (M ^ d) → ℝ) 1,
      F y (gridPoint d M j) = y j / (K * (M : ℝ) ^ n) := fun y hy =>
    (hb y 1 (fun j => (norm_le_pi_norm y j).trans (mem_closedBall_zero_iff.1 hy))
      zero_le_one).2.2 j
  have hKM : 0 < K * (M : ℝ) ^ n := by
    have : (0 : ℝ) < M := Nat.cast_pos.2 hM0
    positivity
  rw [Pi.sub_apply, hv y hy, hv y' hy', ← sub_div, abs_div, abs_of_pos hKM, div_le_iff₀ hKM] at h1
  rw [lt_div_iff₀ (by linarith)] at hM
  linarith

/-- **Continuous weight selection.** If an architecture expresses the unit ball of
`W^{n,∞}([0, 1]ᵈ)` with the error `ε`, and the weights depend continuously on the function, then
there are at least `c ε ^ (-d / n)` weights. -/
theorem continuous_weights_lower_bound (d n : ℕ) (hn : 1 ≤ n) : ∃ c : ℝ, 0 < c ∧
    ∀ (ε : ℝ) (N : ℕ) (A : ReLUArchitecture d N)
      (P : ((Fin d → ℝ) → ℝ) → Fin A.numWeights → ℝ), 0 < ε → SobolevContinuous n P →
      (∀ f ∈ sobolevBall n d, ∀ᵐ x ∂volume.restrict (openCube d),
        |f x - A.eval (P f ∘ Fintype.equivFinOfCardEq A.card_param) x| ≤ ε) →
        c * ε ^ (-(d : ℝ) / n) ≤ A.numWeights := by
  obtain ⟨c, hc, h⟩ := continuous_width_lower_bound d n hn
  refine ⟨c, hc, fun ε N A P hε hP hη => ?_⟩
  exact h ε _ (fun w => A.eval (w ∘ Fintype.equivFinOfCardEq A.card_param)) P hε
    ((Nat.succ_le_succ (Nat.zero_le N)).trans A.units_le_numWeights) hP hη

end RigorousNN.FNN
