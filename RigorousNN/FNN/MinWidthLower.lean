/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
import RigorousNN.FNN.MinWidthUAT

/-!
# The least universal width of ReLU networks

A sequential ReLU network `ℝ^d → ℝ` whose hidden layers have at most `d` units is not a
universal approximator. For `d ≥ 2` every value that such a network takes in a bounded open set
is also taken on the boundary of the set (`IndexedMLP.hitsFrontier`), so the network cannot
approximate `x ↦ ‖x‖` on the unit ball. For `d = 1` the network is monotone or antitone. With
`relu_min_width_uat` the least universal width is `d + 1` (`relu_width_isLeast`), a theorem of
Hanin and Sellke (2017).
-/

namespace RigorousNN.FNN

open Set Bornology

/-- Every value of `g` in a bounded open set is also a value on the boundary of the set. -/
private def HitsFrontier {n : ℕ} (g : (Fin n → ℝ) → ℝ) : Prop :=
  ∀ U : Set (Fin n → ℝ), IsBounded U → IsOpen U → ∀ z ∈ U, ∃ y ∈ frontier U, g y = g z

/-- A ray that starts in a bounded open set meets the boundary of the set. -/
private lemma exists_ray_mem_frontier {n : ℕ} {U : Set (Fin n → ℝ)} (hU : IsBounded U)
    (hUo : IsOpen U) {z v : Fin n → ℝ} (hz : z ∈ U) (hv : v ≠ 0) :
    ∃ t : ℝ, 0 ≤ t ∧ z + t • v ∈ frontier U := by
  obtain ⟨R, hR⟩ := hU.closure.exists_norm_le
  by_contra! h
  have hray : IsPreconnected ((fun t : ℝ => z + t • v) '' Ici 0) :=
    isPreconnected_Ici.image _ (by fun_prop)
  obtain ⟨x, -, hx, hx'⟩ := hray U (closure U)ᶜ hUo isClosed_closure.isOpen_compl
    (by
      rintro _ ⟨t, ht, rfl⟩
      by_cases hU' : z + t • v ∈ U
      · exact .inl hU'
      · exact .inr fun hc => h t ht (hUo.frontier_eq ▸ ⟨hc, hU'⟩))
    ⟨z, ⟨0, self_mem_Ici, by simp⟩, hz⟩ (by
      have hv' : 0 < ‖v‖ := norm_pos_iff.mpr hv
      have hzR := hR z (subset_closure hz)
      have hR0 : 0 ≤ R := (norm_nonneg z).trans hzR
      refine ⟨_, ⟨(2 * R + 1) / ‖v‖, mem_Ici.mpr (by positivity), rfl⟩, fun hmem => ?_⟩
      have h1 := norm_sub_le (z + ((2 * R + 1) / ‖v‖) • v) z
      rw [add_sub_cancel_left, norm_smul, Real.norm_of_nonneg (by positivity),
        div_mul_cancel₀ _ hv'.ne'] at h1
      linarith [hR _ hmem])
  exact hx' (subset_closure hx)

/-- Adding a ReLU layer in front preserves the property. If a coordinate of `z` is not positive,
decreasing it does not change the output. Otherwise the property of `g` on the positive part of
`U` gives a point on the boundary of `U` or a point with a zero coordinate. -/
private lemma HitsFrontier.comp_relu {n : ℕ} {g : (Fin n → ℝ) → ℝ} (hg : HitsFrontier g) :
    HitsFrontier fun x => g fun j => relu (x j) := by
  intro U hU hUo z hz
  have ray : ∀ y ∈ U, (∃ j, y j ≤ 0) →
      ∃ w ∈ frontier U, (fun j => relu (w j)) = fun j => relu (y j) := by
    rintro y hy ⟨j, hj⟩
    obtain ⟨t, ht, h⟩ := exists_ray_mem_frontier hU hUo hy (v := Pi.single j (-1)) (by simp)
    refine ⟨_, h, funext fun i => ?_⟩
    by_cases hi : i = j
    · subst hi
      rw [NN.relu_of_nonpos hj, NN.relu_of_nonpos (by simp; linarith)]
    · simp [hi]
  by_cases hpos : ∀ j, 0 < z j
  · have hVo : IsOpen (U ∩ {x | ∀ j, 0 < x j}) := hUo.inter (by
      simp only [ofPred_forall]
      exact isOpen_iInter_of_finite fun j => isOpen_lt continuous_const (continuous_apply j))
    have hrelu : ∀ x : Fin n → ℝ, (∀ j, 0 ≤ x j) → (fun j => relu (x j)) = x := fun x hx =>
      funext fun j => NN.relu_of_nonneg (hx j)
    obtain ⟨y, hy, hyz⟩ := hg _ (hU.subset inter_subset_left) hVo z ⟨hz, hpos⟩
    have hy0 : ∀ j, 0 ≤ y j := by
      have h : U ∩ {x | ∀ j, 0 < x j} ⊆ Ici 0 := fun x hx j => (hx.2 j).le
      exact closure_minimal h isClosed_Ici hy.1
    have hval : (g fun j => relu (y j)) = g fun j => relu (z j) := by
      rw [hrelu y hy0, hrelu z fun j => (hpos j).le, hyz]
    by_cases hyU : y ∈ U
    · have hex : ∃ j, y j ≤ 0 := by
        by_contra! h
        exact (hVo.frontier_eq ▸ hy).2 ⟨hyU, h⟩
      obtain ⟨w, hw, hwy⟩ := ray y hyU hex
      exact ⟨w, hw, by simp only [hwy, hval]⟩
    · exact ⟨y, hUo.frontier_eq ▸ ⟨closure_mono inter_subset_left hy.1, hyU⟩, hval⟩
  · push Not at hpos
    obtain ⟨w, hw, hwz⟩ := ray z hz hpos
    exact ⟨w, hw, by simp only [hwz]⟩

private lemma AffineParams.eval_eq_mulVec {a b : ℕ} (A : AffineParams a b) (x : Fin a → ℝ) :
    A.eval x = (Matrix.of A.weights).mulVecLin x + A.biases := rfl

/-- An affine map whose linear part has a kernel is constant on lines. -/
private lemma hitsFrontier_of_ker_ne_bot {a b : ℕ} (A : AffineParams a b)
    (hA : LinearMap.ker (Matrix.of A.weights).mulVecLin ≠ ⊥) (g : (Fin b → ℝ) → ℝ) :
    HitsFrontier fun x => g (A.eval x) := by
  intro U hU hUo z hz
  obtain ⟨v, hv, hv0⟩ := (Submodule.ne_bot_iff _).mp hA
  obtain ⟨t, -, h⟩ := exists_ray_mem_frontier hU hUo hz hv0
  refine ⟨_, h, ?_⟩
  simp only [AffineParams.eval_eq_mulVec, map_add, map_smul, LinearMap.mem_ker.mp hv, smul_zero,
    add_zero]

private lemma HitsFrontier.comp_affine {n : ℕ} {g : (Fin n → ℝ) → ℝ} (hg : HitsFrontier g)
    (A : AffineParams n n) : HitsFrontier fun x => g (A.eval x) := by
  by_cases hA : LinearMap.ker (Matrix.of A.weights).mulVecLin = ⊥
  swap
  · exact hitsFrontier_of_ker_ne_bot A hA g
  intro U hU hUo z hz
  let e : (Fin n → ℝ) ≃ₜ (Fin n → ℝ) :=
    (LinearEquiv.ofInjectiveEndo _ (LinearMap.ker_eq_bot.mp hA)).toContinuousLinearEquiv
      |>.toHomeomorph.trans (Homeomorph.addRight A.biases)
  have he : ∀ x, e x = A.eval x := fun x => rfl
  obtain ⟨y, hy, hyz⟩ := hg (e '' U)
    ((hU.isCompact_closure.image e.continuous).isBounded.subset (image_mono subset_closure))
    (e.isOpenMap U hUo) (e z) (mem_image_of_mem e hz)
  rw [← e.image_frontier] at hy
  obtain ⟨x, hx, rfl⟩ := hy
  exact ⟨x, hx, by simpa only [he] using hyz⟩

theorem IndexedMLP.toLayer_dimLE {a b L n : ℕ} (σ : ℝ → ℝ) (p : IndexedMLP a b L) (ha : a ≤ n)
    (hb : b ≤ n) (hp : p.maxHiddenWidth ≤ n) : (p.toLayer σ).DimLE n := by
  induction p with
  | affine A => exact ⟨ha, hb⟩
  | cons A r ih =>
    obtain ⟨hm, hr⟩ := max_le_iff.mp hp
    exact ⟨⟨⟨ha, hm⟩, hm⟩, ih hm hb hr⟩

/-- **Narrow networks have no isolated level sets.** For `d ≥ 2`, every value that a ReLU
network `ℝ^d → ℝ` with hidden layers of at most `d` units takes in a bounded open set is also
taken on the boundary of the set. -/
theorem IndexedMLP.exists_frontier_eval_eq {d L : ℕ} (hd : 2 ≤ d) (net : IndexedMLP d 1 L)
    (hw : net.maxHiddenWidth ≤ d) {U : Set (Fin d → ℝ)} (hU : IsBounded U) (hUo : IsOpen U)
    {z : Fin d → ℝ} (hz : z ∈ U) :
    ∃ y ∈ frontier U, net.eval relu y 0 = net.eval relu z 0 := by
  suffices H : ∀ {a b L : ℕ} (p : IndexedMLP a b L), a = d → ∀ hb : b = 1, p.maxHiddenWidth ≤ d →
      HitsFrontier fun x => p.eval relu x ⟨0, by omega⟩ from H net rfl rfl hw U hU hUo z hz
  have hker : ∀ {b : ℕ} (A : AffineParams d b), b < d →
      LinearMap.ker (Matrix.of A.weights).mulVecLin ≠ ⊥ := fun A hb =>
    LinearMap.ker_ne_bot_of_finrank_lt (by simpa using hb)
  intro a b L p
  induction p with
  | affine A =>
    rintro rfl rfl -
    exact hitsFrontier_of_ker_ne_bot A (hker A (by omega)) fun y => y 0
  | @cons a c b L A rest ih =>
    rintro rfl hb hp
    obtain ⟨hc, hrest⟩ := max_le_iff.mp hp
    rcases hc.lt_or_eq with hc | rfl
    · exact hitsFrontier_of_ker_ne_bot A (hker A hc) fun y =>
        rest.eval relu (fun j => relu (y j)) ⟨0, by omega⟩
    · exact (ih rfl hb hrest).comp_relu.comp_affine A

/-- **The least universal width.** For `d ≥ 1` the least `w` such that ReLU networks
`ℝ^d → ℝ` with hidden layers of at most `w` units approximate every continuous function on
every compact set is `d + 1`. -/
theorem relu_width_isLeast {d : ℕ} (hd : 1 ≤ d) :
    IsLeast {w : ℕ | ∀ K : Set (Fin d → ℝ), IsCompact K → ∀ f : (Fin d → ℝ) → ℝ,
      ContinuousOn f K → ∀ ε > 0, ∃ (L : ℕ) (net : IndexedMLP d 1 L), net.maxHiddenWidth ≤ w ∧
        ∀ x ∈ K, |f x - net.eval relu x 0| < ε} (d + 1) := by
  refine ⟨fun K hK f hf ε hε => relu_min_width_uat hK f hf hε, fun w hw => ?_⟩
  by_contra! hlt
  rcases hd.eq_or_lt with rfl | hd2
  · obtain ⟨L, net, hnet, h⟩ := hw (Icc 0 1) isCompact_Icc (fun x => tent (x 0))
      (by unfold tent relu; fun_prop) (1 / 2) (by norm_num)
    obtain ⟨x, h0, h1, hx⟩ := relu_width_one_not_universal (net.toLayer relu)
      net.toLayer_isReLUMLP (net.toLayer_dimLE relu le_rfl le_rfl (by omega))
    exact (h (fun _ => x) ⟨fun _ => h0, fun _ => h1⟩).not_ge hx
  · obtain ⟨L, net, hnet, h⟩ := hw (Metric.closedBall 0 1) (isCompact_closedBall 0 1)
      (fun x => ‖x‖) continuous_norm.continuousOn (1 / 2) (by norm_num)
    obtain ⟨y, hy, hyz⟩ := net.exists_frontier_eval_eq hd2 (by omega) Metric.isBounded_ball
      Metric.isOpen_ball (Metric.mem_ball_self (x := (0 : Fin d → ℝ)) one_pos)
    have hy1 : ‖y‖ = 1 := by simpa using Metric.frontier_ball_subset_sphere hy
    have h1 := abs_lt.mp (h y (by simp [hy1]))
    have h2 := abs_lt.mp (h 0 (by simp))
    simp only [hy1, norm_zero, hyz] at h1 h2
    linarith [h1.2, h2.1]

end RigorousNN.FNN
