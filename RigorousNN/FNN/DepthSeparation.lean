/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
import Mathlib.Tactic.IntervalCases
import Mathlib.Tactic.LinearCombination
import RigorousNN.FNN.UATVariants

/-!
# Depth Separation for ReLU Networks (Telgarsky)

This file proves that depth gives ReLU networks an exponential advantage over width.

1. **Continuous piecewise-affine functions** (`IsCPWA`): `f : ℝ → ℝ` is affine on every
   closed interval whose interior avoids a finite breakpoint set `S`. The class is closed
   under affine combinations (`IsCPWA.linearCombination`), and composing with `relu` adds at
   most `|S| + 1` breakpoints (`IsCPWA.relu_comp`).
2. **Linear-region bound** (`DeepFNN.isCPWA_eval_relu`, `DeepFNN.isCPWA_scalar`): a scalar
   ReLU network with `L` hidden layers of width at most `m` has at most `(m + 1) ^ L - 1`
   breakpoints, i.e. at most `(m + 1) ^ L` affine pieces.
3. **Oscillation counting** (`IsCPWA.card_ge_of_alternating`): a continuous
   piecewise-affine function that crosses a level `2 N` times has at least `N` breakpoints.
4. **Sawtooth networks** (`tent`, `sawtoothNet`, `sawtoothNet_eval`,
   `tent_iterate_dyadic`): the `k`-fold iterate of the tent map is realized exactly by a
   ReLU network with `k` hidden layers of width `2` and oscillates `2 ^ (k - 1)` times.
5. **Depth separation** (`relu_depth_separation`, `relu_depth_separation_shallow`): if
   `(m + 1) ^ L ≤ 2 ^ k`, then no ReLU network with `L` hidden layers of width at most `m`
   approximates the depth-`(k + 1)`, width-`2` sawtooth network within `1 / 2` uniformly on
   `[0, 1]`. In particular single-hidden-layer networks need width at least `2 ^ k`.
6. **Minimum width** (`DeepFNN.monotone_or_antitone_of_width_one`,
   `relu_width_one_not_universal`): ReLU networks of width `1` compute monotone or antitone
   functions at every depth, so they cannot approximate the tent map within `1 / 2`.
-/

open scoped BigOperators

namespace RigorousNN
namespace FNN

/-! ## ReLU sign lemmas -/

/-- `relu t = t` for `t ≥ 0`. -/
lemma relu_of_nonneg {t : ℝ} (ht : 0 ≤ t) : relu t = t :=
  max_eq_left ht

/-- `relu t = 0` for `t ≤ 0`. -/
lemma relu_of_nonpos {t : ℝ} (ht : t ≤ 0) : relu t = 0 :=
  max_eq_right ht

/-! ## Continuous piecewise-affine functions -/

/-- `f : ℝ → ℝ` is *continuous piecewise affine with breakpoints in `S`*: on every closed
interval `[a, b]` whose interior contains no point of `S`, the function `f` is affine. -/
def IsCPWA (f : ℝ → ℝ) (S : Finset ℝ) : Prop :=
  ∀ a b : ℝ, a < b → (∀ s ∈ S, s ≤ a ∨ b ≤ s) →
    ∃ c d : ℝ, ∀ x : ℝ, a ≤ x → x ≤ b → f x = c * x + d

/-- Enlarging the breakpoint set preserves `IsCPWA`. -/
lemma IsCPWA.mono {f : ℝ → ℝ} {S T : Finset ℝ} (hf : IsCPWA f S) (hST : S ⊆ T) :
    IsCPWA f T :=
  fun a b hab hT => hf a b hab (fun s hs => hT s (hST hs))

/-- The identity is affine, so it has no breakpoints. -/
lemma isCPWA_id (S : Finset ℝ) : IsCPWA (fun x : ℝ => x) S :=
  fun _ _ _ _ => ⟨1, 0, fun x _ _ => by ring⟩

/-- Affine combinations of functions sharing a breakpoint set share that breakpoint set. -/
lemma IsCPWA.linearCombination {n : ℕ} {g : Fin n → ℝ → ℝ} {S : Finset ℝ}
    (hg : ∀ i, IsCPWA (g i) S) (w : Fin n → ℝ) (b : ℝ) :
    IsCPWA (fun x => (∑ i : Fin n, w i * g i x) + b) S := by
  intro p q hpq hS
  choose c d h using fun i => hg i p q hpq hS
  refine ⟨∑ i : Fin n, w i * c i, (∑ i : Fin n, w i * d i) + b, fun x hpx hxq => ?_⟩
  have h1 : ∑ i : Fin n, w i * g i x = ∑ i : Fin n, (w i * c i * x + w i * d i) :=
    Finset.sum_congr rfl (fun i _ => by rw [h i x hpx hxq]; ring)
  change (∑ i : Fin n, w i * g i x) + b = _
  rw [h1, Finset.sum_add_distrib, Finset.sum_mul]
  ring

/-- Two affine functions agreeing at two distinct points have equal coefficients. -/
private lemma affine_coeff_unique {c d c' d' p q : ℝ} (hpq : p < q)
    (hp : c * p + d = c' * p + d') (hq : c * q + d = c' * q + d') : c = c' ∧ d = d' := by
  have h : (c - c') * (q - p) = 0 := by linear_combination hq - hp
  have hc : c = c' := by
    rcases mul_eq_zero.mp h with h1 | h1
    · exact sub_eq_zero.mp h1
    · exact absurd h1 (sub_pos.mpr hpq).ne'
  refine ⟨hc, ?_⟩
  subst hc
  linarith

/-- A continuous piecewise-affine function is given by a single affine formula on any set
no two points of which are separated by a breakpoint. -/
lemma IsCPWA.exists_affine_on {f : ℝ → ℝ} {S : Finset ℝ} (hf : IsCPWA f S)
    (R : Set ℝ) (hR : ∀ x ∈ R, ∀ y ∈ R, x < y → ∀ s ∈ S, s ≤ x ∨ y ≤ s) :
    ∃ cd : ℝ × ℝ, ∀ x ∈ R, f x = cd.1 * x + cd.2 := by
  by_cases hpair : ∃ p ∈ R, ∃ q ∈ R, p < q
  · obtain ⟨p, hp, q, hq, hpq⟩ := hpair
    obtain ⟨c, d, hcd⟩ := hf p q hpq (hR p hp q hq hpq)
    refine ⟨(c, d), fun x hx => ?_⟩
    have hlo : min x p ∈ R := by
      rcases min_choice x p with h | h <;> rw [h] <;> assumption
    have hhi : max x q ∈ R := by
      rcases max_choice x q with h | h <;> rw [h] <;> assumption
    have hlt : min x p < max x q :=
      lt_of_le_of_lt (min_le_right x p) (lt_of_lt_of_le hpq (le_max_right x q))
    obtain ⟨c', d', hcd'⟩ := hf _ _ hlt (hR _ hlo _ hhi hlt)
    have hp' : f p = c' * p + d' :=
      hcd' p (min_le_right x p) (le_trans hpq.le (le_max_right x q))
    have hq' : f q = c' * q + d' :=
      hcd' q (le_trans (min_le_right x p) hpq.le) (le_max_right x q)
    have hpp : f p = c * p + d := hcd p le_rfl hpq.le
    have hqq : f q = c * q + d := hcd q hpq.le le_rfl
    have hx' : f x = c' * x + d' := hcd' x (min_le_left x p) (le_max_left x q)
    obtain ⟨h1, h2⟩ := affine_coeff_unique hpq (hpp.symm.trans hp') (hqq.symm.trans hq')
    change f x = c * x + d
    rw [h1, h2]
    exact hx'
  · by_cases hne : ∃ p, p ∈ R
    · obtain ⟨p, hp⟩ := hne
      refine ⟨(0, f p), fun x hx => ?_⟩
      have hxp : x = p := by
        rcases lt_trichotomy x p with h | h | h
        · exact absurd ⟨x, hx, p, hp, h⟩ hpair
        · exact h
        · exact absurd ⟨p, hp, x, hx, h⟩ hpair
      change f x = 0 * x + f p
      rw [hxp]
      ring
    · exact ⟨(0, 0), fun x hx => absurd ⟨x, hx⟩ hne⟩

/-- **ReLU adds at most `|S| + 1` breakpoints.** If `f` is continuous piecewise affine with
breakpoints in `S`, then `relu ∘ f` is continuous piecewise affine with breakpoints in
`S ∪ Z` for a set `Z` of at most `|S| + 1` zero crossings (one per affine piece). -/
theorem IsCPWA.relu_comp {f : ℝ → ℝ} {S : Finset ℝ} (hf : IsCPWA f S) :
    ∃ Z : Finset ℝ, Z.card ≤ S.card + 1 ∧ IsCPWA (fun x => relu (f x)) (S ∪ Z) := by
  -- The affine piece to the left of all breakpoints.
  obtain ⟨cd₀, h₀⟩ := hf.exists_affine_on {x : ℝ | ∀ s ∈ S, x ≤ s}
    (fun _ _ y hy _ s hs => Or.inr (hy s hs))
  -- The affine piece immediately to the right of `t`.
  have hgap : ∀ t : ℝ, ∃ cd : ℝ × ℝ,
      ∀ x ∈ {x : ℝ | t ≤ x ∧ ∀ s ∈ S, s ≤ t ∨ x ≤ s}, f x = cd.1 * x + cd.2 := fun t =>
    hf.exists_affine_on _ (fun x hx y hy _ s hs =>
      (hy.2 s hs).elim (fun h => Or.inl (h.trans hx.1)) Or.inr)
  choose cd hcd using hgap
  refine ⟨insert (-cd₀.2 / cd₀.1) (S.image fun t => -(cd t).2 / (cd t).1), ?_, ?_⟩
  · calc (insert (-cd₀.2 / cd₀.1) (S.image fun t => -(cd t).2 / (cd t).1)).card
        ≤ (S.image fun t => -(cd t).2 / (cd t).1).card + 1 := Finset.card_insert_le _ _
      _ ≤ S.card + 1 := Nat.add_le_add_right Finset.card_image_le 1
  · intro a b hab hT
    have hS : ∀ s ∈ S, s ≤ a ∨ b ≤ s := fun s hs => hT s (Finset.mem_union_left _ hs)
    -- On `[a, b]` the function `f` is one of the chosen affine pieces, whose zero is a
    -- breakpoint and hence lies outside `(a, b)`.
    have key : ∃ p : ℝ × ℝ, (∀ x, a ≤ x → x ≤ b → f x = p.1 * x + p.2) ∧
        (-p.2 / p.1 ≤ a ∨ b ≤ -p.2 / p.1) := by
      by_cases hex : ∃ s ∈ S, s ≤ a
      · have hne : (S.filter fun s => s ≤ a).Nonempty := by
          obtain ⟨s, hs, hsa⟩ := hex
          exact ⟨s, Finset.mem_filter.mpr ⟨hs, hsa⟩⟩
        obtain ⟨t, htmem, htmax⟩ := Finset.exists_max_image (S.filter fun s => s ≤ a) id hne
        obtain ⟨htS, hta⟩ := Finset.mem_filter.mp htmem
        refine ⟨cd t, fun x hax hxb => hcd t x ⟨hta.trans hax, fun s hs => ?_⟩, hT _ ?_⟩
        · rcases hS s hs with h | h
          · exact Or.inl (htmax s (Finset.mem_filter.mpr ⟨hs, h⟩))
          · exact Or.inr (hxb.trans h)
        · exact Finset.mem_union_right _
            (Finset.mem_insert_of_mem (Finset.mem_image.mpr ⟨t, htS, rfl⟩))
      · refine ⟨cd₀, fun x _ hxb => h₀ x (fun s hs => ?_), hT _ ?_⟩
        · rcases hS s hs with h | h
          · exact absurd ⟨s, hs, h⟩ hex
          · exact hxb.trans h
        · exact Finset.mem_union_right _ (Finset.mem_insert_self _ _)
    obtain ⟨⟨c, d⟩, hfx, hζ⟩ := key
    dsimp only at hfx hζ
    by_cases hc : c = 0
    · refine ⟨0, relu d, fun x hax hxb => ?_⟩
      change relu (f x) = 0 * x + relu d
      rw [hfx x hax hxb, hc]
      simp
    · have hz0 : c * (-d / c) = -d := by
        rw [← mul_div_assoc, mul_div_cancel_left₀ _ hc]
      rcases lt_or_gt_of_ne hc with hneg | hpos
      · rcases hζ with hz | hz
        · -- `c < 0` and the zero is left of `a`: `f ≤ 0` on `[a, b]`.
          refine ⟨0, 0, fun x hax hxb => ?_⟩
          change relu (f x) = 0 * x + 0
          have hle : c * x + d ≤ 0 := by
            have h := mul_nonneg (neg_nonneg.mpr hneg.le) (sub_nonneg.mpr (hz.trans hax))
            nlinarith [h, hz0]
          rw [hfx x hax hxb, relu_of_nonpos hle]
          ring
        · -- `c < 0` and the zero is right of `b`: `f ≥ 0` on `[a, b]`.
          refine ⟨c, d, fun x hax hxb => ?_⟩
          change relu (f x) = c * x + d
          have hge : 0 ≤ c * x + d := by
            have h := mul_nonneg (neg_nonneg.mpr hneg.le) (sub_nonneg.mpr (hxb.trans hz))
            nlinarith [h, hz0]
          rw [hfx x hax hxb, relu_of_nonneg hge]
      · rcases hζ with hz | hz
        · -- `c > 0` and the zero is left of `a`: `f ≥ 0` on `[a, b]`.
          refine ⟨c, d, fun x hax hxb => ?_⟩
          change relu (f x) = c * x + d
          have hge : 0 ≤ c * x + d := by
            have h := mul_nonneg hpos.le (sub_nonneg.mpr (hz.trans hax))
            nlinarith [h, hz0]
          rw [hfx x hax hxb, relu_of_nonneg hge]
        · -- `c > 0` and the zero is right of `b`: `f ≤ 0` on `[a, b]`.
          refine ⟨0, 0, fun x hax hxb => ?_⟩
          change relu (f x) = 0 * x + 0
          have hle : c * x + d ≤ 0 := by
            have h := mul_nonneg hpos.le (sub_nonneg.mpr (hxb.trans hz))
            nlinarith [h, hz0]
          rw [hfx x hax hxb, relu_of_nonpos hle]
          ring

/-! ## Linear-region bound for deep ReLU networks -/

/-- The maximal hidden-layer width of a deep network. -/
def DeepFNN.maxWidth {dIn dOut L : ℕ} : DeepFNN dIn dOut L → ℕ
  | .affine _ => 0
  | @DeepFNN.cons _ dMid _ _ _ rest => max dMid rest.maxWidth

/-- **Breakpoint bound, general form.** Feeding continuous piecewise-affine functions with
`|S|` shared breakpoints into a ReLU network with `L` hidden layers of width at most `m`
produces continuous piecewise-affine outputs with a shared breakpoint set `T` satisfying
`|T| + 1 ≤ (m + 1) ^ L * (|S| + 1)`. -/
theorem DeepFNN.isCPWA_eval_relu (m : ℕ) {dIn dOut L : ℕ} (net : DeepFNN dIn dOut L) :
    net.maxWidth ≤ m → ∀ (g : Fin dIn → ℝ → ℝ) (S : Finset ℝ), (∀ i, IsCPWA (g i) S) →
      ∃ T : Finset ℝ, T.card + 1 ≤ (m + 1) ^ L * (S.card + 1) ∧
        ∀ j, IsCPWA (fun x => net.eval relu (fun i => g i x) j) T := by
  induction net with
  | affine layer =>
    intro _ g S hg
    refine ⟨S, by simp, fun j => ?_⟩
    exact IsCPWA.linearCombination hg (layer.weights j) (layer.biases j)
  | @cons dIn dMid dOut L layer rest ih =>
    intro hw g S hg
    have hw' : max dMid rest.maxWidth ≤ m := hw
    have hw1 : dMid ≤ m := le_trans (le_max_left _ _) hw'
    have hw2 : rest.maxWidth ≤ m := le_trans (le_max_right _ _) hw'
    have hpre : ∀ j : Fin dMid, IsCPWA (fun x => layer.eval (fun i => g i x) j) S :=
      fun j => IsCPWA.linearCombination hg (layer.weights j) (layer.biases j)
    choose Z hZcard hZ using fun j => (hpre j).relu_comp
    have hS₁ : ∀ j : Fin dMid,
        IsCPWA (fun x => relu (layer.eval (fun i => g i x) j))
          (S ∪ Finset.univ.biUnion Z) :=
      fun j => (hZ j).mono (Finset.union_subset_union_right
        (Finset.subset_biUnion_of_mem Z (Finset.mem_univ j)))
    obtain ⟨T, hTcard, hT⟩ :=
      ih hw2 (fun j x => relu (layer.eval (fun i => g i x) j)) (S ∪ Finset.univ.biUnion Z) hS₁
    refine ⟨T, ?_, fun j => hT j⟩
    have h1 : (Finset.univ.biUnion Z).card ≤ dMid * (S.card + 1) := by
      calc (Finset.univ.biUnion Z).card
          ≤ ∑ j : Fin dMid, (Z j).card := Finset.card_biUnion_le
        _ ≤ ∑ _j : Fin dMid, (S.card + 1) := Finset.sum_le_sum (fun j _ => hZcard j)
        _ = dMid * (S.card + 1) := by simp
    have h2 : (S ∪ Finset.univ.biUnion Z).card + 1 ≤ (m + 1) * (S.card + 1) := by
      have h3 := Finset.card_union_le S (Finset.univ.biUnion Z)
      have h4 : dMid * (S.card + 1) ≤ m * (S.card + 1) := Nat.mul_le_mul_right _ hw1
      nlinarith [h1, h3, h4]
    calc T.card + 1 ≤ (m + 1) ^ L * ((S ∪ Finset.univ.biUnion Z).card + 1) := hTcard
      _ ≤ (m + 1) ^ L * ((m + 1) * (S.card + 1)) := Nat.mul_le_mul_left _ h2
      _ = (m + 1) ^ (L + 1) * (S.card + 1) := by ring

/-- **Linear-region bound.** A scalar ReLU network with `L` hidden layers of width at most
`m` is continuous piecewise affine with at most `(m + 1) ^ L - 1` breakpoints, i.e. at most
`(m + 1) ^ L` affine pieces. -/
theorem DeepFNN.isCPWA_scalar {L : ℕ} (net : DeepFNN 1 1 L) {m : ℕ} (hw : net.maxWidth ≤ m) :
    ∃ T : Finset ℝ, T.card + 1 ≤ (m + 1) ^ L ∧
      IsCPWA (fun x => net.eval relu (fun _ => x) 0) T := by
  obtain ⟨T, hTcard, hT⟩ :=
    DeepFNN.isCPWA_eval_relu m net hw (fun _ x => x) ∅ (fun _ => isCPWA_id ∅)
  exact ⟨T, by simpa using hTcard, hT 0⟩

/-! ## Oscillation counting -/

/-- If each of `N` consecutive gaps of a monotone sequence contains a point of `S`, then
`S` has at least `N` points. -/
lemma card_ge_of_gaps_hit (S : Finset ℝ) (y : ℕ → ℝ) (hy : Monotone y) (N : ℕ)
    (hhit : ∀ i : ℕ, i < N → ∃ s : ℝ, s ∈ S ∧ y i < s ∧ s < y (i + 1)) : N ≤ S.card := by
  choose! σ hσ using hhit
  have hmono : ∀ i j : ℕ, i < j → j < N → σ i < σ j := by
    intro i j hij hj
    have h1 := (hσ i (by omega)).2.2
    have h2 := (hσ j hj).2.1
    have h3 : y (i + 1) ≤ y j := hy (by omega)
    linarith
  have hinj : Set.InjOn σ (Finset.range N : Set ℕ) := by
    intro i hi j hj hij
    have hi' : i < N := by simpa using hi
    have hj' : j < N := by simpa using hj
    rcases lt_trichotomy i j with h | h | h
    · exact absurd hij (hmono i j h hj').ne
    · exact h
    · exact absurd hij (hmono j i h hi').ne'
  calc N = (Finset.range N).card := (Finset.card_range N).symm
    _ ≤ S.card := Finset.card_le_card_of_injOn σ
        (fun i hi => Finset.mem_coe.mpr (hσ i (by simpa using hi)).1) hinj

/-- **Oscillations force breakpoints.** If a continuous piecewise-affine function is below
the level `v` at the even-indexed points and above `v` at the odd-indexed points of a
strictly increasing sequence, for `N` consecutive oscillations, then it has at least `N`
breakpoints. -/
theorem IsCPWA.card_ge_of_alternating {g : ℝ → ℝ} {S : Finset ℝ} (hg : IsCPWA g S)
    (x : ℕ → ℝ) (hx : StrictMono x) (N : ℕ) (v : ℝ)
    (hlo : ∀ i : ℕ, i ≤ N → g (x (2 * i)) < v)
    (hhi : ∀ i : ℕ, i < N → v < g (x (2 * i + 1))) : N ≤ S.card := by
  refine card_ge_of_gaps_hit S (fun i => x (2 * i))
    (fun i j hij => hx.monotone (by omega)) N (fun i hi => ?_)
  have e2 : 2 * (i + 1) = 2 * i + 2 := by ring
  rw [e2]
  by_contra hcon
  have hfree : ∀ s ∈ S, s ≤ x (2 * i) ∨ x (2 * i + 2) ≤ s := by
    intro s hs
    by_cases h : x (2 * i) < s
    · by_cases h' : s < x (2 * i + 2)
      · exact absurd ⟨s, hs, h, h'⟩ hcon
      · exact Or.inr (not_lt.mp h')
    · exact Or.inl (not_lt.mp h)
  have p01 : x (2 * i) < x (2 * i + 1) := hx (by omega)
  have p12 : x (2 * i + 1) < x (2 * i + 2) := hx (by omega)
  obtain ⟨c, d, hcd⟩ := hg _ _ (p01.trans p12) hfree
  have h0 := hcd (x (2 * i)) le_rfl (p01.trans p12).le
  have h1 := hcd (x (2 * i + 1)) p01.le p12.le
  have h2 := hcd (x (2 * i + 2)) (p01.trans p12).le le_rfl
  have a0 := hlo i hi.le
  have a1 := hhi i hi
  have a2 := hlo (i + 1) (by omega)
  rw [e2] at a2
  rw [h0] at a0
  rw [h1] at a1
  rw [h2] at a2
  rcases le_or_gt c 0 with hc | hc
  · have h := mul_nonneg (neg_nonneg.mpr hc) (sub_nonneg.mpr p01.le)
    nlinarith [h]
  · have h := mul_pos hc (sub_pos.mpr p12)
    nlinarith [h]

/-! ## The tent map and sawtooth networks -/

/-- The tent map `x ↦ 2 relu(x) - 4 relu(x - 1/2)`, equal to `2 x` on `[0, 1/2]` and to
`2 - 2 x` on `[1/2, 1]`. -/
noncomputable def tent (x : ℝ) : ℝ := 2 * relu x - 4 * relu (x - 1 / 2)

lemma tent_of_le_half {x : ℝ} (h0 : 0 ≤ x) (h1 : x ≤ 1 / 2) : tent x = 2 * x := by
  unfold tent
  rw [relu_of_nonneg h0, relu_of_nonpos (by linarith)]
  ring

lemma tent_of_ge_half {x : ℝ} (h1 : 1 / 2 ≤ x) : tent x = 2 - 2 * x := by
  have hx0 : (0 : ℝ) ≤ x := by linarith
  have hx1 : (0 : ℝ) ≤ x - 1 / 2 := by linarith
  unfold tent
  rw [relu_of_nonneg hx0, relu_of_nonneg hx1]
  ring

/-- The tent map preserves `[0, 1]`. -/
lemma tent_mem_unit {x : ℝ} (h0 : 0 ≤ x) (h1 : x ≤ 1) : 0 ≤ tent x ∧ tent x ≤ 1 := by
  rcases le_total x (1 / 2) with h | h
  · rw [tent_of_le_half h0 h]
    constructor <;> linarith
  · rw [tent_of_ge_half h]
    constructor <;> linarith

/-- Iterates of the tent map preserve `[0, 1]`. -/
lemma tent_iterate_mem_unit (n : ℕ) {x : ℝ} (h0 : 0 ≤ x) (h1 : x ≤ 1) :
    0 ≤ tent^[n] x ∧ tent^[n] x ≤ 1 := by
  induction n with
  | zero => exact ⟨h0, h1⟩
  | succ n ih =>
    rw [Function.iterate_succ_apply']
    exact tent_mem_unit ih.1 ih.2

private lemma two_pow_mul_half_pow (k : ℕ) : (2 : ℝ) ^ k * (1 / 2) ^ k = 1 := by
  rw [← mul_pow]
  norm_num

/-- **Sawtooth values on the dyadic grid.** The `k`-fold tent map takes the value `0` at
even multiples of `2 ^ (-k)` and `1` at odd multiples. -/
theorem tent_iterate_dyadic (k : ℕ) : ∀ j : ℕ, j ≤ 2 ^ k →
    tent^[k] ((j : ℝ) * (1 / 2) ^ k) = ((j % 2 : ℕ) : ℝ) := by
  induction k with
  | zero =>
    intro j hj
    have hj1 : j ≤ 1 := by simpa using hj
    interval_cases j <;> simp
  | succ k ih =>
    intro j hj
    have hk := two_pow_mul_half_pow k
    have hh : (0 : ℝ) ≤ (1 / 2) ^ k := by positivity
    have hpow : (2 : ℕ) ^ (k + 1) = 2 * 2 ^ k := by ring
    rw [Function.iterate_succ_apply]
    by_cases hjk : j ≤ 2 ^ k
    · have hjr : (j : ℝ) ≤ 2 ^ k := by exact_mod_cast hjk
      have hmul : (j : ℝ) * (1 / 2) ^ k ≤ 2 ^ k * (1 / 2) ^ k :=
        mul_le_mul_of_nonneg_right hjr hh
      have hle : (j : ℝ) * (1 / 2) ^ (k + 1) ≤ 1 / 2 := by
        rw [pow_succ]
        linarith
      have hx : tent ((j : ℝ) * (1 / 2) ^ (k + 1)) = (j : ℝ) * (1 / 2) ^ k := by
        rw [tent_of_le_half (by positivity) hle]
        ring
      rw [hx, ih j hjk]
    · have hjk' : 2 ^ k < j := not_le.mp hjk
      have hjr : (2 : ℝ) ^ k ≤ (j : ℝ) := by exact_mod_cast hjk'.le
      have hmul : (2 : ℝ) ^ k * (1 / 2) ^ k ≤ (j : ℝ) * (1 / 2) ^ k :=
        mul_le_mul_of_nonneg_right hjr hh
      have hge : 1 / 2 ≤ (j : ℝ) * (1 / 2) ^ (k + 1) := by
        rw [pow_succ]
        linarith
      have hj' : 2 ^ (k + 1) - j ≤ 2 ^ k := by omega
      have hcast : ((2 ^ (k + 1) - j : ℕ) : ℝ) = (2 : ℝ) ^ (k + 1) - (j : ℝ) := by
        rw [Nat.cast_sub hj]
        norm_num
      have hx : tent ((j : ℝ) * (1 / 2) ^ (k + 1)) =
          ((2 ^ (k + 1) - j : ℕ) : ℝ) * (1 / 2) ^ k := by
        rw [tent_of_ge_half hge, hcast]
        linear_combination (-2 : ℝ) * hk
      have hpar : (2 ^ (k + 1) - j) % 2 = j % 2 := by omega
      rw [hx, ih _ hj', hpar]

/-- Hidden-to-hidden layer of the sawtooth network: from the pair
`(relu y, relu (y - 1/2))` it computes the pre-activations `(tent y, tent y - 1/2)`. -/
noncomputable def tentHiddenLayer : AffineLayer 2 2 where
  weights := fun _ i => if i = 0 then 2 else -4
  biases := fun j => if j = 0 then 0 else -(1 / 2)

/-- Output layer of the sawtooth network: `(relu y, relu (y - 1/2)) ↦ tent y`. -/
noncomputable def tentOutLayer : AffineLayer 2 1 where
  weights := fun _ i => if i = 0 then 2 else -4
  biases := fun _ => 0

/-- Input layer of the sawtooth network: `x ↦ (x, x - 1/2)`. -/
noncomputable def tentInLayer : AffineLayer 1 2 where
  weights := fun _ _ => 1
  biases := fun j => if j = 0 then 0 else -(1 / 2)

lemma tentHiddenLayer_eval_zero (h : Fin 2 → ℝ) :
    tentHiddenLayer.eval h 0 = 2 * h 0 - 4 * h 1 := by
  simp [tentHiddenLayer, AffineLayer.eval, Fin.sum_univ_two]
  ring

lemma tentHiddenLayer_eval_one (h : Fin 2 → ℝ) :
    tentHiddenLayer.eval h 1 = 2 * h 0 - 4 * h 1 - 1 / 2 := by
  simp [tentHiddenLayer, AffineLayer.eval, Fin.sum_univ_two]
  ring

lemma tentOutLayer_eval (h : Fin 2 → ℝ) :
    tentOutLayer.eval h 0 = 2 * h 0 - 4 * h 1 := by
  simp [tentOutLayer, AffineLayer.eval, Fin.sum_univ_two]
  ring

lemma tentInLayer_eval_zero (x : ℝ) : tentInLayer.eval (fun _ => x) 0 = x := by
  simp [tentInLayer, AffineLayer.eval]

lemma tentInLayer_eval_one (x : ℝ) : tentInLayer.eval (fun _ => x) 1 = x - 1 / 2 := by
  simp [tentInLayer, AffineLayer.eval]
  ring

/-- The part of the sawtooth network after the first hidden layer. -/
noncomputable def tentTail : (k : ℕ) → DeepFNN 2 1 k
  | 0 => .affine tentOutLayer
  | k + 1 => .cons tentHiddenLayer (tentTail k)

lemma tentTail_eval (k : ℕ) : ∀ h : Fin 2 → ℝ,
    (tentTail k).eval relu h 0 = tent^[k] (2 * h 0 - 4 * h 1) := by
  induction k with
  | zero =>
    intro h
    change tentOutLayer.eval h 0 = 2 * h 0 - 4 * h 1
    exact tentOutLayer_eval h
  | succ k ih =>
    intro h
    calc (tentTail (k + 1)).eval relu h 0
        = (tentTail k).eval relu (fun j => relu (tentHiddenLayer.eval h j)) 0 := rfl
      _ = tent^[k] (2 * relu (tentHiddenLayer.eval h 0) -
            4 * relu (tentHiddenLayer.eval h 1)) := ih _
      _ = tent^[k] (tent (2 * h 0 - 4 * h 1)) := by
          rw [tentHiddenLayer_eval_zero, tentHiddenLayer_eval_one]
          rfl
      _ = tent^[k + 1] (2 * h 0 - 4 * h 1) := (Function.iterate_succ_apply tent k _).symm

lemma tentTail_maxWidth (k : ℕ) : (tentTail k).maxWidth ≤ 2 := by
  induction k with
  | zero => exact Nat.zero_le 2
  | succ k ih => exact max_le le_rfl ih

/-- The sawtooth network: `k + 1` hidden ReLU layers of width `2` computing the
`(k + 1)`-fold tent map. -/
noncomputable def sawtoothNet (k : ℕ) : DeepFNN 1 1 (k + 1) :=
  .cons tentInLayer (tentTail k)

/-- The sawtooth network realizes the iterated tent map exactly on all of `ℝ`. -/
theorem sawtoothNet_eval (k : ℕ) (x : ℝ) :
    (sawtoothNet k).eval relu (fun _ => x) 0 = tent^[k + 1] x := by
  calc (sawtoothNet k).eval relu (fun _ => x) 0
      = (tentTail k).eval relu (fun j => relu (tentInLayer.eval (fun _ => x) j)) 0 := rfl
    _ = tent^[k] (2 * relu (tentInLayer.eval (fun _ => x) 0) -
          4 * relu (tentInLayer.eval (fun _ => x) 1)) := tentTail_eval k _
    _ = tent^[k] (tent x) := by
        rw [tentInLayer_eval_zero, tentInLayer_eval_one]
        rfl
    _ = tent^[k + 1] x := (Function.iterate_succ_apply tent k x).symm

/-- The sawtooth network has width `2`. -/
theorem sawtoothNet_maxWidth (k : ℕ) : (sawtoothNet k).maxWidth ≤ 2 :=
  max_le le_rfl (tentTail_maxWidth k)

/-! ## Depth separation -/

/-- **Sawtooth lower bound.** Every continuous piecewise-affine function with fewer than
`2 ^ k` breakpoints differs from the `(k + 1)`-fold tent map by at least `1 / 2` somewhere
on `[0, 1]`. -/
theorem IsCPWA.sawtooth_error {g : ℝ → ℝ} {S : Finset ℝ} (hg : IsCPWA g S) (k : ℕ)
    (hS : S.card < 2 ^ k) :
    ∃ x : ℝ, 0 ≤ x ∧ x ≤ 1 ∧ 1 / 2 ≤ |tent^[k + 1] x - g x| := by
  by_contra hcon
  have hclose : ∀ x : ℝ, 0 ≤ x → x ≤ 1 → |tent^[k + 1] x - g x| < 1 / 2 := by
    intro x h0 h1
    by_contra h
    exact hcon ⟨x, h0, h1, not_lt.mp h⟩
  have hgrid : ∀ j : ℕ, j ≤ 2 ^ (k + 1) →
      0 ≤ (j : ℝ) * (1 / 2) ^ (k + 1) ∧ (j : ℝ) * (1 / 2) ^ (k + 1) ≤ 1 := by
    intro j hj
    have hjr : (j : ℝ) ≤ 2 ^ (k + 1) := by exact_mod_cast hj
    have hh : (0 : ℝ) ≤ (1 / 2) ^ (k + 1) := by positivity
    have hmul := mul_le_mul_of_nonneg_right hjr hh
    rw [two_pow_mul_half_pow] at hmul
    exact ⟨by positivity, hmul⟩
  have hpow : (2 : ℕ) ^ (k + 1) = 2 * 2 ^ k := by ring
  have hmono : StrictMono fun j : ℕ => (j : ℝ) * (1 / 2) ^ (k + 1) := by
    intro a b hab
    have hpos : (0 : ℝ) < (1 / 2) ^ (k + 1) := by positivity
    exact mul_lt_mul_of_pos_right (Nat.cast_lt.mpr hab) hpos
  have hN : 2 ^ k ≤ S.card := by
    refine hg.card_ge_of_alternating (fun j : ℕ => (j : ℝ) * (1 / 2) ^ (k + 1)) hmono
      (2 ^ k) (1 / 2) (fun i hi => ?_) (fun i hi => ?_)
    · have hj : 2 * i ≤ 2 ^ (k + 1) := by omega
      have hval := tent_iterate_dyadic (k + 1) (2 * i) hj
      have hmod : 2 * i % 2 = 0 := by omega
      rw [hmod] at hval
      have hc := hclose _ (hgrid _ hj).1 (hgrid _ hj).2
      rw [hval] at hc
      have := (abs_lt.mp hc).1
      change g ((2 * i : ℕ) * (1 / 2) ^ (k + 1)) < 1 / 2
      push_cast at this ⊢
      linarith
    · have hj : 2 * i + 1 ≤ 2 ^ (k + 1) := by omega
      have hval := tent_iterate_dyadic (k + 1) (2 * i + 1) hj
      have hmod : (2 * i + 1) % 2 = 1 := by omega
      rw [hmod] at hval
      have hc := hclose _ (hgrid _ hj).1 (hgrid _ hj).2
      rw [hval] at hc
      have := (abs_lt.mp hc).2
      change 1 / 2 < g ((2 * i + 1 : ℕ) * (1 / 2) ^ (k + 1))
      push_cast at this ⊢
      linarith
  omega

/-- **Exponentially many linear regions.** Every breakpoint set of the `(k + 1)`-fold tent
map has at least `2 ^ k` points. -/
theorem IsCPWA.sawtooth_card_ge {T : Finset ℝ} (k : ℕ) (hT : IsCPWA (tent^[k + 1]) T) :
    2 ^ k ≤ T.card := by
  by_contra hlt
  obtain ⟨x, _, _, hx⟩ := hT.sawtooth_error k (not_le.mp hlt)
  rw [sub_self, abs_zero] at hx
  norm_num at hx

/-- The sawtooth network with `k + 1` hidden layers of width `2` has between `2 ^ k` and
`3 ^ (k + 1) - 1` breakpoints: every breakpoint set has at least `2 ^ k` points, and some
breakpoint set has at most `3 ^ (k + 1) - 1` points. The number of linear regions of a ReLU
network can grow exponentially with depth, and no faster. -/
theorem sawtoothNet_linear_regions (k : ℕ) :
    (∀ T : Finset ℝ, IsCPWA (fun x => (sawtoothNet k).eval relu (fun _ => x) 0) T →
      2 ^ k ≤ T.card) ∧
    ∃ T : Finset ℝ, IsCPWA (fun x => (sawtoothNet k).eval relu (fun _ => x) 0) T ∧
      T.card + 1 ≤ 3 ^ (k + 1) := by
  have e : (fun x => (sawtoothNet k).eval relu (fun _ => x) 0) = tent^[k + 1] :=
    funext fun x => sawtoothNet_eval k x
  refine ⟨fun T hT => ?_, ?_⟩
  · rw [e] at hT
    exact hT.sawtooth_card_ge k
  · obtain ⟨T, hTcard, hT⟩ := (sawtoothNet k).isCPWA_scalar (sawtoothNet_maxWidth k)
    exact ⟨T, hT, hTcard⟩

/-- **Depth separation for ReLU networks (Telgarsky).** For all `k`, `L`, `m` with
`(m + 1) ^ L ≤ 2 ^ k`, there is a ReLU network with `k + 1` hidden layers of width `2`
computing the `(k + 1)`-fold tent map (the sawtooth network) such that every ReLU network
with `L` hidden layers of width at most `m` differs from it by at least `1 / 2` somewhere
on `[0, 1]`. -/
theorem relu_depth_separation (k L m : ℕ) (hsize : (m + 1) ^ L ≤ 2 ^ k) :
    ∃ deep : DeepFNN 1 1 (k + 1), deep.maxWidth ≤ 2 ∧
      (∀ x : ℝ, deep.eval relu (fun _ => x) 0 = tent^[k + 1] x) ∧
      ∀ net : DeepFNN 1 1 L, net.maxWidth ≤ m →
        ∃ x : ℝ, 0 ≤ x ∧ x ≤ 1 ∧
          1 / 2 ≤ |deep.eval relu (fun _ => x) 0 - net.eval relu (fun _ => x) 0| := by
  refine ⟨sawtoothNet k, sawtoothNet_maxWidth k, sawtoothNet_eval k, fun net hw => ?_⟩
  obtain ⟨T, hTcard, hT⟩ := net.isCPWA_scalar hw
  obtain ⟨x, h0, h1, hx⟩ := hT.sawtooth_error k (by omega)
  exact ⟨x, h0, h1, by rw [sawtoothNet_eval]; exact hx⟩

/-- A single-hidden-layer network viewed as a deep network has its own width. -/
lemma DeepFNN.maxWidth_ofSingleHiddenLayer {d m : ℕ} (net : SingleHiddenLayer d m) :
    (DeepFNN.ofSingleHiddenLayer net).maxWidth ≤ m :=
  max_le le_rfl (Nat.zero_le m)

/-- **Shallow networks need exponential width.** Every single-hidden-layer ReLU network of
width `m < 2 ^ k` differs from the depth-`(k + 1)`, width-`2` sawtooth network by at least
`1 / 2` somewhere on `[0, 1]`. -/
theorem relu_depth_separation_shallow (k m : ℕ) (hm : m < 2 ^ k)
    (net : SingleHiddenLayer 1 m) :
    ∃ x : ℝ, 0 ≤ x ∧ x ≤ 1 ∧
      1 / 2 ≤ |(sawtoothNet k).eval relu (fun _ => x) 0 - net.eval relu (fun _ => x)| := by
  obtain ⟨T, hTcard, hT⟩ :=
    (DeepFNN.ofSingleHiddenLayer net).isCPWA_scalar (DeepFNN.maxWidth_ofSingleHiddenLayer net)
  rw [pow_one] at hTcard
  obtain ⟨x, h0, h1, hx⟩ := hT.sawtooth_error k (by omega)
  refine ⟨x, h0, h1, ?_⟩
  rw [sawtoothNet_eval, ← DeepFNN.eval_ofSingleHiddenLayer]
  exact hx

/-! ## Depth separation in terms of the number of neurons -/

/-- The total number of hidden neurons of a deep network. -/
def DeepFNN.numNeurons {dIn dOut L : ℕ} : DeepFNN dIn dOut L → ℕ
  | .affine _ => 0
  | @DeepFNN.cons _ dMid _ _ _ rest => dMid + rest.numNeurons

/-- The width of a network is at most its number of hidden neurons. -/
lemma DeepFNN.maxWidth_le_numNeurons {dIn dOut L : ℕ} (net : DeepFNN dIn dOut L) :
    net.maxWidth ≤ net.numNeurons := by
  induction net with
  | affine layer => exact le_rfl
  | @cons dIn dMid dOut L layer rest ih =>
    change max dMid rest.maxWidth ≤ dMid + rest.numNeurons
    exact max_le (Nat.le_add_right _ _) (ih.trans (Nat.le_add_left _ _))

lemma tentTail_numNeurons (k : ℕ) : (tentTail k).numNeurons = 2 * k := by
  induction k with
  | zero => rfl
  | succ k ih =>
    change 2 + (tentTail k).numNeurons = 2 * (k + 1)
    rw [ih]
    ring

/-- The sawtooth network has `2 (k + 1)` hidden neurons. -/
theorem sawtoothNet_numNeurons (k : ℕ) : (sawtoothNet k).numNeurons = 2 * (k + 1) := by
  change 2 + (tentTail k).numNeurons = 2 * (k + 1)
  rw [tentTail_numNeurons]
  ring

/-- **Depth separation by neuron count (Telgarsky).** The sawtooth network has `k + 1`
hidden layers and `2 (k + 1)` hidden neurons, while every ReLU network with `L` hidden
layers and at most `N` hidden neurons, where `(N + 1) ^ L ≤ 2 ^ k`, differs from it by at
least `1 / 2` somewhere on `[0, 1]`. Networks of bounded depth `L` therefore need more
than `2 ^ (k / L) - 1` neurons. -/
theorem relu_depth_separation_neurons (k L N : ℕ) (hsize : (N + 1) ^ L ≤ 2 ^ k)
    (net : DeepFNN 1 1 L) (hN : net.numNeurons ≤ N) :
    ∃ x : ℝ, 0 ≤ x ∧ x ≤ 1 ∧
      1 / 2 ≤ |(sawtoothNet k).eval relu (fun _ => x) 0 - net.eval relu (fun _ => x) 0| := by
  obtain ⟨T, hTcard, hT⟩ := net.isCPWA_scalar (net.maxWidth_le_numNeurons.trans hN)
  obtain ⟨x, h0, h1, hx⟩ := hT.sawtooth_error k (by omega)
  exact ⟨x, h0, h1, by rw [sawtoothNet_eval]; exact hx⟩

/-! ## Width one is never enough -/

/-- `relu` is monotone. -/
lemma relu_monotone : Monotone relu :=
  fun _ _ h => max_le_max h le_rfl

/-- An affine image of a monotone-or-antitone function is monotone or antitone. -/
private lemma monotone_or_antitone_affine {f : ℝ → ℝ} (hf : Monotone f ∨ Antitone f)
    (w b : ℝ) :
    Monotone (fun x => w * f x + b) ∨ Antitone (fun x => w * f x + b) := by
  rcases le_total 0 w with hw | hw
  · rcases hf with hf | hf
    · refine Or.inl fun x y h => ?_
      change w * f x + b ≤ w * f y + b
      have := mul_le_mul_of_nonneg_left (hf h) hw
      linarith
    · refine Or.inr fun x y h => ?_
      change w * f y + b ≤ w * f x + b
      have := mul_le_mul_of_nonneg_left (hf h) hw
      linarith
  · rcases hf with hf | hf
    · refine Or.inr fun x y h => ?_
      change w * f y + b ≤ w * f x + b
      have := mul_le_mul_of_nonpos_left (hf h) hw
      linarith
    · refine Or.inl fun x y h => ?_
      change w * f x + b ≤ w * f y + b
      have := mul_le_mul_of_nonpos_left (hf h) hw
      linarith

/-- An affine combination of at most one monotone-or-antitone function is monotone or
antitone. -/
private lemma monotone_or_antitone_linearCombination {n : ℕ} (hn : n ≤ 1)
    {g : Fin n → ℝ → ℝ} (hg : ∀ i, Monotone (g i) ∨ Antitone (g i)) (w : Fin n → ℝ)
    (b : ℝ) :
    Monotone (fun x => (∑ i : Fin n, w i * g i x) + b) ∨
      Antitone (fun x => (∑ i : Fin n, w i * g i x) + b) := by
  rcases Nat.le_one_iff_eq_zero_or_eq_one.mp hn with h | h
  · subst h
    exact Or.inl fun x y _ => by simp
  · subst h
    have e : (fun x => (∑ i : Fin 1, w i * g i x) + b) = fun x => w 0 * g 0 x + b := by
      funext x
      rw [Fin.sum_univ_one]
    rw [e]
    exact monotone_or_antitone_affine (hg 0) (w 0) b

/-- **Width-one networks are monotone.** Every output of a ReLU network all of whose
layers (including the input) have width at most `1` is a monotone or antitone function of
any monotone-or-antitone input signal, whatever the depth. -/
theorem DeepFNN.monotone_or_antitone_of_width_one {dIn dOut L : ℕ}
    (net : DeepFNN dIn dOut L) :
    dIn ≤ 1 → net.maxWidth ≤ 1 → ∀ g : Fin dIn → ℝ → ℝ,
      (∀ i, Monotone (g i) ∨ Antitone (g i)) →
        ∀ j, Monotone (fun x => net.eval relu (fun i => g i x) j) ∨
          Antitone (fun x => net.eval relu (fun i => g i x) j) := by
  induction net with
  | affine layer =>
    intro hd _ g hg j
    exact monotone_or_antitone_linearCombination hd hg (layer.weights j) (layer.biases j)
  | @cons dIn dMid dOut L layer rest ih =>
    intro hd hw g hg j
    have hw' : max dMid rest.maxWidth ≤ 1 := hw
    have hw1 : dMid ≤ 1 := le_trans (le_max_left _ _) hw'
    have hw2 : rest.maxWidth ≤ 1 := le_trans (le_max_right _ _) hw'
    have hhid : ∀ r : Fin dMid,
        Monotone (fun x => relu (layer.eval (fun i => g i x) r)) ∨
          Antitone (fun x => relu (layer.eval (fun i => g i x) r)) := by
      intro r
      rcases monotone_or_antitone_linearCombination hd hg (layer.weights r)
        (layer.biases r) with h | h
      · exact Or.inl (relu_monotone.comp h)
      · exact Or.inr (relu_monotone.comp_antitone h)
    exact ih hw1 hw2 (fun r x => relu (layer.eval (fun i => g i x) r)) hhid j

/-- **Width one is never universal.** A scalar ReLU network of width `1`, of any depth,
differs from the tent map by at least `1 / 2` somewhere on `[0, 1]`; by contrast the tent
map itself is a width-`2` network with one hidden layer. -/
theorem relu_width_one_not_universal {L : ℕ} (net : DeepFNN 1 1 L)
    (hw : net.maxWidth ≤ 1) :
    ∃ x : ℝ, 0 ≤ x ∧ x ≤ 1 ∧ 1 / 2 ≤ |tent x - net.eval relu (fun _ => x) 0| := by
  by_contra hcon
  have hclose : ∀ x : ℝ, 0 ≤ x → x ≤ 1 → |tent x - net.eval relu (fun _ => x) 0| < 1 / 2 := by
    intro x h0 h1
    by_contra h
    exact hcon ⟨x, h0, h1, not_lt.mp h⟩
  have t0 : tent 0 = 0 := by
    rw [tent_of_le_half le_rfl (by norm_num)]
    ring
  have t1 : tent (1 / 2) = 1 := by
    rw [tent_of_le_half (by norm_num) le_rfl]
    ring
  have t2 : tent 1 = 0 := by
    rw [tent_of_ge_half (by norm_num)]
    ring
  have c0 := abs_lt.mp (hclose 0 le_rfl zero_le_one)
  have c1 := abs_lt.mp (hclose (1 / 2) (by norm_num) (by norm_num))
  have c2 := abs_lt.mp (hclose 1 zero_le_one le_rfl)
  rw [t0] at c0
  rw [t1] at c1
  rw [t2] at c2
  rcases net.monotone_or_antitone_of_width_one le_rfl hw (fun _ x => x)
    (fun _ => Or.inl fun _ _ h => h) 0 with hmono | hanti
  · have h := hmono (show (1 / 2 : ℝ) ≤ 1 by norm_num)
    have h' : net.eval relu (fun _ => (1 / 2 : ℝ)) 0 ≤ net.eval relu (fun _ => (1 : ℝ)) 0 := h
    linarith [c1.2, c2.1]
  · have h := hanti (show (0 : ℝ) ≤ 1 / 2 by norm_num)
    have h' : net.eval relu (fun _ => (1 / 2 : ℝ)) 0 ≤ net.eval relu (fun _ => (0 : ℝ)) 0 := h
    linarith [c0.1, c1.2]

end FNN
end RigorousNN
