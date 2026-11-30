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
2. **Linear-region bound** (`Layer.isCPWA_eval_relu`, `Layer.isCPWA_scalar`): a scalar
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
6. **Minimum width** (`Layer.monotone_or_antitone_of_dimLE_one`,
   `relu_width_one_not_universal`): ReLU networks of width `1` compute monotone or antitone
   functions at every depth, so they cannot approximate the tent map within `1 / 2`.
-/

open scoped BigOperators

namespace RigorousNN
namespace FNN

open RigorousNN.NN
open scoped RigorousNN.NN.Layer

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

/-! ## Linear-region bound for arbitrary ReLU architectures -/

end FNN

namespace NN.Layer

open RigorousNN.FNN

/-- The factor by which a layer can multiply the number of affine pieces: `a + 1` for a
ReLU layer of width `a`, multiplicative under sequential composition, `r₁ + r₂ - 1` under
parallel composition and concatenation, and unchanged by skip connections. -/
def regionFactor : {a b : ℕ} → Layer a b → ℕ
  | _, _, .dense _ _ => 1
  | a, _, .act _ => a + 1
  | _, _, .softmax => 1
  | _, _, .layerNorm _ _ _ => 1
  | _, _, .rmsNorm _ _ => 1
  | _, _, .glu _ => 1
  | _, _, .maxPool => 1
  | _, _, .identity => 1
  | _, _, .seq l₁ l₂ => l₁.regionFactor * l₂.regionFactor
  | _, _, .par l₁ l₂ => l₁.regionFactor + l₂.regionFactor - 1
  | _, _, .concat l₁ l₂ => l₁.regionFactor + l₂.regionFactor - 1
  | _, _, .residual l => l.regionFactor

lemma regionFactor_pos {a b : ℕ} (l : Layer a b) : 1 ≤ l.regionFactor := by
  induction l with
  | dense W bias => exact le_rfl
  | act σ => exact Nat.le_add_left 1 _
  | softmax => exact le_rfl
  | layerNorm γ β ε => exact le_rfl
  | rmsNorm γ ε => exact le_rfl
  | glu σ => exact le_rfl
  | maxPool => exact le_rfl
  | identity => exact le_rfl
  | seq l₁ l₂ ih₁ ih₂ => exact Nat.mul_le_mul ih₁ ih₂
  | par l₁ l₂ ih₁ ih₂ =>
    change 1 ≤ l₁.regionFactor + l₂.regionFactor - 1
    omega
  | concat l₁ l₂ ih₁ ih₂ =>
    change 1 ≤ l₁.regionFactor + l₂.regionFactor - 1
    omega
  | residual l ih => exact ih

private lemma card_union_bound {S T₁ T₂ : Finset ℝ} {r₁ r₂ : ℕ} (hr₁ : 1 ≤ r₁)
    (h₁ : S ⊆ T₁) (h₂ : S ⊆ T₂) (hc₁ : T₁.card + 1 ≤ r₁ * (S.card + 1))
    (hc₂ : T₂.card + 1 ≤ r₂ * (S.card + 1)) :
    (T₁ ∪ T₂).card + 1 ≤ (r₁ + r₂ - 1) * (S.card + 1) := by
  obtain ⟨p, rfl⟩ : ∃ p, r₁ = p + 1 := ⟨r₁ - 1, by omega⟩
  have hui := Finset.card_union_add_card_inter T₁ T₂
  have hS : S.card ≤ (T₁ ∩ T₂).card := Finset.card_le_card (Finset.subset_inter h₁ h₂)
  have e0 : p + 1 + r₂ - 1 = p + r₂ := by omega
  have e1 : (p + 1) * (S.card + 1) = p * (S.card + 1) + (S.card + 1) := by ring
  have e2 : (p + r₂) * (S.card + 1) = p * (S.card + 1) + r₂ * (S.card + 1) := by ring
  rw [e0, e2]
  rw [e1] at hc₁
  omega

/-- **Breakpoint bound for arbitrary ReLU architectures.** Feeding continuous
piecewise-affine functions with breakpoint set `S` into a ReLU layer produces continuous
piecewise-affine outputs with a common breakpoint set `T ⊇ S` satisfying
`|T| + 1 ≤ regionFactor · (|S| + 1)`. -/
theorem isCPWA_eval_relu {a b : ℕ} (l : Layer a b) (h : l.IsReLU) :
    ∀ (g : Fin a → ℝ → ℝ) (S : Finset ℝ), (∀ i, IsCPWA (g i) S) →
      ∃ T : Finset ℝ, S ⊆ T ∧ T.card + 1 ≤ l.regionFactor * (S.card + 1) ∧
        ∀ j, IsCPWA (fun x => l.eval (fun i => g i x) j) T := by
  induction l with
  | dense W bias =>
    intro g S hg
    exact ⟨S, Finset.Subset.refl S, by simp [regionFactor],
      fun j => IsCPWA.linearCombination hg (W j) (bias j)⟩
  | @act a σ =>
    intro g S hg
    have hσ : σ = NN.relu := h
    subst hσ
    choose Z hZcard hZ using fun j => (hg j).relu_comp
    refine ⟨S ∪ Finset.univ.biUnion Z, Finset.subset_union_left, ?_, fun j => ?_⟩
    · have h1 : (Finset.univ.biUnion Z).card ≤ a * (S.card + 1) := by
        calc (Finset.univ.biUnion Z).card
            ≤ ∑ j : Fin a, (Z j).card := Finset.card_biUnion_le
          _ ≤ ∑ _j : Fin a, (S.card + 1) := Finset.sum_le_sum (fun j _ => hZcard j)
          _ = a * (S.card + 1) := by simp
      have h3 := Finset.card_union_le S (Finset.univ.biUnion Z)
      change (S ∪ Finset.univ.biUnion Z).card + 1 ≤ (a + 1) * (S.card + 1)
      nlinarith [h1, h3]
    · exact (hZ j).mono (Finset.union_subset_union_right
        (Finset.subset_biUnion_of_mem Z (Finset.mem_univ j)))
  | softmax => exact absurd h id
  | layerNorm γ β ε => exact absurd h id
  | rmsNorm γ ε => exact absurd h id
  | glu σ => exact absurd h id
  | maxPool => exact absurd h id
  | identity =>
    intro g S hg
    exact ⟨S, Finset.Subset.refl S, by simp [regionFactor], hg⟩
  | seq l₁ l₂ ih₁ ih₂ =>
    intro g S hg
    obtain ⟨T₁, hST₁, hcard₁, hT₁⟩ := ih₁ h.1 g S hg
    obtain ⟨T₂, hT₁T₂, hcard₂, hT₂⟩ := ih₂ h.2 (fun j x => l₁.eval (fun i => g i x) j) T₁ hT₁
    refine ⟨T₂, hST₁.trans hT₁T₂, ?_, hT₂⟩
    calc T₂.card + 1 ≤ l₂.regionFactor * (T₁.card + 1) := hcard₂
      _ ≤ l₂.regionFactor * (l₁.regionFactor * (S.card + 1)) := Nat.mul_le_mul_left _ hcard₁
      _ = (l₁ ⨟ l₂).regionFactor * (S.card + 1) := by
          change _ = l₁.regionFactor * l₂.regionFactor * (S.card + 1)
          ring
  | @par a b c d l₁ l₂ ih₁ ih₂ =>
    intro g S hg
    obtain ⟨T₁, hST₁, hcard₁, hT₁⟩ :=
      ih₁ h.1 (fun i => g (Fin.castAdd c i)) S (fun i => hg _)
    obtain ⟨T₂, hST₂, hcard₂, hT₂⟩ :=
      ih₂ h.2 (fun i => g (Fin.natAdd a i)) S (fun i => hg _)
    refine ⟨T₁ ∪ T₂, hST₁.trans Finset.subset_union_left,
      card_union_bound (regionFactor_pos l₁) hST₁ hST₂ hcard₁ hcard₂, fun j => ?_⟩
    induction j using Fin.addCases with
    | left i =>
      have hi : (fun x => (par l₁ l₂).eval (fun i => g i x) (Fin.castAdd d i)) =
          fun x => l₁.eval (fun i => g (Fin.castAdd c i) x) i := by
        funext x
        rw [eval_par, Fin.append_left]
      rw [hi]
      exact (hT₁ i).mono Finset.subset_union_left
    | right i =>
      have hi : (fun x => (par l₁ l₂).eval (fun i => g i x) (Fin.natAdd b i)) =
          fun x => l₂.eval (fun i => g (Fin.natAdd a i) x) i := by
        funext x
        rw [eval_par, Fin.append_right]
      rw [hi]
      exact (hT₂ i).mono Finset.subset_union_right
  | @concat a b c l₁ l₂ ih₁ ih₂ =>
    intro g S hg
    obtain ⟨T₁, hST₁, hcard₁, hT₁⟩ := ih₁ h.1 g S hg
    obtain ⟨T₂, hST₂, hcard₂, hT₂⟩ := ih₂ h.2 g S hg
    refine ⟨T₁ ∪ T₂, hST₁.trans Finset.subset_union_left,
      card_union_bound (regionFactor_pos l₁) hST₁ hST₂ hcard₁ hcard₂, fun j => ?_⟩
    induction j using Fin.addCases with
    | left i =>
      have hi : (fun x => (concat l₁ l₂).eval (fun i => g i x) (Fin.castAdd c i)) =
          fun x => l₁.eval (fun i => g i x) i := by
        funext x
        rw [eval_concat, Fin.append_left]
      rw [hi]
      exact (hT₁ i).mono Finset.subset_union_left
    | right i =>
      have hi : (fun x => (concat l₁ l₂).eval (fun i => g i x) (Fin.natAdd b i)) =
          fun x => l₂.eval (fun i => g i x) i := by
        funext x
        rw [eval_concat, Fin.append_right]
      rw [hi]
      exact (hT₂ i).mono Finset.subset_union_right
  | residual l ih =>
    intro g S hg
    obtain ⟨T, hST, hcard, hT⟩ := ih h g S hg
    refine ⟨T, hST, hcard, fun j => ?_⟩
    intro p q hpq hTq
    obtain ⟨c₁, d₁, h₁⟩ := ((hg j).mono hST) p q hpq hTq
    obtain ⟨c₂, d₂, h₂⟩ := hT j p q hpq hTq
    refine ⟨c₁ + c₂, d₁ + d₂, fun x hpx hxq => ?_⟩
    have e₁ : g j x = c₁ * x + d₁ := h₁ x hpx hxq
    have e₂ : l.eval (fun i => g i x) j = c₂ * x + d₂ := h₂ x hpx hxq
    change g j x + l.eval (fun i => g i x) j = _
    rw [e₁, e₂]
    ring

/-- **Linear-region bound for arbitrary ReLU architectures.** A scalar ReLU layer is
continuous piecewise affine with at most `regionFactor - 1` breakpoints, i.e. at most
`regionFactor` affine pieces. -/
theorem isCPWA_scalar_regionFactor (l : Layer 1 1) (h : l.IsReLU) :
    ∃ T : Finset ℝ, T.card + 1 ≤ l.regionFactor ∧
      IsCPWA (fun x => l.eval (fun _ => x) 0) T := by
  obtain ⟨T, _, hcard, hT⟩ := l.isCPWA_eval_relu h (fun _ x => x) ∅ (fun _ => isCPWA_id ∅)
  exact ⟨T, by simpa using hcard, hT 0⟩

private lemma pow_add_pow_le (a b : ℕ) :
    ∀ D : ℕ, (a + 1) ^ D + (b + 1) ^ D ≤ (a + b + 1) ^ D + 1
  | 0 => by simp
  | D + 1 => by
    have ih := pow_add_pow_le a b D
    have hP : 1 ≤ (a + 1) ^ D := Nat.one_le_pow _ _ (Nat.succ_pos a)
    have hQ : 1 ≤ (b + 1) ^ D := Nat.one_le_pow _ _ (Nat.succ_pos b)
    have h1 := Nat.mul_le_mul_left (a + b + 1) ih
    have h2 := Nat.mul_le_mul_left b hP
    have h3 := Nat.mul_le_mul_left a hQ
    rw [pow_succ, pow_succ, pow_succ]
    nlinarith [h1, h2, h3]

private lemma branch_bound {r₁ r₂ w₁ w₂ d₁ d₂ : ℕ} (h₁ : r₁ ≤ (w₁ + 1) ^ d₁)
    (h₂ : r₂ ≤ (w₂ + 1) ^ d₂) : r₁ + r₂ - 1 ≤ (w₁ + w₂ + 1) ^ max d₁ d₂ := by
  have e₁ : (w₁ + 1) ^ d₁ ≤ (w₁ + 1) ^ max d₁ d₂ :=
    Nat.pow_le_pow_right (Nat.succ_pos _) (le_max_left _ _)
  have e₂ : (w₂ + 1) ^ d₂ ≤ (w₂ + 1) ^ max d₁ d₂ :=
    Nat.pow_le_pow_right (Nat.succ_pos _) (le_max_right _ _)
  have h := pow_add_pow_le w₁ w₂ (max d₁ d₂)
  omega

/-- The region factor of a layer is at most `(width + 1) ^ depth`. -/
theorem regionFactor_le_pow {a b : ℕ} (l : Layer a b) :
    l.regionFactor ≤ (l.width + 1) ^ l.depth := by
  induction l with
  | dense W bias => exact le_rfl
  | act σ => exact le_of_eq (pow_one _).symm
  | softmax => exact le_of_eq (by simp [regionFactor, width, depth])
  | layerNorm γ β ε => exact le_of_eq (by simp [regionFactor, width, depth])
  | rmsNorm γ ε => exact le_of_eq (by simp [regionFactor, width, depth])
  | glu σ =>
    simp only [regionFactor, width, depth, pow_one]
    exact Nat.le_add_left 1 _
  | maxPool =>
    simp only [regionFactor, width, depth, pow_one]
    exact Nat.le_add_left 1 _
  | identity => exact le_rfl
  | seq l₁ l₂ ih₁ ih₂ =>
    change l₁.regionFactor * l₂.regionFactor ≤
      (max l₁.width l₂.width + 1) ^ (l₁.depth + l₂.depth)
    rw [pow_add]
    exact Nat.mul_le_mul
      (ih₁.trans (Nat.pow_le_pow_left (by omega) _))
      (ih₂.trans (Nat.pow_le_pow_left (by omega) _))
  | par l₁ l₂ ih₁ ih₂ => exact branch_bound ih₁ ih₂
  | concat l₁ l₂ ih₁ ih₂ => exact branch_bound ih₁ ih₂
  | residual l ih => exact ih

/-- **Linear-region bound.** A scalar ReLU layer of nonlinear depth at most `L` and width at
most `m` — with any pattern of parallel towers, concatenations and skip connections — is
continuous piecewise affine with at most `(m + 1) ^ L - 1` breakpoints, i.e. at most
`(m + 1) ^ L` affine pieces. -/
theorem isCPWA_scalar (l : Layer 1 1) (h : l.IsReLU) {L m : ℕ} (hd : l.depth ≤ L)
    (hw : l.width ≤ m) :
    ∃ T : Finset ℝ, T.card + 1 ≤ (m + 1) ^ L ∧
      IsCPWA (fun x => l.eval (fun _ => x) 0) T := by
  obtain ⟨T, hcard, hT⟩ := l.isCPWA_scalar_regionFactor h
  refine ⟨T, ?_, hT⟩
  calc T.card + 1 ≤ l.regionFactor := hcard
    _ ≤ (l.width + 1) ^ l.depth := l.regionFactor_le_pow
    _ ≤ (m + 1) ^ l.depth := Nat.pow_le_pow_left (by omega) _
    _ ≤ (m + 1) ^ L := Nat.pow_le_pow_right (Nat.succ_pos m) hd

end NN.Layer

namespace FNN

open RigorousNN.NN
open scoped RigorousNN.NN.Layer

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
noncomputable def tentHiddenLayer : Layer 2 2 :=
  .dense (fun _ i => if i = 0 then 2 else -4) (fun j => if j = 0 then 0 else -(1 / 2))

/-- Output layer of the sawtooth network: `(relu y, relu (y - 1/2)) ↦ tent y`. -/
noncomputable def tentOutLayer : Layer 2 1 :=
  .dense (fun _ i => if i = 0 then 2 else -4) (fun _ => 0)

/-- Input layer of the sawtooth network: `x ↦ (x, x - 1/2)`. -/
noncomputable def tentInLayer : Layer 1 2 :=
  .dense (fun _ _ => 1) (fun j => if j = 0 then 0 else -(1 / 2))

lemma tentHiddenLayer_eval_zero (h : Fin 2 → ℝ) :
    tentHiddenLayer.eval h 0 = 2 * h 0 - 4 * h 1 := by
  simp [tentHiddenLayer, Fin.sum_univ_two]
  ring

lemma tentHiddenLayer_eval_one (h : Fin 2 → ℝ) :
    tentHiddenLayer.eval h 1 = 2 * h 0 - 4 * h 1 - 1 / 2 := by
  simp [tentHiddenLayer, Fin.sum_univ_two]
  ring

lemma tentOutLayer_eval (h : Fin 2 → ℝ) :
    tentOutLayer.eval h 0 = 2 * h 0 - 4 * h 1 := by
  simp [tentOutLayer, Fin.sum_univ_two]
  ring

lemma tentInLayer_eval_zero (x : ℝ) : tentInLayer.eval (fun _ => x) 0 = x := by
  simp [tentInLayer]

lemma tentInLayer_eval_one (x : ℝ) : tentInLayer.eval (fun _ => x) 1 = x - 1 / 2 := by
  simp [tentInLayer]
  ring

/-- The part of the sawtooth network after the first hidden layer. -/
noncomputable def tentTail : ℕ → Layer 2 1
  | 0 => tentOutLayer
  | k + 1 => tentHiddenLayer ⨟ Layer.relu ⨟ tentTail k

lemma tentTail_eval (k : ℕ) : ∀ h : Fin 2 → ℝ,
    (tentTail k).eval h 0 = tent^[k] (2 * h 0 - 4 * h 1) := by
  induction k with
  | zero =>
    intro h
    change tentOutLayer.eval h 0 = 2 * h 0 - 4 * h 1
    exact tentOutLayer_eval h
  | succ k ih =>
    intro h
    calc (tentTail (k + 1)).eval h 0
        = (tentTail k).eval (fun j => relu (tentHiddenLayer.eval h j)) 0 := rfl
      _ = tent^[k] (2 * relu (tentHiddenLayer.eval h 0) -
            4 * relu (tentHiddenLayer.eval h 1)) := ih _
      _ = tent^[k] (tent (2 * h 0 - 4 * h 1)) := by
          rw [tentHiddenLayer_eval_zero, tentHiddenLayer_eval_one]
          rfl
      _ = tent^[k + 1] (2 * h 0 - 4 * h 1) := (Function.iterate_succ_apply tent k _).symm

lemma tentTail_isReLUMLP (k : ℕ) : (tentTail k).IsReLUMLP := by
  induction k with
  | zero => exact trivial
  | succ k ih => exact ⟨⟨trivial, rfl⟩, ih⟩

lemma tentTail_depth (k : ℕ) : (tentTail k).depth = k := by
  induction k with
  | zero => rfl
  | succ k ih =>
    change (0 + 1) + (tentTail k).depth = k + 1
    rw [ih]
    omega

lemma tentTail_width (k : ℕ) : (tentTail k).width ≤ 2 := by
  induction k with
  | zero => exact Nat.zero_le 2
  | succ k ih =>
    change max (max 0 2) (tentTail k).width ≤ 2
    omega

/-- The sawtooth network: `k + 1` hidden ReLU layers of width `2` computing the
`(k + 1)`-fold tent map. -/
noncomputable def sawtoothNet (k : ℕ) : Layer 1 1 :=
  tentInLayer ⨟ Layer.relu ⨟ tentTail k

/-- The sawtooth network realizes the iterated tent map exactly on all of `ℝ`. -/
theorem sawtoothNet_eval (k : ℕ) (x : ℝ) :
    (sawtoothNet k).eval (fun _ => x) 0 = tent^[k + 1] x := by
  calc (sawtoothNet k).eval (fun _ => x) 0
      = (tentTail k).eval (fun j => relu (tentInLayer.eval (fun _ => x) j)) 0 := rfl
    _ = tent^[k] (2 * relu (tentInLayer.eval (fun _ => x) 0) -
          4 * relu (tentInLayer.eval (fun _ => x) 1)) := tentTail_eval k _
    _ = tent^[k] (tent x) := by
        rw [tentInLayer_eval_zero, tentInLayer_eval_one]
        rfl
    _ = tent^[k + 1] x := (Function.iterate_succ_apply tent k x).symm

/-- The sawtooth network is a ReLU multilayer perceptron. -/
theorem sawtoothNet_isReLUMLP (k : ℕ) : (sawtoothNet k).IsReLUMLP :=
  ⟨⟨trivial, rfl⟩, tentTail_isReLUMLP k⟩

/-- The sawtooth network has `k + 1` hidden layers. -/
theorem sawtoothNet_depth (k : ℕ) : (sawtoothNet k).depth = k + 1 := by
  change (0 + 1) + (tentTail k).depth = k + 1
  rw [tentTail_depth]
  omega

/-- The sawtooth network has width `2`. -/
theorem sawtoothNet_width (k : ℕ) : (sawtoothNet k).width ≤ 2 := by
  have h := tentTail_width k
  change max (max 0 2) (tentTail k).width ≤ 2
  omega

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
    (∀ T : Finset ℝ, IsCPWA (fun x => (sawtoothNet k).eval (fun _ => x) 0) T →
      2 ^ k ≤ T.card) ∧
    ∃ T : Finset ℝ, IsCPWA (fun x => (sawtoothNet k).eval (fun _ => x) 0) T ∧
      T.card + 1 ≤ 3 ^ (k + 1) := by
  have e : (fun x => (sawtoothNet k).eval (fun _ => x) 0) = tent^[k + 1] :=
    funext fun x => sawtoothNet_eval k x
  refine ⟨fun T hT => ?_, ?_⟩
  · rw [e] at hT
    exact hT.sawtooth_card_ge k
  · obtain ⟨T, hTcard, hT⟩ := (sawtoothNet k).isCPWA_scalar (sawtoothNet_isReLUMLP k).isReLU
      (sawtoothNet_depth k).le (sawtoothNet_width k)
    exact ⟨T, hT, hTcard⟩

/-- **Depth separation for ReLU networks (Telgarsky).** For all `k`, `L`, `m` with
`(m + 1) ^ L ≤ 2 ^ k`, there is a ReLU multilayer perceptron with `k + 1` hidden layers of
width `2` computing the `(k + 1)`-fold tent map (the sawtooth network) such that every ReLU
layer of nonlinear depth at most `L` and width at most `m` — with or without skip
connections, concatenations and parallel towers — differs from it by at least `1 / 2`
somewhere on `[0, 1]`. -/
theorem relu_depth_separation (k L m : ℕ) (hsize : (m + 1) ^ L ≤ 2 ^ k) :
    ∃ deep : Layer 1 1, deep.IsReLUMLP ∧ deep.depth = k + 1 ∧ deep.width ≤ 2 ∧
      (∀ x : ℝ, deep.eval (fun _ => x) 0 = tent^[k + 1] x) ∧
      ∀ net : Layer 1 1, net.IsReLU → net.depth ≤ L → net.width ≤ m →
        ∃ x : ℝ, 0 ≤ x ∧ x ≤ 1 ∧
          1 / 2 ≤ |deep.eval (fun _ => x) 0 - net.eval (fun _ => x) 0| := by
  refine ⟨sawtoothNet k, sawtoothNet_isReLUMLP k, sawtoothNet_depth k, sawtoothNet_width k,
    sawtoothNet_eval k, fun net hrelu hd hw => ?_⟩
  obtain ⟨T, hTcard, hT⟩ := net.isCPWA_scalar hrelu hd hw
  obtain ⟨x, h0, h1, hx⟩ := hT.sawtooth_error k (by omega)
  exact ⟨x, h0, h1, by rw [sawtoothNet_eval]; exact hx⟩

/-- **Depth separation by region factor.** Every scalar ReLU layer whose region factor is
at most `2 ^ k` misses the sawtooth `tent^[k + 1]` by at least `1 / 2` somewhere on
`[0, 1]`. -/
theorem relu_sawtooth_error (k : ℕ) (net : Layer 1 1) (h : net.IsReLU)
    (hsize : net.regionFactor ≤ 2 ^ k) :
    ∃ x : ℝ, 0 ≤ x ∧ x ≤ 1 ∧ 1 / 2 ≤ |tent^[k + 1] x - net.eval (fun _ => x) 0| := by
  obtain ⟨T, hcard, hT⟩ := net.isCPWA_scalar_regionFactor h
  exact hT.sawtooth_error k (by omega)

/-- **Shallow networks need exponential width.** Every single-hidden-layer ReLU network of
width `m < 2 ^ k` differs from the depth-`(k + 1)`, width-`2` sawtooth network by at least
`1 / 2` somewhere on `[0, 1]`. -/
theorem relu_depth_separation_shallow (k m : ℕ) (hm : m < 2 ^ k)
    (W : Fin m → Fin 1 → ℝ) (b c : Fin m → ℝ) :
    ∃ x : ℝ, 0 ≤ x ∧ x ≤ 1 ∧
      1 / 2 ≤ |(sawtoothNet k).eval (fun _ => x) 0 -
        (Layer.shallowScalar relu W b c).eval (fun _ => x) 0| := by
  obtain ⟨T, hTcard, hT⟩ :=
    (Layer.shallowScalar relu W b c).isCPWA_scalar (Layer.shallowScalar_isReLUMLP W b c).isReLU
      (Layer.shallowScalar_depth relu W b c).le (Layer.shallowScalar_width relu W b c).le
  rw [pow_one] at hTcard
  obtain ⟨x, h0, h1, hx⟩ := hT.sawtooth_error k (by omega)
  refine ⟨x, h0, h1, ?_⟩
  rw [sawtoothNet_eval]
  exact hx

/-! ## Depth separation in terms of the number of neurons -/

lemma tentTail_numNeurons (k : ℕ) : (tentTail k).numNeurons = 2 * k := by
  induction k with
  | zero => rfl
  | succ k ih =>
    change (0 + 2) + (tentTail k).numNeurons = 2 * (k + 1)
    rw [ih]
    ring

/-- The sawtooth network has `2 (k + 1)` hidden neurons. -/
theorem sawtoothNet_numNeurons (k : ℕ) : (sawtoothNet k).numNeurons = 2 * (k + 1) := by
  change (0 + 2) + (tentTail k).numNeurons = 2 * (k + 1)
  rw [tentTail_numNeurons]
  ring

/-- **Depth separation by neuron count (Telgarsky).** The sawtooth network has `k + 1`
hidden layers and `2 (k + 1)` hidden neurons, while every ReLU layer of nonlinear depth at
most `L` with at most `N` hidden neurons, where `(N + 1) ^ L ≤ 2 ^ k`, differs from it by
at least `1 / 2` somewhere on `[0, 1]`. Networks of bounded depth `L` therefore need more
than `2 ^ (k / L) - 1` neurons. -/
theorem relu_depth_separation_neurons (k L N : ℕ) (hsize : (N + 1) ^ L ≤ 2 ^ k)
    (net : Layer 1 1) (hrelu : net.IsReLU) (hd : net.depth ≤ L) (hN : net.numNeurons ≤ N) :
    ∃ x : ℝ, 0 ≤ x ∧ x ≤ 1 ∧
      1 / 2 ≤ |(sawtoothNet k).eval (fun _ => x) 0 - net.eval (fun _ => x) 0| := by
  obtain ⟨T, hTcard, hT⟩ := net.isCPWA_scalar hrelu hd (net.width_le_numNeurons.trans hN)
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
lemma monotone_or_antitone_linearCombination {n : ℕ} (hn : n ≤ 1)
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

end FNN

namespace NN.Layer

open RigorousNN.FNN

/-- Every signal inside the layer — its input, its output and all intermediate ones — has
dimension at most `n`. -/
def DimLE (n : ℕ) : {a b : ℕ} → Layer a b → Prop
  | a, b, .dense _ _ => a ≤ n ∧ b ≤ n
  | a, _, .act _ => a ≤ n
  | a, _, .softmax => a ≤ n
  | a, _, .layerNorm _ _ _ => a ≤ n
  | a, _, .rmsNorm _ _ => a ≤ n
  | _, _, @Layer.glu a _ => a + a ≤ n ∧ a ≤ n
  | _, _, @Layer.maxPool a k => a * (k + 1) ≤ n ∧ a ≤ n
  | a, _, .identity => a ≤ n
  | _, _, .seq l₁ l₂ => l₁.DimLE n ∧ l₂.DimLE n
  | _, _, @Layer.par a b c d l₁ l₂ => a + c ≤ n ∧ b + d ≤ n ∧ l₁.DimLE n ∧ l₂.DimLE n
  | _, _, @Layer.concat a b c l₁ l₂ => a ≤ n ∧ b + c ≤ n ∧ l₁.DimLE n ∧ l₂.DimLE n
  | _, _, .residual l => l.DimLE n

/-- **Width-one networks are monotone.** Every output of a ReLU multilayer perceptron all
of whose signals (input, hidden and output) have dimension at most `1` is a monotone or
antitone function of any monotone-or-antitone input signal, whatever the depth. -/
theorem monotone_or_antitone_of_dimLE_one {a b : ℕ} (l : Layer a b) (h : l.IsReLUMLP)
    (hd : l.DimLE 1) :
    ∀ g : Fin a → ℝ → ℝ, (∀ i, Monotone (g i) ∨ Antitone (g i)) →
      ∀ j, Monotone (fun x => l.eval (fun i => g i x) j) ∨
        Antitone (fun x => l.eval (fun i => g i x) j) := by
  induction l with
  | dense W bias =>
    intro g hg j
    exact monotone_or_antitone_linearCombination hd.1 hg (W j) (bias j)
  | act σ =>
    intro g hg j
    have hσ : σ = NN.relu := h
    subst hσ
    rcases hg j with hj | hj
    · exact Or.inl (relu_monotone.comp hj)
    · exact Or.inr (relu_monotone.comp_antitone hj)
  | softmax => exact absurd h id
  | layerNorm γ β ε => exact absurd h id
  | rmsNorm γ ε => exact absurd h id
  | glu σ => exact absurd h id
  | maxPool => exact absurd h id
  | identity => exact absurd h id
  | seq l₁ l₂ ih₁ ih₂ =>
    intro g hg j
    exact ih₂ h.2 hd.2 (fun r x => l₁.eval (fun i => g i x) r) (ih₁ h.1 hd.1 g hg) j
  | @par a b c d l₁ l₂ ih₁ ih₂ =>
    intro g hg j
    induction j using Fin.addCases with
    | left i =>
      have hi : (fun x => (par l₁ l₂).eval (fun i => g i x) (Fin.castAdd d i)) =
          fun x => l₁.eval (fun i => g (Fin.castAdd c i) x) i := by
        funext x
        rw [eval_par, Fin.append_left]
      rw [hi]
      exact ih₁ h.1 hd.2.2.1 (fun i => g (Fin.castAdd c i)) (fun i => hg _) i
    | right i =>
      have hi : (fun x => (par l₁ l₂).eval (fun i => g i x) (Fin.natAdd b i)) =
          fun x => l₂.eval (fun i => g (Fin.natAdd a i) x) i := by
        funext x
        rw [eval_par, Fin.append_right]
      rw [hi]
      exact ih₂ h.2 hd.2.2.2 (fun i => g (Fin.natAdd a i)) (fun i => hg _) i
  | concat l₁ l₂ ih₁ ih₂ => exact absurd h id
  | residual l ih => exact absurd h id

end NN.Layer

namespace FNN

open RigorousNN.NN
open scoped RigorousNN.NN.Layer

/-- **Width one is never universal.** A scalar ReLU multilayer perceptron all of whose
signals have dimension `1`, of any depth, differs from the tent map by at least `1 / 2`
somewhere on `[0, 1]`; by contrast the tent map itself is a width-`2` network with one
hidden layer. -/
theorem relu_width_one_not_universal (net : Layer 1 1) (hrelu : net.IsReLUMLP)
    (hw : net.DimLE 1) :
    ∃ x : ℝ, 0 ≤ x ∧ x ≤ 1 ∧ 1 / 2 ≤ |tent x - net.eval (fun _ => x) 0| := by
  by_contra hcon
  have hclose : ∀ x : ℝ, 0 ≤ x → x ≤ 1 → |tent x - net.eval (fun _ => x) 0| < 1 / 2 := by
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
  rcases net.monotone_or_antitone_of_dimLE_one hrelu hw (fun _ x => x)
    (fun _ => Or.inl fun _ _ h => h) 0 with hmono | hanti
  · have h := hmono (show (1 / 2 : ℝ) ≤ 1 by norm_num)
    have h' : net.eval (fun _ => (1 / 2 : ℝ)) 0 ≤ net.eval (fun _ => (1 : ℝ)) 0 := h
    linarith [c1.2, c2.1]
  · have h := hanti (show (0 : ℝ) ≤ 1 / 2 by norm_num)
    have h' : net.eval (fun _ => (1 / 2 : ℝ)) 0 ≤ net.eval (fun _ => (0 : ℝ)) 0 := h
    linarith [c0.1, c1.2]

end FNN
end RigorousNN
