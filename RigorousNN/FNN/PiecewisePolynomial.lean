/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
import Mathlib.Algebra.MvPolynomial.Polynomial
import Mathlib.Analysis.Polynomial.Basic
import Mathlib.Topology.Order.IntermediateValue
import RigorousNN.FNN.DepthSeparation

/-!
# Piecewise Polynomial Functions and Level Crossings

A function of one real variable is *piecewise polynomial* with breakpoint set `S` and degree
at most `γ` when it agrees with one polynomial of degree at most `γ` on every interval that
avoids `S` (`IsPiecewisePoly`). Nothing is said about the values on `S`, so that the class
contains indicator functions of intervals, whatever the shape of their end points.

* `IsPiecewisePoly.mvPolynomial_comp`: a polynomial of degree at most `α` in piecewise
  polynomial functions of degree at most `γ` has the same breakpoints and degree at most
  `α γ`.
* `exists_constant_sign`: `n` piecewise polynomial functions of degree at most `γ` with common
  breakpoint set `S` have constant sign on every interval avoiding a set `T ⊇ S` with
  `|T| + 1 ≤ (|S| + 1) (1 + n γ)`. This is the counting step in the argument of Telgarsky:
  a polynomial of degree at most `γ` has at most `γ` zeros on each of the `|S| + 1` pieces.
* `IsPiecewisePoly.curvature_error`: a piecewise affine function with few breakpoints is far
  from a function with curvature, because it is affine on a long interval.
* `IsCPWA.isPiecewisePoly`: continuous piecewise-affine functions are the case `γ = 1`.
-/

open Polynomial
open scoped Topology

namespace RigorousNN
namespace FNN

/-- `f` agrees with a polynomial of degree at most `γ` on every interval disjoint from the
finite set `S`. -/
def IsPiecewisePoly (f : ℝ → ℝ) (S : Finset ℝ) (γ : ℕ) : Prop :=
  ∀ I : Set ℝ, I.OrdConnected → Disjoint I (S : Set ℝ) →
    ∃ p : ℝ[X], p.natDegree ≤ γ ∧ ∀ x ∈ I, f x = p.eval x

lemma IsPiecewisePoly.mono {f : ℝ → ℝ} {S T : Finset ℝ} {γ δ : ℕ}
    (hf : IsPiecewisePoly f S γ) (hST : S ⊆ T) (hγ : γ ≤ δ) : IsPiecewisePoly f T δ := by
  intro I hI hd
  obtain ⟨p, hp, h⟩ := hf I hI (hd.mono_right (Finset.coe_subset.mpr hST))
  exact ⟨p, hp.trans hγ, h⟩

lemma isPiecewisePoly_affine (a b : ℝ) (S : Finset ℝ) :
    IsPiecewisePoly (fun x => a * x + b) S 1 :=
  fun _ _ _ => ⟨C a * X + C b, natDegree_linear_le, fun x _ => by simp⟩

/-- Continuous piecewise-affine functions are piecewise polynomial of degree at most `1`. -/
lemma IsCPWA.isPiecewisePoly {f : ℝ → ℝ} {S : Finset ℝ} (hf : IsCPWA f S) :
    IsPiecewisePoly f S 1 := by
  intro I hI hd
  obtain ⟨cd, h⟩ := hf.exists_affine_on I fun x hx y hy _ s hs => by
    by_contra hcon
    push Not at hcon
    exact Set.disjoint_left.mp hd (hI.out hx hy ⟨hcon.1.le, hcon.2.le⟩) hs
  exact ⟨C cd.1 * X + C cd.2, natDegree_linear_le, fun x hx => by simp [h x hx]⟩

/-- A polynomial in piecewise polynomial functions is piecewise polynomial. -/
lemma IsPiecewisePoly.mvPolynomial_comp {ι : Type*} {g : ι → ℝ → ℝ} {S : Finset ℝ}
    {α γ : ℕ} (hg : ∀ i, IsPiecewisePoly (g i) S γ) (q : MvPolynomial ι ℝ)
    (hq : q.totalDegree ≤ α) :
    IsPiecewisePoly (fun x => MvPolynomial.eval (fun i => g i x) q) S (α * γ) := by
  intro I hI hd
  choose P hP h using fun i => hg i I hI hd
  refine ⟨MvPolynomial.aeval P q, ?_, fun x hx => ?_⟩
  · exact MvPolynomial.aeval_natDegree_le q hq P hP
  · simp only [h _ x hx]
    have hid : (evalRingHom x).comp (algebraMap ℝ ℝ[X]) = RingHom.id ℝ := by ext r; simp
    rw [← coe_evalRingHom, MvPolynomial.map_aeval, hid]
    rfl

/-- The points outside `S` having exactly `j` points of `S` to their left. -/
private def cell (S : Finset ℝ) (j : ℕ) : Set ℝ :=
  {x | x ∉ S ∧ (S.filter (· < x)).card = j}

private lemma cell_ordConnected (S : Finset ℝ) (j : ℕ) : (cell S j).OrdConnected := by
  have hmono : ∀ {u v : ℝ}, u ≤ v → S.filter (· < u) ⊆ S.filter (· < v) := fun huv =>
    Finset.monotone_filter_right S fun _ _ h => lt_of_lt_of_le h huv
  refine ⟨fun x hx z hz y hy => ⟨fun hyS => ?_, ?_⟩⟩
  · have hyz : y < z := lt_of_le_of_ne hy.2 fun h => hz.1 (h ▸ hyS)
    have hlt : (S.filter (· < x)).card < (S.filter (· < z)).card :=
      Finset.card_lt_card ⟨hmono (hy.1.trans hy.2), fun h =>
        absurd (Finset.mem_filter.mp (h (Finset.mem_filter.mpr ⟨hyS, hyz⟩))).2 hy.1.not_gt⟩
    rw [hx.2, hz.2] at hlt
    exact lt_irrefl _ hlt
  · have h1 := Finset.card_le_card (hmono hy.1)
    have h2 := Finset.card_le_card (hmono hy.2)
    rw [hx.2] at h1
    rw [hz.2] at h2
    exact le_antisymm h2 h1

private lemma exists_subset_cell (S : Finset ℝ) {I : Set ℝ} (hI : I.OrdConnected)
    (hd : Disjoint I (S : Set ℝ)) : ∃ j < S.card + 1, I ⊆ cell S j := by
  rcases I.eq_empty_or_nonempty with rfl | ⟨x, hx⟩
  · exact ⟨0, Nat.succ_pos _, Set.empty_subset _⟩
  refine ⟨(S.filter (· < x)).card, Nat.lt_succ_of_le (Finset.card_filter_le _ _),
    fun y hy => ⟨Set.disjoint_left.mp hd hy, congrArg _ (Finset.filter_congr fun s hs => ?_)⟩⟩
  have hs' : s ∉ I := fun h => Set.disjoint_left.mp hd h hs
  constructor
  · intro h
    by_contra hcon
    exact hs' (hI.out hx hy ⟨not_lt.mp hcon, h.le⟩)
  · intro h
    by_contra hcon
    exact hs' (hI.out hy hx ⟨not_lt.mp hcon, h.le⟩)

/-- `f` lies on one side of the level `v` on the set `I`. -/
def ConstantSide (f : ℝ → ℝ) (v : ℝ) (I : Set ℝ) : Prop :=
  (∀ x ∈ I, v ≤ f x) ∨ ∀ x ∈ I, f x < v

/-- **Counting sign changes.** Finitely many piecewise polynomial functions of degree at most
`γ` with common breakpoint set `S` have constant sign on every interval that avoids a set
`T ⊇ S` with `|T| + 1 ≤ (|S| + 1) (1 + n γ)`, where `n` is their number. -/
theorem exists_constant_sign {κ : Type*} [Fintype κ] {r : κ → ℝ → ℝ} {S : Finset ℝ} {γ : ℕ}
    (hr : ∀ q, IsPiecewisePoly (r q) S γ) :
    ∃ T : Finset ℝ, S ⊆ T ∧ T.card + 1 ≤ (S.card + 1) * (1 + Fintype.card κ * γ) ∧
      ∀ I : Set ℝ, I.OrdConnected → Disjoint I (T : Set ℝ) →
        ∀ q, ConstantSide (r q) 0 I := by
  classical
  choose P hP h using fun (q : κ) (j : ℕ) => hr q (cell S j) (cell_ordConnected S j)
    (Set.disjoint_left.mpr fun x hx => hx.1)
  let Z : Finset ℝ := (Finset.univ ×ˢ Finset.range (S.card + 1)).biUnion
    fun qj : κ × ℕ => (P qj.1 qj.2).roots.toFinset
  have hZ : Z.card ≤ Fintype.card κ * (S.card + 1) * γ := by
    refine (Finset.card_biUnion_le_card_mul _ _ γ fun qj _ => ?_).trans (by simp)
    exact (Multiset.toFinset_card_le _).trans ((card_roots' _).trans (hP _ _))
  refine ⟨S ∪ Z, Finset.subset_union_left, ?_, fun I hI hd q => ?_⟩
  · have := Finset.card_union_le S Z
    nlinarith
  rw [Finset.coe_union, Set.disjoint_union_right] at hd
  obtain ⟨j, hj, hIj⟩ := exists_subset_cell S hI hd.1
  have hf : ∀ x ∈ I, r q x = (P q j).eval x := fun x hx => h q j x (hIj hx)
  by_cases h0 : P q j = 0
  · exact Or.inl fun x hx => by simp [hf x hx, h0]
  have hne : ∀ x ∈ I, (P q j).eval x ≠ 0 := fun x hx hx0 =>
    Set.disjoint_left.mp hd.2 hx <| Finset.mem_coe.mpr <| Finset.mem_biUnion.mpr
      ⟨(q, j), by simpa using Nat.lt_succ_iff.mp hj, by simpa [h0] using hx0⟩
  by_contra hcon
  simp only [ConstantSide, not_or, not_forall, not_le, not_lt] at hcon
  obtain ⟨⟨x, hx, hxneg⟩, y, hy, hypos⟩ := hcon
  rw [hf x hx] at hxneg
  rw [hf y hy] at hypos
  obtain ⟨z, hz, hz0⟩ := hI.isPreconnected.intermediate_value hx hy
    (P q j).continuous.continuousOn ⟨hxneg.le, hypos⟩
  exact hne z hz hz0

/-- **Counting level crossings.** A piecewise polynomial function of degree at most `γ` with
breakpoint set `S` lies on one side of a level on every interval that avoids a set `T` with
`|T| + 1 ≤ (|S| + 1) (1 + γ)`. -/
theorem IsPiecewisePoly.exists_constantSide {f : ℝ → ℝ} {S : Finset ℝ} {γ : ℕ}
    (hf : IsPiecewisePoly f S γ) (v : ℝ) :
    ∃ T : Finset ℝ, T.card + 1 ≤ (S.card + 1) * (1 + γ) ∧
      ∀ I : Set ℝ, I.OrdConnected → Disjoint I (T : Set ℝ) → ConstantSide f v I := by
  have hr : ∀ _ : Unit, IsPiecewisePoly (fun x => f x - v) S γ := fun _ I hI hd => by
    obtain ⟨p, hp, h⟩ := hf I hI hd
    exact ⟨p - C v, by rwa [natDegree_sub_C], fun x hx => by simp [h x hx]⟩
  obtain ⟨T, _, hcard, hT⟩ := exists_constant_sign hr
  refine ⟨T, by simpa using hcard, fun I hI hd => ?_⟩
  simpa [ConstantSide] using hT I hI hd ()

/-! ## Curvature against pieces -/

/-- If `F` has curvature at least `κ` on `[u, w]` in the sense of second differences, a piecewise
affine function with `n` breakpoints within `ε` of `F` satisfies
`κ (w - u) ^ 2 ≤ 4 ε (n + 1) ^ 2`. -/
theorem IsPiecewisePoly.curvature_error {g F : ℝ → ℝ} {S : Finset ℝ}
    (hg : IsPiecewisePoly g S 1) {κ ε u w : ℝ} (huw : u ≤ w)
    (hF : ∀ p q, u ≤ p → p ≤ q → q ≤ w → κ * (q - p) ^ 2 ≤ F p + F q - 2 * F ((p + q) / 2))
    (hε : ∀ x, u ≤ x → x ≤ w → |g x - F x| ≤ ε) :
    κ * (w - u) ^ 2 ≤ 4 * ε * ((S.card : ℝ) + 1) ^ 2 := by
  rcases huw.eq_or_lt with rfl | huw
  · have : 0 ≤ ε := (abs_nonneg _).trans (hε u le_rfl le_rfl)
    simp only [sub_self, ne_eq, OfNat.ofNat_ne_zero, not_false_eq_true, zero_pow, mul_zero]
    positivity
  have hn : (0 : ℝ) < (S.card : ℝ) + 1 := by positivity
  set δ : ℝ := (w - u) / ((S.card : ℝ) + 1) with hδ
  have hδ0 : 0 < δ := div_pos (sub_pos.mpr huw) hn
  have hδn : δ * ((S.card : ℝ) + 1) = w - u := div_mul_cancel₀ _ hn.ne'
  -- One of the `n + 1` intervals of length `δ` contains no breakpoint.
  obtain ⟨i, hi, hfree⟩ : ∃ i : ℕ, i < S.card + 1 ∧
      Disjoint (Set.Ioo (u + i * δ) (u + (i + 1 : ℕ) * δ)) (S : Set ℝ) := by
    by_contra hno
    push Not at hno
    have := card_ge_of_gaps_hit S (fun i : ℕ => u + i * δ)
      (fun a b hab => by simpa using mul_le_mul_of_nonneg_right (Nat.cast_le.mpr hab) hδ0.le)
      (S.card + 1) fun i hi => by
        obtain ⟨s, hs, hsS⟩ := Set.not_disjoint_iff.mp (hno i hi)
        exact ⟨s, hsS, hs.1, hs.2⟩
    omega
  set a : ℝ := u + i * δ with ha
  have hb : u + ((i + 1 : ℕ) : ℝ) * δ = a + δ := by push_cast; ring
  rw [hb] at hfree
  have hua : u ≤ a := le_add_of_nonneg_right (by positivity)
  have haw : a + δ ≤ w := by
    have : ((i + 1 : ℕ) : ℝ) ≤ (S.card : ℝ) + 1 := by exact_mod_cast hi
    nlinarith
  obtain ⟨P, hP, hPg⟩ := hg _ Set.ordConnected_Ioo hfree
  have haff : ∀ x, P.eval x = P.coeff 1 * x + P.coeff 0 := fun x => by
    conv_lhs => rw [Polynomial.eq_X_add_C_of_natDegree_le_one hP]
    simp
  -- Second differences on the slightly smaller intervals, then the limit.
  have hinner : ∀ᶠ η in 𝓝[>] (0 : ℝ), κ * (δ - 2 * η) ^ 2 ≤ 4 * ε := by
    filter_upwards [Ioo_mem_nhdsGT (half_pos hδ0)] with η hη
    obtain ⟨h0, h1⟩ := hη
    have hF' := hF (a + η) (a + δ - η) (by linarith) (by linarith) (by linarith)
    have e1 := hε (a + η) (by linarith) (by linarith)
    have e2 := hε (a + δ - η) (by linarith) (by linarith)
    have e3 := hε ((a + η + (a + δ - η)) / 2) (by linarith) (by linarith)
    rw [hPg _ ⟨by linarith, by linarith⟩, haff] at e1 e2 e3
    have h1 := abs_le.mp e1
    have h2 := abs_le.mp e2
    have h3 := abs_le.mp e3
    have : (a + δ - η - (a + η)) = δ - 2 * η := by ring
    rw [this] at hF'
    linarith [h1.1, h2.1, h3.2]
  have hlim : Filter.Tendsto (fun η : ℝ => κ * (δ - 2 * η) ^ 2) (𝓝[>] 0) (𝓝 (κ * δ ^ 2)) := by
    have : ContinuousAt (fun η : ℝ => κ * (δ - 2 * η) ^ 2) 0 := by fun_prop
    simpa using this.tendsto.mono_left nhdsWithin_le_nhds
  have hδε := le_of_tendsto hlim hinner
  calc κ * (w - u) ^ 2 = κ * δ ^ 2 * ((S.card : ℝ) + 1) ^ 2 := by rw [← hδn]; ring
    _ ≤ 4 * ε * ((S.card : ℝ) + 1) ^ 2 := mul_le_mul_of_nonneg_right hδε (sq_nonneg _)

end FNN
end RigorousNN
