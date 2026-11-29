/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
module

public import RigorousNN.Autoregressive.Evidence.IntervalOneRead
public import RigorousNN.Autoregressive.Evidence.IntervalTour
public import Mathlib.Data.Finset.SymmDiff

/-!
# Exact cache complexity of one - probe interval parity

In basis coordinates the restricted prefix functionals lie either on a
binary simplex or include a point of weight at least two. In the simplex
case the context must traverse every edge of the complete graph. In the
second case its translated one - ball forces enough extra directions to pay
for the possible odd - degree correction of the optimal covering walk.
-/


@[expose] public section

namespace RigorousNN.Autoregressive.IntervalLayout

open scoped BigOperators

/-- Every color needs a distinct incident step for each other color.
Away from the two ends of a walk the number of incident step ends is even. -/
theorem cover_length_lower {n s : ℕ} {C : Type*} [Fintype C] (hc : Fintype.card C = s + 1)
    (color : Fin (n + 1) → C) (cov : Covers color) : tourLength s ≤ n := by
  classical
  let I := Fin n × Bool
  let head (i : I) := if i.2 then color i.1.succ else color i.1.castSucc
  let tail (i : I) := if i.2 then color i.1.castSucc else color i.1.succ
  let fiber (c : C) := Finset.univ.filter (fun i : I => head i = c)
  let deg (c : C) := (fiber c).card
  let cnt (c : C) (t : Fin (n + 1)) : ℕ := if color t = c then 1 else 0
  have lower (c : C) : s ≤ deg c := by
    have sub : (Finset.univ.erase c) ⊆ (fiber c).image tail := by
      intro b hb
      have ne := (Finset.mem_erase.mp hb).1
      obtain ⟨i, hi⟩ := cov c b ne.symm
      rcases hi with ⟨h0, h1⟩ | ⟨h1, h0⟩
      · exact Finset.mem_image.mpr ⟨(i,false), by simp [fiber,head,h0], by simp [tail,h1]⟩
      · exact Finset.mem_image.mpr ⟨(i,true), by simp [fiber,head,h0], by simp [tail,h1]⟩
    have bound := (Finset.card_le_card sub).trans Finset.card_image_le
    simpa [deg, Finset.card_erase_of_mem (Finset.mem_univ c), hc] using bound
  have sumdeg : ∑ c, deg c = 2 * n := by
    change ∑ c, (Finset.univ.filter (fun i : I => head i = c)).card = 2 * n
    have hh : (Finset.univ : Finset I).card = ∑ c, (fiber c).card :=
      Finset.card_eq_sum_card_fiberwise (fun _ _ => Finset.mem_univ _)
    change ∑ c, (fiber c).card = _
    rw [← hh]
    simp [I, Nat.mul_comm]
  have ends (c : C) : deg c + cnt c 0 + cnt c (Fin.last n) = 2 * ∑ t, cnt c t := by
    have degform : deg c = (∑ i : Fin n, cnt c i.castSucc) + ∑ i : Fin n, cnt c i.succ := by
      change ((Finset.univ : Finset (Fin n × Bool)).filter (fun i => head i = c)).card = _
      rw [Finset.card_filter, Fintype.sum_prod_type]
      simp only [Fintype.sum_bool, head, Bool.false_eq_true, ite_true, ite_false, cnt,
        Finset.sum_add_distrib]
      omega
    have first := Fin.sum_univ_succ (cnt c)
    have last := Fin.sum_univ_castSucc (cnt c)
    rw [degform]
    omega
  have t0 (t : Fin (n + 1)) : ∑ c, cnt c t = 1 := by simp [cnt]
  have tri : (s + 1) * s = (s + 1).choose 2 * 2 := by
    simpa [Nat.choose_one_right] using Nat.add_one_mul_choose_eq s 1
  by_cases hp : s % 2 = 0
  · have hh := Finset.sum_le_sum (s := (Finset.univ : Finset C)) (fun c _ => lower c)
    simp only [Finset.sum_const, Finset.card_univ, hc, nsmul_eq_mul, sumdeg] at hh
    change (s + 1) * s ≤ 2 * n at hh
    rw [tri] at hh
    simpa [tourLength, hp] using (show (s + 1).choose 2 ≤ n by omega)
  · have h1 : s % 2 = 1 := by omega
    have hdeg (c : C) : s + 1 ≤ deg c + cnt c 0 + cnt c (Fin.last n) := by
      have := ends c
      have := lower c
      omega
    have hh := Finset.sum_le_sum (s := (Finset.univ : Finset C)) (fun c _ => hdeg c)
    simp only [Finset.sum_const, Finset.card_univ, hc, nsmul_eq_mul, Finset.sum_add_distrib,
      sumdeg, t0] at hh
    change (s + 1) * (s + 1) ≤ 2 * n + 1 + 1 at hh
    rw [Nat.mul_succ, tri] at hh
    simp only [tourLength, h1, one_mul]
    omega

end RigorousNN.Autoregressive.IntervalLayout

namespace RigorousNN.Autoregressive.IntervalOneRead

open scoped symmDiff

private theorem toggle_card {K : Type*} [DecidableEq K] (w : Finset K) (k : K) :
    (w ∆ {k}).card = if k ∈ w then w.card - 1 else w.card + 1 := by
  classical
  by_cases h : k ∈ w
  · have he : w ∆ {k} = w.erase k := by
      ext j
      by_cases hj : j = k <;> simp_all [Finset.mem_symmDiff, and_comm]
    simp [he, h, Finset.card_erase_of_mem]
  · have he : w ∆ {k} = insert k w := by
      ext j
      by_cases hj : j = k <;> simp_all [Finset.mem_symmDiff, and_comm]
    simp [he, h]

private theorem singleton_toggle {K : Type*} [DecidableEq K] (k l : K) (hne : k ≠ l) :
    ({k} : Finset K) ∆ {l} = {k,l} := by
  have disj : Disjoint ({k} : Finset K) {l} := by simpa using hne
  simp [Finset.symmDiff_eq_union disj]

/-- A family that contains zero, a full coordinate basis, and any nonsingleton
set needs extra raw directions beyond all two - element differences. -/
theorem extra_pair_count {K I J : Type*} [Fintype K] [Fintype I] [DecidableEq K]
    (P : J → Finset K) (raw : I → Finset K) (hz : ∃ j, P j = ∅)
    (hs : ∀ k, ∃ j, P j = {k}) (hw : ∃ j, 2 ≤ (P j).card)
    (pair : ∀ j l, P j ∆ P l = ∅ ∨ ∃ i, P j ∆ P l = raw i) :
    (Fintype.card K + 1).choose 2 + (Fintype.card K - 1) / 2 ≤ Fintype.card I := by
  classical
  let outputs := insert (∅ : Finset K) (Finset.univ.image raw)
  have into (j l) : P j ∆ P l ∈ outputs := by
    rcases pair j l with e | ⟨i, e⟩
    · simp [outputs, e]
    · simp [outputs, e]
  obtain ⟨j₀, e₀⟩ := hz
  let low := Finset.univ.image (fun t : Evidence.LowSupport K 2 => t.val)
  have low_into : low ⊆ outputs := by
    intro t ht
    obtain ⟨⟨v, hv⟩, _, rfl⟩ := Finset.mem_image.mp ht
    change v ∈ outputs
    by_cases z : v = ∅
    · simp [z, outputs]
    have pos := Finset.card_pos.mpr (Finset.nonempty_iff_ne_empty.mpr z)
    by_cases one : v.card = 1
    · obtain ⟨k, rfl⟩ := Finset.card_eq_one.mp one
      obtain ⟨j, ej⟩ := hs k
      simpa [ej, e₀, Finset.symmDiff_def] using into j j₀
    · have two : v.card = 2 := by omega
      obtain ⟨k, l, hne, rfl⟩ := Finset.card_eq_two.mp two
      obtain ⟨j, ej⟩ := hs k
      obtain ⟨i, ei⟩ := hs l
      simpa [ej, ei, singleton_toggle _ _ hne] using into j i
  have low_card : low.card = (Fintype.card K + 1).choose 2 + 1 := by
    dsimp [low]
    rw [Finset.card_image_of_injective _ Subtype.val_injective, Finset.card_univ,
      Evidence.card_lowSupport, Evidence.binaryVolume, Nat.choose_succ_succ]
    simp [Finset.sum_range_succ]
    omega
  obtain ⟨jW, hW⟩ := hw
  let w := P jW
  let trans (o : Option K) := w ∆ o.toFinset
  have trans_mem (o) : trans o ∈ outputs := by
    cases o with
    | none => simpa only [trans, w, Option.toFinset_none, e₀] using into jW j₀
    | some k =>
      obtain ⟨j, e⟩ := hs k
      simpa only [trans, w, Option.toFinset_some, e] using into jW j
  have trans_inj : Function.Injective trans := by
    intro a b e
    have hh : a.toFinset = b.toFinset := by
      simpa [trans] using congrArg (fun v => w ∆ v) e
    cases a <;> cases b <;> simp_all
  let bad := Finset.univ.filter (fun o : Option K => (trans o).card ≤ 2)
  have ho (o : Option K) (hh : o ∈ bad) : (trans o).card ≤ 2 :=
    (Finset.mem_filter.mp hh).2
  have none_bad (hh : none ∈ bad) : w.card ≤ 2 := by
    simpa [trans, Finset.symmDiff_def] using ho none hh
  have some_bad (k) (hh : some k ∈ bad) : k ∈ w ∧ w.card ≤ 3 := by
    have he : (w ∆ {k}).card ≤ 2 := by simpa [trans] using ho _ hh
    rw [toggle_card] at he
    change 2 ≤ w.card at hW
    split at he
    · exact ⟨‹_›, by omega⟩
    · omega
  have bad_le : bad.card ≤ 3 := by
    by_cases small : w.card = 2
    · have hin : bad ⊆ insert none (w.image some) := by
        intro o ho'
        cases o with
        | none => simp
        | some k => simp [(some_bad k ho').1]
      have hi := (Finset.card_le_card hin).trans (Finset.card_insert_le _ _)
      have lim : (w.image some).card ≤ w.card := Finset.card_image_le
      omega
    by_cases three : w.card = 3
    · have hin : bad ⊆ w.image some := by
        intro o ho'
        cases o with
        | none => have h := none_bad ho'; omega
        | some k => simp [(some_bad k ho').1]
      exact ((Finset.card_le_card hin).trans Finset.card_image_le).trans_eq three
    · have empty : bad = ∅ := by
        apply Finset.eq_empty_iff_forall_notMem.mpr
        intro o ho'
        cases o with
        | none => have h := none_bad ho'; change 2 ≤ w.card at hW; omega
        | some k => have h := (some_bad k ho').2; change 2 ≤ w.card at hW; omega
      simp [empty]
  let good := Finset.univ \ bad
  have gcard : good.card + bad.card = Fintype.card K + 1 := by
    rw [← Fintype.card_option, ← Finset.card_univ]
    exact Finset.card_sdiff_add_card_eq_card (Finset.subset_univ _)
  have disj : Disjoint low (good.image trans) := by
    rw [Finset.disjoint_left]
    intro v hv hh
    obtain ⟨o, ho', rfl⟩ := Finset.mem_image.mp hh
    obtain ⟨u, _, eu⟩ := Finset.mem_image.mp hv
    have hle : (trans o).card ≤ 2 := eu ▸ u.property
    exact (Finset.mem_sdiff.mp ho').2 (Finset.mem_filter.mpr ⟨Finset.mem_univ _, hle⟩)
  have count : low.card + good.card ≤ outputs.card := by
    have hin : low ∪ good.image trans ⊆ outputs := by
      apply Finset.union_subset low_into
      intro v hv
      obtain ⟨o, _, rfl⟩ := Finset.mem_image.mp hv
      exact trans_mem o
    have hh := Finset.card_le_card hin
    rwa [Finset.card_union_of_disjoint disj, Finset.card_image_of_injective _ trans_inj] at hh
  have lim : outputs.card ≤ Fintype.card I + 1 :=
    (Finset.card_insert_le _ _).trans (Nat.add_le_add_right
      (Finset.card_image_le.trans_eq Finset.card_univ) 1)
  omega

end RigorousNN.Autoregressive.IntervalOneRead

namespace RigorousNN.Autoregressive.IntervalOneRead

open scoped symmDiff
open IntervalLayout

private theorem simplex_pair {K : Type*} [DecidableEq K] (a b u v : Option K) (h : a ≠ b)
    (e : a.toFinset ∆ b.toFinset = u.toFinset ∆ v.toFinset) :
    (a = u ∧ b = v) ∨ (a = v ∧ b = u) := by
  have he (k : K) := (Finset.ext_iff.mp e) k
  simp only [Finset.mem_symmDiff, Option.mem_toFinset] at he
  rcases a with _ | a <;> rcases b with _ | b <;> rcases u with _ | u <;> rcases v with _ | v
  all_goals try have ha := he a
  all_goals try have hb := he b
  all_goals try have hu := he u
  all_goals try have hv := he v
  all_goals clear he e
  all_goals simp at *
  all_goals grind

private theorem simplex_pair_nonempty {K : Type*} [DecidableEq K] (a b : Option K) (h : a ≠ b) :
    a.toFinset ∆ b.toFinset ≠ ∅ := by
  intro hh
  have he : a.toFinset ∆ b.toFinset = (none : Option K).toFinset ∆ none.toFinset := by
    simpa using hh
  rcases simplex_pair a b none none h he with ⟨ha, hb⟩ | ⟨ha, hb⟩ <;> exact h (ha.trans hb.symm)

theorem simplex_walk_bound {K : Type*} [Fintype K] [DecidableEq K] {n : ℕ}
    (P : Fin (n + 1) → Finset K) (hz : ∃ j, P j = ∅) (hs : ∀ k, ∃ j, P j = {k})
    (simplicial : ∀ t, (P t).card ≤ 1)
    (pair : ∀ a b, P a ∆ P b = ∅ ∨ ∃ i : Fin n,
      P a ∆ P b = P i.castSucc ∆ P i.succ) : tourLength (Fintype.card K) ≤ n := by
  classical
  have asOpt (t) : ∃ k : Option K, P t = k.toFinset := by
    by_cases he : P t = ∅
    · exact ⟨none, he⟩
    have hp := Finset.card_pos.mpr (Finset.nonempty_iff_ne_empty.mpr he)
    have hl := simplicial t
    obtain ⟨k, hk⟩ := Finset.card_eq_one.mp (show (P t).card = 1 by omega)
    exact ⟨some k, hk⟩
  choose c hc using asOpt
  have surj : Function.Surjective c := by
    intro u
    cases u with
    | none =>
      obtain ⟨j, hj⟩ := hz
      refine ⟨j, ?_⟩
      rw [hc] at hj
      cases he : c j <;> simp_all
    | some k =>
      obtain ⟨j, hj⟩ := hs k
      refine ⟨j, ?_⟩
      rw [hc] at hj
      cases he : c j <;> simp_all
  apply cover_length_lower (C := Option K) (by simp) c
  intro u v huv
  obtain ⟨a,rfl⟩ := surj u
  obtain ⟨b,rfl⟩ := surj v
  rcases pair a b with empty | ⟨i, hi⟩
  · simp_rw [hc] at empty
    exact (simplex_pair_nonempty _ _ huv empty).elim
  simp_rw [hc] at hi
  refine ⟨i, ?_⟩
  rcases simplex_pair _ _ _ _ huv hi with ⟨ha, hb⟩ | ⟨ha, hb⟩
  · exact Or.inl ⟨ha.symm,hb.symm⟩
  · exact Or.inr ⟨hb.symm,ha.symm⟩

end RigorousNN.Autoregressive.IntervalOneRead

namespace RigorousNN.Autoregressive.IntervalOneRead

open scoped BigOperators symmDiff
open IntervalLayout LocalReread LinearReread

private theorem geometric_bound {U : Type*} [AddCommGroup U] [Module (ZMod 2) U]
    {n : ℕ} (v : Fin (n + 1) → U) (span : Submodule.span (ZMod 2) (Set.range v) = ⊤)
    (hz : v 0 = 0) (pair : ∀ a b, v a + v b = 0 ∨ ∃ i : Fin n,
      v a + v b = v i.castSucc + v i.succ) : tourLength (Module.finrank (ZMod 2) U) ≤ n := by
  classical
  obtain ⟨K, f, hf, hspan, hind⟩ := exists_linearIndependent' (ZMod 2) v
  let : Finite K := Finite.of_injective f hf
  let := Fintype.ofFinite K
  let b : Module.Basis K (ZMod 2) U := Module.Basis.mk hind (by rw [hspan, span])
  let P (t : Fin (n + 1)) := (b.repr (v t)).support
  have hzero : P 0 = ∅ := by simp [P, hz]
  have single (k : K) : P (f k) = {k} := by
    have eqv : b k = v (f k) := by simp [b]
    simp [P, ← eqv, Finsupp.support_single]
  have add (x y : U) : (b.repr (x + y)).support = (b.repr x).support ∆ (b.repr y).support := by
    ext k
    simp only [map_add, Finsupp.mem_support_iff, Finsupp.add_apply, Finset.mem_symmDiff]
    exact (by decide : ∀ a c : ZMod 2, a + c ≠ 0 ↔
      (a ≠ 0 ∧ ¬ c ≠ 0) ∨ (c ≠ 0 ∧ ¬ a ≠ 0)) _ _
  have step (a c) : P a ∆ P c = ∅ ∨ ∃ i : Fin n, P a ∆ P c = P i.castSucc ∆ P i.succ := by
    rcases pair a c with z | ⟨i, hi⟩
    · left
      change (b.repr (v a)).support ∆ (b.repr (v c)).support = ∅
      rw [← add, z]
      simp
    · right
      exact ⟨i, (add _ _).symm.trans ((congrArg (fun w => (b.repr w).support) hi).trans
        (add _ _))⟩
  rw [Module.finrank_eq_card_basis b]
  by_cases hs : ∀ t, (P t).card ≤ 1
  · exact simplex_walk_bound P ⟨0, hzero⟩ (fun k => ⟨f k, single k⟩) hs step
  push Not at hs
  have cnt := extra_pair_count P (fun i : Fin n => P i.castSucc ∆ P i.succ) ⟨0, hzero⟩
    (fun k => ⟨f k, single k⟩) hs step
  rw [Fintype.card_fin] at cnt
  by_cases hp : Fintype.card K % 2 = 0
  · simp only [tourLength, hp, zero_mul, add_zero]
    omega
  · have h1 : Fintype.card K % 2 = 1 := by omega
    simpa [tourLength, h1] using cnt

private theorem tourLength_mono : Monotone tourLength := by
  apply monotone_nat_of_le_succ
  intro s
  have bound : (s % 2) * ((s - 1)/2) ≤ s + 1 := by
    by_cases hp : s % 2 = 0
    · simp [hp]
    · have h1 : s % 2 = 1 := by omega
      simp [h1]
      omega
  calc
    tourLength s ≤ (s + 1).choose 2 + (s + 1) := Nat.add_le_add_left bound _
    _ = (s + 2).choose 2 := by
      rw [Nat.choose_succ_succ (s + 1) 1, Nat.choose_one_right]
      exact Nat.add_comm _ _
    _ ≤ tourLength (s + 1) := Nat.le_add_right _ _

/-- If an exact interval decoder saves `n - m` bits from the raw context using
one probe, the context is at least as long as the optimal covering tour. -/
theorem one_read_interval_lower {n m : ℕ} (encode : (Fin n → ZMod 2) → (Fin m → ZMod 2))
    (p : (Fin m → ZMod 2) → Fin (n + 1) → Fin (n + 1) → Tree (Fin n) (ZMod 2) (ZMod 2) 1)
    (h : ∀ x a b, (p (encode x) a b).eval x = intervalMask a.val b.val ⬝ᵥ x) :
    tourLength (n - m) ≤ n := by
  classical
  obtain ⟨H, v, size, span, hz, pair⟩ := exists_interval_direction_walk encode p h
  have geom := geometric_bound v span hz pair
  rw [Module.finrank_linearMap_self] at geom
  have dim := H.finrank_quotient_add_finrank
  rw [Module.finrank_pi, Fintype.card_fin] at dim
  rw [Module.natCard_eq_pow_finrank (K := ZMod 2), Nat.card_eq_fintype_card, ZMod.card,
    Fintype.card_fun, ZMod.card, Fintype.card_fin] at size
  have pdim := (Nat.pow_le_pow_iff_right (by decide : 1 < 2)).mp size
  exact (tourLength_mono (show n - m ≤ Module.finrank (ZMod 2) H by omega)).trans geom

/-- Exact all - length one - probe cache frontier for post - query interval parity.
For `s ≤ n`, saving `s` bits is possible exactly when the complete graph on
`s + 1` colors has a covering walk of at most `n` steps. -/
theorem one_read_interval_saving_iff {n s : ℕ} (hs : s ≤ n) :
    (∃ (encode : (Fin n → ZMod 2) → (Fin (n - s) → ZMod 2))
      (p : (Fin (n - s) → ZMod 2) → Fin (n + 1) → Fin (n + 1) →
        Tree (Fin n) (ZMod 2) (ZMod 2) 1),
      ∀ x a b, (p (encode x) a b).eval x = intervalMask a.val b.val ⬝ᵥ x) ↔
      tourLength s ≤ n := by
  constructor
  · rintro ⟨encode, p, h⟩
    simpa [Nat.sub_sub_self hs] using one_read_interval_lower encode p h
  · exact exists_one_read_saving

end RigorousNN.Autoregressive.IntervalOneRead
