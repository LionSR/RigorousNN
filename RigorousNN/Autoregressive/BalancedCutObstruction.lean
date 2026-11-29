/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
import RigorousNN.Autoregressive.GraphCutRank

/-!
# A balanced cut of nonmaximal rank for every large qubit graph state

Full rank on all balanced cuts would give a quaternary code whose projection
onto every set of half the sites is bijective. Shortening this code to two free
symbols gives a length bound by counting coincidences with the all-zero word.
-/

namespace RigorousNN.Autoregressive

open RigorousNN.RBM

private theorem card_ne_zero {A : Type*} [Fintype A] [Zero A] :
    Nat.card {a : A // a ≠ 0} = Fintype.card A - 1 := by
  classical
  rw [Nat.card_eq_fintype_card, Fintype.card_subtype_compl]
  simp

/-- If every pair of positions recovers a codeword bijectively, each position can
agree with the zero word on only its own disjoint group of nonzero words. -/
private theorem pair_projection_bound {I X A : Type*} [Fintype I] [Fintype A] [Zero A]
    (code : X → I → A) (zero : X) (hz : ∀ i, code zero i = 0)
    (hi : 1 < Fintype.card I)
    (pairs : ∀ i j : I, i ≠ j → Function.Bijective (fun x => (code x i, code x j))) :
    Fintype.card I * (Fintype.card A - 1) ≤ (Fintype.card A) ^ 2 - 1 := by
  classical
  obtain ⟨u, v, huv⟩ := Fintype.one_lt_card_iff.mp hi
  let e := Equiv.ofBijective _ (pairs u v huv)
  let := Fintype.ofEquiv (A × A) e.symm
  let aux (i : I) := if i = u then v else u
  have ha (i : I) : i ≠ aux i := by by_cases h : i = u <;> simp_all [aux]
  let w (i : I) (a : A) := ((pairs i (aux i) (ha i)).2 (0, a)).choose
  have hw (i : I) (a : A) : (code (w i a) i, code (w i a) (aux i)) = (0, a) :=
    ((pairs i (aux i) (ha i)).2 (0, a)).choose_spec
  let g (ij : I × {a : A // a ≠ 0}) : {x : X // x ≠ zero} :=
    ⟨w ij.1 ij.2, fun he => ij.2.property (by
      have hh := (Prod.mk.inj (hw ij.1 ij.2)).2
      rw [he, hz] at hh
      exact hh.symm)⟩
  have inj : Function.Injective g := by
    rintro ⟨i, a⟩ ⟨j, b⟩ he
    have same : w i a = w j b := congrArg Subtype.val he
    by_cases hij : i = j
    · subst j
      refine congrArg (Prod.mk i) (Subtype.ext ?_)
      exact (Prod.mk.inj (hw i a)).2.symm.trans
        ((congrArg (fun x => code x (aux i)) same).trans (Prod.mk.inj (hw i b)).2)
    · exfalso
      apply (g (i, a)).property
      apply (pairs i j hij).1
      exact Prod.ext ((Prod.mk.inj (hw i a)).1.trans (hz i).symm)
        ((congrArg (fun x => code x j) same).trans ((Prod.mk.inj (hw j b)).1.trans (hz j).symm))
  have hc := Nat.card_le_card_of_injective g inj
  rw [Nat.card_prod, card_ne_zero, Nat.card_eq_fintype_card, Nat.card_eq_fintype_card,
    Fintype.card_subtype_compl, Fintype.card_congr e, Fintype.card_prod] at hc
  simpa [pow_two] using hc

private theorem shorten_pair {I X A : Type*} [Fintype I] [DecidableEq I] [Zero A]
    (code : X → I → A) (base : Finset I) (i j : ↥baseᶜ) (hij : i ≠ j)
    (proj : Function.Bijective (fun x : X => fun k : ↥(insert i.val (insert j.val base)) =>
      code x k)) :
    Function.Bijective (fun x : {x : X // ∀ k ∈ base, code x k = 0} =>
      (code x.val i.val, code x.val j.val)) := by
  classical
  have hne : i.val ≠ j.val := fun h => hij (Subtype.ext h)
  constructor
  · intro x y h
    apply Subtype.ext
    apply proj.1
    funext k
    rcases Finset.mem_insert.mp k.property with hki | hk
    · simpa [hki] using (Prod.mk.inj h).1
    rcases Finset.mem_insert.mp hk with hkj | hkb
    · simpa [hkj] using (Prod.mk.inj h).2
    · exact (x.property _ hkb).trans (y.property _ hkb).symm
  · rintro ⟨a, b⟩
    let y (k : ↥(insert i.val (insert j.val base))) :=
      if k.val = i then a else if k.val = j then b else 0
    obtain ⟨x, hx⟩ := proj.2 y
    have agrees (k : I) (hk : k ∈ insert i.val (insert j.val base)) :
        code x k = y ⟨k, hk⟩ := congrFun hx ⟨k, hk⟩
    have hb (k : I) (hk : k ∈ base) : code x k = 0 := by
      have hki : k ≠ i.val := fun he => (Finset.mem_compl.mp i.property) (he ▸ hk)
      have hkj : k ≠ j.val := fun he => (Finset.mem_compl.mp j.property) (he ▸ hk)
      simpa [y, hki, hkj] using agrees k (by simp [hk])
    refine ⟨⟨x, hb⟩, Prod.ext ?_ ?_⟩
    · simpa [y] using agrees i.val (by simp)
    · simpa [y, hne.symm] using agrees j.val (by simp)

/-- A half-length information set over a four-letter alphabet can occur on every
half of the coordinates only for at most six sites. -/
theorem quaternary_half_projection_bound {m : ℕ} {X : Type*}
    (code : X → Fin (2 * m) → (ZMod 2 × ZMod 2)) (zero : X)
    (hz : ∀ i, code zero i = 0) (hm : 2 ≤ m)
    (full : ∀ S : Finset (Fin (2 * m)), S.card = m →
      Function.Bijective (fun x : X => fun i : S => code x i)) : m ≤ 3 := by
  classical
  obtain ⟨B, _, hB⟩ := Finset.exists_subset_card_eq
    (s := (Finset.univ : Finset (Fin (2 * m)))) (n := m - 2) (by simp; omega)
  let X' := {x : X // ∀ j ∈ B, code x j = 0}
  have hsize : Fintype.card ↥Bᶜ = m + 2 := by
    rw [Fintype.card_coe, Finset.card_compl, Fintype.card_fin, hB]
    omega
  have hpair (i j : ↥Bᶜ) (hij : i ≠ j) :
      Function.Bijective (fun x : X' => (code x.val i, code x.val j)) := by
    apply shorten_pair code B i j hij
    apply full
    have hne : i.val ≠ j.val := fun e => hij (Subtype.ext e)
    have hi : i.val ∉ B := Finset.mem_compl.mp i.property
    have hj : j.val ∉ B := Finset.mem_compl.mp j.property
    rw [Finset.card_insert_of_notMem (by simp [hne, hi]), Finset.card_insert_of_notMem hj, hB]
    omega
  have h := pair_projection_bound (fun (x : X') (i : ↥Bᶜ) => code x.val i)
    ⟨zero, fun j _ => hz j⟩ (fun i => hz i) (by omega) hpair
  rw [hsize, Fintype.card_prod, ZMod.card] at h
  omega

private def pairedCode {n : ℕ} (Q : Fin n → Fin n → ZMod 2) (x : Fin n → ZMod 2)
    (i : Fin n) : ZMod 2 × ZMod 2 :=
  (x i, ∑ j, ((if j < i then Q j i else 0) + (if i < j then Q i j else 0)) * x j)

/-- Four or more qubits per half preclude maximal graph-state Schmidt rank on
every balanced cut, for arbitrary upper-triangular phase data. -/
theorem graph_has_nonmaximal_balanced_cut {m : ℕ} (hm : 4 ≤ m)
    (Q : Fin (2 * m) → Fin (2 * m) → ZMod 2) :
    ∃ S : Finset (Fin (2 * m)), S.card = m ∧ (crossingAdjacency Q S).rank < m := by
  classical
  by_contra! hall
  have small := quaternary_half_projection_bound (pairedCode Q) (fun _ => 0)
    (fun i => by simp [pairedCode]) (by omega : 2 ≤ m)
  apply (show ¬ m ≤ 3 by omega)
  apply small
  intro S hS
  have hSc : Sᶜ.card = m := by rw [Finset.card_compl, Fintype.card_fin, hS]; omega
  let B := crossingAdjacency Q Sᶜ
  have hr : m ≤ B.rank := hall Sᶜ hSc
  have hdim := B.mulVecLin.finrank_range_add_finrank_ker
  change B.rank + Module.finrank (ZMod 2) B.mulVecLin.ker = _ at hdim
  rw [Module.finrank_pi, Fintype.card_coe, hSc] at hdim
  have hker : B.mulVecLin.ker = ⊥ := Submodule.finrank_eq_zero.mp (by omega)
  apply (Fintype.bijective_iff_injective_and_card _).2
  refine ⟨?_, ?_⟩
  · intro x y h
    have same (i : S) : x i = y i := congrArg Prod.fst (congrFun h i)
    have hcomp : (fun j : ↥Sᶜ => x j) = (fun j : ↥Sᶜ => y j) := by
      apply (LinearMap.ker_eq_bot.mp hker)
      funext i
      have hi : i.val ∈ S := by simpa using i.property
      have he := congrArg Prod.snd (congrFun h ⟨i.val, hi⟩)
      dsimp [pairedCode] at he
      rw [← Finset.sum_add_sum_compl S, ← Finset.sum_add_sum_compl S] at he
      have hwithin : ∀ j ∈ S, x j = y j := fun j hj => same ⟨j, hj⟩
      let weight (j : Fin (2 * m)) : ZMod 2 :=
        (if j < i.val then Q j i.val else 0) + (if i.val < j then Q i.val j else 0)
      have main : (∑ j ∈ S, weight j * x j) = ∑ j ∈ S, weight j * y j :=
        Finset.sum_congr rfl fun j hj => congrArg (fun z => weight j * z) (hwithin j hj)
      change (∑ j ∈ S, weight j * x j) + _ = (∑ j ∈ S, weight j * y j) + _ at he
      rw [main] at he
      have hcross := add_left_cancel he
      change (∑ j : ↥Sᶜ, B i j * x j) = ∑ j : ↥Sᶜ, B i j * y j
      change (∑ j : ↥Sᶜ, weight j * x j) = ∑ j : ↥Sᶜ, weight j * y j
      rw [Finset.sum_coe_sort Sᶜ (fun j => weight j * x j),
        Finset.sum_coe_sort Sᶜ (fun j => weight j * y j)]
      exact hcross
    funext i
    by_cases hi : i ∈ S
    · exact same ⟨i, hi⟩
    · exact congrFun hcomp ⟨i, Finset.mem_compl.mpr hi⟩
  · simp [hS, ZMod.card, pow_mul]

/-- On eight or more sites, no binary graph phase attains maximal Schmidt rank
on all bisections, for either of the two exact transformer realizations. -/
theorem graph_transformers_miss_a_balanced_cut {m : ℕ} (hm : 4 ≤ m)
    (Q : Fin (2 * m) → Fin (2 * m) → ZMod 2) :
    ∃ S : Finset (Fin (2 * m)), S.card = m ∧
      (bipartitionMatrix S (quadraticPhaseTransformer Q).eval).rank < 2 ^ m ∧
      (bipartitionMatrix S (quadraticPhaseLinearTransformer Q).eval).rank < 2 ^ m := by
  obtain ⟨S, hS, h⟩ := graph_has_nonmaximal_balanced_cut hm Q
  refine ⟨S, hS, ?_⟩
  rw [quadraticPhaseTransformer_cutRank, quadraticPhaseLinearTransformer_cutRank]
  exact ⟨Nat.pow_lt_pow_right (by decide) h, Nat.pow_lt_pow_right (by decide) h⟩

/-! ### Six-site attainment -/

private def codeSupport {n : ℕ} (Q : Fin n → Fin n → ZMod 2) (x : Fin n → ZMod 2) :
    Finset (Fin n) := Finset.univ.filter fun i => pairedCode Q x i ≠ 0

private theorem full_rank_of_distance {m : ℕ} (Q : Fin (2 * m) → Fin (2 * m) → ZMod 2)
    (distance : ∀ x : Fin (2 * m) → ZMod 2, x ≠ 0 → m < (codeSupport Q x).card)
    (S : Finset (Fin (2 * m))) (hS : S.card = m) : (crossingAdjacency Q S).rank = m := by
  classical
  let B := crossingAdjacency Q S
  have hker : B.mulVecLin.ker = ⊥ := by
    apply eq_bot_iff.mpr
    intro u hu
    let x (j : Fin (2 * m)) := if h : j ∈ S then u ⟨j, h⟩ else 0
    have hx (j : S) : x j = u j := by simp [x, j.property]
    have hs : codeSupport Q x ⊆ S := by
      intro i hi
      by_contra hni
      obtain hh := congrFun (LinearMap.mem_ker.mp hu) ⟨i, Finset.mem_compl.mpr hni⟩
      apply (Finset.mem_filter.mp hi).2
      apply Prod.ext (by simp [pairedCode, x, hni])
      let w (j : Fin (2 * m)) := (if j < i then Q j i else 0) + (if i < j then Q i j else 0)
      change (∑ j, w j * x j) = 0
      rw [← Finset.sum_add_sum_compl S]
      have hz : ∑ j ∈ Sᶜ, w j * x j = 0 :=
        Finset.sum_eq_zero fun j hj => by simp [x, Finset.mem_compl.mp hj]
      rw [hz, add_zero, ← Finset.sum_coe_sort S (fun j => w j * x j)]
      simp_rw [hx]
      exact hh
    have hx0 : x = 0 := by
      by_contra h
      exact (distance x h).not_ge ((Finset.card_le_card hs).trans_eq hS)
    change u = 0
    funext j
    rw [← hx, hx0]
    rfl
  have hr := B.mulVecLin.finrank_range_add_finrank_ker
  change B.rank + Module.finrank (ZMod 2) B.mulVecLin.ker = _ at hr
  have hk0 : Module.finrank (ZMod 2) B.mulVecLin.ker = 0 := Submodule.finrank_eq_zero.mpr hker
  rw [hk0, Nat.add_zero, Module.finrank_pi, Fintype.card_coe, hS] at hr
  exact hr

/-- The six-site wheel: five rim vertices form a cycle and vertex five is adjacent to each. -/
def sixWheel (i j : Fin 6) : ZMod 2 :=
  if i ≠ j ∧ (i = 5 ∨ j = 5 ∨ (i.val + 1) % 5 = j.val ∨ (j.val + 1) % 5 = i.val) then 1 else 0

set_option maxRecDepth 16000 in
private theorem sixWheel_distance :
    ∀ x : Fin 6 → ZMod 2, x ≠ 0 → 3 < (codeSupport sixWheel x).card := by decide

/-- The six-qubit wheel attains maximal Schmidt rank eight at all twenty
three-versus-three cuts, under both exact transformer realizations. -/
theorem sixWheel_all_balanced_cuts (S : Finset (Fin 6)) (hS : S.card = 3) :
    (bipartitionMatrix S (quadraticPhaseTransformer sixWheel).eval).rank = 8 ∧
    (bipartitionMatrix S (quadraticPhaseLinearTransformer sixWheel).eval).rank = 8 := by
  have h := full_rank_of_distance (m := 3) sixWheel sixWheel_distance S hS
  rw [quadraticPhaseTransformer_cutRank, quadraticPhaseLinearTransformer_cutRank, h]
  exact ⟨rfl, rfl⟩

end RigorousNN.Autoregressive
