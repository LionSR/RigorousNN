/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
module

public import RigorousNN.Autoregressive.Evidence.DictionaryCounting
public import RigorousNN.Autoregressive.Evidence.DictionaryAlignment
public import Mathlib.InformationTheory.Hamming
public import Mathlib.Data.Fintype.Card

/-!
# Error probability for an exact public dictionary with one flipped address bit

Given the request indices and noise coordinates, all ordered databases of
distinct binary keys are equiprobable. The exact lookup and every subsequent
clean hop are correct when the noisy first lookup has no competing stored
key in its Hamming radius-one ball.
-/

@[expose] public section

namespace RigorousNN.Autoregressive.DictionaryBall

variable {I : Type*} [Fintype I] [DecidableEq I]

/-- Complement one coordinate of a binary key. -/
def flip (x : I → Bool) (i : I) : I → Bool := Function.update x i (!x i)

omit [Fintype I] in
private theorem flip_ne (x : I → Bool) (i : I) : flip x i ≠ x := by
  intro e
  have h := congrFun e i
  simp [flip] at h

/-- Flipping a coordinate has Hamming distance exactly one. -/
theorem hammingDist_flip (x : I → Bool) (i : I) : hammingDist x (flip x i) = 1 := by
  have eq : Finset.univ.filter (fun j => x j ≠ flip x i j) = {i} := by
    apply Finset.ext
    intro j
    rw [Finset.mem_filter, Finset.mem_singleton]
    simp only [Finset.mem_univ, true_and]
    by_cases h : j = i
    · subst j
      simp [flip]
    · simp [flip, h]
  simp [hammingDist, eq]

omit [Fintype I] in
private theorem flip_injective (x : I → Bool) : Function.Injective (flip x) := by
  intro i j e
  by_contra h
  have he := congrFun e i
  simp [flip, h] at he

private theorem eq_flip_of_dist_one (x y : I → Bool) (one : hammingDist x y = 1) :
    ∃ i, y = flip x i := by
  obtain ⟨i, diff⟩ := Finset.card_eq_one.mp one
  change Finset.univ.filter (fun j => x j ≠ y j) = {i} at diff
  have hj (j) : x j ≠ y j ↔ j = i := by
    have h := Finset.ext_iff.mp diff j
    simpa using h
  refine ⟨i, funext (fun j => ?_)⟩
  by_cases h : j = i
  · subst j
    have ne := (hj i).mpr rfl
    change y i = Function.update x i (!x i) i
    rw [Function.update_self]
    cases hx : x i <;> cases hy : y i <;> simp_all
  · have eq : x j = y j := by by_contra ne; exact h ((hj j).mp ne)
    simp [flip, h, eq]

/-- The closed binary Hamming ball of radius one has dimension plus one keys. -/
theorem card_ball (x : I → Bool) :
    (Finset.univ.filter (fun y : I → Bool => hammingDist x y ≤ 1)).card = Fintype.card I + 1 := by
  have ball : Finset.univ.filter (fun y : I → Bool => hammingDist x y ≤ 1) =
      insert x (Finset.univ.image (flip x)) := by
    ext y
    simp only [Finset.mem_filter, Finset.mem_univ, true_and, Finset.mem_insert, Finset.mem_image]
    constructor
    · intro hy
      by_cases h : hammingDist x y = 0
      · exact Or.inl (hammingDist_eq_zero.mp h).symm
      · obtain ⟨i, hi⟩ := eq_flip_of_dist_one x y (by omega)
        exact Or.inr ⟨i, hi.symm⟩
    · rintro (rfl | ⟨i, rfl⟩)
      · simp
      · exact (hammingDist_flip x i).le
  have nonmem : x ∉ Finset.univ.image (flip x) := by
    rintro hx
    obtain ⟨i, _, hi⟩ := Finset.mem_image.mp hx
    exact flip_ne x i hi
  rw [ball, Finset.card_insert_of_notMem nonmem,
    Finset.card_image_of_injective _ (flip_injective x), Finset.card_univ]

/-- Removing the one-flip target from the received radius-one ball leaves
exactly one competing key per address coordinate. -/
theorem collision_card (x received : I → Bool) (h : hammingDist received x = 1) :
    ((Finset.univ.filter (fun y : I → Bool => hammingDist received y ≤ 1)).erase x).card =
      Fintype.card I := by
  have hx : x ∈ Finset.univ.filter (fun y : I → Bool => hammingDist received y ≤ 1) := by simp [h]
  rw [Finset.card_erase_of_mem hx, card_ball]
  omega

/-- The received address itself is among the possible competing keys. -/
theorem received_mem_collisions (x received : I → Bool) (h : hammingDist received x = 1) :
    received ∈ (Finset.univ.filter (fun y : I → Bool => hammingDist received y ≤ 1)).erase x := by
  have ne : received ≠ x := fun eq => by simp [eq] at h
  simp [ne]

/-- After removing the strictly closer received address as well, exactly
`dimension − 1` possible keys tie the target at distance one. -/
theorem tied_card (x received : I → Bool) (h : hammingDist received x = 1) :
    (((Finset.univ.filter (fun y : I → Bool => hammingDist received y ≤ 1)).erase x).erase
      received).card = Fintype.card I - 1 := by
  rw [Finset.card_erase_of_mem (received_mem_collisions x received h), collision_card x received h]

end RigorousNN.Autoregressive.DictionaryBall

namespace RigorousNN.Autoregressive.DictionaryRadius

open scoped BigOperators
open DictionaryBall DictionaryCounting

abbrev Key (d : ℕ) := Fin d → Bool
abbrev Database (n d : ℕ) := Fin n ↪ Key d

/-- Some requested noisy word has a nontarget stored key in its radius-one ball. -/
def collision {n d k : ℕ} (target : Fin k → Fin n) (bit : Fin k → Fin d)
    (e : Database n d) : Prop :=
  ∃ t j, j ≠ target t ∧ hammingDist (flip (e (target t)) (bit t)) (e j) ≤ 1

instance {n d k : ℕ} (target : Fin k → Fin n) (bit : Fin k → Fin d)
    (e : Database n d) : Decidable (collision target bit e) := by
  unfold collision
  infer_instance

/-- Search for an exact key first, then choose a stored key in the radius-one
ball. The choice only matters when several candidates occur. -/
noncomputable def lookup {n d : ℕ} (e : Database n d) (w : Key d) : Option (Fin n) :=
  if eq : ∃ i, e i = w then some eq.choose
  else if near : ∃ i, hammingDist w (e i) ≤ 1 then some near.choose else none

/-- An exact pointer to a stored key resolves to its unique row. -/
theorem lookup_exact {n d : ℕ} (e : Database n d) (i : Fin n) : lookup e (e i) = some i := by
  classical
  have hit : ∃ j, e j = e i := ⟨i, rfl⟩
  exact (dite_eq_left hit).trans (congrArg some (e.injective hit.choose_spec))

private theorem lookup_unique {n d : ℕ} (e : Database n d) (w : Key d) (i : Fin n)
    (near : hammingDist w (e i) ≤ 1) (unique : ∀ j, hammingDist w (e j) ≤ 1 → j = i) :
    lookup e w = some i := by
  classical
  by_cases hit : ∃ j, e j = w
  · rw [lookup, dite_eq_left hit]
    exact congrArg some (unique hit.choose (by simp [hit.choose_spec]))
  · have good : ∃ j, hammingDist w (e j) ≤ 1 := ⟨i, near⟩
    rw [lookup, dite_eq_right hit, dite_eq_left good]
    exact congrArg some (unique good.choose good.choose_spec)

/-- Follow pointers supplied by a retrieved record; once its row is correct,
all subsequent clean addresses resolve by exact match. -/
noncomputable def follow {n d : ℕ} (e : Database n d) (next : Fin n → Fin n) :
    ℕ → Option (Fin n) → Option (Fin n)
  | 0, state => state
  | h + 1, state => follow e next h (state.bind fun row => lookup e (e (next row)))

/-- In a collision-free workload, every noisy lookup and every subsequent
clean pointer hop recovers the claimed row for every request. -/
theorem recover_all_hops {n d k : ℕ} (e : Database n d) (target : Fin k → Fin n)
    (bit : Fin k → Fin d) (next : Fin n → Fin n) (noclash : ¬ collision target bit e)
    (t : Fin k) (h : ℕ) :
    follow e next h (lookup e (flip (e (target t)) (bit t))) =
      some (next^[h] (target t)) := by
  have start : lookup e (flip (e (target t)) (bit t)) = some (target t) := by
    apply lookup_unique
    · rw [hammingDist_comm, hammingDist_flip]
    · intro j hj
      by_contra neq
      exact noclash ⟨t, j, neq, hj⟩
  have run (m : ℕ) (row : Fin n) : follow e next m (some row) = some (next^[m] row) := by
    induction m generalizing row with
    | zero => rfl
    | succ m ih =>
      simp only [follow, Option.bind_some, lookup_exact, ih, Function.iterate_succ_apply]
  rw [start]
  exact run h (target t)

/-- Counting error before division by the number of ordered dictionaries.
Requests and bit flips are fixed externally; rows may be requested repeatedly. -/
theorem radius_one_count {n d k : ℕ} (target : Fin k → Fin n) (bit : Fin k → Fin d) :
    (Finset.univ.filter (collision target bit)).card * (2 ^ d - 1) ≤
      Fintype.card (Database n d) * k * (n - 1) * d := by
  classical
  let B (t : Fin k) (u : Key d) :=
    (Finset.univ.filter fun y : Key d => hammingDist (flip u (bit t)) y ≤ 1).erase u
  have clear (t u) : u ∉ B t u := Finset.notMem_erase _ _
  have small (t u) : (B t u).card ≤ d := by
    have h : hammingDist (flip u (bit t)) u = 1 := by
      rw [hammingDist_comm, hammingDist_flip]
    exact (collision_card u _ h).trans_le (Fintype.card_fin _).le
  have equiv (e : Database n d) : collision target bit e ↔
      ∃ t j, j ≠ target t ∧ e j ∈ B t (e (target t)) := by
    constructor
    · rintro ⟨t, j, hj, hh⟩
      refine ⟨t, j, hj, Finset.mem_erase.mpr ⟨fun h => hj (e.injective h), ?_⟩⟩
      exact Finset.mem_filter.mpr ⟨Finset.mem_univ _, hh⟩
    · rintro ⟨t, j, hj, hh⟩
      exact ⟨t, j, hj,(Finset.mem_filter.mp (Finset.mem_erase.mp hh).2).2⟩
  have events : Finset.univ.filter (collision target bit) =
      Finset.univ.filter (fun e : Database n d => ∃ t j, j ≠ target t ∧ e j ∈ B t (e (target t))) :=
    Finset.filter_congr fun e _ => equiv e
  rw [events]
  simpa [Key, Database, Fintype.card_bool] using workload_collision_count target B d clear small

/-- This form includes all independently sampled noise patterns or request
plans in the probability space. The conditional theorem holds for each plan. -/
theorem independent_plan_count {n d k : ℕ} {Ω : Type*} [Fintype Ω]
    (target : Ω → Fin k → Fin n) (bit : Ω → Fin k → Fin d) :
    (Finset.univ.filter (fun z : Ω × Database n d => collision (target z.1) (bit z.1) z.2)).card *
      (2 ^ d - 1) ≤ Fintype.card (Ω × Database n d) * k * (n - 1) * d := by
  classical
  have total :
      (Finset.univ.filter (fun z : Ω × Database n d => collision (target z.1) (bit z.1) z.2)).card =
        ∑ w : Ω, (Finset.univ.filter (collision (target w) (bit w))).card := by
    simp only [Finset.card_filter, Fintype.sum_prod_type]
  rw [total, Finset.sum_mul]
  calc
    _ ≤ ∑ _w : Ω, Fintype.card (Database n d) * k * (n - 1) * d :=
      Finset.sum_le_sum fun w _ => radius_one_count (target w) (bit w)
    _ = _ := by simp [Fintype.card_prod]; ring

/-- Cross-multiplied counts give the usual fraction of bad databases. -/
theorem radius_one_fraction {n d k : ℕ} (target : Fin k → Fin n) (bit : Fin k → Fin d)
    (nonempty : 0 < Fintype.card (Database n d)) (positive : 0 < 2 ^ d - 1) :
    ((Finset.univ.filter (collision target bit)).card : ℚ) / Fintype.card (Database n d) ≤
      ((k * (n - 1) * d : ℕ) : ℚ) / (2 ^ d - 1 : ℕ) := by
  rw [div_le_div_iff₀ (by exact_mod_cast nonempty) (by exact_mod_cast positive)]
  have b := radius_one_count target bit
  rw [show Fintype.card (Database n d) * k * (n - 1) * d =
    (k * (n - 1) * d) * Fintype.card (Database n d) by ring] at b
  exact_mod_cast b

/-- More indexed blocks than damaged coordinates guarantees an exact subkey match. -/
theorem exists_clean_subkey {ι B A : Type*} [Fintype B] (block : ι → B)
    (damaged : Finset ι) (x query : ι → A) (hcopy : ∀ i ∉ damaged, x i = query i)
    (hsize : damaged.card < Fintype.card B) :
    ∃ b : B, ∀ i, block i = b → x i = query i := by
  classical
  have hproper : damaged.image block ≠ Finset.univ := by
    intro heq
    have hle := Finset.card_image_le (s := damaged) (f := block)
    rw [heq, Finset.card_univ] at hle
    exact (not_lt_of_ge hle) hsize
  have hex : ¬ ∀ b, b ∈ damaged.image block :=
    fun hall => hproper (Finset.eq_univ_iff_forall.mpr hall)
  push Not at hex
  obtain ⟨b, hb⟩ := hex
  refine ⟨b, fun i hi => hcopy i fun hd => hb ?_⟩
  exact Finset.mem_image.mpr ⟨i, hd, hi⟩

end RigorousNN.Autoregressive.DictionaryRadius
