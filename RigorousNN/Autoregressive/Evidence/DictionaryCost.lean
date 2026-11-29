/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
module

public import RigorousNN.Autoregressive.Evidence.PublicDictionary

/-!
# Logical operation count for exact-first dictionary lookup

A raw exact hit costs one lookup. A miss costs the initial lookup, one
neighbor probe per address bit, and one verification per candidate row. Each
subsequent clean pointer hop adds one exact lookup.
-/

@[expose] public section

namespace RigorousNN.Autoregressive.DictionaryRadius

open DictionaryBall DictionaryCounting
open scoped BigOperators

/-- At least one received corrupted address exactly equals a stored address. -/
def initialHit {n d k : ℕ} (target : Fin k → Fin n) (bit : Fin k → Fin d)
    (e : Database n d) : Prop :=
  ∃ t j, e j = flip (e (target t)) (bit t)

instance {n d k : ℕ} (target : Fin k → Fin n) (bit : Fin k → Fin d)
    (e : Database n d) : Decidable (initialHit target bit e) := by
  unfold initialHit
  infer_instance

private theorem key_ne_flip {d : ℕ} (x : Key d) (i : Fin d) : x ≠ flip x i := by
  intro he
  have hh := hammingDist_flip x i
  rw [← he, hammingDist_self] at hh
  omega

/-- The exact-hit exception has one potentially offending key, the
corrupted address itself, for each target and noise coordinate. -/
theorem initial_hit_count {n d k : ℕ} (target : Fin k → Fin n) (bit : Fin k → Fin d) :
    (Finset.univ.filter (initialHit target bit)).card * (2 ^ d - 1) ≤
      Fintype.card (Database n d) * k * (n - 1) := by
  classical
  let B (t : Fin k) (x : Key d) : Finset (Key d) := {flip x (bit t)}
  have clear (t x) : x ∉ B t x := by simpa [B] using key_ne_flip x (bit t)
  have small (t x) : (B t x).card ≤ 1 := by simp [B]
  have equiv (e : Database n d) : initialHit target bit e ↔
      ∃ t j, j ≠ target t ∧ e j ∈ B t (e (target t)) := by
    constructor
    · rintro ⟨t, j, he⟩
      refine ⟨t, j, ?_, by simpa [B] using he⟩
      rintro rfl
      exact key_ne_flip _ _ he
    · rintro ⟨t, j, _, he⟩
      exact ⟨t, j, by simpa [B] using he⟩
  have eq := Finset.filter_congr (s := Finset.univ) (fun e _ => equiv e)
  rw [eq]
  simpa [Key, Database, Fintype.card_bool] using workload_collision_count target B 1 clear small

/-- Rows which must be verified after missing the initial exact lookup. -/
def candidates {n d : ℕ} (e : Database n d) (w : Key d) : Finset (Fin n) :=
  Finset.univ.filter (fun j => hammingDist w (e j) ≤ 1)

/-- Total exact checks, neighbor probes, candidate verifications, and clean
pointer lookups for all requests. -/
def logicalOps {n d k : ℕ} (e : Database n d) (target : Fin k → Fin n)
    (bit : Fin k → Fin d) (h : ℕ) : ℕ :=
  ∑ t, ((if ∃ j, e j = flip (e (target t)) (bit t) then 1
    else 1 + d + (candidates e (flip (e (target t)) (bit t))).card) + h)

/-- A raw exact hit for a one-bit corruption is already a nontarget collision. -/
theorem collision_of_initialHit {n d k : ℕ} (e : Database n d) (target : Fin k → Fin n)
    (bit : Fin k → Fin d) (hit : initialHit target bit e) : collision target bit e := by
  obtain ⟨t, j, he⟩ := hit
  refine ⟨t, j, ?_, by simp [he]⟩
  rintro rfl
  exact key_ne_flip _ _ he

private theorem target_mem_candidates {n d k : ℕ} (e : Database n d) (target : Fin k → Fin n)
    (bit : Fin k → Fin d) (t : Fin k) :
    target t ∈ candidates e (flip (e (target t)) (bit t)) := by
  apply Finset.mem_filter.mpr
  exact ⟨Finset.mem_univ _, by rw [hammingDist_comm, hammingDist_flip]⟩

/-- Collision-free requests each use `d+h+2` logical operations. -/
theorem logicalOps_eq_of_no_collision {n d k : ℕ} (e : Database n d) (target : Fin k → Fin n)
    (bit : Fin k → Fin d) (h : ℕ) (hfree : ¬ collision target bit e) :
    logicalOps e target bit h = k * (d + h + 2) := by
  have noHit : ¬ initialHit target bit e :=
    fun hh => hfree (collision_of_initialHit e target bit hh)
  have cost (t : Fin k) : (candidates e (flip (e (target t)) (bit t))).card = 1 := by
    apply Finset.card_eq_one.mpr
    refine ⟨target t, Finset.ext (fun j => ?_)⟩
    rw [Finset.mem_singleton]
    constructor
    · intro hj
      by_contra ne
      exact hfree ⟨t, j, ne, (Finset.mem_filter.mp hj).2⟩
    · rintro rfl
      exact target_mem_candidates e target bit t
  have miss (t : Fin k) : ¬ ∃ j, e j = flip (e (target t)) (bit t) :=
    fun ⟨j, he⟩ => noHit ⟨t, j, he⟩
  simp [logicalOps, miss, cost, Nat.add_comm, Nat.add_assoc, Nat.add_left_comm]

/-- Without an initial exact hit, every request verifies at least its target. -/
theorem logicalOps_ge_of_no_initialHit {n d k : ℕ} (e : Database n d) (target : Fin k → Fin n)
    (bit : Fin k → Fin d) (h : ℕ) (hmiss : ¬ initialHit target bit e) :
    k * (d + h + 2) ≤ logicalOps e target bit h := by
  have miss (t : Fin k) : ¬ ∃ j, e j = flip (e (target t)) (bit t) :=
    fun ⟨j, he⟩ => hmiss ⟨t, j, he⟩
  calc
    _ = ∑ _t : Fin k, (d + h + 2) := by simp
    _ ≤ _ := by
      unfold logicalOps
      apply Finset.sum_le_sum
      intro t _
      simp only [miss t, ↓reduceIte]
      have pos := Finset.card_pos.mpr ⟨target t, target_mem_candidates e target bit t⟩
      omega

/-- Meeting a budget strictly below the nominal workload requires at least
one raw exact hit. -/
theorem initialHit_of_under_budget {n d k budget : ℕ} (e : Database n d)
    (target : Fin k → Fin n) (bit : Fin k → Fin d) (h : ℕ)
    (low : budget < k * (d + h + 2)) (ok : logicalOps e target bit h ≤ budget) :
    initialHit target bit e := by
  by_contra miss
  exact (Nat.not_le_of_gt low) ((logicalOps_ge_of_no_initialHit e target bit h miss).trans ok)

/-- A budget below the nominal workload succeeds on no more dictionaries
than the one-address exact-hit count. -/
theorem under_budget_count {n d k budget : ℕ} (target : Fin k → Fin n)
    (bit : Fin k → Fin d) (h : ℕ) (low : budget < k * (d + h + 2)) :
    (Finset.univ.filter (fun e : Database n d => logicalOps e target bit h ≤ budget)).card *
      (2 ^ d - 1) ≤ Fintype.card (Database n d) * k * (n - 1) := by
  have sub : Finset.univ.filter (fun e : Database n d => logicalOps e target bit h ≤ budget) ⊆
      Finset.univ.filter (initialHit target bit) := by
    intro e he
    exact Finset.mem_filter.mpr ⟨Finset.mem_univ _, initialHit_of_under_budget e target bit h low
      (Finset.mem_filter.mp he).2⟩
  exact (Nat.mul_le_mul_right _ (Finset.card_le_card sub)).trans (initial_hit_count target bit)

/-- Workloads that return every requested pointer endpoint within the stated
logical-lookup and value-visit budgets. The pointer graph may depend on the database. -/
noncomputable def accepted {n d k : ℕ} (target : Fin k → Fin n) (bit : Fin k → Fin d)
    (next : Database n d → Fin n → Fin n) (h keyCap valueCap : ℕ) : Finset (Database n d) := by
  classical
  exact Finset.univ.filter fun e => logicalOps e target bit h ≤ keyCap ∧
    k * (h + 1) ≤ valueCap ∧ ∀ t, follow e (next e) h (lookup e (flip (e (target t)) (bit t))) =
      some ((next e)^[h] (target t))

/-- The radius-one collision bound also controls all failures of an
entire workload whenever its collision-free path fits both budgets. -/
theorem rejected_count_of_budgets {n d k h keyCap valueCap : ℕ}
    (target : Fin k → Fin n) (bit : Fin k → Fin d) (next : Database n d → Fin n → Fin n)
    (key : k * (d + h + 2) ≤ keyCap) (visits : k * (h + 1) ≤ valueCap) :
    (Finset.univ \ accepted target bit next h keyCap valueCap).card * (2 ^ d - 1) ≤
      Fintype.card (Database n d) * k * (n - 1) * d := by
  classical
  have sub : (Finset.univ \ accepted target bit next h keyCap valueCap) ⊆
      Finset.univ.filter (collision target bit) := by
    intro e he
    refine Finset.mem_filter.mpr ⟨Finset.mem_univ _, ?_⟩
    by_contra good
    apply (Finset.mem_sdiff.mp he).2
    exact Finset.mem_filter.mpr ⟨Finset.mem_univ _, (logicalOps_eq_of_no_collision e target bit h
      good).le.trans key, visits, fun t => recover_all_hops e target bit (next e) good t h⟩
  exact (Nat.mul_le_mul_right _ (Finset.card_le_card sub)).trans (radius_one_count target bit)

/-- Below the ordinary miss-path budget, success requires an exact hit on
a corrupted address. Each request has just one such exceptional word. -/
theorem accepted_count_of_below_cost {n d k h keyCap valueCap : ℕ}
    (target : Fin k → Fin n) (bit : Fin k → Fin d) (next : Database n d → Fin n → Fin n)
    (low : keyCap < k * (d + h + 2)) :
    (accepted target bit next h keyCap valueCap).card * (2 ^ d - 1) ≤
      Fintype.card (Database n d) * k * (n - 1) := by
  classical
  have sub : accepted target bit next h keyCap valueCap ⊆
      Finset.univ.filter (initialHit target bit) :=
    fun e he => Finset.mem_filter.mpr ⟨Finset.mem_univ _, initialHit_of_under_budget e target bit h
      low (Finset.mem_filter.mp he).2.1⟩
  exact (Nat.mul_le_mul_right _ (Finset.card_le_card sub)).trans (initial_hit_count target bit)

/-- With 32-bit keys, three clean hops and the two benchmark caps, requests
at the integer budget cutoff have a bad fraction at most
`16,775,168 / (2^32-1)`. -/
theorem logical_64_rejected {n : ℕ} (hn : n = 8192) (target : Fin 64 → Fin n)
    (bit : Fin 64 → Fin 32)
    (next : Database n 32 → Fin n → Fin n) :
    (Finset.univ \ accepted target bit next 3 2400 1500).card * 4294967295 ≤
      Fintype.card (Database n 32) * 16775168 := by
  have h := rejected_count_of_budgets target bit next (by decide : 64 * (32 + 3 + 2) ≤ 2400)
    (by decide : 64 * (3 + 1) ≤ 1500)
  simpa only [Nat.mul_assoc, show n - 1 = 8191 by omega,
    show (2 : ℕ) ^ 32 - 1 = 4294967295 by decide,
    show 64 * (8191 * 32) = 16775168 by decide] using h

/-- One more request costs 2405 ordinary logical key operations. Its success
fraction under the 2400-key-operation cap is at most `532,415 / (2^32-1)`. -/
theorem logical_65_accepted {n : ℕ} (hn : n = 8192) (target : Fin 65 → Fin n)
    (bit : Fin 65 → Fin 32)
    (next : Database n 32 → Fin n → Fin n) :
    (accepted target bit next 3 2400 1500).card * 4294967295 ≤
      Fintype.card (Database n 32) * 532415 := by
  have h := accepted_count_of_below_cost (valueCap := 1500) target bit next
    (by decide : 2400 < 65 * (32 + 3 + 2))
  simpa only [Nat.mul_assoc, show n - 1 = 8191 by omega,
    show (2 : ℕ) ^ 32 - 1 = 4294967295 by decide,
    show 65 * 8191 = 532415 by decide] using h

private theorem thousand_bound (a b : ℕ) (h : a * 4294967295 ≤ b * 3071625) :
    a * 1000 ≤ b := by
  apply Nat.le_of_mul_le_mul_right (c := 4294967295) _ (by decide)
  calc
    a * 1000 * 4294967295 = a * 4294967295 * 1000 := Nat.mul_right_comm _ _ _
    _ ≤ b * 3071625 * 1000 := Nat.mul_le_mul_right _ h
    _ ≤ b * 4294967295 := by
      rw [Nat.mul_assoc]
      exact Nat.mul_le_mul_left _ (by decide)

/-- Every larger workload either exceeds 1500 value visits or needs an
exceptional initial hash hit. Its admissible fraction is at most one in a
thousand, uniformly over all externally fixed requests and flipped bits. -/
theorem logical_above_64 {n k : ℕ} (hn : n = 8192) (large : 64 < k) (target : Fin k → Fin n)
    (bit : Fin k → Fin 32) (next : Database n 32 → Fin n → Fin n) :
    (accepted target bit next 3 2400 1500).card * 1000 ≤ Fintype.card (Database n 32) := by
  classical
  by_cases visits : k * 4 ≤ 1500
  · have small : k ≤ 375 := by omega
    have low : 2400 < k * (32 + 3 + 2) := by omega
    have b := accepted_count_of_below_cost (valueCap := 1500) target bit next low
    have c := Nat.mul_le_mul_right (n - 1)
      (Nat.mul_le_mul_left (Fintype.card (Database n 32)) small)
    have hb : (accepted target bit next 3 2400 1500).card * 4294967295 ≤
        Fintype.card (Database n 32) * 3071625 := by
      simpa only [Nat.mul_assoc, show n - 1 = 8191 by omega,
        show (2 : ℕ) ^ 32 - 1 = 4294967295 by decide,
        show 375 * 8191 = 3071625 by decide] using b.trans c
    exact thousand_bound _ _ hb
  · have emp : accepted target bit next 3 2400 1500 = ∅ := by
      apply Finset.eq_empty_iff_forall_notMem.mpr
      exact fun _ he => visits (Finset.mem_filter.mp he).2.2.1
    simp [emp]

end RigorousNN.Autoregressive.DictionaryRadius

namespace RigorousNN.Autoregressive.DictionaryRadius

open DictionaryBall

/-- Requests which save the score of their sole candidate. -/
def singletonSkips {n d k : ℕ} (e : Database n d) (target : Fin k → Fin n)
    (bit : Fin k → Fin d) : Finset (Fin k) :=
  Finset.univ.filter fun t => (¬ ∃ j, e j = flip (e (target t)) (bit t)) ∧
    (candidates e (flip (e (target t)) (bit t))).card = 1

/-- Exact-first lookup with a direct return on singleton candidate buckets. -/
def singletonOps {n d k : ℕ} (e : Database n d) (target : Fin k → Fin n)
    (bit : Fin k → Fin d) (h : ℕ) : ℕ :=
  logicalOps e target bit h - (singletonSkips e target bit).card

/-- Collision-free singleton-direct retrieval saves one verification per request. -/
theorem singletonOps_eq_of_no_collision {n d k : ℕ} (e : Database n d)
    (target : Fin k → Fin n) (bit : Fin k → Fin d) (h : ℕ) (good : ¬ collision target bit e) :
    singletonOps e target bit h = k * (d + h + 1) := by
  have full : singletonSkips e target bit = Finset.univ := by
    apply Finset.eq_univ_of_forall
    intro t
    apply Finset.mem_filter.mpr
    refine ⟨Finset.mem_univ _, ?_, ?_⟩
    · rintro ⟨j, he⟩
      exact good (collision_of_initialHit e target bit ⟨t, j, he⟩)
    · apply Finset.card_eq_one.mpr
      refine ⟨target t, Finset.ext (fun j => ?_)⟩
      rw [Finset.mem_singleton]
      constructor
      · intro hj
        by_contra ne
        exact good ⟨t, j, ne, (Finset.mem_filter.mp hj).2⟩
      · rintro rfl
        apply Finset.mem_filter.mpr
        exact ⟨Finset.mem_univ _, by rw [hammingDist_comm, hammingDist_flip]⟩
  rw [singletonOps, logicalOps_eq_of_no_collision e target bit h good, full, Finset.card_univ,
    Fintype.card_fin, show k * (d+h+2) = k * (d+h+1) + k from Nat.mul_succ k (d+h+1)]
  omega

/-- Without an initial exact hit, skipping scores can save at most one
operation per request. -/
theorem singletonOps_ge_of_no_initialHit {n d k : ℕ} (e : Database n d)
    (target : Fin k → Fin n) (bit : Fin k → Fin d) (h : ℕ) (miss : ¬ initialHit target bit e) :
    k * (d + h + 1) ≤ singletonOps e target bit h := by
  have lower := logicalOps_ge_of_no_initialHit e target bit h miss
  have cap := Finset.card_le_univ (singletonSkips e target bit)
  rw [Fintype.card_fin] at cap
  rw [show k * (d+h+2) = k * (d+h+1) + k from Nat.mul_succ k (d+h+1)] at lower
  unfold singletonOps
  omega

/-- Collision-free cost with 66 requests, 32-bit addresses and three clean hops. -/
theorem singletonOps_66 {n : ℕ} (e : Database n 32) (target : Fin 66 → Fin n)
    (bit : Fin 66 → Fin 32) (good : ¬ collision target bit e) :
    singletonOps e target bit 3 = 2376 :=
  singletonOps_eq_of_no_collision e target bit 3 good

/-- A 67-request workload meeting the 2400-operation cap must see at least
one corrupted address hit an existing key exactly. -/
theorem initialHit_of_singletonOps_67 {n : ℕ} (e : Database n 32) (target : Fin 67 → Fin n)
    (bit : Fin 67 → Fin 32) (cap : singletonOps e target bit 3 ≤ 2400) :
    initialHit target bit e := by
  by_contra miss
  have low : 2412 ≤ singletonOps e target bit 3 :=
    singletonOps_ge_of_no_initialHit e target bit 3 miss
  omega

end RigorousNN.Autoregressive.DictionaryRadius
