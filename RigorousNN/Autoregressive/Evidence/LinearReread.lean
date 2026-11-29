/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
module

public import RigorousNN.Autoregressive.Evidence.AdaptiveRead
public import Mathlib.LinearAlgebra.Dual.Lemmas
public import Mathlib.Algebra.Field.ZMod
public import Mathlib.InformationTheory.Hamming
public import Mathlib.Tactic.FinCases

/-!
# Adaptive raw rereads after a linear cache

An input assigns one field element to each address. The cache supplies a linear
map of the input before the query arrives. A query chooses an arbitrary tree
from the cache and may then read individual input cells adaptively. The exact
budget for a linear query is the Hamming distance of its coefficient vector
from the cache row space. For binary parity, an unrepresented query is
balanced on each transcript under the uniform input distribution.
-/

@[expose] public section

namespace RigorousNN.Autoregressive.LinearReread

open scoped BigOperators

/-- A decision tree whose index bounds the number of raw cell reads. -/
inductive Tree (ι F Y : Type*) : ℕ → Type _ where
  | done {r : ℕ} (y : Y) : Tree ι F Y r
  | read {r : ℕ} (i : ι) (next : F → Tree ι F Y r) : Tree ι F Y (r + 1)

namespace Tree

variable {ι F Y : Type*} {r : ℕ}

/-- Run the tree against the raw cells. -/
def eval : {r : ℕ} → Tree ι F Y r → (ι → F) → Y
  | _, .done y, _ => y
  | _, .read i next, x => (next (x i)).eval x

/-- The addresses inspected on one execution. Repeated reads count only once. -/
def seen [DecidableEq ι] : {r : ℕ} → Tree ι F Y r → (ι → F) → Finset ι
  | _, .done _, _ => ∅
  | _, .read i next, x => insert i ((next (x i)).seen x)

theorem card_seen_le [DecidableEq ι] (t : Tree ι F Y r) (x : ι → F) :
    (t.seen x).card ≤ r := by
  induction t with
  | done => simp [seen]
  | read i next ih =>
    exact (Finset.card_insert_le _ _).trans (Nat.add_le_add_right (ih (x i)) 1)

/-- Agreement on the visited cells preserves the entire branch and its output. -/
theorem agree_on_seen [DecidableEq ι] (t : Tree ι F Y r) (x z : ι → F)
    (h : ∀ i ∈ t.seen x, x i = z i) :
    t.eval x = t.eval z ∧ t.seen x = t.seen z := by
  induction t with
  | done => exact ⟨rfl, rfl⟩
  | read i next ih =>
    have hi := h i (Finset.mem_insert_self _ _)
    have hb := ih (x i) (fun j hj => h j (Finset.mem_insert_of_mem hj))
    simp only [eval, seen, ← hi, hb.1, hb.2]
    trivial

/-- Unused budget does not change the represented computation. -/
def pad : {r : ℕ} → Tree ι F Y r → Tree ι F Y (r + 1)
  | _, .done y => .done y
  | _, .read i next => .read i fun a => (next a).pad

@[simp] theorem eval_pad (t : Tree ι F Y r) (x : ι → F) : t.pad.eval x = t.eval x := by
  induction t with
  | done => rfl
  | read i next ih => exact ih (x i)

theorem exists_of_le {k : ℕ} (t : Tree ι F Y r) (hr : r ≤ k) :
    ∃ t' : Tree ι F Y k, ∀ x, t'.eval x = t.eval x := by
  induction k, hr using Nat.le_induction with
  | base => exact ⟨t, fun _ => rfl⟩
  | succ _ _ ih =>
    obtain ⟨u, hu⟩ := ih
    exact ⟨u.pad, fun x => (eval_pad _ _).trans (hu x)⟩

/-- Nonadaptive reads suffice for any function determined by a fixed coordinate set. -/
theorem compile_finset (T : Finset ι) (f : (ι → F) → Y)
    (h : ∀ x z, (∀ i ∈ T, x i = z i) → f x = f z) [Nonempty F] :
    ∃ t : Tree ι F Y T.card, ∀ x, t.eval x = f x := by
  classical
  induction T using Finset.induction_on generalizing f with
  | empty =>
    let x₀ : ι → F := fun _ => Classical.choice inferInstance
    exact ⟨.done (f x₀), fun x => h x₀ x (by simp)⟩
  | @insert i T hi ih =>
    have hnext (a : F) : ∃ t : Tree ι F Y T.card, ∀ x,
        t.eval x = f (Function.update x i a) := by
      apply ih
      intro x z hagree
      apply h
      intro j hj
      rcases Finset.mem_insert.mp hj with rfl | hj
      · simp
      · have hji : j ≠ i := fun he => hi (he ▸ hj)
        simpa [Function.update_of_ne hji] using hagree j hj
    choose next hnext using hnext
    rw [Finset.card_insert_of_notMem hi]
    exact ⟨.read i next, fun x => by simpa [eval] using hnext (x i) x⟩

end Tree

namespace Tree

variable {ι Y : Type*} {r : ℕ}

/-- Encode a binary field-valued cell for the Boolean raw-read interface. -/
def bit (v : ZMod 2) : Bool := decide (v ≠ 0)

/-- Every binary-field tree is an ordinary adaptive binary read tree. -/
def toReadTree : {r : ℕ} → Tree ι (ZMod 2) Y r → Evidence.ReadTree ι Y r
  | _, .done y => .leaf y
  | _, .read i next => .probe i (next 0).toReadTree (next 1).toReadTree

theorem run_toReadTree (t : Tree ι (ZMod 2) Y r) (x : ι → ZMod 2) :
    t.toReadTree.run (fun i => bit (x i)) = t.eval x := by
  induction t with
  | done => rfl
  | read i next ih =>
    have hz : ∀ a : ZMod 2, a = 0 ∨ a = 1 := by decide
    rcases hz (x i) with hi | hi
    · simpa [toReadTree, Evidence.ReadTree.run, eval, bit, hi] using ih 0
    · simpa [toReadTree, Evidence.ReadTree.run, eval, bit, hi] using ih 1

/-- Conversely, retain both branches of an ordinary adaptive binary read tree. -/
def ofReadTree : {r : ℕ} → Evidence.ReadTree ι Y r → Tree ι (ZMod 2) Y r
  | _, .leaf y => .done y
  | _, .probe i zero one => .read i fun a => if bit a then ofReadTree one else ofReadTree zero

theorem eval_ofReadTree (t : Evidence.ReadTree ι Y r) (x : ι → ZMod 2) :
    (ofReadTree t).eval x = t.run (fun i => bit (x i)) := by
  induction t with
  | leaf => rfl
  | probe i z o hz ho =>
    cases hi : bit (x i) <;> simp [eval, ofReadTree, Evidence.ReadTree.run, hi, hz, ho]

end Tree

section LinearQueries

variable {ι F S : Type*} [Fintype ι] [DecidableEq ι] [Field F]
  [AddCommGroup S] [Module F S]

/-- The linear map giving both the cached summary and the raw cells in `T`. -/
def observations (A : (ι → F) →ₗ[F] S) (T : Finset ι) :
    (ι → F) →ₗ[F] S × (T → F) :=
  A.prod (LinearMap.pi fun i : T => LinearMap.proj (i : ι))

omit [Fintype ι] [DecidableEq ι] in
@[simp] theorem observations_apply (A : (ι → F) →ₗ[F] S) (T : Finset ι) (x : ι → F) :
    observations A T x = (A x, fun i : T => x i) := rfl

/-- Coefficients of a linear query in the raw-cell basis. -/
def coefficient (q : Module.Dual F (ι → F)) (i : ι) : F := q (Pi.single i 1)

/-- Evaluate a linear query by its raw-cell coefficients. -/
theorem apply_eq_sum_coefficients (q : Module.Dual F (ι → F)) (x : ι → F) :
    q x = ∑ i, x i • coefficient q i := by
  conv_lhs => rw [← Finset.univ_sum_single x]
  rw [map_sum]
  apply Finset.sum_congr rfl
  intro i _
  unfold coefficient
  rw [← map_smul]
  congr 1
  rw [← Pi.single_smul, smul_eq_mul, mul_one]

/-- A linear combination of cache rows agrees with `q` off of `T`. -/
def coveredOn (A : (ι → F) →ₗ[F] S) (q : Module.Dual F (ι → F)) (T : Finset ι) : Prop :=
  ∃ c : Module.Dual F S, ∀ i ∉ T, coefficient q i = coefficient (c.comp A) i

/-- The coefficient vectors of the query and a cache-row combination differ
on at most `r` coordinates. -/
def withinRadius (A : (ι → F) →ₗ[F] S) (q : Module.Dual F (ι → F)) (r : ℕ) : Prop :=
  ∃ T : Finset ι, T.card ≤ r ∧ coveredOn A q T

omit [Fintype ι] in
/-- The coordinates outside `T` can be charged to the cache exactly when
the joint observation kernel is invisible to the query. -/
theorem coveredOn_iff_ker_le [Finite ι] (A : (ι → F) →ₗ[F] S)
    (q : Module.Dual F (ι → F)) (T : Finset ι) :
    coveredOn A q T ↔ LinearMap.ker (observations A T) ≤ LinearMap.ker q := by
  classical
  let := Fintype.ofFinite ι
  constructor
  · rintro ⟨c, hc⟩ x hx
    have hx' : (A x, fun i : T => x i) = 0 := hx
    have hAx : A x = 0 := congrArg Prod.fst hx'
    have hTx (i : ι) (hi : i ∈ T) : x i = 0 := congrFun (congrArg Prod.snd hx') ⟨i, hi⟩
    let p := q - c.comp A
    have hp : p x = 0 := by
      rw [apply_eq_sum_coefficients]
      apply Finset.sum_eq_zero
      intro i _
      by_cases hi : i ∈ T
      · simp [hTx i hi]
      · have he := hc i hi
        change q (Pi.single i 1) = c (A (Pi.single i 1)) at he
        simp [p, coefficient, he]
    change q x = 0
    simpa [p, hAx] using hp
  · intro hker
    have hq : q ∈ LinearMap.range (observations A T).dualMap := by
      rw [LinearMap.range_dualMap_eq_dualAnnihilator_ker, Submodule.mem_dualAnnihilator]
      exact fun x hx => hker hx
    obtain ⟨d, hd⟩ := hq
    refine ⟨d.comp (LinearMap.inl F S (T → F)), ?_⟩
    intro i hi
    have hoff : (fun j : T => (Pi.single i (1 : F) : ι → F) j) = 0 := by
      funext j
      have hji : (j : ι) ≠ i := fun hji => hi (hji ▸ j.property)
      exact Pi.single_eq_of_ne hji _
    change q (Pi.single i 1) = d (A (Pi.single i 1), 0)
    rw [← hd]
    change d (A (Pi.single i 1), fun j : T => (Pi.single i (1 : F) : ι → F) j) = _
    rw [hoff]

/-- A decoder chooses a bounded-depth read tree after seeing the linear cache. -/
def exactAfter {Y : Type*} (A : (ι → F) →ₗ[F] S) (target : (ι → F) → Y) (r : ℕ) : Prop :=
  ∃ p : S → Tree ι F Y r, ∀ x, (p (A x)).eval x = target x

omit [Fintype ι] [DecidableEq ι] in
/-- For any vector-valued linear target, a single static address set achieves
the same exact recovery as the best adaptive policy with an arbitrary decoder. -/
theorem exactAfter_iff_kernel {Y : Type*} [AddCommGroup Y] [Module F Y]
    (A : (ι → F) →ₗ[F] S) (q : (ι → F) →ₗ[F] Y) (r : ℕ) :
    exactAfter A q r ↔ ∃ T : Finset ι, T.card ≤ r ∧
      LinearMap.ker (observations A T) ≤ LinearMap.ker q := by
  classical
  constructor
  · rintro ⟨p, hp⟩
    let t := p 0
    let T := t.seen 0
    refine ⟨T, t.card_seen_le _, ?_⟩
    intro x hx
    have hx' : (A x, fun i : T => x i) = 0 := hx
    have hAx : A x = 0 := congrArg Prod.fst hx'
    have he := t.agree_on_seen 0 x fun i hi =>
      (congrFun (congrArg Prod.snd hx') ⟨i, hi⟩).symm
    change q x = 0
    calc
      q x = (p 0).eval x := by simpa [hAx] using (hp x).symm
      _ = (p 0).eval 0 := he.1.symm
      _ = 0 := by simpa using hp 0
  · rintro ⟨T, hT, hk⟩
    let obs := observations A T
    let decode (z : S × (T → F)) := q (Function.invFun obs z)
    have hd (x : ι → F) : decode (obs x) = q x := by
      apply sub_eq_zero.mp
      rw [← map_sub]
      apply hk
      change obs (Function.invFun obs (obs x) - x) = 0
      rw [map_sub, Function.invFun_eq (f := obs) ⟨x, rfl⟩, sub_self]
    have htree (s : S) : ∃ t : Tree ι F Y r, ∀ x, t.eval x = decode (s, fun i : T => x i) := by
      obtain ⟨t, ht⟩ := Tree.compile_finset T (fun x => decode (s, fun i : T => x i))
        (fun x z h => by rw [show (fun i : T => x i) = fun i : T => z i from
          funext fun i => h i i.property])
      obtain ⟨u, hu⟩ := t.exists_of_le hT
      exact ⟨u, fun x => (hu x).trans (ht x)⟩
    choose p hp using htree
    exact ⟨p, fun x => (hp (A x) x).trans (hd x)⟩

omit [Fintype ι] in
/-- Exact masked parity after an arbitrarily adaptive read policy is equivalent
to a radius-`r` Hamming covering by the linear cache row space. -/
theorem exactAfter_iff_withinRadius [Finite ι] (A : (ι → F) →ₗ[F] S)
    (q : Module.Dual F (ι → F)) (r : ℕ) :
    exactAfter A q r ↔ withinRadius A q r := by
  simpa [withinRadius, coveredOn_iff_ker_le] using exactAfter_iff_kernel A q r

/-- Literal Hamming distance to the row space of the encoder. -/
theorem withinRadius_iff_hammingDist [DecidableEq F]
    (A : (ι → F) →ₗ[F] S) (q : Module.Dual F (ι → F)) (r : ℕ) :
    withinRadius A q r ↔ ∃ c : Module.Dual F S,
      hammingDist (coefficient q) (coefficient (c.comp A)) ≤ r := by
  constructor
  · rintro ⟨T, hT, c, hc⟩
    refine ⟨c, (Finset.card_le_card ?_).trans hT⟩
    intro i hi
    by_contra hout
    exact (Finset.mem_filter.mp hi).2 (hc i hout)
  · rintro ⟨c, hc⟩
    let T := Finset.univ.filter fun i => coefficient q i ≠ coefficient (c.comp A) i
    refine ⟨T, hc, c, ?_⟩
    intro i hi
    simpa [T] using hi

omit [Fintype ι] in
/-- Computing several linear queries together is equivalent to a *common*
exception set. Their individually closest cache rows may use different coefficients. -/
theorem exactBatch_iff_common_support [Finite ι] {J : Type*} (A : (ι → F) →ₗ[F] S)
    (q : J → Module.Dual F (ι → F)) (r : ℕ) :
    exactAfter A (LinearMap.pi q) r ↔
      ∃ T : Finset ι, T.card ≤ r ∧ ∀ j, coveredOn A (q j) T := by
  rw [exactAfter_iff_kernel]
  simp only [coveredOn_iff_ker_le, LinearMap.ker_pi, le_iInf_iff]

end LinearQueries

section Binary

variable {ι S : Type*} [Fintype ι] [DecidableEq ι] [AddCommGroup S] [Module (ZMod 2) S]

/-- With uniform independent binary cells, every strategy answers a query outside
the covering radius correctly on *exactly half* the inputs. The involution
preserves the cache, visited addresses, and predicted answer, and flips the target. -/
theorem twice_correct_eq_card_of_not_withinRadius
    (A : (ι → ZMod 2) →ₗ[ZMod 2] S) (q : Module.Dual (ZMod 2) (ι → ZMod 2)) (r : ℕ)
    (hfar : ¬withinRadius A q r) (p : S → Tree ι (ZMod 2) (ZMod 2) r) :
    2 * (Finset.univ.filter fun x => (p (A x)).eval x = q x).card = Fintype.card (ι → ZMod 2) := by
  classical
  let B := {T : Finset ι // T.card ≤ r}
  have hw (T : B) : ∃ v : ι → ZMod 2, A v = 0 ∧ (∀ i ∈ T.val, v i = 0) ∧ q v ≠ 0 := by
    by_contra! hnone
    apply hfar
    refine ⟨T.val, T.property, (coveredOn_iff_ker_le A q T.val).2 ?_⟩
    intro x hx
    have hx' : (A x, fun i : T.val => x i) = 0 := hx
    exact hnone x (congrArg Prod.fst hx') fun i hi =>
      congrFun (congrArg Prod.snd hx') ⟨i, hi⟩
  choose v hA hT hq using hw
  let visited (x : ι → ZMod 2) : B := ⟨(p (A x)).seen x, (p (A x)).card_seen_le x⟩
  let flip (x : ι → ZMod 2) := x + v (visited x)
  have hcache (x) : A (flip x) = A x := by simp [flip, hA]
  have hbranch (x) : (p (A x)).eval x = (p (A (flip x))).eval (flip x) ∧
        (p (A x)).seen x = (p (A (flip x))).seen (flip x) := by
    rw [hcache]
    apply Tree.agree_on_seen
    intro i hi
    simp [flip, hT (visited x) i hi]
  have hvisited (x) : visited (flip x) = visited x := Subtype.ext (hbranch x).2.symm
  have hinv (x) : flip (flip x) = x := by
    change (x + v (visited x)) + v (visited (flip x)) = x
    rw [hvisited, add_assoc, ZModModule.add_self, add_zero]
  have htarget (x) : q (flip x) ≠ q x := by simp [flip, hq]
  let good (x : ι → ZMod 2) := (p (A x)).eval x = q x
  have toggle (a b c : ZMod 2) : b ≠ c → (a = b ↔ ¬a = c) := by
    revert a b c
    decide
  have hgood (x) : good (flip x) ↔ ¬good x := by
    change (p (A (flip x))).eval (flip x) = q (flip x) ↔ ¬(p (A x)).eval x = q x
    rw [← (hbranch x).1]
    exact toggle _ _ _ (htarget x)
  have hequal : (Finset.univ.filter good).card = (Finset.univ.filter fun x => ¬good x).card := by
    apply Finset.card_nbij' flip flip
    · intro x hx
      simpa [hgood] using (show good x from (Finset.mem_filter.mp hx).2)
    · intro x hx
      simpa [hgood] using (show ¬good x from (Finset.mem_filter.mp hx).2)
    · exact fun x _ => hinv x
    · exact fun x _ => hinv x
  have hsum := Finset.card_filter_add_card_filter_not (s := Finset.univ) good
  rw [← hequal, Finset.card_univ] at hsum
  simpa [two_mul, good] using hsum

/-- Twice the number of successful input/query pairs at the optimal decoder.
The maximum is attained. A covered query contributes twice the domain size,
and every other query contributes exactly the domain size. -/
theorem optimal_uniform_pairs {J : Type*} [Fintype J]
    (A : (ι → ZMod 2) →ₗ[ZMod 2] S) (qs : J → Module.Dual (ZMod 2) (ι → ZMod 2)) (r : ℕ)
    [DecidablePred (fun j => withinRadius A (qs j) r)] :
    let count := fun (p : J → S → Tree ι (ZMod 2) (ZMod 2) r) =>
      ∑ j, (Finset.univ.filter fun x => (p j (A x)).eval x = qs j x).card
    let bound := Fintype.card (ι → ZMod 2) *
      (Fintype.card J + (Finset.univ.filter fun j => withinRadius A (qs j) r).card)
    (∀ p, 2 * count p ≤ bound) ∧ ∃ p, 2 * count p = bound := by
  classical
  let N := Fintype.card (ι → ZMod 2)
  let c (j : J) (p : S → Tree ι (ZMod 2) (ZMod 2) r) :=
    (Finset.univ.filter fun x => (p (A x)).eval x = qs j x).card
  let gain (j : J) := N + if withinRadius A (qs j) r then N else 0
  have hb (j) (p) : 2 * c j p ≤ gain j := by
    by_cases h : withinRadius A (qs j) r
    · have hc : c j p ≤ N := Finset.card_le_univ _
      simpa [two_mul, gain, h] using Nat.add_le_add hc hc
    · exact (twice_correct_eq_card_of_not_withinRadius A (qs j) r h p).le.trans_eq
        (by simp [N, gain, h])
  have he (j) : ∃ p, 2 * c j p = gain j := by
    by_cases h : withinRadius A (qs j) r
    · obtain ⟨p, hp⟩ := (exactAfter_iff_withinRadius _ _ _).2 h
      exact ⟨p, by simp [c, hp, N, gain, h, two_mul]⟩
    · refine ⟨fun _ => .done 0, ?_⟩
      simpa [c, gain, h, N] using
        twice_correct_eq_card_of_not_withinRadius A (qs j) r h (fun _ => .done 0)
  have sum_gain : ∑ j, gain j = N *
      (Fintype.card J + (Finset.univ.filter fun j => withinRadius A (qs j) r).card) := by
    simp [gain, Finset.sum_add_distrib, Finset.sum_ite, mul_comm, add_mul]
  constructor
  · intro p
    change 2 * ∑ j, c j (p j) ≤ _
    rw [Finset.mul_sum, ← sum_gain]
    exact Finset.sum_le_sum fun j _ => hb j (p j)
  · choose p hp using he
    refine ⟨p, ?_⟩
    change 2 * ∑ j, c j (p j) = _
    rw [Finset.mul_sum, ← sum_gain]
    exact Finset.sum_congr rfl fun j _ => hp j

end Binary

end RigorousNN.Autoregressive.LinearReread
