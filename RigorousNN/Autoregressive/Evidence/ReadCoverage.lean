/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
module

public import RigorousNN.Autoregressive.Evidence.LinearReread

/-!
# Per-query evidence coverage under uniformly random payloads

Public routes and the query are fixed. Each remaining payload cell is an
independent uniform bit. A decision tree selects at most `r` raw cells and may
stop early. The realized set of visited addresses gives an exact ceiling on the
accuracy of masked parity, even when the route depends on previous payloads.
-/

@[expose] public section

namespace RigorousNN.Autoregressive.ReadCoverage

open LinearReread

variable {ι : Type*} [Fintype ι] [DecidableEq ι]

/-- Raw addresses on which the linear binary query has a nonzero coefficient. -/
def required (q : Module.Dual (ZMod 2) (ι → ZMod 2)) : Finset ι :=
  Finset.univ.filter fun i => coefficient q i ≠ 0

/-- An input on which all relevant payloads were inspected. -/
def complete {Y : Type*} {r : ℕ} (q : Module.Dual (ZMod 2) (ι → ZMod 2))
    (tree : Tree ι (ZMod 2) Y r) (x : ι → ZMod 2) : Prop := required q ⊆ tree.seen x

noncomputable instance {Y : Type*} {r : ℕ} (q : Module.Dual (ZMod 2) (ι → ZMod 2))
    (tree : Tree ι (ZMod 2) Y r) (x : ι → ZMod 2) : Decidable (complete q tree x) :=
  inferInstanceAs (Decidable (required q ⊆ tree.seen x))

/-- Among the runs missing any required address, every fixed predictor is
correct on exactly half the inputs. -/
theorem twice_correct_incomplete_eq_incomplete {r : ℕ}
    (q : Module.Dual (ZMod 2) (ι → ZMod 2)) (tree : Tree ι (ZMod 2) (ZMod 2) r) :
    2 * (Finset.univ.filter fun x => ¬complete q tree x ∧ tree.eval x = q x).card =
      (Finset.univ.filter fun x => ¬complete q tree x).card := by
  classical
  let V (t : Finset ι) (h : ¬required q ⊆ t) : ι := Classical.choose (Finset.not_subset.mp h)
  let shift (t : Finset ι) : ι → ZMod 2 :=
    if h : ¬required q ⊆ t then Pi.single (V t h) 1 else 0
  have hz (t : Finset ι) (i : ι) (hi : i ∈ t) : shift t i = 0 := by
    by_cases h : ¬required q ⊆ t
    · have hv : V t h ∉ t := (Classical.choose_spec (Finset.not_subset.mp h)).2
      simp [shift, h, Pi.single_eq_of_ne (fun he : i = V t h => hv (he ▸ hi))]
    · simp only [shift, dite_eq_right h, Pi.zero_apply]
  have hnz (t : Finset ι) (h : ¬required q ⊆ t) : q (shift t) ≠ 0 := by
    have hv : V t h ∈ required q := (Classical.choose_spec (Finset.not_subset.mp h)).1
    simp only [shift, dite_eq_left h]
    exact (Finset.mem_filter.mp hv).2
  let flip (x : ι → ZMod 2) := x + shift (tree.seen x)
  have hbranch (x) : tree.eval x = tree.eval (flip x) ∧ tree.seen x = tree.seen (flip x) :=
    tree.agree_on_seen x (flip x) fun i hi => by simp [flip, hz _ _ hi]
  have hinv (x) : flip (flip x) = x := by
    change (x + shift (tree.seen x)) + shift (tree.seen (flip x)) = x
    rw [← (hbranch x).2, add_assoc, ZModModule.add_self, add_zero]
  have hc (x) : complete q tree (flip x) ↔ complete q tree x := by
    simp only [complete, ← (hbranch x).2]
  have hgood (x) (hx : ¬complete q tree x) :
      tree.eval (flip x) = q (flip x) ↔ ¬tree.eval x = q x := by
    have hne : q (flip x) ≠ q x := by simp [flip, hnz _ hx]
    have toggle : ∀ a b c : ZMod 2, b ≠ c → (a = b ↔ a ≠ c) := by decide
    rw [← (hbranch x).1]
    exact toggle _ _ _ hne
  let missed := Finset.univ.filter fun x => ¬complete q tree x
  let good (x : ι → ZMod 2) := tree.eval x = q x
  have hequal : (missed.filter good).card = (missed.filter fun x => ¬good x).card := by
    apply Finset.card_nbij' flip flip
    · intro x hx
      have hx' : ¬complete q tree x ∧ good x := by simpa [missed] using hx
      simpa [missed, good, hc, hgood _ hx'.1] using hx'
    · intro x hx
      have hx' : ¬complete q tree x ∧ ¬good x := by simpa [missed] using hx
      simpa [missed, good, hc, hgood _ hx'.1] using hx'
    · exact fun x _ => hinv x
    · exact fun x _ => hinv x
  have hsum := Finset.card_filter_add_card_filter_not (s := missed) good
  rw [← hequal] at hsum
  simpa [two_mul, missed, good, Finset.filter_filter] using hsum

/-- The complete runs contribute their observed accuracy and the incomplete
runs contribute exactly one half. This count avoids division by a zero probability event. -/
theorem twice_correct_add_complete {r : ℕ}
    (q : Module.Dual (ZMod 2) (ι → ZMod 2)) (tree : Tree ι (ZMod 2) (ZMod 2) r) :
    2 * (Finset.univ.filter fun x => tree.eval x = q x).card +
        (Finset.univ.filter fun x => complete q tree x).card =
      Fintype.card (ι → ZMod 2) +
        2 * (Finset.univ.filter fun x => complete q tree x ∧ tree.eval x = q x).card := by
  classical
  let good (x : ι → ZMod 2) := tree.eval x = q x
  let cov := complete q tree
  have hall := Finset.card_filter_add_card_filter_not (s := Finset.univ) cov
  have hgood := Finset.card_filter_add_card_filter_not (s := Finset.univ.filter good) cov
  have hmiss := twice_correct_incomplete_eq_incomplete q tree
  change 2 * (Finset.univ.filter fun x => ¬cov x ∧ good x).card = _ at hmiss
  simp only [Finset.filter_filter] at hgood
  have commute (P : (ι → ZMod 2) → Prop) [DecidablePred P] :
      (Finset.univ.filter fun x => good x ∧ P x) = (Finset.univ.filter fun x => P x ∧ good x) := by
    ext
    simp [and_comm]
  rw [commute cov, commute (fun x => ¬cov x)] at hgood
  rw [Finset.card_univ] at hall
  change 2 * (Finset.univ.filter good).card + (Finset.univ.filter cov).card =
    _ + 2 * (Finset.univ.filter fun x => cov x ∧ good x).card
  change _ = (Finset.univ.filter fun x => ¬cov x).card at hmiss
  omega

/-- Accuracy is at most one half plus half the probability of full coverage. -/
theorem twice_correct_le_card_add_complete {r : ℕ}
    (q : Module.Dual (ZMod 2) (ι → ZMod 2)) (tree : Tree ι (ZMod 2) (ZMod 2) r) :
    2 * (Finset.univ.filter fun x => tree.eval x = q x).card ≤
      Fintype.card (ι → ZMod 2) + (Finset.univ.filter fun x => complete q tree x).card := by
  have hle : (Finset.univ.filter fun x => complete q tree x ∧ tree.eval x = q x).card ≤
      (Finset.univ.filter fun x => complete q tree x).card :=
    Finset.card_le_card fun x hx =>
      Finset.mem_filter.mpr ⟨Finset.mem_univ _, (Finset.mem_filter.mp hx).2.1⟩
  have he := twice_correct_add_complete q tree
  omega

omit [Fintype ι] in
/-- Replace leaf predictions by a function of the raw values read along the
same branch. `known` records values before this subtree is entered. -/
def capture {F Y Z : Type*} : {r : ℕ} → Tree ι F Y r →
    (ι → Option F) → ((ι → Option F) → Z) → Tree ι F Z r
  | _, .done _, known, finish => .done (finish known)
  | _, .read i next, known, finish => .read i fun a =>
      capture (next a) (Function.update known i (some a)) finish

omit [Fintype ι] in
theorem seen_capture {F Y Z : Type*} {r : ℕ} (tree : Tree ι F Y r) (x : ι → F)
    (known : ι → Option F) (finish : (ι → Option F) → Z) :
    (capture tree known finish).seen x = tree.seen x := by
  induction tree generalizing known with
  | done => rfl
  | read i next ih => simp [capture, Tree.seen, ih]

omit [Fintype ι] in
theorem eval_capture {F Y Z : Type*} {r : ℕ} (tree : Tree ι F Y r) (x : ι → F)
    (known : ι → Option F) (finish : (ι → Option F) → Z) :
    (capture tree known finish).eval x =
      finish (fun i => if i ∈ tree.seen x then some (x i) else known i) := by
  induction tree generalizing known with
  | done => simp [capture, Tree.eval, Tree.seen]
  | read i next ih =>
    simp only [capture, Tree.eval, ih, Tree.seen]
    congr 1
    funext j
    by_cases hji : j = i
    · subst j
      simp
    · simp [hji]

/-- The parity query only depends on its nonzero coefficients. -/
theorem eq_of_agree_required (q : Module.Dual (ZMod 2) (ι → ZMod 2)) (x z : ι → ZMod 2)
    (h : ∀ i ∈ required q, x i = z i) : q x = q z := by
  rw [apply_eq_sum_coefficients q x, apply_eq_sum_coefficients q z]
  apply Finset.sum_congr rfl
  intro i _
  by_cases hi : i ∈ required q
  · rw [h i hi]
  · have hzero : coefficient q i = 0 := by simpa [required] using hi
    simp [hzero]

/-- The coverage ceiling is achievable for every fixed routing strategy. The
new leaf rule computes parity on complete paths and guesses zero otherwise. -/
theorem exists_attaining_same_reads {Y : Type*} {r : ℕ}
    (q : Module.Dual (ZMod 2) (ι → ZMod 2)) (tree : Tree ι (ZMod 2) Y r) :
    ∃ p : Tree ι (ZMod 2) (ZMod 2) r, (∀ x, p.seen x = tree.seen x) ∧
      (∀ x, p.eval x = if complete q tree x then q x else 0) ∧
      2 * (Finset.univ.filter fun x => p.eval x = q x).card =
        Fintype.card (ι → ZMod 2) + (Finset.univ.filter fun x => complete q tree x).card := by
  classical
  let finish (v : ι → Option (ZMod 2)) :=
    if ∀ i ∈ required q, (v i).isSome then q (fun i => (v i).getD 0) else 0
  let p := capture tree (fun _ => none) finish
  have hseen (x) : p.seen x = tree.seen x := seen_capture _ _ _ _
  have heval (x) : p.eval x = if complete q tree x then q x else 0 := by
    rw [show p.eval x = _ from eval_capture tree x _ finish]
    have hc : (∀ i ∈ required q, (if i ∈ tree.seen x then some (x i) else none).isSome = true) ↔
        complete q tree x := by
      simp [complete, Finset.subset_iff, apply_ite]
    by_cases h : complete q tree x
    · rw [ite_eq_left h]
      simp only [finish, ite_eq_left (hc.2 h)]
      apply eq_of_agree_required
      intro i hi
      simp [h hi]
    · simp only [finish, ite_eq_right (mt hc.mp h), ite_eq_right h]
  refine ⟨p, hseen, heval, ?_⟩
  have hm (x) : complete q p x ↔ complete q tree x := by simp [complete, hseen]
  have hall (x) : complete q tree x ∧ p.eval x = q x ↔ complete q tree x := by
    rw [heval]
    by_cases h : complete q tree x <;> simp [h]
  have hid := twice_correct_add_complete q p
  simp only [hm, hall] at hid
  omega

/-- On each observed address set `T`, correct guesses for all missing copies
have fraction `|F| ^ -|K \ T|` among predictions that already agree on the
visited requested cells. This holds for arbitrary finite cell alphabets. -/
theorem joint_copy_count_eq_consistent {F : Type*} [Fintype F] [DecidableEq F] {r : ℕ}
    (K T : Finset ι) (tree : Tree ι F (K → F) r) :
    (Fintype.card F) ^ (K \ T).card *
      (Finset.univ.filter fun x => tree.seen x = T ∧ ∀ j : K, tree.eval x j = x j).card =
      (Finset.univ.filter fun x => tree.seen x = T ∧
        ∀ j : K, (j : ι) ∈ T → tree.eval x j = x j).card := by
  classical
  let U := K \ T
  let good := Finset.univ.filter fun x => tree.seen x = T ∧ ∀ j : K, tree.eval x j = x j
  let slice := Finset.univ.filter fun x => tree.seen x = T ∧
    ∀ j : K, (j : ι) ∈ T → tree.eval x j = x j
  let fill (x : ι → F) (z : U → F) (i : ι) := if h : i ∈ U then z ⟨i, h⟩ else x i
  have hbranch (x : ι → F) (hx : tree.seen x = T) (z : U → F) :
      tree.eval x = tree.eval (fill x z) ∧ tree.seen x = tree.seen (fill x z) := by
    apply tree.agree_on_seen
    intro i hi
    have hout : i ∉ U := fun hu => (Finset.mem_sdiff.mp hu).2 (hx ▸ hi)
    simp [fill, hout]
  let pack (a : good × (U → F)) : slice :=
    ⟨fill a.1.val a.2, by
      have hx := (Finset.mem_filter.mp a.1.property).2
      have hb := hbranch _ hx.1 a.2
      refine Finset.mem_filter.mpr ⟨Finset.mem_univ _, hb.2.symm.trans hx.1, ?_⟩
      intro j hj
      have hout : j.val ∉ U := fun hu => (Finset.mem_sdiff.mp hu).2 hj
      simpa [← hb.1, fill, hout] using hx.2 j⟩
  have hinj : Function.Injective pack := by
    rintro ⟨⟨x, hx⟩, z⟩ ⟨⟨y, hy⟩, w⟩ he
    have hfill : fill x z = fill y w := congrArg Subtype.val he
    have hxs := (Finset.mem_filter.mp hx).2
    have hys := (Finset.mem_filter.mp hy).2
    have hpred : tree.eval x = tree.eval y :=
      (hbranch x hxs.1 z).1.trans ((congrArg tree.eval hfill).trans (hbranch y hys.1 w).1.symm)
    have hxy : x = y := by
      funext i
      by_cases hi : i ∈ U
      · let j : K := ⟨i, (Finset.mem_sdiff.mp hi).1⟩
        exact (hxs.2 j).symm.trans ((congrFun hpred j).trans (hys.2 j))
      · simpa [fill, hi] using congrFun hfill i
    have hzw : z = w := by
      funext i
      simpa [fill, i.property] using congrFun hfill i.val
    exact Prod.ext (Subtype.ext hxy) hzw
  have hsurj : Function.Surjective pack := by
    rintro ⟨y, hy⟩
    have hys := (Finset.mem_filter.mp hy).2
    let values (i : U) := tree.eval y ⟨i, (Finset.mem_sdiff.mp i.property).1⟩
    let x := fill y values
    have hb := hbranch y hys.1 values
    have hx : x ∈ good := by
      refine Finset.mem_filter.mpr ⟨Finset.mem_univ _, hb.2.symm.trans hys.1, ?_⟩
      intro j
      rw [show tree.eval x = tree.eval y from hb.1.symm]
      by_cases hj : j.val ∈ U
      · simp [x, fill, hj, values]
      · have hin : j.val ∈ T := by
          by_contra hout
          exact hj (Finset.mem_sdiff.mpr ⟨j.property, hout⟩)
        simpa [x, fill, hj] using hys.2 j hin
    refine ⟨(⟨x, hx⟩, fun i : U => y i), Subtype.ext ?_⟩
    change fill x (fun i : U => y i) = y
    funext i
    by_cases hi : i ∈ U <;> simp [fill, x, hi]
  have hc := Fintype.card_congr (Equiv.ofBijective pack ⟨hinj, hsurj⟩)
  simp only [Fintype.card_prod, Fintype.card_fun, Fintype.card_coe] at hc
  exact (Nat.mul_comm _ _).trans hc

/-- With `K` requested cells and exactly `T` visited, joint-copy accuracy is
at most `|F| ^ -|K \ T|`. An empty stratum has zero counts on both sides. -/
theorem joint_copy_count_by_seen {F : Type*} [Fintype F] [DecidableEq F] {r : ℕ}
    (K T : Finset ι) (tree : Tree ι F (K → F) r) :
    (Fintype.card F) ^ (K \ T).card *
      (Finset.univ.filter fun x => tree.seen x = T ∧ ∀ j : K, tree.eval x j = x j).card ≤
      (Finset.univ.filter fun x => tree.seen x = T).card := by
  rw [joint_copy_count_eq_consistent]
  exact Finset.card_le_card fun x hx => Finset.mem_filter.mpr
    ⟨Finset.mem_univ _, (Finset.mem_filter.mp hx).2.1⟩

private theorem sum_by_key {X L M : Type*} [Fintype L] [DecidableEq L] [AddCommMonoid M]
    (s : Finset X) (key : X → L) (weight : L → M) :
    ∑ x ∈ s, weight (key x) = ∑ t, (s.filter fun x => key x = t).card • weight t := by
  rw [← Finset.sum_fiberwise s key (fun x => weight (key x))]
  apply Finset.sum_congr rfl
  intro t _
  rw [← Finset.sum_const]
  exact Finset.sum_congr rfl fun x hx => congrArg weight (Finset.mem_filter.mp hx).2

/-- Uniform joint-copy success is the mean of `|F| ^ -u` on runs that copied
their inspected target cells correctly. Here both sides are multiplied by the
number of possible input assignments. -/
theorem joint_copy_inverse_weight_eq {F : Type*} [Fintype F] [Nonempty F] [DecidableEq F] {r : ℕ}
    (K : Finset ι) (tree : Tree ι F (K → F) r) :
    (((Finset.univ.filter fun x => ∀ j : K, tree.eval x j = x j).card : ℕ) : ℚ) =
      ∑ x, if ∀ j : K, (j : ι) ∈ tree.seen x → tree.eval x j = x j then
        1 / (Fintype.card F : ℚ) ^ (K \ tree.seen x).card else 0 := by
  classical
  let good := Finset.univ.filter fun x => ∀ j : K, tree.eval x j = x j
  let consistent := Finset.univ.filter fun x => ∀ j : K, (j : ι) ∈ tree.seen x → tree.eval x j = x j
  have hg (T : Finset ι) : good.filter (fun x => tree.seen x = T) =
      Finset.univ.filter (fun x => tree.seen x = T ∧ ∀ j : K, tree.eval x j = x j) := by
    ext
    simp [good, and_comm]
  have hc (T : Finset ι) : consistent.filter (fun x => tree.seen x = T) =
      Finset.univ.filter (fun x => tree.seen x = T ∧
        ∀ j : K, (j : ι) ∈ T → tree.eval x j = x j) := by
    ext x
    by_cases h : tree.seen x = T <;> simp [consistent, h]
  have hsum := Finset.sum_card_fiberwise_eq_card_filter good Finset.univ tree.seen
  simp only [Finset.mem_univ, Finset.filter_true] at hsum
  rw [← Finset.sum_filter]
  change (good.card : ℚ) = ∑ x ∈ consistent, _
  rw [sum_by_key consistent tree.seen (fun T => 1 / (Fintype.card F : ℚ) ^ (K \ T).card),
    ← hsum, Nat.cast_sum]
  apply Finset.sum_congr rfl
  intro T _
  rw [hg, hc, nsmul_eq_mul]
  have hn : 0 < (Fintype.card F : ℚ) := by exact_mod_cast Fintype.card_pos
  rw [mul_one_div, eq_div_iff (pow_ne_zero _ hn.ne'), mul_comm]
  exact_mod_cast joint_copy_count_eq_consistent K T tree

/-- The expected `|F| ^ -u` of the observed run is always an upper bound,
where `u` counts requested but uninspected cells. -/
theorem joint_copy_inverse_weight_le {F : Type*} [Fintype F] [Nonempty F] [DecidableEq F] {r : ℕ}
    (K : Finset ι) (tree : Tree ι F (K → F) r) :
    (((Finset.univ.filter fun x => ∀ j : K, tree.eval x j = x j).card : ℕ) : ℚ) ≤
      ∑ x, 1 / (Fintype.card F : ℚ) ^ (K \ tree.seen x).card := by
  rw [joint_copy_inverse_weight_eq]
  apply Finset.sum_le_sum
  intro x _
  split_ifs
  · rfl
  · positivity

/-- A successful joint copy is charged `|F| ^ u` when `u` requested payloads
were unobserved. Without a payload-dependent cache, the mean charge is at
most one. -/
theorem joint_copy_moment_le_card {F : Type*} [Fintype F] [DecidableEq F] {r : ℕ}
    (K : Finset ι) (tree : Tree ι F (K → F) r) :
    (∑ x, if ∀ j : K, tree.eval x j = x j then Fintype.card F ^ (K \ tree.seen x).card else 0) ≤
      Fintype.card (ι → F) := by
  classical
  let good := Finset.univ.filter fun x => ∀ j : K, tree.eval x j = x j
  have hg (T : Finset ι) : (good.filter fun x => tree.seen x = T) =
      (Finset.univ.filter fun x => tree.seen x = T ∧ ∀ j : K, tree.eval x j = x j) := by
    ext
    simp [good, and_comm]
  rw [← Finset.sum_filter]
  change ∑ x ∈ good, Fintype.card F ^ (K \ tree.seen x).card ≤ _
  rw [sum_by_key good tree.seen (fun T => Fintype.card F ^ (K \ T).card)]
  have hsum := Finset.sum_card_fiberwise_eq_card_filter
    (Finset.univ : Finset (ι → F)) Finset.univ tree.seen
  simp only [Finset.mem_univ, Finset.filter_true, Finset.card_univ] at hsum
  rw [← hsum]
  apply Finset.sum_le_sum
  intro T _
  rw [hg, nsmul_eq_mul, mul_comm]
  exact joint_copy_count_by_seen K T tree

/-- For an arbitrary finite payload-dependent cache, the mean successful-copy
charge is bounded by its alphabet size. This uses rereads on the actual
cache-selected path, so some examples may miss many more cells than others. -/
theorem joint_copy_moment_le_cache {F S : Type*} [Fintype F] [DecidableEq F] [Fintype S] {r : ℕ}
    (K : Finset ι) (encode : (ι → F) → S) (policy : S → Tree ι F (K → F) r) :
    (∑ x, if ∀ j : K, (policy (encode x)).eval x j = x j then
      Fintype.card F ^ (K \ (policy (encode x)).seen x).card else 0) ≤
      Fintype.card S * Fintype.card (ι → F) := by
  classical
  let charge (s : S) (x : ι → F) := if ∀ j : K, (policy s).eval x j = x j then
    Fintype.card F ^ (K \ (policy s).seen x).card else 0
  calc
    ∑ x, charge (encode x) x ≤ ∑ x, ∑ s, charge s x := by
      apply Finset.sum_le_sum
      intro x _
      exact Finset.single_le_sum (f := fun s => charge s x)
        (fun _ _ => Nat.zero_le _) (Finset.mem_univ (encode x))
    _ = ∑ s, ∑ x, charge s x := Finset.sum_comm
    _ ≤ ∑ _s : S, Fintype.card (ι → F) :=
      Finset.sum_le_sum fun s _ => joint_copy_moment_le_card K (policy s)
    _ = _ := by simp

/-- The number of successful examples with at least `t` requested cells
missing reveals a lower bound on the required number of cache states. -/
theorem joint_copy_tail_le_cache {F S : Type*} [Fintype F] [Nonempty F] [DecidableEq F] [Fintype S]
    {r : ℕ} (K : Finset ι) (encode : (ι → F) → S) (policy : S → Tree ι F (K → F) r) (t : ℕ) :
    Fintype.card F ^ t * (Finset.univ.filter fun x =>
      (∀ j : K, (policy (encode x)).eval x j = x j) ∧
      t ≤ (K \ (policy (encode x)).seen x).card).card ≤
        Fintype.card S * Fintype.card (ι → F) := by
  classical
  apply le_trans ?_ (joint_copy_moment_le_cache K encode policy)
  have hc (U : Finset (ι → F)) : (∑ _x ∈ U, Fintype.card F ^ t) = Fintype.card F ^ t * U.card := by
    simp [mul_comm]
  rw [← hc, Finset.sum_filter]
  apply Finset.sum_le_sum
  intro x _
  split_ifs with he h h
  · exact Nat.pow_le_pow_right Fintype.card_pos he.2
  · exact (h he.1).elim
  · exact Nat.zero_le _
  · exact le_rfl

end RigorousNN.Autoregressive.ReadCoverage
