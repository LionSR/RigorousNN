/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
module

public import RigorousNN.Autoregressive.Evidence.LocalReread

/-!
# Prefix checkpoints for sparse rereads of intervals

Cache the parity of every `2d+1`st prefix. Each endpoint is within `d` cells
of its nearest checkpoint. Consequently one prefix parity needs at most `d`
raw probes and an interval parity needs at most `2d` raw probes, regardless of
the physical length of the interval.
-/

@[expose] public section

namespace RigorousNN.Autoregressive.LocalReread

open scoped BigOperators
open LinearReread

/-- Binary selection mask for the first `t` cells. Ends beyond the input
select its entire prefix. -/
def prefixMask {n : ℕ} (t : ℕ) (i : Fin n) : ZMod 2 := if i.val < t then 1 else 0

/-- Subtracting the endpoints' prefix masks selects their intervening cells. -/
def intervalMask {n : ℕ} (a b : ℕ) : Fin n → ZMod 2 :=
  prefixMask b - prefixMask a

private def nearest (d t : ℕ) := (t + d) / (2 * d + 1)

private def rounded (d t : ℕ) := nearest d t * (2 * d + 1)

private theorem rounded_le (d t : ℕ) : rounded d t ≤ t + d :=
  Nat.div_mul_le_self _ _

private theorem le_rounded (d t : ℕ) : t ≤ rounded d t + d := by
  have h := Nat.mod_add_div (t + d) (2 * d + 1)
  have hmod := Nat.mod_lt (t + d) (show 0 < 2 * d + 1 by omega)
  dsimp [rounded, nearest]
  rw [Nat.mul_comm (2 * d + 1)] at h
  omega

private def gap (n a b : ℕ) : Finset (Fin n) :=
  Finset.univ.filter fun i => min a b ≤ i.val ∧ i.val < max a b

private theorem gap_card (n a b : ℕ) : (gap n a b).card ≤ max a b - min a b := by
  rw [← Nat.card_Ico]
  apply Finset.card_le_card_of_injOn Fin.val
  · intro i hi
    exact Finset.mem_Ico.mpr (Finset.mem_filter.mp hi).2
  · exact Fin.val_injective.injOn

private theorem nearest_gap_card (n d t : ℕ) : (gap n t (rounded d t)).card ≤ d := by
  apply (gap_card _ _ _).trans
  have := rounded_le d t
  have := le_rounded d t
  omega

private theorem correction_depends {n a b : ℕ} (x y : Fin n → ZMod 2)
    (h : ∀ i ∈ gap n a b, x i = y i) :
    (prefixMask a - prefixMask b) ⬝ᵥ x = (prefixMask a - prefixMask b) ⬝ᵥ y := by
  apply Finset.sum_congr rfl
  intro i _
  by_cases hg : i ∈ gap n a b
  · rw [h i hg]
  · have hg' : ¬(min a b ≤ i.val ∧ i.val < max a b) := fun hi =>
      hg (Finset.mem_filter.mpr ⟨Finset.mem_univ _, hi⟩)
    have hs : prefixMask a i - prefixMask b i = 0 := by
      change (if i.val < a then (1 : ZMod 2) else 0) - (if i.val < b then 1 else 0) = 0
      by_cases ha : i.val < a <;> by_cases hb : i.val < b <;> simp [ha, hb] <;> omega
    simp [Pi.sub_apply, hs]

/-- The prefill contains one binary symbol per nonzero checkpoint. -/
def checkpointCache (n d k : ℕ) : (Fin n → ZMod 2) →ₗ[ZMod 2] (Fin k → ZMod 2) where
  toFun x j := prefixMask ((j.val + 1) * (2 * d + 1)) ⬝ᵥ x
  map_add' x y := by ext; simp
  map_smul' a x := by ext; simp

private def checkpoint {k : ℕ} (cache : Fin k → ZMod 2) (j : ℕ) : ZMod 2 :=
  if j = 0 then 0 else if h : j - 1 < k then cache ⟨j - 1, h⟩ else 0

private theorem checkpoint_eq {n d k j : ℕ} (x : Fin n → ZMod 2) (hj : j ≤ k) :
    checkpoint (checkpointCache n d k x) j = prefixMask (j * (2 * d + 1)) ⬝ᵥ x := by
  cases j with
  | zero => simp [checkpoint, prefixMask, dotProduct]
  | succ i =>
    have hi : i < k := by omega
    simp [checkpoint, checkpointCache, hi]

private def fromCheckpoint {n k : ℕ} (d : ℕ) (cache : Fin k → ZMod 2) (t : ℕ)
    (x : Fin n → ZMod 2) : ZMod 2 :=
  checkpoint cache (nearest d t) + (prefixMask t - prefixMask (rounded d t)) ⬝ᵥ x

private theorem fromCheckpoint_correct {n d k : ℕ} (x : Fin n → ZMod 2) (t : ℕ)
    (ht : nearest d t ≤ k) :
    fromCheckpoint d (checkpointCache n d k x) t x = prefixMask t ⬝ᵥ x := by
  rw [fromCheckpoint, checkpoint_eq x ht, sub_dotProduct]
  dsimp [rounded]
  abel

private theorem fromCheckpoint_depends {n d k : ℕ} (s : Fin k → ZMod 2)
    (t : ℕ) (x y : Fin n → ZMod 2) (h : ∀ i ∈ gap n t (rounded d t), x i = y i) :
    fromCheckpoint d s t x = fromCheckpoint d s t y := by
  simp only [fromCheckpoint, correction_depends x y h]

private theorem nearest_mono {d n t : ℕ} (h : t ≤ n) : nearest d t ≤ nearest d n :=
  Nat.div_le_div_right (Nat.add_le_add_right h _)

/-- Prefixes of a binary input admit a linear prefill of
`floor((n+d)/(2d+1))` bits and at most `d` raw reads per query. -/
theorem exists_prefix_protocol (n d : ℕ) :
    ∃ (cache : (Fin n → ZMod 2) →ₗ[ZMod 2] (Fin ((n + d) / (2 * d + 1)) → ZMod 2))
      (p : (Fin ((n + d) / (2 * d + 1)) → ZMod 2) → Fin (n + 1) →
        Tree (Fin n) (ZMod 2) (ZMod 2) d),
      ∀ x t, (p (cache x) t).eval x = prefixMask t.val ⬝ᵥ x := by
  let k := nearest d n
  have build (s : Fin k → ZMod 2) (t : Fin (n + 1)) :
      ∃ p : Tree (Fin n) (ZMod 2) (ZMod 2) d, ∀ x, p.eval x = fromCheckpoint d s t.val x := by
    obtain ⟨p, hp⟩ := Tree.compile_finset (gap n t.val (rounded d t.val))
      (fromCheckpoint d s t.val) (fromCheckpoint_depends s t.val)
    obtain ⟨p', hp'⟩ := p.exists_of_le (nearest_gap_card _ _ _)
    exact ⟨p', fun x => (hp' x).trans (hp x)⟩
  choose p hp using build
  refine ⟨checkpointCache n d k, p, fun x t => ?_⟩
  exact (hp _ _ x).trans (fromCheckpoint_correct x _ (nearest_mono (by omega)))

/-- Every interval parity admits the same cache as prefixes with a raw
budget of `2*d`. The cost counts both ends and permits arbitrary lengths. -/
theorem exists_interval_protocol (n d : ℕ) :
    ∃ (cache : (Fin n → ZMod 2) →ₗ[ZMod 2] (Fin ((n + d) / (2 * d + 1)) → ZMod 2))
      (p : (Fin ((n + d) / (2 * d + 1)) → ZMod 2) → Fin (n + 1) → Fin (n + 1) →
        Tree (Fin n) (ZMod 2) (ZMod 2) (2 * d)),
      ∀ x a b, (p (cache x) a b).eval x = intervalMask a.val b.val ⬝ᵥ x := by
  let k := nearest d n
  have build (s : Fin k → ZMod 2) (a b : Fin (n + 1)) :
      ∃ p : Tree (Fin n) (ZMod 2) (ZMod 2) (2 * d), ∀ x,
        p.eval x = fromCheckpoint d s b.val x - fromCheckpoint d s a.val x := by
    let ga := gap n a.val (rounded d a.val)
    let gb := gap n b.val (rounded d b.val)
    have hcount : (ga ∪ gb).card ≤ 2 * d := by
      have ha := nearest_gap_card n d a.val
      have hb := nearest_gap_card n d b.val
      exact (Finset.card_union_le ga gb).trans (by dsimp [ga, gb]; omega)
    obtain ⟨p, hp⟩ := Tree.compile_finset (ga ∪ gb)
      (fun x => fromCheckpoint d s b.val x - fromCheckpoint d s a.val x) (by
        intro x y h
        rw [fromCheckpoint_depends s b.val x y (fun i hi => h i (Finset.mem_union_right ga hi)),
          fromCheckpoint_depends s a.val x y (fun i hi => h i (Finset.mem_union_left gb hi))])
    obtain ⟨p', hp'⟩ := p.exists_of_le hcount
    exact ⟨p', fun x => (hp' x).trans (hp x)⟩
  choose p hp using build
  refine ⟨checkpointCache n d k, p, fun x a b => ?_⟩
  apply (hp (checkpointCache n d k x) a b x).trans
  rw [fromCheckpoint_correct x _ (nearest_mono (by omega)),
    fromCheckpoint_correct x _ (nearest_mono (by omega)), intervalMask, sub_dotProduct]

private def blockMid (d j : ℕ) := j * (2 * d + 1) + d

private theorem midpoint_gap_card (n d t : ℕ) :
    (gap n t (blockMid d (t / (2 * d + 1)))).card ≤ d := by
  apply (gap_card _ _ _).trans
  have eqt := Nat.mod_add_div t (2 * d + 1)
  have bound := Nat.mod_lt t (show 0 < 2 * d + 1 by omega)
  dsimp [blockMid]
  rw [Nat.mul_comm (2 * d + 1)] at eqt
  omega

/-- Cache pairwise differences of block midpoints relative to the first one.
Every interval then needs at most `2*d` raw cells using exactly
`floor(n/(2*d+1))` bits, which matches the disjoint-block converse for all n. -/
theorem exists_optimal_even_interval_protocol (n d : ℕ) :
    ∃ (cache : (Fin n → ZMod 2) →ₗ[ZMod 2] (Fin (n / (2 * d + 1)) → ZMod 2))
      (p : (Fin (n / (2 * d + 1)) → ZMod 2) → Fin (n + 1) → Fin (n + 1) →
        Tree (Fin n) (ZMod 2) (ZMod 2) (2 * d)),
      ∀ x a b, (p (cache x) a b).eval x = intervalMask a.val b.val ⬝ᵥ x := by
  let k := n / (2 * d + 1)
  let group (t : ℕ) := t / (2 * d + 1)
  let ref (t : ℕ) := blockMid d (group t)
  let cache : (Fin n → ZMod 2) →ₗ[ZMod 2] (Fin k → ZMod 2) :=
    LinearMap.pi fun j => dotProductEquiv _ _ (prefixMask (blockMid d (j.val + 1)) - prefixMask d)
  have access (x : Fin n → ZMod 2) (j : ℕ) (hj : j ≤ k) :
      checkpoint (cache x) j = (prefixMask (blockMid d j) - prefixMask d) ⬝ᵥ x := by
    cases j with
    | zero => simp [checkpoint, blockMid]
    | succ j =>
      have hi : j < k := by omega
      simp [checkpoint, hi, cache]
  let adjust (z : Fin k → ZMod 2) (t : ℕ) (x : Fin n → ZMod 2) :=
    checkpoint z (group t) + (prefixMask t - prefixMask (ref t)) ⬝ᵥ x
  have eqv (x : Fin n → ZMod 2) (t : Fin (n + 1)) :
      adjust (cache x) t.val x = prefixMask t.val ⬝ᵥ x - prefixMask d ⬝ᵥ x := by
    have ht : group t.val ≤ k := Nat.div_le_div_right (by omega)
    simp only [adjust, access _ _ ht, sub_dotProduct, ref]
    abel
  have make (z : Fin k → ZMod 2) (a b : Fin (n + 1)) :
      ∃ p : Tree (Fin n) (ZMod 2) (ZMod 2) (2 * d),
        ∀ x, p.eval x = adjust z b.val x - adjust z a.val x := by
    let ga := gap n a.val (ref a.val)
    let gb := gap n b.val (ref b.val)
    have cap : (ga ∪ gb).card ≤ 2 * d := by
      have ha : ga.card ≤ d := midpoint_gap_card n d a.val
      have hb : gb.card ≤ d := midpoint_gap_card n d b.val
      exact (Finset.card_union_le ga gb).trans (by omega)
    obtain ⟨p, hp⟩ := Tree.compile_finset (ga ∪ gb) (fun x =>
      adjust z b.val x - adjust z a.val x) (by
        intro x y h
        have ha := correction_depends x y (a := a.val) (b := ref a.val)
          (fun i hi => h i (Finset.mem_union_left gb hi))
        have hb := correction_depends x y (a := b.val) (b := ref b.val)
          (fun i hi => h i (Finset.mem_union_right ga hi))
        simp only [adjust, ha, hb])
    obtain ⟨p', hp'⟩ := p.exists_of_le cap
    exact ⟨p', fun x => (hp' x).trans (hp x)⟩
  choose p hp using make
  refine ⟨cache, p, fun x a b => ?_⟩
  rw [hp, eqv, eqv, intervalMask, sub_dotProduct]
  abel

private def flat {n b k : ℕ} (hfit : k * b ≤ n) (p : Fin k × Fin b) : Fin n :=
  ⟨p.1.val * b + p.2.val, by
    have h := Nat.mul_le_mul_right b (Nat.succ_le_of_lt p.1.isLt)
    rw [Nat.succ_mul] at h
    have := p.2.isLt
    omega⟩

private theorem flat_injective {n b k : ℕ} (hfit : k * b ≤ n) :
    Function.Injective (flat hfit) := by
  rintro ⟨i, a⟩ ⟨j, c⟩ he
  have h : i.val * b + a.val = j.val * b + c.val := congrArg Fin.val he
  have hab := a.isLt
  have hcb := c.isLt
  have hij : i = j := by
    by_contra hne
    rcases lt_or_gt_of_ne hne with hlt | hgt
    · have hh := Nat.mul_le_mul_right b (show i.val + 1 ≤ j.val from hlt)
      rw [Nat.add_mul, Nat.one_mul] at hh
      omega
    · have hh := Nat.mul_le_mul_right b (show j.val + 1 ≤ i.val from hgt)
      rw [Nat.add_mul, Nat.one_mul] at hh
      omega
  subst j
  exact Prod.ext rfl (Fin.ext (Nat.add_left_cancel h))

private theorem block_at_flat {n b k : ℕ} (fit : k * b ≤ n) (p : Fin k × Fin b) (j : Fin k) :
    intervalMask (j.val * b) ((j.val + 1) * b) (flat fit p) =
      if p.1 = j then 1 else 0 := by
  change (if p.1.val * b + p.2.val < (j.val + 1) * b then (1 : ZMod 2) else 0) -
    (if p.1.val * b + p.2.val < j.val * b then 1 else 0) = _
  have hb := p.2.isLt
  rcases lt_trichotomy p.1 j with hlt | heq | hgt
  · have h := Nat.mul_le_mul_right b (show p.1.val + 1 ≤ j.val from hlt)
    simp only [Nat.add_mul, Nat.one_mul] at h ⊢
    simp [show p.1.val * b + p.2.val < j.val * b + b by omega,
      show p.1.val * b + p.2.val < j.val * b by omega, hlt.ne]
  · simp [← heq, Nat.add_mul, hb]
  · have h := Nat.mul_le_mul_right b (show j.val + 1 ≤ p.1.val from hgt)
    simp only [Nat.add_mul, Nat.one_mul] at h ⊢
    simp [show ¬p.1.val * b + p.2.val < j.val * b + b by omega,
      show ¬p.1.val * b + p.2.val < j.val * b by omega, hgt.ne']

/-- Any collection of full blocks lying inside the context supplies hard
interval queries, including when a tail remains after the last block. -/
theorem separated_intervals {n b k r : ℕ} (fit : k * b ≤ n) (hr : r < b) :
    Separated (fun j : Fin k =>
      intervalMask (n := n) (j.val * b) ((j.val + 1) * b)) r := by
  intro js hjs
  calc
    js.card * r < js.card * b := Nat.mul_lt_mul_of_pos_left hr (Finset.card_pos.mpr hjs)
    _ = (js ×ˢ (Finset.univ : Finset (Fin b))).card := by simp
    _ ≤ _ := by
      apply Finset.card_le_card_of_injOn (flat fit) _ (flat_injective fit).injOn
      intro p hp
      have hj := (Finset.mem_product.mp hp).1
      apply Finset.mem_filter.mpr
      exact ⟨Finset.mem_univ _, by simp [block_at_flat, hj]⟩

/-- A cache answering every interval parity requires at least
`floor(n/(r+1))` binary bits, including nonlinear caches and adaptive trees. -/
theorem interval_state_lower_bound {S : Type*} [Fintype S] (n r : ℕ)
    (cache : (Fin n → ZMod 2) → S)
    (p : S → Fin (n + 1) → Fin (n + 1) → Tree (Fin n) (ZMod 2) (ZMod 2) r)
    (correct : ∀ x a b, (p (cache x) a b).eval x = intervalMask a.val b.val ⬝ᵥ x) :
    2 ^ (n / (r + 1)) ≤ Fintype.card S := by
  let k := n / (r + 1)
  have fit : k * (r + 1) ≤ n := Nat.div_mul_le_self _ _
  let lo (j : Fin k) : Fin (n + 1) := ⟨j.val * (r + 1), by
    have := (Nat.mul_le_mul_right (r + 1) j.isLt.le).trans fit
    omega⟩
  let hi (j : Fin k) : Fin (n + 1) := ⟨(j.val + 1) * (r + 1), by
    exact Nat.lt_succ_of_le ((Nat.mul_le_mul_right (r + 1) (Nat.succ_le_of_lt j.isLt)).trans fit)⟩
  have lower := exact_state_lower_bound _ r (separated_intervals fit (Nat.lt_succ_self r))
    cache (fun s j => p s (lo j) (hi j)) (fun x j => correct x (lo j) (hi j))
  simpa [k] using lower

end RigorousNN.Autoregressive.LocalReread
