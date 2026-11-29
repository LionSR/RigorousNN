/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
import RigorousNN.NN.Attention

/-!
# FlashAttention: blockwise attention with an online softmax

FlashAttention (Dao, Fu, Ermon, Rudra and Ré, 2022) computes softmax attention without ever
forming the `T × T` attention matrix. The keys of one query are processed block by block, and
only a running state is kept: a reference logit `m`, the normalizer `ℓ = ∑ exp (s_j - m)` and
the accumulator `∑ exp (s_j - m) v_j` over the keys seen so far. When a new block arrives the
reference logit changes to `m'` and the old state is rescaled by `exp (m - m')`.

This file formalizes that algorithm over `ℝ` and proves that it is **exact**.

## Main definitions

* `FlashState` — the running state `(m, ℓ, acc)`; its size `dv + 2` does not depend on the
  sequence length.
* `FlashState.step` — one block update with an arbitrary new reference logit.
* `FlashState.Represents` — the invariant: the state encodes the keys processed so far.
* `flashFold` — processing a list of blocks; `AttentionHead.flashAttend` — the resulting
  attention map.

## Main results

* `FlashState.Represents.step`, `flashFold_represents` — the invariant is preserved by block
  updates, for **every** choice of reference logits.
* `AttentionHead.flashAttend_eq_attend` — for every partition of the mask into blocks,
  processed in any order with any reference logits, FlashAttention equals `attend`.
* `FlashState.exp_le_one_of_ref_ge`, `FlashState.Represents.norm_le_card`,
  `FlashState.Represents.one_le_norm` — why the reference logit is taken to be the running
  maximum: every exponential the algorithm evaluates is then at most `1`, and the normalizer
  stays in `[1, number of keys]`.

The memory-hierarchy cost model of the paper (its input/output complexity bound and lower
bound) and floating-point rounding are not formalized here.
-/

open scoped BigOperators

namespace RigorousNN
namespace NN

/-- Running state of FlashAttention for one query: reference logit, normalizer and
accumulator, both relative to the reference logit. -/
structure FlashState (dv : ℕ) where
  /-- Reference logit `m` (the running maximum in the usual implementation). -/
  ref : ℝ
  /-- Normalizer `∑ exp (s_j - m)` over the keys processed so far. -/
  norm : ℝ
  /-- Accumulator `∑ exp (s_j - m) v_j` over the keys processed so far. -/
  acc : Fin dv → ℝ

namespace FlashState

variable {ι : Type*} {dv : ℕ}

/-- The empty state. Its reference logit is irrelevant because both sums are zero. -/
def init (dv : ℕ) (m₀ : ℝ) : FlashState dv := ⟨m₀, 0, 0⟩

/-- One FlashAttention block update: move to the reference logit `m'`, rescale the old state
by `exp (m - m')`, and add the keys of the block `B` with scores `s` and values `v`. -/
noncomputable def step (st : FlashState dv) (m' : ℝ) (B : Finset ι) (s : ι → ℝ)
    (v : ι → Fin dv → ℝ) : FlashState dv where
  ref := m'
  norm := Real.exp (st.ref - m') * st.norm + ∑ j ∈ B, Real.exp (s j - m')
  acc := fun r => Real.exp (st.ref - m') * st.acc r + ∑ j ∈ B, Real.exp (s j - m') * v j r

/-- The output of FlashAttention: accumulator divided by normalizer. -/
noncomputable def output (st : FlashState dv) : Fin dv → ℝ := fun r => st.acc r / st.norm

/-- The state encodes exactly the keys in `P`. -/
def Represents (st : FlashState dv) (P : Finset ι) (s : ι → ℝ) (v : ι → Fin dv → ℝ) : Prop :=
  st.norm = ∑ j ∈ P, Real.exp (s j - st.ref) ∧
    ∀ r, st.acc r = ∑ j ∈ P, Real.exp (s j - st.ref) * v j r

/-- The empty state represents no keys. -/
lemma represents_init (m₀ : ℝ) (s : ι → ℝ) (v : ι → Fin dv → ℝ) :
    (init dv m₀).Represents (∅ : Finset ι) s v :=
  ⟨by simp [init], fun r => by simp [init]⟩

private lemma exp_rescale (m m' x : ℝ) :
    Real.exp (m - m') * Real.exp (x - m) = Real.exp (x - m') := by
  rw [← Real.exp_add]
  ring_nf

/-- **The block update preserves the invariant**, for every new reference logit. -/
theorem Represents.step [DecidableEq ι] {st : FlashState dv} {P : Finset ι} {s : ι → ℝ}
    {v : ι → Fin dv → ℝ} (h : st.Represents P s v) (m' : ℝ) {B : Finset ι}
    (hPB : Disjoint P B) : (st.step m' B s v).Represents (P ∪ B) s v := by
  refine ⟨?_, fun r => ?_⟩
  · change Real.exp (st.ref - m') * st.norm + ∑ j ∈ B, Real.exp (s j - m') =
      ∑ j ∈ P ∪ B, Real.exp (s j - m')
    rw [Finset.sum_union hPB, h.1, Finset.mul_sum]
    congr 1
    exact Finset.sum_congr rfl fun j _ => exp_rescale _ _ _
  · change Real.exp (st.ref - m') * st.acc r + ∑ j ∈ B, Real.exp (s j - m') * v j r =
      ∑ j ∈ P ∪ B, Real.exp (s j - m') * v j r
    rw [Finset.sum_union hPB, h.2 r, Finset.mul_sum]
    congr 1
    exact Finset.sum_congr rfl fun j _ => by rw [← mul_assoc, exp_rescale]

/-- The output of a state representing `P` is the softmax-weighted average over `P`. -/
theorem Represents.output_eq {st : FlashState dv} {P : Finset ι} {s : ι → ℝ}
    {v : ι → Fin dv → ℝ} (h : st.Represents P s v) (r : Fin dv) :
    st.output r = (∑ j ∈ P, Real.exp (s j) * v j r) / ∑ j ∈ P, Real.exp (s j) := by
  have hne : Real.exp (-st.ref) ≠ 0 := (Real.exp_pos _).ne'
  have hsplit : ∀ x : ℝ, Real.exp (x - st.ref) = Real.exp x * Real.exp (-st.ref) := fun x => by
    rw [← Real.exp_add]
    ring_nf
  unfold output
  rw [h.1, h.2 r]
  simp only [hsplit]
  have hnum : ∑ j ∈ P, Real.exp (s j) * Real.exp (-st.ref) * v j r =
      (∑ j ∈ P, Real.exp (s j) * v j r) * Real.exp (-st.ref) := by
    rw [Finset.sum_mul]
    exact Finset.sum_congr rfl fun j _ => by ring
  rw [hnum, ← Finset.sum_mul, mul_div_mul_right _ _ hne]

/-! ### Why the reference logit is the running maximum -/

/-- If the new reference logit dominates the old one and all scores of the block, every
exponential evaluated by the block update is at most `1`: nothing can overflow. -/
theorem exp_le_one_of_ref_ge (st : FlashState dv) {m' : ℝ} {B : Finset ι} {s : ι → ℝ}
    (hold : st.ref ≤ m') (hB : ∀ j ∈ B, s j ≤ m') :
    Real.exp (st.ref - m') ≤ 1 ∧ ∀ j ∈ B, Real.exp (s j - m') ≤ 1 :=
  ⟨Real.exp_le_one_iff.mpr (by linarith),
    fun j hj => Real.exp_le_one_iff.mpr (by linarith [hB j hj])⟩

/-- If the reference logit dominates all processed scores, the normalizer is at most the
number of processed keys. -/
theorem Represents.norm_le_card {st : FlashState dv} {P : Finset ι} {s : ι → ℝ}
    {v : ι → Fin dv → ℝ} (h : st.Represents P s v) (hle : ∀ j ∈ P, s j ≤ st.ref) :
    st.norm ≤ P.card := by
  rw [h.1]
  calc ∑ j ∈ P, Real.exp (s j - st.ref) ≤ ∑ _j ∈ P, (1 : ℝ) :=
        Finset.sum_le_sum fun j hj => Real.exp_le_one_iff.mpr (by linarith [hle j hj])
    _ = P.card := by simp

/-- If the reference logit is attained (or exceeded) by a processed score, the normalizer
is at least `1`, so the final division is well conditioned. -/
theorem Represents.one_le_norm {st : FlashState dv} {P : Finset ι} {s : ι → ℝ}
    {v : ι → Fin dv → ℝ} (h : st.Represents P s v) (hmem : ∃ j ∈ P, st.ref ≤ s j) :
    1 ≤ st.norm := by
  obtain ⟨j, hj, hjref⟩ := hmem
  rw [h.1]
  calc (1 : ℝ) ≤ Real.exp (s j - st.ref) := Real.one_le_exp (by linarith)
    _ ≤ ∑ i ∈ P, Real.exp (s i - st.ref) :=
        Finset.single_le_sum (f := fun i => Real.exp (s i - st.ref))
          (fun i _ => (Real.exp_pos _).le) hj

end FlashState

/-! ## Processing a list of blocks -/

section Fold

variable {ι : Type*} {dv : ℕ}

/-- Process a list of blocks, each with its own new reference logit. -/
noncomputable def flashFold (s : ι → ℝ) (v : ι → Fin dv → ℝ) :
    List (ℝ × Finset ι) → FlashState dv → FlashState dv
  | [], st => st
  | (m', B) :: rest, st => flashFold s v rest (st.step m' B s v)

/-- The union of the blocks of a list. -/
def blockUnion [DecidableEq ι] : List (ℝ × Finset ι) → Finset ι
  | [] => ∅
  | (_, B) :: rest => B ∪ blockUnion rest

/-- The blocks of a list are pairwise disjoint. -/
def BlocksDisjoint [DecidableEq ι] : List (ℝ × Finset ι) → Prop
  | [] => True
  | (_, B) :: rest => Disjoint B (blockUnion rest) ∧ BlocksDisjoint rest

/-- **Invariant of the blockwise pass.** Starting from a state that represents `P` and
processing pairwise disjoint blocks disjoint from `P`, the final state represents `P`
together with all the blocks. -/
theorem flashFold_represents [DecidableEq ι] (s : ι → ℝ) (v : ι → Fin dv → ℝ) :
    ∀ (blocks : List (ℝ × Finset ι)) (st : FlashState dv) (P : Finset ι),
      st.Represents P s v → BlocksDisjoint blocks → Disjoint P (blockUnion blocks) →
        (flashFold s v blocks st).Represents (P ∪ blockUnion blocks) s v
  | [], st, P, h, _, _ => by
    change st.Represents (P ∪ ∅) s v
    rw [Finset.union_empty]
    exact h
  | (m', B) :: rest, st, P, h, hdis, hP => by
    have hP' : Disjoint P (B ∪ blockUnion rest) := hP
    rw [Finset.disjoint_union_right] at hP'
    have hstep := h.step m' hP'.1
    have hrest : Disjoint (P ∪ B) (blockUnion rest) :=
      Finset.disjoint_union_left.mpr ⟨hP'.2, hdis.1⟩
    have key := flashFold_represents s v rest (st.step m' B s v) (P ∪ B) hstep hdis.2 hrest
    change (flashFold s v rest (st.step m' B s v)).Represents (P ∪ (B ∪ blockUnion rest)) s v
    rw [← Finset.union_assoc]
    exact key

/-- **Exactness of the blockwise online softmax.** Processing any list of pairwise disjoint
blocks, with any reference logits, yields the softmax-weighted average over their union. -/
theorem flashFold_output [DecidableEq ι] (s : ι → ℝ) (v : ι → Fin dv → ℝ)
    (blocks : List (ℝ × Finset ι)) (hdis : BlocksDisjoint blocks) (m₀ : ℝ) (r : Fin dv) :
    (flashFold s v blocks (FlashState.init dv m₀)).output r =
      (∑ j ∈ blockUnion blocks, Real.exp (s j) * v j r) /
        ∑ j ∈ blockUnion blocks, Real.exp (s j) := by
  have h := flashFold_represents s v blocks (FlashState.init dv m₀) ∅
    (FlashState.represents_init m₀ s v) hdis (Finset.disjoint_empty_left _)
  rw [Finset.empty_union] at h
  exact h.output_eq r

end Fold

/-! ## FlashAttention equals attention -/

namespace AttentionHead

variable {d dk dv T : ℕ}

/-- Softmax attention written as one quotient of two sums. -/
lemma attend_eq_div (h : AttentionHead d dk dv) (mask : Fin T → Finset (Fin T))
    (X : Fin T → Fin d → ℝ) (t : Fin T) (r : Fin dv) :
    h.attend mask X t r =
      (∑ s ∈ mask t, Real.exp (h.score (X t) (X s)) * h.value (X s) r) /
        ∑ s ∈ mask t, Real.exp (h.score (X t) (X s)) := by
  unfold attend weight
  rw [Finset.sum_div]
  exact Finset.sum_congr rfl fun s _ => div_mul_eq_mul_div _ _ _

/-- FlashAttention for an attention head: every query `t` processes its keys in the blocks
`blocks t`, keeping only a `FlashState`. -/
noncomputable def flashAttend (h : AttentionHead d dk dv)
    (blocks : Fin T → List (ℝ × Finset (Fin T))) (X : Fin T → Fin d → ℝ) :
    Fin T → Fin dv → ℝ :=
  fun t => (flashFold (fun j => h.score (X t) (X j)) (fun j => h.value (X j)) (blocks t)
    (FlashState.init dv 0)).output

/-- **FlashAttention is exact.** For every tiling of each query's mask into pairwise
disjoint blocks, processed in any order and with any reference logits, the blockwise
online-softmax pass computes exactly the masked softmax attention. -/
theorem flashAttend_eq_attend (h : AttentionHead d dk dv) (mask : Fin T → Finset (Fin T))
    (blocks : Fin T → List (ℝ × Finset (Fin T)))
    (hdis : ∀ t, BlocksDisjoint (blocks t)) (hcover : ∀ t, blockUnion (blocks t) = mask t)
    (X : Fin T → Fin d → ℝ) : h.flashAttend blocks X = h.attend mask X := by
  funext t r
  rw [attend_eq_div, ← hcover t]
  exact flashFold_output _ _ (blocks t) (hdis t) 0 r

/-- The causal special case: FlashAttention with blocks tiling `{s | s ≤ t}` is exact causal
attention. -/
theorem flashAttend_eq_attend_causal (h : AttentionHead d dk dv)
    (blocks : Fin T → List (ℝ × Finset (Fin T)))
    (hdis : ∀ t, BlocksDisjoint (blocks t))
    (hcover : ∀ t, blockUnion (blocks t) = Finset.Iic t) (X : Fin T → Fin d → ℝ) :
    h.flashAttend blocks X = h.attend (causalMask T) X :=
  h.flashAttend_eq_attend (causalMask T) blocks hdis hcover X

end AttentionHead

end NN
end RigorousNN
