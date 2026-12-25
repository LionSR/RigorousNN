/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
import RigorousNN.NN.AttentionGradient
import RigorousNN.NN.BlockMatrixIO

/-!
# FlashAttention as a program in the external-memory model

The forward pass of Dao et al. as a program for the machine of `RigorousNN.NN.ExternalMemory`, with
its correctness and its costs. The scale, the mask and the dropout factors are those of an
`AttentionScheme`; without them (`AttentionScheme.plain`) it is Algorithm 1.

1. **The program** (`blockSparseProgram`): for every block of keys and values, a pass over the
   blocks of queries that see it, which updates the output and two row statistics in slow memory.
   `flashProgram` is the case in which every block of queries sees every block of keys.
2. **Correctness** (`blockSparseProgram_run`, `flashProgram_run`,
   `flashProgram_computesAttention`).
3. **Costs** (`blockSparseProgram_accesses`, `blockSparseProgram_flops_le`, `AttentionReg.card`)
   and the theorems. With a fast memory of at most `9 M` words, `d ≤ M ≤ N d`, exact attention
   takes `Θ(N² d² / M)` accesses, `O(N² d)` operations, and `2 N` further words of slow memory
   (`flashForward_io`, `flashAttention_io`). If a block mask keeps the fraction `ρ` of the pairs of
   blocks, then `Θ(N d + ρ N² d² / M)` accesses and `O(ρ N² d)` operations suffice
   (`blockSparseAttention_io`).

## References

* [DFERR22] T. Dao, D. Y. Fu, S. Ermon, A. Rudra, C. Ré, *FlashAttention: Fast and
  Memory-Efficient Exact Attention with IO-Awareness*, arXiv:2205.14135,
  Algorithms 1 and 2, Theorems 1 and 2, and Proposition 4.
-/

open scoped BigOperators

namespace RigorousNN
namespace NN

/-! ## The program -/

section Flash

variable {N d Tr B Tc C : ℕ}

/-- The slow memory of FlashAttention: besides inputs and output, a normalizer and a reference
logit for each row. -/
abbrev FlashAddr (N d : ℕ) : Type := AttentionAddr N d (Fin N ⊕ Fin N)

open Program Expr

/-- Load the keys and values of block `U`. -/
noncomputable def loadKV (κ : Tiling N Tc C) (U : Fin Tc) :
    Program (FlashAddr N d) (AttentionReg B C d) :=
  .load fun
    | .k b c => (κ.row U b).map fun j => .k j c
    | .v b c => (κ.row U b).map fun j => .v j c
    | _ => none

/-- Load the queries, the partial output and the row statistics of block `T`. -/
noncomputable def loadQ (τ : Tiling N Tr B) (T : Fin Tr) :
    Program (FlashAddr N d) (AttentionReg B C d) :=
  .load fun
    | .q b c => (τ.row T b).map fun i => .q i c
    | .o b c => (τ.row T b).map fun i => .o i c
    | .norm b => (τ.row T b).map fun i => .extra (.inl i)
    | .ref b => (τ.row T b).map fun i => .extra (.inr i)
    | _ => none

/-- Store the partial output and the row statistics of block `T`. -/
def storeO (τ : Tiling N Tr B) (T : Fin Tr) : Program (FlashAddr N d) (AttentionReg B C d) :=
  .store fun
    | .o i c => if τ.blk i = T then some (.o (τ.off i) c) else none
    | .extra (.inl i) => if τ.blk i = T then some (.norm (τ.off i)) else none
    | .extra (.inr i) => if τ.blk i = T then some (.ref (τ.off i)) else none
    | _ => none

/-- The keys of block `U` that the row in register `b` sees. -/
noncomputable def visibleKeys (σ : AttentionScheme N) (τ : Tiling N Tr B) (κ : Tiling N Tc C)
    (T : Fin Tr) (U : Fin Tc) (b : Fin B) : List (Fin N) :=
  (τ.row T b).elim [] fun i => ((κ.rows U).filter fun j => σ.mask i j).toList

/-- Update the partial output and the row statistics in fast memory with the keys and values of
block `U`. The steps compute the block of scaled scores; the new row maxima over the visible keys;
the exponentials relative to the new maxima; the new normalizers, and the exponentials with the
dropout factors; the new partial output. -/
noncomputable def flashUpdate (σ : AttentionScheme N) (τ : Tiling N Tr B) (κ : Tiling N Tc C)
    (T : Fin Tr) (U : Fin Tc) : Program (FlashAddr N d) (AttentionReg B C d) :=
  let L := visibleKeys σ τ κ T U
  .seq (.compute fun
    | .s b b' => mul (const σ.scale) (sumList (const 0) (List.finRange d) fun c =>
        mul (reg (.q b c)) (reg (.k b' c)))
    | r => reg r) <|
  .seq (.compute fun
    | .newRef b => maxList (reg (.ref b)) (L b) fun j => reg (.s b (κ.off j))
    | r => reg r) <|
  .seq (.compute fun
    | .s b b' => exp (sub (reg (.s b b')) (reg (.newRef b)))
    | .old b => mul (exp (sub (reg (.ref b)) (reg (.newRef b)))) (reg (.norm b))
    | r => reg r) <|
  .seq (.compute fun
    | .norm b => sumList (reg (.old b)) (L b) fun j => reg (.s b (κ.off j))
    | .ref b => reg (.newRef b)
    | .s b b' => (blockEntry τ κ (fun i j => mul (reg (.s b b')) (const (σ.drop i j)))
        T U b b').getD (const 0)
    | r => reg r) <|
  .compute fun
    | .o b c => div (sumList (mul (reg (.old b)) (reg (.o b c))) (L b)
        fun j => mul (reg (.s b (κ.off j))) (reg (.v (κ.off j) c))) (reg (.norm b))
    | r => reg r

/-- Set the partial output and the row statistics of block `T` to zero. -/
def flashInit (τ : Tiling N Tr B) (T : Fin Tr) : Program (FlashAddr N d) (AttentionReg B C d) :=
  .seq (.compute fun
    | .o _ _ | .norm _ | .ref _ => const 0
    | r => reg r) (storeO τ T)

/-- The inner step of FlashAttention: the queries of block `T` against the keys of block `U`. -/
noncomputable def flashStep (σ : AttentionScheme N) (τ : Tiling N Tr B) (κ : Tiling N Tc C)
    (U : Fin Tc) (T : Fin Tr) : Program (FlashAddr N d) (AttentionReg B C d) :=
  .seq (loadQ τ T) (.seq (flashUpdate σ τ κ T U) (storeO τ T))

/-- **Block-sparse FlashAttention** ([DFERR22], Section 3.3): the forward pass without the inner
steps for the pairs of a query block and a key block that `mask` excludes. -/
noncomputable def blockSparseProgram (σ : AttentionScheme N) (τ : Tiling N Tr B)
    (κ : Tiling N Tc C) (mask : Fin Tr → Fin Tc → Bool) :
    Program (FlashAddr N d) (AttentionReg B C d) :=
  .seq (forEach (flashInit τ) (List.finRange Tr)) <|
    forEach (fun U => .seq (loadKV κ U) (forEach (fun T =>
      if mask T U then flashStep σ τ κ U T else .skip) (List.finRange Tr))) (List.finRange Tc)

/-- **The FlashAttention forward pass** (Algorithm 2 of [DFERR22]) with a scale, a mask and dropout.
The dropout factors are constants of the program; the source generates them with a random number
generator and stores its state. The reference logits start at `0` and not at `-∞`. Algorithm 1 is
the case `AttentionScheme.plain N`. -/
noncomputable def flashProgram (σ : AttentionScheme N) (τ : Tiling N Tr B) (κ : Tiling N Tc C) :
    Program (FlashAddr N d) (AttentionReg B C d) :=
  blockSparseProgram σ τ κ fun _ _ => true

/-! ## Correctness -/

/-- The fast memory holds the keys and values of block `U`. -/
def HoldsKV (κ : Tiling N Tc C) (U : Fin Tc) (m : FlashAddr N d → ℝ)
    (s : MemState (FlashAddr N d) (AttentionReg B C d)) : Prop :=
  ∀ j ∈ κ.rows U, ∀ c, s.fast (.k (κ.off j) c) = m (.k j c) ∧ s.fast (.v (κ.off j) c) = m (.v j c)

/-- The slow memory holds the state of row `i` after the keys in `P`: the reference logit, the sum
of the exponentials relative to it over the visible keys in `P`, and the output for these keys. -/
def RowState (σ : AttentionScheme N) (m : FlashAddr N d → ℝ) (P : Finset (Fin N))
    (a : FlashAddr N d → ℝ) (i : Fin N) : Prop :=
  let K := P.filter fun j => σ.mask i j
  a (.extra (.inl i)) = ∑ j ∈ K, Real.exp (σ.scale * scoreOf m i j - a (.extra (.inr i))) ∧
    ∀ c, a (.o i c) =
      softAvg (fun j => σ.scale * scoreOf m i j) (fun j c => σ.drop i j * m (.v j c)) K c

/-- The values of the registers after `flashUpdate`. -/
lemma flashUpdate_run (σ : AttentionScheme N) (τ : Tiling N Tr B) (κ : Tiling N Tc C) (T : Fin Tr)
    (U : Fin Tc) (s : MemState (FlashAddr N d) (AttentionReg B C d)) :
    ∃ μ : Fin N → ℝ, ((flashUpdate σ τ κ T U).run s).slow = s.slow ∧
      (∀ b c, ((flashUpdate σ τ κ T U).run s).fast (.k b c) = s.fast (.k b c)) ∧
      (∀ b c, ((flashUpdate σ τ κ T U).run s).fast (.v b c) = s.fast (.v b c)) ∧
      ∀ i, τ.blk i = T →
        let b := τ.off i
        let K := (κ.rows U).filter fun j => σ.mask i j
        let e := fun j => Real.exp
          (σ.scale * ∑ c, s.fast (.q b c) * s.fast (.k (κ.off j) c) - μ i)
        let w := Real.exp (s.fast (.ref b) - μ i) * s.fast (.norm b)
        ((flashUpdate σ τ κ T U).run s).fast (.ref b) = μ i ∧
        ((flashUpdate σ τ κ T U).run s).fast (.norm b) = w + ∑ j ∈ K, e j ∧
        ∀ c, ((flashUpdate σ τ κ T U).run s).fast (.o b c) =
          (w * s.fast (.o b c) + ∑ j ∈ K, e j * σ.drop i j * s.fast (.v (κ.off j) c)) /
            (w + ∑ j ∈ K, e j) := by
  refine ⟨fun i => ((flashUpdate σ τ κ T U).run s).fast (.ref (τ.off i)), rfl, fun _ _ => rfl,
    fun _ _ => rfl, fun i hi => ?_⟩
  subst hi
  have hL : visibleKeys σ τ κ (τ.blk i) U (τ.off i) =
      ((κ.rows U).filter fun j => σ.mask i j).toList := by simp [visibleKeys, τ.row_off]
  refine ⟨rfl, ?_, fun c => ?_⟩
  · simp only [flashUpdate, run, eval_sumList, eval, zero_add, hL, Finset.sum_map_toList,
      Fin.sum_univ_def]
  · simp only [flashUpdate, run, eval_sumList, eval, zero_add, hL, Finset.sum_map_toList,
      Fin.sum_univ_def]
    congr 2
    refine Finset.sum_congr rfl fun j hj => ?_
    have hrow := κ.row_off j
    rw [κ.mem_rows.mp (Finset.mem_filter.mp hj).1] at hrow
    simp only [blockEntry, τ.row_off, hrow, Option.bind_some, Option.map_some, Option.getD_some,
      eval, eval_sumList, zero_add, hL]

/-- The inner step updates the rows of block `T` with the keys of block `U` and changes nothing
else in slow memory. -/
lemma flashStep_run (σ : AttentionScheme N) {m : FlashAddr N d → ℝ} (τ : Tiling N Tr B)
    (κ : Tiling N Tc C) (U : Fin Tc) (T : Fin Tr)
    {s : MemState (FlashAddr N d) (AttentionReg B C d)} (hs : SameInputs m s.slow)
    (hkv : HoldsKV κ U m s) :
    SameInputs m ((flashStep σ τ κ U T).run s).slow ∧ HoldsKV κ U m ((flashStep σ τ κ U T).run s) ∧
      (∀ i P, τ.blk i ≠ T → RowState σ m P s.slow i →
        RowState σ m P ((flashStep σ τ κ U T).run s).slow i) ∧
      ∀ i P, τ.blk i = T → Disjoint P (κ.rows U) → RowState σ m P s.slow i →
        RowState σ m (P ∪ κ.rows U) ((flashStep σ τ κ U T).run s).slow i := by
  set s₁ := (loadQ (d := d) (C := C) τ T).run s with hs₁
  obtain ⟨μ, hslow, hk, hv, hrow⟩ := flashUpdate_run σ τ κ T U s₁
  set s₂ := (flashUpdate σ τ κ T U).run s₁ with hs₂
  have hrun : (flashStep σ τ κ U T).run s = (storeO τ T).run s₂ := rfl
  have hsl : s₂.slow = s.slow := hslow
  rw [hrun]
  refine ⟨⟨fun i c => ?_, fun i c => ?_, fun i c => ?_⟩, fun j hj c => ⟨?_, ?_⟩,
    fun i P hi h => ?_, fun i P hi hP h => ?_⟩
  · exact (congrFun hsl _).trans (hs.1 i c)
  · exact (congrFun hsl _).trans (hs.2.1 i c)
  · exact (congrFun hsl _).trans (hs.2.2 i c)
  · exact (hk _ _).trans (hkv j hj c).1
  · exact (hv _ _).trans (hkv j hj c).2
  · simpa only [RowState, storeO, run, ite_eq_right hi, Option.elim_none, hsl] using h
  · subst hi
    -- The registers hold the data of row `i`.
    have hq : ∀ c, s₁.fast (.q (τ.off i) c) = m (.q i c) := fun c => by
      simp only [hs₁, loadQ, run, τ.row_off, Option.map_some, Option.elim_some, hs.1]
    have ho : ∀ c, s₁.fast (.o (τ.off i) c) = s.slow (.o i c) := fun c => by
      simp only [hs₁, loadQ, run, τ.row_off, Option.map_some, Option.elim_some]
    have hn : s₁.fast (.norm (τ.off i)) = s.slow (.extra (.inl i)) := by
      simp only [hs₁, loadQ, run, τ.row_off, Option.map_some, Option.elim_some]
    have hr : s₁.fast (.ref (τ.off i)) = s.slow (.extra (.inr i)) := by
      simp only [hs₁, loadQ, run, τ.row_off, Option.map_some, Option.elim_some]
    have hscore : ∀ j ∈ κ.rows U,
        ∑ c, s₁.fast (.q (τ.off i) c) * s₁.fast (.k (κ.off j) c) = scoreOf m i j := fun j hj =>
      Finset.sum_congr rfl fun c _ => by
        rw [hq, show s₁.fast (.k (κ.off j) c) = m (.k j c) from (hkv j hj c).1]
    have hval : ∀ j ∈ κ.rows U, ∀ c, s₁.fast (.v (κ.off j) c) = m (.v j c) := fun j hj c =>
      (hkv j hj c).2
    obtain ⟨h1, h2, h3⟩ := hrow i rfl
    set K := (κ.rows U).filter fun j => σ.mask i j with hK
    have hKU : ∀ j ∈ K, j ∈ κ.rows U := fun j hj => (Finset.mem_filter.mp hj).1
    set x : Fin N → ℝ := fun j => σ.scale * scoreOf m i j with hx
    set v : Fin N → Fin d → ℝ := fun j c => σ.drop i j * m (.v j c) with hv'
    -- The update is one step of the online softmax.
    let st : FlashState d := ⟨s.slow (.extra (.inr i)), s.slow (.extra (.inl i)),
      fun c => s.slow (.extra (.inl i)) * s.slow (.o i c)⟩
    have hst : st.Represents (P.filter fun j => σ.mask i j) x v := by
      refine ⟨h.1, fun c => ?_⟩
      change s.slow (.extra (.inl i)) * s.slow (.o i c) =
        ∑ j ∈ P.filter (fun j => σ.mask i j), Real.exp (x j - s.slow (.extra (.inr i))) * v j c
      rcases (P.filter fun j => σ.mask i j).eq_empty_or_nonempty with he | hne
      · rw [h.1, he]; simp
      · have hpos : (0 : ℝ) < ∑ j ∈ P.filter (fun j => σ.mask i j), Real.exp (x j) :=
          Finset.sum_pos (fun _ _ => Real.exp_pos _) hne
        rw [h.1, h.2 c, softAvg]
        simp only [Real.exp_sub, div_mul_eq_mul_div, ← Finset.sum_div]
        field_simp
        exact Finset.sum_congr rfl fun j _ => by simp only [hx, hv', mul_assoc]
    have hstep := hst.step (μ i) (Finset.disjoint_filter_filter hP : Disjoint _ K)
    rw [← Finset.filter_union] at hstep
    have hnew : (st.step (μ i) K x v).norm =
        s₂.fast (.norm (τ.off i)) := by
      rw [h2, hn, hr]
      change _ + _ = _ + _
      congr 1
      exact Finset.sum_congr rfl fun j hj => by simp only [hx, hscore j (hKU j hj)]
    refine ⟨?_, fun c => ?_⟩
    · have e1 : ((storeO τ (τ.blk i)).run s₂).slow (.extra (.inl i)) =
          s₂.fast (.norm (τ.off i)) := by simp [storeO, run]
      have e2 : ((storeO τ (τ.blk i)).run s₂).slow (.extra (.inr i)) = μ i := by
        rw [← h1]; simp [storeO, run]
      rw [e1, e2, ← hnew]
      exact hstep.1
    · have e3 : ((storeO τ (τ.blk i)).run s₂).slow (.o i c) = s₂.fast (.o (τ.off i) c) := by
        simp [storeO, run]
      rw [e3, ← hstep.output_eq_softAvg, FlashState.output, hnew, h2, h3 c]
      congr 1
      change _ + _ = Real.exp (s.slow (.extra (.inr i)) - μ i) *
        (s.slow (.extra (.inl i)) * s.slow (.o i c)) + _
      rw [hn, hr, ho, mul_assoc]
      congr 1
      exact Finset.sum_congr rfl fun j hj => by
        simp only [hx, hv', hscore j (hKU j hj), hval j (hKU j hj), mul_assoc]

/-- Block-sparse FlashAttention leaves in every row the output and the row statistics for the keys
whose block is visible to the block of the query. -/
theorem blockSparseProgram_rowState (σ : AttentionScheme N) (τ : Tiling N Tr B) (κ : Tiling N Tc C)
    (mask : Fin Tr → Fin Tc → Bool) (s : MemState (FlashAddr N d) (AttentionReg B C d)) :
    SameInputs s.slow ((blockSparseProgram σ τ κ mask).run s).slow ∧
      ∀ i, RowState σ s.slow (Finset.univ.filter fun j => mask (τ.blk i) (κ.blk j))
        ((blockSparseProgram σ τ κ mask).run s).slow i := by
  set m := s.slow
  -- After the initialization every row has seen no keys.
  obtain ⟨h1, h2⟩ := forEach_induct (p := flashInit (d := d) (C := C) τ)
    (I := fun Z s => SameInputs m s.slow ∧ ∀ i, τ.blk i ∈ Z → RowState σ m ∅ s.slow i)
    (fun Z T s _ h => ⟨h.1, fun i hi => by
      by_cases hiT : τ.blk i = T
      · exact ⟨by simp [flashInit, storeO, run, eval, hiT],
          fun c => by simp [flashInit, storeO, run, eval, hiT, softAvg]⟩
      · simpa only [RowState, flashInit, storeO, run, ite_eq_right hiT, Option.elim_none] using
          h.2 i ((Finset.mem_insert.mp hi).resolve_left hiT)⟩)
    (s := s) ⟨⟨fun _ _ => rfl, fun _ _ => rfl, fun _ _ => rfl⟩, by simp⟩
  -- After the key blocks in `W` every row has seen its visible keys in these blocks.
  let P : Finset (Fin Tc) → Fin N → Finset (Fin N) := fun W i =>
    Finset.univ.filter fun j => κ.blk j ∈ W ∧ mask (τ.blk i) (κ.blk j)
  have h := forEach_induct
    (p := fun U => .seq (loadKV κ U) (forEach (fun T =>
      if mask T U then flashStep σ (d := d) τ κ U T else .skip) (List.finRange Tr)))
    (I := fun W s => SameInputs m s.slow ∧ ∀ i, RowState σ m (P W i) s.slow i)
    (fun W U s hU h => ?_) (s := (forEach (flashInit τ) (List.finRange Tr)).run s)
    ⟨h1, fun i => by simpa [P] using h2 i (Finset.mem_univ _)⟩
  · refine ⟨h.1, fun i => ?_⟩
    have := h.2 i
    simp only [P, Finset.mem_univ, true_and] at this
    exact this
  have hset : ∀ i, P (insert U W) i = if mask (τ.blk i) U then P W i ∪ κ.rows U else P W i := by
    intro i
    ext j
    by_cases hj : κ.blk j = U <;> by_cases hm : mask (τ.blk i) U = true <;>
      simp [P, κ.mem_rows, hj, hm, hU]
  have hdis : ∀ i, Disjoint (P W i) (κ.rows U) := fun i =>
    Finset.disjoint_left.mpr fun j hj hjU => hU <| by
      rw [← κ.mem_rows.mp hjU]; exact (Finset.mem_filter.mp hj).2.1
  have hkv : HoldsKV κ U m ((loadKV (B := B) κ U).run s) := fun j hj c => by
    have := κ.row_off j
    rw [κ.mem_rows.mp hj] at this
    simp only [loadKV, run, this, Option.map_some, Option.elim_some, h.1.2.1, h.1.2.2, and_self]
  -- The pass over the query blocks.
  have key := forEach_induct
    (p := fun T => if mask T U then flashStep σ (d := d) τ κ U T else .skip)
    (I := fun Z s => SameInputs m s.slow ∧ HoldsKV κ U m s ∧
      ∀ i, RowState σ m (if τ.blk i ∈ Z then P (insert U W) i else P W i) s.slow i)
    (fun Z T s hT h => by
      by_cases hm : mask T U = true
      · rw [ite_eq_left hm]
        obtain ⟨g1, g2, g3, g4⟩ := flashStep_run σ τ κ U T h.1 h.2.1
        refine ⟨g1, g2, fun i => ?_⟩
        have hi := h.2.2 i
        by_cases hiT : τ.blk i = T
        · rw [hiT, ite_eq_right hT] at hi
          rw [hiT, ite_eq_left (Finset.mem_insert_self T Z), hset, hiT, ite_eq_left hm]
          exact g4 i _ hiT (hdis i) hi
        · simp only [Finset.mem_insert, hiT, false_or]
          exact g3 i _ hiT hi
      · rw [ite_eq_right hm]
        refine ⟨h.1, h.2.1, fun i => ?_⟩
        have hi := h.2.2 i
        by_cases hiT : τ.blk i = T
        · rw [hiT, ite_eq_right hT] at hi
          rw [hiT, ite_eq_left (Finset.mem_insert_self T Z), hset, hiT, ite_eq_right hm]
          exact hi
        · simp only [Finset.mem_insert, hiT, false_or]
          exact hi)
    (s := (loadKV κ U).run s) ⟨h.1, hkv, fun i => by
      rw [ite_eq_right (Finset.notMem_empty _)]; exact h.2 i⟩
  refine ⟨key.1, fun i => ?_⟩
  have hi := key.2.2 i
  rwa [ite_eq_left (Finset.mem_univ _)] at hi

/-- **Block-sparse FlashAttention computes attention with the block mask**: the softmax runs over
the visible keys whose block is visible to the block of the query. -/
theorem blockSparseProgram_run (σ : AttentionScheme N) (τ : Tiling N Tr B) (κ : Tiling N Tc C)
    (mask : Fin Tr → Fin Tc → Bool) (s : MemState (FlashAddr N d) (AttentionReg B C d))
    (i : Fin N) (c : Fin d) :
    ((blockSparseProgram σ τ κ mask).run s).slow (.o i c) =
      { σ with mask := fun i j => mask (τ.blk i) (κ.blk j) && σ.mask i j }.out s.slow i c := by
  rw [((blockSparseProgram_rowState σ τ κ mask s).2 i).2 c, AttentionScheme.out_eq_softAvg]
  simp only [Finset.filter_filter, Bool.and_eq_true]

/-- **The FlashAttention forward pass computes attention** with every scale, mask and dropout
factors, for every division of queries and keys into blocks. -/
theorem flashProgram_run (σ : AttentionScheme N) (τ : Tiling N Tr B) (κ : Tiling N Tc C)
    (s : MemState (FlashAddr N d) (AttentionReg B C d)) (i : Fin N) (c : Fin d) :
    ((flashProgram σ τ κ).run s).slow (.o i c) = σ.out s.slow i c := by
  simp [flashProgram, blockSparseProgram_run]

/-- **FlashAttention computes exact attention.** -/
theorem flashProgram_computesAttention (τ : Tiling N Tr B) (κ : Tiling N Tc C) :
    (flashProgram (d := d) (.plain N) τ κ).ComputesAttention := fun s i c => by
  rw [flashProgram_run, AttentionScheme.plain_out]

/-! ## Costs -/

lemma accesses_loadKV (κ : Tiling N Tc C) (U : Fin Tc)
    (s : MemState (FlashAddr N d) (AttentionReg B C d)) :
    (loadKV κ U).accesses s = 2 * ((κ.rows U).card * d) := by
  simp only [loadKV, accesses, Finset.card_filter, AttentionReg.sum_univ, Option.isSome_map,
    Option.isSome_none, Finset.sum_const, Finset.card_univ, Fintype.card_fin, smul_eq_mul,
    ← Finset.mul_sum, κ.card_row_isSome]
  simp
  ring

lemma accesses_loadQ (τ : Tiling N Tr B) (T : Fin Tr)
    (s : MemState (FlashAddr N d) (AttentionReg B C d)) :
    (loadQ τ T).accesses s = (τ.rows T).card * (2 * d + 2) := by
  simp only [loadQ, accesses, Finset.card_filter, AttentionReg.sum_univ, Option.isSome_map,
    Option.isSome_none, Finset.sum_const, Finset.card_univ, Fintype.card_fin, smul_eq_mul,
    ← Finset.mul_sum, τ.card_row_isSome]
  simp
  ring

lemma accesses_storeO (τ : Tiling N Tr B) (T : Fin Tr)
    (s : MemState (FlashAddr N d) (AttentionReg B C d)) :
    (storeO τ T).accesses s = (τ.rows T).card * (d + 2) := by
  have hcard : (∑ i, if τ.blk i = T then 1 else 0) = (τ.rows T).card := by
    rw [← Finset.card_filter]; rfl
  have hsome : ∀ (i : Fin N) (r : AttentionReg B C d),
      (if (if τ.blk i = T then some r else none).isSome = true then 1 else 0) =
        if τ.blk i = T then 1 else 0 := fun i r => by split_ifs <;> simp_all
  simp only [storeO, accesses, Finset.card_filter, AttentionAddr.sum_univ, Fintype.sum_sum_type,
    hsome, Option.isSome_none, Finset.sum_const, Finset.card_univ, Fintype.card_fin, smul_eq_mul,
    ← Finset.mul_sum, hcard]
  simp
  ring

/-- **The number of accesses of block-sparse FlashAttention**: the output and the statistics are
initialized, the keys and values are loaded once, and the queries, the output and the row
statistics of a block are moved once for every key block visible to it. -/
theorem blockSparseProgram_accesses (σ : AttentionScheme N) (τ : Tiling N Tr B)
    (κ : Tiling N Tc C) (mask : Fin Tr → Fin Tc → Bool)
    (s : MemState (FlashAddr N d) (AttentionReg B C d)) :
    (blockSparseProgram σ τ κ mask).accesses s = N * (d + 2) + 2 * (N * d) +
      (∑ U, ∑ T, if mask T U then (τ.rows T).card else 0) * (3 * d + 4) := by
  have h1 : ∀ T (s : MemState (FlashAddr N d) (AttentionReg B C d)),
      (flashInit τ T).accesses s = (τ.rows T).card * (d + 2) := fun T s => by
    simp only [flashInit, accesses, accesses_storeO, zero_add]
  have h2 : ∀ U T (s : MemState (FlashAddr N d) (AttentionReg B C d)),
      (if mask T U then flashStep σ τ κ U T else .skip).accesses s =
        (if mask T U then (τ.rows T).card else 0) * (3 * d + 4) := fun U T s => by
    split_ifs
    · simp only [flashStep, flashUpdate, accesses, accesses_loadQ, accesses_storeO]
      ring
    · simp [accesses]
  have h3 : ∀ U (s : MemState (FlashAddr N d) (AttentionReg B C d)),
      (Program.seq (loadKV κ U) (forEach (fun T => if mask T U then flashStep σ τ κ U T else .skip)
        (List.finRange Tr))).accesses s = 2 * ((κ.rows U).card * d) +
          (∑ T, if mask T U then (τ.rows T).card else 0) * (3 * d + 4) := fun U s => by
    rw [accesses, accesses_loadKV, accesses_forEach (h2 U), ← Fin.sum_univ_def,
      ← Finset.sum_mul]
  rw [blockSparseProgram, accesses, accesses_forEach h1, accesses_forEach h3, ← Fin.sum_univ_def,
    ← Fin.sum_univ_def, ← Finset.sum_mul, τ.sum_card_rows, Finset.sum_add_distrib,
    ← Finset.mul_sum, ← Finset.sum_mul, ← Finset.sum_mul, κ.sum_card_rows, ← add_assoc]

/-- **The number of accesses of FlashAttention**: every query block is moved once for every key
block. -/
theorem flashProgram_accesses (σ : AttentionScheme N) (τ : Tiling N Tr B) (κ : Tiling N Tc C)
    (s : MemState (FlashAddr N d) (AttentionReg B C d)) :
    (flashProgram σ τ κ).accesses s = N * (d + 2) + 2 * (N * d) + Tc * (N * (3 * d + 4)) := by
  rw [flashProgram, blockSparseProgram_accesses]
  simp [τ.sum_card_rows, mul_assoc]

/-- The number of pairs of a query block and a key block that the mask keeps. -/
def maskCard (mask : Fin Tr → Fin Tc → Bool) : ℕ := ∑ U, ∑ T, if mask T U then 1 else 0

/-- **The number of operations of block-sparse FlashAttention.** -/
theorem blockSparseProgram_flops_le (σ : AttentionScheme N) (τ : Tiling N Tr B)
    (κ : Tiling N Tc C) (mask : Fin Tr → Fin Tc → Bool) (hd : 1 ≤ d) (hC : 1 ≤ C)
    (s : MemState (FlashAddr N d) (AttentionReg B C d)) :
    (blockSparseProgram σ τ κ mask).flops s ≤ maskCard mask * (15 * (B * C * d)) := by
  have h1 : ∀ T (s : MemState (FlashAddr N d) (AttentionReg B C d)),
      (flashInit τ T).flops s ≤ (fun _ => 0) T := fun T s => by
    simp [flashInit, storeO, flops, AttentionReg.sum_univ, ops]
  have h2 : ∀ U T (s : MemState (FlashAddr N d) (AttentionReg B C d)),
      (flashStep σ τ κ U T).flops s ≤ 15 * (B * C * d) := fun U T s => by
    have hL : ∀ b, (visibleKeys σ τ κ T U b).length ≤ C := fun b => by
      unfold visibleKeys
      cases τ.row T b with
      | none => exact Nat.zero_le _
      | some i =>
        rw [Option.elim_some, Finset.length_toList]
        exact (Finset.card_filter_le _ _).trans (κ.card_rows_le U)
    have e1 : ∀ (b : Fin B) (b' : Fin C), (sumList (const 0) (List.finRange d) fun c =>
        mul (reg (AttentionReg.q b c)) (reg (.k b' c))).ops = d * 2 := fun b b' => by
      rw [ops_sumList _ _ (n := 1) fun _ => rfl]; simp [ops]
    have q1 : ∀ {f : Fin B → ℕ} {n : ℕ}, (∀ b, f b ≤ n) → ∑ b, f b ≤ B * n := fun h =>
      (Finset.sum_le_sum fun b _ => h b).trans (by simp)
    have q2 : ∀ {D n : ℕ} {f : Fin B → Fin D → ℕ}, (∀ b c, f b c ≤ n) →
        ∑ b, ∑ c, f b c ≤ B * (D * n) := fun h =>
      q1 fun b => (Finset.sum_le_sum fun c _ => h b c).trans (by simp)
    have e2 := q1 (f := fun b => (maxList (reg (.ref b)) (visibleKeys σ τ κ T U b) fun j =>
        reg (AttentionReg.s (d := d) b (κ.off j))).ops) (n := C) fun b => by
      rw [ops_maxList _ _ (n := 0) fun _ => rfl]
      simpa only [ops, zero_add, mul_one] using hL b
    have e3 := q1 (f := fun b => (sumList (reg (.old b)) (visibleKeys σ τ κ T U b) fun j =>
        reg (AttentionReg.s (d := d) b (κ.off j))).ops) (n := C) fun b => by
      rw [ops_sumList _ _ (n := 0) fun _ => rfl]
      simpa only [ops, zero_add, mul_one] using hL b
    have e4 := q2 (f := fun b (c : Fin d) => (sumList (mul (reg (.old b)) (reg (.o b c)))
        (visibleKeys σ τ κ T U b) fun j => mul (reg (AttentionReg.s b (κ.off j)))
          (reg (.v (κ.off j) c))).ops + 1) (n := 2 + C * 2) fun b c => by
      rw [ops_sumList _ _ (n := 1) fun _ => rfl]
      have := hL b
      simp only [ops]
      omega
    have e5 := q2 fun (b : Fin B) (b' : Fin C) => ops_getD τ κ (n := 1)
      (fun i j => mul (reg (AttentionReg.s (d := d) b b')) (const (σ.drop i j)))
      (fun i j => by simp [ops]) T U b b'
    simp only [flashStep, loadQ, flashUpdate, storeO, flops, AttentionReg.sum_univ, e1,
      ops, Finset.sum_const, Finset.card_univ, Fintype.card_fin, smul_eq_mul, mul_zero, zero_add,
      add_zero] at e2 e3 e4 e5 ⊢
    have hBC : B ≤ B * C := Nat.le_mul_of_pos_right _ hC
    have hBCd : B * C ≤ B * C * d := Nat.le_mul_of_pos_right _ hd
    have hBd : B * d ≤ B * C * d := Nat.mul_le_mul_right _ hBC
    nlinarith
  have h2' : ∀ U T (s : MemState (FlashAddr N d) (AttentionReg B C d)),
      (if mask T U then flashStep σ τ κ U T else .skip).flops s ≤
        (if mask T U then 1 else 0) * (15 * (B * C * d)) := fun U T s => by
    split_ifs
    · rw [one_mul]; exact h2 U T s
    · simp [flops]
  have h3 : ∀ U (s : MemState (FlashAddr N d) (AttentionReg B C d)),
      (Program.seq (loadKV κ U) (forEach (fun T => if mask T U then flashStep σ τ κ U T else .skip)
        (List.finRange Tr))).flops s ≤
          (∑ T, if mask T U then 1 else 0) * (15 * (B * C * d)) := fun U s => by
    have := flops_forEach_le (h2' U) (List.finRange Tr) ((loadKV κ U).run s)
    rw [← Fin.sum_univ_def, ← Finset.sum_mul] at this
    simpa only [loadKV, flops, zero_add] using this
  have := Nat.add_le_add (flops_forEach_le h1 (List.finRange Tr) s) (flops_forEach_le h3
    (List.finRange Tc) ((forEach (flashInit τ) (List.finRange Tr)).run s))
  rw [← Fin.sum_univ_def, ← Fin.sum_univ_def, Finset.sum_const_zero, zero_add,
    ← Finset.sum_mul] at this
  exact this

/-- **The number of operations of FlashAttention.** -/
theorem flashProgram_flops_le (σ : AttentionScheme N) (τ : Tiling N Tr B) (κ : Tiling N Tc C)
    (hd : 1 ≤ d) (hC : 1 ≤ C) (s : MemState (FlashAddr N d) (AttentionReg B C d)) :
    (flashProgram σ τ κ).flops s ≤ 15 * ((Tr * B) * (Tc * C) * d) := by
  refine (blockSparseProgram_flops_le σ τ κ _ hd hC s).trans (le_of_eq ?_)
  simp [maskCard]
  ring

end Flash

/-- The block sizes for a fast memory of size `M`: `C = ⌊M / d⌋` rows of keys and `B = min (C, d)`
rows of queries. The registers for these blocks fit into `9 M` words. -/
lemma flash_blocks {N d M : ℕ} (hd : 1 ≤ d) (hdM : d ≤ M) (hM : M ≤ N * d) :
    let C := M / d
    let B := min C d
    (1 ≤ C ∧ 1 ≤ B ∧ B ≤ C ∧ C * d ≤ M ∧ M ≤ 2 * (C * d)) ∧
      (N ≤ (N + B - 1) / B * B ∧ (N + B - 1) / B * B ≤ 2 * N) ∧
      (N ≤ (N + C - 1) / C * C ∧ (N + C - 1) / C * C ≤ 2 * N) ∧
      Fintype.card (AttentionReg B C d) ≤ 9 * M := by
  intro C B
  have hC1 : 1 ≤ C := (Nat.one_le_div_iff hd).mpr hdM
  have hB1 : 1 ≤ B := le_min hC1 hd
  have hCd : C * d ≤ M := Nat.div_mul_le_self M d
  have hBC : B ≤ C := min_le_left _ _
  have hBd : B ≤ d := min_le_right _ _
  have hCN : C ≤ N := Nat.le_of_mul_le_mul_right (hCd.trans hM) hd
  have hMC : M < C * d + d := Nat.lt_div_mul_add (a := M) (b := d) hd
  have hdC : d ≤ C * d := Nat.le_mul_of_pos_left _ hC1
  have hblocks : ∀ b, 1 ≤ b → b ≤ N → N ≤ (N + b - 1) / b * b ∧ (N + b - 1) / b * b ≤ 2 * N :=
    fun b h1 h2 => by
      have := Nat.lt_div_mul_add (a := N + b - 1) (b := b) h1
      exact ⟨by omega, (Nat.div_mul_le_self _ _).trans (by omega)⟩
  refine ⟨⟨hC1, hB1, hBC, hCd, by omega⟩, hblocks B hB1 (hBC.trans hCN), hblocks C hC1 hCN, ?_⟩
  rw [AttentionReg.card]
  have h1 : B * d ≤ C * d := Nat.mul_le_mul_right _ hBC
  have h2 : B ≤ B * d := Nat.le_mul_of_pos_right _ hd
  have h3 : B * C ≤ C * d := by rw [mul_comm]; exact Nat.mul_le_mul_left _ hBd
  omega

/-- **The FlashAttention forward pass in the external-memory model** ([DFERR22], Algorithm 2). Let
`1 ≤ d ≤ M ≤ N d`. For every scale, mask and dropout factors there is a program with at most `9 M`
registers and `2 N` words of additional slow memory that computes attention with between
`3 N² d² / M` and `33 N² d² / M` accesses and at most `60 N² d` operations, on every input. -/
theorem flashForward_io {N d M : ℕ} (hd : 1 ≤ d) (hdM : d ≤ M) (hM : M ≤ N * d)
    (σ : AttentionScheme N) :
    ∃ (R : Type) (_ : Fintype R) (p : Program (AttentionAddr N d (Fin N ⊕ Fin N)) R),
      Fintype.card R ≤ 9 * M ∧ (∀ s i c, (p.run s).slow (.o i c) = σ.out s.slow i c) ∧ ∀ s,
        3 * (N ^ 2 * d ^ 2) ≤ p.accesses s * M ∧
        p.accesses s * M ≤ 33 * (N ^ 2 * d ^ 2) ∧ p.flops s ≤ 60 * (N ^ 2 * d) := by
  obtain ⟨⟨hC1, hB1, hBC, hCd, hMC⟩, ⟨-, hTrB⟩, ⟨hlow, hTcC⟩, hreg⟩ := flash_blocks hd hdM hM
  set C := M / d
  set B := min C d
  set Tr := (N + B - 1) / B
  set Tc := (N + C - 1) / C
  let τ : Tiling N Tr B := .consecutive N B hB1
  let κ : Tiling N Tc C := .consecutive N C hC1
  refine ⟨AttentionReg B C d, inferInstance, flashProgram σ τ κ, hreg,
    flashProgram_run σ τ κ, fun s => ⟨?_, ?_, ?_⟩⟩
  · rw [flashProgram_accesses]
    have h1 : N * d ≤ Tc * M := by
      calc N * d ≤ Tc * C * d := Nat.mul_le_mul_right _ hlow
        _ = Tc * (C * d) := by ring
        _ ≤ Tc * M := Nat.mul_le_mul_left _ hCd
    calc 3 * (N ^ 2 * d ^ 2) = 3 * (N * d) * (N * d) := by ring
      _ ≤ 3 * (N * d) * (Tc * M) := Nat.mul_le_mul_left _ h1
      _ ≤ _ := by
        have : 3 * (N * d) * (Tc * M) = (Tc * (N * (3 * d))) * M := by ring
        rw [this]
        refine Nat.mul_le_mul_right _ (le_trans (Nat.mul_le_mul_left _ (Nat.mul_le_mul_left _ ?_))
          (Nat.le_add_left _ _))
        omega
  · rw [flashProgram_accesses]
    have h1 : Tc * M ≤ 4 * (N * d) := by
      calc Tc * M ≤ Tc * (2 * (C * d)) := Nat.mul_le_mul_left _ hMC
        _ = 2 * (Tc * C) * d := by ring
        _ ≤ 2 * (2 * N) * d := by gcongr
        _ = 4 * (N * d) := by ring
    have h2 : N ≤ N * d := Nat.le_mul_of_pos_right _ hd
    have h3 : N * (d + 2) + 2 * (N * d) ≤ 5 * (N * d) := by nlinarith
    have h4 : N * (3 * d + 4) ≤ 7 * (N * d) := by nlinarith
    calc _ = (N * (d + 2) + 2 * (N * d)) * M + (N * (3 * d + 4)) * (Tc * M) := by ring
      _ ≤ (5 * (N * d)) * (N * d) + (7 * (N * d)) * (4 * (N * d)) := by gcongr
      _ = _ := by ring
  · refine (flashProgram_flops_le σ τ κ hd hC1 s).trans ?_
    calc 15 * (Tr * B * (Tc * C) * d) ≤ 15 * ((2 * N) * (2 * N) * d) := by gcongr
      _ = _ := by ring

/-- **FlashAttention in the external-memory model** ([DFERR22], Theorems 1 and 2). Let
`1 ≤ d ≤ M ≤ N d`. There is a program with at most `9 M` registers and `2 N` words of additional
slow memory that computes exact attention with between `3 N² d² / M` and `33 N² d² / M` accesses
and at most `60 N² d` operations, on every input. -/
theorem flashAttention_io {N d M : ℕ} (hd : 1 ≤ d) (hdM : d ≤ M) (hM : M ≤ N * d) :
    ∃ (R : Type) (_ : Fintype R) (p : Program (AttentionAddr N d (Fin N ⊕ Fin N)) R),
      Fintype.card R ≤ 9 * M ∧ p.ComputesAttention ∧ ∀ s,
        3 * (N ^ 2 * d ^ 2) ≤ p.accesses s * M ∧
        p.accesses s * M ≤ 33 * (N ^ 2 * d ^ 2) ∧ p.flops s ≤ 60 * (N ^ 2 * d) := by
  obtain ⟨R, hR, p, hcard, hrun, hcost⟩ := flashForward_io hd hdM hM (.plain N)
  exact ⟨R, hR, p, hcard, fun s i c => by rw [hrun, AttentionScheme.plain_out], hcost⟩

/-- **Block-sparse FlashAttention in the external-memory model** ([DFERR22], Proposition 4). Let
`1 ≤ d ≤ M ≤ N d`, let the queries and keys be divided into consecutive blocks of `min(⌊M/d⌋, d)`
and `⌊M/d⌋` rows, and let `ρ` be the fraction of the pairs of blocks that a block mask keeps. For
every scale, mask and dropout factors the program with at most `9 M` registers computes attention
restricted to these pairs, with `Θ(N d + ρ N² d² / M)` accesses and at most `60 ρ N² d`
operations. -/
theorem blockSparseAttention_io {N d M : ℕ} (hd : 1 ≤ d) (hdM : d ≤ M) (hM : M ≤ N * d)
    (σ : AttentionScheme N) :
    let C := M / d
    let B := min C d
    ∃ (hB : 0 < B) (hC : 0 < C), Fintype.card (AttentionReg B C d) ≤ 9 * M ∧
      ∀ mask : Fin ((N + B - 1) / B) → Fin ((N + C - 1) / C) → Bool,
        let τ := Tiling.consecutive N B hB
        let κ := Tiling.consecutive N C hC
        let p := blockSparseProgram (d := d) σ τ κ mask
        let ρ : ℝ := maskCard mask / (((N + B - 1) / B : ℕ) * ((N + C - 1) / C : ℕ))
        ∀ s, (∀ i c, (p.run s).slow (.o i c) =
            { σ with mask := fun i j => mask (τ.blk i) (κ.blk j) && σ.mask i j }.out s.slow i c) ∧
          (N * d + ρ * (N ^ 2 * d ^ 2 / M) : ℝ) ≤ p.accesses s ∧
          (p.accesses s : ℝ) ≤ 56 * (N * d + ρ * (N ^ 2 * d ^ 2 / M)) ∧
          (p.flops s : ℝ) ≤ 60 * (ρ * (N ^ 2 * d)) := by
  intro C B
  obtain ⟨⟨hC1, hB1, hBC, hCd, hMC⟩, ⟨hNr, hTrB⟩, ⟨hNc, hTcC⟩, hreg⟩ := flash_blocks hd hdM hM
  set Tr := (N + B - 1) / B with hTr
  set Tc := (N + C - 1) / C with hTc
  refine ⟨hB1, hC1, hreg, fun mask => ?_⟩
  intro τ κ p ρ s
  refine ⟨blockSparseProgram_run σ τ κ mask s, ?_⟩
  have hacc := blockSparseProgram_accesses σ τ κ mask s
  have hfl := blockSparseProgram_flops_le σ τ κ mask hd hC1 s
  set n := maskCard mask with hn
  set r := ∑ U, ∑ T, if mask T U then (τ.rows T).card else 0 with hr
  have hN : 1 ≤ N := Nat.pos_of_ne_zero fun h => by subst h; omega
  -- The rows of the blocks: at most `B` in each, and `B` in each but the last.
  have hrn : r ≤ n * B := by
    rw [hr, hn, maskCard, Finset.sum_mul]
    refine Finset.sum_le_sum fun U _ => ?_
    rw [Finset.sum_mul]
    refine Finset.sum_le_sum fun T _ => ?_
    split_ifs
    · rw [one_mul]; exact τ.card_rows_le T
    · exact Nat.zero_le _
  have hnr : n * B ≤ r + Tc * B := by
    have h1 : ∀ U, (∑ T, if mask T U then 1 else 0) * B ≤
        (∑ T, if mask T U then (τ.rows T).card else 0) + B := fun U => by
      have h2 : ∀ T, (if mask T U then 1 else 0) * B ≤
          (if mask T U then (τ.rows T).card else 0) + (B - (τ.rows T).card) := fun T => by
        have := τ.card_rows_le T
        split_ifs <;> omega
      rw [Finset.sum_mul]
      refine (Finset.sum_le_sum fun T _ => h2 T).trans ?_
      rw [Finset.sum_add_distrib]
      refine Nat.add_le_add_left ?_ _
      have h3 : ∑ T, (B - (τ.rows T).card) + ∑ T, (τ.rows T).card = Tr * B := by
        rw [← Finset.sum_add_distrib, Finset.sum_congr rfl fun T _ =>
          Nat.sub_add_cancel (τ.card_rows_le T), Finset.sum_const, Finset.card_univ,
          Fintype.card_fin, smul_eq_mul]
      rw [τ.sum_card_rows] at h3
      have := Nat.div_mul_le_self (N + B - 1) B
      rw [← hTr] at this
      omega
    calc n * B = ∑ U, (∑ T, if mask T U then 1 else 0) * B := by
          rw [hn, maskCard, Finset.sum_mul]
      _ ≤ ∑ U, ((∑ T, if mask T U then (τ.rows T).card else 0) + B) :=
          Finset.sum_le_sum fun U _ => h1 U
      _ = r + Tc * B := by rw [Finset.sum_add_distrib]; simp [hr, hTc]
  -- Real versions of the bounds.
  have hTr0 : (0 : ℝ) < Tr := by
    have : 0 < Tr := Nat.pos_of_ne_zero fun h => by rw [h] at hNr; omega
    exact_mod_cast this
  have hTc0 : (0 : ℝ) < Tc := by
    have : 0 < Tc := Nat.pos_of_ne_zero fun h => by rw [h] at hNc; omega
    exact_mod_cast this
  have hM0 : (0 : ℝ) < M := by exact_mod_cast (hd.trans hdM : 0 < M)
  have hρ : ρ * (Tr * Tc) = n := by
    rw [show ρ = n / (Tr * Tc) from rfl]
    exact div_mul_cancel₀ _ (mul_pos hTr0 hTc0).ne'
  have hρ0 : 0 ≤ ρ := by positivity
  have e1 : (N : ℝ) ≤ Tr * B := by exact_mod_cast hNr
  have e2 : (Tr * B : ℝ) ≤ 2 * N := by exact_mod_cast hTrB
  have e3 : (N : ℝ) ≤ Tc * C := by exact_mod_cast hNc
  have e4 : (Tc * C : ℝ) ≤ 2 * N := by exact_mod_cast hTcC
  have e5 : (C * d : ℝ) ≤ M := by exact_mod_cast hCd
  have e6 : (M : ℝ) ≤ 2 * (C * d) := by exact_mod_cast hMC
  have e7 : (B : ℝ) ≤ C := by exact_mod_cast hBC
  have e8 : (1 : ℝ) ≤ d := by exact_mod_cast hd
  have e9 : (r : ℝ) ≤ n * B := by exact_mod_cast hrn
  have e10 : (n * B : ℝ) ≤ r + Tc * B := by exact_mod_cast hnr
  have hacc' : (p.accesses s : ℝ) = N * (d + 2) + 2 * (N * d) + r * (3 * d + 4) := by
    exact_mod_cast hacc
  have hr0 : (0 : ℝ) ≤ r := Nat.cast_nonneg _
  have hN0 : (0 : ℝ) ≤ N := Nat.cast_nonneg _
  refine ⟨?_, ?_, ?_⟩
  · have h1 : (N ^ 2 * d ^ 2 / M : ℝ) ≤ Tr * Tc * (B * d) := by
      rw [div_le_iff₀ hM0]
      calc (N ^ 2 * d ^ 2 : ℝ) = N * d * (N * d) := by ring
        _ ≤ Tr * B * d * (Tc * C * d) := by gcongr
        _ = Tr * Tc * (B * d) * (C * d) := by ring
        _ ≤ _ := by gcongr
    have h2 : ρ * (N ^ 2 * d ^ 2 / M) ≤ n * B * d := by
      calc _ ≤ ρ * (Tr * Tc * (B * d)) := by gcongr
        _ = _ := by rw [← hρ]; ring
    have h3 : (n * B * d : ℝ) ≤ r * d + 2 * N * d := by
      calc (n * B * d : ℝ) ≤ (r + Tc * C) * d := by gcongr; exact e10.trans (by gcongr)
        _ ≤ (r + 2 * N) * d := by gcongr
        _ = _ := by ring
    rw [hacc']
    nlinarith [mul_nonneg hr0 (zero_le_one.trans e8 : (0 : ℝ) ≤ d)]
  · have h1 : (Tr * Tc * (B * d) : ℝ) ≤ 8 * (N ^ 2 * d ^ 2 / M) := by
      rw [← mul_div_assoc, le_div_iff₀ hM0]
      calc (Tr * Tc * (B * d) * M : ℝ) ≤ Tr * Tc * (B * d) * (2 * (C * d)) := by gcongr
        _ = 2 * ((Tr * B) * (Tc * C)) * d ^ 2 := by ring
        _ ≤ 2 * ((2 * N) * (2 * N)) * d ^ 2 := by gcongr
        _ = _ := by ring
    have h2 : (r * d : ℝ) ≤ 8 * (ρ * (N ^ 2 * d ^ 2 / M)) := by
      calc (r * d : ℝ) ≤ n * B * d := by gcongr
        _ = ρ * (Tr * Tc * (B * d)) := by rw [← hρ]; ring
        _ ≤ ρ * (8 * (N ^ 2 * d ^ 2 / M)) := by gcongr
        _ = _ := by ring
    have h3 : (r : ℝ) ≤ r * d := le_mul_of_one_le_right hr0 e8
    have h4 : (N : ℝ) ≤ N * d := le_mul_of_one_le_right hN0 e8
    rw [hacc']
    nlinarith
  · calc (p.flops s : ℝ) ≤ n * (15 * (B * C * d)) := by exact_mod_cast hfl
      _ = 15 * ρ * ((Tr * B) * (Tc * C)) * d := by rw [← hρ]; ring
      _ ≤ 15 * ρ * ((2 * N) * (2 * N)) * d := by gcongr
      _ = _ := by ring

end NN
end RigorousNN
