/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
import RigorousNN.NN.ExternalMemory

/-!
# FlashAttention as a program in the external-memory model

Algorithm 1 of Dao et al. as a program for the machine of `RigorousNN.NN.ExternalMemory`, with
its correctness and its costs.

1. **The program** (`flashProgram`): for every block of keys and values, a pass over all blocks of
   queries that updates the output and two row statistics in slow memory.
2. **Correctness** (`flashProgram_computesAttention`).
3. **Costs** (`flashProgram_accesses`, `flashProgram_flops_le`, `AttentionReg.card`) and the theorem
   (`flashAttention_io`): with a fast memory of at most `9 M` words, `d ≤ M ≤ N d`, exact attention
   takes `Θ(N² d² / M)` accesses, `O(N² d)` operations, and `2 N` further words of slow memory.

## References

* [DFERR22] T. Dao, D. Y. Fu, S. Ermon, A. Rudra, C. Ré, *FlashAttention: Fast and
  Memory-Efficient Exact Attention with IO-Awareness*, arXiv:2205.14135, Algorithm 1 and
  Theorems 1 and 2.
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

/-- Update the partial output and the row statistics in fast memory with the keys and values of
block `U`. The steps compute the block `Q_i K_jᵀ` of scores; the new row maxima; the exponentials
relative to the new maxima; the new normalizers; the new partial output. -/
noncomputable def flashUpdate (κ : Tiling N Tc C) (U : Fin Tc) :
    Program (FlashAddr N d) (AttentionReg B C d) :=
  let L := (κ.rows U).toList
  .seq (.compute fun
    | .s b b' => sumList (const 0) (List.finRange d) fun c => mul (reg (.q b c)) (reg (.k b' c))
    | r => reg r) <|
  .seq (.compute fun
    | .newRef b => maxList (reg (.ref b)) L fun j => reg (.s b (κ.off j))
    | r => reg r) <|
  .seq (.compute fun
    | .s b b' => exp (sub (reg (.s b b')) (reg (.newRef b)))
    | .old b => mul (exp (sub (reg (.ref b)) (reg (.newRef b)))) (reg (.norm b))
    | r => reg r) <|
  .seq (.compute fun
    | .norm b => sumList (reg (.old b)) L fun j => reg (.s b (κ.off j))
    | .ref b => reg (.newRef b)
    | r => reg r) <|
  .compute fun
    | .o b c => div (sumList (mul (reg (.old b)) (reg (.o b c))) L
        fun j => mul (reg (.s b (κ.off j))) (reg (.v (κ.off j) c))) (reg (.norm b))
    | r => reg r

/-- Set the partial output and the row statistics of block `T` to zero. -/
def flashInit (τ : Tiling N Tr B) (T : Fin Tr) : Program (FlashAddr N d) (AttentionReg B C d) :=
  .seq (.compute fun
    | .o _ _ | .norm _ | .ref _ => const 0
    | r => reg r) (storeO τ T)

/-- The inner step of FlashAttention: the queries of block `T` against the keys of block `U`. -/
noncomputable def flashStep (τ : Tiling N Tr B) (κ : Tiling N Tc C) (U : Fin Tc) (T : Fin Tr) :
    Program (FlashAddr N d) (AttentionReg B C d) :=
  .seq (loadQ τ T) (.seq (flashUpdate κ U) (storeO τ T))

/-- **FlashAttention** (Algorithm 1 of [DFERR22]). -/
noncomputable def flashProgram (τ : Tiling N Tr B) (κ : Tiling N Tc C) :
    Program (FlashAddr N d) (AttentionReg B C d) :=
  .seq (forEach (flashInit τ) (List.finRange Tr)) <|
    forEach (fun U => .seq (loadKV κ U) (forEach (flashStep τ κ U) (List.finRange Tr)))
      (List.finRange Tc)

/-! ## Correctness -/

/-- The fast memory holds the keys and values of block `U`. -/
def HoldsKV (κ : Tiling N Tc C) (U : Fin Tc) (m : FlashAddr N d → ℝ)
    (s : MemState (FlashAddr N d) (AttentionReg B C d)) : Prop :=
  ∀ j ∈ κ.rows U, ∀ c, s.fast (.k (κ.off j) c) = m (.k j c) ∧ s.fast (.v (κ.off j) c) = m (.v j c)

/-- The slow memory holds the state of row `i` after the keys in `P`. -/
def RowState (m : FlashAddr N d → ℝ) (P : Finset (Fin N)) (a : FlashAddr N d → ℝ) (i : Fin N) :
    Prop :=
  a (.extra (.inl i)) = ∑ j ∈ P, Real.exp (scoreOf m i j - a (.extra (.inr i))) ∧
    ∀ c, a (.o i c) = softAvg (scoreOf m i) (fun j c => m (.v j c)) P c

/-- The values of the registers after `flashUpdate`. -/
lemma flashUpdate_run (κ : Tiling N Tc C) (U : Fin Tc)
    (s : MemState (FlashAddr N d) (AttentionReg B C d)) :
    ∃ μ : Fin B → ℝ, ((flashUpdate κ U).run s).slow = s.slow ∧
      (∀ b c, ((flashUpdate κ U).run s).fast (.k b c) = s.fast (.k b c)) ∧
      (∀ b c, ((flashUpdate κ U).run s).fast (.v b c) = s.fast (.v b c)) ∧
      ∀ b, let score := fun j => ∑ c, s.fast (.q b c) * s.fast (.k (κ.off j) c)
        let w := Real.exp (s.fast (.ref b) - μ b) * s.fast (.norm b)
        ((flashUpdate κ U).run s).fast (.ref b) = μ b ∧
        ((flashUpdate κ U).run s).fast (.norm b) =
          w + ∑ j ∈ κ.rows U, Real.exp (score j - μ b) ∧
        ∀ c, ((flashUpdate κ U).run s).fast (.o b c) =
          (w * s.fast (.o b c) + ∑ j ∈ κ.rows U, Real.exp (score j - μ b) *
            s.fast (.v (κ.off j) c)) / (w + ∑ j ∈ κ.rows U, Real.exp (score j - μ b)) := by
  refine ⟨fun b => ((flashUpdate κ U).run s).fast (.ref b), rfl, fun _ _ => rfl, fun _ _ => rfl,
    fun b => ⟨rfl, ?_, fun c => ?_⟩⟩
  · simp only [flashUpdate, run, eval_sumList, eval, zero_add, Finset.sum_map_toList,
      Fin.sum_univ_def]
  · simp only [flashUpdate, run, eval_sumList, eval, zero_add, Finset.sum_map_toList,
      Fin.sum_univ_def]

/-- The inner step updates the rows of block `T` with the keys of block `U` and changes nothing
else in slow memory. -/
lemma flashStep_run {m : FlashAddr N d → ℝ} (τ : Tiling N Tr B) (κ : Tiling N Tc C) (U : Fin Tc)
    (T : Fin Tr) {s : MemState (FlashAddr N d) (AttentionReg B C d)} (hs : SameInputs m s.slow)
    (hkv : HoldsKV κ U m s) :
    SameInputs m ((flashStep τ κ U T).run s).slow ∧ HoldsKV κ U m ((flashStep τ κ U T).run s) ∧
      (∀ i P, τ.blk i ≠ T → RowState m P s.slow i →
        RowState m P ((flashStep τ κ U T).run s).slow i) ∧
      ∀ i P, τ.blk i = T → Disjoint P (κ.rows U) → RowState m P s.slow i →
        RowState m (P ∪ κ.rows U) ((flashStep τ κ U T).run s).slow i := by
  set s₁ := (loadQ (d := d) (C := C) τ T).run s with hs₁
  obtain ⟨μ, hslow, hk, hv, hrow⟩ := flashUpdate_run κ U s₁
  set s₂ := (flashUpdate κ U).run s₁ with hs₂
  have hrun : (flashStep τ κ U T).run s = (storeO τ T).run s₂ := rfl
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
    obtain ⟨h1, h2, h3⟩ := hrow (τ.off i)
    -- The update is one step of the online softmax.
    let st : FlashState d := ⟨s.slow (.extra (.inr i)), s.slow (.extra (.inl i)),
      fun c => s.slow (.extra (.inl i)) * s.slow (.o i c)⟩
    have hst : st.Represents P (scoreOf m i) fun j c => m (.v j c) := by
      refine ⟨h.1, fun c => ?_⟩
      change s.slow (.extra (.inl i)) * s.slow (.o i c) =
        ∑ j ∈ P, Real.exp (scoreOf m i j - s.slow (.extra (.inr i))) * m (.v j c)
      rcases P.eq_empty_or_nonempty with rfl | hne
      · rw [h.1]; simp
      · have hpos : (0 : ℝ) < ∑ j ∈ P, Real.exp (scoreOf m i j) :=
          Finset.sum_pos (fun _ _ => Real.exp_pos _) hne
        rw [h.1, h.2 c, softAvg]
        simp only [Real.exp_sub, div_mul_eq_mul_div, ← Finset.sum_div]
        field_simp
    have hstep := hst.step (μ (τ.off i)) hP
    have hnew : (st.step (μ (τ.off i)) (κ.rows U) (scoreOf m i) fun j c => m (.v j c)).norm =
        s₂.fast (.norm (τ.off i)) := by
      rw [h2, hn, hr]
      change _ + _ = _ + _
      congr 1
      exact Finset.sum_congr rfl fun j hj => by simp only [hscore j hj]
    refine ⟨?_, fun c => ?_⟩
    · have e1 : ((storeO τ (τ.blk i)).run s₂).slow (.extra (.inl i)) =
          s₂.fast (.norm (τ.off i)) := by simp [storeO, run]
      have e2 : ((storeO τ (τ.blk i)).run s₂).slow (.extra (.inr i)) = μ (τ.off i) := by
        rw [← h1]; simp [storeO, run]
      rw [e1, e2, ← hnew]
      exact hstep.1
    · have e3 : ((storeO τ (τ.blk i)).run s₂).slow (.o i c) = s₂.fast (.o (τ.off i) c) := by
        simp [storeO, run]
      rw [e3, ← hstep.output_eq_softAvg, FlashState.output, hnew, h2, h3 c]
      congr 1
      change _ + _ = Real.exp (s.slow (.extra (.inr i)) - μ (τ.off i)) *
        (s.slow (.extra (.inl i)) * s.slow (.o i c)) + _
      rw [hn, hr, ho, mul_assoc]
      congr 1
      exact Finset.sum_congr rfl fun j hj => by simp only [hscore j hj, hval j hj]

/-- **FlashAttention computes exact attention**, for every division of queries and keys into
blocks. -/
theorem flashProgram_computesAttention (τ : Tiling N Tr B) (κ : Tiling N Tc C) :
    (flashProgram (d := d) τ κ).ComputesAttention := by
  intro s i c
  set m := s.slow
  -- After the initialization every row has seen no keys.
  obtain ⟨h1, h2⟩ := forEach_induct (p := flashInit (d := d) (C := C) τ)
    (I := fun Z s => SameInputs m s.slow ∧ ∀ i, τ.blk i ∈ Z → RowState m ∅ s.slow i)
    (fun Z T s _ h => ⟨h.1, fun i hi => by
      by_cases hiT : τ.blk i = T
      · exact ⟨by simp [flashInit, storeO, run, eval, hiT],
          fun c => by simp [flashInit, storeO, run, eval, hiT, softAvg]⟩
      · simpa only [RowState, flashInit, storeO, run, ite_eq_right hiT, Option.elim_none] using
          h.2 i ((Finset.mem_insert.mp hi).resolve_left hiT)⟩)
    (s := s) ⟨⟨fun _ _ => rfl, fun _ _ => rfl, fun _ _ => rfl⟩, by simp⟩
  -- After the key blocks in `W` every row has seen the keys of these blocks.
  have h := forEach_induct
    (p := fun U => .seq (loadKV κ U) (forEach (flashStep (d := d) τ κ U) (List.finRange Tr)))
    (I := fun W s => SameInputs m s.slow ∧
      ∀ i, RowState m (Finset.univ.filter fun j => κ.blk j ∈ W) s.slow i)
    (fun W U s hU h => ?_) (s := (forEach (flashInit τ) (List.finRange Tr)).run s)
    ⟨h1, fun i => by simpa using h2 i (Finset.mem_univ _)⟩
  · simpa [flashProgram, run, attentionOut] using (h.2 i).2 c
  set P := Finset.univ.filter fun j => κ.blk j ∈ W with hPdef
  have hset : (Finset.univ.filter fun j => κ.blk j ∈ insert U W) = P ∪ κ.rows U := by
    ext j
    simp only [hPdef, Finset.mem_filter, Finset.mem_univ, true_and, Finset.mem_insert,
      Finset.mem_union, κ.mem_rows]
    tauto
  have hdis : Disjoint P (κ.rows U) := Finset.disjoint_left.mpr fun j hj hjU => hU <| by
    rw [← κ.mem_rows.mp hjU]; exact (Finset.mem_filter.mp hj).2
  have hkv : HoldsKV κ U m ((loadKV (B := B) κ U).run s) := fun j hj c => by
    have := κ.row_off j
    rw [κ.mem_rows.mp hj] at this
    simp only [loadKV, run, this, Option.map_some, Option.elim_some, h.1.2.1, h.1.2.2, and_self]
  -- The pass over the query blocks.
  have key := forEach_induct (p := flashStep (d := d) τ κ U)
    (I := fun Z s => SameInputs m s.slow ∧ HoldsKV κ U m s ∧
      ∀ i, RowState m (if τ.blk i ∈ Z then P ∪ κ.rows U else P) s.slow i)
    (fun Z T s hT h => by
      obtain ⟨g1, g2, g3, g4⟩ := flashStep_run τ κ U T h.1 h.2.1
      refine ⟨g1, g2, fun i => ?_⟩
      have hi := h.2.2 i
      by_cases hiT : τ.blk i = T
      · rw [hiT, ite_eq_right hT] at hi
        rw [hiT, ite_eq_left (Finset.mem_insert_self T Z)]
        exact g4 i P hiT hdis hi
      · simp only [Finset.mem_insert, hiT, false_or]
        exact g3 i _ hiT hi)
    (s := (loadKV κ U).run s) ⟨h.1, hkv, fun i => by
      rw [ite_eq_right (Finset.notMem_empty _)]; exact h.2 i⟩
  refine ⟨key.1, fun i => ?_⟩
  have hi := key.2.2 i
  rw [ite_eq_left (Finset.mem_univ _)] at hi
  rw [hset]
  exact hi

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

/-- **The number of accesses of FlashAttention**: the keys and values are loaded once; the
queries, the output and the row statistics are moved once for every block of keys, and the output
and the statistics are initialized. -/
theorem flashProgram_accesses (τ : Tiling N Tr B) (κ : Tiling N Tc C)
    (s : MemState (FlashAddr N d) (AttentionReg B C d)) :
    (flashProgram τ κ).accesses s = N * (d + 2) + 2 * (N * d) + Tc * (N * (3 * d + 4)) := by
  have hτ := τ.sum_card_rows
  have hκ := κ.sum_card_rows
  have h1 : ∀ T (s : MemState (FlashAddr N d) (AttentionReg B C d)),
      (flashInit τ T).accesses s = (τ.rows T).card * (d + 2) := fun T s => by
    simp only [flashInit, accesses, accesses_storeO, zero_add]
  have h2 : ∀ U T (s : MemState (FlashAddr N d) (AttentionReg B C d)),
      (flashStep τ κ U T).accesses s = (τ.rows T).card * (3 * d + 4) := fun U T s => by
    simp only [flashStep, flashUpdate, accesses, accesses_loadQ, accesses_storeO]
    ring
  have h3 : ∀ U (s : MemState (FlashAddr N d) (AttentionReg B C d)),
      (Program.seq (loadKV κ U) (forEach (flashStep τ κ U) (List.finRange Tr))).accesses s =
        2 * ((κ.rows U).card * d) + N * (3 * d + 4) := fun U s => by
    rw [accesses, accesses_loadKV, accesses_forEach (h2 U), ← Fin.sum_univ_def,
      ← Finset.sum_mul, hτ]
  rw [flashProgram, accesses, accesses_forEach h1, accesses_forEach h3, ← Fin.sum_univ_def,
    ← Fin.sum_univ_def, ← Finset.sum_mul, hτ, Finset.sum_add_distrib, ← Finset.mul_sum,
    ← Finset.sum_mul, hκ]
  simp only [Finset.sum_const, Finset.card_univ, Fintype.card_fin, smul_eq_mul]
  ring

/-- **The number of operations of FlashAttention.** -/
theorem flashProgram_flops_le (τ : Tiling N Tr B) (κ : Tiling N Tc C) (hd : 1 ≤ d) (hC : 1 ≤ C)
    (s : MemState (FlashAddr N d) (AttentionReg B C d)) :
    (flashProgram τ κ).flops s ≤ 13 * ((Tr * B) * (Tc * C) * d) := by
  have h1 : ∀ T (s : MemState (FlashAddr N d) (AttentionReg B C d)),
      (flashInit τ T).flops s ≤ 0 := fun T s => by
    simp [flashInit, storeO, flops, AttentionReg.sum_univ, ops]
  have h2 : ∀ U T (s : MemState (FlashAddr N d) (AttentionReg B C d)),
      (flashStep τ κ U T).flops s ≤ 13 * (B * C * d) := fun U T s => by
    have hL : (κ.rows U).toList.length ≤ C := by
      rw [Finset.length_toList]; exact κ.card_rows_le U
    have e1 : ∀ (b : Fin B) (b' : Fin C), (sumList (const 0) (List.finRange d) fun c =>
        mul (reg (AttentionReg.q b c)) (reg (.k b' c))).ops = d * 2 := fun b b' => by
      rw [ops_sumList _ _ (n := 1) fun _ => rfl]; simp [ops]
    have e2 : ∀ b : Fin B, (maxList (reg (.ref b)) (κ.rows U).toList fun j =>
        reg (AttentionReg.s (d := d) b (κ.off j))).ops = (κ.rows U).toList.length := fun b => by
      rw [ops_maxList _ _ (n := 0) fun _ => rfl]; simp [ops]
    have e3 : ∀ b : Fin B, (sumList (reg (.old b)) (κ.rows U).toList fun j =>
        reg (AttentionReg.s (d := d) b (κ.off j))).ops = (κ.rows U).toList.length := fun b => by
      rw [ops_sumList _ _ (n := 0) fun _ => rfl]; simp [ops]
    have e4 : ∀ (b : Fin B) (c : Fin d), (sumList (mul (reg (.old b)) (reg (.o b c)))
        (κ.rows U).toList fun j => mul (reg (AttentionReg.s b (κ.off j)))
          (reg (.v (κ.off j) c))).ops = 1 + (κ.rows U).toList.length * 2 := fun b c => by
      rw [ops_sumList _ _ (n := 1) fun _ => rfl]; simp [ops]
    generalize hlen : (κ.rows U).toList.length = len at *
    simp only [flashStep, loadQ, flashUpdate, storeO, flops, AttentionReg.sum_univ, e1, e2, e3, e4,
      ops, Finset.sum_const, Finset.card_univ, Fintype.card_fin, smul_eq_mul, mul_zero, zero_add,
      add_zero]
    have hBC : B ≤ B * C := Nat.le_mul_of_pos_right _ hC
    have hBCd : B * C ≤ B * C * d := Nat.le_mul_of_pos_right _ hd
    have hBl : B * len ≤ B * C := Nat.mul_le_mul_left _ hL
    have hBdl : B * len * d ≤ B * C * d := Nat.mul_le_mul_right _ hBl
    have hBd : B * d ≤ B * C * d := Nat.mul_le_mul_right _ hBC
    nlinarith
  have h3 : ∀ U (s : MemState (FlashAddr N d) (AttentionReg B C d)),
      (Program.seq (loadKV κ U) (forEach (flashStep τ κ U) (List.finRange Tr))).flops s ≤
        Tr * (13 * (B * C * d)) := fun U s => by
    have := flops_forEach_le (h2 U) (List.finRange Tr) ((loadKV κ U).run s)
    rw [List.length_finRange] at this
    simpa only [loadKV, flops, zero_add] using this
  have := Nat.add_le_add (flops_forEach_le h1 (List.finRange Tr) s) (flops_forEach_le h3
    (List.finRange Tc) ((forEach (flashInit τ) (List.finRange Tr)).run s))
  rw [List.length_finRange, List.length_finRange, mul_zero, zero_add] at this
  exact this.trans (le_of_eq (by ring))

end Flash

/-- **FlashAttention in the external-memory model** ([DFERR22], Theorems 1 and 2). Let
`1 ≤ d ≤ M ≤ N d`. There is a program with at most `9 M` registers and `2 N` words of additional
slow memory that computes exact attention with between `3 N² d² / M` and `33 N² d² / M` accesses
and at most `52 N² d` operations, on every input. -/
theorem flashAttention_io {N d M : ℕ} (hd : 1 ≤ d) (hdM : d ≤ M) (hM : M ≤ N * d) :
    ∃ (R : Type) (_ : Fintype R) (p : Program (AttentionAddr N d (Fin N ⊕ Fin N)) R),
      Fintype.card R ≤ 9 * M ∧ p.ComputesAttention ∧ ∀ s,
        3 * (N ^ 2 * d ^ 2) ≤ p.accesses s * M ∧
        p.accesses s * M ≤ 33 * (N ^ 2 * d ^ 2) ∧ p.flops s ≤ 52 * (N ^ 2 * d) := by
  -- `C = ⌊M / d⌋` rows of keys and `B = min (C, d)` rows of queries.
  set C := M / d with hC
  set B := min C d with hB
  have hC1 : 1 ≤ C := (Nat.one_le_div_iff hd).mpr hdM
  have hB1 : 1 ≤ B := le_min hC1 hd
  have hCd : C * d ≤ M := Nat.div_mul_le_self M d
  have hBC : B ≤ C := min_le_left _ _
  have hBd : B ≤ d := min_le_right _ _
  have hCN : C ≤ N := Nat.le_of_mul_le_mul_right (hCd.trans hM) hd
  have hMC : M < (C + 1) * d := by
    have := Nat.lt_div_mul_add (a := M) (b := d) hd
    rw [add_mul, one_mul]
    exact this
  set Tr := (N + B - 1) / B with hTr
  set Tc := (N + C - 1) / C with hTc
  have hup : ∀ b, 1 ≤ b → b ≤ N → (N + b - 1) / b * b ≤ 2 * N := fun b _ h2 =>
    (Nat.div_mul_le_self _ _).trans (by omega)
  have hlow : N ≤ Tc * C := by
    have := Nat.lt_div_mul_add (a := N + C - 1) (b := C) hC1
    rw [← hTc] at this
    omega
  have hTcC := hup C hC1 hCN
  have hTrB := hup B hB1 (hBC.trans hCN)
  let τ : Tiling N Tr B := .consecutive N B hB1
  let κ : Tiling N Tc C := .consecutive N C hC1
  refine ⟨AttentionReg B C d, inferInstance, flashProgram τ κ, ?_,
    flashProgram_computesAttention τ κ, fun s => ⟨?_, ?_, ?_⟩⟩
  · rw [AttentionReg.card]
    have h1 : B * d ≤ C * d := Nat.mul_le_mul_right _ hBC
    have h2 : B ≤ B * d := Nat.le_mul_of_pos_right _ hd
    have h3 : B * C ≤ C * d := by rw [mul_comm]; exact Nat.mul_le_mul_left _ hBd
    omega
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
      calc Tc * M ≤ Tc * (2 * (C * d)) := Nat.mul_le_mul_left _ (by nlinarith)
        _ = 2 * (Tc * C) * d := by ring
        _ ≤ 2 * (2 * N) * d := by gcongr
        _ = 4 * (N * d) := by ring
    have h2 : N ≤ N * d := Nat.le_mul_of_pos_right _ hd
    have h3 : N * (d + 2) + 2 * (N * d) ≤ 5 * (N * d) := by nlinarith
    have h4 : N * (3 * d + 4) ≤ 7 * (N * d) := by nlinarith
    calc _ = (N * (d + 2) + 2 * (N * d)) * M + (N * (3 * d + 4)) * (Tc * M) := by ring
      _ ≤ (5 * (N * d)) * (N * d) + (7 * (N * d)) * (4 * (N * d)) := by gcongr
      _ = _ := by ring
  · refine (flashProgram_flops_le τ κ hd hC1 s).trans ?_
    calc 13 * (Tr * B * (Tc * C) * d) ≤ 13 * ((2 * N) * (2 * N) * d) := by gcongr
      _ = _ := by ring

end NN
end RigorousNN
