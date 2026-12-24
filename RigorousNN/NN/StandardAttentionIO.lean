/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
import RigorousNN.NN.ExternalMemory

/-!
# Standard attention as a program in the external-memory model

Algorithm 0 of Dao et al. as a program for the machine of `RigorousNN.NN.ExternalMemory`: compute
the scores `S = Q Kᵀ` and write them to slow memory, read them to compute the probabilities
`P = softmax S` and write these, read them to compute `O = P V`.

1. **The program** (`standardProgram`): the three phases, block by block.
2. **Correctness** (`standardProgram_computesAttention`).
3. **Costs** (`standardProgram_accesses`) and the theorem (`standardAttention_io`): with a fast
   memory of at most `9 M` words, `d² ≤ M ≤ N d`, the program makes `Θ(N d + N²)` accesses.

The source states this order for all `M ∈ [d, N d]`. A small fast memory cannot form `Q Kᵀ` that
cheaply: see `RigorousNN.NN.not_product_traffic_le`.

## References

* [DFERR22] T. Dao, D. Y. Fu, S. Ermon, A. Rudra, C. Ré, *FlashAttention: Fast and
  Memory-Efficient Exact Attention with IO-Awareness*, arXiv:2205.14135, Algorithm 0 and
  Theorem 2.
-/

open scoped BigOperators

namespace RigorousNN
namespace NN

section Standard

variable {N d Tr B Tc C : ℕ}

/-- The slow memory of standard attention: besides inputs and output, the scores (`inl`) and the
probabilities (`inr`). -/
abbrev StdAddr (N d : ℕ) : Type := AttentionAddr N d (Fin N × Fin N ⊕ Fin N × Fin N)

open Program Expr

/-! ## The program -/

/-- Load the block `(T, U)` of the matrix stored at the addresses `a i j`. -/
noncomputable def loadBlock (τ : Tiling N Tr B) (κ : Tiling N Tc C)
    (a : Fin N → Fin N → StdAddr N d) (T : Fin Tr) (U : Fin Tc) :
    Program (StdAddr N d) (AttentionReg B C d) :=
  .load fun
    | .s b b' => (τ.row T b).bind fun i => (κ.row U b').map fun j => a i j
    | _ => none

/-- Load the values of block `U`. -/
noncomputable def loadV (κ : Tiling N Tc C) (U : Fin Tc) :
    Program (StdAddr N d) (AttentionReg B C d) :=
  .load fun
    | .v b c => (κ.row U b).map fun j => .v j c
    | _ => none

/-- Phase 1, block `(T, U)`: load the queries and the keys, form the scores, store them. -/
noncomputable def scoreBlock (τ : Tiling N Tr B) (κ : Tiling N Tc C) (T : Fin Tr) (U : Fin Tc) :
    Program (StdAddr N d) (AttentionReg B C d) :=
  .seq (.load fun
    | .q b c => (τ.row T b).map fun i => .q i c
    | .k b c => (κ.row U b).map fun j => .k j c
    | _ => none) <|
  .seq (.compute fun
    | .s b b' => sumList (const 0) (List.finRange d) fun c => mul (reg (.q b c)) (reg (.k b' c))
    | r => reg r) <|
  .store fun
    | .extra (.inl (i, j)) =>
        if τ.blk i = T ∧ κ.blk j = U then some (.s (τ.off i) (κ.off j)) else none
    | _ => none

/-- Phase 2, first pass: add the exponentials of block `(T, U)` to the normalizers. -/
noncomputable def normBlock (τ : Tiling N Tr B) (κ : Tiling N Tc C) (T : Fin Tr) (U : Fin Tc) :
    Program (StdAddr N d) (AttentionReg B C d) :=
  .seq (loadBlock τ κ (fun i j => .extra (.inl (i, j))) T U) <|
  .compute fun
    | .norm b => sumList (reg (.norm b)) (κ.rows U).toList fun j => exp (reg (.s b (κ.off j)))
    | r => reg r

/-- Phase 2, second pass: compute and store the probabilities of block `(T, U)`. -/
noncomputable def probBlock (τ : Tiling N Tr B) (κ : Tiling N Tc C) (T : Fin Tr) (U : Fin Tc) :
    Program (StdAddr N d) (AttentionReg B C d) :=
  .seq (loadBlock τ κ (fun i j => .extra (.inl (i, j))) T U) <|
  .seq (.compute fun
    | .s b b' => div (exp (reg (.s b b'))) (reg (.norm b))
    | r => reg r) <|
  .store fun
    | .extra (.inr (i, j)) =>
        if τ.blk i = T ∧ κ.blk j = U then some (.s (τ.off i) (κ.off j)) else none
    | _ => none

/-- Phase 2 for the rows of block `T`. -/
noncomputable def probRows (τ : Tiling N Tr B) (κ : Tiling N Tc C) (T : Fin Tr) :
    Program (StdAddr N d) (AttentionReg B C d) :=
  .seq (.compute fun
    | .norm _ => const 0
    | r => reg r) <|
  .seq (forEach (normBlock τ κ T) (List.finRange Tc)) (forEach (probBlock τ κ T) (List.finRange Tc))

/-- Phase 3, block `(T, U)`: add the probabilities times the values to the output. -/
noncomputable def outBlock (τ : Tiling N Tr B) (κ : Tiling N Tc C) (T : Fin Tr) (U : Fin Tc) :
    Program (StdAddr N d) (AttentionReg B C d) :=
  .seq (loadV κ U) <|
  .seq (loadBlock τ κ (fun i j => .extra (.inr (i, j))) T U) <|
  .compute fun
    | .o b c => sumList (reg (.o b c)) (κ.rows U).toList fun j =>
        mul (reg (.s b (κ.off j))) (reg (.v (κ.off j) c))
    | r => reg r

/-- Phase 3 for the rows of block `T`. -/
noncomputable def outRows (τ : Tiling N Tr B) (κ : Tiling N Tc C) (T : Fin Tr) :
    Program (StdAddr N d) (AttentionReg B C d) :=
  .seq (.compute fun
    | .o _ _ => const 0
    | r => reg r) <|
  .seq (forEach (outBlock τ κ T) (List.finRange Tc)) <|
  .store fun
    | .o i c => if τ.blk i = T then some (.o (τ.off i) c) else none
    | _ => none

/-- **Standard attention** (Algorithm 0 of [DFERR22]). -/
noncomputable def standardProgram (τ : Tiling N Tr B) (κ : Tiling N Tc C) :
    Program (StdAddr N d) (AttentionReg B C d) :=
  .seq (forEach (fun T => forEach (scoreBlock τ κ T) (List.finRange Tc)) (List.finRange Tr)) <|
  .seq (forEach (probRows τ κ) (List.finRange Tr)) (forEach (outRows τ κ) (List.finRange Tr))

/-! ## Correctness -/

/-- The entries `g i j` of an `N × N` matrix are stored at `a i j` for the row blocks in `Z`, and
for the column blocks in `W` of the row block `T`. -/
def Stored (τ : Tiling N Tr B) (κ : Tiling N Tc C) (g : Fin N → Fin N → ℝ)
    (Z : Finset (Fin Tr)) (T : Option (Fin Tr)) (W : Finset (Fin Tc)) (a : Fin N → Fin N → ℝ) :
    Prop :=
  ∀ i j, τ.blk i ∈ Z ∨ (some (τ.blk i) = T ∧ κ.blk j ∈ W) → a i j = g i j

variable {τ : Tiling N Tr B} {κ : Tiling N Tc C} {g : Fin N → Fin N → ℝ}
  {a : Fin N → Fin N → ℝ} {Z : Finset (Fin Tr)}

lemma Stored.start (h : Stored τ κ g Z none ∅ a) (T : Fin Tr) : Stored τ κ g Z (some T) ∅ a :=
  fun i j hij => h i j (by simpa using hij)

lemma Stored.finish {T : Fin Tr} (h : Stored τ κ g Z (some T) Finset.univ a) :
    Stored τ κ g (insert T Z) none ∅ a :=
  fun i j hij => h i j (by simpa [or_comm] using hij)

lemma Stored.block {T : Fin Tr} {W : Finset (Fin Tc)} (h : Stored τ κ g Z (some T) W a)
    {U : Fin Tc} {a' : Fin N → Fin N → ℝ}
    (hin : ∀ i j, τ.blk i = T → κ.blk j = U → a' i j = g i j)
    (hout : ∀ i j, ¬ (τ.blk i = T ∧ κ.blk j = U) → a' i j = a i j) :
    Stored τ κ g Z (some T) (insert U W) a' := fun i j hij => by
  by_cases hb : τ.blk i = T ∧ κ.blk j = U
  · exact hin i j hb.1 hb.2
  · rw [hout i j hb]
    refine h i j ?_
    simp only [Option.some.injEq, Finset.mem_insert] at hij ⊢
    tauto

lemma loadBlock_run (ad : Fin N → Fin N → StdAddr N d)
    (s : MemState (StdAddr N d) (AttentionReg B C d)) (i j : Fin N) :
    ((loadBlock τ κ ad (τ.blk i) (κ.blk j)).run s).fast (.s (τ.off i) (κ.off j)) =
      s.slow (ad i j) := by
  simp [loadBlock, run, τ.row_off, κ.row_off]

/-- Phase 1 stores the scores. -/
lemma scores_run (τ : Tiling N Tr B) (κ : Tiling N Tc C) {m : StdAddr N d → ℝ}
    {s : MemState (StdAddr N d) (AttentionReg B C d)} (hs : SameInputs m s.slow) :
    let s' := (forEach (fun T => forEach (scoreBlock τ κ T) (List.finRange Tc))
      (List.finRange Tr)).run s
    SameInputs m s'.slow ∧ ∀ i j, s'.slow (.extra (.inl (i, j))) = scoreOf m i j := by
  let I := fun (Z : Finset (Fin Tr)) (T : Option (Fin Tr)) (W : Finset (Fin Tc))
    (s : MemState (StdAddr N d) (AttentionReg B C d)) => SameInputs m s.slow ∧
      Stored τ κ (scoreOf m) Z T W fun i j => s.slow (.extra (.inl (i, j)))
  have key := forEach_induct (p := fun T => forEach (scoreBlock τ κ T) (List.finRange Tc))
    (I := fun Z s => I Z none ∅ s) (fun Z T s _ h => by
      have := forEach_induct (p := scoreBlock τ κ T) (I := fun W s => I Z (some T) W s)
        (fun W U s _ h => ⟨h.1, h.2.block (U := U) (fun i j hi hj => ?_) fun i j hij => ?_⟩)
        (s := s) ⟨h.1, h.2.start T⟩
      · exact ⟨this.1, this.2.finish⟩
      · subst hi hj
        simp only [scoreBlock, run, and_self, ite_true, Option.elim_some, eval_sumList, eval,
          zero_add, τ.row_off, κ.row_off, Option.map_some, h.1.1, h.1.2.1, scoreOf,
          Fin.sum_univ_def]
      · simp only [scoreBlock, run, ite_eq_right hij, Option.elim_none])
    (s := s) ⟨hs, fun i j h => by simp at h⟩
  exact ⟨key.1, fun i j => key.2 i j (Or.inl (Finset.mem_univ _))⟩

/-- Phase 2 stores the probabilities. -/
lemma probs_run (τ : Tiling N Tr B) (κ : Tiling N Tc C) {m : StdAddr N d → ℝ}
    {s : MemState (StdAddr N d) (AttentionReg B C d)} (hs : SameInputs m s.slow)
    (hS : ∀ i j, s.slow (.extra (.inl (i, j))) = scoreOf m i j) :
    let s' := (forEach (probRows τ κ) (List.finRange Tr)).run s
    SameInputs m s'.slow ∧ ∀ i j, s'.slow (.extra (.inr (i, j))) =
      Real.exp (scoreOf m i j) / ∑ j', Real.exp (scoreOf m i j') := by
  let J := fun a : StdAddr N d → ℝ =>
    SameInputs m a ∧ ∀ i j, a (.extra (.inl (i, j))) = scoreOf m i j
  let p := fun i j => Real.exp (scoreOf m i j) / ∑ j', Real.exp (scoreOf m i j')
  have key := forEach_induct (p := probRows τ κ) (I := fun Z s => J s.slow ∧
      Stored τ κ p Z none ∅ fun i j => s.slow (.extra (.inr (i, j)))) (fun Z T s _ h => by
      -- The first pass computes the normalizers.
      set s₀ : MemState (StdAddr N d) (AttentionReg B C d) := (Program.compute fun
        | .norm _ => const 0
        | r => reg r).run s with hs₀
      have h1 := forEach_induct (p := normBlock τ κ T) (I := fun W s' => s'.slow = s.slow ∧
          ∀ i, τ.blk i = T → s'.fast (.norm (τ.off i)) =
            ∑ j with κ.blk j ∈ W, Real.exp (scoreOf m i j))
        (fun W U s' hU h' => ⟨h'.1, fun i hi => ?_⟩) (s := s₀)
        ⟨rfl, fun i _ => by simp [hs₀, run, eval]⟩
      · set s₁ := (forEach (normBlock τ κ T) (List.finRange Tc)).run s₀ with hs₁
        have h2 := forEach_induct (p := probBlock τ κ T) (I := fun W s' => J s'.slow ∧
            (∀ i, τ.blk i = T → s'.fast (.norm (τ.off i)) = ∑ j, Real.exp (scoreOf m i j)) ∧
            Stored τ κ p Z (some T) W fun i j => s'.slow (.extra (.inr (i, j))))
          (fun W U s' _ h' => ⟨h'.1, fun i hi => h'.2.1 i hi,
            h'.2.2.block (U := U) (fun i j hi hj => ?_) fun i j hij => ?_⟩) (s := s₁)
          ⟨h1.1 ▸ h.1, fun i hi => by simpa using h1.2 i hi, h1.1 ▸ h.2.start T⟩
        · exact ⟨h2.1, h2.2.2.finish⟩
        · subst hi hj
          have e1 := loadBlock_run (τ := τ) (κ := κ) (fun i j => .extra (.inl (i, j))) s' i j
          have e2 := h'.2.1 i rfl
          simp only [probBlock, run, and_self, ite_true, Option.elim_some, eval, e1, h'.1.2, p]
          congr 1
        · simp only [probBlock, run, ite_eq_right hij, Option.elim_none]
          rfl
      · have e : ∀ j ∈ κ.rows U, ((loadBlock τ κ (fun i j => .extra (.inl (i, j))) T U).run s').fast
            (.s (τ.off i) (κ.off j)) = scoreOf m i j := fun j hj => by
          rw [← hi, ← κ.mem_rows.mp hj, loadBlock_run, h'.1, h.1.2]
        rw [κ.sum_insert hU, ← h'.2 i hi]
        simp only [normBlock, run, eval_sumList, eval, Finset.sum_map_toList]
        congr 1
        exact Finset.sum_congr rfl fun j hj => by rw [e j hj])
    (s := s) ⟨⟨hs, hS⟩, fun i j h => by simp at h⟩
  exact ⟨key.1.1, fun i j => key.2 i j (Or.inl (Finset.mem_univ _))⟩

/-- **The program computes exact attention**, for every division of queries and keys into
blocks. -/
theorem standardProgram_computesAttention (τ : Tiling N Tr B) (κ : Tiling N Tc C) :
    (standardProgram (d := d) τ κ).ComputesAttention := by
  intro s i c
  set m := s.slow with hm
  obtain ⟨h1, h2⟩ := scores_run τ κ (m := m) (s := s)
    ⟨fun _ _ => rfl, fun _ _ => rfl, fun _ _ => rfl⟩
  obtain ⟨h3, h4⟩ := probs_run τ κ h1 h2
  set s₂ := (forEach (probRows τ κ) (List.finRange Tr)).run _ with hs₂
  let J := fun a : StdAddr N d → ℝ => SameInputs m a ∧ ∀ i j, a (.extra (.inr (i, j))) =
    Real.exp (scoreOf m i j) / ∑ j', Real.exp (scoreOf m i j')
  have key := forEach_induct (p := outRows τ κ) (I := fun Z s => J s.slow ∧
      ∀ i, τ.blk i ∈ Z → ∀ c, s.slow (.o i c) = attentionOut m i c) (fun Z T s _ h => by
      set s₀ : MemState (StdAddr N d) (AttentionReg B C d) := (Program.compute fun
        | .o _ _ => const 0
        | r => reg r).run s with hs₀
      have h1 := forEach_induct (p := outBlock τ κ T) (I := fun W s' => s'.slow = s.slow ∧
          ∀ i, τ.blk i = T → ∀ c, s'.fast (.o (τ.off i) c) = ∑ j with κ.blk j ∈ W,
            Real.exp (scoreOf m i j) / (∑ j', Real.exp (scoreOf m i j')) * m (.v j c))
        (fun W U s' hU h' => ⟨h'.1, fun i hi c => ?_⟩) (s := s₀)
        ⟨rfl, fun i _ c => by simp [hs₀, run, eval]⟩
      · set s₁ := (forEach (outBlock τ κ T) (List.finRange Tc)).run s₀ with hs₁
        have hrun : (outRows τ κ T).run s = (Program.store fun
          | .o i c => if τ.blk i = T then some (AttentionReg.o (τ.off i) c) else none
          | _ => none).run s₁ := rfl
        rw [hrun]
        have hJ : J s₁.slow := h1.1 ▸ h.1
        refine ⟨hJ, fun i hi c => ?_⟩
        by_cases hiT : τ.blk i = T
        · simp only [run, ite_eq_left hiT, Option.elim_some, h1.2 i hiT c, Finset.mem_univ,
            Finset.filter_true, attentionOut, softAvg, Finset.sum_div, div_mul_eq_mul_div]
        · simp only [run, ite_eq_right hiT, Option.elim_none, h1.1]
          exact h.2 i ((Finset.mem_insert.mp hi).resolve_left hiT) c
      · set s₁ := (loadV (B := B) κ U).run s' with hs₁
        have e : ∀ j ∈ κ.rows U, ((loadBlock τ κ (fun i j => .extra (.inr (i, j))) T U).run s₁).fast
            (.s (τ.off i) (κ.off j)) =
              Real.exp (scoreOf m i j) / ∑ j', Real.exp (scoreOf m i j') := fun j hj => by
          rw [← hi, ← κ.mem_rows.mp hj, loadBlock_run, ← h.1.2 i j, ← h'.1]
          rfl
        have e' : ∀ j ∈ κ.rows U, s₁.fast (.v (κ.off j) c) = m (.v j c) := fun j hj => by
          have := κ.row_off j
          rw [κ.mem_rows.mp hj] at this
          simp only [hs₁, loadV, run, this, Option.map_some, Option.elim_some, h'.1, h.1.1.2.2]
        rw [κ.sum_insert hU, ← h'.2 i hi c]
        have hrun : ((outBlock τ κ T U).run s').fast (.o (τ.off i) c) = s'.fast (.o (τ.off i) c) +
            ∑ j ∈ κ.rows U, ((loadBlock τ κ (fun i j => .extra (.inr (i, j))) T U).run s₁).fast
              (.s (τ.off i) (κ.off j)) * s₁.fast (.v (κ.off j) c) := by
          simp only [outBlock, run, eval_sumList, eval, Finset.sum_map_toList]
          rfl
        rw [hrun]
        congr 1
        exact Finset.sum_congr rfl fun j hj => by rw [e j hj, e' j hj])
    (s := s₂) ⟨⟨h3, h4⟩, fun i hi => by simp at hi⟩
  exact key.2 i (Finset.mem_univ _) c

/-! ## Costs -/

private lemma isSome_block (x : Option (Fin N)) (y : Option (Fin N))
    (f : Fin N → Fin N → StdAddr N d) :
    (if (x.bind fun i => y.map fun j => f i j).isSome = true then 1 else 0) =
      (if x.isSome = true then 1 else 0) * (if y.isSome = true then 1 else 0) := by
  cases x <;> cases y <;> simp

lemma accesses_loadBlock (ad : Fin N → Fin N → StdAddr N d) (T : Fin Tr) (U : Fin Tc)
    (s : MemState (StdAddr N d) (AttentionReg B C d)) :
    (loadBlock τ κ ad T U).accesses s = (τ.rows T).card * (κ.rows U).card := by
  simp only [loadBlock, accesses, Finset.card_filter, AttentionReg.sum_univ, isSome_block,
    ← Finset.mul_sum, ← Finset.sum_mul, κ.card_row_isSome, τ.card_row_isSome]
  simp

private lemma card_block (T : Fin Tr) (U : Fin Tc) :
    (∑ i, ∑ j, if τ.blk i = T ∧ κ.blk j = U then 1 else 0) =
      (τ.rows T).card * (κ.rows U).card := by
  have : ∀ i j, (if τ.blk i = T ∧ κ.blk j = U then 1 else 0) =
      (if τ.blk i = T then 1 else 0) * (if κ.blk j = U then 1 else 0) := fun i j => by
    split_ifs <;> simp_all
  simp only [this, ← Finset.mul_sum, ← Finset.sum_mul]
  rw [← Finset.card_filter, ← Finset.card_filter]
  rfl

private lemma isSome_ite (P : Prop) [Decidable P] (r : AttentionReg B C d) :
    (if (if P then some r else none).isSome = true then 1 else 0) = if P then 1 else 0 := by
  split_ifs <;> simp_all

lemma accesses_scoreBlock (T : Fin Tr) (U : Fin Tc)
    (s : MemState (StdAddr N d) (AttentionReg B C d)) :
    (scoreBlock τ κ T U).accesses s =
      (τ.rows T).card * d + (κ.rows U).card * d + (τ.rows T).card * (κ.rows U).card := by
  simp only [scoreBlock, accesses, Finset.card_filter, AttentionReg.sum_univ, Option.isSome_map,
    AttentionAddr.sum_univ, Fintype.sum_sum_type, Fintype.sum_prod_type, isSome_ite, card_block,
    Finset.sum_const, Finset.card_univ, Fintype.card_fin, smul_eq_mul, ← Finset.mul_sum,
    κ.card_row_isSome, τ.card_row_isSome]
  simp
  ring

lemma accesses_probBlock (T : Fin Tr) (U : Fin Tc)
    (s : MemState (StdAddr N d) (AttentionReg B C d)) :
    (probBlock τ κ T U).accesses s = 2 * ((τ.rows T).card * (κ.rows U).card) := by
  simp only [probBlock, accesses, accesses_loadBlock, Finset.card_filter,
    AttentionAddr.sum_univ, Fintype.sum_sum_type, Fintype.sum_prod_type, isSome_ite, card_block]
  simp
  ring

lemma accesses_outBlock (T : Fin Tr) (U : Fin Tc)
    (s : MemState (StdAddr N d) (AttentionReg B C d)) :
    (outBlock τ κ T U).accesses s =
      (κ.rows U).card * d + (τ.rows T).card * (κ.rows U).card := by
  have : ∀ s : MemState (StdAddr N d) (AttentionReg B C d),
      (loadV κ U).accesses s = (κ.rows U).card * d := fun s => by
    simp only [loadV, accesses, Finset.card_filter, AttentionReg.sum_univ, Option.isSome_map,
      Finset.sum_const, Finset.card_univ, Fintype.card_fin, smul_eq_mul, ← Finset.mul_sum,
      κ.card_row_isSome]
    simp
    ring
  simp only [outBlock, accesses, this, accesses_loadBlock, add_zero]

/-- **The number of accesses of standard attention.** The scores and the probabilities are written
once and read twice and once; the queries are loaded once for every block of keys, the keys and the
values once for every block of queries. -/
theorem standardProgram_accesses (τ : Tiling N Tr B) (κ : Tiling N Tc C)
    (s : MemState (StdAddr N d) (AttentionReg B C d)) :
    (standardProgram τ κ).accesses s = N * d + 5 * N ^ 2 + (Tc + 2 * Tr) * (N * d) := by
  have hτ := τ.sum_card_rows
  have hκ := κ.sum_card_rows
  have h1 : ∀ T (s : MemState (StdAddr N d) (AttentionReg B C d)),
      (forEach (scoreBlock τ κ T) (List.finRange Tc)).accesses s =
        (τ.rows T).card * (Tc * d + N) + N * d := fun T s => by
    have e1 : ∑ U, (κ.rows U).card * d = N * d := by rw [← Finset.sum_mul, hκ]
    have e2 : ∑ U, (τ.rows T).card * (κ.rows U).card = (τ.rows T).card * N := by
      rw [← Finset.mul_sum, hκ]
    rw [accesses_forEach (accesses_scoreBlock T), ← Fin.sum_univ_def, Finset.sum_add_distrib,
      Finset.sum_add_distrib, e1, e2]
    simp only [Finset.sum_const, Finset.card_univ, Fintype.card_fin, smul_eq_mul]
    ring
  have h2 : ∀ T (s : MemState (StdAddr N d) (AttentionReg B C d)),
      (probRows τ κ T).accesses s = (τ.rows T).card * (3 * N) := fun T s => by
    have : ∀ U (s : MemState (StdAddr N d) (AttentionReg B C d)),
        (normBlock τ κ T U).accesses s = (τ.rows T).card * (κ.rows U).card := fun U s => by
      simp only [normBlock, accesses, accesses_loadBlock, add_zero]
    simp only [probRows, accesses, accesses_forEach this, accesses_forEach (accesses_probBlock T),
      ← Fin.sum_univ_def, ← Finset.mul_sum, hκ]
    ring
  have h3 : ∀ T (s : MemState (StdAddr N d) (AttentionReg B C d)),
      (outRows τ κ T).accesses s = N * d + (τ.rows T).card * (N + d) := fun T s => by
    have hcard : (∑ i, if τ.blk i = T then 1 else 0) = (τ.rows T).card := by
      rw [← Finset.card_filter]; rfl
    simp only [outRows, accesses, accesses_forEach (accesses_outBlock T), ← Fin.sum_univ_def,
      Finset.sum_add_distrib, ← Finset.mul_sum, ← Finset.sum_mul, hκ, Finset.card_filter,
      AttentionAddr.sum_univ, isSome_ite, hcard, Finset.sum_const, Finset.card_univ,
      Fintype.card_fin, smul_eq_mul]
    simp
    ring
  simp only [standardProgram, accesses, accesses_forEach h1, accesses_forEach h2,
    accesses_forEach h3, ← Fin.sum_univ_def, Finset.sum_add_distrib, ← Finset.sum_mul, hτ,
    Finset.sum_const, Finset.card_univ, Fintype.card_fin, smul_eq_mul]
  ring

end Standard

/-- **Standard attention in the external-memory model** ([DFERR22], Theorem 2, first half, for
`d² ≤ M`). Let `1 ≤ d` and `d² ≤ M ≤ N d`. There is a division into blocks for which standard
attention has at most `9 M` registers and makes between `N d + N²` and `11 (N d + N²)` accesses on
every input. It computes exact attention by `standardProgram_computesAttention`. -/
theorem standardAttention_io {N d M : ℕ} (hd : 1 ≤ d) (hdM : d ^ 2 ≤ M) (hM : M ≤ N * d) :
    ∃ (T B : ℕ) (τ : Tiling N T B), Fintype.card (AttentionReg B B d) ≤ 9 * M ∧ ∀ s,
      N * d + N ^ 2 ≤ (standardProgram (d := d) τ τ).accesses s ∧
        (standardProgram (d := d) τ τ).accesses s ≤ 11 * (N * d + N ^ 2) := by
  have hdN : d ≤ N := Nat.le_of_mul_le_mul_right (by rw [← sq]; exact hdM.trans hM) hd
  refine ⟨_, d, .consecutive N d hd, ?_, fun s => ?_⟩
  · rw [AttentionReg.card]
    have : d ≤ d * d := Nat.le_mul_of_pos_right _ hd
    rw [sq] at hdM
    omega
  · rw [standardProgram_accesses]
    have hT : (N + d - 1) / d * d ≤ 2 * N := (Nat.div_mul_le_self _ _).trans (by omega)
    generalize (N + d - 1) / d = T at hT ⊢
    have : (T + 2 * T) * (N * d) ≤ 6 * N ^ 2 := by
      calc _ = 3 * N * (T * d) := by ring
        _ ≤ 3 * N * (2 * N) := Nat.mul_le_mul_left _ hT
        _ = _ := by ring
    constructor <;> nlinarith

end NN
end RigorousNN
