/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
import Mathlib.Algebra.BigOperators.Fin
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import RigorousNN.NN.FlashAttention

/-!
# The external-memory model and attention

A machine with two memories: a slow one with addresses `A` and a fast one with registers `R`,
both holding real numbers. A program moves words between them and does arithmetic on registers.
Its *accesses* are the words moved, the cost called HBM accesses by Dao et al.; its *flops* are
the arithmetic operations.

1. **Programs** (`Program`, `Program.run`, `Program.accesses`, `Program.flops`). Arithmetic is
   given by expressions (`Expr`) in the registers. A register holds one number, and the size of
   the fast memory is the number of registers. Programs may branch on the contents of the fast
   memory.
2. **Attention** (`AttentionAddr`, `attentionOut`, `Program.ComputesAttention`): the inputs
   `Q, K, V ∈ ℝ^{N × d}` and the output `O = softmax (Q Kᵀ) V` are in slow memory.
3. **Lower bounds** (`Program.card_changed_le`, `Program.ComputesAttention.le_accesses`,
   `no_attention_algorithm_little_o`): what is changed in slow memory was written, so exact
   attention costs at least `N d` accesses with any fast memory. Hence no algorithm makes
   `o(N² d² / M)` accesses for all fast memories of size `M ∈ [d, N d]`.
4. **Blocks** (`Tiling`, `AttentionReg`): the division of the rows of a matrix into blocks, and
   registers for one block of queries and one block of keys. `FlashAttentionIO`,
   `StandardAttentionIO` and `FlashAttentionBackward` write the algorithms as programs.

## References

* [DFERR22] T. Dao, D. Y. Fu, S. Ermon, A. Rudra, C. Ré, *FlashAttention: Fast and
  Memory-Efficient Exact Attention with IO-Awareness*, arXiv:2205.14135, Section 3.2.
-/

open scoped BigOperators

namespace RigorousNN
namespace NN

/-! ## Programs -/

/-- Arithmetic expressions in the registers `R`. -/
inductive Expr (R : Type) : Type
  /-- The content of a register. -/
  | reg (r : R) : Expr R
  /-- A constant. -/
  | const (c : ℝ) : Expr R
  /-- Sum. -/
  | add (x y : Expr R) : Expr R
  /-- Difference. -/
  | sub (x y : Expr R) : Expr R
  /-- Product. -/
  | mul (x y : Expr R) : Expr R
  /-- Quotient. -/
  | div (x y : Expr R) : Expr R
  /-- Maximum. -/
  | max (x y : Expr R) : Expr R
  /-- Exponential. -/
  | exp (x : Expr R) : Expr R

namespace Expr

variable {R : Type}

/-- The value of an expression. -/
noncomputable def eval (f : R → ℝ) : Expr R → ℝ
  | reg r => f r
  | const c => c
  | add x y => x.eval f + y.eval f
  | sub x y => x.eval f - y.eval f
  | mul x y => x.eval f * y.eval f
  | div x y => x.eval f / y.eval f
  | max x y => Max.max (x.eval f) (y.eval f)
  | exp x => Real.exp (x.eval f)

/-- The number of operations in an expression. -/
def ops : Expr R → ℕ
  | reg _ => 0
  | const _ => 0
  | add x y | sub x y | mul x y | div x y | max x y => x.ops + y.ops + 1
  | exp x => x.ops + 1

/-- `z + ∑ x ∈ l, e x`, summed from the left. -/
def sumList {ι : Type} (z : Expr R) (l : List ι) (e : ι → Expr R) : Expr R :=
  l.foldl (fun acc x => add acc (e x)) z

lemma eval_sumList {ι : Type} (f : R → ℝ) (l : List ι) (e : ι → Expr R) (z : Expr R) :
    (sumList z l e).eval f = z.eval f + (l.map fun x => (e x).eval f).sum := by
  induction l generalizing z with
  | nil => simp [sumList]
  | cons x l ih =>
    change (sumList (add z (e x)) l e).eval f = _
    rw [ih, List.map_cons, List.sum_cons, eval, add_assoc]

lemma ops_sumList {ι : Type} (l : List ι) (e : ι → Expr R) {n : ℕ} (he : ∀ x, (e x).ops = n)
    (z : Expr R) : (sumList z l e).ops = z.ops + l.length * (n + 1) := by
  induction l generalizing z with
  | nil => simp [sumList]
  | cons x l ih =>
    change (sumList (add z (e x)) l e).ops = _
    rw [ih, List.length_cons, ops, he]
    ring

/-- The maximum of `z` and the `e x`, `x ∈ l`. -/
def maxList {ι : Type} (z : Expr R) (l : List ι) (e : ι → Expr R) : Expr R :=
  l.foldl (fun acc x => max acc (e x)) z

lemma ops_maxList {ι : Type} (l : List ι) (e : ι → Expr R) {n : ℕ} (he : ∀ x, (e x).ops = n)
    (z : Expr R) : (maxList z l e).ops = z.ops + l.length * (n + 1) := by
  induction l generalizing z with
  | nil => simp [maxList]
  | cons x l ih =>
    change (maxList (max z (e x)) l e).ops = _
    rw [ih, List.length_cons, ops, he]
    ring

end Expr

/-- The contents of the slow memory, with addresses `A`, and of the fast memory, with
registers `R`. -/
structure MemState (A R : Type) where
  /-- The slow memory. -/
  slow : A → ℝ
  /-- The fast memory. -/
  fast : R → ℝ

/-- Programs for a machine with a slow memory `A` and a fast memory `R`. -/
inductive Program (A R : Type) : Type
  /-- Do nothing. -/
  | skip : Program A R
  /-- Load the word at address `a` into each register `r` with `src r = some a`. -/
  | load (src : R → Option A) : Program A R
  /-- Store register `r` at each address `a` with `dst a = some r`. -/
  | store (dst : A → Option R) : Program A R
  /-- Replace the content of each register `r` by the value of `e r`. -/
  | compute (e : R → Expr R) : Program A R
  /-- Run one program after another. -/
  | seq (p q : Program A R) : Program A R
  /-- Choose how to continue from the contents of the fast memory. -/
  | branch (k : (R → ℝ) → Program A R) : Program A R

namespace Program

variable {A R : Type}

/-- The effect of a program on the two memories. -/
noncomputable def run : Program A R → MemState A R → MemState A R
  | skip, s => s
  | load src, s => { s with fast := fun r => (src r).elim (s.fast r) s.slow }
  | store dst, s => { s with slow := fun a => (dst a).elim (s.slow a) s.fast }
  | compute e, s => { s with fast := fun r => (e r).eval s.fast }
  | seq p q, s => q.run (p.run s)
  | branch k, s => (k s.fast).run s

/-- The number of words moved between the two memories. -/
noncomputable def accesses [Fintype A] [Fintype R] : Program A R → MemState A R → ℕ
  | skip, _ => 0
  | load src, _ => (Finset.univ.filter fun r => (src r).isSome).card
  | store dst, _ => (Finset.univ.filter fun a => (dst a).isSome).card
  | compute _, _ => 0
  | seq p q, s => p.accesses s + q.accesses (p.run s)
  | branch k, s => (k s.fast).accesses s

/-- The number of arithmetic operations. -/
noncomputable def flops [Fintype R] : Program A R → MemState A R → ℕ
  | skip, _ => 0
  | load _, _ => 0
  | store _, _ => 0
  | compute e, _ => ∑ r, (e r).ops
  | seq p q, s => p.flops s + q.flops (p.run s)
  | branch k, s => (k s.fast).flops s

/-- Run `p i` for all `i` in a list, in order. -/
def forEach {ι : Type} (p : ι → Program A R) : List ι → Program A R
  | [] => skip
  | i :: l => seq (p i) (forEach p l)

lemma accesses_forEach [Fintype A] [Fintype R] {ι : Type} {p : ι → Program A R} {a : ι → ℕ}
    (h : ∀ i s, (p i).accesses s = a i) (l : List ι) (s : MemState A R) :
    (forEach p l).accesses s = (l.map a).sum := by
  induction l generalizing s with
  | nil => rfl
  | cons i l ih => rw [forEach, accesses, h, ih, List.map_cons, List.sum_cons]

lemma flops_forEach_le [Fintype R] {ι : Type} {p : ι → Program A R} {a : ι → ℕ}
    (h : ∀ i s, (p i).flops s ≤ a i) (l : List ι) (s : MemState A R) :
    (forEach p l).flops s ≤ (l.map a).sum := by
  induction l generalizing s with
  | nil => simp [forEach, flops]
  | cons i l ih =>
    rw [forEach, flops, List.map_cons, List.sum_cons]
    exact Nat.add_le_add (h i s) (ih _)

/-- Induction along a loop: a property of the set of the indices already done and of the state. -/
lemma forEach_induct {T : ℕ} {p : Fin T → Program A R} (I : Finset (Fin T) → MemState A R → Prop)
    (step : ∀ Z i s, i ∉ Z → I Z s → I (insert i Z) ((p i).run s)) {s : MemState A R}
    (h : I ∅ s) : I Finset.univ ((forEach p (List.finRange T)).run s) := by
  have key : ∀ (l : List (Fin T)) (Z : Finset (Fin T)) (s : MemState A R), l.Nodup →
      (∀ i ∈ l, i ∉ Z) → I Z s → I (Z ∪ l.toFinset) ((forEach p l).run s) := by
    intro l
    induction l with
    | nil => intro Z s _ _ h; simpa [forEach, run] using h
    | cons i l ih =>
      intro Z s hl hZ h
      obtain ⟨hi, hl⟩ := List.nodup_cons.mp hl
      have := ih (insert i Z) _ hl (fun j hj hjZ => ?_)
        (step Z i s (hZ i List.mem_cons_self) h)
      · rwa [Finset.insert_union, ← Finset.union_insert, ← List.toFinset_cons] at this
      · rcases Finset.mem_insert.mp hjZ with rfl | hjZ
        · exact hi hj
        · exact hZ j (List.mem_cons_of_mem _ hj) hjZ
  have := key (List.finRange T) ∅ s (List.nodup_finRange T) (fun _ _ => Finset.notMem_empty _) h
  rwa [Finset.empty_union, List.toFinset_finRange] at this

/-- **What changed was written.** The number of addresses with a new content is at most the
number of accesses. -/
theorem card_changed_le [Fintype A] [Fintype R] (p : Program A R) : ∀ (s : MemState A R)
    (T : Finset A), (∀ a ∈ T, (p.run s).slow a ≠ s.slow a) → T.card ≤ p.accesses s := by
  classical
  induction p with
  | skip =>
    intro s T hT
    rw [Finset.eq_empty_of_forall_notMem fun a ha => hT a ha rfl]
    exact Nat.zero_le _
  | load src =>
    intro s T hT
    rw [Finset.eq_empty_of_forall_notMem fun a ha => hT a ha rfl]
    exact Nat.zero_le _
  | store dst =>
    intro s T hT
    refine Finset.card_le_card fun a ha => Finset.mem_filter.mpr ⟨Finset.mem_univ a, ?_⟩
    have := hT a ha
    cases h : dst a with
    | none => exact absurd (by simp [run, h]) this
    | some r => rfl
  | compute e =>
    intro s T hT
    rw [Finset.eq_empty_of_forall_notMem fun a ha => hT a ha rfl]
    exact Nat.zero_le _
  | seq p q hp hq =>
    intro s T hT
    rw [← Finset.card_filter_add_card_filter_not (s := T)
      (fun a => (p.run s).slow a ≠ s.slow a)]
    refine Nat.add_le_add (hp s _ fun a ha => (Finset.mem_filter.mp ha).2) (hq (p.run s) _ ?_)
    intro a ha
    obtain ⟨haT, h⟩ := Finset.mem_filter.mp ha
    rw [not_not.mp h]
    exact hT a haT
  | branch k ih => intro s T hT; exact ih s.fast s T hT

end Program

/-! ## Attention -/

/-- The slow memory for attention on `N` tokens with head dimension `d`: the inputs, the output,
and further words `X` for intermediate results. -/
inductive AttentionAddr (N d : ℕ) (X : Type) : Type
  /-- The queries. -/
  | q (i : Fin N) (c : Fin d) : AttentionAddr N d X
  /-- The keys. -/
  | k (i : Fin N) (c : Fin d) : AttentionAddr N d X
  /-- The values. -/
  | v (i : Fin N) (c : Fin d) : AttentionAddr N d X
  /-- The output. -/
  | o (i : Fin N) (c : Fin d) : AttentionAddr N d X
  /-- Intermediate results. -/
  | extra (x : X) : AttentionAddr N d X
  deriving Fintype, DecidableEq

/-- A sum over all addresses, by kind of address. -/
lemma AttentionAddr.sum_univ {N d : ℕ} {X : Type} [Fintype X] (f : AttentionAddr N d X → ℕ) :
    ∑ a, f a = (∑ i, ∑ c, f (.q i c)) + (∑ i, ∑ c, f (.k i c)) + (∑ i, ∑ c, f (.v i c)) +
      (∑ i, ∑ c, f (.o i c)) + ∑ x, f (.extra x) := by
  let e : ((((Fin N × Fin d) ⊕ (Fin N × Fin d)) ⊕ (Fin N × Fin d)) ⊕ (Fin N × Fin d)) ⊕ X ≃
      AttentionAddr N d X :=
    { toFun := Sum.elim (Sum.elim (Sum.elim (Sum.elim (fun x => .q x.1 x.2) fun x => .k x.1 x.2)
        fun x => .v x.1 x.2) fun x => .o x.1 x.2) .extra
      invFun := fun
        | .q i c => .inl (.inl (.inl (.inl (i, c))))
        | .k i c => .inl (.inl (.inl (.inr (i, c))))
        | .v i c => .inl (.inl (.inr (i, c)))
        | .o i c => .inl (.inr (i, c))
        | .extra x => .inr x
      left_inv := by rintro ((((x | x) | x) | x) | x) <;> rfl
      right_inv := by rintro (_ | _ | _ | _ | _) <;> rfl }
  rw [← e.sum_comp]
  simp only [Fintype.sum_sum_type, Fintype.sum_prod_type]
  rfl

section Attention

variable {N d : ℕ} {X R : Type}

/-- The scores `S = Q Kᵀ`. -/
def scoreOf (m : AttentionAddr N d X → ℝ) (i j : Fin N) : ℝ := ∑ c, m (.q i c) * m (.k j c)

/-- The output `O = softmax (Q Kᵀ) V`. -/
noncomputable def attentionOut (m : AttentionAddr N d X → ℝ) (i : Fin N) : Fin d → ℝ :=
  softAvg (scoreOf m i) (fun j c => m (.v j c)) Finset.univ

/-- The program computes exact attention: whatever the two memories contain at the start, the
output addresses hold `softmax (Q Kᵀ) V` at the end. -/
def Program.ComputesAttention (p : Program (AttentionAddr N d X) R) : Prop :=
  ∀ s i c, (p.run s).slow (.o i c) = attentionOut s.slow i c

variable [Fintype X] [Fintype R]

/-- **The output has to be written.** A program that computes exact attention makes at least
`N d` accesses on some input, with any number of registers. -/
theorem Program.ComputesAttention.le_accesses {p : Program (AttentionAddr N d X) R}
    (hp : p.ComputesAttention) : ∃ s, N * d ≤ p.accesses s := by
  classical
  -- All values are `1`, so every entry of the output is `1`; the output addresses hold `0`.
  let s : MemState (AttentionAddr N d X) R :=
    ⟨fun a => match a with | .v _ _ => 1 | _ => 0, fun _ => 0⟩
  let e : Fin N × Fin d ↪ AttentionAddr N d X :=
    ⟨fun ic => .o ic.1 ic.2, fun a b h => by
      simp only [AttentionAddr.o.injEq] at h; exact Prod.ext h.1 h.2⟩
  refine ⟨s, ?_⟩
  have := p.card_changed_le s (Finset.univ.map e) fun a ha => by
    obtain ⟨⟨i, c⟩, -, rfl⟩ := Finset.mem_map.mp ha
    change (p.run s).slow (.o i c) ≠ 0
    rw [hp s i c]
    have hpos : (0 : ℝ) < ∑ j : Fin N, Real.exp (scoreOf s.slow i j) :=
      Finset.sum_pos (fun _ _ => Real.exp_pos _) ⟨i, Finset.mem_univ i⟩
    have : attentionOut s.slow i c = 1 := by
      simp only [attentionOut, softAvg, s, mul_one]
      exact div_self hpos.ne'
    rw [this]
    exact one_ne_zero
  simpa using this

end Attention

/-- **No algorithm beats `N² d² / M` for all sizes of the fast memory** ([DFERR22],
Proposition 3). Consider any family of programs for exact attention, one for each length `N`, head
dimension `d` and fast memory of size `M`, and let `cost N d M` bound their numbers of accesses.
Then `cost N d M` is not `o(N² d² / M)` for `N → ∞`, uniformly in `M ∈ [d, N d]`. -/
theorem no_attention_algorithm_little_o
    (X R : ℕ → ℕ → ℕ → Type) [∀ N d M, Fintype (X N d M)] [∀ N d M, Fintype (R N d M)]
    (p : ∀ N d M, Program (AttentionAddr N d (X N d M)) (R N d M))
    (hp : ∀ N d M, (p N d M).ComputesAttention) (cost : ℕ → ℕ → ℕ → ℕ)
    (hcost : ∀ N d M s, (p N d M).accesses s ≤ cost N d M) (d : ℕ) (hd : 1 ≤ d) :
    ¬ ∀ ε : ℝ, 0 < ε → ∃ N₀ : ℕ, ∀ N ≥ N₀, ∀ M, d ≤ M → M ≤ N * d →
      (cost N d M : ℝ) ≤ ε * ((N : ℝ) ^ 2 * (d : ℝ) ^ 2 / M) := by
  intro h
  obtain ⟨N₀, hN₀⟩ := h (1 / 2) (by norm_num)
  let N := N₀ + 1
  have hN : 1 ≤ N := Nat.le_add_left _ _
  obtain ⟨s, hs⟩ := (hp N d (N * d)).le_accesses
  have h1 := hN₀ N (Nat.le_succ _) (N * d) (Nat.le_mul_of_pos_left d hN) le_rfl
  have h2 : ((N * d : ℕ) : ℝ) ≤ cost N d (N * d) := by exact_mod_cast hs.trans (hcost _ _ _ s)
  have hpos : (0 : ℝ) < ((N * d : ℕ) : ℝ) := by exact_mod_cast Nat.mul_pos hN hd
  have h3 : (N : ℝ) ^ 2 * (d : ℝ) ^ 2 / ((N * d : ℕ) : ℝ) = ((N * d : ℕ) : ℝ) := by
    rw [div_eq_iff hpos.ne']
    push_cast
    ring
  rw [h3] at h1
  linarith

/-! ## Tilings -/

/-- A division of `N` rows into `T` blocks with at most `B` rows each. -/
structure Tiling (N T B : ℕ) where
  /-- The block of a row. -/
  blk : Fin N → Fin T
  /-- The position of a row in its block. -/
  off : Fin N → Fin B
  /-- Rows of one block have different positions. -/
  inj : ∀ i j, blk i = blk j → off i = off j → i = j

namespace Tiling

variable {N T B : ℕ} (τ : Tiling N T B)

/-- Consecutive blocks of `B` rows. -/
def consecutive (N B : ℕ) (hB : 0 < B) : Tiling N ((N + B - 1) / B) B where
  blk i := ⟨i / B, by
    have := i.2
    rw [Nat.div_lt_iff_lt_mul hB]
    have := Nat.lt_div_mul_add (a := N + B - 1) hB
    omega⟩
  off i := ⟨i % B, Nat.mod_lt _ hB⟩
  inj i j h1 h2 := by
    simp only [Fin.mk.injEq] at h1 h2
    exact Fin.ext (by rw [← Nat.div_add_mod i B, h1, h2, Nat.div_add_mod])

/-- The rows of a block. -/
def rows (U : Fin T) : Finset (Fin N) := Finset.univ.filter fun i => τ.blk i = U

lemma mem_rows {U : Fin T} {i : Fin N} : i ∈ τ.rows U ↔ τ.blk i = U := by simp [rows]

open Classical in
/-- The row at a position of a block, if there is one. -/
noncomputable def row (U : Fin T) (b : Fin B) : Option (Fin N) :=
  if h : ∃ i, τ.blk i = U ∧ τ.off i = b then some h.choose else none

lemma row_off (i : Fin N) : τ.row (τ.blk i) (τ.off i) = some i := by
  have h : ∃ j, τ.blk j = τ.blk i ∧ τ.off j = τ.off i := ⟨i, rfl, rfl⟩
  rw [row, dite_eq_left h, τ.inj _ _ h.choose_spec.1 h.choose_spec.2]

lemma card_row_isSome (U : Fin T) :
    (∑ b, if (τ.row U b).isSome then 1 else 0) = (τ.rows U).card := by
  rw [← Finset.card_filter]
  refine (Finset.card_bij (fun i _ => τ.off i) (fun i hi => ?_) (fun i hi j hj h => ?_)
    fun b hb => ?_).symm
  · have := τ.row_off i
    rw [τ.mem_rows.mp hi] at this
    simp [this]
  · exact τ.inj i j ((τ.mem_rows.mp hi).trans (τ.mem_rows.mp hj).symm) h
  · by_cases h : ∃ i, τ.blk i = U ∧ τ.off i = b
    · obtain ⟨i, hi, hb⟩ := h
      exact ⟨i, τ.mem_rows.mpr hi, hb⟩
    · simp [row] at hb
      exact absurd hb h

lemma card_rows_le (U : Fin T) : (τ.rows U).card ≤ B := by
  rw [← τ.card_row_isSome U, ← Finset.card_filter]
  exact (Finset.card_filter_le _ _).trans (by simp)

lemma sum_card_rows : ∑ U, (τ.rows U).card = N := by
  have := Finset.card_eq_sum_card_fiberwise (f := τ.blk) (s := Finset.univ) (t := Finset.univ)
    fun _ _ => Finset.mem_coe.mpr (Finset.mem_univ _)
  simpa [rows] using this.symm

/-- The sum over the rows of a set of blocks, one block at a time. -/
lemma sum_insert {M : Type*} [AddCommMonoid M] {W : Finset (Fin T)} {U : Fin T} (hU : U ∉ W)
    (f : Fin N → M) : ∑ j with τ.blk j ∈ insert U W, f j =
      ∑ j with τ.blk j ∈ W, f j + ∑ j ∈ τ.rows U, f j := by
  have : (Finset.univ.filter fun j => τ.blk j ∈ insert U W) =
      (Finset.univ.filter fun j => τ.blk j ∈ W) ∪ τ.rows U := by
    ext j
    simp only [Finset.mem_filter, Finset.mem_univ, true_and, Finset.mem_insert, Finset.mem_union,
      τ.mem_rows]
    tauto
  rw [this, Finset.sum_union]
  refine Finset.disjoint_left.mpr fun j hj hjU => hU ?_
  rw [← τ.mem_rows.mp hjU]
  exact (Finset.mem_filter.mp hj).2

end Tiling

/-! ## Fast memory for a block of queries and a block of keys -/

/-- The inputs in the slow memory `a` are those of `m`. -/
def SameInputs {N d : ℕ} {X : Type} (m a : AttentionAddr N d X → ℝ) : Prop :=
  (∀ i c, a (.q i c) = m (.q i c)) ∧ (∀ i c, a (.k i c) = m (.k i c)) ∧
    ∀ i c, a (.v i c) = m (.v i c)

/-- The registers for blocks of `B` rows of queries and `C` rows of keys. -/
inductive AttentionReg (B C d : ℕ) : Type
  /-- The block of queries. -/
  | q (b : Fin B) (c : Fin d) : AttentionReg B C d
  /-- The block of the output. -/
  | o (b : Fin B) (c : Fin d) : AttentionReg B C d
  /-- The normalizers of the rows. -/
  | norm (b : Fin B) : AttentionReg B C d
  /-- The reference logits of the rows: the maximal scores so far. -/
  | ref (b : Fin B) : AttentionReg B C d
  /-- New reference logits. -/
  | newRef (b : Fin B) : AttentionReg B C d
  /-- The old normalizers relative to the new reference logits. -/
  | old (b : Fin B) : AttentionReg B C d
  /-- The block of keys. -/
  | k (b : Fin C) (c : Fin d) : AttentionReg B C d
  /-- The block of values. -/
  | v (b : Fin C) (c : Fin d) : AttentionReg B C d
  /-- The block of scores, or of probabilities. -/
  | s (b : Fin B) (b' : Fin C) : AttentionReg B C d
  deriving Fintype

lemma AttentionReg.sum_univ {B C d : ℕ} (f : AttentionReg B C d → ℕ) :
    ∑ r, f r = (∑ b, ∑ c, f (.q b c)) + (∑ b, ∑ c, f (.o b c)) + (∑ b, f (.norm b)) +
      (∑ b, f (.ref b)) + (∑ b, f (.newRef b)) + (∑ b, f (.old b)) + (∑ b, ∑ c, f (.k b c)) +
      (∑ b, ∑ c, f (.v b c)) + ∑ b, ∑ b', f (.s b b') := by
  let e : (((((((((Fin B × Fin d) ⊕ (Fin B × Fin d)) ⊕ Fin B) ⊕ Fin B) ⊕ Fin B) ⊕ Fin B) ⊕
      (Fin C × Fin d)) ⊕ (Fin C × Fin d)) ⊕ (Fin B × Fin C)) ≃ AttentionReg B C d :=
    { toFun := Sum.elim (Sum.elim (Sum.elim (Sum.elim (Sum.elim (Sum.elim (Sum.elim (Sum.elim
        (fun x => .q x.1 x.2) fun x => .o x.1 x.2) .norm) .ref) .newRef) .old)
        fun x => .k x.1 x.2) fun x => .v x.1 x.2) fun x => .s x.1 x.2
      invFun := fun
        | .q b c => .inl (.inl (.inl (.inl (.inl (.inl (.inl (.inl (b, c))))))))
        | .o b c => .inl (.inl (.inl (.inl (.inl (.inl (.inl (.inr (b, c))))))))
        | .norm b => .inl (.inl (.inl (.inl (.inl (.inl (.inr b))))))
        | .ref b => .inl (.inl (.inl (.inl (.inl (.inr b)))))
        | .newRef b => .inl (.inl (.inl (.inl (.inr b))))
        | .old b => .inl (.inl (.inl (.inr b)))
        | .k b c => .inl (.inl (.inr (b, c)))
        | .v b c => .inl (.inr (b, c))
        | .s b b' => .inr (b, b')
      left_inv := by rintro ((((((((x | x) | x) | x) | x) | x) | x) | x) | x) <;> rfl
      right_inv := by rintro (_ | _ | _ | _ | _ | _ | _ | _ | _) <;> rfl }
  rw [← e.sum_comp]
  simp only [Fintype.sum_sum_type, Fintype.sum_prod_type]
  rfl

/-- The size of the fast memory. -/
theorem AttentionReg.card (B C d : ℕ) :
    Fintype.card (AttentionReg B C d) = 2 * (B * d) + 4 * B + 2 * (C * d) + B * C := by
  rw [Fintype.card_eq_sum_ones, AttentionReg.sum_univ]
  simp only [Finset.sum_const, Finset.card_univ, Fintype.card_fin, smul_eq_mul, mul_one]
  ring

end NN
end RigorousNN
