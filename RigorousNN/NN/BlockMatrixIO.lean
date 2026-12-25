/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
import Mathlib.Data.PFun
import RigorousNN.NN.ExternalMemory

/-!
# Block matrix programs in the external-memory model

Programs for matrices in the slow memory of the machine of `RigorousNN.NN.ExternalMemory`, with
their results and numbers of accesses. The rows of an `N × d` matrix and the rows and columns of an
`N × N` matrix are divided into blocks (`Tiling`), and at most one block of each matrix is in fast
memory (`BlockReg`).

* `outerProgram`: `x yᵀ` for `N × d` matrices `x`, `y`.
* `mulProgram`: `a y` for an `N × N` matrix `a` and an `N × d` matrix `y`.
* `rowProgram`: a function of the entries of one or two `N × N` matrices and of a sum over the row,
  such as the softmax.

Standard attention and its backward pass (`StandardAttentionIO`) are sequences of these programs.
-/

open scoped BigOperators

namespace RigorousNN
namespace NN

open Program Expr

/-! ## Storing a family of numbers -/

section StoreAt

variable {A R ι : Type} {f : ι → A}

lemma eq_of_partialInv {p : ι} {a : A} (h : Function.partialInv f a = some p) :
    f p = a := by
  classical
  unfold Function.partialInv at h
  split_ifs at h with h'
  rw [← Option.some_injective _ h]
  exact h'.choose_spec

/-- Store the register `r p`, if there is one, at the address `f p`. -/
noncomputable def storeAt (f : ι → A) (r : ι → Option R) : Program A R :=
  .store fun a => (Function.partialInv f a).bind r

lemma storeAt_slow (hf : f.Injective) (r : ι → Option R) (s : MemState A R) (p : ι) :
    ((storeAt f r).run s).slow (f p) = (r p).elim (s.slow (f p)) s.fast := by
  simp [storeAt, run, Function.partialInv_left hf]

lemma storeAt_slow_of_ne (r : ι → Option R) (s : MemState A R) {a : A}
    (ha : ∀ p, f p ≠ a) : ((storeAt f r).run s).slow a = s.slow a := by
  have : Function.partialInv f a = none :=
    Option.eq_none_iff_forall_ne_some.2 fun p h => ha p (eq_of_partialInv h)
  simp [storeAt, run, this]

lemma storeAt_fast (r : ι → Option R) (s : MemState A R) : ((storeAt f r).run s).fast = s.fast :=
  rfl

lemma accesses_storeAt [Fintype A] [Fintype R] [Fintype ι] (hf : f.Injective) (r : ι → Option R)
    (s : MemState A R) : (storeAt f r).accesses s = ∑ p, if (r p).isSome then 1 else 0 := by
  classical
  rw [storeAt, accesses, ← Finset.card_filter]
  refine (Finset.card_bij (fun p _ => f p) (fun p hp => ?_) (fun _ _ _ _ h => hf h)
    fun a ha => ?_).symm
  · simpa [Function.partialInv_left hf] using hp
  · obtain ⟨-, ha⟩ := Finset.mem_filter.1 ha
    cases h : Function.partialInv f a with
    | none => simp [h] at ha
    | some p =>
      exact ⟨p, by simpa [h] using ha, eq_of_partialInv h⟩

/-- The numbers `g p` are at the addresses `f p`, and the rest of the slow memory `a` is that
of `m`. -/
def Written (f : ι → A) (g : ι → ℝ) (m a : A → ℝ) : Prop :=
  (∀ p, a (f p) = g p) ∧ ∀ x, (∀ p, f p ≠ x) → a x = m x

/-- `Written`, for the indices in `Z`. -/
def WrittenOn (Z : ι → Prop) (f : ι → A) (g : ι → ℝ) (m a : A → ℝ) : Prop :=
  (∀ p, Z p → a (f p) = g p) ∧ ∀ x, (∀ p, f p ≠ x) → a x = m x

lemma WrittenOn.start (f : ι → A) (g : ι → ℝ) (m : A → ℝ) :
    WrittenOn (fun _ => False) f g m m := ⟨fun _ h => h.elim, fun _ _ => rfl⟩

lemma WrittenOn.written {Z : ι → Prop} {g : ι → ℝ} {m a : A → ℝ} (h : WrittenOn Z f g m a)
    (hZ : ∀ p, Z p) : Written f g m a := ⟨fun p => h.1 p (hZ p), h.2⟩

lemma WrittenOn.mono {Z Z' : ι → Prop} {g : ι → ℝ} {m a : A → ℝ} (h : WrittenOn Z f g m a)
    (hZ : ∀ p, Z' p → Z p) : WrittenOn Z' f g m a := ⟨fun p hp => h.1 p (hZ p hp), h.2⟩

/-- Storing the entries in `Y` extends the set of the entries written. -/
lemma WrittenOn.storeAt {Z Y : ι → Prop} [DecidablePred Y] {g : ι → ℝ} {m : A → ℝ}
    {s : MemState A R} (hf : f.Injective) (h : WrittenOn Z f g m s.slow) (r : ι → R)
    (hr : ∀ p, Y p → s.fast (r p) = g p) :
    WrittenOn (fun p => Z p ∨ Y p) f g m
      ((storeAt f fun p => if Y p then some (r p) else none).run s).slow := by
  refine ⟨fun p hp => ?_, fun x hx => (storeAt_slow_of_ne _ _ hx).trans (h.2 x hx)⟩
  rw [storeAt_slow hf]
  by_cases hY : Y p
  · simpa [hY] using hr p hY
  · simpa [hY] using h.1 p (hp.resolve_right hY)

end StoreAt

/-! ## Registers -/

/-- The registers for blocks of two `N × d` matrices and of two `N × N` matrices, and one register
for each row. -/
inductive BlockReg (B C d : ℕ) : Type
  /-- The block of the first `N × d` matrix. -/
  | x (b : Fin B) (c : Fin d) : BlockReg B C d
  /-- The block of the second `N × d` matrix. -/
  | y (b : Fin C) (c : Fin d) : BlockReg B C d
  /-- A sum over each row. -/
  | sum (b : Fin B) : BlockReg B C d
  /-- The block of the first `N × N` matrix. -/
  | p (b : Fin B) (b' : Fin C) : BlockReg B C d
  /-- The block of the second `N × N` matrix. -/
  | q (b : Fin B) (b' : Fin C) : BlockReg B C d
  deriving Fintype

lemma BlockReg.sum_univ {B C d : ℕ} (f : BlockReg B C d → ℕ) :
    ∑ r, f r = (∑ b, ∑ c, f (.x b c)) + (∑ b, ∑ c, f (.y b c)) + (∑ b, f (.sum b)) +
      (∑ b, ∑ b', f (.p b b')) + ∑ b, ∑ b', f (.q b b') := by
  let e : ((((Fin B × Fin d) ⊕ (Fin C × Fin d)) ⊕ Fin B) ⊕ (Fin B × Fin C)) ⊕ (Fin B × Fin C) ≃
      BlockReg B C d :=
    { toFun := Sum.elim (Sum.elim (Sum.elim (Sum.elim (fun z => .x z.1 z.2) fun z => .y z.1 z.2)
        .sum) fun z => .p z.1 z.2) fun z => .q z.1 z.2
      invFun := fun
        | .x b c => .inl (.inl (.inl (.inl (b, c))))
        | .y b c => .inl (.inl (.inl (.inr (b, c))))
        | .sum b => .inl (.inl (.inr b))
        | .p b b' => .inl (.inr (b, b'))
        | .q b b' => .inr (b, b')
      left_inv := by rintro ((((z | z) | z) | z) | z) <;> rfl
      right_inv := by rintro (_ | _ | _ | _ | _) <;> rfl }
  rw [← e.sum_comp]
  simp only [Fintype.sum_sum_type, Fintype.sum_prod_type]
  rfl

theorem BlockReg.card (B C d : ℕ) :
    Fintype.card (BlockReg B C d) = B * d + C * d + B + 2 * (B * C) := by
  rw [Fintype.card_eq_sum_ones, BlockReg.sum_univ]
  simp only [Finset.sum_const, Finset.card_univ, Fintype.card_fin, smul_eq_mul, mul_one]
  ring

section Programs

variable {A : Type} {N d Tr B Tc C : ℕ}

/-- The address of the entry in a block of an `N × N` matrix stored at `a`. -/
noncomputable def blockEntry (τ : Tiling N Tr B) (κ : Tiling N Tc C) (a : Fin N → Fin N → A)
    (T : Fin Tr) (U : Fin Tc) (b : Fin B) (b' : Fin C) : Option A :=
  (τ.row T b).bind fun i => (κ.row U b').map fun j => a i j

lemma blockEntry_off (τ : Tiling N Tr B) (κ : Tiling N Tc C) (a : Fin N → Fin N → A)
    (i j : Fin N) : blockEntry τ κ a (τ.blk i) (κ.blk j) (τ.off i) (κ.off j) = some (a i j) := by
  simp [blockEntry, τ.row_off, κ.row_off]

/-- The number of operations of an expression for each entry of a block. -/
lemma ops_getD {R : Type} (τ : Tiling N Tr B) (κ : Tiling N Tc C)
    (g : Fin N → Fin N → Expr R) {n : ℕ} (hg : ∀ i j, (g i j).ops ≤ n) (T : Fin Tr) (U : Fin Tc)
    (b : Fin B) (b' : Fin C) : ((blockEntry τ κ g T U b b').getD (const 0)).ops ≤ n := by
  unfold blockEntry
  cases τ.row T b <;> cases κ.row U b' <;> simp [ops, hg]

/-! ## The programs -/

/-- Store the block `(T, U)` of an `N × N` matrix. -/
noncomputable def storeP (τ : Tiling N Tr B) (κ : Tiling N Tc C) (f : Fin N × Fin N → A)
    (T : Fin Tr) (U : Fin Tc) : Program A (BlockReg B C d) :=
  storeAt f fun p => if τ.blk p.1 = T ∧ κ.blk p.2 = U then
    some (.p (τ.off p.1) (κ.off p.2)) else none

/-- One block of `x yᵀ`. -/
noncomputable def outerBlock (τ : Tiling N Tr B) (κ : Tiling N Tc C) (x y : Fin N → Fin d → A)
    (f : Fin N × Fin N → A) (T : Fin Tr) (U : Fin Tc) : Program A (BlockReg B C d) :=
  .seq (.load fun
    | .x b c => (τ.row T b).map fun i => x i c
    | .y b c => (κ.row U b).map fun j => y j c
    | _ => none) <|
  .seq (.compute fun
    | .p b b' => sumList (const 0) (List.finRange d) fun c => mul (reg (.x b c)) (reg (.y b' c))
    | r => reg r) (storeP τ κ f T U)

/-- The product `x yᵀ` of the matrices stored at `x` and `y`, stored at `f`. -/
noncomputable def outerProgram (τ : Tiling N Tr B) (κ : Tiling N Tc C) (x y : Fin N → Fin d → A)
    (f : Fin N × Fin N → A) : Program A (BlockReg B C d) :=
  forEach (fun T => forEach (outerBlock τ κ x y f T) (List.finRange Tc)) (List.finRange Tr)

/-- Add the product of a block of `a` and a block of `y` to the block of the result. -/
noncomputable def mulBlock (τ : Tiling N Tr B) (κ : Tiling N Tc C) (a : Fin N → Fin N → A)
    (y : Fin N → Fin d → A) (T : Fin Tr) (U : Fin Tc) : Program A (BlockReg B C d) :=
  .seq (.load fun
    | .y b c => (κ.row U b).map fun j => y j c
    | .p b b' => blockEntry τ κ a T U b b'
    | _ => none) <|
  .compute fun
    | .x b c => sumList (reg (.x b c)) (κ.rows U).toList fun j =>
        mul (reg (.p b (κ.off j))) (reg (.y (κ.off j) c))
    | r => reg r

/-- The rows of the product in block `T`. -/
noncomputable def mulRows (τ : Tiling N Tr B) (κ : Tiling N Tc C) (a : Fin N → Fin N → A)
    (y : Fin N → Fin d → A) (f : Fin N × Fin d → A) (T : Fin Tr) : Program A (BlockReg B C d) :=
  .seq (.compute fun
    | .x _ _ => const 0
    | r => reg r) <|
  .seq (forEach (mulBlock τ κ a y T) (List.finRange Tc)) <|
  storeAt f fun p => if τ.blk p.1 = T then some (.x (τ.off p.1) p.2) else none

/-- The product `a y` of the matrices stored at `a` and `y`, stored at `f`. -/
noncomputable def mulProgram (τ : Tiling N Tr B) (κ : Tiling N Tc C) (a : Fin N → Fin N → A)
    (y : Fin N → Fin d → A) (f : Fin N × Fin d → A) : Program A (BlockReg B C d) :=
  forEach (mulRows τ κ a y f) (List.finRange Tr)

/-- Load a block of the matrix stored at `a`, and of the matrix stored at `a'` if there is one. -/
noncomputable def loadPQ (τ : Tiling N Tr B) (κ : Tiling N Tc C) (a : Fin N → Fin N → A)
    (a' : Option (Fin N → Fin N → A)) (T : Fin Tr) (U : Fin Tc) : Program A (BlockReg B C d) :=
  .load fun
    | .p b b' => blockEntry τ κ a T U b b'
    | .q b b' => a'.bind fun a' => blockEntry τ κ a' T U b b'
    | _ => none

/-- The rows of block `T` of the result of `rowProgram`. -/
noncomputable def rowBlock (τ : Tiling N Tr B) (κ : Tiling N Tc C) (a : Fin N → Fin N → A)
    (a' : Option (Fin N → Fin N → A)) (e h : Fin B → Fin C → Expr (BlockReg B C d))
    (f : Fin N × Fin N → A) (T : Fin Tr) : Program A (BlockReg B C d) :=
  .seq (.compute fun
    | .sum _ => const 0
    | r => reg r) <|
  .seq (forEach (fun U => .seq (loadPQ τ κ a a' T U) <| .compute fun
    | .sum b => sumList (reg (.sum b)) (κ.rows U).toList fun j => e b (κ.off j)
    | r => reg r) (List.finRange Tc)) <|
  forEach (fun U => .seq (loadPQ τ κ a a' T U) <| .seq (.compute fun
    | .p b b' => h b b'
    | r => reg r) (storeP τ κ f T U)) (List.finRange Tc)

/-- For every row, a first pass adds the values of `e` in the register `sum`, and a second pass
stores the values of `h` at `f`. Both are expressions in the entries of the matrices stored at `a`
and `a'`; the second one may use the sum. -/
noncomputable def rowProgram (τ : Tiling N Tr B) (κ : Tiling N Tc C) (a : Fin N → Fin N → A)
    (a' : Option (Fin N → Fin N → A)) (e h : Fin B → Fin C → Expr (BlockReg B C d))
    (f : Fin N × Fin N → A) : Program A (BlockReg B C d) :=
  forEach (rowBlock τ κ a a' e h f) (List.finRange Tr)

/-! ## Results -/

variable (τ : Tiling N Tr B) (κ : Tiling N Tc C)

/-- A program that writes the blocks `(T, U)`, one after the other, writes the matrix. -/
lemma WrittenOn.blocks {f : Fin N × Fin N → A} {g : Fin N × Fin N → ℝ} {m : A → ℝ}
    {p : Fin Tc → Program A (BlockReg B C d)} {T : Fin Tr} {Z : Finset (Fin Tr)}
    (I : MemState A (BlockReg B C d) → Prop)
    (hp : ∀ U s Y, I s → WrittenOn Y f g m s.slow → I ((p U).run s) ∧
      WrittenOn (fun p => Y p ∨ (τ.blk p.1 = T ∧ κ.blk p.2 = U)) f g m ((p U).run s).slow)
    {s : MemState A (BlockReg B C d)} (hI : I s)
    (hs : WrittenOn (fun p => τ.blk p.1 ∈ Z) f g m s.slow) :
    WrittenOn (fun p => τ.blk p.1 ∈ insert T Z) f g m
      ((forEach p (List.finRange Tc)).run s).slow := by
  have := forEach_induct (p := p) (I := fun W s => I s ∧ WrittenOn (fun p => τ.blk p.1 ∈ Z ∨
      (τ.blk p.1 = T ∧ κ.blk p.2 ∈ W)) f g m s.slow)
    (fun W U s _ h => ⟨(hp U s _ h.1 h.2).1, (hp U s _ h.1 h.2).2.mono fun p => by
      simp only [Finset.mem_insert]; tauto⟩) (s := s) ⟨hI, hs.mono fun p => by simp⟩
  exact this.2.mono fun p => by simp only [Finset.mem_insert, Finset.mem_univ]; tauto

theorem outerProgram_run {x y : Fin N → Fin d → A} {f : Fin N × Fin N → A} (hf : f.Injective)
    (hx : ∀ p i c, f p ≠ x i c) (hy : ∀ p i c, f p ≠ y i c)
    (s : MemState A (BlockReg B C d)) :
    Written f (fun p => ∑ c, s.slow (x p.1 c) * s.slow (y p.2 c)) s.slow
      ((outerProgram τ κ x y f).run s).slow := by
  refine WrittenOn.written (Z := fun p => τ.blk p.1 ∈ Finset.univ) ?_ fun _ => Finset.mem_univ _
  refine forEach_induct (I := fun Z s' => WrittenOn (fun p => τ.blk p.1 ∈ Z) f _ s.slow s'.slow)
    (fun Z T s' _ h => ?_) ((WrittenOn.start _ _ _).mono fun _ => by simp)
  refine WrittenOn.blocks τ κ (fun _ => True) (fun U s' Y _ h => ⟨trivial, ?_⟩) trivial h
  rw [outerBlock, run, run, storeP]
  refine WrittenOn.storeAt (Y := fun p => τ.blk p.1 = T ∧ κ.blk p.2 = U) hf ?_ _ ?_
  · exact h
  rintro ⟨i, j⟩ ⟨rfl, rfl⟩
  simp only [run, eval_sumList, eval, zero_add, τ.row_off, κ.row_off, Option.map_some,
    Option.elim_some, Fin.sum_univ_def, h.2 _ fun p => hx p _ _, h.2 _ fun p => hy p _ _]

theorem mulProgram_run {a : Fin N → Fin N → A} {y : Fin N → Fin d → A} {f : Fin N × Fin d → A}
    (hf : f.Injective) (ha : ∀ p i j, f p ≠ a i j) (hy : ∀ p i c, f p ≠ y i c)
    (s : MemState A (BlockReg B C d)) :
    Written f (fun p => ∑ j, s.slow (a p.1 j) * s.slow (y j p.2)) s.slow
      ((mulProgram τ κ a y f).run s).slow := by
  refine WrittenOn.written (Z := fun p => τ.blk p.1 ∈ Finset.univ) ?_ fun _ => Finset.mem_univ _
  refine forEach_induct (I := fun Z s' => WrittenOn (fun p => τ.blk p.1 ∈ Z) f _ s.slow s'.slow)
    (fun Z T s' _ h => ?_) ((WrittenOn.start _ _ _).mono fun _ => by simp)
  set s₀ : MemState A (BlockReg B C d) := (Program.compute fun
    | .x _ _ => const 0
    | r => reg r).run s' with hs₀
  have h1 := forEach_induct (p := mulBlock τ κ a y T) (I := fun W s₁ => s₁.slow = s'.slow ∧
      ∀ i, τ.blk i = T → ∀ c, s₁.fast (.x (τ.off i) c) =
        ∑ j with κ.blk j ∈ W, s.slow (a i j) * s.slow (y j c))
    (fun W U s₁ hU h' => ⟨h'.1, fun i hi c => ?_⟩) (s := s₀)
    ⟨rfl, fun i _ c => by simp [hs₀, run, eval]⟩
  · refine (WrittenOn.storeAt (Y := fun p : Fin N × Fin d => τ.blk p.1 = T) hf (h1.1 ▸ h)
      (fun p => .x (τ.off p.1) p.2) ?_).mono
        fun p hp => (Finset.mem_insert.1 hp).symm
    rintro ⟨i, c⟩ hi
    rw [h1.2 i hi c]
    simp
  · rw [κ.sum_insert hU, ← h'.2 i hi c]
    simp only [mulBlock, run, eval_sumList, eval, Finset.sum_map_toList, Option.elim_none]
    congr 1
    refine Finset.sum_congr rfl fun j hj => ?_
    have e1 := κ.row_off j
    have e2 := blockEntry_off τ κ a i j
    rw [κ.mem_rows.1 hj] at e1 e2
    rw [hi] at e2
    simp only [e1, e2, Option.map_some, Option.elim_some, h'.1, h.2 _ fun p => ha p _ _,
      h.2 _ fun p => hy p _ _]

theorem rowProgram_run {a : Fin N → Fin N → A} {a' : Option (Fin N → Fin N → A)}
    {e h : Fin B → Fin C → Expr (BlockReg B C d)} {f : Fin N × Fin N → A} (hf : f.Injective)
    (ha : ∀ p i j, f p ≠ a i j) (ha' : ∀ a₁ ∈ a', ∀ p i j, f p ≠ a₁ i j)
    (s : MemState A (BlockReg B C d)) {u g : Fin N → Fin N → ℝ}
    (he : ∀ i j (r : BlockReg B C d → ℝ), r (.p (τ.off i) (κ.off j)) = s.slow (a i j) →
      (∀ a₁ ∈ a', r (.q (τ.off i) (κ.off j)) = s.slow (a₁ i j)) →
      (e (τ.off i) (κ.off j)).eval r = u i j)
    (hh : ∀ i j (r : BlockReg B C d → ℝ), r (.p (τ.off i) (κ.off j)) = s.slow (a i j) →
      (∀ a₁ ∈ a', r (.q (τ.off i) (κ.off j)) = s.slow (a₁ i j)) →
      r (.sum (τ.off i)) = ∑ j', u i j' → (h (τ.off i) (κ.off j)).eval r = g i j) :
    Written f (fun p => g p.1 p.2) s.slow ((rowProgram τ κ a a' e h f).run s).slow := by
  -- The registers after loading a block.
  have hload : ∀ {Y : Fin N × Fin N → Prop} (s' : MemState A (BlockReg B C d)),
      WrittenOn Y f (fun p => g p.1 p.2) s.slow s'.slow → ∀ i j,
      ((loadPQ τ κ a a' (τ.blk i) (κ.blk j)).run s').fast (.p (τ.off i) (κ.off j)) =
        s.slow (a i j) ∧ ∀ a₁ ∈ a',
      ((loadPQ τ κ a a' (τ.blk i) (κ.blk j)).run s').fast (.q (τ.off i) (κ.off j)) =
        s.slow (a₁ i j) := by
    intro Y s' h' i j
    refine ⟨?_, fun a₁ h₁ => ?_⟩
    · simp only [loadPQ, run, blockEntry_off, Option.elim_some, h'.2 _ fun p => ha p _ _]
    · rw [Option.mem_def] at h₁
      subst h₁
      simp only [loadPQ, run, blockEntry_off, Option.elim_some, Option.bind_some,
        h'.2 _ fun p => ha' _ rfl p _ _]
  refine WrittenOn.written (Z := fun p => τ.blk p.1 ∈ Finset.univ) ?_ fun _ => Finset.mem_univ _
  refine forEach_induct (I := fun Z s' => WrittenOn (fun p => τ.blk p.1 ∈ Z) f _ s.slow s'.slow)
    (fun Z T s' _ h' => ?_) ((WrittenOn.start _ _ _).mono fun _ => by simp)
  set s₀ : MemState A (BlockReg B C d) := (Program.compute fun
    | .sum _ => const 0
    | r => reg r).run s' with hs₀
  let p₁ : Fin Tc → Program A (BlockReg B C d) := fun U =>
    .seq (loadPQ τ κ a a' T U) <| .compute fun
      | .sum b => sumList (reg (.sum b)) (κ.rows U).toList fun j => e b (κ.off j)
      | r => reg r
  have h1 := forEach_induct (p := p₁) (I := fun W s₁ => s₁.slow = s'.slow ∧
      ∀ i, τ.blk i = T → s₁.fast (.sum (τ.off i)) = ∑ j with κ.blk j ∈ W, u i j)
    (fun W U s₁ hU h₁ => ⟨h₁.1, fun i hi => ?_⟩) (s := s₀)
    ⟨rfl, fun i _ => by simp [hs₀, run, eval]⟩
  · refine WrittenOn.blocks τ κ
      (fun s₁ => ∀ i, τ.blk i = T → s₁.fast (.sum (τ.off i)) = ∑ j, u i j)
      (p := fun U => .seq (loadPQ τ κ a a' T U) <| .seq (.compute fun
        | .p b b' => h b b'
        | r => reg r) (storeP τ κ f T U))
      (fun U s₁ Y hI h₂ => ⟨hI, ?_⟩) (fun i hi => by simpa using h1.2 i hi) (h1.1 ▸ h')
    rw [run, run, storeP]
    refine WrittenOn.storeAt (Y := fun p => τ.blk p.1 = T ∧ κ.blk p.2 = U) hf ?_ _ ?_
    · exact h₂
    rintro ⟨i, j⟩ ⟨rfl, rfl⟩
    exact hh i j _ (hload s₁ h₂ i j).1 (hload s₁ h₂ i j).2 (hI i rfl)
  · rw [κ.sum_insert hU, ← h₁.2 i hi]
    simp only [p₁, run, eval_sumList, eval, Finset.sum_map_toList]
    congr 1
    refine Finset.sum_congr rfl fun j hj => ?_
    have := hload s₁ (h₁.1 ▸ h') i j
    rw [κ.mem_rows.1 hj, hi] at this
    exact he i j _ this.1 this.2

/-! ## Costs -/

variable [Fintype A]

private lemma isSome_ite (P : Prop) [Decidable P] {R : Type} (r : R) :
    (if (if P then some r else none).isSome = true then 1 else 0) = if P then 1 else 0 := by
  split_ifs <;> simp_all

omit [Fintype A] in
lemma sum_isSome_blockEntry (a : Fin N → Fin N → A) (T : Fin Tr) (U : Fin Tc) :
    (∑ b, ∑ b', if (blockEntry τ κ a T U b b').isSome then 1 else 0) =
      (τ.rows T).card * (κ.rows U).card := by
  have : ∀ b b', (if (blockEntry τ κ a T U b b').isSome then 1 else 0) =
      (if (τ.row T b).isSome then 1 else 0) * (if (κ.row U b').isSome then 1 else 0) := by
    intro b b'
    unfold blockEntry
    cases τ.row T b <;> cases κ.row U b' <;> simp
  simp only [this, ← Finset.mul_sum, ← Finset.sum_mul, τ.card_row_isSome, κ.card_row_isSome]

lemma accesses_storeP {f : Fin N × Fin N → A} (hf : f.Injective) (T : Fin Tr) (U : Fin Tc)
    (s : MemState A (BlockReg B C d)) :
    (storeP τ κ f T U).accesses s = (τ.rows T).card * (κ.rows U).card := by
  have : ∀ i j, (if τ.blk i = T ∧ κ.blk j = U then 1 else 0) =
      (if τ.blk i = T then 1 else 0) * (if κ.blk j = U then 1 else 0) := fun i j => by
    split_ifs <;> simp_all
  rw [storeP, accesses_storeAt hf, Fintype.sum_prod_type]
  simp only [isSome_ite, this, ← Finset.mul_sum, ← Finset.sum_mul]
  rw [← Finset.card_filter, ← Finset.card_filter]
  rfl

lemma accesses_loadPQ (a : Fin N → Fin N → A) (a' : Option (Fin N → Fin N → A)) (T : Fin Tr)
    (U : Fin Tc) (s : MemState A (BlockReg B C d)) : (loadPQ τ κ a a' T U).accesses s =
      (1 + if a'.isSome then 1 else 0) * ((τ.rows T).card * (κ.rows U).card) := by
  cases a' <;>
  simp only [loadPQ, accesses, Finset.card_filter, BlockReg.sum_univ, sum_isSome_blockEntry,
    Option.bind_none, Option.bind_some, Option.isSome_none, Option.isSome_some]
  · simp
  · simp; ring

/-- `x` is loaded once for every block of columns, `y` once for every block of rows, and the
product is stored. -/
theorem outerProgram_accesses (x y : Fin N → Fin d → A) {f : Fin N × Fin N → A}
    (hf : f.Injective) (s : MemState A (BlockReg B C d)) :
    (outerProgram τ κ x y f).accesses s = N ^ 2 + (Tc + Tr) * (N * d) := by
  have h0 : ∀ T U (s : MemState A (BlockReg B C d)), (outerBlock τ κ x y f T U).accesses s =
      (τ.rows T).card * d + (κ.rows U).card * d + (τ.rows T).card * (κ.rows U).card := by
    intro T U s
    simp only [outerBlock, accesses, accesses_storeP τ κ hf, Finset.card_filter,
      BlockReg.sum_univ, Option.isSome_map, Finset.sum_const, Finset.card_univ, Fintype.card_fin,
      smul_eq_mul, ← Finset.mul_sum, κ.card_row_isSome, τ.card_row_isSome]
    simp
    ring
  have h1 : ∀ T (s : MemState A (BlockReg B C d)),
      (forEach (outerBlock τ κ x y f T) (List.finRange Tc)).accesses s =
        (τ.rows T).card * (Tc * d + N) + N * d := fun T s => by
    rw [accesses_forEach (h0 T), ← Fin.sum_univ_def, Finset.sum_add_distrib,
      Finset.sum_add_distrib, ← Finset.sum_mul (f := fun U => (κ.rows U).card),
      ← Finset.mul_sum (f := fun U => (κ.rows U).card), κ.sum_card_rows]
    simp only [Finset.sum_const, Finset.card_univ, Fintype.card_fin, smul_eq_mul]
    ring
  rw [outerProgram, accesses_forEach h1, ← Fin.sum_univ_def, Finset.sum_add_distrib,
    ← Finset.sum_mul (f := fun T => (τ.rows T).card), τ.sum_card_rows]
  simp only [Finset.sum_const, Finset.card_univ, Fintype.card_fin, smul_eq_mul]
  ring

/-- `a` is loaded once, `y` once for every block of rows, and the product is stored. -/
theorem mulProgram_accesses (a : Fin N → Fin N → A) (y : Fin N → Fin d → A)
    {f : Fin N × Fin d → A} (hf : f.Injective) (s : MemState A (BlockReg B C d)) :
    (mulProgram τ κ a y f).accesses s = N * d + N ^ 2 + Tr * (N * d) := by
  have h0 : ∀ T U (s : MemState A (BlockReg B C d)), (mulBlock τ κ a y T U).accesses s =
      (κ.rows U).card * d + (τ.rows T).card * (κ.rows U).card := by
    intro T U s
    simp only [mulBlock, accesses, Finset.card_filter, BlockReg.sum_univ, Option.isSome_map,
      sum_isSome_blockEntry, Finset.sum_const, Finset.card_univ, Fintype.card_fin,
      smul_eq_mul, ← Finset.mul_sum, κ.card_row_isSome]
    simp
    ring
  have h1 : ∀ T (s : MemState A (BlockReg B C d)),
      (mulRows τ κ a y f T).accesses s = N * d + (τ.rows T).card * (N + d) := fun T s => by
    have hcard : (∑ i, ∑ _c : Fin d, if τ.blk i = T then 1 else 0) = (τ.rows T).card * d := by
      simp only [Finset.sum_const, Finset.card_univ, Fintype.card_fin, smul_eq_mul,
        ← Finset.mul_sum]
      rw [← Finset.card_filter, mul_comm]; rfl
    simp only [mulRows, accesses, accesses_storeAt hf, accesses_forEach (h0 T),
      ← Fin.sum_univ_def, Finset.sum_add_distrib, ← Finset.mul_sum, ← Finset.sum_mul,
      κ.sum_card_rows, Fintype.sum_prod_type, isSome_ite, hcard]
    ring
  rw [mulProgram, accesses_forEach h1, ← Fin.sum_univ_def, Finset.sum_add_distrib,
    ← Finset.sum_mul (f := fun T => (τ.rows T).card), τ.sum_card_rows]
  simp only [Finset.sum_const, Finset.card_univ, Fintype.card_fin, smul_eq_mul]
  ring

/-- Each matrix is loaded twice, and the result is stored. -/
theorem rowProgram_accesses (a : Fin N → Fin N → A) (a' : Option (Fin N → Fin N → A))
    (e h : Fin B → Fin C → Expr (BlockReg B C d)) {f : Fin N × Fin N → A} (hf : f.Injective)
    (s : MemState A (BlockReg B C d)) :
    (rowProgram τ κ a a' e h f).accesses s = (3 + 2 * if a'.isSome then 1 else 0) * N ^ 2 := by
  have h1 : ∀ T (s : MemState A (BlockReg B C d)), (rowBlock τ κ a a' e h f T).accesses s =
      (τ.rows T).card * ((3 + 2 * if a'.isSome then 1 else 0) * N) := fun T s => by
    rw [rowBlock, accesses, accesses, accesses,
      accesses_forEach (a := fun U => (1 + if a'.isSome then 1 else 0) *
        ((τ.rows T).card * (κ.rows U).card)) fun U s => by
          rw [accesses, accesses_loadPQ, accesses, add_zero],
      accesses_forEach (a := fun U => (2 + if a'.isSome then 1 else 0) *
        ((τ.rows T).card * (κ.rows U).card)) fun U s => by
          rw [accesses, accesses, accesses_loadPQ, accesses, accesses_storeP τ κ hf]; ring]
    simp only [← Fin.sum_univ_def, ← Finset.mul_sum, κ.sum_card_rows]
    ring
  rw [rowProgram, accesses_forEach h1, ← Fin.sum_univ_def, ← Finset.sum_mul, τ.sum_card_rows]
  ring

end Programs

end NN
end RigorousNN
