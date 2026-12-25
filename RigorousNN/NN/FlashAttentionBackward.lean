/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
import RigorousNN.NN.AttentionGradient
import RigorousNN.NN.FlashAttentionIO
import RigorousNN.NN.StandardAttentionIO

/-!
# The backward pass of attention as a program

The two backward passes of Dao et al. as programs for the machine of
`RigorousNN.NN.ExternalMemory`. They compute the gradients `dQ`, `dK`, `dV` of
`RigorousNN.NN.AttentionGradient` from the inputs, the output gradient `dO` and results of the
forward pass (`Program.ComputesGradients`).

1. **Standard backward pass** (`standardBackward`, `standardBackward_io`). It reads the
   probabilities `P` and writes the matrices `dP` and `dS`. For `d² ≤ M ≤ N d` it makes
   `Θ(N d + N²)` accesses.
2. **FlashAttention backward pass** (`flashBackward`, `flashBackward_io`), with a scale, a mask and
   dropout. It computes the blocks of `P`, `dP` and `dS` again from blocks of the inputs, with the
   normalizers and reference logits of the forward pass. For `d ≤ M ≤ N d` it makes
   `Θ(N² d² / M)` accesses and `O(N² d)` operations.

## References

* [DFERR22] T. Dao, D. Y. Fu, S. Ermon, A. Rudra, C. Ré, *FlashAttention: Fast and
  Memory-Efficient Exact Attention with IO-Awareness*, arXiv:2205.14135, Appendix B
  (Algorithms 3 and 4, Theorem 5) and Appendix C.
-/

open scoped BigOperators

namespace RigorousNN
namespace NN

open Program Expr

/-! ## The slow memory -/

/-- The words of slow memory for gradients, and further words `Y`. -/
inductive GradAddr (N d : ℕ) (Y : Type) : Type
  /-- The gradient with respect to the output. -/
  | dO (i : Fin N) (c : Fin d) : GradAddr N d Y
  /-- The gradient with respect to the queries. -/
  | dQ (i : Fin N) (c : Fin d) : GradAddr N d Y
  /-- The gradient with respect to the keys. -/
  | dK (i : Fin N) (c : Fin d) : GradAddr N d Y
  /-- The gradient with respect to the values. -/
  | dV (i : Fin N) (c : Fin d) : GradAddr N d Y
  /-- Further words. -/
  | extra (y : Y) : GradAddr N d Y
  deriving Fintype

lemma GradAddr.sum_univ {N d : ℕ} {Y : Type} [Fintype Y] (f : GradAddr N d Y → ℕ) :
    ∑ a, f a = (∑ i, ∑ c, f (.dO i c)) + (∑ i, ∑ c, f (.dQ i c)) + (∑ i, ∑ c, f (.dK i c)) +
      (∑ i, ∑ c, f (.dV i c)) + ∑ y, f (.extra y) := by
  let e : ((((Fin N × Fin d) ⊕ (Fin N × Fin d)) ⊕ (Fin N × Fin d)) ⊕ (Fin N × Fin d)) ⊕ Y ≃
      GradAddr N d Y :=
    { toFun := Sum.elim (Sum.elim (Sum.elim (Sum.elim (fun x => .dO x.1 x.2) fun x => .dQ x.1 x.2)
        fun x => .dK x.1 x.2) fun x => .dV x.1 x.2) .extra
      invFun := fun
        | .dO i c => .inl (.inl (.inl (.inl (i, c))))
        | .dQ i c => .inl (.inl (.inl (.inr (i, c))))
        | .dK i c => .inl (.inl (.inr (i, c)))
        | .dV i c => .inl (.inr (i, c))
        | .extra y => .inr y
      left_inv := by rintro ((((x | x) | x) | x) | x) <;> rfl
      right_inv := by rintro (_ | _ | _ | _ | _) <;> rfl }
  rw [← e.sum_comp]
  simp only [Fintype.sum_sum_type, Fintype.sum_prod_type]
  rfl

/-- The addresses for the backward pass: `Q`, `K`, `V`, `O`, the gradients, and further words. -/
abbrev BwdAddr (N d : ℕ) (Y : Type) : Type := AttentionAddr N d (GradAddr N d Y)

variable {N d : ℕ} {Y : Type}

/-- The gradient with respect to the output, as stored. -/
def storedGradO (m : BwdAddr N d Y → ℝ) (i : Fin N) (c : Fin d) : ℝ := m (.extra (.dO i c))

/-- The program computes the gradients of attention with the scheme `σ`, if the slow memory
satisfies `pre` at the start. -/
def Program.ComputesGradients {R : Type} (p : Program (BwdAddr N d Y) R) (σ : AttentionScheme N)
    (pre : (BwdAddr N d Y → ℝ) → Prop) : Prop :=
  ∀ s, pre s.slow → ∀ i c,
    (p.run s).slow (.extra (.dQ i c)) = σ.gradQ s.slow (storedGradO s.slow) i c ∧
    (p.run s).slow (.extra (.dK i c)) = σ.gradK s.slow (storedGradO s.slow) i c ∧
    (p.run s).slow (.extra (.dV i c)) = σ.gradV s.slow (storedGradO s.slow) i c

/-! ## The standard backward pass -/

section Standard

variable {Tr B Tc C : ℕ}

/-- The matrices in slow memory for the standard backward pass. -/
inductive StdMatrix : Type
  /-- The probabilities, from the forward pass. -/
  | P
  /-- The gradient with respect to the probabilities. -/
  | dP
  /-- The gradient with respect to the scores. -/
  | dS
  deriving DecidableEq

instance : Fintype StdMatrix := ⟨{.P, .dP, .dS}, by rintro (_ | _ | _) <;> simp⟩

/-- The slow memory of the standard backward pass. -/
abbrev StdBwdAddr (N d : ℕ) : Type := BwdAddr N d (StdMatrix × Fin N × Fin N)

/-- The address of an entry of a matrix. -/
abbrev matAddr (M : StdMatrix) (p : Fin N × Fin N) : StdBwdAddr N d := .extra (.extra (M, p))

/-- **The standard backward pass** (Algorithm 3 of [DFERR22]): `dV = Pᵀ dO`; `dP = dO Vᵀ`;
`dSᵢⱼ = Pᵢⱼ (dPᵢⱼ - ∑ₗ Pᵢₗ dPᵢₗ)`; `dQ = dS K`; `dK = dSᵀ Q`. -/
noncomputable def standardBackward (τ : Tiling N Tr B) :
    Program (StdBwdAddr N d) (BlockReg B B d) :=
  .seq (mulProgram τ τ (fun j i => matAddr .P (i, j)) (fun i c => .extra (.dO i c))
    fun p => .extra (.dV p.1 p.2)) <|
  .seq (outerProgram τ τ (fun i c => .extra (.dO i c)) .v (matAddr .dP)) <|
  .seq (rowProgram τ τ (fun i j => matAddr .P (i, j)) (some fun i j => matAddr .dP (i, j))
    (fun b b' => mul (reg (.p b b')) (reg (.q b b')))
    (fun b b' => mul (reg (.p b b')) (sub (reg (.q b b')) (reg (.sum b)))) (matAddr .dS)) <|
  .seq (mulProgram τ τ (fun i j => matAddr .dS (i, j)) .k fun p => .extra (.dQ p.1 p.2)) <|
  mulProgram τ τ (fun j i => matAddr .dS (i, j)) .q fun p => .extra (.dK p.1 p.2)

private lemma injV : (fun p => .extra (.dV p.1 p.2) : Fin N × Fin d → StdBwdAddr N d).Injective :=
  fun _ _ h => by simpa [Prod.ext_iff] using h

private lemma injQ : (fun p => .extra (.dQ p.1 p.2) : Fin N × Fin d → StdBwdAddr N d).Injective :=
  fun _ _ h => by simpa [Prod.ext_iff] using h

private lemma injK : (fun p => .extra (.dK p.1 p.2) : Fin N × Fin d → StdBwdAddr N d).Injective :=
  fun _ _ h => by simpa [Prod.ext_iff] using h

private lemma injM (M : StdMatrix) :
    (matAddr M : Fin N × Fin N → StdBwdAddr N d).Injective := fun _ _ h => by simpa using h

/-- **The standard backward pass computes the gradients** of attention without scale and dropout,
if the probabilities are in slow memory. -/
theorem standardBackward_computesGradients (τ : Tiling N Tr B) (mask : Fin N → Fin N → Bool) :
    (standardBackward (d := d) τ).ComputesGradients ⟨1, mask, fun _ _ => 1⟩
      fun m => ∀ i j, m (matAddr .P (i, j)) =
        AttentionScheme.prob ⟨1, mask, fun _ _ => 1⟩ m i j := by
  intro s hP i c
  set σ : AttentionScheme N := ⟨1, mask, fun _ _ => 1⟩ with hσ
  set m := s.slow with hm
  set dO := storedGradO m with hdO
  have h1 := mulProgram_run τ τ (a := fun j i => matAddr .P (i, j))
    (y := fun i c => .extra (.dO i c)) (injV (N := N) (d := d)) (by simp) (by simp) s
  set s₁ := (mulProgram τ τ _ _ _).run s
  have h2 := outerProgram_run τ τ (x := fun i c => .extra (.dO i c)) (y := .v)
    (injM (N := N) (d := d) .dP) (by simp) (by simp) s₁
  set s₂ := (outerProgram τ τ _ _ _).run s₁
  have v2 : ∀ i j, s₂.slow (matAddr .dP (i, j)) = σ.gradP m dO i j := fun i j => by
    rw [h2.1 (i, j)]
    simp [h1.2, σ, AttentionScheme.gradP, hdO, storedGradO, ← hm]
  have p2 : ∀ i j, s₂.slow (matAddr .P (i, j)) = σ.prob m i j := fun i j => by
    rw [h2.2 _ (by simp), h1.2 _ (by simp), ← hP]
  have h3 := rowProgram_run τ τ (a := fun i j => matAddr .P (i, j))
    (a' := some fun i j => matAddr .dP (i, j))
    (e := fun b b' => mul (reg (.p b b')) (reg (.q b b')))
    (h := fun b b' => mul (reg (.p b b')) (sub (reg (.q b b')) (reg (.sum b))))
    (injM (N := N) (d := d) .dS) (by simp) (by simp) s₂
    (u := fun i j => σ.prob m i j * σ.gradP m dO i j) (g := σ.gradS m dO)
    (fun i j r hp hq => by simp only [eval, hp, hq _ rfl, p2, v2])
    (fun i j r hp hq hs => by
      simp only [eval, hp, hq _ rfl, hs, p2, v2, σ.sum_prob_mul_gradP, AttentionScheme.gradS])
  set s₃ := (rowProgram τ τ _ _ _ _ _).run s₂
  have h4 := mulProgram_run τ τ (a := fun i j => matAddr .dS (i, j)) (y := .k)
    (injQ (N := N) (d := d)) (by simp) (by simp) s₃
  set s₄ := (mulProgram τ τ _ _ _).run s₃
  have h5 := mulProgram_run τ τ (a := fun j i => matAddr .dS (i, j)) (y := .q)
    (injK (N := N) (d := d)) (by simp) (by simp) s₄
  refine ⟨(h5.2 _ (by simp)).trans ((h4.1 (i, c)).trans ?_), (h5.1 (i, c)).trans ?_,
    (h5.2 _ (by simp)).trans ((h4.2 _ (by simp)).trans ((h3.2 _ (by simp)).trans
      ((h2.2 _ (by simp)).trans ((h1.1 (i, c)).trans ?_))))⟩
  · rw [AttentionScheme.gradQ, show σ.scale = 1 from rfl, one_mul]
    refine Finset.sum_congr rfl fun j _ => ?_
    rw [h3.1 (i, j), h3.2 _ (by simp), h2.2 _ (by simp), h1.2 _ (by simp)]
  · rw [AttentionScheme.gradK, show σ.scale = 1 from rfl, one_mul]
    refine Finset.sum_congr rfl fun j _ => ?_
    rw [h4.2 _ (by simp), h3.1 (j, i), h4.2 _ (by simp), h3.2 _ (by simp), h2.2 _ (by simp),
      h1.2 _ (by simp)]
  · refine Finset.sum_congr rfl fun j _ => ?_
    rw [show σ.drop j i = 1 from rfl, mul_one, ← hP]
    rfl

/-- **The number of accesses of the standard backward pass.** -/
theorem standardBackward_accesses (τ : Tiling N Tr B)
    (s : MemState (StdBwdAddr N d) (BlockReg B B d)) :
    (standardBackward τ).accesses s = 3 * (N * d) + 9 * N ^ 2 + 5 * Tr * (N * d) := by
  rw [standardBackward, accesses, accesses, accesses, accesses, mulProgram_accesses _ _ _ _ injV,
    outerProgram_accesses _ _ _ _ (injM _), rowProgram_accesses _ _ _ _ _ _ (injM _),
    mulProgram_accesses _ _ _ _ injQ, mulProgram_accesses _ _ _ _ injK]
  simp only [Option.isSome_some, ite_true]
  ring

end Standard

/-! ## The FlashAttention backward pass -/

section Flash

variable {Tr B Tc C : ℕ}

/-- The slow memory of the FlashAttention backward pass: besides inputs, output and gradients, the
normalizer (`inl`) and the reference logit (`inr`) of each row. -/
abbrev FlashBwdAddr (N d : ℕ) : Type := BwdAddr N d (Fin N ⊕ Fin N)

/-- The registers of the FlashAttention backward pass. -/
inductive BwdReg (B C d : ℕ) : Type
  /-- The block of queries. -/
  | q (b : Fin B) (c : Fin d) : BwdReg B C d
  /-- The block of the output. -/
  | o (b : Fin B) (c : Fin d) : BwdReg B C d
  /-- The block of the output gradient. -/
  | dO (b : Fin B) (c : Fin d) : BwdReg B C d
  /-- The block of the gradient of the queries. -/
  | dQ (b : Fin B) (c : Fin d) : BwdReg B C d
  /-- The normalizers of the rows. -/
  | norm (b : Fin B) : BwdReg B C d
  /-- The reference logits of the rows. -/
  | ref (b : Fin B) : BwdReg B C d
  /-- The inner products of the rows of `dO` and `O`. -/
  | dot (b : Fin B) : BwdReg B C d
  /-- The block of keys. -/
  | k (b : Fin C) (c : Fin d) : BwdReg B C d
  /-- The block of values. -/
  | v (b : Fin C) (c : Fin d) : BwdReg B C d
  /-- The block of the gradient of the keys. -/
  | dK (b : Fin C) (c : Fin d) : BwdReg B C d
  /-- The block of the gradient of the values. -/
  | dV (b : Fin C) (c : Fin d) : BwdReg B C d
  /-- The block of probabilities, then with the dropout factors. -/
  | p (b : Fin B) (b' : Fin C) : BwdReg B C d
  /-- The block of the gradient of the scores. -/
  | dS (b : Fin B) (b' : Fin C) : BwdReg B C d
  deriving Fintype

lemma BwdReg.sum_univ {B C d : ℕ} (f : BwdReg B C d → ℕ) :
    ∑ r, f r = (∑ b, ∑ c, f (.q b c)) + (∑ b, ∑ c, f (.o b c)) + (∑ b, ∑ c, f (.dO b c)) +
      (∑ b, ∑ c, f (.dQ b c)) + (∑ b, f (.norm b)) + (∑ b, f (.ref b)) + (∑ b, f (.dot b)) +
      (∑ b, ∑ c, f (.k b c)) + (∑ b, ∑ c, f (.v b c)) + (∑ b, ∑ c, f (.dK b c)) +
      (∑ b, ∑ c, f (.dV b c)) + (∑ b, ∑ b', f (.p b b')) + ∑ b, ∑ b', f (.dS b b') := by
  let e : (Fin 4 × Fin B × Fin d) ⊕ (Fin 3 × Fin B) ⊕ (Fin 4 × Fin C × Fin d) ⊕
      (Fin 2 × Fin B × Fin C) ≃ BwdReg B C d :=
    { toFun := fun
        | .inl (0, b, c) => .q b c
        | .inl (1, b, c) => .o b c
        | .inl (2, b, c) => .dO b c
        | .inl (3, b, c) => .dQ b c
        | .inr (.inl (0, b)) => .norm b
        | .inr (.inl (1, b)) => .ref b
        | .inr (.inl (2, b)) => .dot b
        | .inr (.inr (.inl (0, b, c))) => .k b c
        | .inr (.inr (.inl (1, b, c))) => .v b c
        | .inr (.inr (.inl (2, b, c))) => .dK b c
        | .inr (.inr (.inl (3, b, c))) => .dV b c
        | .inr (.inr (.inr (0, b, c))) => .p b c
        | .inr (.inr (.inr (1, b, c))) => .dS b c
      invFun := fun
        | .q b c => .inl (0, b, c)
        | .o b c => .inl (1, b, c)
        | .dO b c => .inl (2, b, c)
        | .dQ b c => .inl (3, b, c)
        | .norm b => .inr (.inl (0, b))
        | .ref b => .inr (.inl (1, b))
        | .dot b => .inr (.inl (2, b))
        | .k b c => .inr (.inr (.inl (0, b, c)))
        | .v b c => .inr (.inr (.inl (1, b, c)))
        | .dK b c => .inr (.inr (.inl (2, b, c)))
        | .dV b c => .inr (.inr (.inl (3, b, c)))
        | .p b c => .inr (.inr (.inr (0, b, c)))
        | .dS b c => .inr (.inr (.inr (1, b, c)))
      left_inv := by
        rintro (⟨t, b, c⟩ | ⟨t, b⟩ | ⟨t, b, c⟩ | ⟨t, b, c⟩) <;> fin_cases t <;> rfl
      right_inv := by rintro (_ | _ | _ | _ | _ | _ | _ | _ | _ | _ | _ | _ | _) <;> rfl }
  rw [← e.sum_comp]
  simp only [Fintype.sum_sum_type, Fintype.sum_prod_type, Fin.sum_univ_four, Fin.sum_univ_three,
    Fin.sum_univ_two, ← add_assoc]
  rfl

/-- The size of the fast memory. -/
theorem BwdReg.card (B C d : ℕ) :
    Fintype.card (BwdReg B C d) = 4 * (B * d) + 3 * B + 4 * (C * d) + 2 * (B * C) := by
  rw [Fintype.card_eq_sum_ones, BwdReg.sum_univ]
  simp only [Finset.sum_const, Finset.card_univ, Fintype.card_fin, smul_eq_mul, mul_one]
  ring

/-- Load the queries, the output, its gradient, the partial gradient of the queries and the row
statistics of block `T`. -/
noncomputable def bwdLoadRows (τ : Tiling N Tr B) (T : Fin Tr) :
    Program (FlashBwdAddr N d) (BwdReg B C d) :=
  .load fun
    | .q b c => (τ.row T b).map fun i => .q i c
    | .o b c => (τ.row T b).map fun i => .o i c
    | .dO b c => (τ.row T b).map fun i => .extra (.dO i c)
    | .dQ b c => (τ.row T b).map fun i => .extra (.dQ i c)
    | .norm b => (τ.row T b).map fun i => .extra (.extra (.inl i))
    | .ref b => (τ.row T b).map fun i => .extra (.extra (.inr i))
    | _ => none

/-- Store the partial gradient of the queries of block `T`. -/
def storeGradQ (τ : Tiling N Tr B) (T : Fin Tr) : Program (FlashBwdAddr N d) (BwdReg B C d) :=
  .store fun
    | .extra (.dQ i c) => if τ.blk i = T then some (.dQ (τ.off i) c) else none
    | _ => none

/-- The computation of the inner step. First the block of `P` from the scores, the mask and the row
statistics, and the products `Dᵢ = ⟨dOᵢ, Oᵢ⟩`; then the block of `dS`, and the dropout factors in
the block of `P`; then the updates of the gradients. -/
noncomputable def bwdUpdate (σ : AttentionScheme N) (τ : Tiling N Tr B) (κ : Tiling N Tc C)
    (T : Fin Tr) (U : Fin Tc) : Program (FlashBwdAddr N d) (BwdReg B C d) :=
  .seq (.compute fun
    | .p b b' => (blockEntry τ κ (fun i j => if σ.mask i j then
        div (exp (sub (mul (const σ.scale) (sumList (const 0) (List.finRange d) fun c =>
          mul (reg (.q b c)) (reg (.k b' c)))) (reg (.ref b)))) (reg (.norm b))
        else const 0) T U b b').getD (const 0)
    | .dot b => sumList (const 0) (List.finRange d) fun c => mul (reg (.dO b c)) (reg (.o b c))
    | r => reg r) <|
  .seq (.compute fun
    | .dS b b' => (blockEntry τ κ (fun i j => mul (reg (.p b b')) (sub (mul (sumList (const 0)
        (List.finRange d) fun c => mul (reg (.dO b c)) (reg (.v b' c))) (const (σ.drop i j)))
          (reg (.dot b)))) T U b b').getD (const 0)
    | .p b b' => (blockEntry τ κ (fun i j => mul (reg (.p b b')) (const (σ.drop i j)))
        T U b b').getD (const 0)
    | r => reg r) <|
  .compute fun
    | .dQ b c => add (reg (.dQ b c)) (mul (const σ.scale) (sumList (const 0) (κ.rows U).toList
        fun j => mul (reg (.dS b (κ.off j))) (reg (.k (κ.off j) c))))
    | .dK b' c => add (reg (.dK b' c)) (mul (const σ.scale) (sumList (const 0) (τ.rows T).toList
        fun i => mul (reg (.dS (τ.off i) b')) (reg (.q (τ.off i) c))))
    | .dV b' c => sumList (reg (.dV b' c)) (τ.rows T).toList
        fun i => mul (reg (.p (τ.off i) b')) (reg (.dO (τ.off i) c))
    | r => reg r

/-- The inner step: the rows of block `T` against the keys of block `U`. -/
noncomputable def bwdStep (σ : AttentionScheme N) (τ : Tiling N Tr B) (κ : Tiling N Tc C)
    (U : Fin Tc) (T : Fin Tr) : Program (FlashBwdAddr N d) (BwdReg B C d) :=
  .seq (bwdLoadRows τ T) (.seq (bwdUpdate σ τ κ T U) (storeGradQ τ T))

/-- Load the keys and values of block `U`, and set the registers for their gradients to zero. -/
noncomputable def bwdStart (κ : Tiling N Tc C) (U : Fin Tc) :
    Program (FlashBwdAddr N d) (BwdReg B C d) :=
  .seq (.load fun
    | .k b c => (κ.row U b).map fun j => .k j c
    | .v b c => (κ.row U b).map fun j => .v j c
    | _ => none) <|
  .compute fun
    | .dK _ _ | .dV _ _ => const 0
    | r => reg r

/-- Store the gradients of the keys and values of block `U`. -/
def storeGradKV (κ : Tiling N Tc C) (U : Fin Tc) : Program (FlashBwdAddr N d) (BwdReg B C d) :=
  .store fun
    | .extra (.dK j c) => if κ.blk j = U then some (.dK (κ.off j) c) else none
    | .extra (.dV j c) => if κ.blk j = U then some (.dV (κ.off j) c) else none
    | _ => none

/-- Set the gradient of the queries of block `T` to zero. -/
def bwdInit (τ : Tiling N Tr B) (T : Fin Tr) : Program (FlashBwdAddr N d) (BwdReg B C d) :=
  .seq (.compute fun
    | .dQ _ _ => const 0
    | r => reg r) (storeGradQ τ T)

/-- **The FlashAttention backward pass** (Algorithm 4 of [DFERR22]). The dropout factors are
constants of the program; the source generates them again from the state of the random number
generator. The source also sets `dK` and `dV` to zero in slow memory, where they are overwritten
later; this step is left out. -/
noncomputable def flashBackward (σ : AttentionScheme N) (τ : Tiling N Tr B) (κ : Tiling N Tc C) :
    Program (FlashBwdAddr N d) (BwdReg B C d) :=
  .seq (forEach (bwdInit τ) (List.finRange Tr)) <|
  forEach (fun U => .seq (bwdStart κ U) <|
    .seq (forEach (bwdStep σ τ κ U) (List.finRange Tr)) (storeGradKV κ U)) (List.finRange Tc)

/-- What the forward pass leaves in slow memory: the output, and for each row a reference logit
and the sum of the exponentials relative to it. -/
def ForwardResults (σ : AttentionScheme N) (m : FlashBwdAddr N d → ℝ) : Prop :=
  (∀ i c, m (.o i c) = σ.out m i c) ∧ ∀ i, m (.extra (.extra (.inl i))) =
    ∑ j, if σ.mask i j then
      Real.exp (σ.scale * scoreOf m i j - m (.extra (.extra (.inr i)))) else 0

/-- The words of the forward pass in the slow memory of the backward pass. -/
def forwardAddr : FlashAddr N d → FlashBwdAddr N d
  | .q i c => .q i c
  | .k i c => .k i c
  | .v i c => .v i c
  | .o i c => .o i c
  | .extra x => .extra (.extra x)

/-- **The forward pass supplies the data of the backward pass**: what `flashProgram` leaves in slow
memory satisfies `ForwardResults`. -/
theorem flashProgram_forwardResults {Tr' B' Tc' C' : ℕ} (σ : AttentionScheme N)
    (τ : Tiling N Tr' B') (κ : Tiling N Tc' C')
    (s : MemState (FlashAddr N d) (AttentionReg B' C' d))
    {m : FlashBwdAddr N d → ℝ} (hm : ∀ a, m (forwardAddr a) = ((flashProgram σ τ κ).run s).slow a) :
    ForwardResults σ m := by
  obtain ⟨⟨hq, hk, hv⟩, hrow⟩ := blockSparseProgram_rowState σ τ κ (fun _ _ => true) s
  have hq' : ∀ i c, m (.q i c) = s.slow (.q i c) := fun i c => (hm (.q i c)).trans (hq i c)
  have hk' : ∀ i c, m (.k i c) = s.slow (.k i c) := fun i c => (hm (.k i c)).trans (hk i c)
  have hv' : ∀ i c, m (.v i c) = s.slow (.v i c) := fun i c => (hm (.v i c)).trans (hv i c)
  have hs : ∀ i j, scoreOf m i j = scoreOf s.slow i j := fun i j => by
    simp only [scoreOf, hq', hk']
  refine ⟨fun i c => (hm (.o i c)).trans ?_, fun i => (hm (.extra (.inl i))).trans ?_⟩
  · simp only [flashProgram_run, AttentionScheme.out, AttentionScheme.prob,
      AttentionScheme.expScore, hs, hv']
  · simp only [hs, show m (.extra (.extra (.inr i))) = _ from hm (.extra (.inr i))]
    simpa [flashProgram, Finset.sum_filter] using (hrow i).1

/-- The probabilities from the row statistics. -/
lemma ForwardResults.prob {σ : AttentionScheme N} {m : FlashBwdAddr N d → ℝ}
    (h : ForwardResults σ m) (i j : Fin N) : (if σ.mask i j then
      Real.exp (σ.scale * scoreOf m i j - m (.extra (.extra (.inr i)))) /
        m (.extra (.extra (.inl i))) else 0) = σ.prob m i j := by
  have e : ∀ j, (if σ.mask i j then
      Real.exp (σ.scale * scoreOf m i j - m (.extra (.extra (.inr i)))) else 0) =
      σ.expScore m i j / Real.exp (m (.extra (.extra (.inr i)))) := fun j => by
    unfold AttentionScheme.expScore
    split_ifs
    · rw [Real.exp_sub]
    · rw [zero_div]
  have : (if σ.mask i j then Real.exp (σ.scale * scoreOf m i j - m (.extra (.extra (.inr i)))) /
        m (.extra (.extra (.inl i))) else 0) =
      (if σ.mask i j then Real.exp (σ.scale * scoreOf m i j - m (.extra (.extra (.inr i))))
        else 0) / m (.extra (.extra (.inl i))) := by split_ifs <;> simp
  rw [this, h.2 i, e]
  simp only [e, ← Finset.sum_div]
  rw [div_div_div_cancel_right₀ (Real.exp_pos _).ne']
  rfl

/-- The words that the backward pass does not change. -/
def SameData (m a : FlashBwdAddr N d → ℝ) : Prop :=
  SameInputs m a ∧ (∀ i c, a (.o i c) = m (.o i c)) ∧
    (∀ i c, a (.extra (.dO i c)) = m (.extra (.dO i c))) ∧
    ∀ y, a (.extra (.extra y)) = m (.extra (.extra y))

/-- The fast memory holds the keys and values of block `U`. -/
def BwdHoldsKV (κ : Tiling N Tc C) (U : Fin Tc) (m : FlashBwdAddr N d → ℝ)
    (s : MemState (FlashBwdAddr N d) (BwdReg B C d)) : Prop :=
  ∀ j ∈ κ.rows U, ∀ c, s.fast (.k (κ.off j) c) = m (.k j c) ∧ s.fast (.v (κ.off j) c) = m (.v j c)

/-- **The inner step** adds the contributions of the pairs in the block `(T, U)`. -/
lemma bwdStep_run {σ : AttentionScheme N} {m : FlashBwdAddr N d → ℝ} (hm : ForwardResults σ m)
    (τ : Tiling N Tr B) (κ : Tiling N Tc C) (U : Fin Tc) (T : Fin Tr)
    {s : MemState (FlashBwdAddr N d) (BwdReg B C d)} (hs : SameData m s.slow)
    (hkv : BwdHoldsKV κ U m s) :
    let s' := (bwdStep σ τ κ U T).run s
    let G := σ.gradS m (storedGradO m)
    BwdHoldsKV κ U m s' ∧
    (∀ x, (∀ i c, τ.blk i = T → x ≠ .extra (.dQ i c)) → s'.slow x = s.slow x) ∧
    (∀ i c, τ.blk i = T → s'.slow (.extra (.dQ i c)) = s.slow (.extra (.dQ i c)) +
      σ.scale * ∑ j ∈ κ.rows U, G i j * m (.k j c)) ∧
    ∀ j ∈ κ.rows U, ∀ c, s'.fast (.dK (κ.off j) c) = s.fast (.dK (κ.off j) c) +
        σ.scale * ∑ i ∈ τ.rows T, G i j * m (.q i c) ∧
      s'.fast (.dV (κ.off j) c) = s.fast (.dV (κ.off j) c) +
        ∑ i ∈ τ.rows T, σ.prob m i j * σ.drop i j * storedGradO m i c := by
  intro s' G
  set s₁ := (bwdLoadRows (d := d) (C := C) τ T).run s with hs₁
  -- The registers after loading.
  have hrow : ∀ i ∈ τ.rows T, (∀ c, s₁.fast (.q (τ.off i) c) = m (.q i c)) ∧
      (∀ c, s₁.fast (.o (τ.off i) c) = m (.o i c)) ∧
      (∀ c, s₁.fast (.dO (τ.off i) c) = storedGradO m i c) ∧
      (∀ c, s₁.fast (.dQ (τ.off i) c) = s.slow (.extra (.dQ i c))) ∧
      s₁.fast (.norm (τ.off i)) = m (.extra (.extra (.inl i))) ∧
      s₁.fast (.ref (τ.off i)) = m (.extra (.extra (.inr i))) := fun i hi => by
    have e := τ.row_off i
    rw [τ.mem_rows.1 hi] at e
    simp only [hs₁, bwdLoadRows, run, e, Option.map_some, Option.elim_some, hs.1.1, hs.2.1,
      hs.2.2.1, hs.2.2.2, storedGradO, implies_true, and_self]
  have hkv₁ : ∀ j ∈ κ.rows U, ∀ c, s₁.fast (.k (κ.off j) c) = m (.k j c) ∧
      s₁.fast (.v (κ.off j) c) = m (.v j c) := hkv
  -- The blocks of `P` and `dS`.
  have hentry : ∀ i ∈ τ.rows T, ∀ j ∈ κ.rows U, ∀ g : Fin N → Fin N → Expr (BwdReg B C d),
      blockEntry τ κ g T U (τ.off i) (κ.off j) = some (g i j) := fun i hi j hj g => by
    rw [← τ.mem_rows.1 hi, ← κ.mem_rows.1 hj, blockEntry_off]
  set e₁ : BwdReg B C d → Expr (BwdReg B C d) := fun
    | .p b b' => (blockEntry τ κ (fun i j => if σ.mask i j then
        div (exp (sub (mul (const σ.scale) (sumList (const 0) (List.finRange d) fun c =>
          mul (reg (.q b c)) (reg (.k b' c)))) (reg (.ref b)))) (reg (.norm b))
        else const 0) T U b b').getD (const 0)
    | .dot b => sumList (const 0) (List.finRange d) fun c => mul (reg (.dO b c)) (reg (.o b c))
    | r => reg r with he₁
  set s₂ := (Program.compute (A := FlashBwdAddr N d) e₁).run s₁ with hs₂
  have hp : ∀ i ∈ τ.rows T, ∀ j ∈ κ.rows U,
      s₂.fast (.p (τ.off i) (κ.off j)) = σ.prob m i j := fun i hi j hj => by
    rw [← hm.prob]
    simp only [hs₂, he₁, run, hentry i hi j hj, Option.getD_some]
    split_ifs
    · simp only [eval, eval_sumList, zero_add, ← Fin.sum_univ_def, (hrow i hi).1,
        (hkv₁ j hj _).1, (hrow i hi).2.2.2.2.1, (hrow i hi).2.2.2.2.2, scoreOf]
    · rfl
  have hdot : ∀ i ∈ τ.rows T,
      s₂.fast (.dot (τ.off i)) = ∑ c, storedGradO m i c * σ.out m i c := fun i hi => by
    simp only [hs₂, he₁, run, eval, eval_sumList, zero_add, ← Fin.sum_univ_def, (hrow i hi).2.1,
      (hrow i hi).2.2.1, hm.1]
  set e₂ : BwdReg B C d → Expr (BwdReg B C d) := fun
    | .dS b b' => (blockEntry τ κ (fun i j => mul (reg (.p b b')) (sub (mul (sumList (const 0)
        (List.finRange d) fun c => mul (reg (.dO b c)) (reg (.v b' c))) (const (σ.drop i j)))
          (reg (.dot b)))) T U b b').getD (const 0)
    | .p b b' => (blockEntry τ κ (fun i j => mul (reg (.p b b')) (const (σ.drop i j)))
        T U b b').getD (const 0)
    | r => reg r with he₂
  set s₃ := (Program.compute (A := FlashBwdAddr N d) e₂).run s₂ with hs₃
  have hdS : ∀ i ∈ τ.rows T, ∀ j ∈ κ.rows U,
      s₃.fast (.dS (τ.off i) (κ.off j)) = G i j := fun i hi j hj => by
    have h1 : ∀ c, s₂.fast (.dO (τ.off i) c) = storedGradO m i c := (hrow i hi).2.2.1
    have h2 : ∀ c, s₂.fast (.v (κ.off j) c) = m (.v j c) := fun c => (hkv₁ j hj c).2
    rw [hs₃, run]
    simp only [he₂, hentry i hi j hj, Option.getD_some, eval, eval_sumList, zero_add,
      ← Fin.sum_univ_def, h1, h2, hp i hi j hj, hdot i hi, G, AttentionScheme.gradS,
      AttentionScheme.gradP]
  have hpd : ∀ i ∈ τ.rows T, ∀ j ∈ κ.rows U,
      s₃.fast (.p (τ.off i) (κ.off j)) = σ.prob m i j * σ.drop i j := fun i hi j hj => by
    rw [hs₃, run]
    simp only [he₂, hentry i hi j hj, Option.getD_some, eval, hp i hi j hj]
  have h3k : ∀ j ∈ κ.rows U, ∀ c, s₃.fast (.k (κ.off j) c) = m (.k j c) := fun j hj c =>
    (hkv₁ j hj c).1
  have h3q : ∀ i ∈ τ.rows T, ∀ c, s₃.fast (.q (τ.off i) c) = m (.q i c) := fun i hi =>
    (hrow i hi).1
  have h3o : ∀ i ∈ τ.rows T, ∀ c, s₃.fast (.dO (τ.off i) c) = storedGradO m i c := fun i hi =>
    (hrow i hi).2.2.1
  refine ⟨hkv, fun x hx => ?_, fun i c hi => ?_, fun j hj c => ⟨?_, ?_⟩⟩
  · change ((storeGradQ τ T).run _).slow x = _
    rcases x with _ | _ | _ | _ | (_ | ⟨i, c⟩ | _ | _ | _) <;> try rfl
    have : τ.blk i ≠ T := fun h => hx i c h rfl
    simp only [storeGradQ, run, ite_eq_right this, Option.elim_none]
    rfl
  · have hi' := τ.mem_rows.2 hi
    have : s'.slow (.extra (.dQ i c)) = s₃.fast (.dQ (τ.off i) c) + σ.scale * ∑ j ∈ κ.rows U,
        s₃.fast (.dS (τ.off i) (κ.off j)) * s₃.fast (.k (κ.off j) c) := by
      change ((storeGradQ τ T).run _).slow _ = _
      simp only [storeGradQ, run, ite_eq_left hi, Option.elim_some]
      rw [← Finset.sum_map_toList, ← zero_add (List.sum _)]
      exact congrArg (fun z => s₁.fast (.dQ (τ.off i) c) + σ.scale * z) (eval_sumList _ _ _ _)
    rw [this, show s₃.fast (.dQ (τ.off i) c) = _ from (hrow i hi').2.2.2.1 c]
    congr 2
    exact Finset.sum_congr rfl fun j hj => by rw [hdS i hi' j hj, h3k j hj]
  · have : s'.fast (.dK (κ.off j) c) = s.fast (.dK (κ.off j) c) + σ.scale * ∑ i ∈ τ.rows T,
        s₃.fast (.dS (τ.off i) (κ.off j)) * s₃.fast (.q (τ.off i) c) := by
      rw [← Finset.sum_map_toList, ← zero_add (List.sum _)]
      exact congrArg (fun z => s.fast (.dK (κ.off j) c) + σ.scale * z) (eval_sumList _ _ _ _)
    rw [this]
    congr 2
    exact Finset.sum_congr rfl fun i hi => by rw [hdS i hi j hj, h3q i hi]
  · have : s'.fast (.dV (κ.off j) c) = s.fast (.dV (κ.off j) c) + ∑ i ∈ τ.rows T,
        s₃.fast (.p (τ.off i) (κ.off j)) * s₃.fast (.dO (τ.off i) c) := by
      rw [← Finset.sum_map_toList]
      exact eval_sumList _ _ _ _
    rw [this]
    congr 1
    exact Finset.sum_congr rfl fun i hi => by rw [hpd i hi j hj, h3o i hi]

/-- **The FlashAttention backward pass computes the gradients** of attention with a scale, a mask
and dropout, from the results of the forward pass and for every division into blocks. -/
theorem flashBackward_computesGradients (σ : AttentionScheme N) (τ : Tiling N Tr B)
    (κ : Tiling N Tc C) :
    (flashBackward (d := d) σ τ κ).ComputesGradients σ (ForwardResults σ) := by
  intro s hm
  set m := s.slow with hms
  set G := σ.gradS m (storedGradO m) with hG
  have hsame : ∀ {a a' : FlashBwdAddr N d → ℝ}, SameData m a → (∀ x, (∀ i c,
      x ≠ .extra (.dQ i c) ∧ x ≠ .extra (.dK i c) ∧ x ≠ .extra (.dV i c)) → a' x = a x) →
      SameData m a' := fun h h' =>
    ⟨⟨fun i c => (h' _ (by simp)).trans (h.1.1 i c),
      fun i c => (h' _ (by simp)).trans (h.1.2.1 i c),
      fun i c => (h' _ (by simp)).trans (h.1.2.2 i c)⟩,
      fun i c => (h' _ (by simp)).trans (h.2.1 i c),
      fun i c => (h' _ (by simp)).trans (h.2.2.1 i c), fun y => (h' _ (by simp)).trans (h.2.2.2 y)⟩
  -- The gradient of the queries starts at zero.
  obtain ⟨h1, h2⟩ := forEach_induct (p := bwdInit (d := d) (C := C) τ)
    (I := fun Z s => SameData m s.slow ∧ ∀ i, τ.blk i ∈ Z → ∀ c, s.slow (.extra (.dQ i c)) = 0)
    (fun Z T s _ h => ⟨hsame h.1 fun x hx => by
        rcases x with _ | _ | _ | _ | (_ | ⟨i, c⟩ | _ | _ | _) <;> try rfl
        exact ((hx i c).1 rfl).elim, fun i hi c => by
      by_cases hiT : τ.blk i = T
      · simp [bwdInit, storeGradQ, run, eval, hiT]
      · simpa only [bwdInit, storeGradQ, run, ite_eq_right hiT, Option.elim_none] using
          h.2 i ((Finset.mem_insert.mp hi).resolve_left hiT) c⟩)
    (s := s) ⟨⟨⟨fun _ _ => rfl, fun _ _ => rfl, fun _ _ => rfl⟩, fun _ _ => rfl, fun _ _ => rfl,
      fun _ => rfl⟩, by simp⟩
  -- After the key blocks in `W` the sums over these keys are done.
  have h := forEach_induct
    (p := fun U => .seq (bwdStart κ U) <|
      .seq (forEach (bwdStep (d := d) σ τ κ U) (List.finRange Tr)) (storeGradKV κ U))
    (I := fun W s => SameData m s.slow ∧
      (∀ i c, s.slow (.extra (.dQ i c)) =
        σ.scale * ∑ j with κ.blk j ∈ W, G i j * m (.k j c)) ∧
      ∀ j, κ.blk j ∈ W → ∀ c,
        s.slow (.extra (.dK j c)) = σ.gradK m (storedGradO m) j c ∧
        s.slow (.extra (.dV j c)) = σ.gradV m (storedGradO m) j c)
    (fun W U s hU h => ?_) (s := (forEach (bwdInit τ) (List.finRange Tr)).run s)
    ⟨h1, fun i c => by simpa using h2 i (Finset.mem_univ _) c, by simp⟩
  · intro i c
    refine ⟨?_, (h.2.2 i (Finset.mem_univ _) c).1, (h.2.2 i (Finset.mem_univ _) c).2⟩
    refine (h.2.1 i c).trans ?_
    simp [AttentionScheme.gradQ, hG]
  set s₀ := (bwdStart (B := B) κ U).run s with hs₀
  have hkv : BwdHoldsKV κ U m s₀ := fun j hj c => by
    have := κ.row_off j
    rw [κ.mem_rows.mp hj] at this
    simp only [hs₀, bwdStart, run, eval, this, Option.map_some, Option.elim_some, h.1.1.2.1,
      h.1.1.2.2, and_self]
  -- The pass over the query blocks.
  have key := forEach_induct (p := bwdStep (d := d) σ τ κ U)
    (I := fun Z s' => SameData m s'.slow ∧ BwdHoldsKV κ U m s' ∧
      (∀ i c, s'.slow (.extra (.dQ i c)) = σ.scale * ∑ j with κ.blk j ∈ W, G i j * m (.k j c) +
        if τ.blk i ∈ Z then σ.scale * ∑ j ∈ κ.rows U, G i j * m (.k j c) else 0) ∧
      (∀ j c, s'.slow (.extra (.dK j c)) = s.slow (.extra (.dK j c)) ∧
        s'.slow (.extra (.dV j c)) = s.slow (.extra (.dV j c))) ∧
      ∀ j ∈ κ.rows U, ∀ c, s'.fast (.dK (κ.off j) c) =
          σ.scale * ∑ i with τ.blk i ∈ Z, G i j * m (.q i c) ∧
        s'.fast (.dV (κ.off j) c) =
          ∑ i with τ.blk i ∈ Z, σ.prob m i j * σ.drop i j * storedGradO m i c)
    (fun Z T s' hT h' => by
      obtain ⟨g1, g2, g3, g4⟩ := bwdStep_run hm τ κ U T h'.1 h'.2.1
      refine ⟨hsame h'.1 fun x hx => g2 x fun i c _ => (hx i c).1, g1, fun i c => ?_,
        fun j c => ⟨(g2 _ (by simp)).trans (h'.2.2.2.1 j c).1,
          (g2 _ (by simp)).trans (h'.2.2.2.1 j c).2⟩, fun j hj c => ⟨?_, ?_⟩⟩
      · by_cases hiT : τ.blk i = T
        · rw [g3 i c hiT, h'.2.2.1 i c, hiT, ite_eq_right hT, add_zero,
            ite_eq_left (Finset.mem_insert_self T Z)]
        · rw [g2 _ (by rintro i' c' hi' h; simp only [AttentionAddr.extra.injEq,
            GradAddr.dQ.injEq] at h; exact hiT (h.1 ▸ hi')), h'.2.2.1 i c]
          simp only [Finset.mem_insert, hiT, false_or]
      · rw [(g4 j hj c).1, (h'.2.2.2.2 j hj c).1, τ.sum_insert hT, mul_add]
      · rw [(g4 j hj c).2, (h'.2.2.2.2 j hj c).2, τ.sum_insert hT])
    (s := s₀) ⟨h.1, hkv, fun i c => by
      rw [ite_eq_right (Finset.notMem_empty _), add_zero]; exact h.2.1 i c,
      fun _ _ => ⟨rfl, rfl⟩, fun j hj c => by simp [hs₀, bwdStart, run, eval]⟩
  set s₁ := (forEach (bwdStep σ τ κ U) (List.finRange Tr)).run s₀ with hs₁
  change SameData m ((storeGradKV κ U).run s₁).slow ∧
    (∀ i c, ((storeGradKV κ U).run s₁).slow _ = _) ∧
    ∀ j, _ → ∀ c, ((storeGradKV κ U).run s₁).slow _ = _ ∧ ((storeGradKV κ U).run s₁).slow _ = _
  refine ⟨hsame key.1 fun x hx => ?_, fun i c => ?_, fun j hj c => ?_⟩
  · rcases x with _ | _ | _ | _ | (_ | _ | ⟨i, c⟩ | ⟨i, c⟩ | _) <;> try rfl
    · exact ((hx i c).2.1 rfl).elim
    · exact ((hx i c).2.2 rfl).elim
  · have := key.2.2.1 i c
    rw [ite_eq_left (Finset.mem_univ _), ← mul_add, ← κ.sum_insert hU] at this
    exact this
  · by_cases hjU : κ.blk j = U
    · have := key.2.2.2.2 j (κ.mem_rows.2 hjU) c
      simp only [storeGradKV, run, ite_eq_left hjU, Option.elim_some, this.1, this.2,
        Finset.mem_univ, Finset.filter_true, AttentionScheme.gradK, AttentionScheme.gradV, hG,
        and_self]
    · have h1 := h.2.2 j ((Finset.mem_insert.mp hj).resolve_left hjU) c
      have h2 := key.2.2.2.1 j c
      simp only [storeGradKV, run, ite_eq_right hjU, Option.elim_none, h2.1, h2.2, h1.1, h1.2,
        and_self]

/-! ### Costs -/

private lemma sum_isSome_ite (τ : Tiling N Tr B) (T : Fin Tr) {R : Type} (r : Fin N → Fin d → R) :
    (∑ i, ∑ c, if (if τ.blk i = T then some (r i c) else none).isSome = true then 1 else 0) =
      (τ.rows T).card * d := by
  have : ∀ i c, (if (if τ.blk i = T then some (r i c) else none).isSome = true then 1 else 0) =
      if τ.blk i = T then 1 else 0 := fun i c => by split_ifs <;> simp_all
  simp only [this, Finset.sum_const, Finset.card_univ, Fintype.card_fin, smul_eq_mul,
    ← Finset.mul_sum]
  rw [← Finset.card_filter, mul_comm]
  rfl

lemma accesses_storeGradQ (τ : Tiling N Tr B) (T : Fin Tr)
    (s : MemState (FlashBwdAddr N d) (BwdReg B C d)) :
    (storeGradQ τ T).accesses s = (τ.rows T).card * d := by
  simp only [storeGradQ, accesses, Finset.card_filter, AttentionAddr.sum_univ, GradAddr.sum_univ,
    sum_isSome_ite]
  simp

/-- **The number of accesses of the FlashAttention backward pass**: the keys, the values and their
gradients are moved once; the queries, the output, its gradient, the partial gradient of the
queries and the row statistics once or twice for every block of keys. -/
theorem flashBackward_accesses (σ : AttentionScheme N) (τ : Tiling N Tr B) (κ : Tiling N Tc C)
    (s : MemState (FlashBwdAddr N d) (BwdReg B C d)) :
    (flashBackward σ τ κ).accesses s = 5 * (N * d) + Tc * (N * (5 * d + 2)) := by
  have h1 : ∀ T (s : MemState (FlashBwdAddr N d) (BwdReg B C d)),
      (bwdInit τ T).accesses s = (τ.rows T).card * d := fun T s => by
    simp only [bwdInit, accesses, accesses_storeGradQ, zero_add]
  have h2 : ∀ U T (s : MemState (FlashBwdAddr N d) (BwdReg B C d)),
      (bwdStep σ τ κ U T).accesses s = (τ.rows T).card * (5 * d + 2) := fun U T s => by
    simp only [bwdStep, bwdUpdate, bwdLoadRows, accesses, accesses_storeGradQ, Finset.card_filter,
      BwdReg.sum_univ, Option.isSome_map, Finset.sum_const, Finset.card_univ, Fintype.card_fin,
      smul_eq_mul, ← Finset.mul_sum, τ.card_row_isSome]
    simp
    ring
  have h3 : ∀ U (s : MemState (FlashBwdAddr N d) (BwdReg B C d)),
      (Program.seq (bwdStart κ U) (.seq (forEach (bwdStep σ τ κ U) (List.finRange Tr))
        (storeGradKV κ U))).accesses s = (κ.rows U).card * (4 * d) + N * (5 * d + 2) := by
    intro U s
    rw [accesses, accesses, accesses_forEach (h2 U), ← Fin.sum_univ_def, ← Finset.sum_mul,
      τ.sum_card_rows]
    simp only [bwdStart, storeGradKV, accesses, Finset.card_filter, BwdReg.sum_univ,
      AttentionAddr.sum_univ, GradAddr.sum_univ, sum_isSome_ite, Option.isSome_map,
      Finset.sum_const, Finset.card_univ, Fintype.card_fin, smul_eq_mul, ← Finset.mul_sum,
      κ.card_row_isSome]
    simp
    ring
  rw [flashBackward, accesses, accesses_forEach h1, accesses_forEach h3, ← Fin.sum_univ_def,
    ← Fin.sum_univ_def, ← Finset.sum_mul, τ.sum_card_rows, Finset.sum_add_distrib,
    ← Finset.sum_mul, κ.sum_card_rows]
  simp only [Finset.sum_const, Finset.card_univ, Fintype.card_fin, smul_eq_mul]
  ring

/-- **The number of operations of the FlashAttention backward pass.** -/
theorem flashBackward_flops_le (σ : AttentionScheme N) (τ : Tiling N Tr B) (κ : Tiling N Tc C)
    (hd : 1 ≤ d) (hB : 1 ≤ B) (hC : 1 ≤ C) (s : MemState (FlashBwdAddr N d) (BwdReg B C d)) :
    (flashBackward σ τ κ).flops s ≤ 24 * ((Tr * B) * (Tc * C) * d) := by
  have h1 : ∀ T (s : MemState (FlashBwdAddr N d) (BwdReg B C d)),
      (bwdInit τ T).flops s ≤ (fun _ => 0) T := fun T s => by
    simp [bwdInit, storeGradQ, flops, BwdReg.sum_univ, ops]
  have h2 : ∀ U T (s : MemState (FlashBwdAddr N d) (BwdReg B C d)),
      (bwdStep σ τ κ U T).flops s ≤ (fun _ => 24 * (B * C * d)) T := fun U T s => by
    have hU : (κ.rows U).toList.length ≤ C := by
      rw [Finset.length_toList]; exact κ.card_rows_le U
    have hT : (τ.rows T).toList.length ≤ B := by
      rw [Finset.length_toList]; exact τ.card_rows_le T
    have e : ∀ {ι : Type} (l : List ι) (x y : ι → BwdReg B C d) (z : Expr (BwdReg B C d)),
        (sumList z l fun j => mul (reg (x j)) (reg (y j))).ops = z.ops + l.length * 2 :=
      fun l x y z => ops_sumList _ _ (n := 1) (fun _ => rfl) _
    have p1 := fun (b : Fin B) (b' : Fin C) => ops_getD τ κ (n := d * 2 + 4)
      (fun i j => if σ.mask i j then
        div (exp (sub (mul (const σ.scale) (sumList (const 0) (List.finRange d) fun c =>
          mul (reg (BwdReg.q b c)) (reg (.k b' c)))) (reg (.ref b)))) (reg (.norm b))
        else const 0) (fun i j => by split_ifs <;> simp [ops, e]) T U b b'
    have p2 := fun (b : Fin B) (b' : Fin C) => ops_getD τ κ (n := d * 2 + 3)
      (fun i j => mul (reg (.p b b')) (sub (mul (sumList (const 0)
        (List.finRange d) fun c => mul (reg (BwdReg.dO b c)) (reg (.v b' c))) (const (σ.drop i j)))
          (reg (.dot b)))) (fun i j => by simp [ops, e]) T U b b'
    have p3 := fun (b : Fin B) (b' : Fin C) => ops_getD τ κ (n := 1)
      (fun i j => mul (reg (BwdReg.p (d := d) b b')) (const (σ.drop i j)))
      (fun i j => by simp [ops]) T U b b'
    have q : ∀ {f : Fin B → Fin C → ℕ} {n : ℕ}, (∀ b b', f b b' ≤ n) →
        ∑ b, ∑ b', f b b' ≤ B * (C * n) := fun h =>
      (Finset.sum_le_sum fun b _ => Finset.sum_le_sum fun b' _ => h b b').trans (by simp)
    have q1 := q p1
    have q2 := q p2
    have q3 := q p3
    simp only [bwdStep, bwdLoadRows, bwdUpdate, storeGradQ, flops, BwdReg.sum_univ, e, ops,
      Finset.sum_const, Finset.card_univ, Fintype.card_fin, smul_eq_mul, mul_zero, zero_add,
      add_zero, List.length_finRange]
    generalize (κ.rows U).toList.length = u at *
    generalize (τ.rows T).toList.length = t at *
    have a1 : B * C ≤ B * C * d := Nat.le_mul_of_pos_right _ hd
    have a2 : B * d ≤ B * C * d := Nat.mul_le_mul_right _ (Nat.le_mul_of_pos_right _ hC)
    have a3 : C * d ≤ B * C * d := Nat.mul_le_mul_right _ (Nat.le_mul_of_pos_left _ hB)
    have a4 : B * u * d ≤ B * C * d := by gcongr
    have a5 : t * C * d ≤ B * C * d := by gcongr
    nlinarith
  have h3 : ∀ U (s : MemState (FlashBwdAddr N d) (BwdReg B C d)),
      (Program.seq (bwdStart κ U) (.seq (forEach (bwdStep σ τ κ U) (List.finRange Tr))
        (storeGradKV κ U))).flops s ≤ (fun _ => Tr * (24 * (B * C * d))) U := by
    intro U s
    have := flops_forEach_le (h2 U) (List.finRange Tr) ((bwdStart κ U).run s)
    rw [← Fin.sum_univ_def] at this
    simpa [bwdStart, storeGradKV, flops, BwdReg.sum_univ, ops] using this
  have := Nat.add_le_add (flops_forEach_le h1 (List.finRange Tr) s) (flops_forEach_le h3
    (List.finRange Tc) ((forEach (bwdInit τ) (List.finRange Tr)).run s))
  rw [← Fin.sum_univ_def, ← Fin.sum_univ_def, Finset.sum_const_zero, zero_add] at this
  refine this.trans (le_of_eq ?_)
  simp only [Finset.sum_const, Finset.card_univ, Fintype.card_fin, smul_eq_mul]
  ring

end Flash

/-- **The standard backward pass in the external-memory model** ([DFERR22], Theorem 5, first half,
for `d² ≤ M`). Let `1 ≤ d` and `d² ≤ M ≤ N d`. There is a division into blocks for which the
standard backward pass has at most `5 M` registers and makes between `N d + N²` and
`19 (N d + N²)` accesses on every input. It computes the gradients by
`standardBackward_computesGradients`. -/
theorem standardBackward_io {N d M : ℕ} (hd : 1 ≤ d) (hdM : d ^ 2 ≤ M) (hM : M ≤ N * d) :
    ∃ (T B : ℕ) (τ : Tiling N T B), Fintype.card (BlockReg B B d) ≤ 5 * M ∧ ∀ s,
      N * d + N ^ 2 ≤ (standardBackward (d := d) τ).accesses s ∧
        (standardBackward (d := d) τ).accesses s ≤ 19 * (N * d + N ^ 2) := by
  have hdN : d ≤ N := Nat.le_of_mul_le_mul_right (by rw [← sq]; exact hdM.trans hM) hd
  refine ⟨_, d, .consecutive N d hd, ?_, fun s => ?_⟩
  · rw [BlockReg.card]
    have : d ≤ d * d := Nat.le_mul_of_pos_right _ hd
    rw [sq] at hdM
    omega
  · rw [standardBackward_accesses]
    have hT : (N + d - 1) / d * d ≤ 2 * N := (Nat.div_mul_le_self _ _).trans (by omega)
    generalize (N + d - 1) / d = T at hT ⊢
    have : 5 * T * (N * d) ≤ 10 * N ^ 2 := by
      calc _ = 5 * N * (T * d) := by ring
        _ ≤ 5 * N * (2 * N) := Nat.mul_le_mul_left _ hT
        _ = _ := by ring
    constructor <;> nlinarith

/-- **The FlashAttention backward pass in the external-memory model** ([DFERR22], Theorem 5). Let
`1 ≤ d ≤ M ≤ N d`. For every scale, mask and dropout factors there is a program with at most `13 M`
registers that computes the gradients from the results of the forward pass, with `2 N` further words
of slow memory, between `5 N² d² / M` and `33 N² d² / M` accesses, and at most `96 N² d`
operations. -/
theorem flashBackward_io {N d M : ℕ} (hd : 1 ≤ d) (hdM : d ≤ M) (hM : M ≤ N * d)
    (σ : AttentionScheme N) :
    ∃ (R : Type) (_ : Fintype R) (p : Program (FlashBwdAddr N d) R),
      Fintype.card R ≤ 13 * M ∧ p.ComputesGradients σ (ForwardResults σ) ∧ ∀ s,
        5 * (N ^ 2 * d ^ 2) ≤ p.accesses s * M ∧
        p.accesses s * M ≤ 33 * (N ^ 2 * d ^ 2) ∧ p.flops s ≤ 96 * (N ^ 2 * d) := by
  obtain ⟨⟨hC1, hB1, hBC, hCd, hMC⟩, ⟨-, hTrB⟩, ⟨hlow, hTcC⟩, -⟩ := flash_blocks hd hdM hM
  have hBd : min (M / d) d ≤ d := min_le_right _ _
  set C := M / d
  set B := min C d
  set Tr := (N + B - 1) / B
  set Tc := (N + C - 1) / C
  let τ : Tiling N Tr B := .consecutive N B hB1
  let κ : Tiling N Tc C := .consecutive N C hC1
  refine ⟨BwdReg B C d, inferInstance, flashBackward σ τ κ, ?_,
    flashBackward_computesGradients σ τ κ, fun s => ⟨?_, ?_, ?_⟩⟩
  · rw [BwdReg.card]
    have h1 : B * d ≤ C * d := Nat.mul_le_mul_right _ hBC
    have h2 : B ≤ B * d := Nat.le_mul_of_pos_right _ hd
    have h3 : B * C ≤ C * d := by rw [mul_comm]; exact Nat.mul_le_mul_left _ hBd
    omega
  · rw [flashBackward_accesses]
    have h1 : N * d ≤ Tc * M := by
      calc N * d ≤ Tc * C * d := Nat.mul_le_mul_right _ hlow
        _ = Tc * (C * d) := by ring
        _ ≤ Tc * M := Nat.mul_le_mul_left _ hCd
    calc 5 * (N ^ 2 * d ^ 2) = 5 * (N * d) * (N * d) := by ring
      _ ≤ 5 * (N * d) * (Tc * M) := Nat.mul_le_mul_left _ h1
      _ = (Tc * (N * (5 * d))) * M := by ring
      _ ≤ _ := Nat.mul_le_mul_right _ (le_trans (Nat.mul_le_mul_left _ (Nat.mul_le_mul_left _
          (Nat.le_add_right _ _))) (Nat.le_add_left _ _))
  · rw [flashBackward_accesses]
    have h1 : Tc * M ≤ 4 * (N * d) := by
      calc Tc * M ≤ Tc * (2 * (C * d)) := Nat.mul_le_mul_left _ hMC
        _ = 2 * (Tc * C) * d := by ring
        _ ≤ 2 * (2 * N) * d := by gcongr
        _ = 4 * (N * d) := by ring
    have h2 : N * (5 * d + 2) ≤ 7 * (N * d) := by
      have : N ≤ N * d := Nat.le_mul_of_pos_right _ hd
      nlinarith
    calc _ = 5 * (N * d) * M + (N * (5 * d + 2)) * (Tc * M) := by ring
      _ ≤ 5 * (N * d) * (N * d) + (7 * (N * d)) * (4 * (N * d)) := by gcongr
      _ = _ := by ring
  · refine (flashBackward_flops_le σ τ κ hd hB1 hC1 s).trans ?_
    calc 24 * (Tr * B * (Tc * C) * d) ≤ 24 * ((2 * N) * (2 * N) * d) := by gcongr
      _ = _ := by ring

end NN
end RigorousNN
