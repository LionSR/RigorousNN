/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
import RigorousNN.NN.BlockMatrixIO

/-!
# Standard attention as a program in the external-memory model

Algorithm 0 of Dao et al. as a program for the machine of `RigorousNN.NN.ExternalMemory`: compute
the scores `S = Q Kᵀ` and write them to slow memory, read them to compute the probabilities
`P = softmax S` and write these, read them to compute `O = P V`.

1. **The program** (`standardProgram`): the three phases, block by block.
2. **Correctness** (`standardProgram_computesAttention`).
3. **Costs** (`standardProgram_accesses`) and the theorem (`standardAttention_io`): with a fast
   memory of at most `5 M` words, `d² ≤ M ≤ N d`, the program makes `Θ(N d + N²)` accesses.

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

/-- **Standard attention** (Algorithm 0 of [DFERR22]): the scores `S = Q Kᵀ`, the probabilities
`P = softmax S` and the output `O = P V`, each stored in slow memory. -/
noncomputable def standardProgram (τ : Tiling N Tr B) (κ : Tiling N Tc C) :
    Program (StdAddr N d) (BlockReg B C d) :=
  .seq (outerProgram τ κ .q .k fun p => .extra (.inl p)) <|
  .seq (rowProgram τ κ (fun i j => .extra (.inl (i, j))) none (fun b b' => exp (reg (.p b b')))
    (fun b b' => div (exp (reg (.p b b'))) (reg (.sum b))) fun p => .extra (.inr p)) <|
  mulProgram τ κ (fun i j => .extra (.inr (i, j))) .v fun p => .o p.1 p.2

private lemma inj₁ : (fun p => .extra (.inl p) : Fin N × Fin N → StdAddr N d).Injective :=
  fun _ _ h => by simpa using h

private lemma inj₂ : (fun p => .extra (.inr p) : Fin N × Fin N → StdAddr N d).Injective :=
  fun _ _ h => by simpa using h

private lemma inj₃ : (fun p => .o p.1 p.2 : Fin N × Fin d → StdAddr N d).Injective :=
  fun _ _ h => by simpa [Prod.ext_iff] using h

/-- **The program computes exact attention**, for every division of queries and keys into
blocks. -/
theorem standardProgram_computesAttention (τ : Tiling N Tr B) (κ : Tiling N Tc C) :
    (standardProgram (d := d) τ κ).ComputesAttention := by
  intro s i c
  have h1 := outerProgram_run τ κ inj₁ (x := .q) (y := .k) (by simp) (by simp) s
  set s₁ := (outerProgram τ κ .q .k fun p => .extra (.inl p)).run s
  have h2 := rowProgram_run τ κ (a := fun i j => .extra (.inl (i, j))) (a' := none)
    (e := fun b b' => exp (reg (.p b b')))
    (h := fun b b' => div (exp (reg (.p b b'))) (reg (.sum b)))
    inj₂ (by simp) (by simp) s₁
    (u := fun i j => Real.exp (scoreOf s.slow i j))
    (g := fun i j => Real.exp (scoreOf s.slow i j) / ∑ j', Real.exp (scoreOf s.slow i j'))
    (fun i j r hr _ => by simp only [eval, hr, h1.1 (i, j), scoreOf])
    (fun i j r hr _ hs => by simp only [eval, hs, hr, h1.1 (i, j), scoreOf])
  set s₂ := (rowProgram τ κ _ none _ _ _).run s₁
  have h3 := (mulProgram_run τ κ (a := fun i j => .extra (.inr (i, j))) (y := .v)
    inj₃ (by simp) (by simp) s₂).1 (i, c)
  refine h3.trans ?_
  simp only [h2.1 (i, _), h2.2 (.v _ _) (by simp), h1.2 (.v _ _) (by simp), attentionOut, softAvg,
    Finset.sum_div, div_mul_eq_mul_div]

/-- **The number of accesses of standard attention.** The scores and the probabilities are written
once and read twice and once; the queries are loaded once for every block of keys, the keys and the
values once for every block of queries. -/
theorem standardProgram_accesses (τ : Tiling N Tr B) (κ : Tiling N Tc C)
    (s : MemState (StdAddr N d) (BlockReg B C d)) :
    (standardProgram τ κ).accesses s = N * d + 5 * N ^ 2 + (Tc + 2 * Tr) * (N * d) := by
  rw [standardProgram, accesses, accesses, outerProgram_accesses _ _ _ _ inj₁,
    rowProgram_accesses _ _ _ _ _ _ inj₂, mulProgram_accesses _ _ _ _ inj₃]
  simp only [Option.isSome_none]
  simp
  ring

end Standard

/-- **Standard attention in the external-memory model** ([DFERR22], Theorem 2, first half, for
`d² ≤ M`). Let `1 ≤ d` and `d² ≤ M ≤ N d`. There is a division into blocks for which standard
attention has at most `5 M` registers and makes between `N d + N²` and `11 (N d + N²)` accesses on
every input. It computes exact attention by `standardProgram_computesAttention`. -/
theorem standardAttention_io {N d M : ℕ} (hd : 1 ≤ d) (hdM : d ^ 2 ≤ M) (hM : M ≤ N * d) :
    ∃ (T B : ℕ) (τ : Tiling N T B), Fintype.card (BlockReg B B d) ≤ 5 * M ∧ ∀ s,
      N * d + N ^ 2 ≤ (standardProgram (d := d) τ τ).accesses s ∧
        (standardProgram (d := d) τ τ).accesses s ≤ 11 * (N * d + N ^ 2) := by
  have hdN : d ≤ N := Nat.le_of_mul_le_mul_right (by rw [← sq]; exact hdM.trans hM) hd
  refine ⟨_, d, .consecutive N d hd, ?_, fun s => ?_⟩
  · rw [BlockReg.card]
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
