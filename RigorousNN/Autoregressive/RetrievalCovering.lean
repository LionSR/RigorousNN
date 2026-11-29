/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
module

public import Mathlib.Analysis.SpecialFunctions.Log.Basic
public import RigorousNN.Autoregressive.RetrievalMemory

/-!
# Finite-block achievability for retrieval with errors

A memory state indexes a table of approximate answers. To find a table of `m`
rows covering the entire binary cube, count the tables that miss each possible
prefix. This first-moment proof is finite and gives an explicit sufficient state
count. The encoder for the chosen table may inspect the entire prefix.
-/

@[expose] public section

namespace RigorousNN.Autoregressive.Retrieval

open Finset
open scoped BigOperators

/-- Binary words with at most `r` incorrect answers when decoded as `x`. -/
def hammingBall {n : ℕ} (x : Fin n → Bool) (r : ℕ) : Finset (Fin n → Bool) :=
  univ.filter fun y => (errorMask y x).card ≤ r

private lemma errorMask_comm {n : ℕ} (x y : Fin n → Bool) : errorMask x y = errorMask y x := by
  ext i
  simp [errorMask, ne_comm]

/-- Every binary Hamming ball of radius `r` has the same binomial volume. -/
theorem hammingBall_card {n : ℕ} (x : Fin n → Bool) (r : ℕ) :
    (hammingBall x r).card = ballVolume n r := by
  classical
  let masks := univ.filter fun s : Finset (Fin n) => s.card ≤ r
  have hword : (hammingBall x r).card = masks.card := by
    apply card_bij (fun y _ => errorMask y x)
    · intro y hy
      simpa [masks, hammingBall] using hy
    · intro y _ z _ he
      exact eq_of_errorMask_eq he
    · intro s hs
      let y (i : Fin n) := if i ∈ s then !(x i) else x i
      have hmask : errorMask y x = s := by
        ext i
        by_cases hi : i ∈ s <;> simp [errorMask, y, hi]
      refine ⟨y, ?_, hmask⟩
      simpa [hammingBall, hmask, masks] using hs
  let separate : masks ≃ (k : Fin (r + 1)) × {s : Finset (Fin n) // s.card = k.val} :=
    { toFun := fun s =>
        ⟨⟨s.val.card, Nat.lt_succ_of_le (mem_filter.mp s.property).2⟩, s.val, rfl⟩
      invFun := fun s => ⟨s.2.val, mem_filter.mpr ⟨mem_univ _,
        s.2.property.trans_le (Nat.le_of_lt_succ s.1.isLt)⟩⟩
      left_inv := fun _ => rfl
      right_inv := by
        rintro ⟨⟨k, hk⟩, s, hs⟩
        change s.card = k at hs
        subst k
        rfl }
  rw [hword, ← Fintype.card_coe, Fintype.card_congr separate]
  simp [ballVolume, Fintype.card_sigma]

/-- A finite first-moment covering bound. Write `N = 2^n` and `V = ballVolume n r`.
If `N (N-V)^m < N^m`, then `m` possible states suffice to answer every binary
prefix with at most `r` erroneous index answers. -/
theorem exists_approximate_memory {n r m : ℕ}
    (h : 2 ^ n * (2 ^ n - ballVolume n r) ^ m < (2 ^ n) ^ m) :
    ∃ (encode : (Fin n → Bool) → Fin m) (answer : Fin m → Fin n → Bool),
      ∀ x, (errorMask x (answer (encode x))).card ≤ r := by
  classical
  let bad (x : Fin n → Bool) :=
    Fintype.piFinset fun _ : Fin m => univ \ hammingBall x r
  have hbad (x : Fin n → Bool) : (bad x).card = (2 ^ n - ballVolume n r) ^ m := by
    simp [bad, card_sdiff_of_subset (subset_univ _), hammingBall_card]
  have hcount : (univ.biUnion bad).card < (univ : Finset (Fin m → Fin n → Bool)).card := by
    apply lt_of_le_of_lt card_biUnion_le
    simpa [hbad] using h
  obtain ⟨book, _, hab⟩ := exists_mem_notMem_of_card_lt_card hcount
  have hnear (x : Fin n → Bool) : ∃ i, (errorMask x (book i)).card ≤ r := by
    by_contra! hfar
    apply hab
    refine mem_biUnion.mpr ⟨x, mem_univ _, Fintype.mem_piFinset.mpr fun i => ?_⟩
    simp [hammingBall, errorMask_comm (book i) x, hfar i]
  exact ⟨fun x => (hnear x).choose, book, fun x => (hnear x).choose_spec⟩

/-- A logarithmic factor in the number of states suffices over the volume
lower bound. With `N = 2^n` and `V = ballVolume n r`, any integer `m` satisfying
`m > (N/V) * log N` works. -/
theorem exists_approximate_memory_of_log_bound {n r m : ℕ}
    (h : (2 : ℝ) ^ n * (n * Real.log 2) < m * (ballVolume n r : ℝ)) :
    ∃ (encode : (Fin n → Bool) → Fin m) (answer : Fin m → Fin n → Bool),
      ∀ x, (errorMask x (answer (encode x))).card ≤ r := by
  let N := (2 : ℝ) ^ n
  let V := (ballVolume n r : ℝ)
  have hN : 0 < N := by dsimp [N]; positivity
  have hvol : ballVolume n r ≤ 2^n := by
    rw [← hammingBall_card (fun _ : Fin n => false)]
    simpa using card_le_univ (hammingBall (fun _ : Fin n => false) r)
  have hV : V ≤ N := by dsimp [V, N]; exact_mod_cast hvol
  have hbase : (N - V) / N ≤ Real.exp (-V / N) := by
    have hlin : (N - V) / N = (-V / N) + 1 := by field_simp; ring
    rw [hlin]
    exact Real.add_one_le_exp _
  have hpow : ((N - V) / N)^m ≤ Real.exp (m * (-V / N)) := by
    rw [Real.exp_nat_mul]
    exact pow_le_pow_left₀ (div_nonneg (sub_nonneg.mpr hV) hN.le) hbase _
  have hbudget : (n : ℝ) * Real.log 2 < m * V / N :=
    (lt_div_iff₀ hN).mpr (by simpa [N, V, mul_comm] using h)
  have hsmall : ((N - V) / N)^m < 1 / N := by
    calc _ ≤ _ := hpow
         _ < Real.exp (-(n * Real.log 2)) := Real.exp_lt_exp.mpr (by
           rw [neg_div, mul_neg, ← mul_div_assoc]; exact neg_lt_neg hbudget)
         _ = _ := by
           simp [N, Real.exp_neg, Real.exp_nat_mul, Real.exp_log (by norm_num : (0 : ℝ) < 2)]
  rw [div_pow, div_lt_div_iff₀ (pow_pos hN m) hN, one_mul, mul_comm] at hsmall
  apply exists_approximate_memory
  dsimp [V, N] at hsmall
  have hsub := Nat.cast_sub (R := ℝ) hvol
  push_cast at hsub
  rw [← hsub] at hsmall
  exact_mod_cast hsmall

end RigorousNN.Autoregressive.Retrieval
