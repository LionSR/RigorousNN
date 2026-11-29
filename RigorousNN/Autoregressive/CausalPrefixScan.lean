/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
module

public import RigorousNN.Autoregressive.PointerScan

/-!
# A length-independent causal block for every prefix state of a DFA

A token at position i maintains the integer address max(0,i-s). With i
retained as a positional feature, the single ReLU max(2a-i,0) changes the
stride from s to 2s. One causal dot-product softmax head reads the earlier
transition table. The value dimension and every weight are independent of the
length and loop count. No pointer bits or externally supplied round clock are
needed for this particular chain.
-/

@[expose] public section

namespace RigorousNN.Autoregressive.CausalPrefixScan

open PointerScan

@[ext] structure State (n : ℕ) (Q : Type*) where
  address : Fin n → ℝ
  table : Fin n → Q → Q → ℝ

/-- Absolute index of a key inside the causally visible prefix, including
the querying position itself. -/
def visible {n : ℕ} (i : Fin n) (j : Fin (i.val + 1)) : Fin n := ⟨j.val, by omega⟩

/-- The head's actual two-coordinate dot product. Tokens carry their fixed
position and squared position as key features. -/
noncomputable def score {m : ℕ} (a : ℝ) (j : Fin m) : ℝ :=
  ∑ t : Fin 2, ![2 * Real.log 7 * a, -Real.log 7] t *
    ![(j.val : ℝ), (j.val : ℝ)^2] t

/-- Normalized causal attention on one scalar value coordinate. -/
noncomputable def gather {m : ℕ} (a : ℝ) (v : Fin m → ℝ) : ℝ :=
  ∑ j, (Real.exp (score a j) / ∑ k : Fin m, Real.exp (score a k)) * v j

theorem score_at_slot {m : ℕ} (a j : Fin m) :
    score (a.val : ℝ) j = Attention.positionalScores m (Real.log 7) a j := by
  simp [score, Attention.positionalScores, Matrix.mul_apply]

theorem gather_bit {m : ℕ} (a : Fin m) (v : Fin m → Fin 2) :
    gather (a.val : ℝ) (fun j => ((v j).val : ℝ)) =
      Attention.bitRead (fun j => decide (v j = 1)) a := by
  have hv (j : Fin m) : (if decide (v j = 1) then (1 : ℝ) else 0) = (v j).val := by
    have h : v j = 0 ∨ v j = 1 := by omega
    rcases h with h | h <;> simp [h]
  simp only [gather, score_at_slot, Attention.bitRead, Attention.softmax, Matrix.of_apply,
    Matrix.mulVec, dotProduct, hv]

/-- One shared block with its local table retained for transition composition.
The dynamic address is updated by a single additional ReLU. -/
noncomputable def block {n : ℕ} {Q : Type*} [Fintype Q] (x : State n Q)
    (err : Fin n → Q → Q → ℝ) : State n Q :=
  let y (i : Fin n) (s t : Q) := PointerJump.clip (gather (x.address i)
    (fun j : Fin (i.val + 1) => x.table (visible i j) s t) + err i s t)
  ⟨fun i => max (2 * x.address i - i.val) 0,
    fun i s t => ∑ m, max (y i s m + x.table i m t - 1) 0⟩

/-- The site s positions earlier, with saturation at the start token. -/
def earlier {n : ℕ} (s : ℕ) (i : Fin n) : Fin n :=
  ⟨i.val - s, (Nat.sub_le ..).trans_lt i.isLt⟩

noncomputable def pack {n : ℕ} {Q : Type*} [DecidableEq Q] (s : ℕ) (T : Fin n → Q → Q) :
    State n Q where
  address i := (earlier s i).val
  table i q t := (indicator (T i q) t).val

/-- Fixed ReLU weights, independent of position, sequence length and stride. -/
theorem double_address (i s : ℕ) :
    max (2 * ((i-s : ℕ) : ℝ) - i) 0 = ((i - 2*s : ℕ) : ℝ) := by
  by_cases h : 2*s ≤ i
  · have hsi : s ≤ i := by omega
    have hh : (i : ℝ) ≤ 2 * ((i - s : ℕ) : ℝ) := by
      exact_mod_cast (show i ≤ 2 * (i-s) by omega)
    rw [max_eq_left (sub_nonneg.mpr hh), Nat.cast_sub hsi, Nat.cast_sub h, Nat.cast_mul]
    push_cast
    ring
  · rw [show i - 2*s = 0 by omega, Nat.cast_zero, max_eq_right]
    apply sub_nonpos.mpr
    exact_mod_cast (show 2 * (i-s) ≤ i by omega)

/-- On represented tables the block composes adjacent segments. All q²
channels share exactly one causal normalizing denominator per position. -/
theorem block_doubles {n : ℕ} {Q : Type*} [Fintype Q] [DecidableEq Q] (s : ℕ)
    (T : Fin n → Q → Q) (err : Fin n → Q → Q → ℝ) (herr : ∀ i q t, |err i q t| ≤ 1 / 12) :
    block (pack s T) err = pack (2*s) (fun i => T i ∘ T (earlier s i)) := by
  have hg (i : Fin n) (q t : Q) :
      PointerJump.clip (gather (((earlier s i).val : ℝ))
        (fun j : Fin (i.val + 1) => ((indicator (T (visible i j) q) t).val : ℝ)) +
          err i q t) = (indicator (T (earlier s i) q) t).val := by
    let a : Fin (i.val + 1) := ⟨i.val-s, by omega⟩
    change PointerJump.clip (gather (a.val : ℝ) _ + _) = _
    rw [gather_bit a]
    exact PointerJump.clip_corrects_noise _ _ _ (herr i q t)
  apply State.ext
  · funext i
    exact double_address _ _
  · funext i q t
    simp only [block, pack]
    simp_rw [hg]
    exact table_compose (T (earlier s i)) (T i) q t

noncomputable def run {n : ℕ} {Q : Type*} [Fintype Q] (x : State n Q)
    (err : ℕ → Fin n → Q → Q → ℝ) : ℕ → State n Q
  | 0 => x
  | r + 1 => block (run x err r) (err r)

theorem earlier_eq_iterate {n : ℕ} (s : ℕ) (i : Fin (n + 1)) :
    earlier s i = previous^[s] i := by
  induction s with
  | zero => simp [earlier]
  | succ s ih =>
    rw [Function.iterate_succ_apply', ← ih]
    apply Fin.ext
    change i.val-(s+1) = i.val-s-1
    omega

/-- After r applications of exactly the same block, every site has the entire
transition on the preceding 2^r letters, padded with sentinel identities. -/
theorem run_segments {n : ℕ} {Q : Type*} [Fintype Q] [DecidableEq Q]
    (T : Fin (n + 1) → Q → Q) (err : ℕ → Fin (n + 1) → Q → Q → ℝ)
    (herr : ∀ r i q t, |err r i q t| ≤ 1 / 12) (r : ℕ) :
    run (pack 1 T) err r = pack (2^r) (pathTransition previous T (2^r)) := by
  induction r with
  | zero => simp [run, pathTransition]
  | succ r ih =>
    rw [run, ih, block_doubles _ _ _ (herr r), pow_succ', Nat.two_mul]
    congr 1
    funext i
    rw [earlier_eq_iterate, pathTransition_add]

/-- Exact simultaneous simulation of all prefixes of all lengths. The same
block works for every input word, every start state and every admissible
perturbation. Input letters are supplied as their finite transition tables. -/
theorem all_dfa_prefixes {α Q : Type*} [Fintype Q] [DecidableEq Q] (M : DFA α Q) (w : List α)
    (err : ℕ → Fin (w.length + 1) → Q → Q → ℝ) (herr : ∀ r i q t, |err r i q t| ≤ 1 / 12)
    (i : Fin (w.length + 1)) (q t : Q) :
    (run (pack 1 (wordTables M w)) err (Nat.clog 2 w.length)).table i q t =
      if M.evalFrom q (w.take i.val) = t then 1 else 0 := by
  rw [run_segments _ _ herr]
  have hi := (Nat.le_of_lt_succ i.isLt).trans (Nat.le_pow_clog (by decide : 1 < 2) w.length)
  simp only [pack, pathTransition_prefix M w _ i hi q, indicator]
  split <;> simp

/-- Before multiplication by the common gain, every logit is an integer of
magnitude at most n² on n+1 positions. The address update uses only integers. -/
theorem integer_logit_bound {n : ℕ} (i : Fin (n + 1)) (s : ℕ) (j : Fin (i.val + 1)) :
    |2 * ((earlier s i).val : ℤ) * j.val - (j.val : ℤ)^2| ≤ (n : ℤ)^2 := by
  have ha : (earlier s i).val ≤ n := Nat.le_of_lt_succ (earlier s i).isLt
  have hj : j.val ≤ n := (Nat.le_of_lt_succ j.isLt).trans (Nat.le_of_lt_succ i.isLt)
  have ha2 : ((earlier s i).val : ℤ)^2 ≤ (n : ℤ)^2 := by exact_mod_cast Nat.pow_le_pow_left ha 2
  have hj2 : (j.val : ℤ)^2 ≤ (n : ℤ)^2 := by exact_mod_cast Nat.pow_le_pow_left hj 2
  rw [abs_le]
  constructor
  · linarith [show 0 ≤ 2 * ((earlier s i).val : ℤ) * j.val by positivity]
  · nlinarith [sq_nonneg (((earlier s i).val : ℤ) - j.val)]

/-- Exact channel and gate counts for the vector-valued head, clipping each
table coordinate, composing the two tables, and advancing the address. -/
theorem block_dimensions (Q : Type*) [Fintype Q] :
    Fintype.card (Q × Q) = Fintype.card Q ^ 2 ∧
    Fintype.card ((Q × Q) × Fin 2) + Fintype.card (Q × Q × Q) + 1 =
      2 * Fintype.card Q ^ 2 + Fintype.card Q ^ 3 + 1 := by
  simp [pow_succ]
  ring

end RigorousNN.Autoregressive.CausalPrefixScan
