/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
import RigorousNN.Autoregressive.CausalHeadWidth
import RigorousNN.Autoregressive.UniformRetrieval

/-!
# Reading a designated prefix bit with one standard causal softmax head

The address is a function of the query position. Address zero reads a zero
beginning-of-sequence token, and address `j+1` reads prefix bit `j`. The two
key coordinates are the integer position and its negative square. A single
gain `log 7` and two fixed ReLU hinges recover the bit at all lengths.
-/

namespace RigorousNN.Autoregressive

/-- Read the BOS bit at address zero and the corresponding past bit at a successor. -/
def addressedBit {k : ℕ} (pref : Fin k → Fin 2) (a : Fin (k + 1)) : Fin 2 :=
  Fin.cases 0 pref a

@[simp] theorem addressedBit_zero {k : ℕ} (pref : Fin k → Fin 2) : addressedBit pref 0 = 0 := rfl

@[simp] theorem addressedBit_succ {k : ℕ} (pref : Fin k → Fin 2) (j : Fin k) :
    addressedBit pref j.succ = pref j := Fin.cases_succ j

/-- A two-coordinate standard head for any causal address schedule. Its
positional gain is shared across sequence lengths. -/
noncomputable def sparseAddressHead {n : ℕ} (addr : (i : Fin n) → Fin (i.val + 1)) :
    SoftmaxHeadTable n 2 where
  query i := ![2 * Real.log 7 * ((addr i).val : ℝ), Real.log 7]
  keyBOS := 0
  keyTok j _ := ![(j.val : ℝ) + 1, -((j.val : ℝ) + 1) ^ 2]
  valBOS := 0
  valTok _ b := (b.val : ℝ)

private theorem castBit_if (b : Fin 2) : (if decide (b = 1) then (1 : ℝ) else 0) = b.val := by
  fin_cases b <;> norm_num

/-- Exact identification of the causal BOS-plus-prefix average with the
parabolic softmax kernel on the visible positions. -/
theorem sparseAddressHead_eval_eq {n : ℕ} (addr : (i : Fin n) → Fin (i.val + 1))
    (i : Fin n) (pref : Fin i → Fin 2) :
    (sparseAddressHead addr).eval i pref =
      Attention.bitRead (fun j => decide (addressedBit pref j = 1)) (addr i) := by
  let head := sparseAddressHead addr
  let score := Attention.positionalScores (i.val + 1) (Real.log 7) (addr i)
  have hb : head.attnScoreBOS i = score 0 := by
    simp [head, sparseAddressHead, SoftmaxHeadTable.attnScoreBOS, score,
      Attention.positionalScores, Matrix.mul_apply, Fin.sum_univ_two]
  have ht (j : Fin i) : head.attnScoreTok i ⟨j.val, j.isLt.trans i.isLt⟩ (pref j) =
      score j.succ := by
    simp [head, sparseAddressHead, SoftmaxHeadTable.attnScoreTok, score,
      Attention.positionalScores, Matrix.mul_apply, Fin.sum_univ_two]
  let e (j : Fin (i.val + 1)) := Real.exp (score j)
  let val (j : Fin (i.val + 1)) := ((addressedBit pref j).val : ℝ)
  change head.eval i pref = _
  calc
    _ = (∑ j, e j * val j) / (∑ j, e j) := by
      simp only [SoftmaxHeadTable.eval_eq, hb, ht, Fin.sum_univ_succ, e, val,
        addressedBit_zero, addressedBit_succ, Fin.val_zero, Nat.cast_zero, mul_zero, zero_add]
      simp [head, sparseAddressHead]
    _ = ∑ j, e j / (∑ l, e l) * val j := by
      rw [Finset.sum_div]
      exact Finset.sum_congr rfl fun j _ => by ring
    _ = _ := by
      simp only [Attention.bitRead, Matrix.mulVec, dotProduct, Attention.softmax, Matrix.of_apply,
        castBit_if, e, val, score]

/-- The standard causal head returns a real number within one quarter of the
designated bit, uniformly over the address schedule, prefix and length. -/
theorem sparseAddressHead_eval_abs_le {n : ℕ} (addr : (i : Fin n) → Fin (i.val + 1))
    (i : Fin n) (pref : Fin i → Fin 2) :
    |(sparseAddressHead addr).eval i pref - ((addressedBit pref (addr i)).val : ℝ)| ≤ 1 / 4 := by
  rw [sparseAddressHead_eval_eq]
  let x (j : Fin (i.val + 1)) := decide (addressedBit pref j = 1)
  have h₁ := Attention.bitRead_margin x (addr i)
  have h₂ := Attention.bitRead_mem_unit_interval x (addr i)
  have hm : 0 ≤ Attention.bitRead x (addr i) ∧ Attention.bitRead x (addr i) ≤ 1 := h₂
  change |Attention.bitRead x (addr i) - _| ≤ _
  have hb : addressedBit pref (addr i) = 0 ∨ addressedBit pref (addr i) = 1 := by omega
  rcases hb with h | h
  · have hh := h₁.2 (by simp [x, h])
    rw [h]
    simp only [Fin.val_zero, Nat.cast_zero, sub_zero, abs_of_nonneg hm.1]
    exact hh
  · have hh := h₁.1 (by simp [x, h])
    rw [h, abs_le]
    simp only [Fin.val_one, Nat.cast_one]
    constructor <;> linarith [hm.2]

/-- The same two-ReLU readout recovers the exact bit for every causal head of
this form, including a BOS read and the empty prefix. -/
theorem sparseAddressHead_clip {n : ℕ} (addr : (i : Fin n) → Fin (i.val + 1))
    (i : Fin n) (pref : Fin i → Fin 2) :
    bitRamp ((sparseAddressHead addr).eval i pref) = ((addressedBit pref (addr i)).val : ℝ) := by
  rw [sparseAddressHead_eval_eq, Attention.bitRead_relu_exact]
  exact castBit_if _

private theorem scalar_median {m : ℕ} (key : Fin (2 * m + 1) → ℝ) :
    ∃ a, ∀ q : ℝ, ∃ f : Fin (m + 1) ↪ Fin (2 * m + 1),
      ∀ j, q * key a ≤ q * key (f j) := by
  let mid : Fin (2 * m + 1) := ⟨m, by omega⟩
  let lo : Fin (m + 1) ↪ Fin (2 * m + 1) :=
    ⟨fun j => ⟨j.val, by omega⟩,
      fun _ _ he => Fin.ext (congrArg (fun k : Fin (2 * m + 1) => k.val) he)⟩
  let hi : Fin (m + 1) ↪ Fin (2 * m + 1) :=
    ⟨fun j => ⟨m + j.val, by omega⟩, fun _ _ he =>
      Fin.ext (Nat.add_left_cancel (congrArg (fun k : Fin (2 * m + 1) => k.val) he))⟩
  let perm := Tuple.sort key
  have hmono : Monotone (key ∘ perm) := Tuple.monotone_sort key
  refine ⟨perm mid, fun q => ?_⟩
  by_cases h : 0 ≤ q
  · refine ⟨hi.trans perm.toEmbedding, fun j => ?_⟩
    exact mul_le_mul_of_nonneg_left (hmono (show mid ≤ hi j from Nat.le_add_right _ _)) h
  · refine ⟨lo.trans perm.toEmbedding, fun j => ?_⟩
    exact mul_le_mul_of_nonpos_left (hmono (show lo j ≤ mid from Nat.le_of_lt_succ j.isLt))
      (le_of_not_ge h)

/-- For `2m+1` distinct past positions and one later query for each, a
one-coordinate head with positional keys cannot directly read every requested
bit with high mass. At some requested singleton its raw read is strictly
below `1/(m+1)`. Keys are bit-independent, values are the input bits, and
BOS has value zero. Other tokens may also be visible. -/
theorem scalar_address_median_obstruction {n m : ℕ} (head : SoftmaxHeadTable n 1)
    (pos query : Fin (2 * m + 1) ↪ Fin n) (hvisible : ∀ a b, pos b < query a)
    (hkeys : ∀ j b, head.keyTok j b 0 = head.keyTok j 0 0)
    (hbos : head.valBOS = 0) (hval : ∀ j b, head.valTok j b = (b.val : ℝ)) :
    ∃ a, head.eval (query a) (Attention.singletonPrefix (query a) (pos a)) < 1 / ((m : ℝ) + 1) := by
  let key (a : Fin (2 * m + 1)) := head.keyTok (pos a) 0 0
  obtain ⟨a, hmedian⟩ := scalar_median key
  let i := query a
  let q := head.query i 0
  obtain ⟨rivals, hrivals⟩ := hmedian q
  let t (c : Fin (2 * m + 1)) : Fin i := ⟨(pos c).val, hvisible a c⟩
  have htinj : Function.Injective t := fun x y he =>
    pos.injective (Fin.ext (congrArg (fun j : Fin i => j.val) he))
  let pref := Attention.singletonPrefix i (pos a)
  let w (j : Fin i) := Real.exp (head.attnScoreTok i ⟨j.val, j.isLt.trans i.isLt⟩ (pref j))
  have ht (c : Fin (2 * m + 1)) : w (t c) = Real.exp (q * key c) := by
    simp [w, t, SoftmaxHeadTable.attnScoreTok, hkeys, q, key]
  have hle (j : Fin (m + 1)) : w (t a) ≤ w (t (rivals j)) := by
    simpa only [ht] using Real.exp_le_exp.mpr (hrivals j)
  have hsum : (∑ _j : Fin (m + 1), w (t a)) ≤ ∑ j, w j :=
    Finset.sum_le_sum_of_injOn (fun j => t (rivals j)) (htinj.comp rivals.injective).injOn
      (Finset.subset_univ _) (fun j _ => hle j) (fun j _ _ => (Real.exp_pos _).le)
  simp only [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul,
    Nat.cast_add, Nat.cast_one] at hsum
  have hnum : (∑ j : Fin i, w j * head.valTok ⟨j.val, j.isLt.trans i.isLt⟩ (pref j)) =
      w (t a) := by
    rw [Finset.sum_eq_single (t a)]
    · simp [hval, pref, Attention.singletonPrefix, t]
    · intro j _ hj
      have hv : j.val ≠ (pos a).val := fun he => hj (Fin.ext he)
      simp [hval, pref, Attention.singletonPrefix, hv]
    · simp
  refine ⟨a, ?_⟩
  rw [SoftmaxHeadTable.eval_eq]
  change (Real.exp (head.attnScoreBOS i) * head.valBOS +
    ∑ j : Fin i, w j * head.valTok ⟨j.val, j.isLt.trans i.isLt⟩ (pref j)) /
    (Real.exp (head.attnScoreBOS i) + ∑ j, w j) < 1 / ((m : ℝ) + 1)
  rw [hnum, hbos, mul_zero, zero_add,
    div_lt_div_iff₀ (head.denom_pos i pref) (by positivity : 0 < (m : ℝ) + 1)]
  linarith [Real.exp_pos (head.attnScoreBOS i)]

/-- Three requested singleton addresses already separate the one-coordinate
raw read from the two-coordinate head. All three addresses must be visible
at all three queries. -/
theorem scalar_address_three_obstruction {n : ℕ} (head : SoftmaxHeadTable n 1)
    (pos query : Fin 3 ↪ Fin n) (hvisible : ∀ a b, pos b < query a)
    (hkeys : ∀ j b, head.keyTok j b 0 = head.keyTok j 0 0)
    (hbos : head.valBOS = 0) (hval : ∀ j b, head.valTok j b = (b.val : ℝ)) :
    ∃ a, head.eval (query a) (Attention.singletonPrefix (query a) (pos a)) < 1 / 2 := by
  simpa only [Nat.cast_one, one_add_one_eq_two] using
    scalar_address_median_obstruction (m := 1) head pos query hvisible hkeys hbos hval

end RigorousNN.Autoregressive
