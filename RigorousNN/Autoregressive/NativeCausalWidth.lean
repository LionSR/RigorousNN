/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/

import RigorousNN.Autoregressive.CausalApproximationGap
import RigorousNN.NN.Attention

/-!
# Exact causal width for the native masked attention head

Use one-hot positional inputs, with the reference at position zero.
Every native query and key projection then selects one column of its matrix.
The entire causal head, including its denominator, gives the rank problem
for visible reference log odds.
-/

namespace RigorousNN.Autoregressive.CausalDiagonal
open Finset Matrix
open scoped BigOperators Matrix

/-- A reference followed by all ordinary positions visible to row i. -/
def visibleSlot {n : ℕ} (i : Fin n) : Visible i ↪ Fin (n + 1) where
  toFun
    | none => 0
    | some j => (site i j).succ
  inj' := by
    rintro (_ | a) (_ | b) h
    · rfl
    · exact (Fin.succ_ne_zero _ h.symm).elim
    · exact (Fin.succ_ne_zero _ h).elim
    · change (site i a).succ = (site i b).succ at h
      have he : site i a = site i b := Fin.succ_inj.mp h
      exact congrArg some (Fin.ext (congrArg (fun x : Fin n => x.val) he))

theorem visibleSlot_mask {n : ℕ} (i : Fin n) :
    univ.map (visibleSlot i) = NN.causalMask (n + 1) i.succ := by
  ext t
  rw [mem_map, NN.mem_causalMask]
  constructor
  · rintro ⟨(_ | j), _, rfl⟩
    · exact Fin.zero_le _
    · exact Fin.succ_le_succ_iff.mpr (site_le ..)
  · intro h
    refine Fin.cases (motive := fun t => t ≤ i.succ → ∃ a ∈ (univ : Finset (Visible i)),
      visibleSlot i a = t) (fun _ => ⟨none, mem_univ _, rfl⟩) ?_ t h
    intro j hj
    exact ⟨some ⟨j.val, Nat.lt_succ_of_le (Fin.succ_le_succ_iff.mp hj)⟩, mem_univ _, rfl⟩

/-- Positional input used by a learned projection table. -/
def positionBasis {m : ℕ} (t : Fin m) : Fin m → ℝ := fun j => if j = t then 1 else 0

private theorem native_score {n d v : ℕ} (h : NN.AttentionHead n d v) (s t : Fin n) :
    h.score (positionBasis s) (positionBasis t) = ∑ b, h.WQ b s * h.WK b t := by
  simp [NN.AttentionHead.score, positionBasis, mul_ite]

/-- Each visible entry is exactly the native mask-normalized probability on
the reference and the ordinary prefix, with the same projections in every row. -/
theorem native_weight_eq {n d v : ℕ} (h : NN.AttentionHead (n + 1) d v)
    (i : Fin n) (j : Visible i) :
    h.weight (NN.causalMask (n + 1)) positionBasis i.succ (visibleSlot i j) =
      learnedRows (fun s b => h.WQ b s.succ) (fun t b => h.WK b t.succ)
        (fun b => h.WK b 0) i j := by
  have hs (u : Visible i) : h.score (positionBasis i.succ) (positionBasis (visibleSlot i u)) =
      (fun b => h.WQ b i.succ) ⬝ᵥ (u.elim (fun b => h.WK b 0)
        fun j b => h.WK b (site i j).succ) := by
    rw [native_score]
    cases u <;> rfl
  simp only [NN.AttentionHead.weight, ← visibleSlot_mask, sum_map,
    learnedRows, probabilities]
  rw [hs j]
  congr 1
  apply Finset.sum_congr rfl
  intro u _
  exact congrArg Real.exp (hs u)

/-- A native attention head with independently chosen positional Q/K matrices,
a reference key and a scalar value table. The same projections serve every row. -/
def positionalHead {n d : ℕ} (Q K : Matrix (Fin n) (Fin d) ℝ)
    (r : Fin d → ℝ) (v : Fin (n + 1) → ℝ) : NN.AttentionHead (n + 1) d 1 :=
  ⟨fun c => Fin.cases 0 (fun i => Q i c),
   fun c => Fin.cases (r c) (fun i => K i c), fun _ => v⟩

theorem positionalHead_weight {n d : ℕ} (Q K : Matrix (Fin n) (Fin d) ℝ)
    (r : Fin d → ℝ) (v : Fin (n + 1) → ℝ) (i : Fin n) (j : Visible i) :
    (positionalHead Q K r v).weight (NN.causalMask (n + 1)) positionBasis i.succ
      (visibleSlot i j) = learnedRows Q K r i j :=
  native_weight_eq _ i j

/-- The native forward pass reads the actual scalar values against precisely
the probability row used by the width and precision theorems. -/
theorem positionalHead_attend {n d : ℕ} (Q K : Matrix (Fin n) (Fin d) ℝ)
    (r : Fin d → ℝ) (v : Fin (n + 1) → ℝ) (i : Fin n) :
    (positionalHead Q K r v).attend (NN.causalMask (n + 1)) positionBasis i.succ 0 =
      readProb (learnedRows Q K r i) (fun j => v (visibleSlot i j)) := by
  let h := positionalHead Q K r v
  let f (t : Fin (n + 1)) := h.weight (NN.causalMask (n + 1)) positionBasis i.succ t *
    h.value (positionBasis t) 0
  change (∑ t ∈ NN.causalMask (n + 1) i.succ, f t) = _
  rw [← visibleSlot_mask, sum_map]
  apply Finset.sum_congr rfl
  intro j _
  dsimp only [f, h]
  rw [positionalHead_weight]
  simp [NN.AttentionHead.value, positionalHead, positionBasis, mul_ite]

/-- On one-hot positions the native causal softmax head realizes the current-site
probability bonus exactly iff its key dimension is at least the number of sites. -/
theorem native_exact_causal_width {n d : ℕ} {A : ℝ} (hA : A ≠ 0) :
    (∃ h : NN.AttentionHead (n + 1) d 1, ∀ (i : Fin n) (j : Visible i),
      h.weight (NN.causalMask (n + 1)) positionBasis i.succ (visibleSlot i j) =
        causalRows (selfBias n A) i j) ↔ n ≤ d := by
  rw [← exact_causal_width hA]
  constructor
  · rintro ⟨h, ht⟩
    refine ⟨_, _, _, fun i => funext fun j => (native_weight_eq h i j).symm.trans (ht i j)⟩
  · rintro ⟨Q, K, r, hf⟩
    exact ⟨positionalHead Q K r 0, fun i j =>
      (positionalHead_weight Q K r 0 i j).trans (congrFun (hf i) j)⟩

end RigorousNN.Autoregressive.CausalDiagonal
