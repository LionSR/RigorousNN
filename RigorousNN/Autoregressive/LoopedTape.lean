/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
module

public import RigorousNN.Autoregressive.LoopedKernel
public import RigorousNN.Autoregressive.GridTransformer

/-!
# One tied attention head updates every cell of a finite tape

The head shares its two-dimensional query and key across all symbol channels.
Values carry a periodic three-color code. In a radius-one neighborhood each
color occurs at most once, so one vector-valued softmax average reads all three
cells. Two ReLU stages restore their symbols and implement the local rule. Only
the resulting real-valued register is fed back; reachable registers are exact
binary encodings.
-/

@[expose] public section

namespace RigorousNN.Autoregressive.LoopedTape

/-- A cyclic three-color positional feature. -/
def color (x : ℤ) : Fin 3 := ⟨(x % 3).toNat, by omega⟩

private theorem color_shift (x d : ℤ) : color (((color x).val : ℤ) + d) = color (x + d) := by
  apply Fin.ext
  simp only [color]
  omega

private theorem near_iff {i j : ℕ} :
    Nat.dist i j ≤ 1 ↔ -1 ≤ (j : ℤ) - i ∧ (j : ℤ) - i ≤ 1 := by
  rcases le_total i j with h | h
  · rw [Nat.dist_eq_sub_of_le h]
    omega
  · rw [Nat.dist_eq_sub_of_le_right h]
    omega

private theorem near_unique {i j : ℕ} {x : ℤ} (hj : Nat.dist i j ≤ 1)
    (hx : -1 ≤ x - i ∧ x - i ≤ 1) (hc : color j = color x) : (j : ℤ) = x := by
  have h := near_iff.mp hj
  have he := congrArg Fin.val hc
  simp only [color] at he
  omega

/-- Finite tape sampling with a blank exterior. -/
def sample {A : Type*} {w : ℕ} (blank : A) (s : Fin w → A) (x : ℤ) : A :=
  if h : 0 ≤ x ∧ x < (w : ℤ) then s ⟨x.toNat, by omega⟩ else blank

@[simp] theorem sample_slot {A : Type*} {w : ℕ} (blank : A) (s : Fin w → A) (j : Fin w) :
    sample blank s (j.val : ℤ) = s j := by simp [sample, j.isLt]

private theorem sample_eq_nonblank {A : Type*} {w : ℕ} (blank : A) (s : Fin w → A)
    (x : ℤ) {a : A} (ha : a ≠ blank) :
    sample blank s x = a ↔ ∃ j : Fin w, (j.val : ℤ) = x ∧ s j = a := by
  constructor
  · intro hx
    unfold sample at hx
    split at hx
    · rename_i h
      exact ⟨⟨x.toNat, by omega⟩, Int.toNat_of_nonneg h.1, hx⟩
    · exact (ha hx.symm).elim
  · rintro ⟨j, rfl, h⟩
    simpa using h

/-- Local-rule update on a bounded interval with blank padding. -/
def localStep {A : Type*} {w : ℕ} (rule : A → A → A → A) (blank : A)
    (s : Fin w → A) (i : Fin w) : A :=
  rule (sample blank s ((i.val : ℤ) - 1)) (s i) (sample blank s ((i.val : ℤ) + 1))

/-- Each site stores `3|A|` real coordinates. A blank is represented by zero.
The fixed positional color is supplied anew at each repeat. -/
abbrev Registers (w : ℕ) (A : Type*) := Fin w → Fin 3 → A → ℝ

def encode {A : Type*} [DecidableEq A] {w : ℕ} (blank : A) (s : Fin w → A) : Registers w A :=
  fun i c a => if color i.val = c ∧ s i = a ∧ a ≠ blank then 1 else 0

/-- Sufficient read bounds for the local update, shared by the ordinary softmax
and its rounded implementation. -/
structure NeighborReader (w : ℕ) where
  avg : Fin w → (Fin w → ℝ) → ℝ
  hit : ∀ (i j : Fin w) (v : Fin w → ℝ), (∀ k, 0 ≤ v k) →
    Nat.dist i.val j.val ≤ 1 → v j = 1 → 3 / 32 ≤ avg i v
  miss : ∀ (i : Fin w) (v : Fin w → ℝ), (∀ k, v k ≤ 1) →
    (∀ j : Fin w, Nat.dist i.val j.val ≤ 1 → v j = 0) → avg i v ≤ 1 / 147

/-- Ordinary full-attention realization, with a single score matrix shared by
all value channels. -/
noncomputable def gaussian (w : ℕ) : NeighborReader w where
  avg := read
  hit := read_near_lower
  miss := read_far_upper

private theorem restore_interval (x : ℝ) : 0 ≤ restore x ∧ restore x ≤ 1 := by
  unfold restore bitRamp
  rcases le_total (16*x-1/4-1/4) 0 with h | h
  · rw [max_eq_right h, max_eq_right (by linarith : 16*x-1/4-3/4 ≤ 0)]
    norm_num
  · rw [max_eq_left h]
    rcases le_total (16*x-1/4-3/4) 0 with hh | hh
    · rw [max_eq_right hh]
      constructor <;> linarith
    · rw [max_eq_left hh]
      constructor <;> linarith

/-- Decode one symbol coordinate of the color bank. The blank coordinate is
one minus the sum of all nonblank coordinates, so missing neighbors read blank. -/
noncomputable def symbolBit {A : Type*} [Fintype A] [DecidableEq A] (blank : A)
    (raw : Fin 3 → A → ℝ) (c : Fin 3) (a : A) : ℝ :=
  if a = blank then 1 - ∑ b ∈ Finset.univ.erase blank, restore (raw c b)
  else restore (raw c a)

private theorem symbolBit_le {A : Type*} [Fintype A] [DecidableEq A] (blank : A)
    (raw : Fin 3 → A → ℝ) (c : Fin 3) (a : A) : symbolBit blank raw c a ≤ 1 := by
  unfold symbolBit
  split
  · exact sub_le_self _ (Finset.sum_nonneg (fun b _ => (restore_interval _).1))
  · exact (restore_interval _).2

/-- The input phase is a three-dimensional, fixed positional one-hot. At each
output color a single hidden gate selects an active phase and transition triple. -/
noncomputable def pointwise {A : Type*} [Fintype A] [DecidableEq A]
    (rule : A → A → A → A) (blank : A) (phase : Fin 3 → ℝ) (raw : Fin 3 → A → ℝ)
    (c : Fin 3) (a : A) : ℝ :=
  if a = blank then 0 else
    GridTransformer.ruleLogit rule
      (fun b => symbolBit blank raw (color ((c.val : ℤ) - 1)) b + phase c - 1)
      (symbolBit blank raw c) (symbolBit blank raw (color ((c.val : ℤ) + 1))) a

/-- A simultaneous layer on a fixed number of spatial slots. Noise acts on the
scalar outputs of the normalized head before the first nonlinear map. -/
noncomputable def block {A : Type*} [Fintype A] [DecidableEq A] {w : ℕ} (K : NeighborReader w)
    (rule : A → A → A → A) (blank : A) (noise X : Registers w A) : Registers w A :=
  fun i => pointwise rule blank (fun c => if color i.val = c then 1 else 0)
    (fun c a => K.avg i (fun j => X j c a) + noise i c a)

private theorem decoded_nonblank {A : Type*} [DecidableEq A] {w : ℕ} (K : NeighborReader w)
    (blank : A) (s : Fin w → A) (i : Fin w) (x : ℤ) (hx : -1 ≤ x - i.val ∧ x - i.val ≤ 1)
    (a : A) (ha : a ≠ blank) (e : ℝ) (he : |e| ≤ 1 / 64) :
    restore (K.avg i (fun j => encode blank s j (color x) a) + e) =
      if sample blank s x = a then 1 else 0 := by
  by_cases h : sample blank s x = a
  · rw [ite_eq_left h]
    obtain ⟨j, hj, hval⟩ := (sample_eq_nonblank blank s x ha).mp h
    apply restore_one _ he
    refine K.hit i j _ (fun k => by simp only [encode]; split <;> norm_num) ?_ ?_
    · apply near_iff.mpr
      rwa [hj]
    · simp [encode, hj, hval, ha]
  · rw [ite_eq_right h]
    apply restore_zero _ he
    apply K.miss i _ (fun k => by simp only [encode]; split <;> norm_num)
    intro j hj
    by_contra hnon
    have hcond : color j.val = color x ∧ s j = a ∧ a ≠ blank := by
      by_contra hn
      simp [encode, hn] at hnon
    exact h ((sample_eq_nonblank blank s x ha).mpr
      ⟨j, near_unique hj hx hcond.1, hcond.2.1⟩)

private theorem decoded_symbol {A : Type*} [Fintype A] [DecidableEq A] {w : ℕ}
    (K : NeighborReader w) (blank : A) (s : Fin w → A) (i : Fin w) (x : ℤ)
    (hx : -1 ≤ x - i.val ∧ x - i.val ≤ 1) (noise : Registers w A)
    (he : ∀ c a, |noise i c a| ≤ 1 / 64) (a : A) :
    symbolBit blank (fun c a => K.avg i (fun j => encode blank s j c a) + noise i c a) (color x) a =
      if sample blank s x = a then 1 else 0 := by
  by_cases ha : a = blank
  · subst a
    simp only [symbolBit, ↓reduceIte]
    have hsum : (∑ b ∈ Finset.univ.erase blank, restore
        (K.avg i (fun j => encode blank s j (color x) b) + noise i (color x) b)) =
        ∑ b ∈ Finset.univ.erase blank, (if sample blank s x = b then (1 : ℝ) else 0) :=
      Finset.sum_congr rfl (fun b hb => decoded_nonblank K blank s i x hx b
        (Finset.ne_of_mem_erase hb) _ (he _ _))
    rw [hsum]
    by_cases hz : sample blank s x = blank <;> simp [hz, eq_comm]
  · simpa only [symbolBit, ite_eq_right ha] using decoded_nonblank K blank s i x hx a ha _ (he _ _)

/-- One recurrent transformer block implements one local-rule update. The same
proof covers every spatial slot, tape width, and admissible perturbation. -/
theorem block_encode {A : Type*} [Fintype A] [DecidableEq A] {w : ℕ}
    (K : NeighborReader w) (rule : A → A → A → A) (blank : A) (s : Fin w → A)
    (noise : Registers w A) (he : ∀ i c a, |noise i c a| ≤ 1 / 64) :
    block K rule blank noise (encode blank s) = encode blank (localStep rule blank s) := by
  funext i c a
  let raw c a := K.avg i (fun j => encode blank s j c a) + noise i c a
  change pointwise rule blank _ raw c a = _
  by_cases ha : a = blank
  · simp [pointwise, encode, ha]
  by_cases hp : color i.val = c
  · subst c
    have hread (x : ℤ) (hx : -1 ≤ x - i.val ∧ x - i.val ≤ 1) :
        symbolBit blank raw (color x) = fun b => if sample blank s x = b then 1 else 0 :=
      funext (decoded_symbol K blank s i x hx noise (he i))
    have hl := hread ((i.val : ℤ) - 1) (by omega)
    have hm := hread (i.val : ℤ) (by omega)
    have hr := hread ((i.val : ℤ) + 1) (by omega)
    have hshift : color (((color i.val).val : ℤ) - 1) = color ((i.val : ℤ) - 1) := by
      simpa [sub_eq_add_neg] using color_shift (i.val : ℤ) (-1)
    simp only [pointwise, ite_eq_right ha, ↓reduceIte, add_sub_cancel_right, hshift, color_shift,
      hl, hm, hr, GridTransformer.ruleLogit_exact, sample_slot, encode, localStep, true_and,
      and_iff_left ha]
  · have hzero : GridTransformer.ruleLogit rule
        (fun b => symbolBit blank raw (color ((c.val : ℤ) - 1)) b + 0 - 1)
        (symbolBit blank raw c) (symbolBit blank raw (color ((c.val : ℤ) + 1))) a = 0 := by
      unfold GridTransformer.ruleLogit
      apply Finset.sum_eq_zero
      intro u _
      apply Finset.sum_eq_zero
      intro v _
      apply Finset.sum_eq_zero
      intro z _
      have hgate : symbolBit blank raw (color ((c.val : ℤ) - 1)) u + 0 - 1 +
          symbolBit blank raw c v + symbolBit blank raw (color ((c.val : ℤ) + 1)) z - 2 ≤ 0 := by
        linarith [symbolBit_le blank raw (color ((c.val : ℤ) - 1)) u, symbolBit_le blank raw c v,
          symbolBit_le blank raw (color ((c.val : ℤ) + 1)) z]
      split
      · exact max_eq_right hgate
      · rfl
    simpa [pointwise, encode, hp, ha] using hzero

/-- Actual shared-weight recurrence, with an optional perturbation after each
attention average. Exact continuous registers feed into the next application. -/
noncomputable def repeatBlock {A : Type*} [Fintype A] [DecidableEq A] {w : ℕ}
    (K : NeighborReader w) (rule : A → A → A → A) (blank : A)
    (noise : ℕ → Registers w A) (X : Registers w A) : ℕ → Registers w A
  | 0 => X
  | t + 1 => block K rule blank (noise t) (repeatBlock K rule blank noise X t)

/-- `t` repeats equal `t` simultaneous classical tape updates on all registers.
The error bound applies separately at each step and does not accumulate. -/
theorem repeatBlock_encode {A : Type*} [Fintype A] [DecidableEq A] {w : ℕ}
    (K : NeighborReader w) (rule : A → A → A → A) (blank : A) (s : Fin w → A)
    (noise : ℕ → Registers w A) (he : ∀ t i c a, |noise t i c a| ≤ 1 / 64) (t : ℕ) :
    repeatBlock K rule blank noise (encode blank s) t =
      encode blank ((localStep rule blank)^[t] s) := by
  induction t with
  | zero => rfl
  | succ t ih =>
    rw [repeatBlock, ih, block_encode K rule blank _ _ (he t), Function.iterate_succ_apply']

end RigorousNN.Autoregressive.LoopedTape
