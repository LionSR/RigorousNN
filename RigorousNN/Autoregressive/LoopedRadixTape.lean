/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
module

public import RigorousNN.Autoregressive.LoopedRadixStencil

/-!
# Recurrent scalar tape at the optimal rounded-head noise threshold

The true finite alphabet size fixes the radix. Every scalar value is in the
unit interval. The perturbation is on the normalized head output; the block
evaluates the same four-ReLU basis functions over all repeats and restores the
next normalized digit exactly.
-/

@[expose] public section

namespace RigorousNN.Autoregressive.LoopedTape.Scalar

variable {A : Type*} {w m : ℕ}

/-- Padded normalized digits for the optimal rounded-head code. -/
def digitAt (e : A ↪ Fin m) (blank : A) (s : Fin w → A) (i : Fin (w + 2)) : ℚ :=
  (paddedCode e blank s i : ℚ) / (m - 1 : ℕ)

/-- A fixed positional bias freezes the two guard symbols during recurrent updates. -/
def radixGuard (m w : ℕ) (i : Fin (w + 2)) : ℕ :=
  if i.val = 0 ∨ i.val = w + 1 then intervals m + 2 else 0

/-- The same scalar block for every site and repeat, with optional additive
noise before the affine map of the positionwise MLP. -/
noncomputable def radixBlock [Fintype A] (e : A ↪ Fin m) (rule : A → A → A → A)
    (δ : ℝ) (noise X : Fin (w + 2) → ℝ) : Fin (w + 2) → ℝ :=
  fun i =>
    let u := (intervals m : ℝ)*(stencilRead m i X + noise i) + radixGuard m w i
    ∑ t : A × A × A, ((e (rule t.1 t.2.1 t.2.2)).val : ℝ) / (m - 1 : ℕ) *
      tunedPulse (δ * intervals m) (u - packed e t)

/-- One normalized rounded-head step, with the raw scalar noise measured before
all ReLUs. The sharp radius is strict and independent of tape width. -/
theorem radixBlock_encode [Fintype A] (e : A ↪ Fin m) (hm : 2 ≤ m) (rule : A → A → A → A)
    (blank : A) (hblank : (e blank).val = 0) (s : Fin w → A) (δ : ℝ)
    (hδ : δ < 1 / (2 * intervals m)) (noise : Fin (w + 2) → ℝ) (hn : ∀ i, |noise i| ≤ δ) :
    radixBlock e rule δ noise (fun i => (digitAt e blank s i : ℝ)) =
      fun i => (digitAt e blank (localStep rule blank s) i : ℝ) := by
  have hp : (0 : ℝ) < intervals m := by
    have := Nat.pow_le_pow_left hm 3
    exact_mod_cast (show 0 < intervals m by unfold intervals; omega)
  have hs : δ * intervals m < 1/2 := by rw [lt_div_iff₀ (by positivity)] at hδ; linarith
  funext i
  by_cases hg : i.val = 0 ∨ i.val = w+1
  · have hzero : digitAt e blank (localStep rule blank s) i = 0 := by
      have ho : ¬ (0 ≤ (i.val : ℤ) - 1 ∧ (i.val : ℤ) - 1 < w) := by omega
      unfold digitAt paddedCode sample
      rw [dite_eq_right ho, hblank, Nat.cast_zero, zero_div]
    rw [hzero, Rat.cast_zero]
    apply Finset.sum_eq_zero
    intro t _
    apply mul_eq_zero_of_right
    apply tuned_zero hs
    right
    rw [radixGuard, ite_eq_left hg]
    push_cast
    have hread : 0 ≤ stencilRead m i (fun j => (digitAt e blank s j : ℝ)) := by
      apply div_nonneg
      · apply Finset.sum_nonneg
        intro j _
        unfold digitAt
        positivity
      · apply Finset.sum_nonneg (fun _ _ => Nat.cast_nonneg _)
    have hpos := mul_nonneg hp.le hread
    have he := mul_le_mul_of_nonneg_left (abs_le.mp (hn i)).1 hp.le
    have hc : (packed e t : ℝ) ≤ intervals m := by exact_mod_cast packed_le e t hm
    nlinarith
  · let c : Fin w := ⟨i.val-1, by omega⟩
    let l : Fin (w + 2) := ⟨i.val-1, by omega⟩
    let r : Fin (w + 2) := ⟨i.val+1, by omega⟩
    have hl : l.val + 1 = i.val := by dsimp [l]; omega
    have hr : i.val + 1 = r.val := rfl
    have hlx : (l.val : ℤ)-1 = (c.val : ℤ)-1 := rfl
    have hcx : (i.val : ℤ)-1 = c.val := by dsimp [c]; omega
    have hrx : (r.val : ℤ)-1 = (c.val : ℤ)+1 := by dsimp [r,c]; omega
    let t : A × A × A := (sample blank s ((c.val : ℤ)-1), s c, sample blank s ((c.val : ℤ)+1))
    have he := stencil_code hm l i r hl hr (paddedCode e blank s)
    have hcode : code m (paddedCode e blank s l) (paddedCode e blank s i)
        (paddedCode e blank s r) = packed e t := by
      simp only [packed,t,paddedCode,hlx,hcx,hrx,sample_slot]
    rw [hcode] at he
    have hread : (intervals m : ℝ) * stencilRead m i (fun j => (digitAt e blank s j : ℝ)) =
        packed e t := by simpa [digitAt] using he
    have hpert : |(intervals m : ℝ)*(stencilRead m i (fun j => (digitAt e blank s j : ℝ)) +
        noise i) - packed e t| ≤ δ * intervals m := by
      rw [mul_add, hread, add_sub_cancel_left, abs_mul, abs_of_pos hp, mul_comm δ]
      exact mul_le_mul_of_nonneg_left (hn i) hp.le
    simp only [radixBlock, radixGuard, ite_eq_right hg, Nat.cast_zero, add_zero]
    rw [sum_pulses_exact (packed e) (packed_injective e (by omega)) _ _ _
      (fun _ => tuned_one hs) (fun _ => tuned_zero hs) t _ hpert]
    simp [digitAt, paddedCode, hcx, localStep, t]

/-- The explicitly rounded normalized block restores exact digits after every
step, including for a fresh independent perturbation at each site and time. -/
noncomputable def radixRun [Fintype A] (e : A ↪ Fin m) (rule : A → A → A → A)
    (δ : ℝ) (noise : ℕ → Fin (w + 2) → ℝ) (X : Fin (w + 2) → ℝ) : ℕ → Fin (w + 2) → ℝ
  | 0 => X
  | t+1 => radixBlock e rule δ (noise t) (radixRun e rule δ noise X t)

theorem radixRun_encode [Fintype A] (e : A ↪ Fin m) (hm : 2 ≤ m) (rule : A → A → A → A)
    (blank : A) (hblank : (e blank).val = 0) (s : Fin w → A) (δ : ℝ)
    (hδ : δ < 1 / (2 * intervals m)) (noise : ℕ → Fin (w + 2) → ℝ)
    (hn : ∀ t i, |noise t i| ≤ δ) (t : ℕ) :
    radixRun e rule δ noise (fun i => (digitAt e blank s i : ℝ)) t =
      fun i => (digitAt e blank ((localStep rule blank)^[t] s) i : ℝ) := by
  induction t with
  | zero => rfl
  | succ t ih =>
    rw [radixRun, ih, radixBlock_encode e hm rule blank hblank _ δ hδ _ (hn t),
      Function.iterate_succ_apply']

end RigorousNN.Autoregressive.LoopedTape.Scalar
