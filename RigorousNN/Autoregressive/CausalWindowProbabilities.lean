/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
module

public import RigorousNN.Autoregressive.CausalMaskedRows
public import RigorousNN.Autoregressive.CausalTriangularRank

/-!
# Exact width of softmax probability rows in a sliding causal window

Each row sees a shared reference key, its current ordinary key and up to
`W` predecessors. Its normalization uses only these visible keys. This
identifies the probability-fitting width with the window matrix-completion width.
-/

@[expose] public section
namespace RigorousNN.Autoregressive.CausalDiagonal

open Matrix
open scoped Matrix

/-- The shared reference is `none`, and the ordinary keys are within `W`
positions of the current site on its left, including the current site itself. -/
abbrev WindowVisible {n : ℕ} (W : ℕ) (i : Fin n) :=
  Option {j : Fin n // j ≤ i ∧ i.val - j.val ≤ W}

/-- Window probabilities from a centered score matrix. -/
noncomputable def windowRows {n : ℕ} (W : ℕ) (M : Matrix (Fin n) (Fin n) ℝ) (i : Fin n) :
    WindowVisible W i → ℝ :=
  probabilities (fun j => j.elim 0 fun t => M i t.val)

/-- Actual normalized dot-product probabilities on the window, with a learned
reference key shared by every row. -/
noncomputable def learnedWindowRows {n d : ℕ} (W : ℕ) (Q K : Matrix (Fin n) (Fin d) ℝ)
    (ref : Fin d → ℝ) (i : Fin n) : WindowVisible W i → ℝ :=
  probabilities (fun j => Q i ⬝ᵥ (j.elim ref fun t => K t.val))

private theorem probabilities_eq_iff_reference {J : Type*} [Fintype J]
    (s t : J → ℝ) (r : J) :
    probabilities s = probabilities t ↔ ∀ j, s j - s r = t j - t r := by
  have odds (u : J → ℝ) (j : J) :
      Real.log (probabilities u j) - Real.log (probabilities u r) = u j - u r := by
    have hd : 0 < ∑ k, Real.exp (u k) := (Real.exp_pos (u r)).trans_le
      (Finset.single_le_sum (fun k _ => (Real.exp_pos (u k)).le) (Finset.mem_univ r))
    simp [probabilities, Real.log_div (Real.exp_pos _).ne' hd.ne', Real.log_exp]
  constructor
  · intro h j
    rw [← odds s j, h, odds t j]
  · intro h
    have hs : s = fun j => t j + (s r - t r) := funext fun j => by linarith [h j]
    rw [hs]
    funext j
    simp only [probabilities, Real.exp_add, ← Finset.sum_mul]
    exact mul_div_mul_right _ _ (Real.exp_pos _).ne'

/-- Equality of the raw learned softmax rows is exactly agreement of the
reference-centered score matrix at every ordinary key inside each window. -/
theorem learned_window_rows_eq_iff {n d : ℕ} (W : ℕ) (Q K : Matrix (Fin n) (Fin d) ℝ)
    (ref : Fin d → ℝ) (M : Matrix (Fin n) (Fin n) ℝ) :
    (∀ i, learnedWindowRows W Q K ref i = windowRows W M i) ↔
      ∀ i j, j ≤ i → i.val - j.val ≤ W → (Q * (relativeKeys K ref).transpose) i j = M i j := by
  have center (i j : Fin n) :
      Q i ⬝ᵥ K j - Q i ⬝ᵥ ref = (Q * (relativeKeys K ref).transpose) i j :=
    sub_reference_score Q K ref i j
  constructor
  · intro h i j hji hw
    have he := (probabilities_eq_iff_reference _ _ none).mp (h i) (some ⟨j, hji, hw⟩)
    change Q i ⬝ᵥ K j - Q i ⬝ᵥ ref = M i j - 0 at he
    simpa only [center, sub_zero] using he
  · intro h i
    apply (probabilities_eq_iff_reference _ _ none).mpr
    rintro (_ | ⟨j, hji, hw⟩)
    · simp
    · change Q i ⬝ᵥ K j - Q i ⬝ᵥ ref = M i j - 0
      simpa only [center, sub_zero] using h i j hji hw

/-- Exact single-head width of the window probabilities for any nonzero
diagonal boosts, even if the boosts vary by position. At radius zero the
width is one on a nonempty sequence. An empty sequence requires zero width. -/
theorem exact_window_probability_width {n d : ℕ} (W : ℕ) {a : Fin n → ℝ}
    (ha : ∀ i, a i ≠ 0) :
    (∃ (Q K : Matrix (Fin n) (Fin d) ℝ) (ref : Fin d → ℝ),
      ∀ i, learnedWindowRows W Q K ref i = windowRows W (diagonal a) i) ↔ min n (W + 1) ≤ d := by
  constructor
  · rintro ⟨Q, K, ref, h⟩
    exact (window_width_iff W ha).mp
      ⟨Q, relativeKeys K ref, (learned_window_rows_eq_iff W Q K ref _).mp h⟩
  · intro hd
    obtain ⟨Q, K, h⟩ := (window_width_iff W ha).mpr hd
    refine ⟨Q, K, 0, (learned_window_rows_eq_iff W Q K 0 _).mpr ?_⟩
    have he : relativeKeys K 0 = K := by ext; simp [relativeKeys]
    rw [he]
    exact h

/-- In particular, the fixed current-site bias from the full-prefix model
has exact window width `min n (W + 1)`. -/
theorem exact_window_self_bias_width {n d : ℕ} (W : ℕ) {A : ℝ} (hA : A ≠ 0) :
    (∃ (Q K : Matrix (Fin n) (Fin d) ℝ) (ref : Fin d → ℝ),
      ∀ i, learnedWindowRows W Q K ref i = windowRows W (selfBias n A) i) ↔ min n (W + 1) ≤ d :=
  exact_window_probability_width W (fun _ => hA)

end RigorousNN.Autoregressive.CausalDiagonal
