/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
import RigorousNN.FNN.DeepSquare

/-!
# Deep ReLU Approximation of High-Degree Monomials

Composing the square network with itself approximates the monomials `x ^ (2 ^ j)`: degree
`2 ^ j` costs only `j` copies of a network of logarithmic size.

1. **Composition** (`DeepFNN.comp_maxWidth_le`): composing deep networks does not increase
   the width beyond the larger of the two.
2. **Range** (`yarotskySum_le_self`): Yarotsky's partial sums map `[0, 1]` into `[0, 1]`, so
   square networks can be chained without clipping.
3. **Monomials** (`relu_pow_two_pow_approx`): a ReLU network with `(k + 1) j` hidden layers
   of width at most `3` approximates `x ^ (2 ^ j)` on `[0, 1]` within
   `(2 ^ j - 1) · 4^{-(k+2)}`.
-/

open scoped BigOperators

namespace RigorousNN
namespace FNN

/-- Composition does not increase the width beyond the larger of the two widths. -/
theorem DeepFNN.comp_maxWidth_le {d₁ d₂ d₃ L₁ L₂ : ℕ} (n₂ : DeepFNN d₂ d₃ L₂)
    (n₁ : DeepFNN d₁ d₂ L₁) : (n₂.comp n₁).maxWidth ≤ max n₂.maxWidth n₁.maxWidth := by
  induction n₁ with
  | affine l₁ =>
    cases n₂ with
    | affine l₂ => simp [DeepFNN.comp, DeepFNN.maxWidth]
    | cons l₂ rest₂ => simp [DeepFNN.comp, DeepFNN.maxWidth]
  | cons l₁ rest₁ ih =>
    have h := ih n₂
    simp only [DeepFNN.comp, DeepFNN.maxWidth]
    omega

/-- A vector indexed by `Fin 1` is constant. -/
lemma fin_one_eta (h : Fin 1 → ℝ) : h = fun _ => h 0 :=
  funext fun i => congrArg h (Subsingleton.elim i 0)

/-- Yarotsky's partial sums lie below the identity on `[0, 1]`. -/
lemma yarotskySum_le_self (m : ℕ) {x : ℝ} (h0 : 0 ≤ x) (h1 : x ≤ 1) :
    yarotskySum m x ≤ x := by
  unfold yarotskySum
  have hnn : 0 ≤ ∑ s ∈ Finset.range m, tent^[s + 1] x * (1 / 4) ^ (s + 1) :=
    Finset.sum_nonneg fun s _ =>
      mul_nonneg (tent_iterate_mem_unit (s + 1) h0 h1).1 (by positivity)
  linarith

/-- The identity network `ℝ → ℝ` with no hidden layer. -/
noncomputable def idNet : DeepFNN 1 1 0 :=
  .affine ⟨fun _ _ => 1, fun _ => 0⟩

lemma idNet_eval (x : ℝ) : idNet.eval relu (fun _ => x) 0 = x := by
  simp [idNet, DeepFNN.eval, AffineLayer.eval]

/-- **Deep ReLU approximation of `x ^ (2 ^ j)`.** A ReLU network with `(k + 1) j` hidden
layers of width at most `3` maps `[0, 1]` into `[0, 1]` and approximates `x ^ (2 ^ j)` on
`[0, 1]` within `(2 ^ j - 1) · 4^{-(k+2)}`. -/
theorem relu_pow_two_pow_approx (k j : ℕ) :
    ∃ L : ℕ, L = (k + 1) * j ∧ ∃ net : DeepFNN 1 1 L, net.maxWidth ≤ 3 ∧
      ∀ x : ℝ, 0 ≤ x → x ≤ 1 →
        (0 ≤ net.eval relu (fun _ => x) 0 ∧ net.eval relu (fun _ => x) 0 ≤ 1) ∧
          |net.eval relu (fun _ => x) 0 - x ^ (2 ^ j)| ≤
            ((2 : ℝ) ^ j - 1) * (1 / 4) ^ (k + 2) := by
  induction j with
  | zero =>
    refine ⟨0, rfl, idNet, Nat.zero_le 3, fun x h0 h1 => ?_⟩
    rw [idNet_eval]
    refine ⟨⟨h0, h1⟩, ?_⟩
    simp
  | succ j ih =>
    obtain ⟨L, hL, net, hw, hnet⟩ := ih
    refine ⟨(k + 1) + L, by rw [hL]; ring, (squareNet k).comp net,
      (DeepFNN.comp_maxWidth_le _ _).trans (max_le (squareNet_maxWidth k) hw),
      fun x h0 h1 => ?_⟩
    obtain ⟨⟨hy0, hy1⟩, herr⟩ := hnet x h0 h1
    have hval : ((squareNet k).comp net).eval relu (fun _ => x) 0 =
        yarotskySum (k + 1) (net.eval relu (fun _ => x) 0) := by
      rw [DeepFNN.eval_comp, fin_one_eta (net.eval relu (fun _ => x)),
        squareNet_eval k hy0 hy1]
    rw [hval]
    have hsq := yarotskySum_error (k + 1) hy0 hy1
    have hle := yarotskySum_le_self (k + 1) hy0 hy1
    have hε : (1 / 4 : ℝ) ^ (k + 1 + 1) = (1 / 4) ^ (k + 2) := rfl
    rw [hε] at hsq
    have hp0 : 0 ≤ x ^ (2 ^ j) := pow_nonneg h0 _
    have hp1 : x ^ (2 ^ j) ≤ 1 := pow_le_one₀ h0 h1
    have hpow : x ^ (2 ^ (j + 1)) = (x ^ (2 ^ j)) ^ 2 := by
      rw [pow_succ (2 : ℕ) j, pow_mul]
    have hd := abs_le.mp herr
    have hE0 : 0 ≤ ((2 : ℝ) ^ j - 1) * (1 / 4) ^ (k + 2) := (abs_nonneg _).trans herr
    have hs0 : 0 ≤ net.eval relu (fun _ => x) 0 + x ^ (2 ^ j) := by linarith
    have hs2 : net.eval relu (fun _ => x) 0 + x ^ (2 ^ j) ≤ 2 := by linarith
    have u1 := mul_le_mul_of_nonneg_right hd.2 hs0
    have u2 := mul_le_mul_of_nonneg_left hs2 hE0
    have l1 := mul_le_mul_of_nonneg_right hd.1 hs0
    have l2 := mul_le_mul_of_nonpos_left hs2 (neg_nonpos.mpr hE0)
    have h2 : (2 : ℝ) ^ (j + 1) = 2 * 2 ^ j := by ring
    refine ⟨⟨by nlinarith [hsq.1, sq_nonneg (net.eval relu (fun _ => x) 0)], by linarith⟩, ?_⟩
    rw [hpow, h2, abs_le]
    constructor
    · nlinarith [hsq.1, hsq.2, u1, u2, l1, l2]
    · nlinarith [hsq.1, hsq.2, u1, u2, l1, l2]

end FNN
end RigorousNN
