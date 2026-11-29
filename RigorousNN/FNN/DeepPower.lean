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

1. **Composition**: the native sequential composition `⨟` of layers adds depths and takes
   the larger width.
2. **Range** (`yarotskySum_le_self`): Yarotsky's partial sums map `[0, 1]` into `[0, 1]`, so
   square networks can be chained without clipping.
3. **Monomials** (`relu_pow_two_pow_approx`): a ReLU network with `(k + 1) j` hidden layers
   of width at most `3` approximates `x ^ (2 ^ j)` on `[0, 1]` within
   `(2 ^ j - 1) · 4^{-(k+2)}`.
-/

open scoped BigOperators

namespace RigorousNN
namespace FNN

open RigorousNN.NN
open scoped RigorousNN.NN.Layer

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
noncomputable def idNet : Layer 1 1 :=
  .dense (fun _ _ => 1) (fun _ => 0)

lemma idNet_eval (x : ℝ) : idNet.eval (fun _ => x) 0 = x := by
  simp [idNet]

/-- **Deep ReLU approximation of `x ^ (2 ^ j)`.** A ReLU multilayer perceptron with
`(k + 1) j` hidden layers of width at most `3` maps `[0, 1]` into `[0, 1]` and approximates
`x ^ (2 ^ j)` on
`[0, 1]` within `(2 ^ j - 1) · 4^{-(k+2)}`. -/
theorem relu_pow_two_pow_approx (k j : ℕ) :
    ∃ net : Layer 1 1, net.IsReLUMLP ∧ net.depth = (k + 1) * j ∧ net.width ≤ 3 ∧
      ∀ x : ℝ, 0 ≤ x → x ≤ 1 →
        (0 ≤ net.eval (fun _ => x) 0 ∧ net.eval (fun _ => x) 0 ≤ 1) ∧
          |net.eval (fun _ => x) 0 - x ^ (2 ^ j)| ≤
            ((2 : ℝ) ^ j - 1) * (1 / 4) ^ (k + 2) := by
  induction j with
  | zero =>
    refine ⟨idNet, trivial, rfl, Nat.zero_le 3, fun x h0 h1 => ?_⟩
    rw [idNet_eval]
    refine ⟨⟨h0, h1⟩, ?_⟩
    simp
  | succ j ih =>
    obtain ⟨net, hrelu, hL, hw, hnet⟩ := ih
    refine ⟨net ⨟ squareNet k, ⟨hrelu, squareNet_isReLUMLP k⟩, ?_,
      max_le hw (squareNet_width k), fun x h0 h1 => ?_⟩
    · change net.depth + (squareNet k).depth = (k + 1) * (j + 1)
      rw [hL, squareNet_depth]
      ring
    obtain ⟨⟨hy0, hy1⟩, herr⟩ := hnet x h0 h1
    have hval : (net ⨟ squareNet k).eval (fun _ => x) 0 =
        yarotskySum (k + 1) (net.eval (fun _ => x) 0) := by
      change (squareNet k).eval (net.eval (fun _ => x)) 0 = _
      rw [fin_one_eta (net.eval (fun _ => x)), squareNet_eval k hy0 hy1]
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
    have hs0 : 0 ≤ net.eval (fun _ => x) 0 + x ^ (2 ^ j) := by linarith
    have hs2 : net.eval (fun _ => x) 0 + x ^ (2 ^ j) ≤ 2 := by linarith
    have u1 := mul_le_mul_of_nonneg_right hd.2 hs0
    have u2 := mul_le_mul_of_nonneg_left hs2 hE0
    have l1 := mul_le_mul_of_nonneg_right hd.1 hs0
    have l2 := mul_le_mul_of_nonpos_left hs2 (neg_nonpos.mpr hE0)
    have h2 : (2 : ℝ) ^ (j + 1) = 2 * 2 ^ j := by ring
    refine ⟨⟨by nlinarith [hsq.1, sq_nonneg (net.eval (fun _ => x) 0)], by linarith⟩, ?_⟩
    rw [hpow, h2, abs_le]
    constructor
    · nlinarith [hsq.1, hsq.2, u1, u2, l1, l2]
    · nlinarith [hsq.1, hsq.2, u1, u2, l1, l2]

end FNN
end RigorousNN
