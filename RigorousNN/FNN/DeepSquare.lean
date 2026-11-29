/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
import RigorousNN.FNN.DepthSeparation

/-!
# Deep ReLU Approximation of the Square Function (Yarotsky)

This file proves that deep ReLU networks approximate the smooth function `x ↦ x ^ 2`
exponentially more efficiently than networks of bounded depth.

1. **Sawtooth series** (`yarotskySum`, `yarotskySum_sub_sq`, `yarotskySum_error`): with
   `T` the tent map, `x - ∑_{s=1}^{m} T^s(x) / 4^s` exceeds `x ^ 2` by exactly
   `(T^m(x) - T^m(x)^2) / 4^m ∈ [0, 4^{-(m+1)}]` on `[0, 1]`.
2. **Upper bound** (`squareNet`, `squareNet_eval`, `relu_square_approx`): a ReLU network
   with `k + 1` hidden layers of width `3` approximates `x ^ 2` on `[0, 1]` within
   `4^{-(k+2)}`.
3. **Lower bound** (`IsCPWA.square_error`, `Layer.square_error_lower_bound`,
   `relu_square_shallow_lower_bound`): a continuous piecewise-affine function with `n`
   breakpoints has uniform error at least `1 / (8 (n + 1)^2)` on `[0, 1]`, so a ReLU
   network with `L` hidden layers of width at most `m` has error at least
   `1 / (8 (m + 1)^{2L})`.
4. **Separation** (`relu_square_depth_separation`): if `(m + 1) ^ L ≤ 2 ^ k`, no ReLU
   network with `L` hidden layers of width at most `m` matches the accuracy `4^{-(k+2)}`
   of the depth-`(k + 1)`, width-`3` network.
-/

open scoped BigOperators

namespace RigorousNN
namespace FNN

open RigorousNN.NN
open scoped RigorousNN.NN.Layer

/-! ## The sawtooth series for the square function -/

/-- Yarotsky's partial sum `x - ∑_{s=1}^{m} T^s(x) / 4^s`, where `T` is the tent map. -/
noncomputable def yarotskySum (m : ℕ) (x : ℝ) : ℝ :=
  x - ∑ s ∈ Finset.range m, tent^[s + 1] x * (1 / 4) ^ (s + 1)

lemma yarotskySum_zero (x : ℝ) : yarotskySum 0 x = x := by
  simp [yarotskySum]

lemma yarotskySum_succ (m : ℕ) (x : ℝ) :
    yarotskySum (m + 1) x = yarotskySum m x - tent^[m + 1] x * (1 / 4) ^ (m + 1) := by
  unfold yarotskySum
  rw [Finset.sum_range_succ]
  ring

/-- The self-similarity of `y - y ^ 2` under the tent map. -/
lemma tent_square_identity {y : ℝ} (h0 : 0 ≤ y) :
    y - y ^ 2 = (tent y + (tent y - tent y ^ 2)) / 4 := by
  rcases le_total y (1 / 2) with h | h
  · rw [tent_of_le_half h0 h]
    ring
  · rw [tent_of_ge_half h]
    ring

/-- **Exact error formula.** On `[0, 1]` the partial sum exceeds `x ^ 2` by
`(T^m(x) - T^m(x)^2) / 4^m`. -/
theorem yarotskySum_sub_sq (m : ℕ) {x : ℝ} (h0 : 0 ≤ x) (h1 : x ≤ 1) :
    yarotskySum m x - x ^ 2 = (tent^[m] x - (tent^[m] x) ^ 2) * (1 / 4) ^ m := by
  induction m with
  | zero => simp [yarotskySum]
  | succ m ih =>
    have hy := tent_iterate_mem_unit m h0 h1
    have hid := tent_square_identity hy.1
    rw [yarotskySum_succ, Function.iterate_succ_apply' tent m x]
    linear_combination ih + (1 / 4 : ℝ) ^ m * hid

/-- **Error bound.** On `[0, 1]` the partial sum lies between `x ^ 2` and
`x ^ 2 + 4^{-(m+1)}`. -/
theorem yarotskySum_error (m : ℕ) {x : ℝ} (h0 : 0 ≤ x) (h1 : x ≤ 1) :
    0 ≤ yarotskySum m x - x ^ 2 ∧ yarotskySum m x - x ^ 2 ≤ (1 / 4) ^ (m + 1) := by
  have hy := tent_iterate_mem_unit m h0 h1
  have hq : (0 : ℝ) ≤ (1 / 4) ^ m := by positivity
  have hg0 : 0 ≤ tent^[m] x - (tent^[m] x) ^ 2 := by
    nlinarith [mul_nonneg hy.1 (sub_nonneg.mpr hy.2)]
  have hg1 : tent^[m] x - (tent^[m] x) ^ 2 ≤ 1 / 4 := by
    nlinarith [sq_nonneg (tent^[m] x - 1 / 2)]
  rw [yarotskySum_sub_sq m h0 h1]
  refine ⟨mul_nonneg hg0 hq, ?_⟩
  calc (tent^[m] x - (tent^[m] x) ^ 2) * (1 / 4) ^ m
      ≤ 1 / 4 * (1 / 4) ^ m := mul_le_mul_of_nonneg_right hg1 hq
    _ = (1 / 4) ^ (m + 1) := by ring

/-! ## The deep network -/

/-- Input layer: `x ↦ (x, x - 1/2, x)`. After ReLU the three neurons hold
`relu x`, `relu (x - 1/2)`, and the running sum `x`. -/
noncomputable def sqInLayer : Layer 1 3 :=
  .dense (fun _ _ => 1) (fun j => if j = 1 then -(1 / 2) else 0)

/-- Hidden layer with scale `q`: from `(a, b, c)` with `y = 2 a - 4 b` it computes
`(y, y - 1/2, c - q y)`. -/
noncomputable def sqHiddenLayer (q : ℝ) : Layer 3 3 :=
  .dense ![![2, -4, 0], ![2, -4, 0], ![-2 * q, 4 * q, 1]] ![0, -(1 / 2), 0]

/-- Output layer with scale `q`: `(a, b, c) ↦ c - q (2 a - 4 b)`. -/
noncomputable def sqOutLayer (q : ℝ) : Layer 3 1 :=
  .dense (fun _ => ![-2 * q, 4 * q, 1]) (fun _ => 0)

lemma sqInLayer_eval_zero (x : ℝ) : sqInLayer.eval (fun _ => x) 0 = x := by
  simp [sqInLayer]

lemma sqInLayer_eval_one (x : ℝ) : sqInLayer.eval (fun _ => x) 1 = x - 1 / 2 := by
  simp [sqInLayer]
  ring

lemma sqInLayer_eval_two (x : ℝ) : sqInLayer.eval (fun _ => x) 2 = x := by
  simp [sqInLayer]

lemma sqHiddenLayer_eval_zero (q : ℝ) (h : Fin 3 → ℝ) :
    (sqHiddenLayer q).eval h 0 = 2 * h 0 - 4 * h 1 := by
  simp [sqHiddenLayer, Fin.sum_univ_three]
  ring

lemma sqHiddenLayer_eval_one (q : ℝ) (h : Fin 3 → ℝ) :
    (sqHiddenLayer q).eval h 1 = 2 * h 0 - 4 * h 1 - 1 / 2 := by
  simp [sqHiddenLayer, Fin.sum_univ_three]
  ring

lemma sqHiddenLayer_eval_two (q : ℝ) (h : Fin 3 → ℝ) :
    (sqHiddenLayer q).eval h 2 = h 2 - (2 * h 0 - 4 * h 1) * q := by
  simp [sqHiddenLayer, Fin.sum_univ_three]
  ring

lemma sqOutLayer_eval (q : ℝ) (h : Fin 3 → ℝ) :
    (sqOutLayer q).eval h 0 = h 2 - (2 * h 0 - 4 * h 1) * q := by
  simp [sqOutLayer, Fin.sum_univ_three]
  ring

/-- The part of the square network after stage `s`: `k` further hidden layers. -/
noncomputable def sqTail : ℕ → ℕ → Layer 3 1
  | s, 0 => sqOutLayer ((1 / 4) ^ (s + 1))
  | s, k + 1 => sqHiddenLayer ((1 / 4) ^ (s + 1)) ⨟ Layer.relu ⨟ sqTail (s + 1) k

/-- Invariant of the square network: if the hidden state `h` encodes `T^{s+1}(x)` (as
`2 h₀ - 4 h₁`) and the partial sum of order `s` (as `h₂`), the tail outputs the partial
sum of order `s + k + 1`. -/
lemma sqTail_eval (k : ℕ) : ∀ (s : ℕ) (h : Fin 3 → ℝ) (x : ℝ), 0 ≤ x → x ≤ 1 →
    2 * h 0 - 4 * h 1 = tent^[s + 1] x → h 2 = yarotskySum s x →
    (sqTail s k).eval h 0 = yarotskySum (s + k + 1) x := by
  induction k with
  | zero =>
    intro s h x _ _ hy hc
    calc (sqTail s 0).eval h 0
        = (sqOutLayer ((1 / 4) ^ (s + 1))).eval h 0 := rfl
      _ = h 2 - (2 * h 0 - 4 * h 1) * (1 / 4) ^ (s + 1) := sqOutLayer_eval _ h
      _ = yarotskySum (s + 0 + 1) x := by
          rw [hy, hc]
          exact (yarotskySum_succ s x).symm
  | succ k ih =>
    intro s h x h0 h1 hy hc
    have hsum := yarotskySum_error (s + 1) h0 h1
    have hnn : 0 ≤ yarotskySum (s + 1) x := by nlinarith [hsum.1, sq_nonneg x]
    have e0 := sqHiddenLayer_eval_zero ((1 / 4) ^ (s + 1)) h
    have e1 := sqHiddenLayer_eval_one ((1 / 4) ^ (s + 1)) h
    have e2 := sqHiddenLayer_eval_two ((1 / 4) ^ (s + 1)) h
    rw [hy] at e0 e1
    rw [hy, hc, ← yarotskySum_succ] at e2
    have hA : 2 * relu ((sqHiddenLayer ((1 / 4) ^ (s + 1))).eval h 0) -
        4 * relu ((sqHiddenLayer ((1 / 4) ^ (s + 1))).eval h 1) = tent^[s + 1 + 1] x := by
      rw [e0, e1]
      exact (Function.iterate_succ_apply' tent (s + 1) x).symm
    have hB : relu ((sqHiddenLayer ((1 / 4) ^ (s + 1))).eval h 2) = yarotskySum (s + 1) x := by
      rw [e2, relu_of_nonneg hnn]
    have key := ih (s + 1) (fun j => relu ((sqHiddenLayer ((1 / 4) ^ (s + 1))).eval h j))
      x h0 h1 hA hB
    have hidx : s + 1 + k + 1 = s + (k + 1) + 1 := by omega
    rw [hidx] at key
    calc (sqTail s (k + 1)).eval h 0
        = (sqTail (s + 1) k).eval
            (fun j => relu ((sqHiddenLayer ((1 / 4) ^ (s + 1))).eval h j)) 0 := rfl
      _ = yarotskySum (s + (k + 1) + 1) x := key

lemma sqTail_width (k : ℕ) : ∀ s : ℕ, (sqTail s k).width ≤ 3 := by
  induction k with
  | zero => exact fun _ => Nat.zero_le 3
  | succ k ih =>
    intro s
    have h := ih (s + 1)
    change max (max 0 3) (sqTail (s + 1) k).width ≤ 3
    omega

lemma sqTail_depth (k : ℕ) : ∀ s : ℕ, (sqTail s k).depth = k := by
  induction k with
  | zero => exact fun _ => rfl
  | succ k ih =>
    intro s
    change (0 + 1) + (sqTail (s + 1) k).depth = k + 1
    rw [ih (s + 1)]
    omega

lemma sqTail_isReLUMLP (k : ℕ) : ∀ s : ℕ, (sqTail s k).IsReLUMLP := by
  induction k with
  | zero => exact fun _ => trivial
  | succ k ih => exact fun s => ⟨⟨trivial, rfl⟩, ih (s + 1)⟩

/-- The square network: `k + 1` hidden ReLU layers of width `3`. -/
noncomputable def squareNet (k : ℕ) : Layer 1 1 :=
  sqInLayer ⨟ Layer.relu ⨟ sqTail 0 k

/-- On `[0, 1]` the square network computes Yarotsky's partial sum of order `k + 1`. -/
theorem squareNet_eval (k : ℕ) {x : ℝ} (h0 : 0 ≤ x) (h1 : x ≤ 1) :
    (squareNet k).eval (fun _ => x) 0 = yarotskySum (k + 1) x := by
  have e0 := sqInLayer_eval_zero x
  have e1 := sqInLayer_eval_one x
  have e2 := sqInLayer_eval_two x
  have hA : 2 * relu (sqInLayer.eval (fun _ => x) 0) -
      4 * relu (sqInLayer.eval (fun _ => x) 1) = tent^[0 + 1] x := by
    rw [e0, e1]
    rfl
  have hB : relu (sqInLayer.eval (fun _ => x) 2) = yarotskySum 0 x := by
    rw [e2, relu_of_nonneg h0, yarotskySum_zero]
  have key := sqTail_eval k 0 (fun j => relu (sqInLayer.eval (fun _ => x) j)) x h0 h1 hA hB
  have hidx : 0 + k + 1 = k + 1 := by omega
  rw [hidx] at key
  calc (squareNet k).eval (fun _ => x) 0
      = (sqTail 0 k).eval (fun j => relu (sqInLayer.eval (fun _ => x) j)) 0 := rfl
    _ = yarotskySum (k + 1) x := key

/-- The square network has width `3`. -/
theorem squareNet_width (k : ℕ) : (squareNet k).width ≤ 3 := by
  have h := sqTail_width k 0
  change max (max 0 3) (sqTail 0 k).width ≤ 3
  omega

/-- The square network has `k + 1` hidden layers. -/
theorem squareNet_depth (k : ℕ) : (squareNet k).depth = k + 1 := by
  change (0 + 1) + (sqTail 0 k).depth = k + 1
  rw [sqTail_depth]
  omega

/-- The square network is a ReLU multilayer perceptron. -/
theorem squareNet_isReLUMLP (k : ℕ) : (squareNet k).IsReLUMLP :=
  ⟨⟨trivial, rfl⟩, sqTail_isReLUMLP k 0⟩

lemma sqTail_numNeurons (k : ℕ) : ∀ s : ℕ, (sqTail s k).numNeurons = 3 * k := by
  induction k with
  | zero => exact fun _ => rfl
  | succ k ih =>
    intro s
    change (0 + 3) + (sqTail (s + 1) k).numNeurons = 3 * (k + 1)
    rw [ih (s + 1)]
    ring

/-- The square network has `3 (k + 1)` hidden neurons. -/
theorem squareNet_numNeurons (k : ℕ) : (squareNet k).numNeurons = 3 * (k + 1) := by
  change (0 + 3) + (sqTail 0 k).numNeurons = 3 * (k + 1)
  rw [sqTail_numNeurons]
  ring

/-- **Deep ReLU approximation of the square (Yarotsky).** A ReLU network with `k + 1`
hidden layers of width `3` approximates `x ^ 2` on `[0, 1]` within `4^{-(k+2)}`: accuracy
`ε` costs only `O(log (1 / ε))` neurons. -/
theorem relu_square_approx (k : ℕ) :
    ∃ net : Layer 1 1, net.IsReLUMLP ∧ net.depth = k + 1 ∧ net.width ≤ 3 ∧
      ∀ x : ℝ, 0 ≤ x → x ≤ 1 →
        |net.eval (fun _ => x) 0 - x ^ 2| ≤ (1 / 4) ^ (k + 2) := by
  refine ⟨squareNet k, squareNet_isReLUMLP k, squareNet_depth k, squareNet_width k,
    fun x h0 h1 => ?_⟩
  have h := yarotskySum_error (k + 1) h0 h1
  rw [squareNet_eval k h0 h1, abs_of_nonneg h.1]
  exact h.2

/-! ## Lower bound for bounded depth -/

/-- An affine function within `ε` of `x ^ 2` at the endpoints and midpoint of `[p, q]`
forces `(q - p) ^ 2 ≤ 8 ε`. -/
lemma sq_affine_gap {c d p q ε : ℝ} (hp : |c * p + d - p ^ 2| ≤ ε)
    (hm : |c * ((p + q) / 2) + d - ((p + q) / 2) ^ 2| ≤ ε)
    (hq : |c * q + d - q ^ 2| ≤ ε) : (q - p) ^ 2 ≤ 8 * ε := by
  have h1 := abs_le.mp hp
  have h2 := abs_le.mp hm
  have h3 := abs_le.mp hq
  nlinarith [h1.1, h1.2, h2.1, h2.2, h3.1, h3.2]

/-- On a breakpoint-free interval `[p, q] ⊆ [0, 1]`, a continuous piecewise-affine
function within `ε` of `x ^ 2` forces `(q - p) ^ 2 ≤ 8 ε`. -/
lemma IsCPWA.sq_gap_on_free {g : ℝ → ℝ} {S : Finset ℝ} (hg : IsCPWA g S) {ε p q : ℝ}
    (hpq : p < q) (h0 : 0 ≤ p) (h1 : q ≤ 1) (hfree : ∀ s ∈ S, s ≤ p ∨ q ≤ s)
    (hε : ∀ x : ℝ, 0 ≤ x → x ≤ 1 → |g x - x ^ 2| ≤ ε) : (q - p) ^ 2 ≤ 8 * ε := by
  obtain ⟨c, d, hcd⟩ := hg p q hpq hfree
  have hm0 : p ≤ (p + q) / 2 := by linarith
  have hm1 : (p + q) / 2 ≤ q := by linarith
  have ep := hε p h0 (by linarith)
  have em := hε ((p + q) / 2) (by linarith) (by linarith)
  have eq := hε q (by linarith) h1
  rw [hcd p le_rfl hpq.le] at ep
  rw [hcd _ hm0 hm1] at em
  rw [hcd q hpq.le le_rfl] at eq
  exact sq_affine_gap ep em eq

/-- **Piecewise-affine lower bound for the square.** A continuous piecewise-affine function
with `n` breakpoints that is within `ε` of `x ^ 2` on `[0, 1]` satisfies
`1 ≤ 8 ε (n + 1)^2`. -/
theorem IsCPWA.square_error {g : ℝ → ℝ} {S : Finset ℝ} (hg : IsCPWA g S) {ε : ℝ}
    (hε : ∀ x : ℝ, 0 ≤ x → x ≤ 1 → |g x - x ^ 2| ≤ ε) :
    1 ≤ 8 * ε * ((S.card : ℝ) + 1) ^ 2 := by
  by_contra hcon
  have hNpos : (0 : ℝ) < (S.card : ℝ) + 1 := by positivity
  obtain ⟨δ, hδ⟩ : ∃ δ : ℝ, δ = 1 / ((S.card : ℝ) + 1) := ⟨_, rfl⟩
  have hδpos : 0 < δ := by
    rw [hδ]
    positivity
  have hδN : δ * ((S.card : ℝ) + 1) = 1 := by
    rw [hδ]
    exact one_div_mul_cancel hNpos.ne'
  have hhit : ∀ i : ℕ, i < S.card + 1 →
      ∃ s : ℝ, s ∈ S ∧ (i : ℝ) * δ < s ∧ s < ((i + 1 : ℕ) : ℝ) * δ := by
    intro i hi
    by_contra hno
    have hstep : ((i + 1 : ℕ) : ℝ) * δ - (i : ℝ) * δ = δ := by
      push_cast
      ring
    have hpq : (i : ℝ) * δ < ((i + 1 : ℕ) : ℝ) * δ := by linarith
    have hfree : ∀ s ∈ S, s ≤ (i : ℝ) * δ ∨ ((i + 1 : ℕ) : ℝ) * δ ≤ s := by
      intro s hs
      by_cases h : (i : ℝ) * δ < s
      · by_cases h' : s < ((i + 1 : ℕ) : ℝ) * δ
        · exact absurd ⟨s, hs, h, h'⟩ hno
        · exact Or.inr (not_lt.mp h')
      · exact Or.inl (not_lt.mp h)
    have hi0 : (0 : ℝ) ≤ (i : ℝ) * δ := by positivity
    have hi1 : ((i + 1 : ℕ) : ℝ) * δ ≤ 1 := by
      have hle : ((i + 1 : ℕ) : ℝ) ≤ (S.card : ℝ) + 1 := by
        exact_mod_cast Nat.succ_le_of_lt hi
      have hmul := mul_le_mul_of_nonneg_right hle hδpos.le
      linarith
    have hgap := hg.sq_gap_on_free hpq hi0 hi1 hfree hε
    rw [hstep] at hgap
    apply hcon
    have hscale : (δ * ((S.card : ℝ) + 1)) ^ 2 ≤ 8 * ε * ((S.card : ℝ) + 1) ^ 2 := by
      rw [mul_pow]
      exact mul_le_mul_of_nonneg_right hgap (sq_nonneg _)
    rw [hδN] at hscale
    linarith
  have hcard := card_ge_of_gaps_hit S (fun i : ℕ => (i : ℝ) * δ)
    (fun a b hab => mul_le_mul_of_nonneg_right (Nat.cast_le.mpr hab) hδpos.le)
    (S.card + 1) hhit
  omega

/-- **Bounded-depth lower bound for the square.** A ReLU network with `L` hidden layers of
width at most `m` that is within `ε` of `x ^ 2` on `[0, 1]` satisfies
`1 ≤ 8 ε (m + 1)^{2L}`: at fixed depth the width grows polynomially in `1 / ε`. -/
theorem _root_.RigorousNN.NN.Layer.square_error_lower_bound {L m : ℕ} (net : Layer 1 1)
    (hrelu : net.IsReLU) (hd : net.depth ≤ L) (hw : net.width ≤ m) {ε : ℝ}
    (hε : ∀ x : ℝ, 0 ≤ x → x ≤ 1 → |net.eval (fun _ => x) 0 - x ^ 2| ≤ ε) :
    1 ≤ 8 * ε * (((m : ℝ) + 1) ^ L) ^ 2 := by
  obtain ⟨T, hTcard, hT⟩ := net.isCPWA_scalar hrelu hd hw
  have hbound := hT.square_error hε
  have hε0 : 0 ≤ ε := (abs_nonneg _).trans (hε 0 le_rfl zero_le_one)
  have hc : (T.card : ℝ) + 1 ≤ ((m : ℝ) + 1) ^ L := by exact_mod_cast hTcard
  have hc0 : (0 : ℝ) ≤ (T.card : ℝ) + 1 := by positivity
  have hsq : ((T.card : ℝ) + 1) ^ 2 ≤ (((m : ℝ) + 1) ^ L) ^ 2 := pow_le_pow_left₀ hc0 hc 2
  have hq : (0 : ℝ) ≤ 8 * ε := by positivity
  have hmul := mul_le_mul_of_nonneg_left hsq hq
  linarith

/-- **Lower bound for the square by neuron count.** A ReLU network with `L` hidden layers
and at most `N` hidden neurons that is within `ε` of `x ^ 2` on `[0, 1]` satisfies
`1 ≤ 8 ε (N + 1)^{2L}`. -/
theorem _root_.RigorousNN.NN.Layer.square_error_lower_bound_neurons {L N : ℕ}
    (net : Layer 1 1) (hrelu : net.IsReLU) (hd : net.depth ≤ L) (hN : net.numNeurons ≤ N)
    {ε : ℝ}
    (hε : ∀ x : ℝ, 0 ≤ x → x ≤ 1 → |net.eval (fun _ => x) 0 - x ^ 2| ≤ ε) :
    1 ≤ 8 * ε * (((N : ℝ) + 1) ^ L) ^ 2 :=
  net.square_error_lower_bound hrelu hd (net.width_le_numNeurons.trans hN) hε

/-- **Shallow lower bound for the square.** A single-hidden-layer ReLU network of width `m`
within `ε` of `x ^ 2` on `[0, 1]` satisfies `1 ≤ 8 ε (m + 1)^2`, so its width is at least
`1 / √(8 ε) - 1`. -/
theorem relu_square_shallow_lower_bound {m : ℕ} (W : Fin m → Fin 1 → ℝ) (B C : Fin m → ℝ)
    {ε : ℝ}
    (hε : ∀ x : ℝ, 0 ≤ x → x ≤ 1 →
      |(Layer.shallowScalar relu W B C).eval (fun _ => x) 0 - x ^ 2| ≤ ε) :
    1 ≤ 8 * ε * ((m : ℝ) + 1) ^ 2 := by
  have h := (Layer.shallowScalar relu W B C).square_error_lower_bound
    (Layer.shallowScalar_isReLUMLP W B C).isReLU (Layer.shallowScalar_depth relu W B C).le
    (Layer.shallowScalar_width relu W B C).le hε
  rw [pow_one] at h
  exact h

/-- **No ReLU network computes the square exactly.** Every ReLU network, of any depth and
width, differs from `x ^ 2` somewhere on `[0, 1]`: approximation is unavoidable. -/
theorem relu_never_exact_square (net : Layer 1 1) (hrelu : net.IsReLU) :
    ∃ x : ℝ, 0 ≤ x ∧ x ≤ 1 ∧ net.eval (fun _ => x) 0 ≠ x ^ 2 := by
  by_contra hcon
  have hε : ∀ x : ℝ, 0 ≤ x → x ≤ 1 → |net.eval (fun _ => x) 0 - x ^ 2| ≤ 0 := by
    intro x h0 h1
    have hx : net.eval (fun _ => x) 0 = x ^ 2 := by
      by_contra h
      exact hcon ⟨x, h0, h1, h⟩
    exact le_of_eq (by rw [hx, sub_self, abs_zero])
  have h := net.square_error_lower_bound hrelu le_rfl le_rfl hε
  norm_num at h

private lemma two_pow_sq_mul_quarter_pow (k : ℕ) : ((2 : ℝ) ^ k) ^ 2 * (1 / 4) ^ k = 1 := by
  induction k with
  | zero => norm_num
  | succ k ih => linear_combination ih

/-- **Depth separation for the square function.** If `(m + 1) ^ L ≤ 2 ^ k`, then a ReLU
network with `k + 1` hidden layers of width `3` approximates `x ^ 2` on `[0, 1]` within
`4^{-(k+2)}`, while every ReLU network with `L` hidden layers of width at most `m` has
error strictly larger than `4^{-(k+2)}` somewhere on `[0, 1]`. -/
theorem relu_square_depth_separation (k L m : ℕ) (hsize : (m + 1) ^ L ≤ 2 ^ k) :
    (∃ deep : Layer 1 1, deep.IsReLUMLP ∧ deep.depth = k + 1 ∧ deep.width ≤ 3 ∧
      ∀ x : ℝ, 0 ≤ x → x ≤ 1 →
        |deep.eval (fun _ => x) 0 - x ^ 2| ≤ (1 / 4) ^ (k + 2)) ∧
    ∀ net : Layer 1 1, net.IsReLU → net.depth ≤ L → net.width ≤ m →
      ∃ x : ℝ, 0 ≤ x ∧ x ≤ 1 ∧
        (1 / 4) ^ (k + 2) < |net.eval (fun _ => x) 0 - x ^ 2| := by
  refine ⟨relu_square_approx k, fun net hrelu hd hw => ?_⟩
  by_contra hcon
  have hε : ∀ x : ℝ, 0 ≤ x → x ≤ 1 →
      |net.eval (fun _ => x) 0 - x ^ 2| ≤ (1 / 4) ^ (k + 2) := by
    intro x h0 h1
    by_contra h
    exact hcon ⟨x, h0, h1, not_le.mp h⟩
  have hbound := net.square_error_lower_bound hrelu hd hw hε
  have hc : ((m : ℝ) + 1) ^ L ≤ 2 ^ k := by exact_mod_cast hsize
  have hc0 : (0 : ℝ) ≤ ((m : ℝ) + 1) ^ L := by positivity
  have hsq : (((m : ℝ) + 1) ^ L) ^ 2 ≤ ((2 : ℝ) ^ k) ^ 2 := pow_le_pow_left₀ hc0 hc 2
  have hq : (0 : ℝ) ≤ 8 * (1 / 4) ^ (k + 2) := by positivity
  have hmul := mul_le_mul_of_nonneg_left hsq hq
  have h4 := two_pow_sq_mul_quarter_pow k
  have h6 : 8 * (1 / 4 : ℝ) ^ (k + 2) * ((2 : ℝ) ^ k) ^ 2 = 1 / 2 := by
    linear_combination (1 / 2 : ℝ) * h4
  linarith

end FNN
end RigorousNN
