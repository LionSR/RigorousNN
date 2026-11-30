/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
import RigorousNN.FNN.DepthSeparation

/-!
# Deep ReLU Super-Convergence via Bit Extraction (Yarotsky 2018)

Shallow (single-hidden-layer) ReLU networks with `m` neurons cannot approximate `1`-Lipschitz
functions on `[0, 1]` faster than `Ω(1 / m)`. By contrast, Yarotsky (2018) proved that deep
ReLU networks with `O(N)` neurons achieve uniform approximation error `O(L / N²)` for every
`L`-Lipschitz function on `[0, 1]`, breaking the shallow rate barrier quadratically.

This file formalizes the complete constructive bit-extraction proof natively over
`RigorousNN.NN.Layer`:

1. **Clamped extension, greedy `± L / N²` delta encoding, and base-4 bit packing**
   (`clamp01`, `fExt`, `fExt_lipschitz`, `greedyVal`, `greedyBit`, `greedyVal_error`,
   `packBits`, `extractBit_eq`, `relu_bool_mul`): every `L`-Lipschitz function on `[0, 1]`
   extends `L`-Lipschitzly to `ℝ`; on each coarse interval of length `1 / N`, `N` greedy steps
   of size `± L / N²` track the function within `L / N²` on the fine `1 / N²` grid, and the
   `N` bits pack losslessly into a single base-4 real number in `[0, 1 / 3]`.
2. **Single-shift bit-extraction network** (`coarseLookupNet`, `bitStepLayer`,
   `bitExtractLoop`, `shiftedBitExtractNet`, `shiftedBitExtractNet_error`): a native ReLU
   network of depth `2 N + 1` and `7 N` neurons extracts all `N` packed bits sequentially and
   evaluates the piecewise-linear greedy approximant within `3 L / (2 N²)` away from a
   `1 / (7 N)`-neighborhood of the coarse grid points.
3. **Median-of-3 ReLU gadget and 3-shift covering** (`median3`, `median3Net`,
   `median3_error`, `exists_two_good_shifts`): a 3-neuron, depth-3 ReLU network computes the
   exact median of three real numbers; shifting the coarse grid by `0`, `-1 / (3 N)`, and
   `-2 / (3 N)` guarantees that at least two of the three shifted networks avoid the transition
   regions at every `x ∈ [0, 1]`.
4. **Super-convergence and unconditional separation from shallow networks**
   (`superConvergenceNet`, `relu_deep_lipschitz_superconvergence`, `scaledSawtooth`,
   `deep_superconvergence_beats_shallow`): taking the median of the three shifted networks
   yields a native ReLU `Layer 1 1` of depth `2 N + 4` and `21 N + 3` neurons achieving uniform
   error at most `3 L / (2 N²)` on `[0, 1]`, unconditionally outperforming every width-`m`
   shallow ReLU network on the `1`-Lipschitz scaled sawtooth family.
-/

open scoped BigOperators

namespace RigorousNN
namespace FNN

open RigorousNN.NN
open scoped RigorousNN.NN.Layer

/-! ## 1. Extension, Greedy Delta Encoding, and Base-4 Bit Packing -/

section BitPacking

/-- Clamping onto the unit interval `[0, 1]`. -/
def clamp01 (x : ℝ) : ℝ := min 1 (max 0 x)

/-- Clamped extension of `f : ℝ → ℝ` from `[0, 1]` to all of `ℝ`. -/
def fExt (f : ℝ → ℝ) (x : ℝ) : ℝ := f (clamp01 x)

lemma clamp01_mem_Icc (x : ℝ) : clamp01 x ∈ Set.Icc (0 : ℝ) 1 :=
  ⟨le_min zero_le_one (le_max_left 0 x), min_le_left 1 _⟩

lemma clamp01_eq_self {x : ℝ} (hx : x ∈ Set.Icc (0 : ℝ) 1) : clamp01 x = x := by
  unfold clamp01
  rw [max_eq_right hx.1, min_eq_right hx.2]

/-- The clamped extension agrees with `f` on `[0, 1]`. -/
lemma fExt_eq_on_Icc (f : ℝ → ℝ) {x : ℝ} (hx : x ∈ Set.Icc (0 : ℝ) 1) :
    fExt f x = f x := by
  unfold fExt
  rw [clamp01_eq_self hx]

private lemma abs_max_sub_max_le (a x y : ℝ) : |max a x - max a y| ≤ |x - y| := by
  rw [abs_le]
  have h1 : x - y ≤ |x - y| := le_abs_self _
  have h2 : y - x ≤ |x - y| := by
    rw [← abs_neg]
    simpa [neg_sub] using le_abs_self (y - x)
  have hl : max a x ≤ max a y + |x - y| :=
    max_le (by linarith [le_max_left a y, abs_nonneg (x - y)])
      (by linarith [le_max_right a y])
  have hr : max a y ≤ max a x + |x - y| :=
    max_le (by linarith [le_max_left a x, abs_nonneg (x - y)])
      (by linarith [le_max_right a x])
  constructor <;> linarith

private lemma abs_min_sub_min_le (b x y : ℝ) : |min b x - min b y| ≤ |x - y| := by
  rw [abs_le]
  have h1 : x - y ≤ |x - y| := le_abs_self _
  have h2 : y - x ≤ |x - y| := by
    rw [← abs_neg]
    simpa [neg_sub] using le_abs_self (y - x)
  have hl : min b x - |x - y| ≤ min b y :=
    le_min (by linarith [min_le_left b x, abs_nonneg (x - y)])
      (by linarith [min_le_right b x])
  have hr : min b y - |x - y| ≤ min b x :=
    le_min (by linarith [min_le_left b y, abs_nonneg (x - y)])
      (by linarith [min_le_right b y])
  constructor <;> linarith

/-- Clamping onto `[0, 1]` is `1`-Lipschitz on `ℝ`. -/
lemma abs_clamp01_sub_le (x y : ℝ) : |clamp01 x - clamp01 y| ≤ |x - y| :=
  (abs_min_sub_min_le 1 (max 0 x) (max 0 y)).trans (abs_max_sub_max_le 0 x y)

/-- If `f` is `L`-Lipschitz on `[0, 1]`, then its clamped extension `fExt f` is `L`-Lipschitz
on all of `ℝ`. -/
lemma fExt_lipschitz {f : ℝ → ℝ} {L : ℝ} (hL : 0 ≤ L)
    (hf : ∀ x ∈ Set.Icc (0 : ℝ) 1, ∀ y ∈ Set.Icc (0 : ℝ) 1, |f x - f y| ≤ L * |x - y|)
    (x y : ℝ) : |fExt f x - fExt f y| ≤ L * |x - y| := by
  calc |fExt f x - fExt f y|
      ≤ L * |clamp01 x - clamp01 y| := hf _ (clamp01_mem_Icc x) _ (clamp01_mem_Icc y)
    _ ≤ L * |x - y| := mul_le_mul_of_nonneg_left (abs_clamp01_sub_le x y) hL

/-- Greedy `± L / N²` approximation sequence starting from `g t₀` on the fine mesh of spacing
`1 / N²`. -/
noncomputable def greedyVal (g : ℝ → ℝ) (L : ℝ) (N : ℕ) (t₀ : ℝ) : ℕ → ℝ
  | 0 => g t₀
  | j + 1 =>
    let y := greedyVal g L N t₀ j
    let b : ℝ := if y ≤ g (t₀ + ((j + 1 : ℕ) : ℝ) / (N : ℝ) ^ 2) then 1 else 0
    y + (2 * b - 1) * (L / (N : ℝ) ^ 2)

/-- The `j`-th greedy sign bit (`1` for `+ L / N²`, `0` for `- L / N²`). -/
noncomputable def greedyBit (g : ℝ → ℝ) (L : ℝ) (N : ℕ) (t₀ : ℝ) (j : ℕ) : ℝ :=
  if greedyVal g L N t₀ j ≤ g (t₀ + ((j + 1 : ℕ) : ℝ) / (N : ℝ) ^ 2) then 1 else 0

lemma greedyVal_zero (g : ℝ → ℝ) (L : ℝ) (N : ℕ) (t₀ : ℝ) :
    greedyVal g L N t₀ 0 = g t₀ := rfl

lemma greedyVal_succ (g : ℝ → ℝ) (L : ℝ) (N : ℕ) (t₀ : ℝ) (j : ℕ) :
    greedyVal g L N t₀ (j + 1) =
      greedyVal g L N t₀ j + (2 * greedyBit g L N t₀ j - 1) * (L / (N : ℝ) ^ 2) := rfl

lemma greedyBit_zero_or_one (g : ℝ → ℝ) (L : ℝ) (N : ℕ) (t₀ : ℝ) (j : ℕ) :
    greedyBit g L N t₀ j = 0 ∨ greedyBit g L N t₀ j = 1 := by
  unfold greedyBit
  split_ifs
  · exact Or.inr rfl
  · exact Or.inl rfl

/-- The `k`-th greedy value equals the initial value plus the sum of the first `k` signed
steps. -/
lemma greedyVal_eq_sum (g : ℝ → ℝ) (L : ℝ) (N : ℕ) (t₀ : ℝ) (k : ℕ) :
    greedyVal g L N t₀ k =
      greedyVal g L N t₀ 0 +
        ∑ j ∈ Finset.range k,
          (L / (N : ℝ) ^ 2) * (2 * greedyBit g L N t₀ j - 1) := by
  induction k with
  | zero => simp
  | succ k ih =>
    rw [greedyVal_succ, Finset.sum_range_succ, ih]
    ring

/-- **Greedy delta-encoding error bound.** For any globally `L`-Lipschitz function `g`, the
greedy `± L / N²` sequence tracks `g (t₀ + j / N²)` within `L / N²` at every step `j`. -/
theorem greedyVal_error {g : ℝ → ℝ} {L : ℝ} (hL : 0 ≤ L)
    (hg : ∀ x y : ℝ, |g x - g y| ≤ L * |x - y|) (N : ℕ) (t₀ : ℝ) (j : ℕ) :
    |greedyVal g L N t₀ j - g (t₀ + (j : ℝ) / (N : ℝ) ^ 2)| ≤ L / (N : ℝ) ^ 2 := by
  set step : ℝ := L / (N : ℝ) ^ 2
  have hstep_nn : 0 ≤ step := div_nonneg hL (sq_nonneg _)
  induction j with
  | zero =>
    simp only [greedyVal_zero, Nat.cast_zero, zero_div, add_zero, sub_self, abs_zero]
    exact hstep_nn
  | succ j ih =>
    set xj : ℝ := t₀ + (j : ℝ) / (N : ℝ) ^ 2
    set xj1 : ℝ := t₀ + ((j + 1 : ℕ) : ℝ) / (N : ℝ) ^ 2
    have hdx : xj1 - xj = 1 / (N : ℝ) ^ 2 := by
      dsimp [xj, xj1]
      push_cast
      ring
    have hlip : |g xj1 - g xj| ≤ step := by
      have h1 := hg xj1 xj
      rw [hdx, abs_of_nonneg (by positivity : (0 : ℝ) ≤ 1 / (N : ℝ) ^ 2)] at h1
      calc |g xj1 - g xj| ≤ L * (1 / (N : ℝ) ^ 2) := h1
        _ = step := by dsimp [step]; ring
    have hih_le := abs_le.mp ih
    have hlip_le := abs_le.mp hlip
    rw [greedyVal_succ, greedyBit]
    change |greedyVal g L N t₀ j +
        (2 * (if greedyVal g L N t₀ j ≤ g xj1 then (1 : ℝ) else 0) - 1) * step - g xj1| ≤ step
    split_ifs with hle
    · rw [abs_le]
      constructor <;> linarith
    · push Not at hle
      rw [abs_le]
      constructor <;> linarith

/-- Base-4 bit packing of bits `b j, b (j + 1), ..., b (N - 1)`:
`packBits b N j = ∑_{r = 0}^{N - j - 1} b (j + r) · 4^{-(r + 1)}`. -/
noncomputable def packBits (b : ℕ → ℝ) (N j : ℕ) : ℝ :=
  ∑ r ∈ Finset.range (N - j), b (j + r) * (1 / 4 : ℝ) ^ (r + 1)

lemma packBits_end (b : ℕ → ℝ) (N : ℕ) : packBits b N N = 0 := by
  simp [packBits]

lemma packBits_step (b : ℕ → ℝ) {N j : ℕ} (hj : j < N) :
    packBits b N j = b j / 4 + packBits b N (j + 1) / 4 := by
  unfold packBits
  have hsub : N - j = (N - (j + 1)) + 1 := by omega
  rw [hsub, Finset.sum_range_succ']
  have htail :
      ∑ k ∈ Finset.range (N - (j + 1)), b (j + (k + 1)) * (1 / 4 : ℝ) ^ (k + 1 + 1) =
        (∑ k ∈ Finset.range (N - (j + 1)), b (j + 1 + k) * (1 / 4 : ℝ) ^ (k + 1)) / 4 := by
    rw [Finset.sum_div]
    refine Finset.sum_congr rfl fun k _ => ?_
    have hk : j + (k + 1) = j + 1 + k := by omega
    rw [hk, pow_succ]
    ring
  rw [htail]
  simp only [add_zero]
  ring

private lemma sum_quarter_pow (m : ℕ) :
    ∑ r ∈ Finset.range m, (1 / 4 : ℝ) ^ (r + 1) = (1 - (1 / 4 : ℝ) ^ m) / 3 := by
  induction m with
  | zero => norm_num
  | succ m ih =>
    rw [Finset.sum_range_succ, ih, pow_succ]
    ring

lemma packBits_nonneg {b : ℕ → ℝ} (hb : ∀ i, b i = 0 ∨ b i = 1) (N j : ℕ) :
    0 ≤ packBits b N j := by
  unfold packBits
  refine Finset.sum_nonneg fun r _ => mul_nonneg ?_ (by positivity)
  rcases hb (j + r) with h | h <;> linarith

lemma packBits_le_one_third {b : ℕ → ℝ} (hb : ∀ i, b i = 0 ∨ b i = 1) (N j : ℕ) :
    packBits b N j ≤ 1 / 3 := by
  unfold packBits
  calc ∑ r ∈ Finset.range (N - j), b (j + r) * (1 / 4 : ℝ) ^ (r + 1)
      ≤ ∑ r ∈ Finset.range (N - j), (1 / 4 : ℝ) ^ (r + 1) := by
        refine Finset.sum_le_sum fun r _ => ?_
        have hbr : b (j + r) ≤ 1 := by rcases hb (j + r) with h | h <;> linarith
        nlinarith [show (0 : ℝ) ≤ (1 / 4 : ℝ) ^ (r + 1) by positivity]
    _ = (1 - (1 / 4 : ℝ) ^ (N - j)) / 3 := sum_quarter_pow (N - j)
    _ ≤ 1 / 3 := by
        have hnn : (0 : ℝ) ≤ (1 / 4 : ℝ) ^ (N - j) := by positivity
        linarith

/-- **Exact continuous base-4 bit extraction.** From `θ = packBits b N j` (`j < N`),
`ramp (6 θ - 1 / 2)` recovers the leading bit `b j` exactly and `4 θ - b j` shifts to
`packBits b N (j + 1)`. -/
theorem extractBit_eq {b : ℕ → ℝ} (hb : ∀ i, b i = 0 ∨ b i = 1) {N j : ℕ} (hj : j < N) :
    ramp (6 * packBits b N j - 1 / 2) = b j ∧
      4 * packBits b N j - ramp (6 * packBits b N j - 1 / 2) = packBits b N (j + 1) := by
  have hstep := packBits_step b hj
  have hnn := packBits_nonneg hb N (j + 1)
  have hle := packBits_le_one_third hb N (j + 1)
  have hbit : ramp (6 * packBits b N j - 1 / 2) = b j := by
    rcases hb j with h0 | h1
    · rw [hstep, h0]
      exact ramp_eq_zero_of_le_zero (by linarith)
    · rw [hstep, h1]
      exact ramp_eq_one_of_one_le (by linarith)
  refine ⟨hbit, ?_⟩
  rw [hbit, hstep]
  ring

lemma ramp_of_mem_Icc {t : ℝ} (h0 : 0 ≤ t) (h1 : t ≤ 1) : ramp t = t := by
  unfold ramp
  rw [relu_of_nonneg h0, relu_of_nonpos (by linarith)]
  ring

lemma ramp_nonneg (t : ℝ) : 0 ≤ ramp t := by
  rcases le_total t 0 with h0 | h0
  · rw [ramp_eq_zero_of_le_zero h0]
  · rcases le_total t 1 with h1 | h1
    · rw [ramp_of_mem_Icc h0 h1]
      exact h0
    · rw [ramp_eq_one_of_one_le h1]
      exact zero_le_one

lemma ramp_le_one (t : ℝ) : ramp t ≤ 1 := by
  rcases le_total t 0 with h0 | h0
  · rw [ramp_eq_zero_of_le_zero h0]
    exact zero_le_one
  · rcases le_total t 1 with h1 | h1
    · rw [ramp_of_mem_Icc h0 h1]
      exact h1
    · rw [ramp_eq_one_of_one_le h1]

/-- **Exact 1-ReLU Boolean-real product.** For a Boolean `b ∈ {0, 1}` and any `ι ∈ [0, 1]`,
`relu (ι + b - 1) = b * ι`. -/
lemma relu_bool_mul {b ι : ℝ} (hb : b = 0 ∨ b = 1) (h0 : 0 ≤ ι) (h1 : ι ≤ 1) :
    relu (ι + b - 1) = b * ι := by
  rcases hb with rfl | rfl
  · rw [relu_of_nonpos (by linarith)]
    ring
  · rw [relu_of_nonneg (by linarith)]
    ring

end BitPacking

/-! ## 2. Single-Shift Bit-Extraction Network -/

section ShiftedBitExtract

private lemma sum_append_mul {a b : ℕ} (u : Fin a → ℝ) (w : Fin b → ℝ) (z : Fin (a + b) → ℝ) :
    ∑ i : Fin (a + b), Fin.append u w i * z i =
      (∑ i : Fin a, u i * z (Fin.castAdd b i)) + (∑ j : Fin b, w j * z (Fin.natAdd a j)) := by
  rw [Fin.sum_univ_add]
  simp only [Fin.append_left, Fin.append_right]

/-- Coarse knot `t_q = shift + q / N`. -/
noncomputable def coarseKnot (shift : ℝ) (N q : ℕ) : ℝ :=
  shift + (q : ℝ) / (N : ℝ)

/-- Initial function value `g (t_q)` stored at coarse knot `q`. -/
noncomputable def coarseYInit (g : ℝ → ℝ) (shift : ℝ) (N q : ℕ) : ℝ :=
  g (coarseKnot shift N q)

/-- Base-4 packed bit code stored at coarse knot `q`. -/
noncomputable def coarseThetaInit (g : ℝ → ℝ) (L shift : ℝ) (N q : ℕ) : ℝ :=
  packBits (greedyBit g L N (coarseKnot shift N q)) N 0

/-- Scaled ramp argument for the `r`-th coarse step transition centered at `t_{r+1}` with
half-width `δ = 1 / (7 N)`. -/
noncomputable def coarseStepArg (shift : ℝ) (N r : ℕ) (x : ℝ) : ℝ :=
  (7 * (N : ℝ) / 2) * (x - (coarseKnot shift N (r + 1) - 1 / (7 * (N : ℝ))))

/-- Hidden bank of `2 N` ReLU neurons computing both halves of the `N` coarse transition ramps. -/
noncomputable def coarseRampBank (N : ℕ) (shift : ℝ) : Layer 1 (N + N) :=
  Layer.dense
    (fun _ _ => 7 * (N : ℝ) / 2)
    (Fin.append
      (fun r : Fin N =>
        -(7 * (N : ℝ) / 2) * (coarseKnot shift N (r.val + 1) - 1 / (7 * (N : ℝ))))
      (fun r : Fin N =>
        -(7 * (N : ℝ) / 2) * (coarseKnot shift N (r.val + 1) - 1 / (7 * (N : ℝ))) - 1)) ⨟
  Layer.relu

private lemma coarseRampBank_eval_left (N : ℕ) (shift x : ℝ) (r : Fin N) :
    (coarseRampBank N shift).eval (fun _ => x) (Fin.castAdd N r) =
      relu (coarseStepArg shift N r.val x) := by
  simp only [coarseRampBank, Layer.relu, Layer.eval_seq, Layer.eval_dense, Layer.eval_act,
    Fin.sum_univ_one, Fin.append_left, coarseStepArg]
  congr 1
  ring

private lemma coarseRampBank_eval_right (N : ℕ) (shift x : ℝ) (r : Fin N) :
    (coarseRampBank N shift).eval (fun _ => x) (Fin.natAdd N r) =
      relu (coarseStepArg shift N r.val x - 1) := by
  simp only [coarseRampBank, Layer.relu, Layer.eval_seq, Layer.eval_dense, Layer.eval_act,
    Fin.sum_univ_one, Fin.append_right, coarseStepArg]
  congr 1
  ring

/-- Linear readout layer mapping `(x, coarseRampBank(x))` to `(s, y₀, θ₀)`. -/
noncomputable def coarseOutLayer (g : ℝ → ℝ) (L : ℝ) (N : ℕ) (shift : ℝ) :
    Layer (1 + (N + N)) 3 :=
  Layer.dense
    (fun j =>
      match j with
      | ⟨0, _⟩ =>
        Fin.append (fun _ : Fin 1 => (N : ℝ) ^ 2)
          (Fin.append (fun _ : Fin N => -(N : ℝ)) (fun _ : Fin N => (N : ℝ)))
      | ⟨1, _⟩ =>
        Fin.append (fun _ : Fin 1 => (0 : ℝ))
          (Fin.append
            (fun r : Fin N => coarseYInit g shift N (r.val + 1) - coarseYInit g shift N r.val)
            (fun r : Fin N => -(coarseYInit g shift N (r.val + 1) - coarseYInit g shift N r.val)))
      | ⟨2, _⟩ =>
        Fin.append (fun _ : Fin 1 => (0 : ℝ))
          (Fin.append
            (fun r : Fin N =>
              coarseThetaInit g L shift N (r.val + 1) - coarseThetaInit g L shift N r.val)
            (fun r : Fin N =>
              -(coarseThetaInit g L shift N (r.val + 1) - coarseThetaInit g L shift N r.val))))
    ![-(N : ℝ) ^ 2 * shift, coarseYInit g shift N 0, coarseThetaInit g L shift N 0]

/-- Single-hidden-layer coarse lookup network (`depth = 1`, `numNeurons = 2 N`) mapping `x` to
`(s, y₀, θ₀)`. -/
noncomputable def coarseLookupNet (g : ℝ → ℝ) (L : ℝ) (N : ℕ) (shift : ℝ) : Layer 1 3 :=
  Layer.concat Layer.identity (coarseRampBank N shift) ⨟ coarseOutLayer g L N shift

lemma coarseLookupNet_isReLU (g : ℝ → ℝ) (L : ℝ) (N : ℕ) (shift : ℝ) :
    (coarseLookupNet g L N shift).IsReLU :=
  ⟨⟨trivial, ⟨trivial, rfl⟩⟩, trivial⟩

lemma coarseLookupNet_depth (g : ℝ → ℝ) (L : ℝ) (N : ℕ) (shift : ℝ) :
    (coarseLookupNet g L N shift).depth = 1 := rfl

lemma coarseLookupNet_numNeurons (g : ℝ → ℝ) (L : ℝ) (N : ℕ) (shift : ℝ) :
    (coarseLookupNet g L N shift).numNeurons = 2 * N := by
  change (0 + (0 + (N + N))) + 0 = 2 * N
  omega

private lemma sum_fin_ite_lt_telescope (F : ℕ → ℝ) {N q : ℕ} (hq : q ≤ N) :
    F 0 + ∑ r : Fin N, (F (r.val + 1) - F r.val) * (if r.val < q then (1 : ℝ) else 0) =
      F q := by
  rw [Fin.sum_univ_eq_sum_range (fun r => (F (r + 1) - F r) * if r < q then (1 : ℝ) else 0) N]
  have hsub :
      ∑ r ∈ Finset.range N, (F (r + 1) - F r) * (if r < q then (1 : ℝ) else 0) =
        ∑ r ∈ Finset.range q, (F (r + 1) - F r) := by
    rw [← Finset.sum_subset (Finset.range_mono hq)]
    · refine Finset.sum_congr rfl fun r hr => ?_
      simp [Finset.mem_range.mp hr]
    · intro r _ hrq
      simp [Finset.mem_range.not.mp hrq]
  rw [hsub, Finset.sum_range_sub]
  ring

private lemma coarseStep_eq_ite {N q : ℕ} (hN : 1 ≤ N) (shift x : ℝ)
    (hxlo : coarseKnot shift N q + 1 / (7 * (N : ℝ)) ≤ x)
    (hxhi : x ≤ coarseKnot shift N (q + 1) - 1 / (7 * (N : ℝ))) (r : Fin N) :
    ramp (coarseStepArg shift N r.val x) = if r.val < q then 1 else 0 := by
  have hN_pos : (0 : ℝ) < (N : ℝ) := Nat.cast_pos.mpr (by omega)
  have hN_ne : (N : ℝ) ≠ 0 := hN_pos.ne'
  split_ifs with hrq
  · have hle : r.val + 1 ≤ q := hrq
    have hknot : coarseKnot shift N (r.val + 1) ≤ coarseKnot shift N q := by
      unfold coarseKnot
      have hcast : ((r.val + 1 : ℕ) : ℝ) ≤ (q : ℝ) := Nat.cast_le.mpr hle
      have hdiv : ((r.val + 1 : ℕ) : ℝ) / (N : ℝ) ≤ (q : ℝ) / (N : ℝ) :=
        div_le_div_of_nonneg_right hcast hN_pos.le
      linarith
    have harg : 1 ≤ coarseStepArg shift N r.val x := by
      unfold coarseStepArg
      have h2 : 1 / (7 * (N : ℝ)) + 1 / (7 * (N : ℝ)) = 2 / (7 * (N : ℝ)) := by ring
      have hdiff : 2 / (7 * (N : ℝ)) ≤
          x - (coarseKnot shift N (r.val + 1) - 1 / (7 * (N : ℝ))) := by linarith
      have hmul := mul_le_mul_of_nonneg_left hdiff (show (0 : ℝ) ≤ 7 * (N : ℝ) / 2 by positivity)
      have h1 : (7 * (N : ℝ) / 2) * (2 / (7 * (N : ℝ))) = 1 := by
        field_simp [hN_ne]
      linarith
    exact ramp_eq_one_of_one_le harg
  · have hle : q + 1 ≤ r.val + 1 := by omega
    have hknot : coarseKnot shift N (q + 1) ≤ coarseKnot shift N (r.val + 1) := by
      unfold coarseKnot
      have hcast : ((q + 1 : ℕ) : ℝ) ≤ ((r.val + 1 : ℕ) : ℝ) := Nat.cast_le.mpr hle
      have hdiv : ((q + 1 : ℕ) : ℝ) / (N : ℝ) ≤ ((r.val + 1 : ℕ) : ℝ) / (N : ℝ) :=
        div_le_div_of_nonneg_right hcast hN_pos.le
      linarith
    have harg : coarseStepArg shift N r.val x ≤ 0 := by
      unfold coarseStepArg
      have hdiff : x - (coarseKnot shift N (r.val + 1) - 1 / (7 * (N : ℝ))) ≤ 0 := by linarith
      exact mul_nonpos_of_nonneg_of_nonpos (by positivity) hdiff
    exact ramp_eq_zero_of_le_zero harg

/-- Away from a `1 / (7 N)`-neighborhood of the coarse knots, `coarseLookupNet` exactly outputs
the local coordinate `s = N² (x - t_q)`, initial value `g (t_q)`, and packed bit code
`packBits (greedyBit g L N (t_q)) N 0`. -/
lemma coarseLookupNet_eval (g : ℝ → ℝ) (L : ℝ) {N q : ℕ} (hN : 1 ≤ N) (hq : q ≤ N)
    (shift x : ℝ)
    (hxlo : coarseKnot shift N q + 1 / (7 * (N : ℝ)) ≤ x)
    (hxhi : x ≤ coarseKnot shift N (q + 1) - 1 / (7 * (N : ℝ))) :
    (coarseLookupNet g L N shift).eval (fun _ => x) 0 =
        (N : ℝ) ^ 2 * (x - coarseKnot shift N q) ∧
      (coarseLookupNet g L N shift).eval (fun _ => x) 1 =
        greedyVal g L N (coarseKnot shift N q) 0 ∧
      (coarseLookupNet g L N shift).eval (fun _ => x) 2 =
        packBits (greedyBit g L N (coarseKnot shift N q)) N 0 := by
  have hN_ne : (N : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr (by omega)
  have hstep := coarseStep_eq_ite hN shift x hxlo hxhi
  have hrampSum : ∀ c : Fin N → ℝ,
      (∑ r : Fin N, c r * (coarseRampBank N shift).eval (fun _ => x) (Fin.castAdd N r)) +
        (∑ r : Fin N, (-c r) * (coarseRampBank N shift).eval (fun _ => x) (Fin.natAdd N r)) =
        ∑ r : Fin N, c r * (if r.val < q then (1 : ℝ) else 0) := by
    intro c
    rw [← Finset.sum_add_distrib]
    refine Finset.sum_congr rfl fun r _ => ?_
    rw [coarseRampBank_eval_left, coarseRampBank_eval_right, ← hstep r, ramp]
    ring
  refine ⟨?_, ?_, ?_⟩
  · simp only [coarseLookupNet, coarseOutLayer, Layer.eval_seq, Layer.eval_concat,
      Layer.eval_identity, Layer.eval_dense, Matrix.cons_val_zero]
    rw [sum_append_mul, sum_append_mul]
    simp only [Fin.sum_univ_one, Fin.append_left, Fin.append_right]
    have hneg :
        (∑ r : Fin N, -(N : ℝ) * (coarseRampBank N shift).eval (fun _ => x) (Fin.castAdd N r)) +
          (∑ r : Fin N, (N : ℝ) * (coarseRampBank N shift).eval (fun _ => x) (Fin.natAdd N r)) =
          ∑ r : Fin N, (-(N : ℝ)) * (if r.val < q then (1 : ℝ) else 0) := by
      simpa using hrampSum (fun _ => -(N : ℝ))
    rw [hneg]
    have htel := sum_fin_ite_lt_telescope (fun m => -((m : ℝ) * (N : ℝ))) hq
    have hdiff : ∀ r : Fin N,
        -((↑(r.val + 1) : ℝ) * (N : ℝ)) - -((r.val : ℝ) * (N : ℝ)) = -(N : ℝ) := by
      intro r
      push_cast
      ring
    simp only [Nat.cast_zero, zero_mul, neg_zero, zero_add, hdiff] at htel
    rw [htel]
    unfold coarseKnot
    field_simp [hN_ne]
    ring
  · simp only [coarseLookupNet, coarseOutLayer, Layer.eval_seq, Layer.eval_concat,
      Layer.eval_identity, Layer.eval_dense, Matrix.cons_val_one, Matrix.cons_val_zero]
    rw [sum_append_mul, sum_append_mul]
    simp only [Fin.sum_univ_one, zero_mul, zero_add, Fin.append_right]
    rw [hrampSum, add_comm]
    exact sum_fin_ite_lt_telescope (coarseYInit g shift N) hq
  · simp only [coarseLookupNet, coarseOutLayer, Layer.eval_seq, Layer.eval_concat,
      Layer.eval_identity, Layer.eval_dense, Matrix.cons_val_two, Matrix.tail_cons,
      Matrix.head_cons]
    rw [sum_append_mul, sum_append_mul]
    simp only [Fin.sum_univ_one, zero_mul, zero_add, Fin.append_right]
    rw [hrampSum, add_comm]
    exact sum_fin_ite_lt_telescope (coarseThetaInit g L shift N) hq

/-- First sub-layer of one bit-extraction step (`depth = 1`, `numNeurons = 4`): maps
`(s, y, θ)` to `(s, y, θ, b, ι)` with `b = ramp (6 θ - 1 / 2)` and `ι = ramp (s - j)`. -/
noncomputable def bitStepA (j : ℕ) : Layer 3 5 :=
  Layer.concat Layer.identity
    (Layer.dense
      ![![0, 0, 6], ![0, 0, 6], ![1, 0, 0], ![1, 0, 0]]
      ![-(1 / 2), -(3 / 2), -(j : ℝ), -(j : ℝ) - 1] ⨟
      Layer.relu) ⨟
  Layer.dense
    ![Fin.append ![1, 0, 0] ![0, 0, 0, 0],
      Fin.append ![0, 1, 0] ![0, 0, 0, 0],
      Fin.append ![0, 0, 1] ![0, 0, 0, 0],
      Fin.append ![0, 0, 0] ![1, -1, 0, 0],
      Fin.append ![0, 0, 0] ![0, 0, 1, -1]]
    0

/-- Second sub-layer of one bit-extraction step (`depth = 1`, `numNeurons = 1`): maps
`(s, y, θ, b, ι)` to `(s, y + (L / N²) (2 relu (ι + b - 1) - ι), 4 θ - b)`. -/
noncomputable def bitStepB (L : ℝ) (N : ℕ) : Layer 5 3 :=
  Layer.concat Layer.identity
    (Layer.dense (fun _ => ![0, 0, 0, 1, 1]) (fun _ => -1) ⨟ Layer.relu) ⨟
  Layer.dense
    ![Fin.append ![1, 0, 0, 0, 0] ![0],
      Fin.append ![0, 1, 0, 0, -(L / (N : ℝ) ^ 2)] ![2 * (L / (N : ℝ) ^ 2)],
      Fin.append ![0, 0, 4, -1, 0] ![0]]
    0

/-- One bit-extraction step layer (`depth = 2`, `numNeurons = 5`) on the 3-channel state
`(s, y, θ)`. -/
noncomputable def bitStepLayer (L : ℝ) (N j : ℕ) : Layer 3 3 :=
  bitStepA j ⨟ bitStepB L N

lemma bitStepLayer_isReLU (L : ℝ) (N j : ℕ) : (bitStepLayer L N j).IsReLU :=
  ⟨⟨⟨trivial, ⟨trivial, rfl⟩⟩, trivial⟩, ⟨⟨trivial, ⟨trivial, rfl⟩⟩, trivial⟩⟩

lemma bitStepLayer_depth (L : ℝ) (N j : ℕ) : (bitStepLayer L N j).depth = 2 := rfl

lemma bitStepLayer_numNeurons (L : ℝ) (N j : ℕ) : (bitStepLayer L N j).numNeurons = 5 := rfl

private lemma vec4_3 {α : Type*} (a b c d : α) : ![a, b, c, d] 3 = d := rfl
private lemma vec5_3 {α : Type*} (a b c d e : α) : ![a, b, c, d, e] 3 = d := rfl
private lemma vec5_4 {α : Type*} (a b c d e : α) : ![a, b, c, d, e] 4 = e := rfl

private lemma bitStepA_eval (j : ℕ) (v : Fin 3 → ℝ) :
    (bitStepA j).eval v 0 = v 0 ∧
      (bitStepA j).eval v 1 = v 1 ∧
      (bitStepA j).eval v 2 = v 2 ∧
      (bitStepA j).eval v 3 = ramp (6 * v 2 - 1 / 2) ∧
      (bitStepA j).eval v 4 = ramp (v 0 - (j : ℝ)) := by
  refine ⟨?_, ?_, ?_, ?_, ?_⟩
  · simp only [bitStepA, Layer.relu, Layer.eval_seq, Layer.eval_concat, Layer.eval_identity,
      Layer.eval_dense, Pi.zero_apply, add_zero, Matrix.cons_val_zero]
    rw [sum_append_mul]
    simp [Fin.sum_univ_three, Fin.sum_univ_four]
  · simp only [bitStepA, Layer.relu, Layer.eval_seq, Layer.eval_concat, Layer.eval_identity,
      Layer.eval_dense, Pi.zero_apply, add_zero, Matrix.cons_val_one, Matrix.cons_val_zero]
    rw [sum_append_mul]
    simp [Fin.sum_univ_three, Fin.sum_univ_four]
  · simp only [bitStepA, Layer.relu, Layer.eval_seq, Layer.eval_concat, Layer.eval_identity,
      Layer.eval_dense, Pi.zero_apply, add_zero, Matrix.cons_val_two, Matrix.tail_cons,
      Matrix.head_cons]
    rw [sum_append_mul]
    simp [Fin.sum_univ_three, Fin.sum_univ_four]
  · simp only [bitStepA, Layer.relu, Layer.eval_seq, Layer.eval_concat, Layer.eval_identity,
      Layer.eval_dense, Pi.zero_apply, add_zero]
    change ∑ i : Fin (3 + 4), Fin.append ![0, 0, 0] ![1, -1, 0, 0] i * _ = _
    rw [sum_append_mul]
    simp only [Fin.sum_univ_three, Fin.sum_univ_four, Fin.append_left, Fin.append_right,
      Layer.eval_act, Layer.eval_dense, vec4_3, Matrix.cons_val_zero, Matrix.cons_val_one,
      Matrix.cons_val_two, Matrix.tail_cons, Matrix.head_cons, zero_mul, one_mul, neg_mul,
      add_zero, zero_add]
    unfold ramp
    rw [← sub_eq_add_neg]
    congr 1
    congr 1
    ring
  · simp only [bitStepA, Layer.relu, Layer.eval_seq, Layer.eval_concat, Layer.eval_identity,
      Layer.eval_dense, Pi.zero_apply, add_zero]
    change ∑ i : Fin (3 + 4), Fin.append ![0, 0, 0] ![0, 0, 1, -1] i * _ = _
    rw [sum_append_mul]
    simp only [Fin.sum_univ_three, Fin.sum_univ_four, Fin.append_left, Fin.append_right,
      Layer.eval_act, Layer.eval_dense, vec4_3, Matrix.cons_val_zero, Matrix.cons_val_one,
      Matrix.cons_val_two, Matrix.tail_cons, Matrix.head_cons, zero_mul, one_mul, neg_mul,
      add_zero, zero_add]
    unfold ramp
    rw [← sub_eq_add_neg]
    congr 1
    congr 1
    ring

private lemma bitStepB_eval (L : ℝ) (N : ℕ) (u : Fin 5 → ℝ) :
    (bitStepB L N).eval u 0 = u 0 ∧
      (bitStepB L N).eval u 1 =
        u 1 + (L / (N : ℝ) ^ 2) * (2 * relu (u 4 + u 3 - 1) - u 4) ∧
      (bitStepB L N).eval u 2 = 4 * u 2 - u 3 := by
  refine ⟨?_, ?_, ?_⟩
  · simp only [bitStepB, Layer.relu, Layer.eval_seq, Layer.eval_concat, Layer.eval_identity,
      Layer.eval_dense, Pi.zero_apply, add_zero, Matrix.cons_val_zero]
    rw [sum_append_mul]
    simp [Fin.sum_univ_five]
  · simp only [bitStepB, Layer.relu, Layer.eval_seq, Layer.eval_concat, Layer.eval_identity,
      Layer.eval_dense, Pi.zero_apply, add_zero, Matrix.cons_val_one, Matrix.cons_val_zero]
    rw [sum_append_mul]
    simp only [Fin.sum_univ_five, Fin.sum_univ_one, Fin.append_left, Fin.append_right,
      Layer.eval_act, Layer.eval_dense, vec5_3, vec5_4, Matrix.cons_val_zero, Matrix.cons_val_one,
      Matrix.cons_val_two, Matrix.tail_cons, Matrix.head_cons, zero_mul, one_mul, zero_add,
      add_zero]
    have harg : u 3 + u 4 + -1 = u 4 + u 3 - 1 := by ring
    rw [harg]
    ring
  · simp only [bitStepB, Layer.relu, Layer.eval_seq, Layer.eval_concat, Layer.eval_identity,
      Layer.eval_dense, Pi.zero_apply, add_zero, Matrix.cons_val_two, Matrix.tail_cons,
      Matrix.head_cons]
    rw [sum_append_mul]
    simp only [Fin.sum_univ_five, Fin.sum_univ_one, Fin.append_left, Fin.append_right,
      vec5_3, vec5_4, Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.cons_val_two,
      Matrix.tail_cons, Matrix.head_cons, zero_mul, zero_add, add_zero]
    ring

/-- **Exact transition of `bitStepLayer`.** On state `(s, y, packBits b N j)` with `j < N`,
`bitStepLayer L N j` leaves `s` unchanged, adds `(L / N²) (2 b_j - 1) ramp (s - j)` to `y`,
and advances the packed code to `packBits b N (j + 1)`. -/
lemma bitStepLayer_eval {b : ℕ → ℝ} (hb : ∀ i, b i = 0 ∨ b i = 1)
    (L : ℝ) {N j : ℕ} (hj : j < N) (v : Fin 3 → ℝ) (hv2 : v 2 = packBits b N j) :
    (bitStepLayer L N j).eval v 0 = v 0 ∧
      (bitStepLayer L N j).eval v 1 =
        v 1 + (L / (N : ℝ) ^ 2) * (2 * b j - 1) * ramp (v 0 - (j : ℝ)) ∧
      (bitStepLayer L N j).eval v 2 = packBits b N (j + 1) := by
  have hA := bitStepA_eval j v
  have hB := bitStepB_eval L N ((bitStepA j).eval v)
  have hExt := extractBit_eq hb hj
  have hmul := relu_bool_mul (hb j) (ramp_nonneg (v 0 - (j : ℝ))) (ramp_le_one (v 0 - (j : ℝ)))
  refine ⟨?_, ?_, ?_⟩
  · change (bitStepB L N).eval ((bitStepA j).eval v) 0 = v 0
    rw [hB.1, hA.1]
  · change (bitStepB L N).eval ((bitStepA j).eval v) 1 = _
    rw [hB.2.1, hA.2.1, hA.2.2.2.1, hA.2.2.2.2, hv2, hExt.1, hmul]
    ring
  · change (bitStepB L N).eval ((bitStepA j).eval v) 2 = _
    rw [hB.2.2, hA.2.2.1, hA.2.2.2.1, hv2, hExt.2]

/-- Sequential composition of the first `m` bit-extraction steps `j = 0, ..., m - 1`. -/
noncomputable def bitExtractLoop (L : ℝ) (N : ℕ) : ℕ → Layer 3 3
  | 0 => Layer.identity
  | m + 1 => bitExtractLoop L N m ⨟ bitStepLayer L N m

lemma bitExtractLoop_isReLU (L : ℝ) (N m : ℕ) : (bitExtractLoop L N m).IsReLU := by
  induction m with
  | zero => trivial
  | succ m ih => exact ⟨ih, bitStepLayer_isReLU L N m⟩

lemma bitExtractLoop_depth (L : ℝ) (N m : ℕ) : (bitExtractLoop L N m).depth = 2 * m := by
  induction m with
  | zero => rfl
  | succ m ih =>
    change (bitExtractLoop L N m).depth + (bitStepLayer L N m).depth = 2 * (m + 1)
    rw [ih, bitStepLayer_depth]
    omega

lemma bitExtractLoop_numNeurons (L : ℝ) (N m : ℕ) :
    (bitExtractLoop L N m).numNeurons = 5 * m := by
  induction m with
  | zero => rfl
  | succ m ih =>
    change (bitExtractLoop L N m).numNeurons + (bitStepLayer L N m).numNeurons = 5 * (m + 1)
    rw [ih, bitStepLayer_numNeurons]
    omega

/-- Invariant of `bitExtractLoop L N m` for `m ≤ N`. -/
lemma bitExtractLoop_eval {b : ℕ → ℝ} (hb : ∀ i, b i = 0 ∨ b i = 1)
    (L : ℝ) {N m : ℕ} (hm : m ≤ N) (v : Fin 3 → ℝ) (hv2 : v 2 = packBits b N 0) :
    (bitExtractLoop L N m).eval v 0 = v 0 ∧
      (bitExtractLoop L N m).eval v 1 =
        v 1 + ∑ j ∈ Finset.range m,
          (L / (N : ℝ) ^ 2) * (2 * b j - 1) * ramp (v 0 - (j : ℝ)) ∧
      (bitExtractLoop L N m).eval v 2 = packBits b N m := by
  induction m with
  | zero =>
    simp [bitExtractLoop, hv2]
  | succ m ih =>
    have hprev := ih (by omega)
    have hstep := bitStepLayer_eval hb L (show m < N by omega)
      ((bitExtractLoop L N m).eval v) hprev.2.2
    refine ⟨?_, ?_, ?_⟩
    · change (bitStepLayer L N m).eval ((bitExtractLoop L N m).eval v) 0 = v 0
      rw [hstep.1, hprev.1]
    · change (bitStepLayer L N m).eval ((bitExtractLoop L N m).eval v) 1 = _
      rw [hstep.2.1, hprev.2.1, hprev.1, Finset.sum_range_succ]
      ring
    · change (bitStepLayer L N m).eval ((bitExtractLoop L N m).eval v) 2 = _
      exact hstep.2.2

/-- Linear readout selecting channel `1` (`y`) from the 3-channel state. -/
def extractSlot1 : Layer 3 1 :=
  Layer.dense (fun _ => ![0, 1, 0]) 0

private lemma extractSlot1_eval (v : Fin 3 → ℝ) : extractSlot1.eval v 0 = v 1 := by
  simp [extractSlot1, Fin.sum_univ_three]

/-- Single-shift bit-extraction ReLU network (`depth = 2 N + 1`, `numNeurons = 7 N`). -/
noncomputable def shiftedBitExtractNet (g : ℝ → ℝ) (L : ℝ) (N : ℕ) (shift : ℝ) : Layer 1 1 :=
  coarseLookupNet g L N shift ⨟ bitExtractLoop L N N ⨟ extractSlot1

lemma shiftedBitExtractNet_isReLU (g : ℝ → ℝ) (L : ℝ) (N : ℕ) (shift : ℝ) :
    (shiftedBitExtractNet g L N shift).IsReLU :=
  ⟨⟨coarseLookupNet_isReLU g L N shift, bitExtractLoop_isReLU L N N⟩, trivial⟩

lemma shiftedBitExtractNet_depth (g : ℝ → ℝ) (L : ℝ) (N : ℕ) (shift : ℝ) :
    (shiftedBitExtractNet g L N shift).depth = 2 * N + 1 := by
  change (coarseLookupNet g L N shift).depth + (bitExtractLoop L N N).depth + 0 = 2 * N + 1
  rw [coarseLookupNet_depth, bitExtractLoop_depth]
  omega

lemma shiftedBitExtractNet_numNeurons (g : ℝ → ℝ) (L : ℝ) (N : ℕ) (shift : ℝ) :
    (shiftedBitExtractNet g L N shift).numNeurons = 7 * N := by
  change (coarseLookupNet g L N shift).numNeurons + (bitExtractLoop L N N).numNeurons + 0 = 7 * N
  rw [coarseLookupNet_numNeurons, bitExtractLoop_numNeurons]
  omega

/-- On `[k, k + 1)` with `k < N`, the ramp-weighted sum of greedy steps equals the exact
linear interpolant between `greedyVal k` and `greedyVal (k + 1)`. -/
private lemma ramp_sum_eq_greedy_interp (g : ℝ → ℝ) (L : ℝ) (N : ℕ) (t₀ : ℝ)
    {k : ℕ} (hk : k < N) {s : ℝ} (hlo : (k : ℝ) ≤ s) (hhi : s ≤ (k : ℝ) + 1) :
    greedyVal g L N t₀ 0 +
        ∑ j ∈ Finset.range N,
          (L / (N : ℝ) ^ 2) * (2 * greedyBit g L N t₀ j - 1) * ramp (s - (j : ℝ)) =
      (1 - (s - (k : ℝ))) * greedyVal g L N t₀ k +
        (s - (k : ℝ)) * greedyVal g L N t₀ (k + 1) := by
  set b := greedyBit g L N t₀
  set step := L / (N : ℝ) ^ 2
  have htrunc :
      ∑ j ∈ Finset.range N, step * (2 * b j - 1) * ramp (s - (j : ℝ)) =
        ∑ j ∈ Finset.range (k + 1), step * (2 * b j - 1) * ramp (s - (j : ℝ)) := by
    symm
    refine Finset.sum_subset (Finset.range_mono (by omega)) fun j _ hj => ?_
    have hk1 : k + 1 ≤ j := by
      have : ¬ (j < k + 1) := Finset.mem_range.not.mp hj
      omega
    have hcast : ((k + 1 : ℕ) : ℝ) ≤ (j : ℝ) := Nat.cast_le.mpr hk1
    have hle : s - (j : ℝ) ≤ 0 := by push_cast at hcast; linarith
    rw [ramp_eq_zero_of_le_zero hle, mul_zero]
  rw [htrunc, Finset.sum_range_succ]
  have hpre :
      ∑ j ∈ Finset.range k, step * (2 * b j - 1) * ramp (s - (j : ℝ)) =
        ∑ j ∈ Finset.range k, step * (2 * b j - 1) := by
    refine Finset.sum_congr rfl fun j hj => ?_
    have hjk : j + 1 ≤ k := Finset.mem_range.mp hj
    have hcast : ((j + 1 : ℕ) : ℝ) ≤ (k : ℝ) := Nat.cast_le.mpr hjk
    have hge : 1 ≤ s - (j : ℝ) := by push_cast at hcast; linarith
    rw [ramp_eq_one_of_one_le hge, mul_one]
  rw [hpre, ramp_of_mem_Icc (by linarith) (by linarith)]
  have hvalk := greedyVal_eq_sum g L N t₀ k
  have hvalk1 := greedyVal_succ g L N t₀ k
  dsimp [b, step] at hvalk hvalk1 ⊢
  rw [hvalk1, hvalk]
  ring

/-- **Single-shift approximation error.** For a globally `L`-Lipschitz function `g`, wherever
`x` lies at distance at least `1 / (7 N)` inside coarse interval `[t_q, t_{q+1}]` (`q ≤ N`),
`shiftedBitExtractNet g L N shift` approximates `g x` within `3 L / (2 N²)`. -/
theorem shiftedBitExtractNet_error {g : ℝ → ℝ} {L : ℝ} (hL : 0 ≤ L)
    (hg : ∀ x y : ℝ, |g x - g y| ≤ L * |x - y|)
    {N q : ℕ} (hN : 1 ≤ N) (hq : q ≤ N) (shift x : ℝ)
    (hxlo : coarseKnot shift N q + 1 / (7 * (N : ℝ)) ≤ x)
    (hxhi : x ≤ coarseKnot shift N (q + 1) - 1 / (7 * (N : ℝ))) :
    |g x - (shiftedBitExtractNet g L N shift).eval (fun _ => x) 0| ≤
      3 * L / (2 * (N : ℝ) ^ 2) := by
  have hN_pos : (0 : ℝ) < (N : ℝ) := Nat.cast_pos.mpr (by omega)
  have hN_ne : (N : ℝ) ≠ 0 := hN_pos.ne'
  set t₀ : ℝ := coarseKnot shift N q
  set s : ℝ := (N : ℝ) ^ 2 * (x - t₀)
  have hlookup := coarseLookupNet_eval g L hN hq shift x hxlo hxhi
  have hloop := bitExtractLoop_eval (greedyBit_zero_or_one g L N t₀) L (le_refl N)
    ((coarseLookupNet g L N shift).eval (fun _ => x)) hlookup.2.2
  have heval :
      (shiftedBitExtractNet g L N shift).eval (fun _ => x) 0 =
        greedyVal g L N t₀ 0 +
          ∑ j ∈ Finset.range N,
            (L / (N : ℝ) ^ 2) * (2 * greedyBit g L N t₀ j - 1) * ramp (s - (j : ℝ)) := by
    change extractSlot1.eval
      ((bitExtractLoop L N N).eval ((coarseLookupNet g L N shift).eval (fun _ => x))) 0 = _
    rw [extractSlot1_eval, hloop.2.1, hlookup.1, hlookup.2.1]
  have hs_nonneg : 0 ≤ s := by
    dsimp [s, t₀]
    have hdx : 0 ≤ x - coarseKnot shift N q := by
      have : (0 : ℝ) < 1 / (7 * (N : ℝ)) := by positivity
      linarith
    exact mul_nonneg (sq_nonneg _) hdx
  have hs_lt_N : s < (N : ℝ) := by
    have hgap : coarseKnot shift N (q + 1) - t₀ = 1 / (N : ℝ) := by
      dsimp [t₀]
      unfold coarseKnot
      push_cast
      ring
    have hdx : x - t₀ < 1 / (N : ℝ) := by
      have : (0 : ℝ) < 1 / (7 * (N : ℝ)) := by positivity
      linarith
    calc s = (N : ℝ) ^ 2 * (x - t₀) := rfl
      _ < (N : ℝ) ^ 2 * (1 / (N : ℝ)) := mul_lt_mul_of_pos_left hdx (sq_pos_of_pos hN_pos)
      _ = (N : ℝ) := by field_simp [hN_ne]
  set k : ℕ := Nat.floor s
  have hk_le : (k : ℝ) ≤ s := Nat.floor_le hs_nonneg
  have hs_lt_k1 : s < (k : ℝ) + 1 := Nat.lt_floor_add_one s
  have hk_lt_N : k < N := by
    have : (k : ℝ) < (N : ℝ) := lt_of_le_of_lt hk_le hs_lt_N
    exact Nat.cast_lt.mp this
  rw [heval, ramp_sum_eq_greedy_interp g L N t₀ hk_lt_N hk_le hs_lt_k1.le]
  set lam : ℝ := s - (k : ℝ)
  have hlam0 : 0 ≤ lam := by dsimp [lam]; linarith
  have hlam1 : lam ≤ 1 := by dsimp [lam]; linarith
  have h1m0 : 0 ≤ 1 - lam := by linarith
  set xk : ℝ := t₀ + (k : ℝ) / (N : ℝ) ^ 2
  set xk1 : ℝ := t₀ + ((k + 1 : ℕ) : ℝ) / (N : ℝ) ^ 2
  set yk : ℝ := greedyVal g L N t₀ k
  set yk1 : ℝ := greedyVal g L N t₀ (k + 1)
  have hxk_eq : x - xk = lam / (N : ℝ) ^ 2 := by
    dsimp [xk, lam, s]
    field_simp [hN_ne]
    ring
  have hxk1_eq : xk1 - x = (1 - lam) / (N : ℝ) ^ 2 := by
    dsimp [xk1, lam, s]
    push_cast
    field_simp [hN_ne]
    ring
  have hlip1 : |g x - g xk| ≤ L * (lam / (N : ℝ) ^ 2) := by
    have h1 := hg x xk
    rw [hxk_eq, abs_of_nonneg (div_nonneg hlam0 (sq_nonneg _))] at h1
    exact h1
  have hlip2 : |g x - g xk1| ≤ L * ((1 - lam) / (N : ℝ) ^ 2) := by
    have h1 := hg x xk1
    rw [abs_sub_comm x xk1, hxk1_eq, abs_of_nonneg (div_nonneg h1m0 (sq_nonneg _))] at h1
    exact h1
  have herr1 : |g xk - yk| ≤ L / (N : ℝ) ^ 2 := by
    rw [abs_sub_comm]
    exact greedyVal_error hL hg N t₀ k
  have herr2 : |g xk1 - yk1| ≤ L / (N : ℝ) ^ 2 := by
    rw [abs_sub_comm]
    exact greedyVal_error hL hg N t₀ (k + 1)
  have hsplit : g x - ((1 - lam) * yk + lam * yk1) =
      ((1 - lam) * (g x - g xk) + lam * (g x - g xk1)) +
        ((1 - lam) * (g xk - yk) + lam * (g xk1 - yk1)) := by ring
  have hquad : lam * (1 - lam) ≤ 1 / 4 := by nlinarith [sq_nonneg (lam - 1 / 2)]
  have hstep_nn : 0 ≤ L / (N : ℝ) ^ 2 := div_nonneg hL (sq_nonneg _)
  have hpart1 : |(1 - lam) * (g x - g xk) + lam * (g x - g xk1)| ≤
      L / (2 * (N : ℝ) ^ 2) := by
    calc |(1 - lam) * (g x - g xk) + lam * (g x - g xk1)|
        ≤ |(1 - lam) * (g x - g xk)| + |lam * (g x - g xk1)| := abs_add_le _ _
      _ = (1 - lam) * |g x - g xk| + lam * |g x - g xk1| := by
          rw [abs_mul, abs_mul, abs_of_nonneg h1m0, abs_of_nonneg hlam0]
      _ ≤ (1 - lam) * (L * (lam / (N : ℝ) ^ 2)) + lam * (L * ((1 - lam) / (N : ℝ) ^ 2)) :=
          add_le_add (mul_le_mul_of_nonneg_left hlip1 h1m0)
            (mul_le_mul_of_nonneg_left hlip2 hlam0)
      _ = 2 * (lam * (1 - lam)) * (L / (N : ℝ) ^ 2) := by ring
      _ ≤ 2 * (1 / 4) * (L / (N : ℝ) ^ 2) := by nlinarith
      _ = L / (2 * (N : ℝ) ^ 2) := by ring
  have hpart2 : |(1 - lam) * (g xk - yk) + lam * (g xk1 - yk1)| ≤
      L / (N : ℝ) ^ 2 := by
    calc |(1 - lam) * (g xk - yk) + lam * (g xk1 - yk1)|
        ≤ |(1 - lam) * (g xk - yk)| + |lam * (g xk1 - yk1)| := abs_add_le _ _
      _ = (1 - lam) * |g xk - yk| + lam * |g xk1 - yk1| := by
          rw [abs_mul, abs_mul, abs_of_nonneg h1m0, abs_of_nonneg hlam0]
      _ ≤ (1 - lam) * (L / (N : ℝ) ^ 2) + lam * (L / (N : ℝ) ^ 2) :=
          add_le_add (mul_le_mul_of_nonneg_left herr1 h1m0)
            (mul_le_mul_of_nonneg_left herr2 hlam0)
      _ = L / (N : ℝ) ^ 2 := by ring
  rw [hsplit]
  calc |((1 - lam) * (g x - g xk) + lam * (g x - g xk1)) +
        ((1 - lam) * (g xk - yk) + lam * (g xk1 - yk1))|
      ≤ |(1 - lam) * (g x - g xk) + lam * (g x - g xk1)| +
          |(1 - lam) * (g xk - yk) + lam * (g xk1 - yk1)| := abs_add_le _ _
    _ ≤ L / (2 * (N : ℝ) ^ 2) + L / (N : ℝ) ^ 2 := add_le_add hpart1 hpart2
    _ = 3 * L / (2 * (N : ℝ) ^ 2) := by ring

end ShiftedBitExtract

/-! ## 3. Median-of-3 ReLU Gadget and 3-Shift Covering -/

section MedianAndCovering

/-- The median of three real numbers: `max (min a b) (min (max a b) c)`. -/
def median3 (a b c : ℝ) : ℝ := max (min a b) (min (max a b) c)

private lemma sub_relu_sub_eq_min (a b : ℝ) : a - relu (a - b) = min a b := by
  rcases le_total a b with h | h
  · rw [relu_of_nonpos (by linarith), min_eq_left h]
    ring
  · rw [relu_of_nonneg (by linarith), min_eq_right h]
    ring

private lemma add_relu_sub_eq_max (a b : ℝ) : b + relu (a - b) = max a b := by
  rcases le_total a b with h | h
  · rw [relu_of_nonpos (by linarith), max_eq_right h]
    ring
  · rw [relu_of_nonneg (by linarith), max_eq_left h]
    ring

/-- Step 1 of `median3Net`: `(a, b, c) ↦ (min a b, max a b, c)` using 1 ReLU. -/
noncomputable def medStep1 : Layer 3 3 :=
  Layer.concat Layer.identity
    (Layer.dense (fun _ => ![1, -1, 0]) 0 ⨟ Layer.relu) ⨟
  Layer.dense
    ![Fin.append ![1, 0, 0] ![-1],
      Fin.append ![0, 1, 0] ![1],
      Fin.append ![0, 0, 1] ![0]]
    0

/-- Step 2 of `median3Net`: `(u, v, c) ↦ (u, min v c)` using 1 ReLU. -/
noncomputable def medStep2 : Layer 3 2 :=
  Layer.concat Layer.identity
    (Layer.dense (fun _ => ![0, 1, -1]) 0 ⨟ Layer.relu) ⨟
  Layer.dense
    ![Fin.append ![1, 0, 0] ![0],
      Fin.append ![0, 1, 0] ![-1]]
    0

/-- Step 3 of `median3Net`: `(p, q) ↦ max p q` using 1 ReLU. -/
noncomputable def medStep3 : Layer 2 1 :=
  Layer.concat Layer.identity
    (Layer.dense (fun _ => ![1, -1]) 0 ⨟ Layer.relu) ⨟
  Layer.dense (fun _ => Fin.append ![0, 1] ![1]) 0

/-- Exact 3-neuron, depth-3 ReLU network computing `median3`. -/
noncomputable def median3Net : Layer 3 1 :=
  medStep1 ⨟ medStep2 ⨟ medStep3

lemma median3Net_isReLU : median3Net.IsReLU :=
  ⟨⟨⟨⟨trivial, ⟨trivial, rfl⟩⟩, trivial⟩, ⟨⟨trivial, ⟨trivial, rfl⟩⟩, trivial⟩⟩,
    ⟨⟨trivial, ⟨trivial, rfl⟩⟩, trivial⟩⟩

lemma median3Net_depth : median3Net.depth = 3 := rfl

lemma median3Net_numNeurons : median3Net.numNeurons = 3 := rfl

/-- `median3Net` computes `median3 (x 0) (x 1) (x 2)` exactly on all of `ℝ³`. -/
theorem median3Net_eval (x : Fin 3 → ℝ) :
    median3Net.eval x 0 = median3 (x 0) (x 1) (x 2) := by
  have h1 : medStep1.eval x 0 = min (x 0) (x 1) ∧
      medStep1.eval x 1 = max (x 0) (x 1) ∧
      medStep1.eval x 2 = x 2 := by
    refine ⟨?_, ?_, ?_⟩
    · simp only [medStep1, Layer.relu, Layer.eval_seq, Layer.eval_concat, Layer.eval_identity,
        Layer.eval_dense, Pi.zero_apply, add_zero, Matrix.cons_val_zero]
      rw [sum_append_mul]
      simp only [Fin.sum_univ_three, Fin.sum_univ_one, Fin.append_left, Fin.append_right,
        Layer.eval_act, Layer.eval_dense, Pi.zero_apply, Matrix.cons_val_zero,
        Matrix.cons_val_one, Matrix.cons_val_two, Matrix.tail_cons, Matrix.head_cons,
        one_mul, zero_mul, neg_mul, add_zero]
      rw [← sub_eq_add_neg, ← sub_eq_add_neg, sub_relu_sub_eq_min]
    · simp only [medStep1, Layer.relu, Layer.eval_seq, Layer.eval_concat, Layer.eval_identity,
        Layer.eval_dense, Pi.zero_apply, add_zero, Matrix.cons_val_one, Matrix.cons_val_zero]
      rw [sum_append_mul]
      simp only [Fin.sum_univ_three, Fin.sum_univ_one, Fin.append_left, Fin.append_right,
        Layer.eval_act, Layer.eval_dense, Pi.zero_apply, Matrix.cons_val_zero,
        Matrix.cons_val_one, Matrix.cons_val_two, Matrix.tail_cons, Matrix.head_cons,
        one_mul, zero_mul, neg_mul, add_zero, zero_add]
      rw [← sub_eq_add_neg, add_relu_sub_eq_max]
    · simp only [medStep1, Layer.relu, Layer.eval_seq, Layer.eval_concat, Layer.eval_identity,
        Layer.eval_dense, Pi.zero_apply, add_zero, Matrix.cons_val_two, Matrix.tail_cons,
        Matrix.head_cons]
      rw [sum_append_mul]
      simp [Fin.sum_univ_three]
  have h2 : ∀ u : Fin 3 → ℝ,
      medStep2.eval u 0 = u 0 ∧ medStep2.eval u 1 = min (u 1) (u 2) := by
    intro u
    refine ⟨?_, ?_⟩
    · simp only [medStep2, Layer.relu, Layer.eval_seq, Layer.eval_concat, Layer.eval_identity,
        Layer.eval_dense, Pi.zero_apply, add_zero, Matrix.cons_val_zero]
      rw [sum_append_mul]
      simp [Fin.sum_univ_three]
    · simp only [medStep2, Layer.relu, Layer.eval_seq, Layer.eval_concat, Layer.eval_identity,
        Layer.eval_dense, Pi.zero_apply, add_zero, Matrix.cons_val_one, Matrix.cons_val_zero]
      rw [sum_append_mul]
      simp only [Fin.sum_univ_three, Fin.sum_univ_one, Fin.append_left, Fin.append_right,
        Layer.eval_act, Layer.eval_dense, Pi.zero_apply, Matrix.cons_val_zero,
        Matrix.cons_val_one, Matrix.cons_val_two, Matrix.tail_cons, Matrix.head_cons,
        one_mul, zero_mul, neg_mul, add_zero, zero_add]
      rw [← sub_eq_add_neg, ← sub_eq_add_neg, sub_relu_sub_eq_min]
  have h3 : ∀ p : Fin 2 → ℝ, medStep3.eval p 0 = max (p 0) (p 1) := by
    intro p
    simp only [medStep3, Layer.relu, Layer.eval_seq, Layer.eval_concat, Layer.eval_identity,
      Layer.eval_dense, Pi.zero_apply, add_zero]
    rw [sum_append_mul]
    simp only [Fin.sum_univ_two, Fin.sum_univ_one, Fin.append_left, Fin.append_right,
      Layer.eval_act, Layer.eval_dense, Pi.zero_apply, Matrix.cons_val_zero, Matrix.cons_val_one,
      one_mul, zero_mul, neg_mul, add_zero, zero_add]
    rw [← sub_eq_add_neg, add_relu_sub_eq_max]
  change medStep3.eval (medStep2.eval (medStep1.eval x)) 0 = _
  rw [h3, (h2 _).1, (h2 _).2, h1.1, h1.2.1, h1.2.2]
  rfl

/-- **Median robustness.** If at least two of `a, b, c` lie within `ε` of `v`, then
`median3 a b c` also lies within `ε` of `v`. -/
theorem median3_error {a b c v ε : ℝ}
    (h : (|a - v| ≤ ε ∧ |b - v| ≤ ε) ∨ (|a - v| ≤ ε ∧ |c - v| ≤ ε) ∨
      (|b - v| ≤ ε ∧ |c - v| ≤ ε)) :
    |median3 a b c - v| ≤ ε := by
  have hlo : ∀ L : ℝ, ((L ≤ a ∧ L ≤ b) ∨ (L ≤ a ∧ L ≤ c) ∨ (L ≤ b ∧ L ≤ c)) →
      L ≤ median3 a b c := by
    intro L hL
    unfold median3
    rcases hL with ⟨ha, hb⟩ | ⟨ha, hc⟩ | ⟨hb, hc⟩
    · exact le_trans (le_min ha hb) (le_max_left _ _)
    · exact le_trans (le_min (le_trans ha (le_max_left a b)) hc) (le_max_right _ _)
    · exact le_trans (le_min (le_trans hb (le_max_right a b)) hc) (le_max_right _ _)
  have hhi : ∀ U : ℝ, ((a ≤ U ∧ b ≤ U) ∨ (a ≤ U ∧ c ≤ U) ∨ (b ≤ U ∧ c ≤ U)) →
      median3 a b c ≤ U := by
    intro U hU
    unfold median3
    rcases hU with ⟨ha, hb⟩ | ⟨ha, hc⟩ | ⟨hb, hc⟩
    · exact max_le (le_trans (min_le_left a b) ha)
        (le_trans (min_le_left _ c) (max_le ha hb))
    · exact max_le (le_trans (min_le_left a b) ha) (le_trans (min_le_right _ c) hc)
    · exact max_le (le_trans (min_le_right a b) hb) (le_trans (min_le_right _ c) hc)
  rw [abs_le]
  rcases h with ⟨ha, hb⟩ | ⟨ha, hc⟩ | ⟨hb, hc⟩
  · have ha' := abs_le.mp ha
    have hb' := abs_le.mp hb
    have h1 := hlo (v - ε) (Or.inl ⟨by linarith, by linarith⟩)
    have h2 := hhi (v + ε) (Or.inl ⟨by linarith, by linarith⟩)
    constructor <;> linarith
  · have ha' := abs_le.mp ha
    have hc' := abs_le.mp hc
    have h1 := hlo (v - ε) (Or.inr (Or.inl ⟨by linarith, by linarith⟩))
    have h2 := hhi (v + ε) (Or.inr (Or.inl ⟨by linarith, by linarith⟩))
    constructor <;> linarith
  · have hb' := abs_le.mp hb
    have hc' := abs_le.mp hc
    have h1 := hlo (v - ε) (Or.inr (Or.inr ⟨by linarith, by linarith⟩))
    have h2 := hhi (v + ε) (Or.inr (Or.inr ⟨by linarith, by linarith⟩))
    constructor <;> linarith

/-- The `c`-th grid shift `-c / (3 N)` for `c ∈ {0, 1, 2}`. -/
noncomputable def shiftVal (N c : ℕ) : ℝ :=
  -(c : ℝ) / (3 * (N : ℝ))

/-- `x` is well inside some coarse interval `[t_q, t_{q+1}]` (`q ≤ N`) for `shift`, avoiding
the `1 / (7 N)` transition zones around coarse knots. -/
def GoodShift (N : ℕ) (shift x : ℝ) : Prop :=
  ∃ q : ℕ, q ≤ N ∧
    coarseKnot shift N q + 1 / (7 * (N : ℝ)) ≤ x ∧
    x ≤ coarseKnot shift N (q + 1) - 1 / (7 * (N : ℝ))

private def BadShift (N c : ℕ) (x : ℝ) : Prop :=
  ∃ m : ℤ, |x - (shiftVal N c + (m : ℝ) / (N : ℝ))| < 1 / (7 * (N : ℝ))

private lemma goodShift_of_not_badShift {N c : ℕ} (hN : 1 ≤ N) (hc : c ≤ 2) {x : ℝ}
    (hx : x ∈ Set.Icc (0 : ℝ) 1) (hnb : ¬ BadShift N c x) :
    GoodShift N (shiftVal N c) x := by
  have hN_pos : (0 : ℝ) < (N : ℝ) := Nat.cast_pos.mpr (by omega)
  have hN_ne : (N : ℝ) ≠ 0 := hN_pos.ne'
  have hfar : ∀ m : ℤ,
      1 / (7 * (N : ℝ)) ≤ |x - (shiftVal N c + (m : ℝ) / (N : ℝ))| := by
    intro m
    by_contra hlt
    exact hnb ⟨m, not_le.mp hlt⟩
  set u : ℝ := (N : ℝ) * (x - shiftVal N c)
  have hu_eq : u = (N : ℝ) * x + (c : ℝ) / 3 := by
    dsimp [u]
    unfold shiftVal
    field_simp [hN_ne]
    ring
  have hu0 : 0 ≤ u := by
    rw [hu_eq]
    have hx0 : 0 ≤ (N : ℝ) * x := mul_nonneg hN_pos.le hx.1
    have hc0 : 0 ≤ (c : ℝ) / 3 := by positivity
    linarith
  have hu_lt : u < (N : ℝ) + 1 := by
    rw [hu_eq]
    have hNx : (N : ℝ) * x ≤ (N : ℝ) := by nlinarith [hx.2]
    have hc2 : (c : ℝ) ≤ 2 := by exact_mod_cast hc
    linarith
  set q : ℕ := Nat.floor u
  have hq_le_u : (q : ℝ) ≤ u := Nat.floor_le hu0
  have hu_lt_q1 : u < (q : ℝ) + 1 := Nat.lt_floor_add_one u
  have hq_le_N : q ≤ N := by
    have : (q : ℝ) < ((N + 1 : ℕ) : ℝ) := by push_cast; linarith
    have : q < N + 1 := Nat.cast_lt.mp this
    omega
  have hx_ge : coarseKnot (shiftVal N c) N q ≤ x := by
    unfold coarseKnot
    have h1 : (q : ℝ) / (N : ℝ) ≤ x - shiftVal N c := by
      rw [div_le_iff₀ hN_pos]
      dsimp [u] at hq_le_u
      linarith
    linarith
  have hx_le : x ≤ coarseKnot (shiftVal N c) N (q + 1) := by
    unfold coarseKnot
    have h1 : x - shiftVal N c < ((q + 1 : ℕ) : ℝ) / (N : ℝ) := by
      rw [lt_div_iff₀ hN_pos]
      dsimp [u] at hu_lt_q1
      push_cast
      linarith
    linarith
  have hlo : coarseKnot (shiftVal N c) N q + 1 / (7 * (N : ℝ)) ≤ x := by
    have hf := hfar (q : ℤ)
    simp only [Int.cast_natCast] at hf
    change 1 / (7 * (N : ℝ)) ≤ |x - coarseKnot (shiftVal N c) N q| at hf
    rw [abs_of_nonneg (sub_nonneg.mpr hx_ge)] at hf
    linarith
  have hhi : x ≤ coarseKnot (shiftVal N c) N (q + 1) - 1 / (7 * (N : ℝ)) := by
    have hf := hfar ((q + 1 : ℕ) : ℤ)
    simp only [Int.cast_natCast] at hf
    change 1 / (7 * (N : ℝ)) ≤ |x - coarseKnot (shiftVal N c) N (q + 1)| at hf
    rw [abs_of_nonpos (sub_nonpos.mpr hx_le)] at hf
    linarith
  exact ⟨q, hq_le_N, hlo, hhi⟩

private lemma badShift_unique {N c₁ c₂ : ℕ} (hN : 1 ≤ N) (hc₁ : c₁ ≤ 2) (hc₂ : c₂ ≤ 2)
    {x : ℝ} (h1 : BadShift N c₁ x) (h2 : BadShift N c₂ x) : c₁ = c₂ := by
  have hN_pos : (0 : ℝ) < (N : ℝ) := Nat.cast_pos.mpr (by omega)
  have hN_ne : (N : ℝ) ≠ 0 := hN_pos.ne'
  obtain ⟨m₁, hm₁⟩ := h1
  obtain ⟨m₂, hm₂⟩ := h2
  have h3N_pos : (0 : ℝ) < 3 * (N : ℝ) := by positivity
  have hscale : ∀ (c : ℕ) (m : ℤ),
      |x - (shiftVal N c + (m : ℝ) / (N : ℝ))| < 1 / (7 * (N : ℝ)) →
        |3 * (N : ℝ) * x - ((3 * m - (c : ℤ) : ℤ) : ℝ)| < 3 / 7 := by
    intro c m hm
    have hlhs : 3 * (N : ℝ) * (x - (shiftVal N c + (m : ℝ) / (N : ℝ))) =
        3 * (N : ℝ) * x - ((3 * m - (c : ℤ) : ℤ) : ℝ) := by
      unfold shiftVal
      push_cast
      field_simp [hN_ne]
      ring
    have hrhs : 3 * (N : ℝ) * (1 / (7 * (N : ℝ))) = 3 / 7 := by
      field_simp [hN_ne]
    calc |3 * (N : ℝ) * x - ((3 * m - (c : ℤ) : ℤ) : ℝ)|
        = |3 * (N : ℝ) * (x - (shiftVal N c + (m : ℝ) / (N : ℝ)))| := by rw [hlhs]
      _ = 3 * (N : ℝ) * |x - (shiftVal N c + (m : ℝ) / (N : ℝ))| := by
          rw [abs_mul, abs_of_pos h3N_pos]
      _ < 3 * (N : ℝ) * (1 / (7 * (N : ℝ))) := mul_lt_mul_of_pos_left hm h3N_pos
      _ = 3 / 7 := hrhs
  have ha := hscale c₁ m₁ hm₁
  have hb := hscale c₂ m₂ hm₂
  set z₁ : ℤ := 3 * m₁ - (c₁ : ℤ)
  set z₂ : ℤ := 3 * m₂ - (c₂ : ℤ)
  have hdiff_real : |((z₁ - z₂ : ℤ) : ℝ)| < 1 := by
    have htr : |(z₁ : ℝ) - (z₂ : ℝ)| ≤
        |3 * (N : ℝ) * x - (z₁ : ℝ)| + |3 * (N : ℝ) * x - (z₂ : ℝ)| := by
      have heq : (z₁ : ℝ) - (z₂ : ℝ) =
          -(3 * (N : ℝ) * x - (z₁ : ℝ)) + (3 * (N : ℝ) * x - (z₂ : ℝ)) := by ring
      rw [heq]
      calc |-(3 * (N : ℝ) * x - (z₁ : ℝ)) + (3 * (N : ℝ) * x - (z₂ : ℝ))|
          ≤ |-(3 * (N : ℝ) * x - (z₁ : ℝ))| + |3 * (N : ℝ) * x - (z₂ : ℝ)| := abs_add_le _ _
        _ = |3 * (N : ℝ) * x - (z₁ : ℝ)| + |3 * (N : ℝ) * x - (z₂ : ℝ)| := by rw [abs_neg]
    push_cast
    linarith
  have hdiff_int : |z₁ - z₂| < 1 := by
    exact_mod_cast hdiff_real
  have hzeq : z₁ = z₂ := by
    rw [abs_lt] at hdiff_int
    omega
  dsimp [z₁, z₂] at hzeq
  omega

/-- **3-shift covering lemma.** At every `x ∈ [0, 1]`, at least two of the three shifts
`0`, `-1 / (3 N)`, `-2 / (3 N)` place `x` at distance at least `1 / (7 N)` from all coarse
knots. -/
theorem exists_two_good_shifts {N : ℕ} (hN : 1 ≤ N) {x : ℝ} (hx : x ∈ Set.Icc (0 : ℝ) 1) :
    (GoodShift N (shiftVal N 0) x ∧ GoodShift N (shiftVal N 1) x) ∨
      (GoodShift N (shiftVal N 0) x ∧ GoodShift N (shiftVal N 2) x) ∨
      (GoodShift N (shiftVal N 1) x ∧ GoodShift N (shiftVal N 2) x) := by
  by_cases h0 : BadShift N 0 x
  · have hnb1 : ¬ BadShift N 1 x := fun h1 =>
      absurd (badShift_unique hN (by omega) (by omega) h0 h1) (by omega)
    have hnb2 : ¬ BadShift N 2 x := fun h2 =>
      absurd (badShift_unique hN (by omega) (by omega) h0 h2) (by omega)
    exact Or.inr (Or.inr
      ⟨goodShift_of_not_badShift hN (by omega) hx hnb1,
       goodShift_of_not_badShift hN (by omega) hx hnb2⟩)
  · by_cases h1 : BadShift N 1 x
    · have hnb2 : ¬ BadShift N 2 x := fun h2 =>
        absurd (badShift_unique hN (by omega) (by omega) h1 h2) (by omega)
      exact Or.inr (Or.inl
        ⟨goodShift_of_not_badShift hN (by omega) hx h0,
         goodShift_of_not_badShift hN (by omega) hx hnb2⟩)
    · exact Or.inl
        ⟨goodShift_of_not_badShift hN (by omega) hx h0,
         goodShift_of_not_badShift hN (by omega) hx h1⟩

end MedianAndCovering

/-! ## 4. Flagship Super-Convergence and Separation Theorems -/

section Flagship

/-- The full Yarotsky bit-extraction super-convergence network (`depth = 2 N + 4`,
`numNeurons = 21 N + 3`): three parallel shifted bit-extraction networks combined through the
exact 3-neuron median gadget. -/
noncomputable def superConvergenceNet (f : ℝ → ℝ) (L : ℝ) (N : ℕ) : Layer 1 1 :=
  Layer.concat
      (Layer.concat
        (shiftedBitExtractNet (fExt f) L N (shiftVal N 0))
        (shiftedBitExtractNet (fExt f) L N (shiftVal N 1)))
      (shiftedBitExtractNet (fExt f) L N (shiftVal N 2)) ⨟
    median3Net

lemma superConvergenceNet_isReLU (f : ℝ → ℝ) (L : ℝ) (N : ℕ) :
    (superConvergenceNet f L N).IsReLU :=
  ⟨⟨⟨shiftedBitExtractNet_isReLU _ _ _ _, shiftedBitExtractNet_isReLU _ _ _ _⟩,
    shiftedBitExtractNet_isReLU _ _ _ _⟩, median3Net_isReLU⟩

lemma superConvergenceNet_depth (f : ℝ → ℝ) (L : ℝ) (N : ℕ) :
    (superConvergenceNet f L N).depth = 2 * N + 4 := by
  change max (max (shiftedBitExtractNet (fExt f) L N (shiftVal N 0)).depth
      (shiftedBitExtractNet (fExt f) L N (shiftVal N 1)).depth)
      (shiftedBitExtractNet (fExt f) L N (shiftVal N 2)).depth + median3Net.depth = 2 * N + 4
  rw [shiftedBitExtractNet_depth, shiftedBitExtractNet_depth, shiftedBitExtractNet_depth,
    median3Net_depth]
  omega

lemma superConvergenceNet_numNeurons (f : ℝ → ℝ) (L : ℝ) (N : ℕ) :
    (superConvergenceNet f L N).numNeurons = 21 * N + 3 := by
  change ((shiftedBitExtractNet (fExt f) L N (shiftVal N 0)).numNeurons +
      (shiftedBitExtractNet (fExt f) L N (shiftVal N 1)).numNeurons) +
      (shiftedBitExtractNet (fExt f) L N (shiftVal N 2)).numNeurons +
      median3Net.numNeurons = 21 * N + 3
  rw [shiftedBitExtractNet_numNeurons, shiftedBitExtractNet_numNeurons,
    shiftedBitExtractNet_numNeurons, median3Net_numNeurons]
  omega

private lemma eval_superConvergenceNet (f : ℝ → ℝ) (L : ℝ) (N : ℕ) (x : ℝ) :
    (superConvergenceNet f L N).eval (fun _ => x) 0 =
      median3
        ((shiftedBitExtractNet (fExt f) L N (shiftVal N 0)).eval (fun _ => x) 0)
        ((shiftedBitExtractNet (fExt f) L N (shiftVal N 1)).eval (fun _ => x) 0)
        ((shiftedBitExtractNet (fExt f) L N (shiftVal N 2)).eval (fun _ => x) 0) := by
  change median3Net.eval
    (Fin.append
      (Fin.append
        ((shiftedBitExtractNet (fExt f) L N (shiftVal N 0)).eval (fun _ => x))
        ((shiftedBitExtractNet (fExt f) L N (shiftVal N 1)).eval (fun _ => x)))
      ((shiftedBitExtractNet (fExt f) L N (shiftVal N 2)).eval (fun _ => x))) 0 = _
  rw [median3Net_eval]
  rfl

/-- **Yarotsky (2018) Deep ReLU Super-Convergence for 1D Lipschitz Functions.**
Every `L`-Lipschitz function on `[0, 1]` is approximated uniformly within `3 L / (2 N²)` by a
native ReLU network `Layer 1 1` of depth at most `2 N + 4` and at most `21 N + 3` neurons
(`≤ 24 N` for `N ≥ 1`), quadratically breaking the shallow `Ω(L / m)` barrier. -/
theorem relu_deep_lipschitz_superconvergence (f : ℝ → ℝ) {L : ℝ} (hL : 0 ≤ L)
    (hf : ∀ x ∈ Set.Icc (0 : ℝ) 1, ∀ y ∈ Set.Icc (0 : ℝ) 1, |f x - f y| ≤ L * |x - y|)
    {N : ℕ} (hN : 1 ≤ N) :
    ∃ net : Layer 1 1, net.IsReLU ∧ net.depth ≤ 2 * N + 4 ∧ net.numNeurons ≤ 21 * N + 3 ∧
      ∀ x ∈ Set.Icc (0 : ℝ) 1,
        |f x - net.eval (fun _ => x) 0| ≤ 3 * L / (2 * (N : ℝ) ^ 2) := by
  refine ⟨superConvergenceNet f L N,
    superConvergenceNet_isReLU f L N,
    (superConvergenceNet_depth f L N).le,
    (superConvergenceNet_numNeurons f L N).le,
    fun x hx => ?_⟩
  have hlip : ∀ u v : ℝ, |fExt f u - fExt f v| ≤ L * |u - v| := fExt_lipschitz hL hf
  have herr : ∀ c : ℕ, GoodShift N (shiftVal N c) x →
      |(shiftedBitExtractNet (fExt f) L N (shiftVal N c)).eval (fun _ => x) 0 - f x| ≤
        3 * L / (2 * (N : ℝ) ^ 2) := by
    intro c ⟨q, hq, hlo, hhi⟩
    rw [abs_sub_comm, ← fExt_eq_on_Icc f hx]
    exact shiftedBitExtractNet_error hL hlip hN hq (shiftVal N c) x hlo hhi
  rw [eval_superConvergenceNet, abs_sub_comm]
  refine median3_error ?_
  rcases exists_two_good_shifts hN hx with ⟨h0, h1⟩ | ⟨h0, h2⟩ | ⟨h1, h2⟩
  · exact Or.inl ⟨herr 0 h0, herr 1 h1⟩
  · exact Or.inr (Or.inl ⟨herr 0 h0, herr 2 h2⟩)
  · exact Or.inr (Or.inr ⟨herr 1 h1, herr 2 h2⟩)

/-- The `1`-Lipschitz scaled `(k + 1)`-fold sawtooth function
`x ↦ 2^{-(k + 1)} · tent^[k + 1] x`. -/
noncomputable def scaledSawtooth (k : ℕ) (x : ℝ) : ℝ :=
  (1 / 2 : ℝ) ^ (k + 1) * tent^[k + 1] x

private lemma tent_eq_one_sub_two_abs (x : ℝ) :
    tent x = 1 - 2 * |max 0 x - 1 / 2| := by
  rcases le_total x 0 with h0 | h0
  · unfold tent
    rw [relu_of_nonpos h0, relu_of_nonpos (by linarith), max_eq_left h0]
    norm_num
  · rcases le_total x (1 / 2) with h1 | h1
    · rw [tent_of_le_half h0 h1, max_eq_right h0, abs_of_nonpos (by linarith)]
      ring
    · rw [tent_of_ge_half h1, max_eq_right h0, abs_of_nonneg (by linarith)]
      ring

private lemma abs_tent_sub_le (x y : ℝ) : |tent x - tent y| ≤ 2 * |x - y| := by
  rw [tent_eq_one_sub_two_abs x, tent_eq_one_sub_two_abs y]
  have heq : 1 - 2 * |max 0 x - 1 / 2| - (1 - 2 * |max 0 y - 1 / 2|) =
      2 * (|max 0 y - 1 / 2| - |max 0 x - 1 / 2|) := by ring
  rw [heq, abs_mul, abs_of_pos (by norm_num : (0 : ℝ) < 2)]
  have h1 : |(|max 0 y - 1 / 2| - |max 0 x - 1 / 2|)| ≤
      |(max 0 y - 1 / 2) - (max 0 x - 1 / 2)| := abs_abs_sub_abs_le _ _
  have h2 : (max 0 y - 1 / 2) - (max 0 x - 1 / 2) = max 0 y - max 0 x := by ring
  rw [h2, abs_sub_comm (max 0 y) (max 0 x)] at h1
  have h3 := h1.trans (abs_max_sub_max_le 0 x y)
  linarith

private lemma abs_tent_iterate_sub_le (n : ℕ) (x y : ℝ) :
    |tent^[n] x - tent^[n] y| ≤ (2 : ℝ) ^ n * |x - y| := by
  induction n with
  | zero => simp
  | succ n ih =>
    rw [Function.iterate_succ_apply', Function.iterate_succ_apply', pow_succ']
    calc |tent (tent^[n] x) - tent (tent^[n] y)|
        ≤ 2 * |tent^[n] x - tent^[n] y| := abs_tent_sub_le _ _
      _ ≤ 2 * ((2 : ℝ) ^ n * |x - y|) := by linarith
      _ = 2 * (2 : ℝ) ^ n * |x - y| := by ring

/-- `scaledSawtooth k` is `1`-Lipschitz on all of `ℝ` (hence on `[0, 1]`). -/
lemma scaledSawtooth_lipschitz (k : ℕ) (x y : ℝ) :
    |scaledSawtooth k x - scaledSawtooth k y| ≤ |x - y| := by
  unfold scaledSawtooth
  rw [← mul_sub, abs_mul, abs_of_nonneg (by positivity : (0 : ℝ) ≤ (1 / 2 : ℝ) ^ (k + 1))]
  calc (1 / 2 : ℝ) ^ (k + 1) * |tent^[k + 1] x - tent^[k + 1] y|
      ≤ (1 / 2 : ℝ) ^ (k + 1) * ((2 : ℝ) ^ (k + 1) * |x - y|) :=
        mul_le_mul_of_nonneg_left (abs_tent_iterate_sub_le (k + 1) x y) (by positivity)
    _ = ((1 / 2 : ℝ) * 2) ^ (k + 1) * |x - y| := by rw [mul_pow]; ring
    _ = |x - y| := by norm_num

/-- **Unconditional deep super-convergence separation on `1`-Lipschitz functions.**
For every `k : ℕ`, the function `f_k x = 2^{-(k + 1)} tent^[k + 1] x` is `1`-Lipschitz on
`[0, 1]`, every width-`m` (`m < 2^k`) single-hidden-layer ReLU network incurs error at least
`2^{-(k + 2)} = Ω(1 / m)` on `f_k`, while for every `N ≥ 1` a native deep ReLU network with at
most `24 N` neurons approximates `f_k` uniformly on `[0, 1]` within `3 / (2 N²)`. -/
theorem deep_superconvergence_beats_shallow (k : ℕ) :
    (∀ x ∈ Set.Icc (0 : ℝ) 1, ∀ y ∈ Set.Icc (0 : ℝ) 1,
      |scaledSawtooth k x - scaledSawtooth k y| ≤ |x - y|) ∧
    (∀ (m : ℕ), m < 2 ^ k → ∀ (W : Fin m → Fin 1 → ℝ) (b c : Fin m → ℝ),
      ∃ x ∈ Set.Icc (0 : ℝ) 1,
        1 / (2 : ℝ) ^ (k + 2) ≤
          |scaledSawtooth k x - (Layer.shallowScalar relu W b c).eval (fun _ => x) 0|) ∧
    (∀ (N : ℕ), 1 ≤ N →
      ∃ net : Layer 1 1, net.IsReLU ∧ net.numNeurons ≤ 24 * N ∧
        ∀ x ∈ Set.Icc (0 : ℝ) 1,
          |scaledSawtooth k x - net.eval (fun _ => x) 0| ≤ 3 / (2 * (N : ℝ) ^ 2)) := by
  refine ⟨fun x _ y _ => scaledSawtooth_lipschitz k x y, ?_, ?_⟩
  · intro m hm W b c
    obtain ⟨x, hx0, hx1, herr⟩ :=
      relu_depth_separation_shallow k m hm W b (fun j => (2 : ℝ) ^ (k + 1) * c j)
    refine ⟨x, ⟨hx0, hx1⟩, ?_⟩
    rw [sawtoothNet_eval] at herr
    have hscale :
        (Layer.shallowScalar relu W b (fun j => (2 : ℝ) ^ (k + 1) * c j)).eval (fun _ => x) 0 =
          (2 : ℝ) ^ (k + 1) * (Layer.shallowScalar relu W b c).eval (fun _ => x) 0 := by
      simp only [Layer.shallowScalar_eval, mul_assoc, ← Finset.mul_sum]
    rw [hscale] at herr
    have hrhs :
        (1 / 2 : ℝ) ^ (k + 1) *
            (tent^[k + 1] x -
              (2 : ℝ) ^ (k + 1) * (Layer.shallowScalar relu W b c).eval (fun _ => x) 0) =
          scaledSawtooth k x - (Layer.shallowScalar relu W b c).eval (fun _ => x) 0 := by
      unfold scaledSawtooth
      have h1 : (1 / 2 : ℝ) ^ (k + 1) * (2 : ℝ) ^ (k + 1) = 1 := by
        rw [← mul_pow]
        norm_num
      rw [mul_sub, ← mul_assoc, h1, one_mul]
    have hlhs : (1 / 2 : ℝ) ^ (k + 1) * (1 / 2 : ℝ) = 1 / (2 : ℝ) ^ (k + 2) := by
      rw [← pow_succ, one_div_pow]
    have hnn : (0 : ℝ) ≤ (1 / 2 : ℝ) ^ (k + 1) := by positivity
    calc 1 / (2 : ℝ) ^ (k + 2)
        = (1 / 2 : ℝ) ^ (k + 1) * (1 / 2 : ℝ) := hlhs.symm
      _ ≤ (1 / 2 : ℝ) ^ (k + 1) *
            |tent^[k + 1] x -
              (2 : ℝ) ^ (k + 1) * (Layer.shallowScalar relu W b c).eval (fun _ => x) 0| :=
          mul_le_mul_of_nonneg_left herr hnn
      _ = |(1 / 2 : ℝ) ^ (k + 1) *
            (tent^[k + 1] x -
              (2 : ℝ) ^ (k + 1) * (Layer.shallowScalar relu W b c).eval (fun _ => x) 0)| := by
          rw [abs_mul, abs_of_nonneg hnn]
      _ = |scaledSawtooth k x - (Layer.shallowScalar relu W b c).eval (fun _ => x) 0| := by
          rw [hrhs]
  · intro N hN
    have hlip : ∀ x ∈ Set.Icc (0 : ℝ) 1, ∀ y ∈ Set.Icc (0 : ℝ) 1,
        |scaledSawtooth k x - scaledSawtooth k y| ≤ 1 * |x - y| := by
      intro x _ y _
      simpa only [one_mul] using scaledSawtooth_lipschitz k x y
    obtain ⟨net, hrelu, _, hneur, herr⟩ :=
      relu_deep_lipschitz_superconvergence (scaledSawtooth k) zero_le_one hlip hN
    refine ⟨net, hrelu, by omega, fun x hx => ?_⟩
    simpa only [mul_one] using herr x hx

end Flagship

end FNN
end RigorousNN
