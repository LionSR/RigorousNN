/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
import Mathlib.Analysis.SpecialFunctions.Complex.Arg
import Mathlib.Analysis.SpecialFunctions.Trigonometric.ArctanDeriv
import RigorousNN.NN.Lipschitz
import RigorousNN.FNN.SharpUAT
import RigorousNN.NTC.SoftplusInverse

/-!
# Log-Polar Readout Layer for Neural Tensor Contractions

Formalizes Appendix D.3 (`Estimating log |z|` and `Estimating arg z`) of Sharir, Shashua &
Carleo (2022) (`arXiv:2103.10293`) natively over `RigorousNN.NN.Layer`, building on
`RigorousNN.NTC.SoftplusInverse` and `RigorousNN.FNN.SharpUAT`:

* `log_norm_eq_softplus`, `arg_eq_atan_exp` — exact log-modulus and four-quadrant phase formulas.
* `bitMulNet`, `signedBitMulNet`, `signGadgetNet` — exact ReLU sign and quadrant gating gadgets.
* `atanExpNet` — uniform `C^{1,1}` ReLU approximation of `u ↦ arctan (exp u)` on all of `ℝ`
  using the folding identity `t(u) = t(-relu(-u)) - t(-relu u) + π / 4` and `pwLinearNet`.
* `logPolarReadoutNet`, `logPolarReadoutNet_approx`, `logPolarReadoutNet_depth_le`,
  `logPolarReadoutNet_numNeurons_le` — combined `Layer 4 2` log-polar readout with explicit
  `O(log²(log(B / fMin) / ε))` depth and `O(log²(log(B / fMin) / ε) + log(1 / ε) √(1 / ε))`
  neurons.
-/

open scoped BigOperators

namespace RigorousNN
namespace NTC

open RigorousNN.NN RigorousNN.FNN
open scoped RigorousNN.NN.Layer

/-- Exact complex log-modulus identity (Eq. 3 of Sharir–Shashua–Carleo 2022). -/
theorem log_norm_eq_softplus {z : ℂ} (hre : z.re ≠ 0) (him : z.im ≠ 0) :
    Real.log ‖z‖ =
      Real.log |z.re| + (1 / 2) * softplus (2 * Real.log |z.im| - 2 * Real.log |z.re|) := by
  have hre_pos : 0 < |z.re| := abs_pos.mpr hre
  have him_pos : 0 < |z.im| := abs_pos.mpr him
  have hsq_pos : 0 < z.re ^ 2 + z.im ^ 2 := by positivity
  have hexp : Real.exp (2 * Real.log |z.im| - 2 * Real.log |z.re|) = z.im ^ 2 / z.re ^ 2 := by
    rw [Real.exp_sub, show 2 * Real.log |z.im| = Real.log (|z.im| ^ 2) by
        rw [Real.log_pow]; norm_num,
      show 2 * Real.log |z.re| = Real.log (|z.re| ^ 2) by
        rw [Real.log_pow]; norm_num,
      sq_abs, sq_abs, Real.exp_log (sq_pos_of_ne_zero him), Real.exp_log (sq_pos_of_ne_zero hre)]
  have h1p : 1 + z.im ^ 2 / z.re ^ 2 = (z.re ^ 2 + z.im ^ 2) / z.re ^ 2 := by
    field_simp [hre]
  have hnorm : ‖z‖ = Real.sqrt (z.re ^ 2 + z.im ^ 2) := by
    rw [Complex.norm_def, Complex.normSq_apply, sq, sq]
  unfold softplus
  rw [hexp, h1p, Real.log_div hsq_pos.ne' (sq_pos_of_ne_zero hre).ne',
    show Real.log (z.re ^ 2) = 2 * Real.log |z.re| by
      rw [← sq_abs, Real.log_pow]; norm_num,
    hnorm, Real.log_sqrt hsq_pos.le]
  ring

/-- Exact four-quadrant phase identity (Appendix D.3.2 of Sharir–Shashua–Carleo 2022). -/
theorem arg_eq_atan_exp {z : ℂ} (hre : z.re ≠ 0) (him : z.im ≠ 0) :
    Complex.arg z =
      (if 0 < z.re then (1 : ℝ) else -1) * (if 0 < z.im then (1 : ℝ) else -1) *
        Real.arctan (Real.exp (Real.log |z.im| - Real.log |z.re|)) +
      (if z.re < 0 then (1 : ℝ) else 0) * (if 0 < z.im then (1 : ℝ) else -1) * Real.pi := by
  have hre_pos : 0 < |z.re| := abs_pos.mpr hre
  have him_pos : 0 < |z.im| := abs_pos.mpr him
  have hz_ne : z ≠ 0 := fun h => hre (by simp [h])
  have hnorm_pos : 0 < ‖z‖ := norm_pos_iff.mpr hz_ne
  have hnorm_eq : ‖z‖ = Real.sqrt (z.re ^ 2 + z.im ^ 2) := by
    rw [Complex.norm_def, Complex.normSq_apply, sq, sq]
  set r : ℝ := |z.im| / |z.re|
  have hr_pos : 0 < r := div_pos him_pos hre_pos
  have hexp_r : Real.exp (Real.log |z.im| - Real.log |z.re|) = r := by
    rw [Real.exp_sub, Real.exp_log him_pos, Real.exp_log hre_pos]
  rw [hexp_r]
  set θ₀ : ℝ := Real.arctan r
  have hθ₀_pos : 0 < θ₀ := Real.arctan_pos.mpr hr_pos
  have hθ₀_lt : θ₀ < Real.pi / 2 := Real.arctan_lt_pi_div_two r
  have hrad : Real.sqrt (1 + r ^ 2) = ‖z‖ / |z.re| := by
    have h1 : 1 + r ^ 2 = (z.re ^ 2 + z.im ^ 2) / z.re ^ 2 := by
      dsimp [r]
      rw [div_pow, sq_abs, sq_abs]
      field_simp [hre]
    rw [h1, Real.sqrt_div (by positivity), Real.sqrt_sq_eq_abs, hnorm_eq]
  have hcos₀ : Real.cos θ₀ = |z.re| / ‖z‖ := by
    rw [Real.cos_arctan, hrad, one_div_div]
  have hsin₀ : Real.sin θ₀ = |z.im| / ‖z‖ := by
    rw [Real.sin_arctan, hrad]
    dsimp [r]
    field_simp [hre_pos.ne', hnorm_pos.ne']
  have happly : ∀ θ : ℝ, θ ∈ Set.Ioc (-Real.pi) Real.pi →
      Real.cos θ = z.re / ‖z‖ → Real.sin θ = z.im / ‖z‖ → Complex.arg z = θ := by
    intro θ hθ hc hs
    have hrepr : (‖z‖ : ℂ) * (Complex.cos θ + Complex.sin θ * Complex.I) = z := by
      apply Complex.ext
      · simp only [Complex.mul_re, Complex.ofReal_re, Complex.ofReal_im, Complex.add_re,
          Complex.I_re, Complex.I_im, mul_zero, mul_one, sub_zero, zero_mul,
          ← Complex.ofReal_cos, ← Complex.ofReal_sin, hc]
        field_simp [hnorm_pos.ne']
        ring
      · simp only [Complex.mul_im, Complex.ofReal_re, Complex.ofReal_im, Complex.add_im,
          Complex.I_re, Complex.I_im, mul_zero, mul_one, zero_mul, add_zero,
          ← Complex.ofReal_cos, ← Complex.ofReal_sin, hs]
        field_simp [hnorm_pos.ne']
        ring
    rw [← hrepr]
    exact Complex.arg_mul_cos_add_sin_mul_I hnorm_pos hθ
  rcases lt_or_gt_of_ne hre with hre_neg | hre_pos' <;>
    rcases lt_or_gt_of_ne him with him_neg | him_pos'
  · have hnot_re : ¬ (0 < z.re) := not_lt.mpr hre_neg.le
    have hnot_im : ¬ (0 < z.im) := not_lt.mpr him_neg.le
    simp only [hnot_re, hnot_im, hre_neg, ↓reduceIte]
    have hθ : (-1 : ℝ) * -1 * θ₀ + 1 * -1 * Real.pi = θ₀ - Real.pi := by ring
    rw [hθ]
    refine happly (θ₀ - Real.pi) ⟨by linarith, by linarith⟩ ?_ ?_
    · rw [Real.cos_sub_pi, hcos₀, abs_of_neg hre_neg, neg_div, neg_neg]
    · rw [Real.sin_sub_pi, hsin₀, abs_of_neg him_neg, neg_div, neg_neg]
  · have hnot_re : ¬ (0 < z.re) := not_lt.mpr hre_neg.le
    simp only [hnot_re, him_pos', hre_neg, ↓reduceIte]
    have hθ : (-1 : ℝ) * 1 * θ₀ + 1 * 1 * Real.pi = Real.pi - θ₀ := by ring
    rw [hθ]
    refine happly (Real.pi - θ₀) ⟨by linarith, by linarith⟩ ?_ ?_
    · rw [Real.cos_pi_sub, hcos₀, abs_of_neg hre_neg, neg_div, neg_neg]
    · rw [Real.sin_pi_sub, hsin₀, abs_of_pos him_pos']
  · have hnot_re : ¬ (z.re < 0) := not_lt.mpr hre_pos'.le
    have hnot_im : ¬ (0 < z.im) := not_lt.mpr him_neg.le
    simp only [hre_pos', hnot_re, hnot_im, ↓reduceIte]
    have hθ : (1 : ℝ) * -1 * θ₀ + 0 * -1 * Real.pi = -θ₀ := by ring
    rw [hθ]
    refine happly (-θ₀) ⟨by linarith, by linarith⟩ ?_ ?_
    · rw [Real.cos_neg, hcos₀, abs_of_pos hre_pos']
    · rw [Real.sin_neg, hsin₀, abs_of_neg him_neg, neg_div, neg_neg]
  · have hnot_re : ¬ (z.re < 0) := not_lt.mpr hre_pos'.le
    simp only [hre_pos', hnot_re, him_pos', ↓reduceIte]
    have hθ : (1 : ℝ) * 1 * θ₀ + 0 * 1 * Real.pi = θ₀ := by ring
    rw [hθ]
    refine happly θ₀ ⟨by linarith, by linarith⟩ ?_ ?_
    · rw [hcos₀, abs_of_pos hre_pos']
    · rw [hsin₀, abs_of_pos him_pos']


/-- Exact depth-`1`, width-`2` ReLU gate computing `b * y` for `b ∈ {0, 1}` and `|y| ≤ M`. -/
noncomputable def bitMulNet (M : ℝ) : Layer 2 1 :=
  Layer.dense ![![M, 1], ![M, -1]] ![-M, -M] ⨟
    Layer.relu ⨟
    Layer.dense (fun _ => ![1, -1]) 0

lemma bitMulNet_isReLUMLP (M : ℝ) : (bitMulNet M).IsReLUMLP :=
  ⟨⟨trivial, rfl⟩, trivial⟩

lemma bitMulNet_isReLU (M : ℝ) : (bitMulNet M).IsReLU :=
  (bitMulNet_isReLUMLP M).isReLU

lemma bitMulNet_depth (M : ℝ) : (bitMulNet M).depth = 1 := rfl

lemma bitMulNet_numNeurons (M : ℝ) : (bitMulNet M).numNeurons = 2 := rfl

lemma bitMulNet_eval (M b y : ℝ) :
    (bitMulNet M).eval ![b, y] 0 = relu (M * b + y - M) - relu (M * b - y - M) := by
  simp only [bitMulNet, Layer.relu, Layer.eval_seq, Layer.eval_dense, Layer.eval_act,
    Fin.sum_univ_two, Matrix.cons_val_zero, Matrix.cons_val_one,
    Pi.zero_apply, add_zero, one_mul, neg_mul]
  rw [show M * b + y + -M = M * b + y - M by ring,
    show M * b + -y + -M = M * b - y - M by ring]
  ring

lemma bitMulNet_eval_zero {M y : ℝ} (hy : |y| ≤ M) :
    (bitMulNet M).eval ![0, y] 0 = 0 := by
  rw [bitMulNet_eval]
  have h1 : M * 0 + y - M ≤ 0 := by linarith [(abs_le.mp hy).2]
  have h2 : M * 0 - y - M ≤ 0 := by linarith [(abs_le.mp hy).1]
  rw [relu_of_nonpos h1, relu_of_nonpos h2, sub_self]

lemma bitMulNet_eval_one (M y : ℝ) :
    (bitMulNet M).eval ![1, y] 0 = y := by
  rw [bitMulNet_eval]
  have h1 : M * 1 + y - M = y := by ring
  have h2 : M * 1 - y - M = -y := by ring
  rw [h1, h2]
  rcases le_total 0 y with hy | hy
  · rw [relu_of_nonneg hy, relu_of_nonpos (neg_nonpos.mpr hy), sub_zero]
  · rw [relu_of_nonpos hy, relu_of_nonneg (neg_nonneg.mpr hy), zero_sub, neg_neg]

/-- Exact depth-`1`, `2`-neuron ReLU gate computing `(2 * b - 1) * y` for `b ∈ {0, 1}` and
`|y| ≤ M`. -/
noncomputable def signedBitMulNet (M : ℝ) : Layer 2 1 :=
  Layer.concat (bitMulNet M) (Layer.dense (fun (_ : Fin 1) => ![0, 1]) 0) ⨟
    Layer.dense (fun (_ : Fin 1) => ![2, -1]) 0

lemma signedBitMulNet_isReLU (M : ℝ) : (signedBitMulNet M).IsReLU :=
  ⟨⟨bitMulNet_isReLU M, trivial⟩, trivial⟩

lemma signedBitMulNet_depth (M : ℝ) : (signedBitMulNet M).depth = 1 := rfl

lemma signedBitMulNet_numNeurons (M : ℝ) : (signedBitMulNet M).numNeurons = 2 := rfl

lemma signedBitMulNet_eval {M b y : ℝ} (hb : b = 0 ∨ b = 1) (hy : |y| ≤ M) :
    (signedBitMulNet M).eval ![b, y] 0 = (2 * b - 1) * y := by
  have hstep : (signedBitMulNet M).eval ![b, y] 0 = 2 * (bitMulNet M).eval ![b, y] 0 - y := by
    simp only [signedBitMulNet, Layer.eval_seq, Layer.eval_dense, Layer.eval_concat,
      Pi.zero_apply, add_zero]
    rw [Fin.sum_univ_add (a := 1) (b := 1)]
    simp only [Fin.append_left, Fin.append_right, Fin.sum_univ_one, Layer.eval_dense,
      Fin.sum_univ_two]
    change 2 * (bitMulNet M).eval ![b, y] 0 + -1 * (0 * b + 1 * y + 0) = _
    ring
  rw [hstep]
  rcases hb with rfl | rfl
  · rw [bitMulNet_eval_zero hy]
    ring
  · rw [bitMulNet_eval_one]
    ring

/-- Exact depth-`1`, `3`-neuron ReLU quadrant gadget mapping `(b_re, b_im) ∈ {0, 1}²` to
`(b_same, q_pi)` where `2 * b_same - 1 = (2 * b_re - 1) * (2 * b_im - 1)` and
`q_pi = (1 - b_re) * (2 * b_im - 1)`. -/
noncomputable def signGadgetNet : Layer 2 2 :=
  Layer.concat
      (Layer.dense ![![1, 1], ![-1, 1], ![-1, -1]] ![-1, 0, 1] ⨟ Layer.relu)
      Layer.identity ⨟
    Layer.dense ![![2, 0, 0, -1, -1], ![0, 1, -1, 0, 0]] ![1, 0]

lemma signGadgetNet_isReLU : signGadgetNet.IsReLU :=
  ⟨⟨⟨trivial, rfl⟩, trivial⟩, trivial⟩

lemma signGadgetNet_depth : signGadgetNet.depth = 1 := rfl

lemma signGadgetNet_numNeurons : signGadgetNet.numNeurons = 3 := rfl

lemma signGadgetNet_eval {bre bim : ℝ} (hre : bre = 0 ∨ bre = 1) (him : bim = 0 ∨ bim = 1) :
    ((signGadgetNet.eval ![bre, bim] 0 = 0 ∨ signGadgetNet.eval ![bre, bim] 0 = 1) ∧
      2 * signGadgetNet.eval ![bre, bim] 0 - 1 = (2 * bre - 1) * (2 * bim - 1)) ∧
    signGadgetNet.eval ![bre, bim] 1 = (1 - bre) * (2 * bim - 1) := by
  have h0 : signGadgetNet.eval ![bre, bim] 0 =
      1 - bre - bim + 2 * relu (bre + bim - 1) := by
    simp only [signGadgetNet, Layer.relu, Layer.eval_seq, Layer.eval_dense, Layer.eval_concat,
      Layer.eval_identity, Matrix.cons_val_zero]
    rw [Fin.sum_univ_add (a := 3) (b := 2)]
    simp only [Fin.append_left, Fin.append_right, Fin.sum_univ_three, Fin.sum_univ_two,
      Layer.eval_act, Layer.eval_dense]
    change (2 * relu (1 * bre + 1 * bim + -1) + 0 * _ + 0 * _) +
      (-1 * bre + -1 * bim) + 1 = _
    rw [show 1 * bre + 1 * bim + -1 = bre + bim - 1 by ring]
    ring
  have h1 : signGadgetNet.eval ![bre, bim] 1 =
      relu (bim - bre) - relu (1 - bre - bim) := by
    simp only [signGadgetNet, Layer.relu, Layer.eval_seq, Layer.eval_dense, Layer.eval_concat,
      Layer.eval_identity, Matrix.cons_val_one, Matrix.cons_val_zero]
    rw [Fin.sum_univ_add (a := 3) (b := 2)]
    simp only [Fin.append_left, Fin.append_right, Fin.sum_univ_three, Fin.sum_univ_two,
      Layer.eval_act, Layer.eval_dense]
    change (0 * _ + 1 * relu (-1 * bre + 1 * bim + 0) + -1 * relu (-1 * bre + -1 * bim + 1)) +
      (0 * bre + 0 * bim) + 0 = _
    rw [show -1 * bre + 1 * bim + 0 = bim - bre by ring,
      show -1 * bre + -1 * bim + 1 = 1 - bre - bim by ring]
    ring
  rw [h0, h1]
  rcases hre with rfl | rfl <;> rcases him with rfl | rfl <;>
    simp [relu] <;> norm_num


/-! ## 4. Uniform `C^{1,1}` ReLU Approximation of `arctan (exp u)` -/

/-- The log-ratio phase function `u ↦ arctan (exp u)`. -/
noncomputable def atanExp (u : ℝ) : ℝ :=
  Real.arctan (Real.exp u)

lemma atanExp_zero : atanExp 0 = Real.pi / 4 := by
  simp [atanExp]

lemma atanExp_pos (u : ℝ) : 0 < atanExp u :=
  Real.arctan_pos.mpr (Real.exp_pos u)

lemma atanExp_nonneg (u : ℝ) : 0 ≤ atanExp u :=
  (atanExp_pos u).le

lemma atanExp_lt_pi_div_two (u : ℝ) : atanExp u < Real.pi / 2 :=
  Real.arctan_lt_pi_div_two (Real.exp u)

/-- Symmetry identity `arctan (exp u) + arctan (exp (-u)) = π / 2`. -/
lemma atanExp_symm (u : ℝ) : atanExp u + atanExp (-u) = Real.pi / 2 := by
  unfold atanExp
  rw [Real.exp_neg, Real.arctan_inv_of_pos (Real.exp_pos u)]
  ring

/-- Tail bound `arctan (exp u) ≤ exp u` on all of `ℝ`. -/
lemma atanExp_le_exp (u : ℝ) : atanExp u ≤ Real.exp u := by
  have harctan : ∀ t : ℝ, 0 ≤ t → Real.arctan t ≤ t := by
    intro t ht
    have hd : ∀ s ∈ Set.Icc (0 : ℝ) t,
        HasDerivWithinAt (fun x => x - Real.arctan x) (1 - 1 / (1 + s ^ 2)) (Set.Icc 0 t) s :=
      fun s _ => ((hasDerivAt_id s).sub (Real.hasDerivAt_arctan s)).hasDerivWithinAt
    have hnn : ∀ s ∈ Set.Icc (0 : ℝ) t, 0 ≤ 1 - 1 / (1 + s ^ 2) := by
      intro s _
      have h1 : 1 / (1 + s ^ 2) ≤ 1 := by
        rw [div_le_one (by positivity)]
        linarith [sq_nonneg s]
      linarith
    have hmono := monotoneOn_of_hasDerivWithinAt_nonneg (convex_Icc (0 : ℝ) t)
      (fun s hs => (hd s hs).continuousWithinAt)
      (fun s hs => ((hasDerivAt_id s).sub (Real.hasDerivAt_arctan s)).hasDerivWithinAt)
      (fun s hs => hnn s (interior_subset hs))
    have h0t := hmono ⟨le_rfl, ht⟩ ⟨ht, le_rfl⟩ ht
    simpa only [Real.arctan_zero, sub_zero, sub_nonneg] using h0t
  exact harctan (Real.exp u) (Real.exp_pos u).le

/-- Exact derivative of `atanExp`: `(atanExp)'(u) = 1 / (exp u + exp (-u))`. -/
lemma hasDerivAt_atanExp (u : ℝ) :
    HasDerivAt atanExp (1 / (Real.exp u + Real.exp (-u))) u := by
  unfold atanExp
  have h := (Real.hasDerivAt_exp u).arctan
  convert h using 1
  have hmul : Real.exp u * Real.exp (-u) = 1 := by
    rw [← Real.exp_add, add_neg_cancel, Real.exp_zero]
  have h1 : 0 < 1 + Real.exp u ^ 2 := by positivity
  have h2 : 0 < Real.exp u + Real.exp (-u) := add_pos (Real.exp_pos u) (Real.exp_pos (-u))
  rw [one_div_mul_eq_div, div_eq_div_iff h2.ne' h1.ne']
  nlinarith [hmul]

/-- `atanExp` is `(1 / 2)`-Lipschitz on all of `ℝ`. -/
lemma atanExp_lipschitz (u v : ℝ) : |atanExp u - atanExp v| ≤ (1 / 2) * |u - v| := by
  have hbound : ∀ t ∈ Set.Icc (min u v) (max u v),
      ‖1 / (Real.exp t + Real.exp (-t))‖ ≤ (1 / 2 : ℝ) := by
    intro t _
    have hamgm : 2 ≤ Real.exp t + Real.exp (-t) := by
      have hmul : Real.exp t * Real.exp (-t) = 1 := by
        rw [← Real.exp_add, add_neg_cancel, Real.exp_zero]
      have hsq : 0 ≤ (Real.exp t - 1) ^ 2 * Real.exp (-t) :=
        mul_nonneg (sq_nonneg _) (Real.exp_pos _).le
      nlinarith
    have hpos : 0 < Real.exp t + Real.exp (-t) := by linarith
    rw [Real.norm_eq_abs, abs_of_pos (one_div_pos.mpr hpos)]
    exact one_div_le_one_div_of_le (by norm_num) hamgm
  have hmvt := (convex_Icc (min u v) (max u v)).norm_image_sub_le_of_norm_hasDerivWithin_le
    (fun t _ => (hasDerivAt_atanExp t).hasDerivWithinAt) hbound
    ⟨min_le_right u v, le_max_right u v⟩ ⟨min_le_left u v, le_max_left u v⟩
  simpa only [Real.norm_eq_abs] using hmvt

/-- `(atanExp)'` is `(1 / 2)`-Lipschitz on all of `ℝ` (`C^{1,1}` smoothness). -/
theorem atanExp_deriv_lipschitz (u v : ℝ) :
    |1 / (Real.exp u + Real.exp (-u)) - 1 / (Real.exp v + Real.exp (-v))| ≤
      (1 / 2) * |u - v| := by
  let g' : ℝ → ℝ := fun t => 1 / (Real.exp t + Real.exp (-t))
  let g'' : ℝ → ℝ := fun t => -(Real.exp t - Real.exp (-t)) / (Real.exp t + Real.exp (-t)) ^ 2
  have hderiv : ∀ t : ℝ, HasDerivAt g' (g'' t) t := by
    intro t
    have hden_pos : 0 < Real.exp t + Real.exp (-t) :=
      add_pos (Real.exp_pos t) (Real.exp_pos (-t))
    have hneg : HasDerivAt (fun s => Real.exp (-s)) (-Real.exp (-t)) t := by
      simpa using (hasDerivAt_neg t).exp
    have hsum : HasDerivAt (fun s => Real.exp s + Real.exp (-s))
        (Real.exp t - Real.exp (-t)) t := by
      simpa [sub_eq_add_neg] using (Real.hasDerivAt_exp t).fun_add hneg
    have hinv := hsum.inv hden_pos.ne'
    convert hinv using 1
    funext s
    simp [g', one_div]
  have hbound : ∀ t ∈ Set.Icc (min u v) (max u v), ‖g'' t‖ ≤ (1 / 2 : ℝ) := by
    intro t _
    have hamgm : 2 ≤ Real.exp t + Real.exp (-t) := by
      have hmul : Real.exp t * Real.exp (-t) = 1 := by
        rw [← Real.exp_add, add_neg_cancel, Real.exp_zero]
      have hsq : 0 ≤ (Real.exp t - 1) ^ 2 * Real.exp (-t) :=
        mul_nonneg (sq_nonneg _) (Real.exp_pos _).le
      nlinarith
    have hpos : 0 < Real.exp t + Real.exp (-t) := by linarith
    have habs : |Real.exp t - Real.exp (-t)| ≤ Real.exp t + Real.exp (-t) := by
      rw [abs_le]
      constructor <;> linarith [Real.exp_pos t, Real.exp_pos (-t)]
    rw [Real.norm_eq_abs]
    dsimp [g'']
    rw [abs_div, abs_neg, abs_of_pos (sq_pos_of_pos hpos)]
    calc |Real.exp t - Real.exp (-t)| / (Real.exp t + Real.exp (-t)) ^ 2
        ≤ (Real.exp t + Real.exp (-t)) / (Real.exp t + Real.exp (-t)) ^ 2 :=
          div_le_div_of_nonneg_right habs (sq_nonneg _)
      _ = 1 / (Real.exp t + Real.exp (-t)) := by field_simp [hpos.ne']
      _ ≤ 1 / 2 := one_div_le_one_div_of_le (by norm_num) hamgm
  have hmvt := (convex_Icc (min u v) (max u v)).norm_image_sub_le_of_norm_hasDerivWithin_le
    (fun t _ => (hderiv t).hasDerivWithinAt) hbound
    ⟨min_le_right u v, le_max_right u v⟩ ⟨min_le_left u v, le_max_left u v⟩
  simpa only [g', Real.norm_eq_abs] using hmvt

/-- Exact global ReLU-symmetry decomposition of `atanExp` on all of `ℝ`:
`atanExp u = atanExp (-relu (-u)) - atanExp (-relu u) + π / 4`. -/
theorem atanExp_eq_relu_decomp (u : ℝ) :
    atanExp u = atanExp (-relu (-u)) - atanExp (-relu u) + Real.pi / 4 := by
  rcases le_total u 0 with hu | hu
  · rw [relu_of_nonpos hu, relu_of_nonneg (neg_nonneg.mpr hu), neg_neg, neg_zero, atanExp_zero]
    ring
  · rw [relu_of_nonneg hu, relu_of_nonpos (neg_nonpos.mpr hu), neg_zero, atanExp_zero]
    linarith [atanExp_symm u]

/-- Depth-`1`, `2`-neuron ReLU clamp mapping `u ↦ max (-a) (-relu (-u)) ∈ [-a, 0]`. -/
noncomputable def clampNegLayer (a : ℝ) : Layer 1 1 :=
  Layer.dense ![![-1], ![-1]] ![0, -a] ⨟
    Layer.relu ⨟
    Layer.dense (fun _ => ![-1, 1]) 0

lemma clampNegLayer_isReLUMLP (a : ℝ) : (clampNegLayer a).IsReLUMLP :=
  ⟨⟨trivial, rfl⟩, trivial⟩

lemma clampNegLayer_isReLU (a : ℝ) : (clampNegLayer a).IsReLU :=
  (clampNegLayer_isReLUMLP a).isReLU

lemma clampNegLayer_depth (a : ℝ) : (clampNegLayer a).depth = 1 := rfl

lemma clampNegLayer_numNeurons (a : ℝ) : (clampNegLayer a).numNeurons = 2 := rfl

lemma clampNegLayer_eval {a : ℝ} (ha : 0 ≤ a) (u : ℝ) :
    (clampNegLayer a).eval (fun _ => u) 0 = max (-a) (-relu (-u)) := by
  have heval : (clampNegLayer a).eval (fun _ => u) 0 = -relu (-u) + relu (-u - a) := by
    simp only [clampNegLayer, Layer.relu, Layer.eval_seq, Layer.eval_dense, Layer.eval_act,
      Fin.sum_univ_two, Fin.sum_univ_one, Matrix.cons_val_zero, Matrix.cons_val_one,
      Pi.zero_apply, add_zero, one_mul, neg_mul]
    rw [show -u + -a = -u - a by ring]
  rw [heval]
  rcases le_total 0 u with hu | hu
  · have h1 : -u ≤ 0 := by linarith
    have h2 : -u - a ≤ 0 := by linarith
    rw [relu_of_nonpos h1, relu_of_nonpos h2, neg_zero, add_zero, max_eq_right (by linarith)]
  · rcases le_total (-a) u with hau | hau
    · have h1 : 0 ≤ -u := by linarith
      have h2 : -u - a ≤ 0 := by linarith
      rw [relu_of_nonneg h1, relu_of_nonpos h2, neg_neg, add_zero, max_eq_right hau]
    · have h1 : 0 ≤ -u := by linarith
      have h2 : 0 ≤ -u - a := by linarith
      rw [relu_of_nonneg h1, relu_of_nonneg h2, max_eq_left (by linarith)]
      ring

/-- Depth-`2`, `(N + 2)`-neuron ReLU MLP approximating `atanExp (-relu (-u))` on all of `ℝ`
by clamping `u` to `[-a, 0]` and applying `pwLinearNet (-a) 0 atanExp N`. -/
noncomputable def atanExpHalfNet (a : ℝ) (N : ℕ) : Layer 1 1 :=
  clampNegLayer a ⨟ pwLinearNet (-a) 0 atanExp N

lemma atanExpHalfNet_isReLUMLP (a : ℝ) (N : ℕ) : (atanExpHalfNet a N).IsReLUMLP :=
  (clampNegLayer_isReLUMLP a).seq (pwLinearNet_isReLUMLP (-a) 0 atanExp N)

lemma atanExpHalfNet_isReLU (a : ℝ) (N : ℕ) : (atanExpHalfNet a N).IsReLU :=
  (atanExpHalfNet_isReLUMLP a N).isReLU

lemma atanExpHalfNet_depth (a : ℝ) (N : ℕ) : (atanExpHalfNet a N).depth = 2 := rfl

lemma atanExpHalfNet_numNeurons (a : ℝ) (N : ℕ) : (atanExpHalfNet a N).numNeurons = N + 2 := by
  change (clampNegLayer a).numNeurons + (pwLinearNet (-a) 0 atanExp N).numNeurons = N + 2
  rw [clampNegLayer_numNeurons, pwLinearNet_numNeurons]
  omega

/-- Uniform approximation of `atanExp (-relu (-u))` on all of `ℝ` by `atanExpHalfNet`. -/
theorem atanExpHalfNet_approx {a : ℝ} (ha : 0 < a) {N : ℕ} (hN : 1 ≤ N) (u : ℝ) :
    |atanExp (-relu (-u)) - (atanExpHalfNet a N).eval (fun _ => u) 0| ≤
      Real.exp (-a) + a ^ 2 / (16 * (N : ℝ) ^ 2) := by
  set t : ℝ := max (-a) (-relu (-u))
  have ht_mem : t ∈ Set.Icc (-a) 0 := by
    refine ⟨le_max_left _ _, max_le (by linarith) ?_⟩
    linarith [relu_nonneg (-u)]
  have hclamp : (clampNegLayer a).eval (fun _ => u) = fun _ => t := by
    funext i
    fin_cases i
    exact clampNegLayer_eval ha.le u
  have heval : (atanExpHalfNet a N).eval (fun _ => u) 0 =
      (pwLinearNet (-a) 0 atanExp N).eval (fun _ => t) 0 := by
    simp only [atanExpHalfNet, Layer.eval_seq, hclamp]
  have hpw := (relu_oneDim_c1_lip_quadratic (a := -a) (b := 0) (by linarith) atanExp
    (fun s => 1 / (Real.exp s + Real.exp (-s)))
    (fun s _ => hasDerivAt_atanExp s)
    (by norm_num : (0 : ℝ) ≤ 1 / 2)
    (fun x _ y _ => atanExp_deriv_lipschitz x y) hN).2.2.2 t ht_mem
  have hpw' : |atanExp t - (pwLinearNet (-a) 0 atanExp N).eval (fun _ => t) 0| ≤
      a ^ 2 / (16 * (N : ℝ) ^ 2) := by
    convert hpw using 1
    ring
  have htail : |atanExp (-relu (-u)) - atanExp t| ≤ Real.exp (-a) := by
    by_cases hge : -a ≤ -relu (-u)
    · have ht_eq : t = -relu (-u) := max_eq_right hge
      rw [ht_eq, sub_self, abs_zero]
      exact (Real.exp_pos (-a)).le
    · push Not at hge
      have ht_eq : t = -a := max_eq_left hge.le
      rw [ht_eq]
      have h1 : 0 ≤ atanExp (-relu (-u)) := atanExp_nonneg _
      have h2 : atanExp (-relu (-u)) ≤ atanExp (-a) := by
        unfold atanExp
        exact Real.arctan_mono (Real.exp_le_exp.mpr hge.le)
      have h3 : atanExp (-a) ≤ Real.exp (-a) := atanExp_le_exp (-a)
      rw [abs_of_nonpos (by linarith)]
      linarith
  rw [heval]
  calc |atanExp (-relu (-u)) - (pwLinearNet (-a) 0 atanExp N).eval (fun _ => t) 0|
      = |(atanExp (-relu (-u)) - atanExp t) +
          (atanExp t - (pwLinearNet (-a) 0 atanExp N).eval (fun _ => t) 0)| := by ring_nf
    _ ≤ |atanExp (-relu (-u)) - atanExp t| +
          |atanExp t - (pwLinearNet (-a) 0 atanExp N).eval (fun _ => t) 0| := abs_add_le _ _
    _ ≤ Real.exp (-a) + a ^ 2 / (16 * (N : ℝ) ^ 2) := add_le_add htail hpw'

/-- Pure depth-`2` ReLU MLP approximating `atanExp u = arctan (exp u)` uniformly within `ε`
on the entire real line `ℝ`. -/
noncomputable def atanExpNet (ε : ℝ) : Layer 1 1 :=
  let a := Real.log (4 / ε)
  let N := Nat.ceil (a / Real.sqrt ε) + 1
  Layer.dense ![![1], ![-1]] 0 ⨟
    Layer.par (atanExpHalfNet a N) (atanExpHalfNet a N) ⨟
    Layer.dense (fun _ => ![1, -1]) (fun _ => Real.pi / 4)

lemma atanExpNet_isReLUMLP (ε : ℝ) : (atanExpNet ε).IsReLUMLP :=
  ⟨⟨trivial, (atanExpHalfNet_isReLUMLP _ _).par (atanExpHalfNet_isReLUMLP _ _)⟩, trivial⟩

lemma atanExpNet_isReLU (ε : ℝ) : (atanExpNet ε).IsReLU :=
  (atanExpNet_isReLUMLP ε).isReLU

lemma atanExpNet_depth (ε : ℝ) : (atanExpNet ε).depth = 2 := rfl

lemma atanExpNet_numNeurons (ε : ℝ) :
    (atanExpNet ε).numNeurons =
      2 * (Nat.ceil (Real.log (4 / ε) / Real.sqrt ε) + 1) + 4 := by
  unfold atanExpNet
  change 0 + ((atanExpHalfNet _ _).numNeurons + (atanExpHalfNet _ _).numNeurons) + 0 = _
  rw [atanExpHalfNet_numNeurons]
  ring

/-- **Uniform `C^{1,1}` ReLU approximation of `arctan (exp u)` on all of `ℝ`.** For every
`0 < ε ≤ 1`, `atanExpNet ε` is a depth-`2` ReLU MLP with
`2 (⌈log(4 / ε) / √ε⌉₊ + 1) + 4` neurons approximating `atanExp` uniformly within `ε` on `ℝ`. -/
theorem atanExpNet_approx {ε : ℝ} (hε : 0 < ε) (hε1 : ε ≤ 1) :
    (atanExpNet ε).IsReLU ∧
    (atanExpNet ε).depth ≤ 3 ∧
    (atanExpNet ε).numNeurons ≤
      2 * (Nat.ceil (Real.log (4 / ε) / Real.sqrt ε) + 1) + 6 ∧
    ∀ u : ℝ, |atanExp u - (atanExpNet ε).eval (fun _ => u) 0| ≤ ε := by
  refine ⟨atanExpNet_isReLU ε, by rw [atanExpNet_depth]; omega,
    by rw [atanExpNet_numNeurons]; omega, fun u => ?_⟩
  set a : ℝ := Real.log (4 / ε)
  set N : ℕ := Nat.ceil (a / Real.sqrt ε) + 1
  have ha_pos : 0 < a := Real.log_pos (by rw [one_lt_div hε]; linarith)
  have hN1 : 1 ≤ N := by omega
  have hin : (Layer.dense ![![1], ![-1]] 0).eval (fun _ => u) =
      Fin.append (fun _ : Fin 1 => u) (fun _ : Fin 1 => -u) := by
    funext i
    fin_cases i
    · simp only [Layer.eval_dense, Fin.sum_univ_one, Fin.mk_zero, Matrix.cons_val_zero, one_mul,
        Pi.zero_apply, add_zero]
      rfl
    · simp only [Layer.eval_dense, Fin.sum_univ_one, Fin.mk_one, Matrix.cons_val_one,
        Matrix.cons_val_zero, neg_mul, one_mul, Pi.zero_apply, add_zero]
      rfl
  have heval : (atanExpNet ε).eval (fun _ => u) 0 =
      (atanExpHalfNet a N).eval (fun _ => u) 0 -
        (atanExpHalfNet a N).eval (fun _ => -u) 0 + Real.pi / 4 := by
    change (Layer.dense (fun _ => ![1, -1]) (fun _ => Real.pi / 4)).eval
      ((Layer.par (atanExpHalfNet a N) (atanExpHalfNet a N)).eval
        ((Layer.dense ![![1], ![-1]] 0).eval (fun _ => u))) 0 = _
    rw [hin, Layer.eval_par_append, Layer.eval_dense, Fin.sum_univ_add (a := 1) (b := 1)]
    simp only [Fin.append_left, Fin.append_right, Fin.sum_univ_one]
    change 1 * (atanExpHalfNet a N).eval (fun _ => u) 0 +
      -1 * (atanExpHalfNet a N).eval (fun _ => -u) 0 + Real.pi / 4 = _
    ring
  have h1 := atanExpHalfNet_approx ha_pos hN1 u
  have h2 := atanExpHalfNet_approx ha_pos hN1 (-u)
  rw [neg_neg] at h2
  have hexp_a : Real.exp (-a) = ε / 4 := by
    dsimp [a]
    rw [Real.exp_neg, Real.exp_log (by positivity), inv_div]
  have hN_ge : a / Real.sqrt ε ≤ (N : ℝ) := by
    have hceil : a / Real.sqrt ε ≤ (Nat.ceil (a / Real.sqrt ε) : ℝ) := Nat.le_ceil _
    have hsucc : (Nat.ceil (a / Real.sqrt ε) : ℝ) ≤ (N : ℝ) := by
      dsimp [N]; push_cast; linarith
    exact hceil.trans hsucc
  have hquad : a ^ 2 / (16 * (N : ℝ) ^ 2) ≤ ε / 16 := by
    have hsqrt_pos : 0 < Real.sqrt ε := Real.sqrt_pos.mpr hε
    have ha_le : a ≤ (N : ℝ) * Real.sqrt ε := (div_le_iff₀ hsqrt_pos).mp hN_ge
    have ha_sq : a ^ 2 ≤ (N : ℝ) ^ 2 * ε := by
      calc a ^ 2 ≤ ((N : ℝ) * Real.sqrt ε) ^ 2 := sq_le_sq' (by linarith) ha_le
        _ = (N : ℝ) ^ 2 * (Real.sqrt ε) ^ 2 := mul_pow _ _ _
        _ = (N : ℝ) ^ 2 * ε := by rw [Real.sq_sqrt hε.le]
    have hN_pos : (0 : ℝ) < (N : ℝ) := Nat.cast_pos.mpr (by omega)
    rw [div_le_iff₀ (by positivity)]
    linarith
  rw [atanExp_eq_relu_decomp u, heval]
  have hdiff : (atanExp (-relu (-u)) - atanExp (-relu u) + Real.pi / 4) -
      ((atanExpHalfNet a N).eval (fun _ => u) 0 -
        (atanExpHalfNet a N).eval (fun _ => -u) 0 + Real.pi / 4) =
      (atanExp (-relu (-u)) - (atanExpHalfNet a N).eval (fun _ => u) 0) -
        (atanExp (-relu u) - (atanExpHalfNet a N).eval (fun _ => -u) 0) := by ring
  rw [hdiff]
  calc |(atanExp (-relu (-u)) - (atanExpHalfNet a N).eval (fun _ => u) 0) -
          (atanExp (-relu u) - (atanExpHalfNet a N).eval (fun _ => -u) 0)|
      ≤ |atanExp (-relu (-u)) - (atanExpHalfNet a N).eval (fun _ => u) 0| +
          |atanExp (-relu u) - (atanExpHalfNet a N).eval (fun _ => -u) 0| := abs_sub _ _
    _ ≤ (Real.exp (-a) + a ^ 2 / (16 * (N : ℝ) ^ 2)) +
          (Real.exp (-a) + a ^ 2 / (16 * (N : ℝ) ^ 2)) := add_le_add h1 h2
    _ ≤ (ε / 4 + ε / 16) + (ε / 4 + ε / 16) := by rw [hexp_a]; linarith
    _ ≤ ε := by linarith

/-! ## 5. Combined Log-Polar Readout Layer (`logPolarReadoutNet`) -/

/-- Complex amplitude decoded from four signed log-magnitudes
`(o_{re,+}, o_{re,-}, o_{im,+}, o_{im,-})`. -/
noncomputable def signedLogComplex (o : Fin 4 → ℝ) : ℂ :=
  ⟨Real.exp (o 0) - Real.exp (o 1), Real.exp (o 2) - Real.exp (o 3)⟩

/-- Lower bound on the log-magnitude gap `|op - om|` implied by a positive difference
`|exp op - exp om| ≥ fMin` and upper bound `exp op, exp om ≤ B`. -/
lemma abs_sub_ge_of_exp_sub_ge {fMin B op om : ℝ} (hfMin : 0 < fMin)
    (hop : Real.exp op ≤ B) (hom : Real.exp om ≤ B)
    (hgap : fMin ≤ |Real.exp op - Real.exp om|) :
    fMin / B ≤ |op - om| := by
  have haux : ∀ a b : ℝ, b < a → Real.exp a ≤ B → fMin ≤ Real.exp a - Real.exp b →
      fMin / B ≤ a - b := by
    intro a b hba haB hdiff
    have ha_pos : 0 < Real.exp a := Real.exp_pos a
    have hfac : Real.exp a - Real.exp b = Real.exp a * (1 - Real.exp (-(a - b))) := by
      have hmul : Real.exp a * Real.exp (-(a - b)) = Real.exp b := by
        rw [← Real.exp_add]
        congr 1
        ring
      linarith
    have h1 : fMin / B ≤ (Real.exp a - Real.exp b) / Real.exp a := by
      calc fMin / B ≤ fMin / Real.exp a := div_le_div_of_nonneg_left hfMin.le ha_pos haB
        _ ≤ (Real.exp a - Real.exp b) / Real.exp a :=
            div_le_div_of_nonneg_right hdiff ha_pos.le
    have h2 : (Real.exp a - Real.exp b) / Real.exp a = 1 - Real.exp (-(a - b)) := by
      rw [hfac, mul_div_cancel_left₀ _ ha_pos.ne']
    have h3 : 1 - (a - b) ≤ Real.exp (-(a - b)) := by
      linarith [Real.add_one_le_exp (-(a - b))]
    linarith
  rcases lt_trichotomy op om with hlt | heq | hgt
  · rw [abs_of_neg (sub_neg.mpr hlt), neg_sub]
    rw [abs_of_neg (sub_neg.mpr (Real.exp_lt_exp.mpr hlt)), neg_sub] at hgap
    exact haux om op hlt hom hgap
  · exfalso
    rw [heq, sub_self, abs_zero] at hgap
    linarith
  · rw [abs_of_pos (sub_pos.mpr hgt)]
    rw [abs_of_pos (sub_pos.mpr (Real.exp_lt_exp.mpr hgt))] at hgap
    exact haux op om hgt hop hgap

/-- Native `Layer 2 1` approximating `log |exp op - exp om|` within `ε` whenever
`|op - om| ≥ xMin`, by clamping `d = |op - om|` at `softplusInvClamp xMin ε` and applying
`softplusInvCoreNet xMin ε`. -/
noncomputable def logAbsDiffNet (xMin ε : ℝ) : Layer 2 1 :=
  let xClamp := softplusInvClamp xMin ε
  Layer.concat
      (Layer.dense ![![1, -1], ![-1, 1]] 0 ⨟ Layer.relu)
      (Layer.dense (fun (_ : Fin 1) => ![1, 0]) 0) ⨟
    Layer.dense ![![1, 1, 0], ![0, 1, 1]] 0 ⨟
    Layer.concat
      (Layer.dense (fun (_ : Fin 1) => ![1, 0]) (fun _ => -xClamp) ⨟ Layer.relu)
      Layer.identity ⨟
    Layer.dense
      (Fin.append (fun (_ : Fin 1) => ![-1, 1, 0]) (fun (_ : Fin 1) => ![1, -1, 1]))
      0 ⨟
    Layer.par (softplusInvCoreNet xMin ε) Layer.identity ⨟
    Layer.dense (fun (_ : Fin 1) => ![1, 1]) 0

lemma logAbsDiffNet_depth (xMin ε : ℝ) :
    (logAbsDiffNet xMin ε).depth =
      softplusInvBisectSteps xMin ε * (softplusInvProdDepth xMin ε + 3) + 2 := by
  unfold logAbsDiffNet
  change max (0 + 1) 0 + 0 + max (0 + 1) 0 + 0 + max (softplusInvCoreNet xMin ε).depth 0 + 0 = _
  rw [softplusInvCoreNet_depth]
  omega

lemma logAbsDiffNet_numNeurons (xMin ε : ℝ) :
    (logAbsDiffNet xMin ε).numNeurons =
      softplusInvBisectSteps xMin ε * (18 * softplusInvProdDepth xMin ε + 21) + 3 := by
  unfold logAbsDiffNet
  change ((0 + 2) + 0) + 0 + ((0 + 1) + 0) + 0 +
      ((softplusInvCoreNet xMin ε).numNeurons + 0) + 0 = _
  rw [softplusInvCoreNet_numNeurons]
  omega

private lemma logAbsDiffNet_eval (xMin ε op om : ℝ) :
    let d := |op - om|
    let dCl := d - relu (d - softplusInvClamp xMin ε)
    (logAbsDiffNet xMin ε).eval ![op, om] 0 =
      (softplusInvCoreNet xMin ε).eval (fun _ => dCl) 0 + (max op om - dCl) := by
  intro d dCl
  set xCl : ℝ := softplusInvClamp xMin ε
  have h1 :
      (Layer.concat
        (Layer.dense ![![1, -1], ![-1, 1]] 0 ⨟ Layer.relu)
        (Layer.dense (fun (_ : Fin 1) => ![1, 0]) 0)).eval ![op, om] =
      ![relu (op - om), relu (om - op), op] := by
    have h1a : (Layer.dense ![![1, -1], ![-1, 1]] 0 ⨟ Layer.relu).eval ![op, om] =
        ![relu (op - om), relu (om - op)] := by
      funext i
      fin_cases i
      · simp only [Layer.eval_seq, Layer.relu, Layer.eval_act, Layer.eval_dense,
          Fin.sum_univ_two, Fin.mk_zero, Matrix.cons_val_zero, Matrix.cons_val_one,
          Pi.zero_apply, add_zero]
        congr 1; ring
      · simp only [Layer.eval_seq, Layer.relu, Layer.eval_act, Layer.eval_dense,
          Fin.sum_univ_two, Fin.mk_one, Matrix.cons_val_zero, Matrix.cons_val_one,
          Pi.zero_apply, add_zero]
        congr 1; ring
    have h1b : (Layer.dense (fun (_ : Fin 1) => ![1, 0]) 0).eval ![op, om] = ![op] := by
      funext i; fin_cases i
      simp only [Layer.eval_dense, Fin.sum_univ_two, Fin.mk_zero, Matrix.cons_val_zero,
        Matrix.cons_val_one, Pi.zero_apply, add_zero]
      ring
    rw [Layer.eval_concat, h1a, h1b]
    funext i
    fin_cases i <;> rfl
  have hrelu_abs : relu (op - om) + relu (om - op) = d := by
    dsimp [d]
    rcases le_total om op with h | h
    · rw [relu_of_nonneg (sub_nonneg.mpr h), relu_of_nonpos (sub_nonpos.mpr h),
        abs_of_nonneg (sub_nonneg.mpr h), add_zero]
    · rw [relu_of_nonpos (sub_nonpos.mpr h), relu_of_nonneg (sub_nonneg.mpr h),
        abs_of_nonpos (sub_nonpos.mpr h), zero_add, neg_sub]
  have hrelu_max : relu (om - op) + op = max op om := by
    rcases le_total om op with h | h
    · rw [relu_of_nonpos (sub_nonpos.mpr h), zero_add, max_eq_left h]
    · rw [relu_of_nonneg (sub_nonneg.mpr h), max_eq_right h]; ring
  have h2 :
      (Layer.dense ![![1, 1, 0], ![0, 1, 1]] 0).eval ![relu (op - om), relu (om - op), op] =
      ![d, max op om] := by
    funext i
    fin_cases i
    · simp only [Layer.eval_dense, Fin.sum_univ_three, Pi.zero_apply, add_zero]
      change 1 * relu (op - om) + 1 * relu (om - op) + 0 * op = d
      linarith [hrelu_abs]
    · simp only [Layer.eval_dense, Fin.sum_univ_three, Pi.zero_apply, add_zero]
      change 0 * relu (op - om) + 1 * relu (om - op) + 1 * op = max op om
      linarith [hrelu_max]
  have h3 :
      (Layer.concat
        (Layer.dense (fun (_ : Fin 1) => ![1, 0]) (fun _ => -xCl) ⨟ Layer.relu)
        Layer.identity).eval ![d, max op om] =
      ![relu (d - xCl), d, max op om] := by
    have h3a : (Layer.dense (fun (_ : Fin 1) => ![1, 0]) (fun _ => -xCl) ⨟ Layer.relu).eval
        ![d, max op om] = ![relu (d - xCl)] := by
      funext i; fin_cases i
      simp only [Layer.eval_seq, Layer.relu, Layer.eval_act, Layer.eval_dense,
        Fin.sum_univ_two, Fin.mk_zero, Matrix.cons_val_zero, Matrix.cons_val_one]
      congr 1; ring
    rw [Layer.eval_concat, h3a, Layer.eval_identity]
    funext i
    fin_cases i <;> rfl
  have h4 :
      (Layer.dense
        (Fin.append (fun (_ : Fin 1) => ![-1, 1, 0]) (fun (_ : Fin 1) => ![1, -1, 1]))
        0).eval ![relu (d - xCl), d, max op om] =
      Fin.append (fun _ : Fin 1 => dCl) (fun _ : Fin 1 => max op om - dCl) := by
    funext r
    induction r using Fin.addCases with
    | left j =>
      fin_cases j
      simp only [Layer.eval_dense, Fin.append_left, Fin.sum_univ_three, Pi.zero_apply, add_zero]
      change -1 * relu (d - xCl) + 1 * d + 0 * max op om = dCl
      dsimp [dCl, xCl]; ring
    | right j =>
      fin_cases j
      simp only [Layer.eval_dense, Fin.append_right, Fin.sum_univ_three, Pi.zero_apply, add_zero]
      change 1 * relu (d - xCl) + -1 * d + 1 * max op om = max op om - dCl
      dsimp [dCl, xCl]; ring
  have h5 :
      (logAbsDiffNet xMin ε).eval ![op, om] 0 =
        (Layer.dense (fun (_ : Fin 1) => ![1, 1]) 0).eval
          (Fin.append ((softplusInvCoreNet xMin ε).eval (fun _ => dCl))
            (fun _ : Fin 1 => max op om - dCl)) 0 := by
    dsimp only [xCl] at h3 h4
    simp only [logAbsDiffNet, Layer.eval_seq, h1, h2, h3, h4, Layer.eval_par_append,
      Layer.eval_identity]
  rw [h5, Layer.eval_dense, Pi.zero_apply, add_zero, Fin.sum_univ_add (a := 1) (b := 1)]
  simp only [Fin.append_left, Fin.append_right, Fin.sum_univ_one]
  change 1 * (softplusInvCoreNet xMin ε).eval (fun _ => dCl) 0 + 1 * (max op om - dCl) = _
  ring

/-- **Log-magnitude difference approximation.** Whenever `0 < xMin`, `0 < ε ≤ 1`, and
`|op - om| ≥ xMin`, `logAbsDiffNet xMin ε` approximates `log |exp op - exp om|` within `ε`. -/
theorem logAbsDiffNet_approx {xMin ε op om : ℝ} (hxMin : 0 < xMin) (hε : 0 < ε) (hε1 : ε ≤ 1)
    (hgap : xMin ≤ |op - om|) :
    |(logAbsDiffNet xMin ε).eval ![op, om] 0 - Real.log (|Real.exp op - Real.exp om|)| ≤ ε := by
  set d : ℝ := |op - om|
  set xCl : ℝ := softplusInvClamp xMin ε
  set dCl : ℝ := d - relu (d - xCl)
  have hne : op ≠ om := by
    intro h
    dsimp [d] at hgap
    rw [h, sub_self, abs_zero] at hgap
    linarith
  have hd_eq : max op om - min op om = d := by
    dsimp [d]
    rcases le_total op om with h | h
    · rw [max_eq_right h, min_eq_left h, abs_of_nonpos (sub_nonpos.mpr h), neg_sub]
    · rw [max_eq_left h, min_eq_right h, abs_of_nonneg (sub_nonneg.mpr h)]
  have hexact : Real.log |Real.exp op - Real.exp om| = max op om - (d - softplusInv d) := by
    rw [log_abs_exp_sub_exp_eq_softplusInv hne, hd_eq]
    linarith
  rw [logAbsDiffNet_eval, hexact]
  change |(softplusInvCoreNet xMin ε).eval (fun _ => dCl) 0 + (max op om - dCl) -
    (max op om - (d - softplusInv d))| ≤ ε
  have hdCl_lo : xMin ≤ dCl := by
    dsimp [dCl]
    rcases le_total d xCl with h | h
    · rw [relu_of_nonpos (sub_nonpos.mpr h), sub_zero]
      exact hgap
    · rw [relu_of_nonneg (sub_nonneg.mpr h)]
      have hxCl_ge : xMin ≤ xCl := le_max_left xMin (Real.log (8 / ε) + 2)
      linarith
  have hdCl_hi : dCl ≤ xCl := by
    dsimp [dCl]
    rcases le_total d xCl with h | h
    · rw [relu_of_nonpos (sub_nonpos.mpr h), sub_zero]
      exact h
    · rw [relu_of_nonneg (sub_nonneg.mpr h)]
      linarith
  have hcore := softplusInvCoreNet_approx hxMin hε hε1 hdCl_lo hdCl_hi
  rcases le_total d xCl with hle | hgt
  · have hdCl_eq : dCl = d := by
      dsimp [dCl]
      rw [relu_of_nonpos (sub_nonpos.mpr hle), sub_zero]
    rw [hdCl_eq] at hcore ⊢
    have hdiff : (softplusInvCoreNet xMin ε).eval (fun _ => d) 0 + (max op om - d) -
        (max op om - (d - softplusInv d)) =
        (softplusInvCoreNet xMin ε).eval (fun _ => d) 0 - softplusInv d := by ring
    rw [hdiff]
    exact hcore.trans (by linarith)
  · have hdCl_eq : dCl = xCl := by
      dsimp [dCl]
      rw [relu_of_nonneg (sub_nonneg.mpr hgt)]
      ring
    rw [hdCl_eq] at hcore ⊢
    have hlog_eq : Real.log (2 / (ε / 4)) = Real.log (8 / ε) := by congr 1; ring
    have hxCl_log : Real.log (2 / (ε / 4)) ≤ xCl := by
      rw [hlog_eq]
      exact le_trans (by linarith) (le_max_right xMin (Real.log (8 / ε) + 2))
    have hd_log : Real.log (2 / (ε / 4)) ≤ d := hxCl_log.trans hgt
    have ha1 := abs_sub_softplusInv_le (ε := ε / 4) (by linarith) (by linarith) hd_log
    have ha2 := abs_sub_softplusInv_le (ε := ε / 4) (by linarith) (by linarith) hxCl_log
    have htail : |(d - softplusInv d) - (xCl - softplusInv xCl)| ≤ ε / 4 := by
      rw [abs_le]
      constructor <;> linarith [ha1.1, ha1.2, ha2.1, ha2.2]
    have hdiff : (softplusInvCoreNet xMin ε).eval (fun _ => xCl) 0 + (max op om - xCl) -
        (max op om - (d - softplusInv d)) =
        ((softplusInvCoreNet xMin ε).eval (fun _ => xCl) 0 - softplusInv xCl) +
          ((d - softplusInv d) - (xCl - softplusInv xCl)) := by ring
    rw [hdiff]
    calc |((softplusInvCoreNet xMin ε).eval (fun _ => xCl) 0 - softplusInv xCl) +
            ((d - softplusInv d) - (xCl - softplusInv xCl))|
        ≤ |(softplusInvCoreNet xMin ε).eval (fun _ => xCl) 0 - softplusInv xCl| +
            |(d - softplusInv d) - (xCl - softplusInv xCl)| := abs_add_le _ _
      _ ≤ ε / 2 + ε / 4 := add_le_add hcore htail
      _ ≤ ε := by linarith

/-- Stage A of the log-polar readout: computes `(l_re, l_im, b_re, b_im)` in parallel from
`(o_{re,+}, o_{re,-}, o_{im,+}, o_{im,-})`. -/
noncomputable def readoutStageA (xMin εMag : ℝ) : Layer (2 + 2) (2 + 2) :=
  Layer.concat
    (Layer.par (logAbsDiffNet xMin εMag) (logAbsDiffNet xMin εMag))
    (Layer.dense
        (Fin.append (fun (_ : Fin 1) => ![1, -1, 0, 0]) (fun (_ : Fin 1) => ![0, 0, 1, -1]))
        0 ⨟
      Layer.par (heavisideLayer (xMin / 2)) (heavisideLayer (xMin / 2)))

/-- Modulus tower of the log-polar readout: maps `(l_re, l_im, b_re, b_im)` to
`l_re + (1 / 2) * softplus (2 * l_im - 2 * l_re)`. -/
noncomputable def readoutModulusTower : Layer 4 1 :=
  Layer.concat
      (Layer.dense (fun (_ : Fin 1) => ![-2, 2, 0, 0]) 0 ⨟ Layer.softplus)
      (Layer.dense (fun (_ : Fin 1) => ![1, 0, 0, 0]) 0) ⨟
    Layer.dense (fun (_ : Fin 1) => ![1 / 2, 1]) 0

/-- Phase tower of the log-polar readout: maps `(l_re, l_im, b_re, b_im)` to
`(2 * b_same - 1) * atanExpNet(l_im - l_re) + π * q_pi`. -/
noncomputable def readoutPhaseTower (εAtan : ℝ) : Layer 4 1 :=
  Layer.concat
      (Layer.dense (fun (_ : Fin 1) => ![-1, 1, 0, 0]) 0 ⨟ atanExpNet εAtan)
      (Layer.dense ![![0, 0, 1, 0], ![0, 0, 0, 1]] 0 ⨟ signGadgetNet) ⨟
    Layer.dense
      (Fin.append ![![0, 1, 0], ![1, 0, 0]] (fun (_ : Fin 1) => ![0, 0, 1]))
      0 ⨟
    Layer.par (signedBitMulNet (Real.pi / 2 + 1)) Layer.identity ⨟
    Layer.dense (fun (_ : Fin 1) => ![1, Real.pi]) 0

/-- **Combined log-polar readout network (`Layer 4 2`).** Maps four signed log-magnitudes
`(o_{re,+}, o_{re,-}, o_{im,+}, o_{im,-})` encoding
`z = ⟨exp o_{re,+} - exp o_{re,-}, exp o_{im,+} - exp o_{im,-}⟩` to `(g₁, g₂)` approximating
`(log ‖z‖, arg z)` within `ε / 2` in each coordinate (and `ε` in `ℂ`). -/
noncomputable def logPolarReadoutNet (fMin B ε : ℝ) : Layer 4 2 :=
  readoutStageA (fMin / B) (ε / 6) ⨟
    Layer.concat readoutModulusTower (readoutPhaseTower (ε / 6))

lemma readoutModulusTower_depth : readoutModulusTower.depth = 1 := rfl

lemma readoutModulusTower_numNeurons : readoutModulusTower.numNeurons = 1 := rfl

lemma readoutPhaseTower_depth (εAtan : ℝ) : (readoutPhaseTower εAtan).depth = 3 := by
  unfold readoutPhaseTower
  change max (0 + (atanExpNet εAtan).depth) (0 + signGadgetNet.depth) + 0 +
      max (signedBitMulNet (Real.pi / 2 + 1)).depth 0 + 0 = 3
  rw [atanExpNet_depth, signGadgetNet_depth, signedBitMulNet_depth]
  omega

lemma readoutPhaseTower_numNeurons (εAtan : ℝ) :
    (readoutPhaseTower εAtan).numNeurons =
      2 * (Nat.ceil (Real.log (4 / εAtan) / Real.sqrt εAtan) + 1) + 9 := by
  unfold readoutPhaseTower
  change ((0 + (atanExpNet εAtan).numNeurons) + (0 + signGadgetNet.numNeurons)) + 0 +
      ((signedBitMulNet (Real.pi / 2 + 1)).numNeurons + 0) + 0 = _
  rw [atanExpNet_numNeurons, signGadgetNet_numNeurons, signedBitMulNet_numNeurons]
  omega

/-- Exact nonlinear depth of `logPolarReadoutNet fMin B ε`. -/
lemma logPolarReadoutNet_depth (fMin B ε : ℝ) :
    (logPolarReadoutNet fMin B ε).depth =
      softplusInvBisectSteps (fMin / B) (ε / 6) *
        (softplusInvProdDepth (fMin / B) (ε / 6) + 3) + 5 := by
  unfold logPolarReadoutNet readoutStageA
  change max (max (logAbsDiffNet (fMin / B) (ε / 6)).depth
      (logAbsDiffNet (fMin / B) (ε / 6)).depth)
      (0 + max (heavisideLayer (fMin / B / 2)).depth (heavisideLayer (fMin / B / 2)).depth) +
      max readoutModulusTower.depth (readoutPhaseTower (ε / 6)).depth = _
  rw [logAbsDiffNet_depth, heavisideLayer_depth, readoutModulusTower_depth,
    readoutPhaseTower_depth]
  omega

/-- Exact neuron count of `logPolarReadoutNet fMin B ε`. -/
lemma logPolarReadoutNet_numNeurons (fMin B ε : ℝ) :
    (logPolarReadoutNet fMin B ε).numNeurons =
      2 * (softplusInvBisectSteps (fMin / B) (ε / 6) *
          (18 * softplusInvProdDepth (fMin / B) (ε / 6) + 21)) +
        2 * (Nat.ceil (Real.log (24 / ε) / Real.sqrt (ε / 6)) + 1) + 20 := by
  unfold logPolarReadoutNet readoutStageA
  change (((logAbsDiffNet (fMin / B) (ε / 6)).numNeurons +
      (logAbsDiffNet (fMin / B) (ε / 6)).numNeurons) +
      (0 + ((heavisideLayer (fMin / B / 2)).numNeurons +
        (heavisideLayer (fMin / B / 2)).numNeurons))) +
      (readoutModulusTower.numNeurons + (readoutPhaseTower (ε / 6)).numNeurons) = _
  rw [logAbsDiffNet_numNeurons, heavisideLayer_numNeurons, readoutModulusTower_numNeurons,
    readoutPhaseTower_numNeurons]
  have hdiv : (4 : ℝ) / (ε / 6) = 24 / ε := by ring
  rw [hdiv]
  omega

/-- Exact parameter count of `logPolarReadoutNet fMin B ε`. -/
lemma logPolarReadoutNet_numParams (fMin B ε : ℝ) :
    (logPolarReadoutNet fMin B ε).numParams =
      2 * (softplusInvBisectSteps (fMin / B) (ε / 6) *
          (72 * softplusInvProdDepth (fMin / B) (ε / 6) + 194)) +
        6 * (Nat.ceil (Real.log (24 / ε) / Real.sqrt (ε / 6)) + 1) + 208 := by
  have hmag (xMin δ : ℝ) :
      (logAbsDiffNet xMin δ).numParams = (softplusInvCoreNet xMin δ).numParams + 31 := by
    change 6 + 0 + 3 + 8 + (3 + 0 + 0) + 8 + ((softplusInvCoreNet xMin δ).numParams + 0) + 3 = _
    ring
  have hatan (δ : ℝ) : (atanExpNet δ).numParams =
      6 * (Nat.ceil (Real.log (4 / δ) / Real.sqrt δ) + 1) + 23 := by
    have hhalf (a : ℝ) (N : ℕ) : (atanExpHalfNet a N).numParams = 3 * N + 8 := by
      change 4 + 0 + 3 + (N * 1 + N + 0 + (1 * N + 1)) = _
      ring
    unfold atanExpNet
    change 4 + ((atanExpHalfNet _ _).numParams + (atanExpHalfNet _ _).numParams) + 3 = _
    rw [hhalf]
    ring
  unfold logPolarReadoutNet readoutStageA
  change (logAbsDiffNet (fMin / B) (ε / 6)).numParams +
      (logAbsDiffNet (fMin / B) (ε / 6)).numParams + (10 + (7 + 7)) +
      (13 + (5 + (atanExpNet (ε / 6)).numParams + (10 + 21) + 12 + (15 + 0) + 3)) = _
  rw [hmag, hatan, softplusInvCoreNet_numParams, show (4 : ℝ) / (ε / 6) = 24 / ε by ring]
  ring

private lemma readoutStageA_eval (xMin εMag : ℝ) (o : Fin 4 → ℝ) :
    (readoutStageA xMin εMag).eval o =
      ![(logAbsDiffNet xMin εMag).eval ![o 0, o 1] 0,
        (logAbsDiffNet xMin εMag).eval ![o 2, o 3] 0,
        heavisideApprox (xMin / 2) (o 0 - o 1),
        heavisideApprox (xMin / 2) (o 2 - o 3)] := by
  have hsplit : o = Fin.append ![o 0, o 1] ![o 2, o 3] := by
    funext i
    match i with
    | ⟨0, _⟩ => rfl
    | ⟨1, _⟩ => rfl
    | ⟨2, _⟩ => rfl
    | ⟨3, _⟩ => rfl
  have hleft :
      (Layer.par (logAbsDiffNet xMin εMag) (logAbsDiffNet xMin εMag)).eval o =
        Fin.append ((logAbsDiffNet xMin εMag).eval ![o 0, o 1])
          ((logAbsDiffNet xMin εMag).eval ![o 2, o 3]) := by
    conv_lhs => rw [hsplit]
    exact Layer.eval_par_append _ _ _ _
  have hdiff :
      (Layer.dense
        (Fin.append (fun (_ : Fin 1) => ![1, -1, 0, 0]) (fun (_ : Fin 1) => ![0, 0, 1, -1]))
        0).eval o =
      Fin.append (fun _ : Fin 1 => o 0 - o 1) (fun _ : Fin 1 => o 2 - o 3) := by
    funext r
    induction r using Fin.addCases with
    | left j =>
      fin_cases j
      simp only [Layer.eval_dense, Fin.append_left, Fin.sum_univ_four, Pi.zero_apply, add_zero]
      change 1 * o 0 + -1 * o 1 + 0 * o 2 + 0 * o 3 = o 0 - o 1
      ring
    | right j =>
      fin_cases j
      simp only [Layer.eval_dense, Fin.append_right, Fin.sum_univ_four, Pi.zero_apply, add_zero]
      change 0 * o 0 + 0 * o 1 + 1 * o 2 + -1 * o 3 = o 2 - o 3
      ring
  have hright :
      (Layer.dense
          (Fin.append (fun (_ : Fin 1) => ![1, -1, 0, 0]) (fun (_ : Fin 1) => ![0, 0, 1, -1]))
          0 ⨟
        Layer.par (heavisideLayer (xMin / 2)) (heavisideLayer (xMin / 2))).eval o =
      Fin.append
        (fun _ : Fin 1 => heavisideApprox (xMin / 2) (o 0 - o 1))
        (fun _ : Fin 1 => heavisideApprox (xMin / 2) (o 2 - o 3)) := by
    rw [Layer.eval_seq, hdiff, Layer.eval_par_append]
    congr 1 <;> (funext j; fin_cases j; exact heavisideLayer_eval _ _)
  have hconc : (readoutStageA xMin εMag).eval o =
      Fin.append
        (Fin.append ((logAbsDiffNet xMin εMag).eval ![o 0, o 1])
          ((logAbsDiffNet xMin εMag).eval ![o 2, o 3]))
        (Fin.append
          (fun _ : Fin 1 => heavisideApprox (xMin / 2) (o 0 - o 1))
          (fun _ : Fin 1 => heavisideApprox (xMin / 2) (o 2 - o 3))) := by
    change Fin.append
      ((Layer.par (logAbsDiffNet xMin εMag) (logAbsDiffNet xMin εMag)).eval o)
      ((Layer.dense
          (Fin.append (fun (_ : Fin 1) => ![1, -1, 0, 0]) (fun (_ : Fin 1) => ![0, 0, 1, -1]))
          0 ⨟
        Layer.par (heavisideLayer (xMin / 2)) (heavisideLayer (xMin / 2))).eval o) = _
    rw [hleft, hright]
  rw [hconc]
  funext i
  match i with
  | ⟨0, _⟩ => rfl
  | ⟨1, _⟩ => rfl
  | ⟨2, _⟩ => rfl
  | ⟨3, _⟩ => rfl

private lemma readoutModulusTower_eval (lre lim bre bim : ℝ) :
    readoutModulusTower.eval ![lre, lim, bre, bim] 0 =
      lre + (1 / 2) * softplus (2 * lim - 2 * lre) := by
  have h1 :
      (Layer.concat
        (Layer.dense (fun (_ : Fin 1) => ![-2, 2, 0, 0]) 0 ⨟ Layer.softplus)
        (Layer.dense (fun (_ : Fin 1) => ![1, 0, 0, 0]) 0)).eval ![lre, lim, bre, bim] =
      Fin.append (fun _ : Fin 1 => softplus (2 * lim - 2 * lre)) (fun _ : Fin 1 => lre) := by
    simp only [Layer.eval_concat]
    congr 1
    · funext j; fin_cases j
      simp only [Layer.softplus, Layer.eval_seq, Layer.eval_act, Layer.eval_dense,
        Fin.sum_univ_four, Pi.zero_apply, add_zero]
      congr 1
      change -2 * lre + 2 * lim + 0 * bre + 0 * bim = 2 * lim - 2 * lre
      ring
    · funext j; fin_cases j
      simp only [Layer.eval_dense, Fin.sum_univ_four, Pi.zero_apply, add_zero]
      change 1 * lre + 0 * lim + 0 * bre + 0 * bim = lre
      ring
  change (Layer.dense (fun (_ : Fin 1) => ![1 / 2, 1]) 0).eval
    ((Layer.concat
      (Layer.dense (fun (_ : Fin 1) => ![-2, 2, 0, 0]) 0 ⨟ Layer.softplus)
      (Layer.dense (fun (_ : Fin 1) => ![1, 0, 0, 0]) 0)).eval ![lre, lim, bre, bim]) 0 = _
  rw [h1, Layer.eval_dense, Pi.zero_apply, add_zero, Fin.sum_univ_add (a := 1) (b := 1)]
  simp only [Fin.append_left, Fin.append_right, Fin.sum_univ_one]
  change (1 / 2) * softplus (2 * lim - 2 * lre) + 1 * lre = _
  ring

private lemma readoutPhaseTower_eval (εAtan lre lim bre bim : ℝ) :
    let θ := (atanExpNet εAtan).eval (fun _ => lim - lre) 0
    let bSame := signGadgetNet.eval ![bre, bim] 0
    let qPi := signGadgetNet.eval ![bre, bim] 1
    (readoutPhaseTower εAtan).eval ![lre, lim, bre, bim] 0 =
      (signedBitMulNet (Real.pi / 2 + 1)).eval ![bSame, θ] 0 + Real.pi * qPi := by
  intro θ bSame qPi
  have h1 :
      (Layer.concat
        (Layer.dense (fun (_ : Fin 1) => ![-1, 1, 0, 0]) 0 ⨟ atanExpNet εAtan)
        (Layer.dense ![![0, 0, 1, 0], ![0, 0, 0, 1]] 0 ⨟ signGadgetNet)).eval
        ![lre, lim, bre, bim] =
      ![θ, bSame, qPi] := by
    have hd1 : (Layer.dense (fun (_ : Fin 1) => ![-1, 1, 0, 0]) 0).eval ![lre, lim, bre, bim] =
        fun _ => lim - lre := by
      funext j; fin_cases j
      simp only [Layer.eval_dense, Fin.sum_univ_four, Pi.zero_apply, add_zero]
      change -1 * lre + 1 * lim + 0 * bre + 0 * bim = lim - lre
      ring
    have hd2 : (Layer.dense ![![0, 0, 1, 0], ![0, 0, 0, 1]] 0).eval ![lre, lim, bre, bim] =
        ![bre, bim] := by
      funext i
      fin_cases i
      · simp only [Layer.eval_dense, Fin.sum_univ_four, Pi.zero_apply, add_zero]
        change 0 * lre + 0 * lim + 1 * bre + 0 * bim = bre; ring
      · simp only [Layer.eval_dense, Fin.sum_univ_four, Pi.zero_apply, add_zero]
        change 0 * lre + 0 * lim + 0 * bre + 1 * bim = bim; ring
    have hconc :
        (Layer.concat
          (Layer.dense (fun (_ : Fin 1) => ![-1, 1, 0, 0]) 0 ⨟ atanExpNet εAtan)
          (Layer.dense ![![0, 0, 1, 0], ![0, 0, 0, 1]] 0 ⨟ signGadgetNet)).eval
          ![lre, lim, bre, bim] =
        Fin.append (fun _ : Fin 1 => θ) (signGadgetNet.eval ![bre, bim]) := by
      simp only [Layer.eval_concat, Layer.eval_seq, hd1, hd2]
      rfl
    rw [hconc]
    funext i
    match i with
    | ⟨0, _⟩ => rfl
    | ⟨1, _⟩ => rfl
    | ⟨2, _⟩ => rfl
  have h2 :
      (Layer.dense
        (Fin.append ![![0, 1, 0], ![1, 0, 0]] (fun (_ : Fin 1) => ![0, 0, 1]))
        0).eval ![θ, bSame, qPi] =
      Fin.append ![bSame, θ] (fun _ : Fin 1 => qPi) := by
    funext r
    induction r using Fin.addCases with
    | left i =>
      simp only [Layer.eval_dense, Fin.append_left, Fin.sum_univ_three, Pi.zero_apply, add_zero]
      match i with
      | ⟨0, _⟩ => change 0 * θ + 1 * bSame + 0 * qPi = bSame; ring
      | ⟨1, _⟩ => change 1 * θ + 0 * bSame + 0 * qPi = θ; ring
    | right j =>
      fin_cases j
      simp only [Layer.eval_dense, Fin.append_right, Fin.sum_univ_three, Pi.zero_apply, add_zero]
      change 0 * θ + 0 * bSame + 1 * qPi = qPi; ring
  have h3 :
      (readoutPhaseTower εAtan).eval ![lre, lim, bre, bim] 0 =
        (Layer.dense (fun (_ : Fin 1) => ![1, Real.pi]) 0).eval
          (Fin.append ((signedBitMulNet (Real.pi / 2 + 1)).eval ![bSame, θ])
            (fun _ : Fin 1 => qPi)) 0 := by
    simp only [readoutPhaseTower, Layer.eval_seq, h1, h2, Layer.eval_par_append,
      Layer.eval_identity]
  rw [h3, Layer.eval_dense, Pi.zero_apply, add_zero, Fin.sum_univ_add (a := 1) (b := 1)]
  simp only [Fin.append_left, Fin.append_right, Fin.sum_univ_one]
  change 1 * (signedBitMulNet (Real.pi / 2 + 1)).eval ![bSame, θ] 0 + Real.pi * qPi = _
  ring

/-- **Main Log-Polar Readout Approximation Theorem (Appendix D.3 of Sharir–Shashua–Carleo 2022).**
For any `0 < fMin ≤ B`, `0 < ε ≤ 1`, and signed-log input `o : Fin 4 → ℝ` encoding
`z = signedLogComplex o` with `fMin ≤ |z.re|`, `fMin ≤ |z.im|`, and `exp (o i) ≤ B`,
`logPolarReadoutNet fMin B ε` outputs `(g₁, g₂)` satisfying:
* `|g₁ - Real.log ‖z‖| ≤ ε / 2`,
* `|g₂ - Complex.arg z| ≤ ε / 2`,
* `‖(g₁ + I * g₂) - (Real.log ‖z‖ + I * Complex.arg z)‖ ≤ ε`. -/
theorem logPolarReadoutNet_approx {fMin B ε : ℝ} (hfMin : 0 < fMin) (hfB : fMin ≤ B)
    (hε : 0 < ε) (hε1 : ε ≤ 1) {o : Fin 4 → ℝ}
    (hre : fMin ≤ |(signedLogComplex o).re|)
    (him : fMin ≤ |(signedLogComplex o).im|)
    (hbound : ∀ i : Fin 4, Real.exp (o i) ≤ B) :
    let g := (logPolarReadoutNet fMin B ε).eval o
    let z := signedLogComplex o
    |g 0 - Real.log ‖z‖| ≤ ε / 2 ∧
    |g 1 - Complex.arg z| ≤ ε / 2 ∧
    ‖(g 0 : ℂ) + Complex.I * (g 1 : ℂ) - ((Real.log ‖z‖ : ℂ) + Complex.I * (Complex.arg z : ℂ))‖ ≤
      ε := by
  intro g z
  have hB_pos : 0 < B := lt_of_lt_of_le hfMin hfB
  set xMin : ℝ := fMin / B
  have hxMin_pos : 0 < xMin := div_pos hfMin hB_pos
  have hgap_re : xMin ≤ |o 0 - o 1| :=
    abs_sub_ge_of_exp_sub_ge hfMin (hbound 0) (hbound 1) hre
  have hgap_im : xMin ≤ |o 2 - o 3| :=
    abs_sub_ge_of_exp_sub_ge hfMin (hbound 2) (hbound 3) him
  have hre_ne : z.re ≠ 0 := by
    intro h
    rw [h, abs_zero] at hre
    linarith
  have him_ne : z.im ≠ 0 := by
    intro h
    rw [h, abs_zero] at him
    linarith
  set lre : ℝ := (logAbsDiffNet xMin (ε / 6)).eval ![o 0, o 1] 0
  set lim : ℝ := (logAbsDiffNet xMin (ε / 6)).eval ![o 2, o 3] 0
  set bre : ℝ := heavisideApprox (xMin / 2) (o 0 - o 1)
  set bim : ℝ := heavisideApprox (xMin / 2) (o 2 - o 3)
  have hg0 : g 0 = lre + (1 / 2) * softplus (2 * lim - 2 * lre) := by
    change (Layer.concat readoutModulusTower (readoutPhaseTower (ε / 6))).eval
      ((readoutStageA xMin (ε / 6)).eval o) (Fin.castAdd 1 0) = _
    rw [readoutStageA_eval, Layer.eval_concat, Fin.append_left]
    exact readoutModulusTower_eval lre lim bre bim
  have hg1 : g 1 =
      (signedBitMulNet (Real.pi / 2 + 1)).eval
        ![signGadgetNet.eval ![bre, bim] 0, (atanExpNet (ε / 6)).eval (fun _ => lim - lre) 0] 0 +
        Real.pi * signGadgetNet.eval ![bre, bim] 1 := by
    change (Layer.concat readoutModulusTower (readoutPhaseTower (ε / 6))).eval
      ((readoutStageA xMin (ε / 6)).eval o) (Fin.natAdd 1 0) = _
    rw [readoutStageA_eval, Layer.eval_concat, Fin.append_right]
    exact readoutPhaseTower_eval (ε / 6) lre lim bre bim
  have hlre_err : |lre - Real.log (|z.re|)| ≤ ε / 6 :=
    logAbsDiffNet_approx hxMin_pos (by linarith) (by linarith) hgap_re
  have hlim_err : |lim - Real.log (|z.im|)| ≤ ε / 6 :=
    logAbsDiffNet_approx hxMin_pos (by linarith) (by linarith) hgap_im
  -- Slot 0: log-modulus error ≤ ε / 2
  have hmod : |g 0 - Real.log ‖z‖| ≤ ε / 2 := by
    rw [hg0, log_norm_eq_softplus hre_ne him_ne]
    have hsp_lip := lipschitzWith_softplus.dist_le_mul (2 * lim - 2 * lre)
      (2 * Real.log |z.im| - 2 * Real.log |z.re|)
    simp only [Real.dist_eq, NNReal.coe_one, one_mul] at hsp_lip
    have harg : |(2 * lim - 2 * lre) - (2 * Real.log |z.im| - 2 * Real.log |z.re|)| ≤
        2 * |lim - Real.log (|z.im|)| + 2 * |lre - Real.log (|z.re|)| := by
      have hsub : (2 * lim - 2 * lre) - (2 * Real.log |z.im| - 2 * Real.log |z.re|) =
          2 * (lim - Real.log |z.im|) - 2 * (lre - Real.log |z.re|) := by ring
      rw [hsub]
      calc |2 * (lim - Real.log |z.im|) - 2 * (lre - Real.log |z.re|)|
          ≤ |2 * (lim - Real.log |z.im|)| + |2 * (lre - Real.log |z.re|)| := abs_sub _ _
        _ = 2 * |lim - Real.log (|z.im|)| + 2 * |lre - Real.log (|z.re|)| := by
              rw [abs_mul, abs_mul, abs_of_pos (by norm_num : (0 : ℝ) < 2)]
    have hsplit : lre + (1 / 2) * softplus (2 * lim - 2 * lre) -
        (Real.log |z.re| + (1 / 2) * softplus (2 * Real.log |z.im| - 2 * Real.log |z.re|)) =
        (lre - Real.log |z.re|) + (1 / 2) *
          (softplus (2 * lim - 2 * lre) -
            softplus (2 * Real.log |z.im| - 2 * Real.log |z.re|)) := by ring
    rw [hsplit]
    calc |(lre - Real.log |z.re|) + (1 / 2) *
            (softplus (2 * lim - 2 * lre) -
              softplus (2 * Real.log |z.im| - 2 * Real.log |z.re|))|
        ≤ |lre - Real.log (|z.re|)| +
            |(1 / 2) * (softplus (2 * lim - 2 * lre) -
              softplus (2 * Real.log |z.im| - 2 * Real.log |z.re|))| := abs_add_le _ _
      _ = |lre - Real.log (|z.re|)| + (1 / 2) *
            |softplus (2 * lim - 2 * lre) -
              softplus (2 * Real.log |z.im| - 2 * Real.log |z.re|)| := by
            rw [abs_mul, abs_of_pos (by norm_num : (0 : ℝ) < 1 / 2)]
      _ ≤ ε / 2 := by linarith
  -- Exact sign bits bre, bim
  have hbit : ∀ a b : ℝ, xMin ≤ |a - b| →
      heavisideApprox (xMin / 2) (a - b) = if 0 < Real.exp a - Real.exp b then 1 else 0 := by
    intro a b hab
    have hhalf : 0 < xMin / 2 := half_pos hxMin_pos
    by_cases hpos : 0 < Real.exp a - Real.exp b
    · have hlt : b < a := Real.exp_lt_exp.mp (by linarith)
      rw [abs_of_pos (sub_pos.mpr hlt)] at hab
      simp only [hpos, ↓reduceIte]
      exact heavisideApprox_eq_one hhalf (by linarith)
    · have hne : a ≠ b := by
        intro h; rw [h, sub_self, abs_zero] at hab; linarith
      have hlt : a < b := lt_of_le_of_ne (Real.exp_le_exp.mp (by linarith)) hne
      rw [abs_of_neg (sub_neg.mpr hlt), neg_sub] at hab
      simp only [hpos, ↓reduceIte]
      exact heavisideApprox_eq_zero hhalf (by linarith)
  have hbre_eq : bre = if 0 < z.re then 1 else 0 := hbit (o 0) (o 1) hgap_re
  have hbim_eq : bim = if 0 < z.im then 1 else 0 := hbit (o 2) (o 3) hgap_im
  have hbre_bit : bre = 0 ∨ bre = 1 := by
    rw [hbre_eq]; split_ifs <;> simp
  have hbim_bit : bim = 0 ∨ bim = 1 := by
    rw [hbim_eq]; split_ifs <;> simp
  -- Slot 1: phase error ≤ ε / 2
  have harg : |g 1 - Complex.arg z| ≤ ε / 2 := by
    set uHat : ℝ := lim - lre
    set u : ℝ := Real.log |z.im| - Real.log |z.re|
    set θHat : ℝ := (atanExpNet (ε / 6)).eval (fun _ => uHat) 0
    have hatan_err : |atanExp uHat - θHat| ≤ ε / 6 :=
      (atanExpNet_approx (ε := ε / 6) (by linarith) (by linarith)).2.2.2 uHat
    have hu_err : |uHat - u| ≤ ε / 3 := by
      have hsub : uHat - u = (lim - Real.log |z.im|) - (lre - Real.log |z.re|) := by
        dsimp [uHat, u]; ring
      rw [hsub]
      calc |(lim - Real.log |z.im|) - (lre - Real.log |z.re|)|
          ≤ |lim - Real.log (|z.im|)| + |lre - Real.log (|z.re|)| := abs_sub _ _
        _ ≤ ε / 6 + ε / 6 := add_le_add hlim_err hlre_err
        _ = ε / 3 := by ring
    have hθ_err : |θHat - atanExp u| ≤ ε / 3 := by
      have hlip := atanExp_lipschitz uHat u
      have hsplit : θHat - atanExp u = (θHat - atanExp uHat) + (atanExp uHat - atanExp u) := by
        ring
      rw [hsplit]
      calc |(θHat - atanExp uHat) + (atanExp uHat - atanExp u)|
          ≤ |θHat - atanExp uHat| + |atanExp uHat - atanExp u| := abs_add_le _ _
        _ = |atanExp uHat - θHat| + |atanExp uHat - atanExp u| := by rw [abs_sub_comm]
        _ ≤ ε / 6 + (1 / 2) * (ε / 3) := by linarith
        _ = ε / 3 := by ring
    have hθ_abs : |θHat| ≤ Real.pi / 2 + 1 := by
      have hpos := atanExp_nonneg uHat
      have hlt := atanExp_lt_pi_div_two uHat
      have h1 := abs_le.mp hatan_err
      rw [abs_le]
      constructor <;> linarith [Real.pi_pos]
    have hsg := signGadgetNet_eval hbre_bit hbim_bit
    have hsbm := signedBitMulNet_eval hsg.1.1 hθ_abs
    have hsre : 2 * bre - 1 = if 0 < z.re then (1 : ℝ) else -1 := by
      rw [hbre_eq]; split_ifs <;> norm_num
    have hsim : 2 * bim - 1 = if 0 < z.im then (1 : ℝ) else -1 := by
      rw [hbim_eq]; split_ifs <;> norm_num
    have hneg_re : 1 - bre = if z.re < 0 then (1 : ℝ) else 0 := by
      rw [hbre_eq]
      rcases lt_or_gt_of_ne hre_ne with h | h
      · simp [h, not_lt.mpr h.le]
      · simp [h, not_lt.mpr h.le]
    have hg1_eq : g 1 =
        (if 0 < z.re then (1 : ℝ) else -1) * (if 0 < z.im then (1 : ℝ) else -1) * θHat +
        (if z.re < 0 then (1 : ℝ) else 0) * (if 0 < z.im then (1 : ℝ) else -1) * Real.pi := by
      rw [hg1, hsbm, hsg.1.2, hsg.2, hsre, hsim, hneg_re]
      ring
    rw [hg1_eq, arg_eq_atan_exp hre_ne him_ne]
    set sre : ℝ := if 0 < z.re then 1 else -1
    set sim : ℝ := if 0 < z.im then 1 else -1
    have hdiff :
        (sre * sim * θHat + (if z.re < 0 then (1 : ℝ) else 0) * sim * Real.pi) -
        (sre * sim * atanExp u + (if z.re < 0 then (1 : ℝ) else 0) * sim * Real.pi) =
        sre * sim * (θHat - atanExp u) := by ring
    change |(sre * sim * θHat + (if z.re < 0 then (1 : ℝ) else 0) * sim * Real.pi) -
        (sre * sim * atanExp u + (if z.re < 0 then (1 : ℝ) else 0) * sim * Real.pi)| ≤ ε / 2
    rw [hdiff, abs_mul, abs_mul]
    have habs_sre : |sre| = 1 := by dsimp [sre]; split_ifs <;> norm_num
    have habs_sim : |sim| = 1 := by dsimp [sim]; split_ifs <;> norm_num
    rw [habs_sre, habs_sim, one_mul, one_mul]
    exact hθ_err.trans (by linarith)
  -- Complex norm bound ≤ ε
  have hcomplex :
      ‖(g 0 : ℂ) + Complex.I * (g 1 : ℂ) -
        ((Real.log ‖z‖ : ℂ) + Complex.I * (Complex.arg z : ℂ))‖ ≤ ε := by
    have hsplit :
        (g 0 : ℂ) + Complex.I * (g 1 : ℂ) -
          ((Real.log ‖z‖ : ℂ) + Complex.I * (Complex.arg z : ℂ)) =
        ((g 0 - Real.log ‖z‖ : ℝ) : ℂ) + Complex.I * ((g 1 - Complex.arg z : ℝ) : ℂ) := by
      push_cast
      ring
    rw [hsplit]
    calc ‖((g 0 - Real.log ‖z‖ : ℝ) : ℂ) + Complex.I * ((g 1 - Complex.arg z : ℝ) : ℂ)‖
        ≤ ‖((g 0 - Real.log ‖z‖ : ℝ) : ℂ)‖ +
            ‖Complex.I * ((g 1 - Complex.arg z : ℝ) : ℂ)‖ := norm_add_le _ _
      _ = |g 0 - Real.log ‖z‖| + |g 1 - Complex.arg z| := by
            rw [norm_mul, Complex.norm_I, one_mul, Complex.norm_real, Complex.norm_real,
              Real.norm_eq_abs, Real.norm_eq_abs]
      _ ≤ ε / 2 + ε / 2 := add_le_add hmod harg
      _ = ε := by ring
  exact ⟨hmod, harg, hcomplex⟩

/-- The bisection inside `logPolarReadoutNet fMin B ε` takes `O(log(log(B / fMin) / ε))` steps,
each with a product network of the same order of depth. -/
lemma readout_params_le {fMin B ε : ℝ} (hfMin : 0 < fMin) (hfB : fMin ≤ B)
    (hε : 0 < ε) (hε1 : ε ≤ 1) :
    let Q := 6 * (1 + Real.log (B / fMin)) / ε
    let L := Real.log (12 * Q) / Real.log 2 + 1
    1 ≤ L ∧ (softplusInvBisectSteps (fMin / B) (ε / 6) : ℝ) ≤ 2 * L ∧
      (softplusInvProdDepth (fMin / B) (ε / 6) : ℝ) ≤ 5 * L := by
  intro Q L
  have hB_pos : 0 < B := lt_of_lt_of_le hfMin hfB
  have hcore := softplusInvCore_params_le (div_pos hfMin hB_pos) ((div_le_one hB_pos).mpr hfB)
    (by linarith : 0 < ε / 6) (by linarith : ε / 6 ≤ 1)
  have hQ_eq : (1 + Real.log (1 / (fMin / B))) / (ε / 6) = Q := by
    rw [one_div_div]
    dsimp only [Q]
    field_simp
  dsimp only at hcore
  rw [hQ_eq] at hcore
  have hQ_ge : 1 ≤ Q := by
    have hl : 0 ≤ Real.log (B / fMin) := Real.log_nonneg ((one_le_div hfMin).mpr hfB)
    rw [one_le_div hε]
    linarith
  have hlog2_pos : 0 < Real.log 2 := Real.log_pos (by norm_num)
  have h0 : 0 ≤ Real.log (12 * Q) / Real.log 2 :=
    div_nonneg (Real.log_nonneg (by linarith)) hlog2_pos.le
  have hlog8 : Real.log (8 * Q) / Real.log 2 ≤ Real.log (12 * Q) / Real.log 2 :=
    div_le_div_of_nonneg_right (Real.log_le_log (by positivity) (by linarith)) hlog2_pos.le
  rw [mul_div_assoc, mul_div_assoc] at hcore
  dsimp only [L]
  exact ⟨by linarith, by linarith [hcore.1], by linarith [hcore.2]⟩

/-- Explicit `O(log²(log(B / fMin) / ε))` depth bound for `logPolarReadoutNet fMin B ε`. -/
theorem logPolarReadoutNet_depth_le {fMin B ε : ℝ} (hfMin : 0 < fMin) (hfB : fMin ≤ B)
    (hε : 0 < ε) (hε1 : ε ≤ 1) :
    let Q := 6 * (1 + Real.log (B / fMin)) / ε
    let L := Real.log (12 * Q) / Real.log 2 + 1
    ((logPolarReadoutNet fMin B ε).depth : ℝ) ≤ 10 * L ^ 2 + 6 * L + 5 := by
  intro Q L
  obtain ⟨hL, hT, hk⟩ := readout_params_le hfMin hfB hε hε1
  rw [logPolarReadoutNet_depth]
  push_cast
  have hT_nn : 0 ≤ (softplusInvBisectSteps (fMin / B) (ε / 6) : ℝ) := Nat.cast_nonneg _
  have hk_nn : 0 ≤ (softplusInvProdDepth (fMin / B) (ε / 6) : ℝ) := Nat.cast_nonneg _
  nlinarith only [hT, hk, hT_nn, hk_nn, hL]

/-- Explicit `O(log²(log(B / fMin) / ε) + log(1 / ε) √(1 / ε))` neuron-count bound for
`logPolarReadoutNet fMin B ε`. -/
theorem logPolarReadoutNet_numNeurons_le {fMin B ε : ℝ} (hfMin : 0 < fMin) (hfB : fMin ≤ B)
    (hε : 0 < ε) (hε1 : ε ≤ 1) :
    let Q := 6 * (1 + Real.log (B / fMin)) / ε
    let L := Real.log (12 * Q) / Real.log 2 + 1
    ((logPolarReadoutNet fMin B ε).numNeurons : ℝ) ≤
      360 * L ^ 2 + 84 * L + 2 * (Real.log (24 / ε) / Real.sqrt (ε / 6)) + 24 := by
  intro Q L
  obtain ⟨hL, hT, hk⟩ := readout_params_le hfMin hfB hε hε1
  have harg_nn : 0 ≤ Real.log (24 / ε) / Real.sqrt (ε / 6) :=
    div_nonneg (Real.log_nonneg (by rw [one_le_div hε]; linarith)) (Real.sqrt_nonneg _)
  have hceil : (Nat.ceil (Real.log (24 / ε) / Real.sqrt (ε / 6)) : ℝ) ≤
      Real.log (24 / ε) / Real.sqrt (ε / 6) + 1 :=
    (Nat.ceil_lt_add_one harg_nn).le
  rw [logPolarReadoutNet_numNeurons]
  push_cast
  have hT_nn : 0 ≤ (softplusInvBisectSteps (fMin / B) (ε / 6) : ℝ) := Nat.cast_nonneg _
  have hk_nn : 0 ≤ (softplusInvProdDepth (fMin / B) (ε / 6) : ℝ) := Nat.cast_nonneg _
  nlinarith only [hT, hk, hT_nn, hk_nn, hL, hceil]

end NTC
end RigorousNN
