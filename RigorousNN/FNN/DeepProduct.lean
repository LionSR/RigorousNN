/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
import RigorousNN.FNN.DeepSquare

/-!
# Network Combinators and Deep ReLU Approximation of Multiplication

1. **Combinators**: none are needed — side-by-side networks are `Layer.par`, and composing
   with an affine map on either side is `⨟` with a dense layer.
2. **Multiplication** (`relu_product_approx`): by the polarization identity
   `x y = 2 ((x + y) / 2)^2 - x^2 / 2 - y^2 / 2`, three copies of the square network give a
   ReLU network with `k + 1` hidden layers of width at most `9` that approximates
   `(x, y) ↦ x y` on `[0, 1]^2` within `2 · 4^{-(k+2)}` (Yarotsky).
3. **Depth separation in every input dimension** (`relu_depth_separation_multiDim`):
   restricting a network on `ℝ^d` to a coordinate line does not change its depth or width,
   so the sawtooth separation holds on the unit cube of every dimension.
4. **Parity** (`relu_parity_log_depth`): the parity of `n ≤ 2 ^ (k + 1)` bits is computed
   exactly by a ReLU network with `k + 1` hidden layers of width `2`.
-/

open scoped BigOperators

namespace RigorousNN
namespace FNN

open RigorousNN.NN
open scoped RigorousNN.NN.Layer

/-! ## Multiplication -/

/-- The affine map `(x, y) ↦ (x, y, (x + y) / 2)`. -/
noncomputable def prodInLayer : Layer 2 (1 + (1 + 1)) :=
  .dense
    (Fin.append (fun _ i => if i = 0 then 1 else 0)
      (Fin.append (fun _ i => if i = 0 then 0 else 1) (fun _ _ => 1 / 2)))
    (fun _ => 0)

/-- The affine map `(a, b, c) ↦ 2 c - a / 2 - b / 2`. -/
noncomputable def prodOutLayer : Layer (1 + (1 + 1)) 1 :=
  .dense (fun _ => Fin.append (fun _ => -(1 / 2)) (Fin.append (fun _ => -(1 / 2)) (fun _ => 2)))
    (fun _ => 0)

lemma prodInLayer_eval (x : Fin 2 → ℝ) :
    prodInLayer.eval x = Fin.append (fun _ : Fin 1 => x 0)
      (Fin.append (fun _ : Fin 1 => x 1) (fun _ : Fin 1 => (x 0 + x 1) / 2)) := by
  funext r
  induction r using Fin.addCases with
  | left i =>
    simp only [prodInLayer, Layer.eval_dense, Fin.append_left, Fin.sum_univ_two]
    simp
  | right q =>
    induction q using Fin.addCases with
    | left i =>
      simp only [prodInLayer, Layer.eval_dense, Fin.append_left, Fin.append_right,
        Fin.sum_univ_two]
      simp
    | right i =>
      simp only [prodInLayer, Layer.eval_dense, Fin.append_right, Fin.sum_univ_two]
      ring

lemma prodOutLayer_eval (u v w : Fin 1 → ℝ) :
    prodOutLayer.eval (Fin.append u (Fin.append v w)) 0 = 2 * w 0 - u 0 / 2 - v 0 / 2 := by
  unfold prodOutLayer
  rw [Layer.eval_dense, Fin.sum_univ_add (a := 1) (b := 1 + 1),
    Fin.sum_univ_add (a := 1) (b := 1)]
  simp only [Fin.append_left, Fin.append_right, Fin.sum_univ_one]
  ring

/-- The product network: three square networks side by side between the two affine maps
of the polarization identity. -/
noncomputable def productNet (k : ℕ) : Layer 2 1 :=
  prodInLayer ⨟ Layer.par (squareNet k) (Layer.par (squareNet k) (squareNet k)) ⨟ prodOutLayer

theorem productNet_eval (k : ℕ) (x : Fin 2 → ℝ) :
    (productNet k).eval x 0 =
      2 * (squareNet k).eval (fun _ => (x 0 + x 1) / 2) 0 -
        (squareNet k).eval (fun _ => x 0) 0 / 2 -
          (squareNet k).eval (fun _ => x 1) 0 / 2 := by
  change prodOutLayer.eval
    ((Layer.par (squareNet k) (Layer.par (squareNet k) (squareNet k))).eval
      (prodInLayer.eval x)) 0 = _
  rw [prodInLayer_eval, Layer.eval_par_append, Layer.eval_par_append, prodOutLayer_eval]

theorem productNet_isReLUMLP (k : ℕ) : (productNet k).IsReLUMLP :=
  ⟨⟨trivial, squareNet_isReLUMLP k, squareNet_isReLUMLP k, squareNet_isReLUMLP k⟩, trivial⟩

theorem productNet_depth (k : ℕ) : (productNet k).depth = k + 1 := by
  change 0 + max (squareNet k).depth (max (squareNet k).depth (squareNet k).depth) + 0 = k + 1
  rw [squareNet_depth]
  omega

theorem productNet_width (k : ℕ) : (productNet k).width ≤ 9 := by
  have h3 := squareNet_width k
  change max (max 0 ((squareNet k).width + ((squareNet k).width + (squareNet k).width))) 0 ≤ 9
  omega

/-- The binary product network `productNet k` has `9 (k + 1)` hidden neurons. -/
theorem productNet_numNeurons (k : ℕ) : (productNet k).numNeurons = 9 * (k + 1) := by
  change (0 + ((squareNet k).numNeurons +
    ((squareNet k).numNeurons + (squareNet k).numNeurons))) + 0 = 9 * (k + 1)
  rw [squareNet_numNeurons]
  ring

/-- Error bound for `productNet k` on `[0, 1]^2`. -/
theorem productNet_error (k : ℕ) {x : Fin 2 → ℝ}
    (hx0 : 0 ≤ x 0) (hx1 : x 0 ≤ 1) (hy0 : 0 ≤ x 1) (hy1 : x 1 ≤ 1) :
    |(productNet k).eval x 0 - x 0 * x 1| ≤ 2 * (1 / 4 : ℝ) ^ (k + 2) := by
  have hm0 : 0 ≤ (x 0 + x 1) / 2 := by linarith
  have hm1 : (x 0 + x 1) / 2 ≤ 1 := by linarith
  have ea := yarotskySum_error (k + 1) hx0 hx1
  have eb := yarotskySum_error (k + 1) hy0 hy1
  have ec := yarotskySum_error (k + 1) hm0 hm1
  rw [productNet_eval, squareNet_eval k hm0 hm1, squareNet_eval k hx0 hx1,
    squareNet_eval k hy0 hy1]
  have hε : (1 / 4 : ℝ) ^ (k + 1 + 1) = (1 / 4) ^ (k + 2) := rfl
  rw [hε] at ea eb ec
  rw [abs_le]
  constructor
  · nlinarith [ea.1, ea.2, eb.1, eb.2, ec.1, ec.2]
  · nlinarith [ea.1, ea.2, eb.1, eb.2, ec.1, ec.2]

/-- **Deep ReLU approximation of multiplication (Yarotsky).** A ReLU multilayer perceptron
(three parallel towers) with `k + 1` hidden layers of total width at most `9` approximates
`(x, y) ↦ x y` on `[0, 1]^2` within
`2 · 4^{-(k+2)}`. -/
theorem relu_product_approx (k : ℕ) :
    ∃ net : Layer 2 1, net.IsReLUMLP ∧ net.depth = k + 1 ∧ net.width ≤ 9 ∧
      ∀ x : Fin 2 → ℝ, 0 ≤ x 0 → x 0 ≤ 1 → 0 ≤ x 1 → x 1 ≤ 1 →
        |net.eval x 0 - x 0 * x 1| ≤ 2 * (1 / 4) ^ (k + 2) :=
  ⟨productNet k, productNet_isReLUMLP k, productNet_depth k, productNet_width k,
    fun _ hx0 hx1 hy0 hy1 => productNet_error k hx0 hx1 hy0 hy1⟩

/-- Affine rescaling from `[-B, B]^2` to `[0, 1]^2`: `(x, y) ↦ ((x + B)/(2B), (y + B)/(2B))`. -/
noncomputable def scaleToUnitLayer (B : ℝ) : Layer 2 2 :=
  .dense (fun j i => if j = i then 1 / (2 * B) else 0) (fun _ => 1 / 2)

/-- Linear correction branch `(x, y) ↦ -B x - B y - B²`. -/
noncomputable def linearPassLayer (B : ℝ) : Layer 2 1 :=
  .dense (fun _ _ => -B) (fun _ => -(B ^ 2))

/-- Combination layer `(p, q) ↦ 4 B² p + q`. -/
noncomputable def combineLayer (B : ℝ) : Layer (1 + 1) 1 :=
  .dense (fun _ => Fin.append (fun _ => 4 * B ^ 2) (fun _ => 1)) 0

lemma scaleToUnitLayer_eval {B : ℝ} (hB : B ≠ 0) (x : Fin 2 → ℝ) (j : Fin 2) :
    (scaleToUnitLayer B).eval x j = (x j + B) / (2 * B) := by
  simp only [scaleToUnitLayer, Layer.eval_dense, ite_mul, zero_mul, Finset.sum_ite_eq,
    Finset.mem_univ, ↓reduceIte]
  field_simp [hB]

lemma linearPassLayer_eval (B : ℝ) (x : Fin 2 → ℝ) :
    (linearPassLayer B).eval x 0 = -B * x 0 - B * x 1 - B ^ 2 := by
  simp only [linearPassLayer, Layer.eval_dense, Fin.sum_univ_two]
  ring

lemma combineLayer_eval (B : ℝ) (p q : Fin 1 → ℝ) :
    (combineLayer B).eval (Fin.append p q) 0 = 4 * B ^ 2 * p 0 + q 0 := by
  unfold combineLayer
  rw [Layer.eval_dense, Fin.sum_univ_add (a := 1) (b := 1)]
  simp only [Fin.append_left, Fin.append_right, Fin.sum_univ_one, Pi.zero_apply, add_zero, one_mul]

/-- Binary product network on `[-B, B]^2`, rescaling inputs into `[0, 1]^2` and undoing the
affine shift via `x y = 4 B² ((x + B)/(2B)) ((y + B)/(2B)) - B x - B y - B²`. -/
noncomputable def signedProductNet (k : ℕ) (B : ℝ) : Layer 2 1 :=
  Layer.concat (scaleToUnitLayer B ⨟ productNet k) (linearPassLayer B) ⨟ combineLayer B

/-- `signedProductNet` is a ReLU architecture. -/
theorem signedProductNet_isReLU (k : ℕ) (B : ℝ) : (signedProductNet k B).IsReLU :=
  ⟨⟨⟨trivial, (productNet_isReLUMLP k).isReLU⟩, trivial⟩, trivial⟩

/-- `signedProductNet k B` has `36 k + 55` real parameters. -/
theorem signedProductNet_numParams (k : ℕ) (B : ℝ) :
    (signedProductNet k B).numParams = 36 * k + 55 := by
  change 6 + (9 + ((squareNet k).numParams + ((squareNet k).numParams + (squareNet k).numParams))
    + 4) + 3 + 3 = _
  rw [squareNet_numParams]
  ring

/-- `signedProductNet k B` has nonlinear depth `k + 1`. -/
theorem signedProductNet_depth (k : ℕ) (B : ℝ) : (signedProductNet k B).depth = k + 1 := by
  change max (0 + (productNet k).depth) 0 + 0 = k + 1
  rw [productNet_depth]
  omega

/-- `signedProductNet k B` has `9 (k + 1)` hidden neurons. -/
theorem signedProductNet_numNeurons (k : ℕ) (B : ℝ) :
    (signedProductNet k B).numNeurons = 9 * (k + 1) := by
  change ((0 + (productNet k).numNeurons) + 0) + 0 = 9 * (k + 1)
  rw [productNet_numNeurons]
  omega

/-- Error bound for `signedProductNet k B` on `[-B, B]^2`. -/
theorem signedProductNet_error (k : ℕ) {B : ℝ} (hB : 0 < B) {x : Fin 2 → ℝ}
    (hx : |x 0| ≤ B) (hy : |x 1| ≤ B) :
    |(signedProductNet k B).eval x 0 - x 0 * x 1| ≤ (B ^ 2 / 2) * (1 / 4 : ℝ) ^ k := by
  have hBne : B ≠ 0 := hB.ne'
  set u : Fin 2 → ℝ := (scaleToUnitLayer B).eval x
  have hu0 : u 0 = (x 0 + B) / (2 * B) := scaleToUnitLayer_eval hBne x 0
  have hu1 : u 1 = (x 1 + B) / (2 * B) := scaleToUnitLayer_eval hBne x 1
  have hx' := abs_le.mp hx
  have hy' := abs_le.mp hy
  have hu0_lo : 0 ≤ u 0 := by rw [hu0]; exact div_nonneg (by linarith) (by positivity)
  have hu0_hi : u 0 ≤ 1 := by
    rw [hu0, div_le_one (by positivity)]; linarith
  have hu1_lo : 0 ≤ u 1 := by rw [hu1]; exact div_nonneg (by linarith) (by positivity)
  have hu1_hi : u 1 ≤ 1 := by
    rw [hu1, div_le_one (by positivity)]; linarith
  have heval : (signedProductNet k B).eval x 0 =
      4 * B ^ 2 * (productNet k).eval u 0 + (-B * x 0 - B * x 1 - B ^ 2) := by
    change (combineLayer B).eval
      (Fin.append ((productNet k).eval u) ((linearPassLayer B).eval x)) 0 = _
    rw [combineLayer_eval, linearPassLayer_eval]
  have hid : 4 * B ^ 2 * (u 0 * u 1) + (-B * x 0 - B * x 1 - B ^ 2) = x 0 * x 1 := by
    rw [hu0, hu1]
    field_simp [hBne]
    ring
  have hdiff : (signedProductNet k B).eval x 0 - x 0 * x 1 =
      4 * B ^ 2 * ((productNet k).eval u 0 - u 0 * u 1) := by
    rw [heval]
    linarith [hid]
  have herr := productNet_error k hu0_lo hu0_hi hu1_lo hu1_hi
  rw [hdiff, abs_mul, abs_of_nonneg (by positivity : (0 : ℝ) ≤ 4 * B ^ 2)]
  calc 4 * B ^ 2 * |(productNet k).eval u 0 - u 0 * u 1|
      ≤ 4 * B ^ 2 * (2 * (1 / 4 : ℝ) ^ (k + 2)) :=
        mul_le_mul_of_nonneg_left herr (by positivity)
    _ = (B ^ 2 / 2) * (1 / 4 : ℝ) ^ k := by ring

/-! ## Depth separation in every input dimension -/

/-- The embedding `t ↦ (t, 0, …, 0)` of the line into `ℝ^d`. -/
noncomputable def lineEmbedLayer (d : ℕ) : Layer 1 d :=
  .dense (fun i _ => if (i : ℕ) = 0 then 1 else 0) (fun _ => 0)

/-- The projection `x ↦ x₀` of `ℝ^d` onto its first coordinate. -/
noncomputable def firstCoordLayer (d : ℕ) : Layer d 1 :=
  .dense (fun _ i => if (i : ℕ) = 0 then 1 else 0) (fun _ => 0)

lemma lineEmbedLayer_eval (d : ℕ) (t : ℝ) (i : Fin d) :
    (lineEmbedLayer d).eval (fun _ => t) i = if (i : ℕ) = 0 then t else 0 := by
  simp [lineEmbedLayer]

lemma firstCoordLayer_lineEmbed (e : ℕ) (t : ℝ) :
    (firstCoordLayer (e + 1)).eval ((lineEmbedLayer (e + 1)).eval (fun _ => t)) =
      fun _ => t := by
  funext r
  unfold firstCoordLayer
  rw [Layer.eval_dense, Fin.sum_univ_succ]
  simp [lineEmbedLayer_eval]

lemma firstCoordLayer_eval (e : ℕ) (x : Fin (e + 1) → ℝ) :
    (firstCoordLayer (e + 1)).eval x = fun _ => x 0 := by
  funext r
  unfold firstCoordLayer
  rw [Layer.eval_dense, Fin.sum_univ_succ]
  simp

/-- **Depth separation in every input dimension.** For all `k`, `L`, `m` with
`(m + 1) ^ L ≤ 2 ^ k` and every input dimension `e + 1 ≥ 1`, there is a ReLU network
`ℝ^{e+1} → ℝ` with `k + 1` hidden layers of width `2`, computing the `(k + 1)`-fold tent
map of the first coordinate, such that every ReLU network with
`L` hidden layers of width at most `m` differs from it by at least `1 / 2` somewhere on
the unit cube `[0, 1]^{e+1}`. -/
theorem relu_depth_separation_multiDim (e k L m : ℕ) (hsize : (m + 1) ^ L ≤ 2 ^ k) :
    ∃ deep : Layer (e + 1) 1, deep.IsReLUMLP ∧ deep.depth = k + 1 ∧ deep.width ≤ 2 ∧
      (∀ x : Fin (e + 1) → ℝ, deep.eval x 0 = tent^[k + 1] (x 0)) ∧
      ∀ net : Layer (e + 1) 1, net.IsReLU → net.depth ≤ L → net.width ≤ m →
        ∃ x : Fin (e + 1) → ℝ, (∀ i, 0 ≤ x i ∧ x i ≤ 1) ∧
          1 / 2 ≤ |deep.eval x 0 - net.eval x 0| := by
  have hdeep : ∀ x : Fin (e + 1) → ℝ,
      (firstCoordLayer (e + 1) ⨟ sawtoothNet k).eval x 0 = tent^[k + 1] (x 0) := by
    intro x
    change (sawtoothNet k).eval ((firstCoordLayer (e + 1)).eval x) 0 = _
    rw [firstCoordLayer_eval, sawtoothNet_eval]
  refine ⟨firstCoordLayer (e + 1) ⨟ sawtoothNet k, ⟨trivial, sawtoothNet_isReLUMLP k⟩, ?_, ?_,
    hdeep, fun net hrelu hd hw => ?_⟩
  · change 0 + (sawtoothNet k).depth = k + 1
    rw [sawtoothNet_depth]
    omega
  · have h := sawtoothNet_width k
    change max 0 (sawtoothNet k).width ≤ 2
    omega
  · have hrelu' : (lineEmbedLayer (e + 1) ⨟ net).IsReLU := ⟨trivial, hrelu⟩
    have hd' : (lineEmbedLayer (e + 1) ⨟ net).depth ≤ L := by
      change 0 + net.depth ≤ L
      omega
    have hw' : (lineEmbedLayer (e + 1) ⨟ net).width ≤ m := by
      change max 0 net.width ≤ m
      omega
    obtain ⟨T, hTcard, hT⟩ := (lineEmbedLayer (e + 1) ⨟ net).isCPWA_scalar hrelu' hd' hw'
    obtain ⟨t, h0, h1, ht⟩ := hT.sawtooth_error k (by omega)
    refine ⟨(lineEmbedLayer (e + 1)).eval (fun _ => t), fun i => ?_, ?_⟩
    · rw [lineEmbedLayer_eval]
      split_ifs
      · exact ⟨h0, h1⟩
      · exact ⟨le_rfl, zero_le_one⟩
    · change 1 / 2 ≤ |(sawtoothNet k).eval
        ((firstCoordLayer (e + 1)).eval ((lineEmbedLayer (e + 1)).eval fun _ => t)) 0 - _|
      rw [firstCoordLayer_lineEmbed, sawtoothNet_eval]
      exact ht

/-! ## Parity with logarithmic depth -/

/-- The affine map `x ↦ q · ∑ i, x i`. -/
noncomputable def scaledSumLayer (n : ℕ) (q : ℝ) : Layer n 1 :=
  .dense (fun _ _ => q) (fun _ => 0)

lemma scaledSumLayer_eval (n : ℕ) (q : ℝ) (x : Fin n → ℝ) :
    (scaledSumLayer n q).eval x = fun _ => (∑ i : Fin n, x i) * q := by
  funext r
  change (∑ i : Fin n, q * x i) + 0 = (∑ i : Fin n, x i) * q
  rw [add_zero, ← Finset.mul_sum, mul_comm]

/-- **Parity with logarithmic depth and constant width.** The parity of `n ≤ 2 ^ (k + 1)`
bits is computed exactly by a ReLU network with `k + 1` hidden layers of width `2`: the
first layer reads the Hamming weight and the sawtooth network folds it. By
`Layer.alternating_labels_bound`, a network with `L` hidden layers of width at most `m`
that computes parity from the Hamming weight needs `(m + 1) ^ L ≥ ⌊n / 2⌋ + 1`. -/
theorem relu_parity_log_depth (n k : ℕ) (hn : n ≤ 2 ^ (k + 1)) :
    ∃ net : Layer n 1, net.IsReLUMLP ∧ net.depth = k + 1 ∧ net.width ≤ 2 ∧
      ∀ v : Fin n → Fin 2,
        net.eval (fun i => ((v i : ℕ) : ℝ)) 0 =
          (((∑ i : Fin n, (v i : ℕ)) % 2 : ℕ) : ℝ) := by
  refine ⟨scaledSumLayer n ((1 / 2) ^ (k + 1)) ⨟ sawtoothNet k,
    Layer.IsReLUMLP.seq (by unfold scaledSumLayer; exact trivial) (sawtoothNet_isReLUMLP k),
    ?_, ?_, fun v => ?_⟩
  · change 0 + (sawtoothNet k).depth = k + 1
    rw [sawtoothNet_depth]
    omega
  · have h := sawtoothNet_width k
    change max 0 (sawtoothNet k).width ≤ 2
    omega
  · have hle : ∑ i : Fin n, (v i : ℕ) ≤ n :=
      (Finset.sum_le_sum fun i _ => Nat.le_of_lt_succ (v i).isLt).trans (by simp)
    have hcast : (∑ i : Fin n, ((v i : ℕ) : ℝ)) = ((∑ i : Fin n, (v i : ℕ) : ℕ) : ℝ) :=
      (Nat.cast_sum Finset.univ fun i => (v i : ℕ)).symm
    change (sawtoothNet k).eval ((scaledSumLayer n ((1 / 2) ^ (k + 1))).eval _) 0 = _
    rw [scaledSumLayer_eval, sawtoothNet_eval, hcast]
    exact tent_iterate_dyadic (k + 1) _ (hle.trans hn)

end FNN
end RigorousNN
