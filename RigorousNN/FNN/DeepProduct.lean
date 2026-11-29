/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
import RigorousNN.FNN.DeepSquare

/-!
# Network Combinators and Deep ReLU Approximation of Multiplication

1. **Combinators**: side-by-side composition of affine layers and of deep networks of equal
   depth (`AffineLayer.prod`, `DeepFNN.parallel`, `DeepFNN.parallel_eval`,
   `DeepFNN.parallel_maxWidth`), and composition of a deep network with an affine
   map on either side without changing its depth or width (`DeepFNN.mapInput`, `DeepFNN.mapOutput`).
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

/-! ## Combinators -/

/-- Two affine layers side by side: `(x, y) ↦ (l₁ x, l₂ y)`. -/
def AffineLayer.prod {a b c d : ℕ} (l₁ : AffineLayer a b) (l₂ : AffineLayer c d) :
    AffineLayer (a + c) (b + d) where
  weights := Fin.append (fun r => Fin.append (l₁.weights r) (fun _ => 0))
    (fun r => Fin.append (fun _ => 0) (l₂.weights r))
  biases := Fin.append l₁.biases l₂.biases

lemma AffineLayer.prod_eval {a b c d : ℕ} (l₁ : AffineLayer a b) (l₂ : AffineLayer c d)
    (x : Fin a → ℝ) (y : Fin c → ℝ) :
    (l₁.prod l₂).eval (Fin.append x y) = Fin.append (l₁.eval x) (l₂.eval y) := by
  funext r
  induction r using Fin.addCases with
  | left i =>
    simp only [AffineLayer.prod, AffineLayer.eval, Fin.append_left, Fin.append_right,
      Fin.sum_univ_add]
    simp
  | right i =>
    simp only [AffineLayer.prod, AffineLayer.eval, Fin.append_left, Fin.append_right,
      Fin.sum_univ_add]
    simp

/-- Two deep networks of the same depth side by side. -/
def DeepFNN.parallel {a b c d L : ℕ} :
    DeepFNN a b L → DeepFNN c d L → DeepFNN (a + c) (b + d) L
  | .affine l₁, .affine l₂ => .affine (l₁.prod l₂)
  | .cons l₁ r₁, .cons l₂ r₂ => .cons (l₁.prod l₂) (DeepFNN.parallel r₁ r₂)

/-- Side-by-side networks act independently on the two blocks of the input. -/
theorem DeepFNN.parallel_eval {a b c d L : ℕ} (σ : ℝ → ℝ) (n₁ : DeepFNN a b L)
    (n₂ : DeepFNN c d L) (x : Fin a → ℝ) (y : Fin c → ℝ) :
    (n₁.parallel n₂).eval σ (Fin.append x y) =
      Fin.append (n₁.eval σ x) (n₂.eval σ y) := by
  induction n₁ generalizing c with
  | affine l₁ =>
    cases n₂ with
    | affine l₂ => exact AffineLayer.prod_eval l₁ l₂ x y
  | cons l₁ r₁ ih =>
    cases n₂ with
    | cons l₂ r₂ =>
      have hmid : (fun j => σ ((l₁.prod l₂).eval (Fin.append x y) j)) =
          Fin.append (fun j => σ (l₁.eval x j)) (fun j => σ (l₂.eval y j)) := by
        rw [AffineLayer.prod_eval]
        funext j
        induction j using Fin.addCases with
        | left i => simp only [Fin.append_left]
        | right i => simp only [Fin.append_right]
      change (r₁.parallel r₂).eval σ (fun j => σ ((l₁.prod l₂).eval (Fin.append x y) j)) =
        Fin.append (r₁.eval σ (fun j => σ (l₁.eval x j)))
          (r₂.eval σ (fun j => σ (l₂.eval y j)))
      rw [hmid]
      exact ih r₂ _ _

/-- The width of side-by-side networks is at most the sum of the widths. -/
theorem DeepFNN.parallel_maxWidth {a b c d L : ℕ} (n₁ : DeepFNN a b L)
    (n₂ : DeepFNN c d L) :
    (n₁.parallel n₂).maxWidth ≤ n₁.maxWidth + n₂.maxWidth := by
  induction n₁ generalizing c with
  | affine l₁ =>
    cases n₂ with
    | affine l₂ => exact Nat.zero_le _
  | cons l₁ r₁ ih =>
    cases n₂ with
    | cons l₂ r₂ =>
      have h0 := ih r₂
      have h1 : (DeepFNN.cons l₁ r₁).maxWidth = max _ r₁.maxWidth := rfl
      have h2 : (DeepFNN.cons l₂ r₂).maxWidth = max _ r₂.maxWidth := rfl
      have h3 : ((DeepFNN.cons l₁ r₁).parallel (DeepFNN.cons l₂ r₂)).maxWidth =
          max _ (r₁.parallel r₂).maxWidth := rfl
      rw [h1, h2, h3]
      omega

/-- Pre-compose a deep network with an affine map, absorbing it into the first layer. -/
def DeepFNN.mapInput {a' a b L : ℕ} (l : AffineLayer a' a) :
    DeepFNN a b L → DeepFNN a' b L
  | .affine l₀ => .affine (l₀.comp l)
  | .cons l₀ rest => .cons (l₀.comp l) rest

theorem DeepFNN.mapInput_eval {a' a b L : ℕ} (σ : ℝ → ℝ) (l : AffineLayer a' a)
    (net : DeepFNN a b L) (x : Fin a' → ℝ) :
    (net.mapInput l).eval σ x = net.eval σ (l.eval x) := by
  cases net with
  | affine l₀ => exact AffineLayer.eval_comp l₀ l x
  | cons l₀ rest =>
    change rest.eval σ (fun j => σ ((l₀.comp l).eval x j)) =
      rest.eval σ (fun j => σ (l₀.eval (l.eval x) j))
    rw [AffineLayer.eval_comp]

theorem DeepFNN.mapInput_maxWidth {a' a b L : ℕ} (l : AffineLayer a' a)
    (net : DeepFNN a b L) : (net.mapInput l).maxWidth = net.maxWidth := by
  cases net with
  | affine l₀ => rfl
  | cons l₀ rest => rfl

/-- Post-compose a deep network with an affine map, absorbing it into the last layer. -/
def DeepFNN.mapOutput {a b b' L : ℕ} (l : AffineLayer b b') :
    DeepFNN a b L → DeepFNN a b' L
  | .affine l₀ => .affine (l.comp l₀)
  | .cons l₀ rest => .cons l₀ (DeepFNN.mapOutput l rest)

theorem DeepFNN.mapOutput_eval {a b b' L : ℕ} (σ : ℝ → ℝ) (l : AffineLayer b b')
    (net : DeepFNN a b L) (x : Fin a → ℝ) :
    (net.mapOutput l).eval σ x = l.eval (net.eval σ x) := by
  cases net with
  | affine l₀ => exact AffineLayer.eval_comp l l₀ x
  | cons l₀ rest =>
    change (rest.mapOutput l).eval σ (fun j => σ (l₀.eval x j)) =
      l.eval (rest.eval σ (fun j => σ (l₀.eval x j)))
    exact DeepFNN.mapOutput_eval σ l rest _

theorem DeepFNN.mapOutput_maxWidth {a b b' L : ℕ} (l : AffineLayer b b')
    (net : DeepFNN a b L) : (net.mapOutput l).maxWidth = net.maxWidth := by
  cases net with
  | affine l₀ => rfl
  | cons l₀ rest =>
    have ih := DeepFNN.mapOutput_maxWidth l rest
    have h1 : (DeepFNN.cons l₀ rest).maxWidth = max _ rest.maxWidth := rfl
    have h2 : ((DeepFNN.cons l₀ rest).mapOutput l).maxWidth =
        max _ (rest.mapOutput l).maxWidth := rfl
    rw [h1, h2, ih]

/-! ## Multiplication -/

/-- The affine map `(x, y) ↦ (x, y, (x + y) / 2)`. -/
noncomputable def prodInLayer : AffineLayer 2 (1 + (1 + 1)) where
  weights := Fin.append (fun _ i => if i = 0 then 1 else 0)
    (Fin.append (fun _ i => if i = 0 then 0 else 1) (fun _ _ => 1 / 2))
  biases := fun _ => 0

/-- The affine map `(a, b, c) ↦ 2 c - a / 2 - b / 2`. -/
noncomputable def prodOutLayer : AffineLayer (1 + (1 + 1)) 1 where
  weights := fun _ => Fin.append (fun _ => -(1 / 2))
    (Fin.append (fun _ => -(1 / 2)) (fun _ => 2))
  biases := fun _ => 0

lemma prodInLayer_eval (x : Fin 2 → ℝ) :
    prodInLayer.eval x = Fin.append (fun _ : Fin 1 => x 0)
      (Fin.append (fun _ : Fin 1 => x 1) (fun _ : Fin 1 => (x 0 + x 1) / 2)) := by
  funext r
  induction r using Fin.addCases with
  | left i =>
    simp only [prodInLayer, AffineLayer.eval, Fin.append_left, Fin.sum_univ_two]
    simp
  | right q =>
    induction q using Fin.addCases with
    | left i =>
      simp only [prodInLayer, AffineLayer.eval, Fin.append_left, Fin.append_right,
        Fin.sum_univ_two]
      simp
    | right i =>
      simp only [prodInLayer, AffineLayer.eval, Fin.append_right, Fin.sum_univ_two]
      ring

lemma prodOutLayer_eval (u v w : Fin 1 → ℝ) :
    prodOutLayer.eval (Fin.append u (Fin.append v w)) 0 = 2 * w 0 - u 0 / 2 - v 0 / 2 := by
  change (∑ q : Fin (1 + (1 + 1)),
    prodOutLayer.weights 0 q * Fin.append u (Fin.append v w) q) + prodOutLayer.biases 0 = _
  rw [Fin.sum_univ_add (a := 1) (b := 1 + 1), Fin.sum_univ_add (a := 1) (b := 1)]
  simp only [prodOutLayer, Fin.append_left, Fin.append_right, Fin.sum_univ_one]
  ring

/-- The product network: three square networks side by side between the two affine maps
of the polarization identity. -/
noncomputable def productNet (k : ℕ) : DeepFNN 2 1 (k + 1) :=
  (((squareNet k).parallel ((squareNet k).parallel (squareNet k))).mapInput
    prodInLayer).mapOutput prodOutLayer

theorem productNet_eval (k : ℕ) (x : Fin 2 → ℝ) :
    (productNet k).eval relu x 0 =
      2 * (squareNet k).eval relu (fun _ => (x 0 + x 1) / 2) 0 -
        (squareNet k).eval relu (fun _ => x 0) 0 / 2 -
          (squareNet k).eval relu (fun _ => x 1) 0 / 2 := by
  unfold productNet
  rw [DeepFNN.mapOutput_eval, DeepFNN.mapInput_eval, prodInLayer_eval,
    DeepFNN.parallel_eval, DeepFNN.parallel_eval, prodOutLayer_eval]

theorem productNet_maxWidth (k : ℕ) : (productNet k).maxWidth ≤ 9 := by
  unfold productNet
  rw [DeepFNN.mapOutput_maxWidth, DeepFNN.mapInput_maxWidth]
  have h1 := DeepFNN.parallel_maxWidth (squareNet k)
    ((squareNet k).parallel (squareNet k))
  have h2 := DeepFNN.parallel_maxWidth (squareNet k) (squareNet k)
  have h3 := squareNet_maxWidth k
  omega

/-- **Deep ReLU approximation of multiplication (Yarotsky).** A ReLU network with `k + 1`
hidden layers of width at most `9` approximates `(x, y) ↦ x y` on `[0, 1]^2` within
`2 · 4^{-(k+2)}`. -/
theorem relu_product_approx (k : ℕ) :
    ∃ net : DeepFNN 2 1 (k + 1), net.maxWidth ≤ 9 ∧
      ∀ x : Fin 2 → ℝ, 0 ≤ x 0 → x 0 ≤ 1 → 0 ≤ x 1 → x 1 ≤ 1 →
        |net.eval relu x 0 - x 0 * x 1| ≤ 2 * (1 / 4) ^ (k + 2) := by
  refine ⟨productNet k, productNet_maxWidth k, fun x hx0 hx1 hy0 hy1 => ?_⟩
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

/-! ## Depth separation in every input dimension -/

/-- The embedding `t ↦ (t, 0, …, 0)` of the line into `ℝ^d`. -/
noncomputable def lineEmbedLayer (d : ℕ) : AffineLayer 1 d where
  weights := fun i _ => if (i : ℕ) = 0 then 1 else 0
  biases := fun _ => 0

/-- The projection `x ↦ x₀` of `ℝ^d` onto its first coordinate. -/
noncomputable def firstCoordLayer (d : ℕ) : AffineLayer d 1 where
  weights := fun _ i => if (i : ℕ) = 0 then 1 else 0
  biases := fun _ => 0

lemma lineEmbedLayer_eval (d : ℕ) (t : ℝ) (i : Fin d) :
    (lineEmbedLayer d).eval (fun _ => t) i = if (i : ℕ) = 0 then t else 0 := by
  simp [lineEmbedLayer, AffineLayer.eval]

lemma firstCoordLayer_lineEmbed (e : ℕ) (t : ℝ) :
    (firstCoordLayer (e + 1)).eval ((lineEmbedLayer (e + 1)).eval (fun _ => t)) =
      fun _ => t := by
  funext r
  change (∑ i : Fin (e + 1), (firstCoordLayer (e + 1)).weights r i *
    (lineEmbedLayer (e + 1)).eval (fun _ => t) i) + (firstCoordLayer (e + 1)).biases r = t
  rw [Fin.sum_univ_succ]
  simp [firstCoordLayer, lineEmbedLayer_eval]

lemma firstCoordLayer_eval (e : ℕ) (x : Fin (e + 1) → ℝ) :
    (firstCoordLayer (e + 1)).eval x = fun _ => x 0 := by
  funext r
  change (∑ i : Fin (e + 1), (firstCoordLayer (e + 1)).weights r i * x i) +
    (firstCoordLayer (e + 1)).biases r = x 0
  rw [Fin.sum_univ_succ]
  simp [firstCoordLayer]

/-- **Depth separation in every input dimension.** For all `k`, `L`, `m` with
`(m + 1) ^ L ≤ 2 ^ k` and every input dimension `e + 1 ≥ 1`, there is a ReLU network
`ℝ^{e+1} → ℝ` with `k + 1` hidden layers of width `2`, computing the `(k + 1)`-fold tent
map of the first coordinate, such that every ReLU network with
`L` hidden layers of width at most `m` differs from it by at least `1 / 2` somewhere on
the unit cube `[0, 1]^{e+1}`. -/
theorem relu_depth_separation_multiDim (e k L m : ℕ) (hsize : (m + 1) ^ L ≤ 2 ^ k) :
    ∃ deep : DeepFNN (e + 1) 1 (k + 1), deep.maxWidth ≤ 2 ∧
      (∀ x : Fin (e + 1) → ℝ, deep.eval relu x 0 = tent^[k + 1] (x 0)) ∧
      ∀ net : DeepFNN (e + 1) 1 L, net.maxWidth ≤ m →
        ∃ x : Fin (e + 1) → ℝ, (∀ i, 0 ≤ x i ∧ x i ≤ 1) ∧
          1 / 2 ≤ |deep.eval relu x 0 - net.eval relu x 0| := by
  refine ⟨(sawtoothNet k).mapInput (firstCoordLayer (e + 1)), ?_, fun x => ?_,
    fun net hw => ?_⟩
  · rw [DeepFNN.mapInput_maxWidth]
    exact sawtoothNet_maxWidth k
  · rw [DeepFNN.mapInput_eval, firstCoordLayer_eval, sawtoothNet_eval]
  · have hw' : (net.mapInput (lineEmbedLayer (e + 1))).maxWidth ≤ m := by
      rw [DeepFNN.mapInput_maxWidth]
      exact hw
    obtain ⟨T, hTcard, hT⟩ := (net.mapInput (lineEmbedLayer (e + 1))).isCPWA_scalar hw'
    obtain ⟨t, h0, h1, ht⟩ := hT.sawtooth_error k (by omega)
    rw [DeepFNN.mapInput_eval] at ht
    refine ⟨(lineEmbedLayer (e + 1)).eval (fun _ => t), fun i => ?_, ?_⟩
    · rw [lineEmbedLayer_eval]
      split_ifs
      · exact ⟨h0, h1⟩
      · exact ⟨le_rfl, zero_le_one⟩
    · rw [DeepFNN.mapInput_eval, firstCoordLayer_lineEmbed, sawtoothNet_eval]
      exact ht

/-! ## Parity with logarithmic depth -/

/-- The affine map `x ↦ q · ∑ i, x i`. -/
noncomputable def scaledSumLayer (n : ℕ) (q : ℝ) : AffineLayer n 1 where
  weights := fun _ _ => q
  biases := fun _ => 0

lemma scaledSumLayer_eval (n : ℕ) (q : ℝ) (x : Fin n → ℝ) :
    (scaledSumLayer n q).eval x = fun _ => (∑ i : Fin n, x i) * q := by
  funext r
  change (∑ i : Fin n, q * x i) + 0 = (∑ i : Fin n, x i) * q
  rw [add_zero, ← Finset.mul_sum, mul_comm]

/-- **Parity with logarithmic depth and constant width.** The parity of `n ≤ 2 ^ (k + 1)`
bits is computed exactly by a ReLU network with `k + 1` hidden layers of width `2`: the
first layer reads the Hamming weight and the sawtooth network folds it. By
`DeepFNN.alternating_labels_bound`, a network with `L` hidden layers of width at most `m`
that computes parity from the Hamming weight needs `(m + 1) ^ L ≥ ⌊n / 2⌋ + 1`. -/
theorem relu_parity_log_depth (n k : ℕ) (hn : n ≤ 2 ^ (k + 1)) :
    ∃ net : DeepFNN n 1 (k + 1), net.maxWidth ≤ 2 ∧
      ∀ v : Fin n → Fin 2,
        net.eval relu (fun i => ((v i : ℕ) : ℝ)) 0 =
          (((∑ i : Fin n, (v i : ℕ)) % 2 : ℕ) : ℝ) := by
  refine ⟨(sawtoothNet k).mapInput (scaledSumLayer n ((1 / 2) ^ (k + 1))), ?_, fun v => ?_⟩
  · rw [DeepFNN.mapInput_maxWidth]
    exact sawtoothNet_maxWidth k
  · have hle : ∑ i : Fin n, (v i : ℕ) ≤ n :=
      (Finset.sum_le_sum fun i _ => Nat.le_of_lt_succ (v i).isLt).trans (by simp)
    have hcast : (∑ i : Fin n, ((v i : ℕ) : ℝ)) = ((∑ i : Fin n, (v i : ℕ) : ℕ) : ℝ) :=
      (Nat.cast_sum Finset.univ fun i => (v i : ℕ)).symm
    rw [DeepFNN.mapInput_eval, scaledSumLayer_eval, sawtoothNet_eval, hcast]
    exact tent_iterate_dyadic (k + 1) _ (hle.trans hn)

end FNN
end RigorousNN
