/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
import Mathlib.Algebra.Polynomial.Div
import Mathlib.Algebra.Polynomial.Eval.Defs
import RigorousNN.NN.Attention
import RigorousNN.FNN.DeepSquare
import RigorousNN.FNN.Cybenko

/-!
# Exact Expressive Power and Architectural Separations

Five unconditional architectural expressivity and separation theorems proved directly over the
native `RigorousNN.NN.Layer` and `RigorousNN.NN.SeqLayer` types (with zero wrapper structs or
bridge layers):

1. **Gated Linear Units (`SwiGLU`, `GeGLU`, `ReGLU`, `Bilinear`) vs. ReLU networks**:
   for any gate activation `σ` whose odd part is the identity (`σ t - σ (-t) = t`), a native
   depth-`1`, width-`2` GLU layer computes multiplication `(u, v) ↦ u * v` and squaring
   `x ↦ x ^ 2` identically on `ℝ` (`Layer.mulOfOddGLU`, `Layer.squareOfOddGLU`). Iterating
   squaring computes `x ↦ x ^ (2 ^ k)` in depth `k` and width `2` (`glu_exact_pow_two_pow`),
   and Horner composition computes every univariate polynomial `p` identically in depth
   `p.natDegree` and width at most `2` (`glu_exact_polynomial`). Combined with
   `RigorousNN.FNN.relu_never_exact_square`, this separates depth-`1` `SwiGLU`, `GeGLU`,
   `ReGLU`, and `Bilinear` layers from finite ReLU networks of arbitrary depth and width.
2. **Residual skip connections vs. plain MLPs at width `1` (Lin–Jegelka 2018)**:
   a single-neuron residual unit (`Layer.resUnit`) accumulates one shallow ReLU neuron per block
   at width `1`, realizing every shallow ReLU network identically on `ℝ^d`
   (`resnet_width_one_of_shallow`) and yielding width-`1` universal approximation in every
   dimension (`resnet_width_one_uat`). Even with `DimLE 1` (all signals 1-dimensional), a
   depth-`1` residual ReLU network computes `|x|` identically on `ℝ`, whereas every plain
   `DimLE 1` ReLU MLP of arbitrary depth has error at least `1 / 2` on `[-1, 1]`
   (`residual_width_one_separates_mlp`).
3. **`RMSNorm` vs. `LayerNorm`**:
   `Layer.layerNorm` collapses all constant vectors to the same point, so no downstream layer
   can separate them (`layerNorm_cannot_separate_constants`), whereas `Layer.rmsNorm` with
   positive stabilizer and nonzero gain is globally injective and separates all distinct
   constant inputs (`rmsNorm_separates_constants`).
4. **Native `MaxPool` / Maxout depth-`1` exactness**:
   any finite maximum of affine functions (`maxPool_exact_max_affine`) and any difference of
   two finite maxima of affine functions (`maxPool_exact_diff_max_affine`) is computed
   identically on `ℝ^d` in depth `1`.
5. **Positional and causal `SeqLayer`s vs. position-free attention**:
   every permutation-equivariant `SeqLayer` assigns identical outputs to identical tokens
   (`permEquiv_same_token_same_output`), unconditionally separating full-mask RoPE attention
   (`rotaryAttention_separates_permEquiv`), causal 1D convolution
   (`causalConv1D_separates_permEquiv`), and Elman RNNs (`rnn_separates_permEquiv`) from every
   permutation-equivariant sequence stack.
-/

open scoped BigOperators

namespace RigorousNN
namespace NN

/-! ## Separation 1: Gated Linear Units vs. ReLU networks -/

section GLU

open scoped Layer

/-- The odd part of `relu` is the identity: `relu t - relu (-t) = t`. -/
lemma relu_sub_relu_neg (t : ℝ) : relu t - relu (-t) = t := by
  rcases le_total 0 t with ht | ht
  · simp [relu, max_eq_left ht, max_eq_right (neg_nonpos.mpr ht)]
  · simp [relu, max_eq_right ht, max_eq_left (neg_nonneg.mpr ht)]

/-- A gated linear unit architecture with gate activation `σ`: built from dense layers,
`Layer.glu σ`, identities, sequential and parallel composition, concatenation, and skip
connections. -/
def Layer.IsGLU (σ : ℝ → ℝ) : {a b : ℕ} → Layer a b → Prop
  | _, _, .dense _ _ => True
  | _, _, .act _ => False
  | _, _, .softmax => False
  | _, _, .layerNorm _ _ _ => False
  | _, _, .rmsNorm _ _ => False
  | _, _, .glu τ => τ = σ
  | _, _, .maxPool => False
  | _, _, .identity => True
  | _, _, .seq l₁ l₂ => l₁.IsGLU σ ∧ l₂.IsGLU σ
  | _, _, .par l₁ l₂ => l₁.IsGLU σ ∧ l₂.IsGLU σ
  | _, _, .concat l₁ l₂ => l₁.IsGLU σ ∧ l₂.IsGLU σ
  | _, _, .residual l => l.IsGLU σ

/-- Native depth-`1`, width-`2` GLU multiplication layer `(u, v) ↦ u * (σ v - σ (-v))`, which
equals exact multiplication `u * v` whenever `σ t - σ (-t) = t`. -/
def Layer.mulOfOddGLU (σ : ℝ → ℝ) : Layer 2 1 :=
  Layer.dense (Fin.append ![![1, 0], ![-1, 0]] ![![0, 1], ![0, -1]]) 0 ⨟
    Layer.glu σ ⨟
    Layer.linear (fun _ _ => 1)

/-- `Layer.mulOfOddGLU σ` is a pure `IsGLU σ` architecture. -/
lemma isGLU_mulOfOddGLU (σ : ℝ → ℝ) : (Layer.mulOfOddGLU σ).IsGLU σ :=
  ⟨⟨trivial, rfl⟩, trivial⟩

/-- `Layer.mulOfOddGLU σ` has nonlinear depth `1`. -/
lemma depth_mulOfOddGLU (σ : ℝ → ℝ) : (Layer.mulOfOddGLU σ).depth = 1 := rfl

/-- `Layer.mulOfOddGLU σ` has width `2`. -/
lemma width_mulOfOddGLU (σ : ℝ → ℝ) : (Layer.mulOfOddGLU σ).width = 2 := rfl

/-- On any input `x : Fin 2 → ℝ`, `Layer.mulOfOddGLU σ` computes `x 0 * x 1` identically
whenever `σ` has identity odd part. -/
lemma eval_mulOfOddGLU_apply {σ : ℝ → ℝ} (hodd : ∀ t, σ t - σ (-t) = t) (x : Fin 2 → ℝ) :
    (Layer.mulOfOddGLU σ).eval x 0 = x 0 * x 1 := by
  simp only [Layer.mulOfOddGLU, Layer.linear, Layer.eval_seq, Layer.eval_dense, Layer.eval_glu,
    NN.glu, Pi.zero_apply, add_zero, Fin.sum_univ_two, Fin.append_left, Fin.append_right,
    Matrix.cons_val_zero, Matrix.cons_val_one, one_mul, zero_mul, neg_mul, zero_add]
  have h : x 0 * σ (x 1) + -(x 0 * σ (-(x 1))) = x 0 * (σ (x 1) - σ (-(x 1))) := by ring
  rw [h, hodd]

/-- Exact multiplication `(u, v) ↦ u * v` on all of `ℝ²` in depth `1` and width `2`. -/
theorem eval_mulOfOddGLU {σ : ℝ → ℝ} (hodd : ∀ t, σ t - σ (-t) = t) (u v : ℝ) :
    (Layer.mulOfOddGLU σ).eval ![u, v] 0 = u * v := by
  simpa only [Matrix.cons_val_zero, Matrix.cons_val_one] using
    eval_mulOfOddGLU_apply hodd ![u, v]

/-- Native depth-`1`, width-`2` GLU squaring layer `x ↦ x ^ 2` for any gate activation `σ`
with `σ t - σ (-t) = t`. -/
def Layer.squareOfOddGLU (σ : ℝ → ℝ) : Layer 1 1 :=
  Layer.dense (fun _ _ => 1) 0 ⨟ Layer.mulOfOddGLU σ

/-- `Layer.squareOfOddGLU σ` is a pure `IsGLU σ` architecture. -/
lemma isGLU_squareOfOddGLU (σ : ℝ → ℝ) : (Layer.squareOfOddGLU σ).IsGLU σ :=
  ⟨trivial, isGLU_mulOfOddGLU σ⟩

/-- `Layer.squareOfOddGLU σ` has nonlinear depth `1`. -/
lemma depth_squareOfOddGLU (σ : ℝ → ℝ) : (Layer.squareOfOddGLU σ).depth = 1 := rfl

/-- `Layer.squareOfOddGLU σ` has width `2`. -/
lemma width_squareOfOddGLU (σ : ℝ → ℝ) : (Layer.squareOfOddGLU σ).width = 2 := rfl

/-- Exact squaring `x ↦ x ^ 2` on all of `ℝ` by a depth-`1`, width-`2` GLU layer. -/
theorem eval_squareOfOddGLU {σ : ℝ → ℝ} (hodd : ∀ t, σ t - σ (-t) = t) (x : ℝ) :
    (Layer.squareOfOddGLU σ).eval (fun _ => x) 0 = x ^ 2 := by
  rw [Layer.squareOfOddGLU, Layer.eval_seq, eval_mulOfOddGLU_apply hodd]
  simp only [Layer.eval_dense, Fin.sum_univ_one, one_mul, Pi.zero_apply, add_zero, sq]

private lemma isGLU_chain {d : ℕ} {σ : ℝ → ℝ} {ls : List (Layer d d)}
    (h : ∀ l ∈ ls, l.IsGLU σ) : (Layer.chain ls).IsGLU σ := by
  induction ls with
  | nil => trivial
  | cons l ls ih =>
    exact ⟨h l List.mem_cons_self, ih fun l' hl' => h l' (List.mem_cons_of_mem _ hl')⟩

private lemma width_chain_le {d k : ℕ} {ls : List (Layer d d)} (h : ∀ l ∈ ls, l.width ≤ k) :
    (Layer.chain ls).width ≤ k := by
  induction ls with
  | nil => exact Nat.zero_le k
  | cons l ls ih =>
    change max l.width (Layer.chain ls).width ≤ k
    exact max_le (h l List.mem_cons_self) (ih fun l' hl' => h l' (List.mem_cons_of_mem _ hl'))

/-- Iterating `Layer.squareOfOddGLU σ` `k` times computes `x ↦ x ^ (2 ^ k)` identically on all
of `ℝ` in depth `k` and width at most `2` (equal to `2` whenever `1 ≤ k`). -/
theorem glu_exact_pow_two_pow {σ : ℝ → ℝ} (hodd : ∀ t, σ t - σ (-t) = t) (k : ℕ) :
    ∃ l : Layer 1 1, l.IsGLU σ ∧ l.depth = k ∧ l.width ≤ 2 ∧ (1 ≤ k → l.width = 2) ∧
      ∀ x : ℝ, l.eval (fun _ => x) 0 = x ^ (2 ^ k) := by
  refine ⟨Layer.chain (List.replicate k (Layer.squareOfOddGLU σ)), ?_, ?_, ?_, ?_, ?_⟩
  · exact isGLU_chain fun l hl => by
      rw [List.mem_replicate.mp hl |>.2]
      exact isGLU_squareOfOddGLU σ
  · rw [Layer.depth_chain, List.map_replicate, depth_squareOfOddGLU, List.sum_replicate,
      smul_eq_mul, mul_one]
  · exact width_chain_le fun l hl => by
      rw [List.mem_replicate.mp hl |>.2, width_squareOfOddGLU]
  · intro hk
    obtain ⟨m, rfl⟩ := Nat.exists_eq_add_of_le' hk
    rw [List.replicate_succ, Layer.chain, Layer.width_seq, width_squareOfOddGLU]
    have hle : (Layer.chain (List.replicate m (Layer.squareOfOddGLU σ))).width ≤ 2 :=
      width_chain_le fun l hl => by
        rw [List.mem_replicate.mp hl |>.2, width_squareOfOddGLU]
    exact max_eq_left hle
  · induction k with
    | zero => intro x; simp [Layer.chain]
    | succ k ih =>
      intro x
      rw [List.replicate_succ, Layer.eval_chain_cons]
      have hsq : (Layer.squareOfOddGLU σ).eval (fun _ => x) = fun _ => x ^ 2 := by
        funext i
        rw [Subsingleton.elim i 0, eval_squareOfOddGLU hodd x]
      rw [hsq, ih (x ^ 2), ← pow_mul, ← pow_succ']

/-- **Exact polynomial representation by GLU networks.** For every univariate real polynomial
`p` and any gate activation `σ` with `σ t - σ (-t) = t`, Horner composition produces a native
`Layer 1 1` built solely from dense layers, `Layer.glu σ`, identities, composition, and
concatenation, with depth `p.natDegree` and width at most `2`, computing `p.eval x` identically
on all of `ℝ`. -/
theorem glu_exact_polynomial {σ : ℝ → ℝ} (hodd : ∀ t, σ t - σ (-t) = t) (p : Polynomial ℝ) :
    ∃ l : Layer 1 1, l.IsGLU σ ∧ l.depth = p.natDegree ∧ l.width ≤ 2 ∧
      ∀ x : ℝ, l.eval (fun _ => x) 0 = p.eval x := by
  suffices ∀ n : ℕ, ∀ q : Polynomial ℝ, q.natDegree = n →
      ∃ l : Layer 1 1, l.IsGLU σ ∧ l.depth = n ∧ l.width ≤ 2 ∧
        ∀ x : ℝ, l.eval (fun _ => x) 0 = q.eval x from
    this p.natDegree p rfl
  intro n
  induction n with
  | zero =>
    intro q hq
    refine ⟨Layer.dense 0 (fun _ => q.coeff 0), trivial, rfl, Nat.zero_le 2, fun x => ?_⟩
    have hC : q = Polynomial.C (q.coeff 0) := Polynomial.eq_C_of_natDegree_eq_zero hq
    conv_rhs => rw [hC]
    simp [Layer.eval_dense]
  | succ n ih =>
    intro q hq
    have hdiv_deg : q.divX.natDegree = n := by
      have hne : q.divX ≠ 0 := by
        intro h0
        have hC : q = Polynomial.C (q.coeff 0) := by
          have h1 := Polynomial.X_mul_divX_add q
          rw [h0, mul_zero, zero_add] at h1
          exact h1.symm
        rw [hC, Polynomial.natDegree_C] at hq
        exact Nat.zero_ne_add_one n hq
      have hmul : (Polynomial.X * q.divX).natDegree = q.divX.natDegree + 1 := by
        rw [Polynomial.natDegree_X_mul hne]
      have hadd : (Polynomial.X * q.divX + Polynomial.C (q.coeff 0)).natDegree =
          (Polynomial.X * q.divX).natDegree := by
        refine Polynomial.natDegree_add_eq_left_of_natDegree_lt ?_
        rw [Polynomial.natDegree_C, hmul]
        omega
      rw [Polynomial.X_mul_divX_add] at hadd
      omega
    obtain ⟨lq, hlq_glu, hlq_d, hlq_w, hlq_eval⟩ := ih q.divX hdiv_deg
    let l : Layer 1 1 :=
      Layer.concat Layer.identity lq ⨟ Layer.mulOfOddGLU σ ⨟
        Layer.dense (fun _ _ => 1) (fun _ => q.coeff 0)
    refine ⟨l, ⟨⟨⟨trivial, hlq_glu⟩, isGLU_mulOfOddGLU σ⟩, trivial⟩, ?_, ?_, fun x => ?_⟩
    · change max 0 lq.depth + (Layer.mulOfOddGLU σ).depth + 0 = n + 1
      rw [depth_mulOfOddGLU, hlq_d]
      omega
    · change max (max (0 + lq.width) (Layer.mulOfOddGLU σ).width) 0 ≤ 2
      rw [width_mulOfOddGLU]
      omega
    · simp only [l, Layer.eval_seq, Layer.eval_dense, Fin.sum_univ_one, one_mul]
      rw [eval_mulOfOddGLU_apply hodd]
      have h0 : (Layer.concat Layer.identity lq).eval (fun _ => x) 0 = x := by
        change Fin.append (fun _ : Fin 1 => x) (lq.eval (fun _ => x)) (Fin.castAdd 1 0) = x
        rw [Fin.append_left]
      have h1 : (Layer.concat Layer.identity lq).eval (fun _ => x) 1 = q.divX.eval x := by
        change Fin.append (fun _ : Fin 1 => x) (lq.eval (fun _ => x)) (Fin.natAdd 1 0) =
          q.divX.eval x
        rw [Fin.append_right, hlq_eval x]
      rw [h0, h1]
      have hdecomp := congrArg (Polynomial.eval x) (Polynomial.X_mul_divX_add q)
      simp only [Polynomial.eval_add, Polynomial.eval_mul, Polynomial.eval_X,
        Polynomial.eval_C] at hdecomp
      exact hdecomp

/-- Unified unconditional separation: for ANY gate activation `σ` with `σ t - σ (-t) = t`, a
depth-`1`, width-`2` `IsGLU σ` layer computes `x ^ 2` identically on `ℝ`, whereas no finite
`IsReLU` layer of any depth or width agrees with `x ^ 2` on `[0, 1]`. -/
theorem oddGLU_exact_square_separates_relu {σ : ℝ → ℝ} (hodd : ∀ t, σ t - σ (-t) = t) :
    (∃ g : Layer 1 1, g.IsGLU σ ∧ g.depth = 1 ∧ g.width = 2 ∧
      ∀ x : ℝ, g.eval (fun _ => x) 0 = x ^ 2) ∧
    (∀ r : Layer 1 1, r.IsReLU →
      ∃ x : ℝ, 0 ≤ x ∧ x ≤ 1 ∧ r.eval (fun _ => x) 0 ≠ x ^ 2) :=
  ⟨⟨Layer.squareOfOddGLU σ, isGLU_squareOfOddGLU σ, depth_squareOfOddGLU σ,
      width_squareOfOddGLU σ, eval_squareOfOddGLU hodd⟩,
    fun r hr => FNN.relu_never_exact_square r hr⟩

/-- **SwiGLU vs. ReLU separation:** a native depth-`1`, width-`2` SwiGLU layer computes
`x ↦ x ^ 2` identically on `ℝ`, whereas no finite ReLU network of any depth or width agrees
with `x ^ 2` on `[0, 1]`. -/
theorem swiglu_exact_square_separates_relu :
    (∃ g : Layer 1 1, g.IsGLU NN.silu ∧ g.depth = 1 ∧ g.width = 2 ∧
      ∀ x : ℝ, g.eval (fun _ => x) 0 = x ^ 2) ∧
    (∀ r : Layer 1 1, r.IsReLU →
      ∃ x : ℝ, 0 ≤ x ∧ x ≤ 1 ∧ r.eval (fun _ => x) 0 ≠ x ^ 2) :=
  oddGLU_exact_square_separates_relu silu_sub_silu_neg

/-- **GeGLU vs. ReLU separation:** a native depth-`1`, width-`2` GeGLU layer computes
`x ↦ x ^ 2` identically on `ℝ`, whereas no finite ReLU network of any depth or width agrees
with `x ^ 2` on `[0, 1]`. -/
theorem geglu_exact_square_separates_relu :
    (∃ g : Layer 1 1, g.IsGLU NN.geluTanh ∧ g.depth = 1 ∧ g.width = 2 ∧
      ∀ x : ℝ, g.eval (fun _ => x) 0 = x ^ 2) ∧
    (∀ r : Layer 1 1, r.IsReLU →
      ∃ x : ℝ, 0 ≤ x ∧ x ≤ 1 ∧ r.eval (fun _ => x) 0 ≠ x ^ 2) :=
  oddGLU_exact_square_separates_relu geluTanh_sub_geluTanh_neg

/-- **ReGLU vs. ReLU separation:** a native depth-`1`, width-`2` ReGLU layer computes
`x ↦ x ^ 2` identically on `ℝ`, whereas no finite ReLU network of any depth or width agrees
with `x ^ 2` on `[0, 1]`. -/
theorem reglu_exact_square_separates_relu :
    (∃ g : Layer 1 1, g.IsGLU NN.relu ∧ g.depth = 1 ∧ g.width = 2 ∧
      ∀ x : ℝ, g.eval (fun _ => x) 0 = x ^ 2) ∧
    (∀ r : Layer 1 1, r.IsReLU →
      ∃ x : ℝ, 0 ≤ x ∧ x ≤ 1 ∧ r.eval (fun _ => x) 0 ≠ x ^ 2) :=
  oddGLU_exact_square_separates_relu relu_sub_relu_neg

/-- **Bilinear GLU vs. ReLU separation:** a native depth-`1`, width-`1` bilinear gate computes
`x ↦ x ^ 2` identically on `ℝ`, whereas no finite ReLU network of any depth or width agrees
with `x ^ 2` on `[0, 1]`. -/
theorem bilinear_exact_square_separates_relu :
    (∃ g : Layer 1 1, g.IsGLU id ∧ g.depth = 1 ∧ g.width = 1 ∧
      ∀ x : ℝ, g.eval (fun _ => x) 0 = x ^ 2) ∧
    (∀ r : Layer 1 1, r.IsReLU →
      ∃ x : ℝ, 0 ≤ x ∧ x ≤ 1 ∧ r.eval (fun _ => x) 0 ≠ x ^ 2) := by
  refine ⟨⟨Layer.dense (fun _ _ => 1) 0 ⨟ Layer.bilinear, ⟨trivial, rfl⟩, rfl, rfl, ?_⟩,
    fun r hr => FNN.relu_never_exact_square r hr⟩
  intro x
  simp [Layer.bilinear, NN.glu, sq]

end GLU

/-! ## Separation 2: Residual skip connections vs. plain MLPs at width `1` (Lin–Jegelka 2018) -/

section ResidualWidthOne

open scoped Layer

/-- A single-neuron ReLU residual block on `ℝ^{d+1}` that leaves the first `d` coordinates
untouched and adds `c * relu (⟨w, x⟩ + b)` to the accumulator coordinate. -/
def Layer.resUnit {d : ℕ} (w : Fin d → ℝ) (b c : ℝ) : Layer (d + 1) (d + 1) :=
  Layer.residual
    (Layer.dense (fun (_ : Fin 1) j => Fin.lastCases 0 w j) (fun _ => b) ⨟
      Layer.relu (a := 1) ⨟
      Layer.dense (fun j (_ : Fin 1) => Fin.lastCases c (fun _ => 0) j) 0)

/-- `Layer.resUnit` is a ReLU architecture. -/
lemma resUnit_isReLU {d : ℕ} (w : Fin d → ℝ) (b c : ℝ) : (Layer.resUnit w b c).IsReLU :=
  ⟨⟨trivial, rfl⟩, trivial⟩

/-- `Layer.resUnit` has nonlinear depth `1`. -/
lemma resUnit_depth {d : ℕ} (w : Fin d → ℝ) (b c : ℝ) : (Layer.resUnit w b c).depth = 1 := rfl

/-- `Layer.resUnit` has width `1`. -/
lemma resUnit_width {d : ℕ} (w : Fin d → ℝ) (b c : ℝ) : (Layer.resUnit w b c).width = 1 := rfl

/-- Evaluating a single-neuron residual block on `(x, y)` preserves `x` and increments the
accumulator `y` by `c * relu (⟨w, x⟩ + b)`. -/
theorem eval_resUnit {d : ℕ} (w : Fin d → ℝ) (b c : ℝ) (x : Fin d → ℝ) (y : ℝ) :
    (Layer.resUnit w b c).eval (Fin.snoc x y) =
      Fin.snoc x (y + c * relu ((∑ i : Fin d, w i * x i) + b)) := by
  funext j
  simp only [Layer.resUnit, Layer.relu, Layer.eval_residual, Layer.eval_seq, Layer.eval_dense,
    Layer.eval_act, Fin.sum_univ_one, Pi.zero_apply, add_zero]
  have hdot : (∑ k : Fin (d + 1), Fin.lastCases 0 w k * Fin.snoc x y k) =
      ∑ i : Fin d, w i * x i := by
    rw [Fin.sum_univ_castSucc]
    simp only [Fin.lastCases_castSucc, Fin.snoc_castSucc, Fin.lastCases_last, Fin.snoc_last,
      zero_mul, add_zero]
  rw [hdot]
  refine Fin.lastCases ?_ (fun i => ?_) j
  · simp only [Fin.snoc_last, Fin.lastCases_last]
  · simp only [Fin.snoc_castSucc, Fin.lastCases_castSucc, zero_mul, add_zero]

private lemma eval_chain_resUnit {d : ℕ} :
    ∀ (m : ℕ) (W : Fin m → Fin d → ℝ) (B C : Fin m → ℝ) (x : Fin d → ℝ) (y : ℝ),
      (Layer.chain (List.ofFn fun j : Fin m => Layer.resUnit (W j) (B j) (C j))).eval
          (Fin.snoc x y) =
        Fin.snoc x (y + ∑ j : Fin m, C j * relu ((∑ i : Fin d, W j i * x i) + B j))
  | 0, _, _, _, x, y => by simp [Layer.chain]
  | m + 1, W, B, C, x, y => by
    rw [List.ofFn_succ, Layer.eval_chain_cons, eval_resUnit, eval_chain_resUnit m]
    congr 1
    rw [Fin.sum_univ_succ, add_assoc]

/-- **Exact simulation of any shallow ReLU network by a width-`1` ResNet.** Every
single-hidden-layer ReLU network of width `m` on `ℝ^d` is realized identically on all of `ℝ^d`
by a native ReLU residual network of width at most `1` and depth `m`. -/
theorem resnet_width_one_of_shallow {d m : ℕ} (W : Fin m → Fin d → ℝ) (B C : Fin m → ℝ) :
    ∃ l : Layer d 1, l.IsReLU ∧ l.width ≤ 1 ∧ l.depth = m ∧
      ∀ x : Fin d → ℝ, l.eval x 0 = (Layer.shallow NN.relu W B (fun _ : Fin 1 => C)).eval x 0 := by
  let embed : Layer d (d + 1) :=
    Layer.dense (fun j i => Fin.lastCases 0 (fun r => if r = i then 1 else 0) j) 0
  let units : List (Layer (d + 1) (d + 1)) :=
    List.ofFn fun j : Fin m => Layer.resUnit (W j) (B j) (C j)
  let proj : Layer (d + 1) 1 :=
    Layer.dense (fun _ j => Fin.lastCases 1 (fun _ => 0) j) 0
  let l : Layer d 1 := embed ⨟ Layer.chain units ⨟ proj
  refine ⟨l, ?_, ?_, ?_, fun x => ?_⟩
  · refine ⟨⟨trivial, Layer.isReLU_chain fun u hu => ?_⟩, trivial⟩
    rcases List.mem_ofFn.mp hu with ⟨j, rfl⟩
    exact resUnit_isReLU (W j) (B j) (C j)
  · change max (max 0 (Layer.chain units).width) 0 ≤ 1
    have hw : (Layer.chain units).width ≤ 1 := by
      refine width_chain_le fun u hu => ?_
      rcases List.mem_ofFn.mp hu with ⟨j, rfl⟩
      rw [resUnit_width]
    omega
  · change 0 + (Layer.chain units).depth + 0 = m
    rw [Layer.depth_chain]
    have hmap : units.map Layer.depth = List.replicate m 1 := by
      simp only [units, List.map_ofFn]
      exact List.ofFn_const m 1
    rw [hmap, List.sum_replicate, smul_eq_mul]
    omega
  · have hembed : embed.eval x = Fin.snoc x 0 := by
      funext j
      refine Fin.lastCases ?_ (fun r => ?_) j
      · simp [embed]
      · simp [embed, ite_mul]
    have hproj : ∀ z : ℝ, proj.eval (Fin.snoc x z) 0 = z := by
      intro z
      simp only [proj, Layer.eval_dense, Pi.zero_apply, add_zero, Fin.sum_univ_castSucc,
        Fin.lastCases_castSucc, Fin.lastCases_last, Fin.snoc_last, zero_mul, Finset.sum_const_zero,
        zero_add, one_mul]
    simp only [l, Layer.eval_seq, hembed, units, eval_chain_resUnit, zero_add, hproj,
      Layer.shallow_eval]

/-- **Universal approximation theorem for width-`1` ReLU ResNets (Lin–Jegelka 2018).** For
every input dimension `d`, every compact `K ⊂ ℝ^d`, every function continuous on `K`, and
every `ε > 0`, there is a native ReLU network of width at most `1` approximating `f` uniformly
within `ε` on `K`. -/
theorem resnet_width_one_uat {d : ℕ} {K : Set (Fin d → ℝ)} (hK : IsCompact K)
    (f : (Fin d → ℝ) → ℝ) (hf : ContinuousOn f K) {ε : ℝ} (hε : 0 < ε) :
    ∃ l : Layer d 1, l.IsReLU ∧ l.width ≤ 1 ∧ ∀ x ∈ K, |f x - l.eval x 0| < ε := by
  obtain ⟨u, hu, hbd⟩ := FNN.relu_uat hK f hf hε
  obtain ⟨m, W, B, C, hu_eq⟩ := hu
  obtain ⟨l, hl_relu, hl_w, _, hl_eval⟩ := resnet_width_one_of_shallow W B C
  refine ⟨l, hl_relu, hl_w, fun x hx => ?_⟩
  rw [hl_eval x]
  change |f x - (Layer.shallowScalar NN.relu W B C).eval x 0| < ε
  rw [hu_eq x]
  exact hbd x hx

/-- A native depth-`1`, width-`1`, `DimLE 1` residual ReLU network computing `x ↦ |x|`
identically on all of `ℝ`: `x ↦ -x + 2 * relu (-(-x)) = |x|`. -/
def Layer.absResNet : Layer 1 1 :=
  Layer.dense (fun _ _ => -1) 0 ⨟
    Layer.residual
      (Layer.dense (fun _ _ => -1) 0 ⨟ Layer.relu (a := 1) ⨟ Layer.dense (fun _ _ => 2) 0)

/-- `Layer.absResNet` is a ReLU architecture. -/
lemma absResNet_isReLU : Layer.absResNet.IsReLU :=
  ⟨trivial, ⟨trivial, rfl⟩, trivial⟩

/-- `Layer.absResNet` has nonlinear depth `1`. -/
lemma absResNet_depth : Layer.absResNet.depth = 1 := rfl

/-- `Layer.absResNet` has width `1`. -/
lemma absResNet_width : Layer.absResNet.width = 1 := rfl

/-- Every intermediate signal in `Layer.absResNet` is `1`-dimensional. -/
lemma absResNet_dimLE : Layer.absResNet.DimLE 1 :=
  ⟨⟨le_rfl, le_rfl⟩, ⟨⟨⟨le_rfl, le_rfl⟩, le_rfl⟩, ⟨le_rfl, le_rfl⟩⟩⟩

/-- `Layer.absResNet` computes the absolute value `|x|` identically on all of `ℝ`. -/
theorem eval_absResNet (x : ℝ) : Layer.absResNet.eval (fun _ => x) 0 = |x| := by
  simp only [Layer.absResNet, Layer.relu, Layer.eval_seq, Layer.eval_residual, Layer.eval_dense,
    Layer.eval_act, Fin.sum_univ_one, Pi.zero_apply, add_zero, neg_mul, one_mul, neg_neg]
  rcases le_total 0 x with hx | hx
  · rw [abs_of_nonneg hx, NN.relu, max_eq_left hx]
    ring
  · rw [abs_of_nonpos hx, NN.relu, max_eq_right hx]
    ring

/-- **Unconditional width-`1` separation between ResNets and plain MLPs.** Even with every
intermediate signal restricted to dimension `1` (`DimLE 1`), a depth-`1` residual ReLU
network computes `|x|` identically on `ℝ`, whereas every plain `DimLE 1` ReLU MLP of arbitrary
depth has uniform error at least `1 / 2` against `|x|` on `[-1, 1]`. -/
theorem residual_width_one_separates_mlp :
    (Layer.absResNet.IsReLU ∧ Layer.absResNet.depth = 1 ∧ Layer.absResNet.width = 1 ∧
      Layer.absResNet.DimLE 1 ∧ ∀ x : ℝ, Layer.absResNet.eval (fun _ => x) 0 = |x|) ∧
    (∀ l : Layer 1 1, l.IsReLUMLP → l.DimLE 1 →
      ∃ x ∈ Set.Icc (-1 : ℝ) 1, 1 / 2 ≤ |(|x|) - l.eval (fun _ => x) 0|) := by
  refine ⟨⟨absResNet_isReLU, absResNet_depth, absResNet_width, absResNet_dimLE, eval_absResNet⟩,
    fun l hmlp hdim => ?_⟩
  by_contra hcon
  have hclose : ∀ x ∈ Set.Icc (-1 : ℝ) 1, |(|x|) - l.eval (fun _ => x) 0| < 1 / 2 := by
    intro x hx
    by_contra h
    exact hcon ⟨x, hx, not_lt.mp h⟩
  have cneg := abs_lt.mp (hclose (-1) ⟨le_rfl, by norm_num⟩)
  have czero := abs_lt.mp (hclose 0 ⟨by norm_num, by norm_num⟩)
  have cpos := abs_lt.mp (hclose 1 ⟨by norm_num, le_rfl⟩)
  norm_num at cneg czero cpos
  rcases l.monotone_or_antitone_of_dimLE_one hmlp hdim (fun _ x => x)
      (fun _ => Or.inl fun _ _ h => h) 0 with hmono | hanti
  · have h : l.eval (fun _ => (-1 : ℝ)) 0 ≤ l.eval (fun _ => (0 : ℝ)) 0 :=
      hmono (by norm_num)
    linarith [cneg.2, czero.1]
  · have h : l.eval (fun _ => (1 : ℝ)) 0 ≤ l.eval (fun _ => (0 : ℝ)) 0 :=
      hanti (by norm_num)
    linarith [cpos.2, czero.1]

end ResidualWidthOne

/-! ## Separation 3: `RMSNorm` vs. `LayerNorm` expressivity -/

section NormSeparation

open scoped Layer

/-- **`LayerNorm` collapses all constant vectors.** Regardless of the gain `γ`, bias `β`,
stabilizer `ε`, or any downstream layer `l`, `Layer.layerNorm γ β ε ⨟ l` produces identical
outputs on all constant inputs. -/
theorem layerNorm_cannot_separate_constants {n b : ℕ} (γ β : Fin n → ℝ) (ε : ℝ)
    (l : Layer n b) (c₁ c₂ : ℝ) :
    (Layer.layerNorm γ β ε ⨟ l).eval (fun _ => c₁) =
      (Layer.layerNorm γ β ε ⨟ l).eval (fun _ => c₂) := by
  simp only [Layer.eval_seq, Layer.eval_layerNorm]
  have h1 : layerNorm γ β ε (fun _ => c₁) = layerNorm γ β ε (fun _ => 0) := by
    simpa only [zero_add] using layerNorm_add_const γ β ε (fun _ => 0) c₁
  have h2 : layerNorm γ β ε (fun _ => c₂) = layerNorm γ β ε (fun _ => 0) := by
    simpa only [zero_add] using layerNorm_add_const γ β ε (fun _ => 0) c₂
  rw [h1, h2]

/-- With positive stabilizer and everywhere-nonzero gain, `Layer.rmsNorm` is globally injective
on `ℝ^n`. -/
theorem rmsNorm_layer_injective {n : ℕ} {γ : Fin n → ℝ} (hγ : ∀ j, γ j ≠ 0)
    {ε : ℝ} (hε : 0 < ε) : Function.Injective (Layer.rmsNorm γ ε).eval :=
  rmsNorm_injective hγ hε

/-- **`RMSNorm` separates distinct constants.** Whenever `n ≥ 1`, `ε > 0`, and every gain
coordinate is nonzero, `Layer.rmsNorm γ ε` maps distinct constant vectors to distinct outputs,
in contrast to `layerNorm_cannot_separate_constants`. -/
theorem rmsNorm_separates_constants {n : ℕ} (hn : 1 ≤ n) {γ : Fin n → ℝ} (hγ : ∀ j, γ j ≠ 0)
    {ε : ℝ} (hε : 0 < ε) {c₁ c₂ : ℝ} (hc : c₁ ≠ c₂) :
    (Layer.rmsNorm γ ε).eval (fun _ => c₁) ≠ (Layer.rmsNorm γ ε).eval (fun _ => c₂) := by
  intro heq
  have hconst : (fun _ : Fin n => c₁) = fun _ : Fin n => c₂ :=
    rmsNorm_layer_injective hγ hε heq
  exact hc (congrFun hconst ⟨0, hn⟩)

end NormSeparation

/-! ## Separation 4: Native `MaxPool` / Maxout depth-`1` exact representation -/

section Maxout

open scoped Layer

/-- A Maxout / max-pooling architecture: built from dense layers, `Layer.maxPool`, identities,
sequential and parallel composition, concatenation, and skip connections. -/
def Layer.IsMaxout : {a b : ℕ} → Layer a b → Prop
  | _, _, .dense _ _ => True
  | _, _, .act _ => False
  | _, _, .softmax => False
  | _, _, .layerNorm _ _ _ => False
  | _, _, .rmsNorm _ _ => False
  | _, _, .glu _ => False
  | _, _, .maxPool => True
  | _, _, .identity => True
  | _, _, .seq l₁ l₂ => l₁.IsMaxout ∧ l₂.IsMaxout
  | _, _, .par l₁ l₂ => l₁.IsMaxout ∧ l₂.IsMaxout
  | _, _, .concat l₁ l₂ => l₁.IsMaxout ∧ l₂.IsMaxout
  | _, _, .residual l => l.IsMaxout

/-- Native depth-`1` Maxout layer computing the pointwise maximum of `k + 1` affine functionals
on `ℝ^d`. -/
def Layer.maxAffine {d k : ℕ} (W : Fin (k + 1) → Fin d → ℝ) (b : Fin (k + 1) → ℝ) : Layer d 1 :=
  Layer.dense (fun idx i => W (finProdFinEquiv.symm idx).2 i)
    (fun idx => b (finProdFinEquiv.symm idx).2) ⨟ (Layer.maxPool : Layer (1 * (k + 1)) 1)

/-- `Layer.maxAffine` is a pure Maxout architecture. -/
lemma isMaxout_maxAffine {d k : ℕ} (W : Fin (k + 1) → Fin d → ℝ) (b : Fin (k + 1) → ℝ) :
    (Layer.maxAffine W b).IsMaxout := ⟨trivial, trivial⟩

/-- `Layer.maxAffine` has nonlinear depth `1`. -/
lemma depth_maxAffine {d k : ℕ} (W : Fin (k + 1) → Fin d → ℝ) (b : Fin (k + 1) → ℝ) :
    (Layer.maxAffine W b).depth = 1 := rfl

/-- `Layer.maxAffine` has width `1`. -/
lemma width_maxAffine {d k : ℕ} (W : Fin (k + 1) → Fin d → ℝ) (b : Fin (k + 1) → ℝ) :
    (Layer.maxAffine W b).width = 1 := rfl

/-- Exact evaluation of `Layer.maxAffine` as the maximum of `k + 1` affine functionals. -/
lemma eval_maxAffine {d k : ℕ} (W : Fin (k + 1) → Fin d → ℝ) (b : Fin (k + 1) → ℝ)
    (x : Fin d → ℝ) :
    (Layer.maxAffine W b).eval x 0 =
      Finset.univ.sup' Finset.univ_nonempty fun r : Fin (k + 1) =>
        (∑ i : Fin d, W r i * x i) + b r := by
  simp only [Layer.maxAffine, Layer.eval_seq, Layer.eval_maxPool, Layer.eval_dense,
    Equiv.symm_apply_apply]

/-- **Exact depth-`1` Maxout representation of finite maxima of affine functions.** -/
theorem maxPool_exact_max_affine {d k : ℕ}
    (W : Fin (k + 1) → Fin d → ℝ) (b : Fin (k + 1) → ℝ) :
    ∃ l : Layer d 1, l.IsMaxout ∧ l.depth = 1 ∧ l.width = 1 ∧
      ∀ x : Fin d → ℝ,
        l.eval x 0 = Finset.univ.sup' Finset.univ_nonempty fun r : Fin (k + 1) =>
          (∑ i : Fin d, W r i * x i) + b r :=
  ⟨Layer.maxAffine W b, isMaxout_maxAffine W b, depth_maxAffine W b, width_maxAffine W b,
    eval_maxAffine W b⟩

/-- Native depth-`1`, width-`2` Maxout layer computing the difference of two finite maxima of
affine functionals on `ℝ^d`. -/
def Layer.diffMaxAffine {d k₁ k₂ : ℕ}
    (W₁ : Fin (k₁ + 1) → Fin d → ℝ) (b₁ : Fin (k₁ + 1) → ℝ)
    (W₂ : Fin (k₂ + 1) → Fin d → ℝ) (b₂ : Fin (k₂ + 1) → ℝ) : Layer d 1 :=
  Layer.concat (Layer.maxAffine W₁ b₁) (Layer.maxAffine W₂ b₂) ⨟
    Layer.dense (fun _ => Fin.append (fun _ : Fin 1 => (1 : ℝ)) (fun _ : Fin 1 => -1)) 0

/-- `Layer.diffMaxAffine` is a pure Maxout architecture. -/
lemma isMaxout_diffMaxAffine {d k₁ k₂ : ℕ}
    (W₁ : Fin (k₁ + 1) → Fin d → ℝ) (b₁ : Fin (k₁ + 1) → ℝ)
    (W₂ : Fin (k₂ + 1) → Fin d → ℝ) (b₂ : Fin (k₂ + 1) → ℝ) :
    (Layer.diffMaxAffine W₁ b₁ W₂ b₂).IsMaxout :=
  ⟨⟨isMaxout_maxAffine W₁ b₁, isMaxout_maxAffine W₂ b₂⟩, trivial⟩

/-- `Layer.diffMaxAffine` has nonlinear depth `1`. -/
lemma depth_diffMaxAffine {d k₁ k₂ : ℕ}
    (W₁ : Fin (k₁ + 1) → Fin d → ℝ) (b₁ : Fin (k₁ + 1) → ℝ)
    (W₂ : Fin (k₂ + 1) → Fin d → ℝ) (b₂ : Fin (k₂ + 1) → ℝ) :
    (Layer.diffMaxAffine W₁ b₁ W₂ b₂).depth = 1 := rfl

/-- `Layer.diffMaxAffine` has width `2`. -/
lemma width_diffMaxAffine {d k₁ k₂ : ℕ}
    (W₁ : Fin (k₁ + 1) → Fin d → ℝ) (b₁ : Fin (k₁ + 1) → ℝ)
    (W₂ : Fin (k₂ + 1) → Fin d → ℝ) (b₂ : Fin (k₂ + 1) → ℝ) :
    (Layer.diffMaxAffine W₁ b₁ W₂ b₂).width = 2 := rfl

/-- Exact evaluation of `Layer.diffMaxAffine` as the difference of two maxima of affine
functionals. -/
lemma eval_diffMaxAffine {d k₁ k₂ : ℕ}
    (W₁ : Fin (k₁ + 1) → Fin d → ℝ) (b₁ : Fin (k₁ + 1) → ℝ)
    (W₂ : Fin (k₂ + 1) → Fin d → ℝ) (b₂ : Fin (k₂ + 1) → ℝ) (x : Fin d → ℝ) :
    (Layer.diffMaxAffine W₁ b₁ W₂ b₂).eval x 0 =
      (Finset.univ.sup' Finset.univ_nonempty fun r : Fin (k₁ + 1) =>
        (∑ i : Fin d, W₁ r i * x i) + b₁ r) -
      (Finset.univ.sup' Finset.univ_nonempty fun r : Fin (k₂ + 1) =>
        (∑ i : Fin d, W₂ r i * x i) + b₂ r) := by
  simp only [Layer.diffMaxAffine, Layer.eval_seq, Layer.eval_dense, Layer.eval_concat,
    Pi.zero_apply, add_zero, Fin.sum_univ_add, Fin.sum_univ_one, Fin.append_left,
    Fin.append_right, one_mul, neg_mul, eval_maxAffine, ← sub_eq_add_neg]

/-- **Exact depth-`1` Maxout representation of differences of maxima of affine functions.** -/
theorem maxPool_exact_diff_max_affine {d k₁ k₂ : ℕ}
    (W₁ : Fin (k₁ + 1) → Fin d → ℝ) (b₁ : Fin (k₁ + 1) → ℝ)
    (W₂ : Fin (k₂ + 1) → Fin d → ℝ) (b₂ : Fin (k₂ + 1) → ℝ) :
    ∃ l : Layer d 1, l.IsMaxout ∧ l.depth = 1 ∧ l.width = 2 ∧
      ∀ x : Fin d → ℝ,
        l.eval x 0 =
          (Finset.univ.sup' Finset.univ_nonempty fun r : Fin (k₁ + 1) =>
            (∑ i : Fin d, W₁ r i * x i) + b₁ r) -
          (Finset.univ.sup' Finset.univ_nonempty fun r : Fin (k₂ + 1) =>
            (∑ i : Fin d, W₂ r i * x i) + b₂ r) :=
  ⟨Layer.diffMaxAffine W₁ b₁ W₂ b₂, isMaxout_diffMaxAffine W₁ b₁ W₂ b₂,
    depth_diffMaxAffine W₁ b₁ W₂ b₂, width_diffMaxAffine W₁ b₁ W₂ b₂,
    eval_diffMaxAffine W₁ b₁ W₂ b₂⟩

end Maxout

/-! ## Separation 5: Positional and causal `SeqLayer`s vs. position-free attention -/

section SequenceSeparation

/-- **Identical-token rigidity of permutation-equivariant sequence layers.** Every
permutation-equivariant `SeqLayer` maps any two positions holding the same token to the exact
same output vector. -/
theorem permEquiv_same_token_same_output {T d e : ℕ} (l : SeqLayer T d e)
    (h : l.IsPermEquivariant) (X : Fin T → Fin d → ℝ) {t₁ t₂ : Fin T}
    (ht : X t₁ = X t₂) : l.eval X t₁ = l.eval X t₂ := by
  have hX : (fun t => X (Equiv.swap t₁ t₂ t)) = X := by
    funext t
    by_cases h1 : t = t₁
    · subst h1; simp [ht]
    · by_cases h2 : t = t₂
      · subst h2; simp [ht]
      · simp [Equiv.swap_apply_of_ne_of_ne h1 h2]
  have hperm := l.eval_perm h (Equiv.swap t₁ t₂) X
  rw [hX] at hperm
  simpa only [Equiv.swap_apply_left] using congrFun hperm t₁

private def eye2 : Fin 2 → Fin 2 → ℝ := fun i j => if i = j then 1 else 0

private lemma sum_eye2_mul (x : Fin 2 → ℝ) (i : Fin 2) :
    ∑ a : Fin 2, eye2 i a * x a = x i := by
  simp [eye2, ite_mul]

/-- **Full-mask RoPE attention strictly separates position-free attention.** A concrete 1-head
full-mask `SeqLayer.rotaryAttention` with zero `addPos` distinguishes two identical tokens
`X 0 = X 1 = e₁` in the sequence `(e₁, e₁, e₂)`, which is impossible for any
`IsPermEquivariant` `SeqLayer`. -/
theorem rotaryAttention_separates_permEquiv :
    ∃ (freqs : Fin 1 → ℝ) (heads : Fin 1 → AttentionHead 2 (1 + 1) 2)
      (WO : Fin 2 → Fin 1 → Fin 2 → ℝ),
      ∀ l : SeqLayer 3 2 2, l.IsPermEquivariant →
        (SeqLayer.rotaryAttention (fullMask 3) freqs heads WO).eval ≠ l.eval := by
  let freqs : Fin 1 → ℝ := fun _ => Real.pi / 2
  let head : AttentionHead 2 (1 + 1) 2 := ⟨eye2, eye2, eye2⟩
  let heads : Fin 1 → AttentionHead 2 (1 + 1) 2 := fun _ => head
  let WO : Fin 2 → Fin 1 → Fin 2 → ℝ := fun j _ r => eye2 j r
  refine ⟨freqs, heads, WO, fun l hl heq => ?_⟩
  let X : Fin 3 → Fin 2 → ℝ := ![![1, 0], ![1, 0], ![0, 1]]
  have hX01 : X 0 = X 1 := rfl
  have hl01 : l.eval X 0 1 = l.eval X 1 1 :=
    congrFun (permEquiv_same_token_same_output l hl X hX01) 1
  have hscore_e1 : ∀ (pt ps : ℝ) (y : Fin 2 → ℝ),
      head.rotaryScore freqs pt ps ![1, 0] y =
        Real.cos ((pt - ps) * (Real.pi / 2)) * y 0 +
          Real.sin ((pt - ps) * (Real.pi / 2)) * y 1 := by
    intro pt ps y
    rw [head.rotaryScore_eq_relative]
    unfold AttentionHead.rotaryScore
    simp_rw [show head.WQ = eye2 from rfl, show head.WK = eye2 from rfl, sum_eye2_mul,
      applyRoPE_zero]
    rw [Fin.sum_univ_add, Fin.sum_univ_one, Fin.sum_univ_one]
    simp only [applyRoPE, freqs, Fin.append_left, Fin.append_right]
    have h0 : (![1, 0] : Fin 2 → ℝ) (Fin.castAdd 1 (0 : Fin 1)) = 1 := rfl
    have h1 : (![1, 0] : Fin 2 → ℝ) (Fin.natAdd 1 (0 : Fin 1)) = 0 := rfl
    have hy0 : y (Fin.castAdd 1 (0 : Fin 1)) = y 0 := rfl
    have hy1 : y (Fin.natAdd 1 (0 : Fin 1)) = y 1 := rfl
    rw [h0, h1, hy0, hy1]
    ring
  have hval : ∀ (y : Fin 2 → ℝ) (r : Fin 2), head.value y r = y r := fun y r => sum_eye2_mul y r
  have hX0 : X 0 = ![1, 0] := rfl
  have hX1 : X 1 = ![1, 0] := rfl
  have hX2 : X 2 = ![0, 1] := rfl
  have heval_rope : ∀ t : Fin 3,
      (SeqLayer.rotaryAttention (fullMask 3) freqs heads WO).eval X t 1 =
        head.rotaryWeight freqs (fullMask 3) X t 2 := by
    intro t
    change ∑ h : Fin 1, ∑ r : Fin 2, eye2 1 r * head.rotaryAttend freqs (fullMask 3) X t r = _
    simp only [Fin.sum_univ_one, sum_eye2_mul, AttentionHead.rotaryAttend, fullMask,
      Fin.sum_univ_three, hval, hX0, hX1, hX2, Matrix.cons_val_zero, Matrix.cons_val_one,
      mul_zero, mul_one, zero_add]
  have h00 : head.rotaryScore freqs 0 0 (X 0) (X 0) = 1 := by
    simp [hX0, hscore_e1]
  have h01 : head.rotaryScore freqs 0 1 (X 0) (X 1) = 0 := by
    simp [hX0, hX1, hscore_e1]
  have h02 : head.rotaryScore freqs 0 2 (X 0) (X 2) = 0 := by
    rw [hX0, hX2, hscore_e1]
    simp only [Matrix.cons_val_zero, Matrix.cons_val_one, mul_zero, mul_one, zero_add]
    have harg : ((0 : ℝ) - 2) * (Real.pi / 2) = -Real.pi := by ring
    rw [harg, Real.sin_neg, Real.sin_pi, neg_zero]
  have h10 : head.rotaryScore freqs 1 0 (X 1) (X 0) = 0 := by
    simp [hX0, hX1, hscore_e1]
  have h11 : head.rotaryScore freqs 1 1 (X 1) (X 1) = 1 := by
    simp [hX1, hscore_e1]
  have h12 : head.rotaryScore freqs 1 2 (X 1) (X 2) = -1 := by
    rw [hX1, hX2, hscore_e1]
    simp only [Matrix.cons_val_zero, Matrix.cons_val_one, mul_zero, mul_one, zero_add]
    have harg : ((1 : ℝ) - 2) * (Real.pi / 2) = -(Real.pi / 2) := by ring
    rw [harg, Real.sin_neg, Real.sin_pi_div_two]
  have hr0 : (SeqLayer.rotaryAttention (fullMask 3) freqs heads WO).eval X 0 1 =
      1 / (Real.exp 1 + 2) := by
    rw [heval_rope 0]
    unfold AttentionHead.rotaryWeight fullMask
    rw [Fin.sum_univ_three]
    simp only [Fin.val_zero, Fin.val_one, Fin.val_two, Nat.cast_zero, Nat.cast_one,
      Nat.cast_ofNat, h00, h01, h02, Real.exp_zero]
    ring
  have hr1 : (SeqLayer.rotaryAttention (fullMask 3) freqs heads WO).eval X 1 1 =
      Real.exp (-1) / (Real.exp 1 + 1 + Real.exp (-1)) := by
    rw [heval_rope 1]
    unfold AttentionHead.rotaryWeight fullMask
    rw [Fin.sum_univ_three]
    simp only [Fin.val_zero, Fin.val_one, Fin.val_two, Nat.cast_zero, Nat.cast_one,
      Nat.cast_ofNat, h10, h11, h12, Real.exp_zero]
    ring
  have hsame : 1 / (Real.exp 1 + 2) = Real.exp (-1) / (Real.exp 1 + 1 + Real.exp (-1)) := by
    rw [← hr0, ← hr1, heq, hl01]
  have hd0 : 0 < Real.exp 1 + 2 := by positivity
  have hd1 : 0 < Real.exp 1 + 1 + Real.exp (-1) := by positivity
  rw [div_eq_div_iff hd0.ne' hd1.ne'] at hsame
  have hprod : Real.exp (-1) * Real.exp 1 = 1 := by
    rw [← Real.exp_add, neg_add_cancel, Real.exp_zero]
  have hlt : Real.exp (-1) < Real.exp 1 := Real.exp_lt_exp.mpr (by norm_num)
  nlinarith

/-- **Causal 1D convolution strictly separates position-free attention.** A kernel-`2` causal
1D convolution distinguishes identical tokens `X 0 = X 1 = ![1]` (producing `1` at position
`0` and `2` at position `1`), impossible for any `IsPermEquivariant` `SeqLayer`. -/
theorem causalConv1D_separates_permEquiv :
    ∃ (W : Fin 1 → Fin 1 → Fin 2 → ℝ) (bias : Fin 1 → ℝ),
      ∀ l : SeqLayer 2 1 1, l.IsPermEquivariant →
        (SeqLayer.causalConv1D W bias).eval ≠ l.eval := by
  let W : Fin 1 → Fin 1 → Fin 2 → ℝ := fun _ _ _ => 1
  let bias : Fin 1 → ℝ := 0
  refine ⟨W, bias, fun l hl heq => ?_⟩
  let X : Fin 2 → Fin 1 → ℝ := fun _ _ => 1
  have hl01 : l.eval X 0 0 = l.eval X 1 0 :=
    congrFun (permEquiv_same_token_same_output l hl X rfl) 0
  have hc0 : (SeqLayer.causalConv1D (T := 2) W bias).eval X 0 0 = 1 := by
    simp only [SeqLayer.causalConv1D, SeqLayer.eval, W, bias, X, Fin.sum_univ_one,
      Fin.sum_univ_two, Pi.zero_apply, add_zero, one_mul, Fin.val_zero, Fin.val_one]
    norm_num
  have hc1 : (SeqLayer.causalConv1D (T := 2) W bias).eval X 1 0 = 2 := by
    simp only [SeqLayer.causalConv1D, SeqLayer.eval, W, bias, X, Fin.sum_univ_one,
      Fin.sum_univ_two, Pi.zero_apply, add_zero, one_mul, Fin.val_zero, Fin.val_one]
    norm_num
  have hsame : (1 : ℝ) = 2 := by rw [← hc0, ← hc1, heq, hl01]
  norm_num at hsame

private lemma strictMono_tanh : StrictMono Real.tanh := by
  intro a b hab
  rw [tanh_eq_sigmoid, tanh_eq_sigmoid, Real.sigmoid_def, Real.sigmoid_def]
  have hexp : Real.exp (-(2 * b)) < Real.exp (-(2 * a)) :=
    Real.exp_lt_exp.mpr (by linarith)
  have hpos : 0 < 1 + Real.exp (-(2 * b)) := add_pos one_pos (Real.exp_pos _)
  have hinv : (1 + Real.exp (-(2 * a)))⁻¹ < (1 + Real.exp (-(2 * b)))⁻¹ :=
    inv_strictAnti₀ hpos (by linarith)
  linarith

/-- **Elman RNN strictly separates position-free attention.** A 1-unit Elman RNN distinguishes
identical tokens `X 0 = X 1 = ![1]` (producing `tanh 1` at position `0` and
`tanh (1 + tanh 1) > tanh 1` at position `1`), impossible for any `IsPermEquivariant`
`SeqLayer`. -/
theorem rnn_separates_permEquiv :
    ∃ (Wih : Fin 1 → Fin 1 → ℝ) (Whh : Fin 1 → Fin 1 → ℝ) (b h₀ : Fin 1 → ℝ),
      ∀ l : SeqLayer 2 1 1, l.IsPermEquivariant →
        (SeqLayer.rnn Wih Whh b h₀).eval ≠ l.eval := by
  let Wih : Fin 1 → Fin 1 → ℝ := fun _ _ => 1
  let Whh : Fin 1 → Fin 1 → ℝ := fun _ _ => 1
  let b : Fin 1 → ℝ := 0
  let h₀ : Fin 1 → ℝ := 0
  refine ⟨Wih, Whh, b, h₀, fun l hl heq => ?_⟩
  let X : Fin 2 → Fin 1 → ℝ := fun _ _ => 1
  have hl01 : l.eval X 0 0 = l.eval X 1 0 :=
    congrFun (permEquiv_same_token_same_output l hl X rfl) 0
  have hr0 : (SeqLayer.rnn (T := 2) Wih Whh b h₀).eval X 0 0 = Real.tanh 1 := by
    simp [SeqLayer.rnn, SeqLayer.eval, RecurrentCell.unroll, scan, scanCarry,
      RecurrentCell.step, RecurrentCell.affinePre, Wih, Whh, b, h₀, X]
  have hr1 : (SeqLayer.rnn (T := 2) Wih Whh b h₀).eval X 1 0 = Real.tanh (1 + Real.tanh 1) := by
    simp [SeqLayer.rnn, SeqLayer.eval, RecurrentCell.unroll, scan, scanCarry,
      RecurrentCell.step, RecurrentCell.affinePre, Wih, Whh, b, h₀, X]
  have htpos : 0 < Real.tanh 1 := by
    simpa only [Real.tanh_zero] using strictMono_tanh zero_lt_one
  have hlt : Real.tanh 1 < Real.tanh (1 + Real.tanh 1) := strictMono_tanh (by linarith)
  have hsame : Real.tanh 1 = Real.tanh (1 + Real.tanh 1) := calc
    Real.tanh 1 = (SeqLayer.rnn (T := 2) Wih Whh b h₀).eval X 0 0 := hr0.symm
    _ = l.eval X 0 0 := congrFun (congrFun (congrFun heq X) 0) 0
    _ = l.eval X 1 0 := hl01
    _ = (SeqLayer.rnn (T := 2) Wih Whh b h₀).eval X 1 0 :=
      (congrFun (congrFun (congrFun heq X) 1) 0).symm
    _ = Real.tanh (1 + Real.tanh 1) := hr1
  linarith

end SequenceSeparation

end NN
end RigorousNN
