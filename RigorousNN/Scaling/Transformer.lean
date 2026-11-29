/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
import Mathlib.Data.Rat.Cast.Order
import Mathlib.Tactic.FieldSimp
import RigorousNN.NN.AttentionCost

/-!
# Parameter and operation counts of a decoder-only Transformer

The accounting `6 · N · D` charges every training token six operations per parameter. This
file records the two published refinements at the level of the architecture and relates them
to the operation count of attention of `RigorousNN.NN.AttentionCost`.

* Kaplan et al. (arXiv:2001.08361, table `tab:TableTransformerParamsFLOPs`): the
  non-embedding parameters are `2 · d_model · n_layer · (2 · d_attn + d_ff)`, which is
  `12 · n_layer · d_model ^ 2` for the standard shape, and a forward pass costs
  `2 · N + 2 · n_layer · n_ctx · d_attn` operations per token.
* Chowdhery et al. (arXiv:2204.02311, appendix `sec:compute-usage`): training costs
  `6 · N + 12 · L · H · Q · T` matrix-product operations per token, for `L` layers, `H` heads
  of dimension `Q` and sequence length `T`.

## Main definitions

* `Arch` — layers, width, heads, head dimension, feed-forward width, context, vocabulary.
* `Arch.bodyParams`, `Arch.embedParams`, `Arch.params` — parameter counts.
* `Arch.attnFlopsPerSeq` — forward matrix-product operations of all attention heads on one
  sequence, counted with `RigorousNN.NN.matmulFlops`.
* `Arch.attnTrainFlopsPerToken = 12 · L · H · Q · T`, `Arch.trainFlopsPerToken N`.
* `Arch.kaplanForwardFlopsPerToken N = 2 · N + 2 · L · T · d_attn`.

## Main results

* `Arch.bodyParams_eq`, `Arch.bodyParams_of_isStandard` — the parameter rows sum to the
  closed form, and to `12 · L · d ^ 2` for the standard shape.
* `Arch.ctx_mul_attnTrainFlopsPerToken` — the attention term of Chowdhery et al. is three
  times the forward count of `RigorousNN.NN.matmulFlops` (the backward pass costs twice the
  forward pass), per sequence.
* `Arch.trainFlopsPerToken_eq_kaplan` — it is twice the attention term of Kaplan et al., who
  count one of the two matrix products of attention.
* `Arch.trainFlopsPerToken_bodyParams_of_isStandard` — for the standard shape the cost per
  token is `72 · L · d ^ 2 + 12 · L · d · T`, the model scale `M` of *DeepSeek LLM*.
* `Arch.attn_div_body_of_isStandard` — for the standard shape the attention term is the
  fraction `T / (6 · d)` of `6 · N`: it is large for narrow models and long contexts.
-/

namespace RigorousNN
namespace Scaling

/-- Shape of a decoder-only Transformer. -/
structure Arch where
  /-- Number of layers. -/
  layers : ℕ
  /-- Width of the residual stream. -/
  dModel : ℕ
  /-- Number of attention heads per layer. -/
  heads : ℕ
  /-- Dimension of one attention head. -/
  headDim : ℕ
  /-- Width of the feed-forward layer. -/
  dFF : ℕ
  /-- Number of tokens in the context. -/
  ctx : ℕ
  /-- Size of the vocabulary. -/
  vocab : ℕ

namespace Arch

variable (a : Arch)

/-- Dimension of the attention output: heads times head dimension. -/
def dAttn : ℕ := a.heads * a.headDim

/-- Non-embedding parameters, as the sum of the rows of the table of Kaplan et al.: the
query, key and value maps, the output projection of attention, and the two feed-forward
maps. Biases and normalization are omitted. -/
def bodyParams : ℕ :=
  a.layers * a.dModel * (3 * a.dAttn) + a.layers * a.dAttn * a.dModel +
    a.layers * (2 * a.dModel * a.dFF)

/-- Parameters of the token and position embeddings. -/
def embedParams : ℕ := (a.vocab + a.ctx) * a.dModel

/-- All parameters. -/
def params : ℕ := a.bodyParams + a.embedParams

/-- The standard shape: attention output of the width of the model and feed-forward width
four times the width. -/
structure IsStandard : Prop where
  dAttn_eq : a.dAttn = a.dModel
  dFF_eq : a.dFF = 4 * a.dModel

theorem bodyParams_eq : a.bodyParams = 2 * a.dModel * a.layers * (2 * a.dAttn + a.dFF) := by
  unfold bodyParams
  ring

/-- For the standard shape the model has `12 · L · d ^ 2` non-embedding parameters. -/
theorem bodyParams_of_isStandard (h : a.IsStandard) :
    a.bodyParams = 12 * a.layers * a.dModel ^ 2 := by
  rw [bodyParams_eq, h.dAttn_eq, h.dFF_eq]
  ring

/-- Forward matrix-product operations of all attention heads on one sequence: for each layer
and head, the score matrix and its product with the values. -/
def attnFlopsPerSeq : ℕ := a.layers * a.heads * NN.matmulFlops a.ctx a.headDim

/-- Attention term of the training cost per token of Chowdhery et al.:
`12 · L · H · Q · T`. -/
def attnTrainFlopsPerToken : ℕ := 12 * a.layers * a.heads * a.headDim * a.ctx

/-- Training operations per token for a model with `N` parameters:
`6 · N + 12 · L · H · Q · T`. -/
def trainFlopsPerToken (N : ℕ) : ℕ := 6 * N + a.attnTrainFlopsPerToken

/-- Forward operations per token of Kaplan et al.: `2 · N + 2 · L · T · d_attn`. -/
def kaplanForwardFlopsPerToken (N : ℕ) : ℕ := 2 * N + 2 * a.layers * a.ctx * a.dAttn

/-- **The attention term is the operation count of Chapter 8.** Over one sequence, the
attention term of Chowdhery et al. is three times the forward matrix-product count of the
attention heads: one forward pass and a backward pass of twice its cost. -/
theorem ctx_mul_attnTrainFlopsPerToken :
    a.ctx * a.attnTrainFlopsPerToken = 3 * a.attnFlopsPerSeq := by
  unfold attnTrainFlopsPerToken attnFlopsPerSeq NN.matmulFlops
  ring

/-- The training cost of Chowdhery et al. is three times the forward cost of Kaplan et al.
plus `6 · L · T · d_attn`: Kaplan et al. count one of the two matrix products of
attention. -/
theorem trainFlopsPerToken_eq_kaplan (N : ℕ) :
    a.trainFlopsPerToken N =
      3 * a.kaplanForwardFlopsPerToken N + 6 * a.layers * a.ctx * a.dAttn := by
  unfold trainFlopsPerToken attnTrainFlopsPerToken kaplanForwardFlopsPerToken dAttn
  ring

/-- For the standard shape, the training cost per token with the non-embedding parameters is
`72 · L · d ^ 2 + 12 · L · d · T`. This is the model scale `M` of *DeepSeek LLM*
(arXiv:2401.02954). -/
theorem trainFlopsPerToken_bodyParams_of_isStandard (h : a.IsStandard) :
    a.trainFlopsPerToken a.bodyParams =
      72 * a.layers * a.dModel ^ 2 + 12 * a.layers * a.dModel * a.ctx := by
  unfold trainFlopsPerToken attnTrainFlopsPerToken
  rw [bodyParams_of_isStandard a h, ← h.dAttn_eq]
  unfold dAttn
  ring

/-- **Size of the attention term.** For the standard shape, the attention term is the
fraction `T / (6 · d)` of the `6 · N` term. -/
theorem attn_div_body_of_isStandard (h : a.IsStandard) (hL : 0 < a.layers)
    (hd : 0 < a.dModel) :
    (a.attnTrainFlopsPerToken : ℚ) / (6 * a.bodyParams) = (a.ctx : ℚ) / (6 * a.dModel) := by
  have hL' : (a.layers : ℚ) ≠ 0 := Nat.cast_ne_zero.mpr hL.ne'
  have hd' : (a.dModel : ℚ) ≠ 0 := Nat.cast_ne_zero.mpr hd.ne'
  have hattn : (a.attnTrainFlopsPerToken : ℚ) = 12 * a.layers * a.dModel * a.ctx := by
    have : a.attnTrainFlopsPerToken = 12 * a.layers * a.dModel * a.ctx := by
      unfold attnTrainFlopsPerToken
      rw [← h.dAttn_eq]
      unfold dAttn
      ring
    rw [this]
    push_cast
    ring
  rw [hattn, bodyParams_of_isStandard a h]
  push_cast
  field_simp

end Arch

end Scaling
end RigorousNN
