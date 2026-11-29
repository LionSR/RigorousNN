/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
import RigorousNN.Autoregressive.Transformer
import RigorousNN.NN.Attention

/-!
# Causal Transformer quantum states are standard attention layers

The heads of `RigorousNN.Autoregressive.Transformer` are written with position-indexed
queries and token-indexed keys and values. This file shows that they are instances of the
standard dot-product attention of `RigorousNN.NN.Attention`: embed the sequence
`[BOS], v₀, …, v_{n-1}` by one-hot vectors over `{[BOS]} ∪ ([n] × {0, 1})`, and use the
causal mask.

* `embedSeq` — the one-hot embedded sequence of length `n + 1`.
* `CausalSoftmaxHead.toAttentionHead` — the query, key and value matrices.
* `CausalSoftmaxHead.toAttentionHead_attend` — causally masked attention at position `i`
  equals `CausalSoftmaxHead.eval` at step `i`.
* `CausalTransformerQS.context_eq_attention` — the context vector of a causal Transformer
  quantum state is the output of a `SeqLayer.attention` layer, which is causal.
-/

open scoped BigOperators

namespace RigorousNN
namespace Autoregressive

open RigorousNN.NN

/-! ## One-hot embeddings -/

/-- One-hot embedding of the `[BOS]` token. -/
def bosEmbed (n : ℕ) : Fin (1 + (n + n)) → ℝ :=
  Fin.append (fun _ : Fin 1 => (1 : ℝ)) (fun _ => 0)

/-- One-hot embedding of the token `b` at site `j`. -/
def tokEmbed {n : ℕ} (j : Fin n) (b : Fin 2) : Fin (1 + (n + n)) → ℝ :=
  Fin.append (fun _ : Fin 1 => (0 : ℝ))
    (Fin.append (fun j' : Fin n => if j' = j ∧ b = 0 then (1 : ℝ) else 0)
      (fun j' : Fin n => if j' = j ∧ b = 1 then (1 : ℝ) else 0))

/-- The embedded sequence `[BOS], v₀, …, v_{n-1}`. -/
def embedSeq {n : ℕ} (v : Fin n → Fin 2) : Fin (n + 1) → Fin (1 + (n + n)) → ℝ :=
  Fin.cases (bosEmbed n) fun j => tokEmbed j (v j)

@[simp] lemma embedSeq_zero {n : ℕ} (v : Fin n → Fin 2) : embedSeq v 0 = bosEmbed n := rfl

@[simp] lemma embedSeq_succ {n : ℕ} (v : Fin n → Fin 2) (j : Fin n) :
    embedSeq v j.succ = tokEmbed j (v j) := rfl

lemma dot_bosEmbed {n : ℕ} (w0 : ℝ) (w1 w2 : Fin n → ℝ) :
    ∑ f, Fin.append (fun _ : Fin 1 => w0) (Fin.append w1 w2) f * bosEmbed n f = w0 := by
  unfold bosEmbed
  rw [Fin.sum_univ_add]
  simp only [Fin.append_left, Fin.append_right, mul_one, mul_zero, Finset.sum_const_zero,
    add_zero, Fin.sum_univ_one]

lemma dot_tokEmbed {n : ℕ} (w0 : ℝ) (w1 w2 : Fin n → ℝ) (j : Fin n) (b : Fin 2) :
    ∑ f, Fin.append (fun _ : Fin 1 => w0) (Fin.append w1 w2) f * tokEmbed j b f =
      if b = 0 then w1 j else w2 j := by
  unfold tokEmbed
  rw [Fin.sum_univ_add, Fin.sum_univ_add]
  simp only [Fin.append_left, Fin.append_right, mul_zero, Finset.sum_const_zero, zero_add]
  fin_cases b <;> simp

/-! ## The attention head -/

/-- The query of a head at sequence position `p`, padded by zero beyond the last step. -/
def CausalSoftmaxHead.queryAt {n dk : ℕ} (head : CausalSoftmaxHead n dk) (p : ℕ)
    (k : Fin dk) : ℝ :=
  if h : p < n then head.query ⟨p, h⟩ k else 0

/-- The query, key and value matrices of a causal softmax head acting on one-hot
embeddings. -/
def CausalSoftmaxHead.toAttentionHead {n dk : ℕ} (head : CausalSoftmaxHead n dk) :
    AttentionHead (1 + (n + n)) dk 1 where
  WQ k := Fin.append (fun _ : Fin 1 => head.queryAt 0 k)
    (Fin.append (fun j : Fin n => head.queryAt (j.1 + 1) k)
      (fun j : Fin n => head.queryAt (j.1 + 1) k))
  WK k := Fin.append (fun _ : Fin 1 => head.keyBOS k)
    (Fin.append (fun j : Fin n => head.keyTok j 0 k) (fun j : Fin n => head.keyTok j 1 k))
  WV _ := Fin.append (fun _ : Fin 1 => head.valBOS)
    (Fin.append (fun j : Fin n => head.valTok j 0) (fun j : Fin n => head.valTok j 1))

variable {n dk : ℕ}

private lemma ite_fin_two {α : Type*} (f : Fin 2 → α) (b : Fin 2) :
    (if b = 0 then f 0 else f 1) = f b := by
  fin_cases b <;> simp

lemma CausalSoftmaxHead.toAttentionHead_query (head : CausalSoftmaxHead n dk)
    (v : Fin n → Fin 2) (i : Fin n) (k : Fin dk) :
    ∑ f, head.toAttentionHead.WQ k f * embedSeq v i.castSucc f = head.query i k := by
  obtain ⟨p, hp⟩ := i
  cases p with
  | zero =>
    have h0 : (⟨0, hp⟩ : Fin n).castSucc = (0 : Fin (n + 1)) := rfl
    rw [h0, embedSeq_zero]
    refine (dot_bosEmbed _ _ _).trans ?_
    simp [CausalSoftmaxHead.queryAt, hp]
  | succ p =>
    have hp' : p < n := Nat.lt_of_succ_lt hp
    have h1 : (⟨p + 1, hp⟩ : Fin n).castSucc = (⟨p, hp'⟩ : Fin n).succ := Fin.ext rfl
    rw [h1, embedSeq_succ]
    refine (dot_tokEmbed _ _ _ _ _).trans ?_
    simp [CausalSoftmaxHead.queryAt, hp]

lemma CausalSoftmaxHead.toAttentionHead_score_bos (head : CausalSoftmaxHead n dk)
    (v : Fin n → Fin 2) (i : Fin n) :
    head.toAttentionHead.score (embedSeq v i.castSucc) (embedSeq v 0) =
      head.attnScoreBOS i := by
  unfold AttentionHead.score CausalSoftmaxHead.attnScoreBOS
  refine Finset.sum_congr rfl fun k _ => ?_
  rw [head.toAttentionHead_query v i k, embedSeq_zero]
  congr 1
  exact dot_bosEmbed _ _ _

lemma CausalSoftmaxHead.toAttentionHead_score_tok (head : CausalSoftmaxHead n dk)
    (v : Fin n → Fin 2) (i j : Fin n) :
    head.toAttentionHead.score (embedSeq v i.castSucc) (embedSeq v j.succ) =
      head.attnScoreTok i j (v j) := by
  unfold AttentionHead.score CausalSoftmaxHead.attnScoreTok
  refine Finset.sum_congr rfl fun k _ => ?_
  rw [head.toAttentionHead_query v i k, embedSeq_succ]
  congr 1
  exact (dot_tokEmbed _ _ _ _ _).trans (ite_fin_two (fun b => head.keyTok j b k) (v j))

lemma CausalSoftmaxHead.toAttentionHead_value_bos (head : CausalSoftmaxHead n dk)
    (v : Fin n → Fin 2) :
    head.toAttentionHead.value (embedSeq v 0) 0 = head.valBOS := by
  rw [embedSeq_zero]
  exact dot_bosEmbed _ _ _

lemma CausalSoftmaxHead.toAttentionHead_value_tok (head : CausalSoftmaxHead n dk)
    (v : Fin n → Fin 2) (j : Fin n) :
    head.toAttentionHead.value (embedSeq v j.succ) 0 = head.valTok j (v j) := by
  rw [embedSeq_succ]
  exact (dot_tokEmbed _ _ _ _ _).trans (ite_fin_two (fun b => head.valTok j b) (v j))

/-- A sum over the causal mask of position `i` splits into the `[BOS]` term and the
terms of the `i` preceding tokens. -/
lemma sum_causalMask_castSucc {M : Type*} [AddCommMonoid M] (i : Fin n)
    (F : Fin (n + 1) → M) :
    ∑ s ∈ causalMask (n + 1) i.castSucc, F s =
      F 0 + ∑ j : Fin i, F (Fin.succ ⟨j.1, lt_trans j.2 i.2⟩) := by
  have h1 : ∑ s ∈ causalMask (n + 1) i.castSucc, F s =
      ∑ s : Fin (n + 1), if s ≤ i.castSucc then F s else 0 := by
    rw [← Finset.sum_filter]
    refine Finset.sum_congr ?_ fun _ _ => rfl
    ext s
    simp [causalMask]
  rw [h1, Fin.sum_univ_succ, sum_fin_lt i (fun j => F j.succ), Finset.sum_filter]
  refine congrArg₂ (· + ·) (by simp) (Finset.sum_congr rfl fun j _ => ?_)
  simp only [Fin.succ_le_castSucc_iff]

/-- **Causal softmax heads are standard attention heads.** On the one-hot embedded
sequence `[BOS], v₀, …, v_{n-1}`, causally masked dot-product attention at position `i`
computes exactly `CausalSoftmaxHead.eval` at step `i`. -/
theorem CausalSoftmaxHead.toAttentionHead_attend (head : CausalSoftmaxHead n dk)
    (v : Fin n → Fin 2) (i : Fin n) :
    head.toAttentionHead.attend (causalMask (n + 1)) (embedSeq v) i.castSucc 0 =
      head.eval i (fun j => v ⟨j.1, lt_trans j.2 i.2⟩) := by
  unfold AttentionHead.attend AttentionHead.weight CausalSoftmaxHead.eval
  rw [sum_causalMask_castSucc, sum_causalMask_castSucc]
  simp only [head.toAttentionHead_score_bos, head.toAttentionHead_score_tok,
    head.toAttentionHead_value_bos, head.toAttentionHead_value_tok]
  rw [add_div, Finset.sum_div, div_mul_eq_mul_div]
  congr 1
  exact Finset.sum_congr rfl fun j _ => div_mul_eq_mul_div _ _ _

/-- The multi-head attention layer of a causal Transformer quantum state. -/
def CausalTransformerQS.toSeqLayer {H m : ℕ} (tr : CausalTransformerQS n H dk m) :
    SeqLayer (n + 1) (1 + (n + n)) m :=
  .attention (causalMask (n + 1)) (fun h => (tr.heads h).toAttentionHead)
    (fun r h _ => tr.outWeight r h)

/-- The attention layer of a causal Transformer quantum state is causal. -/
lemma CausalTransformerQS.toSeqLayer_isCausal {H m : ℕ} (tr : CausalTransformerQS n H dk m) :
    tr.toSeqLayer.IsCausal :=
  fun _ => Finset.Subset.refl _

/-- **Causal Transformer quantum states are standard attention layers.** The context
vector at step `i` is the output at position `i` of a causally masked multi-head attention
layer applied to the one-hot embedded sequence `[BOS], v₀, …, v_{n-1}`. -/
theorem CausalTransformerQS.context_eq_attention {H m : ℕ} (tr : CausalTransformerQS n H dk m)
    (v : Fin n → Fin 2) (i : Fin n) :
    tr.context i (fun j => v ⟨j.1, lt_trans j.2 i.2⟩) =
      tr.toSeqLayer.eval (embedSeq v) i.castSucc := by
  funext r
  change _ = ∑ h, ∑ r' : Fin 1, tr.outWeight r h *
    (tr.heads h).toAttentionHead.attend (causalMask (n + 1)) (embedSeq v) i.castSucc r'
  unfold CausalTransformerQS.context
  refine Finset.sum_congr rfl fun h _ => ?_
  rw [Fin.sum_univ_one, (tr.heads h).toAttentionHead_attend v i]

end Autoregressive
end RigorousNN
