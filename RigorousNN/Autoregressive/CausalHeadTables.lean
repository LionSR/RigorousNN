/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
import RigorousNN.Autoregressive.Transformer

/-!
# Table parameters for native masked attention

A binary token at each site has a one-hot embedding. Position-indexed query,
key and value tables compile to the three matrices of a native attention head.
The closed-form prefix evaluations below agree with that layer on every input.
-/

namespace RigorousNN.Autoregressive

open NN

/-- Position-only queries and token-dependent keys and values for one native head.
The BOS key and scalar value are independent parameters. -/
structure SoftmaxHeadTable (n dk : ℕ) where
  query : Fin n → Fin dk → ℝ
  keyBOS : Fin dk → ℝ
  keyTok : Fin n → Fin 2 → Fin dk → ℝ
  valBOS : ℝ
  valTok : Fin n → Fin 2 → ℝ

/-- Attention logit between query position `i` and the `[BOS]` token at position `0`. -/
def SoftmaxHeadTable.attnScoreBOS {n dk : ℕ} (head : SoftmaxHeadTable n dk) (i : Fin n) : ℝ :=
  ∑ d : Fin dk, head.query i d * head.keyBOS d

/-- Attention logit between query position `i` and token `(j, b)` at position `j + 1`. -/
def SoftmaxHeadTable.attnScoreTok {n dk : ℕ} (head : SoftmaxHeadTable n dk)
    (i j : Fin n) (b : Fin 2) : ℝ :=
  ∑ d : Fin dk, head.query i d * head.keyTok j b d

/-- The causal softmax denominator is always strictly positive (`exp(scoreBOS i) > 0`). -/
lemma SoftmaxHeadTable.denom_pos {n dk : ℕ} (head : SoftmaxHeadTable n dk)
    (i : Fin n) (pref : Fin i → Fin 2) :
    0 < Real.exp (head.attnScoreBOS i) +
      ∑ j : Fin i, Real.exp (head.attnScoreTok i ⟨j.1, lt_trans j.2 i.2⟩ (pref j)) :=
  add_pos_of_pos_of_nonneg (Real.exp_pos _)
    (Finset.sum_nonneg fun _ _ => le_of_lt (Real.exp_pos _))

/-- Position-only queries and token-dependent keys and values for a native
linear head with zero value at BOS. -/
structure LinearHeadTable (n dk : ℕ) where
  query : Fin n → Fin dk → ℝ
  keyTok : Fin n → Fin 2 → Fin dk → ℝ
  valTok : Fin n → Fin 2 → ℝ

/-- The native Q, K and V matrices of a softmax table head. -/
def SoftmaxHeadTable.toHead {n dk : ℕ} (h : SoftmaxHeadTable n dk) :
    AttentionHead (1 + (n + n)) dk 1 :=
  tableHead h.query h.keyBOS h.keyTok h.valBOS h.valTok

/-- The native linear attention head uses zero BOS key and value. -/
def LinearHeadTable.toHead {n dk : ℕ} (h : LinearHeadTable n dk) :
    AttentionHead (1 + (n + n)) dk 1 := tableHead h.query 0 h.keyTok 0 h.valTok

@[simp] theorem prefixOf_padPrefix {n : ℕ} (i : Fin n) (p : Fin i → Fin 2) :
    prefixOf (padPrefix i p) i = p := by
  funext j
  simp [prefixOf, padPrefix, j.isLt]

/-- Execute the native masked softmax head on the supplied binary prefix. -/
noncomputable def SoftmaxHeadTable.eval {n dk : ℕ} (h : SoftmaxHeadTable n dk)
    (i : Fin n) (p : Fin i → Fin 2) : ℝ :=
  h.toHead.attend (causalMask (n + 1)) (embedSeq (padPrefix i p)) i.castSucc 0

/-- Closed form of the native masked softmax output. -/
theorem SoftmaxHeadTable.eval_eq {n dk : ℕ} (head : SoftmaxHeadTable n dk)
    (i : Fin n) (pref : Fin i → Fin 2) : head.eval i pref =
  (Real.exp (head.attnScoreBOS i) * head.valBOS +
    ∑ j : Fin i,
      Real.exp (head.attnScoreTok i ⟨j.1, lt_trans j.2 i.2⟩ (pref j)) *
        head.valTok ⟨j.1, lt_trans j.2 i.2⟩ (pref j)) /
  (Real.exp (head.attnScoreBOS i) +
    ∑ j : Fin i, Real.exp (head.attnScoreTok i ⟨j.1, lt_trans j.2 i.2⟩ (pref j))) := by
  rw [SoftmaxHeadTable.eval, SoftmaxHeadTable.toHead, tableHead_attend]
  simp [padPrefix, SoftmaxHeadTable.attnScoreBOS, SoftmaxHeadTable.attnScoreTok]

/-- Table evaluation is the masked matrix attention calculation on the BOS-token sequence. -/
theorem SoftmaxHeadTable.toHead_attend {n dk : ℕ} (h : SoftmaxHeadTable n dk)
    (v : Fin n → Fin 2) (i : Fin n) :
    h.toHead.attend (causalMask (n + 1)) (embedSeq v) i.castSucc 0 =
      h.eval i (prefixOf v i) := by
  rw [h.eval_eq]
  exact tableHead_attend _ _ _ _ _ _ _

/-- Execute the native unnormalized masked head on the supplied binary prefix. -/
noncomputable def LinearHeadTable.eval {n dk : ℕ} (h : LinearHeadTable n dk)
    (i : Fin n) (p : Fin i → Fin 2) : ℝ :=
  h.toHead.attendLinear (causalMask (n + 1)) (embedSeq (padPrefix i p)) i.castSucc 0

/-- Closed form of the native masked linear output. -/
theorem LinearHeadTable.eval_eq {n dk : ℕ} (head : LinearHeadTable n dk)
    (i : Fin n) (pref : Fin i → Fin 2) : head.eval i pref =
  ∑ j : Fin i,
    (∑ d : Fin dk, head.query i d * head.keyTok ⟨j.1, lt_trans j.2 i.2⟩ (pref j) d) *
      head.valTok ⟨j.1, lt_trans j.2 i.2⟩ (pref j) := by
  rw [LinearHeadTable.eval, LinearHeadTable.toHead, tableHead_attendLinear]
  simp [padPrefix]

theorem LinearHeadTable.toHead_attendLinear {n dk : ℕ} (h : LinearHeadTable n dk)
    (v : Fin n → Fin 2) (i : Fin n) :
    h.toHead.attendLinear (causalMask (n + 1)) (embedSeq v) i.castSucc 0 =
      h.eval i (prefixOf v i) := by
  rw [h.eval_eq]
  exact tableHead_attendLinear _ _ _ _ _

/-- Native sequence-layer context as a function of just its visible prefix. -/
noncomputable def CausalTransformerQS.prefixContext {n H dk m : ℕ}
    (tr : CausalTransformerQS n H dk m) (i : Fin n) (p : Fin i → Fin 2) : Fin m → ℝ :=
  tr.context (padPrefix i p) i

@[simp] theorem CausalTransformerQS.prefixContext_prefixOf {n H dk m : ℕ}
    (tr : CausalTransformerQS n H dk m) (v : Fin n → Fin 2) (i : Fin n) :
    tr.prefixContext i (prefixOf v i) = tr.context v i :=
  tr.context_congr i (fun j hj => padPrefix_prefixOf v i j hj)

end RigorousNN.Autoregressive
