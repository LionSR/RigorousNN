/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
module

public import RigorousNN.Autoregressive.RationalStreamingAttention
public import Mathlib.Data.List.MinMax
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-!
# Margin-certified greedy decoding from one shared integer KV cache

Multiple query heads read the same keys and values. An affine output projection
and a residual bias choose the next categorical token. The implementation
stores only the current local state and the shared streaming summary. A
pairwise margin on each reference prefix is sufficient for the entire
autoregressive trajectory to agree with ordinary full-prefix softmax.
-/

@[expose] public section

namespace RigorousNN.Autoregressive.Streaming

/-- Finite categorical argmax, breaking ties by the first label. -/
def greedy {F : Type*} [LinearOrder F] {C : ℕ} (score : Fin (C + 1) → F) : Fin (C + 1) :=
  ((List.finRange (C + 1)).argmax score).getD 0

theorem greedy_max {F : Type*} [LinearOrder F] {C : ℕ} (score : Fin (C + 1) → F)
    (a : Fin (C + 1)) : score a ≤ score (greedy score) := by
  have ha : a ∈ List.finRange (C + 1) := List.mem_finRange a
  cases h : (List.finRange (C + 1)).argmax score with
  | none => rw [List.argmax_eq_none.mp h] at ha; contradiction
  | some b =>
    simpa only [greedy, h, Option.getD_some] using
      (List.le_of_mem_argmax ha (show b ∈ (List.finRange (C + 1)).argmax score by rw [h]; rfl))

/-- A model with G query heads, d coordinates per key/query, V value channels,
and C + 1 possible next labels. The local state may carry the residual token or
position. Only this state drives the next embeddings. -/
structure GroupDecoder (T : Type*) (d V G C : ℕ) where
  key : T → Fin d → ℚ
  value : T → Fin V → ℚ
  query : T → Fin G → Fin d → ℚ
  bias : T → Fin (C + 1) → ℚ
  output : T → Fin (C + 1) → Fin G → Fin V → ℚ
  transition : T → Fin (C + 1) → T

variable {T : Type*} {d V G C : ℕ}

def GroupDecoder.logits {F : Type*} [Field F] [CharZero F]
    (D : GroupDecoder T d V G C) (s : T) (x : Fin G → Fin V → F) (a : Fin (C + 1)) : F :=
  (D.bias s a : F) + ∑ h, ∑ j, (D.output s a h j : F) * x h j

/-- Pair-dependent output norm which cancels weights common to two labels. -/
noncomputable def GroupDecoder.pairNorm (D : GroupDecoder T d V G C) (s : T)
    (a b : Fin (C + 1)) : ℝ := ∑ h, ∑ j, |(D.output s a h j : ℝ) - D.output s b h j|

theorem pairwise_logit_error (D : GroupDecoder T d V G C) (s : T)
    (x : Fin G → Fin V → ℝ) (y : Fin G → Fin V → ℚ) (ε : ℝ)
    (hxy : ∀ h j, |(y h j : ℝ) - x h j| ≤ ε) (a b : Fin (C + 1)) :
    |(((D.logits s y a : ℚ) : ℝ) - ((D.logits s y b : ℚ) : ℝ)) -
      (D.logits s x a - D.logits s x b)| ≤
      D.pairNorm s a b * ε := by
  let w (h : Fin G) (j : Fin V) := (D.output s a h j : ℝ) - D.output s b h j
  have he : (((D.logits s y a : ℚ) : ℝ) - ((D.logits s y b : ℚ) : ℝ)) -
      (D.logits s x a - D.logits s x b) =
      ∑ h, ∑ j, w h j * ((y h j : ℝ) - x h j) := by
    simp [GroupDecoder.logits, w, sub_mul, mul_sub, Finset.sum_sub_distrib]
    ring
  rw [he]
  calc
    _ ≤ ∑ h, |∑ j, w h j * ((y h j : ℝ) - x h j)| := Finset.abs_sum_le_sum_abs _ _
    _ ≤ ∑ h, ∑ j, |w h j| * ε := Finset.sum_le_sum fun h _ => by
      apply (Finset.abs_sum_le_sum_abs _ _).trans
      exact Finset.sum_le_sum fun j _ => by
        rw [abs_mul]; exact mul_le_mul_of_nonneg_left (hxy h j) (abs_nonneg _)
    _ = _ := by simp [GroupDecoder.pairNorm, w, ← Finset.sum_mul]

/-- Full-prefix reference state, storing preceding local inputs newest first. -/
structure FullState (T : Type*) where
  past : List T
  current : T

/-- Persistent inference state. -/
structure DecoderState (T : Type*) (B V : ℕ) where
  cache : Cache B V
  current : T

/-- The full-prefix ordinary softmax inputs to the output projection. -/
noncomputable def fullValues (D : GroupDecoder T d V G C) (s : FullState T) (h : Fin G)
    (j : Fin V) : ℝ :=
  let ctx := s.current :: s.past
  softmaxAverage (fun i : Fin ctx.length => logit (fun a => (D.query s.current h a : ℝ))
    (fun a => (D.key (ctx.get i) a : ℝ))) (fun i => (D.value (ctx.get i) j : ℝ))

noncomputable def fullChoice (D : GroupDecoder T d V G C) (s : FullState T) : Fin (C + 1) :=
  greedy (D.logits s.current (fullValues D s))

noncomputable def fullStep (D : GroupDecoder T d V G C) (s : FullState T) : FullState T :=
  ⟨s.current :: s.past, D.transition s.current (fullChoice D s)⟩

/-- Lossless encoding of the past into its streaming summary. -/
def encodeState (D : GroupDecoder T d V G C) (J M : ℕ) (s : FullState T) :
    DecoderState T ((2 * J + 1) ^ d) V :=
  ⟨summarize (s.past.map (rationalRecord J M D.key D.value)), s.current⟩

/-- One bank of compiled weights for all query heads, including all possible query cells. -/
abbrev WeightBank (d J H : ℕ) :=
  Vector (Vector ℕ ((2 * J + 1) ^ d)) ((2 * H + 1) ^ d)

/-- GQA readout with the supplied precompiled bank. The state here includes the
current token, as required by causal self-attention. -/
def sharedValues (D : GroupDecoder T d V G C) (J H M : ℕ) (bank : WeightBank d J H)
    (current : T) (cache : Cache ((2 * J + 1) ^ d) V) (h : Fin G) (j : Fin V) : ℚ :=
  cache.readRat (bank.get (rationalCell H (D.query current h))).get M j

/-- Executable greedy autoregressive decoder consuming one local input at each
step. The prior history is absent from its arguments. -/
def cachedStep (D : GroupDecoder T d V G C) (J H M : ℕ) (bank : WeightBank d J H)
    (s : DecoderState T ((2 * J + 1) ^ d) V) : DecoderState T ((2 * J + 1) ^ d) V :=
  let cache := s.cache.push (rationalRecord J M D.key D.value s.current)
  let winner := greedy (D.logits s.current (sharedValues D J H M bank s.current cache))
  ⟨cache, D.transition s.current winner⟩

/-- It suffices to assume the input embedding bounds on the model. -/
structure GroupDecoder.Bounded (D : GroupDecoder T d V G C) : Prop where
  key : ∀ s i, |(D.key s i : ℝ)| ≤ 1
  value : ∀ s j, |(D.value s j : ℝ)| ≤ 1
  query : ∀ s h i, |(D.query s h i : ℝ)| ≤ 1

/-- A margin condition on the full model's winner at a single visited prefix. -/
def robustWinner (D : GroupDecoder T d V G C) (ε : ℝ) (s : FullState T) : Prop :=
  let a := fullChoice D s
  ∀ b, b ≠ a → D.pairNorm s.current a b * ε <
    D.logits s.current (fullValues D s) a - D.logits s.current (fullValues D s) b

theorem cachedStep_matches (D : GroupDecoder T d V G C) (hD : D.Bounded)
    (J H K M U : ℕ) (hJ : 0 < J) (hH : 0 < H) (hK : 0 < K) (hM : 0 < M) (hU : 0 < U)
    (s : FullState T) (hgap : robustWinner D (rationalOutputError d J H K M U) s) :
    cachedStep D J H M (compileTable d J H K U) (encodeState D J M s) =
      encodeState D J M (fullStep D s) := by
  let ctx := s.current :: s.past
  let cache := summarize (ctx.map (rationalRecord J M D.key D.value))
  let y := sharedValues D J H M (compileTable d J H K U) s.current cache
  have he (h : Fin G) (j : Fin V) : |(y h j : ℝ) - fullValues D s h j| ≤
      rationalOutputError d J H K M U := by
    let : Nonempty (Fin ctx.length) := ⟨⟨0, by simp [ctx]⟩⟩
    have ht := rational_causal_softmax ctx.get D.key D.value (D.query s.current h) J H K M U
      hJ hH hK hM hU hD.key (hD.query _ h) j (fun i => hD.value _ j)
    change |((summarize (List.ofFn ((rationalRecord J M D.key D.value) ∘ ctx.get))).readRat
      _ _ _ : ℝ) - _| ≤ _ at ht
    rw [← List.map_ofFn, List.ofFn_get] at ht
    have hb (qc : Fin ((2 * H + 1) ^ d)) : ((compileTable d J H K U).get qc).get =
        finiteWeights J H K U qc := funext (compileTable_get d J H K U qc)
    simpa [y, cache, sharedValues, hb, fullValues, ctx] using ht
  let a := fullChoice D s
  let b := greedy (D.logits s.current y)
  have hab : b = a := by
    by_contra h
    have hg := hgap b h
    have hh := (abs_le.mp (pairwise_logit_error D s.current _ y _ he a b)).1
    have hmax : D.logits s.current y a ≤ D.logits s.current y b := greedy_max _ _
    have hmax' : ((D.logits s.current y a : ℚ) : ℝ) ≤ ((D.logits s.current y b : ℚ) : ℝ) := by
      exact_mod_cast hmax
    change D.pairNorm s.current a b * _ < _ at hg
    linarith
  have hcache : ((encodeState D J M s).cache).push (rationalRecord J M D.key D.value s.current) =
      cache := by
    change _ = (Cache.one _).merge _
    exact Cache.merge_comm _ _
  unfold cachedStep
  dsimp only [encodeState] at hcache ⊢
  rw [hcache]
  change DecoderState.mk cache (D.transition s.current b) = _
  rw [hab]
  rfl

/-- Exact greedy rollout at any finite horizon, from margins only on the actual
reference trajectory. The same compiled table and cache update serve every step. -/
theorem categorical_rollout_eq (D : GroupDecoder T d V G C) (hD : D.Bounded)
    (J H K M U : ℕ) (hJ : 0 < J) (hH : 0 < H) (hK : 0 < K) (hM : 0 < M) (hU : 0 < U)
    (s : FullState T) (n : ℕ)
    (hgap : ∀ t < n, robustWinner D (rationalOutputError d J H K M U) ((fullStep D)^[t] s)) :
    (cachedStep D J H M (compileTable d J H K U))^[n] (encodeState D J M s) =
      encodeState D J M ((fullStep D)^[n] s) := by
  induction n with
  | zero => rfl
  | succ n ih =>
    rw [Function.iterate_succ_apply', Function.iterate_succ_apply',
      ih (fun t ht => hgap t (by omega))]
    exact cachedStep_matches D hD J H K M U hJ hH hK hM hU _ (hgap n (by omega))

end RigorousNN.Autoregressive.Streaming
