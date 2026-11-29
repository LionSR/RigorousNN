/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
module

public import RigorousNN.Autoregressive.CounterAttention
public import RigorousNN.Autoregressive.SoftmaxMargin
import Mathlib.Algebra.BigOperators.Fin
import Mathlib.Data.List.OfFn
import Mathlib.Data.Finset.Max
import Mathlib.Tactic.Ring

/-!
# Discrete counter computation by uniform softmax attention

A permanent beginning-of-sequence token has a unit reference value. All keys and
queries are zero, so a single ordinary softmax head returns both `1/N` and each
counter divided by `N`, where `N` includes BOS. Preserving the latest token's
control one-hot as a local input, a fixed ReLU map produces the next instruction's
logit at this common scale. Categorical greedy decoding selects a discrete token
or EOS. Computation uses exact arithmetic with no positional features and no hypothesis
of a uniform logit margin.
-/

@[expose] public section

namespace RigorousNN.Autoregressive.Counter

variable {ι σ : Type*}

/-- Uniform softmax over one permanent BOS token followed by every emitted token.
Here `bos` and `v` specify one coordinate of the shared value embedding. -/
noncomputable def uniformRead (p : Prefix ι σ) (bos : ℝ) (v : Token ι σ → ℝ) : ℝ :=
  let history := p.latest :: p.past
  softmaxAverage (fun _ : Fin (history.length + 1) => 0)
    (Fin.cases bos (fun i => v history[i.val]))

/-- An internal scale obtained by reading the BOS indicator in that same head. -/
noncomputable def reference (p : Prefix ι σ) : ℝ := uniformRead p 1 (fun _ => 0)

theorem uniformRead_eq (p : Prefix ι σ) (bos : ℝ) (v : Token ι σ → ℝ) :
    uniformRead p bos v = (bos + ((p.latest :: p.past).map v).sum) /
      ((p.past.length : ℝ) + 2) := by
  let l := p.latest :: p.past
  have hs : (∑ i : Fin l.length, v l[i.val]) = (l.map v).sum := by
    rw [← List.sum_ofFn, List.ofFn_getElem_eq_map]
  unfold uniformRead softmaxAverage
  simp only [Real.exp_zero, one_mul, Finset.sum_const, Finset.card_univ, Fintype.card_fin,
    nsmul_eq_mul, mul_one]
  rw [Fin.sum_univ_succ]
  simp only [Fin.cases_zero, Fin.cases_succ]
  change (bos + ∑ i : Fin l.length, v l[i.val]) / ((l.length + 1 : ℕ) : ℝ) = _
  rw [hs]
  simp [l]
  ring_nf

theorem reference_eq (p : Prefix ι σ) : reference p = 1 / ((p.past.length : ℝ) + 2) := by
  simp [reference, uniformRead_eq]

private lemma ref_pos (p : Prefix ι σ) : 0 < reference p := by
  rw [reference_eq]; positivity

private lemma ref_le_one (p : Prefix ι σ) : reference p ≤ 1 := by
  rw [reference_eq, div_le_one (by positivity)]
  have := Nat.cast_nonneg (α := ℝ) p.past.length
  linarith

variable [DecidableEq ι] [DecidableEq σ]

/-- For the affine preactivation `u = active + reference - 1`, `max u 0`
marks an active state and `max (u - count c) 0` marks an active zero branch.
The output stage takes fixed linear combinations of these hidden ReLU units. -/
noncomputable def uniformBranch (ins : Instr ι σ) (u : ℝ) (count : ι → ℝ)
    (out : Token ι σ) : ℝ :=
  match ins with
  | .halt => 0
  | .inc c q => if out = (q, some (true, c)) then max u 0 else 0
  | .dec c q z =>
    (if out = (q, none) then max (u - count c) 0 else 0) +
    (if out = (z, some (false, c)) then max u 0 - max (u - count c) 0 else 0)

/-- Logits over the finite vocabulary augmented with EOS. The fixed single-hidden-layer
ReLU readout uses the latest control one-hot, the BOS reference coordinate, and the
register coordinates of the same uniform softmax head. -/
noncomputable def uniformLogit [Fintype σ] (P : σ → Instr ι σ) (p : Prefix ι σ) :
    Option (Token ι σ) → ℝ
  | none => reference p / 2
  | some out => ∑ q, uniformBranch (P q)
      ((if p.latest.1 = q then (1 : ℝ) else 0) + reference p - 1)
      (fun i => uniformRead p 0 (fun t => tokenValue t i)) out

private lemma uniformLogit_some [Fintype σ] (P : σ → Instr ι σ) (s : Config ι σ)
    (p : Prefix ι σ) (h : Represents s p) (out : Token ι σ) :
    uniformLogit P p (some out) = if nextToken P s = some out then reference p else 0 := by
  have hcnt (i : ι) : uniformRead p 0 (fun t => tokenValue t i) = reference p * (s.reg i : ℝ) := by
    rw [← h.2]
    simp [uniformRead_eq, reference_eq, context, div_eq_inv_mul]
  have hr := (ref_pos p).le
  simp only [uniformLogit, h.1, hcnt]
  rw [Finset.sum_eq_single s.pc]
  · have hu : (1 : ℝ) + reference p - 1 = reference p := by ring
    cases hi : P s.pc with
    | halt => simp [uniformBranch, nextToken, hi]
    | inc c q => simp [uniformBranch, nextToken, hi, hu, max_eq_left hr, eq_comm]
    | dec c q z =>
      by_cases hc : s.reg c = 0
      · simp [uniformBranch, nextToken, hi, hu, max_eq_left hr, hc, eq_comm]
      · have hn : (1 : ℝ) ≤ s.reg c := by exact_mod_cast Nat.one_le_iff_ne_zero.mpr hc
        have hz : reference p - reference p * (s.reg c : ℝ) ≤ 0 := by
          simpa using sub_nonpos.mpr (mul_le_mul_of_nonneg_left hn hr)
        simp [uniformBranch, nextToken, hi, hu, max_eq_left hr, max_eq_right hz, hc, eq_comm]
  · intro q _ hq
    have hn := sub_nonpos.mpr (ref_le_one p)
    have hz (c : ι) : reference p - 1 - reference p * (s.reg c : ℝ) ≤ 0 :=
      sub_nonpos.mpr (hn.trans (mul_nonneg hr (Nat.cast_nonneg _)))
    cases P q <;> simp [uniformBranch, Ne.symm hq, max_eq_right hn, max_eq_right (hz _)]
  · simp

/-- The intended next symbol beats each alternative, including EOS, by at least
`1/(2N)` on every valid prefix of `N` visible tokens including BOS. -/
theorem uniformLogit_margin [Fintype σ] (P : σ → Instr ι σ) (s : Config ι σ)
    (p : Prefix ι σ) (h : Represents s p) (x : Option (Token ι σ)) (hx : x ≠ nextToken P s) :
    uniformLogit P p x + reference p / 2 ≤ uniformLogit P p (nextToken P s) := by
  cases ha : nextToken P s with
  | none =>
    cases x with
    | none => exact False.elim (hx ha.symm)
    | some x =>
      rw [uniformLogit_some P s p h, ha]
      simp [uniformLogit]
  | some a =>
    cases x with
    | none =>
      rw [uniformLogit_some P s p h, ha, ite_eq_left rfl]
      change reference p / 2 + reference p / 2 ≤ reference p
      linarith
    | some x =>
      have hax : a ≠ x := fun he => hx (ha.trans (congrArg some he)).symm
      simp [uniformLogit_some P s p h, ha, hax, (ref_pos p).le]

/-- Greedy discrete decoding returns a vocabulary element maximizing its real logit. -/
noncomputable def greedy {τ : Type*} [Fintype τ] [Nonempty τ] (score : τ → ℝ) : τ :=
  Classical.choose (Finset.exists_max_image Finset.univ score Finset.univ_nonempty)

/-- Errors strictly smaller than `1/(4N)` in every final logit preserve the
greedy decision. This bound concerns the logits at one generation step. -/
theorem greedy_stable [Fintype ι] [Fintype σ] (P : σ → Instr ι σ) (s : Config ι σ)
    (p : Prefix ι σ) (h : Represents s p) (score : Option (Token ι σ) → ℝ)
    (herr : ∀ x, |score x - uniformLogit P p x| < reference p / 4) :
    greedy score = nextToken P s := by
  by_contra hn
  have hm := (Classical.choose_spec
    (Finset.exists_max_image Finset.univ score Finset.univ_nonempty)).2
    (nextToken P s) (Finset.mem_univ _)
  change score (nextToken P s) ≤ score (greedy score) at hm
  have gap := uniformLogit_margin P s p h (greedy score) hn
  linarith only [hm, gap, (abs_lt.mp (herr (greedy score))).2,
    (abs_lt.mp (herr (nextToken P s))).1]

/-- On any nonhalting configuration, errors of exactly `1/(4N)` can already
tie the correct token with EOS. -/
theorem eos_tie_at_radius [Fintype σ] (P : σ → Instr ι σ) (s : Config ι σ)
    (p : Prefix ι σ) (h : Represents s p) (t : Token ι σ) (ht : nextToken P s = some t) :
    ∃ score : Option (Token ι σ) → ℝ,
      (∀ x, |score x - uniformLogit P p x| ≤ reference p / 4) ∧
      score none = score (some t) ∧ ∀ x, score x ≤ score none := by
  let score (x : Option (Token ι σ)) := match x with
    | none => uniformLogit P p none + reference p / 4
    | some u => uniformLogit P p (some u) - reference p / 4
  have hr := (ref_pos p).le
  refine ⟨score, ?_, ?_, ?_⟩
  · intro x
    have he : 0 ≤ reference p / 4 := by positivity
    cases x <;> simp [score, abs_of_nonneg he]
  · change reference p / 2 + reference p / 4 = uniformLogit P p (some t) - reference p / 4
    rw [uniformLogit_some P s p h, ht, ite_eq_left rfl]
    ring
  · intro x
    cases x with
    | none => rfl
    | some u =>
      change uniformLogit P p (some u) - reference p / 4 ≤ reference p / 2 + reference p / 4
      rw [uniformLogit_some P s p h]
      split_ifs <;> linarith

/-- One step emits only the winning finite token, with EOS represented by `none`. -/
noncomputable def uniformStep [Fintype ι] [Fintype σ] (P : σ → Instr ι σ)
    (p : Prefix ι σ) : Option (Prefix ι σ) :=
  (greedy (uniformLogit P p)).map p.push

theorem uniformStep_eq [Fintype ι] [Fintype σ] (P : σ → Instr ι σ) (s : Config ι σ)
    (p : Prefix ι σ) (h : Represents s p) : uniformStep P p = decoderStep P p := by
  rw [uniformStep, decoderStep, emit_correct P s p h]
  congr 1
  by_contra hn
  have hgap := uniformLogit_margin P s p h _ hn
  have hmax := (Classical.choose_spec
    (Finset.exists_max_image Finset.univ (uniformLogit P p) Finset.univ_nonempty)).2
    (nextToken P s) (Finset.mem_univ _)
  change uniformLogit P p (nextToken P s) ≤ uniformLogit P p (greedy (uniformLogit P p)) at hmax
  linarith [ref_pos p]

theorem uniform_respects [Fintype ι] [Fintype σ] (P : σ → Instr ι σ) :
    StateTransition.Respects (step P) (uniformStep P) Represents := by
  intro s p hp
  have h := step_simulates P hp
  rw [← uniformStep_eq P s p hp] at h
  cases hs : step P s <;> cases hd : uniformStep P p <;> rw [hs, hd] at h <;> cases h
  exact ⟨_, by assumption, .single hd⟩

/-- A single zero-logit softmax head with finite token feedback and fixed ReLU
readout realizes the partial computation of every finite-register unit counter
program. The prompt encodes the initial registers in unary. -/
theorem uniform_attention_eval_eq [Fintype ι] [Fintype σ] (P : σ → Instr ι σ)
    (s : Config ι σ) : (StateTransition.eval (uniformStep P) (init s)).map decodeConfig =
      StateTransition.eval (step P) s := by
  apply Part.ext
  intro z
  rw [Part.mem_map_iff]
  constructor
  · rintro ⟨p, hp, rfl⟩
    obtain ⟨c, hc, he⟩ := StateTransition.tr_eval_rev (uniform_respects P) (represents_init s) hp
    rwa [decodeConfig_eq hc]
  · intro hz
    obtain ⟨p, hp, he⟩ := StateTransition.tr_eval (uniform_respects P) (represents_init s) hz
    exact ⟨p, he, decodeConfig_eq hp⟩

/-- Two raw prompts that differ only by a permutation of the past and agree on the
latest token supply the same information to this position-free single block. -/
def SameBag (p q : Prefix ι σ) : Prop := p.latest = q.latest ∧ p.past.Perm q.past

omit [DecidableEq ι] [DecidableEq σ] in
private theorem sameBag_read {p q : Prefix ι σ} (h : SameBag p q) (b : ℝ)
    (v : Token ι σ → ℝ) : uniformRead p b v = uniformRead q b v := by
  simp [uniformRead_eq, h.1, h.2.length_eq, (h.2.map v).sum_eq]

private lemma sameBag_logits [Fintype σ] (P : σ → Instr ι σ) {p q : Prefix ι σ}
    (h : SameBag p q) : uniformLogit P p = uniformLogit P q := by
  funext out
  cases out with
  | none => simp [uniformLogit, reference, sameBag_read h]
  | some t => simp [uniformLogit, reference, h.1, sameBag_read h]

private lemma sameBag_respects [Fintype ι] [Fintype σ] (P : σ → Instr ι σ) :
    StateTransition.Respects (uniformStep P) (uniformStep P) SameBag := by
  intro p q hp
  simp only [uniformStep, sameBag_logits P hp]
  cases ht : greedy (uniformLogit P q) with
  | none => rfl
  | some t =>
    refine ⟨q.push t, ⟨rfl, ?_⟩, .single ?_⟩
    · simpa [Prefix.push, hp.1] using hp.2.cons q.latest
    · simp [uniformStep, ht]

omit [DecidableEq σ] in
private lemma sameBag_decode {p q : Prefix ι σ} (h : SameBag p q) :
    decodeConfig p = decodeConfig q := by
  have hc (i : ι) : context p i = context q i := by
    simp [context, h.1, (h.2.map (fun t => tokenValue t i)).sum_eq]
  simp [decodeConfig, h.1, hc]

/-- Reordering a raw prompt's past while preserving the latest token leaves the
whole partial result unchanged, including divergence. Order-sensitive input is
therefore supplied through the counter program's input encoding. -/
theorem uniform_attention_permute_past [Fintype ι] [Fintype σ] (P : σ → Instr ι σ)
    {p q : Prefix ι σ} (h : SameBag p q) :
    (StateTransition.eval (uniformStep P) p).map decodeConfig =
      (StateTransition.eval (uniformStep P) q).map decodeConfig := by
  apply Part.ext
  intro z
  rw [Part.mem_map_iff, Part.mem_map_iff]
  constructor
  · rintro ⟨u, hu, rfl⟩
    obtain ⟨v, hv, he⟩ := StateTransition.tr_eval (sameBag_respects P) h hu
    exact ⟨v, he, (sameBag_decode hv).symm⟩
  · rintro ⟨v, hv, rfl⟩
    obtain ⟨u, hu, he⟩ := StateTransition.tr_eval_rev (sameBag_respects P) h hv
    exact ⟨u, he, sameBag_decode hu⟩

end RigorousNN.Autoregressive.Counter
