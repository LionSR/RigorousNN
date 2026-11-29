/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
module

public import RigorousNN.Autoregressive.CounterTMSimulation
import Mathlib.Algebra.Order.Floor.Ring

/-!
# Uniform-softmax counter computation with integer-valued head outputs

All scores are zero. A token with signed unit update Δ contributes the fixed
value 1/2−Δ in the counter coordinate, and BOS contributes one. On a valid
prefix of N tokens including BOS, its attention average is 1/2+(1/2−c)/N.
Rounding this average to the nearest integer returns the zero flag exactly.
The average may err by strictly less than 1/(2N) before rounding. A signed
integer sum and integer division compute the rounded head without evaluating
exponentials. The accumulator magnitude grows linearly with prefix length.
-/

@[expose] public section

namespace RigorousNN.Autoregressive.Counter

variable {ι σ : Type*}

/-- Number of items visible to uniform softmax, including the BOS token. -/
def visible (p : Prefix ι σ) : ℕ := p.past.length + 2

theorem visible_pos (p : Prefix ι σ) : 0 < visible p := by unfold visible; omega

variable [DecidableEq ι]

/-- Unit signed update, in executable integer arithmetic. -/
def delta (t : Token ι σ) (i : ι) : ℤ :=
  match t.2 with
  | none => 0
  | some (sign, c) => if i = c then (if sign then 1 else -1) else 0

private theorem delta_cast (t : Token ι σ) (i : ι) : (delta t i : ℝ) = tokenValue t i := by
  obtain ⟨q, _ | ⟨b,c⟩⟩ := t
  · simp [delta, tokenValue]
  · cases b <;> by_cases h : i = c <;> simp [delta, tokenValue, h]

private theorem delta_bounds (t : Token ι σ) (i : ι) : -1 ≤ delta t i ∧ delta t i ≤ 1 := by
  obtain ⟨q, _ | ⟨b,c⟩⟩ := t
  · norm_num [delta]
  · cases b <;> by_cases h : i = c <;> norm_num [delta, h]

private theorem sum_delta_bounds (l : List (Token ι σ)) (i : ι) :
    -(l.length : ℤ) ≤ (l.map (delta · i)).sum ∧ (l.map (delta · i)).sum ≤ l.length := by
  induction l with
  | nil => simp
  | cons t l ih => simp only [List.length_cons, Nat.cast_add, Nat.cast_one,
      List.map_cons, List.sum_cons]; constructor <;> linarith [delta_bounds t i]

/-- Twice the sum of the fixed value embeddings, including the BOS contribution. -/
def doubledSum (p : Prefix ι σ) (i : ι) : ℤ :=
  2 + ((p.latest :: p.past).map (fun t => 1 - 2 * delta t i)).sum

private theorem sum_doubled (l : List (Token ι σ)) (i : ι) :
    (l.map (fun t => 1 - 2 * delta t i)).sum =
      (l.length : ℤ) - 2 * (l.map (delta · i)).sum := by
  induction l with
  | nil => simp
  | cons t l ih => simp [ih]; ring

private theorem doubledSum_eq (p : Prefix ι σ) (i : ι) :
    doubledSum p i = (visible p : ℤ) + 1 - 2 * ((p.latest :: p.past).map (delta · i)).sum := by
  rw [doubledSum, sum_doubled]
  simp [visible]; ring

/-- The exact numerator accumulator fits between minus N and 3N. Thus only
logarithmically many signed integer bits grow with context length. -/
theorem doubledSum_bounds (p : Prefix ι σ) (i : ι) :
    -(visible p : ℤ) ≤ doubledSum p i ∧ doubledSum p i ≤ 3 * visible p := by
  rw [doubledSum_eq]
  have hb := sum_delta_bounds (p.latest :: p.past) i
  simp only [List.length_cons, Nat.cast_add, Nat.cast_one] at hb
  simp only [visible, Nat.cast_add, Nat.cast_ofNat]
  constructor <;> omega

/-- One coordinate of the single zero-logit softmax head prior to rounding. -/
noncomputable def centeredMean (p : Prefix ι σ) (i : ι) : ℝ :=
  uniformRead p 1 (fun t => 1 / 2 - tokenValue t i)

private theorem token_half (l : List (Token ι σ)) (i : ι) :
    ((l.map (fun t => 1 - 2 * delta t i)).sum : ℝ) =
      2 * (l.map (fun t => 1 / 2 - tokenValue t i)).sum := by
  induction l with
  | nil => simp
  | cons t l ih => simp only [List.map_cons, List.sum_cons, Int.cast_add, Int.cast_sub,
      Int.cast_mul, Int.cast_ofNat, Int.cast_one, delta_cast, ih]; ring

theorem centeredMean_units (p : Prefix ι σ) (i : ι) :
    centeredMean p i = (doubledSum p i : ℝ) / (2 * (visible p : ℝ)) := by
  rw [centeredMean, uniformRead_eq, doubledSum]
  simp only [Int.cast_add, Int.cast_ofNat]
  rw [token_half]
  simp only [visible, Nat.cast_add, Nat.cast_ofNat]
  field_simp [show (p.past.length : ℝ) + 2 ≠ 0 by positivity]

private theorem delta_sum_cast (l : List (Token ι σ)) (i : ι) :
    ((l.map (delta · i)).sum : ℝ) = (l.map (tokenValue · i)).sum := by
  induction l with
  | nil => simp
  | cons t l ih => simp [delta_cast, ih]

/-- The zero and positive register means lie on opposite sides of the same
rounding boundary, at distances at least 1/(2N). -/
theorem centeredMean_register (s : Config ι σ) (p : Prefix ι σ) (hp : Represents s p) (i : ι) :
    centeredMean p i = 1 / 2 + (1 / 2 - (s.reg i : ℝ)) / (visible p : ℝ) := by
  have hn : (visible p : ℝ) ≠ 0 := by exact_mod_cast (visible_pos p).ne'
  rw [centeredMean_units, doubledSum_eq]
  simp only [Int.cast_sub, Int.cast_add, Int.cast_mul, Int.cast_one, Int.cast_ofNat,
    Int.cast_natCast]
  rw [delta_sum_cast, ← hp.2 i]
  change ((visible p : ℝ) + 1 - 2 * context p i) / (2 * visible p) = _
  field_simp [hn]
  ring

/-- Round the returned average to an integer, breaking ties toward positive infinity. -/
noncomputable def roundOutput (x : ℝ) : ℤ := ⌊x + 1 / 2⌋

/-- Integer implementation of the correctly rounded uniform softmax output. -/
def integerRead (p : Prefix ι σ) (i : ι) : ℤ :=
  (doubledSum p i + (visible p : ℤ)) / ((2 * visible p : ℕ) : ℤ)

theorem integerRead_spec (p : Prefix ι σ) (i : ι) :
    integerRead p i = roundOutput (centeredMean p i) := by
  have hn : (visible p : ℝ) ≠ 0 := by exact_mod_cast (visible_pos p).ne'
  have he : centeredMean p i + 1 / 2 = ((doubledSum p i + visible p : ℤ) : ℝ) /
      ((2 * visible p : ℕ) : ℝ) := by
    rw [centeredMean_units]
    push_cast
    field_simp [hn]
  rw [roundOutput, he, Int.floor_div_natCast, Int.floor_intCast]
  rfl

/-- Rounding remains correct with perturbations strictly smaller than the
distance from the nearest zero/positive decision boundary. -/
theorem roundOutput_zeroFlag (s : Config ι σ) (p : Prefix ι σ) (hp : Represents s p)
    (i : ι) (x : ℝ) (herr : |x - centeredMean p i| < 1 / (2 * (visible p : ℝ))) :
    roundOutput x = if s.reg i = 0 then 1 else 0 := by
  let N : ℝ := visible p
  have hn : 0 < N := by dsimp [N]; exact_mod_cast visible_pos p
  have hlen : 1 ≤ N := by dsimp [N]; exact_mod_cast (show 1 ≤ visible p from visible_pos p)
  have hcount : (s.reg i : ℝ) ≤ N - 1 := by
    have hb := (sum_delta_bounds (p.latest :: p.past) i).2
    have hb' : (((p.latest :: p.past).map (delta · i)).sum : ℝ) ≤ (p.latest :: p.past).length :=
      by exact_mod_cast hb
    rw [delta_sum_cast] at hb'
    change context p i ≤ _ at hb'
    rw [hp.2 i] at hb'
    simpa [N, visible, show (2 : ℝ) - 1 = 1 by norm_num, add_sub_assoc] using hb'
  rw [centeredMean_register s p hp] at herr
  change |x - (1 / 2 + (1 / 2 - s.reg i) / N)| < 1 / (2 * N) at herr
  have hl := (abs_lt.mp herr).1
  have hu := (abs_lt.mp herr).2
  field_simp [hn.ne', hn] at hl hu
  by_cases hz : s.reg i = 0
  · rw [ite_eq_left hz, roundOutput]
    rw [hz, Nat.cast_zero] at hl hu
    apply Int.floor_eq_iff.mpr
    push_cast
    constructor <;> nlinarith only [hl, hu, hlen, hn]
  · rw [ite_eq_right hz, roundOutput]
    have hc : (1 : ℝ) ≤ s.reg i := by exact_mod_cast Nat.one_le_iff_ne_zero.mpr hz
    apply Int.floor_eq_iff.mpr
    push_cast
    constructor <;> nlinarith only [hl, hu, hcount, hc, hlen, hn]



/-- When the queried counter equals one, an upward average error of exactly
1/(2N) reaches the rounding tie and changes its zero flag. -/
theorem roundOutput_boundary (s : Config ι σ) (p : Prefix ι σ) (hp : Represents s p)
    (i : ι) (hc : s.reg i = 1) :
    roundOutput (centeredMean p i + 1 / (2 * (visible p : ℝ))) = 1 := by
  rw [centeredMean_register s p hp, hc, Nat.cast_one]
  have hn : (visible p : ℝ) ≠ 0 := by exact_mod_cast (visible_pos p).ne'
  have hh : (1 / 2 : ℝ) + (1 / 2 - 1) / (visible p : ℝ) +
      1 / (2 * visible p) = 1 / 2 := by field_simp [hn]; ring
  rw [hh]
  norm_num [roundOutput]

/-- Exact integer division gives the same zero flags as nearest rounding on
every valid prefix, including halt and zero-decrement transitions. -/
theorem integerRead_zeroFlag (s : Config ι σ) (p : Prefix ι σ) (hp : Represents s p) (i : ι) :
    integerRead p i = if s.reg i = 0 then 1 else 0 := by
  rw [integerRead_spec]
  apply roundOutput_zeroFlag s p hp i
  rw [sub_self, abs_zero]
  exact div_pos (by norm_num) (mul_pos (by norm_num) (by exact_mod_cast visible_pos p))

variable [DecidableEq σ]

/-- The fixed ReLU readout uses integer-valued zero flags and the latest
control token's one-hot embedding. -/
noncomputable def roundedLogit [Fintype σ] (P : σ → Instr ι σ)
    (read : Prefix ι σ → ι → ℤ) (p : Prefix ι σ) (out : Token ι σ) : ℝ :=
  ∑ q, branchSignal (P q) (if p.latest.1 = q then 1 else 0) (fun i => (read p i : ℝ)) out

/-- The next token is the unique coordinate above one half, with no such
coordinate on halt. The threshold is fixed independently of prefix length. -/
noncomputable def roundedStep [Fintype ι] [Fintype σ] (P : σ → Instr ι σ)
    (read : Prefix ι σ → ι → ℤ) (p : Prefix ι σ) : Option (Prefix ι σ) :=
  ((Finset.univ : Finset (Token ι σ)).toList.find?
    (fun t => decide (1 / 2 < roundedLogit P read p t))).map p.push

/-- All branch computations can be carried out by integer ReLUs on the
rounded head outputs and the local control bits. -/
def integerBranch (ins : Instr ι σ) (active : ℤ) (zero : ι → ℤ) (out : Token ι σ) : ℤ :=
  match ins with
  | .halt => 0
  | .inc c q => if out = (q, some (true, c)) then active else 0
  | .dec c q z =>
    (if out = (q, none) then max (active + zero c - 1) 0 else 0) +
    (if out = (z, some (false, c)) then max (active - zero c) 0 else 0)

/-- Executable integer forward pass, including the nonlinearity and vocabulary
selection. The finite vocabulary enumeration is a fixed circuit parameter. -/
def integerStep [Fintype σ] (vocabulary : List (Token ι σ))
    (P : σ → Instr ι σ) (p : Prefix ι σ) :
    Option (Prefix ι σ) :=
  let score (out : Token ι σ) := ∑ q, integerBranch (P q) (if p.latest.1 = q then 1 else 0)
    (integerRead p) out
  (vocabulary.find? (fun t => decide (0 < score t))).map p.push

private theorem integerBranch_spec (ins : Instr ι σ) (active : ℤ) (zero : ι → ℤ)
    (out : Token ι σ) : (integerBranch ins active zero out : ℝ) =
      branchSignal ins (active : ℝ) (fun i => (zero i : ℝ)) out := by
  cases ins with
  | halt => simp [integerBranch, branchSignal]
  | inc c q => by_cases h : out = (q, some (true, c)) <;> simp [h, integerBranch, branchSignal]
  | dec c q z =>
    by_cases h : out = (q, none) <;> by_cases g : out = (z, some (false, c)) <;>
      simp [h, g, integerBranch, branchSignal, Int.cast_max]

/-- The all-integer implementation agrees with the rounded-softmax and ReLU
network on every prefix, including histories outside valid simulations. -/
theorem integerStep_spec [Fintype ι] [Fintype σ] (P : σ → Instr ι σ) :
    integerStep (Finset.univ.toList) P = roundedStep P integerRead := by
  funext p
  have hpred (out : Token ι σ) :
      (0 < ∑ q, integerBranch (P q) (if p.latest.1 = q then 1 else 0) (integerRead p) out) ↔
        (1 / 2 < roundedLogit P integerRead p out) := by
    let z := ∑ q, integerBranch (P q) (if p.latest.1 = q then 1 else 0) (integerRead p) out
    have hcast : (z : ℝ) = roundedLogit P integerRead p out := by
      simp [z, roundedLogit, integerBranch_spec, apply_ite]
    rw [← hcast]
    change 0 < z ↔ 1 / 2 < (z : ℝ)
    constructor
    · intro h
      have h' : (1 : ℝ) ≤ z := by exact_mod_cast (show (1 : ℤ) ≤ z by omega)
      linarith
    · intro h
      exact_mod_cast (show (0 : ℝ) < (z : ℝ) by linarith)
  simp only [integerStep, roundedStep, hpred]

private theorem roundedLogit_eq [Fintype σ] (P : σ → Instr ι σ)
    (read : Prefix ι σ → ι → ℤ) (s : Config ι σ) (p : Prefix ι σ) (hp : Represents s p)
    (hread : ∀ i, read p i = if s.reg i = 0 then 1 else 0) (out : Token ι σ) :
    roundedLogit P read p out = logit P p out := by
  have he (i : ι) : (read p i : ℝ) = zeroBit (context p i) := by
    rw [hp.2 i, zeroBit_nat, hread i]
    split <;> norm_num
  simp only [roundedLogit, logit, he]

/-- After the integer rounding, the finite readout has a length-independent
one-half threshold margin on every symbol coordinate. -/
theorem roundedLogit_correct [Fintype σ] (P : σ → Instr ι σ)
    (s : Config ι σ) (p : Prefix ι σ) (hp : Represents s p) (out : Token ι σ) :
    roundedLogit P integerRead p out = if nextToken P s = some out then 1 else 0 := by
  rw [roundedLogit_eq P integerRead s p hp (integerRead_zeroFlag s p hp)]
  exact logit_correct P s p hp out

private theorem rounded_respects [Fintype ι] [Fintype σ] (P : σ → Instr ι σ)
    (read : Prefix ι σ → ι → ℤ)
    (hread : ∀ s p, Represents s p → ∀ i, read p i = if s.reg i = 0 then 1 else 0) :
    StateTransition.Respects (step P) (roundedStep P read) Represents := by
  intro s p hp
  have he : roundedStep P read p = decoderStep P p := by
    simp only [roundedStep, decoderStep, emit, roundedLogit_eq P read s p hp (hread s p hp)]
  have h := step_simulates P hp
  rw [← he] at h
  cases hs : step P s <;> cases hd : roundedStep P read p <;> rw [hs, hd] at h <;> cases h
  exact ⟨_, by assumption, .single hd⟩

private theorem rounded_eval_eq [Fintype ι] [Fintype σ] (P : σ → Instr ι σ)
    (read : Prefix ι σ → ι → ℤ)
    (hread : ∀ s p, Represents s p → ∀ i, read p i = if s.reg i = 0 then 1 else 0)
    (s : Config ι σ) : (StateTransition.eval (roundedStep P read) (init s)).map decodeConfig =
      StateTransition.eval (step P) s := by
  apply Part.ext
  intro z
  rw [Part.mem_map_iff]
  constructor
  · rintro ⟨p, hp, rfl⟩
    obtain ⟨c, hc, he⟩ := StateTransition.tr_eval_rev (rounded_respects P read hread)
      (represents_init s) hp
    rwa [decodeConfig_eq hc]
  · intro hz
    obtain ⟨p, hp, he⟩ := StateTransition.tr_eval (rounded_respects P read hread)
      (represents_init s) hz
    exact ⟨p, he, decodeConfig_eq hp⟩

/-- Arbitrarily history-dependent pre-rounding evaluation errors strictly below
1/(2N) preserve the full partial computation of every counter program. -/
theorem rounded_noisy_attention_eval_eq [Fintype ι] [Fintype σ] (P : σ → Instr ι σ)
    (average : Prefix ι σ → ι → ℝ)
    (herr : ∀ p i, |average p i - centeredMean p i| < 1 / (2 * (visible p : ℝ)))
    (s : Config ι σ) :
    (StateTransition.eval (roundedStep P (fun p i => roundOutput (average p i))) (init s)).map
      decodeConfig = StateTransition.eval (step P) s :=
  rounded_eval_eq P _ (fun c p hp i => roundOutput_zeroFlag c p hp i _ (herr p i)) s

/-- The exact arithmetic implementation computes the same partial register
function as its source counter program. -/
theorem rounded_attention_eval_eq [Fintype ι] [Fintype σ] (P : σ → Instr ι σ)
    (s : Config ι σ) : (StateTransition.eval (roundedStep P integerRead) (init s)).map
      decodeConfig = StateTransition.eval (step P) s :=
  rounded_eval_eq P integerRead integerRead_zeroFlag s

namespace Tape
open Turing StateTransition

variable {Γ Λ : Type*} [Inhabited Γ] [Inhabited Λ] [Fintype Γ] [DecidableEq Γ]

/-- The zero-fractional-bit head and the unary initial counter encoding preserve
the complete word function of a finite Turing machine. -/
theorem discrete_rounded_attention_eval_eq [Fintype Λ] [DecidableEq Λ]
    (M : TM0.Machine Γ Λ) (word : List Γ) :
    ((eval (roundedStep (compile M) integerRead)
      (Counter.init (liftConfig (encode (TM0.init word))))).map decodeConfig).map output =
      TM0.eval M word := by
  rw [rounded_attention_eval_eq, counter_eval_eq, TM0.eval, Part.map_map]
  congr 1
  funext c
  exact output_encode c

open RigorousNN.Autoregressive.AttentionMachine in
/-- One finite single-head rounded-uniform decoder over discrete tokens
interprets every partial recursive program and input on its encoded prompt. -/
theorem rounded_counter_universal_interpreter :
    ∃ (k : ℕ) (start : Fin k) (M : Fin k → CodeAlphabet → Option (Fin k × TM0.Stmt CodeAlphabet)),
      letI : Inhabited (Fin k) := ⟨start⟩
      ∀ (c : Nat.Partrec.Code) (x : ℕ),
        let w := codeWord [Encodable.encode c, x]
        let prompt := Counter.init (liftConfig (encode (TM0.init w : TM0.Cfg CodeAlphabet (Fin k))))
        let parse := fun p => (decodeWord (output (decodeConfig p))).headI
        (eval (integerStep Finset.univ.toList (compile M)) prompt).map parse = c.eval x := by
  obtain ⟨k, start, M, hu⟩ := universal_finite_TM0
  let : Inhabited (Fin k) := ⟨start⟩
  refine ⟨k, start, M, fun c x => ?_⟩
  let w := codeWord [Encodable.encode c, x]
  let parse := fun (t : ListBlank CodeAlphabet) => (decodeWord t).headI
  rw [integerStep_spec]
  simpa only [Part.map_map, Function.comp_def] using
    (congrArg (Part.map parse) (discrete_rounded_attention_eval_eq M w)).trans (hu c x)

end Tape
end RigorousNN.Autoregressive.Counter
