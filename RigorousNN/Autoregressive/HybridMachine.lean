/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
module

public import RigorousNN.Autoregressive.MotionHistory
public import RigorousNN.Autoregressive.PartialRecursiveAttention

/-!
# Simulation with finite motion tokens and hybrid causal attention

The recurrent decoder retains a finite control label and an append-only list of
symbol/motion tokens. Its attention layers construct address features from the
tokens and recover the most recent symbol at the current head position. Each
nonhalting Post--Turing instruction produces one token. The partial word function
is exactly mathlib's `TM0.eval`, including divergence.
-/

@[expose] public section

namespace RigorousNN.Autoregressive.AttentionMachine

open Turing

variable {Γ Λ : Type*}

/-- A finite control label together with a newest-first history of symbol/motion tokens. -/
structure HybridCfg (Γ Λ : Type*) where
  state : Λ
  history : List (MotionToken Γ)

/-- Materialize the address and write table for the proof of the tape invariant. -/
def HybridCfg.toDecoder (c : HybridCfg Γ Λ) : Decoder Γ Λ :=
  ⟨c.state, cursor c.history, writes c.history⟩

/-- Encode the end of the input backwards with left moves, then emit its first
symbol with no movement. The resulting cursor is at the first input cell. -/
def inputMotions : List Γ → List (MotionToken Γ)
  | [] => []
  | a :: rest => ⟨a, none⟩ :: rest.map fun b => ⟨b, some .left⟩

/-- Initial hybrid state using the default machine label. -/
def hybridInit [Inhabited Λ] (w : List Γ) : HybridCfg Γ Λ := ⟨default, inputMotions w⟩

private theorem writes_left_inputs (w : List Γ) :
    let h : List (MotionToken Γ) := w.map fun b => ⟨b, some .left⟩
    writes h = inputTokens (cursor h + 1) w := by
  induction w with
  | nil => rfl
  | cons a w ih =>
    let t : List (MotionToken Γ) := w.map fun b => ⟨b, some .left⟩
    change (cursor t, a) :: writes t = inputTokens (cursor (⟨a, some .left⟩ :: t) + 1) (a :: w)
    rw [cursor_cons]
    change (cursor t, a) :: writes t = inputTokens (-1 + cursor t + 1) (a :: w)
    rw [show -1 + cursor t + 1 = cursor t by omega]
    exact congrArg (List.cons (cursor t, a)) ih

private theorem writes_inputMotions (w : List Γ) :
    writes (inputMotions w) = inputTokens (cursor (inputMotions w)) w := by
  cases w with
  | nil => rfl
  | cons a w =>
    let t : List (MotionToken Γ) := w.map fun b => ⟨b, some .left⟩
    change (cursor t, a) :: writes t = inputTokens (cursor (⟨a, none⟩ :: t)) (a :: w)
    rw [cursor_cons]
    change (cursor t, a) :: writes t = inputTokens (0 + cursor t) (a :: w)
    rw [zero_add]
    exact congrArg (List.cons (cursor t, a)) (writes_left_inputs w)

/-- The motion-only input representation agrees on the complete two-sided initial tape. -/
theorem represents_hybridInit [Inhabited Γ] [Inhabited Λ] (w : List Γ) :
    Represents (TM0.init w) ((hybridInit w : HybridCfg Γ Λ).toDecoder) := by
  change Represents (TM0.init w) ⟨_, _, writes (inputMotions w)⟩
  rw [writes_inputMotions]
  exact represents_inputTokens_shift w _

/-- One hybrid iteration emits the written symbol for a write, or copies the
current symbol and emits the signed direction for a move. -/
noncomputable def hybridStep [Fintype Γ] [Inhabited Γ] [DecidableEq Γ] [Inhabited Λ]
    (M : TM0.Machine Γ Λ) (c : HybridCfg Γ Λ) : Option (HybridCfg Γ Λ) :=
  let a := hybridRead c.history
  (M c.state a).map fun (q, stmt) => ⟨q, (match stmt with
    | .move d => ⟨a, some d⟩
    | .write b => ⟨b, none⟩) :: c.history⟩

private theorem hybridStep_projects [Fintype Γ] [Inhabited Γ] [DecidableEq Γ] [Inhabited Λ]
    (M : TM0.Machine Γ Λ) (c : HybridCfg Γ Λ) :
    (hybridStep M c).map HybridCfg.toDecoder = step latest M c.toDecoder := by
  simp only [hybridStep, hybridRead_correct, step, HybridCfg.toDecoder]
  cases M c.state (latest (cursor c.history) (writes c.history)) with
  | none => rfl
  | some act =>
    rcases act with ⟨q, stmt⟩
    cases stmt with
    | write b => simp [HybridCfg.toDecoder, cursor_cons, displacement, writes]
    | move d =>
      cases d <;> simp [HybridCfg.toDecoder, cursor_cons, displacement, writes, sub_eq_add_neg,
        add_comm]

/-- Every hybrid step matches the Post--Turing instruction and maintains the entire tape. -/
theorem hybridStep_simulates [Fintype Γ] [Inhabited Γ] [DecidableEq Γ] [Inhabited Λ]
    (M : TM0.Machine Γ Λ) {t : TM0.Cfg Γ Λ} {c : HybridCfg Γ Λ} (hc : Represents t c.toDecoder) :
    (TM0.step M t).Rel (fun t c => Represents t c.toDecoder) (hybridStep M c) := by
  have h := step_simulates latest (fun _ _ => rfl) M hc
  rw [← hybridStep_projects] at h
  cases ht : TM0.step M t <;> cases hs : hybridStep M c <;> simp only [ht, hs] at h <;> cases h
  · exact .none
  · exact .some (by assumption)

private theorem hybridRespects [Fintype Γ] [Inhabited Γ] [DecidableEq Γ] [Inhabited Λ]
    (M : TM0.Machine Γ Λ) : StateTransition.Respects (TM0.step M) (hybridStep M)
      (fun t c => Represents t c.toDecoder) := by
  intro t c hc
  have h := hybridStep_simulates M hc
  cases ht : TM0.step M t <;> cases hs : hybridStep M c <;> rw [ht, hs] at h <;> cases h
  exact ⟨_, by assumption, .single hs⟩

/-- The right half of the final tape, in mathlib's trailing-blank quotient. -/
def hybridOutput [Inhabited Γ] (c : HybridCfg Γ Λ) : ListBlank Γ := output latest c.toDecoder

/-- The hybrid decoder and the simulated machine have identical partial word functions. -/
theorem hybrid_eval_eq [Fintype Γ] [Inhabited Γ] [DecidableEq Γ] [Inhabited Λ]
    (M : TM0.Machine Γ Λ) (w : List Γ) :
    (StateTransition.eval (hybridStep M) (hybridInit w)).map hybridOutput = TM0.eval M w := by
  apply Part.ext
  intro out
  change out ∈ Part.map _ _ ↔ out ∈ Part.map _ _
  rw [Part.mem_map_iff, Part.mem_map_iff]
  constructor
  · rintro ⟨c, he, rfl⟩
    obtain ⟨t, hc, ht⟩ :=
      StateTransition.tr_eval_rev (hybridRespects M) (represents_hybridInit w) he
    exact ⟨t, ht, (output_eq latest (fun _ _ => rfl) hc).symm⟩
  · rintro ⟨t, he, rfl⟩
    obtain ⟨c, hc, hr⟩ := StateTransition.tr_eval (hybridRespects M) (represents_hybridInit w) he
    exact ⟨c, hr, output_eq latest (fun _ _ => rfl) hc⟩

/-! ### The fixed finite ReLU controller -/

/-- A categorical output is either halt, or a new state, a symbol to write,
and a motion label. The three labels are stay, left and right. -/
abbrev Emission (Γ Λ : Type*) := Option (Λ × Γ × Fin 3)

/-- Encode one controller row as a categorical output, including the symbol
copied on a move. This compilation is performed before processing any input. -/
def rowEmission [Inhabited Λ] (M : TM0.Machine Γ Λ) (q : Λ) (a : Γ) : Emission Γ Λ :=
  (M q a).map fun (s, stmt) => match stmt with
    | .move .left => (s, a, 1)
    | .move .right => (s, a, 2)
    | .write b => (s, b, 0)

/-- Finite linear output weights on the ReLU row selectors. -/
abbrev ControllerWeights (Γ Λ : Type*) := (Λ × Γ) → Emission Γ Λ → ℝ

/-- The coefficient is one exactly for the output emitted by that row. -/
def compileWeights [DecidableEq Γ] [DecidableEq Λ] [Inhabited Λ] (M : TM0.Machine Γ Λ) :
    ControllerWeights Γ Λ := fun qa z => if z = rowEmission M qa.1 qa.2 then 1 else 0

/-- One ReLU per input state/symbol pair implements their conjunction. -/
noncomputable def controllerFeature [Fintype Γ] [Fintype Λ] (W : ControllerWeights Γ Λ)
    (state : Λ → ℝ) (symbol : Γ → ℝ) (z : Emission Γ Λ) : ℝ :=
  ∑ qa : Λ × Γ, W qa z * max (state qa.1 + symbol qa.2 - 1) 0

/-- On one-hot inputs only the selected row contributes to the linear output layer. -/
theorem controllerFeature_onehot [Fintype Γ] [Fintype Λ] [DecidableEq Γ] [DecidableEq Λ]
    (W : ControllerWeights Γ Λ) (q : Λ) (a : Γ) (z : Emission Γ Λ) :
    controllerFeature W (fun s => if s = q then 1 else 0) (fun b => if b = a then 1 else 0) z =
      W (q,a) z := by
  unfold controllerFeature
  rw [Finset.sum_eq_single (q,a)]
  · norm_num
  · intro qa _ hne
    obtain ⟨s,b⟩ := qa
    by_cases hs : s = q <;> by_cases hb : b = a <;> simp_all
  · simp

/-- Interpret the three motion labels as stay, left or right. -/
def emissionMotion (d : Fin 3) : Option Dir :=
  if d = 0 then none else if d = 1 then some .left else some .right

/-- Append the finite categorical output or halt. -/
def applyEmission (h : List (MotionToken Γ)) (z : Emission Γ Λ) : Option (HybridCfg Γ Λ) :=
  z.map fun (q,a,d) => ⟨q, ⟨a, emissionMotion d⟩ :: h⟩

/-- The compiled step reads raw one-hot state channels and the ReLU tape-head
outputs. All machine-specific data are a finite matrix of zero-one weights. -/
noncomputable def compiledHybridStep [Fintype Γ] [Fintype Λ] [DecidableEq Γ] [DecidableEq Λ]
    [Inhabited Γ] (W : ControllerWeights Γ Λ) (c : HybridCfg Γ Λ) : Option (HybridCfg Γ Λ) :=
  applyEmission c.history (decodeSymbol (controllerFeature W
    (fun q => if q = c.state then 1 else 0) (hybridSymbolBit c.history)))

/-- The finite ReLU controller produces exactly the prescribed token, including halt. -/
theorem compiledHybridStep_correct [Fintype Γ] [Fintype Λ] [DecidableEq Γ] [DecidableEq Λ]
    [Inhabited Γ] [Inhabited Λ] (M : TM0.Machine Γ Λ) :
    compiledHybridStep (compileWeights M) = hybridStep M := by
  funext c
  have hbit : hybridSymbolBit c.history =
      (fun b => if b = hybridRead c.history then (1 : ℝ) else 0) := by
    funext b
    rw [hybridRead_correct, hybridSymbolBit_eq, softSymbolBit_correct]
    simp [eq_comm]
  have hvec : controllerFeature (compileWeights M) (fun q => if q = c.state then 1 else 0)
      (hybridSymbolBit c.history) =
      fun z => if z = rowEmission M c.state (hybridRead c.history) then (1 : ℝ) else 0 := by
    funext z
    rw [hbit, controllerFeature_onehot]
    rfl
  rw [compiledHybridStep, hvec, decodeSymbol_onehot]
  simp only [hybridStep, applyEmission, rowEmission]
  cases M c.state (hybridRead c.history) with
  | none => rfl
  | some act =>
    rcases act with ⟨q, stmt⟩
    cases stmt with
    | write b => rfl
    | move d => cases d <;> rfl

/-- One finite ReLU controller and one hybrid-attention decoder compute the
entire partial word function of each finite Post--Turing machine. The same
weights serve every input length and every finite execution time. -/
theorem finite_hybrid_simulation [Fintype Γ] [Fintype Λ] [DecidableEq Γ] [DecidableEq Λ]
    [Inhabited Γ] [Inhabited Λ] (M : TM0.Machine Γ Λ) :
    ∃ W : ControllerWeights Γ Λ, (∀ qa z, W qa z = 0 ∨ W qa z = 1) ∧ ∀ word : List Γ,
      (StateTransition.eval (compiledHybridStep W) (hybridInit word)).map hybridOutput =
        TM0.eval M word := by
  refine ⟨compileWeights M, fun qa z => ?_, fun w => ?_⟩
  · simp only [compileWeights]
    split <;> simp
  · rw [compiledHybridStep_correct]
    exact hybrid_eval_eq M w

/-! ### Autoregressive generation over a finite vocabulary -/

/-- A stream token carries its new state, symbol and one of three motions. -/
abbrev HybridToken (Γ Λ : Type*) := Λ × Γ × Fin 3

/-- Gather the current control tag and the motion history from the tokens.
The empty history uses the initial control label. -/
def viewTokens [Inhabited Λ] (xs : List (HybridToken Γ Λ)) : HybridCfg Γ Λ :=
  ⟨(xs.head?.map Prod.fst).getD default,
    xs.map fun z => ⟨z.2.1, emissionMotion z.2.2⟩⟩

/-- Prefix tokens carry the initial control tag. -/
def hybridPrompt [Inhabited Λ] : List Γ → List (HybridToken Γ Λ)
  | [] => []
  | a :: rest => (default, a, 0) :: rest.map fun b => (default, b, 1)

private theorem view_prompt [Inhabited Λ] (word : List Γ) :
    viewTokens (hybridPrompt word : List (HybridToken Γ Λ)) = hybridInit word := by
  cases word with
  | nil => rfl
  | cons a w => simp [viewTokens, hybridPrompt, hybridInit, inputMotions, List.map_map,
      emissionMotion, Function.comp_def]

/-- Compute the next finite token from the existing history. `none` denotes halt.
The sole recurrent object is the token list itself. -/
noncomputable def nextHybridToken [Fintype Γ] [Fintype Λ] [DecidableEq Γ] [DecidableEq Λ]
    [Inhabited Γ] [Inhabited Λ] (W : ControllerWeights Γ Λ) (xs : List (HybridToken Γ Λ)) :
    Option (HybridToken Γ Λ) :=
  let c := viewTokens xs
  decodeSymbol (controllerFeature W (fun q => if q = c.state then 1 else 0)
    (hybridSymbolBit c.history))

/-- Autoregressive rollout appends exactly one finite token on each nonhalting step. -/
noncomputable def streamHybridStep [Fintype Γ] [Fintype Λ] [DecidableEq Γ] [DecidableEq Λ]
    [Inhabited Γ] [Inhabited Λ] (W : ControllerWeights Γ Λ) (xs : List (HybridToken Γ Λ)) :
    Option (List (HybridToken Γ Λ)) := (nextHybridToken W xs).map (· :: xs)

private theorem stream_step_projects [Fintype Γ] [Fintype Λ] [DecidableEq Γ] [DecidableEq Λ]
    [Inhabited Γ] [Inhabited Λ] (W : ControllerWeights Γ Λ) (xs : List (HybridToken Γ Λ)) :
    (streamHybridStep W xs).map viewTokens = compiledHybridStep W (viewTokens xs) := by
  change ((nextHybridToken W xs).map (· :: xs)).map viewTokens =
    applyEmission (viewTokens xs).history (nextHybridToken W xs)
  cases nextHybridToken W xs with
  | none => rfl
  | some z => rfl

/-- Exact equality of partial computations for a history-only generator over
an alphabet of `3 * card Λ * card Γ` tokens. Each step constructs its scores
from finite motion symbols by unnormalized linear attention, reads its tape by
fixed-gain softmax, and applies the same finite ReLU controller weights. -/
theorem finite_token_hybrid_eval_eq [Fintype Γ] [Fintype Λ] [DecidableEq Γ] [DecidableEq Λ]
    [Inhabited Γ] [Inhabited Λ] (M : TM0.Machine Γ Λ) (word : List Γ) :
    (StateTransition.eval (streamHybridStep (compileWeights M)) (hybridPrompt word)).map
        (hybridOutput ∘ viewTokens) = TM0.eval M word := by
  let W := compileWeights M
  have hs : StateTransition.Respects (streamHybridStep W) (compiledHybridStep W)
      (fun xs c => viewTokens xs = c) := by
    intro xs c hc
    subst c
    have h := stream_step_projects W xs
    cases he : streamHybridStep W xs <;> rw [he] at h
    · exact h.symm
    · exact ⟨_, rfl, .single h.symm⟩
  have he := StateTransition.tr_eval' _ _ _ hs (hybridPrompt word)
  change StateTransition.eval (compiledHybridStep W) (viewTokens (hybridPrompt word)) =
    Part.map viewTokens (StateTransition.eval (streamHybridStep W) (hybridPrompt word)) at he
  rw [view_prompt, compiledHybridStep_correct] at he
  rw [← hybrid_eval_eq M word, he, Part.map_map]

/-- Recognizing the halting domain requires only observing whether generation
terminates on the given input. -/
theorem finite_token_hybrid_halts_iff [Fintype Γ] [Fintype Λ] [DecidableEq Γ] [DecidableEq Λ]
    [Inhabited Γ] [Inhabited Λ] (M : TM0.Machine Γ Λ) (word : List Γ) :
    (StateTransition.eval (streamHybridStep (compileWeights M)) (hybridPrompt word)).Dom ↔
      (TM0.eval M word).Dom :=
  Iff.of_eq (congrArg Part.Dom (finite_token_hybrid_eval_eq M word))

/-- A single fixed controller and finite token vocabulary suffice for all codes
and inputs. The input carries the program as data. The output parser is shared. -/
theorem finite_token_hybrid_universal_interpreter :
    ∃ (k : ℕ) (start : Fin k) (W : ControllerWeights CodeAlphabet (Fin k)),
      letI : Inhabited (Fin k) := ⟨start⟩
      (∀ qa z, W qa z = 0 ∨ W qa z = 1) ∧ ∀ (c : Nat.Partrec.Code) (x : ℕ),
        let w := codeWord [Encodable.encode c, x]
        ((StateTransition.eval (streamHybridStep W) (hybridPrompt w)).map
          (hybridOutput ∘ viewTokens)).map (fun t => (decodeWord t).headI) = c.eval x := by
  obtain ⟨k, start, M, hu⟩ := universal_finite_TM0
  let : Inhabited (Fin k) := ⟨start⟩
  refine ⟨k, start, compileWeights M, ⟨fun qa z => ?_, fun c x => ?_⟩⟩
  · simp only [compileWeights]
    split <;> simp
  · have hsim := finite_token_hybrid_eval_eq (Γ := CodeAlphabet) (Λ := Fin k) M
      (codeWord [Encodable.encode c, x])
    exact (congrArg (Part.map fun t => (decodeWord t).headI) hsim).trans (hu c x)

end RigorousNN.Autoregressive.AttentionMachine
