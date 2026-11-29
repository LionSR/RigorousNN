/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
module

public import RigorousNN.Autoregressive.CounterTapeProgram
public import RigorousNN.Autoregressive.PartialRecursiveAttention
public import RigorousNN.Autoregressive.RetrievalMemory
public import RigorousNN.Autoregressive.UniformCounterAttention

/-!
# Discrete-token linear attention simulates every finite Post–Turing machine

The compiled decoder emits one of finitely many counter updates at each step.
Three signed sums recover the two natural stack codes and a scratch counter.
The input word is encoded as unit updates and the partial output is decoded
in the original word alphabet. A Turing step can require many counter steps.
-/

@[expose] public section

namespace RigorousNN.Autoregressive.Counter.Tape

open Turing StateTransition

variable {Γ Λ : Type*} [Fintype Γ] [Inhabited Γ] [DecidableEq Γ] [Inhabited Λ]

/-- Encode current symbol and control in the program counter. The three natural
registers hold the left stack, the right stack, and an initially zero scratch value. -/
noncomputable def encode (c : TM0.Cfg Γ Λ) : MachineState Γ Λ :=
  ⟨.run c.q c.Tape.head, ![stack c.Tape.left, stack c.Tape.right, 0]⟩

theorem program_respects (M : TM0.Machine Γ Λ) :
    Respects (TM0.step M) (opStep (program M)) (fun a b => encode a = b) := by
  apply fun_respects.mpr
  rintro ⟨q,⟨a,l,r⟩⟩
  cases hm : M q a with
  | none => simp [TM0.step, hm, FRespects, opStep, program, encode]
  | some cmd =>
    obtain ⟨q',stmt⟩ := cmd
    cases stmt with
    | write b =>
      simp only [TM0.step, hm, Option.map_some, FRespects]
      exact .single (by simp [opStep,program,hm,encode,Turing.Tape.write])
    | move d =>
      cases d with
      | left =>
        simp only [TM0.step, hm, Option.map_some, FRespects]
        let f : Frame Γ Λ := (true,q',a)
        apply Relation.TransGen.head'_iff.mpr
        refine ⟨cfg true (.pushScan f) (stack r) (stack l) 0, ?_, ?_⟩
        · simp [opStep,program,encode,hm,cfg,bank,f]
        · simpa [Reaches,cfg,bank,f,encode,Turing.Tape.move,stack_cons] using
            move_routine M f (stack r) l
      | right =>
        simp only [TM0.step, hm, Option.map_some, FRespects]
        let f : Frame Γ Λ := (false,q',a)
        apply Relation.TransGen.head'_iff.mpr
        refine ⟨cfg false (.pushScan f) (stack l) (stack r) 0, ?_, ?_⟩
        · simp [opStep,program,encode,hm,cfg,bank,f]
        · simpa [Reaches,cfg,bank,f,encode,Turing.Tape.move,stack_cons] using
            move_routine M f (stack l) r

/-- Only increment, decrement/zero-test and halt remain in the finite program. -/
noncomputable def compile (M : TM0.Machine Γ Λ) := lower 2 (program M)

/-- Partial computation equality includes divergence and equality of every
encoded final register. -/
theorem counter_eval_eq (M : TM0.Machine Γ Λ) (word : List Γ) :
    eval (step (compile M)) (liftConfig (encode (TM0.init word))) =
      (eval (TM0.step M) (TM0.init word)).map (liftConfig ∘ encode) := by
  rw [compile, tr_eval' _ _ _ (lower_respects 2 (program M)),
    tr_eval' _ _ _ (program_respects M)]
  exact Part.map_map ..

omit [DecidableEq Γ] in
theorem base_gt_one : 1 < Base Γ := by
  have hp : 0 < Fintype.card Γ := Fintype.card_pos
  unfold Base
  omega

/-- Ordinary base expansion, with the least significant digit first. -/
def digits (base : {b : ℕ // 1 < b}) (n : ℕ) : List (Fin base.val) :=
  if h : n = 0 then []
  else ⟨n % base.val, Nat.mod_lt _ (by have := base.property; omega)⟩ ::
    digits base (n / base.val)
termination_by n
decreasing_by exact Nat.div_lt_self (Nat.pos_of_ne_zero h) base.property

/-- Read base-`B` digits from low to high, terminating at the all-blank suffix. -/
noncomputable def unstack (n : ℕ) : ListBlank Γ :=
  ListBlank.mk ((digits ⟨Base Γ, base_gt_one (Γ := Γ)⟩ n).map symbol)

omit [DecidableEq Γ] in
private theorem unstack_eq (n : ℕ) : unstack (Γ := Γ) n =
    if n = 0 then ListBlank.mk [] else (unstack (n / Base Γ)).cons
      (symbol ⟨n % Base Γ, Nat.mod_lt _ (Nat.zero_lt_succ _)⟩) := by
  unfold unstack
  rw [digits]
  split_ifs <;> rfl

private theorem unstack_word (w : List Γ) : unstack (wordCode w) = ListBlank.mk w := by
  induction w with
  | nil => rw [wordCode, unstack_eq]; simp
  | cons a w ih =>
    let n := (digit a).val + Base Γ * wordCode w
    have hdiv : n / Base Γ = wordCode w := by
      rw [show n = _ from rfl, Nat.add_mul_div_left _ _ (Nat.zero_lt_succ _),
        Nat.div_eq_of_lt (digit a).isLt, Nat.zero_add]
    have hmod : n % Base Γ = (digit a).val := by
      rw [show n = _ from rfl, Nat.add_mul_mod_self_left, Nat.mod_eq_of_lt (digit a).isLt]
    change unstack n = (ListBlank.mk w).cons a
    rw [unstack_eq]
    split_ifs with hn
    · have h0 : wordCode w = 0 := by simpa [hn] using hdiv.symm
      have ha : a = default := by
        have hbit : digit a = 0 := Fin.ext (by simpa [hn] using hmod.symm)
        rw [← symbol_digit a, hbit]
        rfl
      have hw : ListBlank.mk w = ListBlank.mk [] := ih.symm.trans (by rw [h0, unstack_eq]; simp)
      rw [ha, hw]
      exact (ListBlank.cons_head_tail (ListBlank.mk ([] : List Γ))).symm
    · rw [hdiv, ih]
      have hd : (⟨n % Base Γ, Nat.mod_lt _ (Nat.zero_lt_succ _)⟩ : Fin (Base Γ)) =
          digit a := Fin.ext hmod
      rw [hd, symbol_digit]

theorem unstack_stack (l : ListBlank Γ) : unstack (stack l) = l := by
  induction l using ListBlank.induction_on with | _ w => exact unstack_word w

/-- Decode the symbol at the head and the tape to its right, in mathlib's output
convention. Other control labels can only occur during a nonhalting simulation. -/
noncomputable def output (s : Config (Fin 3) (Sum (PC Γ Λ (Base Γ)) (PC Γ Λ (Base Γ)))) :
    ListBlank Γ :=
  match s.pc with
  | .inl (.run _ a) => (unstack (s.reg 1)).cons a
  | _ => ListBlank.mk []

omit [Inhabited Λ] in
theorem output_encode (c : TM0.Cfg Γ Λ) : output (liftConfig (encode c)) = c.Tape.right₀ := by
  change (unstack (stack c.Tape.right)).cons c.Tape.head = _
  rw [unstack_stack]
  rfl

/-- A fixed compiled discrete controller and a single scalar-key, vector-value
unnormalized linear-attention head realize the same partial word function as `M`.
The head has three output coordinates. Its input prefix is a unary expansion of
the encoded initial counters; no bound on input length or runtime is imposed. -/
theorem discrete_linear_attention_eval_eq [Fintype Λ] [DecidableEq Λ]
    (M : TM0.Machine Γ Λ) (word : List Γ) :
    ((eval (decoderStep (compile M)) (Counter.init (liftConfig (encode (TM0.init word))))).map
      decodeConfig).map output = TM0.eval M word := by
  rw [attention_eval_eq, counter_eval_eq, TM0.eval, Part.map_map]
  congr 1
  funext c
  exact output_encode c

/-- The same compiled program using uniform softmax, a BOS reference coordinate
and exact greedy decoding. Since register values and the reference share a
common denominator, the categorical score gap can shrink as the prefix grows. -/
theorem discrete_uniform_attention_eval_eq [Fintype Λ] [DecidableEq Λ]
    (M : TM0.Machine Γ Λ) (word : List Γ) :
    ((eval (uniformStep (compile M)) (Counter.init (liftConfig (encode (TM0.init word))))).map
      decodeConfig).map output = TM0.eval M word := by
  rw [uniform_attention_eval_eq, counter_eval_eq, TM0.eval, Part.map_map]
  congr 1
  funext c
  exact output_encode c

open RigorousNN.Autoregressive.AttentionMachine in
/-- One fixed finite counter controller works for every encoded program and
input, for both the unnormalized and uniform-softmax discrete decoders. -/
theorem counter_universal_interpreter :
    ∃ (k : ℕ) (start : Fin k) (M : Fin k → CodeAlphabet → Option (Fin k × TM0.Stmt CodeAlphabet)),
      letI : Inhabited (Fin k) := ⟨start⟩
      ∀ (c : Nat.Partrec.Code) (x : ℕ),
        let w := codeWord [Encodable.encode c, x]
        let prompt := Counter.init (liftConfig (encode (TM0.init w : TM0.Cfg CodeAlphabet (Fin k))))
        let parse := fun p => (decodeWord (output (decodeConfig p))).headI
        (eval (decoderStep (compile M)) prompt).map parse = c.eval x ∧
        (eval (uniformStep (compile M)) prompt).map parse = c.eval x := by
  obtain ⟨k, start, M, hu⟩ := universal_finite_TM0
  let : Inhabited (Fin k) := ⟨start⟩
  refine ⟨k, start, M, fun c x => ?_⟩
  let w := codeWord [Encodable.encode c, x]
  let parse := fun (t : ListBlank CodeAlphabet) => (decodeWord t).headI
  constructor
  · simpa only [Part.map_map, Function.comp_def] using
      (congrArg (Part.map parse) (discrete_linear_attention_eval_eq M w)).trans (hu c x)
  · simpa only [Part.map_map, Function.comp_def] using
      (congrArg (Part.map parse) (discrete_uniform_attention_eval_eq M w)).trans (hu c x)

/-- Any decodable representation of every length-`n` binary word in `d` unary
counter registers and finite control needs this many distinct bounded-counter states.
The bound applies to the actual lengths of the initialization prefixes. -/
theorem unary_prompt_capacity {σ : Type*} [Fintype σ] {n d L : ℕ}
    (enc : (Fin n → Bool) → Config (Fin d) σ) (answer : Config (Fin d) σ → Fin n → Bool)
    (correct : ∀ w j, answer (enc w) j = w j)
    (hL : ∀ w, (Counter.init (enc w)).past.length ≤ L) :
    2 ^ n ≤ Fintype.card σ * (L + 1) ^ d := by
  classical
  have hsum (w : Fin n → Bool) : (Counter.init (enc w)).past.length = ∑ j, (enc w).reg j := by
    simp [Counter.init, List.length_flatMap, Finset.sum_map_toList]
  have hbound (w : Fin n → Bool) (c : Fin d) : (enc w).reg c ≤ L := by
    have h := Finset.single_le_sum (f := (enc w).reg) (fun j _ => Nat.zero_le _)
      (Finset.mem_univ c)
    exact h.trans ((hsum w) ▸ hL w)
  let pack (w : Fin n → Bool) : σ × (Fin d → Fin (L + 1)) :=
    ⟨(enc w).pc, fun c => ⟨(enc w).reg c, Nat.lt_succ_of_le (hbound w c)⟩⟩
  let unpack (u : σ × (Fin d → Fin (L + 1))) : Config (Fin d) σ := ⟨u.1, fun c => (u.2 c).val⟩
  simpa [Fintype.card_prod, Fintype.card_pi_const] using
    Retrieval.exact_states pack (fun u => answer (unpack u)) correct

end RigorousNN.Autoregressive.Counter.Tape
