/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
module

public import RigorousNN.Autoregressive.HardAttentionMachine
public import Mathlib.Computability.TuringMachine.ToPartrec
public import Mathlib.Computability.Halting
public import Mathlib.Data.Fintype.EquivFin

/-!
# From partial recursive functions to finite hard-attention programs

A finite controller is compiled once from the finite support of a machine. The input
word changes with the input; the program, alphabet, two attention heads, and control
width stay fixed. The computation is partial, with divergence represented by `Part`.
-/

@[expose] public section

namespace RigorousNN.Autoregressive.AttentionMachine

open Turing StateTransition

universe u

/-- A finite program for the recurrent decoder. Label numbers run from zero to
`labels - 1`, with the initial label supplied explicitly. -/
structure Program (Γ : Type*) where
  labels : ℕ
  initial : Fin labels
  table : ControlTable Γ (Fin labels)

/-- The partial word function obtained by running the decoder to completion. -/
def Program.eval {Γ : Type*} [DecidableEq Γ] [Inhabited Γ] (program : Program Γ)
    (input : List Γ) : Part (ListBlank Γ) :=
  letI : Inhabited (Fin program.labels) := ⟨program.initial⟩
  (StateTransition.eval (step hardRead (controlRead program.table)) (init input)).map
    (output hardRead)

/-- Discard inaccessible labels before constructing the finite dictionary.
The original TM0 label type may be infinite. -/
theorem supported_machine_program {Γ Λ : Type u} [Finite Γ] [DecidableEq Γ]
    [Inhabited Γ] [Inhabited Λ] (M : TM0.Machine Γ Λ) (s : Finset Λ)
    (hs : TM0.Supports M s) :
    ∃ program : Program Γ, ∀ word, program.eval word = TM0.eval M word := by
  classical
  let := Fintype.ofFinite Γ
  let e := s.equivFin
  let start : Fin s.card := e ⟨default, hs.1⟩
  let : Inhabited (Fin s.card) := ⟨start⟩
  let label (q : Fin s.card) := (e.symm q).val
  let number (q : Λ) : Fin s.card := if h : q ∈ s then e ⟨q, h⟩ else start
  have inv (q : Λ) (hq : q ∈ s) : label (number q) = q := by simp [number, hq, label]
  let small : TM0.Machine Γ (Fin s.card) := fun q a =>
    (M (label q) a).map fun (q', stmt) => (number q', stmt)
  let expand (c : TM0.Cfg Γ (Fin s.card)) : TM0.Cfg Γ Λ := ⟨label c.q, c.Tape⟩
  have commute (c : TM0.Cfg Γ (Fin s.card)) :
      (TM0.step small c).map expand = TM0.step M (expand c) := by
    simp only [TM0.step, expand, small]
    cases hm : M (label c.q) c.Tape.head with
    | none => rfl
    | some p =>
      rcases p with ⟨q, stmt⟩
      have hq := hs.2 hm (e.symm c.q).property
      simp [inv q hq]
  have sim : StateTransition.Respects (TM0.step small) (TM0.step M) (fun a b => expand a = b) := by
    apply StateTransition.fun_respects.mpr
    intro c
    have he := commute c
    cases ht : TM0.step small c with
    | none => simp [FRespects, ← he, ht]
    | some t => exact .single (by simp [← he, ht])
  refine ⟨⟨s.card, start, compile small⟩, fun word => ?_⟩
  change (StateTransition.eval (step hardRead (controlRead (compile small))) (init word)).map
    (output hardRead) = _
  rw [controlRead_compile, hardAttention_eval_eq]
  have hini : expand (TM0.init word) = TM0.init word := by
    change TM0.Cfg.mk (label start) _ = _
    simp [label, start, TM0.init]
  have he := tr_eval' (TM0.step small) (TM0.step M) expand sim (TM0.init word)
  rw [hini] at he
  unfold TM0.eval
  rw [he, Part.map_eq_map, Part.map_map]
  rfl

/-! ### Codes for partial recursive functions -/

open PartrecToTM2

/-- One input or output symbol of the compiled partial-recursive interpreter.
The boolean marks the stack bottom. The four optional symbols form one column
of the four binary-encoded stacks. -/
abbrev CodeAlphabet := TM2to1.Γ' K' (fun _ => Γ')

/-- The code interpreter has four stack tracks. -/
instance codeStackFintype : Fintype K' :=
  ⟨{.main, .rev, .aux, .stack}, fun k => by cases k <;> simp⟩

instance codeAlphabetDecidableEq : DecidableEq CodeAlphabet := by
  unfold CodeAlphabet TM2to1.Γ'
  infer_instance

/-- The fixed input/output encoding of lists of naturals used in mathlib's compiler. -/
def codeWord (v : List ℕ) : List CodeAlphabet :=
  TM2to1.trInit (Γ := fun _ => Γ') K'.main (trList v)

private theorem trCfg_same_tape {K : Type*} {Γ : K → Type*} {Λ σ : Type*}
    {a b : TM2.Cfg Γ Λ σ} {x y : TM1.Cfg (TM2to1.Γ' K Γ) (TM2to1.Λ' K Γ Λ σ) σ}
    (hx : TM2to1.TrCfg a x) (hy : TM2to1.TrCfg b y) (hs : a.stk = b.stk) :
    x.Tape = y.Tape := by
  cases hx with
  | mk L hL =>
    cases hy with
    | mk R hR =>
      suffices h : L = R by cases h; rfl
      apply ListBlank.ext
      intro i
      funext k
      rw [← proj_map_nth, ← proj_map_nth, hL, hR]
      have hk := congrFun hs k
      dsimp only at hk
      rw [hk]

private theorem codeInit_eq (c : ToPartrec.Code) (v : List ℕ) :
    letI : Inhabited Λ' := ⟨trNormal c Cont'.halt⟩
    TM2.init K'.main (trList v) = PartrecToTM2.init c v := by
  let : Inhabited Λ' := ⟨trNormal c Cont'.halt⟩
  unfold TM2.init PartrecToTM2.init
  congr 1
  funext k
  cases k <;> simp [K'.elim, Function.update]

set_option backward.isDefEq.respectTransparency false in
private theorem code_eval (c : ToPartrec.Code) (v : List ℕ) :
    letI : Inhabited Λ' := ⟨trNormal c Cont'.halt⟩
    TM1.eval (TM2to1.tr tr) (codeWord v) =
      (c.eval v).map (fun w => ListBlank.mk (codeWord w)) := by
  let : Inhabited Λ' := ⟨trNormal c Cont'.halt⟩
  have ini (w : List ℕ) :
      TM2to1.TrCfg (PartrecToTM2.init c w)
        (TM1.init (codeWord w) : TM1.Cfg _ _ (Option Γ')) := by
    rw [← codeInit_eq]
    exact TM2to1.trCfg_init _ _
  have res := TM2to1.tr_respects tr
  have out {w : List ℕ} {b : TM1.Cfg _ _ (Option Γ')} (hb : TM2to1.TrCfg (halt w) b) :
      b.Tape.right₀ = ListBlank.mk (codeWord w) := by
    have he := trCfg_same_tape hb (ini w) rfl
    rw [he]
    exact Tape.mk'_right₀ _ _
  apply Part.ext
  intro l
  change l ∈ Part.map _ _ ↔ l ∈ Part.map _ _
  rw [Part.mem_map_iff, Part.mem_map_iff]
  constructor
  · rintro ⟨b, hb, rfl⟩
    obtain ⟨a, hab, ha⟩ := tr_eval_rev res (ini v) hb
    rw [PartrecToTM2.tr_eval, Part.map_eq_map, Part.mem_map_iff] at ha
    obtain ⟨w, hw, rfl⟩ := ha
    exact ⟨w, hw, (out hab).symm⟩
  · rintro ⟨w, hw, rfl⟩
    have ha : halt w ∈ StateTransition.eval (TM2.step tr) (PartrecToTM2.init c v) := by
      rw [PartrecToTM2.tr_eval, Part.map_eq_map, Part.mem_map_iff]
      exact ⟨w, hw, rfl⟩
    obtain ⟨b, hab, hb⟩ := StateTransition.tr_eval res (ini v) ha
    exact ⟨b, hb, out hab⟩

/-- One finite dictionary compiles a code of the partial-recursive basis on all inputs. -/
theorem code_has_program (c : ToPartrec.Code) :
    ∃ prog : Program CodeAlphabet, ∀ v : List ℕ,
      prog.eval (codeWord v) = (c.eval v).map (fun w => ListBlank.mk (codeWord w)) := by
  let : Inhabited Λ' := ⟨trNormal c Cont'.halt⟩
  let M₁ := TM2to1.tr tr
  have hs := TM1to0.tr_supports M₁ (TM2to1.tr_supports tr (PartrecToTM2.tr_supports c .halt))
  obtain ⟨prog, hprog⟩ := supported_machine_program (TM1to0.tr M₁) _ hs
  refine ⟨prog, fun v => ?_⟩
  rw [hprog, TM1to0.tr_eval]
  exact code_eval c v

/-- Every partial recursive numerical function has a fixed finite hard-attention
program. Successful executions return its encoded value; divergent inputs diverge. -/
theorem partrec_has_hardAttention_program {n : ℕ} {f : List.Vector ℕ n →. ℕ}
    (hf : Nat.Partrec' f) :
    ∃ prog : Program CodeAlphabet, ∀ v : List.Vector ℕ n,
      prog.eval (codeWord v.val) = (f v).map (fun y => ListBlank.mk (codeWord [y])) := by
  obtain ⟨c, hc⟩ := ToPartrec.Code.exists_code hf
  obtain ⟨prog, hp⟩ := code_has_program c
  refine ⟨prog, fun v => ?_⟩
  rw [hp, hc, Part.map_eq_map, Part.map_map]
  rfl

/-! ### Reading the binary output as an ordinary natural number -/

/-- Parse little-endian binary digits and list separators. -/
def parseDigits : List Γ' → List ℕ
  | [] => []
  | .cons :: tail => 0 :: parseDigits tail
  | .bit0 :: tail => (parseDigits tail).modifyHead (fun n => n + n)
  | .bit1 :: tail => (parseDigits tail).modifyHead (fun n => n + n + 1)
  | .consₗ :: tail => parseDigits tail

private theorem parse_pos (p : PosNum) (tail : List Γ') (w : List ℕ)
    (hw : parseDigits tail = 0 :: w) : parseDigits (trPosNum p ++ tail) = (p : ℕ) :: w := by
  induction p with
  | one => simp [trPosNum, parseDigits, hw]
  | bit0 p ih => simp [trPosNum, parseDigits, ih, PosNum.cast_bit0]
  | bit1 p ih => simp [trPosNum, parseDigits, ih, PosNum.cast_bit1]

private theorem parse_num (n : Num) (tail : List Γ') (w : List ℕ)
    (hw : parseDigits tail = 0 :: w) : parseDigits (trNum n ++ tail) = (n : ℕ) :: w := by
  cases n with
  | zero => simpa [trNum] using hw
  | pos p => exact parse_pos p tail w hw

theorem parseDigits_trList (v : List ℕ) : parseDigits (trList v) = v := by
  induction v with
  | nil => rfl
  | cons n ns ih =>
    simpa [trList, trNat] using parse_num (n : Num) (Γ'.cons :: trList ns) ns
      (by simp [parseDigits, ih])

/-- Read the optional symbol on the main stack track. -/
def mainSymbol (a : CodeAlphabet) : Option Γ' := a.2 .main

set_option backward.isDefEq.respectTransparency false in
private theorem mainSymbols_trInit (xs : List Γ') :
    (TM2to1.trInit (Γ := fun _ => Γ') .main xs).filterMap mainSymbol = xs.reverse := by
  unfold TM2to1.trInit
  cases xs.reverse with
  | nil => rfl
  | cons x tail =>
    change x :: (tail.map (fun a => (false, Function.update (fun _ => none) K'.main (some a)) :
      Γ' → CodeAlphabet)).filterMap mainSymbol = x :: tail
    rw [List.filterMap_map]
    change x :: tail.filterMap some = x :: tail
    simp

/-- The trailing blanks of a TM0 output word carry no symbol on the main track. -/
def decodeWord (tape : ListBlank CodeAlphabet) : List ℕ :=
  let raw : List Γ' := Quotient.liftOn' tape (List.filterMap mainSymbol) (by
    intro l r h
    have ext {a b : List CodeAlphabet} (hab : BlankExtends a b) :
        a.filterMap mainSymbol = b.filterMap mainSymbol := by
      obtain ⟨n, rfl⟩ := hab
      simp only [List.filterMap_append, List.filterMap_replicate]
      change _ = _ ++ []
      simp
    exact h.elim ext (fun he => (ext he).symm))
  parseDigits raw.reverse

/-- The binary encoding is faithful after quotienting output lists by trailing blanks. -/
theorem decodeWord_codeWord (v : List ℕ) :
    decodeWord (ListBlank.mk (codeWord v)) = v := by
  change parseDigits ((TM2to1.trInit (Γ := fun _ => Γ') .main (trList v)).filterMap
    mainSymbol).reverse = v
  rw [mainSymbols_trInit, List.reverse_reverse, parseDigits_trList]

/-- With this fixed, effective output parser, the decoder realizes the given partial
recursive function as an equality in `Part ℕ` on every input. -/
theorem partrec_numerical_simulation {n : ℕ} {f : List.Vector ℕ n →. ℕ}
    (hf : Nat.Partrec' f) :
    ∃ prog : Program CodeAlphabet, ∀ v : List.Vector ℕ n,
      (prog.eval (codeWord v.val)).map (fun tape => (decodeWord tape).headI) = f v := by
  obtain ⟨prog, h⟩ := partrec_has_hardAttention_program hf
  refine ⟨prog, fun v => ?_⟩
  rw [h, Part.map_map]
  apply Part.map_id'
  intro y
  simp [decodeWord_codeWord]

/-- One finite hard-attention interpreter accepts the code of an arbitrary program
and its input as data. Its attention parameters and dictionary are fixed globally. -/
theorem hardAttention_universal_interpreter :
    ∃ prog : Program CodeAlphabet, ∀ (c : Nat.Partrec.Code) (x : ℕ),
      (prog.eval (codeWord [Encodable.encode c, x])).map (fun tape => (decodeWord tape).headI) =
        c.eval x := by
  let U := fun i x : ℕ => (Denumerable.ofNat Nat.Partrec.Code i).eval x
  have hU : Partrec₂ U :=
    Nat.Partrec.Code.eval_part.comp ((Computable.ofNat _).comp Computable.fst) Computable.snd
  obtain ⟨prog, hp⟩ := partrec_numerical_simulation (Nat.Partrec'.part_iff₂.mpr hU)
  refine ⟨prog, fun c x => ?_⟩
  let v : List.Vector ℕ 2 := List.Vector.cons (Encodable.encode c) (List.Vector.cons x .nil)
  have h := hp v
  change (prog.eval (codeWord [Encodable.encode c, x])).map (fun tape => (decodeWord tape).headI) =
    (Denumerable.ofNat Nat.Partrec.Code (Encodable.encode c)).eval x at h
  simpa only [Denumerable.ofNat_encode] using h

/-- Architecture-independent endpoint: a finite, explicitly initialized mathlib TM0
computes the universal interpreter under the same input and output encoding. Any
simulator of finite TM0 partial word functions can use this machine directly. -/
theorem universal_finite_TM0 :
    ∃ (k : ℕ) (start : Fin k) (M : Fin k → CodeAlphabet → Option (Fin k × TM0.Stmt CodeAlphabet)),
      letI : Inhabited (Fin k) := ⟨start⟩
      ∀ (c : Nat.Partrec.Code) (x : ℕ), (TM0.eval M (codeWord [Encodable.encode c, x])).map
        (fun t => (decodeWord t).headI) = c.eval x := by
  obtain ⟨prog, hu⟩ := hardAttention_universal_interpreter
  let : Inhabited (Fin prog.labels) := ⟨prog.initial⟩
  refine ⟨prog.labels, prog.initial, controlRead prog.table, fun c x => ?_⟩
  rw [← hardAttention_eval_eq]
  exact hu c x

/-- There is a single finite decoder whose halting set on encoded programs is
recursively enumerable and undecidable, even with the numeric argument fixed. -/
theorem hardAttention_undecidable_halting :
    ∃ prog : Program CodeAlphabet, ∀ x : ℕ,
      let domain := fun c : Nat.Partrec.Code => (prog.eval (codeWord [Encodable.encode c, x])).Dom
      REPred domain ∧ ¬ ComputablePred domain := by
  obtain ⟨prog, hu⟩ := hardAttention_universal_interpreter
  refine ⟨prog, fun x => ?_⟩
  have hdom (c : Nat.Partrec.Code) :
      (prog.eval (codeWord [Encodable.encode c, x])).Dom = (c.eval x).Dom :=
    congrArg Part.Dom (hu c x)
  simpa only [hdom] using
    And.intro (ComputablePred.halting_problem_re x) (ComputablePred.halting_problem x)

end RigorousNN.Autoregressive.AttentionMachine
