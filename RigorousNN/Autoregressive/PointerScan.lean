/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
module

public import RigorousNN.Autoregressive.PointerJump
public import Mathlib.Computability.DFA

/-!
# A shared softmax block for all finite-automaton prefixes

Alongside a binary pointer, each token stores the transition table accumulated
on a segment of its pointer path. One attention distribution fetches another
segment. A tokenwise ReLU circuit composes its table with the local one.
-/

@[expose] public section

namespace RigorousNN.Autoregressive.PointerScan

open PointerJump

/-- One vector channel for each pointer bit or entry of a transition table. -/
abbrev Channel (b : ℕ) (Q : Type*) := Fin b ⊕ (Q × Q)

@[ext] structure Registers (n b : ℕ) (Q : Type*) where
  pointer : Fin n → Fin b → ℝ
  table : Fin n → Q → Q → ℝ

def Registers.values {n b : ℕ} {Q : Type*} (x : Registers n b Q) (i : Fin n) :
    Channel b Q → ℝ :=
  Sum.elim (x.pointer i) (fun p => x.table i p.1 p.2)

/-- The binary coordinate selecting the requested state. -/
def indicator {Q : Type*} [DecidableEq Q] (x y : Q) : Fin 2 :=
  if x = y then 1 else 0

/-- Store one binary parent and a deterministic transition on all states. -/
noncomputable def pack {n b : ℕ} {Q : Type*} [DecidableEq Q] (hsize : n ≤ 2 ^ b)
    (f : Fin n → Fin n) (T : Fin n → Q → Q) : Registers n b Q where
  pointer := encode hsize f
  table i s t := (indicator (T i s) t).val

/-- The same vector-valued head reads both fields. Each output table entry
sums the ReLU conjunctions over all possible intermediate states. -/
noncomputable def block {n b : ℕ} {Q : Type*} [Fintype Q] (x : Registers n b Q)
    (err : Fin n → Channel b Q → ℝ) : Registers n b Q :=
  let y := route x.pointer x.values err
  ⟨fun i k => y i (.inl k), fun i s t =>
    ∑ m, max (y i (.inr (s,m)) + x.table i m t - 1) 0⟩

/-- ReLU multiplication of two deterministic, one-hot transition tables. -/
theorem table_compose {Q : Type*} [Fintype Q] [DecidableEq Q]
    (left right : Q → Q) (s t : Q) :
    (∑ m, max (((indicator (left s) m).val : ℝ) + (indicator (right m) t).val - 1) 0) =
      (indicator (right (left s)) t).val := by
  rw [Finset.sum_eq_single (left s)]
  · by_cases h : right (left s) = t <;> simp [indicator, h]
  · intro m _ hm
    by_cases h : right m = t <;> simp [indicator, Ne.symm hm, h]
  · simp

/-- A single tied block doubles a pointer segment and composes its transition
tables in their path order. -/
theorem block_doubles {n b : ℕ} {Q : Type*} [Fintype Q] [DecidableEq Q]
    (hsize : n ≤ 2 ^ b) (f : Fin n → Fin n) (T : Fin n → Q → Q)
    (err : Fin n → Channel b Q → ℝ) (herr : ∀ i c, |err i c| ≤ 1 / 12) :
    block (pack hsize f T) err = pack hsize (f ∘ f) (fun i => T i ∘ T (f i)) := by
  let bits (i : Fin n) : Channel b Q → Fin 2 :=
    Sum.elim (digits hsize (f i)) (fun p => indicator (T i p.1) p.2)
  have hv : (pack hsize f T).values = fun i c => ((bits i c).val : ℝ) := by
    funext i c
    cases c <;> rfl
  have hr := route_exact hsize f bits err herr
  apply Registers.ext
  · change (fun i k => route (encode hsize f) _ err i (.inl k)) = _
    rw [hv, hr]
    rfl
  · change (fun i s t => ∑ m, max (route (encode hsize f) _ err i (.inr (s,m)) +
        ((indicator (T i m) t).val : ℝ) - 1) 0) = _
    rw [hv, hr]
    funext i s t
    exact table_compose (T (f i)) (T i) s t

/-- Path transitions are composed from the far end towards the current site. -/
def pathTransition {ι Q : Type*} (f : ι → ι) (T : ι → Q → Q) : ℕ → ι → Q → Q
  | 0 => fun _ => id
  | m + 1 => fun i => T i ∘ pathTransition f T m (f i)

theorem pathTransition_add {ι Q : Type*} (f : ι → ι) (T : ι → Q → Q) (m l : ℕ)
    (i : ι) : pathTransition f T (m + l) i =
      pathTransition f T m i ∘ pathTransition f T l (f^[m] i) := by
  induction m generalizing i with
  | zero => simp [pathTransition]
  | succ m ih =>
    simp only [Nat.succ_add, pathTransition, ih, Function.iterate_succ_apply, Function.comp_assoc]

noncomputable def run {n b : ℕ} {Q : Type*} [Fintype Q] (x : Registers n b Q)
    (err : ℕ → Fin n → Channel b Q → ℝ) : ℕ → Registers n b Q
  | 0 => x
  | r + 1 => block (run x err r) (err r)

/-- Exact transition table on a 2^r-hop path, for every initial state and
every site simultaneously. All layers share their parameters. -/
theorem run_paths {n b : ℕ} {Q : Type*} [Fintype Q] [DecidableEq Q] (hsize : n ≤ 2 ^ b)
    (f : Fin n → Fin n) (T : Fin n → Q → Q) (err : ℕ → Fin n → Channel b Q → ℝ)
    (herr : ∀ l i c, |err l i c| ≤ 1 / 12) (r : ℕ) :
    run (pack hsize f T) err r = pack hsize (f^[2^r]) (pathTransition f T (2^r)) := by
  induction r with
  | zero => simp [run, pathTransition]
  | succ r ih =>
    rw [run, ih, block_doubles hsize _ _ _ (herr r), pow_succ, Nat.mul_two, Function.iterate_add]
    congr 1
    funext i
    exact (pathTransition_add _ _ _ _ i).symm

/-- Zero is a permanent sentinel; token i+1 points to i. -/
def previous {n : ℕ} (i : Fin (n + 1)) : Fin (n + 1) :=
  ⟨i.val - 1, (Nat.sub_le ..).trans_lt i.isLt⟩

/-- The sentinel carries the identity and every other site carries the input
letter's transition. -/
def wordTables {α Q : Type*} (M : DFA α Q) (w : List α) :
    Fin (w.length + 1) → Q → Q :=
  Fin.cases id (fun j q => M.step q w[j.val])

private theorem previous_zero {n : ℕ} : previous (0 : Fin (n+1)) = 0 := rfl

private theorem previous_succ {n : ℕ} (i : Fin n) : previous i.succ = i.castSucc :=
  Fin.ext (by simp [previous])

/-- Once a path spans the entire prefix, its transition is precisely the
sequential automaton's transition on the prefix, from any start state. -/
theorem pathTransition_prefix {α Q : Type*} (M : DFA α Q) (w : List α)
    (m : ℕ) (i : Fin (w.length + 1)) (hi : i.val ≤ m) (q : Q) :
    pathTransition previous (wordTables M w) m i q = M.evalFrom q (w.take i.val) := by
  induction m generalizing i with
  | zero =>
    obtain rfl : i = 0 := Fin.ext (show i.val = 0 by omega)
    simp [pathTransition]
  | succ m ih =>
    refine Fin.cases ?_ (fun j hj => ?_) i hi
    · intro _
      simp only [pathTransition, Function.comp_apply, previous_zero, wordTables, Fin.cases_zero,
        id_eq, Fin.val_zero, List.take_zero]
      simpa using ih 0 (by simp)
    · simp only [pathTransition, Function.comp_apply, previous_succ, wordTables, Fin.cases_succ,
        Fin.val_succ]
      rw [List.take_succ_eq_append_getElem j.isLt, DFA.evalFrom_append_singleton]
      have hle : j.castSucc.val ≤ m := by simpa using hj
      exact congrArg (fun z => M.step z w[j.val]) (ih j.castSucc hle)

/-- A single bidirectional softmax layer repeated ceil(log2 n) times returns
the DFA state at every prefix and for every initial state. There are n+1 tokens
including the sentinel, and one shared q-by-q table at each token. -/
theorem all_dfa_prefixes {α Q : Type*} [Fintype Q] [DecidableEq Q] (M : DFA α Q) (w : List α)
    (err : ℕ → Fin (w.length + 1) → Channel (Nat.clog 2 (w.length + 1)) Q → ℝ)
    (herr : ∀ r i c, |err r i c| ≤ 1 / 12) (i : Fin (w.length + 1)) (q t : Q) :
    (run (pack (Nat.le_pow_clog (by decide : 1 < 2) _) previous (wordTables M w)) err
      (Nat.clog 2 w.length)).table i q t =
      if M.evalFrom q (w.take i.val) = t then 1 else 0 := by
  rw [run_paths _ _ _ _ herr]
  have hi : i.val ≤ 2 ^ Nat.clog 2 w.length :=
    (Nat.le_of_lt_succ i.isLt).trans (Nat.le_pow_clog (by decide) _)
  simp only [pack, pathTransition_prefix M w _ i hi q, indicator]
  split <;> simp

end RigorousNN.Autoregressive.PointerScan
