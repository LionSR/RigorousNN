/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
module

public import RigorousNN.Autoregressive.CausalPrefixScan
public import RigorousNN.Autoregressive.PointerStencil

/-!
# Executable integer implementation of the shared causal DFA block

Each routed transition bit is computed from at most three table entries by
the quantized kernel. Synchronous snapshots materialize the old tables before
the next round. All resulting tables equal the dense real attention tables.
-/

@[expose] public section

namespace RigorousNN.Autoregressive.IntegerPrefixScan

open PointerScan

@[ext] structure State (n : ℕ) (Q : Type*) where
  address : (i : Fin n) → Fin (i.val + 1)
  table : Fin n → Q → Q → Fin 2

def pack {n : ℕ} {Q : Type*} [DecidableEq Q] (stride : ℕ) (T : Fin n → Q → Q) :
    State n Q where
  address i := ⟨i.val-stride, by omega⟩
  table i q t := indicator (T i q) t

/-- Every operation is finite integer arithmetic. The sums below implement
the q³ conjunction gates of the dense block. -/
def block {n : ℕ} {Q : Type*} [Fintype Q] (x : State n Q) : State n Q :=
  let read (i : Fin n) (q t : Q) :=
    PointerStencil.readBit (x.address i) (fun j => x.table (CausalPrefixScan.visible i j) q t)
  ⟨fun i => ⟨2*(x.address i).val-i.val, by have := (x.address i).isLt; omega⟩,
    fun i q t => if ∑ m, ((read i q m).val + (x.table i m t).val - 1) = 1 then 1 else 0⟩

private theorem compose {Q : Type*} [Fintype Q] [DecidableEq Q] (l r : Q → Q) (s t : Q) :
    (∑ m, ((indicator (l s) m).val + (indicator (r m) t).val - 1)) =
      (indicator (r (l s)) t).val := by
  rw [Finset.sum_eq_single (l s)]
  · by_cases h : r (l s) = t <;> simp [indicator,h]
  · intro m _ hm
    by_cases h : r m = t <;> simp [indicator,Ne.symm hm,h]
  · simp

theorem block_doubles {n : ℕ} {Q : Type*} [Fintype Q] [DecidableEq Q] (s : ℕ)
    (T : Fin n → Q → Q) : block (pack s T) =
      pack (2*s) (fun i => T i ∘ T (CausalPrefixScan.earlier s i)) := by
  apply State.ext
  · funext i
    apply Fin.ext
    change 2*(i.val-s)-i.val = i.val-2*s
    omega
  · funext i q t
    simp only [block, pack, PointerStencil.readBit_exact]
    change (if ∑ m, _ = 1 then (1 : Fin 2) else 0) = indicator _ _
    rw [compose]
    by_cases h : T i (T (CausalPrefixScan.earlier s i) q) = t <;>
      simp [CausalPrefixScan.earlier] at h <;> simp [indicator, h,
        CausalPrefixScan.earlier, CausalPrefixScan.visible]

def run {n : ℕ} {Q : Type*} [Fintype Q] (x : State n Q) : ℕ → State n Q
  | 0 => x
  | r+1 => block (run x r)

theorem run_segments {n : ℕ} {Q : Type*} [Fintype Q] [DecidableEq Q] (T : Fin (n + 1) → Q → Q)
    (r : ℕ) : run (pack 1 T) r = pack (2^r) (pathTransition previous T (2^r)) := by
  induction r with
  | zero => simp [run, pathTransition]
  | succ r ih =>
    rw [run, ih, block_doubles, pow_succ', Nat.two_mul]
    congr 1
    funext i
    rw [CausalPrefixScan.earlier_eq_iterate, pathTransition_add]

/-- Equality to the actual real-valued causal softmax circuit at every layer,
including the full allowed perturbation family in the dense circuit. -/
theorem matches_dense {n : ℕ} {Q : Type*} [Fintype Q] [DecidableEq Q]
    (T : Fin (n + 1) → Q → Q) (err : ℕ → Fin (n + 1) → Q → Q → ℝ)
    (herr : ∀ r i q t, |err r i q t| ≤ 1 / 12) (r : ℕ) (i : Fin (n + 1)) (q t : Q) :
    (((run (pack 1 T) r).table i q t).val : ℝ) =
      (CausalPrefixScan.run (CausalPrefixScan.pack 1 T) err r).table i q t := by
  rw [run_segments, CausalPrefixScan.run_segments _ _ herr]
  rfl

/-- Eager arrays, including an integer address per token. -/
structure PackedState (n q : ℕ) where
  address : Vector ℕ n
  inRange : ∀ i : Fin n, address[i.val] ≤ i.val
  table : Vector (Vector (Vector (Fin 2) q) q) n

def PackedState.get {n q : ℕ} (x : PackedState n q) (i : Fin n) (s t : Fin q) : Fin 2 :=
  x.table[i.val][s.val][t.val]

def PackedState.toState {n q : ℕ} (x : PackedState n q) : State n (Fin q) :=
  ⟨fun i => ⟨x.address[i.val], Nat.lt_succ_of_le (x.inRange i)⟩, x.get⟩

def materialize {n q : ℕ} (x : State n (Fin q)) : PackedState n q where
  address := Vector.ofFn fun i => (x.address i).val
  inRange i := by simpa using Nat.le_of_lt_succ (x.address i).isLt
  table := Vector.ofFn fun i => Vector.ofFn fun s => Vector.ofFn (x.table i s)

theorem materialize_exact {n q : ℕ} (x : State n (Fin q)) : (materialize x).toState = x := by
  apply State.ext
  · funext i
    apply Fin.ext
    simp [PackedState.toState,materialize]
  · funext i s t
    simp [PackedState.toState,PackedState.get,materialize]

/-- One materialized previous table per site. Each new table reads only the
target and its two possible immediate neighbors for each routed coordinate. -/
def runArray {n q : ℕ} (x : State n (Fin q)) : ℕ → PackedState n q
  | 0 => materialize x
  | r+1 => materialize (block (runArray x r).toState)

theorem runArray_eq {n q : ℕ} (x : State n (Fin q)) (r : ℕ) :
    (runArray x r).toState = run x r := by
  induction r with
  | zero => exact materialize_exact x
  | succ r ih => simp only [runArray, materialize_exact, ih, run]

/-- Executable simultaneous simulation from a native input array of letter
transition tables, with the sentinel stored at zero. -/
def runWord {n q : ℕ} (letters : Vector (Fin q → Fin q) n) : PackedState (n + 1) q :=
  let actions : Fin (n + 1) → Fin q → Fin q := Fin.cases id (fun i => letters[i.val])
  runArray (pack 1 actions) (Nat.clog 2 n)

/-- On inputs embedded by a DFA's letter transitions, every table in the
array implementation is the corresponding ordinary sequential prefix result. -/
theorem runWord_all_prefixes {α : Type*} {q : ℕ} (M : DFA α (Fin q)) (w : List α)
    (i : Fin (w.length + 1)) (s t : Fin q) :
    (runWord (Vector.ofFn (fun j : Fin w.length => fun z => M.step z w[j.val]))).get i s t =
      if M.evalFrom s (w.take i.val) = t then 1 else 0 := by
  unfold runWord
  change (runArray _ _).toState.table i s t = _
  rw [runArray_eq, run_segments]
  simp only [Vector.getElem_ofFn, pack]
  change indicator (pathTransition previous (wordTables M w) _ i s) t = _
  have hi := (Nat.le_of_lt_succ i.isLt).trans (Nat.le_pow_clog (by decide : 1 < 2) w.length)
  rw [pathTransition_prefix M w _ i hi s]
  rfl

end RigorousNN.Autoregressive.IntegerPrefixScan
