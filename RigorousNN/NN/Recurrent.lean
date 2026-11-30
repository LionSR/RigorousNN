/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
import RigorousNN.NN.Activation

/-!
# Recurrent cells and sequence scan

Recurrent primitives in the style of `torch.nn.RNNCell`, `torch.nn.GRUCell`,
`torch.nn.LSTMCell`, and `flax.linen.scan`. These cells are used directly as the native
`SeqLayer.recurrent` constructor of `RigorousNN.NN.SeqLayer`.

## Main definitions

* `scanCarry`, `scan` — generic left-to-right recurrence over a finite sequence.
* `bidirectional` — forward and backward scans concatenated at every step.
* `RecurrentCell` — inductive family of standard recurrent cells (`rnn`, `gru`, `lstm`)
  with exact parameter counts (`RecurrentCell.numParams`), state types (`State`), single-step
  transitions (`step`), and hidden readouts (`output`).

## Main results

* `scan_causal` — **universal causality**: every scan output at step `t` depends only on
  inputs at steps `≤ t`.
* `scanCarry_invariant` — generic inductive invariant preservation along any scan.
* `continuous_scan` — continuity of `scan` whenever the step map is continuous.
* `RecurrentCell.abs_rnn_step_lt_one` — RNN hidden states stay strictly in `(-1, 1)`.
* `RecurrentCell.abs_gru_step_le_one`, `RecurrentCell.abs_gru_unroll_le_one` — GRU gates lie
  in `(0, 1)` and preserve the invariant `|h_t| ≤ 1` for every horizon.
* `RecurrentCell.abs_lstm_hidden_lt_one`, `RecurrentCell.abs_lstm_cell_carry_le` — LSTM
  hidden states stay strictly in `(-1, 1)` while cell states grow at most linearly
  `|c_k j| ≤ |c₀ j| + k`.
-/

open scoped BigOperators

namespace RigorousNN
namespace NN

/-! ## Elementary activation bounds -/

lemma sigmoid_mem_Ioo (t : ℝ) : 0 < Real.sigmoid t ∧ Real.sigmoid t < 1 :=
  ⟨Real.sigmoid_pos t, Real.sigmoid_lt_one t⟩

lemma abs_tanh_lt_one (t : ℝ) : |Real.tanh t| < 1 := by
  rw [tanh_eq_sigmoid, abs_lt]
  have ⟨h0, h1⟩ := sigmoid_mem_Ioo (2 * t)
  constructor <;> linarith

/-! ## Generic scan and bidirectional combinators -/

/-- Carried state after processing the first `k` tokens of `xs`. -/
def scanCarry {S X Y : Type*} (step : S → X → S × Y) (s₀ : S) {T : ℕ} (xs : Fin T → X) :
    (k : ℕ) → k ≤ T → S
  | 0, _ => s₀
  | k + 1, hk => (step (scanCarry step s₀ xs k (Nat.le_of_succ_le hk)) (xs ⟨k, hk⟩)).1

/-- Left-to-right sequence scan (`jax.lax.scan`, `flax.linen.scan`): returns the final
carry state and the sequence of step outputs. -/
def scan {S X Y : Type*} (step : S → X → S × Y) (s₀ : S) {T : ℕ} (xs : Fin T → X) :
    S × (Fin T → Y) :=
  (scanCarry step s₀ xs T le_rfl,
    fun t => (step (scanCarry step s₀ xs t.1 (Nat.le_of_lt t.2)) (xs t)).2)

/-- The carry after `k` steps depends only on the tokens at indices `< k`. -/
lemma scanCarry_congr {S X Y : Type*} (step : S → X → S × Y) (s₀ : S) {T : ℕ}
    {xs xs' : Fin T → X} :
    ∀ (k : ℕ) (hk : k ≤ T), (∀ s : Fin T, s.1 < k → xs s = xs' s) →
      scanCarry step s₀ xs k hk = scanCarry step s₀ xs' k hk
  | 0, _, _ => rfl
  | k + 1, hk, hxs => by
    simp only [scanCarry]
    rw [scanCarry_congr step s₀ k (Nat.le_of_succ_le hk)
      (fun s hs => hxs s (Nat.lt_succ_of_lt hs))]
    rw [hxs ⟨k, hk⟩ (Nat.lt_succ_self k)]

/-- **Universal causality of scan.** The output at step `t` depends only on inputs at
positions `s ≤ t`. -/
theorem scan_causal {S X Y : Type*} (step : S → X → S × Y) (s₀ : S) {T : ℕ}
    {xs xs' : Fin T → X} (t : Fin T) (hxs : ∀ s ≤ t, xs s = xs' s) :
    (scan step s₀ xs).2 t = (scan step s₀ xs').2 t := by
  simp only [scan]
  rw [scanCarry_congr step s₀ t.1 (Nat.le_of_lt t.2)
    (fun s hs => hxs s (Fin.le_def.mpr (Nat.le_of_lt hs)))]
  rw [hxs t le_rfl]

/-- Any state invariant preserved by `step` holds at every step of `scanCarry`. -/
theorem scanCarry_invariant {S X Y : Type*} {step : S → X → S × Y} {P : S → Prop}
    {s₀ : S} (h₀ : P s₀) (hstep : ∀ s x, P s → P (step s x).1) {T : ℕ} (xs : Fin T → X) :
    ∀ (k : ℕ) (hk : k ≤ T), P (scanCarry step s₀ xs k hk)
  | 0, _ => h₀
  | k + 1, hk => hstep _ _ (scanCarry_invariant h₀ hstep xs k (Nat.le_of_succ_le hk))

lemma continuous_scanCarry {S X Y : Type*} [TopologicalSpace S] [TopologicalSpace X]
    [TopologicalSpace Y] {step : S → X → S × Y} (hstep : Continuous (Function.uncurry step))
    {T : ℕ} :
    ∀ (k : ℕ) (hk : k ≤ T),
      Continuous (fun p : S × (Fin T → X) => scanCarry step p.1 p.2 k hk)
  | 0, _ => continuous_fst
  | k + 1, hk =>
    continuous_fst.comp (hstep.comp ((continuous_scanCarry hstep k (Nat.le_of_succ_le hk)).prodMk
      ((continuous_apply (⟨k, hk⟩ : Fin T)).comp continuous_snd)))

/-- If `step` is jointly continuous, then `scan step` is jointly continuous in initial state
and input sequence. -/
theorem continuous_scan {S X Y : Type*} [TopologicalSpace S] [TopologicalSpace X]
    [TopologicalSpace Y] {step : S → X → S × Y} (hstep : Continuous (Function.uncurry step))
    {T : ℕ} :
    Continuous (fun p : S × (Fin T → X) => scan step p.1 p.2) := by
  refine (continuous_scanCarry hstep T le_rfl).prodMk (continuous_pi fun t => ?_)
  exact continuous_snd.comp (hstep.comp
    ((continuous_scanCarry hstep t.1 (Nat.le_of_lt t.2)).prodMk
      ((continuous_apply t).comp continuous_snd)))

/-- Bidirectional recurrent layer (`torch.nn.RNN(bidirectional=True)`,
`flax.linen.Bidirectional`): concatenates forward and reversed-backward scan outputs at
every token position. -/
def bidirectional {S₁ S₂ X : Type*} {y₁ y₂ T : ℕ}
    (stepF : S₁ → X → S₁ × (Fin y₁ → ℝ)) (sF₀ : S₁)
    (stepB : S₂ → X → S₂ × (Fin y₂ → ℝ)) (sB₀ : S₂) (xs : Fin T → X) :
    Fin T → Fin (y₁ + y₂) → ℝ :=
  let fwd := (scan stepF sF₀ xs).2
  let bwd := (scan stepB sB₀ (fun t => xs t.rev)).2
  fun t => Fin.append (fwd t) (bwd t.rev)

/-! ## Standard recurrent cells (RNN, GRU, LSTM) -/

/-- Native recurrent cell family (`torch.nn.RNNCell`, `GRUCell`, `LSTMCell`;
`flax.nnx.SimpleCell`, `GRUCell`, `LSTMCell`). -/
inductive RecurrentCell (d h : ℕ) : Type
  /-- Simple Elman tanh RNN cell: `h' = tanh(W_ih x + W_hh h + b)`. -/
  | rnn (Wih : Fin h → Fin d → ℝ) (Whh : Fin h → Fin h → ℝ) (bias : Fin h → ℝ)
  /-- Gated recurrent unit (GRU) cell with update (`z`), reset (`r`), and candidate (`n`). -/
  | gru
      (WzX : Fin h → Fin d → ℝ) (WzH : Fin h → Fin h → ℝ) (bz : Fin h → ℝ)
      (WrX : Fin h → Fin d → ℝ) (WrH : Fin h → Fin h → ℝ) (br : Fin h → ℝ)
      (WnX : Fin h → Fin d → ℝ) (WnH : Fin h → Fin h → ℝ) (bn : Fin h → ℝ)
  /-- Long short-term memory (LSTM) cell with input, forget, candidate, and output gates. -/
  | lstm
      (WiX : Fin h → Fin d → ℝ) (WiH : Fin h → Fin h → ℝ) (bi : Fin h → ℝ)
      (WfX : Fin h → Fin d → ℝ) (WfH : Fin h → Fin h → ℝ) (bf : Fin h → ℝ)
      (WgX : Fin h → Fin d → ℝ) (WgH : Fin h → Fin h → ℝ) (bg : Fin h → ℝ)
      (WoX : Fin h → Fin d → ℝ) (WoH : Fin h → Fin h → ℝ) (bo : Fin h → ℝ)

namespace RecurrentCell

variable {d h : ℕ}

/-- Linear pre-activation `W_x x + W_h prev + b`. -/
def affinePre (Wx : Fin h → Fin d → ℝ) (Wh : Fin h → Fin h → ℝ) (b : Fin h → ℝ)
    (prev : Fin h → ℝ) (x : Fin d → ℝ) (j : Fin h) : ℝ :=
  (∑ i : Fin d, Wx j i * x i) + (∑ k : Fin h, Wh j k * prev k) + b j

lemma continuous_affinePre (Wx : Fin h → Fin d → ℝ) (Wh : Fin h → Fin h → ℝ) (b : Fin h → ℝ)
    (j : Fin h) :
    Continuous (fun p : (Fin h → ℝ) × (Fin d → ℝ) => affinePre Wx Wh b p.1 p.2 j) := by
  unfold affinePre
  refine ((continuous_finsetSum _ fun i _ =>
      continuous_const.mul ((continuous_apply i).comp continuous_snd)).add
    (continuous_finsetSum _ fun k _ =>
      continuous_const.mul ((continuous_apply k).comp continuous_fst))).add continuous_const

/-- Exact parameter count of a recurrent cell. -/
def numParams : RecurrentCell d h → ℕ
  | .rnn _ _ _ => h * d + h * h + h
  | .gru _ _ _ _ _ _ _ _ _ => 3 * (h * d + h * h + h)
  | .lstm _ _ _ _ _ _ _ _ _ _ _ _ => 4 * (h * d + h * h + h)

/-- State (carry) type of a recurrent cell: `Fin h → ℝ` for RNN/GRU, and `(h, c)` for LSTM. -/
def State : RecurrentCell d h → Type
  | .rnn _ _ _ => Fin h → ℝ
  | .gru _ _ _ _ _ _ _ _ _ => Fin h → ℝ
  | .lstm _ _ _ _ _ _ _ _ _ _ _ _ => (Fin h → ℝ) × (Fin h → ℝ)

/-- Zero initial carry state for any recurrent cell. -/
def zeroState : (cell : RecurrentCell d h) → cell.State
  | .rnn _ _ _ => fun _ => (0 : ℝ)
  | .gru _ _ _ _ _ _ _ _ _ => fun _ => (0 : ℝ)
  | .lstm _ _ _ _ _ _ _ _ _ _ _ _ => (fun _ => (0 : ℝ), fun _ => (0 : ℝ))

/-- Single-step state transition and hidden-state readout of a recurrent cell. -/
noncomputable def step : (cell : RecurrentCell d h) →
    cell.State → (Fin d → ℝ) → cell.State × (Fin h → ℝ)
  | .rnn Wih Whh b, prev, x =>
    let next : Fin h → ℝ := fun j => Real.tanh (affinePre Wih Whh b prev x j)
    (next, next)
  | .gru WzX WzH bz WrX WrH br WnX WnH bn, prev, x =>
    let z : Fin h → ℝ := fun j => Real.sigmoid (affinePre WzX WzH bz prev x j)
    let r : Fin h → ℝ := fun j => Real.sigmoid (affinePre WrX WrH br prev x j)
    let rPrev : Fin h → ℝ := fun j => r j * prev j
    let n : Fin h → ℝ := fun j => Real.tanh (affinePre WnX WnH bn rPrev x j)
    let next : Fin h → ℝ := fun j => (1 - z j) * n j + z j * prev j
    (next, next)
  | .lstm WiX WiH bi WfX WfH bf WgX WgH bg WoX WoH bo, (prevH, prevC), x =>
    let ig : Fin h → ℝ := fun j => Real.sigmoid (affinePre WiX WiH bi prevH x j)
    let fg : Fin h → ℝ := fun j => Real.sigmoid (affinePre WfX WfH bf prevH x j)
    let g  : Fin h → ℝ := fun j => Real.tanh (affinePre WgX WgH bg prevH x j)
    let og : Fin h → ℝ := fun j => Real.sigmoid (affinePre WoX WoH bo prevH x j)
    let nextC : Fin h → ℝ := fun j => fg j * prevC j + ig j * g j
    let nextH : Fin h → ℝ := fun j => og j * Real.tanh (nextC j)
    ((nextH, nextC), nextH)

/-- Unroll a recurrent cell over a length-`T` input sequence. -/
noncomputable def unroll (cell : RecurrentCell d h) (init : cell.State) {T : ℕ}
    (X : Fin T → Fin d → ℝ) : cell.State × (Fin T → Fin h → ℝ) :=
  scan cell.step init X

/-- Every recurrent cell is strictly causal when unrolled. -/
theorem unroll_causal (cell : RecurrentCell d h) (init : cell.State) {T : ℕ}
    {X X' : Fin T → Fin d → ℝ} (t : Fin T) (hX : ∀ s ≤ t, X s = X' s) :
    (cell.unroll init X).2 t = (cell.unroll init X').2 t :=
  scan_causal cell.step init t hX

/-! ### Boundedness and memory invariants -/

/-- Every Elman RNN step produces hidden activations strictly in `(-1, 1)`. -/
theorem abs_rnn_step_lt_one (Wih : Fin h → Fin d → ℝ) (Whh : Fin h → Fin h → ℝ)
    (b prev : Fin h → ℝ) (x : Fin d → ℝ) (j : Fin h) :
    |((RecurrentCell.rnn Wih Whh b).step prev x).2 j| < 1 :=
  abs_tanh_lt_one _

/-- Every output of an unrolled Elman RNN stays strictly in `(-1, 1)`. -/
theorem abs_rnn_unroll_lt_one (Wih : Fin h → Fin d → ℝ) (Whh : Fin h → Fin h → ℝ)
    (b h₀ : Fin h → ℝ) {T : ℕ} (X : Fin T → Fin d → ℝ) (t : Fin T) (j : Fin h) :
    |((RecurrentCell.rnn Wih Whh b).unroll h₀ X).2 t j| < 1 :=
  abs_tanh_lt_one _

/-- A GRU step preserves the unit-cube invariant `|h_j| ≤ 1` via convex gate interpolation. -/
theorem abs_gru_step_le_one
    (WzX : Fin h → Fin d → ℝ) (WzH : Fin h → Fin h → ℝ) (bz : Fin h → ℝ)
    (WrX : Fin h → Fin d → ℝ) (WrH : Fin h → Fin h → ℝ) (br : Fin h → ℝ)
    (WnX : Fin h → Fin d → ℝ) (WnH : Fin h → Fin h → ℝ) (bn : Fin h → ℝ)
    {prev : Fin h → ℝ} (hprev : ∀ j, |prev j| ≤ 1) (x : Fin d → ℝ) (j : Fin h) :
    |((RecurrentCell.gru WzX WzH bz WrX WrH br WnX WnH bn).step prev x).1 j| ≤ 1 := by
  simp only [step]
  set z := Real.sigmoid (affinePre WzX WzH bz prev x j)
  set n := Real.tanh (affinePre WnX WnH bn
    (fun k => Real.sigmoid (affinePre WrX WrH br prev x k) * prev k) x j)
  have ⟨hz0, hz1⟩ := sigmoid_mem_Ioo (affinePre WzX WzH bz prev x j)
  have hn : |n| ≤ 1 := (abs_tanh_lt_one _).le
  have hp : |prev j| ≤ 1 := hprev j
  calc |(1 - z) * n + z * prev j|
      ≤ |(1 - z) * n| + |z * prev j| := abs_add_le _ _
    _ = (1 - z) * |n| + z * |prev j| := by
        rw [abs_mul, abs_mul, abs_of_pos (by linarith), abs_of_pos hz0]
    _ ≤ (1 - z) * 1 + z * 1 := by
        nlinarith
    _ = 1 := by ring

/-- An unrolled GRU starting from any state in `[-1, 1]^h` (such as `0`) stays inside
`[-1, 1]^h` at every timestep. -/
theorem abs_gru_unroll_le_one
    (WzX : Fin h → Fin d → ℝ) (WzH : Fin h → Fin h → ℝ) (bz : Fin h → ℝ)
    (WrX : Fin h → Fin d → ℝ) (WrH : Fin h → Fin h → ℝ) (br : Fin h → ℝ)
    (WnX : Fin h → Fin d → ℝ) (WnH : Fin h → Fin h → ℝ) (bn : Fin h → ℝ)
    {h₀ : Fin h → ℝ} (hh₀ : ∀ j, |h₀ j| ≤ 1) {T : ℕ} (X : Fin T → Fin d → ℝ)
    (t : Fin T) (j : Fin h) :
    |((RecurrentCell.gru WzX WzH bz WrX WrH br WnX WnH bn).unroll h₀ X).2 t j| ≤ 1 := by
  let cell := RecurrentCell.gru WzX WzH bz WrX WrH br WnX WnH bn
  have hinv : ∀ (k : ℕ) (hk : k ≤ T) (i : Fin h),
      |scanCarry cell.step h₀ X k hk i| ≤ 1 := fun k hk =>
    scanCarry_invariant (P := fun s : Fin h → ℝ => ∀ i, |s i| ≤ 1) hh₀
      (fun s x hs => abs_gru_step_le_one WzX WzH bz WrX WrH br WnX WnH bn hs x) X k hk
  exact abs_gru_step_le_one WzX WzH bz WrX WrH br WnX WnH bn (hinv t.1 (Nat.le_of_lt t.2)) (X t) j

/-- Every LSTM hidden output stays strictly inside `(-1, 1)`, regardless of cell state
magnitude. -/
theorem abs_lstm_hidden_lt_one
    (WiX : Fin h → Fin d → ℝ) (WiH : Fin h → Fin h → ℝ) (bi : Fin h → ℝ)
    (WfX : Fin h → Fin d → ℝ) (WfH : Fin h → Fin h → ℝ) (bf : Fin h → ℝ)
    (WgX : Fin h → Fin d → ℝ) (WgH : Fin h → Fin h → ℝ) (bg : Fin h → ℝ)
    (WoX : Fin h → Fin d → ℝ) (WoH : Fin h → Fin h → ℝ) (bo : Fin h → ℝ)
    (st : (Fin h → ℝ) × (Fin h → ℝ)) (x : Fin d → ℝ) (j : Fin h) :
    |((RecurrentCell.lstm WiX WiH bi WfX WfH bf WgX WgH bg WoX WoH bo).step st x).2 j| < 1 := by
  rcases st with ⟨prevH, prevC⟩
  simp only [step]
  set c' := Real.sigmoid (affinePre WfX WfH bf prevH x j) * prevC j +
    Real.sigmoid (affinePre WiX WiH bi prevH x j) *
      Real.tanh (affinePre WgX WgH bg prevH x j)
  have ⟨ho0, ho1⟩ := sigmoid_mem_Ioo (affinePre WoX WoH bo prevH x j)
  have ht : |Real.tanh c'| < 1 := abs_tanh_lt_one c'
  rw [abs_mul, abs_of_pos ho0]
  nlinarith [abs_nonneg (Real.tanh c')]

/-- In one LSTM step, each cell-state coordinate grows by at most `1`. -/
theorem abs_lstm_cell_step_le
    (WiX : Fin h → Fin d → ℝ) (WiH : Fin h → Fin h → ℝ) (bi : Fin h → ℝ)
    (WfX : Fin h → Fin d → ℝ) (WfH : Fin h → Fin h → ℝ) (bf : Fin h → ℝ)
    (WgX : Fin h → Fin d → ℝ) (WgH : Fin h → Fin h → ℝ) (bg : Fin h → ℝ)
    (WoX : Fin h → Fin d → ℝ) (WoH : Fin h → Fin h → ℝ) (bo : Fin h → ℝ)
    (st : (Fin h → ℝ) × (Fin h → ℝ)) (x : Fin d → ℝ) (j : Fin h) :
    |((RecurrentCell.lstm WiX WiH bi WfX WfH bf WgX WgH bg WoX WoH bo).step st x).1.2 j| ≤
      |st.2 j| + 1 := by
  rcases st with ⟨prevH, prevC⟩
  simp only [step]
  have ⟨hi0, hi1⟩ := sigmoid_mem_Ioo (affinePre WiX WiH bi prevH x j)
  have ⟨hf0, hf1⟩ := sigmoid_mem_Ioo (affinePre WfX WfH bf prevH x j)
  have hg : |Real.tanh (affinePre WgX WgH bg prevH x j)| < 1 := abs_tanh_lt_one _
  calc |Real.sigmoid (affinePre WfX WfH bf prevH x j) * prevC j +
          Real.sigmoid (affinePre WiX WiH bi prevH x j) *
            Real.tanh (affinePre WgX WgH bg prevH x j)|
      ≤ |Real.sigmoid (affinePre WfX WfH bf prevH x j) * prevC j| +
        |Real.sigmoid (affinePre WiX WiH bi prevH x j) *
          Real.tanh (affinePre WgX WgH bg prevH x j)| := abs_add_le _ _
    _ = Real.sigmoid (affinePre WfX WfH bf prevH x j) * |prevC j| +
        Real.sigmoid (affinePre WiX WiH bi prevH x j) *
          |Real.tanh (affinePre WgX WgH bg prevH x j)| := by
        rw [abs_mul, abs_mul, abs_of_pos hf0, abs_of_pos hi0]
    _ ≤ 1 * |prevC j| + 1 * 1 := by
        nlinarith [abs_nonneg (prevC j), abs_nonneg (Real.tanh (affinePre WgX WgH bg prevH x j))]
    _ = |prevC j| + 1 := by ring

/-- **Linear cell-state memory bound for LSTM.** After `k` steps, each cell-state coordinate
satisfies `|c_k j| ≤ |c₀ j| + k`, while hidden outputs remain strictly in `(-1, 1)`. -/
theorem abs_lstm_cell_carry_le
    (WiX : Fin h → Fin d → ℝ) (WiH : Fin h → Fin h → ℝ) (bi : Fin h → ℝ)
    (WfX : Fin h → Fin d → ℝ) (WfH : Fin h → Fin h → ℝ) (bf : Fin h → ℝ)
    (WgX : Fin h → Fin d → ℝ) (WgH : Fin h → Fin h → ℝ) (bg : Fin h → ℝ)
    (WoX : Fin h → Fin d → ℝ) (WoH : Fin h → Fin h → ℝ) (bo : Fin h → ℝ)
    (st₀ : (Fin h → ℝ) × (Fin h → ℝ)) {T : ℕ} (X : Fin T → Fin d → ℝ) :
    ∀ (k : ℕ) (hk : k ≤ T) (j : Fin h),
      |(scanCarry (RecurrentCell.lstm WiX WiH bi WfX WfH bf WgX WgH bg WoX WoH bo).step
        st₀ X k hk).2 j| ≤ |st₀.2 j| + (k : ℝ)
  | 0, _, j => by simp [scanCarry]
  | k + 1, hk, j => by
    change |((RecurrentCell.lstm WiX WiH bi WfX WfH bf WgX WgH bg WoX WoH bo).step
      (scanCarry (RecurrentCell.lstm WiX WiH bi WfX WfH bf WgX WgH bg WoX WoH bo).step
        st₀ X k (Nat.le_of_succ_le hk)) (X ⟨k, hk⟩)).1.2 j| ≤ |st₀.2 j| + ((k + 1 : ℕ) : ℝ)
    have hstep := abs_lstm_cell_step_le WiX WiH bi WfX WfH bf WgX WgH bg WoX WoH bo
      (scanCarry (RecurrentCell.lstm WiX WiH bi WfX WfH bf WgX WgH bg WoX WoH bo).step
        st₀ X k (Nat.le_of_succ_le hk)) (X ⟨k, hk⟩) j
    have ih := abs_lstm_cell_carry_le WiX WiH bi WfX WfH bf WgX WgH bg WoX WoH bo
      st₀ X k (Nat.le_of_succ_le hk) j
    have h1 := add_le_add ih (le_refl (1 : ℝ))
    rw [add_assoc] at h1
    rw [Nat.cast_add, Nat.cast_one]
    exact hstep.trans h1

end RecurrentCell

end NN
end RigorousNN
