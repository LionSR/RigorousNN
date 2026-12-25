/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
import Mathlib.Analysis.Complex.Basic
import RigorousNN.NN.Softplus

/-!
# Composable Arithmetic Circuits and Exact Log-Space Softplus Compilation

This file formalizes composable arithmetic circuits (`ArithCircuit`) and **Step 1** of
Theorem 1 in Sharir, Shashua & Carleo (2022) (`arXiv:2103.10293`, PRB 106, 205136), compiling
every strictly positive real arithmetic circuit *identically* into a native `Layer.IsSoftplus`
network in log space via `RigorousNN.NN.logSumTree`.

## Main definitions and results
* `RigorousNN.NTC.ArithCircuit` — composable arithmetic circuits (`identity`, `wsum`, `prod`,
  `seq`, `par`, `concat`) over an arbitrary scalar type `K`, with `eval`, `depth`, `numEdges`,
  `maxFanIn`, `numGates`, `numSumRows`, `maxWeight`, and `eval_le_bound`.
* `RigorousNN.NTC.ArithCircuit.IsNonneg`, `ArithCircuit.IsPositive`,
  `ArithCircuit.HasNonemptySumInputs`.
* `RigorousNN.NTC.ArithCircuit.toSoftplusLayer`, `RigorousNN.NTC.posAC_exact_softplus` — exact
  Step 1 compilation with depth `≤ c.depth * Nat.clog 2 c.maxFanIn` and `numNeurons ≤ c.numEdges`.
-/

open scoped BigOperators

namespace RigorousNN
namespace NTC

open RigorousNN.NN
open scoped RigorousNN.NN.Layer

/-! ## Part 3: Composable Arithmetic Circuits -/

/-- A composable arithmetic circuit over scalar type `K` with `a` inputs and `b` outputs,
built from identities, weighted linear sums (`wsum`), product gates (`prod`), and sequential,
parallel, and branch-concatenation combinators. -/
inductive ArithCircuit (K : Type) : ℕ → ℕ → Type
  /-- Identity map `x ↦ x`. -/
  | identity {a : ℕ} : ArithCircuit K a a
  /-- Weighted sum layer `x ↦ fun j => ∑ i, W j i * x i`. -/
  | wsum {a b : ℕ} (W : Fin b → Fin a → K) : ArithCircuit K a b
  /-- Product gate `x ↦ fun _ => ∏ i, x i`. -/
  | prod {a : ℕ} : ArithCircuit K a 1
  /-- Sequential composition `c₂ ∘ c₁`. -/
  | seq {a b c : ℕ} (c₁ : ArithCircuit K a b) (c₂ : ArithCircuit K b c) : ArithCircuit K a c
  /-- Parallel composition on a split input `(x, y) ↦ (c₁ x, c₂ y)`. -/
  | par {a b c d : ℕ} (c₁ : ArithCircuit K a b) (c₂ : ArithCircuit K c d) :
      ArithCircuit K (a + c) (b + d)
  /-- Branch concatenation on a shared input `x ↦ (c₁ x, c₂ x)`. -/
  | concat {a b c : ℕ} (c₁ : ArithCircuit K a b) (c₂ : ArithCircuit K a c) :
      ArithCircuit K a (b + c)

namespace ArithCircuit

/-- Evaluate an arithmetic circuit over a commutative semiring `K`. -/
def eval {K : Type} [CommSemiring K] :
    {a b : ℕ} → ArithCircuit K a b → (Fin a → K) → (Fin b → K)
  | _, _, .identity, x => x
  | _, _, .wsum W, x => fun j => ∑ i, W j i * x i
  | _, _, .prod, x => fun _ => ∏ i, x i
  | _, _, .seq c₁ c₂, x => c₂.eval (c₁.eval x)
  | _, _, .par c₁ c₂, x =>
      Fin.append (c₁.eval fun i => x (Fin.castAdd _ i)) (c₂.eval fun i => x (Fin.natAdd _ i))
  | _, _, .concat c₁ c₂, x => Fin.append (c₁.eval x) (c₂.eval x)

@[simp] lemma eval_identity {K : Type} [CommSemiring K] {a : ℕ} (x : Fin a → K) :
    (identity : ArithCircuit K a a).eval x = x := rfl

@[simp] lemma eval_wsum {K : Type} [CommSemiring K] {a b : ℕ} (W : Fin b → Fin a → K)
    (x : Fin a → K) (j : Fin b) :
    (wsum W).eval x j = ∑ i, W j i * x i := rfl

@[simp] lemma eval_prod {K : Type} [CommSemiring K] {a : ℕ} (x : Fin a → K) (j : Fin 1) :
    (prod : ArithCircuit K a 1).eval x j = ∏ i, x i := rfl

@[simp] lemma eval_seq {K : Type} [CommSemiring K] {a b c : ℕ}
    (c₁ : ArithCircuit K a b) (c₂ : ArithCircuit K b c) (x : Fin a → K) :
    (seq c₁ c₂).eval x = c₂.eval (c₁.eval x) := rfl

lemma eval_par {K : Type} [CommSemiring K] {a b c d : ℕ}
    (c₁ : ArithCircuit K a b) (c₂ : ArithCircuit K c d) (x : Fin (a + c) → K) :
    (par c₁ c₂).eval x =
      Fin.append (c₁.eval fun i => x (Fin.castAdd _ i))
        (c₂.eval fun i => x (Fin.natAdd _ i)) := rfl

@[simp] lemma eval_par_append {K : Type} [CommSemiring K] {a b c d : ℕ}
    (c₁ : ArithCircuit K a b) (c₂ : ArithCircuit K c d) (x : Fin a → K) (y : Fin c → K) :
    (par c₁ c₂).eval (Fin.append x y) = Fin.append (c₁.eval x) (c₂.eval y) := by
  rw [eval_par]
  simp only [Fin.append_left, Fin.append_right]

@[simp] lemma eval_concat {K : Type} [CommSemiring K] {a b c : ℕ}
    (c₁ : ArithCircuit K a b) (c₂ : ArithCircuit K a c) (x : Fin a → K) :
    (concat c₁ c₂).eval x = Fin.append (c₁.eval x) (c₂.eval x) := rfl

/-- Circuit depth: the maximum number of weighted-sum or product gates along any path. -/
def depth {K : Type} : {a b : ℕ} → ArithCircuit K a b → ℕ
  | _, _, .identity => 0
  | _, _, .wsum _ => 1
  | _, _, .prod => 1
  | _, _, .seq c₁ c₂ => c₁.depth + c₂.depth
  | _, _, .par c₁ c₂ => max c₁.depth c₂.depth
  | _, _, .concat c₁ c₂ => max c₁.depth c₂.depth

/-- Number of nonzero edges across all weighted-sum and product gates in the circuit. -/
noncomputable def numEdges {K : Type} [Zero K] : {a b : ℕ} → ArithCircuit K a b → ℕ
  | _, _, .identity => 0
  | _, _, .wsum W => by
      classical exact ∑ j, (Finset.univ.filter fun i => W j i ≠ 0).card
  | a, _, .prod => a
  | _, _, .seq c₁ c₂ => c₁.numEdges + c₂.numEdges
  | _, _, .par c₁ c₂ => c₁.numEdges + c₂.numEdges
  | _, _, .concat c₁ c₂ => c₁.numEdges + c₂.numEdges

/-- Maximum fan-in (at least `1`) over all weighted-sum rows and product gates. -/
noncomputable def maxFanIn {K : Type} [Zero K] : {a b : ℕ} → ArithCircuit K a b → ℕ
  | _, _, .identity => 1
  | _, _, .wsum W => by
      classical
      exact max 1 (Finset.univ.sup fun j => (Finset.univ.filter fun i => W j i ≠ 0).card)
  | a, _, .prod => max 1 a
  | _, _, .seq c₁ c₂ => max c₁.maxFanIn c₂.maxFanIn
  | _, _, .par c₁ c₂ => max c₁.maxFanIn c₂.maxFanIn
  | _, _, .concat c₁ c₂ => max c₁.maxFanIn c₂.maxFanIn

/-- Depth of the circuit when it is evaluated in the logarithmic domain by binary softplus
trees: a weighted-sum gate costs `⌈log₂ F⌉` levels for its largest row support `F`, and a product
gate, which is a sum of logarithms, costs none. -/
noncomputable def logDepth {K : Type} [Zero K] : {a b : ℕ} → ArithCircuit K a b → ℕ
  | _, _, .identity => 0
  | _, _, .wsum W => Nat.clog 2 (wsum W).maxFanIn
  | _, _, .prod => 0
  | _, _, .seq c₁ c₂ => c₁.logDepth + c₂.logDepth
  | _, _, .par c₁ c₂ => max c₁.logDepth c₂.logDepth
  | _, _, .concat c₁ c₂ => max c₁.logDepth c₂.logDepth

/-- Every circuit has `maxFanIn ≥ 1`. -/
lemma one_le_maxFanIn {K : Type} [Zero K] {a b : ℕ} (c : ArithCircuit K a b) :
    1 ≤ c.maxFanIn := by
  induction c with
  | identity => exact le_rfl
  | wsum _ => exact le_max_left _ _
  | prod => exact le_max_left _ _
  | seq _ _ ih₁ _ => exact ih₁.trans (le_max_left _ _)
  | par _ _ ih₁ _ => exact ih₁.trans (le_max_left _ _)
  | concat _ _ ih₁ _ => exact ih₁.trans (le_max_left _ _)

/-- Total number of `wsum` and `prod` gates in the circuit. -/
def numGates {K : Type} : {a b : ℕ} → ArithCircuit K a b → ℕ
  | _, _, .identity => 0
  | _, _, .wsum _ => 1
  | _, _, .prod => 1
  | _, _, .seq c₁ c₂ => c₁.numGates + c₂.numGates
  | _, _, .par c₁ c₂ => c₁.numGates + c₂.numGates
  | _, _, .concat c₁ c₂ => c₁.numGates + c₂.numGates

/-- Total number of output rows across all `wsum` gates in the circuit. -/
def numSumRows {K : Type} : {a b : ℕ} → ArithCircuit K a b → ℕ
  | _, _, .identity => 0
  | _, b, .wsum _ => b
  | _, _, .prod => 0
  | _, _, .seq c₁ c₂ => c₁.numSumRows + c₂.numSumRows
  | _, _, .par c₁ c₂ => c₁.numSumRows + c₂.numSumRows
  | _, _, .concat c₁ c₂ => c₁.numSumRows + c₂.numSumRows

/-- Maximum weight magnitude (at least `1`) across all weighted-sum gates. -/
noncomputable def maxWeight {K : Type} [NNNorm K] : {a b : ℕ} → ArithCircuit K a b → ℝ
  | _, _, .identity => 1
  | _, _, .wsum W =>
      max 1 ((Finset.univ.sup fun j => Finset.univ.sup fun i => ‖W j i‖₊ : NNReal) : ℝ)
  | _, _, .prod => 1
  | _, _, .seq c₁ c₂ => max c₁.maxWeight c₂.maxWeight
  | _, _, .par c₁ c₂ => max c₁.maxWeight c₂.maxWeight
  | _, _, .concat c₁ c₂ => max c₁.maxWeight c₂.maxWeight

/-- `maxWeight` is always at least `1`. -/
lemma one_le_maxWeight {K : Type} [NNNorm K] {a b : ℕ} (c : ArithCircuit K a b) :
    1 ≤ c.maxWeight := by
  induction c with
  | identity => exact le_rfl
  | wsum _ => exact le_max_left _ _
  | prod => exact le_rfl
  | seq _ _ ih₁ _ => exact ih₁.trans (le_max_left _ _)
  | par _ _ ih₁ _ => exact ih₁.trans (le_max_left _ _)
  | concat _ _ ih₁ _ => exact ih₁.trans (le_max_left _ _)

/-- Repeated squaring: double the input, then `l` times copy the value and multiply the copies. -/
def repeatedSquaring : ℕ → ArithCircuit ℝ 1 1
  | 0 => .wsum fun _ _ => 2
  | l + 1 => .seq (.seq (repeatedSquaring l) (.wsum fun (_ : Fin 2) _ => 1)) .prod

lemma repeatedSquaring_eval (l : ℕ) (j : Fin 1) :
    (repeatedSquaring l).eval (fun _ => 1) j = 2 ^ 2 ^ l := by
  induction l generalizing j with
  | zero => simp [repeatedSquaring]
  | succ l ih =>
    simp only [repeatedSquaring, eval, Fin.sum_univ_one, Fin.prod_univ_two, ih, one_mul]
    rw [pow_succ 2 l, pow_mul, sq]

lemma repeatedSquaring_numEdges (l : ℕ) : (repeatedSquaring l).numEdges = 4 * l + 1 := by
  induction l with
  | zero => simp [repeatedSquaring, numEdges]
  | succ l ih =>
    simp only [repeatedSquaring, numEdges, ih]
    simp
    ring

lemma repeatedSquaring_maxWeight (l : ℕ) : (repeatedSquaring l).maxWeight = 2 := by
  induction l with
  | zero => simp [repeatedSquaring, maxWeight]
  | succ l ih => simp [repeatedSquaring, maxWeight, ih]

/-- **The output of a circuit is not bounded by `(m W)^m`**, where `m` is the number of edges and
`W` the largest weight: a circuit may use the same intermediate value many times. After eight
squarings, with `33` edges and weights at most `2`, the output `2 ^ 256` exceeds `66 ^ 33`. The
correct bound `eval_le_bound` is doubly exponential in the depth. -/
theorem exists_eval_gt_numEdges_mul_maxWeight_pow :
    ∃ c : ArithCircuit ℝ 1 1,
      ((c.numEdges : ℝ) * c.maxWeight) ^ c.numEdges < c.eval (fun _ => 1) 0 := by
  refine ⟨repeatedSquaring 8, ?_⟩
  rw [repeatedSquaring_eval, repeatedSquaring_maxWeight, repeatedSquaring_numEdges]
  norm_num

/-- The bound of `eval_le_bound` with any upper bounds `W` and `F` for the weights and the fan-in.
The same `W` and `F` then serve for all parts of the circuit. -/
private lemma norm_eval_le {K : Type} [NormedField K] {W : ℝ} {F : ℕ} (hF : 1 ≤ F) (hW : 1 ≤ W)
    {a b : ℕ} (c : ArithCircuit K a b) (hcW : c.maxWeight ≤ W) (hcF : c.maxFanIn ≤ F)
    {B : ℝ} (hB : 1 ≤ B) {x : Fin a → K} (hx : ∀ i, ‖x i‖ ≤ B) (j : Fin b) :
    ‖c.eval x j‖ ≤ (W * F) ^ (c.depth * F ^ c.depth) * B ^ (F ^ c.depth) := by
  have hF' : (1 : ℝ) ≤ F := by exact_mod_cast hF
  have hA : 1 ≤ W * F := one_le_mul_of_one_le_of_one_le hW hF'
  have mono : ∀ {B : ℝ}, 1 ≤ B → ∀ {d d' : ℕ}, d ≤ d' →
      (W * F) ^ (d * F ^ d) * B ^ (F ^ d) ≤ (W * F) ^ (d' * F ^ d') * B ^ (F ^ d') := by
    intro B hB d d' hd
    have he := Nat.pow_le_pow_right hF hd
    gcongr
  induction c generalizing B with
  | identity => simpa [depth] using hx j
  | @wsum a b w =>
    classical
    have hw : ∀ i, ‖w j i‖ ≤ W := fun i => by
      refine le_trans ?_ ((le_max_right 1 _).trans hcW)
      exact_mod_cast (Finset.le_sup (f := fun i => ‖w j i‖₊) (Finset.mem_univ i)).trans
        (Finset.le_sup (f := fun j => Finset.univ.sup fun i => ‖w j i‖₊) (Finset.mem_univ j))
    have hcard : (Finset.univ.filter fun i => w j i ≠ 0).card ≤ F :=
      ((Finset.le_sup (f := fun r => (Finset.univ.filter fun i => w r i ≠ 0).card)
        (Finset.mem_univ j)).trans (le_max_right 1 _)).trans hcF
    have hsum : ∑ i, w j i * x i = ∑ i with w j i ≠ 0, w j i * x i :=
      (Finset.sum_filter_of_ne fun i _ h => left_ne_zero_of_mul h).symm
    rw [eval_wsum, hsum]
    calc ‖∑ i with w j i ≠ 0, w j i * x i‖
        ≤ ((Finset.univ.filter fun i => w j i ≠ 0).card : ℝ) * (W * B) := by
          rw [← nsmul_eq_mul]
          refine norm_sum_le_of_le _ (fun i _ => ?_) |>.trans_eq (Finset.sum_const _)
          rw [norm_mul]
          exact mul_le_mul (hw i) (hx i) (norm_nonneg _) (by linarith)
      _ ≤ F * (W * B) := by gcongr
      _ = (W * F) * B := by ring
      _ ≤ _ := by
          simp only [depth, one_mul, pow_one]
          exact mul_le_mul (le_self_pow₀ hA (by omega)) (le_self_pow₀ hB (by omega))
            (by linarith) (by positivity)
  | @prod a =>
    rw [eval_prod, norm_prod]
    calc ∏ i, ‖x i‖ ≤ ∏ _i : Fin a, B := by gcongr with i; exact hx i
      _ = B ^ a := by simp
      _ ≤ B ^ F := pow_le_pow_right₀ hB ((le_max_right 1 a).trans hcF)
      _ ≤ _ := by
          simp only [depth, one_mul, pow_one]
          exact le_mul_of_one_le_left (by positivity) (one_le_pow₀ hA)
  | seq c₁ c₂ ih₁ ih₂ =>
    rw [eval_seq]
    refine (ih₂ ((le_max_right _ _).trans hcW) ((le_max_right _ _).trans hcF)
      (one_le_mul_of_one_le_of_one_le (one_le_pow₀ hA) (one_le_pow₀ hB))
      (ih₁ ((le_max_left _ _).trans hcW) ((le_max_left _ _).trans hcF) hB hx) j).trans ?_
    simp only [depth, mul_pow _ (B ^ _), ← pow_mul, ← mul_assoc, ← pow_add]
    have he : F ^ c₂.depth ≤ F ^ (c₁.depth + c₂.depth) := Nat.pow_le_pow_right hF (by omega)
    rw [mul_assoc c₁.depth, ← pow_add]
    refine mul_le_mul_of_nonneg_right (pow_le_pow_right₀ hA ?_) (by positivity)
    rw [add_mul, add_comm]
    gcongr
  | par c₁ c₂ ih₁ ih₂ =>
    rw [eval_par]
    refine Fin.addCases (fun i => ?_) (fun i => ?_) j
    · rw [Fin.append_left]
      exact (ih₁ ((le_max_left _ _).trans hcW) ((le_max_left _ _).trans hcF) hB
        (fun k => hx (Fin.castAdd _ k)) i).trans (mono hB (le_max_left _ _))
    · rw [Fin.append_right]
      exact (ih₂ ((le_max_right _ _).trans hcW) ((le_max_right _ _).trans hcF) hB
        (fun k => hx (Fin.natAdd _ k)) i).trans (mono hB (le_max_right _ _))
  | concat c₁ c₂ ih₁ ih₂ =>
    rw [eval_concat]
    refine Fin.addCases (fun i => ?_) (fun i => ?_) j
    · rw [Fin.append_left]
      exact (ih₁ ((le_max_left _ _).trans hcW) ((le_max_left _ _).trans hcF) hB hx i).trans
        (mono hB (le_max_left _ _))
    · rw [Fin.append_right]
      exact (ih₂ ((le_max_right _ _).trans hcW) ((le_max_right _ _).trans hcF) hB hx i).trans
        (mono hB (le_max_right _ _))

/-- Explicit magnitude bound on circuit outputs in terms of `maxWeight`, `maxFanIn`, `depth`,
and the input bound `B ≥ 1`. -/
theorem eval_le_bound {K : Type} [NormedField K] {a b : ℕ} (c : ArithCircuit K a b)
    {B : ℝ} (hB : 1 ≤ B) {x : Fin a → K} (hx : ∀ i, ‖x i‖ ≤ B) (j : Fin b) :
    ‖c.eval x j‖ ≤
      (c.maxWeight * (c.maxFanIn : ℝ)) ^ (c.depth * c.maxFanIn ^ c.depth) *
        B ^ (c.maxFanIn ^ c.depth) :=
  norm_eval_le (one_le_maxFanIn c) (one_le_maxWeight c) c le_rfl le_rfl hB hx j

/-! ### Positivity, nonnegativity, and exact Step 1 softplus compilation -/

/-- A real arithmetic circuit is nonnegative if every `wsum` weight entry is `≥ 0`. -/
def IsNonneg : {a b : ℕ} → ArithCircuit ℝ a b → Prop
  | _, _, .identity => True
  | _, _, .wsum W => ∀ j i, 0 ≤ W j i
  | _, _, .prod => True
  | _, _, .seq c₁ c₂ => c₁.IsNonneg ∧ c₂.IsNonneg
  | _, _, .par c₁ c₂ => c₁.IsNonneg ∧ c₂.IsNonneg
  | _, _, .concat c₁ c₂ => c₁.IsNonneg ∧ c₂.IsNonneg

/-- A real arithmetic circuit is strictly positive if every `wsum` weight entry is `≥ 0` and
every `wsum` row has at least one strictly positive entry. -/
def IsPositive : {a b : ℕ} → ArithCircuit ℝ a b → Prop
  | _, _, .identity => True
  | _, _, .wsum W => (∀ j i, 0 ≤ W j i) ∧ (∀ j, ∃ i, 0 < W j i)
  | _, _, .prod => True
  | _, _, .seq c₁ c₂ => c₁.IsPositive ∧ c₂.IsPositive
  | _, _, .par c₁ c₂ => c₁.IsPositive ∧ c₂.IsPositive
  | _, _, .concat c₁ c₂ => c₁.IsPositive ∧ c₂.IsPositive

/-- Every weighted-sum gate with at least one output has at least one input wire. -/
def HasNonemptySumInputs {K : Type} : {a b : ℕ} → ArithCircuit K a b → Prop
  | _, _, .identity => True
  | a, b, .wsum _ => b = 0 ∨ 0 < a
  | _, _, .prod => True
  | _, _, .seq c₁ c₂ => c₁.HasNonemptySumInputs ∧ c₂.HasNonemptySumInputs
  | _, _, .par c₁ c₂ => c₁.HasNonemptySumInputs ∧ c₂.HasNonemptySumInputs
  | _, _, .concat c₁ c₂ => c₁.HasNonemptySumInputs ∧ c₂.HasNonemptySumInputs

lemma IsPositive.isNonneg {a b : ℕ} {c : ArithCircuit ℝ a b} (hc : c.IsPositive) :
    c.IsNonneg := by
  induction c with
  | identity => trivial
  | wsum _ => exact hc.1
  | prod => trivial
  | seq _ _ ih₁ ih₂ => exact ⟨ih₁ hc.1, ih₂ hc.2⟩
  | par _ _ ih₁ ih₂ => exact ⟨ih₁ hc.1, ih₂ hc.2⟩
  | concat _ _ ih₁ ih₂ => exact ⟨ih₁ hc.1, ih₂ hc.2⟩

/-- A nonnegative circuit maps nonnegative inputs to nonnegative outputs. -/
lemma eval_nonneg_of_isNonneg {a b : ℕ} {c : ArithCircuit ℝ a b} (hc : c.IsNonneg)
    {x : Fin a → ℝ} (hx : ∀ i, 0 ≤ x i) (j : Fin b) : 0 ≤ c.eval x j := by
  induction c with
  | identity => exact hx j
  | wsum W => exact Finset.sum_nonneg fun i _ => mul_nonneg (hc j i) (hx i)
  | prod => exact Finset.prod_nonneg fun i _ => hx i
  | seq _ _ ih₁ ih₂ => exact ih₂ hc.2 (ih₁ hc.1 hx) j
  | par _ _ ih₁ ih₂ =>
    rw [eval_par]
    refine Fin.addCases (fun i => ?_) (fun i => ?_) j
    · rw [Fin.append_left]; exact ih₁ hc.1 (fun k => hx _) i
    · rw [Fin.append_right]; exact ih₂ hc.2 (fun k => hx _) i
  | concat _ _ ih₁ ih₂ =>
    rw [eval_concat]
    refine Fin.addCases (fun i => ?_) (fun i => ?_) j
    · rw [Fin.append_left]; exact ih₁ hc.1 hx i
    · rw [Fin.append_right]; exact ih₂ hc.2 hx i

/-- A positive circuit maps strictly positive inputs to strictly positive outputs. -/
lemma eval_pos_of_isPositive {a b : ℕ} {c : ArithCircuit ℝ a b} (hc : c.IsPositive)
    {x : Fin a → ℝ} (hx : ∀ i, 0 < x i) (j : Fin b) : 0 < c.eval x j := by
  induction c with
  | identity => exact hx j
  | wsum W =>
    obtain ⟨i₀, hi₀⟩ := hc.2 j
    exact Finset.sum_pos' (fun i _ => mul_nonneg (hc.1 j i) (hx i).le)
      ⟨i₀, Finset.mem_univ i₀, mul_pos hi₀ (hx i₀)⟩
  | prod => exact Finset.prod_pos fun i _ => hx i
  | seq _ _ ih₁ ih₂ => exact ih₂ hc.2 (ih₁ hc.1 hx) j
  | par _ _ ih₁ ih₂ =>
    rw [eval_par]
    refine Fin.addCases (fun i => ?_) (fun i => ?_) j
    · rw [Fin.append_left]; exact ih₁ hc.1 (fun k => hx _) i
    · rw [Fin.append_right]; exact ih₂ hc.2 (fun k => hx _) i
  | concat _ _ ih₁ ih₂ =>
    rw [eval_concat]
    refine Fin.addCases (fun i => ?_) (fun i => ?_) j
    · rw [Fin.append_left]; exact ih₁ hc.1 hx i
    · rw [Fin.append_right]; exact ih₂ hc.2 hx i

/-- Compile any strictly positive real arithmetic circuit directly into a native softplus
`Layer a b` operating in log space (Step 1 of Theorem 1 in Sharir–Shashua–Carleo 2022). -/
noncomputable def toSoftplusLayer :
    {a b : ℕ} → (c : ArithCircuit ℝ a b) → c.IsPositive → Layer a b
  | _, _, .identity, _ => Layer.identity
  | _, _, .wsum W, hc => stackOutputs fun j => logWeightedSumRow (W j) (hc.2 j)
  | _, _, .prod, _ => Layer.dense (fun _ _ => 1) 0
  | _, _, .seq c₁ c₂, hc => c₁.toSoftplusLayer hc.1 ⨟ c₂.toSoftplusLayer hc.2
  | _, _, .par c₁ c₂, hc => Layer.par (c₁.toSoftplusLayer hc.1) (c₂.toSoftplusLayer hc.2)
  | _, _, .concat c₁ c₂, hc => Layer.concat (c₁.toSoftplusLayer hc.1) (c₂.toSoftplusLayer hc.2)

lemma toSoftplusLayer_isSoftplus {a b : ℕ} (c : ArithCircuit ℝ a b) (hc : c.IsPositive) :
    (c.toSoftplusLayer hc).IsSoftplus := by
  induction c with
  | identity => exact Layer.isSoftplus_identity
  | wsum W => exact stackOutputs_isSoftplus fun j => logWeightedSumRow_isSoftplus (W j) (hc.2 j)
  | prod => exact Layer.isSoftplus_dense _ _
  | seq _ _ ih₁ ih₂ => exact (ih₁ hc.1).seq (ih₂ hc.2)
  | par _ _ ih₁ ih₂ => exact (ih₁ hc.1).par (ih₂ hc.2)
  | concat _ _ ih₁ ih₂ => exact (ih₁ hc.1).concat (ih₂ hc.2)

/-- The compiled softplus network has depth at most `c.logDepth`. -/
lemma toSoftplusLayer_depth_le_logDepth {a b : ℕ} (c : ArithCircuit ℝ a b) (hc : c.IsPositive) :
    (c.toSoftplusLayer hc).depth ≤ c.logDepth := by
  induction c with
  | identity => exact Nat.zero_le _
  | @wsum a b W =>
    classical
    refine stackOutputs_depth_le fun j => ?_
    refine (logWeightedSumRow_depth_le_card (W j) (hc.2 j)).trans ?_
    refine Nat.clog_mono_right 2 ?_
    have hsub : posSupport (W j) ⊆ Finset.univ.filter fun i => W j i ≠ 0 := by
      intro i hi
      simp only [posSupport, Finset.mem_filter, Finset.mem_univ, true_and] at hi ⊢
      exact hi.ne'
    refine (Finset.card_le_card hsub).trans ?_
    refine le_trans ?_ (le_max_right 1 _)
    exact Finset.le_sup (f := fun r : Fin b => (Finset.univ.filter fun i => W r i ≠ 0).card)
      (Finset.mem_univ j)
  | prod => exact Nat.zero_le _
  | seq _ _ ih₁ ih₂ => exact Nat.add_le_add (ih₁ hc.1) (ih₂ hc.2)
  | par _ _ ih₁ ih₂ => exact max_le_max (ih₁ hc.1) (ih₂ hc.2)
  | concat _ _ ih₁ ih₂ => exact max_le_max (ih₁ hc.1) (ih₂ hc.2)

lemma logDepth_le {K : Type} [Zero K] {a b : ℕ} (c : ArithCircuit K a b) :
    c.logDepth ≤ c.depth * Nat.clog 2 c.maxFanIn := by
  induction c with
  | identity => exact Nat.zero_le _
  | wsum W => exact (one_mul _).ge
  | prod => exact Nat.zero_le _
  | seq c₁ c₂ ih₁ ih₂ =>
    refine (Nat.add_le_add
      (ih₁.trans (Nat.mul_le_mul_left _ (Nat.clog_mono_right 2 (le_max_left _ c₂.maxFanIn))))
      (ih₂.trans (Nat.mul_le_mul_left _ (Nat.clog_mono_right 2 (le_max_right c₁.maxFanIn _))))
      ).trans (Nat.add_mul _ _ _).ge
  | par _ _ ih₁ ih₂ | concat _ _ ih₁ ih₂ =>
    exact max_le
      (ih₁.trans (Nat.mul_le_mul (le_max_left _ _) (Nat.clog_mono_right 2 (le_max_left _ _))))
      (ih₂.trans (Nat.mul_le_mul (le_max_right _ _) (Nat.clog_mono_right 2 (le_max_right _ _))))

lemma toSoftplusLayer_depth_le {a b : ℕ} (c : ArithCircuit ℝ a b) (hc : c.IsPositive) :
    (c.toSoftplusLayer hc).depth ≤ c.depth * Nat.clog 2 c.maxFanIn :=
  (c.toSoftplusLayer_depth_le_logDepth hc).trans c.logDepth_le

lemma toSoftplusLayer_numNeurons_le {a b : ℕ} (c : ArithCircuit ℝ a b) (hc : c.IsPositive) :
    (c.toSoftplusLayer hc).numNeurons ≤ c.numEdges := by
  induction c with
  | identity => exact le_rfl
  | @wsum a b W =>
    classical
    simp only [toSoftplusLayer, stackOutputs_numNeurons, logWeightedSumRow_numNeurons, numEdges]
    refine Finset.sum_le_sum fun j _ => ?_
    have hsub : posSupport (W j) ⊆ Finset.univ.filter fun i => W j i ≠ 0 := by
      intro i hi
      simp only [posSupport, Finset.mem_filter, Finset.mem_univ, true_and] at hi ⊢
      exact hi.ne'
    exact (Nat.sub_le _ 1).trans (Finset.card_le_card hsub)
  | prod => exact Nat.zero_le _
  | seq c₁ c₂ ih₁ ih₂ => exact Nat.add_le_add (ih₁ hc.1) (ih₂ hc.2)
  | par c₁ c₂ ih₁ ih₂ => exact Nat.add_le_add (ih₁ hc.1) (ih₂ hc.2)
  | concat c₁ c₂ ih₁ ih₂ => exact Nat.add_le_add (ih₁ hc.1) (ih₂ hc.2)

/-- The compiled network has at most `6` edges for each edge of the circuit. -/
lemma toSoftplusLayer_numEdges_le {a b : ℕ} (c : ArithCircuit ℝ a b) (hc : c.IsPositive) :
    (c.toSoftplusLayer hc).numEdges ≤ 6 * c.numEdges := by
  induction c with
  | identity => exact Nat.zero_le _
  | @wsum a b W =>
    classical
    simp only [toSoftplusLayer, stackOutputs_numEdges, numEdges, Finset.mul_sum]
    refine Finset.sum_le_sum fun j _ => (logWeightedSumRow_numEdges_le (W j) (hc.2 j)).trans ?_
    refine Nat.mul_le_mul_left 6 (Finset.card_le_card fun i hi => ?_)
    simp only [posSupport, Finset.mem_filter, Finset.mem_univ, true_and] at hi ⊢
    exact hi.ne'
  | @prod a =>
    refine (Layer.numEdges_dense_le _ _).trans ?_
    change 1 * a ≤ 6 * a
    omega
  | seq c₁ c₂ ih₁ ih₂ | par c₁ c₂ ih₁ ih₂ | concat c₁ c₂ ih₁ ih₂ =>
    exact (Nat.add_le_add (ih₁ hc.1) (ih₂ hc.2)).trans_eq (Nat.mul_add 6 _ _).symm

/-- Exact log-space identity for `toSoftplusLayer`: on strictly positive inputs `x`,
`(c.toSoftplusLayer hc).eval (log ∘ x) j = log (c.eval x j)`. -/
theorem toSoftplusLayer_eval_log {a b : ℕ} (c : ArithCircuit ℝ a b) (hc : c.IsPositive)
    {x : Fin a → ℝ} (hx : ∀ i, 0 < x i) (j : Fin b) :
    (c.toSoftplusLayer hc).eval (fun i => Real.log (x i)) j = Real.log (c.eval x j) := by
  induction c with
  | identity => rfl
  | wsum W =>
    simp only [toSoftplusLayer, stackOutputs_eval, eval_wsum]
    exact logWeightedSumRow_eval_log (hc.1 j) (hc.2 j) hx
  | prod =>
    simp only [toSoftplusLayer, Layer.eval_dense, one_mul, Pi.zero_apply, add_zero, eval_prod]
    exact (Real.log_prod fun i _ => (hx i).ne').symm
  | seq c₁ c₂ ih₁ ih₂ =>
    simp only [toSoftplusLayer, Layer.eval_seq, eval_seq]
    have h1 : (c₁.toSoftplusLayer hc.1).eval (fun i => Real.log (x i)) =
        fun k => Real.log (c₁.eval x k) := funext fun k => ih₁ hc.1 hx k
    rw [h1]
    exact ih₂ hc.2 (eval_pos_of_isPositive hc.1 hx) j
  | par c₁ c₂ ih₁ ih₂ =>
    simp only [toSoftplusLayer, Layer.eval_par, eval_par]
    refine Fin.addCases (fun i => ?_) (fun i => ?_) j
    · simp only [Fin.append_left]
      exact ih₁ hc.1 (fun k => hx _) i
    · simp only [Fin.append_right]
      exact ih₂ hc.2 (fun k => hx _) i
  | concat c₁ c₂ ih₁ ih₂ =>
    simp only [toSoftplusLayer, Layer.eval_concat, eval_concat]
    refine Fin.addCases (fun i => ?_) (fun i => ?_) j
    · simp only [Fin.append_left]
      exact ih₁ hc.1 hx i
    · simp only [Fin.append_right]
      exact ih₂ hc.2 hx i

end ArithCircuit

/-- **Step 1 of Theorem 1 (Sharir–Shashua–Carleo 2022).** Every positive real arithmetic circuit
`c : ArithCircuit ℝ a b` compiles *exactly* into a native softplus `Layer a b` in log space, with
depth at most `c.depth * Nat.clog 2 c.maxFanIn`, at most `c.numEdges` softplus neurons, and at
most `6 * c.numEdges` edges. -/
theorem posAC_exact_softplus {a b : ℕ} (c : ArithCircuit ℝ a b) (hc : c.IsPositive) :
    ∃ net : Layer a b,
      net.IsSoftplus ∧
      net.depth ≤ c.depth * Nat.clog 2 c.maxFanIn ∧
      net.numNeurons ≤ c.numEdges ∧
      net.numEdges ≤ 6 * c.numEdges ∧
      ∀ (x : Fin a → ℝ), (∀ i, 0 < x i) → ∀ j : Fin b,
        net.eval (fun i => Real.log (x i)) j = Real.log (c.eval x j) :=
  ⟨c.toSoftplusLayer hc,
    c.toSoftplusLayer_isSoftplus hc,
    c.toSoftplusLayer_depth_le hc,
    c.toSoftplusLayer_numNeurons_le hc,
    c.toSoftplusLayer_numEdges_le hc,
    fun _ hx j => c.toSoftplusLayer_eval_log hc hx j⟩

end NTC
end RigorousNN
