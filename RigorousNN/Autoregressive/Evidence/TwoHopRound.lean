/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
module

public import RigorousNN.Autoregressive.RetrievalEntropy
public import Mathlib.Analysis.MeanInequalities
public import Mathlib.Data.Fintype.Prod

/-!
# One parallel read batch versus two adaptive hops

Document i has a pointer p(i) into its own bank of K independent binary
labels. The query for i asks for its terminal label. A prefill can inspect
the complete pointer table and every label before choosing a finite state.

Once a candidate state is fixed, the parallel label addresses are fixed for
each question. Pool all label requests for all B possible questions together.
The decoder receives the complete pointer table and every pooled label for
free after making its selection. With at most k labels per individual query
the pooled table has at most Bk entries. A second adaptive round can use a
revealed pointer as the address of its single label request.
-/

@[expose] public section

namespace RigorousNN.Autoregressive.TwoHop

open scoped BigOperators

/-- Uniform expectation on a finite type. -/
noncomputable def avg {A : Type*} [Fintype A] (f : A → ℝ) : ℝ :=
  (∑ a, f a) / Fintype.card A

private theorem avg_const {A : Type*} [Fintype A] [Nonempty A] (v : ℝ) :
    avg (fun _ : A => v) = v := by simp [avg, Fintype.card_ne_zero]

private theorem avg_mono {A : Type*} [Fintype A] {f g : A → ℝ}
    (h : ∀ a, f a ≤ g a) : avg f ≤ avg g :=
  div_le_div_of_nonneg_right (Finset.sum_le_sum fun a _ => h a) (Nat.cast_nonneg _)

private theorem avg_nonneg {A : Type*} [Fintype A] {f : A → ℝ}
    (h : ∀ a, 0 ≤ f a) : 0 ≤ avg f :=
  div_nonneg (Finset.sum_nonneg fun a _ => h a) (Nat.cast_nonneg _)

private theorem avg_comm {A B : Type*} [Fintype A] [Fintype B] (f : A → B → ℝ) :
    avg (fun a => avg (f a)) = avg (fun b => avg (fun a => f a b)) := by
  simp only [avg, ← Finset.sum_div]
  rw [Finset.sum_comm]
  ring

private theorem avg_sum {A B : Type*} [Fintype A] [Fintype B] (f : A → B → ℝ) :
    avg (fun a => ∑ b, f a b) = ∑ b, avg (fun a => f a b) := by
  simp only [avg, Finset.sum_div]
  rw [Finset.sum_comm]

private theorem avg_equiv {A : Type*} [Fintype A] (e : A ≃ A) (f : A → ℝ) :
    avg (fun a => f (e a)) = avg f := by simp only [avg, Equiv.sum_comp]

private theorem avg_prod_pi {I A : Type*} [Fintype I] [DecidableEq I] [Fintype A]
    (f : I → A → ℝ) : avg (fun a : I → A => ∏ i, f i (a i)) = ∏ i, avg (f i) := by
  simp only [avg, ← Fintype.prod_sum, Finset.prod_div_distrib, Finset.prod_const, Finset.card_univ,
    Fintype.card_fun, Nat.cast_pow]

/-- The decoder observes labels only inside the state-selected pool. The
pool is described one row at a time so that its total size can be accounted. -/
structure ParallelReader (I K S : Type*) where
  pool : S → I → Finset K
  decode : (s : S) → (I → K) → ((i : I) → pool s i → Bool) → I → Bool

/-- Evaluate once the state has selected the pool and the pointers arrive. -/
def ParallelReader.eval {I K S : Type*} (reader : ParallelReader I K S)
    (s : S) (p : I → K) (y : I → K → Bool) (i : I) : Bool :=
  reader.decode s p (fun j b => y j b.val) i

/-- A correct output has weight one and an incorrect output has weight τ. -/
def score (τ : ℝ) (a b : Bool) : ℝ := if a = b then 1 else τ

/-- Row-i target is the value at the pointer. -/
def terminal {I K : Type*} (p : I → K) (y : I → K → Bool) (i : I) := y i (p i)

/-- Scores multiply, so the product equals τ to the total error count. -/
def jointScore {I K S : Type*} [Fintype I] (reader : ParallelReader I K S)
    (s : S) (p : I → K) (y : I → K → Bool) (τ : ℝ) : ℝ :=
  ∏ i, score τ (terminal p y i) (reader.eval s p y i)

private def flipMiss {I K : Type*} [DecidableEq K] (U : I → Finset K) (p : I → K)
    (b : I → Bool) (y : I → K → Bool) (i : I) (j : K) : Bool :=
  if j = p i ∧ j ∉ U i then Bool.xor (y i j) (b i) else y i j

private theorem flipMiss_involutive {I K : Type*} [DecidableEq K] (U : I → Finset K)
    (p : I → K) (b : I → Bool) : Function.Involutive (flipMiss U p b) := by
  intro y
  funext i j
  by_cases h : j = p i ∧ j ∉ U i
  · simp only [flipMiss, ite_eq_left h]
    cases y i j <;> cases b i <;> rfl
  · simp [flipMiss, h]

private theorem eval_flipMiss {I K S : Type*} [DecidableEq K] (reader : ParallelReader I K S)
    (s : S) (p : I → K) (b : I → Bool) (y : I → K → Bool) :
    reader.eval s p (flipMiss (reader.pool s) p b y) = reader.eval s p y := by
  have he : (fun (j : I) (v : reader.pool s j) => flipMiss (reader.pool s) p b y j v.val) =
      (fun (j : I) (v : reader.pool s j) => y j v.val) := by
    funext j v
    simp [flipMiss, v.property]
  funext i
  exact congrArg (fun z => reader.decode s p z i) he

private theorem score_nonneg (τ : ℝ) (hτ : 0 ≤ τ) (a b : Bool) : 0 ≤ score τ a b := by
  by_cases h : a = b <;> simp [score, h, hτ]

private theorem mean_bits {a b : Bool} (τ : ℝ) :
    avg (fun v => score τ (Bool.xor a v) b) = (1 + τ) / 2 := by
  cases a <;> cases b <;> simp [avg, score] <;> ring

/-- With pointers fixed, each unprobed terminal is an independent fair bit,
even if all pooled labels and all pointers are revealed to every decoder. -/
theorem fixed_pointers_bound {I K S : Type*} [Fintype I] [DecidableEq I]
    [Fintype K] [DecidableEq K] (reader : ParallelReader I K S) (s : S) (p : I → K)
    (τ : ℝ) (hτ : 0 ≤ τ) (hτ₁ : τ ≤ 1) :
    avg (fun y => jointScore reader s p y τ) ≤
      ∏ i, if p i ∈ reader.pool s i then 1 else (1+τ)/2 := by
  classical
  let F (y : I → K → Bool) := jointScore reader s p y τ
  let U := reader.pool s
  have hinv (b : I → Bool) : avg (fun y => F (flipMiss U p b y)) = avg F :=
    avg_equiv (flipMiss_involutive U p b).toPerm F
  have hpoint (y : I → K → Bool) : avg (fun b => F (flipMiss U p b y)) ≤
      ∏ i, if p i ∈ U i then 1 else (1+τ)/2 := by
    let f (i : I) (v : Bool) := if p i ∈ U i then score τ (y i (p i)) (reader.eval s p y i)
      else score τ (Bool.xor (y i (p i)) v) (reader.eval s p y i)
    have he (b : I → Bool) : F (flipMiss U p b y) = ∏ i, f i (b i) := by
      change (∏ i, score τ (terminal p (flipMiss U p b y) i)
        (reader.eval s p (flipMiss (reader.pool s) p b y) i)) = _
      rw [eval_flipMiss]
      apply Finset.prod_congr rfl
      intro i _
      by_cases hi : p i ∈ U i <;> simp [f, terminal, flipMiss, hi]
    simp_rw [he]
    rw [avg_prod_pi]
    refine Finset.prod_le_prod₀ (fun i _ => avg_nonneg fun v => ?_) (fun i _ => ?_)
    · dsimp [f]
      split_ifs <;> apply score_nonneg _ hτ
    · by_cases hi : p i ∈ U i
      · by_cases h : y i (p i) = reader.eval s p y i <;> simp [f, hi, avg_const, score, h, hτ₁]
      · simp [f, hi, mean_bits]
  calc
    avg F = avg (fun y => avg (fun b => F (flipMiss U p b y))) := by
      rw [avg_comm]
      simp only [hinv, avg_const]
    _ ≤ avg (fun _ : I → K → Bool => ∏ i, if p i ∈ U i then 1 else (1+τ)/2) := avg_mono hpoint
    _ = _ := avg_const _

private theorem avg_hit {K : Type*} [Fintype K] [Nonempty K] [DecidableEq K] (U : Finset K)
    (w : ℝ) : avg (fun j => if j ∈ U then 1 else w) =
      w + (1-w) * (U.card / (Fintype.card K : ℝ)) := by
  have hK : (Fintype.card K : ℝ) ≠ 0 := by exact_mod_cast Fintype.card_ne_zero
  have he (j : K) : (if j ∈ U then (1 : ℝ) else w) = w + (if j ∈ U then 1-w else 0) := by
    by_cases h : j ∈ U <;> simp [h]
  simp [avg, he, Finset.sum_add_distrib]
  field_simp

private theorem prod_le_avg_pow {I : Type*} [Fintype I] [Nonempty I]
    (z : I → ℝ) (hz : ∀ i, 0 ≤ z i) : (∏ i, z i) ≤ avg z ^ Fintype.card I := by
  have hI : (0 : ℝ) < Fintype.card I := by exact_mod_cast Fintype.card_pos
  have h := Real.geom_mean_le_arith_mean Finset.univ (fun _ : I => (1 : ℝ)) z
    (by intros; positivity) (by simpa using hI) (fun i _ => hz i)
  simp only [Real.rpow_one, Finset.sum_const, Finset.card_univ, nsmul_eq_mul, mul_one,
    one_mul] at h
  have hn : 0 ≤ ∏ i, z i := Finset.prod_nonneg fun i _ => hz i
  have hp := pow_le_pow_left₀ (Real.rpow_nonneg hn _) h (Fintype.card I)
  rw [← Real.rpow_natCast, ← Real.rpow_mul hn, inv_mul_cancel₀ hI.ne', Real.rpow_one] at hp
  exact hp

/-- For 0 ≤ k ≤ K, this is the generating function of a static row reader
which reads k distinct labels, answers a hit exactly and guesses on a miss.
At τ=0 it is the reader's probability of answering a uniform row correctly. -/
noncomputable def rowMoment (K k : ℕ) (τ : ℝ) : ℝ :=
  (1+τ)/2 + (1 - (1+τ)/2) * (k / (K : ℝ))

/-- With one fixed prefill state, a budget of Bk pooled labels bounds the
moment by B independent row factors. Highly uneven placement is permitted. -/
theorem fixed_state_moment {I K S : Type*} [Fintype I] [DecidableEq I] [Nonempty I]
    [Fintype K] [DecidableEq K] [Nonempty K] (reader : ParallelReader I K S)
    (s : S) (k : ℕ) (budget : (∑ i, (reader.pool s i).card) ≤ Fintype.card I * k)
    (τ : ℝ) (hτ : 0 ≤ τ) (hτ₁ : τ ≤ 1) :
    avg (fun p => avg (fun y => jointScore reader s p y τ)) ≤
      rowMoment (Fintype.card K) k τ ^ Fintype.card I := by
  classical
  let w := (1+τ)/2
  let z (i : I) := w + (1-w) * ((reader.pool s i).card / (Fintype.card K : ℝ))
  have hK : (0 : ℝ) < Fintype.card K := by exact_mod_cast Fintype.card_pos
  have hI : (0 : ℝ) < Fintype.card I := by exact_mod_cast Fintype.card_pos
  have hw : 0 ≤ w := by dsimp [w]; linarith
  have hw' : 0 ≤ 1-w := by dsimp [w]; linarith
  have hz (i : I) : 0 ≤ z i := add_nonneg hw (mul_nonneg hw' (by positivity))
  have hbudget : (∑ i, ((reader.pool s i).card : ℝ)) ≤ (Fintype.card I : ℝ) * k := by
    exact_mod_cast budget
  have havg : avg z ≤ rowMoment (Fintype.card K) k τ := by
    unfold avg
    apply (div_le_iff₀ hI).mpr
    change (∑ i, (w + (1-w) * ((reader.pool s i).card / (Fintype.card K : ℝ)))) ≤
      (w + (1-w) * (k / (Fintype.card K : ℝ))) * Fintype.card I
    simp only [Finset.sum_add_distrib, Finset.sum_const, Finset.card_univ, nsmul_eq_mul,
      ← Finset.mul_sum, ← Finset.sum_div]
    calc
      _ ≤ (Fintype.card I : ℝ) * w + (1-w) * ((Fintype.card I * (k : ℝ)) / Fintype.card K) :=
        add_le_add le_rfl (mul_le_mul_of_nonneg_left (div_le_div_of_nonneg_right hbudget hK.le) hw')
      _ = _ := by ring
  calc
    _ ≤ avg (fun p : I → K => ∏ i, if p i ∈ reader.pool s i then 1 else w) :=
      avg_mono fun p => fixed_pointers_bound reader s p τ hτ hτ₁
    _ = ∏ i, z i := by
      rw [avg_prod_pi (fun i j => if j ∈ reader.pool s i then 1 else w)]
      simp only [avg_hit, z]
    _ ≤ avg z ^ Fintype.card I := prod_le_avg_pow z hz
    _ ≤ _ := pow_le_pow_left₀ (avg_nonneg hz) havg _

/-- A state chosen after seeing every pointer and value can multiply the
one-batch generating-function bound by at most the number of states. -/
theorem cached_moment {I K S : Type*} [Fintype I] [DecidableEq I] [Nonempty I]
    [Fintype K] [DecidableEq K] [Nonempty K] [Fintype S] (reader : ParallelReader I K S)
    (encode : (I → K) → (I → K → Bool) → S) (k : ℕ)
    (budget : ∀ s, (∑ i, (reader.pool s i).card) ≤ Fintype.card I * k)
    (τ : ℝ) (hτ : 0 ≤ τ) (hτ₁ : τ ≤ 1) :
    avg (fun p => avg (fun y => jointScore reader (encode p y) p y τ)) ≤
      Fintype.card S * rowMoment (Fintype.card K) k τ ^ Fintype.card I := by
  have hs (p : I → K) (y : I → K → Bool) :
      jointScore reader (encode p y) p y τ ≤ ∑ s, jointScore reader s p y τ :=
    Finset.single_le_sum (f := fun s => jointScore reader s p y τ)
      (fun s _ => Finset.prod_nonneg (fun i _ => score_nonneg _ hτ _ _))
      (Finset.mem_univ (encode p y))
  calc
    _ ≤ avg (fun p => avg (fun y => ∑ s, jointScore reader s p y τ)) :=
      avg_mono fun p => avg_mono (hs p)
    _ = ∑ s, avg (fun p => avg (fun y => jointScore reader s p y τ)) := by
      simp_rw [avg_sum]
    _ ≤ ∑ _ : S, rowMoment (Fintype.card K) k τ ^ Fintype.card I :=
      Finset.sum_le_sum fun s _ => fixed_state_moment reader s k (budget s) τ hτ hτ₁
    _ = _ := by simp

/-- Convert arbitrary per-question batches, which may read across documents,
to the rowwise pooled table seen by the stronger decoder. -/
def pooledBatch {I K : Type*} [Fintype I] [DecidableEq I] [Fintype K] [DecidableEq K]
    (batch : I → Finset (I × K)) (i : I) : Finset K :=
  Finset.univ.filter fun j => (i,j) ∈ Finset.univ.biUnion batch

/-- Pooling cross-document batches cannot spend more than Bk total labels. -/
theorem pooledBatch_budget {I K : Type*} [Fintype I] [DecidableEq I] [Fintype K] [DecidableEq K]
    (batch : I → Finset (I × K)) (k : ℕ) (hb : ∀ i, (batch i).card ≤ k) :
    (∑ i, (pooledBatch batch i).card) ≤ Fintype.card I * k := by
  classical
  let U := Finset.univ.biUnion batch
  have htot : (∑ i, (pooledBatch batch i).card) = U.card := by
    change (∑ i, (Finset.univ.filter (fun j => (i,j) ∈ U)).card) = _
    simp only [Finset.card_filter]
    rw [← Fintype.sum_prod_type (fun a : I × K => if a ∈ U then (1 : ℕ) else 0)]
    simp
  rw [htot]
  calc
    _ ≤ ∑ i, (batch i).card := Finset.card_biUnion_le
    _ ≤ ∑ _ : I, k := Finset.sum_le_sum fun i _ => hb i
    _ = _ := by simp

/-- Number of erroneous terminal answers when the chosen state serves all
possible row queries. -/
def errorCount {I K S : Type*} [Fintype I] (reader : ParallelReader I K S)
    (s : S) (p : I → K) (y : I → K → Bool) : ℕ :=
  (Finset.univ.filter fun i => terminal p y i ≠ reader.eval s p y i).card

theorem jointScore_eq_pow {I K S : Type*} [Fintype I] (reader : ParallelReader I K S)
    (s : S) (p : I → K) (y : I → K → Bool) (τ : ℝ) :
    jointScore reader s p y τ = τ ^ errorCount reader s p y := by
  classical
  simp only [jointScore, errorCount, ← Finset.prod_const, Finset.prod_filter, score, ite_not]

/-- Fraction of pointer/label contexts for which every terminal query is
answered correctly by the same finite prefill. -/
noncomputable def perfectFraction {I K S : Type*} [Fintype I] [DecidableEq I]
    [Fintype K] [DecidableEq K] (reader : ParallelReader I K S)
    (encode : (I → K) → (I → K → Bool) → S) : ℝ :=
  avg (fun p => avg (fun y => if errorCount reader (encode p y) p y = 0 then 1 else 0))

/-- The probability of a perfect answer table is bounded at every cache size,
including when the cache jointly compresses routing choices and target bits. -/
theorem perfectFraction_le {I K S : Type*} [Fintype I] [DecidableEq I] [Nonempty I]
    [Fintype K] [DecidableEq K] [Nonempty K] [Fintype S] (reader : ParallelReader I K S)
    (encode : (I → K) → (I → K → Bool) → S) (k : ℕ)
    (budget : ∀ s, (∑ i, (reader.pool s i).card) ≤ Fintype.card I * k) :
    perfectFraction reader encode ≤
      Fintype.card S * (((1 : ℝ) + k / (Fintype.card K : ℝ)) / 2) ^ Fintype.card I := by
  have h := cached_moment reader encode k budget 0 le_rfl (by norm_num)
  have hs (p : I → K) (y : I → K → Bool) : jointScore reader (encode p y) p y 0 =
      if errorCount reader (encode p y) p y = 0 then 1 else 0 := by
    rw [jointScore_eq_pow]
    by_cases he : errorCount reader (encode p y) p y = 0 <;> simp [he]
  have hm : rowMoment (Fintype.card K) k 0 = ((1 : ℝ) + k / (Fintype.card K : ℝ)) / 2 := by
    unfold rowMoment
    ring
  simpa only [perfectFraction, hs, hm] using h

/-- The zero-cache two-round decoder issues exactly one pointer request,
then asks for the label at its reply. -/
def twoRound {I K : Type*} (getPointer : I → K) (getLabel : I → K → Bool) (i : I) : Bool :=
  let next := getPointer i
  getLabel i next

/-- The adaptive two-round decoder answers every possible context and query. -/
theorem twoRound_correct {I K : Type*} (p : I → K) (y : I → K → Bool) (i : I) :
    twoRound p y i = terminal p y i := rfl

private theorem avg_product {A B : Type*} [Fintype A] [Fintype B] (f : A → B → ℝ) :
    avg (fun v : A × B => f v.1 v.2) = avg (fun a => avg (f a)) := by
  simp only [avg, Fintype.sum_prod_type, Fintype.card_prod, Nat.cast_mul, ← Finset.sum_div]
  ring

private theorem avg_log_le_log_avg {A : Type*} [Fintype A] [Nonempty A]
    (f : A → ℝ) (hf : ∀ a, 0 < f a) : avg (fun a => Real.log (f a)) ≤ Real.log (avg f) := by
  let w := (Fintype.card A : ℝ)⁻¹
  have hw : 0 < w := inv_pos.mpr (by exact_mod_cast Fintype.card_pos)
  have hsum : ∑ _ : A, w = 1 := by simp [w, Fintype.card_ne_zero]
  have hj := strictConcaveOn_log_Ioi.concaveOn.le_map_sum (t := Finset.univ)
    (w := fun _ : A => w) (p := f) (fun _ _ => hw.le) hsum (fun a _ => hf a)
  simpa only [avg, w, smul_eq_mul, ← Finset.mul_sum, div_eq_inv_mul] using hj

/-- Mean error count on all independent uniformly sampled pointers and labels.
Dividing by the number of documents gives the error of a uniform query. -/
noncomputable def meanErrors {I K S : Type*} [Fintype I] [DecidableEq I]
    [Fintype K] [DecidableEq K] (reader : ParallelReader I K S)
    (encode : (I → K) → (I → K → Bool) → S) : ℝ :=
  avg (fun p => avg (fun y => (errorCount reader (encode p y) p y : ℝ)))

/-- A variational memory lower bound for any error threshold and any
positive moment parameter at most one. -/
theorem meanError_log_bound {I K S : Type*} [Fintype I] [DecidableEq I] [Nonempty I]
    [Fintype K] [DecidableEq K] [Nonempty K] [Fintype S] (reader : ParallelReader I K S)
    (encode : (I → K) → (I → K → Bool) → S) (k : ℕ)
    (budget : ∀ s, (∑ i, (reader.pool s i).card) ≤ Fintype.card I * k)
    (τ : ℝ) (hτ : 0 < τ) (hτ₁ : τ ≤ 1) :
    meanErrors reader encode * Real.log τ -
        Fintype.card I * Real.log (rowMoment (Fintype.card K) k τ) ≤
      Real.log (Fintype.card S) := by
  classical
  let X := (I → K) × (I → K → Bool)
  let errors (v : X) := errorCount reader (encode v.1 v.2) v.1 v.2
  let z (v : X) := τ ^ errors v
  have hz (v : X) : 0 < z v := pow_pos hτ _
  have hpos : 0 < avg z := div_pos
    (Finset.sum_pos (fun v _ => hz v) Finset.univ_nonempty) (by exact_mod_cast Fintype.card_pos)
  have hcap : avg z ≤ (Fintype.card S : ℝ) * rowMoment (Fintype.card K) k τ ^ Fintype.card I := by
    rw [show avg z = avg (fun p => avg (fun y => τ ^ errorCount reader (encode p y) p y)) from
      avg_product (fun (p : I → K) (y : I → K → Bool) => τ ^ errorCount reader (encode p y) p y)]
    simpa only [jointScore_eq_pow] using cached_moment reader encode k budget τ hτ.le hτ₁
  have hlog := (avg_log_le_log_avg z hz).trans (Real.log_le_log hpos hcap)
  have hzlog : avg (fun v => Real.log (z v)) = meanErrors reader encode * Real.log τ := by
    change avg (fun v : X => Real.log (τ ^ errors v)) = _
    simp only [Real.log_pow, avg, ← Finset.sum_mul]
    rw [← div_mul_eq_mul_div, show (∑ v : X, (errors v : ℝ)) / Fintype.card X =
      meanErrors reader encode from avg_product
        (fun (p : I → K) (y : I → K → Bool) => (errorCount reader (encode p y) p y : ℝ))]
  have hS : (Fintype.card S : ℝ) ≠ 0 := by
    have : Nonempty S := ⟨encode (fun _ => Classical.choice ‹Nonempty K›) (fun _ _ => false)⟩
    exact_mod_cast Fintype.card_ne_zero
  have hm : 0 < rowMoment (Fintype.card K) k τ := by
    unfold rowMoment
    have h₀ : 0 < (1+τ)/2 := by linarith
    have h₁ : 0 ≤ 1 - (1+τ)/2 := by linarith
    exact add_pos_of_pos_of_nonneg h₀ (mul_nonneg h₁ (by positivity))
  rw [hzlog, Real.log_mul hS (pow_ne_zero _ hm.ne'), Real.log_pow] at hlog
  linarith

/-- The row error rate of a zero-cache static batch which always answers
every fetched terminal correctly and guesses a fair bit on misses. -/
noncomputable def missError (K k : ℕ) : ℝ := (1 - k / (K : ℝ)) / 2

/-- Binary relative entropy in nats, for the interior probabilities used below. -/
noncomputable def binaryKL (e q : ℝ) : ℝ :=
    e * Real.log (e / q) + (1-e) * Real.log ((1-e) / (1-q))

/-- Average error ε at or below the one-batch no-cache rate q costs at least
B·D(ε||q) nats of prefill, including a finite independent shared random seed. -/
theorem randomized_twoHop_distortion {I K S Seed : Type*} [Fintype I] [DecidableEq I]
    [Nonempty I] [Fintype K] [DecidableEq K] [Nonempty K] [Fintype S] [Fintype Seed]
    (reader : Seed → ParallelReader I K S) (encode : Seed → (I → K) → (I → K → Bool) → S) (k : ℕ)
    (budget : ∀ c s, (∑ i, ((reader c).pool s i).card) ≤ Fintype.card I * k)
    (μ : Seed → ℝ) (hμ : ∀ c, 0 ≤ μ c) (hμ₁ : ∑ c, μ c = 1)
    (ε : ℝ) (hε : 0 < ε) (hεq : ε ≤ missError (Fintype.card K) k)
    (hmean : ∑ c, μ c * meanErrors (reader c) (encode c) ≤ Fintype.card I * ε) :
    Fintype.card I * binaryKL ε (missError (Fintype.card K) k) ≤ Real.log (Fintype.card S) := by
  let q := missError (Fintype.card K) k
  have hqpos : 0 < q := hε.trans_le hεq
  have hq : q < 1 := by
    dsimp [q, missError]
    have h₀ : 0 ≤ (k : ℝ) / Fintype.card K := by positivity
    linarith
  have hε₁ : ε < 1 := lt_of_le_of_lt hεq hq
  let τ := ε * (1-q) / ((1-ε)*q)
  have hτ : 0 < τ := div_pos (mul_pos hε (sub_pos.mpr hq)) (mul_pos (sub_pos.mpr hε₁) hqpos)
  have hτ₁ : τ ≤ 1 := by
    apply (div_le_iff₀ (mul_pos (sub_pos.mpr hε₁) hqpos)).mpr
    change ε ≤ q at hεq
    nlinarith
  have hlogτ : Real.log τ ≤ 0 := Real.log_nonpos hτ.le hτ₁
  have hm : rowMoment (Fintype.card K) k τ = (1-q) / (1-ε) := by
    calc
      _ = 1-q+q*τ := by unfold rowMoment; dsimp [q, missError]; ring
      _ = _ := by dsimp [τ]; field_simp [hqpos.ne', (sub_pos.mpr hε₁).ne']; ring
  have hτlog : Real.log τ = Real.log ε + Real.log (1-q) - Real.log (1-ε) - Real.log q := by
    rw [show τ = _ from rfl, Real.log_div (mul_ne_zero hε.ne' (sub_pos.mpr hq).ne')
      (mul_ne_zero (sub_pos.mpr hε₁).ne' hqpos.ne'), Real.log_mul hε.ne' (sub_pos.mpr hq).ne',
      Real.log_mul (sub_pos.mpr hε₁).ne' hqpos.ne']
    ring
  have hsum := Finset.sum_le_sum (s := Finset.univ) fun c _ => mul_le_mul_of_nonneg_left
    (meanError_log_bound (reader c) (encode c) k (budget c) τ hτ hτ₁) (hμ c)
  simp only [mul_sub, ← mul_assoc, Finset.sum_sub_distrib, ← Finset.sum_mul, hμ₁, one_mul] at hsum
  have he := mul_le_mul_of_nonpos_right hmean hlogτ
  have hfinal : (Fintype.card I : ℝ) * ε * Real.log τ -
      Fintype.card I * Real.log (rowMoment (Fintype.card K) k τ) ≤ Real.log (Fintype.card S) := by
    linarith
  rw [hm, hτlog, Real.log_div (sub_pos.mpr hq).ne' (sub_pos.mpr hε₁).ne'] at hfinal
  unfold binaryKL
  rw [Real.log_div hε.ne' hqpos.ne', Real.log_div (sub_pos.mpr hε₁).ne' (sub_pos.mpr hq).ne']
  linarith

/-- An exact one-batch implementation needs at least the reciprocal of the
per-state perfect fraction. This integer form avoids logarithms and division. -/
theorem exact_state_volume {I K S : Type*} [Fintype I] [Nonempty I]
    [Fintype K] [Nonempty K] [Fintype S] (reader : ParallelReader I K S)
    (encode : (I → K) → (I → K → Bool) → S) (k : ℕ)
    (budget : ∀ s, (∑ i, (reader.pool s i).card) ≤ Fintype.card I * k)
    (correct : ∀ p y i, reader.eval (encode p y) p y i = terminal p y i) :
    (2 * Fintype.card K) ^ Fintype.card I ≤
      Fintype.card S * (Fintype.card K + k) ^ Fintype.card I := by
  classical
  have he (p : I → K) (y : I → K → Bool) : errorCount reader (encode p y) p y = 0 := by
    simp [errorCount, correct]
  have h := perfectFraction_le reader encode k budget
  simp only [perfectFraction, he, ↓reduceIte, avg_const] at h
  have hK : (0 : ℝ) < Fintype.card K := by exact_mod_cast Fintype.card_pos
  have hp : ((1 : ℝ) + k / (Fintype.card K : ℝ)) / 2 =
      (Fintype.card K + (k : ℝ)) / (2 * Fintype.card K) := by field_simp
  rw [hp, div_pow, ← mul_div_assoc] at h
  have h' := (le_div_iff₀ (pow_pos (mul_pos (by norm_num : 0 < (2 : ℝ)) hK) _)).mp h
  simp only [one_mul] at h'
  exact_mod_cast h'

end RigorousNN.Autoregressive.TwoHop
