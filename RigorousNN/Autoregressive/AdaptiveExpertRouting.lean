/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
module

public import RigorousNN.Autoregressive.SparseRoutingError
public import Mathlib.Data.List.FinRange
public import Mathlib.Data.List.Nodup
public import Mathlib.Data.List.Sort
public import Mathlib.Data.Finset.Max
import Mathlib.Tactic.Linarith

/-!
# Minimax expert evaluation under a fixed query budget

The router probabilities are known, while each expensive real-valued expert
must be queried. A deterministic algorithm can select its next expert based
on the values observed so far. When every expert lies in a common interval,
the minimax error with `k` evaluations is half its diameter times the mass
outside the `k` largest probabilities. This is half the worst-case error of
renormalizing the retained experts. Computing router scores is a separate cost.
-/

@[expose] public section

namespace RigorousNN.Autoregressive.SparseRouting

open Finset

variable {ι : Type*} [Fintype ι] [DecidableEq ι]

/-- Every retained probability dominates every discarded probability. -/
def TopSet (p : ι → ℝ) (s : Finset ι) : Prop := ∀ i ∈ s, ∀ j ∉ s, p j ≤ p i

omit [Fintype ι] [DecidableEq ι] in
/-- Keeping the largest probabilities maximizes total mass, including ties
and comparisons with smaller sets. -/
theorem TopSet.max_mass {p : ι → ℝ} {s : Finset ι} (hs : TopSet p s) (hp : ∀ i, 0 ≤ p i)
    (t : Finset ι) (hcard : t.card ≤ s.card) : mass p t ≤ mass p s := by
  classical
  have hc : (t \ s).card ≤ (s \ t).card := card_sdiff_le_card_sdiff_iff.mpr hcard
  have bound : mass p (t \ s) ≤ mass p (s \ t) := by
    rcases (t \ s).eq_empty_or_nonempty with ht | ht
    · rw [ht]
      exact sum_nonneg fun i _ => hp i
    obtain ⟨j,hj,hmax⟩ := exists_max_image _ p ht
    calc
      _ ≤ ∑ _i ∈ t \ s, p j := sum_le_sum fun i hi => hmax i hi
      _ = ((t \ s).card : ℝ) * p j := by simp
      _ ≤ ((s \ t).card : ℝ) * p j := mul_le_mul_of_nonneg_right (by exact_mod_cast hc) (hp j)
      _ = ∑ _i ∈ s \ t, p j := by simp
      _ ≤ _ := sum_le_sum fun i hi => hs i (mem_sdiff.mp hi).1 j (mem_sdiff.mp hj).2
  have hs' := sum_inter_add_sum_sdiff s t p
  have ht' := sum_inter_add_sum_sdiff t s p
  rw [inter_comm t s] at ht'
  unfold mass at *
  linarith

/-- Stable sorting of an indexed bank gives an executable top-`k` selector on
any ordered scalar scores, in particular integer and rational router logits. -/
def topIndices {α : Type*} [LinearOrder α] {n : ℕ} (f : Fin n → α) (k : ℕ) : Finset (Fin n) :=
  (((List.finRange n).mergeSort fun i j => decide (f j ≤ f i)).take k).toFinset

theorem topIndices_spec {α : Type*} [LinearOrder α] {n : ℕ} (f : Fin n → α) (k : ℕ) :
    (topIndices f k).card = min k n ∧ ∀ i ∈ topIndices f k, ∀ j ∉ topIndices f k, f j ≤ f i := by
  let cmp (i j : Fin n) := decide (f j ≤ f i)
  let l := (List.finRange n).mergeSort cmp
  have hperm : l.Perm (List.finRange n) := List.mergeSort_perm _ _
  have hsort : l.Pairwise (fun i j => f j ≤ f i) := by
    simpa [l,cmp] using List.pairwise_mergeSort (le := cmp)
      (fun a b c h₁ h₂ => by simpa only [cmp, decide_eq_true_eq] using
        (le_trans (of_decide_eq_true h₂) (of_decide_eq_true h₁)))
      (fun a b => by simp [cmp,le_total]) (List.finRange n)
  have hpair := (List.pairwise_append.mp ((List.take_append_drop k l).symm ▸ hsort)).2.2
  change (l.take k).toFinset.card = min k n ∧ _
  constructor
  · rw [List.toFinset_card_of_nodup, List.length_take, hperm.length_eq, List.length_finRange]
    exact (hperm.nodup_iff.mpr (List.nodup_finRange n)).sublist (List.take_sublist k l)
  · intro i hi j hj
    apply hpair i (List.mem_toFinset.mp hi)
    have hmem : j ∈ l := hperm.mem_iff.mpr (List.mem_finRange j)
    rw [← List.take_append_drop k l, List.mem_append] at hmem
    exact hmem.resolve_left fun h => hj (List.mem_toFinset.mpr h)

/-- A deterministic decision tree can stop early or query one expert and
choose its remaining queries after observing that real value. -/
inductive ExpertPlan (ι : Type*) : ℕ → Type _
  | stop {k : ℕ} (result : ℝ) : ExpertPlan ι k
  | ask {k : ℕ} (i : ι) (next : ℝ → ExpertPlan ι k) : ExpertPlan ι (k+1)

namespace ExpertPlan

variable {k : ℕ}

def run (v : ι → ℝ) : {k : ℕ} → ExpertPlan ι k → ℝ
  | _, .stop x => x
  | _, .ask i next => run v (next (v i))

omit [Fintype ι] [DecidableEq ι] in
theorem run_cast {k l : ℕ} (h : k = l) (v : ι → ℝ) (P : ExpertPlan ι k) :
    run v (h ▸ P) = run v P := by cases h; rfl

/-- Distinct expert indices evaluated along one execution. -/
def observed (v : ι → ℝ) : {k : ℕ} → ExpertPlan ι k → Finset ι
  | _, .stop _ => ∅
  | _, .ask i next => insert i (observed v (next (v i)))

omit [Fintype ι] in
theorem observed_card (v : ι → ℝ) (P : ExpertPlan ι k) : (observed v P).card ≤ k := by
  induction P with
  | stop => simp [observed]
  | ask i next ih => exact (card_insert_le ..).trans (Nat.add_le_add_right (ih (v i)) 1)

omit [Fintype ι] in
theorem run_eq_of_agrees (P : ExpertPlan ι k) (v w : ι → ℝ)
    (hw : ∀ i ∈ observed v P, w i = v i) : run w P = run v P := by
  induction P with
  | stop => rfl
  | ask i next ih =>
    have hi := hw i (mem_insert_self ..)
    simp only [run, hi]
    exact ih _ fun j hj => hw j (mem_insert_of_mem hj)

/-- Evaluate a fixed list of experts, reusing their actual probabilities and
adding a constant for the missing contribution. -/
def accumulate (p : ι → ℝ) (bias : ℝ) : (l : List ι) → ExpertPlan ι l.length
  | [] => .stop bias
  | i :: l => .ask i (fun x => accumulate p (bias + p i * x) l)

omit [Fintype ι] [DecidableEq ι] in
theorem run_accumulate (p v : ι → ℝ) (bias : ℝ) (l : List ι) :
    run v (accumulate p bias l) = bias + (l.map fun i => p i * v i).sum := by
  induction l generalizing bias with
  | nil => simp [accumulate, run]
  | cons i l ih => simp [accumulate, run, ih, add_assoc]

end ExpertPlan

/-- Half-diameter minimax error when only `k` expert *values* can be queried.
The probabilities are known to the algorithm and need not sum to one for this
weighted quadrature result. The attaining algorithm supplies the midpoint of
the allowed interval for the uncomputed contribution. -/
theorem adaptive_expert_minimax {p : ι → ℝ} (hp : ∀ i, 0 ≤ p i) (s : Finset ι)
    (hs : TopSet p s) {a b : ℝ} (hab : a ≤ b) :
    (∃ P : ExpertPlan ι s.card, ∀ v : ι → ℝ, (∀ i, a ≤ v i ∧ v i ≤ b) →
      |read p v - P.run v| ≤ (b-a) * mass p sᶜ / 2) ∧
    (∀ P : ExpertPlan ι s.card, ∃ v : ι → ℝ, (∀ i, a ≤ v i ∧ v i ≤ b) ∧
      (b-a) * mass p sᶜ / 2 ≤ |read p v - P.run v|) := by
  let mid := (a+b)/2
  have hmid : a ≤ mid ∧ mid ≤ b := by dsimp [mid]; constructor <;> linarith
  constructor
  · let bias := mid * mass p sᶜ
    let plan := ExpertPlan.accumulate p bias s.toList
    refine ⟨s.length_toList ▸ plan,fun v hv => ?_⟩
    have eval : (s.length_toList ▸ plan : ExpertPlan ι s.card).run v =
        bias + ∑ i ∈ s, p i * v i := by
      rw [ExpertPlan.run_cast, ExpertPlan.run_accumulate]
      simp
    rw [eval, read, ← sum_add_sum_compl s]
    have hrew : (∑ i ∈ sᶜ, p i * (v i - mid)) =
        (∑ i ∈ sᶜ, p i * v i) - bias := by
      simp [bias, mass, mul_sub, sum_sub_distrib, ← sum_mul, mul_comm mid]
    rw [show (∑ i ∈ s, p i * v i) + (∑ i ∈ sᶜ, p i * v i) -
      (bias + ∑ i ∈ s, p i * v i) = (∑ i ∈ sᶜ, p i * v i) - bias by ring, ← hrew]
    calc
      _ ≤ ∑ i ∈ sᶜ, |p i * (v i - mid)| := abs_sum_le_sum_abs _ _
      _ ≤ ∑ i ∈ sᶜ, p i * ((b-a)/2) := by
        apply sum_le_sum
        intro i _
        rw [abs_mul, abs_of_nonneg (hp i)]
        apply mul_le_mul_of_nonneg_left _ (hp i)
        dsimp [mid]
        exact abs_le.mpr ⟨by linarith [(hv i).1],by linarith [(hv i).2]⟩
      _ = _ := by rw [← sum_mul, ← mass]; ring
  · intro P
    let v₀ : ι → ℝ := fun _ => mid
    let t := P.observed v₀
    let fill (c : ℝ) (i : ι) := if i ∈ t then mid else c
    have same (c : ℝ) : P.run (fill c) = P.run v₀ :=
      P.run_eq_of_agrees _ _ fun i hi => ite_eq_left hi
    have total (c : ℝ) : read p (fill c) = mass p t * mid + mass p tᶜ * c := by
      rw [read, ← sum_add_sum_compl t]
      apply congrArg₂ (· + ·)
      · rw [mass, sum_mul]
        exact sum_congr rfl fun i hi => by simp [fill,hi]
      · rw [mass, sum_mul]
        exact sum_congr rfl fun i hi => by simp [fill,mem_compl.mp hi]
    have hτ : mass p sᶜ ≤ mass p tᶜ := by
      have ht := hs.max_mass hp t (P.observed_card v₀)
      linarith [mass_add_compl p s, mass_add_compl p t]
    have low : ∀ i, a ≤ fill a i ∧ fill a i ≤ b := by intro i; unfold fill; split <;> simp [*]
    have high : ∀ i, a ≤ fill b i ∧ fill b i ≤ b := by intro i; unfold fill; split <;> simp [*]
    by_cases h : (b-a)*mass p sᶜ/2 ≤ |read p (fill a) - P.run (fill a)|
    · exact ⟨fill a,low,h⟩
    · refine ⟨fill b,high,?_⟩
      rw [same, total] at h ⊢
      have htriangle := abs_sub_le (mass p t * mid + mass p tᶜ * b) (P.run v₀)
        (mass p t * mid + mass p tᶜ * a)
      rw [abs_sub_comm (P.run v₀)] at htriangle
      have diff : mass p t * mid + mass p tᶜ * b - (mass p t * mid + mass p tᶜ * a) =
          (b-a)*mass p tᶜ := by ring
      have hmass : 0 ≤ mass p tᶜ := sum_nonneg fun i _ => hp i
      rw [diff, abs_of_nonneg (mul_nonneg (sub_nonneg.mpr hab) hmass)] at htriangle
      linarith [mul_le_mul_of_nonneg_left hτ (sub_nonneg.mpr hab)]

end RigorousNN.Autoregressive.SparseRouting
