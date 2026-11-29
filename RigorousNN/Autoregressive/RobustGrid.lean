/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
module

public import RigorousNN.Autoregressive.UniversalGrid
import Mathlib.Analysis.Complex.ExponentialBounds

/-!
# Numerical robustness of an unbounded discrete softmax rollout

The three grid heads tolerate simultaneous additive errors of one in every
positional logit and an eighth in each returned scalar average. The error may
depend on the whole generated prefix and the requested address. The existing
ReLU ramps restore the exact one-hot bits before the next token is selected,
so the bounds apply to every generated token with no loss over time.
-/

@[expose] public section

namespace RigorousNN.Autoregressive.GridTransformer

open GridRetrieval GridSchedule

private lemma exp_two_upper : 7 * Real.exp 2 ≤ 52 := by
  rw [show (2 : ℝ) = ((2 : ℕ) : ℝ) * 1 by norm_num, Real.exp_nat_mul]
  calc
    _ ≤ 7 * (68 / 25 : ℝ) ^ 2 := by gcongr; linarith [Real.exp_one_lt_d9]
    _ ≤ _ := by norm_num

private theorem perturbed_mass {ι : Type*} [Fintype ι] [DecidableEq ι] (w : ι)
    (score logit : ι → ℝ)
    (hm : 52 * ∑ j ∈ Finset.univ.erase w, Real.exp (score j) ≤ Real.exp (score w))
    (herr : ∀ j, |logit j - score j| ≤ 1) :
    7 * ∑ j ∈ Finset.univ.erase w, Real.exp (logit j) ≤ Real.exp (logit w) := by
  let scale := Real.exp (logit w + 2 - score w)
  have hs : 0 < scale := Real.exp_pos _
  have he : scale * Real.exp (score w) = Real.exp (logit w) * Real.exp 2 := by
    simp only [scale, ← Real.exp_add]
    congr 1
    ring
  have hsum : (∑ j ∈ Finset.univ.erase w, Real.exp (logit j)) ≤
      scale * ∑ j ∈ Finset.univ.erase w, Real.exp (score j) := by
    rw [Finset.mul_sum]
    refine Finset.sum_le_sum fun j _ => ?_
    rw [show scale = _ from rfl, ← Real.exp_add]
    apply Real.exp_le_exp.mpr
    linarith [(abs_le.mp (herr j)).2, (abs_le.mp (herr w)).1]
  have h1 := mul_le_mul_of_nonneg_left hm hs.le
  have h2 := mul_le_mul_of_nonneg_left exp_two_upper (Real.exp_pos (logit w)).le
  rw [he] at h1
  linarith only [h1, h2, hsum]

private theorem robust_bit {ι : Type*} [Fintype ι] [DecidableEq ι] (w : ι)
    (logit : ι → ℝ) (bit : ι → Prop) [DecidablePred bit] (read : ℝ)
    (hm : 7 * ∑ j ∈ Finset.univ.erase w, Real.exp (logit j) ≤ Real.exp (logit w))
    (herr : |read - softmaxAverage logit (fun j => if bit j then 1 else 0)| ≤ 1 / 8) :
    bitRamp read = if bit w then 1 else 0 := by
  let wt j := Real.exp (logit j)
  let term j := wt j * (if bit j then 1 else 0)
  have hsum := Finset.add_sum_erase Finset.univ wt (Finset.mem_univ w)
  have htsum := Finset.add_sum_erase Finset.univ term (Finset.mem_univ w)
  have hpos : 0 < ∑ j, wt j := (Real.exp_pos (logit w)).trans_le
    (Finset.single_le_sum (fun j _ => (Real.exp_pos (logit j)).le) (Finset.mem_univ w))
  change 7 * ∑ j ∈ Finset.univ.erase w, wt j ≤ wt w at hm
  change |read - (∑ j, term j) / ∑ j, wt j| ≤ 1 / 8 at herr
  by_cases hb : bit w
  · rw [ite_eq_left hb]
    have hw : term w = wt w := by simp [term, hb]
    have htail : 0 ≤ ∑ j ∈ Finset.univ.erase w, term j := Finset.sum_nonneg fun j _ => by
      dsimp [term, wt]; split <;> positivity
    have hav : 7 / 8 ≤ (∑ j, term j) / ∑ j, wt j :=
      (le_div_iff₀ hpos).mpr (by linarith only [hsum, htsum, htail, hw, hm])
    exact bitRamp_of_three_quarters_le (by linarith [((abs_le.mp herr).1)])
  · rw [ite_eq_right hb]
    have hw : term w = 0 := by simp [term, hb]
    have htail : (∑ j ∈ Finset.univ.erase w, term j) ≤ ∑ j ∈ Finset.univ.erase w, wt j :=
      Finset.sum_le_sum fun j _ => by dsimp [term, wt]; split <;> simp [(Real.exp_pos _).le]
    have hav : (∑ j, term j) / ∑ j, wt j ≤ 1 / 8 :=
      (div_le_iff₀ hpos).mpr (by linarith only [hsum, htsum, htail, hw, hm])
    exact bitRamp_of_le_quarter (by linarith [((abs_le.mp herr).2)])

/-- Errors at one address may depend on every token in the prefix. The score
function is shared by the value coordinates, as in a single attention head. -/
structure ApproximateReads (A : Type*) [DecidableEq A] (w : ℕ) (hw : 0 < w) (blank : A) where
  logit : {k : ℕ} → (Fin k → A) → ℤ × ℤ → Fin (k + 1) → ℝ
  read : {k : ℕ} → (Fin k → A) → ℤ × ℤ → A → ℝ
  logit_error : ∀ {k} (letters : Fin k → A) p j, |logit letters p j -
    (∑ i, fixedQuery p i * key (fun j : Fin k => (atSlot hw j.val).point) j i)| ≤ 1
  read_error : ∀ {k} (letters : Fin k → A) p a, |read letters p a -
    softmaxAverage (logit letters p)
      (fun j => if Fin.cases blank letters j = a then 1 else 0)| ≤ 1 / 8

/-- Even simultaneous adversarial errors at both stages leave the recovered bits
exact on every prefix, whether or not the queried address is present. -/
theorem approximateRead_exact {A : Type*} [DecidableEq A] {w k : ℕ} {hw : 0 < w} {blank : A}
    (approx : ApproximateReads A w hw blank) (letters : Fin k → A) (p : ℤ × ℤ) (a : A) :
    bitRamp (approx.read letters p a) =
      fixedSymbolBit p (fun j : Fin k => (atSlot hw j.val).point) letters blank a := by
  let pos (j : Fin k) := (atSlot hw j.val).point
  have hinj : Function.Injective pos := (position_injective hw).comp Fin.val_injective
  let score j := 36 * (rawScore p pos j : ℝ)
  have herr (j : Fin (k + 1)) : |approx.logit letters p j - score j| ≤ 1 := by
    simpa only [fixed_dot_score, score, pos] using approx.logit_error letters p j
  have hgood (v : Fin (k + 1))
      (hm : 52 * ∑ j ∈ Finset.univ.erase v, Real.exp (score j) ≤ Real.exp (score v)) :
      bitRamp (approx.read letters p a) = if Fin.cases blank letters v = a then 1 else 0 := by
    exact robust_bit v (approx.logit letters p) (fun j => Fin.cases blank letters j = a) _
      (perturbed_mass v score _ hm herr) (approx.read_error letters p a)
  by_cases hex : ∃ j, pos j = p
  · obtain ⟨j,hj⟩ := hex
    rw [fixedSymbolBit_hit p pos letters blank a hinj j hj]
    by_cases ha : letters j = a <;>
      simpa [ha] using hgood j.succ (fixed_mass_hit p pos hinj j hj)
  · have hmiss := fun j hj => hex ⟨j,hj⟩
    rw [fixedSymbolBit_miss p pos letters blank a hinj hmiss]
    by_cases ha : blank = a <;>
      simpa [ha] using hgood 0 (fixed_mass_miss p pos hinj hmiss)

variable {A : Type*} [Fintype A] [DecidableEq A] [Inhabited A]

/-- Execute the decoder with its perturbed softmax implementation at every
left, central and right neighbor read. Only decoded letters feed back. -/
noncomputable def approximateGenerate {w : ℕ} {hw : 0 < w} {blank : A}
    (approx : ApproximateReads A w hw blank) (rule : A → A → A → A)
    (lastPromptRow : ℕ) (prompt : Site w → A) (k : ℕ) : A :=
  let s := atSlot hw k
  if s.row ≤ lastPromptRow then prompt s else
    let letters := fun j : Fin k => approximateGenerate approx rule lastPromptRow prompt j.val
    let bits := fun x a => bitRamp (approx.read letters ((s.row - 1 : ℕ), x) a)
    AttentionMachine.decodeSymbol (ruleLogit rule (bits (s.point.2 - 1)) (bits s.point.2)
      (bits (s.point.2 + 1)))
termination_by k

/-- The entire generated stream, including an infinite nonhalting run, is
identical to that of the exact decoder. Errors can change after every prefix. -/
theorem approximateGenerate_eq {w : ℕ} {hw : 0 < w} {blank : A}
    (approx : ApproximateReads A w hw blank) (rule : A → A → A → A)
    (lastPromptRow : ℕ) (prompt : Site w → A) :
    approximateGenerate approx rule lastPromptRow prompt =
      generate hw rule blank lastPromptRow prompt := by
  funext k
  induction k using Nat.strong_induction_on with
  | h k ih =>
    rw [approximateGenerate, generate]
    split
    · rfl
    · have hhist : (fun j : Fin k => approximateGenerate approx rule lastPromptRow prompt j.val) =
          (fun j : Fin k => generate hw rule blank lastPromptRow prompt j.val) :=
        funext fun j => ih _ j.isLt
      simp only [hhist, approximateRead_exact, nextLetter, readBits]

open Turing CellularMachine

variable {Γ Λ : Type*} [Inhabited Γ] [Inhabited Λ]
variable [Fintype Γ] [Fintype Λ] [DecidableEq Γ] [DecidableEq Λ]

/-- The same observable halt marker and finite row suffix as the exact grid,
read from the stream of numerically approximated tokens. -/
noncomputable def approximateGridEval
    (approx : ApproximateReads (Cell Γ Λ) 1 (by decide) blank)
    (M : TM0.Machine Γ Λ) (word : List Γ) : Part (ListBlank Γ) :=
  observeTape M word.length (approximateGenerate approx (nextCell M) word.length (tapePrompt word))


/-- Permitting an additive error of one in each logit and an eighth in each
computed scalar attention output preserves the complete partial TM word function. -/
theorem approximate_grid_eval_eq
    (approx : ApproximateReads (Cell Γ Λ) 1 (by decide) blank)
    (M : TM0.Machine Γ Λ) (word : List Γ) :
    approximateGridEval approx M word = TM0.eval M word := by
  unfold approximateGridEval
  rw [approximateGenerate_eq]
  exact softmax_grid_eval_eq M word


/-- One fixed finite decoder computes the universal partial recursive
interpreter for every implementation satisfying the two constant error budgets. -/
theorem robust_grid_universal_interpreter :
    ∃ (k : ℕ) (startState : Fin k)
      (M : Fin k → AttentionMachine.CodeAlphabet →
        Option (Fin k × TM0.Stmt AttentionMachine.CodeAlphabet)),
      letI : Inhabited (Fin k) := ⟨startState⟩
      ∀ (approx : ApproximateReads (Cell AttentionMachine.CodeAlphabet (Fin k)) 1 (by decide) blank)
        (c : Nat.Partrec.Code) (x : ℕ),
        (approximateGridEval approx M (AttentionMachine.codeWord [Encodable.encode c, x])).map
          (fun tape => (AttentionMachine.decodeWord tape).headI) = c.eval x := by
  obtain ⟨k, init, M, hu⟩ := AttentionMachine.universal_finite_TM0
  let : Inhabited (Fin k) := ⟨init⟩
  refine ⟨k, init, M, fun approx c x => ?_⟩
  have hsim := approximate_grid_eval_eq (Γ := AttentionMachine.CodeAlphabet) (Λ := Fin k)
    approx M (AttentionMachine.codeWord [Encodable.encode c, x])
  exact (congrArg (Part.map (fun tape => (AttentionMachine.decodeWord tape).headI)) hsim).trans
    (hu c x)

end RigorousNN.Autoregressive.GridTransformer
