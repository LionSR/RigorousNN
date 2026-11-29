/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
module

public import RigorousNN.Autoregressive.FixedGridRetrieval
public import RigorousNN.Autoregressive.GridSchedule
public import RigorousNN.Autoregressive.SoftmaxMachine

/-!
# A discrete autoregressive softmax decoder for a local space–time rule

The decoder sees a finite sequence of past letters. Three dot-product softmax
heads read the previous row at the left neighbor, central cell and right neighbor.
The four-coordinate positional queries and keys use fixed gain 36.
The row-major schedule is fixed for each input width. A finite ReLU
table produces a one-hot vector for the next letter; the same weights are used
at every generated position. Each row includes one new exterior cell on each side.
-/

@[expose] public section

namespace RigorousNN.Autoregressive.GridTransformer

open GridSchedule

variable {A : Type*} [Fintype A] [DecidableEq A] [Inhabited A]

/-- The final hidden layer selects one row of a ternary transition table. -/
noncomputable def ruleLogit (rule : A → A → A → A) (left center right : A → ℝ) (a : A) : ℝ :=
  ∑ u, ∑ v, ∑ z, if rule u v z = a then max (left u + center v + right z - 2) 0 else 0

omit [Inhabited A] in
theorem ruleLogit_exact (rule : A → A → A → A) (l c r a : A) :
    ruleLogit rule (fun u => if l = u then 1 else 0) (fun v => if c = v then 1 else 0)
      (fun z => if r = z then 1 else 0) a = if rule l c r = a then 1 else 0 := by
  have hterm (u v z : A) :
      (if rule u v z = a then max ((if l = u then 1 else 0 : ℝ) +
        (if c = v then 1 else 0) + (if r = z then 1 else 0) - 2) 0 else 0) =
      if l = u then if c = v then if r = z then (if rule l c r = a then 1 else 0)
        else 0 else 0 else 0 := by
    by_cases hl : l = u <;> by_cases hc : c = v <;> by_cases hr : r = z <;>
      norm_num [hl, hc, hr]
  simp [ruleLogit, hterm, Finset.sum_ite_irrel]

/-- The grid lookup at one neighbor, exposed as vector-valued softmax plus
the coordinatewise ReLU ramp. -/
noncomputable def readBits {w k : ℕ} (hw : 0 < w) (letters : Fin k → A) (blank : A)
    (t : ℕ) (x : ℤ) : A → ℝ := GridRetrieval.fixedSymbolBit ((t : ℤ), x)
      (fun j => (atSlot hw j.val).point) letters blank

/-- One autoregressive prediction. The row of input cells is supplied as a prompt. -/
noncomputable def nextLetter {w k : ℕ} (hw : 0 < w) (rule : A → A → A → A) (blank : A)
    (letters : Fin k → A) (t : ℕ) (x : ℤ) : A :=
  AttentionMachine.decodeSymbol (ruleLogit rule (readBits hw letters blank t (x - 1))
    (readBits hw letters blank t x) (readBits hw letters blank t (x + 1)))

/-- Causal rollout of the finite-alphabet decoder; only output letters feed back.
The prompt is the first row in increasing tape address. -/
noncomputable def generate {w : ℕ} (hw : 0 < w) (rule : A → A → A → A) (blank : A)
    (lastPromptRow : ℕ) (prompt : Site w → A) (k : ℕ) : A :=
  let s := atSlot hw k
  if s.row ≤ lastPromptRow then prompt s
  else nextLetter hw rule blank
      (fun j : Fin k => generate hw rule blank lastPromptRow prompt j.val)
      (s.row - 1) s.point.2
termination_by k

omit [Fintype A] [Inhabited A] in
private theorem readBits_row {w k t : ℕ} (hw : 0 < w) (blank : A) (letters : Fin k → A)
    (target : ℕ → ℤ → A) (hs : (atSlot hw k).row = t + 1)
    (hpast : ∀ j : Fin k, letters j = target (atSlot hw j.val).row (atSlot hw j.val).point.2)
    (hout : ∀ x : ℤ, x < -(t : ℤ) ∨ (w : ℤ) + t ≤ x → target t x = blank) (x : ℤ) (a : A) :
    readBits hw letters blank t x a = if target t x = a then 1 else 0 := by
  let pos := fun j : Fin k => (atSlot hw j.val).point
  have hpos : Function.Injective pos := (position_injective hw).comp Fin.val_injective
  by_cases hex : ∃ j : Fin k, pos j = ((t : ℤ), x)
  · obtain ⟨j,hj⟩ := hex
    have ht : (atSlot hw j.val).row = t := by
      have he : ((atSlot hw j.val).row : ℤ) = (t : ℤ) := congrArg Prod.fst hj
      exact_mod_cast he
    have hx : (atSlot hw j.val).point.2 = x := congrArg Prod.snd hj
    change GridRetrieval.fixedSymbolBit _ pos letters blank a = _
    rw [GridRetrieval.fixedSymbolBit_hit _ _ _ _ _ hpos j hj, hpast, ht, hx]
  · have hmissing : x < -(t : ℤ) ∨ (w : ℤ) + t ≤ x := by
      by_contra! hin
      exact hex (predecessor_present hw k t hs x hin.1 hin.2)
    have hb := GridRetrieval.fixedSymbolBit_miss _ pos letters blank a hpos (fun j hj => hex ⟨j,hj⟩)
    exact hb.trans (by rw [hout x hmissing])

/-- One finite decoder realizes every row of a radius-one cellular evolution
with the stated blank exterior. The equality holds for each individual token index. -/
theorem generate_exact {w : ℕ} (hw : 0 < w) (rule : A → A → A → A) (blank : A)
    (lastPromptRow : ℕ) (prompt : Site w → A) (target : ℕ → ℤ → A)
    (hp : ∀ s : Site w, s.row ≤ lastPromptRow → prompt s = target s.row s.point.2)
    (hstep : ∀ t ≥ lastPromptRow, ∀ x,
      target (t + 1) x = rule (target t (x - 1)) (target t x) (target t (x + 1)))
    (hout : ∀ (t : ℕ) (x : ℤ), x < -(t : ℤ) ∨ (w : ℤ) + t ≤ x → target t x = blank) (k : ℕ) :
    generate hw rule blank lastPromptRow prompt k =
      target (atSlot hw k).row (atSlot hw k).point.2 := by
  induction k using Nat.strong_induction_on with
  | h k ih =>
    rw [generate]
    by_cases hpre : (atSlot hw k).row ≤ lastPromptRow
    · simp only [hpre, ↓reduceIte]
      exact hp _ hpre
    · simp only [hpre, ↓reduceIte]
      obtain ⟨t, hs⟩ := Nat.exists_eq_succ_of_ne_zero (show (atSlot hw k).row ≠ 0 by omega)
      rw [hs]
      simp only [Nat.succ_sub_one, nextLetter]
      have hbits (b : ℤ) : readBits hw
          (fun j : Fin k => generate hw rule blank lastPromptRow prompt j.val) blank t b =
          (fun a => if target t b = a then 1 else 0) :=
        funext (readBits_row hw blank _ target hs (fun j => ih j.val j.isLt) (hout t) b)
      simp_rw [hbits]
      rw [hstep t (by omega)]
      apply Eq.trans _ (AttentionMachine.decodeSymbol_onehot _)
      congr 1
      funext a
      rw [ruleLogit_exact]
      split_ifs <;> simp_all

end RigorousNN.Autoregressive.GridTransformer
