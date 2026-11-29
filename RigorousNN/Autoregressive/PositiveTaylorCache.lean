/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
module

public import RigorousNN.Autoregressive.PositiveTaylorKernel
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-!
# A data-dependent streaming cache of positive symmetric Taylor moments

Each key is encoded as bounded nonnegative integers, one per symmetric
monomial. Products with signed integer value units are accumulated exactly.
A query returns an exact rational normalization of the resulting moments.
The finite prefix length affects the required counter width, but not the
accuracy or the number of counters.
-/

@[expose] public section

namespace RigorousNN.Autoregressive.Streaming

/-- Symmetric Taylor features of total degree below r on the signed lift. -/
abbrev PositiveFeature (d r : ℕ) := Attention.TaylorMonomial (d + d) r

/-- Nonnegative key moments and signed moments coupled to values. -/
abbrev Moments (d r V : ℕ) := (PositiveFeature d r → ℕ) × (PositiveFeature d r → Fin V → ℤ)

theorem positiveFeature_count (d r : ℕ) : Fintype.card (PositiveFeature d r) =
    ∑ l : Fin r, Nat.multichoose (d + d) l.val := Attention.card_taylorMonomial ..

/-- One data token's exact integer contribution. F is the key feature scale,
M the independent value scale. -/
def momentRecord {T : Type*} {d V : ℕ} (r F M : ℕ) (key : T → Fin d → ℚ)
    (value : T → Fin V → ℚ) (t : T) : Moments d r V :=
  (fun u => keyUnits F (key t) u,
   fun u j => (keyUnits F (key t) u : ℤ) * rationalUnits M (value t j))

def moments {T : Type*} {d V : ℕ} (r F M : ℕ) (key : T → Fin d → ℚ)
    (value : T → Fin V → ℚ) (s : List T) : Moments d r V :=
  (s.map (momentRecord r F M key value)).sum

/-- Summary merge, including single-token updates, is componentwise addition. -/
theorem moments_append {T : Type*} {d V : ℕ} (r F M : ℕ) (key : T → Fin d → ℚ)
    (value : T → Fin V → ℚ) (s t : List T) :
    moments r F M key value (s ++ t) = moments r F M key value s + moments r F M key value t := by
  simp [moments]

/-- The rational query readout does not require access to the stored inputs. -/
def momentRead {d r V : ℕ} (s : Moments d r V) (q : Fin d → ℚ) (M : ℕ) (j : Fin V) : ℚ :=
  (∑ u, positiveQuery (splitQuery q) u * (s.2 u j : ℚ)) /
    ((M : ℚ) * ∑ u, positiveQuery (splitQuery q) u * (s.1 u : ℚ))

private theorem moment_totals {T : Type*} {d V : ℕ} (r F M : ℕ) (hF : 0 < F)
    (key : T → Fin d → ℚ) (value : T → Fin V → ℚ) (q : Fin d → ℚ) (s : List T) (j : Fin V) :
    let S := moments r F M key value s
    (∑ u, positiveQuery (splitQuery q) u * (S.1 u : ℚ)) =
      F * (s.map (fun t => integerKernel r F q (key t))).sum ∧
    (∑ u, positiveQuery (splitQuery q) u * (S.2 u j : ℚ)) =
      F * (s.map (fun t => integerKernel r F q (key t) *
        (rationalUnits M (value t j) : ℚ))).sum := by
  have hf : (F : ℚ) ≠ 0 := by exact_mod_cast hF.ne'
  have hpoint (t : T) : (∑ u : PositiveFeature d r,
      positiveQuery (splitQuery q) u * (keyUnits F (key t) u : ℚ)) =
      F * integerKernel r F q (key t) := by
    unfold integerKernel
    rw [Finset.mul_sum]
    exact Finset.sum_congr rfl (fun _ _ => by field_simp)
  induction s with
  | nil => simp [moments]
  | cons a s ih =>
    dsimp only at ih ⊢
    have cons : moments r F M key value (a :: s) = momentRecord r F M key value a +
        moments r F M key value s := rfl
    simp only [cons, Prod.fst_add, Prod.snd_add, Pi.add_apply, momentRecord, Nat.cast_add,
      Int.cast_add, Int.cast_mul, Int.cast_natCast, mul_add, Finset.sum_add_distrib,
      ih.1, ih.2, List.map_cons, List.sum_cons, hpoint, ← mul_assoc, ← Finset.sum_mul]
    trivial

/-- Exact equality with normalized positive-kernel attention on a prefix. -/
theorem momentRead_history {T : Type*} {d V n : ℕ} (r F M : ℕ) (hF : 0 < F)
    (key : T → Fin d → ℚ) (value : T → Fin V → ℚ) (token : Fin n → T) (q : Fin d → ℚ)
    (j : Fin V) :
    (momentRead (moments r F M key value (List.ofFn token)) q M j : ℝ) =
      mean (fun i => (integerKernel r F q (key (token i)) : ℝ))
        (fun i => (rationalUnits M (value (token i) j) : ℝ) / M) := by
  have hf : (F : ℝ) ≠ 0 := by exact_mod_cast hF.ne'
  obtain ⟨hd, hn⟩ := moment_totals r F M hF key value q (List.ofFn token) j
  rw [momentRead, hn, hd]
  simp only [← List.ofFn_comp', List.sum_ofFn, Rat.cast_div, Rat.cast_mul, Rat.cast_intCast,
    Rat.cast_natCast, Rat.cast_sum, mean]
  simp only [div_eq_mul_inv, mul_inv_rev,
    ← mul_assoc, ← Finset.sum_mul]
  field_simp [hf]

/-- End-to-end bound in terms of the upper and lower relative kernel errors. -/
noncomputable def featureOutputError (R : ℝ) (r F M : ℕ) : ℝ :=
  let lo := Real.sqrt (1 - taylorLoss R r)
  let hi := Real.sqrt (1 + taylorGain R F)
  1 / (2 * (M : ℝ)) + 2 * ((hi - lo) / (hi + lo))

/-- A completely rational, positive linear-attention contraction approximates
ordinary signed dot-product softmax at all context lengths and any bounded
input-dependent query. The value resolution and key resolution are independent. -/
theorem positive_taylor_streaming {T : Type*} {d V n : ℕ} [Nonempty (Fin n)]
    (r F M : ℕ) (hr : 0 < r) (hF : 0 < F) (hM : 0 < M)
    (key : T → Fin d → ℚ) (value : T → Fin V → ℚ) (token : Fin n → T) (q : Fin d → ℚ)
    (R : ℝ) (hq : ∑ i, |(q i : ℝ)| ≤ R) (ht : taylorLoss R r < 1)
    (hk : ∀ t i, |key t i| ≤ 1) (j : Fin V) (hv : ∀ i, |(value (token i) j : ℝ)| ≤ 1) :
    |(momentRead (moments r F M key value (List.ofFn token)) q M j : ℝ) -
      softmaxAverage (fun i => logit (fun a => (q a : ℝ)) (fun a => (key (token i) a : ℝ)))
        (fun i => (value (token i) j : ℝ))| ≤ featureOutputError R r F M := by
  let w (i : Fin n) := (integerKernel r F q (key (token i)) : ℝ)
  let s (i : Fin n) := logit (fun a => (q a : ℝ)) (fun a => (key (token i) a : ℝ))
  let shift := ∑ i, |(q i : ℝ)|
  let E (i : Fin n) := Real.exp (s i + shift)
  let x (i : Fin n) := (value (token i) j : ℝ)
  let y (i : Fin n) := (rationalUnits M (value (token i) j) : ℝ) / M
  have hS : 0 ≤ shift := Finset.sum_nonneg (fun _ _ => abs_nonneg _)
  have hR : 0 ≤ R := hS.trans hq
  have hl : 0 < 1 - taylorLoss R r := sub_pos.mpr ht
  have hb (i : Fin n) : 1 ≤ w i ∧ (1 - taylorLoss R r) * E i ≤ w i ∧
      w i ≤ (1 + taylorGain R F) * E i :=
    positive_kernel_relative r F hr hF q (key (token i)) (hk _) R hq
  have hGain : 0 ≤ taylorGain R F := by unfold taylorGain; positivity
  have hLoss : 0 ≤ taylorLoss R r := by unfold taylorLoss; positivity
  have hrat := mean_ratio_interval E w x (1 - taylorLoss R r) (1 + taylorGain R F) hl (by linarith)
    (fun i => Real.exp_pos _) (fun i => (hb i).2.1) (fun i => (hb i).2.2) hv
  have hy (i : Fin n) : |y i - x i| ≤ 1 / (2 * (M : ℝ)) := by
    simpa only [y, x, units_cast] using units_accuracy M hM (x i)
  have hval := mean_value_perturbation w x y (fun i => zero_lt_one.trans_le (hb i).1) hy
  rw [momentRead_history r F M hF]
  have he : mean E x = softmaxAverage s x := softmaxAverage_shift s x shift
  change |mean w y - softmaxAverage s x| ≤ _
  rw [← he]
  exact (abs_sub_le (mean w y) (mean w x) (mean E x)).trans (add_le_add hval hrat)

theorem moment_count_bound {T : Type*} {d V : ℕ} (r F M : ℕ) (key : T → Fin d → ℚ)
    (value : T → Fin V → ℚ) (s : List T) (hk : ∀ t ∈ s, ∀ i, |key t i| ≤ 1)
    (u : PositiveFeature d r) : (moments r F M key value s).1 u ≤ F * s.length := by
  induction s with
  | nil => simp [moments]
  | cons a s ih =>
    have h := Nat.add_le_add (keyUnits_bounds F _ (hk a List.mem_cons_self) u)
      (ih (fun x hx => hk x (List.mem_cons_of_mem _ hx)))
    simpa [moments, momentRecord, Nat.mul_succ, Nat.add_comm] using h

/-- Accumulated key counters fit in F·N units and accumulated signed value
moments in ±FMN, including the complete data-dependent history. -/
theorem moment_bounds {T : Type*} {d V : ℕ} (r F M : ℕ) (key : T → Fin d → ℚ)
    (value : T → Fin V → ℚ) (s : List T) (hk : ∀ t ∈ s, ∀ i, |key t i| ≤ 1)
    (hv : ∀ t ∈ s, ∀ j, |(value t j : ℝ)| ≤ 1) (u : PositiveFeature d r) (j : Fin V) :
    let z := moments r F M key value s
    z.1 u ≤ F * s.length ∧ |z.2 u j| ≤ (F : ℤ) * M * s.length := by
  induction s with
  | nil => simp [moments]
  | cons t s ih =>
    have hi := ih (fun a ha => hk a (List.mem_cons_of_mem _ ha))
      (fun a ha => hv a (List.mem_cons_of_mem _ ha))
    have hkey := keyUnits_bounds F _ (hk t List.mem_cons_self) u
    have hval := units_bounded M (value t j : ℝ) (hv t List.mem_cons_self j)
    rw [units_cast] at hval
    have hkm : (keyUnits F (key t) u : ℤ) ≤ F := by exact_mod_cast hkey
    have hvabs : |rationalUnits M (value t j)| ≤ M := abs_le.mpr hval
    have ha : |(keyUnits F (key t) u : ℤ) * rationalUnits M (value t j)| ≤ (F : ℤ) * M := by
      rw [abs_mul, abs_of_nonneg (Int.natCast_nonneg _)]
      exact mul_le_mul hkm hvabs (abs_nonneg _) (Int.natCast_nonneg _)
    dsimp only at hi ⊢
    change keyUnits F (key t) u + (moments r F M key value s).1 u ≤ F * (t :: s).length ∧
      |(keyUnits F (key t) u : ℤ) * rationalUnits M (value t j) +
        (moments r F M key value s).2 u j| ≤ _
    simp only [List.length_cons, Nat.cast_add, Nat.cast_one, mul_add, mul_one]
    refine ⟨by omega, ?_⟩
    apply (abs_add_le ..).trans
    linarith [hi.2]

/-- A finite code for every moment state up to the indicated horizon. -/
abbrev FiniteMoments (d r V F M N : ℕ) :=
  (PositiveFeature d r → Fin (F * N + 1)) ×
  (PositiveFeature d r → Fin V → Fin (2 * F * M * N + 1))

theorem finiteMoments_card (d r V F M N : ℕ) :
    Fintype.card (FiniteMoments d r V F M N) =
      (F * N + 1) ^ (Fintype.card (PositiveFeature d r)) *
        ((2 * F * M * N + 1) ^ V) ^ (Fintype.card (PositiveFeature d r)) := by simp [FiniteMoments]

def decodeMoments {d r V F M N : ℕ} (s : FiniteMoments d r V F M N) : Moments d r V :=
  (fun u => (s.1 u).val, fun u j => ((s.2 u j).val : ℤ) - (F : ℤ) * M * N)

def storeMoments {d r V : ℕ} (F M N : ℕ) (z : Moments d r V) : FiniteMoments d r V F M N :=
  (fun u => Fin.ofNat _ (z.1 u), fun u j => Fin.ofNat _ ((z.2 u j + (F : ℤ) * M * N).toNat))

theorem storeMoments_exact {T : Type*} {d V : ℕ} (r F M N : ℕ) (key : T → Fin d → ℚ)
    (value : T → Fin V → ℚ) (s : List T) (hN : s.length ≤ N)
    (hk : ∀ t ∈ s, ∀ i, |key t i| ≤ 1) (hv : ∀ t ∈ s, ∀ j, |(value t j : ℝ)| ≤ 1) :
    let z := moments r F M key value s
    decodeMoments (storeMoments F M N z) = z := by
  let z := moments r F M key value s
  have hc (u : PositiveFeature d r) : z.1 u ≤ F * N :=
    (moment_count_bound r F M key value s hk u).trans (Nat.mul_le_mul_left _ hN)
  apply Prod.ext
  · funext u
    exact Nat.mod_eq_of_lt (Nat.lt_succ_of_le (hc u))
  · funext u j
    have hraw := (moment_bounds r F M key value s hk hv u j).2
    have hmul : (F : ℤ) * M * s.length ≤ (F : ℤ) * M * N :=
      mul_le_mul_of_nonneg_left (by exact_mod_cast hN) (by positivity)
    have htot : |z.2 u j| ≤ (F : ℤ) * M * N := hraw.trans hmul
    obtain ⟨hl, hh⟩ := abs_le.mp htot
    let t := z.2 u j + (F : ℤ) * M * N
    have hpos : 0 ≤ t := by dsimp [t]; linarith
    have ht : (t.toNat : ℤ) = t := Int.toNat_of_nonneg hpos
    have hlt : t.toNat < 2 * F * M * N + 1 := by
      have h : (t.toNat : ℤ) < ((2 * F * M * N + 1 : ℕ) : ℤ) := by
        rw [ht]; dsimp [t]; linarith
      exact_mod_cast h
    change ((t.toNat % (2 * F * M * N + 1) : ℕ) : ℤ) - (F : ℤ) * M * N = z.2 u j
    rw [Nat.mod_eq_of_lt hlt, ht]
    exact add_sub_cancel_right ..

end RigorousNN.Autoregressive.Streaming
