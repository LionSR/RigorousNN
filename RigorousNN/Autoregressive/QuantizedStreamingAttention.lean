/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
module

public import RigorousNN.Autoregressive.StreamingCache
public import Mathlib.Algebra.BigOperators.Fin
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-!
# Causal softmax with integer keys, values and query weights

A Cartesian grid encodes each incoming key exactly once. A strictly positive
integer table gives the query weights for all cells. A single rational division
reads each output coordinate from the integer cache. Bounded keys and queries
guarantee an approximation independent of the prefix length.
-/

@[expose] public section

namespace RigorousNN.Autoregressive.Streaming

/-- A quantized coordinate in [−1,1], stored after shifting by J units. -/
noncomputable def gridIndex (J : ℕ) (x : ℝ) : Fin (2 * J + 1) :=
  ⟨min (2 * J) ((units J x + J).toNat), Nat.lt_succ_of_le (min_le_left ..)⟩

/-- Real coordinate represented by a finite grid index. -/
def gridValue (J : ℕ) (c : Fin (2 * J + 1)) : ℚ :=
  ((c.val : ℚ) - J) / J

theorem gridIndex_val (J : ℕ) (x : ℝ) (hx : |x| ≤ 1) :
    ((gridIndex J x).val : ℤ) = units J x + J := by
  obtain ⟨hl, hu⟩ := units_bounded J x hx
  have hpos : 0 ≤ units J x + J := by omega
  have hnat := Int.toNat_of_nonneg hpos
  have top : (units J x + J).toNat ≤ 2 * J := by omega
  simp [gridIndex, min_eq_right top, hnat]

theorem gridValue_accuracy (J : ℕ) (hJ : 0 < J) (x : ℝ) (hx : |x| ≤ 1) :
    |(gridValue J (gridIndex J x) : ℝ) - x| ≤ 1 / (2 * (J : ℝ)) := by
  have he : ((gridIndex J x).val : ℝ) = (units J x : ℝ) + J := by
    exact_mod_cast gridIndex_val J x hx
  simpa [gridValue, he] using units_accuracy J hJ x

theorem gridValue_bounded (J : ℕ) (hJ : 0 < J) (c : Fin (2 * J + 1)) :
    |(gridValue J c : ℝ)| ≤ 1 := by
  have hj : (0 : ℝ) < J := by exact_mod_cast hJ
  have hi : (c.val : ℝ) ≤ 2 * J := by exact_mod_cast Nat.le_of_lt_succ c.isLt
  have hl : (0 : ℝ) ≤ c.val := Nat.cast_nonneg _
  simp only [gridValue, Rat.cast_div, Rat.cast_sub, Rat.cast_natCast, abs_le]
  constructor
  · apply (le_div_iff₀ hj).2
    linarith
  · apply (div_le_iff₀ hj).2
    linarith

/-- A concrete address for all d integer coordinates of a key. -/
noncomputable def keyCell {d : ℕ} (J : ℕ) (k : Fin d → ℝ) : Fin ((2 * J + 1) ^ d) :=
  finFunctionFinEquiv (fun i => gridIndex J (k i))

/-- The center of a dictionary cell. It has rational coordinates. -/
def center {d : ℕ} (J : ℕ) (b : Fin ((2 * J + 1) ^ d)) (i : Fin d) : ℚ :=
  gridValue J (finFunctionFinEquiv.symm b i)

@[simp] theorem center_keyCell {d : ℕ} (J : ℕ) (k : Fin d → ℝ) (i : Fin d) :
    center J (keyCell J k) i = gridValue J (gridIndex J (k i)) := by
  simp [center, keyCell]

/-- Dot-product logits with the temperature or dimension factor absorbed in q. -/
def logit {d : ℕ} (q k : Fin d → ℝ) : ℝ := ∑ i, q i * k i

theorem logit_error {d : ℕ} (q k l : Fin d → ℝ) (R η : ℝ)
    (hq : ∑ i, |q i| ≤ R) (hη : 0 ≤ η) (hkl : ∀ i, |l i - k i| ≤ η) :
    |logit q l - logit q k| ≤ R * η := by
  rw [logit, logit, ← Finset.sum_sub_distrib]
  calc
    _ ≤ ∑ i, |q i * l i - q i * k i| := Finset.abs_sum_le_sum_abs _ _
    _ ≤ ∑ i, |q i| * η := Finset.sum_le_sum fun i _ => by
      rw [← mul_sub, abs_mul]
      exact mul_le_mul_of_nonneg_left (hkl i) (abs_nonneg _)
    _ ≤ R * η := by rw [← Finset.sum_mul]; exact mul_le_mul_of_nonneg_right hq hη

theorem grid_logit_bound {d : ℕ} (q : Fin d → ℝ) (R : ℝ) (hq : ∑ i, |q i| ≤ R)
    (J : ℕ) (hJ : 0 < J) (b : Fin ((2 * J + 1) ^ d)) :
    |logit q (fun i => (center J b i : ℝ))| ≤ R := by
  simpa [logit] using logit_error q 0 (fun i => (center J b i : ℝ)) R 1 hq zero_le_one
    (fun i => by simpa [center] using gridValue_bounded J hJ (finFunctionFinEquiv.symm b i))

theorem grid_logit_error {d : ℕ} (q k : Fin d → ℝ) (R : ℝ) (hq : ∑ i, |q i| ≤ R)
    (hk : ∀ i, |k i| ≤ 1) (J : ℕ) (hJ : 0 < J) :
    |logit q (fun i => (center J (keyCell J k) i : ℝ)) - logit q k| ≤
      R * (1 / (2 * (J : ℝ))) := by
  apply logit_error _ _ _ _ _ hq (by positivity)
  intro i
  simpa using gridValue_accuracy J hJ (k i) (hk i)

/-- Positive integer weight for a cell of score z, with a shared row shift R. -/
noncomputable def kernelCode (U : ℕ) (R z : ℝ) : ℕ :=
  ⌈(U : ℝ) * Real.exp (z + R)⌉₊

theorem kernelCode_bounds (U : ℕ) (hU : 0 < U) (R z : ℝ) (hz : |z| ≤ R) :
    U ≤ kernelCode U R z ∧ (kernelCode U R z : ℝ) ≤ (U : ℝ) * Real.exp (2 * R) + 1 := by
  have hu : (0 : ℝ) < U := by exact_mod_cast hU
  have he : 1 ≤ Real.exp (z + R) := Real.one_le_exp (by linarith [(abs_le.mp hz).1])
  constructor
  · exact_mod_cast (show (U : ℝ) ≤ kernelCode U R z by
      apply le_trans _ (Nat.le_ceil _)
      simpa only [mul_one] using mul_le_mul_of_nonneg_left he hu.le)
  · apply (Nat.ceil_lt_add_one (by positivity : 0 ≤ (U : ℝ) * Real.exp (z + R))).le.trans
    have he' : Real.exp (z + R) ≤ Real.exp (2 * R) :=
      Real.exp_le_exp.mpr (by linarith [(abs_le.mp hz).2])
    linarith [mul_le_mul_of_nonneg_left he' hu.le]

/-- Full log-width of the upward rounding interval. Recentring the row costs
only half this quantity in the sharp perturbation theorem. -/
noncomputable def logRound (U : ℕ) : ℝ := Real.log (1 + 1 / (U : ℝ))

theorem logRound_nonneg (U : ℕ) : 0 ≤ logRound U :=
  Real.log_nonneg (le_add_of_nonneg_right (by positivity))

theorem kernelCode_log_error (U : ℕ) (hU : 0 < U) (R z : ℝ) (hz : |z| ≤ R) :
    |Real.log (kernelCode U R z : ℝ) - (z + R + Real.log U + logRound U / 2)| ≤
      logRound U / 2 := by
  let x := (U : ℝ) * Real.exp (z + R)
  have hu : (0 : ℝ) < U := by exact_mod_cast hU
  have hx : 0 < x := mul_pos hu (Real.exp_pos _)
  have he : 1 ≤ Real.exp (z + R) := Real.one_le_exp (by linarith [(abs_le.mp hz).1])
  have hxw : x ≤ (kernelCode U R z : ℝ) := Nat.le_ceil _
  have hwx : (kernelCode U R z : ℝ) ≤ x + 1 := (Nat.ceil_lt_add_one hx.le).le
  have hfac : 0 < 1 + 1 / (U : ℝ) := by positivity
  have hmul : x + 1 ≤ x * (1 + 1 / (U : ℝ)) := by
    dsimp [x]
    field_simp
    nlinarith [mul_le_mul_of_nonneg_left he hu.le]
  have lo := Real.log_le_log hx hxw
  have hi := Real.log_le_log (hx.trans_le hxw) (hwx.trans hmul)
  rw [Real.log_mul hx.ne' hfac.ne'] at hi
  have hlog : Real.log x = Real.log U + (z + R) := by
    rw [show x = (U : ℝ) * Real.exp (z + R) from rfl, Real.log_mul hu.ne' (Real.exp_pos _).ne',
      Real.log_exp]
  rw [hlog] at lo hi
  rw [abs_le]
  unfold logRound
  constructor <;> linarith

/-- An integer weight table for a new query, indexed solely by stored cells. -/
noncomputable def queryTable {d : ℕ} (J U : ℕ) (R : ℝ) (q : Fin d → ℝ)
    (b : Fin ((2 * J + 1) ^ d)) : ℕ :=
  kernelCode U R (logit q (fun i => (center J b i : ℝ)))

/-- End-to-end deterministic integer-cache approximation at any nonempty prefix.
The query, key map and value map may all depend on the data. -/
theorem integer_causal_softmax {T : Type*} {d V n : ℕ} [Nonempty (Fin n)]
    (token : Fin n → T) (key : T → Fin d → ℝ) (value : T → Fin V → ℝ)
    (q : Fin d → ℝ) (R : ℝ) (hq : ∑ i, |q i| ≤ R)
    (J M U : ℕ) (hJ : 0 < J) (hM : 0 < M) (hU : 0 < U)
    (hk : ∀ t i, |key t i| ≤ 1) (j : Fin V) (hv : ∀ i, |value (token i) j| ≤ 1) :
    let δ := R * (1 / (2 * (J : ℝ))) + logRound U / 2
    |((summarize (List.ofFn fun i => encode (fun t => keyCell J (key t)) value M (token i))).readRat
        (queryTable J U R q) M j : ℝ) -
      softmaxAverage (fun i => logit q (key (token i))) (fun i => value (token i) j)| ≤
        1 / (2 * (M : ℝ)) + 2 * ((Real.exp δ - 1) / (Real.exp δ + 1)) := by
  have hR : 0 ≤ R := (Finset.sum_nonneg (fun _ _ => abs_nonneg _)).trans hq
  have hw (b : Fin ((2 * J + 1) ^ d)) : 0 < (queryTable J U R q b : ℝ) := by
    exact_mod_cast hU.trans_le (kernelCode_bounds U hU R _ (grid_logit_bound q R hq J hJ b)).1
  rw [Cache.readRat_cast]
  let sh := R + Real.log U + logRound U / 2
  have hres := cache_softmax_error token (fun t => keyCell J (key t)) value M hM
    (fun t => logit q (key t)) (fun b => Real.log (queryTable J U R q b : ℝ)) sh
    (R * (1 / (2 * (J : ℝ))) + logRound U / 2) (by have := logRound_nonneg U; positivity)
    (fun i => ?_) j hv
  · simpa only [Real.exp_log (hw _)] using hres
  · let k := key (token i)
    let z := logit q (fun l => (center J (keyCell J k) l : ℝ))
    have h₁ := kernelCode_log_error U hU R z (grid_logit_bound q R hq J hJ _)
    have h₂ := grid_logit_error q k R hq (hk _) J hJ
    rw [abs_le] at h₁ h₂ ⊢
    change _ ∧ _ at h₁ h₂
    change _ ≤ Real.log (kernelCode U R z : ℝ) - (logit q k + sh) ∧
      Real.log (kernelCode U R z : ℝ) - (logit q k + sh) ≤ _
    change _ ≤ z - logit q k ∧ z - logit q k ≤ _ at h₂
    dsimp [sh]
    constructor <;> linarith [h₁.1, h₁.2, h₂.1, h₂.2]

end RigorousNN.Autoregressive.Streaming
