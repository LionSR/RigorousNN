/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
module

public import RigorousNN.Autoregressive.SparseRoutingError
public import Mathlib.Algebra.Field.GeomSum
public import Mathlib.Analysis.SpecificLimits.Basic
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Positivity

/-!
# Sharp sliding-window certificates for linear recency bias

At age `j`, the logit is a bounded content score minus `slope * j`, as in
ALiBi. For a recent window of width `w`, the exact worst discarded mass has a
closed form at every finite prefix length. A finite window gives a uniform
accuracy guarantee over arbitrarily long histories for every positive slope.
-/

@[expose] public section

namespace RigorousNN.Autoregressive.SparseRouting

open Finset Filter
open scoped Topology

/-- Recent ages are the left block; the older ages start at the window width. -/
def age {w m : ℕ} : Fin w ⊕ Fin m → ℕ
  | .inl i => i.val
  | .inr j => w + j.val

def window (w m : ℕ) : Finset (Fin w ⊕ Fin m) := univ.map Function.Embedding.inl

private theorem window_compl (w m : ℕ) :
    (window w m)ᶜ = univ.map Function.Embedding.inr := by
  ext x
  cases x <;> simp [window]

/-- A causal linear positional bias, with the newest key at age zero. -/
def recencyLogit {w m : ℕ} (slope : ℝ) (content : Fin w ⊕ Fin m → ℝ) (i : Fin w ⊕ Fin m) :=
  content i - slope * age i

private theorem exp_recency {w m : ℕ} (slope : ℝ) (c : Fin w ⊕ Fin m → ℝ) (i) :
    Real.exp (recencyLogit slope c i) = Real.exp (c i) * (Real.exp (-slope)) ^ age i := by
  rw [← Real.exp_nat_mul, ← Real.exp_add]
  unfold recencyLogit
  congr 1
  ring

/-- Geometric mass of the first `k` ages with common ratio `r`. -/
def geometric (r : ℝ) (k : ℕ) := ∑ j ∈ range k, r ^ j

private theorem geometric_pos {w : ℕ} (hw : 0 < w) {r : ℝ} (hr : 0 < r) :
    0 < geometric r w :=
  sum_pos (fun i _ => pow_pos hr i) (nonempty_range_iff.mpr hw.ne')

/-- The finite-horizon worst tail probability, given a lower content bound
`a` on recent keys and upper content bound `b` on older keys. -/
noncomputable def worstWindowTail (w m : ℕ) (slope a b : ℝ) : ℝ :=
  let r := Real.exp (-slope)
  let keep := Real.exp a * geometric r w
  let tail := Real.exp b * r^w * geometric r m
  tail / (keep + tail)

/-- The worst allowed content is constant at the lower bound on the retained
block and at the upper bound on its complement. The bound is rowwise. -/
theorem recency_window_bound {w m : ℕ} (hw : 0 < w) (slope a b : ℝ)
    (c : Fin w ⊕ Fin m → ℝ) (hkeep : ∀ i, a ≤ c (.inl i))
    (hdrop : ∀ j, c (.inr j) ≤ b) :
    mass (softRow (recencyLogit slope c)) (window w m)ᶜ ≤ worstWindowTail w m slope a b := by
  let : Nonempty (Fin w ⊕ Fin m) := ⟨.inl ⟨0, hw⟩⟩
  let r := Real.exp (-slope)
  have hr : 0 < r := Real.exp_pos _
  apply softmax_mass_certificate
  · exact mul_pos (Real.exp_pos a) (geometric_pos hw hr)
  · rw [mass, window, sum_map]
    simp only [Function.Embedding.inl_apply, exp_recency, age]
    change Real.exp a * geometric r w ≤ ∑ i : Fin w, Real.exp (c (.inl i)) * r ^ i.val
    rw [geometric, ← Fin.sum_univ_eq_sum_range, mul_sum]
    exact sum_le_sum fun i _ => mul_le_mul_of_nonneg_right
      (Real.exp_le_exp.mpr (hkeep i)) (pow_nonneg hr.le _)
  · rw [mass, window_compl, sum_map]
    simp only [Function.Embedding.inr_apply, exp_recency, age, pow_add]
    change (∑ j : Fin m, Real.exp (c (.inr j)) * (r ^ w * r ^ j.val)) ≤
      Real.exp b * r^w * geometric r m
    rw [geometric, ← Fin.sum_univ_eq_sum_range, mul_sum]
    apply sum_le_sum
    intro j _
    rw [mul_assoc]
    exact mul_le_mul_of_nonneg_right (Real.exp_le_exp.mpr (hdrop j)) (by positivity)

theorem recency_window_attained {w m : ℕ} (hw : 0 < w) (slope a b : ℝ) :
    mass (softRow (recencyLogit slope (Sum.elim (fun _ : Fin w => a) (fun _ : Fin m => b))))
      (window w m)ᶜ = worstWindowTail w m slope a b := by
  let : Nonempty (Fin w ⊕ Fin m) := ⟨.inl ⟨0, hw⟩⟩
  let content := Sum.elim (fun _ : Fin w => a) (fun _ : Fin m => b)
  let weight (i : Fin w ⊕ Fin m) := Real.exp (recencyLogit slope content i)
  let r := Real.exp (-slope)
  have hl : mass weight (window w m) = Real.exp a * geometric r w := by
    simp [mass, window, weight, exp_recency, age, content, geometric,
      ← mul_sum, Fin.sum_univ_eq_sum_range, r]
  have hr : mass weight (window w m)ᶜ = Real.exp b * r ^ w * geometric r m := by
    simp [mass, window_compl, weight, exp_recency, age, content, geometric,
      pow_add, ← mul_assoc, ← mul_sum, Fin.sum_univ_eq_sum_range, r]
  rw [mass_softRow]
  change mass weight (window w m)ᶜ / ∑ i, weight i = _
  rw [← mass_add_compl weight (window w m),hl,hr]
  rfl

/-- Limit of the sharp finite-prefix bound as the number of omitted ages grows. -/
noncomputable def infiniteWindowTail (w : ℕ) (slope a b : ℝ) : ℝ :=
  let r := Real.exp (-slope)
  Real.exp b * r^w / (Real.exp a * (1-r^w) + Real.exp b * r^w)

private theorem ratio_mono {A D E : ℝ} (hA : 0 < A) (hD : 0 ≤ D) (hDE : D ≤ E) :
    D / (A+D) ≤ E / (A+E) := by
  apply (div_le_div_iff₀ (by positivity) (add_pos_of_pos_of_nonneg hA (hD.trans hDE))).mpr
  linarith [mul_le_mul_of_nonneg_right hDE hA.le]

private theorem ratio_closed {w : ℕ} {slope : ℝ} (hs : 0 < slope) (a b : ℝ) :
    let r := Real.exp (-slope)
    (Real.exp b * r^w / (1-r)) /
      (Real.exp a * geometric r w + Real.exp b * r^w / (1-r)) =
        infiniteWindowTail w slope a b := by
  let r := Real.exp (-slope)
  have hr : 0 < r := Real.exp_pos _
  have hr' : r < 1 := Real.exp_lt_one_iff.mpr (by linarith)
  have h : geometric r w * (1-r) = 1-r^w := geom_sum_mul_neg r w
  change (_ / (1-r)) / (_ + _ / (1-r)) = _ / _
  change _ = (Real.exp b * r^w) / (Real.exp a * (1-r^w) + Real.exp b * r^w)
  rw [← h]
  field_simp [(sub_ne_zero.mpr hr'.ne')]
  ring

theorem worstWindowTail_le_infinite {w : ℕ} (hw : 0 < w) (m : ℕ) {slope : ℝ} (hs : 0 < slope)
    (a b : ℝ) : worstWindowTail w m slope a b ≤ infiniteWindowTail w slope a b := by
  let r := Real.exp (-slope)
  have hr : 0 < r := Real.exp_pos _
  have hr' : r < 1 := Real.exp_lt_one_iff.mpr (by linarith)
  let A := Real.exp a * geometric r w
  let K := Real.exp b * r^w
  have hA : 0 < A := mul_pos (Real.exp_pos _) (geometric_pos hw hr)
  have hK : 0 < K := mul_pos (Real.exp_pos _) (pow_pos hr _)
  have ht : 0 ≤ geometric r m := sum_nonneg (fun i _ => pow_nonneg hr.le i)
  have hg : geometric r m ≤ 1/(1-r) := (le_div_iff₀ (sub_pos.mpr hr')).mpr (by
    rw [show geometric r m * (1-r) = 1-r^m from geom_sum_mul_neg r m]
    linarith [pow_nonneg hr.le m])
  calc
    _ ≤ (K / (1-r)) / (A + K / (1-r)) := by
      apply ratio_mono hA (mul_nonneg hK.le ht)
      simpa [div_eq_mul_inv] using mul_le_mul_of_nonneg_left hg hK.le
    _ = _ := ratio_closed hs a b

/-- Arbitrarily long omitted histories approach the uniform upper bound. -/
theorem worstWindowTail_tendsto {w : ℕ} (hw : 0 < w) {slope : ℝ} (hs : 0 < slope) (a b : ℝ) :
    Tendsto (fun m => worstWindowTail w m slope a b) atTop
      (𝓝 (infiniteWindowTail w slope a b)) := by
  let r := Real.exp (-slope)
  have hr : 0 < r := Real.exp_pos _
  have hr' : r < 1 := Real.exp_lt_one_iff.mpr (by linarith)
  let A := Real.exp a * geometric r w
  let K := Real.exp b * r^w
  have hA : 0 < A := mul_pos (Real.exp_pos _) (geometric_pos hw hr)
  have hK : 0 < K := mul_pos (Real.exp_pos _) (pow_pos hr _)
  have hg : Tendsto (geometric r) atTop (𝓝 ((1-r)⁻¹)) :=
    (hasSum_geometric_of_lt_one hr.le hr').tendsto_sum_nat
  have htail := hg.const_mul K
  have hpos : 0 < A + K * (1-r)⁻¹ :=
    add_pos hA (mul_pos hK (inv_pos.mpr (sub_pos.mpr hr')))
  rw [← ratio_closed hs a b]
  change Tendsto (fun m => K * geometric r m / (A + K * geometric r m)) atTop
    (𝓝 ((K / (1-r)) / (A + K / (1-r))))
  rw [div_eq_mul_inv K (1-r)]
  exact htail.div (htail.const_add A) hpos.ne'

/-- The stated threshold is necessary and sufficient for *all* prefix
lengths and all admissible content scores. -/
theorem recency_window_uniform_iff {w : ℕ} (hw : 0 < w) {slope : ℝ} (hs : 0 < slope)
    (a b ε : ℝ) :
    (∀ m (c : Fin w ⊕ Fin m → ℝ), (∀ i, a ≤ c (.inl i)) → (∀ j, c (.inr j) ≤ b) →
      mass (softRow (recencyLogit slope c)) (window w m)ᶜ ≤ ε) ↔
        infiniteWindowTail w slope a b ≤ ε := by
  constructor
  · intro h
    apply le_of_tendsto' (worstWindowTail_tendsto hw hs a b)
    intro m
    rw [← recency_window_attained hw slope a b]
    exact h m _ (fun _ => le_rfl) (fun _ => le_rfl)
  · intro h m c hkeep hdrop
    exact ((recency_window_bound hw slope a b c hkeep hdrop).trans
      (worstWindowTail_le_infinite hw m hs a b)).trans h

/-- The normalized read using only the values and content logits of the
newest `w` keys. Zero is the most recent age. -/
noncomputable def recentRead {w : ℕ} (slope : ℝ) (c v : Fin w → ℝ) : ℝ :=
  read (softRow fun i => c i - slope * i.val) v

/-- One bounded scalar read can be approximated using *only* the newest
content and value arrays, with error independent of earlier history length. -/
theorem recency_window_read_error {w m : ℕ} (hw : 0 < w) {slope : ℝ} (hs : 0 < slope)
    (a b : ℝ) (c v : Fin w ⊕ Fin m → ℝ) (hkeep : ∀ i, a ≤ c (.inl i))
    (hdrop : ∀ j, c (.inr j) ≤ b) (hv : ∀ i, |v i| ≤ 1) :
    |read (softRow (recencyLogit slope c)) v -
      recentRead slope (fun i => c (.inl i)) (fun i => v (.inl i))| ≤
        2 * infiniteWindowTail w slope a b := by
  let : Nonempty (Fin w) := ⟨⟨0,hw⟩⟩
  let z := recencyLogit slope c
  let s := window w m
  let p := softRow z
  have hZ : 0 < ∑ i, Real.exp (z i) := sum_pos (fun i _ => Real.exp_pos _) univ_nonempty
  have hpos (i) : 0 < p i := div_pos (Real.exp_pos _) hZ
  have hmem : s.Nonempty := ⟨Sum.inl (⟨0,hw⟩ : Fin w),by simp [s,window]⟩
  have hA : 0 < mass p s := sum_pos (fun i _ => hpos i) hmem
  have approx := (restrict_value_error p (fun i => (hpos i).le) (softRow_sum z) s hA
    (-1) 1 (by norm_num)).1 v (fun i => abs_le.mp (hv i))
  have hsoft (i : Fin w) : restrict p s (.inl i) =
      softRow (fun i : Fin w => c (.inl i) - slope * i.val) i := by
    rw [restrict, ite_eq_left (by simp [s,window]), show p = softRow z from rfl, mass_softRow,
      softRow,div_div_div_cancel_right₀ hZ.ne',mass,show s = window w m from rfl,window,sum_map]
    rfl
  have total : read (restrict p s) v = recentRead slope (fun i => c (.inl i))
      (fun i => v (.inl i)) := by
    rw [read, Fintype.sum_sum_type]
    have drop (j : Fin m) : restrict p s (.inr j) = 0 := by
      simp [restrict,s,window]
    simp only [hsoft,drop,zero_mul,sum_const_zero,add_zero]
    rfl
  rw [total] at approx
  have htail := (recency_window_bound hw slope a b c hkeep hdrop).trans
    (worstWindowTail_le_infinite hw m hs a b)
  exact approx.trans (by norm_num; exact htail)

end RigorousNN.Autoregressive.SparseRouting
