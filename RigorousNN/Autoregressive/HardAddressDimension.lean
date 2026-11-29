/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
module

public import Mathlib.Basic.Real.Basic
public import Mathlib.Data.Fin.Basic
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-!
# Sharp width for random access against a fixed blank sentinel

A rightmost hard head must prefer a write at address `i` to the earlier sentinel
when queried at `i`, and strictly prefer the sentinel to any write elsewhere.
Already four addresses rule out two real score coordinates. No boundedness,
regularity, or parameter sharing across the four queries is assumed.
-/

@[expose] public section

namespace RigorousNN.Autoregressive.AttentionMachine

private abbrev Plane := ℝ × ℝ

/-- Two-dimensional dot-product attention logit. -/
def planeScore (q k : ℝ × ℝ) : ℝ := q.1 * k.1 + q.2 * k.2

private def area (u v : Plane) : ℝ := u.1 * v.2 - u.2 * v.1

/-- One affine threshold per point can isolate at most two points on the real line. -/
private theorem no_three_thresholds (x slope bias : Fin 3 → ℝ)
    (hit : ∀ i, 0 ≤ slope i * x i + bias i)
    (miss : ∀ i j, i ≠ j → slope i * x j + bias i < 0) : False := by
  have extreme (i j k : Fin 3) (hij : i ≠ j) (hik : i ≠ k) :
      (x i < x j ∧ x i < x k) ∨ (x j < x i ∧ x k < x i) := by
    have smaller (l : Fin 3) (hl : i ≠ l) : slope i * x l < slope i * x i := by
      linarith [hit i, miss i l hl]
    rcases le_or_gt 0 (slope i) with hm | hm
    · right
      exact ⟨lt_of_not_ge (fun h => (smaller j hij).not_ge (mul_le_mul_of_nonneg_left h hm)),
        lt_of_not_ge (fun h => (smaller k hik).not_ge (mul_le_mul_of_nonneg_left h hm))⟩
    · left
      exact ⟨lt_of_not_ge (fun h => (smaller j hij).not_ge (mul_le_mul_of_nonpos_left h hm.le)),
        lt_of_not_ge (fun h => (smaller k hik).not_ge (mul_le_mul_of_nonpos_left h hm.le))⟩
  rcases extreme 0 1 2 (by decide) (by decide) with h₀ | h₀ <;>
    rcases extreme 1 0 2 (by decide) (by decide) with h₁ | h₁ <;>
    rcases extreme 2 0 1 (by decide) (by decide) with h₂ | h₂ <;> rcases h₀ with ⟨_, _⟩ <;>
    rcases h₁ with ⟨_, _⟩ <;> rcases h₂ with ⟨_, _⟩ <;> linarith

private theorem normalize_plane (r k : Plane) (h : planeScore r k < 0) :
    let z : Plane := (k.1 / -planeScore r k, k.2 / -planeScore r k)
    planeScore r z = -1 ∧ ∀ q, planeScore q z = planeScore q k / -planeScore r k := by
  have hne : planeScore r k ≠ 0 := ne_of_lt h
  have he (q : Plane) : q.1 * (k.1 / -planeScore r k) + q.2 * (k.2 / -planeScore r k) =
      planeScore q k / -planeScore r k := by
    unfold planeScore
    ring
  refine ⟨?_, he⟩
  change r.1 * _ + r.2 * _ = -1
  rw [he]
  field_simp

/-- Four independently chosen address queries cannot all beat a fixed sentinel at
their own key and lose strictly to it at the other three keys in two dimensions.
The weak diagonal inequality permits newest-token tie breaking. -/
theorem two_coordinates_cannot_address_four (q k : Fin 4 → ℝ × ℝ) (sentinel : ℝ × ℝ)
    (hit : ∀ i, planeScore (q i) sentinel ≤ planeScore (q i) (k i))
    (miss : ∀ i j, i ≠ j → planeScore (q i) (k j) < planeScore (q i) sentinel) : False := by
  let v (i : Fin 4) : Plane := ((k i).1 - sentinel.1, (k i).2 - sentinel.2)
  have sub (i j : Fin 4) :
      planeScore (q i) (v j) = planeScore (q i) (k j) - planeScore (q i) sentinel := by
    dsimp [planeScore, v]
    ring
  let r := q (Fin.last 3)
  have neg (j : Fin 3) : planeScore r (v j.castSucc) < 0 := by
    rw [show r = _ from rfl, sub]
    apply sub_neg.mpr (miss _ _ ?_)
    intro he
    have hv := congrArg Fin.val he
    change 3 = j.val at hv
    omega
  let u (j : Fin 3) : Plane :=
    ((v j.castSucc).1 / -planeScore r (v j.castSucc),
     (v j.castSucc).2 / -planeScore r (v j.castSucc))
  have normed (j : Fin 3) : planeScore r (u j) = -1 :=
    (normalize_plane r _ (neg j)).1
  have normScore (a : Plane) (j : Fin 3) :
      planeScore a (u j) = planeScore a (v j.castSucc) / -planeScore r (v j.castSucc) :=
    (normalize_plane r _ (neg j)).2 a
  have hlen : 0 < planeScore r r := by
    have hr : r.1 ≠ 0 ∨ r.2 ≠ 0 := by
      by_contra! h
      have hn := neg 0
      simp [planeScore, h.1, h.2] at hn
    rcases hr with h | h <;> unfold planeScore <;>
      nlinarith [sq_nonneg r.1, sq_nonneg r.2, sq_pos_of_ne_zero h]
  have proj (a : Plane) (j : Fin 3) :
      area r a * area r (u j) + -planeScore a r = planeScore r r * planeScore a (u j) := by
    calc
      _ = area r a * area r (u j) + planeScore a r * planeScore r (u j) := by rw [normed]; ring
      _ = _ := by dsimp [area, planeScore]; ring
  apply no_three_thresholds (fun j => area r (u j))
    (fun i => area r (q i.castSucc)) (fun i => -planeScore (q i.castSucc) r)
  · intro i
    rw [proj, normScore, sub]
    exact mul_nonneg hlen.le (div_nonneg (sub_nonneg.mpr (hit _)) (neg_pos.mpr (neg i)).le)
  · intro i j h
    rw [proj, normScore, sub]
    have hne : i.castSucc ≠ j.castSucc := fun he =>
      h (Fin.ext (congrArg (Fin.val : Fin 4 → ℕ) he))
    exact mul_neg_of_pos_of_neg hlen
      (div_neg_of_neg_of_pos (sub_neg.mpr (miss _ _ hne)) (neg_pos.mpr (neg j)))

/-- A one-token prefix already witnesses failure for every two-coordinate hard head.
The write stores `true` and the fixed sentinel stores `false`; ties favor the write. -/
theorem two_coordinates_misread_singleton (q k : Fin 4 → ℝ × ℝ) (sentinel : ℝ × ℝ) :
    ∃ i j : Fin 4,
      decide (planeScore (q i) sentinel ≤ planeScore (q i) (k j)) ≠ decide (i = j) := by
  by_contra! hall
  apply two_coordinates_cannot_address_four q k sentinel
  · intro i
    simpa using hall i i
  · intro i j hne
    simpa [hne] using hall i j

end RigorousNN.Autoregressive.AttentionMachine
