/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
module

public import Mathlib.Data.Int.Basic
public import Mathlib.Order.Monotone.Basic

/-!
# Row-major positional encoding for an expanding one-dimensional tape

For a positive initial width `w`, row `t` contains the integer addresses
from `-t` to `w+t-1`. The encoding is computable from `w` and the token index
and does not inspect a machine, its input letters, or any computed tape cells.
-/

@[expose] public section

namespace RigorousNN.Autoregressive.GridSchedule

def width (w t : ℕ) := w + 2 * t

def start (w : ℕ) : ℕ → ℕ
  | 0 => 0
  | t + 1 => start w t + width w t

structure Site (w : ℕ) where
  row : ℕ
  col : Fin (width w row)

def Site.slot {w : ℕ} (s : Site w) : ℕ := start w s.row + s.col.val

def Site.point {w : ℕ} (s : Site w) : ℤ × ℤ := (s.row, (s.col.val : ℤ) - s.row)

def Site.advance {w : ℕ} (hw : 0 < w) (s : Site w) : Site w :=
  if h : s.col.val + 1 < width w s.row then ⟨s.row, ⟨s.col.val + 1, h⟩⟩
  else ⟨s.row + 1, ⟨0, by unfold width; omega⟩⟩

theorem advance_slot {w : ℕ} (hw : 0 < w) (s : Site w) : (s.advance hw).slot = s.slot + 1 := by
  unfold Site.advance
  split <;> simp [Site.slot, start]
  all_goals have := s.col.isLt; omega

theorem start_mono (w : ℕ) : Monotone (start w) :=
  monotone_nat_of_le_succ fun t => by simp [start]

theorem slot_lt_of_row_lt {w : ℕ} (s u : Site w) (h : s.row < u.row) : s.slot < u.slot := by
  have hb := start_mono w (Nat.succ_le_of_lt h)
  have hc := s.col.isLt
  simp only [Site.slot, start] at hb ⊢
  omega

theorem slot_injective {w : ℕ} : Function.Injective (Site.slot (w := w)) := by
  intro s u he
  have hr : s.row = u.row := by
    rcases lt_trichotomy s.row u.row with h | h | h
    · exact False.elim ((slot_lt_of_row_lt s u h).ne he)
    · exact h
    · exact False.elim ((slot_lt_of_row_lt u s h).ne he.symm)
  cases s with | mk r c =>
    cases u with | mk r' c' =>
      cases hr
      congr 1
      apply Fin.ext
      exact Nat.add_left_cancel he

theorem point_injective {w : ℕ} : Function.Injective (Site.point (w := w)) := by
  rintro ⟨r,c⟩ ⟨s,d⟩ he
  have hr : (r : ℤ) = s := congrArg Prod.fst he
  have hcd : (c.val : ℤ) - r = (d.val : ℤ) - s := congrArg Prod.snd he
  have heq : r = s := by omega
  subst s
  congr 1
  apply Fin.ext
  omega

/-- Decode the index by advancing the finite row counter. -/
def atSlot {w : ℕ} (hw : 0 < w) : ℕ → Site w
  | 0 => ⟨0, ⟨0, by simpa [width] using hw⟩⟩
  | k + 1 => (atSlot hw k).advance hw

theorem slot_atSlot {w : ℕ} (hw : 0 < w) (k : ℕ) : (atSlot hw k).slot = k := by
  induction k with
  | zero => rfl
  | succ k ih => exact (advance_slot hw _).trans (congrArg (· + 1) ih)

theorem atSlot_slot {w : ℕ} (hw : 0 < w) (s : Site w) : atSlot hw s.slot = s :=
  slot_injective (slot_atSlot hw _)

theorem position_injective {w : ℕ} (hw : 0 < w) :
    Function.Injective (fun k => (atSlot hw k).point) :=
  point_injective.comp (Function.LeftInverse.injective (slot_atSlot hw))

/-- At any position in the next row, every stored address of the preceding row
already has an earlier token. -/
theorem predecessor_present {w : ℕ} (hw : 0 < w) (k t : ℕ) (hk : (atSlot hw k).row = t + 1)
    (x : ℤ) (hl : -(t : ℤ) ≤ x) (hu : x < (w : ℤ) + t) :
    ∃ j : Fin k, (atSlot hw j.val).point = ((t : ℤ), x) := by
  let col := (x + t).toNat
  have hc : (col : ℤ) = x + t := Int.toNat_of_nonneg (by omega)
  let s : Site w := ⟨t, ⟨col, by unfold width; omega⟩⟩
  have hlt := slot_lt_of_row_lt s (atSlot hw k) (show t < (atSlot hw k).row by omega)
  rw [slot_atSlot] at hlt
  refine ⟨⟨s.slot, hlt⟩, ?_⟩
  rw [atSlot_slot]
  exact Prod.ext rfl (by change (col : ℤ) - t = x; omega)

theorem point_in_range {w : ℕ} (s : Site w) : -(s.row : ℤ) ≤ s.point.2 ∧
    s.point.2 < (w : ℤ) + s.row := by
  have := s.col.isLt
  unfold width at this
  unfold Site.point
  simp only
  omega

end RigorousNN.Autoregressive.GridSchedule
