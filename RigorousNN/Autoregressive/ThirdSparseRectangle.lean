/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
module

public import RigorousNN.Autoregressive.SparseRectangle
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring

/-!
# A sparse support hitting every one-third by one-sixth rectangle

Among rectangular subsets of a bipartite graph with `6k` sites on either side,
every `2k` by `k` rectangle contains an edge in some graph having at most
24 endpoint choices per vertex on the first side.
-/

@[expose] public section

namespace RigorousNN.Autoregressive

private theorem third_count_lt {k : ℕ} (hk : 0 < k) :
    2^(12*k) * ((5*k)^(48*k) * (6*k)^(96*k)) < ((6*k)^24)^(6*k) := by
  have h := Nat.pow_lt_pow_left (by decide : 2^12 * 5^48 < 6^48) hk.ne'
  have h' := Nat.mul_lt_mul_of_pos_right h (show 0 < k^(48*k) * (6*k)^(96*k) by positivity)
  calc
    _ = (2^12 * 5^48)^k * (k^(48*k) * (6*k)^(96*k)) := by
      simp only [mul_pow, pow_mul]
      ring
    _ < (6^48)^k * (k^(48*k) * (6*k)^(96*k)) := h'
    _ = _ := by
      rw [← pow_mul, ← pow_mul, show 24*(6*k) = 48*k + 96*k by ring, pow_add,
        mul_pow (6 : ℕ) k]
      ring

/-- A degree-at-most-24 endpoint map meets every one-third by one-sixth
rectangle of two sets of size `6k`. -/
theorem exists_third_rectangle_hitter {k : ℕ} (hk : 0 < k) :
    ∃ f : Fin (6*k) → Fin 24 → Fin (6*k),
      ∀ R C : Finset (Fin (6*k)), R.card = 2*k → C.card = k →
        ∃ r ∈ R, ∃ j, f r j ∈ C := by
  apply exists_rectangle_hitter_of_count
  rw [show 6*k+6*k = 12*k by omega, show 6*k-k = 5*k by omega,
    show 24*(2*k) = 48*k by omega, show 6*k-2*k = 4*k by omega,
    show 24*(4*k) = 96*k by omega]
  exact third_count_lt hk

end RigorousNN.Autoregressive
