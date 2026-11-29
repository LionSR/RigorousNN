/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
module

public import RigorousNN.Autoregressive.BinaryRankTail

/-!
# A uniform tail for the rank of a rectangular binary submatrix

The probability that an `a` by `b` binary matrix has rank at most `r` is at
most `4 · 2^(-(a-r)(b-r))`. The same estimate holds for any injective choice of
its entries from a larger table of independent binary values.
-/

@[expose] public section

namespace RigorousNN.Autoregressive

/-- A division-free rectangular rank tail, uniform in both matrix dimensions. -/
theorem binary_rectLowRank_tail {a b r : ℕ} (ha : r ≤ a) (hb : r ≤ b) :
    Nat.card (RectLowRank a b r) * 2 ^ ((a - r) * (b - r)) ≤ 4 * 2 ^ (a * b) := by
  obtain ⟨y, rfl⟩ := Nat.exists_eq_add_of_le ha
  obtain ⟨x, rfl⟩ := Nat.exists_eq_add_of_le hb
  let C := Nat.card (RectLowRank (r + y) (r + x) r)
  have hframe : C * binaryFrameCount x ≤ 2 ^ ((r + x) * x) * 2 ^ (r * (r + y)) := by
    simpa [C] using (binary_rectLowRank_frame_bound (n := r + y) (m := r + x) (d := x) (by omega))
  have hscale : C * 2 ^ (y * x) * 2 ^ (x ^ 2) ≤ 4 * 2 ^ ((r + y) * (r + x)) * 2 ^ (x ^ 2) := by
    calc
      _ ≤ C * 2 ^ (y * x) * (4 * binaryFrameCount x) :=
        Nat.mul_le_mul_left _ (binaryFrameCount_quarter x)
      _ = (C * binaryFrameCount x) * (4 * 2 ^ (y * x)) := by ring
      _ ≤ (2 ^ ((r + x) * x) * 2 ^ (r * (r + y))) * (4 * 2 ^ (y * x)) :=
        Nat.mul_le_mul_right _ hframe
      _ = _ := by
        rw [Nat.mul_assoc 4, ← pow_add 2 ((r + y) * (r + x)) (x ^ 2),
          show (r + y) * (r + x) + x ^ 2 = (r + x) * x + r * (r + y) + y * x by ring,
          pow_add 2 _ (y * x), pow_add 2 _ (r * (r + y))]
        ring
  simpa [C] using Nat.le_of_mul_le_mul_right hscale (by positivity)

/-- Matrix read from a prescribed rectangular array of distinct slots. -/
def rectBlock {U : Type*} {a b : ℕ} (pos : Fin a × Fin b ↪ U) (bits : U → ZMod 2) :
    Matrix (Fin a) (Fin b) (ZMod 2) := Matrix.of fun i j => bits (pos (i,j))

/-- The rectangular rank tail applies when the other coordinates of the table
are arbitrary. The bound already counts all of their completions. -/
theorem binary_rectBlock_lowRank_count {U : Type*} [Fintype U] {a b r : ℕ}
    (pos : Fin a × Fin b ↪ U) (ha : r ≤ a) (hb : r ≤ b) :
    Nat.card {bits : U → ZMod 2 // (rectBlock pos bits).rank ≤ r} * 2 ^ ((a - r) * (b - r)) ≤
      4 * 2 ^ Fintype.card U := by
  classical
  let Free := ↥((Set.range pos)ᶜ : Set U)
  let Bad := {bits : U → ZMod 2 // (rectBlock pos bits).rank ≤ r}
  let encode (w : Bad) : RectLowRank a b r × (Free → ZMod 2) :=
    (⟨rectBlock pos w.val, w.property⟩, fun u => w.val u)
  have hinj : Function.Injective encode := by
    intro w v he
    apply Subtype.ext
    funext u
    by_cases hu : u ∈ Set.range pos
    · obtain ⟨⟨i,j⟩, rfl⟩ := hu
      exact congrArg (fun z : RectLowRank a b r × (Free → ZMod 2) => z.1.val i j) he
    · exact congrArg (fun z : RectLowRank a b r × (Free → ZMod 2) => z.2 ⟨u, hu⟩) he
  have hspace : a * b ≤ Fintype.card U := by
    simpa using Fintype.card_le_of_injective _ pos.injective
  have hfree : Nat.card Free = Fintype.card U - a * b := by
    rw [Nat.card_eq_fintype_card]
    change Fintype.card ((Set.range pos)ᶜ : Set U) = _
    rw [Fintype.card_compl_set, ← Fintype.card_congr (Equiv.ofInjective _ pos.injective)]
    simp
  have hbad := Nat.card_le_card_of_injective _ hinj
  rw [Nat.card_prod, Nat.card_fun, Nat.card_zmod, hfree] at hbad
  calc
    _ ≤ (Nat.card (RectLowRank a b r) * 2 ^ (Fintype.card U - a * b)) * 2 ^ ((a - r) * (b - r)) :=
      Nat.mul_le_mul_right _ hbad
    _ = (Nat.card (RectLowRank a b r) * 2 ^ ((a - r) * (b - r))) *
        2 ^ (Fintype.card U - a * b) := by ac_rfl
    _ ≤ (4 * 2 ^ (a * b)) * 2 ^ (Fintype.card U - a * b) :=
      Nat.mul_le_mul_right _ (binary_rectLowRank_tail ha hb)
    _ = _ := by rw [Nat.mul_assoc, ← pow_add, Nat.add_sub_of_le hspace]

end RigorousNN.Autoregressive
