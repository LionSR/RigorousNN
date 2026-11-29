/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
module

public import RigorousNN.Autoregressive.Evidence.IntervalLayout
public import Mathlib.Data.Nat.Choose.Basic

/-!
# A complete - graph covering walk for one - read interval indexes

Starting with one or two colors, insert two new colors at a time. Trace an
excursion alternating both new colors through the old ones. This uses every
new edge once for an odd number of colors and needs one extra traversal for
an even number of colors. A walk on `s + 1` colors saves `s` cache bits.
-/

@[expose] public section

namespace RigorousNN.Autoregressive.IntervalLayout

open LocalReread LinearReread
open scoped BigOperators

private inductive Walk : ℕ → ℕ → Type
  | nil (a) : Walk a a
  | step (a) {b c} (rest : Walk b c) : Walk a c

namespace Walk

private def edge (a b : ℕ) := step a (nil b)
private def append {a b c} : Walk a b → Walk b c → Walk a c
  | .nil _, u => u
  | .step a t, u => step a (append t u)

private def len {a b} : Walk a b → ℕ
  | .nil _ => 0
  | .step _ t => t.len + 1

private theorem len_append {a b c} (w : Walk a b) (z : Walk b c) :
    (w.append z).len = w.len + z.len := by
  induction w with
  | nil => simp [append, len]
  | step a w ih => simp [append, len, ih, Nat.add_right_comm]

private def same (a b u v : ℕ) := (a = u ∧ b = v) ∨ (a = v ∧ b = u)

private def has {a b} : Walk a b → ℕ → ℕ → Prop
  | .nil _, _, _ => False
  | @step a z _ w, u, v => same a z u v ∨ w.has u v

private theorem has_append {a b c} (w : Walk a b) (z : Walk b c) (u v) :
    (w.append z).has u v ↔ w.has u v ∨ z.has u v := by
  induction w with
  | nil => simp [append, has]
  | step a w ih => simp [append, has, ih, or_assoc]

private theorem has_symm {a b u v} (w : Walk a b) (h : w.has u v) : w.has v u := by
  induction w with
  | nil => exact False.elim h
  | step a w ih =>
    rcases h with hh | hh
    · exact Or.inl hh.symm
    · exact Or.inr (ih hh)

private def vertex {a b} (w : Walk a b) : Fin (w.len + 1) → ℕ := match w with
  | .nil a => fun _ => a
  | .step a t => Fin.cases a t.vertex

private theorem vertex_zero {a b} (w : Walk a b) : w.vertex 0 = a := by cases w <;> rfl

private theorem adjacent {a b u v} (w : Walk a b) (h : w.has u v) :
    ∃ i : Fin w.len, same (w.vertex i.castSucc) (w.vertex i.succ) u v := by
  induction w with
  | nil => exact False.elim h
  | @step a b c w ih =>
    rcases h with hh | hh
    · refine ⟨⟨0, Nat.zero_lt_succ _⟩, ?_⟩
      change same a (w.vertex 0) u v
      rwa [vertex_zero]
    · obtain ⟨i, hi⟩ := ih hh
      exact ⟨i.succ, hi⟩

private def endAt (A B k : ℕ) := if k % 2 = 0 then A else B

private def zig (A B : ℕ) : (k : ℕ) → Walk A (endAt A B k)
  | 0 => nil A
  | k + 1 => (zig A B k).append
      ((edge (endAt A B k) (k + 1)).append (edge (k + 1) (endAt A B (k + 1))))

private theorem zig_len (A B k : ℕ) : (zig A B k).len = 2 * k := by
  induction k with
  | zero => rfl
  | succ k ih => simp [zig, len_append, edge, len, ih]; omega

private theorem zig_hits (A B k j : ℕ) (hj : 1 ≤ j) (hle : j ≤ k) :
    (zig A B k).has j A ∧ (zig A B k).has j B := by
  induction k with
  | zero => omega
  | succ k ih =>
    rw [zig]
    simp only [has_append]
    rcases (Nat.le_succ_iff.mp hle) with lt | he
    · exact ⟨Or.inl (ih lt).1, Or.inl (ih lt).2⟩
    subst j
    by_cases hp : k % 2 = 0
    · have hn : (k + 1) % 2 ≠ 0 := by omega
      simp [endAt, hp, hn, has, edge, same]
    · have hn : (k + 1) % 2 = 0 := by omega
      simp [endAt, hp, hn, has, edge, same]

private def close (A B k : ℕ) : Walk (endAt A B k) B :=
  if k % 2 = 0 then edge (endAt A B k) B
  else (edge (endAt A B k) A).append (edge A B)

private theorem close_len (A B k : ℕ) : (close A B k).len = 1 + k % 2 := by
  by_cases h : k % 2 = 0
  · simp [close, h, edge, len]
  · have h1 : k % 2 = 1 := by omega
    simp [close, h1, edge, append, len]

private theorem close_hits (A B k : ℕ) : (close A B k).has A B := by
  by_cases h : k % 2 = 0 <;> simp [close, h, endAt, edge, append, has, same]

private def excursion (s : ℕ) : Walk 0 0 :=
  let A := s + 1
  let B := s + 2
  (edge 0 A).append (((zig A B s).append (close A B s)).append (edge B 0))

private theorem excursion_len (s : ℕ) : (excursion s).len = 2 * s + 3 + s % 2 := by
  simp [excursion, len_append, zig_len, close_len, edge, len]
  omega

private theorem excursion_hits (s x y : ℕ) (hxy : x < y)
    (hy : y = s + 1 ∨ y = s + 2) :
    (excursion s).has x y := by
  simp only [excursion, has_append]
  by_cases h0 : x = 0
  · rcases hy with hy | hy <;> simp [h0, hy, edge, has, same]
  by_cases hx : x ≤ s
  · have hh := zig_hits (s + 1) (s + 2) s x (by omega) hx
    rcases hy with rfl | rfl
    · exact Or.inr (Or.inl (Or.inl hh.1))
    · exact Or.inr (Or.inl (Or.inl hh.2))
  have xx : x = s + 1 := by omega
  have yy : y = s + 2 := by omega
  subst x y
  exact Or.inr (Or.inl (Or.inr (close_hits _ _ _)))

private def tour : (s : ℕ) → Σ b, Walk 0 b
  | 0 => ⟨0, nil 0⟩
  | 1 => ⟨1, edge 0 1⟩
  | s + 2 => ⟨(tour s).1, (excursion s).append (tour s).2⟩

end Walk

/-- Number of raw cells in the constructed complete - graph walk. For even
`s`, each of the `choose(s + 1,2)` undirected edges is traversed exactly once. -/
def tourLength (s : ℕ) := (s + 1).choose 2 + (s % 2) * ((s - 1)/2)

namespace Walk

private theorem tourLength_step (s : ℕ) : tourLength (s + 2) =
    tourLength s + 2 * s + 3 + s % 2 := by
  simp only [tourLength, Nat.choose_succ_succ (s + 2) 1, Nat.choose_succ_succ (s + 1) 1,
    Nat.choose_one_right]
  by_cases hp : s % 2 = 0
  · have hp' : (s + 2) % 2 = 0 := by omega
    simp [hp, hp']
    omega
  · have hp' : (s + 2) % 2 = 1 := by omega
    have hp₁ : s % 2 = 1 := by omega
    simp [hp₁, hp']
    omega

private theorem tour_len : ∀ s, (tour s).2.len = tourLength s
  | 0 => by decide
  | 1 => by decide
  | s + 2 => by
    change ((excursion s).append (tour s).2).len = tourLength (s + 2)
    rw [len_append, excursion_len, tour_len s, tourLength_step]
    omega

private theorem tour_hits : ∀ (s x y : ℕ), x < y → y ≤ s → (tour s).2.has x y
  | 0, x, y, hx, hy => by omega
  | 1, x, y, hx, hy => by
    have xx : x = 0 := by omega
    have yy : y = 1 := by omega
    simp [tour, xx, yy, edge, has, same]
  | s + 2, x, y, hx, hy => by
    apply (has_append _ _ _ _).mpr
    by_cases h : y ≤ s
    · exact Or.inr (tour_hits s x y hx h)
    · exact Or.inl (excursion_hits s x y hx (by omega))

end Walk

/-- Once the context contains a complete covering walk on `s + 1` classes, its
one - read interval decoder saves `s` bits. Padding a shorter walk at its last
vertex covers every longer context as well. -/
theorem exists_one_read_saving {s n : ℕ} (h : tourLength s ≤ n) :
    ∃ (encode : (Fin n → ZMod 2) → (Fin (n - s) → ZMod 2))
      (p : (Fin (n - s) → ZMod 2) → Fin (n + 1) → Fin (n + 1) →
        Tree (Fin n) (ZMod 2) (ZMod 2) 1),
      ∀ x a b, (p (encode x) a b).eval x = intervalMask a.val b.val ⬝ᵥ x := by
  let w := (Walk.tour s).2
  have hlen : w.len ≤ n := (Walk.tour_len s).le.trans h
  let endpoint (t : Fin (n + 1)) : Fin (w.len + 1) :=
    ⟨min t.val w.len, Nat.lt_succ_of_le (min_le_right _ _)⟩
  let color (t : Fin (n + 1)) : Fin (s + 1) := Fin.ofNat (s + 1) (w.vertex (endpoint t))
  have cov : Covers color := by
    intro a b hab
    have neq : a.val ≠ b.val := mt Fin.ext hab
    have hit : w.has a.val b.val := by
      rcases lt_or_gt_of_ne neq with lt | gt
      · exact Walk.tour_hits s _ _ lt (by omega)
      · exact w.has_symm (Walk.tour_hits s _ _ gt (by omega))
    obtain ⟨i, hi⟩ := w.adjacent hit
    let j : Fin n := ⟨i.val, i.isLt.trans_le hlen⟩
    have left : endpoint j.castSucc = i.castSucc := by
      apply Fin.ext
      exact min_eq_left (Nat.le_of_lt i.isLt)
    have right : endpoint j.succ = i.succ := by
      apply Fin.ext
      exact min_eq_left i.isLt
    refine ⟨j, ?_⟩
    simp only [color, left, right]
    rcases hi with ⟨ha, hb⟩ | ⟨hb, ha⟩
    · left
      simp [ha, hb, Fin.ofNat, Nat.mod_eq_of_lt a.isLt, Nat.mod_eq_of_lt b.isLt]
    · right
      simp [ha, hb, Fin.ofNat, Nat.mod_eq_of_lt a.isLt, Nat.mod_eq_of_lt b.isLt]
  apply one_read_of_cover color _ cov
  intro c
  by_cases h0 : c = 0
  · refine ⟨0, ?_⟩
    have ee : endpoint 0 = 0 := Fin.ext (Nat.zero_min _)
    simp [color, ee, Walk.vertex_zero, h0]
  obtain ⟨i, hi⟩ := cov c 0 h0
  rcases hi with hh | hh
  · exact ⟨i.castSucc, hh.1⟩
  · exact ⟨i.succ, hh.2⟩

end RigorousNN.Autoregressive.IntervalLayout
