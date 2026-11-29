/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
module

public import Mathlib.Data.Fintype.Card
public import Mathlib.Basic.Real.Basic
public import Mathlib.Algebra.Order.BigOperators.Ring.Finset
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Ring

/-!
# Exact width of univariate ReLU tables with an affine skip

At `n + 2` consecutive integers, `n` hidden hinges suffice to interpolate
every label sequence. Conversely, strict alternating signs at those points
force at least `n` hinges, even allowing arbitrary real weights, biases and
a free affine skip. Each neuron can witness the correct sign of the second
difference for at most one interior point of an alternating table.
-/

@[expose] public section

namespace RigorousNN.FNN.ScalarTableWidth

/-- A one-hidden-layer scalar ReLU network with a freely chosen affine skip. -/
noncomputable def eval {h : ℕ} (offset slope : ℝ) (weight bias out : Fin h → ℝ) (x : ℝ) : ℝ :=
  offset + slope*x + ∑ u, out u * max (weight u*x + bias u) 0

/-- Forward second difference on consecutive integer sites. -/
def d2 (f : ℕ → ℝ) (k : ℕ) : ℝ := f (k+2) - 2*f (k+1) + f k

private def hinge (a b : ℝ) (k : ℕ) : ℝ := max (a*k+b) 0

private theorem d2_eval {h : ℕ} (offset slope : ℝ) (a b c : Fin h → ℝ) (k : ℕ) :
    d2 (fun j => eval offset slope a b c j) k = ∑ u, c u * d2 (hinge (a u) (b u)) k := by
  have he : (∑ u, c u * d2 (hinge (a u) (b u)) k) =
      (∑ u, c u * hinge (a u) (b u) (k+2)) - 2*(∑ u, c u * hinge (a u) (b u) (k+1)) +
      ∑ u, c u * hinge (a u) (b u) k := by
    rw [Finset.mul_sum, ← Finset.sum_sub_distrib, ← Finset.sum_add_distrib]
    exact Finset.sum_congr rfl (fun u _ => by unfold d2; ring)
  rw [he]
  simp only [d2, eval, hinge]
  push_cast
  ring

/-- Convexity of a ReLU hinge at three consecutive integer inputs. -/
private theorem hinge_d2_nonneg (a b : ℝ) (k : ℕ) : 0 ≤ d2 (hinge a b) k := by
  unfold d2 hinge
  push_cast
  simp only [max_def]
  split_ifs <;> nlinarith

private theorem hinge_crosses {a b : ℝ} {k : ℕ} (h : d2 (hinge a b) k ≠ 0) :
    (a*k+b < 0 ∧ 0 < a*((k:ℝ)+2)+b) ∨ (a*((k:ℝ)+2)+b < 0 ∧ 0 < a*k+b) := by
  unfold d2 hinge at h
  push_cast at h
  by_cases hp : 0 ≤ a*k+b ∧ 0 ≤ a*((k:ℝ)+2)+b
  · rw [max_eq_left hp.2, max_eq_left hp.1,
      max_eq_left (by linarith [hp.1,hp.2] : 0 ≤ a*((k:ℝ)+1)+b)] at h
    exact (h (by ring)).elim
  by_cases hn : a*k+b ≤ 0 ∧ a*((k:ℝ)+2)+b ≤ 0
  · rw [max_eq_right hn.2, max_eq_right hn.1,
      max_eq_right (by linarith [hn.1,hn.2] : a*((k:ℝ)+1)+b ≤ 0)] at h
    exact (h (by ring)).elim
  rcases lt_or_ge (a*k+b) 0 with hl | hl
  · exact Or.inl ⟨hl, lt_of_not_ge (fun hhi => hn ⟨hl.le,hhi⟩)⟩
  · have hh : a*((k:ℝ)+2)+b < 0 := lt_of_not_ge (fun hhi => hp ⟨hl,hhi⟩)
    exact Or.inr ⟨hh, lt_of_not_ge (fun hhi => hn ⟨hhi,hh.le⟩)⟩

/-- One hinge can bend at most two consecutive sampled second differences. -/
private theorem hinge_disjoint {a b : ℝ} {k l : ℕ} (hkl : k + 2 ≤ l)
    (hk : d2 (hinge a b) k ≠ 0) (hl : d2 (hinge a b) l ≠ 0) : False := by
  obtain hk' := hinge_crosses hk
  obtain hl' := hinge_crosses hl
  have hR : (k:ℝ)+2 ≤ l := by exact_mod_cast hkl
  by_cases ha : 0 ≤ a
  · have hmono := mul_le_mul_of_nonneg_left hR ha
    rcases hk' with h | h <;> rcases hl' with g | g <;> nlinarith
  · have hanti := mul_le_mul_of_nonpos_left hR (le_of_not_ge ha)
    rcases hk' with h | h <;> rcases hl' with g | g <;> nlinarith

/-- Even strict alternating classification on `n + 2` equally spaced samples
requires at least `n` hidden ReLUs. -/
theorem alternating_width {n h : ℕ} (offset slope : ℝ) (a b c : Fin h → ℝ)
    (hfit : ∀ k < n + 2, 0 < (-1 : ℝ) ^ k * eval offset slope a b c k) : n ≤ h := by
  let F (k : ℕ) := eval offset slope a b c k
  have hs (k : Fin n) : 0 < (-1 : ℝ) ^ k.val * d2 F k.val := by
    have h₀ := hfit k.val (by omega)
    have h₁ := hfit (k.val+1) (by omega)
    have h₂ := hfit (k.val+2) (by omega)
    change 0 < (-1 : ℝ) ^ k.val * F k.val at h₀
    change 0 < (-1 : ℝ) ^ (k.val+1) * F (k.val+1) at h₁
    change 0 < (-1 : ℝ) ^ (k.val+2) * F (k.val+2) at h₂
    simp only [pow_succ, mul_neg, mul_one, neg_neg] at h₁ h₂
    unfold d2
    linarith
  have hw (k : Fin n) : ∃ u : Fin h,
      0 < (-1 : ℝ) ^ k.val * c u * d2 (hinge (a u) (b u)) k.val := by
    have total := hs k
    change 0 < _ * d2 (fun j => eval offset slope a b c j) k.val at total
    rw [d2_eval, Finset.mul_sum] at total
    by_contra! hn
    apply (not_le_of_gt total)
    apply Finset.sum_nonpos
    intro u _
    simpa only [mul_assoc] using hn u
  choose unit hu using hw
  have hnz (k : Fin n) : d2 (hinge (a (unit k)) (b (unit k))) k.val ≠ 0 := by
    intro hz
    simpa only [hz, mul_zero, lt_self_iff_false] using hu k
  have hsgn (k : Fin n) : 0 < (-1 : ℝ) ^ k.val * c (unit k) := by
    by_contra! hn
    exact (not_lt_of_ge (mul_nonpos_of_nonpos_of_nonneg hn (hinge_d2_nonneg ..))) (hu k)
  have hinj : Function.Injective unit := by
    intro k l he
    have hl := hnz l
    rw [← he] at hl
    have hk := hnz k
    have kclose : ¬ k.val+2 ≤ l.val := fun h => hinge_disjoint h hk hl
    have lclose : ¬ l.val+2 ≤ k.val := fun h => hinge_disjoint h hl hk
    have kl := hsgn k
    have lk := hsgn l
    rw [← he] at lk
    rcases (show k.val = l.val ∨ k.val+1 = l.val ∨ l.val+1 = k.val by omega) with e | e | e
    · exact Fin.ext e
    · rw [← e, pow_succ] at lk
      linarith
    · rw [← e, pow_succ] at kl
      linarith
  simpa only [Fintype.card_fin] using Fintype.card_le_of_injective unit hinj

private theorem integer_hinge_d2 (k j : ℕ) :
    d2 (hinge 1 (-((j:ℝ)+1))) k = if k=j then 1 else 0 := by
  unfold d2 hinge
  push_cast
  rcases lt_trichotomy k j with h | h | h
  · have hR : (k:ℝ)+1 ≤ j := by exact_mod_cast Nat.succ_le_of_lt h
    simp only [ite_eq_right (ne_of_lt h), one_mul,
      max_eq_right (by linarith : (k:ℝ)+2+-((j:ℝ)+1) ≤ 0),
      max_eq_right (by linarith : (k:ℝ)+1+-((j:ℝ)+1) ≤ 0),
      max_eq_right (by linarith : (k:ℝ)+-((j:ℝ)+1) ≤ 0)]
    ring
  · subst k
    simp only [↓reduceIte, one_mul, add_neg_cancel, max_self]
    have hh : (j:ℝ)+2 + -((j:ℝ)+1) = 1 := by ring
    have hz : (j:ℝ) + -((j:ℝ)+1) ≤ 0 := by linarith
    rw [hh, max_eq_right hz]
    norm_num
  · have hR : (j:ℝ)+1 ≤ k := by exact_mod_cast Nat.succ_le_of_lt h
    simp only [ite_eq_right (ne_of_gt h), one_mul,
      max_eq_left (by linarith : 0 ≤ (k:ℝ)+2+-((j:ℝ)+1)),
      max_eq_left (by linarith : 0 ≤ (k:ℝ)+1+-((j:ℝ)+1)),
      max_eq_left (by linarith : 0 ≤ (k:ℝ)+-((j:ℝ)+1))]
    ring

/-- `n` fixed knots, with coefficients given by the sampled second differences,
interpolate arbitrary real labels at the first `n + 2` integer sites. -/
theorem interpolate (n : ℕ) (y : ℕ → ℝ) (k : ℕ) (hk : k < n + 2) :
    eval (y 0) (y 1-y 0) (fun _ : Fin n => 1) (fun j => -((j.val:ℝ)+1))
      (fun j => d2 y j.val) k = y k := by
  let F (i : ℕ) := eval (y 0) (y 1-y 0) (fun _ : Fin n => 1) (fun j => -((j.val:ℝ)+1))
      (fun j => d2 y j.val) i
  have hD (i : Fin n) : d2 F i.val = d2 y i.val := by
    change d2 (fun j => eval _ _ _ _ _ j) i.val = _
    rw [d2_eval]
    simp only [integer_hinge_d2, mul_ite, mul_one, mul_zero, ← Fin.ext_iff]
    simp
  have hz : F 0 = y 0 := by
    have hpt (j : Fin n) : max (-((j.val:ℝ)+1)) 0 = 0 :=
      max_eq_right (by linarith [Nat.cast_nonneg j.val (α := ℝ)])
    simp only [F, eval, Nat.cast_zero, mul_zero, add_zero, zero_add, hpt, Finset.sum_const_zero]
  have h₁ : F 1 = y 1 := by
    have hpt (j : Fin n) : max (1 + -((j.val:ℝ)+1)) 0 = 0 :=
      max_eq_right (by linarith [Nat.cast_nonneg j.val (α := ℝ)])
    simp only [F, eval, Nat.cast_one, mul_one, hpt, mul_zero, Finset.sum_const_zero, add_zero]
    ring
  have hp (t : ℕ) (ht : t ≤ n) : F t = y t ∧ F (t+1) = y (t+1) := by
    induction t with
    | zero => exact ⟨hz, h₁⟩
    | succ t ih =>
      obtain ⟨ha,hb⟩ := ih (by omega)
      have hh := hD ⟨t,by omega⟩
      change F (t+2) - 2*F (t+1)+F t = y (t+2)-2*y (t+1)+y t at hh
      exact ⟨hb, by linarith⟩
  rcases lt_or_ge k (n+1) with h | h
  · exact (hp k (by omega)).1
  · have he : k = n+1 := by omega
    exact he ▸ (hp n le_rfl).2

/-- Exact worst-case width with a free affine skip. The lower bound already
holds for the single alternating sign table. -/
theorem all_tables_width_iff (n h : ℕ) :
    (∀ y : ℕ → ℝ, ∃ (offset slope : ℝ) (a b c : Fin h → ℝ),
      ∀ k < n + 2, eval offset slope a b c k = y k) ↔ n ≤ h := by
  constructor
  · intro hall
    obtain ⟨o,s,a,b,c,hfit⟩ := hall (fun k => (-1 : ℝ) ^ k)
    apply alternating_width o s a b c
    intro k hk
    rw [hfit k hk, ← mul_pow]
    norm_num
  · intro hn y
    refine ⟨y 0, y 1-y 0, fun _ => 1, fun j => -((j.val:ℝ)+1),
      fun j => d2 y j.val, fun k hk => interpolate h y k (by omega)⟩

end RigorousNN.FNN.ScalarTableWidth
