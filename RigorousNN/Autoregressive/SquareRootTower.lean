/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
import RigorousNN.FNN.NetworkVC

/-!
# Signs of polynomials in nested square roots

Let `s 0, s 1, …` be nonnegative functions on `ℝ^κ` such that `s j ^ 2` is a polynomial of
degree two in the coordinates and in `s 0, …, s (j - 1)`. A polynomial of degree `d` in the
coordinates and in `s 0, …, s (r - 1)` has a sign that is determined by the signs of `6 ^ r`
polynomials of degree `2 ^ r * d` in the coordinates (`Tower.exists_signs`).

The norms by which a recurrent network divides its memory are of this form.
-/

open scoped BigOperators
open MvPolynomial

namespace RigorousNN.Autoregressive

variable {κ : Type*}

/-- `Tower s r d F` says that `F` is a polynomial of degree at most `d` in the coordinates and in
`s 0, …, s (r - 1)`, of degree at most one in each `s j`. -/
def Tower (s : ℕ → (κ → ℝ) → ℝ) : ℕ → ℕ → ((κ → ℝ) → ℝ) → Prop
  | 0, d, F => ∃ p : MvPolynomial κ ℝ, p.totalDegree ≤ d ∧ ∀ x, F x = eval x p
  | r + 1, d, F => ∃ A B, Tower s r d A ∧ Tower s r (d - 1) B ∧ (d = 0 → B = 0) ∧
      ∀ x, F x = A x + B x * s r x

namespace Tower

variable {s : ℕ → (κ → ℝ) → ℝ} {r d e : ℕ} {F G : (κ → ℝ) → ℝ}

lemma const (c : ℝ) : ∀ r d, Tower s r d fun _ => c
  | 0, d => ⟨C c, by simp, fun x => by simp⟩
  | r + 1, d => ⟨_, 0, const c r d, const 0 r (d - 1), fun _ => rfl, fun x => by simp⟩

lemma coord (i : κ) : ∀ r, Tower s r 1 fun x => x i
  | 0 => ⟨X i, by simp, fun x => by simp⟩
  | r + 1 => ⟨_, 0, coord i r, const 0 r 0, fun _ => rfl, fun x => by simp⟩

lemma add : ∀ {r d} {F G : (κ → ℝ) → ℝ}, Tower s r d F → Tower s r d G →
    Tower s r d fun x => F x + G x
  | 0, _, _, _, ⟨p, hp, h⟩, ⟨q, hq, h'⟩ =>
    ⟨p + q, (totalDegree_add _ _).trans (max_le hp hq), fun x => by simp [h, h']⟩
  | _ + 1, _, _, _, ⟨A, B, hA, hB, h0, h⟩, ⟨A', B', hA', hB', h0', h'⟩ =>
    ⟨_, _, add hA hA', add hB hB', fun hd => by simp [h0 hd, h0' hd]; rfl,
      fun x => by simp only [h, h']; ring⟩

lemma mono : ∀ {r d e} {F : (κ → ℝ) → ℝ}, d ≤ e → Tower s r d F → Tower s r e F
  | 0, _, _, _, hde, ⟨p, hp, h⟩ => ⟨p, hp.trans hde, h⟩
  | _ + 1, _, _, _, hde, ⟨A, B, hA, hB, h0, h⟩ =>
    ⟨A, B, mono hde hA, mono (by omega) hB, fun he => h0 (by omega), h⟩

lemma sum {α : Type*} (t : Finset α) {f : α → (κ → ℝ) → ℝ} (h : ∀ a ∈ t, Tower s r d (f a)) :
    Tower s r d fun x => ∑ a ∈ t, f a x := by
  classical
  induction t using Finset.induction_on with
  | empty => simpa using const 0 r d
  | insert a t ha ih =>
    simp only [Finset.sum_insert ha]
    exact add (h a (by simp)) (ih fun b hb => h b (by simp [hb]))

lemma succ (h : Tower s r d F) : Tower s (r + 1) d F :=
  ⟨F, 0, h, const 0 _ _, fun _ => rfl, fun x => by simp⟩

/-- The function `s r` itself. -/
lemma root (r : ℕ) : Tower s (r + 1) 1 (s r) :=
  ⟨fun _ => 0, fun _ => 1, const 0 _ _, const 1 _ _, fun h => by omega, fun x => by simp⟩

lemma mul : ∀ {r d e} {F G : (κ → ℝ) → ℝ}, (∀ j < r, Tower s j 2 fun x => s j x ^ 2) →
    Tower s r d F → Tower s r e G → Tower s r (d + e) fun x => F x * G x
  | 0, _, _, _, _, _, ⟨p, hp, h⟩, ⟨q, hq, h'⟩ =>
    ⟨p * q, (totalDegree_mul _ _).trans (add_le_add hp hq), fun x => by simp [h, h']⟩
  | r + 1, d, e, _, _, hs', ⟨A, B, hA, hB, h0, h⟩, ⟨A', B', hA', hB', h0', h'⟩ => by
    have hs := fun j hj => hs' j (Nat.lt_succ_of_lt hj)
    have h1 : Tower s r (d + e) fun x => B x * B' x * s r x ^ 2 := by
      rcases Nat.eq_zero_or_pos d with hd | hd
      · simpa [h0 hd] using const 0 r (d + e)
      rcases Nat.eq_zero_or_pos e with he | he
      · simpa [h0' he] using const 0 r (d + e)
      exact mono (by omega) (mul hs (mul hs hB hB') (hs' r r.lt_succ_self))
    have h2 : Tower s r (d + e - 1) fun x => A x * B' x := by
      rcases Nat.eq_zero_or_pos e with he | he
      · simpa [h0' he] using const 0 r (d + e - 1)
      exact mono (by omega) (mul hs hA hB')
    have h3 : Tower s r (d + e - 1) fun x => B x * A' x := by
      rcases Nat.eq_zero_or_pos d with hd | hd
      · simpa [h0 hd] using const 0 r (d + e - 1)
      exact mono (by omega) (mul hs hB hA')
    refine ⟨_, _, add (mul hs hA hA') h1, add h2 h3, fun hd => ?_, fun x => ?_⟩
    · funext x; simp [h0 (by omega), h0' (by omega)]
    · simp only [h, h']; ring

lemma smul (c : ℝ) : ∀ {r d} {F : (κ → ℝ) → ℝ}, Tower s r d F → Tower s r d fun x => c * F x
  | 0, _, _, ⟨p, hp, h⟩ => ⟨C c * p, by simpa using (totalDegree_mul (C c) p).trans (by simpa),
      fun x => by simp [h]⟩
  | _ + 1, _, _, ⟨A, B, hA, hB, h0, h⟩ => ⟨_, _, smul c hA, smul c hB,
      fun hd => by simp [h0 hd]; rfl, fun x => by simp only [h]; ring⟩

/-- The sign of `a + b s` with `s ≥ 0` depends only on the signs of `a`, `b`, and
`a ^ 2 - b ^ 2 * s ^ 2`. -/
lemma pos_add_mul_iff {a b t : ℝ} (ht : 0 ≤ t) :
    0 < a + b * t ↔ (0 < a ∧ (¬ 0 < -b ∨ 0 < a ^ 2 + -(b ^ 2 * t ^ 2))) ∨
      (¬ 0 < a ∧ 0 < b ∧ 0 < b ^ 2 * t ^ 2 + -a ^ 2) := by
  rw [show a ^ 2 + -(b ^ 2 * t ^ 2) = (a - b * t) * (a + b * t) by ring,
    show b ^ 2 * t ^ 2 + -a ^ 2 = (b * t - a) * (a + b * t) by ring]
  rcases lt_or_ge 0 a with ha | ha
  · rcases lt_or_ge b 0 with hb | hb
    · have : b * t ≤ 0 := mul_nonpos_of_nonpos_of_nonneg hb.le ht
      simp [ha, hb, mul_pos_iff_of_pos_left (show 0 < a - b * t by linarith)]
    · have : 0 ≤ b * t := mul_nonneg hb ht
      simp only [ha, not_true_eq_false, false_and, or_false, true_and]
      exact iff_of_true (by linarith) (Or.inl (by linarith))
  · rcases lt_or_ge 0 b with hb | hb
    · have h0 : 0 ≤ b * t := mul_nonneg hb.le ht
      simp only [ha.not_gt, false_and, not_false_eq_true, hb, true_and, false_or]
      refine ⟨fun h => mul_pos (by linarith) h, fun h => ?_⟩
      exact pos_of_mul_pos_right h (by linarith)
    · have : b * t ≤ 0 := mul_nonpos_of_nonpos_of_nonneg hb ht
      simp only [ha.not_gt, hb.not_gt, false_and, and_false, or_false, iff_false]
      linarith

/-- **Elimination of the square roots.** -/
theorem exists_signs (h0 : ∀ j x, 0 ≤ s j x) : ∀ {r d : ℕ} {F : (κ → ℝ) → ℝ},
    (∀ j < r, Tower s j 2 fun x => s j x ^ 2) → Tower s r d F →
      ∃ f : (Fin r → Fin 6) → MvPolynomial κ ℝ, (∀ i, (f i).totalDegree ≤ 2 ^ r * d) ∧
        ∀ x y, (∀ i, 0 < eval x (f i) ↔ 0 < eval y (f i)) → (0 < F x ↔ 0 < F y)
  | 0, d, F, _, ⟨p, hp, h⟩ => ⟨fun _ => p, by simpa using hp, fun x y hxy => by
      simpa [h] using hxy 0⟩
  | r + 1, d, F, hs', ⟨A, B, hA, hB, hB0, h⟩ => by
    have hs := fun j hj => hs' j (Nat.lt_succ_of_lt hj)
    have hB' : Tower s r d B := mono (by omega) hB
    have hD : Tower s r (2 * d) fun x => B x ^ 2 * s r x ^ 2 := by
      rcases Nat.eq_zero_or_pos d with hd | hd
      · simpa [hB0 hd] using const 0 r (2 * d)
      simpa only [sq (B _)] using mono (by omega) (mul hs (mul hs hB hB) (hs' r r.lt_succ_self))
    have hA2 : Tower s r (2 * d) fun x => A x ^ 2 := by
      simpa only [sq, two_mul] using mul hs hA hA
    have neg : ∀ {G : (κ → ℝ) → ℝ}, Tower s r (2 * d) G → Tower s r (2 * d) fun x => -G x :=
      fun hG => by simpa using smul (-1) hG
    let g : Fin 6 → (κ → ℝ) → ℝ := ![A, B, fun x => -B x, fun x => A x ^ 2 + -(B x ^ 2 * s r x ^ 2),
      fun x => B x ^ 2 * s r x ^ 2 + -A x ^ 2, fun _ => 0]
    have hg : ∀ i, Tower s r (2 * d) (g i) := by
      intro i
      fin_cases i
      · exact mono (by omega) hA
      · exact mono (by omega) hB'
      · exact neg (mono (by omega) hB')
      · exact add hA2 (neg hD)
      · exact add hD (neg hA2)
      · exact const 0 _ _
    choose f hf hf' using fun i => exists_signs h0 hs (hg i)
    refine ⟨fun i => f (i 0) (Fin.tail i), fun i => (hf _ _).trans (by rw [pow_succ, mul_assoc]),
      fun x y hxy => ?_⟩
    have hsign : ∀ i, 0 < g i x ↔ 0 < g i y := fun i => hf' i x y fun j => by
      simpa using hxy (Fin.cons i j)
    rw [h, h, pos_add_mul_iff (h0 r x), pos_add_mul_iff (h0 r y)]
    have e0 := hsign 0
    have e1 := hsign 1
    have e2 := hsign 2
    have e3 := hsign 3
    have e4 := hsign 4
    simp only [g, Matrix.cons_val] at e0 e1 e2 e3 e4
    rw [e0, e1, e2, e3, e4]

end Tower

end RigorousNN.Autoregressive
