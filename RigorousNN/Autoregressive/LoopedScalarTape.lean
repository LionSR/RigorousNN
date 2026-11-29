/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
module

public import RigorousNN.Autoregressive.LoopedScalarKernel
public import RigorousNN.Autoregressive.LoopedTuring

/-!
# One scalar value and one ReLU hidden layer for a tied universal tape update

Each interior site stores a single finite alphabet digit; two extra blank
guard sites fix the finite boundary condition. A biased positional dot product
packs the ordered triple into a scalar softmax average. Four ReLU hinges per
triple implement a plateau lookup, shared over sites and iterations.
-/

@[expose] public section

namespace RigorousNN.Autoregressive.LoopedTape.Scalar

open Finset

/-- Four affine ReLU hinges, equal to one on a central plateau and zero
outside the wider interval. -/
noncomputable def pulse (u : ℝ) : ℝ := bitRamp (u + 1) - bitRamp u

theorem pulse_one {u : ℝ} (h : |u| ≤ 1 / 4) : pulse u = 1 := by
  obtain ⟨hl, hu⟩ := abs_le.mp h
  rw [pulse, bitRamp_of_three_quarters_le (by linarith), bitRamp_of_le_quarter hu]
  norm_num

theorem pulse_zero {u : ℝ} (h : u ≤ -3 / 4 ∨ 3 / 4 ≤ u) : pulse u = 0 := by
  rcases h with hl | hr
  · rw [pulse, bitRamp_of_le_quarter (by linarith), bitRamp_of_le_quarter (by linarith), sub_self]
  · rw [pulse, bitRamp_of_three_quarters_le (by linarith),
      bitRamp_of_three_quarters_le hr, sub_self]

private theorem join_injective {B a b x y : ℕ} (hB : 0 < B) (hx : x < B) (hy : y < B)
    (h : B * a + x = B * b + y) : x = y ∧ a = b := by
  have h₁ := congrArg (· % B) h
  have h₂ := congrArg (· / B) h
  simp only [Nat.mul_add_mod, Nat.mod_eq_of_lt hx, Nat.mod_eq_of_lt hy] at h₁
  simp only [Nat.mul_add_div hB, Nat.div_eq_of_lt hx, Nat.div_eq_of_lt hy, add_zero] at h₂
  exact ⟨h₁,h₂⟩

theorem code_injective {B l c r l' c' r' : ℕ} (hB : 0 < B)
    (hl : l < B) (hl' : l' < B) (hr : r < B) (hr' : r' < B)
    (h : code B l c r = code B l' c' r') : l = l' ∧ c = c' ∧ r = r' := by
  have hh (a b d : ℕ) : code B a b d = B*(B*b+d)+a := by unfold code; ring
  rw [hh,hh] at h
  obtain ⟨l_eq,cr⟩ := join_injective hB hl hl' h
  obtain ⟨r_eq,c_eq⟩ := join_injective hB hr hr' cr
  exact ⟨l_eq,c_eq,r_eq⟩

variable {A : Type*} {m w : ℕ}

/-- Alphabet-dependent fixed radix. -/
def radix (m : ℕ) := 64 * (m + 1)

def tripleCode (e : A ↪ Fin m) (t : A × A × A) : ℕ :=
  code (radix m) (e t.1).val (e t.2.1).val (e t.2.2).val

private theorem tripleCode_injective (e : A ↪ Fin m) : Function.Injective (tripleCode e) := by
  rintro ⟨l,c,r⟩ ⟨l',c',r'⟩ he
  have hlt (a : A) : (e a).val < radix m := by have := (e a).isLt; unfold radix; omega
  have hrad : 0 < radix m := by unfold radix; omega
  obtain ⟨hh,hc,hr⟩ := code_injective hrad (hlt l) (hlt l') (hlt r) (hlt r') he
  obtain rfl := e.injective (Fin.ext hh)
  obtain rfl := e.injective (Fin.ext hc)
  obtain rfl := e.injective (Fin.ext hr)
  rfl

/-- A single scalar affine--ReLU--affine network, four hidden units per
neighborhood. Only the output coefficients depend on the local rule. -/
noncomputable def table [Fintype A] (e : A ↪ Fin m) (rule : A → A → A → A) (u : ℝ) : ℝ :=
  ∑ t : A × A × A, ((e (rule t.1 t.2.1 t.2.2)).val : ℝ) * pulse (u - tripleCode e t)

/-- Finite integer codes can be separated by a sum of plateau functions. -/
theorem sum_pulses_exact {D : Type*} [Fintype D] (g : D → ℕ) (hg : Function.Injective g)
    (coeff : D → ℝ) (f : ℝ → ℝ) (s : ℝ)
    (one : ∀ x, |x| ≤ s → f x = 1)
    (zero : ∀ x, x ≤ s - 1 ∨ 1 - s ≤ x → f x = 0)
    (t : D) (u : ℝ) (hu : |u - g t| ≤ s) :
    (∑ q : D, coeff q * f (u - g q)) = coeff t := by
  classical
  rw [Finset.sum_eq_single t, one _ hu, mul_one]
  · intro q _ hq
    have hn : g q ≠ g t := fun h => hq (hg h)
    have hgap : (g q : ℝ) + 1 ≤ g t ∨ (g t : ℝ) + 1 ≤ g q := by
      rcases Nat.lt_or_gt_of_ne hn with h | h
      · exact Or.inl (by exact_mod_cast Nat.succ_le_of_lt h)
      · exact Or.inr (by exact_mod_cast Nat.succ_le_of_lt h)
    obtain ⟨hl,hr⟩ := abs_le.mp hu
    rw [zero _ (by
      rcases hgap with h | h <;> first | (left; linarith) | (right; linarith)), mul_zero]
  · simp

private theorem table_exact [Fintype A] (e : A ↪ Fin m) (rule : A → A → A → A)
    (t : A × A × A) (u : ℝ) (hu : |u - tripleCode e t| ≤ 1 / 4) :
    table e rule u = (e (rule t.1 t.2.1 t.2.2)).val := by
  apply sum_pulses_exact (tripleCode e) (tripleCode_injective e) _ pulse (1/4) _ _ t u hu
  · exact fun _ => pulse_one
  · intro x h
    apply pulse_zero
    rcases h with h | h <;> first | (left; linarith) | (right; linarith)

/-- The state consists of one real register at each site, including the two guards. -/
def paddedCode (e : A ↪ Fin m) (blank : A) (s : Fin w → A) (i : Fin (w + 2)) : ℕ :=
  (e (sample blank s ((i.val : ℤ) - 1))).val

def scalarEncode (e : A ↪ Fin m) (blank : A) (s : Fin w → A) : Fin (w + 2) → ℝ :=
  fun i => (paddedCode e blank s i : ℝ)

/-- Fixed endpoint offset places both guards outside every active ReLU pulse. -/
def guardOffset (w m : ℕ) (i : Fin (w + 2)) : ℕ :=
  if i.val = 0 ∨ i.val = w+1 then scale (radix m)*m+2 else 0

/-- One tied scalar-feedback update. The additive perturbation is in the scaled
head output, immediately before the shared positionwise ReLU layer. -/
noncomputable def scalarBlock [Fintype A] (e : A ↪ Fin m) (rule : A → A → A → A)
    (noise X : Fin (w + 2) → ℝ) : Fin (w + 2) → ℝ :=
  fun i => table e rule ((scale (radix m) : ℝ) * read (radix m) i X + noise i + guardOffset w m i)

private theorem code_bound (e : A ↪ Fin m) (t : A × A × A) :
    tripleCode e t ≤ scale (radix m)*m := by
  have hl := (e t.1).isLt.le
  have hc := Nat.mul_le_mul_left ((radix m)^2) (e t.2.1).isLt.le
  have hr := Nat.mul_le_mul_left (radix m) (e t.2.2).isLt.le
  unfold tripleCode code scale
  nlinarith

private theorem read_encoded_nonneg (e : A ↪ Fin m) (blank : A) (s : Fin w → A)
    (i : Fin (w + 2)) : 0 ≤ read (radix m) i (scalarEncode e blank s) := by
  rw [read_eq (by unfold radix; omega)]
  apply div_nonneg
  · apply Finset.sum_nonneg
    intro j _
    unfold weight scalarEncode
    positivity
  · apply Finset.sum_nonneg
    intro j _
    unfold weight
    positivity

/-- The scalar block exactly implements every finite local transition, with
two guard sites and an independent scaled read error up to one eighth. -/
theorem scalarBlock_encode [Fintype A] (e : A ↪ Fin m) (rule : A → A → A → A) (blank : A)
    (hblank : (e blank).val = 0) (s : Fin w → A) (noise : Fin (w + 2) → ℝ)
    (hn : ∀ i, |noise i| ≤ 1 / 8) :
    scalarBlock e rule noise (scalarEncode e blank s) =
      scalarEncode e blank (localStep rule blank s) := by
  funext i
  by_cases hg : i.val = 0 ∨ i.val = w+1
  · have hpad : paddedCode e blank (localStep rule blank s) i = 0 := by
      have ho : ¬ (0 ≤ (i.val : ℤ) - 1 ∧ (i.val : ℤ) - 1 < w) := by omega
      unfold paddedCode sample
      rw [dite_eq_right ho, hblank]
    change table e rule _ = ((paddedCode e blank (localStep rule blank s) i : ℕ) : ℝ)
    rw [hpad, Nat.cast_zero]
    apply Finset.sum_eq_zero
    intro t _
    apply mul_eq_zero_of_right
    apply pulse_zero
    right
    rw [guardOffset, ite_eq_left hg]
    push_cast
    have hread := read_encoded_nonneg e blank s i
    have hb : 0 ≤ (scale (radix m) : ℝ) * read (radix m) i (scalarEncode e blank s) :=
      mul_nonneg (Nat.cast_nonneg _) hread
    have hc : (tripleCode e t : ℝ) ≤ (scale (radix m) : ℝ) * m := by
      exact_mod_cast code_bound e t
    linarith [(abs_le.mp (hn i)).1]
  · let c : Fin w := ⟨i.val-1, by omega⟩
    let l : Fin (w + 2) := ⟨i.val-1, by omega⟩
    let r : Fin (w + 2) := ⟨i.val+1, by omega⟩
    have hl : l.val+1 = i.val := by dsimp [l]; omega
    have hr : i.val+1 = r.val := rfl
    have hlx : (l.val : ℤ) - 1 = (c.val : ℤ) - 1 := rfl
    have hcx : (i.val : ℤ) - 1 = c.val := by dsimp [c]; omega
    have hrx : (r.val : ℤ) - 1 = (c.val : ℤ) + 1 := by dsimp [r,c]; omega
    let t : A × A × A := (sample blank s ((c.val : ℤ) - 1), s c, sample blank s ((c.val : ℤ) + 1))
    have herr := ordered_read_error (M := m) (B := radix m) le_rfl l i r hl hr
      (paddedCode e blank s) (fun j => (e _).isLt.le)
    have hmatch : code (radix m) (paddedCode e blank s l) (paddedCode e blank s i)
        (paddedCode e blank s r) = tripleCode e t := by
      simp only [t,tripleCode,paddedCode,hlx,hcx,hrx,sample_slot]
    rw [hmatch] at herr
    change |(scale (radix m) : ℝ) * read (radix m) i (scalarEncode e blank s) -
      tripleCode e t| ≤ 1/16 at herr
    have hlocal : rule t.1 t.2.1 t.2.2 = localStep rule blank s c := rfl
    simp only [scalarBlock, guardOffset, ite_eq_right hg, Nat.cast_zero, add_zero]
    rw [table_exact e rule t _ (abs_le.mpr (by
      obtain ⟨lo,hi⟩ := abs_le.mp herr
      obtain ⟨nl,nh⟩ := abs_le.mp (hn i)
      constructor <;> linarith)), hlocal]
    simp [scalarEncode, paddedCode, hcx]

/-- Reuse one head and one fixed hidden layer throughout the computation. -/
noncomputable def scalarRepeat [Fintype A] (e : A ↪ Fin m) (rule : A → A → A → A)
    (noise : ℕ → Fin (w + 2) → ℝ) (X : Fin (w + 2) → ℝ) : ℕ → Fin (w + 2) → ℝ
  | 0 => X
  | t + 1 => scalarBlock e rule (noise t) (scalarRepeat e rule noise X t)

/-- The numerical recurrent trajectory is exactly the digit encoding of each
finite local-rule iterate; successive steps need no intermediate sampling. -/
theorem scalarRepeat_encode [Fintype A] (e : A ↪ Fin m) (rule : A → A → A → A) (blank : A)
    (hblank : (e blank).val = 0) (s : Fin w → A) (noise : ℕ → Fin (w + 2) → ℝ)
    (hn : ∀ t i, |noise t i| ≤ 1 / 8) (t : ℕ) :
    scalarRepeat e rule noise (scalarEncode e blank s) t =
      scalarEncode e blank ((localStep rule blank)^[t] s) := by
  induction t with
  | zero => rfl
  | succ t ih =>
    rw [scalarRepeat, ih, scalarBlock_encode e rule blank hblank _ _ (hn t),
      Function.iterate_succ_apply']

end RigorousNN.Autoregressive.LoopedTape.Scalar
