/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
module

public import RigorousNN.Autoregressive.LoopedTuring

/-!
# A local overflow detector and space-sensitive simulation

When the input fits, any fixed spatial tape remains valid for arbitrarily
many repeats up to the first outward head move at an endpoint. The two local
flags are necessary and sufficient for losing a machine cell on the next
step. This permits allocating a known space budget instead of the worst-case
time-dependent window.
-/

@[expose] public section

namespace RigorousNN.Autoregressive.LoopedTape

open Turing CellularMachine

variable {Γ Λ : Type*} [Inhabited Γ] [Inhabited Λ]

/-- Exterior positions contain the blank symbol and no head marker. -/
def Supported (w origin : ℕ) (s : ℤ → Cell Γ Λ) : Prop :=
  ∀ x, x < -(origin : ℤ) ∨ (w : ℤ) - origin ≤ x → s x = blank

/-- The head would move left from slot zero or right from the final slot.
A halting or writing instruction at either endpoint is safe. -/
def overflow {w : ℕ} (M : TM0.Machine Γ Λ) (s : Fin (w + 1) → Cell Γ Λ) : Bool :=
  (arrival M .left (s 0)).isSome || (arrival M .right (s (Fin.last w))).isSome

private theorem left_exterior (M : TM0.Machine Γ Λ) (a : Cell Γ Λ) :
    nextCell M blank blank a = blank ↔ (arrival M .left a).isSome = false := by
  change ((default, arrival M .left a) : Cell Γ Λ) = (default, none) ↔ _
  cases arrival M .left a <;> simp

private theorem right_exterior (M : TM0.Machine Γ Λ) (a : Cell Γ Λ) :
    nextCell M a blank blank = blank ↔ (arrival M .right a).isSome = false := by
  change ((default, (arrival M .right a).orElse (fun _ => none)) : Cell Γ Λ) = (default, none) ↔ _
  cases arrival M .right a <;> simp

/-- For any spatially supported row, the computed flag is equivalent to loss of
a nonblank or marked cell on the following local update. -/
theorem supported_next_iff {w : ℕ} (M : TM0.Machine Γ Λ) (origin : ℕ)
    (s : ℤ → Cell Γ Λ) (hs : Supported (w + 1) origin s) :
    Supported (w + 1) origin (fun x => nextCell M (s (x-1)) (s x) (s (x+1))) ↔
      overflow (w := w) M (window origin s) = false := by
  let L := -(origin : ℤ)
  let R := (w : ℤ) - origin
  have hLR : L ≤ R := by dsimp [L,R]; omega
  have hb (x : ℤ) (h : x < L ∨ R < x) : s x = blank := hs x (by dsimp [L,R] at h; omega)
  have hl : (window origin s : Fin (w + 1) → _) 0 = s L := by simp [window,L]
  have hr : (window origin s : Fin (w + 1) → _) (Fin.last w) = s R := by simp [window,R]
  rw [overflow, Bool.or_eq_false_iff, hl, hr, ← left_exterior, ← right_exterior]
  constructor
  · intro h
    have ll := h (L-1) (Or.inl (by dsimp [L]; omega))
    have rr := h (R+1) (Or.inr (by dsimp [R]; omega))
    dsimp only at ll rr
    simp only [hb (L-1-1) (by omega), hb (L-1) (by omega), sub_add_cancel] at ll
    simp only [add_sub_cancel_right, hb (R+1) (by omega), hb (R+1+1) (by omega)] at rr
    exact ⟨ll,rr⟩
  · rintro ⟨hleft,hright⟩ x hx
    change nextCell M (s (x-1)) (s x) (s (x+1)) = blank
    have hx' : x < L ∨ R < x := by dsimp [L,R]; omega
    rw [hb x hx']
    rcases hx' with h | h
    · rw [hb (x-1) (by omega)]
      by_cases hh : x+1 = L
      · rwa [hh]
      · rw [hb (x+1) (by omega), nextCell_blank]
    · rw [hb (x+1) (by omega)]
      by_cases hh : x-1 = R
      · rwa [hh]
      · rw [hb (x-1) (by omega), nextCell_blank]

private theorem step_window {w : ℕ} (M : TM0.Machine Γ Λ) (origin : ℕ)
    (s : ℤ → Cell Γ Λ) (hs : Supported w origin s) :
    localStep (nextCell M) blank (window (w := w) origin s) =
      window origin (fun x => nextCell M (s (x-1)) (s x) (s (x+1))) := by
  funext i
  simp only [localStep, sample_window origin blank s hs, window]
  congr 2 <;> omega

/-- Initial support requires the entire word and its head to fit. -/
theorem input_supported {w origin : ℕ} (M : TM0.Machine Γ Λ) (word : List Γ)
    (hfit : origin + max 1 word.length ≤ w) : Supported w origin (row M word 0) := by
  intro x hx
  apply row_blank_of_outside
  omega

/-- First failure of the local endpoint check is exactly first loss of global
support. Whenever the checks through `T` pass, all intermediate full tapes
agree with updates on the same fixed sites, independently of `T`. -/
theorem fixed_space_iff {w : ℕ} (M : TM0.Machine Γ Λ) (word : List Γ) (origin T : ℕ)
    (hfit : origin + max 1 word.length ≤ w + 1) :
    let s₀ := window (w := w + 1) origin (initial word)
    let bounded := fun t => (localStep (nextCell M) blank)^[t] s₀
    (∀ t < T, overflow M (bounded t) = false) ↔
      ∀ t ≤ T, Supported (w + 1) origin (row M word t) ∧
        bounded t = window origin (row M word t) := by
  dsimp only
  induction T with
  | zero =>
    constructor
    · intro _ t ht
      obtain rfl : t = 0 := by omega
      exact ⟨input_supported M word hfit,rfl⟩
    · intro _ t ht
      omega
  | succ T ih =>
    constructor
    · intro checks
      have prev := ih.mp (fun t ht => checks t (by omega))
      intro t ht
      rcases le_or_gt t T with h | h
      · exact prev t h
      · have he : t = T+1 := by omega
        subst t
        obtain ⟨hs,hr⟩ := prev T le_rfl
        have check := checks T (by omega)
        rw [hr] at check
        refine ⟨(supported_next_iff M origin _ hs).mpr check, ?_⟩
        rw [Function.iterate_succ_apply', hr, step_window M origin _ hs]
        rfl
    · intro allRows t ht
      obtain ⟨hs,hr⟩ := allRows t (by omega)
      rw [hr]
      exact (supported_next_iff M origin _ hs).mp (allRows (t+1) (by omega)).1

/-- Actual recurrent head registers at a user-supplied tape budget. The number
of iterations is unrestricted whenever no endpoint instruction escapes. -/
theorem fixed_space_registers [Fintype Γ] [Fintype Λ] [DecidableEq Γ] [DecidableEq Λ]
    {w : ℕ} (M : TM0.Machine Γ Λ) (word : List Γ) (origin T : ℕ)
    (hfit : origin + max 1 word.length ≤ w + 1) (K : NeighborReader (w + 1))
    (noise : ℕ → Registers (w + 1) (Cell Γ Λ)) (hn : ∀ t i c a, |noise t i c a| ≤ 1 / 64)
    (safe : ∀ t < T, overflow M ((localStep (nextCell M) blank)^[t]
      (window (w := w + 1) origin (initial word))) = false) :
    repeatBlock K (nextCell M) blank noise (encode blank (window origin (initial word))) T =
      encode blank (window origin (row M word T)) := by
  rw [repeatBlock_encode K _ _ _ noise hn]
  exact congrArg (encode blank) ((fixed_space_iff M word origin T hfit).mp safe T le_rfl).2

end RigorousNN.Autoregressive.LoopedTape
