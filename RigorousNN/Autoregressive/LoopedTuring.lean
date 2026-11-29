/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
module

public import RigorousNN.Autoregressive.LoopedTape
public import RigorousNN.Autoregressive.CellularMachine
public import RigorousNN.Autoregressive.PartialRecursiveAttention

/-!
# A finite-width, tied transformer simulates a Turing tape in parallel

An input of length `n` with horizon `T` uses `max 1 n + 2*T` fixed slots.
One application of the same full-attention block advances the entire tape by
one Post--Turing step. A finite readout locates a halting head and returns its
right half-tape. Searching over horizons realizes the entire partial word
function, including divergence.
-/

@[expose] public section

namespace RigorousNN.Autoregressive.LoopedTape

open Turing CellularMachine
variable {Γ Λ : Type*} [Inhabited Γ] [Inhabited Λ]

/-- Space allocation for a given input length and time horizon. -/
def width (n T : ℕ) := max 1 n + 2 * T

/-- Position zero of the infinite tape corresponds to slot `origin`. -/
def window {A : Type*} {w : ℕ} (origin : ℕ) (s : ℤ → A) : Fin w → A :=
  fun j => s ((j.val : ℤ) - origin)

theorem sample_window {A : Type*} {w : ℕ} (origin : ℕ) (blank : A) (s : ℤ → A)
    (hs : ∀ y, y < -(origin : ℤ) ∨ (w : ℤ) - origin ≤ y → s y = blank) (x : ℤ) :
    sample blank (window (w := w) origin s) x = s (x - origin) := by
  unfold sample
  split
  · rename_i h
    simp [window, Int.toNat_of_nonneg h.1]
  · exact (hs _ (by omega)).symm

private theorem row_supported (M : TM0.Machine Γ Λ) (word : List Γ) {t T : ℕ} (ht : t ≤ T)
    (y : ℤ) (hy : y < -(T : ℤ) ∨ (width word.length T : ℤ) - T ≤ y) :
    row M word t y = blank := by
  apply row_blank_of_outside
  unfold width at hy
  omega

/-- Every slot in every intermediate iterate agrees with the infinite machine. -/
theorem finite_iterate_eq (M : TM0.Machine Γ Λ) (word : List Γ) (T t : ℕ) (ht : t ≤ T) :
    (localStep (nextCell M) blank)^[t] (window (w := width word.length T) T (initial word)) =
      window T (row M word t) := by
  induction t with
  | zero => rfl
  | succ t ih =>
    rw [Function.iterate_succ_apply', ih (by omega)]
    funext j
    simp only [localStep, sample_window T blank _ (row_supported M word (by omega : t ≤ T)),
      window, row]
    congr 2 <;> omega

variable [Fintype Γ] [Fintype Λ] [DecidableEq Γ] [DecidableEq Λ]

/-- Exact register equality for the finite Post--Turing simulation. -/
theorem registers_eq (M : TM0.Machine Γ Λ) (word : List Γ) (T t : ℕ) (ht : t ≤ T)
    (K : NeighborReader (width word.length T))
    (noise : ℕ → Registers (width word.length T) (Cell Γ Λ))
    (he : ∀ u i c a, |noise u i c a| ≤ 1 / 64) :
    repeatBlock K (nextCell M) blank noise (encode blank (window T (initial word))) t =
      encode blank (window T (row M word t)) := by
  rw [repeatBlock_encode K _ _ _ noise he, finite_iterate_eq M word T t ht]

/-- End-of-run finite alphabet readout. Blank is encoded by an all-zero bank. -/
noncomputable def decode {A : Type*} [Fintype A] {w : ℕ} (blank : A) (X : Registers w A)
    (i : Fin w) : A := by
  classical
  exact if h : ∃ a, (1 / 2 : ℝ) < X i (color i.val) a then Classical.choose h else blank

@[simp] theorem decode_encode {A : Type*} [Fintype A] [DecidableEq A] {w : ℕ} (blank : A)
    (s : Fin w → A) (i : Fin w) : decode blank (encode blank s) i = s i := by
  classical
  unfold decode
  split
  · rename_i h
    have back (a : A) (bit : (1 / 2 : ℝ) < encode blank s i (color i.val) a) : s i = a := by
      by_contra hn
      norm_num [encode, hn] at bit
    exact (back _ (Classical.choose_spec h)).symm
  · rename_i hn
    by_contra h
    apply hn
    exact ⟨s i, by simp [encode, Ne.symm h]; norm_num⟩

/-- The observed symbols after exactly `T` repeats on a fixed-width array. -/
noncomputable def outputRow (architecture : ∀ w, NeighborReader w) (M : TM0.Machine Γ Λ)
    (word : List Γ) (T : ℕ) : Fin (width word.length T) → Cell Γ Λ :=
  decode blank (repeatBlock (architecture _) (nextCell M) blank (fun _ _ _ _ => 0)
    (encode blank (window T (initial word))) T)

@[simp] theorem outputRow_eq (architecture : ∀ w, NeighborReader w) (M : TM0.Machine Γ Λ)
    (word : List Γ) (T : ℕ) (i : Fin (width word.length T)) :
    outputRow architecture M word T i = row M word T ((i.val : ℤ) - T) := by
  unfold outputRow
  rw [registers_eq M word T T le_rfl _ _ (by intros; norm_num), decode_encode]
  rfl

/-- Looking for a local halt after each finite-horizon run exactly recognizes the
domain of the unbounded partial computation. -/
theorem loop_halts_iff (architecture : ∀ w, NeighborReader w) (M : TM0.Machine Γ Λ)
    (word : List Γ) : (TM0.eval M word).Dom ↔
      ∃ T i, haltCell M (outputRow architecture M word T i) = true := by
  rw [CellularMachine.halts_iff]
  constructor
  · rintro ⟨T, x, hx⟩
    have hs : -(T : ℤ) ≤ x ∧ x < (width word.length T : ℤ) - T := by
      by_contra hn
      rw [row_supported M word le_rfl x (by omega)] at hx
      cases hx
    let i : Fin (width word.length T) := ⟨(x + T).toNat, by omega⟩
    have hix : (i.val : ℤ) - T = x := by dsimp [i]; omega
    exact ⟨T, i, by simpa only [outputRow_eq, hix] using hx⟩
  · rintro ⟨T, i, hi⟩
    exact ⟨T, (i.val : ℤ) - T, by simpa only [outputRow_eq] using hi⟩

/-- Finite suffix readout from the halting head to the right boundary. -/
def suffix {w : ℕ} (s : Fin w → Cell Γ Λ) (i : Fin w) : ListBlank Γ :=
  ListBlank.mk (List.ofFn fun k : Fin (w - i.val) => (s ⟨i.val + k.val, by omega⟩).1)

private theorem suffix_mem (architecture : ∀ w, NeighborReader w) (M : TM0.Machine Γ Λ)
    (word : List Γ) (T : ℕ) (i : Fin (width word.length T))
    (hi : haltCell M (outputRow architecture M word T i) = true) :
    suffix (outputRow architecture M word T) i ∈ TM0.eval M word := by
  rw [outputRow_eq] at hi
  obtain ⟨c, hc, htape⟩ := output_of_haltCell M word hi
  refine (Part.mem_map_iff _).mpr ⟨c, hc, ?_⟩
  apply ListBlank.ext
  intro k
  rw [Tape.right₀_nth, ← htape, suffix, ListBlank.nth_mk]
  by_cases hk : k < width word.length T - i.val
  · rw [List.getI_eq_getElem _ (by simpa using hk), List.getElem_ofFn, outputRow_eq]
    congr 2
    change (i.val : ℤ) - T + k = ((i.val + k : ℕ) : ℤ) - T
    omega
  · rw [List.getI_eq_default _ (by simpa using Nat.le_of_not_gt hk),
      row_supported M word le_rfl _ (Or.inr (by omega))]
    rfl

/-- Scan finite machine rows over increasing horizons, and read the right
half-tape from the marked site of the first halting row. -/
noncomputable def observe (M : TM0.Machine Γ Λ) (n : ℕ)
    (rows : ∀ t, Fin (width n t) → Cell Γ Λ) : Part (ListBlank Γ) := by
  classical
  exact ⟨∃ T i, haltCell M (rows T i) = true, fun h =>
    suffix (rows (Nat.find h)) (Classical.choose (Nat.find_spec h))⟩

/-- Search over finite horizons. All tested rows are independently produced by
the tied block from the input. -/
noncomputable def eval (architecture : ∀ w, NeighborReader w) (M : TM0.Machine Γ Λ)
    (word : List Γ) : Part (ListBlank Γ) :=
  observe M word.length (outputRow architecture M word)

/-- Exact equality of the full partial word functions, including divergence and
the output beginning at the halting head. -/
theorem loop_eval_eq (architecture : ∀ w, NeighborReader w) (M : TM0.Machine Γ Λ)
    (word : List Γ) : eval architecture M word = TM0.eval M word := by
  classical
  by_cases h : (TM0.eval M word).Dom
  · have he := (loop_halts_iff architecture M word).mp h
    apply Part.eq_of_mem (a := eval architecture M word) he
    exact suffix_mem architecture M word _ _ (Classical.choose_spec (Nat.find_spec he))
  · apply Part.ext
    intro y
    constructor
    · intro hy
      exact (h ((loop_halts_iff architecture M word).mpr hy.1)).elim
    · intro hy
      exact (h hy.1).elim

open AttentionMachine

/-- A single finite controller works for every partial recursive program. Width
is allocated from the time horizon and input length, with the same positional
feature recipe and block parameters at every width. -/
theorem universal_looped_interpreter (architecture : ∀ w, NeighborReader w) :
    ∃ (k : ℕ) (start : Fin k) (M : Fin k → CodeAlphabet → Option (Fin k × TM0.Stmt CodeAlphabet)),
      letI : Inhabited (Fin k) := ⟨start⟩
      ∀ (c : Nat.Partrec.Code) (x : ℕ), (eval architecture M (codeWord [Encodable.encode c, x])).map
        (fun tape => (decodeWord tape).headI) = c.eval x := by
  obtain ⟨k, start, M, hu⟩ := universal_finite_TM0
  let : Inhabited (Fin k) := ⟨start⟩
  refine ⟨k, start, M, fun c x => ?_⟩
  rw [loop_eval_eq architecture (M := M) (codeWord [Encodable.encode c, x])]
  exact hu c x

end RigorousNN.Autoregressive.LoopedTape
