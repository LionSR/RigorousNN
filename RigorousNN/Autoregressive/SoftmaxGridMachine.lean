/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
module

public import RigorousNN.Autoregressive.GridTransformer
public import RigorousNN.Autoregressive.CellularMachine

/-!
# A fixed discrete-token softmax decoder simulates finite Turing machines

For a word of length n the prompt occupies rows 0 through n of a triangular
grid. All earlier rows are blank; row n places the input on the blank tape with
its head at zero. Thereafter the decoder emits one cell at a time using three
ordinary dot-product softmax heads and a finite ReLU transition table. Positions
depend only on absolute token index. Neither input letters nor the simulated
machine enter the positional map. Exact logits may grow with the index.
-/

@[expose] public section

namespace RigorousNN.Autoregressive.GridTransformer

open Turing GridSchedule CellularMachine

variable {Γ Λ : Type*} [Inhabited Γ] [Inhabited Λ]
variable [Fintype Γ] [Fintype Λ] [DecidableEq Γ] [DecidableEq Λ]

/-- The fixed prompt convention for an arbitrary finite word. -/
def tapePrompt (word : List Γ) (s : Site 1) : Cell Γ Λ :=
  if s.row = word.length then initial word s.point.2 else blank

/-- The decoder's recurrent interface is a sequence over a finite alphabet.
Width one in the schedule is fixed independently of the length of the input. -/
noncomputable def tapeLetter (M : TM0.Machine Γ Λ) (word : List Γ) (k : ℕ) : Cell Γ Λ :=
  generate (w := 1) (by decide) (nextCell M) blank word.length (tapePrompt word) k

private def delayedRow (M : TM0.Machine Γ Λ) (word : List Γ) (t : ℕ) (x : ℤ) : Cell Γ Λ :=
  if t < word.length then blank else row M word (t - word.length) x

private theorem tapeLetter_eq_delayed (M : TM0.Machine Γ Λ) (word : List Γ) (k : ℕ) :
    tapeLetter M word k = delayedRow M word (atSlot (w := 1) (by decide) k).row
      (atSlot (w := 1) (by decide) k).point.2 := by
  apply generate_exact
  · intro s hs
    by_cases he : s.row = word.length
    · simp [he, tapePrompt, delayedRow, row]
    · simp [he, tapePrompt, delayedRow, lt_of_le_of_ne hs he]
  · intro t ht x
    simp only [delayedRow, ite_eq_right (by omega : ¬ t + 1 < word.length),
      ite_eq_right (not_lt.mpr ht)]
    rw [show t + 1 - word.length = t - word.length + 1 by omega, row]
  · intro t x hx
    unfold delayedRow
    split
    · rfl
    · apply row_blank_of_outside
      rcases hx with h | h <;> [left; right] <;>
        simp only [Int.natCast_sub (by omega : word.length ≤ t)] <;> omega

/-- The token at position `s` gives the actual tape cell after `t` TM steps. -/
theorem tapeLetter_at (M : TM0.Machine Γ Λ) (word : List Γ) (t : ℕ)
    (s : Site 1) (hs : s.row = word.length + t) :
    tapeLetter M word s.slot = row M word t s.point.2 := by
  rw [tapeLetter_eq_delayed, atSlot_slot, delayedRow, hs]
  simp

omit [Fintype Γ] [Fintype Λ] [DecidableEq Γ] [DecidableEq Λ] in
private theorem site_for_head (M : TM0.Machine Γ Λ) (word : List Γ) (t : ℕ) (x : ℤ)
    (hx : haltCell M (row M word t x) = true) :
    ∃ s : Site 1, s.row = word.length + t ∧ s.point.2 = x := by
  have hin : ¬ (x < -(t : ℤ) ∨ ((max 1 word.length : ℕ) : ℤ) + t ≤ x) := by
    intro ho
    rw [row_blank_of_outside M word t x ho] at hx
    contradiction
  let n := word.length + t
  let c := (x + n).toNat
  have hc : (c : ℤ) = x + n := Int.toNat_of_nonneg (by dsimp [n]; omega)
  have hc' : c < width 1 n := by dsimp [width, n] at *; omega
  exact ⟨⟨n, ⟨c, hc'⟩⟩, rfl, by change (c : ℤ) - n = x; omega⟩

/-- Halting is recognizable by the finite alphabet of generated tokens.
Even a machine that halts in its initial configuration emits a halting marker
strictly after the prompt. A diverging machine never emits one. -/
theorem softmax_generated_halts_iff (M : TM0.Machine Γ Λ) (word : List Γ) :
    (TM0.eval M word).Dom ↔ ∃ k : ℕ,
      word.length < (atSlot (w := 1) (by decide) k).row ∧
      haltCell M (tapeLetter M word k) = true := by
  rw [CellularMachine.halts_iff]
  constructor
  · rintro ⟨t,x,hx⟩
    have hn := haltCell_next_row M word t x hx
    obtain ⟨s,hs,haddr⟩ := site_for_head M word (t + 1) x hn
    refine ⟨s.slot, ?_, ?_⟩
    · rw [atSlot_slot, hs]; omega
    · rwa [tapeLetter_at M word (t + 1) s hs, haddr]
  · rintro ⟨k,hk,hx⟩
    let s := atSlot (w := 1) (by decide) k
    have hs : s.row = word.length + (s.row - word.length) := by dsimp [s]; omega
    refine ⟨s.row - word.length, s.point.2, ?_⟩
    rw [← tapeLetter_at M word _ s hs, slot_atSlot]
    exact hx

/-- Finite output suffix beginning at a marked cell of any generated stream. -/
def readRowSuffix (stream : ℕ → Cell Γ Λ) (s : Site 1) : ListBlank Γ :=
  ListBlank.mk (List.ofFn fun i : Fin (width 1 s.row - s.col.val) =>
    (stream (s.slot + i.val)).1)

/-- Read the remainder of the row beginning at a halting head. Positions after
the end of the row are blank, as in the TM right-half-tape output convention. -/
noncomputable def rowOutput (M : TM0.Machine Γ Λ) (word : List Γ) (s : Site 1) : ListBlank Γ :=
  readRowSuffix (tapeLetter M word) s

private theorem rowOutput_mem (M : TM0.Machine Γ Λ) (word : List Γ) (s : Site 1)
    (ht : word.length ≤ s.row) (hh : haltCell M (tapeLetter M word s.slot) = true) :
    rowOutput M word s ∈ TM0.eval M word := by
  let t := s.row - word.length
  have hs : s.row = word.length + t := by dsimp [t]; omega
  rw [tapeLetter_at M word t s hs] at hh
  obtain ⟨c, hc, htape⟩ := output_of_haltCell M word hh
  refine (Part.mem_map_iff _).mpr ⟨c, hc, ?_⟩
  apply ListBlank.ext
  intro i
  rw [Tape.right₀_nth, ← htape, rowOutput, readRowSuffix, ListBlank.nth_mk]
  by_cases hi : i < width 1 s.row - s.col.val
  · rw [List.getI_eq_getElem _ (by simpa using hi), List.getElem_ofFn]
    let u : Site 1 := ⟨s.row, ⟨s.col.val + i, by omega⟩⟩
    have hu : u.slot = s.slot + i := by simp [u, Site.slot, Nat.add_assoc]
    rw [← hu, tapeLetter_at M word t u hs]
    have hx : u.point.2 = s.point.2 + i := by
      change ((s.col.val + i : ℕ) : ℤ) - s.row = ((s.col.val : ℤ) - s.row) + i
      omega
    rw [hx]
  · rw [List.getI_eq_default _ (by simpa using Nat.le_of_not_gt hi)]
    rw [row_blank_of_outside M word t _ (Or.inr ?_)]
    · rfl
    · change ((max 1 word.length : ℕ) : ℤ) + t ≤ (s.col.val : ℤ) - s.row + i
      unfold width at hi
      omega

/-- Sequentially scan for a generated halt marker and complete its finite row.
The domain is empty if the decoder never emits a marker. -/
noncomputable def observeTape (M : TM0.Machine Γ Λ) (lastPromptRow : ℕ)
    (stream : ℕ → Cell Γ Λ) : Part (ListBlank Γ) :=
  let marked := fun k : ℕ => lastPromptRow < (atSlot (w := 1) (by decide) k).row ∧
    haltCell M (stream k) = true
  ⟨∃ k, marked k, fun h => readRowSuffix stream (atSlot (w := 1) (by decide) (Nat.find h))⟩

/-- Observed partial output of the exact real-arithmetic decoder. -/
noncomputable def gridEval (M : TM0.Machine Γ Λ) (word : List Γ) : Part (ListBlank Γ) :=
  observeTape M word.length (tapeLetter M word)

/-- Exact equality of partial word functions for the ordinary discrete-token
softmax decoder. The weights of its three heads and its ReLU table work at all lengths. -/
theorem softmax_grid_eval_eq (M : TM0.Machine Γ Λ) (word : List Γ) :
    gridEval M word = TM0.eval M word := by
  by_cases h : (TM0.eval M word).Dom
  · have he := (softmax_generated_halts_iff M word).mp h
    apply Part.eq_of_mem (a := gridEval M word) he
    let k := Nat.find he
    have hm := Nat.find_spec he
    apply rowOutput_mem M word (atSlot (w := 1) (by decide) k) hm.1.le
    rw [slot_atSlot]
    exact hm.2
  · apply Part.ext
    intro y
    constructor
    · intro hy
      exact False.elim (h ((softmax_generated_halts_iff M word).mpr hy.1))
    · intro hy
      exact False.elim (h hy.1)

end RigorousNN.Autoregressive.GridTransformer
