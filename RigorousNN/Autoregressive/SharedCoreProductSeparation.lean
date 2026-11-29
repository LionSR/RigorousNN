/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
import RigorousNN.Autoregressive.SharedCoreSpectral
import RigorousNN.Autoregressive.SharedCoreTensorTrain
import RigorousNN.Autoregressive.SharedCoreIdentityError
import RigorousNN.Autoregressive.SchmidtApproximation

/-!
# Normalized product states with an optimal obstruction to a single shared core

At even lengths the target word is all zeros. At odd lengths it contains one
at the center. Each fixed-length wavefunction is a normalized computational
basis product state. Prefixes and suffixes with matched zero runs produce
identity Hankel blocks for the all-length family.
-/

namespace RigorousNN.Autoregressive.SharedCore.CenterMarker

open Matrix Finset Module
open scoped Matrix

def zeros (n : ℕ) : List (Fin 2) := List.replicate n 0

/-- A word with a single marker, surrounded by zero runs. -/
def marked (i j : ℕ) : List (Fin 2) := zeros i ++ 1 :: zeros j

@[simp] theorem marked_length (i j : ℕ) : (marked i j).length = i + j + 1 := by
  simp [marked, zeros]
  omega

theorem index_marked (i j : ℕ) : (marked i j).idxOf 1 = i := by
  have h : (1 : Fin 2) ∉ zeros i := by simp [zeros]
  rw [marked, List.idxOf_append_of_notMem h]
  simp [zeros]

theorem marked_injective {i j k l : ℕ} (h : marked i j = marked k l) : i = k ∧ j = l := by
  have hi : i = k := by simpa [index_marked] using congrArg (List.idxOf 1) h
  have hl := congrArg List.length h
  simp only [marked_length] at hl
  omega

theorem marked_ne_zeros (i j n : ℕ) : marked i j ≠ zeros n := by
  intro h
  have hmem : (1 : Fin 2) ∈ zeros n := h ▸ (by simp [marked] : (1 : Fin 2) ∈ marked i j)
  simp [zeros] at hmem

/-- The computational-basis configuration selected at length `n`. -/
def targetWord (n : ℕ) : List (Fin 2) :=
  if n % 2 = 0 then zeros n else marked (n / 2) (n / 2)

@[simp] theorem targetWord_length (n : ℕ) : (targetWord n).length = n := by
  unfold targetWord
  split
  · simp [zeros]
  · rw [marked_length]; omega

/-- The scalar amplitude series for all lengths. -/
def amplitude (w : List (Fin 2)) : ℂ := if w = targetWord w.length then 1 else 0

theorem amplitude_marked (i j : ℕ) : amplitude (marked i j) = if i = j then 1 else 0 := by
  by_cases h : i = j
  · subst j
    simp [amplitude, targetWord, show (i + i + 1) % 2 ≠ 0 by omega,
      show (i + i + 1) / 2 = i by omega]
  · have hn : marked i j ≠ targetWord (i + j + 1) := by
      unfold targetWord
      split
      · exact marked_ne_zeros _ _ _
      · intro he
        obtain ⟨hi, hj⟩ := marked_injective he
        omega
    simp [amplitude, h, hn]

private def tupleOf (w : List (Fin 2)) {n : ℕ} (h : w.length = n) : Fin n → Fin 2 :=
  fun i => w.get (i.cast h.symm)

private theorem word_tupleOf (w : List (Fin 2)) {n : ℕ} (h : w.length = n) :
    List.ofFn (tupleOf w h) = w := by
  subst n
  exact List.ofFn_get w

/-- The fixed-length product configuration. -/
def targetConfig (n : ℕ) : Fin n → Fin 2 := tupleOf (targetWord n) (targetWord_length n)

@[simp] theorem amplitude_ofFn {n : ℕ} (v : Fin n → Fin 2) :
    amplitude (List.ofFn v) = if v = targetConfig n then 1 else 0 := by
  have h : List.ofFn v = targetWord n ↔ v = targetConfig n := by
    rw [← word_tupleOf (targetWord n) (targetWord_length n), List.ofFn_inj]
    rfl
  simp [amplitude, h]

/-- Every length slice has mass one. -/
theorem unit_slice (n : ℕ) : ∑ v : Fin n → Fin 2, ‖amplitude (List.ofFn v)‖ ^ 2 = 1 := by
  classical
  simp [apply_ite]

/-- The target has open-boundary MPS bond one at every fixed length. -/
theorem product_slice (n : ℕ) : ∃ T : OpenMPS n 1, ∀ v, T.eval v = amplitude (List.ofFn v) := by
  classical
  refine ⟨OpenMPS.ofProductSum 1 (fun _ i s => if s = targetConfig n i then 1 else 0), fun v =>
    ?_⟩
  rw [OpenMPS.ofProductSum_eval, amplitude_ofFn]
  simp only [Fin.sum_univ_one, Pi.one_apply, one_mul]
  by_cases h : v = targetConfig n
  · simp [h]
  · obtain ⟨i, hi⟩ : ∃ i, v i ≠ targetConfig n i := Function.ne_iff.mp h
    rw [ite_eq_right h]
    exact Finset.prod_eq_zero (mem_univ i) (ite_eq_right hi)

/-- Unnormalized squared state-vector error at one length. -/
noncomputable def sliceError (g : List (Fin 2) → ℂ) (n : ℕ) : ℝ :=
  ∑ v : Fin n → Fin 2, ‖amplitude (List.ofFn v) - g (List.ofFn v)‖ ^ 2

private def leftWord (r : Fin 2) (i : ℕ) := zeros (2 * i + r) ++ [1]
private def rightWord (r : Fin 2) (j : ℕ) := zeros (2 * j + r)

private theorem joined (r : Fin 2) (i j : ℕ) :
    leftWord r i ++ rightWord r j = marked (2 * i + r) (2 * j + r) := by
  simp [leftWord, rightWord, marked, List.append_assoc]

private theorem block_error {N d : ℕ} (M : SharedCore ℂ (Fin 2) (Fin d → ℂ)) (r : Fin 2) :
    (N : ℝ) - d ≤ ∑ i : Fin N, ∑ j : Fin N,
      ‖amplitude (marked (2 * i + r) (2 * j + r)) -
        M.score (marked (2 * i + r) (2 * j + r))‖ ^ 2 := by
  let P (i : Fin N) := leftWord r i
  let S (j : Fin N) := rightWord r j
  let B := hankelBlock M.score P S
  let := M.finite_residualSpace
  have hr : B.rank ≤ d := (hankelBlock_rank_le M.score P S).trans (by
    simpa using M.finrank_residualSpace_le)
  have he (i j : Fin N) :
      amplitude (marked (2 * i + r) (2 * j + r)) = (1 : Matrix (Fin N) (Fin N) ℂ) i j := by
    by_cases hij : i = j
    · subst j; simp [amplitude_marked]
    · have hn : 2 * i.val + r.val ≠ 2 * j.val + r.val := fun h => hij (Fin.ext (by omega))
      rw [amplitude_marked, ite_eq_right hn, Matrix.one_apply_ne hij]
  simp_rw [he]
  have hB (i j : Fin N) : B i j = M.score (marked (2 * i + r) (2 * j + r)) := by
    simp [B, hankelBlock, P, S, joined]
  have hx := identity_error_of_rank B
  simp_rw [hB] at hx
  have hrd : (B.rank : ℝ) ≤ d := by exact_mod_cast hr
  linarith

private abbrev OddSlot (N : ℕ) := Σ t : Fin (2 * N), Fin (2 * t.val + 1) → Fin 2

private def slotWord {N : ℕ} (s : OddSlot N) := List.ofFn s.2

private def slot {N : ℕ} (u : Fin 2 × Fin N × Fin N) : OddSlot N :=
  let i := u.2.1
  let j := u.2.2
  let r := u.1
  let t : Fin (2 * N) := ⟨i.val + j.val + r.val, by
    have := i.isLt; have := j.isLt; have := r.isLt; omega⟩
  ⟨t, tupleOf (marked (2 * i + r) (2 * j + r)) (by
    rw [marked_length]; dsimp [t]; omega)⟩

private theorem word_slot {N : ℕ} (u : Fin 2 × Fin N × Fin N) :
    slotWord (slot u) = marked (2 * u.2.1 + u.1) (2 * u.2.2 + u.1) := by
  dsimp only [slotWord, slot]
  apply word_tupleOf

private theorem slot_injective {N : ℕ} : Function.Injective (slot (N := N)) := by
  rintro ⟨r, i, j⟩ ⟨s, k, l⟩ h
  have he := congrArg slotWord h
  simp only [word_slot] at he
  obtain ⟨hi, hj⟩ := marked_injective he
  change 2 * i.val + r.val = 2 * k.val + s.val at hi
  change 2 * j.val + r.val = 2 * l.val + s.val at hj
  have hr := r.isLt
  have hs := s.isLt
  have heq : r = s := Fin.ext (by omega)
  have hik : i = k := Fin.ext (by omega)
  have hjl : j = l := Fin.ext (by omega)
  simp [heq, hik, hjl]

/-- Two disjoint identity blocks contribute `2(N-d)` squared error across
only `2N` odd length slices. No output normalization is required. -/
theorem sum_odd_error {N d : ℕ} (M : SharedCore ℂ (Fin 2) (Fin d → ℂ)) :
    2 * ((N : ℝ) - d) ≤ ∑ t : Fin (2 * N), sliceError M.score (2 * t.val + 1) := by
  classical
  let loss (w : List (Fin 2)) := ‖amplitude w - M.score w‖ ^ 2
  let E : (Fin 2 × Fin N × Fin N) ↪ OddSlot N := ⟨slot, slot_injective⟩
  have hsubset : ∑ u : Fin 2 × Fin N × Fin N, loss (slotWord (slot u)) ≤
      ∑ z : OddSlot N, loss (slotWord z) := by
    calc
      _ = ∑ z ∈ univ.map E, loss (slotWord z) := (sum_map _ E _).symm
      _ ≤ _ := sum_le_sum_of_subset_of_nonneg (subset_univ _) (fun _ _ _ => sq_nonneg _)
  have hblock := sum_le_sum (s := univ) (fun r _ => block_error (N := N) M r)
  simp only [sum_const, card_univ, Fintype.card_fin, Nat.cast_ofNat, nsmul_eq_mul] at hblock
  rw [Fintype.sum_prod_type, Fintype.sum_sigma] at hsubset
  simp only [Fintype.sum_prod_type, word_slot] at hsubset
  exact hblock.trans hsubset

/-- A horizon of odd lengths through `4N-1` already forces a squared
state-vector error of at least `1-d/N` at some length. -/
theorem exists_odd_error {N d : ℕ} (hN : 0 < N) (M : SharedCore ℂ (Fin 2) (Fin d → ℂ)) :
    ∃ t : Fin (2 * N), 1 - (d : ℝ) / N ≤ sliceError M.score (2 * t.val + 1) := by
  classical
  by_contra! h
  have hpos : Nonempty (Fin (2 * N)) := ⟨⟨0, by omega⟩⟩
  have hlt := sum_lt_sum_of_nonempty (s := (univ : Finset (Fin (2 * N))))
    univ_nonempty (fun i _ => h i)
  have he : (∑ _ : Fin (2 * N), (1 - (d : ℝ) / N)) = 2 * ((N : ℝ) - d) := by
    simp only [sum_const, card_univ, Fintype.card_fin, nsmul_eq_mul, Nat.cast_mul, Nat.cast_ofNat]
    field_simp
  rw [he] at hlt
  exact (sum_odd_error M).not_gt hlt

/-- The optimal all-length uniform squared-error budget is exactly one at
every finite tied width. The zero-output model attains it. -/
theorem uniform_error_iff (d : ℕ) (ε : ℝ) :
    (∃ M : SharedCore ℂ (Fin 2) (Fin d → ℂ), ∀ n, sliceError M.score n ≤ ε) ↔ 1 ≤ ε := by
  constructor
  · rintro ⟨M, h⟩
    by_contra! hε
    obtain ⟨N, hN⟩ := exists_nat_gt ((d : ℝ) / (1 - ε))
    have hp : 0 < 1 - ε := sub_pos.mpr hε
    have hpN : 0 < N := by
      have h' := (div_nonneg (Nat.cast_nonneg d) hp.le).trans_lt hN
      exact_mod_cast h'
    have hgap : (d : ℝ) / N < 1 - ε := by
      rw [div_lt_iff₀ (by exact_mod_cast hpN : (0 : ℝ) < N)]
      simpa [mul_comm] using (div_lt_iff₀ hp).mp hN
    obtain ⟨t, ht⟩ := exists_odd_error hpN M
    linarith [h (2 * t.val + 1)]
  · intro h
    let M : SharedCore ℂ (Fin 2) (Fin d → ℂ) := ⟨0, 0, 0⟩
    refine ⟨M, fun n => ?_⟩
    have hzero (w : List (Fin 2)) : M.score w = 0 := rfl
    simpa only [sliceError, hzero, sub_zero, unit_slice] using h

end RigorousNN.Autoregressive.SharedCore.CenterMarker
